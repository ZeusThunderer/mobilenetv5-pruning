"""One fixed-mask recovery window after a close progressive rejection."""

import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from fast_pruning import train, verify_control_anchor
from pruning_bounded import observed_full_recovery
from pruning_campaign import TrialTimeLimit, check_resources, validate_training_inputs
from pruning_compute import CHECKPOINT_GRACE_SECONDS
from pruning_pilot import complete_checkpoint, holdout
from pruning_progressive import (
    FIXED_CHECKPOINT_BYTES,
    MIN_FREE_FIXED,
    PROGRESSIVE_WORK,
    SKIPPED_CONTROL,
    QualityStop,
    Stage,
    activity,
    archival_control,
    arm_inputs,
    arm_name,
    checkpoint_interval,
    read,
    recipe_digest,
    record,
    reserve_stage,
    timed_phase,
    training_options,
    verify_arm,
    verify_dose,
    verify_early_control_holdouts,
)
from pruning_progressive_tail import (
    NEAR_MISS_TAIL_VARIANT,
    STEPS,
    arm,
    pair_result,
    tail_run,
    verify_tail,
)

DIRECTORY = "near_miss"
PRIMARY_DIRECTORY = "near_miss_primary"
TOP1_BAND = .001


def reference_checkpoint(root, original, stage, step):
    if step == stage.end:
        name = arm_name(root, original, f"control_{stage.control_key}", moving=False)
    else:
        name = f"fast_c{original['cycle']:03d}_{original['work']}_near_miss_control_prefix_{stage.control_key}_{step}"
    return root / name / "ckpt" / f"step_{step:08d}"


def minimum_recovery_free(root, original, stage, step):
    """Reserve space for both tails and charge for a prefix only if it still needs saving."""
    prefix = reference_checkpoint(root, original, stage, step)
    if (prefix / "recovery_average.pt").is_file():
        try:
            if complete_checkpoint(prefix.parents[1], step).resolve() == prefix:
                return MIN_FREE_FIXED + FIXED_CHECKPOINT_BYTES
        except (FileNotFoundError, RuntimeError):
            pass
    return MIN_FREE_FIXED + 2 * FIXED_CHECKPOINT_BYTES


def supports_primary(plan):
    return plan.get("work") in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]) and plan.get("candidate_first") is True


def candidate_source(work, state, plan, stage, result, attempt):
    if attempt == 0 and not supports_primary(plan):
        return None
    candidate = result["candidate"]
    if (result["passed"] or candidate["passed"] or result["control"] != SKIPPED_CONTROL
            or not candidate.get("checkpoint") or result["stage"] != asdict(stage)
            or result["plan_sha256"] != recipe_digest(plan) or plan["parent"] != state["checkpoint"]
            or candidate != read(work / f"progressive_candidate_{attempt}.json")):
        return None
    step = candidate.get("infeasible_at", stage.end)
    path = Path(candidate["checkpoint"])
    root = work.parents[1]
    name = arm_name(root, plan, f"candidate_{attempt}", moving=True)
    if (step not in stage.window or path != root / name / "ckpt" / f"step_{step:08d}"
            or not (path / "recovery_average.pt").is_file()):
        return None
    metrics = holdout(path.parents[1])
    observed = [metrics[s] for s in stage.window if s <= step and s in metrics]
    if (len(observed) != sum(s <= step for s in stage.window)
            or sum(row["top1"] < plan["min_top1"] for row in observed) != 1
            or not all(plan["min_top1"] - TOP1_BAND <= row["top1"] <= 1.
                       and math.isfinite(row["loss"]) and 0 < row["loss"] <= plan["max_loss"]
                       for row in observed)):
        return None
    return path, step


def can_reopen(work, state, deadline, *, attempt=1):
    tail = work / (PRIMARY_DIRECTORY if attempt == 0 else DIRECTORY)
    decision = work / f"progressive_attempt_{attempt}.json"
    if (tail / "result.json").exists() or not decision.is_file():
        return False
    plan = read(work / "progressive_plan.json")
    result = read(decision)
    stage = Stage(**plan["stage"])
    frozen = (tail / "plan.json").is_file()
    if attempt == 1:
        stage = reserve_stage(stage, plan, False)
    else:
        reserve = work / "progressive_attempt_1.json"
        if not supports_primary(plan) or not reserve.is_file() or read(reserve)["passed"]:
            return False
    if plan.get("candidate_first") is not True or plan["deadline"] != deadline:
        return False
    selected = candidate_source(work, state, plan, stage, result, attempt)
    if selected is None or frozen:
        return selected is not None
    return (has_time(stage, deadline - time.time()) and (attempt != 0
            or shutil.disk_usage(work).free >= minimum_recovery_free(work.parents[1], plan, stage, selected[1])))


def has_time(stage, seconds):
    return seconds > .50 * (stage.end - stage.start) + 2 * 750 + CHECKPOINT_GRACE_SECONDS


def pending_rescue_space(root, work, state, original, stage, result, deadline, *, attempt):
    tail = work / (PRIMARY_DIRECTORY if attempt == 0 else DIRECTORY)
    if (tail / "result.json").is_file() or not has_time(stage, deadline - time.time()):
        return None
    selected = candidate_source(work, state, original, stage, result, attempt)
    if selected is None:
        return None
    source, step = selected
    minimum = minimum_recovery_free(root, original, stage, step)
    if shutil.disk_usage(root).free >= minimum:
        return None
    mask_net, net = verify_dose(original, state, stage, source, endpoint=step)
    return minimum if min(mask_net, net) >= stage.minimum_net else None


def freeze(root, work, state, original, stage, result, *, attempt=1):
    selected = candidate_source(work.parent, state, original, stage, result, attempt)
    if selected is None:
        return None
    source, step = selected
    verify_arm(root, original, stage, result["candidate"], moving=True)
    mask_net, net = verify_dose(original, state, stage, source, endpoint=step)
    if min(mask_net, net) < stage.minimum_net:
        return None
    if step == stage.end and (result["mask_net"], result["net"]) != (mask_net, net):
        raise ValueError("The rejected candidate differs from its verified signed dose")
    control = reference_checkpoint(root, original, stage, step)
    plan = {"variant": NEAR_MISS_TAIL_VARIANT, "work": original["work"], "parent": original["parent"],
            "cycle": original["cycle"], "deadline": original["deadline"], "total": original["total"],
            "max_loss": original["max_loss"], "min_top1": original["min_top1"], "net": net, "lr": stage.lr,
            "start": step, "end": step + STEPS, "sources": {"candidate": str(source), "control": str(control)}}
    frozen = work / "plan.json"
    registered = read(frozen) if frozen.is_file() else None
    if attempt == 0:
        plan.update(attempt=0, lr=stage.floor_lr, primary_sha256=recipe_digest(result))
        if registered is None or registered.get("skip_start_eval") is True:
            plan["skip_start_eval"] = True
    else:
        plan["reserve_sha256"] = recipe_digest(result)
    if supports_primary(original) and (registered is None or registered.get("stop_infeasible") is True):
        plan["stop_infeasible"] = True
    if registered is not None:
        if registered != plan:
            raise ValueError("The registered near-miss recovery changed on resume")
    else:
        work.mkdir(exist_ok=True)
        record(frozen, plan)
    return plan


def verify_prefix(root, state, original, stage, plan):
    path = Path(plan["sources"]["control"])
    run, step = path.parents[1], plan["start"]
    inputs = arm_inputs(original, stage, run.name, moving=False)
    inputs.update({"collector.enabled": False, "train.staged_endpoint": step if step < stage.end else None})
    if step < stage.end:
        inputs["train.early_holdout_every"] = None
    validate_training_inputs(run, inputs)
    steps = [s for s in stage.window if s <= step]
    metrics = holdout(run)
    verify_early_control_holdouts(metrics, stage, inputs["train.early_holdout_every"])
    if (complete_checkpoint(run, step).resolve() != path or verify_control_anchor(root, state, path) != step
            or not (path / "recovery_average.pt").is_file()
            or not observed_full_recovery(run, stage.average_from, steps, deterministic_holdout=True)
            or not all(s in metrics and math.isfinite(metrics[s]["top1"]) and math.isfinite(metrics[s]["loss"]) for s in steps)):
        raise ValueError("Near-miss reference differs from its original no-cut trajectory")
    moving = read(Path(plan["sources"]["candidate"]).parents[1] / "config.json")
    fixed = read(run / "config.json")
    if any(moving[key] != fixed[key] for key in ("seed", "data", "aug", "model", "optim")):
        raise ValueError("The near-miss prefix used different training settings")


def reference(root, work, state, original, stage, plan, compute):
    path = Path(plan["sources"]["control"])
    run, step = path.parents[1], plan["start"]
    if not path.exists():
        options = training_options(stage, original, cut=None)
        if step < stage.end:
            options.pop("checkpoint_every")
            options.pop("early_holdout_every", None)
            options.update(staged_endpoint=step, stop_at_stage=True)
        else:
            options["checkpoint_every"] = checkpoint_interval(original, stage, run.name, moving=False)
            if archival_control(original, stage, run.name, moving=False):
                options.pop("deterministic_recovery_holdout_start", None)
        options["timeout"] = timed_phase(work, compute, "prefix", .65 * (step - stage.start) + 360)
        tip = activity(work.parent, original, "near_miss_control_prefix", train, run.name, root, Path(original["source"]), None,
                       stage.start, stage.end - stage.start, lr=stage.lr, training_options=options,
                       before_launch=lambda: check_resources(root, minimum_free=MIN_FREE_FIXED))
        if tip != path:
            raise ValueError("The near-miss reference stopped at a different checkpoint")
    verify_prefix(root, state, original, stage, plan)


def run_rescue(root, work, state, original, stage, result, compute, *, attempt=1):
    work = work / (PRIMARY_DIRECTORY if attempt == 0 else DIRECTORY)
    if (work / "result.json").is_file():
        data = read(work / "result.json")
        return replay(root, work.parent, state, original, stage, result, attempt=attempt) if data["passed"] else None
    if not (work / "plan.json").is_file():
        selected = candidate_source(work.parent, state, original, stage, result, attempt)
        if (selected is None or not has_time(stage, compute.deadline - time.time())
                or shutil.disk_usage(root).free < minimum_recovery_free(root, original, stage, selected[1])):
            return None
    plan = freeze(root, work, state, original, stage, result, attempt=attempt)
    if plan is None:
        return None
    try:
        candidate = arm(root, work, plan, compute, "candidate")
        if candidate["passed"]:
            reference(root, work, state, original, stage, plan, compute)
            control = arm(root, work, plan, compute, "control")
            data = pair_result(plan, state, candidate, control)
        else:
            data = {"candidate": candidate, "passed": False}
    except (QualityStop, TrialTimeLimit) as error:
        data = {"passed": False, "reason": str(error)}
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        data = {"passed": False, "reason": str(error)}
    record(work / "result.json", data)
    return (plan, data) if data["passed"] else None


def replay(root, work, state, original, stage, result, *, attempt=1):
    work = work / (PRIMARY_DIRECTORY if attempt == 0 else DIRECTORY)
    if not (work / "plan.json").is_file():
        raise ValueError("Near-miss acceptance lacks a frozen recovery plan")
    plan = freeze(root, work, state, original, stage, result, attempt=attempt)
    if plan is None:
        raise ValueError("Near-miss acceptance lacks a qualifying candidate checkpoint")
    verify_prefix(root, state, original, stage, plan)
    candidate, control = [verify_tail(complete_checkpoint(root / tail_run(plan, role), plan["end"]).resolve(), plan, role)
                          for role in ("candidate", "control")]
    data = pair_result(plan, state, candidate, control)
    if not data["passed"] or data != read(work / "result.json"):
        raise ValueError("Near-miss acceptance disagrees with the verified fixed-mask pair")
    return plan, data
