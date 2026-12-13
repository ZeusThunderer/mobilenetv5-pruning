"""Extend both saved arms after a small early paired cross-entropy miss."""

import shutil
import time
from dataclasses import asdict
from pathlib import Path

from pruning_campaign import TrialTimeLimit
from pruning_compute import CHECKPOINT_GRACE_SECONDS
from pruning_pilot import complete_checkpoint
from pruning_progressive import (
    FIXED_CHECKPOINT_BYTES,
    MIN_FREE_FIXED,
    PAIRED_CE_WORK,
    QualityStop,
    Stage,
    comparison_control_key,
    read,
    recipe_digest,
    record,
    reserve_stage,
    verify_decision,
)
from pruning_progressive_tail import (
    PAIRED_CE_VARIANT,
    arm,
    pair_result,
    tail_run,
    verify_tail,
)
from pruning_sustained import matched_tail_end


def extension_steps(result, stage):
    if (result["passed"] or not result["candidate"]["passed"] or not result["control"].get("checkpoint")
            or min(result["mask_net"], result["net"]) < stage.minimum_net):
        return 0
    end = matched_tail_end(result.get("paired", []), stage.end)
    return 0 if end is None else end - stage.end


def extension_directory(original_work, attempt):
    return original_work / (f"{PAIRED_CE_WORK}_reserve" if attempt == 1 else PAIRED_CE_WORK)


def enough_for_extension(root, deadline, steps):
    # The control writer needs its normal headroom with one saved candidate tail present.
    free = MIN_FREE_FIXED + FIXED_CHECKPOINT_BYTES
    return deadline - time.time() > steps + 540 + CHECKPOINT_GRACE_SECONDS and shutil.disk_usage(root).free >= free


def can_start_extension(root, work, stage, result, deadline, *, attempt=0):
    if attempt == 0 and any((work / marker).exists() for marker in (
            "calibration_1_clock.json", "progressive_attempt_1.json", "progressive_rejected_rotation.json")):
        return False
    steps = extension_steps(result, stage)
    return bool(steps) and enough_for_extension(root, deadline, steps)


def can_reopen_reserve(original_work, state, deadline):
    work = extension_directory(original_work, 1)
    if (work / "result.json").is_file() or not (original_work / "progressive_attempt_1.json").is_file():
        return False
    plan = read(original_work / "progressive_plan.json")
    if (plan.get("continuous_compact_recovery") or plan.get("candidate_first") is not True or plan["parent"] != state["checkpoint"]
            or plan["cycle"] != state["cycle"] + 1 or plan["deadline"] != deadline):
        return False
    initial = read(original_work / "progressive_attempt_0.json")
    if initial["passed"] or initial["plan_sha256"] != recipe_digest(plan):
        return False
    stage = reserve_stage(Stage(**plan["stage"]), plan, initial["control"]["passed"])
    result = read(original_work / "progressive_attempt_1.json")
    steps = extension_steps(result, stage)
    return (bool(steps) and result["stage"] == asdict(stage) and result["plan_sha256"] == recipe_digest(plan)
            and all((Path(result[role]["checkpoint"]) / "recovery_average.pt").is_file() for role in ("candidate", "control"))
            and ((work / "plan.json").is_file() or enough_for_extension(original_work.parents[1], deadline, steps)))


def freeze(root, work, state, original, stage, result, *, attempt=0):
    steps = extension_steps(result, stage)
    if (not steps or result["plan_sha256"] != recipe_digest(original)
            or result["stage"] != asdict(stage) or original["parent"] != state["checkpoint"]):
        raise ValueError("The paired CE continuation does not match the rejected comparison")
    control_key = comparison_control_key(original, stage, stage.end)
    receipts = {"candidate": work.parent / f"progressive_candidate_{attempt}.json",
                "control": work.parent / f"progressive_control_{control_key}.json"}
    if (any(read(path) != result[role] for role, path in receipts.items())
            or verify_decision(root, original, state, stage, result["candidate"], result["control"]) != result):
        raise ValueError("The original paired CE comparison failed evidence replay")
    sources = {role: result[role]["checkpoint"] for role in receipts}
    if any(not (Path(checkpoint) / "recovery_average.pt").is_file() for checkpoint in sources.values()):
        raise ValueError("The paired CE continuation requires both original averaged checkpoints")
    plan = {"variant": PAIRED_CE_VARIANT, "work": original["work"], "parent": original["parent"],
            "cycle": original["cycle"], "deadline": original["deadline"], "total": original["total"],
            "max_loss": original["max_loss"], "min_top1": original["min_top1"], "net": result["net"],
            "minimum_net": stage.minimum_net, "lr": stage.floor_lr, "start": stage.end, "end": stage.end + steps,
            "sources": sources,
            "comparison_sha256": recipe_digest(result), "prefix": {
                role: {"start": stage.window[0], "holdout": result[role]["window"]}
                for role in sources
            }}
    if attempt == 1:
        plan["attempt"] = 1
    frozen = work / "plan.json"
    registered = read(frozen) if frozen.is_file() else None
    if "training_crop_scale" in original:
        plan["training_crop_scale"] = original["training_crop_scale"]
    for key in ("training_seed", "grad_accum_steps"):
        if key in original and (registered is None or key in registered):
            plan[key] = original[key]
    if registered is not None:
        if registered != plan:
            raise ValueError("The saved paired CE continuation changed on resume")
    else:
        work.mkdir(exist_ok=True)
        record(frozen, plan)
    return plan


def retire_rejected_tails(root, work, state, original, result, outcome, attempt):
    """Free a terminal extension's output slots while retaining its paired evidence."""
    frozen = work / "plan.json"
    if (outcome.get("passed") is not False or "plan_sha256" not in outcome or not frozen.is_file()
            or (work.parent.parent / "accepted.json").exists()):
        return
    plan = read(frozen)
    sources = {role: result[role]["checkpoint"] for role in ("candidate", "control")}
    if (outcome["plan_sha256"] != recipe_digest(plan) or plan.get("comparison_sha256") != recipe_digest(result)
            or result["plan_sha256"] != recipe_digest(original) or plan.get("sources") != sources
            or plan.get("variant") != PAIRED_CE_VARIANT or plan.get("attempt", 0) != attempt
            or any(plan.get(key) != original[key] for key in ("cycle", "work", "parent", "deadline"))
            or plan["cycle"] != state["cycle"] + 1 or plan["parent"] != state["checkpoint"] or work.resolve() != work):
        raise ValueError("The rejected paired CE tails differ from their registered comparison")
    protected = {Path(path).parent.resolve() for path in (*sources.values(), state["checkpoint"])}
    for role, source in sources.items():
        run = root / tail_run(plan, role)
        directory = run / "ckpt"
        if not directory.is_dir() or directory.resolve() != directory or directory in protected:
            continue
        config = read(run / "config.json")
        if (config.get("init", {}).get("ckpt") != source or config.get("prune", {}).get("enabled") is not False
                or config.get("defrost", {}).get("enabled") is not False):
            raise ValueError("The rejected paired CE checkpoint is outside its registered fixed-mask tail")
        shutil.rmtree(directory)
        print(f"Rotated the rejected paired CE {role} checkpoint at {run}", flush=True)


def run_extension(root, original_work, state, original, stage, result, compute, *, attempt=0):
    steps = extension_steps(result, stage)
    if not steps:
        return None
    work = extension_directory(original_work, attempt)
    if (work / "result.json").is_file():
        outcome = read(work / "result.json")
        if outcome["passed"]:
            return replay(root, original_work, state, original, stage, result, attempt=attempt)
        retire_rejected_tails(root, work, state, original, result, outcome, attempt)
        return None
    if not (work / "plan.json").is_file() and not can_start_extension(root, original_work, stage, result, compute.deadline,
                                                                      attempt=attempt):
        return None
    plan = freeze(root, work, state, original, stage, result, attempt=attempt)
    try:
        candidate = arm(root, work, plan, compute, "candidate")
        if candidate["passed"]:
            control = arm(root, work, plan, compute, "control")
            outcome = pair_result(plan, state, candidate, control)
        else:
            outcome = {"candidate": candidate, "passed": False}
    except (QualityStop, TrialTimeLimit) as error:
        outcome = {"passed": False, "reason": str(error)}
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        outcome = {"passed": False, "reason": str(error)}
    if not outcome["passed"]:
        outcome = {**outcome, "plan_sha256": recipe_digest(plan)}
    record(work / "result.json", outcome)
    if not outcome["passed"]:
        retire_rejected_tails(root, work, state, original, result, outcome, attempt)
    return (plan, outcome) if outcome["passed"] else None


def replay(root, original_work, state, original, stage, result, *, attempt=0):
    work = extension_directory(original_work, attempt)
    if not (work / "plan.json").is_file():
        raise ValueError("Paired CE acceptance lacks a frozen continuation")
    plan = freeze(root, work, state, original, stage, result, attempt=attempt)
    candidate, control = [verify_tail(complete_checkpoint(root / tail_run(plan, role), plan["end"]).resolve(), plan, role)
                          for role in ("candidate", "control")]
    outcome = pair_result(plan, state, candidate, control)
    if not outcome["passed"] or outcome != read(work / "result.json"):
        raise ValueError("Paired CE acceptance disagrees with the verified fixed-mask comparison")
    return plan, outcome
