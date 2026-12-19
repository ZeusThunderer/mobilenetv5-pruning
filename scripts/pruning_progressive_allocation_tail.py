"""Bounded fixed-mask recovery after a narrow miss on the capped allocation pair."""

import math
from dataclasses import asdict
from pathlib import Path

from fast_pruning import QualityStop
from pruning_campaign import TrialTimeLimit, check_resources
from pruning_pilot import complete_checkpoint
from pruning_progressive import (
    COMMIT,
    FIXED_CHECKPOINT_BYTES,
    MIN_FREE_FIXED,
    SKIPPED_CONTROL,
    arm_name,
    checkpoint_credit,
    read,
    recipe_digest,
    verify_arm,
    verify_dose,
)
from pruning_progressive_reanchor import _frozen
from pruning_progressive_rescue import (
    TOP1_BAND,
    has_time,
    reference,
    reference_checkpoint,
    verify_prefix,
)
from pruning_progressive_tail import (
    NEAR_MISS_TAIL_VARIANT,
    STEPS,
    arm,
    pair_result,
    tail_run,
    verify_tail,
)

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import RECOVERY_INTERVAL

DIRECTORY = "allocation_tail"
LOW_DROPOUT = "allocation_low_dropout"


def _before_cutoff(row, deadline):
    return row.get("evaluator") == DETERMINISTIC_HOLDOUT and 0 < row.get("t", math.inf) < deadline


def _expected(root, work, state, allocation_plan, stage, decision):
    from pruning_progressive_allocation import STAGE2_CAP

    allocation = work / "allocation"
    status_path = allocation / "result.json"
    candidate = decision["candidate"]
    if (not status_path.is_file() or decision.get("passed") is not False or candidate.get("passed") is not False
            or decision["control"] != SKIPPED_CONTROL or not candidate.get("checkpoint") or "infeasible_at" in candidate):
        return None
    outcome = read(status_path)
    digest, plan_digest = recipe_digest(decision), recipe_digest(allocation_plan)
    candidate_name = arm_name(root, allocation_plan, "candidate_allocation", moving=True)
    source = root / candidate_name / "ckpt" / f"step_{stage.end:08d}"
    deadline = allocation_plan["deadline"]
    paths = (status_path, allocation / "plan.json", allocation / "progressive_attempt_allocation.json",
             allocation / "progressive_candidate_allocation.json")
    if (work.resolve() != work or allocation.resolve() != allocation or (work / DIRECTORY).resolve() != work / DIRECTORY
            or work != root / f"cycle_{state['cycle'] + 1:03d}" / allocation_plan["work"]
            or allocation_plan["cycle"] != state["cycle"] + 1 or allocation_plan["stage"] != asdict(stage)
            or not allocation_plan["source"] == allocation_plan["parent"] == state["checkpoint"] or stage.start != state["step"]
            or allocation_plan.get("candidate_first") is not True or allocation_plan.get("live_stage2_cut_fraction") != STAGE2_CAP
            or candidate["run"] != candidate_name or candidate["checkpoint"] != str(source) or source.resolve() != source
            or outcome.get("passed") is not False or outcome.get("retry_plan_sha256") != plan_digest
            or outcome.get("decision_sha256") != digest or decision["plan_sha256"] != plan_digest
            or decision["stage"] != asdict(stage) or candidate["plan_sha256"] != plan_digest or candidate["stage"] != asdict(stage)
            or read(paths[1]) != allocation_plan or read(paths[2]) != decision or read(paths[3]) != candidate
            or any(path.stat().st_ctime_ns / 1e9 >= deadline for path in paths)):
        raise ValueError("The allocation continuation differs from its frozen capped rejection")

    window = candidate.get("window", [])
    threshold, max_loss = allocation_plan["min_top1"], allocation_plan["max_loss"]
    if ([row.get("step") for row in window] != stage.window
            or not all(_before_cutoff(row, deadline) and threshold - TOP1_BAND <= row["top1"] <= 1
                       and 0 < row["loss"] <= max_loss for row in window)
            or sum(row["top1"] < threshold for row in window) != 1):
        return None
    return {"variant": NEAR_MISS_TAIL_VARIANT, "attempt": "allocation", "work": allocation_plan["work"],
            "cycle": allocation_plan["cycle"], "parent": allocation_plan["parent"], "deadline": deadline,
            "start": stage.end, "end": stage.end + STEPS, "lr": stage.floor_lr, "max_loss": max_loss, "min_top1": threshold,
            "total": allocation_plan["total"], "net": decision["net"], "minimum_net": stage.minimum_net,
            "sources": {"candidate": str(source), "control": str(reference_checkpoint(root, allocation_plan, stage, stage.end))},
            "allocation_plan_sha256": plan_digest, "allocation_decision_sha256": digest,
            "allocation_rejection_sha256": recipe_digest(outcome), "skip_start_eval": True, "stop_infeasible": True}


def _registered(root, work, state, allocation_plan, stage, decision):
    trial = work / DIRECTORY
    plan = _expected(root, work, state, allocation_plan, stage, decision)
    primary = trial / "result.json"
    if plan is not None and primary.is_file() and read(primary)["passed"] is not True:
        plan = _lower_dropout_plan(root, trial, plan, decision)
        trial = work / LOW_DROPOUT
    path = trial / "plan.json"
    if path.is_file():
        if plan is None or trial.resolve() != trial or path.stat().st_ctime_ns / 1e9 >= allocation_plan["deadline"]:
            raise ValueError("The frozen allocation continuation lost its evidence or cutoff")
        _frozen(path, plan)
    elif plan is not None:
        runs = [root / tail_run(plan, role) for role in ("candidate", "control")]
        if (trial.is_symlink() or trial.exists() and (not trial.is_dir() or any(trial.iterdir()))
                or any(run.exists() or run.is_symlink() for run in runs)):
            raise ValueError("The allocation continuation conflicts with an existing run or receipt")
    return trial, plan


def _lower_dropout_plan(root, trial, plan, decision):
    """Reduce training dropout only after a measured accuracy-only failure."""
    outcome_path = trial / "result.json"
    outcome = read(outcome_path)
    candidate = outcome.get("candidate", {})
    window = candidate.get("window", [])
    first = plan["start"] + RECOVERY_INTERVAL
    if (outcome != {"candidate": candidate, "passed": False} or candidate.get("passed") is not False
            or candidate.get("infeasible_at") != first or len(window) != 1 or window[0].get("step") != first):
        return None
    row = window[0]
    if (not _before_cutoff(row, plan["deadline"]) or not plan["min_top1"] - .0025 <= row["top1"] < plan["min_top1"]
            or not 0 < row["loss"] <= min(plan["max_loss"], decision["candidate"]["window"][-1]["loss"] + .0025)):
        return None
    path = trial / "plan.json"
    if (not path.is_file() or any(p.stat().st_ctime_ns / 1e9 >= plan["deadline"] for p in (path, outcome_path))
            or read(path) != plan or _saved_arm(root, trial, plan, "candidate") != candidate):
        raise ValueError("The lower-dropout continuation lacks its verified prior recovery failure")
    return {**plan, "attempt": LOW_DROPOUT, "model_drop_rate": .1,
            "rejected_allocation_tail_sha256": recipe_digest(outcome)}


def _verify_source(root, state, allocation_plan, stage, decision):
    source = Path(decision["candidate"]["checkpoint"])
    if not (source / "recovery_average.pt").is_file():
        raise ValueError("The rejected capped checkpoint lacks its final recovery average")
    verify_arm(root, allocation_plan, stage, decision["candidate"], moving=True)
    dose = verify_dose(allocation_plan, state, stage, source)
    if dose != (decision["mask_net"], decision["net"]) or min(dose) < stage.minimum_net:
        raise ValueError("The rejected capped checkpoint differs from its verified signed dose")


def _saved_arm(root, trial, plan, role):
    path = trial / f"{role}.json"
    expected = read(path)
    step = expected.get("infeasible_at", plan["end"])
    tip = complete_checkpoint(root / tail_run(plan, role), step).resolve()
    if (expected.get("checkpoint") != str(tip) or path.stat().st_ctime_ns / 1e9 >= plan["deadline"]
            or not all(_before_cutoff(row, plan["deadline"]) for row in expected.get("window", []))
            or verify_tail(tip, plan, role) != expected):
        raise ValueError(f"The saved allocation {role} continuation differs from its checkpoint or cutoff")
    return expected


def can_allocation_tail(root, work, state, allocation_plan, stage, decision, remaining):
    if remaining <= 0 or any((work.parent / name).exists() for name in ("accepted.json", COMMIT)):
        return False
    trial, plan = _registered(root, work, state, allocation_plan, stage, decision)
    result = trial / "result.json"
    if result.is_file() and read(result)["passed"] is not True:
        return False
    return plan is not None and ((trial / "plan.json").is_file() or has_time(stage, remaining))


def replay_allocation_tail(root, work, state, allocation_plan, stage, decision):
    trial, plan = _registered(root, work, state, allocation_plan, stage, decision)
    return _replay(root, trial, state, allocation_plan, stage, decision, plan)


def _replay(root, trial, state, allocation_plan, stage, decision, plan):
    path = trial / "result.json"
    if plan is None or not path.is_file() or path.stat().st_ctime_ns / 1e9 >= plan["deadline"]:
        raise ValueError("The allocation continuation has no verified result before the cutoff")
    if read(path)["passed"] is not True:
        return None
    _verify_source(root, state, allocation_plan, stage, decision)
    verify_prefix(root, state, allocation_plan, stage, plan)
    candidate, control = (_saved_arm(root, trial, plan, role) for role in ("candidate", "control"))
    result = pair_result(plan, state, candidate, control)
    if result["passed"] is not True or result != read(path):
        raise ValueError("The published allocation continuation differs from its verified fixed-mask pair")
    return plan, result


def _measure_arm(root, trial, plan, compute, role):
    path = trial / f"{role}.json"
    if path.is_file():
        return _saved_arm(root, trial, plan, role)
    measured = arm(root, trial, plan, compute, role)
    if not all(_before_cutoff(row, plan["deadline"]) for row in measured["window"]):
        raise ValueError(f"The allocation {role} continuation missed its deterministic cutoff")
    _frozen(path, measured, create=True)
    return measured


def run_allocation_tail(root, work, state, allocation_plan, stage, decision, compute):
    for _ in range(2):
        trial, plan = _registered(root, work, state, allocation_plan, stage, decision)
        if plan is None or plan["deadline"] != compute.deadline:
            return None
        if (trial / "result.json").is_file():
            return _replay(root, trial, state, allocation_plan, stage, decision, plan)
        if not (trial / "plan.json").is_file() and not has_time(stage, compute.remaining_seconds):
            return None
        result = _run_tail(root, trial, state, allocation_plan, stage, decision, compute, plan)
        if result is not None or trial.name == LOW_DROPOUT:
            return result
    return None


def _run_tail(root, trial, state, allocation_plan, stage, decision, compute, plan):
    _verify_source(root, state, allocation_plan, stage, decision)
    trial.mkdir(exist_ok=True)
    _frozen(trial / "plan.json", plan, create=True)
    try:
        candidate = _measure_arm(root, trial, plan, compute, "candidate")
        if candidate["passed"]:
            prefix = Path(plan["sources"]["control"])
            if not prefix.is_dir():
                credit = checkpoint_credit(prefix.parents[1], FIXED_CHECKPOINT_BYTES)
                check_resources(root, minimum_free=MIN_FREE_FIXED + FIXED_CHECKPOINT_BYTES - credit)
            # The reference helper already reports activity from the outer progressive workspace.
            reference_plan = {key: value for key, value in allocation_plan.items() if key != "rejected_lower_rate_sha256"}
            reference(root, trial, state, reference_plan, stage, plan, compute)
            control = _measure_arm(root, trial, plan, compute, "control")
            result = pair_result(plan, state, candidate, control)
        else:
            result = {"candidate": candidate, "passed": False}
    except (QualityStop, TrialTimeLimit) as error:
        result = {"passed": False, "reason": str(error)}
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        result = {"passed": False, "reason": str(error)}
    _frozen(trial / "result.json", result, create=True)
    return (plan, result) if result["passed"] else None
