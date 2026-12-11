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
    MIN_FREE,
    PAIRED_CE_WORK,
    QualityStop,
    read,
    recipe_digest,
    record,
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


def freeze(root, work, state, original, stage, result):
    steps = extension_steps(result, stage)
    if (not steps or result["plan_sha256"] != recipe_digest(original)
            or result["stage"] != asdict(stage) or original["parent"] != state["checkpoint"]):
        raise ValueError("The paired CE continuation does not match the rejected primary comparison")
    receipts = {"candidate": work.parent / "progressive_candidate_0.json",
                "control": work.parent / f"progressive_control_{stage.control_key}.json"}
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
    frozen = work / "plan.json"
    if frozen.is_file():
        if read(frozen) != plan:
            raise ValueError("The saved paired CE continuation changed on resume")
    else:
        work.mkdir(exist_ok=True)
        record(frozen, plan)
    return plan


def run_extension(root, original_work, state, original, stage, result, compute):
    steps = extension_steps(result, stage)
    if not steps:
        return None
    work = original_work / PAIRED_CE_WORK
    if (work / "result.json").is_file():
        if read(work / "result.json")["passed"]:
            return replay(root, original_work, state, original, stage, result)
        return None
    if not (work / "plan.json").is_file() and ((original_work / "calibration_1_clock.json").exists()
            or (original_work / "progressive_attempt_1.json").exists()
            or (original_work / "progressive_rejected_rotation.json").exists()
            or compute.deadline - time.time() <= steps + 540 + CHECKPOINT_GRACE_SECONDS
            or shutil.disk_usage(root).free < MIN_FREE + 2 * FIXED_CHECKPOINT_BYTES):
        return None
    plan = freeze(root, work, state, original, stage, result)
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
    record(work / "result.json", outcome)
    return (plan, outcome) if outcome["passed"] else None


def replay(root, original_work, state, original, stage, result):
    work = original_work / PAIRED_CE_WORK
    if not (work / "plan.json").is_file():
        raise ValueError("Paired CE acceptance lacks a frozen continuation")
    plan = freeze(root, work, state, original, stage, result)
    candidate, control = [verify_tail(complete_checkpoint(root / tail_run(plan, role), plan["end"]).resolve(), plan, role)
                          for role in ("candidate", "control")]
    outcome = pair_result(plan, state, candidate, control)
    if not outcome["passed"] or outcome != read(work / "result.json"):
        raise ValueError("Paired CE acceptance disagrees with the verified fixed-mask comparison")
    return plan, outcome
