"""Replay the fixed-mask headroom probe before using its checkpoint for pruning."""

import math
from dataclasses import asdict
from pathlib import Path

from fast_pruning import verify_control_anchor
from pruning_bounded import observed_full_recovery
from pruning_campaign import validate_training_inputs
from pruning_pilot import complete_checkpoint, holdout, same_checkpoint_masks
from pruning_progressive import (
    SKIPPED_CONTROL,
    Stage,
    arm_name,
    progressive_gate,
    read,
    recipe_digest,
    retry_stage,
    verify_arm,
)

from sparsify.train.recovery import RECOVERY_INTERVAL, recovery_window_passes

MIN_TOP1 = .837
MAX_CE = .631
SPAN = 3 * RECOVERY_INTERVAL


def _rotated_rejection(run, registration, stage, receipt):
    validate_training_inputs(run, {"init.ckpt": registration["source"], "prune.enabled": True, "defrost.enabled": True,
                                   "optim.lr": stage.lr, "optim.schedule": "linear_tail_recovery",
                                   "train.steps": stage.end - stage.start,
                                   "train.moving_recovery_average_start": stage.average_from})
    metrics = holdout(run)
    early = receipt.get("infeasible_at")
    steps = stage.window if early is None else [step for step in stage.window if step <= early]
    if early is None:
        missed = ([metrics.get(step) for step in steps] == receipt.get("window")
                  and not recovery_window_passes(metrics, stage.end, registration["max_loss"], registration["min_top1"]))
    else:
        if not registration.get("stop_infeasible") or early not in stage.window[:-1]:
            raise ValueError("The rotated candidate reports an unregistered early stop")
        decision = progressive_gate(stage, registration).decision(metrics, stage.start, early, RECOVERY_INTERVAL)
        missed = bool(decision and decision.get("infeasible_step") in steps)
    if not missed or not observed_full_recovery(run, stage.average_from, steps, moving=True, deterministic_holdout=True):
        raise ValueError("The rotated candidate differs from its measured absolute rejection")


def _rejections(root, work, registration, stage):
    plan_sha = recipe_digest(registration)
    decisions = []
    for attempt, recipe in enumerate((stage, retry_stage(stage, False, candidate_first=True))):
        result = read(work / f"progressive_attempt_{attempt}.json")
        receipt = read(work / f"progressive_candidate_{attempt}.json")
        name = arm_name(root, registration, f"candidate_{attempt}", moving=True)
        step = receipt.get("infeasible_at", recipe.end)
        tip = root / name / "ckpt" / f"step_{step:08d}"
        identity = {"plan_sha256": plan_sha, "stage": asdict(recipe)}
        if (result.get("passed") is not False or receipt.get("passed") is not False
                or result.get("candidate") != receipt or result.get("control") != SKIPPED_CONTROL or result.get("paired") != []
                or any(result.get(key) != value or receipt.get(key) != value for key, value in identity.items())
                or receipt.get("run") != name or receipt.get("checkpoint") != str(tip) or tip.resolve() != tip):
            raise ValueError("Headroom probe requires both registered absolute rejections")
        digest = recipe_digest(result)
        rotation = work / "progressive_rejected_rotation.json"
        if attempt == 0 and rotation.is_file():
            if read(rotation) != {"result_sha256": digest, "checkpoint": str(tip)}:
                raise ValueError("The first rejected checkpoint differs from its rotation witness")
            if not tip.exists():
                _rotated_rejection(root / name, registration, recipe, receipt)
                decisions.append(digest)
                continue
        verify_arm(root, registration, recipe, receipt, moving=True)
        decisions.append(digest)
    return decisions


def _verify_headroom(root, state, deadline):
    root = Path(root).resolve()
    cycle = state["cycle"] + 1
    work = root / f"cycle_{cycle:03d}" / "progressive_v2"
    registration = read(work / "progressive_plan.json")
    if (registration.get("work") != "progressive_v2" or registration.get("candidate_first") is not True
            or registration.get("cycle") != cycle or registration.get("parent") != state["checkpoint"]
            or type(deadline) not in (int, float) or not math.isfinite(deadline) or registration.get("deadline") != deadline):
        raise ValueError("Headroom probe does not belong to the registered v2 parent and deadline")
    stage = Stage(**registration["stage"])
    name = f"fast_c{cycle:03d}_progressive_control_{stage.control_key}"
    run = root / name
    source = complete_checkpoint(run, stage.end).resolve()
    metrics = holdout(run)
    previous_window = [metrics[step] for step in stage.window]
    reference = {"run": name, "checkpoint": str(source), "window": previous_window,
                 "passed": recovery_window_passes(metrics, stage.end, registration["max_loss"], registration["min_top1"])}
    _, reference_config = verify_arm(root, registration, stage, reference, moving=False)

    start, end = stage.end, stage.end + SPAN
    probe = work / "headroom"
    plan = {"progressive_plan_sha256": recipe_digest(registration), "parent": state["checkpoint"],
            "source": str(source), "start": start, "end": end, "lr": stage.lr, "deadline": deadline,
            "previous_window": previous_window, "min_top1": MIN_TOP1, "max_ce": MAX_CE,
            "rejections": _rejections(root, work, registration, stage)}
    if read(probe / "plan.json") != plan:
        raise ValueError("The headroom plan differs from its registered source and rejections")

    run = root / f"fast_c{cycle:03d}_progressive_v2_control_headroom"
    tip = complete_checkpoint(run, end)
    inputs = {key: reference_config[key] for key in ("seed", "data", "aug", "model")}
    inputs.update({f"optim.{key}": value for key, value in reference_config["optim"].items()
                   if key not in ("schedule", "min_lr_ratio", "recovery_start_step", "recovery_decay_steps")})
    inputs.update({"init.ckpt": str(source), "init.damage": None, "init.selection": None,
                   "init.saved_mask_repair": None, "init.saved_mask_repair_sha256": None,
                   "prune.enabled": False, "defrost.enabled": False, "collector.enabled": False,
                   "optim.schedule": "constant", "optim.averaged_recovery_lr": None,
                   "train.steps": SPAN, "train.eval_every": RECOVERY_INTERVAL, "train.eval_relative": True,
                   "train.recovery_weight_average_every": RECOVERY_INTERVAL,
                   "train.averaged_recovery_margin_weight": None, "train.label_smoothing_switch": None,
                   "train.full_resolution_after": None})
    validate_training_inputs(run, inputs)
    steps = range(start + RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL)
    if (tip.resolve() != tip or not (tip / "recovery_average.pt").is_file() or not same_checkpoint_masks(source, tip)
            or verify_control_anchor(root, state, tip) != end
            or not observed_full_recovery(run, start, steps, deterministic_holdout=True)):
        raise ValueError("The headroom checkpoint differs from its fixed-mask recovery schedule")
    metrics = holdout(run)
    window = [metrics[step] for step in steps]
    path = probe / "result.json"
    result = read(path)
    passed = all(row["top1"] >= MIN_TOP1 for row in window) and window[-1]["loss"] <= MAX_CE
    if (not all(0 <= row["top1"] <= 1 and 0 < row["loss"] < math.inf and 0 < row["t"] < deadline for row in window)
            or path.stat().st_ctime_ns / 1e9 >= deadline or result.get("passed") is not passed
            or result != {"plan_sha256": recipe_digest(plan), "checkpoint": str(tip), "window": window, "passed": passed}):
        raise ValueError("The headroom result does not match its deterministic window before the cutoff")
    return {**result, "source": str(source), "previous_window": previous_window, "receipt_sha256": recipe_digest(result)}


def verify_headroom_probe(root, state, deadline) -> dict:
    """Verify the complete probe, including outcomes below the headroom threshold."""
    try:
        return _verify_headroom(root, state, deadline)
    except RuntimeError as error:
        raise ValueError(f"Invalid headroom evidence: {error}") from error


def verify_headroom(root, state, deadline) -> dict:
    """Return the qualified warm source and its receipt identity without advancing the cursor."""
    result = verify_headroom_probe(root, state, deadline)
    if not result["passed"]:
        raise ValueError("The headroom result does not match a qualifying deterministic window before the cutoff")
    return {key: result[key] for key in ("checkpoint", "receipt_sha256")}
