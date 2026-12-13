"""Replay a shorter protected schedule after two measured rejections."""

import time
from dataclasses import asdict, replace
from pathlib import Path

from pruning_campaign import complete_metric_lines
from pruning_progressive import (
    PROGRESSIVE_WORK,
    RECOVERY_INTERVAL,
    RISK_CAP,
    SIGNED_BUDGET,
    SKIPPED_CONTROL,
    SKIPPED_STAGE2_CONTROL,
    STAGE3_PREFIX,
    STAGE3_WIDTH_RESERVES,
    STAGE3_WIDTHS,
    Stage,
    arm_name,
    comparison_control_key,
    measured_rejection,
    protected_pruning_policy,
    read,
    recipe_digest,
    reserve_stage,
    run_attempt,
    stage_budget_seconds,
    verify_decision,
    verify_incumbent_rejection,
)
from pruning_progressive_opening import PARENT_FIELDS, _finish
from pruning_progressive_reanchor import _paired_result
from pruning_progressive_rescue import timely_receipt
from pruning_progressive_rescue_ema import _frozen

ATTEMPT = "protected_width_fallback"
REASON = "progressive_protected_width_fallback_pair"


def uses_archived_opening(run, pack, digest):
    try:
        config = read(run / "config.json")["prune"]
        rows = complete_metric_lines((run / "metrics.jsonl").read_bytes())
        first = next((row for _, row in rows if row["kind"] == "prune"), {})
        return (config.get("bounded_pack") == str(pack) and config.get("bounded_digest") == digest
                and first.get("first_mask_sha256") == digest)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def protected_fallback_plan(work, state, original):
    """Derive a single shorter trial and bind its failed arms and archived opening."""
    namespace = original.get("work")
    if (namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]) or original.get("stage3_only") is not True
            or original.get("candidate_first") is not True or original.get("continuous_compact_recovery") is not True
            or original.get("decision_holdout_only") is not True or original.get("stop_infeasible") is not True
            or original.get("continue_feasible_window") is not True
            or original.get("control_strict_window_only") is not True or "control_source_holdout_sha256" not in original
            or original.get("early_control_holdout_every") != 2 * RECOVERY_INTERVAL
            or original["source"] != original["parent"] or original["parent"] != state["checkpoint"]
            or original["cycle"] != state["cycle"] + 1):
        return None

    deadline = original["deadline"]
    primary = Stage(**original["stage"])
    if primary.start != state["step"] or primary.cuts not in STAGE3_WIDTHS[1:] or primary.lr != primary.floor_lr:
        return None
    files = [work / f"progressive_attempt_{attempt}.json" for attempt in (0, 1)]
    if not all(timely_receipt(path, deadline) for path in files):
        return None
    opening, reserve = map(read, files)
    incumbent = reserve_stage(primary, original, opening["control"]["passed"])
    original_digest = recipe_digest(original)
    for rejected, stage in ((opening, primary), (reserve, incumbent)):
        if (rejected["passed"] is not False or rejected["plan_sha256"] != original_digest
                or rejected["stage"] != asdict(stage) or not measured_rejection(rejected)):
            return None
    if incumbent.cuts not in STAGE3_WIDTHS[1:] or incumbent.lr != incumbent.floor_lr:
        return None
    stage = replace(incumbent, cuts=STAGE3_WIDTH_RESERVES[incumbent.cuts])

    label = "calibration_0" if original.get("shared_reserve_calibration") is True else "calibration_1"
    pack_path = work / label / "calibration.pt"
    manifest_path = pack_path.with_suffix(".json")
    if not all(timely_receipt(path, deadline) and path.resolve() == path for path in (pack_path, manifest_path)):
        return None
    manifest = read(manifest_path)
    policy = protected_pruning_policy(original)
    first = manifest["initial_cut"]
    if (manifest["source"] != original["parent"] or manifest["target"] != stage.target
            or (manifest["budget"], manifest["risk_cap"]) != (SIGNED_BUDGET, RISK_CAP)
            or manifest["layer_prefix"] != STAGE3_PREFIX
            or manifest.get("training_crop_scale") != policy.get("training_crop_scale")
            or any(manifest.get(key) != policy[key] for key in ("exclude_groups", "pruning_config"))
            or manifest["training_images"] != 8000 or manifest["training_screen"]["images"] != 1024
            or first["pos_n"] != stage.target or first["neg_n"] != 0 or not 0 < first["pos_sum"] <= SIGNED_BUDGET):
        return None
    root = work.parents[1]
    name = arm_name(root, original, "candidate_1", moving=True)
    if reserve["candidate"].get("run") != name or not uses_archived_opening(root / name, pack_path, manifest["sha256"]):
        return None

    plan = {key: original[key] for key in PARENT_FIELDS if key in original}
    plan.update(policy, stage=asdict(stage), candidate_first=True, decision_holdout_only=True,
                continuous_compact_recovery=True, stop_infeasible=True, continue_feasible_window=True,
                control_strict_window_only=True, retire_expired_collector=True, fallback_calibration=label,
                reused_fallback_calibration_sha256=recipe_digest(manifest),
                fallback_calibration_has_stage2="stage2_live_layout_layers" in manifest,
                protected_width_fallback_sha256=recipe_digest((original_digest, opening, reserve)))
    return plan, stage, (primary, opening), (incumbent, reserve)


def protected_width_review(state):
    return state["cycle"] + 3


def can_reopen_protected_fallback(work, state, original, deadline, *, enabled):
    directory = work / ATTEMPT
    terminal = directory / "result.json"
    if (not enabled and not (directory / "plan.json").is_file()
            or deadline is None or deadline != original.get("deadline") or deadline <= time.time()
            or terminal.is_file() and read(terminal)["passed"] is not True):
        return False
    proposal = protected_fallback_plan(work, state, original)
    return proposal is not None and ((directory / "plan.json").is_file()
                                     or deadline - time.time() > stage_budget_seconds(proposal[1]))


def verify_failed_protected_pair(root, work, state, original, primary, incumbent):
    verify_incumbent_rejection(root, work, original, state, *primary)
    stage, result = incumbent
    candidate, control = result["candidate"], result["control"]
    control_key = comparison_control_key(original, stage, result["endpoint"])
    if (candidate != read(work / "progressive_candidate_1.json")
            or control not in (SKIPPED_CONTROL, SKIPPED_STAGE2_CONTROL)
            and control != read(work / f"progressive_control_{control_key}.json")
            or verify_decision(root, original, state, stage, candidate, control) != result):
        raise ValueError("The protected fallback lost its measured reserve rejection")


def verify_fallback_opening(work, plan, candidate):
    if not candidate.get("checkpoint"):
        return
    pack_path = work / plan["fallback_calibration"] / "calibration.pt"
    manifest = read(pack_path.with_suffix(".json"))
    run = Path(candidate["checkpoint"]).parents[1]
    config = read(run / "config.json")["prune"]
    if (recipe_digest(manifest) != plan["reused_fallback_calibration_sha256"]
            or config.get("enable_stage2_live", False) is not False or not uses_archived_opening(run, pack_path, manifest["sha256"])):
        raise ValueError("The protected fallback lost its archived positive opening")


def replay_protected_fallback(root, work, state, original):
    proposal = protected_fallback_plan(work, state, original)
    directory = work / ATTEMPT
    if proposal is None:
        raise ValueError("The protected fallback lacks its two measured rejections")
    plan, stage, primary, incumbent = proposal
    _frozen(directory / "plan.json", plan, plan["deadline"])
    verify_failed_protected_pair(root, work, state, original, primary, incumbent)
    decision_path = work / f"progressive_attempt_{ATTEMPT}.json"
    if not timely_receipt(decision_path, plan["deadline"]):
        raise ValueError("The protected fallback lacks its committed comparison")
    decision = _paired_result(root, work, state, plan, stage, read(decision_path), attempt=ATTEMPT)
    verify_fallback_opening(work, plan, decision["candidate"])
    return _finish(directory, plan, stage, decision)


def run_protected_fallback(root, work, state, original, compute, *, enabled):
    directory = work / ATTEMPT
    terminal = directory / "result.json"
    if not can_reopen_protected_fallback(work, state, original, compute.deadline, enabled=enabled):
        return None
    if terminal.is_file():
        return replay_protected_fallback(root, work, state, original)
    proposal = protected_fallback_plan(work, state, original)
    if proposal is None:
        return None
    plan, stage, primary, incumbent = proposal
    frozen = directory / "plan.json"
    if not frozen.is_file() and compute.remaining_seconds <= stage_budget_seconds(stage):
        return None
    verify_failed_protected_pair(root, work, state, original, primary, incumbent)
    directory.mkdir(exist_ok=True)
    _frozen(frozen, plan, plan["deadline"], create=True)
    decision = run_attempt(root, work, plan, state, stage, compute, ATTEMPT)
    verify_fallback_opening(work, plan, decision["candidate"])
    return _finish(directory, plan, stage, decision, create=True)
