"""Bracket a compact dose increase using committed incumbent and rejection receipts."""

import math
from dataclasses import asdict, replace

from pruning_pilot import holdout
from pruning_profile_study import matched_window
from pruning_progressive import (
    COMMIT,
    LAYER_CUT_FRACTION,
    PROGRESSIVE_WORK,
    SHORT_CUTS,
    SKIPPED_CONTROL,
    STAGE2_EXPANDED_OFFSETS,
    STAGE2_OPEN_OFFSETS,
    Stage,
    arm_name,
    comparison_control_key,
    effective_dose_ceiling,
    growth_target,
    holdout_window,
    measured_rejection,
    protected_pruning_policy,
    recovery_ceiling,
    reserve_stage,
    stage2_max_count,
    stage2_offsets,
)
from pruning_sustained import committed_before, recipe_digest
from pruning_sustained import read_receipt as read

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import RECOVERY_INTERVAL, recovery_window_passes

REJECTION_LOOKBACK = 8
RECEIPT_ERRORS = (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError)
PAIR_INPUTS = ("work", "registration_sha256", "deadline", "total", "min_top1", "max_loss", "live_stage2_cut_fraction")


def measured_window(root, run, end, accepted_at, rows):
    result = holdout(root / run, through_step=end)
    return ([result.get(step) for step in holdout_window(end)] == rows
            and all(row["evaluator"] == DETERMINISTIC_HOLDOUT and 0 < row["t"] < accepted_at
                    and 0 <= row["top1"] <= 1 and 0 < row["loss"] < math.inf for row in rows))


def committed_compact_pair(root, state, deadline, *, growth_margins=True, expected_cuts=SHORT_CUTS,
                           allow_scope_reserve=False):
    proof = state["deadline_policy"]["progressive"]
    namespace = proof["work"]
    attempt = proof["attempt"]
    if (namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4])
            or state["reason"] != "progressive_paired_holdout" or attempt != 0 and not (allow_scope_reserve and attempt == 1)
            or proof.get("four_cut_tail") is not True or proof.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION):
        return None
    stage = Stage(**proof["stage"])
    if stage.cuts != expected_cuts or stage.lr != stage.floor_lr:
        return None
    cycle = root / f"cycle_{state['cycle']:03d}"
    work = cycle / namespace
    plan = read(work / "progressive_plan.json")
    result = read(work / f"progressive_attempt_{attempt}.json")
    end = state["step"]
    candidate, control = result["candidate"], result["control"]
    expected_candidate = arm_name(root, plan, f"candidate_{attempt}", moving=True)
    control_key = comparison_control_key(plan, stage, end)
    expected_control = arm_name(root, plan, f"control_{control_key}", moving=False)
    digest = recipe_digest(plan)
    if (plan["cycle"] != state["cycle"] or plan["deadline"] != deadline or plan["stage"] != asdict(stage)
            or plan["source"] != plan["parent"] or plan["parent"] != state["previous_checkpoint"]
            or plan["work"] != namespace or plan["registration_sha256"] != proof["registration_sha256"]
            or plan.get("candidate_first") is not True or plan.get("four_cut_tail") is not True
            or plan.get("continuous_compact_recovery") is not True or plan.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION
            or plan.get("grad_accum_steps", 1) != 1 or plan.get("live_stage2_cut_fraction") != .18
            or proof.get("live_stage2_max_count") != stage2_max_count(plan, attempt)
            or end not in range(stage.end, recovery_ceiling(stage, plan) + 1, RECOVERY_INTERVAL)
            or result["stage"] != plan["stage"] or result["plan_sha256"] != digest or not result["passed"]
            or recipe_digest(result) != proof["decision_sha256"] or result["net"] != state["net_removed"]
            or min(result["net"], result["mask_net"]) < stage.minimum_net or result["endpoint"] != end
            or candidate != read(work / f"progressive_candidate_{attempt}.json")
            or control != read(work / f"progressive_control_{control_key}.json")
            or candidate["passed"] is not True or candidate["checkpoint"] != state["checkpoint"]
            or candidate["window"][-1] != state["holdout"]
            or read(cycle / "accepted.json") != state
            or not committed_before(cycle, state, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
        return None
    if attempt == 1:
        from pruning_progressive_stage3 import preceding_scope_pair

        opening = read(work / "progressive_attempt_0.json")
        if (not plan.get("stage2_scope_predecessor_sha256") or plan.get("stage3_only") is not True
                or plan.get("shared_reserve_calibration") is not True
                or protected_pruning_policy(plan) != protected_pruning_policy(proof)
                or any(plan.get(key) != proof.get(key) for key in ("training_seed", "grad_accum_steps"))
                or proof.get("stage2_second_cut") is not True or stage2_offsets(proof) != STAGE2_OPEN_OFFSETS
                or stage2_offsets(plan) != STAGE2_EXPANDED_OFFSETS or stage2_offsets(plan, 1) != STAGE2_OPEN_OFFSETS
                or any(key in plan for key in ("incumbent_target", "incumbent_cuts", "incumbent_lr"))
                or opening.get("passed") is not False or opening.get("plan_sha256") != digest
                or opening.get("stage") != asdict(stage) or not measured_rejection(opening)
                or proof.get("scope_reserve_rejection_sha256") != recipe_digest(opening)
                or reserve_stage(stage, plan, opening["control"]["passed"]) != stage
                or control["checkpoint"] != proof.get("control_checkpoint") or result.get("stage2_scope_ok") is not True
                or min(result["stage2_net"], result["stage2_mask_net"]) <= 0
                or preceding_scope_pair(root, state, deadline) is None):
            return None
    for arm, name in ((candidate, expected_candidate), (control, expected_control)):
        if (arm["run"] != name or arm["endpoint"] != end
                or arm["checkpoint"] != str(root / name / "ckpt" / f"step_{end:08d}")
                or not measured_window(root, name, end, state["accepted_at"], arm["window"])
                or arm["passed"] is not recovery_window_passes({row["step"]: row for row in arm["window"]}, end,
                                                               plan["max_loss"], plan["min_top1"])):
            return None
    paired, rows = matched_window({row["step"]: row for row in candidate["window"]},
                                 {row["step"]: row for row in control["window"]}, end)
    if not paired or rows != result["paired"]:
        return None
    if growth_margins and any(row["ce_gap"] > .0025 or row["top1_gap"] < -.0025 for row in rows):
        return None
    return stage, plan


def historical_compact_rejection(root, cycle, stage, plan, before):
    """Use a recent four-cut miss as a conservative bound across recovery schedules."""
    archive = root / f"cycle_{cycle:03d}"
    work = archive / plan["work"]
    accepted = read(archive / "accepted.json")
    trial = read(work / "progressive_plan.json")
    opening = Stage(**trial["stage"])
    if (accepted["cycle"] != cycle or not 0 < accepted["accepted_at"] < before
            or trial["cycle"] != cycle or trial["source"] != trial["parent"]
            or trial["parent"] != accepted["previous_checkpoint"] or trial.get("candidate_first") is not True
            or any(trial.get(key) != plan.get(key) for key in PAIR_INPUTS) or opening.target <= stage.target
            or replace(opening, start=stage.start, target=stage.target) != stage):
        return None
    result = read(work / "progressive_attempt_0.json")
    candidate = result["candidate"]
    if (result["passed"] or candidate["passed"] or result["control"] != SKIPPED_CONTROL
            or result["plan_sha256"] != recipe_digest(trial) or result["stage"] != trial["stage"]
            or min(result["mask_net"], result["net"]) < opening.minimum_net
            or candidate != read(work / "progressive_candidate_0.json") or not candidate.get("checkpoint")):
        return None
    end = candidate.get("endpoint", opening.end)
    name = arm_name(root, trial, "candidate_0", moving=True)
    window = candidate.get("window", [])
    if (end not in range(opening.end, recovery_ceiling(opening, trial) + 1, RECOVERY_INTERVAL)
            or candidate["run"] != name or candidate["checkpoint"] != str(root / name / "ckpt" / f"step_{end:08d}")
            or not measured_window(root, name, end, accepted["accepted_at"], window)
            or not any(row["top1"] < trial["min_top1"] for row in window)
            or not committed_before(archive, accepted, trial["deadline"], cutoff=plan["deadline"], filename=COMMIT,
                                    check_rename_time=True)):
        return None
    return opening.target


def repeated_compact_dose_followup(root, state, deadline, *, quality):
    """Test a midpoint after two directly accepted repeats and preserve their incumbent dose."""
    try:
        proof = state["deadline_policy"]["progressive"]
        if proof.get("quality_streak") not in (0, 1) or effective_dose_ceiling(proof) is not None:
            return None
        current = committed_compact_pair(root, state, deadline)
        if current is None:
            return None
        stage, plan = current
        previous_cycle = state["cycle"] - 1
        previous = read(root / f"cycle_{previous_cycle:03d}" / "accepted.json")
        if (quality != (plan["min_top1"], plan["max_loss"], plan["total"])
                or previous["cycle"] != previous_cycle or previous["checkpoint"] != state["previous_checkpoint"]
                or previous["step"] != stage.start or not 0 < previous["accepted_at"] < state["accepted_at"]
                or previous["live_weights"] - state["live_weights"] != state["net_removed"]):
            return None
        earlier = committed_compact_pair(root, previous, deadline)
        if earlier is None:
            return None
        prior_stage, prior_plan = earlier
        if (replace(prior_stage, start=stage.start) != stage
                or any(prior_plan.get(key) != plan.get(key) for key in (*PAIR_INPUTS, "training_seed", "grad_accum_steps"))):
            return None
    except RECEIPT_ERRORS:
        return None
    bounds = []
    for cycle in range(previous_cycle - 1, max(0, state["cycle"] - REJECTION_LOOKBACK - 1), -1):
        try:
            bound = historical_compact_rejection(root, cycle, stage, plan, previous["accepted_at"])
        except RECEIPT_ERRORS:
            continue
        if bound is not None:
            bounds.append(bound)
    if not bounds:
        return None
    upper = min(bounds)
    if proof["quality_streak"] == 1 and growth_target(stage.target, None) < upper:
        return None
    target = (stage.target + upper) // 2
    if target - stage.target < math.ceil(.03 * stage.target):
        return None
    incumbent = replace(stage, start=state["step"])
    return replace(incumbent, target=target), incumbent


def slower_compact_probe_fallback(root, state, deadline, *, quality):
    """Keep the accepted weights and return to the proven dose after a slow extended probe."""
    try:
        proof = state["deadline_policy"]["progressive"]
        stage = Stage(**proof["stage"])
        if (proof.get("four_cut_tail") is not True or proof["attempt"] != 0 or stage.cuts != SHORT_CUTS
                or state["step"] <= stage.end):
            return None
        cycle = state["cycle"]
        origin = read(root / f"cycle_{cycle:03d}" / proof["work"] / "progressive_plan.json")
        if origin.get("four_cut_dose_probe") is not True:
            return None
        if committed_compact_pair(root, state, deadline, growth_margins=False) != (stage, origin):
            return None
        parent = read(root / f"cycle_{cycle - 1:03d}" / "accepted.json")
        if (parent["cycle"] != cycle - 1 or origin.get("previous_comparison_sha256") != recipe_digest(parent)
                or state["live_weights"] != parent["live_weights"] - state["net_removed"]):
            return None
        comparison = repeated_compact_dose_followup(root, parent, deadline, quality=quality)
        if comparison is None or comparison[0] != stage or origin.get("incumbent_target") != comparison[1].target:
            return None
        earlier = read(root / f"cycle_{cycle - 2:03d}" / "accepted.json")
        for incumbent in (parent, earlier):
            measured = Stage(**incumbent["deadline_policy"]["progressive"]["stage"])
            if incumbent["step"] != measured.end:
                return None
        if state["wall_start"] != parent["accepted_at"] or parent["wall_start"] != earlier["accepted_at"]:
            return None
        rates = []
        for accepted in (state, parent, earlier):
            seconds = accepted["accepted_at"] - accepted["wall_start"]
            if not 0 < seconds < math.inf or not 0 < accepted["net_removed"] <= quality[2]:
                return None
            rates.append(accepted["net_removed"] / seconds)
        if rates[0] < .95 * min(rates[1:]):
            return replace(comparison[1], start=state["step"])
    except RECEIPT_ERRORS:
        pass
    return None
