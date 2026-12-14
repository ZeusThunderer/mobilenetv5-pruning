"""Repeatedly qualify deadline-driven signed cuts and account for wall time between accepted checkpoints."""

import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

from fast_pruning import (
    ComputeStop,
    acceptable,
    check_launch,
    compression,
    profile_lr,
    reanchor,
    record,
    recover_in_process,
    recovery_horizon,
    recovery_summary,
    train,
)
from pruning_campaign import (
    BOUNDED_SCHEDULE,
    ResourceUnavailable,
    TrialTimeLimit,
    complete_metric_lines,
    run_script,
)
from pruning_compute import DeadlineReached, charged_since, meter_stamp
from pruning_pilot import complete_checkpoint, holdout, saved_training_files
from pruning_profile_study import matched_window

from sparsify.pruning.curvature_selection import (
    budget_with_carry,
    live_reconstruction_spend_cap,
)
from sparsify.pruning.reconstruction import BLOCK, BLOCK_METHODS

RATIOS = (1 / 32, 1 / 16, 1 / 8)
CADENCE = 8
DEFROST = .35
START_BUDGET = .006
BUDGET_LIMIT = .05


def read(path):
    return json.loads(path.read_text())


def rollout_progress(root, state, now, *, start=None):
    if start is None:
        start = read(root / "bounded_pruning/rollback/accepted.json")
    net = start["live_weights"] - state["live_weights"]
    seconds = max(0., now - start["accepted_at"])
    return {"first_parent_cycle": start["cycle"], "net": net, "calendar_seconds": seconds,
            "calendar_weights_per_hour": net * 3600 / seconds if seconds else 0.,
            "seconds_since_acceptance": max(0., now - state["accepted_at"])}


def recent(root, cycle, count=12):
    rows = []
    for i in range(max(1, cycle - count + 1), cycle + 1):
        path = root / f"cycle_{i:03d}/accepted.json"
        if not path.exists():
            continue
        row = read(path)
        if not row.get("cycle_compute_seconds") or "live_weights" not in row:
            continue
        if "accepted_at" not in row:
            row["accepted_at"] = path.stat().st_mtime
            prior = root / f"cycle_{i-1:03d}/accepted.json"
            row["wall_start"] = prior.stat().st_mtime if prior.exists() else row["accepted_at"] - row["cycle_compute_seconds"]
        rows.append(row)
    return rows


def window(rows, length, total, deadline):
    if len(rows) < length:
        return None
    first, last = rows[-length], rows[-1]
    if last["cycle"] - first["cycle"] != length - 1:
        return None
    start, end = first["wall_start"], last["accepted_at"]
    if end <= start or deadline <= start:
        return None
    initial = first["live_weights"] + first["net_removed"]
    rate = (initial - last["live_weights"]) * 3600 / (end - start)
    required = max(0, initial - total // 20) * 3600 / (deadline - start)
    return {"first": first["cycle"], "last": last["cycle"], "wall_seconds": end - start,
            "rate": rate, "required": required, "on_pace": rate >= required}


def pace(rows, total, deadline):
    first, second = window(rows[:-6], 6, total, deadline), window(rows, 6, total, deadline)
    adaptive_methods = ("positive", "mixed", "direct", "compensated", *BLOCK_METHODS)
    adaptive = all(r.get("deadline_policy", {}).get("active") in adaptive_methods for r in rows[-12:])
    return {"three": window(rows, 3, total, deadline), "six": [first, second],
            "sustained": bool(first and second and adaptive and first["on_pace"] and second["on_pace"])}


def next_budget(budget, cuts):
    limited = any(c.get("pos_limit") == "budget" and c["pos_available"] >= c["pos_target"] for c in cuts)
    return min(BUDGET_LIMIT, budget * 1.25) if limited else budget


def calibrated_ratio(baseline, losses, counts=None):
    if set(losses) != set(RATIOS) or not all(math.isfinite(v) for v in (baseline, *losses.values())):
        raise ValueError("Negative calibration requires three finite matched smoothed-loss measurements")
    return max((k for k in RATIOS if losses[k] - baseline <= .0025 and (counts is None or counts[k] > 0)), default=0.)


def pin_rollout(root, state, campaign="deadline_adaptive"):
    directory = root / campaign
    directory.mkdir(exist_ok=True)
    pin = directory / "rollback"
    if pin.is_dir():
        original = read(pin / "accepted.json")
        complete_checkpoint(pin, original["step"])
        return
    cp = Path(state["checkpoint"])
    if complete_checkpoint(cp.parents[1], state["step"]).resolve() != cp:
        raise ValueError("Adaptive rollout needs the complete accepted checkpoint")
    files, _ = saved_training_files(cp)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp) / "rollback"
        output = staging / "ckpt" / cp.name
        output.mkdir(parents=True)
        for component in files:
            os.link(component, output / component.name)
        config = cp.parents[1] / "config.json"
        if config.is_file():
            os.link(config, staging / "config.json")
        record(staging / "accepted.json", state)
        staging.rename(pin)


def cycle_plan(root, work, state, settings, compute, rows):
    path = work / "deadline_plan.json"
    if path.is_file():
        result = read(path)
        if result["source"] != state["checkpoint"] or result["deadline"] != compute.deadline:
            raise ValueError("Frozen deadline plan differs from accepted source or allocation")
        return result
    if not rows or rows[-1]["cycle"] != state["cycle"]:
        raise ValueError("Deadline controller needs an accepted checkpoint with measured compute")
    previous = state.get("deadline_policy", {})
    now = time.time()
    total = settings["prunable_weights"]
    required = max(0, state["live_weights"] - total // 20) * 3600 / max(1, compute.deadline - now)
    durations = sorted(r["cycle_compute_seconds"] for r in rows[-10:])
    duration = durations[math.ceil(.75 * len(durations)) - 1]
    target = max(1, math.ceil(1.25 * required * duration / (3600 * CADENCE * (1 - DEFROST))))
    if required == 0:
        target = previous.get("target", 1)
    assessment = pace(rows, total, compute.deadline)
    active = previous.get("active", "legacy")
    last_trial = previous.get("last_trial", state["cycle"])
    last_mixed = previous.get("last_mixed", 0)
    off_pace = assessment["three"] and not assessment["three"]["on_pace"]
    cycle = state["cycle"] + 1
    qualify_positive = active == "legacy" and (not previous or cycle - last_trial >= 3)
    qualify_mixed = bool(off_pace and active != "legacy" and state["cycle"] - last_trial >= 3
                         and (not last_mixed or cycle - last_mixed >= 6))
    plan = {"cycle": cycle, "source": state["checkpoint"], "deadline": compute.deadline, "active": active,
            "required": required, "duration_p75": duration, "target": target,
            "positive_budget": previous.get("next_budget", START_BUDGET),
            "negative_ratio": previous.get("negative_ratio", 0), "legacy_budget": previous.get("legacy_budget", state["budget"]),
            "last_trial": last_trial, "last_mixed": last_mixed, "qualify_positive": qualify_positive,
            "qualify_mixed": qualify_mixed, "positive_qualified": previous.get("positive_qualified", False),
            "recent_quality_misses": previous.get("recent_quality_misses", 0),
            "wall_start": rows[-1]["accepted_at"], "pace_before": assessment}
    record(path, plan)
    return plan


def resolved_bounded_cut(cut, source, budget, target, *, train_img_size=None):
    if not cut.get("loaded_calibration"):
        return cut
    from pruning_reconstruction import calibration_receipt

    receipt = calibration_receipt(Path(cut["pack"]), source, budget, target, cut["risk_cap"],
                                  block=True, curvature=cut["method"] == "curvature", row_cut_fraction=cut.get("row_cut_fraction"),
                                  emphasize_signed_strength=cut.get("emphasize_signed_strength", False),
                                  minimize_signed_spend=cut.get("minimize_signed_spend", False),
                                  signed_spend_margin=cut.get("signed_spend_margin", 0.),
                                  prefer_agreeing_panels=cut.get("prefer_agreeing_panels", False),
                                  maximize_agreeing_panels=cut.get("maximize_agreeing_panels", False),
                                  pruning_config=cut.get("pruning_config"), activation_residual=cut.get("activation_residual", False),
                                  first_row_cut_fraction_max=cut.get("first_row_cut_fraction_max"), train_img_size=train_img_size,
                                  max_layer_cut_fraction=cut.get("max_layer_cut_fraction"))
    return {**cut, "sha256": receipt["sha256"]}


def bounded_cut_fits_limits(cut, budget, target, risk_cap):
    count, spend, rms = cut["pos_n"], cut["pos_sum"], cut["pos_rms_ceiling"]
    if cut.get("neg_n") != 0 or type(count) is not int or not 0 <= count <= target:
        return False
    if count == 0:
        return spend == 0 and rms is None
    return isinstance(spend, (int, float)) and 0 < spend <= budget and isinstance(rms, (int, float)) and 0 < rms <= risk_cap


def row_cut_limits_match(cuts, cut):
    base, maximum = cut.get("row_cut_fraction"), cut.get("row_cut_fraction_max")
    first_maximum = cut.get("first_row_cut_fraction_max")
    if first_maximum is not None and first_maximum != maximum:
        return False
    allowed = () if maximum is None else (min(2 * base, maximum), maximum)
    for i, row in enumerate(cuts):
        fraction, shortfall = row.get("row_cut_fraction"), row.get("row_cut_base_shortfall")
        if fraction == base and shortfall is None:
            continue
        if not ((i > 0 or first_maximum is not None) and fraction in allowed and type(shortfall) is int and shortfall > 0):
            return False
    return True


def carried_cuts_fit_budget(cuts, budget, target, risk_cap, *, carry_multiplier=None, signed_spend_margin=0.,
                           first_cut_only_spend_margin=False, risk_backfill_caps=(), carry_ceiling=.05):
    spends = []
    targets = target if isinstance(target, list) else [target] * len(cuts)
    if len(targets) != len(cuts):
        return False
    for slot, row in enumerate(cuts, 1):
        target = targets[slot - 1]
        margin = 0. if first_cut_only_spend_margin and slot > 1 else signed_spend_margin
        expected = budget
        if row.get("signed_spend_margin", 0.) != margin:
            return False
        if row.get("pos_carry_ceiling", .05) != (carry_ceiling if slot > 1 else .05):
            return False
        used_multiplier = row.get("pos_carry_multiplier")
        if used_multiplier is not None and (slot == 1 or used_multiplier != carry_multiplier
                                             or not row.get("row_cut_base_shortfall")):
            return False
        if slot > 1:
            minimum = row.get("pos_carry_min_spend")
            if not isinstance(minimum, (int, float)) or not 0 <= minimum < math.inf:
                return False
            expected = budget_with_carry(budget, slot, math.fsum(spends), minimum, multiplier=used_multiplier or 1.5,
                                         signed_spend_margin=margin, ceiling=carry_ceiling)
        elif margin:
            minimum = row.get("pos_min_target_spend")
            if not isinstance(minimum, (int, float)) or not 0 <= minimum < math.inf:
                return False
            expected = min(budget, minimum + margin)
        effective = row.get("budget_pos")
        actual_risk = row.get("risk_cap", risk_cap)
        shortfall = row.get("risk_backfill_base_shortfall")
        if actual_risk != risk_cap and (slot == 1 or actual_risk not in risk_backfill_caps or type(shortfall) is not int
                                       or not 0 < shortfall <= target or row["pos_n"] <= target - shortfall):
            return False
        if actual_risk == risk_cap and shortfall is not None:
            return False
        if (not isinstance(effective, (int, float)) or not math.isclose(effective, expected, rel_tol=1e-12, abs_tol=1e-15)
                or not bounded_cut_fits_limits(row, effective, target, actual_risk)):
            return False
        spends.append(row["pos_sum"])
    return True


def recent_defrost_matches(returns, cuts, ratio, return_offset, *, postmask=False, compensated_returns=False):
    if len(returns) > len(cuts):
        return False
    for row, cut in zip(returns, cuts[:len(returns)], strict=True):
        restored, recent, benefit = (row.get(key) for key in ("restored", "recent_restarted", "recent_signed_benefit"))
        target = round(cut["pos_n"] * ratio)
        postmask_steps = row.get("recent_postmask_gradient_steps")
        expected = return_offset + cut["step"] - cut.get("applied_step", cut["step"]) if postmask else None
        if (row.get("recent_cut_step") != cut["step"] or row.get("target") != target
                or row.get("recent_gradient_steps") != return_offset
                or postmask_steps != expected or postmask and (type(postmask_steps) is not int or postmask_steps <= 0)
                or type(restored) is not int or restored != target or type(recent) is not int or not 0 <= recent <= restored
                or type(benefit) not in (int, float) or not math.isfinite(benefit) or benefit < 0
                or (recent == 0) != (benefit == 0)):
            return False
        corrected, cost, allowance = (row.get(key) for key in ("recent_compensated_returns", "recent_compensation_cost",
                                                              "recent_compensation_benefit"))
        if compensated_returns:
            if (not postmask or type(corrected) is not int or not 0 <= corrected <= recent
                    or (expected == return_offset and corrected != 0)
                    or type(cost) not in (int, float) or not math.isfinite(cost)
                    or type(allowance) not in (int, float) or not 0 <= allowance <= benefit + 1e-14
                    or cost > .5 * allowance + 1e-14
                    or (allowance == 0) != (corrected == 0) or (corrected == 0 and cost != 0)):
                return False
        elif any(value is not None for value in (corrected, cost, allowance)):
            return False
    return True


def verified_attenuated_cuts(events, cuts, anchor, *, complete=False, long_ramp=False):
    """Use the selection step for signed accounting after verifying physical mask timing."""
    from sparsify.pruning.compensated_attenuation import OFFSETS

    offsets = OFFSETS
    if long_ramp:
        from sparsify.pruning.compensated_attenuation import LONG_OFFSETS

        offsets = LONG_OFFSETS

    staged, fractions = {}, {}
    for row in events:
        kind = row["kind"]
        if kind == "prune_staged":
            slot = row["selection_step"]
            if slot in staged or row["step"] != slot:
                raise ValueError("An attenuated cut staged the same signed window twice")
            staged[slot] = row
        elif kind == "prune_attenuation":
            fractions.setdefault(row["selection_step"], []).append(row)
    output = []
    for row in cuts:
        if row["step"] == anchor:
            output.append(row)
            continue
        slot = row.get("selection_step")
        reservation = staged.get(slot, {})
        digest = row.get("attenuation_digest")
        parts = fractions.get(slot, ())
        if (type(slot) is not int or slot <= anchor or row["step"] != slot + offsets[-1]
                or row.get("applied_step") != row["step"]
                or type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or reservation.get("attenuation_digest") != digest or reservation.get("planned_count") != row["pos_n"]
                or not math.isclose(reservation.get("planned_signed_spend", math.inf), row["pos_sum"], rel_tol=1e-10, abs_tol=1e-15)
                or [(part["step"], part["fraction"], part["attenuation_digest"]) for part in parts]
                != [(slot + offset, (index + 1) / len(offsets), digest) for index, offset in enumerate(offsets)]):
            raise ValueError("An attenuated cut lacks its complete checked physical ramp")
        output.append({**row, "step": slot})
    if complete and {row["step"] for row in output if row["step"] != anchor} != (staged.keys() | fractions.keys()):
        raise ValueError("An attenuated candidate left a signed reservation without a verified mask")
    return output


def verified_live_panel_consensus(events, cuts, anchor, *, complete=False, energy_cap=None):
    """Check both prescreens against the physical ramp receipts they authorize."""
    screens = [row for row in events if row["kind"] == "panel_consensus_screen"]
    steps = (anchor + 64, anchor + 128)
    if [row["step"] for row in screens] != list(steps[:len(screens)]) or complete and len(screens) != len(steps):
        raise ValueError("Live training-panel consensus requires two measured windows")
    for row in screens:
        base_n, n, base_agree, agree = (row.get(key) for key in (
            "baseline_count", "consensus_count", "baseline_agreeing", "consensus_agreeing"))
        if (any(type(value) is not int for value in (base_n, n, base_agree, agree))
                or not 0 <= base_agree <= base_n or not 0 <= agree <= n):
            raise ValueError("Live training-panel consensus has invalid sign counts")
        reason = row.get("reason")
        improvement = 0 < n == base_n and (agree - base_agree) * 100 >= n
        passed = improvement and reason is None
        if row.get("passed") is not passed or complete and not passed:
            raise ValueError("Live training-panel consensus recorded the wrong outcome")
    screens_by_step = {row["step"]: row for row in screens}
    for row in cuts:
        step = row["step"]
        if step == anchor:
            if row.get("live_panel_consensus", False):
                raise ValueError("Live training-panel consensus changed the frozen opening")
            continue
        n, agree, available = (row.get(key) for key in ("pos_n", "panel_agreement_selected", "panel_agreement_available"))
        if (row.get("live_panel_consensus") is not True or row.get("panel_half_updates") != 32
                or any(type(value) is not int for value in (n, agree, available)) or not 0 <= agree <= min(n, available)):
            raise ValueError("Live training-panel consensus lacks a complete two-panel receipt")
        if step in steps:
            screen = screens_by_step.get(step, {})
            if screen.get("passed") is not True or (screen.get("consensus_count"), screen.get("consensus_agreeing")) != (n, agree):
                raise ValueError("Live training-panel consensus differs from the staged selection")
            if energy_cap is not None and any(screen.get(key) != row.get(key) for key in (
                    "baseline_activation_penalty", "pos_selection_energy_penalty", "live_panel_consensus_energy_cap")):
                raise ValueError("Live training-panel consensus differs in its screened same-pool activation energy")
        if energy_cap is not None:
            ordinary, selected, cheapest = (row.get(key) for key in (
                "baseline_activation_penalty", "pos_selection_energy_penalty", "pos_minimum_energy_penalty"))
            if (row.get("live_panel_consensus_energy_cap") != energy_cap
                    or any(type(value) not in (int, float) or not 0 <= value < math.inf for value in (ordinary, selected, cheapest))
                    or selected > min(energy_cap * ordinary, cheapest) + 1e-12 * max(1., ordinary, cheapest)):
                raise ValueError("Live training-panel consensus exceeded the same-pool activation energy bound")
    return screens


def verified_stage2_allocation(events, cuts, anchor, target, fraction, *, complete=False, interval=64, positive_offsets=(),
                               maximum_count=None, aggregate=False):
    from sparsify.pruning.reconstruction import stage2_cut_limit

    if type(interval) is not int or interval <= 0:
        raise ValueError("Invalid stage 2 allocation interval")
    screens = [row for row in events if row["kind"] == "stage2_allocation_screen"]
    count = 3 if 3 * interval in positive_offsets else 2
    if aggregate:
        if interval != 102 or fraction != .22 or maximum_count is not None or len(target) != 10 or positive_offsets:
            raise ValueError("Aggregate allocation requires the nine extended live cuts")
        count = 9
    steps = tuple(anchor + i * interval for i in range(1, count + 1))

    def slot_target(row):
        return target[(row["step"] - anchor) // interval] if isinstance(target, list) else target

    if [row["step"] for row in screens] != list(steps[:len(screens)]) or complete and len(screens) != len(steps):
        raise ValueError("Stage 2 cut allocation requires two full-count screens")
    for row in screens:
        requested = slot_target(row)
        limit = stage2_cut_limit(requested, fraction, maximum_count)
        count, allocated = row.get("selected_count"), row.get("stage2_count")
        if (row.get("target_count"), row.get("stage2_limit")) != (requested, limit) or any(type(v) is not int for v in (count, allocated)):
            raise ValueError("Stage 2 cut allocation has invalid screen counts")
        passed = (count == requested and 0 <= allocated <= min(count, limit)
                  and (row["step"] - anchor not in positive_offsets or allocated > 0))
        if row.get("passed") is not passed or complete and not passed:
            raise ValueError("Stage 2 cut allocation recorded the wrong outcome")
    screened = {row["step"]: row for row in screens}
    for row in cuts:
        if row["step"] == anchor:
            if "live_stage2_cut_fraction" in row:
                raise ValueError("Stage 2 cut allocation changed the frozen opening")
            continue
        limit = stage2_cut_limit(slot_target(row), fraction, maximum_count)
        count, allocated = row.get("pos_n"), row.get("stage2_count")
        if (row.get("live_stage2_cut_fraction"), row.get("stage2_limit")) != (fraction, limit) or (
                any(type(v) is not int for v in (count, allocated)) or not 0 <= allocated <= min(count, limit)):
            raise ValueError("Live stage 2 cut allocation exceeds its frozen limit")
        if (layers := row.get("layer_removed")) is not None and (
                sum(value for name, value in layers.items() if name.startswith("blocks.2.")) != allocated):
            raise ValueError("Live stage 2 cut allocation disagrees with the recorded layer counts")
        if row["step"] in steps:
            screen = screened.get(row["step"], {})
            if screen.get("passed") is not True or (screen.get("selected_count"), screen.get("stage2_count")) != (count, allocated):
                raise ValueError("Stage 2 cut allocation differs from its screened selection")
    return screens


def cut_arm(root, work, state, settings, compute, label, mode, budget, target, ratio=0., *, bounded_cut=None, timeout=None,
            extend_reference=None):
    directory = work / label
    directory.mkdir(exist_ok=True)
    if bounded_cut is None and "recovery_weight_average_every" in settings:
        settings = {key: value for key, value in settings.items()
                    if key not in ("recovery_weight_average_every", "averaged_recovery_lr", "averaged_recovery_margin_weight",
                                   "averaged_recovery_rank_temperature", "averaged_recovery_rank_from_start",
                                   "averaged_fixed_tail_blocks", "moving_recovery_average_offset", "deterministic_recovery_holdout")}
    recovery_plan = directory / "recovery_plan.json"
    if ("bounded_minimum_net" in settings and recovery_plan.is_file()
            and "bounded_minimum_net" not in read(recovery_plan)["recipe"]):
        # Older arms can resume their persisted training inputs.
        settings = {key: value for key, value in settings.items() if key != "bounded_minimum_net"}
    receipt = directory / "arm.json"
    identity = {"mode": mode, "source": state["checkpoint"], "budget_per_cut": budget, "target": target,
                "negative_ratio": ratio}
    cadence = settings.get("cut_cadence", CADENCE) if bounded_cut else CADENCE
    if cadence not in BOUNDED_SCHEDULE:
        raise ValueError("Unsupported bounded cut cadence")
    defrost_ratio = settings.get("defrost_ratio", DEFROST) if bounded_cut else DEFROST
    if type(defrost_ratio) not in (int, float) or not 0 < defrost_ratio <= DEFROST:
        raise ValueError("Invalid bounded defrost ratio")
    lower_defrost = defrost_ratio != DEFROST
    if cadence != CADENCE:
        identity["cut_cadence"] = cadence
    if lower_defrost:
        identity["defrost_ratio"] = defrost_ratio
    for key in ("defrost_restore_fraction", "defrost_return_step_divisor"):
        if key in settings:
            identity[key] = settings[key]
    if "bounded_grad_clip" in settings:
        identity["gradient_cap"] = settings["bounded_grad_clip"]
    if "bounded_drop_rate" in settings:
        identity["model_drop_rate"] = settings["bounded_drop_rate"]
    if "bounded_label_smoothing" in settings:
        identity["label_smoothing"] = settings["bounded_label_smoothing"]
    if "bounded_train_img_size" in settings:
        identity["train_img_size"] = settings["bounded_train_img_size"]
    if "recovery_full_resolution_offset" in settings:
        identity["recovery_full_resolution_offset"] = settings["recovery_full_resolution_offset"]
    if "recovery_smoothing_switch" in settings:
        identity["recovery_smoothing_switch"] = settings["recovery_smoothing_switch"]
    if "bounded_minimum_net" in settings:
        identity["bounded_minimum_net"] = settings["bounded_minimum_net"]
    if "recovery_weight_average_every" in settings:
        identity["recovery_weight_average_every"] = settings["recovery_weight_average_every"]
    if "averaged_recovery_lr" in settings:
        identity["averaged_recovery_lr"] = settings["averaged_recovery_lr"]
    for key in ("averaged_recovery_margin_weight", "averaged_recovery_rank_temperature", "averaged_recovery_rank_from_start",
                "averaged_fixed_tail_blocks", "late_feature_final_check"):
        if key in settings:
            identity[key] = settings[key]
    if "recovery_ceiling_updates" in settings:
        identity["recovery_ceiling_updates"] = settings["recovery_ceiling_updates"]
    if "registered_recovery_checkpoint" in settings:
        identity["registered_recovery_checkpoint"] = settings["registered_recovery_checkpoint"]
    if "registered_recovery_stage" in settings:
        identity["registered_recovery_stage"] = settings["registered_recovery_stage"]
    if "paired_holdout" in settings:
        identity["paired_holdout"] = settings["paired_holdout"]
    if "moving_recovery_average_offset" in settings:
        identity["moving_recovery_average_offset"] = settings["moving_recovery_average_offset"]
    if settings.get("deterministic_recovery_holdout"):
        identity["deterministic_recovery_holdout"] = True
    if settings.get("stop_infeasible_recovery"):
        identity["stop_infeasible_recovery"] = True
    if receipt.is_file():
        if bounded_cut:
            identity["bounded_cut"] = resolved_bounded_cut(bounded_cut, state["checkpoint"], budget, target,
                                                           train_img_size=settings.get("bounded_train_img_size"))
        result = read(receipt)
        if (result.get("cut_cadence", CADENCE) != cadence or result.get("defrost_ratio", DEFROST) != defrost_ratio
                or result.get("recovery_profile", settings.get("recovery_profile")) != settings.get("recovery_profile")
                or result.get("recovery_smoothing_switch") != settings.get("recovery_smoothing_switch")
                or result.get("recovery_full_resolution_offset") != settings.get("recovery_full_resolution_offset")
                or result.get("bounded_minimum_net") != settings.get("bounded_minimum_net")
                or result.get("recovery_weight_average_every") != settings.get("recovery_weight_average_every")
                or result.get("deterministic_recovery_holdout", False) != settings.get("deterministic_recovery_holdout", False)
                or result.get("averaged_recovery_lr") != settings.get("averaged_recovery_lr")
                or result.get("averaged_recovery_margin_weight") != settings.get("averaged_recovery_margin_weight")
                or result.get("averaged_recovery_rank_temperature") != settings.get("averaged_recovery_rank_temperature")
                or result.get("averaged_recovery_rank_from_start", False) != settings.get("averaged_recovery_rank_from_start", False)
                or result.get("averaged_fixed_tail_blocks") != settings.get("averaged_fixed_tail_blocks")
                or result.get("late_feature_final_check", False) != settings.get("late_feature_final_check", False)
                or any(result.get(k) != v for k, v in identity.items())):
            raise ValueError("Saved deadline arm differs from frozen inputs")
        return result
    recipe = {**settings, "cut_cadence": cadence, "defrost_ratio": defrost_ratio}
    if mode == "legacy":
        recipe.update(max_rms_wdw=5e-7, rms_backfill_cap=3e-6)
    else:
        recipe.update(adaptive_cut_target=target, negative_budget=budget * ratio)
        if bounded_cut:
            recipe["bounded_cut"] = bounded_cut
            recipe["bounded_budget_per_cut"] = budget
    parent, anchor = Path(state["checkpoint"]), state["step"]
    four = budget * cadence / 4
    horizon = recovery_horizon(root, directory, state, parent, anchor, recipe, 0, four)
    clock = directory / "clock.json"
    if not clock.exists():
        record(clock, meter_stamp(compute, compute.checkpoint()))
    name = f"fast_c{state['cycle']+1:03d}_deadline_{label}"
    launch = {"before_launch": lambda: check_launch(root, compute, 0)}
    if timeout is not None:
        launch["timeout"] = timeout
    if "registered_recovery_checkpoint" in settings:
        launch["checkpoint_offset"] = settings["registered_recovery_checkpoint"]
    reference_tail_seconds = 0.
    full_reference_at_launch = False
    if extend_reference is not None:
        def append_reference(*, existing_only=False):
            nonlocal reference_tail_seconds, full_reference_at_launch
            reference = extend_reference(label, existing_only=True) if existing_only else extend_reference(label)
            if reference is None:
                return None
            rows, reference_tail_seconds = reference
            full_reference_at_launch = existing_only
            return rows

        launch["extend_reference"] = append_reference
    chosen, step, run, reason = recover_in_process(name, root, parent, anchor, recipe, four, horizon, **launch)
    elapsed = charged_since(compute, read(clock), compute.checkpoint()) - reference_tail_seconds
    if reference_tail_seconds and elapsed <= 0:
        raise ValueError("The matched control tail was charged outside its owning arm")
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step)) if chosen else 0
    passed = chosen is not None and net > 0 and acceptable(run, step, recipe["max_loss"], recipe["min_top1"])
    events = [r for _, r in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [r for r in events if r["kind"] == "prune"]
    attenuated = bounded_cut is not None and bounded_cut.get("compensated_attenuation", False)
    long_ramp = bool(attenuated and bounded_cut.get("compensated_attenuation_long_ramp"))
    final_offset = 0
    if attenuated:
        from sparsify.pruning.compensated_attenuation import OFFSETS

        final_offset = OFFSETS[-1]
        if long_ramp:
            from sparsify.pruning.compensated_attenuation import LONG_OFFSETS

            final_offset = LONG_OFFSETS[-1]
        cuts = verified_attenuated_cuts(events, cuts, anchor, complete=passed, long_ramp=long_ramp)
        if passed and ((chosen / "compensated_attenuation.pt").exists()
                       or read(chosen / "meta.json").get("compensated_attenuation") is not None):
            raise ValueError("An attenuated candidate cannot qualify with pending edits")
    consensus_screens = (verified_live_panel_consensus(events, cuts, anchor, complete=passed,
                                                      energy_cap=bounded_cut.get("live_panel_consensus_energy_cap"))
                         if bounded_cut and bounded_cut.get("live_panel_consensus") else None)
    stage2_fraction = bounded_cut.get("live_stage2_cut_fraction") if bounded_cut else None
    stage2_screens = (verified_stage2_allocation(events, cuts, anchor, target, stage2_fraction, complete=passed)
                      if stage2_fraction is not None else None)
    if bounded_cut:
        identity["bounded_cut"] = resolved_bounded_cut(bounded_cut, state["checkpoint"], budget, target,
                                                       train_img_size=settings.get("bounded_train_img_size"))
    result = {**identity, "checkpoint": str(chosen) if passed else None, "run": run.name, "step": step, "reason": reason,
              "net": net, "seconds": elapsed, "rate": net * 3600 / elapsed if passed and elapsed > 0 else 0,
              "recovery": recovery_summary(horizon, run, step, reason),
              "next_budget": next_budget(budget, cuts) if passed and mode != "legacy" else budget}
    if "registered_recovery_stage" in settings:
        result["reference_tail_seconds"] = reference_tail_seconds
        if full_reference_at_launch:
            result["full_reference_at_launch"] = True
    if bounded_cut:
        carry = bounded_cut.get("budget_carry", False)
        repair_recent = bounded_cut.get("repair_recent_defrost", False)
        fields = ("pos_limit", "pos_available", "pos_target", "pos_min_target_spend", "pos_min_half_spend", "budget_pos",
                  "pos_larger_target", "pos_larger_minimum_spend", "pos_wider_target", "pos_wider_minimum_spend",
                  "collector_steps", "neg_n", "pos_carry_min_spend", "pos_carry_multiplier", "pos_carry_ceiling", "row_cut_fraction",
                  "row_cut_base_shortfall", "emphasize_signed_strength", "minimize_signed_spend", "signed_spend_margin",
                  "prefer_agreeing_panels", "maximize_agreeing_panels", "panel_agreement_selected", "panel_agreement_available",
                  "live_panel_consensus", "live_panel_consensus_energy_cap", "baseline_activation_penalty", "live_panel_floor",
                  "panel_backfill_n", "panel_half_updates", "noise_floor", "risk_cap", "live_stage2_cut_fraction", "stage2_count",
                  "stage2_limit",
                  "risk_backfill_base_shortfall",
                  "activation_residual", "activation_energy",
                  "pos_selection_cap", "pos_minimum_energy_penalty", "pos_selection_energy_penalty", "selection_sec",
                  "reconstruction_refresh_layers", "reconstruction_rank_samples",
                  "compensation_limited_rows", "compensation_reverted_rows", "compensation_projected_cost",
                  "compensation_unlimited_cost", "compensation_projected_rows", "compensation_local_blocks",
                  "compensation_local_survivors", "applied_step", "attenuation_digest")
        result["cuts"] = [{key: row[key] for key in ("step", "pos_n", "pos_sum", "pos_rms_ceiling")}
                          | {key: row[key] for key in fields if key in row} for row in cuts]
        if consensus_screens is not None:
            result["panel_consensus_screens"] = consensus_screens
        if stage2_screens is not None:
            result["stage2_allocation_screens"] = stage2_screens
        if passed and len(cuts) != cadence:
            raise ValueError("Bounded candidate did not exercise the frozen cut count")
        if not row_cut_limits_match(cuts, bounded_cut):
            raise ValueError("Bounded candidate cuts have a different row limit")
        if any(row.get("emphasize_signed_strength", False) != bounded_cut.get("emphasize_signed_strength", False) for row in cuts):
            raise ValueError("Bounded candidate cuts have a different signed-strength ranking")
        minimum_spend = bounded_cut.get("minimize_signed_spend", False)
        first_margin = bounded_cut.get("signed_spend_margin", 0.)
        first_cut_only = bounded_cut.get("first_cut_only_spend_margin", False)
        for i, row in enumerate(cuts):
            margin = 0. if i and first_cut_only else first_margin
            if (row.get("risk_cap", bounded_cut["risk_cap"]) not in (bounded_cut["risk_cap"], *bounded_cut.get("risk_backfill_caps", ()))
                    or row.get("noise_floor") != cuts[0].get("noise_floor")):
                raise ValueError("Bounded candidate did not preserve the calibrated score and risk limits")
            if "live_panel_floor" in row and (
                i == 0 or row["live_panel_floor"] != bounded_cut.get("live_panel_floor")
                or not 0 < row["live_panel_floor"] < row["noise_floor"] or row.get("panel_half_updates") != 32
                or type(row.get("panel_backfill_n")) is not int or not 0 < row["panel_backfill_n"] <= row["pos_n"]
            ):
                raise ValueError("Bounded candidate lacks evidence for its sub-floor training-panel cut")
            if row.get("minimize_signed_spend", False) != minimum_spend or row.get("signed_spend_margin", 0.) != margin:
                raise ValueError("Bounded candidate cuts have a different signed-spend ranking")
            if row.get("prefer_agreeing_panels", False) != (i == 0 and bounded_cut.get("prefer_agreeing_panels", False)):
                raise ValueError("Bounded candidate did not preserve the training panel ranking on the first cut")
            if row.get("maximize_agreeing_panels", False) != (i == 0 and bounded_cut.get("maximize_agreeing_panels", False)):
                raise ValueError("Bounded candidate did not maximize agreement on the first cut as configured")
            live_activation = i > 0 and bounded_cut.get("live_activation_residual", False)
            expected_activation = live_activation or (i == 0 and bounded_cut.get("activation_residual", False))
            if row.get("activation_residual", False) != expected_activation:
                raise ValueError("Bounded candidate did not preserve its activation ranking")
            if row.get("reconstruction_rank_samples") != (bounded_cut.get("reconstruction_rank_samples") if i else None):
                raise ValueError("Bounded candidate did not preserve the live reconstruction sample")
            if live_activation:
                minimum, offer, cap = (row.get(key) for key in ("pos_carry_min_spend", "budget_pos", "pos_selection_cap"))
                if (any(type(value) not in (int, float) or not 0 <= value < math.inf for value in (minimum, offer, cap))
                        or not math.isclose(cap, live_reconstruction_spend_cap(offer, minimum, signed_spend_margin=margin),
                                            rel_tol=1e-12, abs_tol=1e-15)
                        or row["pos_sum"] > cap + 1e-14):
                    raise ValueError("Live activation ranking exceeded the proven signed selection cap")
                if row["pos_n"] == target:
                    old_cost, new_cost = (row.get(key) for key in ("pos_minimum_energy_penalty", "pos_selection_energy_penalty"))
                    if (any(type(value) not in (int, float) or not 0 <= value < math.inf for value in (old_cost, new_cost))
                            or new_cost > old_cost + 1e-12 * max(1., old_cost)):
                        raise ValueError("Live activation ranking did not verify its fixed-pool energy penalty")
            if minimum_spend and row["pos_n"] == target:
                minimum = row.get("pos_min_target_spend")
                if not isinstance(minimum, (int, float)) or not math.isfinite(minimum):
                    raise ValueError("Bounded candidate cuts lack a finite minimum signed spend")
                ceiling = cap if live_activation else minimum + margin
                if not minimum - 1e-14 <= row["pos_sum"] <= ceiling + 1e-14:
                    raise ValueError("Bounded candidate cuts did not follow the signed-spend cap")
        if bounded_cut.get("refresh_reconstruction") and cuts:
            layers = read(Path(identity["bounded_cut"]["pack"]).with_suffix(".json"))["layers"]
            if any(row.get("reconstruction_refresh_layers") != layers for row in cuts[1:]):
                raise ValueError("Bounded candidate did not refresh its reconstruction from the current batch")
        if bounded_cut.get("limit_compensation"):
            for row in cuts[1:]:
                limited, reverted, projected = (row.get(key) for key in (
                    "compensation_limited_rows", "compensation_reverted_rows", "compensation_projected_cost"))
                unlimited = row.get("compensation_unlimited_cost")
                if (type(limited) is not int or type(reverted) is not int or not 0 <= reverted <= limited <= row["pos_n"]
                        or type(projected) not in (int, float) or not math.isfinite(projected)
                        or "compensation_unlimited_cost" not in row
                        or unlimited is not None and (type(unlimited) not in (int, float) or not math.isfinite(unlimited))
                        or projected > .5 * row["pos_sum"] + 1e-12):
                    raise ValueError("Bounded candidate did not limit the projected survivor correction")
                projected_rows = row.get("compensation_projected_rows")
                if bounded_cut.get("project_compensation") and (type(projected_rows) is not int or not 0 <= projected_rows <= limited):
                    raise ValueError("Bounded candidate did not verify its projected survivor rows")
                if bounded_cut.get("localize_compensation"):
                    blocks, survivors = (row.get(key) for key in ("compensation_local_blocks", "compensation_local_survivors"))
                    if (type(blocks) is not int or not limited <= blocks <= row["pos_n"] or type(survivors) is not int
                            or not 0 <= survivors <= BLOCK * blocks - row["pos_n"]):
                        raise ValueError("Bounded candidate did not verify its local survivor support")
        if cuts and (passed or cadence != CADENCE or bounded_cut.get("loaded_calibration") or carry or lower_defrost or repair_recent) and (
            cuts[0].get("first_mask_sha256") != identity["bounded_cut"]["sha256"]
            or any(row.get("method") != mode for row in cuts)
        ):
            raise ValueError("Bounded candidate cuts differ from the frozen calibration")
        if cadence != CADENCE or carry or lower_defrost or repair_recent or "defrost_return_step_divisor" in settings:
            interval, return_offset, _ = BOUNDED_SCHEDULE[cadence]
            if long_ramp:
                from sparsify.pruning.compensated_attenuation import LONG_RETURN_OFFSET

                return_offset = LONG_RETURN_OFFSET
            cut_steps = list(range(anchor, anchor + cadence * interval, interval))
            returns = [row for row in events if row["kind"] == "defrost"]
            valid_budget = (carried_cuts_fit_budget(cuts, budget, target, bounded_cut["risk_cap"],
                                                    carry_multiplier=bounded_cut.get("carry_multiplier"),
                                                    signed_spend_margin=first_margin, first_cut_only_spend_margin=first_cut_only,
                                                    risk_backfill_caps=bounded_cut.get("risk_backfill_caps", ()),
                                                    carry_ceiling=bounded_cut.get("carry_ceiling", .05)) if carry
                            else all(bounded_cut_fits_limits(row, budget, target, bounded_cut["risk_cap"]) for row in cuts))
            completed = [planned for planned in cut_steps if planned + (final_offset if planned != anchor else 0) <= step]
            if ([row["step"] for row in cuts] != completed
                    or [row["step"] for row in returns] != [s + return_offset for s in cut_steps if s + return_offset <= step]
                    or any(row.get("collector_steps") != interval for row in cuts[1:])
                    or not valid_budget
                    or any(not 0 <= row["restored"] <= round(cut["pos_n"] * defrost_ratio)
                           or lower_defrost and row.get("target", 0) != round(cut["pos_n"] * defrost_ratio)
                           for row, cut in zip(returns, cuts[:len(returns)], strict=True))):
                variant = "lower defrost" if lower_defrost else "signed budget carry" if carry else "split cadence"
                raise ValueError(f"Bounded candidate did not exercise the frozen {variant}")
            if repair_recent:
                compensated_returns = bounded_cut.get("recent_compensated_returns", False)
                if (not recent_defrost_matches(returns, cuts, defrost_ratio, return_offset,
                                               postmask=bounded_cut.get("recent_postmask_gradients", False),
                                               compensated_returns=compensated_returns)
                        or passed and not any(row["recent_restarted"] > 0 for row in returns)
                        or passed and compensated_returns and not any(row["recent_compensated_returns"] > 0 for row in returns)):
                    raise ValueError("Bounded candidate did not exercise the frozen recent-victim returns")
                result["defrosts"] = returns
        result["finished_at"] = (chosen / "meta.json").stat().st_mtime if passed else time.time()
        if "recovery_profile" in settings:
            result["recovery_profile"] = settings["recovery_profile"]
    record(receipt, result)
    return result


def pair_arm(root, work, state, settings, compute, arm):
    receipt = work / f"{arm['run']}_pair.json"
    if receipt.exists():
        result = read(receipt)
        if result["checkpoint"] != arm["checkpoint"]:
            raise ValueError("Matched control differs from the candidate checkpoint")
        return result["passed"]
    end = arm["step"]
    lr, switch = profile_lr(settings, state["step"])
    try:
        control = train(f"fast_c{state['cycle']+1:03d}_deadline_control_{end}", root, Path(state["checkpoint"]),
                        None, state["step"], end - state["step"], lr=lr, training_options={"step_lr": switch},
                        before_launch=lambda: check_launch(root, compute, 0))
        cut = Path(arm["checkpoint"]).parents[1]
        passed, comparisons = matched_window(holdout(cut), holdout(control.parents[1]), end)
        result = {"control": str(control), "window": comparisons,
                  "passed": passed and compression(control.parents[1], end) == state["compression"]}
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        result = {"passed": False, "reason": "control_safety_stop"}
    record(receipt, {**result, "checkpoint": arm["checkpoint"], "source": state["checkpoint"]})
    return result["passed"]


def negative_probe(work, state, compute, root, budget, target):
    path = work / "negative_calibration.json"
    if not path.exists():
        check_launch(root, compute, 0)
        run_script("scripts/pruning_sign_probe.py", "--checkpoint", state["checkpoint"], "--output", path,
                   "--budget", budget, "--target", target)
    data = read(path)
    if (data["source"], data["positive_budget"], data["target"]) != (state["checkpoint"], budget, target):
        raise ValueError("Negative calibration differs from the frozen source or dose")
    losses = {float(k): v for k, v in data["losses"].items()}
    if not all(math.isfinite(v) for v in (data["baseline"], *losses.values())):
        return 0.
    return calibrated_ratio(data["baseline"], losses, {float(k): v for k, v in data["counts"].items()})


def choose_arms(plan, cut, pair, probe):
    active, budget, target = plan["active"], plan["positive_budget"], plan["target"]
    last_trial, last_mixed = plan["last_trial"], plan["last_mixed"]
    positive_ok = plan["positive_qualified"] and active == "positive" and not plan["qualify_positive"]
    misses = 0
    choices = []
    prior_mixed = None
    compare = plan["qualify_mixed"]
    if active == "mixed" and not compare:
        prior_mixed = cut("mixed", "mixed", budget, target, plan["negative_ratio"])
        if prior_mixed["checkpoint"]:
            choices.append(prior_mixed)
        else:
            compare = True
    if not choices and (active != "legacy" or plan["qualify_positive"]):
        retry = ("positive_retry", max(START_BUDGET, budget / 2), max(1, target // 2))
        for label, dose, count in (("positive", budget, target), retry):
            positive = cut(label, "positive", dose, count)
            if positive["checkpoint"] and (positive_ok or pair(positive)):
                choices.append(positive)
                positive_ok = True
                break
            misses += 1
        if plan["qualify_positive"]:
            last_trial = plan["cycle"]
        compare |= misses > 0 and misses + plan["recent_quality_misses"] >= 2
    comparison_error = None
    if compare:
        try:
            ratio = probe(budget, target)
            if ratio:
                mixed = (prior_mixed if prior_mixed and ratio == plan["negative_ratio"]
                         else cut("mixed_trial", "mixed", budget, target, ratio))
                if mixed["checkpoint"] and mixed["rate"] > max((a["rate"] for a in choices), default=0) and pair(mixed):
                    choices.append(mixed)
        except (ComputeStop, DeadlineReached, TrialTimeLimit, ResourceUnavailable, subprocess.CalledProcessError) as exc:
            if not choices and isinstance(exc, (DeadlineReached, ComputeStop)):
                raise
            comparison_error = str(exc)
        last_mixed = last_trial = plan["cycle"]
    if not choices:
        legacy = cut("legacy", "legacy", plan["legacy_budget"] * 4 / CADENCE, target)
        if legacy["checkpoint"]:
            choices.append(legacy)
    chosen = max(choices, key=lambda a: a["rate"]) if choices else None
    mode = chosen["mode"] if chosen else "legacy"
    return chosen, {"active": mode, "target": target, "next_budget": chosen["next_budget"] if mode != "legacy" else budget,
                    "negative_ratio": chosen["negative_ratio"] if mode == "mixed" else 0., "last_trial": last_trial,
                    "last_mixed": last_mixed, "positive_qualified": positive_ok, "legacy_budget": plan["legacy_budget"],
                    "comparison_error": comparison_error,
                    "recent_quality_misses": 0 if compare or not misses else misses + plan["recent_quality_misses"]}


def run_cycle(root, work, state, settings, compute):
    if (compute is None or compute.deadline is None or settings.get("mode") != "moving"
            or not settings.get("dynamic_recovery") or not settings.get("recovery_profile")):
        raise ValueError("Adaptive deadline pruning needs metered moving-mask recovery and a calendar allocation")
    pin_rollout(root, state)
    clock = work / "compute_start.json"
    if not clock.exists():
        record(clock, meter_stamp(compute, compute.checkpoint()))
    rows = recent(root, state["cycle"])
    plan = cycle_plan(root, work, state, settings, compute, rows)
    values = {**settings, "cut_cadence": CADENCE, "defrost_ratio": DEFROST}
    for key in ("max_rms_wdw", "rms_backfill_cap", "adaptive_cut_target", "negative_budget"):
        values.pop(key, None)
    effective = work / "settings.json"
    if not effective.exists():
        record(effective, {**values, "deadline_adaptive": True, "adaptive_cut_target": plan["target"],
                           "budget": plan["positive_budget"] * CADENCE / 4, "negative_budget":
                           plan["positive_budget"] * plan["negative_ratio"]})
    def cut(label, mode, budget, target, ratio=0.):
        return cut_arm(root, work, state, values, compute, label, mode, budget, target, ratio)

    chosen, policy = choose_arms(plan, cut, lambda arm: pair_arm(root, work, state, values, compute, arm),
                                 lambda b, n: negative_probe(work, state, compute, root, b, n))
    if chosen is None:
        # Reuse the existing guarded fixed-mask rescue, including its paired quality checks.
        rescue = {**values, "budget": plan["legacy_budget"], "max_rms_wdw": 5e-7, "rms_backfill_cap": 3e-6}
        (cp, end, run, reason, used), decision_work = reanchor(
            root, work, f"fast_c{plan['cycle']:03d}_deadline_rescue", state, rescue, compute, 0)
        chosen = {"mode": "legacy", "checkpoint": str(cp), "run": run.name, "step": end, "reason": reason,
                  "budget_per_cut": used * 4 / CADENCE, "recovery": read(decision_work / "reanchor.json")["recovery_horizon"]}
        policy["legacy_budget"] = used
    return publish(root, work, state, values, compute, clock, rows, plan, chosen, policy)


def verify_registered_acceptance(work, state, sustained, checkpoint, step, total, live, net):
    from pruning_bounded import (
        control_reference,
        observed_full_recovery,
        same_checkpoint_masks,
        saved_mask_removals_match,
    )
    from pruning_sustained import (
        published_sustained_policy,
        registered_pair_receipt,
        registered_winner,
    )

    midpoint = "recovered_midpoint_sha256" in sustained
    low_lr = "low_lr_recovery_sha256" in sustained
    reanchored = "reanchored_comparison_sha256" in sustained
    if reanchored:
        from pruning_reanchored import registered_reanchored_decision

        arm, plan = registered_reanchored_decision(work, state)
        if published_sustained_policy(plan) != sustained:
            raise ValueError("Acceptance differs from the reanchored comparison registration")
    elif low_lr:
        from pruning_low_lr_recovery import registered_low_lr_decision

        arm, plan = registered_low_lr_decision(work, state)
        if published_sustained_policy(plan) != sustained:
            raise ValueError("Acceptance differs from the low-LR recovery registration")
    elif midpoint:
        from pruning_recovered_average import registered_midpoint_decision

        arm, plan, pair = registered_midpoint_decision(work, state)
        if (published_sustained_policy(plan) != sustained
                or not same_checkpoint_masks(Path(state["checkpoint"]), Path(pair["controls"][0]["checkpoint"]))):
            raise ValueError("Acceptance differs from the recovered midpoint registration or reference mask")
    else:
        plan, arm = registered_winner(work, state, sustained)
    physical = sum(row["pos_n"] for row in arm["cuts"]) - sum(row["restored"] for row in arm["defrosts"])
    if ((arm["checkpoint"], arm["step"], arm["net"]) != (str(checkpoint), step, net)
            or state["live_weights"] - live != net
            or not saved_mask_removals_match(Path(state["checkpoint"]), checkpoint, total,
                                              state["live_weights"], live, physical)):
        raise ValueError("Acceptance differs from the physical mask of the registered pruning winner")
    if reanchored or low_lr:
        return plan["deadline"]
    average = plan.get("identity", {}).get("averaging")
    if not midpoint:
        pair = (registered_pair_receipt(work, state, plan, arm) if average is not None
                else read(work / f"{arm['run']}_pair.json"))
    reference_history = None
    if average is not None:
        reference = Path(pair["control"])
        boundary, every = average["start"], average["interval"]
        stage = average.get("staged_endpoint")
        coverage = pair["control_coverage_end"] if stage is not None else average["end"]
        steps = range(step - 2 * every, step + 1, every)
        deterministic_holdout = average.get("deterministic_recovery_holdout", False)
        if (complete_checkpoint(reference.parents[1], coverage).resolve() != reference
                or not same_checkpoint_masks(Path(state["checkpoint"]), reference)
                or not observed_full_recovery(reference.parents[1], boundary, steps, deterministic_holdout=deterministic_holdout)
                or not observed_full_recovery(checkpoint.parents[1], boundary, steps, moving=True,
                                              deterministic_holdout=deterministic_holdout)):
            raise ValueError("Acceptance differs from the original averaged holdouts or reference mask")
        if stage is not None:
            config = read(checkpoint.parents[1] / "config.json")["train"]
            configured_stage = None if arm.get("full_reference_at_launch") else stage
            reference_history = holdout(reference.parents[1], through_step=coverage)
            registered = arm["paired_holdout"]
            covered = range(registered[0]["step"], coverage + 1, every)
            actual = [{"step": s, "loss": reference_history[s]["loss"], "top1": reference_history[s]["top1"]} for s in covered]
            if (config.get("staged_endpoint") != configured_stage or config["recovery"]["paired_holdout"] != actual
                    or [row for row in actual if row["step"] <= stage] != registered):
                raise ValueError("Acceptance changed the staged candidate's registered reference coverage")
    if reference_history is None:
        reference_history = control_reference(pair["controls"])
    passed, window = matched_window(holdout(checkpoint.parents[1]), reference_history, step)
    if not passed or window != pair["window"]:
        raise ValueError("Acceptance differs from the matched holdout of the registered pruning winner")
    tail = sustained.get("tail")
    continuation = sustained.get("rolling", tail)
    if continuation and continuation["candidate"] == arm:
        source = Path(tail["request"]["checkpoint"])
        resumed = Path(continuation["request"]["checkpoint"])
        config = read(checkpoint.parents[1] / "config.json")
        original_pair = read(work / f"{source.parents[1].name}_pair.json")
        if (config["init"]["ckpt"] != str(resumed) or not same_checkpoint_masks(source, checkpoint)
                or resumed != source and not same_checkpoint_masks(source, resumed)
                or matched_window(holdout(source.parents[1]), control_reference(original_pair["controls"]),
                                  tail["request"]["step"]) != (False, original_pair["window"])):
            raise ValueError("Acceptance differs from the original mask or quality measurements of the registered tail")
    return plan["deadline"]


def publish(root, work, state, values, compute, clock, rows, plan, chosen, policy):
    cp = Path(chosen["checkpoint"])
    run, end = cp.parents[1], chosen["step"]
    if (complete_checkpoint(run, end).resolve() != cp or not acceptable(run, end, values["max_loss"], values["min_top1"])
            or compression(run, end) <= state["compression"]):
        raise ValueError("Deadline candidate differs from its passing endpoint")
    total = values["prunable_weights"]
    ratio = compression(run, end)
    live = round(total / ratio)
    net = state["live_weights"] - live
    sustained = policy.get("sustained", {})
    if "registration_sha256" in sustained and (
        verify_registered_acceptance(work, state, sustained, cp, end, total, live, net) != compute.deadline
    ):
        raise ValueError("Acceptance has a different registered deadline")
    remaining = compute.checkpoint()
    cost = charged_since(compute, read(clock), remaining)
    result = {"initial": state["initial"], "cycle": plan["cycle"], "step": end, "checkpoint": str(cp),
              "previous_checkpoint": state["checkpoint"], "budget": chosen["budget_per_cut"] * chosen.get("cut_cadence", CADENCE) / 4,
              "attempt": chosen["recovery"]["attempt"], "reason": chosen["reason"], "compression": ratio,
              "holdout": holdout(run)[end], "recovery_horizon": chosen["recovery"], "live_weights": live, "net_removed": net,
              "cycle_compute_seconds": cost, "accepted_weights_per_hour": net * 3600 / cost if cost > 0 else None,
              "required_weights_per_hour": max(0, live - total // 20) * 3600 / remaining if remaining > 0 else None,
              "wall_start": plan["wall_start"], "deadline_policy": policy}
    if policy.get("bounded"):
        start = read(root / "bounded_pruning/rollback/accepted.json")
    now = time.time()
    if compute.deadline is not None and now >= compute.deadline:
        raise ComputeStop("The calendar deadline arrived before checkpoint acceptance")
    result["accepted_at"] = now
    result["calendar_weights_per_hour"] = net * 3600 / max(1., now - plan["wall_start"])
    result["pace"] = pace([*rows, result], total, compute.deadline)
    if policy.get("bounded"):
        previous_windows = result["pace"].pop("sustained")
        result["pace"]["last_two_windows_on_pace"] = (
            sustained["qualified_windows"] >= 2 if "registration_sha256" in sustained else previous_windows)
        if "progressive" in policy:
            windows = policy["progressive"]["windows"]
            result["pace"]["four"] = windows
            result["pace"]["last_two_windows_on_pace"] = len(windows) == 2 and all(row["on_pace"] for row in windows)
        result["rollout"] = rollout_progress(root, result, now, start=start)
        result["deadline_outlook"] = ("target_reached" if live <= total // 20 else "deadline_reached" if remaining <= 0
                                      else "on_pace_so_far" if (sustained.get("phase") != "production_below_target"
                                                               and result["calendar_weights_per_hour"] >= result["required_weights_per_hour"])
                                      else "below_required_rate")
    acceptance = work / "accepted.json"
    if compute.deadline is None:
        record(acceptance, result)
    else:
        staged = acceptance.with_suffix(".tmp")
        staged.write_text(json.dumps(result, indent=2))
        if time.time() >= compute.deadline:
            staged.replace(work / "acceptance_after_deadline.json")
            raise ComputeStop("The calendar deadline arrived while saving checkpoint acceptance")
        staged.replace(acceptance)
        if "registration_sha256" in sustained:
            from pruning_sustained import committed_before

            if not committed_before(work, result, compute.deadline):
                raise ComputeStop("The registered acceptance was committed after the calendar deadline")
    print(f"Accepted deadline cycle {plan['cycle']} ({policy['active']}): {net:,} net, {result['compression']:.5f}x, "
          f"top-1 {result['holdout']['top1']:.2%}, pace {result['pace']}", flush=True)
    return result
