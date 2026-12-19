"""Start the weekly campaign only from a passing current-parent comparison."""

import argparse
import errno
import json
import math
import os
import signal
import time
from datetime import datetime
from pathlib import Path

from fast_pruning import (
    compression,
    pending_dynamic_acceptance,
    record,
    run_campaign,
    unattended_recovery_enabled,
)
from pruning_campaign import ServiceStop, stop_campaign
from pruning_compute import CHECKPOINT_GRACE_SECONDS, ComputeBudget
from pruning_pilot import complete_checkpoint, holdout

from sparsify.pruning.reconstruction import BLOCK_METHODS

PRUNABLE_WEIGHTS = 295_889_472
WEEK_SECONDS = 168 * 3600


def select_endpoint(comparison, charged_seconds, *, mode="fixed", resume=False, deadline=None):
    if mode == "fixed":
        arm = comparison.get("once", {})
        window = arm.get("recovery", {}).get("2000", {})
        endpoint = arm.get("endpoints", {}).get("2000", {})
        passed = (
            window.get("passed")
            and comparison["selection_info"].get("group", "global") == "global"
        )
    else:
        endpoint = comparison
        passed = comparison.get("passed")
    if not endpoint or not passed:
        return None
    if resume:
        return endpoint
    remaining = WEEK_SECONDS - charged_seconds if deadline is None else deadline - time.time()
    return endpoint if remaining > 0 and meets_rate(endpoint, remaining) else None


def meets_rate(endpoint, remaining):
    ratio = endpoint["compression"]
    measured = endpoint["accepted_weights_per_hour"]
    live = round(PRUNABLE_WEIGHTS / ratio)
    required = max(0, live - PRUNABLE_WEIGHTS // 20) * 3600 / remaining
    return measured is not None and math.isfinite(measured) and measured >= required


def requested_control_extension(root, stop, cursor):
    """Resume one specifically requested, unresolved unchanged-mask recovery."""
    if stop.get("reason") != "Unchanged-mask control failed its density or quality check":
        return False
    if not isinstance(cursor, dict) or type(cursor.get("cycle")) is not int or not cursor.get("checkpoint"):
        return False
    work = root / f"cycle_{cursor['cycle'] + 1:03d}"
    request_path = work / "control_extension_request.json"
    control_path = work / "control.json"
    if (work / "control_extension.json").exists():
        return False
    try:
        request = json.loads(request_path.read_text())
        control = json.loads(control_path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    return (
        isinstance(control, dict) and isinstance(request, dict) and type(request.get("max_steps")) is int
        and control.get("passed") is False and control.get("same_density") is True
        and control.get("source") == cursor["checkpoint"] and bool(control.get("checkpoint"))
        and request == {
            "source": cursor["checkpoint"], "control_checkpoint": control["checkpoint"], "max_steps": 1250,
        }
    )


def recoverable_quality_stop(root, reason, cursor):
    """Admit an existing ordinary rejection only when it belongs to this cursor."""
    if not unattended_recovery_enabled(json.loads((root / "settings.json").read_text())):
        return False
    if not isinstance(cursor, dict) or type(cursor.get("cycle")) is not int or not cursor.get("checkpoint"):
        return False
    work = root / f"cycle_{cursor['cycle'] + 1:03d}"
    try:
        control = json.loads((work / "control.json").read_text())
        if control.get("source") != cursor["checkpoint"] or control.get("same_density") is not True:
            return False
        if reason == "Unchanged-mask control failed its density or quality check":
            return control.get("passed") is False
        if reason == "Unchanged-mask control extension failed its density or quality check":
            extension = json.loads((work / "control_extension.json").read_text())
            return extension.get("passed") is False and extension.get("same_density") is True
        decision = json.loads((work / "reanchor.json").read_text())
        if decision.get("passed") is not False:
            return False
        if reason == "The reanchored cut missed the three paired control checks":
            return bool(decision.get("reference") and decision.get("cut_run") and decision.get("step"))
        return reason == "One cut from the recovered parent missed quality or net compression" and not decision.get("reference")
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def verified_legacy_control_stop(root, cursor):
    """Recheck a count-based rejection against the saved control for this exact parent."""
    from pruning_bounded import read, same_checkpoint_masks

    try:
        cycle = cursor["cycle"] + 1
        work = root / f"cycle_{cycle:03d}"
        if read(work / "bounded_plan.json")["source"] != cursor["checkpoint"]:
            return False
        chain = work / "bounded_controls.json"
        segments = read(chain) if chain.is_file() else []
        source, start = (segments[-1]["checkpoint"], segments[-1]["end"]) if segments else (cursor["checkpoint"], cursor["step"])
        for path in work.glob("bounded_*_*/arm.json"):
            arm = read(path)
            end = arm["step"]
            if not arm["checkpoint"] or arm["source"] != cursor["checkpoint"] or end <= start:
                continue
            run = root / f"fast_c{cycle:03d}_bounded_control_{start}_{end}"
            endpoint = run / "ckpt" / f"step_{end:08d}"
            if ((endpoint / "halt.pt").is_file() and read(run / "config.json")["init"]["ckpt"] == source
                    and compression(run, end) != cursor["compression"]):
                return same_checkpoint_masks(Path(cursor["checkpoint"]), endpoint)
    except (OSError, KeyError, ValueError, TypeError, StopIteration, RuntimeError):
        return False
    return False


def verified_rank_pack_stop(root, cursor, stop, deadline):
    """Resume the corrected rank comparison only after verifying its original pack inputs."""
    from pruning_bounded import (
        MARGIN_WINDOW_PLAN,
        continuous_pack_options,
        cutting_settings_from_fixed_recovery,
        margin_window_plan,
        prepare_pack,
        read,
    )

    if (stop.get("reason") != "Frozen reconstruction inputs do not match this branch"
            or deadline is None or deadline - time.time() <= CHECKPOINT_GRACE_SECONDS):
        return False
    try:
        cycle = cursor["cycle"] + 1
        work = root / f"cycle_{cycle:03d}"
        phase = work / "bounded_margin_window"
        run = root / f"fast_c{cycle:03d}_deadline_bounded_margin_window"
        if not (phase / "phase_clock.json").is_file() or (phase / "rank_clock.json").exists() or run.exists():
            return False
        request = read(work / MARGIN_WINDOW_PLAN)
        settings = cutting_settings_from_fixed_recovery(cursor, read(work / "bounded_settings.json"))
        if ("averaged_recovery_rank_temperature" not in request or request["source"] != cursor["checkpoint"]
                or request != margin_window_plan(root, work, cursor, settings, deadline)):
            return False
        saved = Path(request["pool_tier"]["pack"])
        recipe = {"bounded_label_smoothing": 0., "bounded_train_img_size": request["train_img_size"]}
        options = continuous_pack_options(cursor["checkpoint"], settings, recipe, rank_replay=True)
        pack = prepare_pack(root, saved.parent, cursor["checkpoint"], request["dose"], None, lambda: 0., filename=saved.name, **options)
        return pack["sha256"] == request["pool_tier"]["sha256"]
    except (OSError, KeyError, ValueError, TypeError, RuntimeError):
        return False


def verified_unused_continuous_recovery_stop(root, cursor, stop, deadline):
    """Retry the known redundant-LR rejection only before the trainer ran."""
    from pruning_bounded import (
        CONTINUOUS_STAGE_BALANCED_PHASE,
        CONTINUOUS_STAGE_BALANCED_PLAN,
        read,
    )

    if (stop.get("reason") != "Averaged recovery LR requires bounded moving-mask averaging and a scheduled lower LR"
            or deadline is None or deadline - time.time() <= CHECKPOINT_GRACE_SECONDS):
        return False
    try:
        cycle = cursor["cycle"] + 1
        work = root / f"cycle_{cycle:03d}"
        phase = work / CONTINUOUS_STAGE_BALANCED_PHASE
        run = root / f"fast_c{cycle:03d}_deadline_{CONTINUOUS_STAGE_BALANCED_PHASE}"
        if (phase / "arm.json").exists() or not run.is_dir() or any(run.iterdir()):
            return False
        plan = read(work / CONTINUOUS_STAGE_BALANCED_PLAN)
        recovery = read(phase / "recovery_plan.json")
        recipe = recovery["recipe"]
        return (plan["source"] == cursor["checkpoint"] and plan.get("continuous_stage_balanced_recovery") is True
                and (recovery["source"], recovery["step"]) == (plan["anchor_checkpoint"], plan["anchor_step"])
                and recipe["recovery_profile"] == "baseline" and recipe["averaged_fixed_tail_blocks"] is None
                and 0 < recipe["extension_lr"] == recipe["averaged_recovery_lr"] == plan["averaged_recovery_lr"] < recipe["training_lr"])
    except (OSError, KeyError, ValueError, TypeError, RuntimeError):
        return False


def request_post_stop_split(root, config, cursor, reason, deadline):
    if config.get("sustained_window"):
        return False
    from pruning_bounded import (
        ALLOCATION_ENDPOINT_PLAN,
        ALLOCATION_ENDPOINT_RESULT,
        ALLOCATION_RISK_PLAN,
        ALLOCATION_RISK_RESULT,
        ALLOCATION_TAIL_PLAN,
        ALLOCATION_TAIL_RESULT,
        BOUNDED_COMPARISON_TIMEOUT,
        CE_SPLIT_TAIL_PLAN,
        COMPARE_SECONDS,
        CONTINUOUS_CE_PLAN,
        CONTINUOUS_CE_RESULT,
        DROPOUT_TRIAL_PLAN,
        EARLY_CE_SPLIT_PLAN,
        INCUMBENT_RECOVERY_PATH,
        INTERMEDIATE_CE_SPLIT_PLAN,
        LATE_PLAIN_TAIL_PLAN,
        LATE_PLAIN_TAIL_RESULT,
        MARGIN_WINDOW_RESULT,
        MOVING_RANK_WINDOW_RESULT,
        PLAIN_CE_TRIAL_PLAN,
        POST_STOP_SPLIT_PLAN,
        RECOVERED_ANCHOR_PLAN,
        RECOVERED_ANCHOR_REPAIR,
        ROW_ACTIVATION_SPLIT_PLAN,
        ROW_ADAPTIVE_SPLIT_PLAN,
        ROW_AFFINE_RECOVERY_PLAN,
        ROW_CAPPED_SPLIT_PLAN,
        ROW_CARRY_SPLIT_PLAN,
        ROW_COMPENSATION_SPLIT_PLAN,
        ROW_FULL_RECOVERY_PLAN,
        ROW_LIVE_ACTIVATION_PLAN,
        ROW_LOCAL_COMPENSATION_PLAN,
        ROW_LOW_RECOVERY_PLAN,
        ROW_MAXIMUM_PANEL_PLAN,
        ROW_MINIMUM_SPEND_PLAN,
        ROW_PANEL_BASELINE_PLAN,
        ROW_PROJECTED_SPLIT_PLAN,
        ROW_RECENT_DEFROST_PLAN,
        ROW_REFRESH_SPLIT_PLAN,
        ROW_SPEND_MARGIN_PLAN,
        ROW_STRENGTH_SPLIT_PLAN,
        ROW_TRAINING_PANEL_PLAN,
        SCORE_PANEL_PLAN,
        SCORE_PANEL_RESULT,
        SCORE_POOL_PLAN,
        SCORE_POOL_RESULT,
        SIGNED_ALLOCATION_PLAN,
        SIGNED_ALLOCATION_RESULT,
        SMOOTHED_ALLOCATION_PLAN,
        SMOOTHED_ALLOCATION_RESULT,
        SMOOTHED_ALLOCATION_TAIL_PLAN,
        SMOOTHED_ALLOCATION_TAIL_RESULT,
        SMOOTHED_ENERGY_PAIRED_MISS,
        SMOOTHED_ENERGY_PLAN,
        SMOOTHED_ENERGY_RECOVERY_MISS,
        SMOOTHED_ENERGY_RESULT,
        SWITCHED_CE_TAIL,
        TRAINING_CROP_AVERAGE_PAIRED_MISS,
        TRAINING_CROP_AVERAGE_PLAN,
        TRAINING_CROP_AVERAGE_RESULT,
        TRAINING_CROP_CARRY_COUNT_MISS,
        TRAINING_CROP_CARRY_PLAN,
        TRAINING_CROP_CARRY_RESULT,
        TRAINING_CROP_CEILING_MISSES,
        TRAINING_CROP_CEILING_PLAN,
        TRAINING_CROP_CEILING_RESULT,
        TRAINING_CROP_COUNT_MISS,
        TRAINING_CROP_NUMERIC_PLAN,
        TRAINING_CROP_PLAN,
        TRAINING_CROP_RESULT,
        TRAINING_CROP_RETRY_PLAN,
        TRAINING_CROP_RETRY_RESULT,
        TRAINING_CROP_STAGED_ENDPOINT_PLAN,
        TRAINING_CROP_STAGED_ENDPOINT_RESULT,
        TRAINING_CROP_STAGED_PAIRED_MISS,
        TRAINING_CROP_STAGED_PLAN,
        TRAINING_CROP_STAGED_RECOVERY_MISS,
        TRAINING_CROP_STAGED_RESULT,
        TRAINING_CROP_STAGED_TAIL_MISS,
        TRAINING_CROP_STAGED_TAIL_PLAN,
        TRAINING_CROP_STAGED_TAIL_RESULT,
        TRIMMED_CE_SPLIT_PLAN,
        TRIMMED_EARLY_HEAD_PLAN,
        TRIMMED_HEAD_PLAN,
        TRIMMED_REFRESH_PLAN,
        TRIMMED_STABILIZATION_PLAN,
        allocation_endpoint_plan,
        allocation_risk_plan,
        allocation_tail_plan,
        attenuated_feature_plan,
        compensated_return_plan,
        continuous_ce_plan,
        continuous_stage_balanced_recovery_plan,
        cutting_settings_from_fixed_recovery,
        dropout_reference_evidence,
        early_ce_split_plan,
        energy_bounded_consensus_feature_plan,
        fixed_feature_tail_plan,
        historical_curvature_plan,
        integrated_feature_extension_plan,
        integrated_feature_plan,
        intermediate_ce_split_plan,
        live_consensus_feature_plan,
        long_ramp_stage_balanced_plan,
        margin_window_plan,
        moving_rank_window_plan,
        paired_tail_checkpoint_plan,
        paired_tail_paths,
        partial_defrost_resume_plan,
        plain_ce_reference_evidence,
        plain_ce_trial_plan,
        post_stop_split_plan,
        postmask_return_plan,
        reanchored_feature_plan,
        recovered_anchor_plan,
        recovered_anchor_reference_evidence,
        recovered_anchor_repair,
        row_activation_split_plan,
        row_adaptive_split_plan,
        row_affine_recovery_plan,
        row_capped_split_plan,
        row_carry_split_plan,
        row_compensation_split_plan,
        row_full_recovery_plan,
        row_live_activation_plan,
        row_local_compensation_plan,
        row_low_recovery_plan,
        row_maximum_panel_plan,
        row_minimum_spend_plan,
        row_panel_baseline_plan,
        row_projected_split_plan,
        row_recent_defrost_plan,
        row_refresh_split_plan,
        row_spend_margin_plan,
        row_strength_split_plan,
        row_training_panel_plan,
        saved_moving_rank_plan,
        saved_split_count_miss,
        score_panel_plan,
        score_pool_plan,
        signed_allocation_plan,
        signed_mask_repair_plan,
        smoothed_allocation_plan,
        smoothed_energy_plan,
        split_dropout_plan,
        split_extension_plan,
        stage_balanced_feature_plan,
        stage_balanced_full_tail_plan,
        stage_balanced_saved_tail_plan,
        targeted_feature_tail_plan,
        training_crop_average_plan,
        training_crop_carry_plan,
        training_crop_ceiling_plan,
        training_crop_numeric_plan,
        training_crop_plan,
        training_crop_retry_plan,
        training_crop_staged_endpoint_plan,
        training_crop_staged_plan,
        trimmed_ce_split_plan,
        trimmed_early_head_plan,
        trimmed_head_recovery_plan,
        trimmed_refresh_plan,
        trimmed_stabilization_plan,
        wider_feature_tail_plan,
    )

    try:
        cycle = cursor["cycle"] + 1
        work = root / f"cycle_{cycle:03d}"
        blocker_path = work / "bounded_blocker.json"
        if (blocker_path.is_file() and ((work / INCUMBENT_RECOVERY_PATH).is_file() or (work / "bounded_incumbent_curvature/arm.json").is_file())
                and not (work / MARGIN_WINDOW_RESULT).is_file() and deadline is not None
                and deadline - time.time() > CHECKPOINT_GRACE_SECONDS + 25):
            blocker = json.loads(blocker_path.read_text())
            if (blocker["source"] == cursor["checkpoint"]
                    and reason == f"Bounded pruning has no qualified branch: {blocker['reason']}. See {blocker_path}"):
                settings = json.loads((work / "bounded_settings.json").read_text())
                settings = cutting_settings_from_fixed_recovery(cursor, settings)
                if margin_window_plan(root, work, cursor, settings, deadline) is not None:
                    return True
        if (blocker_path.is_file() and (work / MARGIN_WINDOW_RESULT).is_file() and (work / "bounded_settings.json").is_file()
                and not (work / MOVING_RANK_WINDOW_RESULT).is_file() and deadline is not None
                and deadline - time.time() > CHECKPOINT_GRACE_SECONDS + 25):
            blocked = json.loads(blocker_path.read_text())
            if (blocked["source"] == cursor["checkpoint"]
                    and reason == f"Bounded pruning has no qualified branch: {blocked['reason']}. See {blocker_path}"):
                settings = json.loads((work / "bounded_settings.json").read_text())
                settings = cutting_settings_from_fixed_recovery(cursor, settings)
                if moving_rank_window_plan(root, work, cursor, settings, deadline) is not None:
                    return True
        if (blocker_path.is_file() and (work / MOVING_RANK_WINDOW_RESULT).is_file()
                and (work / "bounded_settings.json").is_file()):
            blocked = json.loads(blocker_path.read_text())
            expected = f"Bounded pruning has no qualified branch: {blocked['reason']}. See {blocker_path}"
            if blocked["source"] == cursor["checkpoint"] and reason == expected:
                settings = json.loads((work / "bounded_settings.json").read_text())
                settings = cutting_settings_from_fixed_recovery(cursor, settings)
                if (saved_moving_rank_plan(root, work, cursor, settings, deadline) is not None
                        or fixed_feature_tail_plan(root, work, cursor, settings, deadline) is not None
                        or partial_defrost_resume_plan(root, work, cursor, settings, deadline) is not None
                        or historical_curvature_plan(root, work, cursor, settings, deadline) is not None
                        or integrated_feature_plan(root, work, cursor, settings, deadline) is not None
                        or integrated_feature_extension_plan(root, work, cursor, settings, deadline) is not None
                        or wider_feature_tail_plan(root, work, cursor, settings, deadline) is not None
                        or signed_mask_repair_plan(root, work, cursor, settings, deadline) is not None
                        or reanchored_feature_plan(root, work, cursor, settings, deadline) is not None
                        or attenuated_feature_plan(root, work, cursor, settings, deadline) is not None
                        or live_consensus_feature_plan(root, work, cursor, settings, deadline) is not None
                        or targeted_feature_tail_plan(root, work, cursor, settings, deadline) is not None
                        or energy_bounded_consensus_feature_plan(root, work, cursor, settings, deadline) is not None
                        or stage_balanced_feature_plan(root, work, cursor, settings, deadline) is not None
                        or stage_balanced_saved_tail_plan(root, work, cursor, settings, deadline) is not None
                        or stage_balanced_full_tail_plan(root, work, cursor, settings, deadline) is not None
                        or continuous_stage_balanced_recovery_plan(root, work, cursor, settings, deadline) is not None
                        or long_ramp_stage_balanced_plan(root, work, cursor, settings, deadline) is not None
                        or postmask_return_plan(root, work, cursor, deadline) is not None
                        or compensated_return_plan(root, work, cursor, settings, deadline) is not None):
                    return True
        if reason == f"Bounded pruning has no qualified branch: {BOUNDED_COMPARISON_TIMEOUT}. See {blocker_path}":
            blocker = json.loads(blocker_path.read_text())
            prior = cursor.get("deadline_policy", {})
            return (deadline is not None and deadline - time.time() > CHECKPOINT_GRACE_SECONDS + 25
                    and prior.get("bounded") is True and prior.get("active") in BLOCK_METHODS
                    and not (work / INCUMBENT_RECOVERY_PATH).is_file()
                    and (blocker["source"], blocker["reason"]) == (cursor["checkpoint"], BOUNDED_COMPARISON_TIMEOUT)
                    and blocker.get("occupied_seconds", 0.) >= COMPARE_SECONDS - 20)
        if reason == TRAINING_CROP_AVERAGE_PAIRED_MISS:
            settings = json.loads((work / "bounded_settings.json").read_text())
            ready = training_crop_numeric_plan(root, work, cursor, settings, deadline)
            if ready is not None:
                path = work / TRAINING_CROP_NUMERIC_PLAN
                if path.is_file():
                    return json.loads(path.read_text()) == ready
                record(path, ready)
                return True
        for blockers, filename, result, planner in (
            ({TRAINING_CROP_STAGED_TAIL_MISS}, TRAINING_CROP_AVERAGE_PLAN, TRAINING_CROP_AVERAGE_RESULT, training_crop_average_plan),
            ({TRAINING_CROP_STAGED_PAIRED_MISS}, TRAINING_CROP_STAGED_TAIL_PLAN, TRAINING_CROP_STAGED_TAIL_RESULT,
             lambda *args: allocation_tail_plan(*args, staged=True)),
            ({TRAINING_CROP_STAGED_RECOVERY_MISS}, TRAINING_CROP_STAGED_ENDPOINT_PLAN, TRAINING_CROP_STAGED_ENDPOINT_RESULT,
             training_crop_staged_endpoint_plan),
            (TRAINING_CROP_CEILING_MISSES, TRAINING_CROP_STAGED_PLAN, TRAINING_CROP_STAGED_RESULT, training_crop_staged_plan),
            ({TRAINING_CROP_CARRY_COUNT_MISS}, TRAINING_CROP_CEILING_PLAN, TRAINING_CROP_CEILING_RESULT, training_crop_ceiling_plan),
            ({TRAINING_CROP_COUNT_MISS}, TRAINING_CROP_CARRY_PLAN, TRAINING_CROP_CARRY_RESULT, training_crop_carry_plan),
        ):
            if not isinstance(reason, str) or reason not in blockers or (work / result).is_file():
                continue
            settings = json.loads((work / "bounded_settings.json").read_text())
            ready = planner(root, work, cursor, settings, deadline)
            if ready is not None:
                path = work / filename
                if path.is_file():
                    return json.loads(path.read_text()) == ready
                record(path, ready)
                return True
        if (isinstance(reason, str) and reason.startswith("Training crop trial failed: Command ")
                and not (work / TRAINING_CROP_RETRY_RESULT).is_file()):
            failed = json.loads((work / TRAINING_CROP_RESULT).read_text())
            settings = json.loads((work / "bounded_settings.json").read_text())
            ready = training_crop_retry_plan(root, work, cursor, settings, deadline)
            if failed["reason"] == reason and ready is not None:
                path = work / TRAINING_CROP_RETRY_PLAN
                if path.is_file():
                    return json.loads(path.read_text()) == ready
                record(path, ready)
                return True
        if reason == "Allocation tail failed matched holdout" and not (work / TRAINING_CROP_RESULT).is_file():
            settings = json.loads((work / "bounded_settings.json").read_text())
            ready = training_crop_plan(root, work, cursor, settings, deadline)
            if ready is not None:
                path = work / TRAINING_CROP_PLAN
                if path.is_file():
                    return json.loads(path.read_text()) == ready
                record(path, ready)
                return True
        smoothed = work / SMOOTHED_ALLOCATION_PLAN
        if smoothed.is_file() and not (work / SMOOTHED_ALLOCATION_RESULT).is_file():
            settings = json.loads((work / "bounded_settings.json").read_text())
            if smoothed_allocation_plan(root, work, cursor, settings, deadline) == json.loads(smoothed.read_text()):
                return True
        allocation_tails = {
            "Continuous CE trial failed: matched holdout": (ALLOCATION_TAIL_PLAN, ALLOCATION_TAIL_RESULT, {}),
            "Smoothed allocation trial failed: matched holdout": (
                SMOOTHED_ALLOCATION_TAIL_PLAN, SMOOTHED_ALLOCATION_TAIL_RESULT, {"smoothed": True},
            ),
            SMOOTHED_ENERGY_PAIRED_MISS: (LATE_PLAIN_TAIL_PLAN, LATE_PLAIN_TAIL_RESULT, {"after_energy": True}),
            SMOOTHED_ENERGY_RECOVERY_MISS: (LATE_PLAIN_TAIL_PLAN, LATE_PLAIN_TAIL_RESULT, {"after_energy": True}),
        }
        if reason in allocation_tails:
            tail_name, result_name, options = allocation_tails[reason]
            if not (work / result_name).is_file():
                settings = json.loads((work / "bounded_settings.json").read_text())
                ready = allocation_tail_plan(root, work, cursor, settings, deadline, **options)
                if ready is not None:
                    tail = work / tail_name
                    if tail.is_file():
                        return json.loads(tail.read_text()) == ready
                    record(tail, ready)
                    return True
        if reason == "Smoothed allocation trial failed: matched holdout" and not (work / SMOOTHED_ENERGY_RESULT).is_file():
            settings = json.loads((work / "bounded_settings.json").read_text())
            ready = smoothed_energy_plan(root, work, cursor, settings, deadline)
            if ready is not None:
                path = work / SMOOTHED_ENERGY_PLAN
                if path.is_file():
                    return json.loads(path.read_text()) == ready
                record(path, ready)
                return True
        endpoint = work / ALLOCATION_ENDPOINT_PLAN
        if not (work / ALLOCATION_ENDPOINT_RESULT).is_file() and (work / ALLOCATION_RISK_RESULT).is_file():
            settings = json.loads((work / "bounded_settings.json").read_text())
            ready = allocation_endpoint_plan(root, work, cursor, settings, deadline)
            if ready is not None:
                if endpoint.is_file():
                    return json.loads(endpoint.read_text()) == ready
                record(endpoint, ready)
                return True
        risk = work / ALLOCATION_RISK_PLAN
        if risk.is_file() and not (work / ALLOCATION_RISK_RESULT).is_file():
            saved = json.loads(risk.read_text())
            settings = json.loads((work / "bounded_settings.json").read_text())
            if allocation_risk_plan(root, work, cursor, settings, deadline, observed_cuts=saved["allocation_cuts"]) == saved:
                return True
        allocation = work / SIGNED_ALLOCATION_PLAN
        if allocation.is_file() and not (work / SIGNED_ALLOCATION_RESULT).is_file():
            settings = json.loads((work / "bounded_settings.json").read_text())
            if signed_allocation_plan(root, work, cursor, settings, deadline) == json.loads(allocation.read_text()):
                return True
        panel = work / SCORE_PANEL_PLAN
        if panel.is_file() and not (work / SCORE_PANEL_RESULT).is_file():
            saved = json.loads(panel.read_text())
            settings = json.loads((work / "bounded_settings.json").read_text())
            if score_panel_plan(root, work, cursor, settings, deadline, observed_cuts=saved["score_pool_cuts"]) == saved:
                return True
        pool = work / SCORE_POOL_PLAN
        if pool.is_file() and not (work / SCORE_POOL_RESULT).is_file():
            saved = json.loads(pool.read_text())
            settings = json.loads((work / "bounded_settings.json").read_text())
            if score_pool_plan(root, work, cursor, settings, deadline) == saved:
                return True
        continuing_ce = work / CONTINUOUS_CE_PLAN
        if continuing_ce.is_file() and not (work / CONTINUOUS_CE_RESULT).is_file():
            saved = json.loads(continuing_ce.read_text())
            settings = json.loads((work / "bounded_settings.json").read_text())
            if continuous_ce_plan(root, work, cursor, settings, deadline, observed_cuts=saved["observed_cuts"]) == saved:
                return True
        if reason == "Earlier CE switch failed: absolute holdout":
            intermediate = intermediate_ce_split_plan(root, work, cursor, deadline)
            if intermediate is not None:
                path = work / INTERMEDIATE_CE_SPLIT_PLAN
                if path.is_file():
                    return json.loads(path.read_text()) == intermediate
                record(path, intermediate)
                return True
        switched = work / SWITCHED_CE_TAIL
        if switched.is_file() and json.loads(switched.read_text())["failed_match"] == reason:
            early = early_ce_split_plan(root, work, cursor, deadline)
            if early is not None:
                path = work / EARLY_CE_SPLIT_PLAN
                if path.is_file():
                    return json.loads(path.read_text()) == early
                record(path, early)
                return True
        repair = recovered_anchor_repair(root, work, cursor, deadline, reason)
        if repair is not None:
            path = work / RECOVERED_ANCHOR_REPAIR
            if path.is_file():
                return json.loads(path.read_text()) == repair
            record(path, repair)
            return True
        if dropout_reference_evidence(root, work, cursor, deadline, reason) is not None:
            return True
        if recovered_anchor_reference_evidence(root, work, cursor, deadline, reason) is not None:
            return True
        if plain_ce_reference_evidence(root, work, cursor, deadline, reason) is not None:
            return True
        live_activation = row_live_activation_plan(root, work, cursor, deadline, reason)
        if live_activation is not None:
            path = work / ROW_LIVE_ACTIVATION_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == live_activation
            record(path, live_activation)
            return True
        activation = row_activation_split_plan(root, work, cursor, deadline, reason)
        if activation is not None:
            path = work / ROW_ACTIVATION_SPLIT_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == activation
            record(path, activation)
            return True
        panel_baseline = row_panel_baseline_plan(root, work, cursor, deadline, reason)
        if panel_baseline is not None:
            path = work / ROW_PANEL_BASELINE_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == panel_baseline
            record(path, panel_baseline)
            return True
        lower_lr = row_low_recovery_plan(root, work, cursor, deadline, reason)
        if lower_lr is not None:
            path = work / ROW_LOW_RECOVERY_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == lower_lr
            record(path, lower_lr)
            return True
        full_recovery = row_full_recovery_plan(root, work, cursor, deadline, reason)
        if full_recovery is not None:
            path = work / ROW_FULL_RECOVERY_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == full_recovery
            record(path, full_recovery)
            return True
        maximum_panels = row_maximum_panel_plan(root, work, cursor, deadline, reason)
        if maximum_panels is not None:
            path = work / ROW_MAXIMUM_PANEL_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == maximum_panels
            record(path, maximum_panels)
            return True
        panels = row_training_panel_plan(root, work, cursor, deadline, reason)
        if panels is not None:
            path = work / ROW_TRAINING_PANEL_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == panels
            record(path, panels)
            return True
        spend_margin = row_spend_margin_plan(root, work, cursor, deadline, reason)
        if spend_margin is not None:
            path = work / ROW_SPEND_MARGIN_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == spend_margin
            record(path, spend_margin)
            return True
        minimum_spend = row_minimum_spend_plan(root, work, cursor, deadline, reason)
        if minimum_spend is not None:
            path = work / ROW_MINIMUM_SPEND_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == minimum_spend
            record(path, minimum_spend)
            return True
        localized = row_local_compensation_plan(root, work, cursor, deadline, reason)
        if localized is not None:
            path = work / ROW_LOCAL_COMPENSATION_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == localized
            record(path, localized)
            return True
        repaired = row_recent_defrost_plan(root, work, cursor, deadline, reason)
        if repaired is not None:
            path = work / ROW_RECENT_DEFROST_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == repaired
            record(path, repaired)
            return True
        projected = row_projected_split_plan(root, work, cursor, deadline, reason)
        if projected is not None:
            path = work / ROW_PROJECTED_SPLIT_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == projected
            record(path, projected)
            return True
        limited = row_compensation_split_plan(root, work, cursor, deadline, reason)
        if limited is not None:
            path = work / ROW_COMPENSATION_SPLIT_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == limited
            record(path, limited)
            return True
        refresh = row_refresh_split_plan(root, work, cursor, deadline, reason)
        if refresh is not None:
            path = work / ROW_REFRESH_SPLIT_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == refresh
            record(path, refresh)
            return True
        strength = row_strength_split_plan(root, work, cursor, deadline, reason)
        if strength is not None:
            path = work / ROW_STRENGTH_SPLIT_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == strength
            record(path, strength)
            return True
        affine = row_affine_recovery_plan(root, work, cursor, deadline, reason)
        if affine is not None:
            path = work / ROW_AFFINE_RECOVERY_PLAN
            if path.is_file():
                return all(json.loads(path.read_text()).get(key) == value for key, value in affine.items())
            record(path, affine)
            return True
        carry = row_carry_split_plan(root, work, cursor, deadline, reason)
        if carry is not None:
            path = work / ROW_CARRY_SPLIT_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == carry
            record(path, carry)
            return True
        adaptive = row_adaptive_split_plan(root, work, cursor, deadline, reason)
        if adaptive is not None:
            path = work / ROW_ADAPTIVE_SPLIT_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == adaptive
            record(path, adaptive)
            return True
        row_split = row_capped_split_plan(root, work, cursor, deadline, reason)
        if row_split is not None:
            path = work / ROW_CAPPED_SPLIT_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == row_split
            record(path, row_split)
            return True
        early_head = trimmed_early_head_plan(root, work, cursor, deadline, reason)
        if early_head is not None:
            path = work / TRIMMED_EARLY_HEAD_PLAN
            if path.is_file():
                return all(json.loads(path.read_text()).get(key) == value for key, value in early_head.items())
            record(path, early_head)
            return True
        head = trimmed_head_recovery_plan(root, work, cursor, deadline, reason)
        if head is not None:
            path = work / TRIMMED_HEAD_PLAN
            if path.is_file():
                return all(json.loads(path.read_text()).get(key) == value for key, value in head.items())
            record(path, head)
            return True
        refresh = trimmed_refresh_plan(root, work, cursor, deadline, reason)
        if refresh is not None:
            path = work / TRIMMED_REFRESH_PLAN
            if path.is_file():
                return all(json.loads(path.read_text()).get(key) == value for key, value in refresh.items())
            record(path, refresh)
            return True
        stabilization = trimmed_stabilization_plan(root, work, cursor, deadline, reason)
        if stabilization is not None:
            path = work / TRIMMED_STABILIZATION_PLAN
            if path.is_file():
                return all(json.loads(path.read_text()).get(key) == value for key, value in stabilization.items() if key != "allowance")
            record(path, stabilization)
            return True
        trimmed = trimmed_ce_split_plan(root, work, cursor, deadline, reason)
        if trimmed is not None:
            path = work / TRIMMED_CE_SPLIT_PLAN
            if path.is_file():
                return json.loads(path.read_text()) == trimmed
            record(path, trimmed)
            return True
        paired_tail = paired_tail_checkpoint_plan(root, work, cursor, deadline, reason)
        if paired_tail is not None:
            path = work / CE_SPLIT_TAIL_PLAN if "ce_split_plan" in paired_tail else paired_tail_paths(work, paired_tail["plain_ce"])[0]
            if path.is_file():
                saved = json.loads(path.read_text())
                return all(saved.get(key) == value for key, value in paired_tail.items() if key != "allowance")
            record(path, paired_tail)
            return True
        for name, propose in ((PLAIN_CE_TRIAL_PLAN, plain_ce_trial_plan), (RECOVERED_ANCHOR_PLAN, recovered_anchor_plan),
                              (DROPOUT_TRIAL_PLAN, split_dropout_plan)):
            trial = propose(root, work, cursor, deadline, reason)
            if trial is not None:
                path = work / name
                if path.is_file():
                    return json.loads(path.read_text()) == trial
                record(path, trial)
                return True
        plan = post_stop_split_plan(root, work, cursor, config, deadline, reason)
        if plan is None:
            return (saved_split_count_miss(root, work, cursor, deadline, reason) is not None
                    or split_extension_plan(root, work, cursor, deadline, reason) is not None)
        path = work / POST_STOP_SPLIT_PLAN
        if path.is_file():
            prior = json.loads(path.read_text())
            return all(prior.get(key) == value for key, value in plan.items() if key != "minimum_arm_rate")
        record(path, plan)
        return True
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        return False


def run_weekly_campaign(source, root, compute, *, mode, recovery_config=None):
    attempted = set()
    while True:
        result = run_campaign(source, root, 1000, compute=compute, attempt_seconds=3600 if mode == "moving" else 7200)
        if result != 20 or recovery_config is None:
            return result
        stop = json.loads((root / "status.json").read_text())
        cursor = json.loads((root / "accepted.json").read_text())
        if stop["state"] != "quality_stop":
            return result
        reason = stop["reason"]
        attempt = cursor["cycle"], cursor["checkpoint"], reason
        if attempt in attempted or not request_post_stop_split(root, recovery_config, cursor, reason, compute.deadline):
            return result
        attempted.add(attempt)
        print(f"Continuing cycle {cursor['cycle'] + 1} with its verified recovery plan", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("fixed", "moving", "attenuation"), default="fixed"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-compute-at", type=float)
    parser.add_argument(
        "--resume-only",
        action="store_true",
        help="Require the existing weekly campaign and honour its stop reason",
    )
    parser.add_argument("--prior-idle-seconds", type=float, default=0)
    args = parser.parse_args()
    root = args.out.resolve()
    ledger = root / "compute.json"
    cursor = root / "accepted.json"
    settings = root / "settings.json"
    config = json.loads(settings.read_text()) if settings.is_file() else {}
    run_until = config.get("run_until")
    deadline = None
    if run_until is not None:
        try:
            end = datetime.fromisoformat(run_until)
            if end.utcoffset() is None:
                raise ValueError("Missing UTC offset")
            deadline = end.timestamp()
        except (ValueError, TypeError):
            print("run_until requires an ISO 8601 date and time with a UTC offset", flush=True)
            return 21
    existing = None
    if args.resume_only:
        for name in ("accepted.json", "compute.json", "settings.json", "status.json"):
            if not (root / name).is_file():
                print(f"Campaign resume requires {root / name}", flush=True)
                return 21
        stop = json.loads((root / "status.json").read_text())
        status = stop["state"]
        existing = json.loads(cursor.read_text())
        progressive = config.get("progressive_pruning")
        if progressive:
            from pruning_progressive import launch_authorized

            try:
                authorized = launch_authorized(existing, config, stop, deadline, root=root)
            except (LookupError, OSError, TypeError, ValueError, RuntimeError) as error:
                print(f"Cannot verify the progressive restart: {error}", flush=True)
                return os.EX_TEMPFAIL if isinstance(error, OSError) and error.errno == errno.ENODATA else 21
        else:
            authorized = status == "quality_stop" and (
                requested_control_extension(root, stop, existing) or recoverable_quality_stop(root, stop.get("reason"), existing)
            )
        if (status in ("quality_stop", "input_error") and not authorized and not progressive
                and config.get("sustained_window") and isinstance(existing, dict)):
            from pruning_sustained import continuation_authorized

            authorized = continuation_authorized(root, existing, config["sustained_window"], stop, time.time(), deadline)
        if status == "quality_stop" and not authorized and isinstance(existing, dict) and type(existing.get("cycle")) is int:
            work = root / f"cycle_{existing['cycle'] + 1:03d}"
            try:
                authorized = pending_dynamic_acceptance(work, existing) is not None
            except (LookupError, OSError, TypeError, ValueError, RuntimeError, StopIteration) as error:
                if isinstance(error, OSError) and error.errno == errno.ENODATA:
                    print(f"Checkpoint drive temporarily unavailable while verifying {work}: {error}", flush=True)
                    return os.EX_TEMPFAIL
                print(f"Cannot verify pending acceptance at {work}: {error}", flush=True)
                return 21
        if (status == "quality_stop" and not authorized and not progressive and config.get("bounded_pruning")
                and config.get("mode") == args.mode == "moving"):
            authorized = request_post_stop_split(root, config, existing, stop.get("reason"), deadline)
        if status == "input_error" and not authorized and not progressive and config.get("bounded_pruning"):
            if stop.get("reason") == "Shared control changed the parent mask":
                authorized = verified_legacy_control_stop(root, existing)
            else:
                authorized = (verified_rank_pack_stop(root, existing, stop, deadline)
                              or verified_unused_continuous_recovery_stop(root, existing, stop, deadline))
        if status == "compute_limit" and deadline is not None:
            authorized = deadline > max(time.time(), stop.get("deadline", 0))
        if not authorized and status in ("quality_stop", "input_error", "compute_limit", "cycle_limit"):
            print(f"Campaign already stopped: {status}", flush=True)
            return {"quality_stop": 20, "input_error": 21}.get(status, 0)
        if not authorized and status not in ("running", "error", "resource_wait"):
            print(f"Unknown campaign state: {status}", flush=True)
            return 21
        if not isinstance(existing, dict) or any(
            key not in existing for key in ("initial", "checkpoint", "cycle", "step")
        ):
            print("Campaign resume requires a complete accepted cursor", flush=True)
            return 21
        if config.get("mode") != args.mode:
            print("Existing campaign mode differs from the service mode", flush=True)
            return 21
    elif cursor.exists():
        existing = json.loads(cursor.read_text())
    if not ledger.exists() and args.first_compute_at is None:
        parser.error("A new ledger requires --first-compute-at")
    charged_seconds = (
        json.loads(ledger.read_text())["occupied_seconds"]
        if ledger.exists()
        else time.time() - args.first_compute_at - args.prior_idle_seconds
    )
    if not math.isfinite(charged_seconds) or charged_seconds < 0:
        parser.error("The prior compute charge must be finite and nonnegative")
    comparison = json.loads(args.comparison.read_text())
    endpoint = select_endpoint(
        comparison,
        charged_seconds,
        mode=args.mode,
        resume=existing is not None,
        deadline=deadline,
    )
    if endpoint is None:
        print(
            "Current-parent comparison did not qualify on quality and remaining-time rate",
            flush=True,
        )
        return 20

    source = Path(endpoint["checkpoint"]).resolve()
    step = json.loads((source / "meta.json").read_text())["step"]
    run = source.parents[1]
    if complete_checkpoint(run, step) != source:
        raise ValueError("The qualified endpoint is not a complete numbered checkpoint")
    if existing is not None:
        accepted = Path(existing["checkpoint"]).resolve()
        if (
            existing["initial"] != str(source)
            or complete_checkpoint(accepted.parents[1], existing["step"]) != accepted
        ):
            raise ValueError(
                "Existing campaign does not match the qualified start and accepted checkpoint"
            )
    root.mkdir(parents=True, exist_ok=True)
    if not settings.exists():
        method = {"mode": args.mode}
        if args.mode == "fixed":
            method.update(
                budget=comparison["selection_info"]["sum"],
                images=400000,
                max_count=comparison["selection_info"]["n"],
            )
        elif args.mode == "attenuation":
            method.update(
                budget=comparison["budget_pos"],
                images=400000,
                max_count=comparison["cut_count"],
            )
        else:
            method["budget"] = comparison["budget_pos"]
            for key in ("training_lr", "extension_lr"):
                if comparison.get(key) is not None:
                    method[key] = comparison[key]
        record(
            settings,
            {
                **method,
                "max_loss": 0.690,
                "min_top1": 0.835,
                "name_suffix": "_week" if args.mode == "fixed" else f"_{args.mode}week",
                "prunable_weights": PRUNABLE_WEIGHTS,
            },
        )
    if existing is None:
        record(
            cursor,
            {
                "initial": str(source),
                "checkpoint": str(source),
                "cycle": 0,
                "step": step,
                "compression": endpoint["compression"],
                "holdout": holdout(run)[step],
            },
        )
    compute = ComputeBudget(
        ledger, WEEK_SECONDS, initial_charge_seconds=charged_seconds, deadline=deadline
    )
    if deadline is not None:
        print(f"Running until {run_until}. Calendar hours remaining: {max(0, deadline - time.time()) / 3600:.2f}", flush=True)
    if existing is None:
        print(
            f"Qualified {source} after {charged_seconds / 3600:.2f} occupied hours",
            flush=True,
        )
    else:
        print(
            f"Resuming accepted step {existing['step']} after {charged_seconds / 3600:.2f} occupied hours",
            flush=True,
        )
    bounded_resume = (args.resume_only and config.get("bounded_pruning") and not config.get("progressive_pruning")
                      and args.mode == "moving" and deadline is not None)
    return run_weekly_campaign(source, root, compute, mode=args.mode, recovery_config=config if bounded_resume else None)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_campaign)
    try:
        raise SystemExit(main())
    except ServiceStop:
        raise SystemExit(128 + signal.SIGTERM) from None
