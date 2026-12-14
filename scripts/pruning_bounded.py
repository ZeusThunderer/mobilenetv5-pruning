"""Deadline campaign using measured cut doses, shared controls and a persistent hourly alarm."""
import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import time
from datetime import datetime
from functools import partial
from itertools import pairwise
from pathlib import Path
from statistics import median

from fast_pruning import (
    PROFILE_OFFSETS,
    ComputeStop,
    InvalidPendingAcceptance,
    QualityStop,
    acceptable,
    bounded_recovery_minimum,
    check_launch,
    compression,
    pending_dynamic_acceptance,
    profile_lr,
    record,
    recovery_resolution_switch,
    recovery_smoothing_switch,
    terminal_recovery,
    train,
    verify_control_anchor,
)
from pruning_campaign import (
    BOUNDED_SCHEDULE,
    PACE_INTERRUPT,
    PaceInterrupt,
    RecoveryGate,
    TrainingInputsError,
    TrialTimeLimit,
    complete_metric_lines,
    run_script,
)
from pruning_compute import (
    CHECKPOINT_GRACE_SECONDS,
    DeadlineReached,
    charged_since,
    meter_stamp,
)
from pruning_deadline import (
    CADENCE,
    DEFROST,
    carried_cuts_fit_budget,
    cut_arm,
    pin_rollout,
    publish,
    read,
    recent,
    recent_defrost_matches,
    rollout_progress,
    row_cut_limits_match,
    verified_attenuated_cuts,
    verified_stage2_allocation,
)
from pruning_pilot import (
    IncompleteCheckpoint,
    checkpoint_masks,
    complete_checkpoint,
    holdout,
    recovered,
    same_checkpoint_masks,
)
from pruning_profile_study import matched_window
from pruning_progress import ACTIVE_ARM, ActiveArm, WorkerStalled, process_stamp

from sparsify.pruning.curvature_selection import (
    budget_with_carry,
    carried_budget_cap,
    live_reconstruction_spend_cap,
    risk_backfill_valid,
)
from sparsify.pruning.reconstruction import BLOCK_METHODS
from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import (
    RECOVERY_DECISION,
    RECOVERY_GRACE_LIMIT,
    RECOVERY_INTERVAL,
    RECOVERY_LOOKAHEAD,
    averaged_top1_in_grace_band,
    late_feature_window_one_check_away,
    recovery_window_passes,
    valid_reference_stage,
)

METHODS = ("direct", "compensated")
COMPARE_SECONDS = 7200
INCUMBENT_RECOVERY_SECONDS = 3600
INCUMBENT_RECOVERY_PATH = "bounded_incumbent_after_comparison.json"
BOUNDED_COMPARISON_TIMEOUT = "Bounded comparison reached its GPU time or calendar limit"
PACE_TRIAL_SECONDS = 3000
MATCHED_SPLIT_DEFROST_SECONDS = 3600
SPLIT_CADENCE = 16
TRIMMED_SPLIT_CADENCE = 15
LONG_PLAIN_CE_CADENCE = 20
COMPACT_PLAIN_CE_CADENCES = (30, 32, 34, 36, 37)
LONG_WINDOW_CADENCE = 35
AVERAGED_WINDOW_CADENCE = 31
PACE_CADENCES = (TRIMMED_SPLIT_CADENCE, LONG_PLAIN_CE_CADENCE, AVERAGED_WINDOW_CADENCE, LONG_WINDOW_CADENCE,
                 *COMPACT_PLAIN_CE_CADENCES)
TRIMMED_DEFROST = .30
LOWER_DEFROST = {DEFROST: .25, TRIMMED_DEFROST: .25, .25: .15}
SPLIT_EXTRA_HOOK_SECONDS = 48
EARLY_TRIAL_SECONDS = 2800
EARLY_RESERVE_SECONDS = 2600
EARLY_MIN_TRIAL_SECONDS = 2300
EARLY_FOLLOWUP_SECONDS = 3800
GRADIENT_OUTLIER = 2048.
ROBUST_GRADIENT_CAP = 128.
LOADED_CALIBRATION_RATE_GAIN = 1.02
LOADED_CALIBRATION_CONTROL_SECONDS = 1250
POST_STOP_SPLIT_SECONDS = 2300
POST_STOP_SPLIT_PLAN = "bounded_post_stop_split.json"
POST_STOP_SPLIT_RESULT = "bounded_post_stop_split_result.json"
SPLIT_EXTENSION_SECONDS = 1250
SAVED_PLAIN_TAIL_SECONDS = 1750
SPLIT_EXTENSION_PLAN = "bounded_split_extension.json"
DROPOUT_TRIAL_SECONDS = 3900
DROPOUT_TRIAL_PLAN = "bounded_split_dropout.json"
DROPOUT_TRIAL_RESULT = "bounded_split_dropout_result.json"
DROPOUT_REFERENCE_PLAN = "bounded_split_dropout_reference.json"
DROPOUT_REFERENCE_RESULT = "bounded_split_dropout_reference_result.json"
RECOVERED_ANCHOR_SECONDS = 3600
RECOVERED_ANCHOR_PLAN = "bounded_split_recovered_anchor.json"
RECOVERED_ANCHOR_RESULT = "bounded_split_recovered_anchor_result.json"
RECOVERED_ANCHOR_REPAIR = "bounded_split_recovered_anchor_repair.json"
RECOVERED_ANCHOR_REPAIR_RESULT = "bounded_split_recovered_anchor_repair_result.json"
RECOVERED_ANCHOR_REFERENCE_PLAN = "bounded_split_recovered_anchor_reference.json"
RECOVERED_ANCHOR_REFERENCE_RESULT = "bounded_split_recovered_anchor_reference_result.json"
PLAIN_CE_TRIAL_SECONDS = 3600
PLAIN_CE_TRIAL_PLAN = "bounded_split_plain_ce.json"
PLAIN_CE_TRIAL_RESULT = "bounded_split_plain_ce_result.json"
PLAIN_CE_REFERENCE_PLAN = "bounded_split_plain_ce_reference.json"
PLAIN_CE_REFERENCE_RESULT = "bounded_split_plain_ce_reference_result.json"
SWITCHED_CE_TAIL = "bounded_switched_ce_tail.json"
SWITCHED_CE_TAIL_RESULT = "bounded_switched_ce_tail_result.json"
SWITCHED_CE_TAIL_SECONDS = 1550
EARLY_CE_SPLIT_PLAN = "bounded_split_early_ce.json"
EARLY_CE_SPLIT_RESULT = "bounded_split_early_ce_result.json"
EARLY_CE_SPLIT_SECONDS = 3900
INTERMEDIATE_CE_SPLIT_PLAN = "bounded_split_intermediate_ce.json"
INTERMEDIATE_CE_SPLIT_RESULT = "bounded_split_intermediate_ce_result.json"
CE_SPLIT_TAIL_PLAN = "bounded_ce_split_paired_tail.json"
CE_SPLIT_TAIL_RESULT = "bounded_ce_split_paired_tail_result.json"
CE_SPLIT_MATCH_FAILURES = {"Earlier CE switch failed: matched holdout", "Intermediate CE switch failed: matched holdout"}
TRIMMED_CE_SPLIT_PLAN = "bounded_split_trimmed_ce.json"
TRIMMED_CE_SPLIT_RESULT = "bounded_split_trimmed_ce_result.json"
TRIMMED_CE_SPLIT_SECONDS = 1500
TRIMMED_STABILIZATION_PLAN = "bounded_trimmed_stabilization.json"
TRIMMED_STABILIZATION_RESULT = "bounded_trimmed_stabilization_result.json"
TRIMMED_STABILIZATION_MATCH_FAILURES = {"Trimmed stabilization failed: matched holdout",
                                        "Trimmed stabilization failed: Trimmed stabilization failed matched holdout"}
TRIMMED_REFRESH_PLAN = "bounded_trimmed_refresh.json"
TRIMMED_REFRESH_RESULT = "bounded_trimmed_refresh_result.json"
TRIMMED_HEAD_PLAN = "bounded_trimmed_head_recovery.json"
TRIMMED_HEAD_RESULT = "bounded_trimmed_head_recovery_result.json"
TRIMMED_EARLY_HEAD_PLAN = "bounded_trimmed_early_head.json"
TRIMMED_EARLY_HEAD_RESULT = "bounded_trimmed_early_head_result.json"
ROW_CAPPED_SPLIT_PLAN = "bounded_row_capped_split.json"
ROW_CAPPED_SPLIT_RESULT = "bounded_row_capped_split_result.json"
ROW_CAPPED_DEADLINE_REJECTION = "Row-capped split failed: throughput"
ROW_CAPPED_SPLIT_SECONDS = 1800
ROW_ADAPTIVE_SPLIT_PLAN = "bounded_row_adaptive_split.json"
ROW_ADAPTIVE_SPLIT_RESULT = "bounded_row_adaptive_split_result.json"
ROW_CARRY_SPLIT_PLAN = "bounded_row_carry_split.json"
ROW_CARRY_SPLIT_RESULT = "bounded_row_carry_split_result.json"
ROW_STRENGTH_SPLIT_PLAN = "bounded_row_strength_split.json"
ROW_STRENGTH_SPLIT_RESULT = "bounded_row_strength_split_result.json"
ROW_REFRESH_SPLIT_PLAN = "bounded_row_refresh_split.json"
ROW_REFRESH_SPLIT_RESULT = "bounded_row_refresh_split_result.json"
ROW_COMPENSATION_SPLIT_PLAN = "bounded_row_compensation_split.json"
ROW_COMPENSATION_SPLIT_RESULT = "bounded_row_compensation_split_result.json"
ROW_PROJECTED_SPLIT_PLAN = "bounded_row_projected_split.json"
ROW_PROJECTED_SPLIT_RESULT = "bounded_row_projected_split_result.json"
ROW_RECENT_DEFROST_PLAN = "bounded_row_recent_defrost_split.json"
ROW_RECENT_DEFROST_RESULT = "bounded_row_recent_defrost_split_result.json"
ROW_LOCAL_COMPENSATION_PLAN = "bounded_row_local_compensation_split.json"
ROW_LOCAL_COMPENSATION_RESULT = "bounded_row_local_compensation_split_result.json"
ROW_MINIMUM_SPEND_PLAN = "bounded_row_minimum_spend_split.json"
ROW_MINIMUM_SPEND_RESULT = "bounded_row_minimum_spend_split_result.json"
ROW_SPEND_MARGIN_PLAN = "bounded_row_spend_margin_split.json"
ROW_SPEND_MARGIN_RESULT = "bounded_row_spend_margin_split_result.json"
ROW_TRAINING_PANEL_PLAN = "bounded_row_training_panel_split.json"
ROW_TRAINING_PANEL_RESULT = "bounded_row_training_panel_split_result.json"
ROW_MAXIMUM_PANEL_PLAN = "bounded_row_maximum_panel_split.json"
ROW_MAXIMUM_PANEL_RESULT = "bounded_row_maximum_panel_split_result.json"
ROW_PANEL_SCREEN_FAILURE = "Training gradient panels failed: The panel preference did not improve fresh sign agreement by one percentage point"
ROW_RECENT_DEFROST_NET_FAILURE = "Recent-victim defrost failed: Bounded cut cannot reach its frozen net minimum"
ROW_SPEND_MARGIN_NET_FAILURE = "Signed spend margin failed: Bounded cut cannot reach its frozen net minimum"
ROW_CAPPED_NET_FAILURE = "Row-capped split failed: Bounded cut cannot reach its frozen net minimum"
ROW_ADAPTIVE_NET_FAILURE = "Adaptive row-capped split failed: Bounded cut cannot reach its frozen net minimum"
ROW_AFFINE_RECOVERY_PLAN = "bounded_row_affine_recovery.json"
ROW_AFFINE_RECOVERY_RESULT = "bounded_row_affine_recovery_result.json"
ROW_AFFINE_RECOVERY_SECONDS = 1900
ROW_FULL_RECOVERY_PLAN = "bounded_row_full_recovery.json"
ROW_FULL_RECOVERY_RESULT = "bounded_row_full_recovery_result.json"
ROW_FULL_RECOVERY_SECONDS = 1800
ROW_LOW_RECOVERY_PLAN = "bounded_row_low_recovery.json"
ROW_LOW_RECOVERY_RESULT = "bounded_row_low_recovery_result.json"
ROW_FULL_ABSOLUTE_FAILURE = "Row-capped full-model recovery failed: absolute recovery or net count"
ROW_LOW_ABSOLUTE_FAILURE = "Row-capped lower-LR recovery failed: absolute recovery or net count"
ROW_PANEL_BASELINE_PLAN = "bounded_row_panel_baseline_split.json"
ROW_PANEL_BASELINE_RESULT = "bounded_row_panel_baseline_split_result.json"
ROW_ACTIVATION_SPLIT_PLAN = "bounded_row_activation_split.json"
ROW_ACTIVATION_SPLIT_RESULT = "bounded_row_activation_split_result.json"
ROW_LIVE_ACTIVATION_PLAN = "bounded_row_live_activation_split.json"
ROW_LIVE_ACTIVATION_RESULT = "bounded_row_live_activation_split_result.json"
CONTINUOUS_CE_PLAN = "bounded_continuous_ce.json"
CONTINUOUS_CE_RESULT = "bounded_continuous_ce_result.json"
CONTINUOUS_CE_SECONDS = 3900
SCORE_POOL_PLAN = "bounded_continuous_ce_score_pool.json"
SCORE_POOL_RESULT = "bounded_continuous_ce_score_pool_result.json"
SCORE_PANEL_PLAN = "bounded_continuous_ce_score_panels.json"
SCORE_PANEL_RESULT = "bounded_continuous_ce_score_panels_result.json"
SIGNED_ALLOCATION_PLAN = "bounded_continuous_ce_signed_allocation.json"
SIGNED_ALLOCATION_RESULT = "bounded_continuous_ce_signed_allocation_exact_result.json"
ALLOCATION_RISK_PLAN = "bounded_continuous_ce_allocation_risk.json"
ALLOCATION_RISK_RESULT = "bounded_continuous_ce_allocation_risk_result.json"
ALLOCATION_ENDPOINT_PLAN = "bounded_continuous_ce_allocation_endpoint.json"
ALLOCATION_ENDPOINT_RESULT = "bounded_continuous_ce_allocation_endpoint_result.json"
ALLOCATION_TAIL_PLAN = "bounded_continuous_ce_allocation_tail.json"
ALLOCATION_TAIL_RESULT = "bounded_continuous_ce_allocation_tail_result.json"
SMOOTHED_ALLOCATION_PLAN = "bounded_smoothed_allocation.json"
SMOOTHED_ALLOCATION_RESULT = "bounded_smoothed_allocation_result.json"
SMOOTHED_ALLOCATION_TAIL_PLAN = "bounded_smoothed_allocation_tail.json"
SMOOTHED_ALLOCATION_TAIL_RESULT = "bounded_smoothed_allocation_tail_result.json"
SMOOTHED_ENERGY_PLAN = "bounded_smoothed_energy.json"
SMOOTHED_ENERGY_RESULT = "bounded_smoothed_energy_result.json"
SMOOTHED_ENERGY_PAIRED_MISS = "Smoothed energy trial failed: matched holdout"
SMOOTHED_ENERGY_RECOVERY_MISS = "Smoothed energy trial failed: full-count recovery or throughput"
LATE_PLAIN_TAIL_PLAN = "bounded_late_plain_tail.json"
LATE_PLAIN_TAIL_RESULT = "bounded_late_plain_tail_result.json"
TRAINING_CROP_PLAN = "bounded_training_crop.json"
TRAINING_CROP_RESULT = "bounded_training_crop_result.json"
TRAINING_CROP_COMPILE_EVIDENCE = "bounded_training_crop_compile_failure.json"
TRAINING_CROP_RETRY_PLAN = "bounded_training_crop_static.json"
TRAINING_CROP_RETRY_RESULT = "bounded_training_crop_static_result.json"
TRAINING_CROP_CARRY_PLAN = "bounded_training_crop_carry.json"
TRAINING_CROP_CARRY_RESULT = "bounded_training_crop_carry_result.json"
TRAINING_CROP_CEILING_PLAN = "bounded_training_crop_ceiling.json"
TRAINING_CROP_CEILING_RESULT = "bounded_training_crop_ceiling_result.json"
TRAINING_CROP_STAGED_PLAN = "bounded_training_crop_staged.json"
TRAINING_CROP_STAGED_RESULT = "bounded_training_crop_staged_result.json"
TRAINING_CROP_STAGED_ENDPOINT_PLAN = "bounded_training_crop_staged_endpoint.json"
TRAINING_CROP_STAGED_ENDPOINT_RESULT = "bounded_training_crop_staged_endpoint_result.json"
TRAINING_CROP_STAGED_TAIL_PLAN = "bounded_training_crop_staged_tail.json"
TRAINING_CROP_STAGED_TAIL_RESULT = "bounded_training_crop_staged_tail_result.json"
TRAINING_CROP_AVERAGE_PLAN = "bounded_training_crop_average.json"
TRAINING_CROP_AVERAGE_RESULT = "bounded_training_crop_average_result.json"
TRAINING_CROP_NUMERIC_PLAN = "bounded_training_crop_numeric.json"
LONG_WINDOW_PLAN = "bounded_long_window.json"
LONG_WINDOW_RESULT = "bounded_long_window_result.json"
LONG_WINDOW_ENDPOINT_PLAN = "bounded_long_window_endpoint.json"
LONG_WINDOW_ENDPOINT_RESULT = "bounded_long_window_endpoint_result.json"
LONG_WINDOW_RECOVERY_PLAN = "bounded_long_window_recovery.json"
LONG_WINDOW_RECOVERY_RESULT = "bounded_long_window_recovery_result.json"
LONG_WINDOW_AVERAGE_PLAN = "bounded_long_window_average.json"
LONG_WINDOW_AVERAGE_RESULT = "bounded_long_window_average_result.json"
LONG_WINDOW_AVERAGE_SAVED_RESULT = "bounded_long_window_average_saved_result.json"
AVERAGED_WINDOW_PLAN = "bounded_averaged_window.json"
AVERAGED_WINDOW_RESULT = "bounded_averaged_window_result.json"
AVERAGED_WINDOW_TAIL_PLAN = "bounded_averaged_window_tail.json"
AVERAGED_WINDOW_TAIL_RESULT = "bounded_averaged_window_tail_result.json"
AVERAGED_WINDOW_SETTLE_PLAN = "bounded_averaged_window_settle.json"
AVERAGED_WINDOW_SETTLE_RESULT = "bounded_averaged_window_settle_result.json"
MARGIN_WINDOW_PLAN = "bounded_margin_window.json"
MARGIN_WINDOW_RESULT = "bounded_margin_window_result.json"
MOVING_RANK_WINDOW_PLAN = "bounded_moving_rank_window.json"
MOVING_RANK_WINDOW_RESULT = "bounded_moving_rank_window_result.json"
SAVED_MOVING_RANK_CONTROL = "bounded_saved_moving_rank_control.json"
SAVED_MOVING_RANK_RESULT = "bounded_saved_moving_rank_result.json"
FIXED_FEATURE_TAIL_PLAN = "bounded_fixed_feature_tail.json"
FIXED_FEATURE_TAIL_RESULT = "bounded_fixed_feature_tail_result.json"
FIXED_FEATURE_TAIL_SECONDS = 3000
PARTIAL_DEFROST_RESUME_PLAN = "bounded_partial_defrost_resume.json"
PARTIAL_DEFROST_RESUME_RESULT = "bounded_partial_defrost_resume_result.json"
PARTIAL_DEFROST_RESUME_SECONDS = 2300
HISTORICAL_CURVATURE_PLAN = "bounded_historical_curvature.json"
HISTORICAL_CURVATURE_RESULT = "bounded_historical_curvature_result.json"
HISTORICAL_CURVATURE_SECONDS = 3600
INTEGRATED_FEATURE_PLAN = "bounded_integrated_feature.json"
INTEGRATED_FEATURE_RESULT = "bounded_integrated_feature_result.json"
INTEGRATED_FEATURE_SECONDS = 4500
INTEGRATED_FEATURE_PHASE = "bounded_integrated_feature_curvature"
INTEGRATED_FEATURE_CAPACITY_PLAN = "bounded_integrated_feature_capacity.json"
INTEGRATED_FEATURE_CAPACITY_RESULT = "bounded_integrated_feature_capacity_result.json"
INTEGRATED_FEATURE_CAPACITY_PHASE = "bounded_integrated_feature_capacity_curvature"
REANCHORED_FEATURE_PLAN = "bounded_reanchored_feature.json"
REANCHORED_FEATURE_RESULT = "bounded_reanchored_feature_result.json"
REANCHORED_FEATURE_PHASE = "bounded_reanchored_feature_curvature"
ATTENUATED_FEATURE_PLAN = "bounded_attenuated_feature.json"
ATTENUATED_FEATURE_RESULT = "bounded_attenuated_feature_result.json"
ATTENUATED_FEATURE_PHASE = "bounded_attenuated_feature_curvature"
ATTENUATED_FEATURE_SECONDS = 5400
LIVE_CONSENSUS_FEATURE_PLAN = "bounded_live_consensus_feature.json"
LIVE_CONSENSUS_FEATURE_RESULT = "bounded_live_consensus_feature_result.json"
LIVE_CONSENSUS_FEATURE_PHASE = "bounded_live_consensus_feature_curvature"
ENERGY_BOUNDED_CONSENSUS_PLAN = "bounded_energy_consensus_feature.json"
ENERGY_BOUNDED_CONSENSUS_RESULT = "bounded_energy_consensus_feature_result.json"
ENERGY_BOUNDED_CONSENSUS_PHASE = "bounded_energy_consensus_feature_curvature"
STAGE_BALANCED_FEATURE_PLAN = "bounded_stage_balanced_feature.json"
STAGE_BALANCED_FEATURE_RESULT = "bounded_stage_balanced_feature_result.json"
STAGE_BALANCED_FEATURE_PHASE = "bounded_stage_balanced_feature_curvature"
STAGE_BALANCED_SAVED_TAIL_PLAN = "bounded_stage_balanced_saved_tail.json"
STAGE_BALANCED_SAVED_TAIL_RESULT = "bounded_stage_balanced_saved_tail_result.json"
STAGE_BALANCED_SAVED_TAIL_SECONDS = 3300
STAGE_BALANCED_FULL_TAIL_PLAN = "bounded_stage_balanced_full_tail.json"
STAGE_BALANCED_FULL_TAIL_RESULT = "bounded_stage_balanced_full_tail_result.json"
CONTINUOUS_STAGE_BALANCED_PLAN = "bounded_stage_balanced_continuous_recovery.json"
CONTINUOUS_STAGE_BALANCED_RESULT = "bounded_stage_balanced_continuous_recovery_result.json"
CONTINUOUS_STAGE_BALANCED_PHASE = "bounded_stage_balanced_continuous_recovery_curvature"
LONG_RAMP_STAGE_BALANCED_PLAN = "bounded_stage_balanced_long_ramp.json"
LONG_RAMP_STAGE_BALANCED_RESULT = "bounded_stage_balanced_long_ramp_result.json"
LONG_RAMP_STAGE_BALANCED_PHASE = "bounded_stage_balanced_long_ramp_curvature"
POSTMASK_RETURN_PLAN = "bounded_stage_balanced_postmask_return.json"
POSTMASK_RETURN_RESULT = "bounded_stage_balanced_postmask_return_result.json"
POSTMASK_RETURN_PHASE = "bounded_stage_balanced_postmask_return_curvature"
COMPENSATED_RETURN_PLAN = "bounded_stage_balanced_compensated_return.json"
COMPENSATED_RETURN_RESULT = "bounded_stage_balanced_compensated_return_result.json"
COMPENSATED_RETURN_PHASE = "bounded_stage_balanced_compensated_return_curvature"
INTEGRATED_FEATURE_EXTENSION = "bounded_integrated_feature_extension.json"
INTEGRATED_FEATURE_EXTENSION_RESULT = "bounded_integrated_feature_extension_result.json"
WIDER_FEATURE_TAIL_PLAN = "bounded_wider_feature_tail.json"
WIDER_FEATURE_TAIL_RESULT = "bounded_wider_feature_tail_result.json"
WIDER_FEATURE_TAIL_SECONDS = 2100
TARGETED_FEATURE_TAIL_PLAN = "bounded_targeted_feature_tail.json"
TARGETED_FEATURE_TAIL_RESULT = "bounded_targeted_feature_tail_result.json"
SIGNED_MASK_REPAIR_PLAN = "bounded_signed_mask_repair.json"
SIGNED_MASK_REPAIR_RESULT = "bounded_signed_mask_repair_result.json"
SCALED_MASK_REPAIR_PLAN = "bounded_scaled_mask_repair.json"
SCALED_MASK_REPAIR_RESULT = "bounded_scaled_mask_repair_result.json"
SIGNED_MASK_REPAIR_SECONDS = 1800
MARGIN_STARTUP_PLAN = "bounded_margin_startup.json"
MARGIN_SAVED_RESULT = "bounded_margin_saved_result.json"
LONG_WINDOW_RATE_OR_PAIR_MISS = "Saved longer-window recovery failed the rate or matched holdout gate"
TRAINING_CROP_CARRY_COUNT_MISS = "Training crop carry trial failed: Bounded cut cannot reach its frozen net minimum"
TRAINING_CROP_COUNT_MISS = "Static training crop trial failed: Bounded cut cannot reach its frozen net minimum"
TRAINING_CROP_STAGED_RECOVERY_MISS = "Staged training crop trial failed: full-count recovery or throughput"
TRAINING_CROP_STAGED_PAIRED_MISS = "Staged training crop endpoint failed: matched holdout"
TRAINING_CROP_STAGED_TAIL_MISS = "Saved split continuation failed the absolute holdout gate"
TRAINING_CROP_AVERAGE_PAIRED_MISS = "Averaged recovery failed matched holdout"
TRAINING_CROP_CEILING_MISSES = frozenset(f"Training crop ceiling trial failed: {reason}" for reason in (
    "Bounded cut cannot reach its frozen net minimum", "full-count recovery or throughput", "matched holdout",
))
SAME_DOSE_MIN_FRACTION = .95


def larger_count_floor(target, larger, current_cost, larger_cost, ceiling):
    # The sorted signed marginal costs give a convex prefix cost. The
    # straight line between two measured prefixes bounds the intermediate cost.
    if larger_cost <= ceiling:
        return larger
    if ceiling <= current_cost:
        return target
    affordable = (ceiling - current_cost) / (larger_cost - current_cost)
    return target + math.floor((larger - target) * affordable)


def cut_measurements(events, dose, *, cadence=CADENCE):
    observed = [r for r in events if r["pos_n"] > 0 and 0 < r["pos_sum"] < math.inf]
    if not observed:
        return None
    counts = [r["pos_n"] for r in observed]
    spends = [r["pos_sum"] for r in observed]
    ceilings = [r.get("pos_rms_ceiling") for r in observed]
    result = {"cuts": len(observed), "min_count": min(counts), "peak_count": max(counts),
              "min_spend": min(spends), "peak_spend": max(spends),
              "risk_cap": max(cap if cap is not None and 0 < cap < math.inf else dose["risk_cap"] for cap in ceilings)}
    underfills = sum(r.get("pos_limit") == "budget" and r["pos_n"] < dose["target"] for r in events)
    if underfills:
        result["budget_underfills"] = underfills
    if len(events) == cadence:
        minimums = [row.get("pos_min_target_spend") for row in events]
        same_risk = all(row.get("risk_cap", dose["risk_cap"]) == dose["risk_cap"] for row in events)
        if all(value is not None and 0 < value < math.inf for value in minimums):
            prefix_deficit = max(math.fsum(minimums[:i]) - i * dose["budget"] for i in range(1, cadence + 1))
            result.update(minimum_cut_spends=minimums, minimum_cycle_spend=math.fsum(minimums),
                          maximum_cut_minimum_spend=max(minimums),
                          budget_prefix_deficit=max(0., prefix_deficit))
            if events[0]["pos_n"] == dose["target"]:
                first_extra = events[0]["pos_sum"] - minimums[0]
                result["frozen_first_spend"] = events[0]["pos_sum"]
                result["frozen_first_budget_prefix_deficit"] = max(0., prefix_deficit + first_extra)
        half_minimums = [row.get("pos_min_half_spend") for row in events]
        if all(value is not None and 0 < value < math.inf for value in half_minimums):
            result["maximum_half_cut_minimum_spend"] = max(half_minimums)
        larger = (6 * dose["target"] + 4) // 5
        probes = [row.get("pos_larger_minimum_spend") for row in events[1:] if row.get("pos_larger_target") == larger]
        if probes and len(probes) == cadence - 1 and all(type(value) in (float, int) and 0 < value < math.inf for value in probes):
            result.update(observed_larger_target=larger, maximum_larger_cut_minimum_spend=max(probes))
            if (dose["budget"] == .05 and all(count == dose["target"] for count in counts) and len(counts) == cadence
                    and same_risk and all(type(base) in (int, float) and 0 < base <= upper
                                          for base, upper in zip(minimums[1:], probes, strict=True))):
                # The opening must be verified again from the next parent. Retain
                # only its current count when projecting the wider nominal dose.
                floors = [counts[0]]
                for row, base, upper in zip(events[1:], minimums[1:], probes, strict=True):
                    ceiling = dose["budget"] - row.get("signed_spend_margin", 0.)
                    floors.append(larger_count_floor(dose["target"], larger, base, upper, ceiling))
                result["larger_count_floors"] = floors
        wider = (7 * dose["target"] + 4) // 5
        wider_probes = [row.get("pos_wider_minimum_spend") for row in events[1:] if row.get("pos_wider_target") == wider]
        if (same_risk and wider_probes and len(wider_probes) == cadence - 1
                and all(type(value) in (float, int) and 0 < value < math.inf for value in wider_probes)):
            result.update(observed_wider_target=wider, wider_minimum_cut_spends=wider_probes)
    return result


def smaller_dose(events, previous, *, cadence=CADENCE, keep_well_supported=False):
    measured = cut_measurements(events, previous)
    if not measured:
        raise QualityStop("Bounded pruning has no realized positive cut to reduce")
    if keep_well_supported:
        # A late budget shortfall cannot erase the full selections already
        # verified in most slots. Keep the signed ceiling and test a modest
        # count reduction through the ordinary matched qualification.
        target = previous["target"]
        supported = sum(row["pos_n"] == target and 0 < row["pos_sum"] < math.inf for row in events)
        # A crop or gradient-window transition can cause several small
        # shortfalls in one complete arm. Count their realized contribution
        # before treating the whole dose as unaffordable.
        aggregate = (len(events) == cadence
                     and all(0 <= row["pos_n"] <= target and 0 <= row["pos_sum"] <= previous["budget"]
                             and (row["pos_n"] > 0) == (row["pos_sum"] > 0) for row in events)
                     and sum(row["pos_n"] for row in events) >= math.ceil(.9 * cadence * target))
        if supported >= math.ceil(.8 * cadence) or aggregate:
            return {**previous, "target": max(1, target * 17 // 20)}
    return {"target": max(1, min(previous["target"], measured["min_count"]) // 2),
            "budget": min(previous["budget"], measured["min_spend"]) / 2,
            "risk_cap": previous["risk_cap"]}


def retains_cut_dose(cuts, target, cadence, fraction):
    counts = [cut["pos_n"] for cut in cuts]
    return (len(counts) == cadence and all(0 < count <= target for count in counts)
            and sum(counts) >= math.ceil(fraction * target * cadence))


def hourly_pace(rows, now, total, deadline):
    current = rows[-1]
    before = next((r for r in reversed(rows) if r["accepted_at"] <= now - 3600), None)
    required = max(0, current["live_weights"] - total // 20) * 3600 / max(1, deadline - now)
    net = before["live_weights"] - current["live_weights"] if before else None
    return {"at": now, "net": net, "required": required, "remaining_seconds": max(0., deadline - now),
            "stalled": net is not None and net < .1 * required,
            "on_pace": net is not None and net >= required, "live_weights": current["live_weights"]}


def hour_at(root, state, total, deadline, now):
    rows = [state]
    while rows[-1]["accepted_at"] > now - 3600 and rows[-1]["cycle"] > 0:
        prior = root / f"cycle_{rows[-1]['cycle']-1:03d}/accepted.json"
        if not prior.is_file():
            break
        row = read(prior)
        if "accepted_at" not in row:
            break
        rows.append(row)
    return hourly_pace(rows[::-1], now, total, deadline)


def watch(root, total, deadline):
    state = read(root / "accepted.json")
    snapshot = hour_at(root, state, total, deadline, time.time())
    path = root / "bounded_pace.json"
    previous = read(path) if path.is_file() else {}
    snapshot["last_alarm"] = snapshot["at"] if snapshot["stalled"] else previous.get("last_alarm", 0)
    if (root / "bounded_pruning/rollback/accepted.json").is_file():
        snapshot["rollout"] = rollout_progress(root, state, min(snapshot["at"], deadline))
    record(path, {**snapshot, "accepted_cycle": state["cycle"]})


def accepted_by(root, state, at):
    while state["accepted_at"] > at:
        prior = root / f"cycle_{state['cycle']-1:03d}/accepted.json"
        if not prior.is_file():
            raise ValueError("No recorded acceptance before the requested reporting time")
        state = read(prior)
    return state


def campaign_status(root, now, deadline=None):
    """Include every calendar second after the last acceptance, even if a trial or the service stopped."""
    status = read(root / "status.json")
    settings = read(root / "settings.json")
    if deadline is None:
        run_until = settings.get("run_until")
        if run_until is None:
            deadline = settings.get("sustained_window", {}).get("deadline", status["deadline"])
        else:
            end = datetime.fromisoformat(run_until)
            if end.utcoffset() is None:
                raise ValueError("run_until requires an ISO 8601 date and time with a UTC offset")
            deadline = end.timestamp()
    total = settings["prunable_weights"]
    at = min(now, deadline)
    state = accepted_by(root, read(root / "accepted.json"), at)
    remaining = max(0., deadline - at) / 3600
    needed = max(0, state["live_weights"] - total // 20)
    hour = hour_at(root, state, total, deadline, at)
    result = {"as_of": at, "state": status["state"], "reason": status.get("reason"),
            "cycle": state["cycle"], "step": state["step"], "checkpoint": state["checkpoint"],
            "compression": state["compression"], "holdout": state["holdout"], "live_weights": state["live_weights"],
            "remaining_net_removals": needed, "remaining_hours": remaining,
            "required_per_hour": needed / remaining if remaining else None, "last_hour_net": hour["net"],
            "rollout": rollout_progress(root, state, at)}
    sustained = state.get("deadline_policy", {}).get("sustained", {})
    if "registration_sha256" in sustained:
        result["sustained"] = {key: sustained[key] for key in
                               ("phase", "winner_recipe", "pilot_anchor", "qualified_windows", "feasible_milestone")}
    work = root / f"cycle_{state['cycle']+1:03d}"
    activity = work / "sustained_activity.json"
    status_active = status["state"] == "running"
    if request := settings.get("progressive_pruning"):
        from pruning_progressive import PROGRESSIVE_WORK

        version = request.get("version", 1)
        directory = PROGRESSIVE_WORK[version]
        activity = work / directory / "progressive_activity.json"
        active = work / directory / "active.json"
        if version == 5 and status_active and now < deadline and active.is_file():
            arm = read(active)
            if arm["work"] == directory or (arm["work"].startswith(directory + "_") and Path(arm["work"]).name == arm["work"]):
                activity = work / arm["work"] / "progressive_activity.json"
                result["final_arm"] = arm
                provisional = work / directory / "provisional.json"
                if provisional.is_file() and arm["parent"] != state["checkpoint"]:
                    pending = read(provisional)
                    tip, chain = pending["tip"], pending["chain"]
                    net = state["live_weights"] - tip["live_weights"]
                    if (pending["parent"] == state["checkpoint"] and tip["checkpoint"] == arm["parent"]
                            and tip["live_weights"] == arm["live_weights"] and net > 0
                            and 0 < len(chain) < 4 and all(item["provisional"] for item in chain)
                            and sum(item["net"] for item in chain) == net):
                        result["provisional"] = {"trajectories": len(chain), "net_removed": net, "holdout": tip["holdout"]}
        if status["state"] == "quality_stop" and version in (1, 2):
            # A fixed-mask recovery probe can run while the production cursor stays stopped.
            status_active = True
            direct = work / directory / "parent_headroom"
            if version != 2 or not (direct / "plan.json").is_file() or (direct / "result.json").is_file():
                probe = "progressive_v2/headroom" if version == 2 else "progressive/dec11_tail"
                activity = work / probe / "progressive_activity.json"
                reserve_tail = work / "progressive_v2/reserve_tail/progressive_activity.json"
                if version == 2 and reserve_tail.is_file():
                    activity = reserve_tail
        progressive = state.get("deadline_policy", {}).get("progressive")
        if progressive and (version != 5 or progressive.get("final_v1")):
            keys = ("windows", "sustained_speedup", "feasible_milestone", "trajectories", "paired_scope")
            result["progressive"] = {key: progressive[key] for key in keys if key in progressive}
    if now < deadline and status_active and activity.is_file():
        worker = read(activity)
        parent = result.get("final_arm", {}).get("parent", state["checkpoint"])
        if (worker["parent"] == parent and worker["state"] == "running" and worker.get("pid_start")
                and process_stamp(worker["pid"]) == worker["pid_start"]):
            result["active_worker"] = worker
    started = settings.get("goal_started_at")
    if started is not None and started <= at:
        parent = accepted_by(root, state, started)
        net, seconds = parent["live_weights"] - state["live_weights"], at - started
        result["goal_window"] = {"started_at": started, "first_parent_cycle": parent["cycle"], "net": net,
                                 "calendar_seconds": seconds, "calendar_weights_per_hour": net * 3600 / seconds if seconds else 0.,
                                 "target_live_weights": total // 20, "target_achieved": needed == 0}
    return result


def save_cutoff_report(root, now, deadline=None):
    status = campaign_status(root, now, deadline)
    if status["remaining_hours"] > 0:
        raise ValueError("The campaign cutoff has not arrived")
    cursor = root / "accepted.json"
    current = read(cursor)
    work = root / f"cycle_{current['cycle']+1:03d}"
    pending = work / "accepted.json"
    verified = None
    if pending.is_file():
        try:
            accepted_at = read(pending)["accepted_at"]
            if not math.isfinite(accepted_at):
                raise ValueError(f"Pending acceptance has an invalid timestamp at {pending}")
            if accepted_at <= status["as_of"]:
                verified = pending_dynamic_acceptance(work, current, cutoff=status["as_of"])
        except (IncompleteCheckpoint, InvalidPendingAcceptance, TrainingInputsError,
                ValueError, KeyError, TypeError, FileNotFoundError) as error:
            checkpoint = Path(status["checkpoint"]).resolve()
            if complete_checkpoint(checkpoint.parents[1], status["step"]).resolve() != checkpoint:
                raise ValueError(f"The accepted checkpoint differs from the cutoff cursor: {checkpoint}") from error
            status["pending_acceptance_error"] = str(error)
    if verified is not None:
        record(cursor, verified)
        status = campaign_status(root, now, deadline)
    path = root / "bounded_pruning/deadline_report.json"
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(json.dumps(status, indent=2))
        staged.replace(path)
    return path


def bootstrap(root, state):
    failed, ceiling, failed_cycle, accepted_cycle = None, None, None, None
    for cycle in range(state["cycle"], 0, -1):
        work = root / f"cycle_{cycle:03d}"
        if failed is None and (work / "positive/arm.json").is_file():
            arm = read(work / "positive/arm.json")
            if not arm["checkpoint"]:
                path = root / arm["run"] / "metrics.jsonl"
                events = [r for _, r in complete_metric_lines(path.read_bytes()) if r["kind"] == "prune"]
                if events:
                    failed, failed_cycle = (arm, events), cycle
        if ceiling is None and (work / "accepted.json").is_file():
            accepted = read(work / "accepted.json")
            if accepted.get("deadline_policy", {}).get("active") == "positive":
                path = Path(accepted["checkpoint"]).parents[1] / "metrics.jsonl"
                caps = [r["pos_rms_ceiling"] for _, r in complete_metric_lines(path.read_bytes())
                        if r["kind"] == "prune" and r.get("pos_rms_ceiling")]
                if caps:
                    ceiling, accepted_cycle = max(caps), cycle
        if failed and ceiling:
            arm, events = failed
            dose = smaller_dose(events, {"target": arm["target"], "budget": arm["budget_per_cut"], "risk_cap": ceiling})
            return dose, {"failed_cycle": failed_cycle, "risk_cycle": accepted_cycle}
    raise ValueError("Bounded rollout needs a measured failed cut and an accepted finite RMS ceiling")


def realized_limits(entry):
    dose, measured = entry["dose"], entry.get("measured")
    if not measured:
        return dose
    return {"target": min(dose["target"], measured["peak_count"]),
            "budget": min(dose["budget"], measured["peak_spend"]), "risk_cap": min(dose["risk_cap"], measured["risk_cap"])}


def eligible_methods(dose, failures, methods=METHODS):
    retired = set()
    for entry in failures:
        failed = realized_limits(entry)
        # A discrete weight leaves a small unspent residual even when the signed budget binds.
        same_spend = math.isclose(dose["budget"], failed["budget"], rel_tol=1e-4)
        if (dose["target"] >= failed["target"] and dose["risk_cap"] >= failed["risk_cap"]
                and (same_spend or dose["budget"] >= failed["budget"])):
            retired.add(entry["method"])
    return [method for method in methods if method not in retired]


def measured_history(root, state, failures):
    """Recover measurements from the pinned arm receipts of controllers predating measured promotion."""
    previous = state["deadline_policy"]
    winner = previous.get("measured")
    missing = [entry for entry in failures if "measured" not in entry]
    row = state
    while row.get("deadline_policy", {}).get("bounded") and (missing or (row is state and winner is None)):
        work = root / f"cycle_{row['cycle']:03d}"
        parent = row.get("previous_checkpoint")
        parent_live = row["live_weights"] + row.get("net_removed", 0)
        for path in work.glob("bounded_*_*/arm.json"):
            arm = read(path)
            if not parent or arm["source"] != parent:
                continue
            tier = {"target": arm["target"], "budget": arm["budget_per_cut"], "risk_cap": arm["bounded_cut"]["risk_cap"]}
            if (row is state and arm["checkpoint"] == row["checkpoint"]
                    and arm["mode"] == previous["active"] and tier == previous["dose"]):
                winner = cut_measurements(arm["cuts"], tier)
            for entry in missing[:]:
                if (entry["live"], entry["method"], entry["dose"]) == (parent_live, arm["mode"], tier):
                    entry.update(run=arm["run"], measured=cut_measurements(arm["cuts"], tier))
                    missing.remove(entry)
        prior = root / f"cycle_{row['cycle']-1:03d}/accepted.json"
        if not missing or not prior.is_file():
            break
        row = read(prior)
    return winner


def routine_cycles(rows, state):
    policy = state["deadline_policy"]
    profile, cap = policy.get("recovery_profile", "baseline"), policy.get("gradient_cap")
    cadence = policy.get("cut_cadence", CADENCE)
    return [r for r in rows if r.get("deadline_policy", {}).get("bounded")
            and not r["deadline_policy"]["comparison_complete"] and r.get("cycle_compute_seconds")
            and r["deadline_policy"].get("pace_trial_failed_cycle") != r["cycle"]
            and r["deadline_policy"].get("loaded_trial_cycle") != r["cycle"]
            and r["deadline_policy"]["active"] == policy["active"]
            and r["deadline_policy"].get("cut_cadence", CADENCE) == cadence
            and r["deadline_policy"].get("budget_carry", False) == policy.get("budget_carry", False)
            and r["deadline_policy"].get("bounded_drop_rate") == policy.get("bounded_drop_rate")
            and r["deadline_policy"].get("bounded_label_smoothing") == policy.get("bounded_label_smoothing")
            and r["deadline_policy"].get("bounded_train_img_size") == policy.get("bounded_train_img_size")
            and r["deadline_policy"].get("recovery_full_resolution_offset") == policy.get("recovery_full_resolution_offset")
            and r["deadline_policy"].get("recovery_smoothing_switch") == policy.get("recovery_smoothing_switch")
            and r["deadline_policy"].get("recovery_weight_average_every") == policy.get("recovery_weight_average_every")
            and r["deadline_policy"].get("moving_recovery_average_offset") == policy.get("moving_recovery_average_offset")
            and r["deadline_policy"].get("match_full_weight_averaging", False) == policy.get("match_full_weight_averaging", False)
            and r["deadline_policy"].get("averaged_recovery_lr") == policy.get("averaged_recovery_lr")
            and r["deadline_policy"].get("averaged_fixed_tail_blocks") == policy.get("averaged_fixed_tail_blocks")
            and r["deadline_policy"].get("averaged_recovery_margin_weight") == policy.get("averaged_recovery_margin_weight")
            and r["deadline_policy"].get("averaged_recovery_rank_temperature") == policy.get("averaged_recovery_rank_temperature")
            and r["deadline_policy"].get("averaged_recovery_rank_from_start", False) == policy.get("averaged_recovery_rank_from_start", False)
            and r["deadline_policy"].get("aggregate_net_floor") == policy.get("aggregate_net_floor")
            and r["deadline_policy"].get("carry_ceiling") == policy.get("carry_ceiling")
            and r["deadline_policy"].get("row_cut_fraction") == policy.get("row_cut_fraction")
            and r["deadline_policy"].get("row_cut_fraction_max") == policy.get("row_cut_fraction_max")
            and r["deadline_policy"].get("carry_multiplier") == policy.get("carry_multiplier")
            and r["deadline_policy"].get("emphasize_signed_strength", False) == policy.get("emphasize_signed_strength", False)
            and r["deadline_policy"].get("refresh_reconstruction", False) == policy.get("refresh_reconstruction", False)
            and r["deadline_policy"].get("limit_compensation", False) == policy.get("limit_compensation", False)
            and r["deadline_policy"].get("project_compensation", False) == policy.get("project_compensation", False)
            and r["deadline_policy"].get("repair_recent_defrost", False) == policy.get("repair_recent_defrost", False)
            and r["deadline_policy"].get("localize_compensation", False) == policy.get("localize_compensation", False)
            and r["deadline_policy"].get("minimize_signed_spend", False) == policy.get("minimize_signed_spend", False)
            and r["deadline_policy"].get("signed_spend_margin", 0.) == policy.get("signed_spend_margin", 0.)
            and r["deadline_policy"].get("prefer_agreeing_panels", False) == policy.get("prefer_agreeing_panels", False)
            and r["deadline_policy"].get("maximize_agreeing_panels", False) == policy.get("maximize_agreeing_panels", False)
            and r["deadline_policy"].get("activation_residual", False) == policy.get("activation_residual", False)
            and r["deadline_policy"].get("live_activation_residual", False) == policy.get("live_activation_residual", False)
            and r["deadline_policy"].get("live_panel_floor") == policy.get("live_panel_floor")
            and r["deadline_policy"].get("risk_backfill_caps") == policy.get("risk_backfill_caps")
            and r["deadline_policy"].get("first_cut_only_spend_margin", False) == policy.get("first_cut_only_spend_margin", False)
            and r["deadline_policy"].get("defrost_ratio", DEFROST) == policy.get("defrost_ratio", DEFROST)
            and r["deadline_policy"].get("recovery_profile", "baseline") == profile
            and r["deadline_policy"].get("gradient_cap") == cap]


def steady_cycles(regular, state, dose):
    latest = regular[-2:]
    if [r["cycle"] for r in latest] != [state["cycle"] - 1, state["cycle"]]:
        return []
    if any((r["deadline_policy"]["active"], r["deadline_policy"]["dose"])
           != (state["deadline_policy"]["active"], dose) for r in latest):
        return []
    return latest


def logged_gradient_peak(events):
    norms = (row.get("grad_norm") for row in events if row["kind"] == "train")
    return max((norm for norm in norms if isinstance(norm, (int, float)) and 0 < norm < math.inf), default=0.)


def gradient_outlier_threshold(root, state, dose):
    """Use comparable accepted runs at this dose to interpret a hard-stop gradient spike."""
    rows = routine_cycles(recent(root, state["cycle"], 6), state)
    peaks = []
    for row in rows:
        checkpoint = row.get("checkpoint")
        if not checkpoint or row["deadline_policy"]["dose"] != dose:
            continue
        metrics = Path(checkpoint).parent.parent / "metrics.jsonl"
        if metrics.is_file():
            peak = logged_gradient_peak(event for _, event in complete_metric_lines(metrics.read_bytes()))
            if peak:
                peaks.append(peak)
    if len(peaks) < 3:
        return GRADIENT_OUTLIER
    return min(GRADIENT_OUTLIER, 4 * max(ROBUST_GRADIENT_CAP, *peaks))


def pace_retreat(rows, state, dose, misses, required):
    """Size a smaller trial using two observed routine cycles and the failed cut's realized limits."""
    steady = steady_cycles(routine_cycles(rows, state), state, dose)
    realized = cut_measurements(misses, dose)
    if not steady or not realized or required <= 0:
        return None
    seconds = max(r["accepted_at"] - r["wall_start"] for r in steady)
    net = min(r["net_removed"] for r in steady)
    if seconds <= 0 or net <= 0:
        return None
    min_net = math.ceil(required * seconds / 3600)
    target = math.ceil(min_net * 1.01 * dose["target"] / net)
    realized_count = min(dose["target"], realized["min_count"])
    # Leave meaningful margin from the failed dose, while an ordinary half dose
    # already suffices when the projected count is below it.
    if not realized_count // 2 < target <= .92 * realized_count:
        return None
    budget = min(dose["budget"], realized["min_spend"]) * (target / realized_count)
    return {"dose": {"target": target, "budget": budget, "risk_cap": dose["risk_cap"]},
            "routine_seconds": seconds, "minimum_net": min_net, "required_per_hour": required}


def accepted_extension_steps(row):
    outcome = row.get("recovery_horizon", {}).get("outcome") or {}
    if outcome.get("status") != "passed":
        return 0
    cadence = row.get("deadline_policy", {}).get("cut_cadence")
    earliest = max(2000, bounded_recovery_minimum(cadence)) if cadence in BOUNDED_SCHEDULE else 2000
    offset = outcome.get("offset", 0)
    if earliest == 2000:
        return offset
    parent_step = Path(row.get("previous_checkpoint", "")).name.removeprefix("step_")
    if parent_step.isdigit() and type(row.get("step")) is int:
        return max(0, row["step"] - int(parent_step) - earliest)
    return max(0, offset - (earliest - 2000))


def repeated_recovery_delay(steady):
    extensions = [accepted_extension_steps(row) for row in steady]
    return min(extensions) >= RECOVERY_INTERVAL and max(extensions) >= 3 * RECOVERY_INTERVAL


def early_profile_proposal(steady, state, required):
    """Shift the LR switch when the same qualifying recipe repeatedly needs extra recovery."""
    previous = state["deadline_policy"]
    failed = previous.get("early_profile_failed")
    if (failed and (failed["method"], failed["cadence"]) == (previous["active"], previous.get("cut_cadence", CADENCE))
            and abs(failed["live_weights"] - state["live_weights"]) <= .05 * failed["live_weights"]):
        return None
    seconds = [row["accepted_at"] - row["wall_start"] for row in steady]
    if any(duration <= 0 for duration in seconds):
        return None
    fastest = max(row["net_removed"] * 3600 / duration for row, duration in zip(steady, seconds, strict=True))
    return previous["dose"], {"recovery_profile": "early", "reference_cycles": [r["cycle"] for r in steady],
                              "minimum_net": math.ceil(.995 * min(r["net_removed"] for r in steady)),
                              "minimum_arm_rate": max(required, 1.02 * fastest)}


def measured_larger_dose(steady, policy, requested, limit):
    """Use live signed-cost probes to size a fresh, paired count trial."""
    cadence, incumbent = policy.get("cut_cadence", CADENCE), policy["dose"]
    if len(steady) < 2 or not policy.get("budget_carry"):
        return None
    target = (6 * incumbent["target"] + 4) // 5
    if not requested <= target <= 830640 or limit is not None and target >= limit:
        return None
    budget = min(.05, incumbent["budget"] * (target / incumbent["target"]) ** 1.5)
    margin = policy.get("signed_spend_margin", 0.)
    for row in steady:
        measured = row["deadline_policy"].get("measured") or {}
        if ((measured.get("cuts"), measured.get("min_count"), measured.get("observed_larger_target"))
                != (cadence, incumbent["target"], target)
                or not 0 < measured.get("maximum_larger_cut_minimum_spend", math.inf) <= .95 * budget - margin):
            return None
    return {"target": target, "budget": budget, "risk_cap": incumbent["risk_cap"]}


def carried_wider_count_floors(measured, policy, target, wider, cadence, *, ceiling=.075):
    minimums, probes = measured.get("minimum_cut_spends", []), measured.get("wider_minimum_cut_spends", [])
    if (measured.get("observed_wider_target") != wider or measured.get("min_count") != target
            or len(minimums) != cadence or len(probes) != cadence - 1):
        return []
    counts, spent = [target], [.05]
    margin = 0. if policy.get("first_cut_only_spend_margin") else policy.get("signed_spend_margin", 0.)
    for slot, (base, upper) in enumerate(zip(minimums[1:], probes, strict=True), 2):
        if not 0 < base <= upper < math.inf:
            return []
        cap = carried_budget_cap(.05, slot, math.fsum(spent), ceiling=ceiling)
        if cap < base:
            count = math.floor(target * cap / base)
        else:
            count = larger_count_floor(target, wider, base, upper, cap)
        if count <= 0:
            return []
        counts.append(count)
        # A partial cut can spend its entire cap. A full cut is bounded by
        # the exact prefix cost and ranking margin even if they leave carry.
        spent.append(live_reconstruction_spend_cap(cap, upper, signed_spend_margin=margin))
    return counts


def aggregate_larger_dose(steady, policy, pace, limit, *, wider=False):
    """Size a wider nominal cut from two accepted runs' conservative per-slot prefixes."""
    incumbent = policy["dose"]
    cadence, ratio = policy.get("cut_cadence", CADENCE), policy.get("defrost_ratio", DEFROST)
    target = ((7 if wider else 6) * incumbent["target"] + 4) // 5
    remaining = pace.get("remaining_seconds", 0.)
    if (len(steady) < 2 or cadence < AVERAGED_WINDOW_CADENCE or not policy.get("budget_carry")
            or incumbent["budget"] != .05 or target > 830640 or limit is not None and target >= limit):
        return None
    if wider and (policy.get("carry_ceiling") or not policy.get("live_activation_residual") or policy.get("risk_backfill_caps")):
        return None
    projections, original_projections, times, previous_rates = [], [], [], []
    for row in steady:
        measured = row["deadline_policy"].get("measured") or {}
        counts = (carried_wider_count_floors(measured, policy, incumbent["target"], target, cadence)
                  if wider else measured.get("larger_count_floors", []))
        elapsed = row["accepted_at"] - row["wall_start"]
        if (not wider and measured.get("observed_larger_target") != target or len(counts) != cadence
                or not all(type(count) is int and 0 < count <= target for count in counts)
                or counts[0] != incumbent["target"] or not 0 < elapsed < math.inf):
            return None
        projections.append(sum(count - round(ratio * count) for count in counts))
        if wider:
            original = carried_wider_count_floors(measured, policy, incumbent["target"], target, cadence, ceiling=.05)
            if len(original) != cadence:
                return None
            original_projections.append(sum(count - round(ratio * count) for count in original))
        times.append(elapsed)
        previous_rates.append(3600 * row["net_removed"] / elapsed)
    # Charge a full routine interval for the new control, and allow for extra
    # reconstruction time at the widened count inside the candidate arm.
    control_seconds = max(times)
    if remaining <= control_seconds:
        return None
    minimum = math.ceil(.98 * min(projections))
    nominal = math.ceil(.98 * cadence * (target - round(ratio * target)))
    minimum_rate = max(1.02 * max(previous_rates), pace["required"] * remaining / (remaining - control_seconds))
    if (not 1.02 * max(row["net_removed"] for row in steady) <= minimum <= nominal
            or wider and min(projections) <= 1.01 * min(original_projections)
            or minimum * 3600 / (control_seconds + cadence) < minimum_rate):
        return None
    trial = {"minimum_net": minimum, "minimum_arm_rate": minimum_rate, "aggregate_opening_floor": incumbent["target"],
             "comparison_seconds": 4700, "reference_cycles": [row["cycle"] for row in steady]}
    if wider:
        trial["carry_ceiling"] = .075
    return {**incumbent, "target": target}, trial


def qualified_aggregate_net(policy, dose, method, cadence, ratio, *, carry_ceiling=None):
    qualified = (policy.get("dose"), policy.get("active"), policy.get("cut_cadence", CADENCE), policy.get("defrost_ratio", DEFROST),
                 policy.get("carry_ceiling"))
    if (dose, method, cadence, ratio, carry_ceiling) == qualified:
        return policy.get("aggregate_net_floor", 0)
    return 0


def integrated_average_recovery_proposal(state, settings):
    """Transfer an accepted higher-rate fixed recovery to a fresh paired moving arm."""
    prior = state["deadline_policy"]
    split = prior.get("post_stop_split", {})
    lr = split.get("fixed_tail_lr")
    rate = split.get("candidate_rate", 0.)
    if (prior.get("cut_cadence") != AVERAGED_WINDOW_CADENCE or not prior.get("comparison_complete")
            or prior.get("active") != "curvature" or prior.get("recovery_profile") != "early"
            or prior.get("recovery_weight_average_every") != RECOVERY_INTERVAL or prior.get("averaged_recovery_lr")
            or not prior.get("budget_carry") or split.get("saved_reference") is not True
            or type(lr) not in (int, float) or not settings["extension_lr"] < lr <= settings["training_lr"]
            or not 0 < rate < math.inf or not split.get("cut_run", "").endswith("_bounded_averaged_window")):
        return None
    dose, cadence = prior["dose"], prior["cut_cadence"]
    target, ratio = dose["target"], prior.get("defrost_ratio", DEFROST)
    net = cadence * (target - round(ratio * target))
    measured = prior.get("measured") or {}
    if (measured.get("cuts"), measured.get("min_count"), state["net_removed"]) != (cadence, target, net):
        return None
    return dose, {"averaged_recovery_lr": lr, "minimum_net": math.ceil(.98 * net),
                  "minimum_arm_rate": rate * 1.02, "reference_cycles": [state["cycle"]], "comparison_seconds": 4700}


def margin_recovery_proposal(root, state, settings, required):
    """Test a top-1 recovery objective after the wider mask nearly meets accuracy under CE alone."""
    prior = state["deadline_policy"]
    ratio = prior.get("defrost_ratio", DEFROST)
    if (prior.get("active") != "curvature" or prior.get("recovery_profile") != "early"
            or prior.get("cut_cadence") != TRIMMED_SPLIT_CADENCE or not prior.get("budget_carry")
            or ratio not in (TRIMMED_DEFROST, DEFROST) or required <= 0):
        return None
    reference = state
    work = root / f"cycle_{reference['cycle']:03d}"
    earlier = moving_rank_proposal(root, work, state, settings, required)
    if earlier is not None or ratio != TRIMMED_DEFROST:
        return earlier
    rank = rank_recovery_proposal(root, work, state, settings, required)
    if rank is not None:
        return rank
    if not (work / AVERAGED_WINDOW_SETTLE_PLAN).is_file() and state["cycle"] > 1:
        tried = work / "bounded_pace_trial.json"
        earlier = root / f"cycle_{state['cycle']-1:03d}"
        earlier_acceptance = earlier / "accepted.json"
        if (tried.is_file() and read(tried).get("averaged_recovery_margin_weight")) or not earlier_acceptance.is_file():
            return None
        reference = read(earlier_acceptance)
        if reference["checkpoint"] != state["previous_checkpoint"] or reference["deadline_policy"]["dose"] != prior["dose"]:
            return None
        work = earlier
    plan_path, result_path = work / AVERAGED_WINDOW_SETTLE_PLAN, work / AVERAGED_WINDOW_SETTLE_RESULT
    if not plan_path.is_file() or not result_path.is_file():
        return None
    plan, outcome = read(plan_path), read(result_path)
    source = reference["previous_checkpoint"]
    if ((plan["source"], outcome["source"], outcome["reason"], plan["dose"], plan["defrost_ratio"], plan["cut_cadence"])
            != (source, source, TRAINING_CROP_STAGED_TAIL_MISS, prior["dose"], TRIMMED_DEFROST, AVERAGED_WINDOW_CADENCE)
            or not settings["extension_lr"] < plan["fixed_tail_lr"] <= settings["training_lr"]):
        return None
    name = plan["settle_run"]
    if Path(name).name != name or not name.startswith(f"fast_c{reference['cycle']:03d}_deadline_bounded_averaged_window_tail_"):
        return None
    run = root / f"{name}_tail_{plan['tail_end']}"
    latest = run / "ckpt/latest"
    if latest.is_file():
        finish = latest.read_text().strip().removeprefix("step_")
        if not finish.isdecimal():
            return None
        step = int(finish)
        complete_checkpoint(run, step)
    else:
        # Publication rotates provisional checkpoints. The prospective trial uses their logged evidence and a new parent.
        metrics_path = run / "metrics.jsonl"
        if not metrics_path.is_file():
            return None
        terminal = [row for _, row in complete_metric_lines(metrics_path.read_bytes())
                    if row["kind"] == "recovery_decision" and row.get("status") in {"trend_stop", "plateau", "ceiling"}]
        if not terminal:
            return None
        step = terminal[-1]["step"]
    if not plan["minimum_end"] <= step <= plan["tail_end"]:
        return None
    history = holdout(run)
    metrics = [history[point] for point in range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL)]
    top1, floor = [row["top1"] for row in metrics], settings["min_top1"]
    if (sum(value >= floor for value in top1) != 2 or min(top1) < floor - .001
            or not all(0 < row["loss"] <= settings["max_loss"] for row in metrics)):
        return None
    return prior["dose"], {"cut_cadence": AVERAGED_WINDOW_CADENCE, "same_dose_cadence": True, "gross_fraction": .98,
                            "bounded_train_img_size": plan["train_img_size"], "averaged_recovery_lr": plan["fixed_tail_lr"],
                            "averaged_recovery_margin_weight": .10, "minimum_net": plan["minimum_net"],
                            "minimum_arm_rate": max(plan["minimum_arm_rate"], .8 * required), "comparison_seconds": 4700,
                            "reference_cycles": [reference["cycle"]]}


def rank_recovery_proposal(root, work, state, settings, required):
    """Change the recovery objective after a full-width arm loses accuracy while CE remains within its limit."""
    label = "bounded_pace_margin_recovery_curvature"
    overlay_path = work / MARGIN_STARTUP_PLAN
    result_path, arm_path = work / "bounded_pace_trial.json", work / label / "arm.json"
    if not all(path.is_file() for path in (overlay_path, result_path, arm_path)):
        return None
    replay_plan = work / MARGIN_WINDOW_PLAN
    if ((work / MARGIN_WINDOW_RESULT).is_file() and replay_plan.is_file()
            and read(replay_plan).get("averaged_recovery_rank_temperature") is not None):
        return None
    plan, result, arm = read(overlay_path)["plan"], read(result_path), read(arm_path)
    trial = plan["pace_trial"]
    source, dose = state["previous_checkpoint"], state["deadline_policy"]["dose"]
    cadence, ratio = AVERAGED_WINDOW_CADENCE, TRIMMED_DEFROST
    run = f"fast_c{state['cycle']:03d}_deadline_{label}"
    if ((plan["source"], result["source"], arm["source"], plan["dose"], result["reason"], arm["run"], arm["reason"],
         arm.get("cut_cadence"), arm.get("defrost_ratio"), arm.get("train_img_size"), arm.get("averaged_recovery_margin_weight"))
            != (source, source, source, dose, "holdout", run, "integrated_plateau", cadence, ratio, 224, .10)
            or arm["checkpoint"] or trial.get("averaged_recovery_rank_temperature") is not None):
        return None
    cuts, returns = arm["cuts"], arm.get("defrosts", [])
    target = dose["target"]
    if (not retains_cut_dose(cuts, target, cadence, trial["gross_fraction"]) or len(returns) != cadence
            or any(row["restored"] != round(ratio * cut["pos_n"]) for row, cut in zip(returns, cuts, strict=True))):
        return None
    outcome = arm["recovery"]["outcome"]
    history = holdout(root / run)
    step = arm["step"]
    window = [history.get(point) for point in range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL)]
    floor = settings["min_top1"]
    if (outcome.get("top1_fails") is not True or outcome.get("loss_fails") is not False
            or not all(row and 0 < row["loss"] <= settings["max_loss"] and floor - .003 <= row["top1"] for row in window)
            or not any(row["top1"] >= floor for row in window)):
        return None
    return dose, {**{key: trial[key] for key in ("cut_cadence", "same_dose_cadence", "gross_fraction", "bounded_train_img_size",
                                                "averaged_recovery_lr", "minimum_net", "comparison_seconds")},
                  "averaged_recovery_margin_weight": .15, "averaged_recovery_rank_temperature": .25,
                  "minimum_arm_rate": max(trial["minimum_arm_rate"], .8 * required), "reference_cycles": [state["cycle"]]}


def moving_rank_proposal(root, work, state, settings, required):
    """Apply the rank objective during live cuts after a recovery-only comparison fails accuracy."""
    run = f"fast_c{state['cycle']:03d}_deadline_bounded_margin_window"
    plan_path, result_path = work / MARGIN_WINDOW_PLAN, work / MARGIN_WINDOW_RESULT
    arm_path = work / "bounded_margin_window/arm.json"
    if (work / MOVING_RANK_WINDOW_RESULT).is_file() or not all(path.is_file() for path in (plan_path, result_path, arm_path)):
        return None
    trial, result, arm = read(plan_path), read(result_path), read(arm_path)
    source, dose = state["previous_checkpoint"], state["deadline_policy"]["dose"]
    cadence, ratio = AVERAGED_WINDOW_CADENCE, TRIMMED_DEFROST
    if ((trial["source"], result["source"], arm["source"], trial["dose"], arm["run"], arm.get("cut_cadence"), arm.get("defrost_ratio"))
            != (source, source, source, dose, run, cadence, ratio)
            or trial.get("averaged_recovery_rank_temperature") != .25 or trial.get("averaged_recovery_rank_from_start")
            or arm["checkpoint"] or arm["reason"] not in {"integrated_trend_stop", "integrated_plateau", "integrated_ceiling"}):
        return None
    cuts, returns = arm["cuts"], arm.get("defrosts", [])
    if (not retains_cut_dose(cuts, dose["target"], cadence, trial["gross_fraction"]) or len(returns) != cadence
            or any(row["restored"] != round(ratio * cut["pos_n"]) for row, cut in zip(returns, cuts, strict=True))):
        return None
    outcome = arm["recovery"]["outcome"]
    history = holdout(root / run)
    window = [history.get(step) for step in range(arm["step"] - 2 * RECOVERY_INTERVAL, arm["step"] + 1, RECOVERY_INTERVAL)]
    if (outcome.get("top1_fails") is not True or outcome.get("loss_fails") is not False
            or not all(row and 0 < row["loss"] <= settings["max_loss"] and settings["min_top1"] - .005 <= row["top1"] for row in window)):
        return None
    recipe = {key: trial[key] for key in ("cut_cadence", "same_dose_cadence", "gross_fraction", "bounded_train_img_size",
                                         "averaged_recovery_lr", "minimum_net", "comparison_seconds",
                                         "averaged_recovery_margin_weight", "averaged_recovery_rank_temperature")}
    return dose, {**recipe, "averaged_recovery_rank_from_start": True, "defrost_ratio": ratio,
                  "minimum_arm_rate": max(trial["minimum_arm_rate"], .8 * required), "reference_cycles": [state["cycle"]]}


def margin_startup_plan(root, work, state, settings, frozen, compute):
    """Use a ready margin or return comparison before the ordinary recipe makes meaningful progress."""
    path = work / MARGIN_STARTUP_PLAN
    if path.is_file():
        overlay = read(path)
        if overlay["original"] != frozen:
            raise ValueError("The margin comparison belongs to a different startup plan")
        return overlay["plan"]
    if (not frozen.get("pace_driven") or frozen.get("compare") or frozen.get("pace_trial") or frozen.get("dose_retry")
            or frozen["methods"] != ["curvature"] or (work / "bounded_regular_curvature/arm.json").is_file()):
        return frozen
    cycle, required = frozen.get("cycle"), frozen.get("pace_before", {}).get("required", 0.)
    if type(cycle) is not int or not 0 < required < math.inf:
        return frozen
    run = root / f"fast_c{cycle:03d}_deadline_bounded_regular_curvature"
    metrics = run / "metrics.jsonl"
    if metrics.is_file():
        rows = [row for _, row in complete_metric_lines(metrics.read_bytes())]
        opening = state.get("step")
        if (any(row["kind"] in {"train", "defrost", "recovery_decision"} for row in rows)
                or any(type(opening) is not int or row["step"] != opening for row in rows if row["kind"] == "prune")):
            return frozen
    proposal = margin_recovery_proposal(root, state, settings, required)
    if proposal is None:
        reference = margin_comparison_reference(root, state)
        if reference is not None:
            policy = {**state["deadline_policy"], "post_stop_split": reference}
            proposal = matched_split_lower_defrost({**state, "deadline_policy": policy}, required)
    if proposal is None:
        return frozen
    dose, trial = proposal
    if dose != frozen["dose"] or compute.deadline - time.time() < trial["comparison_seconds"] + EARLY_RESERVE_SECONDS:
        return frozen
    incumbent = {"dose": dose, "method": "curvature", "cut_cadence": frozen.get("cut_cadence", CADENCE),
                 "defrost_ratio": frozen.get("defrost_ratio", DEFROST), "budget_carry": frozen.get("budget_carry", False)}
    active = {**frozen, "compare": True, "comparison_wall_start": time.time(),
              "cut_cadence": trial.get("cut_cadence", incumbent["cut_cadence"]),
              "defrost_ratio": trial.get("defrost_ratio", incumbent["defrost_ratio"]), "pace_trial": {**trial, "incumbent": incumbent}}
    record(path, {"original": frozen, "plan": active})
    return active


def margin_comparison_reference(root, state):
    """Recover the measured training time of an accepted full-width paired margin arm."""
    prior = state["deadline_policy"]
    if not prior.get("comparison_complete") or not prior.get("averaged_recovery_margin_weight"):
        return None
    cycle = state["cycle"]
    work = root / f"cycle_{cycle:03d}"
    run = Path(state["checkpoint"]).parents[1].name
    prefix = f"fast_c{cycle:03d}_deadline_"
    label = run.removeprefix(prefix)
    fixed_window = label in {"bounded_margin_window", "bounded_moving_rank_window"}
    if run != prefix + label or not (fixed_window or label == "bounded_pace_margin_recovery_curvature"):
        return None
    arm_path, pair_path = work / label / "arm.json", work / f"{run}_pair.json"
    if fixed_window:
        rank_clock = work / label / "rank_clock.json"
        start_path = rank_clock if rank_clock.is_file() else work / label / "phase_clock.json"
    else:
        overlay = work / MARGIN_STARTUP_PLAN
        start_path = overlay if overlay.is_file() else work / "bounded_plan.json"
    if not all(path.is_file() for path in (arm_path, pair_path, start_path)):
        return None
    arm, pair, clock = read(arm_path), read(pair_path), read(start_path)
    source, checkpoint, net = state["previous_checkpoint"], state["checkpoint"], state["net_removed"]
    points = list(range(state["step"] - 2 * RECOVERY_INTERVAL, state["step"] + 1, RECOVERY_INTERVAL))
    window = pair["window"]
    if ((arm["source"], arm["checkpoint"], arm["net"], arm.get("averaged_recovery_margin_weight"))
            != (source, checkpoint, net, prior["averaged_recovery_margin_weight"])
            or arm.get("averaged_recovery_rank_temperature") != prior.get("averaged_recovery_rank_temperature")
            or arm.get("averaged_recovery_rank_from_start", False) != prior.get("averaged_recovery_rank_from_start", False)
            or (pair["source"], pair["checkpoint"], pair["passed"]) != (source, checkpoint, True)
            or [row["step"] for row in window] != points or not all(row["passed"] is True for row in window)):
        return None
    start = (clock["plan"].get("comparison_wall_start", start_path.stat().st_mtime)
             if "plan" in clock else clock["wall_start"])
    elapsed = arm["finished_at"] - start
    window_plan = work / (MOVING_RANK_WINDOW_PLAN if label == "bounded_moving_rank_window" else MARGIN_WINDOW_PLAN)
    if fixed_window and window_plan.is_file():
        elapsed += read(window_plan).get("calibration_seconds", 0.)
    if not 0 < elapsed < math.inf:
        return None
    return {"run": run, "control_end": state["step"], "saved_reference": True, "candidate_rate": 3600 * net / elapsed,
            "routine_candidate_seconds": elapsed}


def saved_margin_trial(root, work, state, settings, compute, cycle_clock):
    """Qualify a passing margin endpoint if the superseded opening was counted against its trial rate."""
    overlay_path, rejection_path = work / MARGIN_STARTUP_PLAN, work / "bounded_pace_trial.json"
    result = work / MARGIN_SAVED_RESULT
    if not overlay_path.is_file() or not rejection_path.is_file() or result.is_file():
        return None
    plan = read(overlay_path)["plan"]
    trial, rejection = plan["pace_trial"], read(rejection_path)
    if ("averaged_recovery_margin_weight" not in trial or (plan["source"], rejection["source"], rejection["reason"])
            != (state["checkpoint"], state["checkpoint"], "throughput")):
        return None
    label = "bounded_pace_margin_recovery_curvature"
    arm_path = work / label / "arm.json"
    if not arm_path.is_file():
        return None
    arm = read(arm_path)
    run = root / f"fast_c{plan['cycle']:03d}_deadline_{label}"
    dose, cadence, ratio = plan["dose"], trial["cut_cadence"], plan["defrost_ratio"]
    limits = {"source": state["checkpoint"], "run": run.name, "mode": "curvature", "budget_per_cut": dose["budget"],
              "target": dose["target"], "cut_cadence": cadence, "defrost_ratio": ratio, "recovery_profile": "early",
              "train_img_size": trial["bounded_train_img_size"], "label_smoothing": 0.,
              "recovery_weight_average_every": RECOVERY_INTERVAL, "averaged_recovery_lr": trial["averaged_recovery_lr"],
              "averaged_recovery_margin_weight": trial["averaged_recovery_margin_weight"]}
    if (not arm["checkpoint"] or any(arm.get(key) != value for key, value in limits.items()) or arm["net"] < trial["minimum_net"]
            or arm.get("averaged_recovery_rank_temperature") != trial.get("averaged_recovery_rank_temperature")
            or arm.get("averaged_recovery_rank_from_start", False) != trial.get("averaged_recovery_rank_from_start", False)
            or not retains_cut_dose(arm["cuts"], dose["target"], cadence, trial["gross_fraction"])):
        return None
    returns = arm.get("defrosts", [])
    if len(returns) != len(arm["cuts"]) or any(row["restored"] != round(ratio * cut["pos_n"])
                                               for row, cut in zip(returns, arm["cuts"], strict=True)):
        return None
    start = plan.get("comparison_wall_start", overlay_path.stat().st_mtime)
    elapsed = arm["finished_at"] - start
    rate = arm["net"] * 3600 / elapsed if elapsed > 0 else 0.
    if not trial["minimum_arm_rate"] <= rate < math.inf:
        return None
    step = arm["step"]
    try:
        if (str(complete_checkpoint(run, step).resolve()) != arm["checkpoint"]
                or state["live_weights"] - round(settings["prunable_weights"] / compression(run, step)) != arm["net"]
                or not acceptable(run, step, settings["max_loss"], settings["min_top1"])):
            return None
    except (OSError, RuntimeError, StopIteration, ValueError):
        return None
    clock = work / "bounded_margin_saved_clock.json"
    if not clock.is_file():
        record(clock, meter_stamp(compute, compute.checkpoint()))
    persisted = read(clock)

    def time_left():
        remaining = compute.checkpoint()
        available = min(CONTINUOUS_CE_SECONDS - charged_since(compute, persisted, remaining), remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Saved margin comparison reached its time allowance")
        return available

    recipe = {**settings, "cut_cadence": cadence, "defrost_ratio": ratio, "recovery_profile": "early",
              "bounded_train_img_size": trial["bounded_train_img_size"], "bounded_label_smoothing": 0.,
              "recovery_weight_average_every": RECOVERY_INTERVAL, "averaged_recovery_lr": trial["averaged_recovery_lr"],
              "averaged_recovery_margin_weight": trial["averaged_recovery_margin_weight"],
              "post_stop_routine_candidate_seconds": elapsed}
    for key in ("averaged_recovery_rank_temperature", "averaged_recovery_rank_from_start"):
        if key in trial:
            recipe[key] = trial[key]
    recipe.pop("recovery_full_resolution_offset", None)
    recipe.pop("recovery_smoothing_switch", None)
    try:
        if not qualify(root, work, state, recipe, compute, arm, time_left):
            raise QualityStop("Saved margin endpoint failed its matched holdout")
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        record(result, {"source": state["checkpoint"], "checkpoint": arm["checkpoint"], "reason": str(exc)})
        return None
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock,
                                   {**trial, "dose": plan["dose"], "in_process_averaging": True, "control_end": arm["step"]},
                                   arm, rate, saved_reference=True)


def pace_challenger(root, state, pace, failures, method="block", *, early_profile=False):
    """Propose a pace-sized trial, bracketed by this recipe's recent measured failures."""
    previous = state["deadline_policy"]
    incumbent = previous["dose"]
    cadence = previous.get("cut_cadence", CADENCE)
    defrost_ratio = previous.get("defrost_ratio", DEFROST)
    if not pace["on_pace"] and method == previous["active"] == "curvature":
        longer = longer_matched_cadence(root, state, pace["required"], remaining_seconds=pace.get("remaining_seconds", 0.))
        if longer is not None:
            return longer
        margin_reference = margin_comparison_reference(root, state)
        recovery_state = {**state, "deadline_policy": {**previous, "post_stop_split": margin_reference}} if margin_reference else state
        split_defrost = matched_split_lower_defrost(
            recovery_state, pace["required"], switched_ce_cut_seconds(root, state),
            calibration_seconds=reused_pack_calibration_seconds(root, state),
        )
        if split_defrost is not None:
            return split_defrost
    if (state["cycle"] - previous.get("recovery_profile_changed_cycle", -2) < 2
            or state["cycle"] - previous.get("cut_cadence_changed_cycle", -2) < 2
            or state["cycle"] - previous.get("budget_carry_changed_cycle", -2) < 2
            or state["cycle"] - previous.get("defrost_ratio_changed_cycle", -2) < 2
            or state["cycle"] - previous.get("loaded_trial_cycle", -2) < 2):
        return None
    extension = accepted_extension_steps(state)
    consider_early = (early_profile and extension >= RECOVERY_INTERVAL and method == previous["active"]
                      and method in BLOCK_METHODS and previous.get("recovery_profile", "baseline") == "baseline")
    rows = recent(root, state["cycle"], 8)
    # Charge the comparison, then measure the selector at its qualified dose before promoting again.
    for before, after in pairwise(rows[-3:]):
        old, new = before.get("deadline_policy", {}), after.get("deadline_policy", {})
        if (after["cycle"] >= state["cycle"] - 1 and after["cycle"] == before["cycle"] + 1
                and old.get("bounded") and new.get("bounded") and new.get("comparison_complete")
                and old["active"] != new["active"] == previous["active"]
                and new["dose"]["target"] >= old["dose"]["target"]):
            return None
    regular = routine_cycles(rows, state)
    steady = steady_cycles(regular, state, incumbent)
    recovery_limited = consider_early and bool(steady) and repeated_recovery_delay(steady)
    on_pace = pace["on_pace"]
    minimum_spend = previous.get("minimize_signed_spend", False)
    elapsed = 0.
    if steady:
        # A trailing hour can include or exclude a whole checkpoint at its boundary.
        # Size changes from consecutive complete cycles, including their startup.
        elapsed = steady[-1]["accepted_at"] - steady[0]["wall_start"]
        net = sum(r["net_removed"] for r in steady)
        if elapsed > 0:
            if net * 3600 >= pace["required"] * elapsed:
                return None
            if minimum_spend:
                on_pace = False
        latest_seconds = steady[-1]["accepted_at"] - steady[-1]["wall_start"]
        if (accepted_extension_steps(steady[0]) >= 3 * RECOVERY_INTERVAL and extension == 0
                and latest_seconds > 0 and steady[-1]["net_removed"] * 3600 >= pace["required"] * latest_seconds):
            return None
    if on_pace and not (consider_early or (previous.get("measured") or {}).get("budget_underfills")):
        return None
    if (not on_pace and cadence == CADENCE and method == previous["active"] == "curvature"
            and not previous.get("budget_carry")):
        expanded_split = expanded_split_proposal(root, regular, state, pace["required"])
        if expanded_split:
            return expanded_split
    if any(f["method"] == method and f.get("cycle", 0) > state["cycle"] - 2 for f in failures):
        return None
    if steady:
        if method == previous["active"] == "curvature" and not previous.get("budget_carry"):
            carry = budget_carry_proposal(steady, state, pace["required"])
            if carry:
                return carry
            if cadence == CADENCE:
                split = split_cadence_proposal(steady, state, pace["required"])
                if split:
                    return split
        if recovery_limited:
            profile_trial = early_profile_proposal(steady, state, pace["required"])
            if profile_trial:
                return profile_trial
    if not on_pace and cadence in BOUNDED_SCHEDULE and method == previous["active"] == "curvature":
        lower_defrost = lower_defrost_proposal(regular, state, pace["required"])
        if lower_defrost:
            return lower_defrost
    # Keep the qualified dose after a long holdout recovery.
    if on_pace or recovery_limited or extension >= 3 * RECOVERY_INTERVAL:
        return None
    if minimum_spend:
        if elapsed <= 0 or previous.get("pace_trial_failed_cycle", -4) > state["cycle"] - 4:
            return None
        seconds = elapsed / len(steady)
    else:
        durations = sorted(r["cycle_compute_seconds"] for r in regular)
        seconds = durations[len(durations) // 2] if durations else 1300
    # Allow for one qualification per four cycles at the current defrost ratio.
    requested = math.ceil(pace["required"] * (seconds + 300) / (3600 * cadence * (1 - defrost_ratio)))
    count = min(830640, max(requested, math.ceil(incumbent["target"] * 1.25)))
    limit = min((realized_limits(f)["target"] for f in failures if f["method"] == method
                 and f.get("cycle", 0) >= state["cycle"] - 6), default=None)
    if minimum_spend and method == previous["active"] == "curvature":
        wider = aggregate_larger_dose(steady, previous, pace, limit, wider=True)
        if wider is not None:
            return wider
        measured = measured_larger_dose(steady, previous, requested, limit)
        if measured is not None:
            net = cadence * (measured["target"] - round(defrost_ratio * measured["target"]))
            return measured, {"minimum_net": math.ceil(.98 * net), "minimum_arm_rate": pace["required"],
                              "observed_capacity_growth": True, "reference_cycles": [row["cycle"] for row in steady]}
        aggregate = aggregate_larger_dose(steady, previous, pace, limit)
        if aggregate is not None:
            return aggregate
    if limit is not None and count >= limit:
        count = math.isqrt(incumbent["target"] * limit)
    if count < incumbent["target"] * 1.15:
        return None
    multiple = count / incumbent["target"]
    dose = {"target": count, "budget": min(.05, incumbent["budget"] * multiple ** 1.5),
            "risk_cap": incumbent["risk_cap"]}
    incumbent_net = state.get("net_removed", 0)
    minimum_rate = incumbent_net * 3600 / seconds
    if minimum_spend:
        minimum_rate = max(pace["required"], minimum_rate)
    return dose, {"minimum_net": math.ceil(incumbent_net * 1.15),
                  "minimum_arm_rate": minimum_rate}


def switched_ce_cut_seconds(root, state):
    policy = state["deadline_policy"].get("post_stop_split", {})
    if policy.get("recovery_label_smoothing") != 0.:
        return None
    path = root / f"cycle_{state['cycle']:03d}" / SWITCHED_CE_TAIL
    if not path.is_file():
        return None
    plan = read(path)
    if ((plan["source"], plan["end"], plan["net"], plan["switch_to_plain"], plan["start"]) != (
            state["previous_checkpoint"], state["step"], state["net_removed"], True, policy["extension_from"])):
        return None
    seconds = plan["arm_seconds"]
    return seconds if 0 < seconds < math.inf else None


def reused_pack_calibration_seconds(root, state):
    """Recover the measured setup cost omitted by an accepted frozen-pack trial."""
    policy = state["deadline_policy"]
    split = policy.get("post_stop_split", {})
    cycle = state["cycle"]
    if (policy.get("comparison_complete") and policy.get("recovery_weight_average_every") == RECOVERY_INTERVAL
            and split.get("run") == f"fast_c{cycle:03d}_deadline_bounded_averaged_window"):
        work = root / f"cycle_{cycle:03d}"
        plan_path, arm_path = work / AVERAGED_WINDOW_PLAN, work / "bounded_averaged_window/arm.json"
        if not plan_path.is_file() or not arm_path.is_file():
            return 0.
        plan, arm = read(plan_path), read(arm_path)
        tier = plan["pool_tier"]
        if ((plan["source"], plan["dose"], arm["source"], arm["checkpoint"], arm["net"], arm["run"])
                == (state["previous_checkpoint"], policy["dose"], state["previous_checkpoint"], state["checkpoint"],
                    state["net_removed"], split["run"])
                and all(arm["bounded_cut"].get(key) == value for key, value in tier.items())):
            return measured_pack_setup_seconds(Path(tier["pack"]).parent, arm["source"], tier["sha256"])
        return 0.
    if not policy.get("comparison_complete") or "calibration_source" not in split:
        return 0.
    prefix = f"fast_c{state['cycle']:03d}_deadline_"
    run = split.get("run", "")
    name = run.removeprefix(prefix)
    trials = {"bounded_split_early_ce_curvature": EARLY_CE_SPLIT_PLAN,
              "bounded_split_intermediate_ce_curvature": INTERMEDIATE_CE_SPLIT_PLAN}
    if run != prefix + name or name not in trials:
        return 0.
    work = root / f"cycle_{state['cycle']:03d}"
    plan_path, arm_path = work / trials[name], work / name / "arm.json"
    if not plan_path.is_file() or not arm_path.is_file():
        return 0.
    try:
        plan, arm = read(plan_path), read(arm_path)
        pack = Path(plan["frozen_pack_directory"])
        inputs = (state["previous_checkpoint"], policy["dose"], state["checkpoint"], state["step"], state["net_removed"],
                  split["calibration_source"], run, str(pack / "calibration.pt"))
        observed = (plan["source"], plan["dose"], arm["checkpoint"], arm["step"], arm["net"], arm["source"], arm["run"],
                    arm["bounded_cut"]["pack"])
        if inputs != observed or pack == arm_path.parent:
            return 0.
    except (OSError, ValueError, TypeError, KeyError):
        return 0.
    return measured_pack_setup_seconds(pack, arm["source"], arm["bounded_cut"]["sha256"])


def measured_pack_setup_seconds(pack, source, digest):
    try:
        calibration = read(pack / "calibration.json")
        if (calibration["source"], calibration["sha256"]) != (source, digest):
            return 0.
        seconds = read(pack / "clock.json")["occupied_seconds"] - read(pack / "phase_clock.json")["occupied_seconds"]
    except (OSError, ValueError, TypeError, KeyError):
        return 0.
    return seconds if 0 < seconds < math.inf else 0.


def staged_defrost_rate(state, ratio, required, observed_rate, projected_rate):
    """Make room for 25% returns if 15% could subsequently reach the deadline."""
    policy = state["deadline_policy"]
    following = LOWER_DEFROST.get(ratio)
    if (policy.get("defrost_ratio") != TRIMMED_DEFROST or policy.get("cut_cadence") not in PACE_CADENCES
            or following is None or recently_rejected_defrost(state, following)):
        return None
    target = policy["dose"]["target"]
    retained = target - round(ratio * target)
    final_retained = target - round(following * target)
    minimum_rate = 1.02 * max(observed_rate, required * retained / final_retained)
    if projected_rate < 1.03 * minimum_rate:
        return None
    return {"minimum_arm_rate": minimum_rate, "following_defrost_ratio": following}


def longer_matched_cadence(root, state, required, *, remaining_seconds=0.):
    """Size a same-dose cadence trial from the measured paired recovery and wall time."""
    policy = state["deadline_policy"]
    cadence, ratio = policy.get("cut_cadence"), policy.get("defrost_ratio")
    smoothing = policy.get("bounded_label_smoothing")
    anneal = policy.get("recovery_smoothing_switch")
    if ((cadence, ratio) != (TRIMMED_SPLIT_CADENCE, TRIMMED_DEFROST) or not policy.get("comparison_complete")
            or not policy.get("activation_residual") or not policy.get("budget_carry")
            or not policy.get("repair_recent_defrost")
            or policy.get("recovery_profile") != "early" or type(smoothing) not in (int, float)
            or not 0 <= smoothing < 1 or bool(anneal) != (smoothing > 0) or required <= 0):
        return None
    interval, return_offset, _ = BOUNDED_SCHEDULE[cadence]
    last_return = (cadence - 1) * interval + return_offset
    if anneal and (anneal.get("value") != 0. or type(anneal.get("offset")) is not int or anneal["offset"] < last_return):
        return None
    split = policy.get("post_stop_split", {})
    rate = split.get("candidate_rate", 0.)
    dose, measured = policy["dose"], policy.get("measured") or {}
    target, net = dose["target"], state["net_removed"]
    nominal_net = cadence * (target - round(ratio * target))
    crop = policy.get("bounded_train_img_size") is not None
    observed_fraction = .98 if crop else 1.
    if not 0 < rate < 1.10 * required or measured.get("cuts") != cadence or net < (98 * nominal_net + 99) // 100:
        return None
    cycle, end = state["cycle"], state["step"]
    run = split.get("run", "")
    if not run.startswith(f"fast_c{cycle:03d}_deadline_") or Path(run).name != run:
        return None
    previous_path = root / f"cycle_{cycle-1:03d}/accepted.json"
    pair_name = split.get("qualified_pair", f"{run}_pair.json")
    if Path(pair_name).name != pair_name:
        return None
    pair_path = root / f"cycle_{cycle:03d}" / pair_name
    cut_run = split.get("cut_run", run)
    if not cut_run.startswith(f"fast_c{cycle:03d}_deadline_") or Path(cut_run).name != cut_run:
        return None
    metrics = root / cut_run / "metrics.jsonl"
    if not all(path.is_file() for path in (previous_path, pair_path, metrics, root / run / "metrics.jsonl")):
        return None
    previous, pair = read(previous_path), read(pair_path)
    anchor = previous["step"]
    baseline_updates = end - anchor
    compact = crop or baseline_updates != 1750
    verified_risk = (split.get("calibrated_risk_cap") == dose["risk_cap"]
                     or risk_backfill_valid(dose["risk_cap"], policy.get("risk_backfill_caps")))
    if compact and (not verified_risk or not (1750 if crop else 2000) <= baseline_updates <= 3250):
        return None
    if ((pair.get("source"), pair.get("checkpoint"), pair.get("passed"))
            != (previous["checkpoint"], state["checkpoint"], True)
            or previous["checkpoint"] != state["previous_checkpoint"]):
        return None
    schedule, window = pair.get("control_schedule", {}), pair.get("window", [])
    steps = list(range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
    switch = schedule.get("switch") or []
    pair_margin = .005 if compact else .00375
    smoothing_switch = {"step": anchor + anneal["offset"], "value": 0.} if anneal else None
    if (schedule.get("label_smoothing") != smoothing or schedule.get("profile") != "early"
            or schedule.get("train_img_size") != policy.get("bounded_train_img_size")
            or schedule.get("full_resolution_after") != recovery_resolution_switch(policy, anchor).get("full_resolution_after")
            or not switch or switch[0] != anchor + PROFILE_OFFSETS["early"]
            or schedule.get("label_smoothing_switch") != smoothing_switch or [row["step"] for row in window] != steps
            or any(row["passed"] is not True or not row["ce_gap"] <= pair_margin or not row["top1_gap"] >= -pair_margin
                   for row in window)):
        return None
    events = [row for _, row in complete_metric_lines(metrics.read_bytes())]
    cuts = [row for row in events if row["kind"] == "prune"]
    if ([row["step"] for row in cuts] != list(range(anchor, anchor + cadence * interval, interval))
            or not retains_cut_dose(cuts, target, cadence, observed_fraction)
            or cuts[0]["pos_n"] != target or min(row["pos_n"] for row in cuts) != measured.get("min_count")
            or any(not 0 < row.get("sec", 0.) < math.inf for row in cuts[1:])):
        return None
    holdouts = holdout(root / run)
    if not recovery_window_passes(holdouts, end, .685, .835 if compact else .836):
        return None
    intervals = [holdouts[b]["t"] - holdouts[a]["t"] for a, b in pairwise(steps)]
    if not all(0 < seconds < math.inf for seconds in intervals):
        return None
    scheduled = sum(row["pos_n"] - round(ratio * row["pos_n"]) for row in cuts)
    if scheduled != net:
        settings_path = root / "settings.json"
        if (not settings_path.is_file() or previous["live_weights"] - state["live_weights"] != net
                or not saved_mask_removals_match(Path(previous["checkpoint"]), Path(state["checkpoint"]),
                                                 read(settings_path)["prunable_weights"], previous["live_weights"],
                                                 state["live_weights"], scheduled)):
            return None
    choices = COMPACT_PLAIN_CE_CADENCES if compact else (LONG_PLAIN_CE_CADENCE,)
    minimum_rate = max(required, 1.10 * rate)
    comparison_seconds = 4700 if compact else MATCHED_SPLIT_DEFROST_SECONDS
    bridge_rate = 1.15 * rate
    # Charge the full comparison with no credit for its candidate removals.
    bridge_pays_back = crop and bridge_rate * (remaining_seconds - comparison_seconds) > rate * remaining_seconds
    best_rate, best = 0., None
    for longer in choices:
        new_interval, new_return, _ = BOUNDED_SCHEDULE[longer]
        final_return = (longer - 1) * new_interval + new_return
        retimed = {}
        if anneal:
            # Evaluation at a switch step runs before that update changes the objective.
            next_switch = max(anneal["offset"], final_return + 1)
            retimed["recovery_smoothing_switch"] = {"offset": next_switch, "value": 0.}
            extra_updates = next_switch - anneal["offset"]
        else:
            extra_updates = final_return - last_return
        extra_windows = math.ceil(extra_updates / RECOVERY_INTERVAL) if compact else 1
        if baseline_updates + extra_windows * RECOVERY_INTERVAL > 3750:
            continue
        extra = (longer - cadence) * (max(row["sec"] for row in cuts[1:]) + 4.)
        projected_seconds = 3600 * net / rate + extra + extra_windows * max(intervals)
        projected_net = longer * (target - round(ratio * target))
        projected_rate = 3600 * (min(net, scheduled) * longer / cadence) / projected_seconds
        margin = 1.03 if compact else 1.05
        trial = {"cut_cadence": longer, "same_dose_cadence": True, "minimum_net": (98 * projected_net + 99) // 100,
                 "reference_cycles": [cycle], "projected_seconds": projected_seconds, "gross_fraction": .98 if compact else 1.,
                 "comparison_seconds": comparison_seconds, **retimed}
        if projected_rate >= margin * minimum_rate:
            return dose, {**trial, "minimum_arm_rate": minimum_rate}
        if bridge_pays_back and projected_rate >= margin * bridge_rate and projected_rate > best_rate:
            best_rate, best = projected_rate, {**trial, "minimum_arm_rate": bridge_rate, "projected_rate": projected_rate}
    return (dose, best) if best is not None else None


def matched_split_lower_defrost(state, required, switched_cut_seconds=None, *, calibration_seconds=0.):
    """Use a fully delivered, matched split as the reference for an immediate 25% trial."""
    policy = state["deadline_policy"]
    measured = policy.get("measured") or {}
    split = policy.get("post_stop_split", {})
    rate = split.get("candidate_rate", 0.)
    routine_seconds = split.get("routine_candidate_seconds", 0.)
    if switched_cut_seconds is not None:
        rate = state["net_removed"] * 3600 / switched_cut_seconds
    elif 0 < routine_seconds < math.inf:
        rate = state["net_removed"] * 3600 / routine_seconds
    elif 0 < rate < math.inf and calibration_seconds:
        arm_seconds = state["net_removed"] * 3600 / rate
        rate = state["net_removed"] * 3600 / (arm_seconds + calibration_seconds)
    dose, cadence = policy["dose"], policy.get("cut_cadence", CADENCE)
    incumbent = policy.get("defrost_ratio", DEFROST)
    averaged = (cadence == AVERAGED_WINDOW_CADENCE
                and policy.get("recovery_weight_average_every") == RECOVERY_INTERVAL
                and split.get("saved_reference") is True and (0 < routine_seconds < math.inf or calibration_seconds > 0))
    eligible = ((cadence, incumbent) == (SPLIT_CADENCE, DEFROST)
                or ((cadence, incumbent) == (TRIMMED_SPLIT_CADENCE, TRIMMED_DEFROST)
                    and policy.get("row_cut_fraction") and split.get("saved_reference") is True
                    and not split.get("recovery_affine"))
                or averaged and incumbent == TRIMMED_DEFROST)
    if not eligible:
        return None
    ratio = LOWER_DEFROST[incumbent]
    if (not policy.get("budget_carry") or not policy.get("comparison_complete") or not 0 < rate < 1.05 * required
            or measured.get("cuts") != cadence or measured.get("min_count") != dose["target"]
            or recently_rejected_defrost(state, ratio)):
        return None
    target = dose["target"]
    observed_net = state["net_removed"]
    if observed_net != cadence * (target - round(incumbent * target)):
        return None
    projected_net = cadence * (target - round(ratio * target))
    minimum_rate = max(required, 1.02 * rate)
    # Leave room for the variation in startup and training time on the next parent.
    projected_rate = rate * projected_net / observed_net
    stage = {} if projected_rate >= 1.05 * minimum_rate else staged_defrost_rate(
        state, ratio, required, rate, projected_rate,
    )
    if stage is None:
        return None
    proposal = {"defrost_ratio": ratio, "minimum_net": math.ceil(.98 * projected_net),
                "minimum_arm_rate": minimum_rate, "reference_cycles": [state["cycle"]],
                "comparison_seconds": MATCHED_SPLIT_DEFROST_SECONDS, **stage}
    if switched_cut_seconds is not None:
        interval, offset, _ = BOUNDED_SCHEDULE[cadence]
        last_return = (cadence - 1) * interval + offset
        proposal["recovery_smoothing_switch"] = {
            "offset": RECOVERY_INTERVAL * math.ceil(last_return / RECOVERY_INTERVAL), "value": 0.,
        }
    return dose, proposal


def recently_rejected_defrost(state, ratio):
    policy = state["deadline_policy"]
    live = policy.get("lower_defrost_failed_live", 0)
    return (live > 0 and policy.get("lower_defrost_failed_ratio", LOWER_DEFROST[DEFROST]) == ratio
            and abs(live - state["live_weights"]) <= .05 * live)


def lower_defrost_proposal(regular, state, required):
    """Qualify fewer returns when the established cut dose cannot meet deadline pace."""
    policy = state["deadline_policy"]
    incumbent = policy.get("defrost_ratio", DEFROST)
    cadence = policy.get("cut_cadence", CADENCE)
    ratio = LOWER_DEFROST.get(incumbent)
    if ratio is None or recently_rejected_defrost(state, ratio):
        return None
    dose = policy["dose"]
    rows = regular[-3:]
    if len(rows) != 3 or rows[0]["cycle"] < state["cycle"] - 3 or rows[-1]["cycle"] < state["cycle"] - 1:
        return None
    durations = [row["accepted_at"] - row["wall_start"] for row in rows]
    counts = [row["net_removed"] for row in rows]
    if (any(row["deadline_policy"]["dose"] != dose or row["deadline_policy"].get("defrost_ratio", DEFROST) != incumbent
            or row["deadline_policy"].get("cut_cadence", CADENCE) != cadence
            for row in rows)
            or any(t <= 0 for t in durations) or min(counts) <= 0):
        return None
    if 3600 * sum(counts) >= required * sum(durations):
        return None
    recent_net = state.get("net_removed", min(counts))
    if incumbent != DEFROST:
        target = dose["target"]
        if min(recent_net, *counts) < .98 * cadence * (target - round(incumbent * target)):
            return None
    projected_net = min(recent_net, *counts) * (1 - ratio) / (1 - incumbent)
    net = math.ceil(max(1.05 * min(counts), .98 * projected_net))
    fastest = max(3600 * n / t for n, t in zip(counts, durations, strict=True))
    rate = max(required, 1.02 * fastest)
    projected_rate = projected_net * 3600 / (sum(durations) / len(durations))
    stage = {} if projected_rate >= rate else staged_defrost_rate(state, ratio, required, fastest, projected_rate)
    if projected_net < net or stage is None:
        return None
    proposal = {"defrost_ratio": ratio, "minimum_net": net, "minimum_arm_rate": rate, **stage,
                "reference_cycles": [r["cycle"] for r in rows]}
    if incumbent != DEFROST:
        proposal["comparison_seconds"] = MATCHED_SPLIT_DEFROST_SECONDS
    return dose, proposal


def budget_carry_proposal(steady, state, required):
    policy = state["deadline_policy"]
    rejected = policy.get("budget_carry_failed_live", 0)
    if rejected and abs(rejected - state["live_weights"]) <= .05 * rejected:
        return None
    dose = policy["dose"]
    nominal = dose["budget"]
    cadence = policy.get("cut_cadence", CADENCE)
    for row in steady:
        measured = row["deadline_policy"].get("measured") or {}
        spends = measured.get("minimum_cut_spends", [])
        first = measured.get("frozen_first_spend")
        if not measured.get("budget_underfills") or len(spends) != cadence or first is None:
            return None
        charge = [first]
        for slot, minimum in enumerate(spends[1:], 2):
            cap = budget_with_carry(nominal, slot, math.fsum(charge), minimum)
            if cap < minimum:
                return None
            # A hypothetical donor spends its whole allowance in this replay.
            charge.append(cap)
    ratio = policy.get("defrost_ratio", DEFROST)
    nominal_net = cadence * (dose["target"] - round(ratio * dose["target"]))
    minimum_net = math.ceil(.995 * nominal_net)
    seconds = max(r["accepted_at"] - r["wall_start"] for r in steady)
    if minimum_net <= max(r["net_removed"] for r in steady) or minimum_net * 3600 < required * seconds:
        return None
    return dose, {"budget_carry": True, "minimum_net": minimum_net, "minimum_arm_rate": required,
                  "reference_cycles": [r["cycle"] for r in steady]}


def split_cadence_proposal(steady, state, required):
    """Use repeated signed-budget underfill to try the same total dose in smaller cuts."""
    if not all((r["deadline_policy"].get("measured") or {}).get("budget_underfills") for r in steady):
        return None
    policy = state["deadline_policy"]
    rejected_live = policy.get("split_cadence_failed_live", 0)
    if abs(rejected_live - state["live_weights"]) <= .02 * rejected_live:
        return None
    dose = policy["dose"]
    target = dose["target"] // 2
    net = SPLIT_CADENCE * (target - round(policy.get("defrost_ratio", DEFROST) * target))
    seconds = max(r["accepted_at"] - r["wall_start"] for r in steady) + SPLIT_EXTRA_HOOK_SECONDS
    minimum_net = math.ceil(.995 * net)
    if minimum_net <= max(r["net_removed"] for r in steady) or minimum_net * 3600 < required * seconds:
        return None
    return {**dose, "target": target, "budget": dose["budget"] / 2}, {
        "cut_cadence": SPLIT_CADENCE, "minimum_net": minimum_net, "minimum_arm_rate": required,
    }


def expanded_split_proposal(root, regular, state, required, *, rejected_arm=None):
    """Use measured convex signed-cost prefixes to bound a larger 16-cut target."""
    policy = state["deadline_policy"]
    rejected = policy.get("split_cadence_failed_live", 0)
    if rejected and abs(rejected - state["live_weights"]) <= .02 * rejected:
        return None
    dose = policy["dose"]
    reference = [row for row in regular[-3:] if row["deadline_policy"]["dose"] == dose]
    if (len(reference) < 2 or reference[0]["cycle"] < state["cycle"] - 3
            or reference[-1]["cycle"] < state["cycle"] - 1):
        return None
    durations = [row["accepted_at"] - row["wall_start"] for row in reference]
    counts = [row["net_removed"] for row in reference]
    if any(duration <= 0 for duration in durations) or min(counts) <= 0 or 3600 * sum(counts) >= required * sum(durations):
        return None
    checkpoint = state.get("checkpoint")
    if not checkpoint:
        return None
    metrics = Path(checkpoint).parent.parent / "metrics.jsonl" if Path(checkpoint).is_absolute() else None
    expected_source = checkpoint
    if rejected_arm is None and policy.get("used_saved_early"):
        rejected_arm = root / f"cycle_{state['cycle']:03d}/bounded_incumbent_curvature/arm.json"
        expected_source = state["previous_checkpoint"]
    if rejected_arm is not None:
        if not rejected_arm.is_file():
            return None
        arm = read(rejected_arm)
        if (arm["source"], arm["mode"], arm["target"], arm["budget_per_cut"], arm["bounded_cut"]["risk_cap"]) != (
            expected_source, "curvature", dose["target"], dose["budget"], dose["risk_cap"],
        ):
            return None
        metrics = root / arm["run"] / "metrics.jsonl"
    if metrics is None or not metrics.is_file():
        return None
    cuts = [row for _, row in complete_metric_lines(metrics.read_bytes()) if row["kind"] == "prune"]
    if len(cuts) != CADENCE or not any(row.get("pos_limit") == "budget" and row["pos_n"] < dose["target"] for row in cuts):
        return None
    interval = BOUNDED_SCHEDULE[CADENCE][0]
    target, budget = dose["target"], dose["budget"]
    if any((row["step"], row.get("method"), row.get("pos_target"), row.get("budget_pos"), row.get("risk_cap")) != (
        cuts[0]["step"] + i * interval, "curvature", target, budget, dose["risk_cap"],
    ) for i, row in enumerate(cuts)):
        return None
    half, limit = target // 2, .98 * budget / 2
    sizes = [math.floor(.60 * target)]
    for row in cuts[1:]:
        lower, upper = row.get("pos_min_half_spend"), row.get("pos_min_target_spend")
        if (not isinstance(lower, (int, float)) or not isinstance(upper, (int, float))
                or not 0 < lower <= limit or not 2 * lower <= upper < math.inf):
            return None
        # Sorted positive costs yield a convex running sum. Its chord is an upper bound.
        sizes.append(half + math.floor((target - half) * (limit - lower) / (upper - lower)))
    split_target = min(sizes) // 1000 * 1000
    if split_target < math.ceil(.55 * target):
        return None
    ratio = policy.get("defrost_ratio", DEFROST)
    nominal_net = SPLIT_CADENCE * (split_target - round(ratio * split_target))
    minimum_net = math.ceil(max(.98 * nominal_net, 1.05 * max(counts)))
    rate = max(required, 1.02 * max(3600 * n / t for n, t in zip(counts, durations, strict=True)))
    seconds = sum(durations) / len(durations) + SPLIT_EXTRA_HOOK_SECONDS
    if minimum_net > nominal_net or minimum_net * 3600 < rate * seconds:
        return None
    return {**dose, "target": split_target, "budget": budget / 2}, {
        "cut_cadence": SPLIT_CADENCE, "expanded_split": True, "minimum_net": minimum_net,
        "minimum_arm_rate": rate, "reference_cycles": [row["cycle"] for row in reference],
    }


def routine_restore_seconds(row):
    """Read the fresh parent restore from a comparable, uninterrupted training run."""
    try:
        run = Path(row["checkpoint"]).parents[1]
        events = complete_metric_lines((run / "metrics.jsonl").read_bytes())
        initial = [event for _, event in events if event["kind"] == "init"]
        if (len(initial) != 1 or initial[0].get("ckpt") != row["previous_checkpoint"]
                or initial[0].get("fresh_gradient_window") is not True):
            return 0.
        seconds = initial[0]["load_seconds"]
    except (OSError, ValueError, IndexError, KeyError, TypeError):
        return 0.
    return seconds if type(seconds) in (int, float) and 0 < seconds < math.inf else 0.


def loaded_calibration_trial(root, state, settings, pace):
    """Use live routine timings to bound the cost of a one-restore qualification."""
    prior = state["deadline_policy"]
    dose = prior["dose"]
    rows = recent(root, state["cycle"], 2)
    steady = steady_cycles(routine_cycles(rows, state), state, dose)
    if not steady or any(r["net_removed"] <= 0 or r["accepted_at"] <= r["wall_start"] for r in steady):
        return None
    rates = [3600 * r["net_removed"] / (r["accepted_at"] - r["wall_start"]) for r in steady]
    net = min(r["net_removed"] for r in steady)
    needed = state["live_weights"] - settings["prunable_weights"] // 20
    required = pace["required"]
    if needed <= 0 or required <= 0:
        return None
    fastest = max(rates)
    minimum_rate = fastest * LOADED_CALIBRATION_RATE_GAIN
    stage = {}
    if required > min(rates):
        # A standalone calibration uses a lighter optimizer restore than the
        # subsequent trainer. Discount the measured trainer restore in the forecast.
        saved = .75 * min(routine_restore_seconds(row) for row in steady)
        durations = [row["accepted_at"] - row["wall_start"] - saved for row in steady]
        if saved <= 0 or min(durations) <= 0:
            return None
        projected = min(3600 * row["net_removed"] / seconds for row, seconds in zip(steady, durations, strict=True))
        deadline_rate = max(minimum_rate, required)
        if (projected >= deadline_rate
                and 3600 * needed * (1 / required - 1 / projected) >= LOADED_CALIBRATION_CONTROL_SECONDS):
            minimum_rate = deadline_rate
        else:
            intermediate = LOWER_DEFROST[TRIMMED_DEFROST]
            following = LOWER_DEFROST[intermediate]
            target, cadence = dose["target"], prior.get("cut_cadence", CADENCE)
            incumbent_net = cadence * (target - round(TRIMMED_DEFROST * target))
            final_net = cadence * (target - round(following * target))
            minimum_rate = max(minimum_rate, required * incumbent_net / final_net)
            if (not prior.get("activation_residual") or not prior.get("budget_carry")
                    or cadence not in PACE_CADENCES or prior.get("defrost_ratio") != TRIMMED_DEFROST
                    or any(recently_rejected_defrost(state, ratio) for ratio in (intermediate, following))
                    or net < .98 * incumbent_net or projected < minimum_rate
                    or needed * saved / net < LOADED_CALIBRATION_CONTROL_SECONDS):
                return None
            stage["following_defrost_ratio"] = following
    else:
        slack = 3600 * needed * (1 / required - 1 / min(rates))
        savings = 3600 * needed / fastest * (1 - 1 / LOADED_CALIBRATION_RATE_GAIN)
        if slack < PACE_TRIAL_SECONDS or savings < LOADED_CALIBRATION_CONTROL_SECONDS:
            return None
    request = {"minimum_net": net, "minimum_arm_rate": minimum_rate,
               "reference_cycles": [r["cycle"] for r in steady], **stage}
    if "row_cut_fraction" in settings:
        request["row_cut_fraction"] = settings["row_cut_fraction"]
        if "row_cut_fraction_max" in settings:
            request["row_cut_fraction_max"] = settings["row_cut_fraction_max"]
        if "carry_multiplier" in settings:
            request["carry_multiplier"] = settings["carry_multiplier"]
    if "carry_ceiling" in settings:
        request["carry_ceiling"] = settings["carry_ceiling"]
    if settings.get("emphasize_signed_strength"):
        request["emphasize_signed_strength"] = True
    if settings.get("refresh_reconstruction"):
        request["refresh_reconstruction"] = True
    if settings.get("limit_compensation"):
        request["limit_compensation"] = True
    if settings.get("project_compensation"):
        request["project_compensation"] = True
    if settings.get("repair_recent_defrost"):
        request["repair_recent_defrost"] = True
    if settings.get("localize_compensation"):
        request["localize_compensation"] = True
    if settings.get("minimize_signed_spend"):
        request["minimize_signed_spend"] = True
    if settings.get("signed_spend_margin"):
        request["signed_spend_margin"] = settings["signed_spend_margin"]
    if settings.get("prefer_agreeing_panels"):
        request["prefer_agreeing_panels"] = True
    if settings.get("maximize_agreeing_panels"):
        request["maximize_agreeing_panels"] = True
    if settings.get("activation_residual"):
        request["activation_residual"] = True
    if settings.get("live_activation_residual"):
        request["live_activation_residual"] = True
    if settings.get("first_cut_only_spend_margin"):
        request["first_cut_only_spend_margin"] = True
    return request


def loaded_calibration_uses_same_training_inputs(state, settings):
    pruning_config = settings.get("pruning_calibration_config")
    if not pruning_config and "bounded_train_img_size" not in settings:
        return True
    try:
        parent = read(Path(state["checkpoint"]).parents[1] / "config.json")
        if settings.get("bounded_train_img_size") != parent["aug"].get("train_img_size"):
            return False
        if not pruning_config:
            return True
        pruning = read(Path(pruning_config))["prune"]
        return ("noise_floor" in pruning and "exclude_groups" in pruning
                and settings.get("bounded_label_smoothing", parent["aug"]["smoothing"]) == parent["aug"]["smoothing"]
                and settings.get("bounded_drop_rate", parent["model"]["drop_rate"]) == parent["model"]["drop_rate"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def qualified_dose_retry(state, policy, chosen, plan):
    """Keep the former qualified dose eligible on the next parent after a smaller recovery."""
    previous = state.get("deadline_policy", {})
    prior = previous.get("dose", {})
    if (not plan.get("pace_driven") or plan.get("dose_retry") or not previous.get("bounded")
            or not (previous.get("comparison_complete") or previous.get("wins", 0) >= 2)
            or prior.get("target", 0) <= policy["dose"]["target"]
            or prior["budget"] < policy["dose"]["budget"]
            or policy["active"] not in BLOCK_METHODS
            or not 0 < chosen["seconds"] < math.inf):
        return None
    fields = {"active": None, "cut_cadence": CADENCE, "budget_carry": False, "defrost_ratio": DEFROST,
              "recovery_profile": "baseline", "gradient_cap": None, "bounded_drop_rate": None,
              "bounded_label_smoothing": None, "bounded_train_img_size": None,
              "recovery_smoothing_switch": None, "recovery_full_resolution_offset": None, "recovery_weight_average_every": None,
              "match_full_weight_averaging": False, "moving_recovery_average_offset": None,
              "averaged_recovery_lr": None, "averaged_recovery_margin_weight": None,
              "averaged_recovery_rank_temperature": None, "averaged_recovery_rank_from_start": False,
              "averaged_fixed_tail_blocks": None, "row_cut_fraction": None,
              "row_cut_fraction_max": None, "carry_multiplier": None, "carry_ceiling": None, "emphasize_signed_strength": False,
              "refresh_reconstruction": False, "limit_compensation": False, "project_compensation": False,
              "repair_recent_defrost": False, "localize_compensation": False, "minimize_signed_spend": False,
              "signed_spend_margin": 0., "prefer_agreeing_panels": False, "first_cut_only_spend_margin": False,
              "maximize_agreeing_panels": False, "activation_residual": False, "live_activation_residual": False,
              "live_panel_floor": None, "risk_backfill_caps": None}
    if any(previous.get(key, default) != policy.get(key, default) for key, default in fields.items()):
        return None
    retry = {"dose": prior, "method": previous["active"], "fallback_seconds": chosen["seconds"]}
    if previous.get("aggregate_net_floor"):
        retry["aggregate_net_floor"] = previous["aggregate_net_floor"]
    return retry


def cutting_settings_from_fixed_recovery(state, settings):
    policy = state.get("deadline_policy", {})
    split = policy.get("post_stop_split", {})
    tail_from, cut_run = split.get("extension_from"), split.get("cut_run")
    cut_run = cut_run or policy.get("sustained", {}).get("cut_run")
    if tail_from is None and cut_run is None:
        return settings
    checkpoint = Path(state["checkpoint"])
    fixed = read(checkpoint.parents[1] / "config.json")
    if cut_run is not None:
        if (not cut_run.startswith(f"fast_c{state['cycle']:03d}_deadline_") or Path(cut_run).name != cut_run
                or fixed["prune"]["enabled"] or fixed["defrost"]["enabled"]):
            raise ValueError("Fixed-mask acceptance has no verified preceding moving recipe")
        config_path = checkpoint.parents[2] / cut_run / "config.json"
        cutting = read(config_path)
        if (not cutting["prune"]["enabled"] or not cutting["defrost"]["enabled"]
                or cutting["init"]["ckpt"] != state["previous_checkpoint"]
                or cutting["aug"].get("train_img_size") != fixed["aug"].get("train_img_size")):
            raise ValueError("Fixed-mask acceptance has no verified preceding moving recipe")
        return {**settings, "pruning_calibration_config": str(config_path.resolve()),
                "bounded_label_smoothing": cutting["aug"]["smoothing"]}
    cutting_parent = Path(fixed["init"]["ckpt"])
    config_path = cutting_parent.parents[1] / "config.json"
    cutting = read(config_path)
    while cutting_parent.name != f"step_{tail_from:08d}" and not (cutting["prune"]["enabled"] or cutting["defrost"]["enabled"]):
        prior = Path(cutting["init"]["ckpt"])
        if not tail_from <= int(prior.name.removeprefix("step_")) < int(cutting_parent.name.removeprefix("step_")):
            raise ValueError("Fixed-mask recovery checkpoints are out of order")
        cutting_parent = prior
        config_path = prior.parents[1] / "config.json"
        cutting = read(config_path)
    if (fixed["prune"]["enabled"] or fixed["defrost"]["enabled"] or not cutting["prune"]["enabled"]
            or not cutting["defrost"]["enabled"] or cutting_parent.name != f"step_{tail_from:08d}"):
        raise ValueError("Fixed-mask acceptance has no verified preceding moving recipe")
    return {**settings, "pruning_calibration_config": str(config_path.resolve()),
            "bounded_label_smoothing": cutting["aug"]["smoothing"]}


def cycle_plan(root, work, state, settings, compute):
    path = work / "bounded_plan.json"
    if path.exists():
        plan = read(path)
        if plan["source"] != state["checkpoint"] or plan["deadline"] > compute.deadline:
            raise ValueError("Bounded cycle parent or deadline changed")
        return plan
    previous = state.get("deadline_policy", {})
    cadence = previous.get("cut_cadence", CADENCE)
    carry_budget = previous.get("budget_carry", False)
    defrost_ratio = previous.get("defrost_ratio", DEFROST)
    now = time.time()
    pace = hour_at(root, state, settings["prunable_weights"], compute.deadline, now)
    alarm = read(root / "bounded_pace.json").get("last_alarm", 0) if (root / "bounded_pace.json").exists() else 0
    evidence, pace_trial, dose_retry = {}, None, None
    if previous.get("bounded"):
        dose = previous["dose"]
        failures = [dict(r) for r in previous["failures"] if abs(r["live"] - state["live_weights"]) <= .02 * r["live"]]
        measured = measured_history(root, state, failures)
        checked = previous["last_comparison"]
        compare = previous.get("needs_comparison", False) or (pace["stalled"] or alarm > checked) and now - checked >= 3600
        if settings.get("sustained_window"):
            compare, candidates = False, [previous["active"]]
        elif settings.get("pace_driven_pruning"):
            compare, candidates = False, [previous["active"]]
            qualified_method = previous["active"] if previous["active"] in BLOCK_METHODS else "block"
            method = settings.get("pace_challenger_method", qualified_method)
            if method not in BLOCK_METHODS:
                raise ValueError(f"Unknown pace challenger method {method}")
            retry = previous.get("dose_retry")
            if (retry and not pace["on_pace"] and retry["method"] == previous["active"]
                    and retry["dose"]["target"] > dose["target"]
                    and compute.deadline - now >= EARLY_MIN_TRIAL_SECONDS + EARLY_RESERVE_SECONDS + CHECKPOINT_GRACE_SECONDS):
                dose_retry = retry
            proposal = None
            if not dose_retry:
                proposal = integrated_average_recovery_proposal(state, settings)
                if proposal is None and not pace["on_pace"]:
                    proposal = margin_recovery_proposal(root, state, settings, pace["required"])
                if proposal is None:
                    proposal = pace_challenger(root, state, pace, failures, method,
                                               early_profile=bool(settings.get("pace_early_profile_recovery")))
            if proposal:
                challenger, minimum = proposal
                split = "cut_cadence" in minimum
                guarded = (split or "recovery_profile" in minimum or minimum.get("budget_carry") or "defrost_ratio" in minimum
                           or "averaged_recovery_lr" in minimum or "aggregate_opening_floor" in minimum)
                seconds = minimum.get("comparison_seconds", PACE_TRIAL_SECONDS)
                if not guarded or compute.deadline - now >= seconds + EARLY_RESERVE_SECONDS:
                    incumbent = {"dose": dose, "method": previous["active"]}
                    if split or cadence != CADENCE:
                        incumbent["cut_cadence"] = cadence
                    if carry_budget:
                        incumbent["budget_carry"] = True
                    if defrost_ratio != DEFROST or "defrost_ratio" in minimum:
                        incumbent["defrost_ratio"] = defrost_ratio
                    pace_trial = {**minimum, "incumbent": incumbent}
                    cadence = minimum.get("cut_cadence", cadence)
                    carry_budget = minimum.get("budget_carry", carry_budget)
                    defrost_ratio = minimum.get("defrost_ratio", defrost_ratio)
                    trial_method = previous["active"] if "averaged_recovery_lr" in minimum else method
                    dose, compare, candidates = challenger, True, [trial_method]
        elif previous["wins"] >= 2 and not pace["on_pace"]:
            realized = realized_limits({"dose": dose, "measured": measured})
            larger = {"target": min(830640, math.ceil(realized["target"] * 1.25)),
                      "budget": min(.05, realized["budget"] * 1.25),
                      "risk_cap": dose["risk_cap"] * (1.25 if previous.get("risk_limited") else 1.)}
            if larger != dose and eligible_methods(larger, failures):
                dose, compare = larger, True
        if not settings.get("pace_driven_pruning"):
            candidates = eligible_methods(dose, failures) if compare else [previous["active"]]
    else:
        dose, evidence = bootstrap(root, state)
        candidates, compare, failures = list(METHODS), True, []
    plan = {"cycle": state["cycle"] + 1, "source": state["checkpoint"], "deadline": compute.deadline,
            "wall_start": state["accepted_at"], "dose": dose, "methods": candidates, "compare": compare,
            "failures": failures, "bootstrap": evidence, "pace_before": pace}
    if cadence != CADENCE:
        plan["cut_cadence"] = cadence
    if carry_budget:
        plan["budget_carry"] = True
    if defrost_ratio != DEFROST:
        plan["defrost_ratio"] = defrost_ratio
    if settings.get("pace_driven_pruning"):
        plan.update(pace_driven=True, pace_trial=pace_trial)
        if dose_retry:
            plan["dose_retry"] = dose_retry
        if settings.get("pace_early_profile_recovery") or "recovery_profile" in previous:
            plan["recovery_profile"] = previous.get("recovery_profile", settings["recovery_profile"])
            plan["early_profile_recovery"] = bool(settings.get("pace_early_profile_recovery"))
        if settings.get("pace_gradient_outlier_recovery"):
            plan["gradient_outlier_recovery"] = True
        if "gradient_cap" in previous:
            plan["gradient_cap"] = previous["gradient_cap"]
        requested = settings.get("pace_loaded_calibration_trial")
        armed = type(requested) is int and previous.get("loaded_trial_cycle", 0) < requested <= plan["cycle"]
        if (not settings.get("sustained_window") and not compare and not dose_retry
                and loaded_calibration_uses_same_training_inputs(state, settings)
                and candidates[0] in BLOCK_METHODS):
            loaded = loaded_calibration_trial(root, state, settings, pace) if armed else None
            qualified = previous.get("loaded_calibration_qualified")
            if loaded is not None:
                plan["loaded_trial"] = loaded
            elif (qualified and qualified.get("row_cut_fraction") == settings.get("row_cut_fraction")
                  and qualified.get("row_cut_fraction_max") == settings.get("row_cut_fraction_max")
                  and qualified.get("carry_multiplier") == settings.get("carry_multiplier")
                  and qualified.get("carry_ceiling") == settings.get("carry_ceiling")
                  and qualified.get("emphasize_signed_strength", False) == settings.get("emphasize_signed_strength", False)
                  and qualified.get("refresh_reconstruction", False) == settings.get("refresh_reconstruction", False)
                  and qualified.get("limit_compensation", False) == settings.get("limit_compensation", False)
                  and qualified.get("project_compensation", False) == settings.get("project_compensation", False)
                  and qualified.get("repair_recent_defrost", False) == settings.get("repair_recent_defrost", False)
                  and qualified.get("localize_compensation", False) == settings.get("localize_compensation", False)
                  and qualified.get("minimize_signed_spend", False) == settings.get("minimize_signed_spend", False)
                  and qualified.get("signed_spend_margin", 0.) == settings.get("signed_spend_margin", 0.)
                  and qualified.get("prefer_agreeing_panels", False) == settings.get("prefer_agreeing_panels", False)
                  and qualified.get("maximize_agreeing_panels", False) == settings.get("maximize_agreeing_panels", False)
                  and qualified.get("activation_residual", False) == settings.get("activation_residual", False)
                  and qualified.get("live_activation_residual", False) == settings.get("live_activation_residual", False)
                  and qualified.get("first_cut_only_spend_margin", False) == settings.get("first_cut_only_spend_margin", False)
                  and compute.deadline - now >= qualified["seconds"] + EARLY_RESERVE_SECONDS + CHECKPOINT_GRACE_SECONDS):
                plan["loaded_calibration"] = qualified
    record(path, plan)
    return plan


def prepare_pack(root, directory, source, dose, compute, time_left, *, block=False, curvature=False, also=None,
                 model_drop_rate=None, pruning_config=None, label_smoothing=None, row_cut_fraction=None,
                 emphasize_signed_strength=False, baseline_output=None, minimize_signed_spend=False, signed_spend_margin=0.,
                 prefer_agreeing_panels=False, maximize_agreeing_panels=False, filename="calibration.pt",
                 activation_residual=False, first_row_cut_fraction_max=None, train_img_size=None,
                 calibrated_allocation=False, before_launch=None, max_layer_cut_fraction=None, collect_stage2_live=False,
                 calibrate_stage2_costs=False):
    if type(calibrate_stage2_costs) is not bool or calibrate_stage2_costs and not collect_stage2_live:
        raise ValueError("Stage 2 cost calibration requires live Stage 2 collection")
    pruning = None
    if collect_stage2_live:
        from pruning_reconstruction import (
            stage2_live_layout_checksum,
            stage2_live_layout_count,
            validate_stage2_live_calibration,
            validate_stage2_live_joint_dose,
        )

        from sparsify.pruning.stage2_costs import validate_stage2_costs
        from sparsify.train.config import load

        pruning = load(pruning_config).prune if pruning_config is not None else None
        validate_stage2_live_calibration(pruning, block=block, curvature=curvature, activation_residual=activation_residual,
                                         calibrated_allocation=calibrated_allocation, baseline_output=baseline_output)
    path = directory / filename
    receipt = path.with_suffix(".json")

    def matches_stage2(data):
        has_layout = "stage2_live_layout_layers" in data or "stage2_live_layout_sha256" in data
        return (has_layout == collect_stage2_live and ("stage2_layer_costs" in data) == calibrate_stage2_costs
                and ("stage2_cost_probe" in data) == calibrate_stage2_costs)

    other_path = None
    if also:
        other_dir, other_dose = also
        other_path = other_dir / "calibration.pt"
        if collect_stage2_live:
            validate_stage2_live_joint_dose(path, dose["budget"], dose["target"], dose["risk_cap"],
                                            (other_path, other_dose["budget"], other_dose["target"], other_dose["risk_cap"]))
        other_receipt = other_path.with_suffix(".json")
        if other_receipt.exists() and not matches_stage2(read(other_receipt)):
            raise ValueError("Frozen reconstruction inputs do not match this branch")

    def matching_receipt(pack_path, requested_dose):
        data = read(pack_path.with_suffix(".json"))
        if (not pack_path.is_file() or data["source"] != source or data.get("block", False) != block
                or data.get("curvature", False) != curvature
                or data.get("model_drop_rate") != model_drop_rate
                or data.get("label_smoothing") != label_smoothing
                or data.get("train_img_size") != train_img_size
                or data.get("row_cut_fraction") != row_cut_fraction
                or data.get("first_row_cut_fraction_max") != first_row_cut_fraction_max
                or data.get("max_layer_cut_fraction") != max_layer_cut_fraction
                or data.get("emphasize_signed_strength", False) != emphasize_signed_strength
                or data.get("minimize_signed_spend", False) != minimize_signed_spend
                or data.get("signed_spend_margin", 0.) != signed_spend_margin
                or data.get("prefer_agreeing_panels", False) != prefer_agreeing_panels
                or data.get("maximize_agreeing_panels", False) != maximize_agreeing_panels
                or data.get("activation_residual", False) != activation_residual
                or ("layer_costs" in data) != calibrated_allocation
                or not matches_stage2(data)
                or data.get("pruning_config") != (str(pruning_config.resolve()) if pruning_config is not None else None)
                or any(data[k] != v for k, v in requested_dose.items())):
            raise ValueError("Frozen reconstruction inputs do not match this branch")
        if collect_stage2_live and (data.get("layer_prefix") != pruning.layer_prefix
                                   or data.get("exclude_groups") != pruning.exclude_groups):
            raise ValueError("The archived calibration has a different protected pruning scope")
        if calibrate_stage2_costs:
            validate_stage2_costs(data, enabled=True)
            if stage2_live_layout_checksum(data) is None:
                raise ValueError("Stage 2 layer costs require a verified layout")
        return data

    def shared_stage2_identity(data):
        screen = data.get("training_screen")
        digest = stage2_live_layout_checksum(data)
        if digest is None or data.get("training_images") != 8000 or not isinstance(screen, dict) or screen.get("images") != 1024:
            raise ValueError("The shared Stage 2 calibration lacks a verified layout or its training panels")
        panels = screen.get("calibration_indices_sha256"), screen.get("indices_sha256")
        if not all(isinstance(panel, str) and len(panel) == 64 and all(c in "0123456789abcdef" for c in panel) for panel in panels):
            raise ValueError("The shared Stage 2 calibration has invalid training panel checksums")
        return stage2_live_layout_count(data), digest, panels, data.get("training_crop_scale"), screen.get("baseline_ce")

    def shared_reserve_receipt():
        reserve = matching_receipt(other_path, other_dose)
        if reserve.get("shared_calibration_origin") != str(path.resolve()):
            raise ValueError("The reserve did not use this shared Stage 2 calibration")
        return reserve

    if not receipt.exists():
        if collect_stage2_live and other_path is not None and other_receipt.exists():
            shared_stage2_identity(shared_reserve_receipt())
            raise QualityStop(f"The shared Stage 2 calibration saved the reserve before the primary at {receipt}")
        if before_launch is None:
            check_launch(root, compute, 0)
        else:
            before_launch()
        path.parent.mkdir(parents=True, exist_ok=True)
        options = ("--block",) if block else ()
        if curvature:
            options += ("--curvature",)
        if model_drop_rate is not None:
            options += ("--model-drop-rate", model_drop_rate)
        if pruning_config is not None:
            options += ("--pruning-config", pruning_config.resolve())
        if label_smoothing is not None:
            options += ("--label-smoothing", label_smoothing)
        if train_img_size is not None:
            options += ("--train-img-size", train_img_size)
        if row_cut_fraction is not None:
            options += ("--row-cut-fraction", row_cut_fraction)
        if first_row_cut_fraction_max is not None:
            options += ("--first-row-cut-fraction-max", first_row_cut_fraction_max)
        if max_layer_cut_fraction is not None:
            options += ("--max-layer-cut-fraction", max_layer_cut_fraction)
        if emphasize_signed_strength:
            options += ("--emphasize-signed-strength",)
        if minimize_signed_spend:
            options += ("--minimize-signed-spend",)
        if signed_spend_margin:
            options += ("--signed-spend-margin", signed_spend_margin)
        if prefer_agreeing_panels:
            options += ("--prefer-agreeing-panels",)
        if maximize_agreeing_panels:
            options += ("--maximize-agreeing-panels",)
        if activation_residual:
            options += ("--activation-residual",)
        if calibrated_allocation:
            options += ("--calibrated-allocation",)
        if collect_stage2_live:
            options += ("--collect-stage2-live",)
        if calibrate_stage2_costs:
            options += ("--calibrate-stage2-costs",)
        if baseline_output is not None:
            options += ("--baseline-output", baseline_output)
        if other_path is not None and not other_receipt.exists():
            other_dir.mkdir(parents=True, exist_ok=True)
            options += ("--also", other_path, other_dose["budget"], other_dose["target"], other_dose["risk_cap"])
        run_script("scripts/pruning_reconstruction.py", "--checkpoint", source, "--output", path, "--budget",
                   dose["budget"], "--target", dose["target"], "--risk-cap", dose["risk_cap"], *options, timeout=time_left())
    data = matching_receipt(path, dose)
    if collect_stage2_live and other_path is not None:
        if not other_receipt.is_file():
            raise ValueError("The shared Stage 2 calibration lacks its reserve receipt")
        if shared_stage2_identity(data) != shared_stage2_identity(shared_reserve_receipt()):
            raise ValueError("The shared Stage 2 calibration has different layouts or training panels")
    if data["initial_cut"]["pos_n"] <= 0 or data["initial_cut"]["pos_sum"] <= 0:
        raise QualityStop(f"No eligible signed victim in the frozen first cut at {receipt}")
    cut = {"pack": str(path), "sha256": data["sha256"], "risk_cap": dose["risk_cap"]}
    if "exclude_groups" in data:
        if pruning is None and pruning_config is not None:
            from sparsify.train.config import load

            pruning = load(pruning_config).prune
        if pruning is None or data["exclude_groups"] != pruning.exclude_groups:
            raise ValueError("The archived calibration has different excluded pruning groups")
        cut["exclude_groups"] = data["exclude_groups"]
        prefix = getattr(pruning, "layer_prefix", None)
        if data.get("layer_prefix") != prefix:
            raise ValueError("The archived calibration has a different pruning layer scope")
        if prefix is not None:
            cut["layer_prefix"] = prefix
    if row_cut_fraction is not None:
        cut["row_cut_fraction"] = row_cut_fraction
    if first_row_cut_fraction_max is not None:
        cut["first_row_cut_fraction_max"] = first_row_cut_fraction_max
    if max_layer_cut_fraction is not None:
        cut["max_layer_cut_fraction"] = max_layer_cut_fraction
    if emphasize_signed_strength:
        cut["emphasize_signed_strength"] = True
    if minimize_signed_spend:
        cut["minimize_signed_spend"] = True
    if signed_spend_margin:
        cut["signed_spend_margin"] = signed_spend_margin
    if prefer_agreeing_panels:
        cut["prefer_agreeing_panels"] = True
    if maximize_agreeing_panels:
        cut["maximize_agreeing_panels"] = True
    if activation_residual:
        cut["activation_residual"] = True
    if calibrated_allocation:
        cut["calibrated_allocation"] = True
    if collect_stage2_live:
        cut["stage2_live_layout_layers"] = stage2_live_layout_count(data)
        if (layout_digest := stage2_live_layout_checksum(data)) is not None:
            cut["stage2_live_layout_sha256"] = layout_digest
    if calibrate_stage2_costs:
        cut["calibrate_stage2_costs"] = True
    return cut


def reused_registered_calibration_seconds(work, origin, label, method):
    """Use the measured setup for each arm's rate when it consumed the same pass."""
    pack = work / f"bounded_{origin}/{method}/calibration.pt"
    other = work / f"bounded_{label}/{method}/calibration.json"
    if not other.is_file() or read(other).get("shared_calibration_origin") != str(pack.resolve()):
        return 0.
    arm_start = work / f"bounded_{origin}_{method}/clock.json"
    if arm_start.is_file():
        seconds = read(arm_start)["occupied_seconds"] - read(work / f"{origin}_clock.json")["occupied_seconds"]
    else:
        seconds = read(work / f"{origin}_cost.json")["occupied_seconds"]
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid shared reconstruction calibration charge")
    return seconds


def control_reference(segments):
    reference = {}
    for segment in segments:
        for step, row in holdout(Path(segment["checkpoint"]).parents[1]).items():
            # An extension re-evaluates its starting checkpoint. Every arm must see the first measurement.
            if step <= segment["end"]:
                reference.setdefault(step, row)
    return reference


def saved_mask_removals_match(parent, candidate, total, before_live, after_live, expected, *, candidate_masks=None,
                              protected_slots=()):
    """Verify the complete saved mask dose independently of trainable zeros."""
    import torch

    if not all((path / "halt.pt").is_file() for path in (parent, candidate)):
        return False
    before = checkpoint_masks(parent)
    after = checkpoint_masks(candidate) if candidate_masks is None else candidate_masks
    if (not before or len(before) != len(after) or sum(a.numel() for a in before) != total
            or any(a.dtype != torch.bool or b.dtype != torch.bool or a.shape != b.shape
                   for a, b in zip(before, after, strict=True))):
        return False
    if any(not 0 <= slot < len(before) or not torch.equal(before[slot], after[slot]) for slot in protected_slots):
        return False
    halted_before, halted_after = (sum(int(torch.count_nonzero(mask)) for mask in masks) for masks in (before, after))
    return (halted_after - halted_before == expected
            and before_live <= total - halted_before and after_live <= total - halted_after)


def control_schedule(settings, start):
    profile = settings.get("recovery_profile", "baseline")
    cap = settings.get("bounded_grad_clip")
    drop_rate = settings.get("bounded_drop_rate")
    smoothing = settings.get("bounded_label_smoothing")
    train_img_size = settings.get("bounded_train_img_size")
    switch_smoothing = recovery_smoothing_switch(settings, start)
    switch_resolution = recovery_resolution_switch(settings, start)
    deterministic_holdout = settings.get("deterministic_recovery_holdout", False)
    schedule, suffix = {}, ""
    if (profile != "baseline" or cap is not None or drop_rate is not None or smoothing is not None
            or train_img_size is not None or switch_smoothing or switch_resolution or deterministic_holdout):
        lr, switch = profile_lr(settings, start)
        schedule = {"control_schedule": {"profile": profile, "initial_lr": lr,
                                         "switch": list(switch) if switch else None}}
        if cap is not None:
            schedule["control_schedule"]["gradient_cap"] = cap
        if drop_rate is not None:
            schedule["control_schedule"]["model_drop_rate"] = drop_rate
        if smoothing is not None:
            schedule["control_schedule"]["label_smoothing"] = smoothing
        if train_img_size is not None:
            schedule["control_schedule"]["train_img_size"] = train_img_size
        schedule["control_schedule"].update(switch_smoothing)
        schedule["control_schedule"].update(switch_resolution)
        if deterministic_holdout:
            schedule["control_schedule"]["deterministic_recovery_holdout"] = True
        digest = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()[:12]
        suffix = f"_{profile}_{digest}"
    return schedule, suffix


def qualify(root, work, state, settings, compute, arm, time_left, *, existing_only=False):
    if "averaged_fixed_tail_blocks" in settings:
        return qualify_integrated_features(root, work, state, settings, compute, arm, time_left, existing_only=existing_only)
    if settings.get("match_full_weight_averaging") and arm.get("recovery_weight_average_every") is not None:
        return qualify_full_weight_averaging(root, work, state, settings, compute, arm, time_left, existing_only=existing_only)
    path = work / f"{arm['run']}_pair.json"
    schedule, _ = control_schedule(settings, state["step"])
    cached = read(path) if path.is_file() else {}
    if cached:
        if (cached["source"], cached["checkpoint"]) != (state["checkpoint"], arm["checkpoint"]):
            raise ValueError("Saved comparison belongs to a different candidate")
        if cached.get("control_schedule") != schedule.get("control_schedule"):
            raise ValueError("Saved comparison has a different learning-rate schedule")
        if cached.get("first_control_per_step") or len(cached.get("controls", [])) <= 1:
            return cached["passed"]
    end = arm["step"]
    try:
        segments = ensure_shared_control(root, work, state, settings, compute, end, time_left,
                                         existing_only=existing_only, segments=cached.get("controls"))
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        record(path, {"source": state["checkpoint"], "checkpoint": arm["checkpoint"],
                      "passed": False, "reason": "control_safety_stop", **schedule})
        return False
    if segments is None:
        return False
    passed, window = matched_window(holdout(Path(arm["checkpoint"]).parents[1]), control_reference(segments), end)
    result = {"source": state["checkpoint"], "checkpoint": arm["checkpoint"], "controls": segments,
              "first_control_per_step": True, "window": window, "passed": passed, **schedule}
    if cached and (passed != cached["passed"] or window != cached["window"]):
        result["previous_comparison"] = {"window": cached["window"], "passed": cached["passed"]}
    record(path, result)
    return passed


def ensure_shared_control(root, work, state, settings, compute, end, time_left, *, existing_only=False, segments=None):
    schedule, suffix = control_schedule(settings, state["step"])
    controls = work / f"bounded_controls{suffix}.json"
    if segments is None:
        segments = read(controls) if controls.is_file() else []
    source, start = Path(state["checkpoint"]), state["step"]
    for segment in segments:
        if segment["source"] != str(source):
            raise ValueError("Broken shared-control checkpoint chain")
        if segment.get("control_schedule") != schedule.get("control_schedule"):
            raise ValueError("Shared control has a different learning-rate schedule")
        if existing_only and segment.get("mask_positions_verified") is not True:
            return None
        source, start = Path(segment["checkpoint"]), segment["end"]
    if existing_only and end > start:
        return None
    if end > start:
        lr, switch = profile_lr(settings, state["step"])
        name = f"fast_c{state['cycle']+1:03d}_bounded_control{suffix}_{start}_{end}"
        config = root / name / "config.json"
        skip_collection = not config.is_file() or read(config).get("collector", {}).get("enabled") is False
        options = {"step_lr": switch, "timeout": time_left, "eval_relative": True,
                   "skip_fixed_mask_collection": skip_collection,
                   **recovery_smoothing_switch(settings, state["step"]),
                   **recovery_resolution_switch(settings, state["step"])}
        for key, option in (("bounded_grad_clip", "grad_clip"), ("bounded_drop_rate", "model_drop_rate"),
                            ("bounded_label_smoothing", "label_smoothing"), ("bounded_train_img_size", "train_img_size")):
            if key in settings and settings[key] is not None:
                options[option] = settings[key]
        checkpoint = train(name, root, source, None, start, end - start, lr=lr,
                           before_launch=lambda: check_launch(root, compute, 0), training_options=options)
        if not same_checkpoint_masks(Path(state["checkpoint"]), checkpoint):
            raise ValueError("Shared control changed pruning-mask positions")
        segments.append({"source": str(source), "checkpoint": str(checkpoint), "end": end,
                         "mask_positions_verified": True, "compression": compression(checkpoint.parents[1], end), **schedule})
        record(controls, segments)
    return segments


def observed_feature_recovery(run, stage, blocks, steps, *, backbone_blocks=None, backbone_only=False):
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    transitions = [row for row in rows if row["kind"] == "fixed_feature_recovery"]
    averaged = {row["step"] for row in rows if row["kind"] == "recovery_weight_average"}
    scope_key, scope = ("last_blocks", blocks) if backbone_blocks is None else ("backbone_blocks", backbone_blocks)
    return (bool(transitions) and transitions[0]["step"] == stage
            and all(row["configured_step"] == stage and row.get(scope_key) == scope
                    and row.get("backbone_only", False) is backbone_only for row in transitions)
            and set(steps) <= averaged)


def observed_full_recovery(run, stage, steps, *, moving=False, deterministic_holdout=False, sam_radius=None,
                           deterministic_start=None):
    training = read(run / "config.json")["train"]
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    averaged = {row["step"] for row in rows if row["kind"] == "recovery_weight_average"}
    anchor = training.get("fixed_recovery_average_start")
    evaluators = {row["step"]: row.get("evaluator") for row in rows if row["kind"] == "holdout"}
    return ((anchor is None if moving else anchor == stage)
            and training.get("fixed_recovery_sam_radius") == sam_radius
            and (sam_radius is None or any(row["kind"] == "fixed_recovery_sam" and row.get("radius") == sam_radius
                                           for row in rows))
            and training.get("deterministic_recovery_holdout", False) is deterministic_holdout
            and (not deterministic_holdout or all(
                step in evaluators and evaluators[step] == (
                    DETERMINISTIC_HOLDOUT if deterministic_start is None or step >= deterministic_start else None
                ) for step in steps))
            and all(training.get(key) is None for key in ("head_only_after", "fixed_tail_blocks", "averaged_fixed_tail_blocks",
                                                          "averaged_fixed_backbone_blocks"))
            and not training.get("head_only", False)
            and not any(row["kind"] in ("fixed_feature_recovery", "classifier_recovery")
                        or row["kind"] in ("prune", "defrost") and (not moving or row["step"] >= stage) for row in rows)
            and set(steps) <= averaged)


def qualify_full_weight_averaging(root, work, state, settings, compute, arm, time_left, *, existing_only):
    start, end, every = state["step"], arm["step"], settings["recovery_weight_average_every"]
    run = root / arm["run"]
    config = read(run / "config.json")
    training = config["train"]
    if every != RECOVERY_INTERVAL or training.get("recovery_weight_average_every") != every:
        raise QualityStop("The moving candidate did not use the requested averaging cadence")
    earliest = training["collect_until_step"] + every - config["defrost"]["until_offset"] % every
    boundary = training.get("moving_recovery_average_start", earliest)
    steps = list(range(end - 2 * every, end + 1, every))
    if (not start < earliest <= boundary < steps[0] or (boundary - start) % every
            or any(settings.get(key) is not None for key in ("averaged_recovery_lr", "averaged_recovery_margin_weight",
                                                             "averaged_fixed_backbone_blocks"))):
        raise QualityStop("A matched full-model comparison requires three checks after the averaging boundary")
    deterministic_holdout = settings.get("deterministic_recovery_holdout", False)
    if not observed_full_recovery(run, boundary, steps, moving=True, deterministic_holdout=deterministic_holdout):
        raise QualityStop("The moving candidate did not record its three averaged holdouts")
    schedule, suffix = control_schedule(settings, start)
    receipt = work / f"{arm['run']}_pair.json"
    reference = {"source": state["checkpoint"], "averaging_start": boundary, **schedule}
    identity = {**reference, "checkpoint": arm["checkpoint"]}
    parent = Path(state["checkpoint"])
    minimum_coverage = start + settings["recovery_ceiling_updates"] if arm.get("full_reference_at_launch") else end

    def control_holdouts(endpoint):
        run = Path(endpoint["control"]).parents[1]
        if "registered_recovery_stage" in settings:
            return holdout(run, through_step=endpoint["control_coverage_end"])
        return holdout(run)

    def verified(endpoint):
        control = Path(endpoint["control"])
        coverage = endpoint.get("control_coverage_end", end)
        control_run = control.parents[1]
        return (coverage >= minimum_coverage and complete_checkpoint(control_run, coverage).resolve() == control.resolve()
                and same_checkpoint_masks(parent, control)
                and observed_full_recovery(control_run, boundary, steps, deterministic_holdout=deterministic_holdout)
                and set(steps) <= control_holdouts(endpoint).keys())

    def compare(endpoint):
        return matched_window(holdout(run), control_holdouts(endpoint), end)

    if receipt.is_file():
        pair = read(receipt)
        if any(pair.get(key) != value for key, value in identity.items()):
            raise ValueError("Saved averaged comparison belongs to a different candidate or schedule")
        if not pair.get("control"):
            return False
        if not verified(pair) or compare(pair) != (pair["passed"], pair["window"]):
            raise ValueError("Saved averaged control no longer matches its recorded holdouts")
        return pair["passed"]
    shared = work / f"bounded_averaged_controls{suffix}_{boundary}.json"
    controls = read(shared) if shared.is_file() else {**reference, "endpoints": []}
    if any(controls.get(key) != value for key, value in reference.items()):
        raise ValueError("Shared averaged control belongs to a different parent or schedule")
    ordered = sorted(controls["endpoints"], key=lambda endpoint: endpoint["control_coverage_end"])
    endpoint = next((candidate for candidate in ordered if verified(candidate)), None)
    if endpoint is None:
        if "registered_recovery_stage" in settings:
            raise ValueError("The staged moving candidate lacks its registered reference endpoint")
        if existing_only:
            return False
        try:
            control, prefix = train_full_weight_control(root, work, state, settings, compute, boundary, end, time_left)
        except RuntimeError as exc:
            if "safety stop recorded" not in str(exc):
                raise
            record(receipt, {**identity, "passed": False, "reason": "control_safety_stop"})
            return False
        endpoint = {"control": str(control), "control_prefix": str(prefix), "control_coverage_end": end}
        if not verified(endpoint):
            raise QualityStop("The averaged control changed its parent mask or missed its three averaged holdouts")
        controls["endpoints"].append(endpoint)
        record(shared, controls)
    passed, window = compare(endpoint)
    record(receipt, {**identity, **endpoint, "passed": passed, "window": window})
    return passed


def train_full_weight_control(root, work, state, settings, compute, boundary, end, time_left, *, stop_at_stage=False):
    parent, start = Path(state["checkpoint"]), state["step"]
    prefix, prefix_step = parent, start
    schedule, suffix = control_schedule(settings, start)
    prefix_file = work / f"bounded_controls{suffix}.json"
    lr, switch = profile_lr(settings, start)
    smoothing = recovery_smoothing_switch(settings, start)
    resolution = recovery_resolution_switch(settings, start)
    # Keep configured transitions in the new worker so its resumed schedule stays identical.
    first_transition = min(boundary, switch[0] if switch else boundary,
                           smoothing.get("label_smoothing_switch", {}).get("step", boundary),
                           resolution.get("full_resolution_after", boundary))
    segments = [segment for segment in read(prefix_file) if segment["end"] < first_transition] if prefix_file.is_file() else []
    if segments:
        prefix_step = verified_control_end(segments, state, schedule)
        prefix = Path(segments[-1]["checkpoint"])
        if prefix_step is None or not same_checkpoint_masks(parent, prefix):
            raise ValueError("The averaged control prefix changed its checkpoint chain or parent mask")
    name = f"fast_c{state['cycle']+1:03d}_bounded_control{suffix}_{prefix_step}_average_{boundary}_{end}"
    options = {"fixed_recovery_average_start": boundary, "recovery_weight_average_every": settings["recovery_weight_average_every"],
               "skip_fixed_mask_collection": True, "eval_relative": True, "timeout": time_left,
               "step_lr": switch, **smoothing, **resolution}
    if "deterministic_recovery_holdout" in settings:
        options["deterministic_recovery_holdout"] = settings["deterministic_recovery_holdout"]
    if (stage := settings.get("registered_recovery_stage")) is not None:
        if prefix_step != start:
            raise ValueError("A staged reference must train directly from the registered parent")
        options.update(staged_endpoint=stage, stop_at_stage=stop_at_stage)
    for key, field in (("bounded_grad_clip", "grad_clip"), ("bounded_drop_rate", "model_drop_rate"),
                       ("bounded_label_smoothing", "label_smoothing"), ("bounded_train_img_size", "train_img_size")):
        if key in settings:
            options[field] = settings[key]
    control = train(name, root, prefix, None, prefix_step, end - prefix_step, lr=lr,
                    before_launch=lambda: check_launch(root, compute, 0), training_options=options)
    return control, prefix


def averaged_reference_bounds(state, cadence, timing):
    interval, return_offset, _ = BOUNDED_SCHEDULE[cadence]
    every = RECOVERY_INTERVAL
    start = state["step"]
    offset = ((cadence - 1) * interval + return_offset) // every * every + every
    if timing == "late":
        offset = max(offset, 2250)
    boundary = start + offset
    first = start + max(bounded_recovery_minimum(cadence), offset + 3 * every)
    # A marginal first three-point window can age out in the same trained mask.
    end = (min(first + 4 * every, start + 2000 + RECOVERY_GRACE_LIMIT + every)
           if timing == "late" else first + 2 * every)
    return boundary, first, end


def registered_average_control(root, work, state, settings, compute, cadence, *, timing=None, parent_verification=None,
                               stage_reference=False):
    start, every = state["step"], RECOVERY_INTERVAL
    boundary, first, end = averaged_reference_bounds(state, cadence, timing)
    receipt = work / "sustained_average_precontrol_result.json"
    clock = work / "sustained_average_precontrol_clock.json"
    saved_inputs = receipt if receipt.is_file() else clock
    stage = None
    if saved_inputs.is_file():
        saved = read(saved_inputs)
        covered, stage = saved["end"], saved.get("staged_endpoint")
        if not first + 2 * every <= covered <= end:
            raise ValueError("The saved averaged reference has a different recovery ceiling")
        end = covered
    elif stage_reference and timing == "late" and end == first + 4 * every:
        stage = end - 2 * every
        if "deadline_policy" in state:
            from pruning_sustained import WINDOW, routine_reference_coverage_updates

            try:
                history = recent(root, state["cycle"], WINDOW + 1)
                preferred = routine_reference_coverage_updates(history, state, average_from=boundary - start,
                                                               first=first - start, end=end - start)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                preferred = None  # Keep the default stage if the history cannot be checked.
            if preferred is not None:
                stage = None if start + preferred == end else start + preferred
    offset = boundary - start
    recipe = {**settings, "recovery_weight_average_every": every, "match_full_weight_averaging": True,
              "moving_recovery_average_offset": offset, "recovery_ceiling_updates": end - start,
              "stop_infeasible_recovery": True}
    if timing == "late" and end > first + 2 * every:
        recipe["registered_recovery_checkpoint"] = first - start - every
    schedule, suffix = control_schedule(recipe, start)
    identity = {"source": state["checkpoint"], "start": start, "average_from": boundary, "end": end,
                "deadline": compute.deadline, "interval": every}
    deterministic_holdout = recipe.get("deterministic_recovery_holdout", False)
    if deterministic_holdout:
        identity["deterministic_recovery_holdout"] = True
    if stage is not None:
        if timing != "late" or not valid_reference_stage(stage, end) or stage < first:
            raise ValueError("The saved averaged reference has a different staged endpoint")
        identity["staged_endpoint"] = stage
        recipe["registered_recovery_stage"] = stage
    coverage = end if stage is None else stage
    if not receipt.is_file():
        if not clock.is_file():
            record(clock, {**identity, "clock": meter_stamp(compute, compute.checkpoint())})
        measured = read(clock)
        if any(measured[key] != value for key, value in identity.items()):
            raise ValueError("The averaged reference has a different registered schedule")

        def time_left():
            remaining = compute.checkpoint()
            if remaining <= CHECKPOINT_GRACE_SECONDS + 25:
                raise DeadlineReached("The final checkpoint window has arrived")
            allowance = max(1620, 420 + .60 * (end - start))
            room = min(allowance - charged_since(compute, measured["clock"], remaining),
                       remaining - CHECKPOINT_GRACE_SECONDS)
            if room <= 20:
                raise QualityStop("The registered early-averaging reference reached its time allowance")
            return room

        on_metric = None
        if parent_verification is not None:
            on_metric = partial(parent_verification.observe, minimum_step=coverage - 4 * every)
        activity = ACTIVE_ARM.set(ActiveArm(work / "sustained_activity.json", state["checkpoint"],
                                            "sustained_average_control", on_metric))
        try:
            options = {"stop_at_stage": True} if stage is not None else {}
            control, prefix = train_full_weight_control(root, work, state, recipe, compute, boundary, end, time_left, **options)
        finally:
            ACTIVE_ARM.reset(activity)
        if str(prefix) != state["checkpoint"] or not same_checkpoint_masks(prefix, control):
            raise ValueError("The registered averaged reference changed its parent mask")
        segment = {"source": str(prefix), "checkpoint": str(control), "end": coverage,
                   "mask_positions_verified": True, "compression": compression(control.parents[1], coverage), **schedule}
        record(receipt, {**identity, "controls": [segment], "seconds": charged_since(compute, measured["clock"],
                                                                                    compute.checkpoint())})
    saved = read(receipt)
    controls, seconds = saved["controls"], saved["seconds"]
    if (any(saved[key] != value for key, value in identity.items()) or not math.isfinite(seconds) or seconds <= 0
            or len(controls) != 1 or verified_control_end(controls, state, schedule) != coverage):
        raise ValueError("The saved averaged reference differs from its registered parent or schedule")
    control = Path(controls[0]["checkpoint"])
    if not observed_full_recovery(control.parents[1], boundary, range(first - 2 * every, coverage + 1, every),
                                  deterministic_holdout=deterministic_holdout):
        raise ValueError("The saved reference lacks its scheduled averaged holdouts")
    shared = work / f"bounded_averaged_controls{suffix}_{boundary}.json"
    endpoint = {"control": str(control), "control_prefix": state["checkpoint"], "control_coverage_end": coverage}
    expected = {"source": state["checkpoint"], "averaging_start": boundary, **schedule}
    if shared.is_file():
        current = read(shared)
        if any(current[key] != value for key, value in expected.items()) or endpoint not in current["endpoints"]:
            raise ValueError("The registered averaged control disagrees with the shared reference")
    else:
        record(shared, {**expected, "endpoints": [endpoint]})
    recipe["paired_holdout"] = reference_holdouts(control.parents[1], range(first - 2 * every, coverage + 1, every))
    average = {"start": boundary, "end": end, "interval": every}
    if deterministic_holdout:
        average["deterministic_recovery_holdout"] = True
    if stage is not None:
        average["staged_endpoint"] = stage
    if timing is not None:
        average["timing"] = timing
    return recipe, average, seconds


def reference_holdouts(run, steps):
    reference = holdout(run, through_step=steps[-1])
    if not set(steps) <= reference.keys():
        raise ValueError("The saved reference lacks its scheduled holdout coverage")
    return [{"step": step, "loss": reference[step]["loss"], "top1": reference[step]["top1"]} for step in steps]


def extend_registered_reference(root, work, state, settings, compute, owner, *, existing_only=False):
    """Append the fixed-mask tail once, or reuse a distinct arm's committed tail."""
    start, every = state["step"], RECOVERY_INTERVAL
    stage = settings["registered_recovery_stage"]
    boundary = start + settings["moving_recovery_average_offset"]
    end = start + settings["recovery_ceiling_updates"]
    schedule, suffix = control_schedule(settings, start)
    shared = work / f"bounded_averaged_controls{suffix}_{boundary}.json"
    result = work / "sustained_average_control_tail_result.json"
    clock = work / "sustained_average_control_tail_clock.json"
    if existing_only and not result.is_file():
        return None
    prefix_receipt = read(work / "sustained_average_precontrol_result.json")
    identity = {"source": state["checkpoint"], "start": start, "average_from": boundary, "end": end,
                "deadline": compute.deadline, "interval": every, "staged_endpoint": stage}
    deterministic_holdout = settings.get("deterministic_recovery_holdout", False)
    if deterministic_holdout:
        identity["deterministic_recovery_holdout"] = True
    if (not valid_reference_stage(stage, end) or any(prefix_receipt.get(key) != value for key, value in identity.items())
            or verified_control_end(prefix_receipt["controls"], state, schedule) != stage):
        raise ValueError("The reference tail differs from the original staged control")
    prefix = Path(prefix_receipt["controls"][0]["checkpoint"])
    if not clock.is_file():
        if existing_only:
            raise ValueError("The completed reference tail lacks its registered clock")
        record(clock, {**identity, "owner": owner, "clock": meter_stamp(compute, compute.checkpoint())})
    measured = read(clock)
    if any(measured.get(key) != value for key, value in identity.items()):
        raise ValueError("The reference tail was registered against a different staged control")
    if not result.is_file():
        if existing_only:
            return None
        if measured["owner"] != owner:
            raise ValueError("The interrupted reference tail must be resumed by its original arm")

        def time_left():
            room = compute.checkpoint() - CHECKPOINT_GRACE_SECONDS
            if room <= 25:
                raise DeadlineReached("The final checkpoint window has arrived")
            return room

        activity = ACTIVE_ARM.set(ActiveArm(work / "sustained_activity.json", state["checkpoint"], "sustained_average_control_tail"))
        try:
            control, source = train_full_weight_control(root, work, state, settings, compute, boundary, end, time_left)
        except RuntimeError as exc:
            if "safety stop recorded" not in str(exc):
                raise
            endpoint = {"rejected": "The registered averaged reference tail crossed its safety limits"}
        else:
            if str(source) != state["checkpoint"] or control.parents[1] != prefix.parents[1]:
                raise ValueError("The reference tail was not resumed in the original control run")
            endpoint = {"control": str(control)}
        finally:
            ACTIVE_ARM.reset(activity)
        record(result, {**identity, "owner": owner, **endpoint,
                        "seconds": charged_since(compute, measured["clock"], compute.checkpoint())})
    saved = read(result)
    seconds = saved["seconds"]
    if (any(saved.get(key) != value for key, value in identity.items()) or saved["owner"] != measured["owner"]
            or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("The completed reference tail differs from its original registration")
    if existing_only and (saved["owner"] == owner or "rejected" in saved):
        return None
    if "rejected" in saved:
        raise QualityStop(saved["rejected"])
    control = Path(saved["control"])
    if (control.parents[1] != prefix.parents[1]
            or complete_checkpoint(control.parents[1], end).resolve() != control
            or not same_checkpoint_masks(Path(state["checkpoint"]), control)):
        raise ValueError("The completed reference tail differs from its original registration")
    original_rows = settings["paired_holdout"]
    steps = range(original_rows[0]["step"], end + 1, every)
    rows = reference_holdouts(control.parents[1], steps)
    if ([row for row in rows if row["step"] <= stage] != original_rows
            or not observed_full_recovery(control.parents[1], boundary, steps, deterministic_holdout=deterministic_holdout)):
        raise ValueError("The reference tail changed the original paired holdouts")
    endpoints = read(shared)
    expected = {"source": state["checkpoint"], "averaging_start": boundary, **schedule}
    base = {"control": str(prefix), "control_prefix": state["checkpoint"], "control_coverage_end": stage}
    endpoint = {"control": str(control), "control_prefix": state["checkpoint"], "control_coverage_end": end}
    if (any(endpoints.get(key) != value for key, value in expected.items())
            or endpoints["endpoints"] not in ([base], [base, endpoint])):
        raise ValueError("The shared control disagrees with the completed reference tail")
    if endpoint not in endpoints["endpoints"]:
        record(shared, {**endpoints, "endpoints": [base, endpoint]})
    return rows, seconds if owner == measured["owner"] else 0.


def integrated_feature_schedule(config, start, end, expected_blocks):
    training, optim = config["train"], config["optim"]
    blocks, every = training.get("averaged_fixed_tail_blocks"), training["recovery_weight_average_every"]
    stage = training.get("moving_recovery_average_start", start + ((training["collect_until_step"] - start) // every + 1) * every)
    if (blocks != expected_blocks or every != RECOVERY_INTERVAL
            or not start < stage < end or optim.get("averaged_recovery_switch_step", stage) != stage
            or any(training.get(key) is not None for key in ("full_resolution_after", "label_smoothing_switch"))):
        raise ValueError("The late-feature control differs from the original training phase")
    return {"average_start": stage, "every": every, "last_blocks": blocks, "initial_lr": optim["lr"],
            "switch": [optim["recovery_switch_step"], optim["recovery_lr"]], "late_lr": optim.get("averaged_recovery_lr"),
            "train_img_size": config["aug"]["train_img_size"], "label_smoothing": config["aug"]["smoothing"],
            "drop_rate": config["model"]["drop_rate"], "grad_clip": optim.get("clip_grad"),
            "margin_weight": training.get("averaged_recovery_margin_weight"),
            "rank_temperature": training.get("averaged_recovery_rank_temperature"),
            "rank_from_start": training.get("averaged_recovery_rank_from_start", False)}


def integrated_feature_control_name(state, schedule, end):
    digest = hashlib.sha256(json.dumps(schedule, sort_keys=True).encode()).hexdigest()[:12]
    return f"fast_c{state['cycle'] + 1:03d}_control_integrated_features_{digest}_{end}"


def train_integrated_feature_control(root, state, schedule, compute, end, time_left):
    parent, start = Path(state["checkpoint"]), state["step"]
    stage, blocks, every = schedule["average_start"], schedule["last_blocks"], schedule["every"]
    options = {"eval_relative": True, "timeout": time_left, "skip_fixed_mask_collection": True,
               "train_img_size": schedule["train_img_size"], "label_smoothing": schedule["label_smoothing"],
               "step_lr": tuple(schedule["switch"]), "fixed_recovery_average_start": stage,
               "recovery_weight_average_every": every, "averaged_recovery_lr": schedule["late_lr"],
               "averaged_recovery_margin_weight": schedule["margin_weight"],
               "averaged_recovery_rank_temperature": schedule["rank_temperature"],
               "averaged_recovery_rank_from_start": schedule["rank_from_start"],
               "averaged_fixed_tail_blocks": blocks, "model_drop_rate": schedule["drop_rate"]}
    if schedule["grad_clip"] is not None:
        options["grad_clip"] = schedule["grad_clip"]
    control = train(integrated_feature_control_name(state, schedule, end), root, parent, None, start, end - start, lr=schedule["initial_lr"],
                    before_launch=lambda: check_launch(root, compute, 0), training_options=options)
    steps = list(range(end - 2 * every, end + 1, every))
    observed = (observed_full_recovery(control.parents[1], stage, steps) if blocks is None
                else observed_feature_recovery(control.parents[1], stage, blocks, steps))
    if not same_checkpoint_masks(parent, control) or not observed:
        raise QualityStop("The integrated-feature control changed its mask or recovery phase")
    return control


def verified_integrated_feature_prefix(root, state, schedule, config, end, coverage):
    every = schedule["every"]
    if type(coverage) is not int or coverage <= end or (coverage - end) % every:
        return None
    run = root / integrated_feature_control_name(state, schedule, coverage)
    parent = Path(state["checkpoint"])
    stage, blocks = schedule["average_start"], schedule["last_blocks"]
    try:
        reference = read(run / "config.json")
        # A longer fixed-mask run can differ in checkpointing and evaluation bookkeeping.
        ignored = {"max_steps", "ckpt_every", "keep_last", "recovery", "eval_relative", "bounded_minimum_net",
                   "fixed_recovery_average_start", "collect_until_step"}
        train_inputs = lambda cfg: {key: value for key, value in cfg["train"].items() if key not in ignored}
        if (reference["init"]["ckpt"] != str(parent)
                or any(reference[key] != config[key] for key in ("device", "seed", "data", "model", "aug", "optim", "init"))
                or train_inputs(reference) != train_inputs(config)
                or reference["train"].get("fixed_recovery_average_start") != stage
                or reference["train"].get("eval_relative") is not True
                or any(reference[key].get("enabled") is not False for key in ("collector", "prune", "defrost"))):
            return None
        checkpoint = complete_checkpoint(run, coverage).resolve()
        steps = list(range(end - 2 * every, end + 1, every))
        observed = (observed_full_recovery(run, stage, steps) if blocks is None
                    else observed_feature_recovery(run, stage, blocks, steps))
        if observed and set(steps) <= holdout(run).keys() and same_checkpoint_masks(parent, checkpoint):
            return checkpoint
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None
    return None


def reuse_integrated_feature_prefix(root, state, schedule, config, end):
    prefix = integrated_feature_control_name(state, schedule, 0).removesuffix("0")
    suffixes = (run.name.removeprefix(prefix) for run in root.glob(f"{prefix}*"))
    for coverage in sorted(int(suffix) for suffix in suffixes if suffix.isdecimal() and int(suffix) > end):
        checkpoint = verified_integrated_feature_prefix(root, state, schedule, config, end, coverage)
        if checkpoint is not None:
            return checkpoint, coverage
    return None


def qualify_integrated_features(root, work, state, settings, compute, arm, time_left, *, existing_only=False):
    parent, start, end = Path(state["checkpoint"]), state["step"], arm["step"]
    config = read(root / arm["run"] / "config.json")
    schedule = integrated_feature_schedule(config, start, end, settings["averaged_fixed_tail_blocks"])
    stage, blocks, every = schedule["average_start"], schedule["last_blocks"], schedule["every"]
    receipt = work / f"{arm['run']}_pair.json"
    identity = {"source": str(parent), "checkpoint": arm["checkpoint"], "feature_schedule": schedule}
    steps = list(range(end - 2 * every, end + 1, every))
    if receipt.is_file():
        pair = read(receipt)
        if any(pair.get(key) != value for key, value in identity.items()):
            raise ValueError("Saved feature control belongs to another checkpoint or schedule")
        if "control_coverage_end" in pair:
            control = verified_integrated_feature_prefix(root, state, schedule, config, end, pair["control_coverage_end"])
            if control is None or pair["control"] != str(control):
                raise ValueError("Saved feature control no longer matches its passing holdouts")
            observed = matched_window(holdout(root / arm["run"]), holdout(control.parents[1]), end)
            if observed != (pair["passed"], pair["window"]):
                raise ValueError("Saved feature control no longer matches its recorded holdouts")
        elif pair["passed"]:
            name = integrated_feature_control_name(state, schedule, end)
            control = complete_checkpoint(root / name, end).resolve()
        if pair["passed"] and (pair["control"] != str(control)
                               or [row["step"] for row in pair["window"]] != steps
                               or not all(row["passed"] is True for row in pair["window"])):
            raise ValueError("Saved feature control no longer matches its passing holdouts")
        return pair["passed"]
    if existing_only:
        return False
    observed = (observed_full_recovery(root / arm["run"], stage, steps, moving=True) if blocks is None
                else observed_feature_recovery(root / arm["run"], stage, blocks, steps))
    if not observed:
        raise QualityStop("The candidate did not switch to its verified recovery phase")
    reused = reuse_integrated_feature_prefix(root, state, schedule, config, end)
    if reused is None:
        control = train_integrated_feature_control(root, state, schedule, compute, end, time_left)
    else:
        control, coverage = reused
        identity["control_coverage_end"] = coverage
    passed, window = matched_window(holdout(root / arm["run"]), holdout(control.parents[1]), end)
    record(receipt, {**identity, "control": str(control), "passed": passed, "window": window})
    return passed


def saved_early_endpoint(root, work, state, settings, method, dose, cadence):
    """Use a complete same-dose endpoint after the incumbent misses its quality gate."""
    prior = work / f"bounded_pace_early_{method}/arm.json"
    current = work / f"bounded_incumbent_{method}/arm.json"
    if not prior.is_file() or not current.is_file():
        return None
    arm, failure = read(prior), read(current)
    identity = {"source": state["checkpoint"], "mode": method, "budget_per_cut": dose["budget"], "target": dose["target"]}
    cut = arm.get("bounded_cut") or {}
    interval = BOUNDED_SCHEDULE[cadence][0]
    expected_steps = [state["step"] + i * interval for i in range(cadence)]
    if (failure.get("checkpoint") or not arm.get("checkpoint") or arm.get("recovery_profile") != "early"
            or any(row.get(k) != v for row in (arm, failure) for k, v in identity.items())
            or [c.get("step") for c in arm.get("cuts", [])] != expected_steps
            or not all(c["pos_n"] > 0 for c in arm["cuts"])
            or not cut.get("sha256") or cut != failure.get("bounded_cut")
            or arm.get("net", 0) <= 0 or arm.get("seconds", 0) <= 0):
        return None
    run = root / arm["run"]
    try:
        endpoint = complete_checkpoint(run, arm["step"]).resolve()
        if (endpoint != Path(arm["checkpoint"]).resolve()
                or not all((endpoint / f"{name}.pt").stat().st_size
                           for name in ("model", "optimizer", "scheduler", "collector", "halt", "pruner", "defroster"))
                or not acceptable(run, arm["step"], settings["max_loss"], settings["min_top1"])):
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    return arm


def completed_block_comparison(root, work, state):
    receipt = work / "bounded_rescue_block/arm.json"
    if not receipt.is_file():
        return None
    arm = read(receipt)
    dose = state["deadline_policy"]["dose"]
    expected_run = f"fast_c{state['cycle']+1:03d}_deadline_bounded_rescue_block"
    if arm.get("run") != expected_run or (arm.get("source"), arm.get("mode"), arm.get("target"), arm.get("budget_per_cut"),
                                           arm.get("bounded_cut", {}).get("risk_cap")) != (
            state["checkpoint"], "block", dose["target"], dose["budget"], dose["risk_cap"],
    ):
        return None
    run, step = root / expected_run, arm["step"]
    endpoint = complete_checkpoint(run, step)
    if arm.get("checkpoint"):
        intervals, remainder = divmod(step - state["step"], RECOVERY_INTERVAL)
        settings = read(work / "bounded_settings.json")
        if (endpoint.resolve() != Path(arm["checkpoint"]).resolve() or remainder or intervals < 7
                or not acceptable(run, step, settings["max_loss"], settings["min_top1"])):
            return None
        return f"Completed {expected_run} needs a matched control through step {step}", intervals
    if arm.get("reason") in {"integrated_safety_stop", "integrated_plateau", "integrated_trend_stop", "integrated_ceiling"}:
        return f"Completed {expected_run} failed at step {step}: {arm['reason']}", 14
    return None


def verified_control_end(segments, state, schedule):
    source, end = state["checkpoint"], state["step"]
    for segment in segments:
        cp = Path(segment["checkpoint"])
        if (segment["source"] != source or segment.get("control_schedule") != schedule.get("control_schedule")
                or segment.get("mask_positions_verified") is not True or segment["end"] <= end
                or complete_checkpoint(cp.parent.parent, segment["end"]).resolve() != cp.resolve()):
            return None
        source, end = str(cp), segment["end"]
    return end


def post_stop_split_plan(root, work, state, settings, deadline, reason, *, now=None, before_reduction=False):
    """Admit one new comparison with a reusable early-LR control after same-dose recovery fails."""
    now = time.time() if now is None else now
    blocker = work / "bounded_blocker.json"
    if (deadline is None or deadline - now < POST_STOP_SPLIT_SECONDS + EARLY_RESERVE_SECONDS
            or not settings.get("pace_driven_pruning") or (not before_reduction and not blocker.is_file())
            or (work / POST_STOP_SPLIT_RESULT).exists() or (work / "accepted.json").exists()):
        return None
    if before_reduction:
        block = completed_block_comparison(root, work, state)
        if block is None or (work / "bounded_controls.json").is_file():
            return None
        reason, required_intervals = block
    else:
        stopped = read(blocker)
        if (stopped.get("source") != state["checkpoint"]
                or reason != f"Bounded pruning has no qualified branch: {stopped['reason']}. See {blocker}"):
            return None
    original = read(work / "bounded_plan.json")
    previous = state.get("deadline_policy", {})
    if (original.get("source") != state["checkpoint"] or original.get("cycle") != state["cycle"] + 1
            or (original.get("pace_trial") or {}).get("recovery_profile") != "early"
            or previous.get("active") != "curvature" or previous.get("cut_cadence", CADENCE) != CADENCE
            or previous.get("budget_carry")):
        return None
    recipe = {**read(work / "bounded_settings.json"), "recovery_profile": "early"}
    dose = previous["dose"]
    early = saved_early_endpoint(root, work, state, recipe, "curvature", dose, CADENCE)
    if early is None:
        return None
    pair = work / f"{early['run']}_pair.json"
    if not pair.is_file():
        return None
    result = read(pair)
    schedule, suffix = control_schedule(recipe, state["step"])
    controls = work / f"bounded_controls{suffix}.json"
    steps = list(range(early["step"] - 2 * RECOVERY_INTERVAL, early["step"] + 1, RECOVERY_INTERVAL))
    window = result.get("window", [])
    if ((result.get("source"), result.get("checkpoint"), result.get("passed")) != (state["checkpoint"], early["checkpoint"], False)
            or result.get("control_schedule") != schedule.get("control_schedule")
            or [row.get("step") for row in window] != steps
            or not all(-.005 <= row["top1_gap"] < math.inf and -math.inf < row["ce_gap"] <= .0075 for row in window)
            or not controls.is_file()):
        return None
    segments = read(controls)
    if not segments or segments != result.get("controls"):
        return None
    end = verified_control_end(segments, state, schedule)
    if end is None:
        return None
    coverage = min(early["step"], end)
    reference = control_reference(segments)
    if coverage - state["step"] < 2000 or not all(step in reference for step in steps):
        return None
    evidence = {}
    if before_reduction:
        intervals = [reference[step]["t"] - reference[step - RECOVERY_INTERVAL]["t"] for step in sorted(reference)
                     if step - RECOVERY_INTERVAL in reference]
        if not intervals or not all(0 < interval < math.inf for interval in intervals):
            return None
        minimum_seconds = required_intervals * min(intervals)
        occupied = read(root / "compute.json")["occupied_seconds"]
        initial = read(work / "bounded_clock.json")["occupied_seconds"]
        left = COMPARE_SECONDS - (occupied - initial)
        if not 0 <= left < minimum_seconds:
            return None
        evidence = {"before_reduction": True, "original_allowance_left": left, "minimum_fallback_seconds": minimum_seconds}
    required = (state["live_weights"] - settings["prunable_weights"] // 20) * 3600 / (deadline - now)
    candidates = routine_cycles(recent(root, state["cycle"], 6), state)
    proposal = expanded_split_proposal(root, candidates, state, required,
                                       rejected_arm=work / "bounded_incumbent_curvature/arm.json")
    if proposal is None:
        return None
    challenger, screen = proposal
    return {"source": state["checkpoint"], "cycle": state["cycle"] + 1, "deadline": deadline, "original_stop": reason,
            "dose": challenger, "control_end": coverage, "control_schedule": schedule["control_schedule"], **screen, **evidence}


def saved_split_count_miss(root, work, state, deadline, reason, *, now=None):
    """Verify whether an endpoint that fell short on count is already on pace and paired-quality safe."""
    now = time.time() if now is None else now
    outcome = work / POST_STOP_SPLIT_RESULT
    if (reason != "Bounded terminal split failed: throughput" or deadline is None or now >= deadline
            or not outcome.is_file() or (work / "accepted.json").exists()):
        return None
    result, request = read(outcome), read(work / POST_STOP_SPLIT_PLAN)
    cycle = state["cycle"] + 1
    expected_run = f"fast_c{cycle:03d}_deadline_bounded_post_stop_split_curvature"
    if ((result.get("source"), result.get("run"), result.get("reason"), result.get("passed")) != (
            state["checkpoint"], expected_run, reason, False)
            or (request.get("source"), request.get("cycle"), request.get("deadline"), request.get("cut_cadence")) != (
                state["checkpoint"], cycle, deadline, SPLIT_CADENCE)):
        return None
    directory = work / "bounded_post_stop_split_curvature"
    arm, phase = read(directory / "arm.json"), read(directory / "phase_clock.json")
    dose, cadence = request["dose"], request["cut_cadence"]
    if ((arm["source"], arm["run"], arm["mode"], arm["target"], arm["budget_per_cut"], arm["cut_cadence"], arm["recovery_profile"]) != (
            state["checkpoint"], expected_run, "curvature", dose["target"], dose["budget"], cadence, "early")
            or not arm["checkpoint"] or not 0 < arm["net"] < request["minimum_net"]
            or not state["step"] + 1750 <= arm["step"] <= request["control_end"]
            or arm["bounded_cut"].get("risk_cap") != dose["risk_cap"]
            or arm["bounded_cut"].get("sha256") != read(directory / "calibration.json")["sha256"]):
        return None
    anchor, interval = state["step"], BOUNDED_SCHEDULE[cadence][0]
    if ([cut["step"] for cut in arm["cuts"]] != [anchor + i * interval for i in range(cadence)]
            or any(not 0 < cut["pos_n"] <= dose["target"] or not 0 < cut["pos_sum"] <= dose["budget"] for cut in arm["cuts"])):
        return None
    settings = read(work / "bounded_settings.json")
    run, end = root / expected_run, arm["step"]
    endpoint = complete_checkpoint(run, end)
    if endpoint.resolve() != Path(arm["checkpoint"]).resolve():
        return None
    total = settings["prunable_weights"]
    actual_net = state["live_weights"] - round(total / compression(run, end))
    if actual_net != arm["net"] or actual_net <= state.get("net_removed", 0):
        return None
    duration = arm["finished_at"] - phase["wall_start"]
    required = (state["live_weights"] - total // 20) * 3600 / (deadline - now)
    if not 0 < duration <= POST_STOP_SPLIT_SECONDS or actual_net * 3600 < max(required, request["minimum_arm_rate"]) * duration:
        return None
    candidate = holdout(run)
    if not recovery_window_passes(candidate, end, settings["max_loss"], settings["min_top1"]):
        return None
    recipe = {**settings, "recovery_profile": "early"}
    schedule, suffix = control_schedule(recipe, anchor)
    controls = work / f"bounded_controls{suffix}.json"
    if schedule.get("control_schedule") != request["control_schedule"] or not controls.is_file():
        return None
    segments = read(controls)
    covered = verified_control_end(segments, state, schedule)
    if covered is None or covered < end:
        return None
    passed, window = matched_window(candidate, control_reference(segments), end)
    return (arm, actual_net * 3600 / duration, window) if passed else None


def split_extension_plan(root, work, state, deadline, reason, *, now=None):
    """Keep the saved cut when its newest holdout alone meets both gates."""
    now = time.time() if now is None else now
    result_path = work / POST_STOP_SPLIT_RESULT
    if (reason != "Bounded terminal split failed: quality" or deadline is None
            or deadline - now < SPLIT_EXTENSION_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not result_path.is_file() or (work / "accepted.json").exists()):
        return None
    result, request = read(result_path), read(work / POST_STOP_SPLIT_PLAN)
    cycle, anchor, source = state["cycle"] + 1, state["step"], state["checkpoint"]
    directory = work / "bounded_post_stop_split_curvature"
    expected_run = f"fast_c{cycle:03d}_deadline_{directory.name}"
    if ((result.get("source"), result.get("reason"), result.get("run"), result.get("passed")) != (source, reason, expected_run, False)
            or (request["source"], request["cycle"], request["deadline"], request["cut_cadence"], request["control_end"])
            != (source, cycle, deadline, SPLIT_CADENCE, anchor + 2500)):
        return None
    arm, dose = read(directory / "arm.json"), request["dose"]
    start = request["control_end"]
    if ((arm["source"], arm["run"], arm["mode"], arm["cut_cadence"], arm["recovery_profile"]) !=
            (source, expected_run, "curvature", SPLIT_CADENCE, "early")
            or arm["step"] != start or arm["checkpoint"] is not None
            or arm["reason"] not in {"integrated_trend_stop", "integrated_ceiling"}
            or (arm["target"], arm["budget_per_cut"], arm["bounded_cut"]["risk_cap"], arm["bounded_cut"]["sha256"]) !=
            (dose["target"], dose["budget"], dose["risk_cap"], read(directory / "calibration.json")["sha256"])):
        return None
    interval = BOUNDED_SCHEDULE[SPLIT_CADENCE][0]
    if ([cut["step"] for cut in arm["cuts"]] != list(range(anchor, anchor + SPLIT_CADENCE * interval, interval))
            or not all(0 < cut["pos_n"] <= dose["target"] and 0 < cut["pos_sum"] <= dose["budget"] for cut in arm["cuts"])):
        return None
    run = root / expected_run
    checkpoint = complete_checkpoint(run, start)
    settings = read(work / "bounded_settings.json")
    total = settings["prunable_weights"]
    net = state["live_weights"] - round(total / compression(run, start))
    duration = arm["finished_at"] - read(directory / "phase_clock.json")["wall_start"]
    required = (state["live_weights"] - total // 20) * 3600 / (deadline - now)
    if (net <= state.get("net_removed", 0) or 100 * net < 99 * request["minimum_net"]
            or not 0 < duration <= POST_STOP_SPLIT_SECONDS
            or net * 3600 < max(required, request["minimum_arm_rate"]) * duration):
        return None
    schedule, suffix = control_schedule({**settings, "recovery_profile": "early"}, anchor)
    if schedule.get("control_schedule") != request["control_schedule"]:
        return None
    segments = read(work / f"bounded_controls{suffix}.json")
    original = [row for row in segments if row["end"] <= start]
    if verified_control_end(original, state, schedule) != start:
        return None
    candidate, reference = holdout(run), control_reference(original)
    _, window = matched_window(candidate, reference, start)
    if (not window or not window[-1]["passed"] or candidate[start]["loss"] > settings["max_loss"]
            or candidate[start]["top1"] < settings["min_top1"]
            or sorted(candidate) != list(range(anchor, start + 1, RECOVERY_INTERVAL))):
        return None
    return {"source": source, "checkpoint": str(checkpoint), "start": start, "end": start + 2 * RECOVERY_INTERVAL,
            "net": net, "initial_seconds": duration, "deadline": deadline, **schedule}


def continue_saved_split(root, state, recipe, compute, trial, end, minimum_net, time_left, *, paired_holdout=None):
    source, start = Path(trial["checkpoint"]), trial["step"]
    lr, step_lr = profile_lr(recipe, state["step"])
    if "fixed_tail_lr" in recipe:
        lr, step_lr = recipe["fixed_tail_lr"], None
    history = holdout(source.parents[1])
    prefix = {"start": state["step"], "holdout": [history[step] for step in sorted(history)]}
    updates = end - state["step"]
    minimum_end = trial.get("minimum_end", end)
    gate = RecoveryGate(minimum_end - state["step"], recipe["max_loss"], recipe["min_top1"], 1000,
                        trend_offset=updates - 1000, stop_infeasible=minimum_end < end, paired_holdout=paired_holdout)
    options = {"gate": gate, "step_lr": step_lr, "recovery_prefix": prefix, "timeout": time_left,
               **recovery_smoothing_switch(recipe, state["step"]), **recovery_resolution_switch(recipe, state["step"])}
    for key, option in (("bounded_grad_clip", "grad_clip"), ("bounded_drop_rate", "model_drop_rate"),
                        ("bounded_label_smoothing", "label_smoothing"), ("bounded_train_img_size", "train_img_size"),
                        ("recovery_weight_average_every", "recovery_weight_average_every"),
                        ("fixed_tail_blocks", "fixed_tail_blocks"),
                        ("skip_fixed_mask_collection", "skip_fixed_mask_collection")):
        if key in recipe:
            options[option] = recipe[key]
    if "fixed_recovery_average_start" in recipe:
        for key in ("fixed_recovery_average_start", "averaged_recovery_margin_weight", "averaged_recovery_rank_temperature",
                    "averaged_recovery_rank_from_start", "averaged_fixed_tail_blocks", "averaged_fixed_backbone_blocks"):
            if key in recipe:
                options[key] = recipe[key]
    cp = train(f"{trial['run']}_tail_{end}", root, source, None, start, end - start, lr=lr,
               before_launch=lambda: check_launch(root, compute, 0), training_options=options)
    run = cp.parents[1]
    step = int(cp.name.removeprefix("step_")) if minimum_end < end else end
    if not start < step <= end or cp != complete_checkpoint(run, step).resolve() or not same_checkpoint_masks(source, cp):
        raise ValueError("Saved split continuation changed the checkpoint step or mask")
    net = state["live_weights"] - round(recipe["prunable_weights"] / compression(run, step))
    if net < minimum_net:
        raise QualityStop("Saved split continuation lost its removal advantage")
    outcome = terminal_recovery(run, step)
    if step < minimum_end or outcome["status"] != "passed" or not acceptable(run, step, recipe["max_loss"], recipe["min_top1"]):
        raise QualityStop("Saved split continuation failed the absolute holdout gate")
    recovery = {**trial["recovery"], "step": step, "steps": outcome["offset"], "status": outcome["status"],
                "run": run.name, "checkpoint": str(cp), "outcome": outcome}
    return {**trial, "checkpoint": str(cp), "step": step, "run": run.name, "net": net,
            "reason": "extension_accepted", "recovery": recovery}


def recover_registered_tail(root, work, state, settings, compute, method, request, *, previous=None):
    """Spend one bounded fixed-mask continuation on an observed near match."""
    from pruning_sustained import recipe_digest

    label = request["label"]
    trial = read(work / f"bounded_{label}_{method}" / "arm.json")
    pair = read(work / f"{trial['run']}_pair.json")
    original = Path(trial["checkpoint"])
    source, start, end = Path(request["checkpoint"]), request["step"], request["end"]
    schedule, _ = control_schedule(settings, state["step"])
    net = request["minimum_net"]
    if (complete_checkpoint(source.parents[1], start).resolve() != source
            or not acceptable(original.parents[1], trial["step"], settings["max_loss"], settings["min_top1"])
            or verified_control_end(pair["controls"], state, schedule) is None
            or matched_window(holdout(original.parents[1]), control_reference(pair["controls"]), trial["step"])
                != (False, pair["window"])):
        raise ValueError("The registered pruning tail lacks a verified saved endpoint and control")
    rolling = previous is not None
    if rolling and (not same_checkpoint_masks(original, source)
                    or state["live_weights"] - round(settings["prunable_weights"] / compression(source.parents[1], start)) < net):
        raise ValueError("The registered rolling tail lost its original cut mask or minimum dose")
    calibration = read(work / f"{label}_cost.json")["calibration_seconds"]
    clock = work / ("sustained_rolling_clock.json" if rolling else "sustained_tail_clock.json")
    precontrol = work / "sustained_rolling_precontrol_result.json"
    ready = read(precontrol) if rolling and precontrol.is_file() else None
    if ready and (ready["source"], ready["start"], ready["end"], ready["deadline"]) != (
            state["checkpoint"], start, end, compute.deadline):
        raise ValueError("The precomputed control belongs to a different rolling recovery")
    precontrol_seconds = ready["seconds"] if ready else 0.
    limit = 1800 if rolling else SPLIT_EXTENSION_SECONDS
    if not clock.is_file():
        record(clock, {"request": recipe_digest(request), "start": meter_stamp(compute, compute.checkpoint())})
    timing = read(clock)
    if timing["request"] != recipe_digest(request):
        raise ValueError("The registered pruning tail has a different occupied-time ledger")

    def time_left():
        remaining = compute.checkpoint()
        if remaining <= CHECKPOINT_GRACE_SECONDS + 25:
            raise DeadlineReached("The final checkpoint window has arrived")
        room = min(limit - precontrol_seconds - charged_since(compute, timing["start"], remaining),
                   remaining - CHECKPOINT_GRACE_SECONDS)
        if room <= 20:
            raise TrialTimeLimit("The registered pruning tail used its time allowance")
        return room

    def failed(error):
        return None, str(error), precontrol_seconds + charged_since(compute, timing["start"], compute.checkpoint())

    phase = "rolling" if rolling else "tail"
    activity = ACTIVE_ARM.set(ActiveArm(work / "sustained_activity.json", state["checkpoint"], f"{label}_{phase}"))
    try:
        extra = {}
        if rolling:
            controls = ensure_shared_control(root, work, state, settings, compute, end, time_left)
            covered = verified_control_end(controls, state, schedule)
            if (covered is None or covered < end or controls[:len(pair["controls"])] != pair["controls"]
                    or ready and controls[:len(ready["controls"])] != ready["controls"]):
                raise ValueError("The registered rolling recovery lost its matched reference")
            reference = control_reference(controls)
            first = request["minimum_end"] - 2 * RECOVERY_INTERVAL
            extra["paired_holdout"] = [{"step": step, "loss": reference[step]["loss"], "top1": reference[step]["top1"]}
                                       for step in range(first, end + 1, RECOVERY_INTERVAL)]
            trial = {**trial, "checkpoint": str(source), "run": source.parents[1].name, "step": start,
                     "minimum_end": request["minimum_end"]}
        if "candidate_start" not in timing:
            timing["candidate_start"] = meter_stamp(compute, compute.checkpoint()) if rolling else timing["start"]
            record(clock, timing)
        # A resumed, already committed candidate is returned without running updates again.
        arm = continue_saved_split(root, state, {**settings, "skip_fixed_mask_collection": True},
                                   compute, trial, end, net, time_left, **extra)
        if "candidate" not in timing:
            timing["candidate"] = meter_stamp(compute, compute.checkpoint())
            record(clock, timing)
        if not qualify(root, work, state, settings, compute, arm, time_left, existing_only=rolling):
            raise QualityStop("The registered pruning tail missed its matched holdout")
        remaining = compute.checkpoint()
        total = precontrol_seconds + charged_since(compute, timing["start"], remaining)
        if total > limit:
            raise TrialTimeLimit("The registered pruning tail exceeded its time allowance")
    except (TrialTimeLimit, QualityStop) as error:
        return failed(error)
    except (subprocess.CalledProcessError, WorkerStalled) as error:
        code = "stalled" if isinstance(error, WorkerStalled) else error.returncode
        if code not in (-15, 143):
            timing["worker_failures"] = [*timing.get("worker_failures", []), code]
            record(clock, timing)
            if len(timing["worker_failures"]) >= 3:
                return failed(f"The registered pruning tail had repeated worker failures: {code}")
        raise
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        return failed(error)
    finally:
        ACTIVE_ARM.reset(activity)

    training = timing["candidate"]["occupied_seconds"] - timing["candidate_start"]["occupied_seconds"]
    seconds = trial["seconds"] + training
    candidate = {**arm, "seconds": seconds, "calibration_seconds": calibration, "rate": arm["net"] * 3600 / seconds,
                 "gradient_cap": settings.get("bounded_grad_clip"), "loaded_calibration": False,
                 "budget_carry": trial["bounded_cut"].get("budget_carry", False)}
    return candidate, "matched holdout", max(0., total - training)


def extend_post_stop_split(root, work, state, settings, compute, cycle_clock, request, plan):
    path = work / SPLIT_EXTENSION_PLAN
    if not path.is_file():
        record(path, {**plan, "clock": meter_stamp(compute, compute.checkpoint())})
    frozen = read(path)
    if any(frozen[key] != value for key, value in plan.items()):
        raise ValueError("Saved split continuation differs from its verified plan")

    def time_left():
        remaining = compute.checkpoint()
        available = min(SPLIT_EXTENSION_SECONDS - charged_since(compute, frozen["clock"], remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Saved split continuation reached its time allowance")
        return available

    trial = read(work / "bounded_post_stop_split_curvature" / "arm.json")
    trial = {**trial, "checkpoint": plan["checkpoint"], "step": plan["start"]}
    recipe = {**settings, "recovery_profile": "early"}
    minimum_net = max(state.get("net_removed", 0) + 1, (99 * request["minimum_net"] + 99) // 100)
    try:
        arm = continue_saved_split(root, state, recipe, compute, trial, plan["end"], minimum_net, time_left)
        if not qualify(root, work, state, recipe, compute, arm, time_left):
            raise QualityStop("Saved split continuation failed the matched holdout gate")
    except (TrialTimeLimit, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        raise QualityStop(f"Saved split continuation stopped: {exc}") from exc
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        raise QualityStop("Saved split continuation hit the hard holdout limit") from exc
    elapsed = charged_since(compute, frozen["clock"], compute.checkpoint())
    rate = arm["net"] * 3600 / (plan["initial_seconds"] + elapsed)
    return publish_post_stop_split(root, work, state, settings, compute, cycle_clock, request, arm, rate,
                                   extension_from=plan["start"])


def split_dropout_plan(root, work, state, deadline, reason, *, now=None):
    """Admit one same-dose retuning trial after the original continuation fails quality."""
    now = time.time() if now is None else now
    old_plan = work / SPLIT_EXTENSION_PLAN
    if (reason not in {"Saved split continuation failed the absolute holdout gate",
                       "Saved split continuation failed the matched holdout gate"}
            or deadline is None or deadline - now < DROPOUT_TRIAL_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not old_plan.is_file() or (work / DROPOUT_TRIAL_RESULT).is_file()
            or "bounded_drop_rate" in state.get("deadline_policy", {})):
        return None
    source = split_extension_plan(root, work, state, deadline, "Bounded terminal split failed: quality", now=now)
    saved = read(old_plan)
    if source is None or any(saved.get(key) != value for key, value in source.items()):
        return None
    tail_name = f"{Path(source['checkpoint']).parents[1].name}_tail_{source['end']}"
    tail = root / tail_name
    endpoint = complete_checkpoint(tail, source["end"])
    settings = read(work / "bounded_settings.json")
    passed = acceptable(tail, source["end"], settings["max_loss"], settings["min_top1"])
    if passed != (reason == "Saved split continuation failed the matched holdout gate"):
        return None
    if passed:
        pair = read(work / f"{tail_name}_pair.json")
        if (pair.get("source") != state["checkpoint"] or pair.get("passed") is not False
                or pair.get("checkpoint") != str(endpoint.resolve())):
            return None
    request = read(work / POST_STOP_SPLIT_PLAN)
    recipe = {**settings, "recovery_profile": "early", "bounded_drop_rate": .1}
    schedule, _ = control_schedule(recipe, state["step"])
    return {**request, **schedule, "failed_continuation": reason, "failed_run": tail_name, "bounded_drop_rate": .1,
            "control_end": source["end"], "budget_carry": True}


def saved_reference_allowance(*, net, required, reference_seconds, occupied_left, remaining):
    """Bound a saved candidate's remaining cost by both the trial and deadline pace."""
    limit = min(net * 3600 / required, occupied_left, remaining - CHECKPOINT_GRACE_SECONDS) if required > 0 else 0
    return limit if 0 < reference_seconds <= limit else None


def first_interval_spike(history, start, end):
    times = [history[step]["t"] for step in range(start, end + 1, RECOVERY_INTERVAL)]
    intervals = [right - left for left, right in pairwise(times)]
    return max(0., intervals[0] - max(intervals[1:]))


def verified_full_split_endpoint(root, state, trial, request, recipe, *, pruning_config=None, frozen_calibration=None):
    """Verify the saved model, cut budget and absolute holdout at a carried split endpoint."""
    arm = read(trial / "arm.json")
    dose, cadence = request["dose"], request["cut_cadence"]
    anchor, end, cp = state["step"], arm["step"], arm["checkpoint"]
    expected_run = f"fast_c{request['cycle']:03d}_deadline_{trial.name}"
    dropout = recipe.get("bounded_drop_rate")
    smoothing = recipe.get("bounded_label_smoothing")
    if (not cp or not anchor + 1750 <= end <= request["control_end"]
            or (arm["source"], arm["run"], arm["mode"], arm["cut_cadence"], arm.get("model_drop_rate"), arm["recovery_profile"])
            != (state["checkpoint"], expected_run, "curvature", cadence, dropout, "early")
            or arm.get("label_smoothing") != smoothing
            or arm.get("recovery_smoothing_switch") != recipe.get("recovery_smoothing_switch")):
        return None
    run = root / expected_run
    if complete_checkpoint(run, end).resolve() != Path(cp).resolve():
        return None
    current = holdout(run)
    if not recovery_window_passes(current, end, recipe["max_loss"], recipe["min_top1"]):
        return None
    calibration, cut = read((frozen_calibration or trial) / "calibration.json"), arm["bounded_cut"]
    if ((calibration["source"], calibration.get("model_drop_rate"), calibration["sha256"], cut["risk_cap"], cut.get("budget_carry"))
            != (state["checkpoint"], dropout, cut["sha256"], dose["risk_cap"], True)
            or calibration.get("label_smoothing") != (None if frozen_calibration else smoothing)
            or frozen_calibration is not None and Path(cut["pack"]) != frozen_calibration / "calibration.pt"
            or pruning_config is not None and calibration.get("pruning_config") != pruning_config
            or (arm["budget_per_cut"], arm["target"]) != (dose["budget"], dose["target"])):
        return None
    every = BOUNDED_SCHEDULE[cadence][0]
    if ([cut["step"] for cut in arm["cuts"]] != list(range(anchor, anchor + cadence * every, every))
            or not all(cut["pos_n"] > 0 for cut in arm["cuts"])
            or not carried_cuts_fit_budget(arm["cuts"], dose["budget"], dose["target"], dose["risk_cap"])):
        return None
    total = recipe["prunable_weights"]
    net = state["live_weights"] - round(total / compression(run, end))
    if net != arm["net"] or net < request["minimum_net"]:
        return None
    return arm, current


def full_reference_duration(work, state, recipe, updates, *, segments=None):
    """Estimate a full reference using an already timed control with the same training recipe."""
    anchor = state["step"]
    end = anchor + updates
    schedule, suffix = control_schedule(recipe, anchor)
    if segments is None:
        segments = read(work / f"bounded_controls{suffix}.json")
    covered = verified_control_end(segments, state, schedule)
    if covered is None or len(segments) != 1 or covered - anchor < 3 * RECOVERY_INTERVAL:
        return None
    reference = control_reference(segments)
    control_cp = Path(segments[0]["checkpoint"])
    control_metrics = (control_cp.parents[1] / "metrics.jsonl").read_bytes()
    initial = next((row for _, row in complete_metric_lines(control_metrics) if row["kind"] == "init" and row["step"] == anchor), None)
    if initial is None:
        return None
    warm_steps = range(anchor + 2 * RECOVERY_INTERVAL, covered + 1, RECOVERY_INTERVAL)
    warm_interval = max(reference[s]["t"] - reference[s - RECOVERY_INTERVAL]["t"] for s in warm_steps)
    trained_through = reference[min(end, covered)]["t"] - initial["t"] + initial["load_seconds"]
    write_seconds = (control_cp / "meta.json").stat().st_mtime - reference[covered]["t"]
    if min(trained_through, warm_interval, write_seconds) <= 0:
        return None
    return trained_through + max(0, end - covered) // RECOVERY_INTERVAL * warm_interval + write_seconds + 60


def dropout_reference_evidence(root, work, state, deadline, reason, *, now=None):
    if reason != "Bounded dropout comparison failed: throughput" or deadline is None:
        return None
    now = time.time() if now is None else now
    if now >= deadline:
        return None
    stopped = work / DROPOUT_TRIAL_RESULT
    if not stopped.is_file() or (work / DROPOUT_REFERENCE_RESULT).is_file() or (work / "accepted.json").is_file():
        return None
    result, request = read(stopped), read(work / DROPOUT_TRIAL_PLAN)
    if ((result.get("source"), result.get("reason"), request["source"], request["cycle"], request["deadline"])
            != (state["checkpoint"], reason, state["checkpoint"], state["cycle"] + 1, deadline)):
        return None
    trial = work / "bounded_split_dropout_curvature"
    phase = read(trial / "phase_clock.json")
    recipe = {**read(work / "bounded_settings.json"), "recovery_profile": "early"}
    endpoint = verified_full_split_endpoint(root, state, trial, request, {**recipe, "bounded_drop_rate": request["bounded_drop_rate"]})
    if endpoint is None:
        return None
    arm, current = endpoint
    anchor, end, cp, net = state["step"], arm["step"], arm["checkpoint"], arm["net"]
    frozen = work / DROPOUT_REFERENCE_PLAN
    if frozen.is_file():
        plan = read(frozen)
        if (plan["source"], plan["checkpoint"], plan["deadline"], plan["end"], plan["net"]) != (
            state["checkpoint"], cp, deadline, end, net
        ):
            return None
        return arm, plan

    original = work / "bounded_post_stop_split_curvature"
    original_cal = original / "calibration.json"
    original_calibration = read(original_cal)
    cal = trial / "calibration.json"
    calibration, dose = read(cal), request["dose"]
    if (tuple(original_calibration[k] for k in ("source", "training_images", "target", "budget", "risk_cap"))
            != (state["checkpoint"], calibration["training_images"], dose["target"], dose["budget"], dose["risk_cap"])):
        return None
    calibration_excess = ((cal.stat().st_mtime - phase["wall_start"])
                          - (original_cal.stat().st_mtime - read(original / "phase_clock.json")["wall_start"]))
    original_run = root / f"fast_c{request['cycle']:03d}_deadline_{original.name}"
    prior = holdout(original_run)
    common_end = min(end, max(prior))
    startup_excess = (max(0., calibration_excess) + max(0., current[anchor]["sec"] - prior[anchor]["sec"])
                      + max(0., first_interval_spike(current, anchor, common_end)
                            - first_interval_spike(prior, anchor, common_end)))
    estimate = full_reference_duration(work, state, recipe, end - anchor)
    if estimate is None:
        return None
    arm_seconds = arm["finished_at"] - phase["wall_start"]
    if not 0 < arm_seconds <= DROPOUT_TRIAL_SECONDS:
        return None
    required = max(request["minimum_arm_rate"], (state["live_weights"] - recipe["prunable_weights"] // 20)
                   * 3600 / max(1, deadline - now))
    occupied_left = DROPOUT_TRIAL_SECONDS - (read(root / "compute.json")["occupied_seconds"] - phase["occupied_seconds"])
    allowance = saved_reference_allowance(net=net, required=required, reference_seconds=estimate, occupied_left=occupied_left,
                                          remaining=deadline - now)
    if allowance is None:
        return None
    return arm, {"source": state["checkpoint"], "checkpoint": cp, "deadline": deadline, "end": end, "net": net,
                 "allowance": allowance, "estimate": estimate, "arm_seconds": arm_seconds, "startup_excess": startup_excess}


def match_saved_full_split(root, work, state, recipe, compute, arm, plan, *, path, phase, seconds):
    if not path.is_file():
        record(path, {**plan, "clock": meter_stamp(compute, compute.checkpoint())})
    frozen = read(path)
    phase_limit = min(frozen.get("phase_limit", seconds), seconds + CHECKPOINT_GRACE_SECONDS)

    def time_left():
        remaining = compute.checkpoint()
        available = min(frozen["allowance"] - charged_since(compute, frozen["clock"], remaining),
                        phase_limit - charged_since(compute, phase, remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Saved candidate's reference reached its time allowance")
        return available

    if not qualify(root, work, state, recipe, compute, arm, time_left):
        raise QualityStop("matched holdout")
    remaining = compute.checkpoint()
    if (charged_since(compute, frozen["clock"], remaining) > frozen["allowance"]
            or charged_since(compute, phase, remaining) > phase_limit):
        raise TrialTimeLimit("Saved candidate's reference exceeded its time allowance")
    return arm["net"] * 3600 / frozen["arm_seconds"]


def qualify_saved_dropout(root, work, state, settings, compute, cycle_clock, request, arm, plan):
    recipe = {**settings, "recovery_profile": "early", "bounded_drop_rate": request["bounded_drop_rate"]}
    phase = read(work / "bounded_split_dropout_curvature" / "phase_clock.json")
    try:
        rate = match_saved_full_split(root, work, state, recipe, compute, arm, plan, path=work / DROPOUT_REFERENCE_PLAN,
                                     phase=phase, seconds=DROPOUT_TRIAL_SECONDS)
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        message = f"Saved dropout reference failed: {exc}"
        record(work / DROPOUT_REFERENCE_RESULT, {"source": state["checkpoint"], "checkpoint": arm["checkpoint"], "reason": message})
        raise QualityStop(message) from exc
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, request, arm, rate, saved_reference=True)


def run_full_split_trial(root, work, state, recipe, compute, request, directory, seconds, *, pruning_config=None,
                         total_clock=None, frozen_pack=None, existing_only=False, calibration_seconds=0.,
                         retain_faster_full_dose=False):
    """Run a carried cut arm and qualify it after absolute quality and pace screening."""
    recipe = {**recipe, "bounded_minimum_net": request["minimum_net"]}
    directory.mkdir(exist_ok=True)
    phase_clock = directory / "phase_clock.json"
    if not phase_clock.is_file():
        record(phase_clock, {**meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    start = read(phase_clock)

    def time_left():
        remaining = compute.checkpoint()
        available = min(seconds - charged_since(compute, total_clock or start, remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Full-dose split comparison reached its time allowance")
        return available

    dose, cadence = request["dose"], request["cut_cadence"]
    options = {"model_drop_rate": recipe["bounded_drop_rate"]} if "bounded_drop_rate" in recipe else {}
    if "bounded_label_smoothing" in recipe:
        options["label_smoothing"] = recipe["bounded_label_smoothing"]
    if "bounded_train_img_size" in recipe:
        options["train_img_size"] = recipe["bounded_train_img_size"]
    if "row_cut_fraction" in recipe:
        options["row_cut_fraction"] = recipe["row_cut_fraction"]
    baseline = None
    if frozen_pack is None and recipe.get("emphasize_signed_strength"):
        options["emphasize_signed_strength"] = True
        if not recipe.get("minimize_signed_spend"):
            baseline = directory / "calibration_baseline.pt"
            options["baseline_output"] = baseline
    if recipe.get("minimize_signed_spend"):
        options["minimize_signed_spend"] = True
    if recipe.get("signed_spend_margin"):
        options["signed_spend_margin"] = recipe["signed_spend_margin"]
    panel_baseline = None
    if frozen_pack is None and recipe.get("prefer_agreeing_panels"):
        panel_baseline = directory / "calibration_panel_baseline.pt"
        options.update(prefer_agreeing_panels=True, baseline_output=panel_baseline)
        if recipe.get("maximize_agreeing_panels"):
            options["maximize_agreeing_panels"] = True
    activation_baseline = None
    if frozen_pack is None and recipe.get("activation_residual"):
        activation_baseline = directory / "calibration_activation_baseline.pt"
        options.update(activation_residual=True, baseline_output=activation_baseline)
    if pruning_config is not None:
        options["pruning_config"] = pruning_config
    pack = frozen_pack or prepare_pack(root, directory, state["checkpoint"], dose, compute, time_left,
                                       block=True, curvature=True, **options)
    if "row_cut_fraction" in recipe:
        initial = read(Path(pack["pack"]).with_suffix(".json"))["initial_cut"]
        if initial["pos_n"] != dose["target"]:
            raise QualityStop("Row cut limit could not fill the frozen first target")
    if baseline is not None:
        compare_strength_packs(directory, Path(pack["pack"]), baseline, dose["target"])
    if panel_baseline is not None:
        compare_training_panels(directory, Path(pack["pack"]), panel_baseline, dose["target"])
    if activation_baseline is not None:
        compare_activation_energy(directory, Path(pack["pack"]), activation_baseline, dose["target"])
    cut = {**pack, "method": "curvature", "budget_carry": True}
    if "row_cut_fraction_max" in recipe:
        cut["row_cut_fraction_max"] = recipe["row_cut_fraction_max"]
    if "carry_multiplier" in recipe:
        cut["carry_multiplier"] = recipe["carry_multiplier"]
    if recipe.get("refresh_reconstruction"):
        cut["refresh_reconstruction"] = True
    if recipe.get("limit_compensation"):
        cut["limit_compensation"] = True
    if recipe.get("project_compensation"):
        cut["project_compensation"] = True
    if recipe.get("repair_recent_defrost"):
        cut["repair_recent_defrost"] = True
    if recipe.get("localize_compensation"):
        cut["localize_compensation"] = True
    if recipe.get("first_cut_only_spend_margin"):
        cut["first_cut_only_spend_margin"] = True
    if recipe.get("live_activation_residual"):
        cut["live_activation_residual"] = True
    arm = cut_arm(root, work, state, recipe, compute, directory.name, "curvature", dose["budget"], dose["target"],
                  bounded_cut=cut, timeout=time_left)
    elapsed = arm["finished_at"] - start["wall_start"] + calibration_seconds
    rate = arm["net"] * 3600 / elapsed if elapsed > 0 else 0.
    required = (state["live_weights"] - recipe["prunable_weights"] // 20) * 3600 / max(1, compute.deadline - time.time())
    if not arm["checkpoint"]:
        decision = arm.get("recovery", {}).get("outcome", {})
        raise QualityStop("matched holdout" if decision.get("paired_holdout_passed") is False else "absolute holdout")
    rate_floor = request["minimum_arm_rate"]
    minimum_net = request["minimum_net"]
    net_ok = arm["net"] >= minimum_net
    if retain_faster_full_dose:
        if not existing_only or not retains_cut_dose(arm["cuts"], dose["target"], cadence, 1.):
            raise QualityStop("throughput")
        parent = request.get("source") or state.get("checkpoint")
        if not net_ok and parent and arm["net"] >= math.ceil(.98 * minimum_net):
            before = state["live_weights"]
            net_ok = saved_mask_removals_match(Path(parent), Path(arm["checkpoint"]), recipe["prunable_weights"],
                                              before, before - arm["net"], minimum_net)
    else:
        rate_floor = max(rate_floor, required)
    if (len(arm["cuts"]) != cadence or not all(cut["pos_n"] > 0 for cut in arm["cuts"])
            or not net_ok or rate < rate_floor):
        raise QualityStop("throughput")
    options = {"existing_only": True} if existing_only else {}
    if not qualify(root, work, state, recipe, compute, arm, time_left, **options):
        raise QualityStop("matched holdout")
    return arm, rate


def compare_strength_packs(directory, candidate, baseline, target):
    import torch

    files = [torch.load(path, weights_only=True, map_location="cpu", mmap=True) for path in (candidate, baseline)]
    strong, ordinary = files
    fields = ("source", "target", "budget", "risk_cap", "block", "curvature", "row_cut_fraction", "label_smoothing", "pruning_config")
    if (any(strong.get(key) != ordinary.get(key) for key in fields) or not strong.get("emphasize_signed_strength")
            or ordinary.get("emphasize_signed_strength") or any(pack["stats"]["pos_n"] != target for pack in files)):
        raise QualityStop("Ranking comparison lacks two equivalent full-dose calibrations")
    overlap = sum(int(torch.isin(edit["index"], ordinary["edits"][name]["index"]).sum())
                  for name, edit in strong["edits"].items() if name in ordinary["edits"])
    result = {"target": target, "overlap": overlap,
              "baseline_signed_spend": ordinary["stats"]["pos_sum"], "candidate_signed_spend": strong["stats"]["pos_sum"]}
    record(directory / "ranking_comparison.json", result)
    if overlap == target:
        raise QualityStop("Both rankings selected the same weights on the fresh gradient")


def compare_training_panels(directory, candidate, baseline, target):
    first, control = (read(path.with_suffix(".json")) for path in (candidate, baseline))
    fields = ("source", "target", "budget", "risk_cap", "block", "curvature", "row_cut_fraction", "label_smoothing",
              "pruning_config", "emphasize_signed_strength", "minimize_signed_spend", "signed_spend_margin", "training_images")
    stats, reference = first["initial_cut"], control["initial_cut"]
    agreement, original = stats.get("panel_agreement_selected"), reference.get("panel_agreement_selected")
    if (any(first.get(key) != control.get(key) for key in fields) or first.get("prefer_agreeing_panels") is not True
            or control.get("prefer_agreeing_panels") or first.get("training_images") != 8000 or not baseline.is_file()
            or stats["pos_n"] != target or reference["pos_n"] != target
            or stats["panel_agreement_available"] != reference["panel_agreement_available"]
            or type(agreement) is not int or type(original) is not int or not 0 <= agreement <= target or not 0 <= original <= target):
        raise QualityStop("Training panel comparison lacks equivalent full-dose calibrations")
    record(directory / "panel_agreement.json", {"target": target, "candidate_agreement": agreement,
                                               "baseline_agreement": original, "candidate_signed_spend": stats["pos_sum"],
                                               "baseline_signed_spend": reference["pos_sum"]})
    if agreement - original < math.ceil(.01 * target):
        raise QualityStop("The panel preference did not improve fresh sign agreement by one percentage point")


def compare_activation_energy(directory, candidate, baseline, target):
    first, control = (read(path.with_suffix(".json")) for path in (candidate, baseline))
    fields = ("source", "target", "budget", "risk_cap", "pruning_config", "row_cut_fraction", "label_smoothing",
              "emphasize_signed_strength", "minimize_signed_spend", "signed_spend_margin", "training_images",
              "block", "curvature", "model_drop_rate", "prefer_agreeing_panels", "maximize_agreeing_panels")
    selected, reference = first["initial_cut"], control["initial_cut"]
    cap = reference["budget_pos"]
    if (any(first.get(key) != control.get(key) for key in fields) or first["training_images"] != 8000
            or first.get("activation_residual") is not True or control.get("activation_residual")
            or first["sha256"] == control["sha256"] or selected["budget_pos"] != cap or not 0 < cap <= first["budget"]
            or any(row["pos_n"] != target or not 0 < row["pos_sum"] <= cap
                   or not 0 <= row["activation_energy"] < math.inf for row in (selected, reference))):
        raise QualityStop("Activation comparison lacks equivalent full-dose calibrations")
    for path, receipt in ((candidate, first), (baseline, control)):
        if not path.is_file():
            raise QualityStop("Activation comparison lacks a frozen calibration pack")
        with path.open("rb") as pack:
            if hashlib.file_digest(pack, "sha256").hexdigest() != receipt["sha256"]:
                raise QualityStop("Activation comparison calibration checksum changed")
    measured = {"target": target, "signed_ceiling": cap, "candidate": selected["activation_energy"],
                "baseline": reference["activation_energy"]}
    record(directory / "activation_energy.json", measured)
    if measured["baseline"] <= 0 or measured["candidate"] > .85 * measured["baseline"]:
        raise QualityStop("The activation ranking did not reduce the measured energy by 15 percent")


def run_split_dropout(root, work, state, settings, compute, cycle_clock, request):
    result_path = work / DROPOUT_TRIAL_RESULT
    if result_path.exists():
        reason = read(result_path)["reason"]
        saved = dropout_reference_evidence(root, work, state, compute.deadline, reason)
        if saved is not None:
            return qualify_saved_dropout(root, work, state, settings, compute, cycle_clock, request, *saved)
        raise QualityStop(reason)
    expected = split_dropout_plan(root, work, state, compute.deadline, request["failed_continuation"])
    if expected != request:
        raise QualityStop("Saved dropout trial no longer fits the verified source or calendar")
    directory = work / "bounded_split_dropout_curvature"
    ratio = state["deadline_policy"].get("defrost_ratio", DEFROST)
    recipe = {**settings, "cut_cadence": request["cut_cadence"], "defrost_ratio": ratio, "recovery_profile": "early",
              "bounded_drop_rate": request["bounded_drop_rate"], "recovery_ceiling_updates": request["control_end"] - state["step"]}
    try:
        arm, rate = run_full_split_trial(root, work, state, recipe, compute, request, directory, DROPOUT_TRIAL_SECONDS)
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        message = f"Bounded dropout comparison failed: {exc}"
        record(result_path, {"source": state["checkpoint"], "reason": message})
        raise QualityStop(message) from exc
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, request, arm, rate)


def recovered_anchor_plan(root, work, state, deadline, reason, *, now=None, after_calibration_failure=False):
    """Try the same gross dose from a demonstrably healthier fixed-mask control."""
    failures = {"Bounded dropout comparison failed: absolute holdout": DROPOUT_TRIAL_RESULT,
                "Bounded dropout comparison failed: matched holdout": DROPOUT_TRIAL_RESULT,
                "Saved dropout reference failed: matched holdout": DROPOUT_REFERENCE_RESULT}
    now = time.time() if now is None else now
    if (reason not in failures or deadline is None or deadline - now < RECOVERED_ANCHOR_SECONDS + CHECKPOINT_GRACE_SECONDS
            or ((work / RECOVERED_ANCHOR_RESULT).exists() and not after_calibration_failure)
            or (work / "accepted.json").exists()):
        return None
    stopped = read(work / failures[reason])
    request, dropout = read(work / POST_STOP_SPLIT_PLAN), read(work / DROPOUT_TRIAL_PLAN)
    source, cycle = state["checkpoint"], state["cycle"] + 1
    if ((stopped.get("source"), stopped.get("reason")) != (source, reason)
            or any((row["source"], row["cycle"], row["deadline"], row["cut_cadence"]) !=
                   (source, cycle, deadline, SPLIT_CADENCE) for row in (request, dropout))
            or request["dose"] != dropout["dose"]):
        return None
    trial = work / "bounded_split_dropout_curvature"
    arm = read(trial / "arm.json")
    trial_run = f"fast_c{cycle:03d}_deadline_{trial.name}"
    if ((arm["source"], arm["run"], arm["mode"], arm["model_drop_rate"]) !=
            (source, trial_run, "curvature", dropout["bounded_drop_rate"])
            or bool(arm["checkpoint"]) != reason.endswith("matched holdout")):
        return None
    endpoint = complete_checkpoint(root / trial_run, arm["step"])
    if arm["checkpoint"] and endpoint.resolve() != Path(arm["checkpoint"]).resolve():
        return None
    settings = read(work / "bounded_settings.json")
    recipe = {**settings, "recovery_profile": "early"}
    schedule, suffix = control_schedule(recipe, state["step"])
    segments = read(work / f"bounded_controls{suffix}.json")
    end = verified_control_end(segments, state, schedule)
    if end is None or end != request["control_end"] or segments[-1]["compression"] != state["compression"]:
        return None
    checkpoint = Path(segments[-1]["checkpoint"])
    if verify_control_anchor(root, state, checkpoint) != end:
        return None
    reference = control_reference(segments)
    if (not recovery_window_passes(reference, end, settings["max_loss"], settings["min_top1"])
            or reference[end]["top1"] < state["holdout"]["top1"] - .001
            or reference[end]["loss"] > state["holdout"]["loss"] - .001
            or any(reference[step]["loss"] > state["holdout"]["loss"]
                   for step in range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))):
        return None
    anchor_schedule, _ = control_schedule(recipe, end)
    plan = {**request, **anchor_schedule, "anchor_checkpoint": str(checkpoint), "anchor_step": end, "control_end": end + 3000,
            "budget_carry": True, "failed_dropout": reason}
    existing = work / RECOVERED_ANCHOR_PLAN
    if not existing.is_file() or "stop_infeasible_recovery" in read(existing):
        plan["stop_infeasible_recovery"] = True
    return plan


def recovered_anchor_repair(root, work, state, deadline, reason):
    """Recalibrate once when the fixed-mask parent supplied the wrong selection recipe."""
    stopped = work / RECOVERED_ANCHOR_RESULT
    if (not reason or not stopped.is_file() or (work / RECOVERED_ANCHOR_REPAIR_RESULT).is_file()
            or not reason.startswith("Recovered-anchor split failed:")):
        return None
    result, trial = read(stopped), read(work / RECOVERED_ANCHOR_PLAN)
    if ((result["source"], result["anchor"], result["reason"]) != (state["checkpoint"], trial["anchor_checkpoint"], reason)
            or recovered_anchor_plan(root, work, state, deadline, trial["failed_dropout"], after_calibration_failure=True) != trial):
        return None
    directory = work / "bounded_split_recovered_anchor_curvature"
    run = root / f"fast_c{trial['cycle']:03d}_deadline_{directory.name}"
    calibration, config = read(directory / "calibration.json"), read(run / "config.json")
    recipe_path = Path(state["checkpoint"]).parent.parent / "config.json"
    pruning = read(recipe_path)["prune"]
    if ((calibration["source"], calibration["sha256"], config["init"]["ckpt"]) !=
            (trial["anchor_checkpoint"], config["prune"]["bounded_digest"], trial["anchor_checkpoint"])
            or any(pruning[key] != config["prune"][key] for key in ("noise_floor", "exclude_groups"))
            or calibration["initial_cut"]["noise_floor"] == pruning["noise_floor"]
            or any(row["kind"] in {"train", "prune", "defrost"} for _, row in
                   complete_metric_lines((run / "metrics.jsonl").read_bytes()))):
        return None
    return {"source": state["checkpoint"], "anchor_checkpoint": trial["anchor_checkpoint"], "deadline": deadline,
            "rejected_digest": calibration["sha256"], "pruning_config": str(recipe_path), "noise_floor": pruning["noise_floor"]}


def recovered_anchor_reference_evidence(root, work, state, deadline, reason, *, now=None):
    now = time.time() if now is None else now
    if (reason != "Recovered-anchor split failed: throughput" or deadline is None or now >= deadline
            or (work / "accepted.json").is_file() or (work / RECOVERED_ANCHOR_REFERENCE_RESULT).is_file()):
        return None
    request = read(work / RECOVERED_ANCHOR_PLAN)
    if recovered_anchor_plan(root, work, state, deadline, request["failed_dropout"], now=now,
                             after_calibration_failure=True) != request:
        return None
    directory = work / "bounded_split_recovered_anchor_curvature"
    phase = read(directory / "phase_clock.json")
    result_name = RECOVERED_ANCHOR_RESULT
    if (work / RECOVERED_ANCHOR_REPAIR).is_file():
        directory = work / "bounded_split_recovered_anchor_corrected_curvature"
        result_name = RECOVERED_ANCHOR_REPAIR_RESULT
    result = read(work / result_name)
    if (result["source"], result["anchor"], result["reason"]) != (
        state["checkpoint"], request["anchor_checkpoint"], reason
    ):
        return None
    trial = {**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]}
    recipe = {**read(work / "bounded_settings.json"), "recovery_profile": "early"}
    pruning_config = str((Path(state["checkpoint"]).parent.parent / "config.json").resolve())
    endpoint = verified_full_split_endpoint(root, trial, directory, request, recipe, pruning_config=pruning_config)
    if endpoint is None:
        return None
    arm, _ = endpoint
    return anchored_reference_plan(root, work, state, deadline, now, request, arm, directory, phase,
                                   work / RECOVERED_ANCHOR_REFERENCE_PLAN, RECOVERED_ANCHOR_SECONDS)


def anchored_reference_plan(root, work, state, deadline, now, request, arm, directory, phase, path, seconds):
    identity = {"source": state["checkpoint"], "anchor": request["anchor_checkpoint"], "checkpoint": arm["checkpoint"],
                "deadline": deadline, "end": arm["step"], "net": arm["net"]}
    if path.is_file():
        saved = read(path)
        return (arm, saved) if all(saved.get(key) == value for key, value in identity.items()) else None
    timing_recipe = {**read(work / "bounded_settings.json"), "recovery_profile": "early"}
    estimate = full_reference_duration(work, state, timing_recipe, arm["step"] - request["anchor_step"])
    arm_seconds = arm["finished_at"] - read(directory / "phase_clock.json")["wall_start"]
    if estimate is None or not 0 < arm_seconds <= seconds:
        return None
    spent = read(root / "compute.json")["occupied_seconds"] - phase["occupied_seconds"]
    required = max(request["minimum_arm_rate"], (state["live_weights"] - timing_recipe["prunable_weights"] // 20)
                   * 3600 / (deadline - now))
    # A complete candidate may spend one checkpoint grace period on its remaining
    # comparison if the full reference is still useful at deadline pace.
    for phase_limit in (seconds, seconds + CHECKPOINT_GRACE_SECONDS):
        allowance = saved_reference_allowance(net=arm["net"], required=required, reference_seconds=estimate,
                                              occupied_left=phase_limit - spent, remaining=deadline - now)
        if allowance is not None:
            return arm, {**identity, "allowance": allowance, "estimate": estimate, "arm_seconds": arm_seconds,
                         "phase_limit": phase_limit}
    return None


def run_recovered_anchor_split(root, work, state, settings, compute, cycle_clock, request):
    result_path = work / RECOVERED_ANCHOR_RESULT
    directory = work / "bounded_split_recovered_anchor_curvature"
    anchor = {**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]}
    recipe = {**settings, "cut_cadence": request["cut_cadence"], "defrost_ratio": state["deadline_policy"].get("defrost_ratio", DEFROST),
              "recovery_profile": "early", "recovery_ceiling_updates": request["control_end"] - anchor["step"],
              "stop_infeasible_recovery": request.get("stop_infeasible_recovery", False)}
    pruning_config = Path(state["checkpoint"]).parent.parent / "config.json"
    options = {"pruning_config": pruning_config}
    repair = work / RECOVERED_ANCHOR_REPAIR
    if repair.is_file():
        options["total_clock"] = read(directory / "phase_clock.json")
        directory = work / "bounded_split_recovered_anchor_corrected_curvature"
        result_path = work / RECOVERED_ANCHOR_REPAIR_RESULT
    if result_path.exists():
        reason = read(result_path)["reason"]
        saved = recovered_anchor_reference_evidence(root, work, state, compute.deadline, reason)
        if saved is None:
            raise QualityStop(reason)
        arm, plan = saved
        phase = options.get("total_clock") or read(directory / "phase_clock.json")
        try:
            rate = match_saved_full_split(root, work, anchor, recipe, compute, arm, plan, path=work / RECOVERED_ANCHOR_REFERENCE_PLAN,
                                         phase=phase, seconds=RECOVERED_ANCHOR_SECONDS)
        except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
                raise
            message = f"Saved recovered-anchor reference failed: {exc}"
            record(work / RECOVERED_ANCHOR_REFERENCE_RESULT, {"source": state["checkpoint"], "checkpoint": arm["checkpoint"],
                                                               "reason": message})
            raise QualityStop(message) from exc
        return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, request, arm, rate,
                                       calibration_source=anchor["checkpoint"], saved_reference=True)
    if repair.is_file():
        reason = read(work / RECOVERED_ANCHOR_RESULT)["reason"]
        if recovered_anchor_repair(root, work, state, compute.deadline, reason) != read(repair):
            raise QualityStop("Saved recalibration request differs from the rejected configuration")
    if recovered_anchor_plan(root, work, state, compute.deadline, request["failed_dropout"],
                             after_calibration_failure=repair.is_file()) != request:
        raise QualityStop("Saved fixed-mask anchor no longer matches the verified checkpoint and quality window")
    try:
        arm, rate = run_full_split_trial(root, work, anchor, recipe, compute, request, directory, RECOVERED_ANCHOR_SECONDS,
                                        **options)
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        message = f"Recovered-anchor split failed: {exc}"
        record(result_path, {"source": state["checkpoint"], "anchor": anchor["checkpoint"], "reason": message})
        raise QualityStop(message) from exc
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, request, arm, rate,
                                   calibration_source=anchor["checkpoint"])


def plain_ce_trial_plan(root, work, state, deadline, reason, *, now=None, allow_terminal=False):
    """Try train-only CE gradients aligned with the holdout objective after failed recovery."""
    failures = {"Recovered-anchor split failed: absolute holdout", "Recovered-anchor split failed: matched holdout",
                "Saved recovered-anchor reference failed: matched holdout"}
    now = time.time() if now is None else now
    if (reason not in failures or deadline is None or deadline - now < PLAIN_CE_TRIAL_SECONDS + CHECKPOINT_GRACE_SECONDS
            or (work / "accepted.json").is_file() or ((work / PLAIN_CE_TRIAL_RESULT).is_file() and not allow_terminal)
            or "bounded_label_smoothing" in state.get("deadline_policy", {})):
        return None
    request = read(work / RECOVERED_ANCHOR_PLAN)
    if recovered_anchor_plan(root, work, state, deadline, request["failed_dropout"], now=now,
                             after_calibration_failure=True) != request:
        return None
    directory = work / "bounded_split_recovered_anchor_curvature"
    result_name = RECOVERED_ANCHOR_RESULT
    if (work / RECOVERED_ANCHOR_REPAIR).is_file():
        directory = work / "bounded_split_recovered_anchor_corrected_curvature"
        result_name = RECOVERED_ANCHOR_REPAIR_RESULT
    if reason.startswith("Saved "):
        result_name = RECOVERED_ANCHOR_REFERENCE_RESULT
    result = read(work / result_name)
    if (result["source"], result["reason"]) != (state["checkpoint"], reason):
        return None
    arm = read(directory / "arm.json")
    dose, cadence = request["dose"], request["cut_cadence"]
    expected_run = f"fast_c{request['cycle']:03d}_deadline_{directory.name}"
    if ((arm["source"], arm["run"], arm["mode"], arm["target"], arm["budget_per_cut"], arm["cut_cadence"]) !=
            (request["anchor_checkpoint"], expected_run, "curvature", dose["target"], dose["budget"], cadence)
            or not arm["cuts"] or bool(arm["checkpoint"]) != reason.endswith("matched holdout")):
        return None
    endpoint = complete_checkpoint(root / expected_run, arm["step"])
    if arm["checkpoint"] and endpoint.resolve() != Path(arm["checkpoint"]).resolve():
        return None
    settings = read(work / "bounded_settings.json")
    recipe = {**settings, "recovery_profile": "early", "bounded_label_smoothing": 0.}
    schedule, _ = control_schedule(recipe, request["anchor_step"])
    return {**request, **schedule, "bounded_label_smoothing": 0., "failed_anchor_recovery": reason}


def plain_ce_reference_evidence(root, work, state, deadline, reason, *, now=None):
    now = time.time() if now is None else now
    if (reason != "Plain-CE split failed: throughput" or deadline is None or now >= deadline
            or (work / "accepted.json").is_file() or (work / PLAIN_CE_REFERENCE_RESULT).is_file()):
        return None
    request, result = read(work / PLAIN_CE_TRIAL_PLAN), read(work / PLAIN_CE_TRIAL_RESULT)
    if ((result["source"], result["anchor"], result["reason"]) != (
            state["checkpoint"], request["anchor_checkpoint"], reason)
            or plain_ce_trial_plan(root, work, state, deadline, request["failed_anchor_recovery"], now=now,
                                   allow_terminal=True) != request):
        return None
    trial = {**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]}
    recipe = {**read(work / "bounded_settings.json"), "recovery_profile": "early",
              "bounded_label_smoothing": request["bounded_label_smoothing"]}
    directory = work / "bounded_split_plain_ce_curvature"
    pruning_config = str((Path(state["checkpoint"]).parent.parent / "config.json").resolve())
    endpoint = verified_full_split_endpoint(root, trial, directory, request, recipe, pruning_config=pruning_config)
    if endpoint is None:
        return None
    arm, _ = endpoint
    return anchored_reference_plan(root, work, state, deadline, now, request, arm, directory, read(directory / "phase_clock.json"),
                                   work / PLAIN_CE_REFERENCE_PLAN, PLAIN_CE_TRIAL_SECONDS)


def run_plain_ce_trial(root, work, state, settings, compute, cycle_clock, request):
    result_path = work / PLAIN_CE_TRIAL_RESULT
    saved = None
    if result_path.exists():
        reason = read(result_path)["reason"]
        saved = plain_ce_reference_evidence(root, work, state, compute.deadline, reason)
        if saved is None:
            raise QualityStop(reason)
    elif plain_ce_trial_plan(root, work, state, compute.deadline, request["failed_anchor_recovery"]) != request:
        raise QualityStop("Saved plain-CE comparison differs from the verified source and failed recovery")
    anchor = {**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]}
    recipe = {**settings, "cut_cadence": request["cut_cadence"], "defrost_ratio": state["deadline_policy"].get("defrost_ratio", DEFROST),
              "recovery_profile": "early", "bounded_label_smoothing": request["bounded_label_smoothing"],
              "recovery_ceiling_updates": request["control_end"] - anchor["step"],
              "stop_infeasible_recovery": request.get("stop_infeasible_recovery", False)}
    directory = work / "bounded_split_plain_ce_curvature"
    pruning_config = Path(state["checkpoint"]).parent.parent / "config.json"
    publication = {"calibration_source": anchor["checkpoint"]}
    try:
        if saved is None:
            arm, rate = run_full_split_trial(root, work, anchor, recipe, compute, request, directory, PLAIN_CE_TRIAL_SECONDS,
                                            pruning_config=pruning_config)
        else:
            arm, plan = saved
            rate = match_saved_full_split(root, work, anchor, recipe, compute, arm, plan, path=work / PLAIN_CE_REFERENCE_PLAN,
                                         phase=read(directory / "phase_clock.json"), seconds=PLAIN_CE_TRIAL_SECONDS)
            publication["saved_reference"] = True
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        if saved is not None:
            result_path = work / PLAIN_CE_REFERENCE_RESULT
        comparison = "Saved plain-CE reference" if saved is not None else "Plain-CE split"
        message = f"{comparison} failed: {exc}"
        record(result_path, {"source": state["checkpoint"], "anchor": anchor["checkpoint"], "reason": message})
        raise QualityStop(message) from exc
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, request, arm, rate, **publication)


def paired_tail_paths(work, plain_ce):
    name = "plain_ce" if plain_ce else "recovered_anchor"
    return work / f"bounded_{name}_paired_tail.json", work / f"bounded_{name}_paired_tail_result.json"


def plain_ce_cut_shortfall(metrics, request, anchor, smoothed):
    """Prove the all-plain arm cannot reach its net floor even if every remaining cut fills."""
    if not metrics.is_file():
        return None
    rows = [r for _, r in complete_metric_lines(metrics.read_bytes())]
    start, cadence, target = request["anchor_step"], request["cut_cadence"], request["dose"]["target"]
    first = next((r for r in rows if r["kind"] == "init"), {})
    if (first.get("step"), first.get("ckpt")) != (start, anchor):
        return None
    cuts = [r for r in rows if r["kind"] == "prune"]
    returns = [r for r in rows if r["kind"] == "defrost"]
    interval, offset, _ = BOUNDED_SCHEDULE[cadence]
    if (not 0 < len(returns) <= len(cuts) <= cadence
            or any(r["step"] != start + i * interval or r["pos_target"] != target or r["neg_n"] != 0
                   or not 0 <= r["pos_n"] <= target for i, r in enumerate(cuts))
            or any(r["step"] != start + i * interval + offset or not 0 <= r["restored"] <= cuts[i]["pos_n"]
                   for i, r in enumerate(returns))):
        return None
    maximum = sum(r["pos_n"] for r in cuts) - sum(r["restored"] for r in returns) + (cadence - len(cuts)) * target
    if maximum >= request["minimum_net"]:
        return None
    plain = {r["step"]: r for r in rows if r["kind"] == "holdout"}
    steps = (start + RECOVERY_INTERVAL, start + 2 * RECOVERY_INTERVAL)
    if not all(s in plain and s in smoothed and 0 < plain[s]["loss"] <= smoothed[s]["loss"] - .01
               and plain[s]["top1"] >= smoothed[s]["top1"] - .005 for s in steps):
        return None
    return {"maximum_net": maximum, "cuts": len(cuts)}


def paired_tail_checkpoint_plan(root, work, state, deadline, reason, *, now=None, switch_to_plain=False,
                                allow_completed=False):
    """Reuse a saved cut for a short repeat or a new paired recovery objective."""
    conditional = {"Recovered-anchor split failed: matched holdout", "Saved recovered-anchor reference failed: matched holdout",
                   "Plain-CE split failed: matched holdout", "Saved plain-CE reference failed: matched holdout"} | CE_SPLIT_MATCH_FAILURES
    now = time.time() if now is None else now
    if (reason not in conditional or deadline is None or now >= deadline or (work / "accepted.json").is_file()):
        return None
    plain_ce = "plain-ce" in reason.lower()
    ce_split = reason in CE_SPLIT_MATCH_FAILURES
    if switch_to_plain and (plain_ce or ce_split):
        return None
    completed = work / SWITCHED_CE_TAIL_RESULT if switch_to_plain else paired_tail_paths(work, plain_ce)[1]
    if ce_split:
        completed = work / CE_SPLIT_TAIL_RESULT
    if completed.is_file() and not allow_completed:
        return None
    recipe = {**read(work / "bounded_settings.json"), "recovery_profile": "early"}
    frozen_calibration = None
    if ce_split:
        intermediate = reason.startswith("Intermediate")
        request_name = INTERMEDIATE_CE_SPLIT_PLAN if intermediate else EARLY_CE_SPLIT_PLAN
        result_name = INTERMEDIATE_CE_SPLIT_RESULT if intermediate else EARLY_CE_SPLIT_RESULT
        directory = work / f"bounded_split_{'intermediate_ce' if intermediate else 'early_ce'}_curvature"
        request = read(work / request_name)
        propose = intermediate_ce_split_plan if intermediate else early_ce_split_plan
        if propose(root, work, state, deadline, now=now, allow_completed=True) != request:
            return None
        recipe.update(bounded_label_smoothing=request["bounded_label_smoothing"],
                      recovery_smoothing_switch=request["recovery_smoothing_switch"])
        frozen_calibration = Path(request["frozen_pack_directory"])
    elif plain_ce:
        request = read(work / PLAIN_CE_TRIAL_PLAN)
        if plain_ce_trial_plan(root, work, state, deadline, request["failed_anchor_recovery"], now=now,
                               allow_terminal=True) != request:
            return None
        directory = work / "bounded_split_plain_ce_curvature"
        result_name = PLAIN_CE_REFERENCE_RESULT if reason.startswith("Saved ") else PLAIN_CE_TRIAL_RESULT
        recipe["bounded_label_smoothing"] = request["bounded_label_smoothing"]
    else:
        request = read(work / RECOVERED_ANCHOR_PLAN)
        if recovered_anchor_plan(root, work, state, deadline, request["failed_dropout"], now=now,
                                 after_calibration_failure=True) != request:
            return None
        repaired = (work / RECOVERED_ANCHOR_REPAIR).is_file()
        directory = work / ("bounded_split_recovered_anchor_corrected_curvature" if repaired
                            else "bounded_split_recovered_anchor_curvature")
        result_name = RECOVERED_ANCHOR_REFERENCE_RESULT if reason.startswith("Saved ") else (
            RECOVERED_ANCHOR_REPAIR_RESULT if repaired else RECOVERED_ANCHOR_RESULT)
    result = read(work / result_name)
    if (result["source"], result["reason"]) != (state["checkpoint"], reason):
        return None
    anchor = {**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]}
    pruning_config = str((Path(state["checkpoint"]).parent.parent / "config.json").resolve())
    options = {"frozen_calibration": frozen_calibration} if frozen_calibration is not None else {}
    endpoint = verified_full_split_endpoint(root, anchor, directory, request, recipe, pruning_config=pruning_config, **options)
    if endpoint is None:
        return None
    arm, history = endpoint
    end = arm["step"]
    pair = read(work / f"{arm['run']}_pair.json")
    schedule, _ = control_schedule(recipe, anchor["step"])
    if ((pair.get("source"), pair.get("checkpoint"), pair.get("control_schedule"), pair.get("passed")) !=
            (anchor["checkpoint"], arm["checkpoint"], schedule.get("control_schedule"), False)
            or pair.get("first_control_per_step") is not True):
        return None
    controls = pair["controls"]
    if verified_control_end(controls, anchor, schedule) != end:
        return None
    passed, window = matched_window(history, control_reference(controls), end)
    if passed or not window or window != pair["window"]:
        return None
    evidence = {}
    if switch_to_plain:
        plain_plan = work / PLAIN_CE_TRIAL_PLAN
        if (window[-1]["passed"] or not all(r["ce_gap"] <= .0075 and r["top1_gap"] >= -.005 for r in window)
                or not plain_plan.is_file()):
            return None
        plain = read(plain_plan)
        if (plain["source"], plain["cycle"], plain["deadline"], plain["anchor_checkpoint"], plain["anchor_step"],
                plain["dose"], plain["cut_cadence"],
                plain["bounded_label_smoothing"], plain["failed_anchor_recovery"], plain["minimum_net"]) != (
                state["checkpoint"], request["cycle"], deadline, anchor["checkpoint"], anchor["step"],
                request["dose"], request["cut_cadence"], 0., reason,
                request["minimum_net"]):
            return None
        metrics = root / f"fast_c{request['cycle']:03d}_deadline_bounded_split_plain_ce_curvature/metrics.jsonl"
        shortfall = plain_ce_cut_shortfall(metrics, plain, anchor["checkpoint"], history)
        if shortfall is None:
            return None
        evidence = {"switch_to_plain": True, "reference_checkpoint": controls[-1]["checkpoint"], "plain_cut": shortfall}
        updates, phase_seconds = 3 * RECOVERY_INTERVAL, SWITCHED_CE_TAIL_SECONDS
    elif ce_split:
        failures = [i for i, row in enumerate(window) if not row["passed"]]
        gaps = [row["ce_gap"] for row in window]
        closing = all(later < earlier for earlier, later in pairwise(gaps)) and gaps[-1] <= .95 * gaps[0]
        if (not failures or len(failures) > 1 and not (window[-1]["passed"] or closing)
                or any(row["ce_gap"] > .0075 or row["top1_gap"] < -.005 for row in window)
                or not retains_cut_dose(arm["cuts"], request["dose"]["target"], request["cut_cadence"], 1.)):
            return None
        updates, phase_seconds = RECOVERY_INTERVAL * (1 + failures[-1]), SWITCHED_CE_TAIL_SECONDS
        evidence = {"ce_split_plan": request_name, "reference_checkpoint": controls[-1]["checkpoint"]}
    else:
        if not window[-1]["passed"]:
            return None
        updates = RECOVERY_INTERVAL * (1 + max(i for i, row in enumerate(window) if not row["passed"]))
        phase_seconds = SPLIT_EXTENSION_SECONDS
    estimate = full_reference_duration(work, anchor, recipe, updates, segments=controls)
    if estimate is None:
        return None
    required = max(request["minimum_arm_rate"], (state["live_weights"] - recipe["prunable_weights"] // 20)
                   * 3600 / (deadline - now))
    allowance = saved_reference_allowance(net=arm["net"], required=required, reference_seconds=2 * estimate,
                                          occupied_left=phase_seconds, remaining=deadline - now)
    if allowance is None:
        return None
    arm_seconds = arm["finished_at"] - read(directory / "phase_clock.json")["wall_start"]
    if not 0 < arm_seconds < math.inf:
        return None
    return {"source": state["checkpoint"], "anchor_checkpoint": anchor["checkpoint"], "failed_match": reason,
            "plain_ce": plain_ce, "checkpoint": arm["checkpoint"], "run": arm["run"], "arm_directory": str(directory),
            "start": end, "end": end + updates, "allowance": allowance, "arm_seconds": arm_seconds,
            "deadline": deadline, "net": arm["net"], **evidence}


def run_paired_tail_trial(root, work, state, settings, compute, cycle_clock, plan):
    switched = plan.get("switch_to_plain", False)
    ce_split = plan.get("ce_split_plan")
    path, completed = ((work / SWITCHED_CE_TAIL, work / SWITCHED_CE_TAIL_RESULT) if switched
                       else paired_tail_paths(work, plan["plain_ce"]))
    if ce_split:
        path, completed = work / CE_SPLIT_TAIL_PLAN, work / CE_SPLIT_TAIL_RESULT
    options = {"now": plan["admitted_at"]} if ce_split and "admitted_at" in plan else {}
    fresh = paired_tail_checkpoint_plan(root, work, state, compute.deadline, plan["failed_match"], switch_to_plain=switched,
                                       **options)
    if fresh is None or any(plan[key] != value for key, value in fresh.items() if key != "allowance"):
        raise QualityStop("Saved paired tail no longer matches the verified checkpoint and comparison")
    if "clock" not in plan:
        plan = {**plan, "clock": meter_stamp(compute, compute.checkpoint())}
        if ce_split:
            plan["admitted_at"] = time.time()
        record(path, plan)

    def time_left():
        remaining = compute.checkpoint()
        available = min(plan["allowance"] - charged_since(compute, plan["clock"], remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Saved paired tail reached its time allowance")
        return available

    request = read(work / (ce_split or (PLAIN_CE_TRIAL_PLAN if plan["plain_ce"] else RECOVERED_ANCHOR_PLAN)))
    anchor = {**state, "checkpoint": plan["anchor_checkpoint"], "step": request["anchor_step"]}
    recipe = {**settings, "recovery_profile": "early"}
    if ce_split:
        recipe.update(bounded_label_smoothing=request["bounded_label_smoothing"],
                      recovery_smoothing_switch=request["recovery_smoothing_switch"])
    recovery_recipe = recipe
    if plan["plain_ce"] or switched:
        recovery_recipe = {**recipe, "bounded_label_smoothing": 0. if switched else request["bounded_label_smoothing"]}
    if plan["plain_ce"]:
        recipe = recovery_recipe
    trial = read(Path(plan["arm_directory"]) / "arm.json")
    try:
        arm = continue_saved_split(root, anchor, recovery_recipe, compute, trial, plan["end"], request["minimum_net"], time_left)
        if switched:
            source = Path(plan["reference_checkpoint"])
            start, end = plan["start"], plan["end"]
            lr, step_lr = profile_lr(recovery_recipe, anchor["step"])
            reference = train(f"fast_c{request['cycle']:03d}_bounded_switched_ce_control_{start}_{end}", root,
                              source, None, start, end - start, lr=lr,
                              before_launch=lambda: check_launch(root, compute, 0),
                              training_options={"step_lr": step_lr, "eval_relative": True, "timeout": time_left,
                                                "label_smoothing": 0.})
            if not same_checkpoint_masks(source, reference):
                raise ValueError("Plain-CE control changed its fixed mask")
            passed, window = matched_window(holdout(Path(arm["checkpoint"]).parents[1]), holdout(reference.parents[1]), end)
            record(work / f"{arm['run']}_switched_pair.json", {"checkpoint": arm["checkpoint"], "reference": str(reference),
                   "cut_parent": plan["checkpoint"], "control_parent": str(source), "label_smoothing": 0.,
                   "window": window, "passed": passed})
        else:
            if ce_split:
                schedule, suffix = control_schedule(recovery_recipe, anchor["step"])
                segments = read(work / f"bounded_controls{suffix}.json")
                original = [row for row in segments if row["end"] <= plan["start"]]
                if (verified_control_end(original, anchor, schedule) != plan["start"]
                        or original[-1]["checkpoint"] != plan["reference_checkpoint"]):
                    raise QualityStop("Saved paired tail lost its original no-cut checkpoint")
            passed = qualify(root, work, anchor, recovery_recipe, compute, arm, time_left)
        if not passed:
            raise QualityStop("Saved paired tail failed matched holdout")
        if ce_split:
            pair = read(work / f"{arm['run']}_pair.json")
            schedule, _ = control_schedule(recovery_recipe, anchor["step"])
            controls = pair["controls"]
            verified = (pair.get("source"), pair.get("checkpoint"), pair.get("first_control_per_step"))
            if (verified != (anchor["checkpoint"], arm["checkpoint"], True)
                    or controls[:len(original)] != original
                    or verified_control_end(controls, anchor, schedule) != arm["step"]
                    or matched_window(holdout(Path(arm["checkpoint"]).parents[1]), control_reference(controls), arm["step"])
                    != (True, pair["window"])):
                raise QualityStop("Saved paired tail receipt differs from the verified final window")
        elapsed = charged_since(compute, plan["clock"], compute.checkpoint())
        if elapsed > plan["allowance"]:
            raise TrialTimeLimit("Saved paired tail exceeded its time allowance")
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        record(completed, {"source": state["checkpoint"], "checkpoint": plan["checkpoint"], "reason": str(exc)})
        # The next authorized method still uses the original documented failure.
        raise QualityStop(plan["failed_match"]) from exc
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        record(completed, {"source": state["checkpoint"], "checkpoint": plan["checkpoint"], "reason": str(exc)})
        raise QualityStop(plan["failed_match"]) from exc
    rate = arm["net"] * 3600 / (plan["arm_seconds"] + elapsed)
    if switched:
        recipe = {**recipe, "post_stop_recovery_smoothing": 0.}
    if ce_split:
        setup = measured_pack_setup_seconds(Path(request["frozen_pack_directory"]),
                                            anchor["checkpoint"], trial["bounded_cut"]["sha256"])
        if setup > 0:
            recipe = {**recipe, "post_stop_routine_candidate_seconds": plan["arm_seconds"] + setup}
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, request, arm, rate,
                                   calibration_source=anchor["checkpoint"], saved_reference=True, extension_from=plan["start"])


def early_ce_split_plan(root, work, state, deadline, *, now=None, allow_completed=False):
    """Move the recovery switch to the end of cutting after a verified narrow late-switch miss."""
    now = time.time() if now is None else now
    outcome = work / SWITCHED_CE_TAIL_RESULT
    if (deadline is None or now >= deadline
            or not allow_completed and deadline - now < EARLY_CE_SPLIT_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not outcome.is_file() or ((work / EARLY_CE_SPLIT_RESULT).is_file() and not allow_completed)
            or (work / "accepted.json").is_file()):
        return None
    late, terminal = read(work / SWITCHED_CE_TAIL), read(outcome)
    if (not late.get("switch_to_plain") or (terminal.get("source"), terminal.get("checkpoint"))
            != (state["checkpoint"], late["checkpoint"]) or terminal.get("reason") not in {
                "Saved paired tail failed matched holdout", "Comparison time allowance exhausted",
                "Saved paired tail exceeded its time allowance",
            }):
        return None
    fresh = paired_tail_checkpoint_plan(root, work, state, deadline, late["failed_match"], now=now,
                                       switch_to_plain=True, allow_completed=True)
    if fresh is None or any(late[key] != value for key, value in fresh.items() if key != "allowance"):
        return None
    request = read(work / RECOVERED_ANCHOR_PLAN)
    start, end = late["start"], late["end"]
    cut = root / f"{late['run']}_tail_{end}"
    control = root / f"fast_c{request['cycle']:03d}_bounded_switched_ce_control_{start}_{end}"
    endpoint = complete_checkpoint(cut, end)
    settings = read(work / "bounded_settings.json")
    candidate, reference = holdout(cut), holdout(control)
    passed, window = matched_window(candidate, reference, end)
    if (not recovery_window_passes(candidate, end, settings["max_loss"], settings["min_top1"])
            or passed or len(window) != 3 or sum(row["passed"] for row in window) != 2
            or not all(row["ce_gap"] <= .0075 and row["top1_gap"] >= -.005 for row in window)):
        return None
    interval, offset, _ = BOUNDED_SCHEDULE[request["cut_cadence"]]
    last_return = (request["cut_cadence"] - 1) * interval + offset
    switch = RECOVERY_INTERVAL * math.ceil(last_return / RECOVERY_INTERVAL)
    first_recipe = read(Path(late["checkpoint"]).parents[1] / "config.json")
    first_smoothing = first_recipe["aug"]["smoothing"]
    if (first_smoothing != read(Path(request["anchor_checkpoint"]).parents[1] / "config.json")["aug"]["smoothing"]
            or not (Path(late["arm_directory"]) / "calibration.pt").is_file()):
        return None
    recovery_switch = {"offset": switch, "value": 0.}
    recipe = {**settings, "recovery_profile": "early", "bounded_label_smoothing": first_smoothing,
              "recovery_smoothing_switch": recovery_switch}
    schedule, _ = control_schedule(recipe, request["anchor_step"])
    return {**request, **schedule, "bounded_label_smoothing": first_smoothing, "recovery_smoothing_switch": recovery_switch,
            "late_switch_checkpoint": str(endpoint.resolve()), "late_switch_window": window,
            "frozen_pack_directory": late["arm_directory"]}


def intermediate_ce_split_plan(root, work, state, deadline, *, now=None, allow_completed=False):
    """Use a middle objective after full-dose plain CE narrowly misses absolute top-1."""
    now = time.time() if now is None else now
    outcome = work / EARLY_CE_SPLIT_RESULT
    if (deadline is None or now >= deadline
            or not allow_completed and deadline - now < EARLY_CE_SPLIT_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not outcome.is_file() or (work / INTERMEDIATE_CE_SPLIT_RESULT).is_file() and not allow_completed):
        return None
    terminal = read(outcome)
    if (terminal["source"], terminal["reason"]) != (state["checkpoint"], "Earlier CE switch failed: absolute holdout"):
        return None
    early = read(work / EARLY_CE_SPLIT_PLAN)
    if early_ce_split_plan(root, work, state, deadline, now=now, allow_completed=True) != early:
        return None
    arm = read(work / "bounded_split_early_ce_curvature/arm.json")
    dose, cadence = early["dose"], early["cut_cadence"]
    interval = BOUNDED_SCHEDULE[cadence][0]
    initial = read(Path(early["frozen_pack_directory"]) / "calibration.json")
    run_name = f"fast_c{early['cycle']:03d}_deadline_bounded_split_early_ce_curvature"
    end = arm["step"]
    if ((arm["source"], arm["run"], arm["mode"], arm["target"], arm["budget_per_cut"], arm["cut_cadence"],
         arm.get("recovery_smoothing_switch"), arm["bounded_cut"].get("sha256"), arm["checkpoint"]) != (
            early["anchor_checkpoint"], run_name, "curvature", dose["target"], dose["budget"], cadence,
            early["recovery_smoothing_switch"], initial["sha256"], None)
            or not early["anchor_step"] + 1750 <= end <= early["control_end"]
            or [cut["step"] for cut in arm["cuts"]] != list(range(early["anchor_step"], early["anchor_step"] + cadence * interval, interval))
            or not retains_cut_dose(arm["cuts"], dose["target"], cadence, 1.)
            or not carried_cuts_fit_budget(arm["cuts"], dose["budget"], dose["target"], dose["risk_cap"])):
        return None
    run = root / run_name
    checkpoint = complete_checkpoint(run, end)
    settings = read(work / "bounded_settings.json")
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, end))
    history = holdout(run)
    steps = range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL)
    floor = settings["min_top1"]
    if (net < early["minimum_net"] or not all(s in history and 0 < history[s]["loss"] <= settings["max_loss"] - .02
                                              and floor - .003 <= history[s]["top1"] <= 1. for s in steps)
            or not any(history[s]["top1"] < floor for s in steps)):
        return None
    switch = {**early["recovery_smoothing_switch"], "value": early["bounded_label_smoothing"] / 2}
    recipe = {**settings, "recovery_profile": "early", "bounded_label_smoothing": early["bounded_label_smoothing"],
              "recovery_smoothing_switch": switch}
    schedule, _ = control_schedule(recipe, early["anchor_step"])
    return {**early, **schedule, "recovery_smoothing_switch": switch, "failed_plain_checkpoint": str(checkpoint.resolve()),
            "failed_plain_top1": [history[s]["top1"] for s in steps]}


def run_early_ce_split(root, work, state, settings, compute, cycle_clock, request, *, intermediate=False):
    name = "intermediate_ce" if intermediate else "early_ce"
    label = "Intermediate CE switch" if intermediate else "Earlier CE switch"
    result = work / (INTERMEDIATE_CE_SPLIT_RESULT if intermediate else EARLY_CE_SPLIT_RESULT)
    if result.is_file():
        raise QualityStop(read(result)["reason"])
    propose = intermediate_ce_split_plan if intermediate else early_ce_split_plan
    if propose(root, work, state, compute.deadline) != request:
        raise QualityStop(f"{label} differs from the verified trial evidence")
    anchor = {**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]}
    recipe = {**settings, "cut_cadence": request["cut_cadence"],
              "defrost_ratio": state["deadline_policy"].get("defrost_ratio", DEFROST), "recovery_profile": "early",
              "bounded_label_smoothing": request["bounded_label_smoothing"],
              "recovery_smoothing_switch": request["recovery_smoothing_switch"],
              "recovery_ceiling_updates": request["control_end"] - anchor["step"],
              "stop_infeasible_recovery": request.get("stop_infeasible_recovery", False)}
    if control_schedule(recipe, anchor["step"])[0]["control_schedule"] != request["control_schedule"]:
        raise QualityStop(f"{label} changed the matched-control schedule")
    pruning_config = Path(state["checkpoint"]).parents[1] / "config.json"
    directory = work / f"bounded_split_{name}_curvature"
    try:
        frozen = Path(request["frozen_pack_directory"])
        pack = prepare_pack(root, frozen, anchor["checkpoint"], request["dose"], compute, lambda: 0., block=True,
                            curvature=True, pruning_config=pruning_config)
        arm, rate = run_full_split_trial(root, work, anchor, recipe, compute, request, directory, EARLY_CE_SPLIT_SECONDS,
                                        pruning_config=pruning_config, frozen_pack=pack)
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        message = f"{label} failed: {exc}"
        record(result, {"source": state["checkpoint"], "reason": message})
        raise QualityStop(message) from exc
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, request, arm, rate,
                                   calibration_source=anchor["checkpoint"])


def trimmed_ce_split_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    """Drop the expensive final cut and retain more net removals by reducing returns."""
    now = time.time() if now is None else now
    result = work / CE_SPLIT_TAIL_RESULT
    if (reason != "Earlier CE switch failed: matched holdout" or deadline is None
            or deadline - now < TRIMMED_CE_SPLIT_SECONDS + CHECKPOINT_GRACE_SECONDS
            or ((work / TRIMMED_CE_SPLIT_RESULT).is_file() and not allow_completed) or not result.is_file()):
        return None
    frozen, terminal = read(work / CE_SPLIT_TAIL_PLAN), read(result)
    if ((terminal["source"], terminal["checkpoint"]) != (state["checkpoint"], frozen["checkpoint"])
            or terminal["reason"] not in {"Saved split continuation failed the absolute holdout gate",
                                           "Saved paired tail failed matched holdout"}):
        return None
    tail = paired_tail_checkpoint_plan(root, work, state, deadline, reason, now=frozen["admitted_at"], allow_completed=True)
    if tail is None or any(frozen[key] != value for key, value in tail.items() if key != "allowance"):
        return None
    early = read(work / EARLY_CE_SPLIT_PLAN)
    directory = Path(tail["arm_directory"])
    arm, phase = read(directory / "arm.json"), read(directory / "phase_clock.json")
    dose, cadence = early["dose"], early["cut_cadence"]
    spends = [cut["pos_sum"] for cut in arm["cuts"]]
    if (cadence != SPLIT_CADENCE or len(spends) != cadence or spends[-1] != max(spends)
            or spends[-1] < 1.10 * dose["budget"]):
        return None
    cadence, ratio = TRIMMED_SPLIT_CADENCE, TRIMMED_DEFROST
    target = dose["target"]
    net = cadence * (target - round(ratio * target))
    cutoff = early["anchor_step"] + 2250
    history = holdout(root / tail["run"])
    if net < max(early["minimum_net"], tail["net"]) or cutoff > tail["start"] or cutoff not in history:
        return None
    pack = Path(early["frozen_pack_directory"])
    setup = measured_pack_setup_seconds(pack, arm["source"], arm["bounded_cut"]["sha256"])
    paid = history[cutoff]["t"] - phase["wall_start"] + arm["finished_at"] - history[tail["start"]]["t"]
    remaining = state["live_weights"] - read(work / "bounded_settings.json")["prunable_weights"] // 20
    required = remaining * 3600 / (deadline - now - TRIMMED_CE_SPLIT_SECONDS)
    if not 0 < setup < math.inf or not 0 < paid < TRIMMED_CE_SPLIT_SECONDS or net * 3600 < required * (paid + setup):
        return None
    return {**early, "cut_cadence": cadence, "defrost_ratio": ratio, "minimum_net": net, "control_end": cutoff,
            "calibration_seconds": setup, "reference_checkpoint": tail["reference_checkpoint"], "failed_match": reason}


def run_trimmed_ce_split(root, work, state, settings, compute, cycle_clock, request):
    result = work / TRIMMED_CE_SPLIT_RESULT
    if result.is_file():
        raise QualityStop(read(result)["reason"])
    if trimmed_ce_split_plan(root, work, state, compute.deadline, request["failed_match"]) != request:
        raise QualityStop("Trimmed split no longer matches the verified cuts, control or pace")
    anchor = {**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]}
    recipe = {**settings, "cut_cadence": request["cut_cadence"], "defrost_ratio": request["defrost_ratio"],
              "recovery_profile": "early", "bounded_label_smoothing": request["bounded_label_smoothing"],
              "recovery_smoothing_switch": request["recovery_smoothing_switch"],
              "recovery_ceiling_updates": request["control_end"] - anchor["step"]}
    schedule, suffix = control_schedule(recipe, anchor["step"])
    control = [row for row in read(work / f"bounded_controls{suffix}.json") if row["checkpoint"] == request["reference_checkpoint"]]
    if (schedule.get("control_schedule") != request["control_schedule"] or len(control) != 1
            or (verified_control_end(control, anchor, schedule) or 0) < request["control_end"]):
        raise QualityStop("Trimmed split lacks its verified no-cut control")
    pruning_config = Path(state["checkpoint"]).parents[1] / "config.json"
    directory = work / "bounded_split_trimmed_ce_curvature"
    try:
        pack = prepare_pack(root, Path(request["frozen_pack_directory"]), anchor["checkpoint"], request["dose"],
                            compute, lambda: 0., block=True, curvature=True, pruning_config=pruning_config)
        arm, rate = run_full_split_trial(root, work, anchor, recipe, compute, request, directory, TRIMMED_CE_SPLIT_SECONDS,
                                        frozen_pack=pack, existing_only=True, calibration_seconds=request["calibration_seconds"])
        if (arm["net"] != request["minimum_net"]
                or not retains_cut_dose(arm["cuts"], request["dose"]["target"], request["cut_cadence"], 1.)):
            raise QualityStop("Trimmed split did not deliver the full planned cuts and returns")
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        message = f"Trimmed split failed: {exc}"
        record(result, {"source": state["checkpoint"], "reason": message})
        raise QualityStop(message) from exc
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, request, arm, rate,
                                   calibration_source=anchor["checkpoint"], saved_reference=True)


def trimmed_stabilization_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    """Keep a matched fifteen-cut mask after a single near-threshold absolute accuracy miss."""
    now = time.time() if now is None else now
    result = work / TRIMMED_CE_SPLIT_RESULT
    if (reason != "Trimmed split failed: absolute holdout" or deadline is None or now >= deadline
            or not result.is_file() or ((work / TRIMMED_STABILIZATION_RESULT).is_file() and not allow_completed)
            or (work / "accepted.json").is_file()):
        return None
    terminal, base = read(result), read(work / TRIMMED_CE_SPLIT_PLAN)
    if (terminal["source"], terminal["reason"]) != (state["checkpoint"], reason):
        return None
    directory = work / "bounded_split_trimmed_ce_curvature"
    phase = read(directory / "phase_clock.json")["wall_start"]
    if trimmed_ce_split_plan(root, work, state, deadline, base.get("failed_match"), now=phase, allow_completed=True) != base:
        return None
    arm = read(directory / "arm.json")
    start = base["control_end"]
    expected_run = f"fast_c{base['cycle']:03d}_deadline_{directory.name}"
    if ((arm["source"], arm["run"], arm["step"], arm["checkpoint"], arm["cut_cadence"], arm["defrost_ratio"]) != (
            base["anchor_checkpoint"], expected_run, start, None, base["cut_cadence"], base["defrost_ratio"])
            or not retains_cut_dose(arm["cuts"], base["dose"]["target"], base["cut_cadence"], 1.)):
        return None
    run = root / expected_run
    candidate, checkpoint = holdout(run), complete_checkpoint(run, start)
    decision = terminal_recovery(run, start)
    if decision.get("top1_fails") is not True or decision.get("loss_fails") is not False:
        return None
    settings = read(work / "bounded_settings.json")
    num_weights = settings["prunable_weights"]
    if state["live_weights"] - round(num_weights / compression(run, start)) != base["minimum_net"]:
        return None
    anchor = {**state, "checkpoint": base["anchor_checkpoint"], "step": base["anchor_step"]}
    recipe = {**settings, "recovery_profile": "early", "bounded_label_smoothing": base["bounded_label_smoothing"],
              "recovery_smoothing_switch": base["recovery_smoothing_switch"]}
    schedule, suffix = control_schedule(recipe, anchor["step"])
    controls = read(work / f"bounded_controls{suffix}.json")
    if (schedule.get("control_schedule") != base["control_schedule"] or len(controls) != 1
            or controls[0]["checkpoint"] != base["reference_checkpoint"]):
        return None
    control_start = verified_control_end(controls, anchor, schedule)
    passed, window = matched_window(candidate, control_reference(controls), start)
    if not passed or not window or control_start != start + RECOVERY_INTERVAL:
        return None
    scores = [candidate[row["step"]]["top1"] for row in window]
    floor = settings["min_top1"]
    if not (floor - .002 <= min(scores) < floor and sum(score < floor for score in scores) == 1):
        return None
    candidate_seconds = full_reference_duration(work, anchor, recipe, 1000, segments=controls)
    control_seconds = full_reference_duration(work, anchor, recipe, 750, segments=controls)
    if candidate_seconds is None or control_seconds is None:
        return None
    required = (state["live_weights"] - num_weights // 20) * 3600 / (deadline - now)
    allowance = saved_reference_allowance(net=base["minimum_net"], required=max(required, base["minimum_arm_rate"]),
                                          reference_seconds=candidate_seconds + control_seconds,
                                          occupied_left=SWITCHED_CE_TAIL_SECONDS, remaining=deadline - now)
    if allowance is None:
        return None
    initial_seconds = (Path(checkpoint) / "meta.json").stat().st_mtime - phase
    if not 0 < initial_seconds < TRIMMED_CE_SPLIT_SECONDS:
        return None
    return {"source": state["checkpoint"], "checkpoint": str(checkpoint), "start": start, "control_start": control_start,
            "end": control_start + 750, "smoothing": .02, "minimum_net": base["minimum_net"], "allowance": allowance,
            "initial_seconds": initial_seconds, "failed_match": reason, "original_window": window}


def run_trimmed_stabilization(root, work, state, settings, compute, cycle_clock, plan):
    path, result = work / TRIMMED_STABILIZATION_PLAN, work / TRIMMED_STABILIZATION_RESULT
    if result.is_file():
        raise QualityStop(read(result)["reason"])
    now = plan.get("admitted_at", time.time())
    fresh = trimmed_stabilization_plan(root, work, state, compute.deadline, plan["failed_match"], now=now)
    if fresh is None or any(plan[key] != value for key, value in fresh.items() if key != "allowance"):
        raise QualityStop("Trimmed stabilization no longer matches the complete masks and paired holdouts")
    if "clock" not in plan:
        plan = {**plan, "clock": meter_stamp(compute, compute.checkpoint()), "admitted_at": now}
        record(path, plan)

    def time_left():
        remaining = compute.checkpoint()
        available = min(plan["allowance"] - charged_since(compute, plan["clock"], remaining), remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Trimmed stabilization reached its time allowance")
        return available

    base = read(work / TRIMMED_CE_SPLIT_PLAN)
    anchor = {**state, "checkpoint": base["anchor_checkpoint"], "step": base["anchor_step"]}
    recipe = {**settings, "recovery_profile": "early", "bounded_label_smoothing": base["bounded_label_smoothing"],
              "recovery_smoothing_switch": base["recovery_smoothing_switch"]}
    stable = {**recipe, "bounded_label_smoothing": 0.,
              "recovery_smoothing_switch": {"offset": plan["control_start"] - anchor["step"], "value": plan["smoothing"]}}
    trial = read(work / "bounded_split_trimmed_ce_curvature/arm.json")
    trial = {**trial, "checkpoint": plan["checkpoint"]}
    try:
        arm = continue_saved_split(root, anchor, stable, compute, trial, plan["end"], plan["minimum_net"], time_left)
        source = Path(base["reference_checkpoint"])
        lr, step_lr = profile_lr(stable, anchor["step"])
        options = {"step_lr": step_lr, "timeout": time_left, "eval_relative": True, "label_smoothing": 0.,
                   **recovery_smoothing_switch(stable, anchor["step"])}
        control = train(f"fast_c{base['cycle']:03d}_bounded_trimmed_stabilization_control_{plan['end']}", root,
                        source, None, plan["control_start"], plan["end"] - plan["control_start"], lr=lr,
                        before_launch=lambda: check_launch(root, compute, 0), training_options=options)
        if not same_checkpoint_masks(source, control) or arm["net"] != plan["minimum_net"]:
            raise QualityStop("Trimmed stabilization changed one of the masks")
        passed, window = matched_window(holdout(Path(arm["checkpoint"]).parents[1]), holdout(control.parents[1]), plan["end"])
        record(work / f"{arm['run']}_pair.json", {"candidate": arm["checkpoint"], "control": str(control),
                                                "source": plan["checkpoint"], "reference_source": str(source),
                                                "smoothing": plan["smoothing"], "window": window, "passed": passed})
        if not passed:
            raise QualityStop("matched holdout")
        used = charged_since(compute, plan["clock"], compute.checkpoint())
        if used > plan["allowance"]:
            raise TrialTimeLimit("Trimmed stabilization exceeded its time allowance")
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        message = f"Trimmed stabilization failed: {exc}"
        record(result, {"source": state["checkpoint"], "reason": message})
        raise QualityStop(message) from exc
    rate = arm["net"] * 3600 / (plan["initial_seconds"] + base["calibration_seconds"] + used)
    recipe = {**recipe, "post_stop_recovery_smoothing": plan["smoothing"]}
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, base, arm, rate,
                                   calibration_source=anchor["checkpoint"], saved_reference=True, extension_from=plan["start"])


def refreshable_trimmed_window(window):
    return (len(window) == 3 and not all(row["passed"] for row in window) and any(row["passed"] for row in window)
            and all(row["ce_gap"] <= .00575 and row["top1_gap"] >= -.005 for row in window)
            and (window[-1]["passed"] or window[-1]["ce_gap"] <= .00525))


def trimmed_refresh_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    now = time.time() if now is None else now
    if (reason not in TRIMMED_STABILIZATION_MATCH_FAILURES or deadline is None
            or deadline - now < SWITCHED_CE_TAIL_SECONDS + CHECKPOINT_GRACE_SECONDS
            or ((work / TRIMMED_REFRESH_RESULT).is_file() and not allow_completed) or (work / "accepted.json").is_file()):
        return None
    failure = read(work / TRIMMED_STABILIZATION_RESULT)
    prior = read(work / TRIMMED_STABILIZATION_PLAN)
    if (failure["source"], failure["reason"]) != (state["checkpoint"], reason):
        return None
    verified = trimmed_stabilization_plan(root, work, state, deadline, prior["failed_match"],
                                         now=prior["admitted_at"], allow_completed=True)
    if verified is None or any(prior[key] != value for key, value in verified.items() if key != "allowance"):
        return None
    start = prior["end"]
    cut_run = root / f"{Path(prior['checkpoint']).parents[1].name}_tail_{start}"
    no_cut_run = root / f"fast_c{state['cycle']+1:03d}_bounded_trimmed_stabilization_control_{start}"
    cut = complete_checkpoint(cut_run, start)
    no_cut = complete_checkpoint(no_cut_run, start)
    saved = read(work / f"{cut_run.name}_pair.json")
    _, window = matched_window(holdout(cut_run), holdout(no_cut_run), start)
    settings = read(work / "bounded_settings.json")
    if ((saved["candidate"], saved["control"], saved["smoothing"], saved["passed"], saved["window"])
            != (str(cut), str(no_cut), prior["smoothing"], False, window)
            or not refreshable_trimmed_window(window)
            or not recovery_window_passes(holdout(cut_run), start, settings["max_loss"], settings["min_top1"])):
        return None
    return {"source": state["checkpoint"], "failed_match": reason, "candidate": str(cut), "control": str(no_cut),
            "start": start, "end": start + 3 * RECOVERY_INTERVAL, "minimum_net": prior["minimum_net"],
            "allowance": SWITCHED_CE_TAIL_SECONDS,
            "smoothing": prior["smoothing"], "parent_cut_step": prior["start"]}


def trimmed_head_recovery_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    """Try a faster supervised classifier update when full-model recovery misses only paired loss."""
    now = time.time() if now is None else now
    if (reason not in {"Trimmed refresh failed: matched holdout", "Trimmed refresh failed: Trimmed refresh failed matched holdout"}
            or deadline is None or deadline - now < SWITCHED_CE_TAIL_SECONDS + CHECKPOINT_GRACE_SECONDS
            or ((work / TRIMMED_HEAD_RESULT).is_file() and not allow_completed) or (work / "accepted.json").is_file()):
        return None
    terminal, previous = read(work / TRIMMED_REFRESH_RESULT), read(work / TRIMMED_REFRESH_PLAN)
    if (terminal["source"], terminal["reason"]) != (state["checkpoint"], reason):
        return None
    verified = trimmed_refresh_plan(root, work, state, deadline, previous["failed_match"],
                                    now=previous["admitted_at"], allow_completed=True)
    if verified is None or any(previous[key] != value for key, value in verified.items()):
        return None
    start = previous["end"]
    cut_run = root / f"{Path(previous['candidate']).parents[1].name}_refresh_{start}"
    control_run = root / f"{Path(previous['control']).parents[1].name}_refresh_{start}"
    candidate, control = complete_checkpoint(cut_run, start), complete_checkpoint(control_run, start)
    candidate_scores = holdout(cut_run)
    passed, window = matched_window(candidate_scores, holdout(control_run), start)
    pair = read(work / f"{cut_run.name}_pair.json")
    settings = read(work / "bounded_settings.json")
    if ((pair["candidate"], pair["control"], pair["passed"], pair["window"]) != (str(candidate), str(control), False, window)
            or passed or len(window) != 3 or any(row["top1_gap"] < -.005 or row["ce_gap"] > .01 for row in window)
            or not recovery_window_passes(candidate_scores, start, settings["max_loss"], settings["min_top1"])
            or state["live_weights"] - round(settings["prunable_weights"] / compression(cut_run, start)) != previous["minimum_net"]):
        return None
    return {"source": state["checkpoint"], "failed_match": reason, "candidate": str(candidate), "control": str(control),
            "start": start, "end": start + 3 * RECOVERY_INTERVAL, "minimum_net": previous["minimum_net"],
            "allowance": SWITCHED_CE_TAIL_SECONDS, "smoothing": 0., "learning_rate": 4 * settings["extension_lr"],
            "parent_cut_step": previous["parent_cut_step"]}


def trimmed_early_head_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    """Use fast head recovery from the earlier checkpoint pair that still matched loss."""
    now = time.time() if now is None else now
    if (reason != "Classifier-only recovery failed: matched holdout" or deadline is None
            or deadline - now < SWITCHED_CE_TAIL_SECONDS + CHECKPOINT_GRACE_SECONDS
            or ((work / TRIMMED_EARLY_HEAD_RESULT).is_file() and not allow_completed) or (work / "accepted.json").is_file()):
        return None
    failure, last = read(work / TRIMMED_HEAD_RESULT), read(work / TRIMMED_HEAD_PLAN)
    if (failure["source"], failure["reason"]) != (state["checkpoint"], reason):
        return None
    head = trimmed_head_recovery_plan(root, work, state, deadline, last["failed_match"],
                                      now=last["admitted_at"], allow_completed=True)
    if head is None or any(last[key] != value for key, value in head.items()):
        return None
    base = read(work / TRIMMED_CE_SPLIT_PLAN)
    original = read(work / TRIMMED_STABILIZATION_PLAN)
    cut_path, control_path = Path(original["checkpoint"]), Path(base["reference_checkpoint"])
    cut_run, control_run = cut_path.parents[1], control_path.parents[1]
    start, switch = original["start"], original["control_start"]
    if (switch != start + RECOVERY_INTERVAL or complete_checkpoint(cut_run, start) != cut_path
            or complete_checkpoint(control_run, switch) != control_path or original["minimum_net"] != head["minimum_net"]):
        return None
    bridge_run = root / f"{cut_run.name}_tail_{original['end']}"
    bridge, control = holdout(bridge_run).get(switch), holdout(control_run).get(switch)
    settings = read(work / "bounded_settings.json")
    if not bridge or not control or not recovered(bridge, control) or bridge["top1"] < settings["min_top1"]:
        return None
    return {"source": state["checkpoint"], "failed_match": reason, "candidate": str(cut_path), "control": str(control_path),
            "start": start, "control_start": switch, "end": switch + 3 * RECOVERY_INTERVAL,
            "minimum_net": original["minimum_net"], "allowance": SWITCHED_CE_TAIL_SECONDS, "smoothing": 0.,
            "learning_rate": head["learning_rate"], "bridge_lr": settings["extension_lr"], "parent_cut_step": start}


def run_trimmed_recovery_pair(root, work, state, settings, compute, cycle_clock, plan, *, variant="refresh"):
    routes = {
        "refresh": (TRIMMED_REFRESH_PLAN, TRIMMED_REFRESH_RESULT, trimmed_refresh_plan, "refresh", "Trimmed refresh"),
        "head": (TRIMMED_HEAD_PLAN, TRIMMED_HEAD_RESULT, trimmed_head_recovery_plan, "head_recovery", "Classifier-only recovery"),
        "early_head": (TRIMMED_EARLY_HEAD_PLAN, TRIMMED_EARLY_HEAD_RESULT, trimmed_early_head_plan,
                       "early_head", "Early classifier-only recovery"),
        "row_affine": (ROW_AFFINE_RECOVERY_PLAN, ROW_AFFINE_RECOVERY_RESULT, row_affine_recovery_plan,
                       "row_affine", "Row-capped affine recovery"),
        "row_full": (ROW_FULL_RECOVERY_PLAN, ROW_FULL_RECOVERY_RESULT, row_full_recovery_plan,
                     "row_full_recovery", "Row-capped full-model recovery"),
        "row_low": (ROW_LOW_RECOVERY_PLAN, ROW_LOW_RECOVERY_RESULT, row_low_recovery_plan,
                    "row_low_recovery", "Row-capped lower-LR recovery"),
    }
    plan_name, result_name, propose, name, label = routes[variant]
    path, result = work / plan_name, work / result_name
    head_only = variant in {"head", "early_head", "row_affine"}
    full_model_row = variant in {"row_full", "row_low"}
    if result.is_file():
        raise QualityStop(read(result)["reason"])
    now = plan.get("admitted_at", time.time())
    verified = propose(root, work, state, compute.deadline, plan["failed_match"], now=now)
    if verified is None or any(plan[key] != value for key, value in verified.items()):
        raise QualityStop(f"{label} no longer matches the complete masks and paired holdouts")
    if "clock" not in plan:
        plan = {**plan, "clock": meter_stamp(compute, compute.checkpoint()), "admitted_at": now}
        record(path, plan)

    def time_left():
        remaining = compute.checkpoint()
        available = min(plan["allowance"] - charged_since(compute, plan["clock"], remaining), remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Time allowance reached")
        return available

    start, end = plan["start"], plan["end"]

    def advance(source, start, *, bridge_end=None, candidate=False):
        parent = Path(source)
        run = parent.parents[1]
        options = {"timeout": time_left, "eval_relative": True, "label_smoothing": plan["smoothing"],
                   "head_only": head_only and bridge_end is None}
        if variant == "row_affine":
            options["recovery_affine"] = True
        if variant == "row_low" and candidate and end - start >= RECOVERY_LOOKAHEAD:
            options["gate"] = RecoveryGate(end - start, settings["max_loss"], settings["min_top1"],
                                           end - start, stop_infeasible=True)
        lr = plan.get("learning_rate", settings["extension_lr"])
        if bridge_end is not None and (head_only or lr != plan["bridge_lr"]):
            options["head_only_after" if head_only else "fixed_mask_lr_rise"] = bridge_end, lr
            lr = plan["bridge_lr"]
        try:
            checkpoint = train(f"{run.name}_{name}_{end}", root, parent, None, start, end - start,
                               lr=lr, before_launch=lambda: check_launch(root, compute, 0), training_options=options)
        except RuntimeError as exc:
            if full_model_row and str(exc).endswith(": safety stop recorded"):
                raise QualityStop("absolute recovery or net count") from exc
            raise
        if variant == "row_low" and candidate and checkpoint.name != f"step_{end:08d}":
            raise QualityStop("absolute recovery or net count")
        if not same_checkpoint_masks(parent, checkpoint):
            raise QualityStop("Fixed mask changed")
        if bridge_end is not None and head_only:
            events = complete_metric_lines((checkpoint.parents[1] / "metrics.jsonl").read_bytes())
            switched = next((row for _, row in events if row["kind"] == "classifier_recovery"), {})
            if (switched.get("step"), switched.get("configured_step")) != (bridge_end, bridge_end):
                raise QualityStop("Classifier recovery did not switch at its planned step")
        if full_model_row:
            events = complete_metric_lines((checkpoint.parents[1] / "metrics.jsonl").read_bytes())
            start_high = bridge_end if bridge_end is not None else start
            logged_high = [row for _, row in events if row["kind"] == "train" and row["step"] > start_high]
            if not logged_high or any(not math.isclose(row["lr"], plan["learning_rate"]) for row in logged_high):
                raise QualityStop("Full-model recovery did not record its planned learning rate")
        return checkpoint, holdout(checkpoint.parents[1])

    try:
        control_start = plan.get("control_start", start)
        candidate, scores = advance(plan["candidate"], start, bridge_end=control_start if control_start > start else None,
                                    candidate=True)
        net = state["live_weights"] - round(settings["prunable_weights"] / compression(candidate.parents[1], end))
        minimum = math.ceil(.98 * plan["minimum_net"]) if full_model_row else plan["minimum_net"]
        if (net < minimum or (not full_model_row and net != minimum)
                or not recovery_window_passes(scores, end, settings["max_loss"], settings["min_top1"])):
            raise QualityStop("absolute recovery or net count")
        control, reference = advance(plan["control"], control_start)
        passed, window = matched_window(scores, reference, end)
        record(work / f"{candidate.parents[1].name}_pair.json", {"candidate": str(candidate), "control": str(control),
                                                               "window": window, "passed": passed})
        if not passed:
            raise QualityStop("matched holdout")
        used = charged_since(compute, plan["clock"], compute.checkpoint())
        if used > plan["allowance"]:
            raise TrialTimeLimit("Time allowance exceeded")
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        message = f"{label} failed: {exc}"
        record(result, {"source": state["checkpoint"], "reason": message})
        raise QualityStop(message) from exc
    if variant == "row_affine" or full_model_row:
        if full_model_row:
            split_plan, directory = ROW_MAXIMUM_PANEL_PLAN, "bounded_row_maximum_panel_split_curvature"
        else:
            split_plan, _, directory = row_recovery_source(plan["failed_match"])
        base = read(work / split_plan)
        phase = work / directory
        original = read(phase / "arm.json")
        elapsed = original["finished_at"] - read(phase / "phase_clock.json")["wall_start"]
        elapsed += base.get("row_calibration_seconds", 0.)
    else:
        base = read(work / TRIMMED_CE_SPLIT_PLAN)
        original = read(work / "bounded_split_trimmed_ce_curvature/arm.json")
        prior = read(work / TRIMMED_STABILIZATION_PLAN)
        recovery_started = (plan["admitted_at"] if variant == "early_head"
                            else (Path(plan["control"]) / "meta.json").stat().st_mtime)
        elapsed = prior["initial_seconds"] + base["calibration_seconds"] + recovery_started - prior["admitted_at"]
    rate = net * 3600 / (elapsed + used)
    recovery = {"attempt": original["recovery"]["attempt"], "status": "passed", "step": end,
                "steps": end - start, "checkpoint": str(candidate), "smoothing": plan["smoothing"], "head_only": head_only,
                "run": candidate.parents[1].name, "outcome": {"status": "passed", "offset": end - start, "censored": False}}
    arm = {**original, "checkpoint": str(candidate), "step": end, "run": candidate.parents[1].name,
           "reason": "extension_accepted", "net": net, "recovery": recovery}
    recipe = {**settings, "bounded_label_smoothing": base["bounded_label_smoothing"],
              "recovery_smoothing_switch": base["recovery_smoothing_switch"], "post_stop_recovery_smoothing": plan["smoothing"]}
    if variant == "row_affine":
        recipe["post_stop_recovery_affine"] = True
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, base, arm, rate,
                                   calibration_source=base["anchor_checkpoint"], saved_reference=True, extension_from=plan["parent_cut_step"])


def saved_row_capped_deadline_rejection(work, state):
    result = work / ROW_CAPPED_SPLIT_RESULT
    directory = work / "bounded_row_capped_split_curvature"
    return ((work / ROW_CAPPED_SPLIT_PLAN).is_file() and result.is_file()
            and read(result) == {"source": state["checkpoint"], "reason": ROW_CAPPED_DEADLINE_REJECTION}
            and all((directory / name).is_file() for name in ("arm.json", "calibration.json", "calibration.pt")))


def row_capped_split_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    now = time.time() if now is None else now
    recheck_throughput = saved_row_capped_deadline_rejection(work, state)
    if reason == ROW_CAPPED_DEADLINE_REJECTION and recheck_throughput:
        reason = read(work / ROW_CAPPED_SPLIT_PLAN)["failed_head"]
    if (reason not in {"Early classifier-only recovery failed: matched holdout",
                       "Early classifier-only recovery failed: absolute recovery or net count"}
            or deadline is None or deadline - now < ROW_CAPPED_SPLIT_SECONDS + CHECKPOINT_GRACE_SECONDS
            or ((work / ROW_CAPPED_SPLIT_RESULT).is_file() and not (recheck_throughput or allow_completed))
            or (work / "accepted.json").is_file()):
        return None
    failure, last = read(work / TRIMMED_EARLY_HEAD_RESULT), read(work / TRIMMED_EARLY_HEAD_PLAN)
    if (failure["source"], failure["reason"]) != (state["checkpoint"], reason):
        return None
    early = trimmed_early_head_plan(root, work, state, deadline, last["failed_match"],
                                    now=last["admitted_at"], allow_completed=True)
    if early is None or any(last[key] != value for key, value in early.items()):
        return None
    trimmed = read(work / TRIMMED_CE_SPLIT_PLAN)
    return {**trimmed, "row_cut_fraction": .005, "failed_head": reason}


def row_adaptive_split_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    if (reason != ROW_CAPPED_NET_FAILURE or (work / ROW_ADAPTIVE_SPLIT_RESULT).is_file() and not allow_completed
            or not (work / ROW_CAPPED_SPLIT_RESULT).is_file()):
        return None
    result, base = read(work / ROW_CAPPED_SPLIT_RESULT), read(work / ROW_CAPPED_SPLIT_PLAN)
    if ((result["source"], result["reason"]) != (state["checkpoint"], reason)
            or row_capped_split_plan(root, work, state, deadline, base["failed_head"], now=now, allow_completed=True) != base):
        return None
    directory = work / "bounded_row_capped_split_curvature"
    run = root / f"fast_c{base['cycle']:03d}_deadline_{directory.name}"
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in rows if row["kind"] == "prune"]
    target, cadence = base["dose"]["target"], base["cut_cadence"]
    last = rows[-1] if rows else {}
    if (last.get("kind") != "bounded_net_shortfall" or last["minimum_net"] != base["minimum_net"]
            or not .95 * base["minimum_net"] <= last["maximum_net"] < base["minimum_net"] or len(cuts) != cadence
            or not all(cut["pos_n"] == target for cut in cuts[:-2])
            or not all(cut["pos_limit"] == "budget" and cut["pos_min_target_spend"] > cut["budget_pos"] for cut in cuts[-2:])
            or not row_cut_limits_match(cuts, base)
            or not carried_cuts_fit_budget(cuts, base["dose"]["budget"], target, base["dose"]["risk_cap"])):
        return None
    clock = read(directory / "phase_clock.json")
    receipt = directory / "calibration.json"
    data = read(receipt)
    if (data["source"], data["sha256"], data.get("row_cut_fraction")) != (
        base["anchor_checkpoint"], cuts[0].get("first_mask_sha256"), base["row_cut_fraction"]
    ):
        return None
    seconds = receipt.stat().st_mtime - clock["wall_start"]
    if not 0 < seconds < ROW_CAPPED_SPLIT_SECONDS:
        return None
    return {**base, "row_cut_fraction_max": .02, "failed_row": reason, "frozen_row_pack": str(directory),
            "row_calibration_seconds": seconds, "previous_net_shortfall": base["minimum_net"] - last["maximum_net"]}


def row_carry_split_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    if (reason != ROW_ADAPTIVE_NET_FAILURE or (work / ROW_CARRY_SPLIT_RESULT).is_file() and not allow_completed
            or not (work / ROW_ADAPTIVE_SPLIT_RESULT).is_file()):
        return None
    result, base = read(work / ROW_ADAPTIVE_SPLIT_RESULT), read(work / ROW_ADAPTIVE_SPLIT_PLAN)
    if ((result["source"], result["reason"]) != (state["checkpoint"], reason)
            or row_adaptive_split_plan(root, work, state, deadline, base["failed_row"], now=now, allow_completed=True) != base):
        return None
    run = root / f"fast_c{base['cycle']:03d}_deadline_bounded_row_adaptive_split_curvature"
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in rows if row["kind"] == "prune"]
    dose, cadence = base["dose"], base["cut_cadence"]
    last = rows[-1] if rows else {}
    if (last.get("kind") != "bounded_net_shortfall" or last["minimum_net"] != base["minimum_net"]
            or not .95 * base["minimum_net"] <= last["maximum_net"] < base["minimum_net"] or len(cuts) != cadence
            or not row_cut_limits_match(cuts, base)
            or not carried_cuts_fit_budget(cuts, dose["budget"], dose["target"], dose["risk_cap"])):
        return None
    for slot, cut in enumerate(cuts, 1):
        minimum = cut.get("pos_min_target_spend")
        credit = slot * dose["budget"] - math.fsum(row["pos_sum"] for row in cuts[:slot - 1])
        if (cut["pos_n"] < dose["target"] and cut.get("row_cut_fraction") == base["row_cut_fraction_max"]
                and math.isclose(cut["budget_pos"], 1.5 * dose["budget"])
                and minimum is not None and cut["budget_pos"] < minimum <= min(credit, 2 * dose["budget"])):
            return {**base, "carry_multiplier": 2., "failed_adaptive": reason, "carry_trigger_step": cut["step"],
                    "unused_prefix_credit": credit - cut["budget_pos"]}
    return None


def run_row_capped_split(root, work, state, settings, compute, cycle_clock, request, *, adaptive=False):
    use_credit = "carry_multiplier" in request
    signed_strength = request.get("emphasize_signed_strength", False)
    refresh = request.get("refresh_reconstruction", False)
    limit_compensation = request.get("limit_compensation", False)
    project_compensation = request.get("project_compensation", False)
    repair_recent = request.get("repair_recent_defrost", False)
    localize_compensation = request.get("localize_compensation", False)
    minimum_spend = request.get("minimize_signed_spend", False)
    spend_margin = request.get("signed_spend_margin", 0.)
    prefer_panels = request.get("prefer_agreeing_panels", False)
    maximize_panels = request.get("maximize_agreeing_panels", False)
    panel_baseline = request.get("frozen_panel_baseline")
    activation_residual = request.get("activation_residual")
    live_activation = request.get("live_activation_residual")
    if live_activation:
        result, name = work / ROW_LIVE_ACTIVATION_RESULT, "bounded_row_live_activation_split_curvature"
        expected = row_live_activation_plan(root, work, state, compute.deadline, request["failed_activation"],
                                            allow_completed=True)
    elif activation_residual:
        result, name = work / ROW_ACTIVATION_SPLIT_RESULT, "bounded_row_activation_split_curvature"
        expected = row_activation_split_plan(root, work, state, compute.deadline, request["failed_panel_baseline"],
                                             allow_completed=True)
    elif panel_baseline:
        result, name = work / ROW_PANEL_BASELINE_RESULT, "bounded_row_panel_baseline_split_curvature"
        expected = row_panel_baseline_plan(root, work, state, compute.deadline, request["failed_lower_lr"], allow_completed=True)
    elif maximize_panels:
        result, name = work / ROW_MAXIMUM_PANEL_RESULT, "bounded_row_maximum_panel_split_curvature"
        expected = row_maximum_panel_plan(root, work, state, compute.deadline, request["failed_training_panel"], allow_completed=True)
    elif prefer_panels:
        result, name = work / ROW_TRAINING_PANEL_RESULT, "bounded_row_training_panel_split_curvature"
        expected = row_training_panel_plan(root, work, state, compute.deadline, request["failed_spend_margin"], allow_completed=True)
    elif spend_margin:
        result, name = work / ROW_SPEND_MARGIN_RESULT, "bounded_row_spend_margin_split_curvature"
        expected = row_spend_margin_plan(root, work, state, compute.deadline, request["failed_minimum_spend"], allow_completed=True)
    elif minimum_spend:
        result, name = work / ROW_MINIMUM_SPEND_RESULT, "bounded_row_minimum_spend_split_curvature"
        expected = row_minimum_spend_plan(root, work, state, compute.deadline, request["failed_recent_defrost"], allow_completed=True)
    elif localize_compensation:
        result, name = work / ROW_LOCAL_COMPENSATION_RESULT, "bounded_row_local_compensation_split_curvature"
        expected = row_local_compensation_plan(root, work, state, compute.deadline, request["failed_recent_defrost"],
                                               allow_completed=True)
    elif repair_recent:
        result, name = work / ROW_RECENT_DEFROST_RESULT, "bounded_row_recent_defrost_split_curvature"
        expected = row_recent_defrost_plan(root, work, state, compute.deadline, request["failed_projection"], allow_completed=True)
    elif project_compensation:
        result, name = work / ROW_PROJECTED_SPLIT_RESULT, "bounded_row_projected_split_curvature"
        expected = row_projected_split_plan(root, work, state, compute.deadline, request["failed_compensation"], allow_completed=True)
    elif limit_compensation:
        result, name = work / ROW_COMPENSATION_SPLIT_RESULT, "bounded_row_compensation_split_curvature"
        expected = row_compensation_split_plan(root, work, state, compute.deadline, request["failed_refresh"], allow_completed=True)
    elif refresh:
        result, name = work / ROW_REFRESH_SPLIT_RESULT, "bounded_row_refresh_split_curvature"
        expected = row_refresh_split_plan(root, work, state, compute.deadline, request["failed_strength"], allow_completed=True)
    elif signed_strength:
        result, name = work / ROW_STRENGTH_SPLIT_RESULT, "bounded_row_strength_split_curvature"
        expected = row_strength_split_plan(root, work, state, compute.deadline, request["failed_affine"], allow_completed=True)
    elif use_credit:
        result, name = work / ROW_CARRY_SPLIT_RESULT, "bounded_row_carry_split_curvature"
        expected = row_carry_split_plan(root, work, state, compute.deadline, request["failed_adaptive"], allow_completed=True)
    elif adaptive:
        result, name = work / ROW_ADAPTIVE_SPLIT_RESULT, "bounded_row_adaptive_split_curvature"
        expected = row_adaptive_split_plan(root, work, state, compute.deadline, request["failed_row"], allow_completed=True)
    else:
        result, name = work / ROW_CAPPED_SPLIT_RESULT, "bounded_row_capped_split_curvature"
        expected = row_capped_split_plan(root, work, state, compute.deadline, request["failed_head"])
    directory = work / name
    if result.is_file() and (adaptive or not saved_row_capped_deadline_rejection(work, state)):
        raise QualityStop(read(result)["reason"])
    if expected != request:
        raise QualityStop("Row-capped split no longer matches the verified checkpoint and recovery evidence")
    anchor = {**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]}
    recipe = {**settings, "cut_cadence": request["cut_cadence"], "defrost_ratio": request["defrost_ratio"],
              "recovery_profile": "early", "bounded_label_smoothing": request["bounded_label_smoothing"],
              "recovery_smoothing_switch": request["recovery_smoothing_switch"], "row_cut_fraction": request["row_cut_fraction"],
              "recovery_ceiling_updates": request["control_end"] - anchor["step"]}
    schedule, suffix = control_schedule(recipe, anchor["step"])
    controls = read(work / f"bounded_controls{suffix}.json")
    if ((verified_control_end(controls, anchor, schedule) or 0) < request["control_end"]
            or not any(row["checkpoint"] == request["reference_checkpoint"] for row in controls)):
        raise QualityStop("Row-capped split lacks its verified no-cut control")
    pruning_config = Path(state["checkpoint"]).parents[1] / "config.json"
    try:
        options = {}
        if "row_cut_fraction_max" in request:
            recipe["row_cut_fraction_max"] = request["row_cut_fraction_max"]
        if use_credit:
            recipe["carry_multiplier"] = request["carry_multiplier"]
        if signed_strength:
            recipe["emphasize_signed_strength"] = True
            reference = control_reference(controls)
            recipe["paired_holdout"] = [
                {"step": step, "loss": reference[step]["loss"], "top1": reference[step]["top1"]}
                for step in range(anchor["step"] + 1250, request["control_end"] + 1, RECOVERY_INTERVAL)
            ]
        if refresh:
            recipe["refresh_reconstruction"] = True
            recipe["stop_infeasible_recovery"] = True
        if limit_compensation:
            recipe["limit_compensation"] = True
        if project_compensation:
            recipe["project_compensation"] = True
        if repair_recent:
            recipe["repair_recent_defrost"] = True
        if localize_compensation:
            recipe["localize_compensation"] = True
        if minimum_spend:
            recipe["minimize_signed_spend"] = True
        if spend_margin:
            recipe["signed_spend_margin"] = spend_margin
        if prefer_panels:
            recipe["prefer_agreeing_panels"] = True
        if maximize_panels:
            recipe["maximize_agreeing_panels"] = True
        if activation_residual:
            recipe["activation_residual"] = True
        if live_activation:
            recipe["live_activation_residual"] = True
        if request.get("first_cut_only_spend_margin"):
            recipe["first_cut_only_spend_margin"] = True
        if live_activation:
            path = Path(request["frozen_activation_pack"])
            pack = prepare_pack(root, path.parent, anchor["checkpoint"], request["dose"], compute, lambda: 0.,
                                block=True, curvature=True, pruning_config=pruning_config,
                                label_smoothing=request["bounded_label_smoothing"], row_cut_fraction=request["row_cut_fraction"],
                                emphasize_signed_strength=signed_strength, minimize_signed_spend=minimum_spend,
                                signed_spend_margin=spend_margin, activation_residual=True)
            if pack["sha256"] != request["frozen_activation_sha256"]:
                raise QualityStop("Frozen activation calibration digest changed")
            options = {"frozen_pack": pack, "calibration_seconds": request["activation_calibration_seconds"]}
        elif panel_baseline:
            path = Path(panel_baseline)
            pack = prepare_pack(root, path.parent, anchor["checkpoint"], request["dose"], compute, lambda: 0.,
                                block=True, curvature=True, pruning_config=pruning_config,
                                label_smoothing=request["bounded_label_smoothing"], row_cut_fraction=request["row_cut_fraction"],
                                emphasize_signed_strength=signed_strength, minimize_signed_spend=minimum_spend,
                                signed_spend_margin=spend_margin, filename=path.name)
            if pack["sha256"] != request["panel_baseline_sha256"]:
                raise QualityStop("Frozen panel comparator digest changed")
            options = {"frozen_pack": pack, "calibration_seconds": request["panel_baseline_calibration_seconds"]}
        elif adaptive and (refresh or not signed_strength) and not minimum_spend:
            pack = prepare_pack(root, Path(request["frozen_row_pack"]), anchor["checkpoint"], request["dose"], compute,
                                lambda: 0., block=True, curvature=True, pruning_config=pruning_config,
                                label_smoothing=request["bounded_label_smoothing"], row_cut_fraction=request["row_cut_fraction"],
                                emphasize_signed_strength=signed_strength)
            options = {"frozen_pack": pack, "calibration_seconds": request["row_calibration_seconds"]}
        arm, rate = run_full_split_trial(root, work, anchor, recipe, compute, request, directory, ROW_CAPPED_SPLIT_SECONDS,
                                        pruning_config=pruning_config, existing_only=True, retain_faster_full_dose=True, **options)
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        prefix = ("Live activation residual ranking" if live_activation else
                  "Activation residual ranking" if activation_residual else "Frozen signed comparator" if panel_baseline else
                  "Maximum training panel agreement" if maximize_panels else "Training gradient panels" if prefer_panels else
                  "Signed spend margin" if spend_margin else
                  "Minimum signed spend" if minimum_spend else
                  "Local projected reconstruction" if localize_compensation else
                  "Recent-victim defrost" if repair_recent else
                  "Projected reconstruction" if project_compensation else
                  "Signed-limited reconstruction" if limit_compensation else
                  "Fresh-activation reconstruction" if refresh else
                  "Strength-ranked row-capped split" if signed_strength else
                  "Row-capped split with extra carry" if use_credit else
                  "Adaptive row-capped split" if adaptive else "Row-capped split")
        message = f"{prefix} failed: {exc}"
        record(result, {"source": state["checkpoint"], "reason": message,
                        "minimum_arm_rate": request["minimum_arm_rate"]})
        raise QualityStop(message) from exc
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock, request, arm, rate,
                                   calibration_source=anchor["checkpoint"], saved_reference=True)


def row_recovery_source(reason):
    if not isinstance(reason, str):
        return None
    prefix, _, stop = reason.partition(" failed: ")
    if stop not in {"absolute holdout", "matched holdout"}:
        return None
    return {
        "Row-capped split": (ROW_CAPPED_SPLIT_PLAN, ROW_CAPPED_SPLIT_RESULT, "bounded_row_capped_split_curvature"),
        "Adaptive row-capped split": (ROW_ADAPTIVE_SPLIT_PLAN, ROW_ADAPTIVE_SPLIT_RESULT, "bounded_row_adaptive_split_curvature"),
        "Row-capped split with extra carry": (ROW_CARRY_SPLIT_PLAN, ROW_CARRY_SPLIT_RESULT, "bounded_row_carry_split_curvature"),
    }.get(prefix)


def row_affine_recovery_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    """Keep the complete row-capped mask and qualify a different fixed-mask recovery."""
    now = time.time() if now is None else now
    selected = row_recovery_source(reason)
    if (selected is None or deadline is None or deadline - now < ROW_AFFINE_RECOVERY_SECONDS + CHECKPOINT_GRACE_SECONDS
            or ((work / ROW_AFFINE_RECOVERY_RESULT).is_file() and not allow_completed) or (work / "accepted.json").is_file()):
        return None
    split_plan, split_result, directory = selected
    result = work / split_result
    if not result.is_file():
        return None
    failure, base = read(result), read(work / split_plan)
    if (failure["source"], failure["reason"]) != (state["checkpoint"], reason):
        return None
    propose, trigger = {
        ROW_CARRY_SPLIT_PLAN: (row_carry_split_plan, "failed_adaptive"),
        ROW_ADAPTIVE_SPLIT_PLAN: (row_adaptive_split_plan, "failed_row"),
        ROW_CAPPED_SPLIT_PLAN: (row_capped_split_plan, "failed_head"),
    }[split_plan]
    verified = propose(root, work, state, deadline, base[trigger], now=now, allow_completed=True)
    if verified != base:
        return None
    phase = work / directory
    pack_dir = Path(base["frozen_row_pack"]) if "frozen_row_pack" in base else phase
    arm, cal = read(phase / "arm.json"), read(pack_dir / "calibration.json")
    source, anchor, cap = base["anchor_checkpoint"], base["anchor_step"], base["row_cut_fraction"]
    dose, cadence, start = base["dose"], base["cut_cadence"], arm["step"]
    expected_run = f"fast_c{base['cycle']:03d}_deadline_{phase.name}"
    control = Path(base["reference_checkpoint"])
    switch = int(control.name.removeprefix("step_"))
    every = BOUNDED_SCHEDULE[cadence][0]
    cut = arm["bounded_cut"]
    if (not anchor + 1750 <= start <= base["control_end"] or not 0 < switch - start <= 750
            or (arm["source"], arm["run"], arm["budget_per_cut"], arm["target"], arm["defrost_ratio"])
            != (source, expected_run, dose["budget"], dose["target"], base["defrost_ratio"])
            or (cal["source"], cal["sha256"], cal.get("row_cut_fraction")) != (source, cut["sha256"], cap)
            or (cut.get("row_cut_fraction"), cut["risk_cap"], cut.get("budget_carry")) != (cap, dose["risk_cap"], True)
            or [r["step"] for r in arm["cuts"]] != list(range(anchor, anchor + cadence * every, every))
            or cut.get("row_cut_fraction_max") != base.get("row_cut_fraction_max")
            or cut.get("carry_multiplier") != base.get("carry_multiplier")
            or not row_cut_limits_match(arm["cuts"], cut)
            or not retains_cut_dose(arm["cuts"], dose["target"], cadence, 1.)
            or not carried_cuts_fit_budget(arm["cuts"], dose["budget"], dose["target"], dose["risk_cap"],
                                          carry_multiplier=base.get("carry_multiplier"))
            or (not arm["checkpoint"] and arm["reason"] not in {"integrated_trend_stop", "integrated_plateau", "integrated_ceiling"})):
        return None
    run = root / expected_run
    candidate = complete_checkpoint(run, start)
    if arm["checkpoint"] and candidate.resolve() != Path(arm["checkpoint"]).resolve():
        return None
    settings = read(work / "bounded_settings.json")
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, start))
    scores = holdout(run)
    tail = [scores.get(s, {}) for s in range(start - 2 * RECOVERY_INTERVAL, start + 1, RECOVERY_INTERVAL)]
    if net != base["minimum_net"] or not all(row.get("top1", 0.) >= .83 and row.get("loss", math.inf) <= .70 for row in tail):
        return None
    recipe = {**settings, "recovery_profile": "early", "bounded_label_smoothing": base["bounded_label_smoothing"],
              "recovery_smoothing_switch": base["recovery_smoothing_switch"]}
    schedule, suffix = control_schedule(recipe, anchor)
    segments = read(work / f"bounded_controls{suffix}.json")
    if ((verified_control_end(segments, {**state, "checkpoint": source, "step": anchor}, schedule) or 0) < switch
            or not any(row["end"] == switch and row["checkpoint"] == str(control) for row in segments)):
        return None
    return {"source": state["checkpoint"], "failed_match": reason, "candidate": str(candidate), "control": str(control),
            "start": start, "control_start": switch, "end": switch + 3 * RECOVERY_INTERVAL, "minimum_net": net,
            "allowance": ROW_AFFINE_RECOVERY_SECONDS, "smoothing": 0., "learning_rate": 3e-5,
            "bridge_lr": settings["extension_lr"], "parent_cut_step": start}


def row_strength_split_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    now = time.time() if now is None else now
    result = work / ROW_AFFINE_RECOVERY_RESULT
    if (reason not in {"Row-capped affine recovery failed: absolute recovery or net count",
                       "Row-capped affine recovery failed: matched holdout"}
            or deadline is None or deadline - now < ROW_CAPPED_SPLIT_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not result.is_file() or ((work / ROW_STRENGTH_SPLIT_RESULT).is_file() and not allow_completed)
            or (work / "accepted.json").is_file()):
        return None
    failed, affine = read(result), read(work / ROW_AFFINE_RECOVERY_PLAN)
    if (failed["source"], failed["reason"]) != (state["checkpoint"], reason):
        return None
    verified = row_affine_recovery_plan(root, work, state, deadline, affine["failed_match"],
                                        now=affine["admitted_at"], allow_completed=True)
    if verified is None or any(affine[key] != value for key, value in verified.items()):
        return None
    prior, _, _ = row_recovery_source(affine["failed_match"])
    base = read(work / prior)
    return {**base, "emphasize_signed_strength": True, "failed_affine": reason}


def row_refresh_split_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    result = work / ROW_STRENGTH_SPLIT_RESULT
    if (reason not in {"Strength-ranked row-capped split failed: absolute holdout",
                       "Strength-ranked row-capped split failed: matched holdout"}
            or not result.is_file() or ((work / ROW_REFRESH_SPLIT_RESULT).is_file() and not allow_completed)):
        return None
    failed, base = read(result), read(work / ROW_STRENGTH_SPLIT_PLAN)
    if ((failed["source"], failed["reason"]) != (state["checkpoint"], reason)
            or row_strength_split_plan(root, work, state, deadline, base["failed_affine"], now=now, allow_completed=True) != base):
        return None
    phase = work / "bounded_row_strength_split_curvature"
    if not verified_row_split_net(root, work, state, base, phase, phase):
        return None
    seconds = (phase / "calibration.json").stat().st_mtime - read(phase / "phase_clock.json")["wall_start"]
    if not 0 < seconds < ROW_CAPPED_SPLIT_SECONDS:
        return None
    return {**base, "refresh_reconstruction": True, "failed_strength": reason,
            "frozen_row_pack": str(phase), "row_calibration_seconds": seconds}


def verified_row_split_net(root, work, state, base, phase, pack_dir):
    arm, frozen = read(phase / "arm.json"), read(pack_dir / "calibration.json")
    run = root / f"fast_c{base['cycle']:03d}_deadline_{phase.name}"
    dose, cadence = base["dose"], base["cut_cadence"]
    cut = arm["bounded_cut"]
    if ((arm["source"], arm["run"], arm["target"], arm["budget_per_cut"], cut["sha256"])
            != (base["anchor_checkpoint"], run.name, dose["target"], dose["budget"], frozen["sha256"])
            or not cut.get("emphasize_signed_strength") or not frozen.get("emphasize_signed_strength")
            or cut.get("refresh_reconstruction", False) != base.get("refresh_reconstruction", False)
            or cut.get("limit_compensation", False) != base.get("limit_compensation", False)
            or cut.get("project_compensation", False) != base.get("project_compensation", False)
            or cut.get("repair_recent_defrost", False) != base.get("repair_recent_defrost", False)
            or cut.get("localize_compensation", False) != base.get("localize_compensation", False)
            or cut.get("minimize_signed_spend", False) != base.get("minimize_signed_spend", False)
            or cut.get("signed_spend_margin", 0.) != base.get("signed_spend_margin", 0.)
            or frozen.get("minimize_signed_spend", False) != base.get("minimize_signed_spend", False)
            or frozen.get("signed_spend_margin", 0.) != base.get("signed_spend_margin", 0.)
            or cut.get("prefer_agreeing_panels", False) != base.get("prefer_agreeing_panels", False)
            or frozen.get("prefer_agreeing_panels", False) != base.get("prefer_agreeing_panels", False)
            or cut.get("maximize_agreeing_panels", False) != base.get("maximize_agreeing_panels", False)
            or frozen.get("maximize_agreeing_panels", False) != base.get("maximize_agreeing_panels", False)
            or cut.get("activation_residual", False) != base.get("activation_residual", False)
            or frozen.get("activation_residual", False) != base.get("activation_residual", False)
            or cut.get("first_cut_only_spend_margin", False) != base.get("first_cut_only_spend_margin", False)
            or not row_cut_limits_match(arm["cuts"], cut) or not retains_cut_dose(arm["cuts"], dose["target"], cadence, 1.)
            or not carried_cuts_fit_budget(arm["cuts"], dose["budget"], dose["target"], dose["risk_cap"],
                                          carry_multiplier=base.get("carry_multiplier"),
                                          signed_spend_margin=base.get("signed_spend_margin", 0.),
                                          first_cut_only_spend_margin=base.get("first_cut_only_spend_margin", False))):
        return False
    if not base["anchor_step"] + 1750 <= arm["step"] <= base["control_end"]:
        return False
    checkpoint = complete_checkpoint(run, arm["step"])
    if arm["checkpoint"] and checkpoint.resolve() != Path(arm["checkpoint"]).resolve():
        return False
    settings = read(work / "bounded_settings.json")
    total = settings["prunable_weights"]
    live = round(total / compression(run, arm["step"]))
    if state["live_weights"] - live == base["minimum_net"]:
        return True

    return saved_mask_removals_match(Path(state["checkpoint"]), checkpoint, total, state["live_weights"], live,
                                     base["minimum_net"])


def row_compensation_split_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    result = work / ROW_REFRESH_SPLIT_RESULT
    if (reason not in {"Fresh-activation reconstruction failed: absolute holdout",
                       "Fresh-activation reconstruction failed: matched holdout"}
            or not result.is_file() or ((work / ROW_COMPENSATION_SPLIT_RESULT).is_file() and not allow_completed)):
        return None
    failed, base = read(result), read(work / ROW_REFRESH_SPLIT_PLAN)
    if ((failed["source"], failed["reason"]) != (state["checkpoint"], reason)
            or row_refresh_split_plan(root, work, state, deadline, base["failed_strength"], now=now, allow_completed=True) != base
            or not verified_row_split_net(root, work, state, base, work / "bounded_row_refresh_split_curvature",
                                         Path(base["frozen_row_pack"]))):
        return None
    return {**base, "limit_compensation": True, "failed_refresh": reason}


def row_projected_split_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    result = work / ROW_COMPENSATION_SPLIT_RESULT
    if (reason not in {"Signed-limited reconstruction failed: absolute holdout",
                       "Signed-limited reconstruction failed: matched holdout"}
            or not result.is_file() or ((work / ROW_PROJECTED_SPLIT_RESULT).is_file() and not allow_completed)):
        return None
    failed, base = read(result), read(work / ROW_COMPENSATION_SPLIT_PLAN)
    if ((failed["source"], failed["reason"]) != (state["checkpoint"], reason)
            or row_compensation_split_plan(root, work, state, deadline, base["failed_refresh"], now=now, allow_completed=True) != base
            or not verified_row_split_net(root, work, state, base, work / "bounded_row_compensation_split_curvature",
                                         Path(base["frozen_row_pack"]))):
        return None
    return {**base, "project_compensation": True, "failed_compensation": reason}


def row_recent_defrost_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    result = work / ROW_PROJECTED_SPLIT_RESULT
    if (reason not in {"Projected reconstruction failed: absolute holdout",
                       "Projected reconstruction failed: matched holdout"}
            or not result.is_file() or ((work / ROW_RECENT_DEFROST_RESULT).is_file() and not allow_completed)):
        return None
    failed, base = read(result), read(work / ROW_PROJECTED_SPLIT_PLAN)
    if ((failed["source"], failed["reason"]) != (state["checkpoint"], reason)
            or row_projected_split_plan(root, work, state, deadline, base["failed_compensation"], now=now,
                                        allow_completed=True) != base
            or not verified_row_split_net(root, work, state, base, work / "bounded_row_projected_split_curvature",
                                         Path(base["frozen_row_pack"]))):
        return None
    return {**base, "repair_recent_defrost": True, "failed_projection": reason}


def row_local_compensation_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    result = work / ROW_RECENT_DEFROST_RESULT
    if (reason not in {"Recent-victim defrost failed: absolute holdout", "Recent-victim defrost failed: matched holdout"}
            or not result.is_file() or ((work / ROW_LOCAL_COMPENSATION_RESULT).is_file() and not allow_completed)):
        return None
    failed, base = read(result), read(work / ROW_RECENT_DEFROST_PLAN)
    phase = work / "bounded_row_recent_defrost_split_curvature"
    if ((failed["source"], failed["reason"]) != (state["checkpoint"], reason)
            or row_recent_defrost_plan(root, work, state, deadline, base["failed_projection"], now=now,
                                       allow_completed=True) != base
            or not verified_row_split_net(root, work, state, base, phase, Path(base["frozen_row_pack"]))
            or not any(row["recent_restarted"] > 0 for row in read(phase / "arm.json").get("defrosts", []))):
        return None
    return {**base, "localize_compensation": True, "failed_recent_defrost": reason}


def row_minimum_spend_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    result = work / ROW_RECENT_DEFROST_RESULT
    if (reason != ROW_RECENT_DEFROST_NET_FAILURE or not result.is_file()
            or ((work / ROW_MINIMUM_SPEND_RESULT).is_file() and not allow_completed)):
        return None
    failed, base = read(result), read(work / ROW_RECENT_DEFROST_PLAN)
    if ((failed["source"], failed["reason"]) != (state["checkpoint"], reason)
            or row_recent_defrost_plan(root, work, state, deadline, base["failed_projection"], now=now,
                                       allow_completed=True) != base):
        return None
    run = root / f"fast_c{base['cycle']:03d}_deadline_bounded_row_recent_defrost_split_curvature"
    shortfall = completed_recent_budget_shortfall(base, run, Path(base["frozen_row_pack"]))
    if shortfall is None:
        return None
    cuts, net = shortfall
    dose, cadence = base["dose"], base["cut_cadence"]
    minima = [row.get("pos_min_target_spend") for row in cuts]
    nominal = dose["budget"]
    limit = cadence * nominal
    if (any(type(v) not in (int, float) or not 0 < v <= min(.05, base["carry_multiplier"] * nominal) for v in minima)
            or any(math.fsum(minima[:slot]) > slot * nominal for slot in range(1, cadence + 1))):
        return None
    with_frozen_first = math.fsum([cuts[0]["pos_sum"], *minima[1:]])
    if with_frozen_first <= limit:
        return None
    return {**{k: v for k, v in base.items() if k not in {"frozen_row_pack", "row_calibration_seconds"}},
            "minimize_signed_spend": True, "localize_compensation": True, "failed_recent_defrost": reason,
            "recorded_cheapest_total": math.fsum(minima), "recorded_frozen_first_total": with_frozen_first,
            "recorded_signed_limit": limit, "recorded_net_shortfall": base["minimum_net"] - net}


def completed_recent_budget_shortfall(base, run, pack):
    events = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    last = events[-1] if events else {}
    cuts = [row for row in events if row["kind"] == "prune"]
    returns = [row for row in events if row["kind"] == "defrost"]
    cadence, dose = base["cut_cadence"], base["dose"]
    interval, return_offset, _ = BOUNDED_SCHEDULE[cadence]
    steps = list(range(base["anchor_step"], base["anchor_step"] + interval * cadence, interval))
    target, nominal = dose["target"], dose["budget"]
    net = sum(row["pos_n"] for row in cuts) - sum(row["restored"] for row in returns)
    if (last.get("kind") != "bounded_net_shortfall" or last["minimum_net"] != base["minimum_net"]
            or not .95 * base["minimum_net"] <= net == last["maximum_net"] < base["minimum_net"]
            or [row["step"] for row in cuts] != steps or [row["step"] for row in returns] != [s + return_offset for s in steps]
            or last["step"] != steps[-1] + return_offset or not recent_defrost_matches(returns, cuts, base["defrost_ratio"], return_offset)
            or not any(row["recent_restarted"] > 0 for row in returns)
            or any(row.get("collector_steps") != interval for row in cuts[1:])
            or any(row["pos_n"] < target and row.get("pos_limit") != "budget" for row in cuts)
            or not row_cut_limits_match(cuts, base)
            or not carried_cuts_fit_budget(cuts, nominal, target, dose["risk_cap"], carry_multiplier=base["carry_multiplier"],
                                          signed_spend_margin=base.get("signed_spend_margin", 0.))):
        return None
    cal = read(pack / "calibration.json")
    cfg = read(run / "config.json")
    if ((cal["source"], cfg["init"]["ckpt"], cfg["prune"]["bounded_digest"], cuts[0].get("first_mask_sha256"))
            != (base["anchor_checkpoint"], base["anchor_checkpoint"], cal["sha256"], cal["sha256"])
            or cfg["defrost"].get("repair_recent") is not True
            or cfg["prune"].get("signed_spend_margin", 0.) != base.get("signed_spend_margin", 0.)):
        return None
    complete_checkpoint(run, last["step"])
    return cuts, net


def row_spend_margin_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    result = work / ROW_MINIMUM_SPEND_RESULT
    if (reason != "Minimum signed spend failed: matched holdout" or not result.is_file()
            or ((work / ROW_SPEND_MARGIN_RESULT).is_file() and not allow_completed)):
        return None
    failed, base = read(result), read(work / ROW_MINIMUM_SPEND_PLAN)
    phase = work / "bounded_row_minimum_spend_split_curvature"
    if ((failed["source"], failed["reason"]) != (state["checkpoint"], reason)
            or row_minimum_spend_plan(root, work, state, deadline, base["failed_recent_defrost"], now=now,
                                       allow_completed=True) != base
            or not verified_row_split_net(root, work, state, base, phase, phase)):
        return None
    arm = read(phase / "arm.json")
    results = holdout(root / arm["run"], allow_past_stop=True)
    reference = holdout(Path(base["reference_checkpoint"]).parents[1])
    candidate, control = results.get(arm["step"]), reference.get(arm["step"])
    if not candidate or not control:
        return None
    gap = candidate["loss"] - control["loss"]
    if not (.005 < gap <= .01 and candidate["top1"] >= .835 and candidate["top1"] >= control["top1"] - .005):
        return None
    spends = [row["pos_sum"] for row in arm["cuts"]]
    if any(not math.isclose(cost, row["pos_min_target_spend"], rel_tol=0., abs_tol=1e-14)
           for cost, row in zip(spends, arm["cuts"], strict=True)):
        return None
    nominal = base["dose"]["budget"]
    prefix_margin = min((slot * nominal - math.fsum(spends[:slot])) / slot for slot in range(1, len(spends) + 1))
    individual_margin = min(.05, base["carry_multiplier"] * nominal) - max(spends)
    margin = math.floor(.8 * min(prefix_margin, individual_margin) * 1e8) / 1e8
    if margin <= 0:
        return None
    return {**base, "signed_spend_margin": margin, "failed_minimum_spend": reason,
            "recorded_minimum_spend": math.fsum(spends), "recorded_ce_gap": gap}


def row_training_panel_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    result = work / ROW_SPEND_MARGIN_RESULT
    if (reason not in {"Signed spend margin failed: matched holdout", "Signed spend margin failed: absolute holdout",
                       ROW_SPEND_MARGIN_NET_FAILURE}
            or not result.is_file() or ((work / ROW_TRAINING_PANEL_RESULT).is_file() and not allow_completed)):
        return None
    failed, base = read(result), read(work / ROW_SPEND_MARGIN_PLAN)
    phase = work / "bounded_row_spend_margin_split_curvature"
    if ((failed["source"], failed["reason"]) != (state["checkpoint"], reason)
            or row_spend_margin_plan(root, work, state, deadline, base["failed_minimum_spend"], now=now,
                                      allow_completed=True) != base):
        return None
    if reason == ROW_SPEND_MARGIN_NET_FAILURE:
        run = root / f"fast_c{base['cycle']:03d}_deadline_{phase.name}"
        shortfall = completed_recent_budget_shortfall(base, run, phase)
        if shortfall is None:
            return None
        cuts, net = shortfall
        floor = [row.get("pos_min_target_spend") for row in cuts]
        nominal = base["dose"]["budget"]
        if any(type(cost) not in (int, float) or not 0 < cost <= base["carry_multiplier"] * nominal for cost in floor):
            return None
        # The verified margin plan already proved headroom on the earlier full-dose
        # minimum-spend trajectory. The more expensive rejected trajectory is evidence
        # for removing discretionary spend after calibration, not a budget forecast.
        return {**base, "prefer_agreeing_panels": True, "first_cut_only_spend_margin": True,
                "failed_spend_margin": reason, "spend_margin_net_shortfall": base["minimum_net"] - net,
                "spend_margin_replay_cost": math.fsum(floor)}
    if not verified_row_split_net(root, work, state, base, phase, phase):
        return None
    return {**base, "prefer_agreeing_panels": True, "failed_spend_margin": reason}


def row_maximum_panel_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    result = work / ROW_TRAINING_PANEL_RESULT
    if (reason != ROW_PANEL_SCREEN_FAILURE or not result.is_file()
            or ((work / ROW_MAXIMUM_PANEL_RESULT).is_file() and not allow_completed)):
        return None
    failed, base = read(result), read(work / ROW_TRAINING_PANEL_PLAN)
    if ((failed["source"], failed["reason"]) != (state["checkpoint"], reason)
            or row_training_panel_plan(root, work, state, deadline, base["failed_spend_margin"], now=now,
                                         allow_completed=True) != base):
        return None
    phase = work / "bounded_row_training_panel_split_curvature"
    if not all((phase / name).is_file() for name in ("calibration.pt", "calibration_panel_baseline.pt", "panel_agreement.json")):
        return None
    measured = read(phase / "panel_agreement.json")
    first, control = (read(phase / name) for name in ("calibration.json", "calibration_panel_baseline.json"))
    dose, cadence = base["dose"], base["cut_cadence"]
    identities = ("source", "target", "budget", "risk_cap", "signed_spend_margin", "row_cut_fraction")
    if (measured["target"] != dose["target"] or first["source"] != base["anchor_checkpoint"]
            or any(first.get(key) != control.get(key) for key in identities)
            or not first.get("prefer_agreeing_panels") or first.get("maximize_agreeing_panels") or control.get("prefer_agreeing_panels")
            or first["signed_spend_margin"] != base["signed_spend_margin"]
            or any(row["initial_cut"]["pos_n"] != dose["target"] for row in (first, control))
            or (measured["candidate_agreement"], measured["baseline_agreement"])
            != tuple(row["initial_cut"]["panel_agreement_selected"] for row in (first, control))):
        return None
    gain = measured["candidate_agreement"] - measured["baseline_agreement"]
    if not 0 <= gain < math.ceil(.01 * dose["target"]):
        return None
    minimum_arm = read(work / "bounded_row_minimum_spend_split_curvature" / "arm.json")
    spends = [row["pos_sum"] for row in minimum_arm["cuts"]]
    if len(spends) != cadence:
        return None
    headroom = min(slot * dose["budget"] - math.fsum(spends[:slot]) for slot in range(1, cadence + 1))
    margin = math.floor(.8 * headroom * 1e8) / 1e8
    if not base["signed_spend_margin"] < margin < dose["budget"]:
        return None
    return {**base, "maximize_agreeing_panels": True, "first_cut_only_spend_margin": True,
            "signed_spend_margin": margin, "failed_training_panel": reason, "soft_panel_gain": gain}


def row_full_recovery_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    """Keep the exact cut dose and test a higher LR with all weights trainable behind the fixed mask."""
    now = time.time() if now is None else now
    result = work / ROW_MAXIMUM_PANEL_RESULT
    if (reason not in {"Maximum training panel agreement failed: matched holdout",
                       "Maximum training panel agreement failed: absolute holdout"}
            or deadline is None or deadline - now < ROW_FULL_RECOVERY_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not result.is_file() or ((work / ROW_FULL_RECOVERY_RESULT).is_file() and not allow_completed)
            or (work / "accepted.json").is_file()):
        return None
    failure, base = read(result), read(work / ROW_MAXIMUM_PANEL_PLAN)
    if ((failure["source"], failure["reason"]) != (state["checkpoint"], reason)
            or row_maximum_panel_plan(root, work, state, deadline, base["failed_training_panel"], now=now,
                                      allow_completed=True) != base):
        return None
    phase = work / "bounded_row_maximum_panel_split_curvature"
    if not verified_row_split_net(root, work, state, base, phase, phase):
        return None
    start = read(phase / "arm.json")["step"]
    control = Path(base["reference_checkpoint"])
    switch = int(control.name.removeprefix("step_"))
    if switch - start not in range(0, 3 * RECOVERY_INTERVAL + 1, RECOVERY_INTERVAL):
        return None

    settings = read(work / "bounded_settings.json")
    anchor = {**state, "checkpoint": base["anchor_checkpoint"], "step": base["anchor_step"]}
    recipe = {**settings, "recovery_profile": "early", "bounded_label_smoothing": base["bounded_label_smoothing"],
              "recovery_smoothing_switch": base["recovery_smoothing_switch"]}
    schedule, suffix = control_schedule(recipe, anchor["step"])
    segments = read(work / f"bounded_controls{suffix}.json")
    if ((verified_control_end(segments, anchor, schedule) or 0) < switch
            or not any(row["end"] == switch and row["checkpoint"] == str(control) for row in segments)):
        return None

    run = root / f"fast_c{base['cycle']:03d}_deadline_{phase.name}"
    candidate, reference = holdout(run), holdout(control.parents[1])
    _, window = matched_window(candidate, reference, start)
    if (len(window) != 3 or any(row["ce_gap"] > .015 or row["top1_gap"] < -.01 for row in window)
            or not all(candidate[row["step"]]["loss"] <= .70 and candidate[row["step"]]["top1"] >= .83 for row in window)):
        return None
    return {"source": state["checkpoint"], "failed_match": reason, "candidate": str(complete_checkpoint(run, start)),
            "control": str(control), "start": start, "control_start": switch, "end": switch + 3 * RECOVERY_INTERVAL,
            "minimum_net": base["minimum_net"], "allowance": ROW_FULL_RECOVERY_SECONDS, "smoothing": 0.,
            "learning_rate": 3e-5, "bridge_lr": settings["extension_lr"], "parent_cut_step": start}


def row_low_recovery_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    """Keep the full dose when its matched bridge passes and the LR rise immediately hurts accuracy."""
    now = time.time() if now is None else now
    result = work / ROW_FULL_RECOVERY_RESULT
    if (reason != ROW_FULL_ABSOLUTE_FAILURE or deadline is None or deadline - now < ROW_FULL_RECOVERY_SECONDS
            + CHECKPOINT_GRACE_SECONDS or not result.is_file()
            or ((work / ROW_LOW_RECOVERY_RESULT).is_file() and not allow_completed)
            or (work / "accepted.json").is_file()):
        return None
    failure, prior = read(result), read(work / ROW_FULL_RECOVERY_PLAN)
    if (failure["source"], failure["reason"]) != (state["checkpoint"], reason):
        return None
    verified = row_full_recovery_plan(root, work, state, deadline, prior["failed_match"],
                                      now=prior["admitted_at"], allow_completed=True)
    if verified is None or any(prior[key] != value for key, value in verified.items()):
        return None
    switch, end = prior["control_start"], prior["end"]
    if switch <= prior["start"]:
        return None
    source = Path(prior["candidate"]).parents[1]
    run = root / f"{source.name}_row_full_recovery_{end}"
    control = Path(prior["control"]).parents[1]
    scores = holdout(run, allow_past_stop=True)
    bridge, baseline, first_high = scores.get(switch), holdout(control).get(switch), scores.get(switch + RECOVERY_INTERVAL)
    settings = read(work / "bounded_settings.json")
    if (not bridge or not baseline or not first_high or not recovered(bridge, baseline)
            or not first_high["top1"] < settings["min_top1"] <= bridge["top1"]):
        return None
    updates = complete_metric_lines((run / "metrics.jsonl").read_bytes())
    if not any(row["kind"] == "train" and switch < row["step"] <= switch + RECOVERY_INTERVAL
               and math.isclose(row["lr"], prior["learning_rate"]) for _, row in updates):
        return None
    return {**verified, "failed_match": reason, "learning_rate": verified["bridge_lr"]}


def row_panel_baseline_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    """Test the already-frozen matched-cost ranking after both recovery arms fail."""
    now = time.time() if now is None else now
    result = work / ROW_LOW_RECOVERY_RESULT
    if (reason != ROW_LOW_ABSOLUTE_FAILURE or deadline is None
            or deadline - now < ROW_CAPPED_SPLIT_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not result.is_file() or ((work / ROW_PANEL_BASELINE_RESULT).is_file() and not allow_completed)
            or (work / "accepted.json").is_file()):
        return None
    failure, prior = read(result), read(work / ROW_LOW_RECOVERY_PLAN)
    if (failure["source"], failure["reason"]) != (state["checkpoint"], reason):
        return None
    verified = row_low_recovery_plan(root, work, state, deadline, prior["failed_match"],
                                     now=prior["admitted_at"], allow_completed=True)
    if verified is None or any(prior[key] != value for key, value in verified.items()):
        return None
    base = read(work / ROW_MAXIMUM_PANEL_PLAN)
    phase = work / "bounded_row_maximum_panel_split_curvature"
    path = phase / "calibration_panel_baseline.pt"
    if not path.is_file():
        return None
    selected, control = read(phase / "calibration.json"), read(path.with_suffix(".json"))
    fields = ("source", "target", "budget", "risk_cap", "row_cut_fraction", "signed_spend_margin", "block", "curvature",
              "emphasize_signed_strength", "minimize_signed_spend", "label_smoothing", "pruning_config", "training_images")
    first, comparator, dose = selected["initial_cut"], control["initial_cut"], base["dose"]
    cap = first["budget_pos"]
    if (any(selected.get(key) != control.get(key) for key in fields)
            or (control["source"], control["target"], control["budget"], control["risk_cap"], control["signed_spend_margin"])
            != (base["anchor_checkpoint"], dose["target"], dose["budget"], dose["risk_cap"], base["signed_spend_margin"])
            or not selected.get("maximize_agreeing_panels") or control.get("prefer_agreeing_panels")
            or control.get("maximize_agreeing_panels") or selected["sha256"] == control["sha256"]
            or comparator["budget_pos"] != cap or not 0 < cap <= dose["budget"]
            or any(row["pos_n"] != dose["target"] or not 0 < row["pos_sum"] <= cap for row in (first, comparator))):
        return None
    seconds = measured_pack_setup_seconds(phase, base["anchor_checkpoint"], selected["sha256"])
    if seconds <= 0:
        return None
    return {**base, "failed_lower_lr": reason, "frozen_panel_baseline": str(path),
            "panel_baseline_sha256": control["sha256"], "panel_baseline_calibration_seconds": seconds,
            "prefer_agreeing_panels": False, "maximize_agreeing_panels": False}


def row_activation_split_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    now = time.time() if now is None else now
    result = work / ROW_PANEL_BASELINE_RESULT
    if (reason not in {"Frozen signed comparator failed: absolute holdout", "Frozen signed comparator failed: matched holdout",
                       "Frozen signed comparator failed: Bounded cut cannot reach its frozen net minimum"}
            or deadline is None or deadline - now < ROW_CAPPED_SPLIT_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not result.is_file() or ((work / ROW_ACTIVATION_SPLIT_RESULT).is_file() and not allow_completed)
            or (work / "accepted.json").is_file()):
        return None
    failure, prior = read(result), read(work / ROW_PANEL_BASELINE_PLAN)
    if ((failure["source"], failure["reason"]) != (state["checkpoint"], reason)
            or row_panel_baseline_plan(root, work, state, deadline, prior["failed_lower_lr"], now=now,
                                       allow_completed=True) != prior):
        return None
    defrost = prior["defrost_ratio"]
    target, cadence = prior["dose"]["target"], prior["cut_cadence"]
    if prior["minimum_net"] != cadence * (target - round(defrost * target)):
        return None
    base = {key: value for key, value in prior.items() if not key.startswith("panel_baseline_") and key != "frozen_panel_baseline"}
    return {**base, "activation_residual": True, "failed_panel_baseline": reason}


def live_activation_spend_replay(cuts, nominal, max_multiplier):
    """Check that the 2% ranking offers fit the original full-dose gradient trace."""
    spent = [cuts[0]["pos_sum"]]
    for slot, cut in enumerate(cuts[1:], 2):
        minimum = cut["pos_min_target_spend"]
        multiplier = cut.get("pos_carry_multiplier", 1.5)
        if not 0 < minimum < math.inf or not 1.5 <= multiplier <= max_multiplier:
            return None
        offer = budget_with_carry(nominal, slot, math.fsum(spent), minimum, multiplier=multiplier)
        budget = live_reconstruction_spend_cap(offer, minimum)
        if budget < minimum:
            return None
        spent.append(budget)
    return math.fsum(spent)


def full_count_minimum_spend_replay(cuts, dose, cadence, multiplier):
    """Prove that the recorded pools could fill after removing live activation premiums."""
    target, nominal = dose["target"], dose["budget"]
    if (len(cuts) != cadence or not cuts or cuts[0]["pos_n"] != target
            or not any(row["pos_n"] < target and row.get("pos_limit") == "budget" for row in cuts[1:])
            or not 0 < cuts[0]["pos_sum"] <= nominal):
        return None
    spent = [cuts[0]["pos_sum"]]
    for slot, row in enumerate(cuts[1:], 2):
        minimum = row.get("pos_min_target_spend")
        if (type(minimum) not in (int, float) or not 0 < minimum < math.inf
                or minimum > budget_with_carry(nominal, slot, math.fsum(spent), minimum, multiplier=multiplier)):
            return None
        spent.append(minimum)
    return math.fsum(spent)


def continuous_ce_plan(root, work, state, settings, deadline, *, observed_cuts=None):
    """Keep the recovered CE objective after an established full-count recipe runs out of budget."""
    plan_path = work / "bounded_plan.json"
    previous = state["deadline_policy"]
    if (deadline is None or deadline - time.time() < CONTINUOUS_CE_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not plan_path.is_file() or (work / "accepted.json").is_file()
            or previous["active"] != "curvature" or not previous.get("activation_residual")
            or not settings.get("minimize_signed_spend") or not settings.get("repair_recent_defrost")
            or settings.get("bounded_label_smoothing", 0.) <= 0
            or (settings.get("recovery_smoothing_switch") or {}).get("value", 1.) != 0.):
        return None
    plan = read(plan_path)
    if ((plan["source"], plan["cycle"], plan["methods"], plan["compare"])
            != (state["checkpoint"], state["cycle"] + 1, ["curvature"], False)
            or plan.get("cut_cadence") != TRIMMED_SPLIT_CADENCE or not plan.get("budget_carry")
            or plan.get("defrost_ratio") != TRIMMED_DEFROST):
        return None
    dose, cadence = plan["dose"], plan["cut_cadence"]
    target, nominal = dose["target"], dose["budget"]
    ratio = plan["defrost_ratio"]
    log = root / f"fast_c{plan['cycle']:03d}_deadline_bounded_regular_curvature" / "metrics.jsonl"
    pack = work / "bounded_base/curvature/calibration.json"
    if not log.is_file() or not pack.is_file():
        return None
    cuts = [row for _, row in complete_metric_lines(log.read_bytes()) if row["kind"] == "prune"][:observed_cuts]
    calibration = read(pack)
    interval = BOUNDED_SCHEDULE[cadence][0]
    if (not 4 <= len(cuts) <= cadence or observed_cuts is not None and len(cuts) != observed_cuts
            or [row["step"] for row in cuts] != [state["step"] + i * interval for i in range(len(cuts))]
            or (calibration["source"], calibration["target"], calibration["budget"], calibration["risk_cap"])
            != (state["checkpoint"], target, nominal, dose["risk_cap"])
            or not calibration.get("activation_residual") or cuts[0].get("first_mask_sha256") != calibration["sha256"]
            or not all(type(row["pos_n"]) is int and 0 <= row["pos_n"] <= target and row["neg_n"] == 0 for row in cuts)):
        return None
    per_cut = target - round(ratio * target)
    observed_net = sum(row["pos_n"] - round(ratio * row["pos_n"]) for row in cuts)
    maximum_net = observed_net + (cadence - len(cuts)) * per_cut
    minimum_net = math.ceil(.98 * cadence * per_cut)
    if maximum_net >= minimum_net:
        return None
    larger_minima = [row["pos_min_target_spend"] for row in cuts[1:]
                     if row.get("row_cut_fraction") == settings.get("row_cut_fraction_max")
                     and type(row.get("pos_min_target_spend")) in (int, float)
                     and nominal < row["pos_min_target_spend"] < math.inf]
    if len(larger_minima) < 2:
        return None
    expanded = min(.05, 1.30 * nominal, 1.01 * max(larger_minima))
    return {"source": state["checkpoint"], "cycle": plan["cycle"], "deadline": deadline, "dose": dose,
            "cut_cadence": cadence, "defrost_ratio": ratio, "minimum_net": minimum_net, "maximum_old_net": maximum_net,
            "expanded_budget": expanded, "observed_cuts": len(cuts), "first_mask_sha256": calibration["sha256"]}


def score_pool_plan(root, work, state, settings, deadline):
    """Keep the original score floor and admit the smallest proven finite Adam expansion."""
    stopped = work / CONTINUOUS_CE_RESULT
    probe = work / "bounded_score_pool_risk_probe"
    if not stopped.is_file() or not (probe / "complete.json").is_file() or (work / "accepted.json").is_file():
        return None
    prior, failure = read(work / CONTINUOUS_CE_PLAN), read(stopped)
    if ((failure["source"], failure["reason"]) != (
            state["checkpoint"],
            "Continuous CE trial failed: neither verified signed budget can fill the first cut at the existing Adam cap",
        ) or continuous_ce_plan(root, work, state, settings, deadline, observed_cuts=prior["observed_cuts"]) != prior):
        return None
    completion, tiers = read(probe / "complete.json"), read(probe / "tiers.json")
    if (completion["source"], completion["deadline"], completion["count"]) != (state["checkpoint"], deadline, len(tiers)):
        return None
    dose, floor = prior["dose"], read(work / "bounded_base/curvature/calibration.json")["initial_cut"]["noise_floor"]
    admissible = [row for row in tiers
                  if row["noise_floor"] == floor and row["count"] == row["target"] == dose["target"]
                  and 1. < row["risk_multiplier"] <= 2. and row["risk_cap"] == dose["risk_cap"] * row["risk_multiplier"]
                  and row["budget"] in {dose["budget"], prior["expanded_budget"]}
                  and 0 < row["exact_minimum"] <= row["signed_spend"] <= row["budget"]
                  and 0 <= row["activation_energy"] < math.inf]
    if not admissible:
        return None
    tier = min(admissible, key=lambda row: (row["risk_multiplier"], row["budget"], row["activation_energy"]))
    pack = Path(tier["pack"])
    if pack.parent != probe or not pack.is_file():
        return None
    receipt = read(pack.with_suffix(".json"))
    if ((receipt["source"], receipt["target"], receipt["budget"], receipt["risk_cap"], receipt["sha256"])
            != (state["checkpoint"], dose["target"], tier["budget"], tier["risk_cap"], tier["sha256"])
            or receipt["label_smoothing"] != 0. or not receipt.get("activation_residual")
            or receipt["initial_cut"]["noise_floor"] != floor or receipt["initial_cut"]["pos_n"] != dose["target"]):
        return None
    with pack.open("rb") as payload:
        if hashlib.file_digest(payload, "sha256").hexdigest() != tier["sha256"]:
            return None
    original = work / "bounded_continuous_ce"
    seconds = (original / "original_budget/calibration.json").stat().st_mtime - read(original / "phase_clock.json")["wall_start"]
    if not 0 < seconds < CONTINUOUS_CE_SECONDS:
        return None
    selected = {**dose, "risk_cap": tier["risk_cap"], "budget": tier["budget"]}
    return {**prior, "dose": selected, "pool_tier": tier, "calibration_seconds": seconds}


def score_panel_plan(root, work, state, settings, deadline, *, observed_cuts=None):
    """Keep the verified first mask and backfill later signed-cost shortfalls with two training panels."""
    path = work / SCORE_POOL_PLAN
    if not path.is_file() or (work / "accepted.json").is_file():
        return None
    previous = read(path)
    if previous != score_pool_plan(root, work, state, settings, deadline):
        return None
    dose, cadence, ratio = (previous[k] for k in ("dose", "cut_cadence", "defrost_ratio"))
    target, floor = dose["target"], previous["pool_tier"]["noise_floor"]
    path = root / f"fast_c{previous['cycle']:03d}_deadline_bounded_continuous_ce_score_pool/metrics.jsonl"
    if not path.is_file():
        return None
    cuts = [row for _, row in complete_metric_lines(path.read_bytes()) if row["kind"] == "prune"][:observed_cuts]
    interval = BOUNDED_SCHEDULE[cadence][0]
    if (not 2 <= len(cuts) <= cadence or observed_cuts is not None and observed_cuts != len(cuts)
            or [row["step"] for row in cuts] != [state["step"] + i * interval for i in range(len(cuts))]
            or cuts[0].get("first_mask_sha256") != previous["pool_tier"]["sha256"] or cuts[0]["pos_n"] != target
            or any(row["risk_cap"] != dose["risk_cap"] or row["noise_floor"] != floor for row in cuts)
            or not carried_cuts_fit_budget(cuts, dose["budget"], target, dose["risk_cap"],
                                           carry_multiplier=settings.get("carry_multiplier"),
                                           signed_spend_margin=settings.get("signed_spend_margin", 0.),
                                           first_cut_only_spend_margin=settings.get("first_cut_only_spend_margin", False))):
        return None
    maximum_net = sum(row["pos_n"] - round(ratio * row["pos_n"]) for row in cuts)
    maximum_net += (cadence - len(cuts)) * (target - round(ratio * target))
    underfilled = [row for row in cuts[1:] if row["pos_n"] < target and row["pos_limit"] == "budget"
                   and row["row_cut_fraction"] == settings.get("row_cut_fraction_max")
                   and (row["pos_min_target_spend"] or 0.) > row["budget_pos"]]
    if maximum_net >= previous["minimum_net"] or len(underfilled) < 2:
        return None
    return {**previous, "score_pool_cuts": len(cuts), "maximum_score_pool_net": maximum_net,
            "live_panel_floor": floor / 10}


def signed_allocation_plan(root, work, state, settings, deadline):
    """Buy a count-feasible signed offer while preserving the original score and risk limits where possible."""
    outcome, frozen = work / SCORE_PANEL_RESULT, work / SCORE_PANEL_PLAN
    probe = work / "bounded_signed_allocation_probe"
    if not outcome.is_file() or not (probe / "complete.json").is_file() or (work / "accepted.json").is_file():
        return None
    previous, failure = read(frozen), read(outcome)
    if (failure["reason"] != "Continuous CE trial failed: Bounded cut cannot reach its frozen net minimum"
            or failure["source"] != state["checkpoint"]
            or previous != score_panel_plan(root, work, state, settings, deadline, observed_cuts=previous["score_pool_cuts"])):
        return None
    metrics = root / f"fast_c{previous['cycle']:03d}_deadline_bounded_continuous_ce_score_panels/metrics.jsonl"
    events = [row for _, row in complete_metric_lines(metrics.read_bytes())]
    cuts = [row for row in events if row["kind"] == "prune"]
    stops = [row for row in events if row["kind"] == "bounded_net_shortfall"]
    target, floor = previous["dose"]["target"], previous["pool_tier"]["noise_floor"]
    if (len(stops) != 1 or not cuts or stops[0]["step"] != cuts[-1]["step"]
            or not stops[0]["maximum_net"] < stops[0]["minimum_net"] == previous["minimum_net"]
            or cuts[0].get("first_mask_sha256") != previous["pool_tier"]["sha256"]):
        return None
    late = [row["pos_min_target_spend"] for row in cuts[-3:]
            if row["pos_n"] < target and row["noise_floor"] == floor and row.get("panel_backfill_n", 0) > 0
            and row["row_cut_fraction"] == settings["row_cut_fraction_max"]
            and 0 < (row["pos_min_target_spend"] or 0.) < math.inf]
    if len(late) != 3:
        return None
    completion, tiers = read(probe / "complete.json"), read(probe / "tiers.json")
    if (completion["source"], completion["deadline"], completion["count"]) != (state["checkpoint"], deadline, len(tiers)):
        return None
    original_cap = read(work / "bounded_plan.json")["dose"]["risk_cap"]
    offer_floor = min(.030, 1.12 * max(late))
    candidates = [row for row in tiers if row["noise_floor"] == floor and row["count"] == row["target"] == target
                  and 1. <= row["risk_multiplier"] <= 1.25 and row["risk_cap"] == original_cap * row["risk_multiplier"]
                  and offer_floor <= row["budget"] <= .030
                  and 0 < row["exact_minimum"] <= row["signed_spend"] <= row["budget"]
                  and 0 <= row["activation_energy"] < math.inf]
    if not candidates:
        return None
    tier = min(candidates, key=lambda row: (row["risk_multiplier"], row["activation_energy"], row["budget"]))
    pack = Path(tier["pack"])
    if pack.parent != probe or not pack.is_file() or not pack.with_suffix(".json").is_file():
        return None
    receipt = read(pack.with_suffix(".json"))
    if ((receipt["source"], receipt["target"], receipt["budget"], receipt["risk_cap"], receipt["sha256"])
            != (state["checkpoint"], target, tier["budget"], tier["risk_cap"], tier["sha256"])
            or receipt["label_smoothing"] != 0. or not receipt.get("activation_residual")
            or receipt["initial_cut"]["noise_floor"] != floor or receipt["initial_cut"]["pos_n"] != target):
        return None
    with pack.open("rb") as payload:
        if hashlib.file_digest(payload, "sha256").hexdigest() != tier["sha256"]:
            return None
    dose = {"target": target, "budget": tier["budget"], "risk_cap": tier["risk_cap"]}
    return {**previous, "dose": dose, "pool_tier": tier, "observed_late_minima": late, "offer_floor": offer_floor}


def allocation_risk_plan(root, work, state, settings, deadline, *, observed_cuts=None):
    """Use measured finite risk tiers when the same first mask and signed offer cannot support later full cuts."""
    allocation = work / SIGNED_ALLOCATION_PLAN
    if not allocation.is_file() or (work / "accepted.json").is_file():
        return None
    prior = read(allocation)
    if prior != signed_allocation_plan(root, work, state, settings, deadline):
        return None
    dose, cadence, ratio = (prior[k] for k in ("dose", "cut_cadence", "defrost_ratio"))
    target, floor = dose["target"], prior["pool_tier"]["noise_floor"]
    metrics = root / f"fast_c{prior['cycle']:03d}_deadline_bounded_continuous_ce_signed_allocation_exact/metrics.jsonl"
    if not metrics.is_file():
        return None
    cuts = [row for _, row in complete_metric_lines(metrics.read_bytes()) if row["kind"] == "prune"][:observed_cuts]
    interval = BOUNDED_SCHEDULE[cadence][0]
    if (not 3 <= len(cuts) <= cadence or observed_cuts is not None and observed_cuts != len(cuts)
            or [row["step"] for row in cuts] != [state["step"] + i * interval for i in range(len(cuts))]
            or cuts[0].get("first_mask_sha256") != prior["pool_tier"]["sha256"] or cuts[0]["pos_n"] != target
            or any(row["noise_floor"] != floor or row["risk_cap"] != dose["risk_cap"] for row in cuts)
            or not carried_cuts_fit_budget(cuts, dose["budget"], target, dose["risk_cap"],
                                           carry_multiplier=settings.get("carry_multiplier"),
                                           signed_spend_margin=settings["signed_spend_margin"])):
        return None
    maximum = sum(row["pos_n"] - round(ratio * row["pos_n"]) for row in cuts)
    maximum += (cadence - len(cuts)) * (target - round(ratio * target))
    shortfalls = [row for row in cuts[1:] if row["pos_n"] < target and row["pos_limit"] == "budget"
                  and row["row_cut_fraction"] == settings["row_cut_fraction_max"]
                  and (row["pos_min_target_spend"] or 0.) > row["budget_pos"]]
    if maximum >= prior["minimum_net"] or len(shortfalls) < 2 or not any(row["pos_min_target_spend"] > .05 for row in shortfalls):
        return None
    tiers = read(work / "bounded_signed_allocation_probe/tiers.json")
    caps = sorted({row["risk_cap"] for row in tiers if row["target"] == row["count"] == target and row["noise_floor"] == floor
                   and row["risk_cap"] == dose["risk_cap"] * row["risk_multiplier"] and 1. < row["risk_multiplier"] <= 1.25
                   and 0 < row["exact_minimum"] <= row["signed_spend"] <= row["budget"] <= dose["budget"]})
    if not risk_backfill_valid(dose["risk_cap"], caps):
        return None
    return {**prior, "risk_backfill_caps": caps, "allocation_cuts": len(cuts), "maximum_allocation_net": maximum}


def allocation_endpoint_plan(root, work, state, settings, deadline):
    """Use the remaining comparison time to qualify a complete same-dose endpoint."""
    failure = work / ALLOCATION_RISK_RESULT
    trial = work / "bounded_continuous_ce_allocation_risk"
    if not failure.is_file() or not (trial / "arm.json").is_file():
        return None
    outcome, prior = read(failure), read(work / ALLOCATION_RISK_PLAN)
    if ((outcome["source"], outcome["reason"], outcome["dose"])
            != (state["checkpoint"], "Continuous CE trial failed: full-count recovery or throughput", prior["dose"])
            or prior != allocation_risk_plan(root, work, state, settings, deadline, observed_cuts=prior["allocation_cuts"])):
        return None
    arm, phase = read(trial / "arm.json"), read(trial / "phase_clock.json")
    dose, cadence = prior["dose"], prior["cut_cadence"]
    if (not arm.get("checkpoint") or arm["source"] != state["checkpoint"] or arm["net"] < prior["minimum_net"]
            or (arm["step"] - state["step"]) % RECOVERY_INTERVAL
            or not state["step"] + 1750 <= arm["step"] <= state["step"] + 3750
            or arm["bounded_cut"].get("sha256") != prior["pool_tier"]["sha256"]
            or arm["bounded_cut"].get("risk_backfill_caps") != prior["risk_backfill_caps"]
            or not retains_cut_dose(arm["cuts"], dose["target"], cadence, .98)):
        return None
    elapsed = arm["finished_at"] - phase["wall_start"] + prior.get("calibration_seconds", 0.)
    rate = arm["net"] * 3600 / elapsed if elapsed > 0 else 0.
    incumbent = state["deadline_policy"].get("post_stop_split", {}).get("candidate_rate", 0.)
    if not 0 < rate < incumbent:
        return None
    run = root / arm["run"]
    if (complete_checkpoint(run, arm["step"]).resolve() != Path(arm["checkpoint"]).resolve()
            or not acceptable(run, arm["step"], settings["max_loss"], settings["min_top1"])):
        return None
    return {**prior, "saved_endpoint": arm["checkpoint"], "saved_candidate_rate": rate}


def allocation_tail_recipe(settings, prior, smoothed, *, staged=False):
    recipe = {**settings, "bounded_label_smoothing": prior["smoothing"] if smoothed else 0.}
    if smoothed:
        recipe["recovery_smoothing_switch"] = prior["smoothing_switch"]
    else:
        recipe.pop("recovery_smoothing_switch", None)
    if staged:
        recipe.update(bounded_train_img_size=prior["train_img_size"],
                      recovery_full_resolution_offset=prior["recovery_full_resolution_offset"])
    return recipe


def allocation_tail_plan(root, work, state, settings, deadline, *, smoothed=False, after_energy=False, staged=False):
    """Use one fixed-mask continuation for a close paired miss on a completed allocation arm."""
    allowance = SAVED_PLAIN_TAIL_SECONDS if after_energy else SPLIT_EXTENSION_SECONDS
    if deadline is None or deadline - time.time() <= allowance + CHECKPOINT_GRACE_SECONDS:
        return None
    if after_energy:
        energy_plan, energy_result = work / SMOOTHED_ENERGY_PLAN, work / SMOOTHED_ENERGY_RESULT
        if smoothed or not energy_plan.is_file() or not energy_result.is_file() or (work / ALLOCATION_TAIL_PLAN).is_file():
            return None
        energy, outcome = read(energy_plan), read(energy_result)
        if ((outcome["source"], outcome["dose"]) != (state["checkpoint"], energy["dose"])
                or outcome["reason"] not in (SMOOTHED_ENERGY_PAIRED_MISS, SMOOTHED_ENERGY_RECOVERY_MISS)
                or energy != smoothed_energy_plan(root, work, state, settings, deadline)):
            return None
        if outcome["reason"] == SMOOTHED_ENERGY_RECOVERY_MISS:
            stopped = read(work / "bounded_smoothed_energy/arm.json")
            if (stopped["checkpoint"] or stopped["reason"] not in {
                "integrated_safety_stop", "integrated_plateau", "integrated_trend_stop", "integrated_ceiling",
            } or not verified_smoothed_dose(state, energy, stopped, "bounded_smoothed_energy")):
                return None
    if staged:
        result, frozen = work / TRAINING_CROP_STAGED_ENDPOINT_RESULT, work / TRAINING_CROP_STAGED_ENDPOINT_PLAN
        directory, reason = work / "bounded_training_crop_staged", TRAINING_CROP_STAGED_PAIRED_MISS
    elif smoothed:
        result, frozen = work / SMOOTHED_ALLOCATION_RESULT, work / SMOOTHED_ALLOCATION_PLAN
        directory, reason = work / "bounded_smoothed_allocation", "Smoothed allocation trial failed: matched holdout"
    else:
        result, frozen = work / ALLOCATION_ENDPOINT_RESULT, work / ALLOCATION_RISK_PLAN
        if not result.is_file():
            result = work / ALLOCATION_RISK_RESULT
        directory, reason = work / "bounded_continuous_ce_allocation_risk", "Continuous CE trial failed: matched holdout"
    if not result.is_file() or (work / "accepted.json").is_file():
        return None
    failure, prior = read(result), read(frozen)
    if (failure["reason"], failure["source"], failure["dose"]) != (reason, state["checkpoint"], prior["dose"]):
        return None
    if staged:
        expected = training_crop_staged_endpoint_plan(root, work, state, settings, deadline)
    elif smoothed:
        expected = smoothed_allocation_plan(root, work, state, settings, deadline)
    else:
        expected = allocation_risk_plan(root, work, state, settings, deadline, observed_cuts=prior["allocation_cuts"])
    if prior != expected:
        return None
    arm, phase = read(directory / "arm.json"), read(directory / "phase_clock.json")
    pair = read(work / f"{arm['run']}_pair.json")
    recipe = allocation_tail_recipe(settings, prior, smoothed, staged=staged)
    schedule, _ = control_schedule(recipe, state["step"])
    if ((pair["source"], pair["checkpoint"], pair["passed"], pair.get("control_schedule"))
            != (state["checkpoint"], arm["checkpoint"], False, schedule["control_schedule"])
            or not pair.get("first_control_per_step") or arm["net"] < prior["minimum_net"]
            or not retains_cut_dose(arm["cuts"], prior["dose"]["target"], prior["cut_cadence"], .98)
            or verified_control_end(pair["controls"], state, schedule) != arm["step"]):
        return None
    start, run = arm["step"], root / arm["run"]
    if (complete_checkpoint(run, start).resolve() != Path(arm["checkpoint"]).resolve()
            or not acceptable(run, start, settings["max_loss"], settings["min_top1"])):
        return None
    passed, window = matched_window(holdout(run), control_reference(pair["controls"]), start)
    if passed or not window or window != pair["window"]:
        return None
    gaps = [row["ce_gap"] for row in window]
    if any(not math.isfinite(row["ce_gap"]) or not math.isfinite(row["top1_gap"]) or row["top1_gap"] < -.005 for row in window):
        return None
    if staged:
        close = max(gaps) <= .0065 and any(row["passed"] for row in window)
    elif after_energy:
        close = max(gaps) <= .010 and gaps[-1] <= min(.00675, .80 * min(gaps[:-1]))
    else:
        close = max(gaps) <= .0075 and (window[-1]["passed"] or all(right < left for left, right in pairwise(gaps)))
    if not close:
        return None
    updates = RECOVERY_INTERVAL * (1 + max(i for i, row in enumerate(window) if not row["passed"]))
    estimate = full_reference_duration(work, state, recipe, updates, segments=pair["controls"])
    elapsed = arm["finished_at"] - phase["wall_start"] + prior.get("calibration_seconds", 0.)
    if estimate is None or 2 * estimate > allowance or not 0 < elapsed < math.inf:
        return None
    variant = ({"staged_crop": True} if staged else {"smoothed": True} if smoothed else
               {"after_energy": True} if after_energy else {})
    return {**prior, **variant,
            "tail_start": start, "tail_end": start + updates, "endpoint": arm["checkpoint"],
            "source_run": arm["run"], "control_endpoint": pair["controls"][-1]["checkpoint"], "candidate_seconds": elapsed}


def run_allocation_tail(root, work, state, settings, compute, cycle_clock, request):
    smoothed = request.get("smoothed", False)
    after_energy = request.get("after_energy", False)
    staged = request.get("staged_crop", False)
    result_name = (TRAINING_CROP_STAGED_TAIL_RESULT if staged else SMOOTHED_ALLOCATION_TAIL_RESULT if smoothed else
                   LATE_PLAIN_TAIL_RESULT if after_energy else ALLOCATION_TAIL_RESULT)
    result = work / result_name
    if result.is_file():
        raise QualityStop(read(result)["reason"])
    if request != allocation_tail_plan(root, work, state, settings, compute.deadline, smoothed=smoothed, after_energy=after_energy,
                                       staged=staged):
        raise QualityStop("Saved allocation tail no longer matches its frozen paired comparison")
    name = ("bounded_training_crop_staged" if staged else "bounded_smoothed_allocation" if smoothed else
            "bounded_continuous_ce_allocation_risk")
    clock = work / f"{result.name.removesuffix('_result.json')}_clock.json"
    if not clock.is_file():
        record(clock, {**meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    started = read(clock)
    allowance = SAVED_PLAIN_TAIL_SECONDS if after_energy else SPLIT_EXTENSION_SECONDS

    def time_left():
        remaining = compute.checkpoint()
        available = min(allowance - charged_since(compute, started, remaining), remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Allocation tail reached its time allowance")
        return available

    trial = read(work / name / "arm.json")
    recipe = allocation_tail_recipe(settings, request, smoothed, staged=staged)
    try:
        arm = continue_saved_split(root, state, recipe, compute, trial, request["tail_end"], request["minimum_net"], time_left)
        elapsed = Path(arm["checkpoint"], "meta.json").stat().st_mtime - started["wall_start"] + request["candidate_seconds"]
        if elapsed <= 0 or not qualify(root, work, state, recipe, compute, arm, time_left):
            raise QualityStop("Allocation tail failed matched holdout")
    except (TrialTimeLimit, TrainingInputsError, QualityStop, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        record(result, {"source": state["checkpoint"], "reason": str(exc)})
        raise QualityStop(str(exc)) from exc
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        message = "Allocation tail hit the hard holdout limit"
        record(result, {"source": state["checkpoint"], "reason": message})
        raise QualityStop(message) from exc
    rate = arm["net"] * 3600 / elapsed
    if staged:
        request = {**request, "pool_tier": {key: arm["bounded_cut"][key] for key in ("sha256", "risk_cap")}}
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock,
                                   {**request, "control_end": arm["step"]}, arm, rate,
                                   extension_from=request["tail_start"], saved_reference=True)


def smoothed_allocation_plan(root, work, state, settings, deadline, *, lower_energy=False):
    """Keep the verified count policy while retesting the parent's qualified smoothing schedule."""
    probe = work / "bounded_smoothed_allocation_probe"
    result = work / ALLOCATION_ENDPOINT_RESULT
    if not result.is_file():
        result = work / ALLOCATION_RISK_RESULT
    if (not result.is_file() or not (probe / "complete.json").is_file() or (work / "accepted.json").is_file()
            or allocation_tail_plan(root, work, state, settings, deadline) is not None):
        return None
    failure, prior = read(result), read(work / ALLOCATION_RISK_PLAN)
    previous = state["deadline_policy"]
    anneal = previous.get("recovery_smoothing_switch") or {}
    smoothing = previous.get("bounded_label_smoothing", 0.)
    if ((failure["reason"], failure["source"], failure["dose"])
            != ("Continuous CE trial failed: matched holdout", state["checkpoint"], prior["dose"])
            or prior != allocation_risk_plan(root, work, state, settings, deadline, observed_cuts=prior["allocation_cuts"])
            or not 0 < smoothing < 1 or anneal.get("value") != 0. or settings.get("bounded_label_smoothing") != smoothing):
        return None
    completion, tiers = read(probe / "complete.json"), read(probe / "tiers.json")
    if (completion["source"], completion["deadline"], completion["count"]) != (state["checkpoint"], deadline, len(tiers)):
        return None
    dose, floor = prior["dose"], prior["pool_tier"]["noise_floor"]
    known_caps = (dose["risk_cap"], *prior["risk_backfill_caps"])
    candidates = [row for row in tiers if row["noise_floor"] == floor and row["count"] == row["target"] == dose["target"]
                  and row["risk_cap"] in known_caps and row["budget"] == dose["budget"]
                  and 0 < row["exact_minimum"] <= row["signed_spend"] <= row["budget"]
                  and 0 <= row["activation_energy"] < math.inf]
    if not candidates:
        return None
    original = min(candidates, key=lambda row: (row["risk_cap"], row["activation_energy"]))
    improved = [row for row in candidates if row["risk_cap"] > original["risk_cap"]
                and row["activation_energy"] < .10 * original["activation_energy"]
                and row["signed_spend"] <= original["signed_spend"]
                and row["row_cut_fraction"] <= original["row_cut_fraction"]]
    tier = min(improved, key=lambda row: (row["risk_cap"], row["activation_energy"]), default=original)
    if lower_energy:
        better = [row for row in candidates if row["risk_cap"] > tier["risk_cap"]
                  and row["activation_energy"] < .25 * tier["activation_energy"]
                  and row["signed_spend"] <= tier["signed_spend"]
                  and row["row_cut_fraction"] <= tier["row_cut_fraction"]]
        if not better:
            return None
        tier = min(better, key=lambda row: row["activation_energy"])
    pack = Path(tier["pack"])
    if pack.parent != probe or not pack.is_file() or not pack.with_suffix(".json").is_file():
        return None
    receipt = read(pack.with_suffix(".json"))
    if ((receipt["source"], receipt["target"], receipt["budget"], receipt["risk_cap"], receipt["sha256"])
            != (state["checkpoint"], dose["target"], dose["budget"], tier["risk_cap"], tier["sha256"])
            or receipt["label_smoothing"] != smoothing or not receipt.get("activation_residual")
            or receipt["initial_cut"]["noise_floor"] != floor or receipt["initial_cut"]["pos_n"] != dose["target"]):
        return None
    if lower_energy and any(receipt["initial_cut"].get(saved) != tier[reported] for saved, reported in (
            ("activation_energy", "activation_energy"), ("pos_sum", "signed_spend"), ("row_cut_fraction", "row_cut_fraction"))):
        return None
    with pack.open("rb") as payload:
        if hashlib.file_digest(payload, "sha256").hexdigest() != tier["sha256"]:
            return None
    caps = [value for value in known_caps if value > tier["risk_cap"]]
    saved = work / ALLOCATION_ENDPOINT_PLAN
    comparison_rate = read(saved).get("saved_candidate_rate", 0.) if saved.is_file() else 0.
    return {**prior, "dose": {**dose, "risk_cap": tier["risk_cap"]}, "pool_tier": tier, "risk_backfill_caps": caps,
            "smoothing": smoothing, "smoothing_switch": anneal, "plain_ce_candidate_rate": comparison_rate}


def verified_smoothed_dose(state, plan, arm, label):
    cadence, ratio, target = plan["cut_cadence"], plan["defrost_ratio"], plan["dose"]["target"]
    interval, offset, _ = BOUNDED_SCHEDULE[cadence]
    steps = [state["step"] + i * interval for i in range(cadence)]
    cuts, returns = arm.get("cuts", []), arm.get("defrosts", [])
    return (arm["source"] == state["checkpoint"] and arm["run"] == f"fast_c{state['cycle']+1:03d}_deadline_{label}"
            and arm["bounded_cut"].get("sha256") == plan["pool_tier"]["sha256"]
            and [row["step"] for row in cuts] == steps and retains_cut_dose(cuts, target, cadence, .98)
            and [row["step"] for row in returns] == [step + offset for step in steps]
            and recent_defrost_matches(returns, cuts, ratio, offset))


def smoothed_energy_plan(root, work, state, settings, deadline):
    """Use a measured lower-energy mask after a full-dose paired miss."""
    failed = work / SMOOTHED_ALLOCATION_RESULT
    original = work / SMOOTHED_ALLOCATION_PLAN
    if (deadline is None or deadline - time.time() <= CONTINUOUS_CE_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not failed.is_file() or not original.is_file() or (work / "accepted.json").is_file()):
        return None
    base, outcome = read(original), read(failed)
    reason = "Smoothed allocation trial failed: matched holdout"
    if ((outcome["source"], outcome["reason"], outcome["dose"]) != (state["checkpoint"], reason, base["dose"])
            or base != smoothed_allocation_plan(root, work, state, settings, deadline)
            or allocation_tail_plan(root, work, state, settings, deadline, smoothed=True) is not None):
        return None
    arm = read(work / "bounded_smoothed_allocation/arm.json")
    if (not arm["checkpoint"] or arm["net"] < base["minimum_net"]
            or not verified_smoothed_dose(state, base, arm, "bounded_smoothed_allocation")):
        return None
    anchor, run = state["step"], arm["run"]
    pair = read(work / f"{run}_pair.json")
    schedule, _ = control_schedule(allocation_tail_recipe(settings, base, True), anchor)
    if ((pair["source"], pair["checkpoint"], pair["passed"], pair.get("control_schedule"))
            != (state["checkpoint"], arm["checkpoint"], False, schedule["control_schedule"])
            or [row["step"] for row in pair.get("window", [])] != list(range(arm["step"] - 500, arm["step"] + 1, RECOVERY_INTERVAL))
            or verified_control_end(pair["controls"], state, schedule) != arm["step"]):
        return None
    return smoothed_allocation_plan(root, work, state, settings, deadline, lower_energy=True)


def training_crop_plan(root, work, state, settings, deadline):
    """Use measured lower-cost training after the saved full-dose pair fails."""
    profile = work / "bounded_training_crop_profile/complete.json"
    failed = work / LATE_PLAIN_TAIL_RESULT
    if (deadline is None or deadline - time.time() <= CONTINUOUS_CE_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not profile.is_file() or not failed.is_file() or (work / "accepted.json").is_file()):
        return None
    source = state["checkpoint"]
    outcome, benchmark = read(failed), read(profile)
    if ((outcome["source"], outcome["reason"]) != (source, "Allocation tail failed matched holdout")
            or (benchmark["source"], benchmark["deadline"]) != (source, deadline)):
        return None
    rows = benchmark["profiles"]
    if ([row["train_size"] for row in rows] != [224, 160]
            or any(type(row["images_per_second"]) is not int or row["images_per_second"] <= 0
                   or not 0 < row["seconds"] < math.inf for row in rows)):
        return None
    rates = [row["images_per_second"] for row in rows]
    if rates[1] * 4 < rates[0] * 5:
        return None
    tail = read(work / LATE_PLAIN_TAIL_PLAN)
    if tail != allocation_tail_plan(root, work, state, settings, deadline, after_energy=True):
        return None
    end = tail["tail_end"]
    pair = read(work / f"{tail['source_run']}_tail_{end}_pair.json")
    if ((pair["source"], pair["passed"], pair.get("first_control_per_step")) != (source, False, True)
            or [row["step"] for row in pair.get("window", [])] != list(range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
            or not risk_backfill_valid(tail["dose"]["risk_cap"], tail["risk_backfill_caps"])):
        return None
    fields = ("source", "dose", "cut_cadence", "defrost_ratio", "minimum_net", "risk_backfill_caps")
    return {**{key: tail[key] for key in fields}, "train_img_size": 160, "comparison_img_s": rates}


def training_crop_retry_plan(root, work, state, settings, deadline):
    """Restart one compiler-stopped arm with the same parent and verified opening pack."""
    evidence_path = work / TRAINING_CROP_COMPILE_EVIDENCE
    if not evidence_path.is_file() or (work / "accepted.json").is_file():
        return None
    original, failure, evidence = (read(work / name) for name in (
        TRAINING_CROP_PLAN, TRAINING_CROP_RESULT, TRAINING_CROP_COMPILE_EVIDENCE,
    ))
    source, anchor = state["checkpoint"], state["step"]
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_bounded_training_crop"
    if (original != training_crop_plan(root, work, state, settings, deadline)
            or failure["source"] != source or not failure["reason"].startswith("Training crop trial failed: Command ")
            or not failure["reason"].endswith("returned non-zero exit status 1.")
            or evidence != {**failure, "compiler_error": "torch._inductor.exc.InductorError", "frame": "tiling_utils.py", "run": run.name}
            or any((run / "ckpt").glob("step_*"))):
        return None
    config = read(run / "config.json")
    if (config["init"]["ckpt"], config["aug"]["train_img_size"], config["aug"]["img_size"]) != (source, original["train_img_size"], 224):
        return None
    primary = original["dose"]
    expanded = {**primary, "risk_cap": max(original["risk_backfill_caps"])}
    dose = failure["dose"]
    if dose not in (primary, expanded):
        return None
    phase = work / "bounded_training_crop"
    pack = phase / ("original_risk" if dose == primary else "expanded_risk") / "calibration.pt"
    selected, receipt = read(phase / "selected_budget.json"), read(pack.with_suffix(".json"))
    first, digest = receipt["initial_cut"], receipt["sha256"]
    if (selected != {"source": source, "dose": dose, "first_cut": first, "pack_sha256": digest}
            or receipt["source"] != source or receipt["train_img_size"] != original["train_img_size"]
            or any(receipt[key] != value for key, value in dose.items()) or first["pos_n"] != dose["target"]):
        return None
    events = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in events if row["kind"] == "prune"]
    if (len(cuts) != 1 or (cuts[0]["step"], cuts[0]["pos_n"], cuts[0]["first_mask_sha256"]) != (anchor, dose["target"], digest)
            or any(row["step"] > anchor or row["kind"] == "train" for row in events)):
        return None
    with pack.open("rb") as payload:
        if hashlib.file_digest(payload, "sha256").hexdigest() != digest:
            return None
    seconds = (pack.with_suffix(".json").stat().st_mtime - read(phase / "phase_clock.json")["wall_start"])
    if not 0 < seconds < CONTINUOUS_CE_SECONDS:
        return None
    return {**original, "dose": dose, "pool_tier": {"pack": str(pack)}, "calibration_seconds": seconds}


def training_crop_carry_plan(root, work, state, settings, deadline):
    """Use measured signed headroom when the faster arm cannot deliver enough cuts."""
    stopped = work / TRAINING_CROP_RETRY_RESULT
    if not stopped.is_file() or (work / "accepted.json").is_file():
        return None
    failure, prior = read(stopped), read(work / TRAINING_CROP_RETRY_PLAN)
    source, anchor = state["checkpoint"], state["step"]
    dose, cadence, ratio = prior["dose"], prior["cut_cadence"], prior["defrost_ratio"]
    if ((failure["source"], failure["reason"], failure["dose"]) != (source, TRAINING_CROP_COUNT_MISS, dose)
            or prior != training_crop_retry_plan(root, work, state, settings, deadline)
            or dose["budget"] != .03 or not risk_backfill_valid(dose["risk_cap"], prior["risk_backfill_caps"])):
        return None
    higher = prior["risk_backfill_caps"][-1]
    tail = work / "bounded_training_crop/expanded_risk/calibration.json"
    receipt = read(tail)
    target, count_floor = dose["target"], prior["minimum_net"]
    if ((receipt["source"], receipt["target"], receipt["budget"], receipt["risk_cap"], receipt["train_img_size"],
         receipt["label_smoothing"]) != (source, target, dose["budget"], higher, prior["train_img_size"], 0.)):
        return None
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_bounded_training_crop_static"
    config = read(run / "config.json")
    if ((config["init"]["ckpt"], config["aug"]["train_img_size"], config["prune"]["bounded_pack"])
            != (source, prior["train_img_size"], prior["pool_tier"]["pack"])):
        return None
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in rows if row["kind"] == "prune"]
    stops = [row for row in rows if row["kind"] == "bounded_net_shortfall"]
    interval = BOUNDED_SCHEDULE[cadence][0]
    if (not 3 <= len(cuts) <= cadence or len(stops) != 1
            or [row["step"] for row in cuts] != [anchor + i * interval for i in range(len(cuts))]
            or cuts[0].get("first_mask_sha256") != config["prune"]["bounded_digest"]
            or cuts[0]["pos_n"] != target or any(not 0 < row["pos_n"] <= target for row in cuts)
            or sum(row["pos_n"] < target and row["risk_cap"] == higher
                   and (row["pos_min_target_spend"] or 0.) > row["budget_pos"] for row in cuts[1:]) < 2):
        return None
    maximum_net = sum(row["pos_n"] - round(ratio * row["pos_n"]) for row in cuts)
    maximum_net += (cadence - len(cuts)) * (target - round(ratio * target))
    if ((stops[0]["step"], stops[0]["maximum_net"], stops[0]["minimum_net"]) != (cuts[-1]["step"], maximum_net, count_floor)
            or maximum_net >= count_floor):
        return None
    first = receipt["initial_cut"]
    if (first["pos_n"] != target or not 0 < first["pos_min_target_spend"] <= first["pos_sum"] <= .60 * cuts[0]["pos_sum"]):
        return None
    budget, reserve = .04, [first["pos_sum"]]
    margin = settings["signed_spend_margin"]
    for slot, row in enumerate(cuts[1:], 2):
        minimum = row["pos_min_target_spend"]
        if not isinstance(minimum, (int, float)) or not 0 < minimum < math.inf:
            return None
        offer = budget_with_carry(budget, slot, math.fsum(reserve), minimum, signed_spend_margin=margin)
        if minimum > offer:
            return None
        reserve.append(offer)
    plan = {key: value for key, value in prior.items() if key not in ("calibration_seconds", "pool_tier")}
    return {**plan, "dose": {**dose, "budget": budget, "risk_cap": higher}, "risk_backfill_caps": [],
            "observed_cut_count": len(cuts), "replayed_prefix_spend": reserve}


def training_crop_ceiling_plan(root, work, state, settings, deadline):
    """Make the full signed ceiling available when exhausted carry caused count shortfalls."""
    stopped = work / TRAINING_CROP_CARRY_RESULT
    if not stopped.is_file() or (work / "accepted.json").is_file():
        return None
    failure, prior = read(stopped), read(work / TRAINING_CROP_CARRY_PLAN)
    source, anchor = state["checkpoint"], state["step"]
    dose, cadence, ratio = prior["dose"], prior["cut_cadence"], prior["defrost_ratio"]
    if ((failure["source"], failure["reason"], failure["dose"]) != (source, TRAINING_CROP_CARRY_COUNT_MISS, dose)
            or dose["budget"] != .04 or prior != training_crop_carry_plan(root, work, state, settings, deadline)):
        return None
    target, count_floor, cap = dose["target"], prior["minimum_net"], dose["risk_cap"]
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_bounded_training_crop_carry"
    config = read(run / "config.json")
    prune = config["prune"]
    if ((config["init"]["ckpt"], config["aug"]["train_img_size"], prune["budget_pos"], prune["bounded_risk_cap"])
            != (source, prior["train_img_size"], dose["budget"], cap)):
        return None
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in rows if row["kind"] == "prune"]
    stops = [row for row in rows if row["kind"] == "bounded_net_shortfall"]
    interval = BOUNDED_SCHEDULE[cadence][0]
    if (not 3 <= len(cuts) <= cadence or len(stops) != 1
            or [row["step"] for row in cuts] != [anchor + i * interval for i in range(len(cuts))]
            or cuts[0].get("first_mask_sha256") != prune["bounded_digest"] or cuts[0]["pos_n"] != target
            or any(not 0 < row["pos_n"] <= target or row["risk_cap"] != cap for row in cuts)):
        return None
    remaining = (cadence - len(cuts)) * (target - round(ratio * target))
    maximum = sum(row["pos_n"] - round(ratio * row["pos_n"]) for row in cuts) + remaining
    if ((stops[0]["step"], stops[0]["maximum_net"], stops[0]["minimum_net"]) != (cuts[-1]["step"], maximum, count_floor)
            or maximum >= count_floor):
        return None
    ceiling = .05
    fixed = [row for row in cuts if row["pos_n"] < target
             and isinstance(row["pos_min_target_spend"], (int, float))
             and row["budget_pos"] < row["pos_min_target_spend"] <= ceiling]
    projection = maximum + sum(target - round(ratio * target) - row["pos_n"] + round(ratio * row["pos_n"]) for row in fixed)
    if len(fixed) < 2 or projection < count_floor:
        return None
    return {**prior, "dose": {**dose, "budget": ceiling}, "ceiling_observed_cut_count": len(cuts),
            "observed_prefix_net_bound": projection}


def training_crop_staged_plan(root, work, state, settings, deadline):
    """Keep the faster opening and switch to full training resolution before late shortfalls."""
    stopped = work / TRAINING_CROP_CEILING_RESULT
    if not stopped.is_file() or (work / "accepted.json").is_file():
        return None
    failure, prior = read(stopped), read(work / TRAINING_CROP_CEILING_PLAN)
    source, anchor = state["checkpoint"], state["step"]
    dose, cadence = prior["dose"], prior["cut_cadence"]
    if (failure["reason"] not in TRAINING_CROP_CEILING_MISSES or (failure["source"], failure["dose"]) != (source, dose)
            or prior != training_crop_ceiling_plan(root, work, state, settings, deadline)):
        return None
    directory = work / "bounded_training_crop_ceiling"
    pack = directory / "calibration.pt"
    receipt, selected = read(pack.with_suffix(".json")), read(directory / "selected_budget.json")
    first, digest = receipt["initial_cut"], receipt["sha256"]
    if (selected != {"source": source, "dose": dose, "first_cut": first, "pack_sha256": digest}
            or (receipt["source"], receipt["train_img_size"], receipt["label_smoothing"])
            != (source, prior["train_img_size"], 0.)
            or any(receipt[key] != value for key, value in dose.items()) or first["pos_n"] != dose["target"]):
        return None
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_bounded_training_crop_ceiling"
    config = read(run / "config.json")
    if ((config["init"]["ckpt"], config["aug"]["train_img_size"], config["aug"]["img_size"], config["prune"]["bounded_digest"])
            != (source, prior["train_img_size"], 224, digest) or config["train"].get("full_resolution_after") is not None):
        return None
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in rows if row["kind"] == "prune"]
    if not cuts or (cuts[0].get("first_mask_sha256"), cuts[0]["pos_n"]) != (digest, dose["target"]):
        return None
    holdout_steps = {row["step"] for row in rows if row["kind"] == "holdout"}
    for offset in (2 * RECOVERY_INTERVAL, RECOVERY_INTERVAL):
        expected = list(range(anchor, anchor + offset, BOUNDED_SCHEDULE[cadence][0]))
        opening = [row for row in cuts if row["step"] < anchor + offset]
        if (anchor + offset in holdout_steps and [row["step"] for row in opening] == expected
                and retains_cut_dose(opening, dose["target"], len(expected), .99)):
            break
    else:
        return None
    seconds = measured_pack_setup_seconds(directory, source, digest)
    if not 0 < seconds < CONTINUOUS_CE_SECONDS or not pack.is_file():
        return None
    return {**prior, "recovery_full_resolution_offset": offset, "pool_tier": {"pack": str(pack)},
            "calibration_seconds": seconds, "resolution_switch_reason": failure["reason"]}


def training_crop_staged_endpoint_plan(root, work, state, settings, deadline):
    """Pair a completed, quality-eligible endpoint whose candidate rate alone missed."""
    stopped = work / TRAINING_CROP_STAGED_RESULT
    phase = work / "bounded_training_crop_staged"
    arm_path = phase / "arm.json"
    if not stopped.is_file() or not arm_path.is_file() or (work / "accepted.json").is_file():
        return None
    failure, prior, arm = read(stopped), read(work / TRAINING_CROP_STAGED_PLAN), read(arm_path)
    source, dose = state["checkpoint"], prior["dose"]
    if ((failure["source"], failure["reason"], failure["dose"]) != (source, TRAINING_CROP_STAGED_RECOVERY_MISS, dose)
            or prior != training_crop_staged_plan(root, work, state, settings, deadline)):
        return None
    run = f"fast_c{state['cycle']+1:03d}_deadline_bounded_training_crop_staged"
    if ((arm["source"], arm["run"], arm["recovery_full_resolution_offset"])
            != (source, run, prior["recovery_full_resolution_offset"])
            or not arm["checkpoint"] or arm["net"] < prior["minimum_net"]
            or not retains_cut_dose(arm["cuts"], dose["target"], prior["cut_cadence"], .98)):
        return None
    checkpoint = complete_checkpoint(root / run, arm["step"])
    if (not checkpoint or str(checkpoint.resolve()) != arm["checkpoint"]
            or not acceptable(root / run, arm["step"], settings["max_loss"], settings["min_top1"])):
        return None
    elapsed = arm["finished_at"] - read(phase / "phase_clock.json")["wall_start"] + prior["calibration_seconds"]
    rate = arm["net"] * 3600 / elapsed if elapsed > 0 else 0.
    incumbent = state["deadline_policy"].get("post_stop_split", {}).get("candidate_rate", 0.)
    if not 0 < rate < incumbent < math.inf or elapsed >= CONTINUOUS_CE_SECONDS:
        return None
    return {**prior, "saved_endpoint": arm["checkpoint"], "saved_candidate_rate": rate}


def training_crop_average_plan(root, work, state, settings, deadline):
    """Try a fixed-mask weight average only from the two verified saved candidate endpoints."""
    stopped = work / TRAINING_CROP_STAGED_TAIL_RESULT
    phase = work / "bounded_training_crop_average_source"
    if (deadline is None or deadline - time.time() <= SPLIT_EXTENSION_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not stopped.is_file() or not (phase / "average.json").is_file() or (work / "accepted.json").is_file()):
        return None
    failure, prior = read(stopped), read(work / TRAINING_CROP_STAGED_TAIL_PLAN)
    if ((failure["source"], failure["reason"]) != (state["checkpoint"], TRAINING_CROP_STAGED_TAIL_MISS)
            or prior != allocation_tail_plan(root, work, state, settings, deadline, staged=True)):
        return None
    source, step = read(phase / "average.json"), prior["tail_end"]
    run = root / f"{prior['source_run']}_tail_{step}"
    later, average = complete_checkpoint(run, step), complete_checkpoint(phase, step)
    arm = read(work / "bounded_training_crop_staged/arm.json")
    if ((source["accepted_parent"], source["earlier"], source["later"], source["checkpoint"], source["step"],
         source["live_weights"], source["weights"])
            != (state["checkpoint"], prior["endpoint"], str(later), str(average), step,
                state["live_weights"] - arm["net"], [.5, .5])
            or not (later / "halt.pt").samefile(average / "halt.pt") or (later / "model.pt").samefile(average / "model.pt")):
        return None
    metric = holdout(run)[step]
    if (not settings["min_top1"] - .002 <= metric["top1"] < settings["min_top1"]
            or not 0 < metric["loss"] <= settings["max_loss"]):
        return None
    tail_elapsed = (later / "meta.json").stat().st_mtime - read(work / "bounded_training_crop_staged_tail_clock.json")["wall_start"]
    if not 0 < tail_elapsed < math.inf or not 0 < source["setup_seconds"] < math.inf:
        return None
    return {**prior, "average": source["checkpoint"], "average_start": step, "average_end": step + 2 * RECOVERY_INTERVAL,
            "candidate_seconds": prior["candidate_seconds"] + tail_elapsed + source["setup_seconds"]}


def run_training_crop_average(root, work, state, settings, compute, cycle_clock, request):
    result = work / TRAINING_CROP_AVERAGE_RESULT
    if result.is_file():
        raise QualityStop(read(result)["reason"])
    if request != training_crop_average_plan(root, work, state, settings, compute.deadline):
        raise QualityStop("Saved average no longer matches the original pruning and recovery checkpoints")
    clock = work / "bounded_training_crop_average_clock.json"
    if not clock.is_file():
        record(clock, {**meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    started = read(clock)

    def time_left():
        remaining = compute.checkpoint()
        available = min(SPLIT_EXTENSION_SECONDS - charged_since(compute, started, remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Averaged recovery reached its time allowance")
        return available

    recipe = allocation_tail_recipe(settings, request, False, staged=True)
    start, end = request["average_start"], request["average_end"]
    lr, step_lr = profile_lr(recipe, state["step"])
    source = Path(request["average"])
    arm = read(work / "bounded_training_crop_staged/arm.json")
    options = {"gate": RecoveryGate(end - start, recipe["max_loss"], recipe["min_top1"]),
               "step_lr": step_lr, "eval_relative": True, "timeout": time_left, "label_smoothing": 0.,
               "train_img_size": recipe["bounded_train_img_size"], **recovery_resolution_switch(recipe, state["step"])}
    for key, option in (("bounded_grad_clip", "grad_clip"), ("bounded_drop_rate", "model_drop_rate")):
        if key in recipe:
            options[option] = recipe[key]
    try:
        checkpoint = train(f"{arm['run']}_average_{end}", root, source, None, start, end - start, lr=lr,
                           before_launch=lambda: check_launch(root, compute, 0), training_options=options)
        run = checkpoint.parents[1]
        if checkpoint != complete_checkpoint(run, end).resolve() or not same_checkpoint_masks(source, checkpoint):
            raise ValueError("Averaged recovery changed the checkpoint step or mask")
        net = state["live_weights"] - round(recipe["prunable_weights"] / compression(run, end))
        if net < request["minimum_net"] or not acceptable(run, end, recipe["max_loss"], recipe["min_top1"]):
            raise QualityStop("Averaged recovery missed its absolute holdout or net removal minimum")
        elapsed = (checkpoint / "meta.json").stat().st_mtime - started["wall_start"] + request["candidate_seconds"]
        recovery = {**arm["recovery"], "step": end, "steps": end - state["step"], "status": "passed",
                    "run": run.name, "checkpoint": str(checkpoint), "outcome": {"offset": end - state["step"], "status": "passed"}}
        arm = {**arm, "checkpoint": str(checkpoint), "step": end, "run": run.name, "net": net,
               "reason": "extension_accepted", "recovery": recovery}
        if not 0 < elapsed < math.inf or not qualify(root, work, state, recipe, compute, arm, time_left):
            raise QualityStop("Averaged recovery failed matched holdout")
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        if (isinstance(exc, RuntimeError) and not isinstance(exc, (TrialTimeLimit, TrainingInputsError, QualityStop))
                and "safety stop recorded" not in str(exc)):
            raise
        record(result, {"source": state["checkpoint"], "reason": str(exc)})
        raise QualityStop(str(exc)) from exc
    tier = {key: arm["bounded_cut"][key] for key in ("sha256", "risk_cap")}
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock,
                                   {**request, "pool_tier": tier, "control_end": end}, arm, net * 3600 / elapsed,
                                   saved_reference=True)


def numeric_recovery_window(pair, audit, duplicate, max_loss, min_top1):
    """Resolve a sub-variation CE miss from both complete endpoints at higher precision."""
    window, candidate, control = pair["window"], audit["candidate"], audit["control"]
    if (pair["passed"] or [row["passed"] for row in window] != [True, True, False]
            or window[-1]["top1_gap"] < -.005 or audit["precision"] != "deterministic_fp32"
            or audit["duplicate_control_ce"] != duplicate or audit["original_gap"] != window[-1]["ce_gap"]
            or not 0 < window[-1]["ce_gap"] - .005 <= abs(duplicate[1] - duplicate[0])):
        return None
    ce_gap, top1_gap = candidate["loss"] - control["loss"], candidate["top1"] - control["top1"]
    if (not audit["passed"] or (candidate["n"], control["n"]) != (10000, 10000)
            or not all(math.isfinite(row[key]) for row in (candidate, control) for key in ("loss", "top1"))
            or not 0 <= candidate["loss"] <= max_loss or candidate["top1"] < min_top1 or ce_gap > .005 or top1_gap < -.005):
        return None
    return [*window[:2], {**window[-1], "ce_gap": ce_gap, "top1_gap": top1_gap, "passed": True}]


def training_crop_numeric_plan(root, work, state, settings, deadline):
    stopped = work / TRAINING_CROP_AVERAGE_RESULT
    audit_path = work / "bounded_numeric_pair_check/complete.json"
    if not stopped.is_file() or not audit_path.is_file() or (work / "accepted.json").is_file():
        return None
    failure, original, audit = read(stopped), read(work / TRAINING_CROP_AVERAGE_PLAN), read(audit_path)
    if ((failure["source"], failure["reason"]) != (state["checkpoint"], TRAINING_CROP_AVERAGE_PAIRED_MISS)
            or original != training_crop_average_plan(root, work, state, settings, deadline)):
        return None
    step = original["average_end"]
    run = root / f"{original['source_run']}_average_{step}"
    pair_path = work / f"{run.name}_pair.json"
    checkpoint, pair = complete_checkpoint(run, step), read(pair_path)
    controls = pair["controls"]
    recipe = allocation_tail_recipe(settings, original, False, staged=True)
    schedule, _ = control_schedule(recipe, state["step"])
    if (len(controls) != 2 or (pair["source"], pair["checkpoint"], pair["control_schedule"])
            != (state["checkpoint"], str(checkpoint), schedule["control_schedule"])
            or verified_control_end(controls, state, schedule) != step
            or (audit["source"], audit["pair"], audit["step"], audit["candidate"]["checkpoint"], audit["control"]["checkpoint"])
            != (state["checkpoint"], str(pair_path), step, str(checkpoint), controls[-1]["checkpoint"])
            or not acceptable(run, step, settings["max_loss"], settings["min_top1"])):
        return None
    passes, measured = matched_window(holdout(run), control_reference(controls), step)
    if passes or measured != pair["window"]:
        return None
    shared = controls[0]["end"]
    duplicate = [holdout(Path(row["checkpoint"]).parents[1])[shared]["loss"] for row in controls]
    verified = numeric_recovery_window(pair, audit, duplicate, settings["max_loss"], settings["min_top1"])
    if verified is None:
        return None
    return {**original, "endpoint": str(checkpoint), "qualification": {**pair, "window": verified, "passed": True,
            "numeric_check": str(audit_path), "original_comparison": str(pair_path)}}


def publish_training_crop_numeric(root, work, state, settings, compute, cycle_clock, request):
    if request != training_crop_numeric_plan(root, work, state, settings, compute.deadline):
        raise QualityStop("Precise endpoint evaluation no longer matches the original saved pair")
    endpoint = Path(request["endpoint"])
    run, step = endpoint.parents[1], request["average_end"]
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step))
    average_seconds = (endpoint / "meta.json").stat().st_mtime - read(work / "bounded_training_crop_average_clock.json")["wall_start"]
    seconds = request["candidate_seconds"] + average_seconds
    original = read(work / "bounded_training_crop_staged/arm.json")
    if (net < request["minimum_net"] or not 0 < average_seconds < math.inf
            or not same_checkpoint_masks(Path(original["checkpoint"]), endpoint)):
        raise QualityStop("Precise endpoint evaluation lacks the verified pruning dose")
    recipe = allocation_tail_recipe(settings, request, False, staged=True)
    recovery = {**original["recovery"], "step": step, "steps": step - state["step"], "status": "passed",
                "run": run.name, "checkpoint": str(endpoint), "outcome": {"offset": step - state["step"], "status": "passed"}}
    arm = {**original, "checkpoint": str(endpoint), "step": step, "run": run.name, "net": net,
           "reason": "extension_accepted", "recovery": recovery}
    name = f"{run.name}_fp32_pair.json"
    record(work / name, request["qualification"])
    tier = {key: arm["bounded_cut"][key] for key in ("sha256", "risk_cap")}
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock,
                                   {**request, "pool_tier": tier, "qualified_pair": name, "control_end": step},
                                   arm, net * 3600 / seconds, saved_reference=True)


def long_window_plan(root, work, state, settings, deadline):
    """Keep the wider dose when early compact windows exhaust the signed allowance."""
    stopped = work / "bounded_pace_trial.json"
    if (deadline is None or deadline - time.time() <= CONTINUOUS_CE_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not stopped.is_file() or (work / "accepted.json").is_file() or "pruning_calibration_config" not in settings):
        return None
    failure, original = read(stopped), read(work / "bounded_plan.json")
    trial, policy = original.get("pace_trial"), state["deadline_policy"]
    source, anchor, dose = state["checkpoint"], state["step"], policy["dose"]
    cadence = original.get("cut_cadence")
    if (not trial or not trial.get("same_dose_cadence") or cadence not in COMPACT_PLAIN_CE_CADENCES
            or (failure.get("source"), failure.get("dose"), failure.get("cut_cadence"), failure.get("reason"))
            != (source, dose, cadence, "Bounded cut cannot reach its frozen net minimum")
            or failure.get("passed") is not False or failure.get("failures")
            or original["source"] != source or original["dose"] != dose or dose["budget"] != .05
            or not policy.get("comparison_complete") or not policy.get("repair_recent_defrost")
            or policy.get("bounded_train_img_size") != 160 or policy.get("defrost_ratio") != TRIMMED_DEFROST):
        return None
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_bounded_pace_longer_cadence_curvature"
    config = read(run / "config.json")
    if (config["init"]["ckpt"] != source or config["aug"]["train_img_size"] != 160
            or config["aug"]["img_size"] != 224 or config["prune"]["budget_pos"] != dose["budget"]):
        return None
    events = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in events if row["kind"] == "prune"]
    stops = [row for row in events if row["kind"] == "bounded_net_shortfall"]
    interval = BOUNDED_SCHEDULE[cadence][0]
    target, ratio = dose["target"], policy["defrost_ratio"]
    if (not 3 <= len(cuts) < cadence or len(stops) != 1
            or [row["step"] for row in cuts] != [anchor + i * interval for i in range(len(cuts))]
            or not cuts[-1]["step"] < config["train"]["full_resolution_after"]
            or (cuts[0].get("first_mask_sha256"), cuts[0]["pos_n"]) != (config["prune"]["bounded_digest"], target)
            or any(not 0 < row["pos_n"] <= target or row["risk_cap"] != dose["risk_cap"] for row in cuts)
            or sum(row["pos_n"] < target and row["budget_pos"] == .05
                   and .05 < (row["pos_min_target_spend"] or 0.) < math.inf for row in cuts[1:]) < 2):
        return None
    net_per_window = target - round(ratio * target)
    bound = sum(row["pos_n"] - round(ratio * row["pos_n"]) for row in cuts) + (cadence - len(cuts)) * net_per_window
    if ((stops[0]["step"], stops[0]["maximum_net"], stops[0]["minimum_net"])
            != (cuts[-1]["step"], bound, trial["minimum_net"]) or bound >= trial["minimum_net"]):
        return None
    return {"source": source, "dose": dose, "cut_cadence": LONG_WINDOW_CADENCE, "defrost_ratio": ratio,
            "minimum_net": math.ceil(.98 * LONG_WINDOW_CADENCE * net_per_window), "risk_backfill_caps": [],
            "train_img_size": 224, "observed_compact_cuts": len(cuts),
            "minimum_arm_rate": max(trial["minimum_arm_rate"], .75 * original["pace_before"]["required"])}


def long_window_endpoint_plan(root, work, state, settings, deadline):
    """Spend the remainder of the original longer comparison on its saved control."""
    stopped = work / LONG_WINDOW_RESULT
    phase = work / "bounded_long_window"
    if not stopped.is_file() or not (phase / "arm.json").is_file() or (work / "accepted.json").is_file():
        return None
    failure, original, arm = read(stopped), read(work / LONG_WINDOW_PLAN), read(phase / "arm.json")
    if ((failure["source"], failure["dose"]) != (state["checkpoint"], original["dose"])
            or failure["reason"] not in {"Longer gradient-window trial failed: Comparison time allowance exhausted",
                                         "Longer gradient-window trial failed: Continuous CE comparison reached its time allowance"}
            or original != long_window_plan(root, work, state, settings, deadline)):
        return None
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_bounded_long_window"
    if (arm["source"] != state["checkpoint"] or arm["run"] != run.name or not arm["checkpoint"]
            or arm["net"] < original["minimum_net"]
            or not retains_cut_dose(arm["cuts"], original["dose"]["target"], original["cut_cadence"], .98)):
        return None
    if (str(complete_checkpoint(run, arm["step"]).resolve()) != arm["checkpoint"]
            or not acceptable(run, arm["step"], settings["max_loss"], settings["min_top1"])):
        return None
    elapsed = arm["finished_at"] - read(phase / "phase_clock.json")["wall_start"]
    rate = arm["net"] * 3600 / elapsed if elapsed > 0 else 0.
    if not original["minimum_arm_rate"] <= rate < math.inf or elapsed >= CONTINUOUS_CE_SECONDS:
        return None
    return {**original, "saved_endpoint": arm["checkpoint"], "saved_candidate_rate": rate}


def long_window_recovery_plan(root, work, state, settings, deadline):
    """Keep the wider mask for a short fixed-mask recovery after a close absolute miss."""
    stopped = work / LONG_WINDOW_RESULT
    phase = work / "bounded_long_window"
    if not stopped.is_file() or not (phase / "arm.json").is_file() or (work / "accepted.json").is_file():
        return None
    failure, original, arm = read(stopped), read(work / LONG_WINDOW_PLAN), read(phase / "arm.json")
    if ((failure["source"], failure["dose"], failure["reason"]) != (
            state["checkpoint"], original["dose"], "Longer gradient-window trial failed: full-count recovery or throughput")
            or original != long_window_plan(root, work, state, settings, deadline)
            or arm["checkpoint"] is not None or arm["reason"] not in {"integrated_trend_stop", "integrated_plateau", "integrated_ceiling"}):
        return None
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_bounded_long_window"
    saved = verified_window_checkpoint(run, phase, state, settings, original, arm)
    if saved is None:
        return None
    step = arm["step"]
    history = holdout(run)
    recent_rows = [history[point] for point in range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL)]
    top1 = [row["top1"] for row in recent_rows]
    if (top1[-1] < settings["min_top1"] - .003 or max(top1) < settings["min_top1"] - .0015
            or any(not 0 < row["loss"] <= settings["max_loss"] for row in recent_rows)
            or all(value >= settings["min_top1"] for value in top1)):
        return None
    updates = RECOVERY_INTERVAL * (1 + max(index for index, value in enumerate(top1) if value < settings["min_top1"]))
    checkpoint, elapsed = saved
    return {**original, "endpoint": str(checkpoint), "tail_start": step, "tail_end": step + updates,
            "candidate_seconds": elapsed, "cut_run": run.name}


def verified_window_checkpoint(run, phase, state, settings, original, arm):
    step, cadence, dose, ratio = arm["step"], original["cut_cadence"], original["dose"], original["defrost_ratio"]
    cuts, returns = arm["cuts"], arm["defrosts"]
    if ((arm["source"], arm["run"]) != (state["checkpoint"], run.name)
            or step - state["step"] < bounded_recovery_minimum(cadence)
            or not retains_cut_dose(cuts, dose["target"], cadence, .98) or len(returns) != cadence
            or any(row["restored"] != round(ratio * cut["pos_n"]) for row, cut in zip(returns, cuts, strict=True))):
        return None
    checkpoint = complete_checkpoint(run, step).resolve()
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step))
    if net < original["minimum_net"]:
        return None
    scheduled = sum(cut["pos_n"] - restored["restored"] for cut, restored in zip(cuts, returns, strict=True))
    if scheduled != net and not saved_mask_removals_match(Path(state["checkpoint"]), checkpoint,
                                                          settings["prunable_weights"], state["live_weights"],
                                                          state["live_weights"] - net, scheduled):
        return None
    elapsed = (checkpoint / "meta.json").stat().st_mtime - read(phase / "phase_clock.json")["wall_start"]
    return (checkpoint, elapsed) if 0 < elapsed < math.inf else None


def long_window_average_plan(root, work, state, settings, deadline):
    stopped = work / LONG_WINDOW_RECOVERY_RESULT
    if not stopped.is_file() or (work / "accepted.json").is_file():
        return None
    failure, original = read(stopped), read(work / LONG_WINDOW_RECOVERY_PLAN)
    if ((failure["source"], failure["reason"]) != (state["checkpoint"], TRAINING_CROP_STAGED_TAIL_MISS)
            or original != long_window_recovery_plan(root, work, state, settings, deadline)):
        return None
    step = original["tail_end"]
    run = root / f"{original['cut_run']}_tail_{step}"
    endpoint = complete_checkpoint(run, step).resolve()
    metric = holdout(run)[step]
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step))
    if (metric["top1"] < settings["min_top1"] - .005 or not 0 < metric["loss"] <= settings["max_loss"]
            or net < original["minimum_net"] or not same_checkpoint_masks(Path(original["endpoint"]), endpoint)):
        return None
    clock = read(work / "bounded_long_window/recovery_clock.json")
    spent = (endpoint / "meta.json").stat().st_mtime - clock["wall_start"]
    if not 0 < spent < math.inf:
        return None
    # Charge both failed and new recovery time while keeping a floor above the accepted route.
    accepted_rate = state["deadline_policy"]["post_stop_split"]["candidate_rate"]
    return {**original, "endpoint": str(endpoint), "tail_start": step, "tail_end": step + 3 * RECOVERY_INTERVAL,
            "candidate_seconds": original["candidate_seconds"] + spent, "recovery_weight_average_every": RECOVERY_INTERVAL,
            "minimum_arm_rate": max(.95 * original["minimum_arm_rate"], 1.15 * accepted_rate)}


def saved_long_window_average(root, work, state, settings, request):
    failure = read(work / LONG_WINDOW_AVERAGE_RESULT)
    if (failure["source"], failure["reason"]) != (state["checkpoint"], LONG_WINDOW_RATE_OR_PAIR_MISS):
        return False
    step = request["tail_end"]
    run = root / f"{request['cut_run']}_averaged_tail_{step}"
    pair = work / f"{run.name}_pair.json"
    if (pair.is_file() and not read(pair)["passed"]) or not (run / "ckpt" / f"step_{step:08d}" / "meta.json").is_file():
        return False
    complete_checkpoint(run, step)
    return acceptable(run, step, settings["max_loss"], settings["min_top1"])


def averaged_window_plan(root, work, state, settings, deadline):
    """Keep the verified opening and 64-update windows after the 35-cut mask misses quality."""
    failure = work / LONG_WINDOW_AVERAGE_RESULT
    if not failure.is_file() or (work / "accepted.json").is_file():
        return None
    receipt = read(failure)
    if (receipt["source"], receipt["reason"]) != (state["checkpoint"], TRAINING_CROP_STAGED_TAIL_MISS):
        return None
    wider = long_window_average_plan(root, work, state, settings, deadline)
    if wider is None or wider["cut_cadence"] != LONG_WINDOW_CADENCE:
        return None
    step = wider["tail_end"]
    run = root / f"{wider['cut_run']}_averaged_tail_{step}"
    endpoint = complete_checkpoint(run, step)
    if (acceptable(run, step, settings["max_loss"], settings["min_top1"])
            or not same_checkpoint_masks(Path(wider["endpoint"]), endpoint)):
        return None
    cut = read(work / "bounded_long_window/arm.json")["bounded_cut"]
    dose, ratio = wider["dose"], wider["defrost_ratio"]
    if cut["risk_cap"] != dose["risk_cap"] or not cut.get("sha256") or not Path(cut["pack"]).is_file():
        return None
    target = AVERAGED_WINDOW_CADENCE * (dose["target"] - round(ratio * dose["target"]))
    prior_rate = state["deadline_policy"]["post_stop_split"]["candidate_rate"]
    return {"source": state["checkpoint"], "dose": dose, "cut_cadence": AVERAGED_WINDOW_CADENCE,
            "defrost_ratio": ratio, "minimum_net": math.ceil(.98 * target), "risk_backfill_caps": [],
            "train_img_size": wider["train_img_size"], "in_process_averaging": True,
            "minimum_arm_rate": max(1.15 * prior_rate, .90 * wider["minimum_arm_rate"]),
            "pool_tier": {key: cut[key] for key in ("pack", "sha256", "risk_cap")}}


def averaged_window_tail_plan(root, work, state, settings, deadline):
    """Finish a close 31-cut quality miss using the complete mask and existing averaging boundary."""
    path = work / AVERAGED_WINDOW_RESULT
    phase = work / "bounded_averaged_window"
    if not path.is_file() or not (phase / "arm.json").is_file() or (work / "accepted.json").is_file():
        return None
    failure, original, arm = read(path), read(work / AVERAGED_WINDOW_PLAN), read(phase / "arm.json")
    if ((failure["source"], failure["dose"]) != (state["checkpoint"], original["dose"])
            or original != averaged_window_plan(root, work, state, settings, deadline)):
        return None
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_bounded_averaged_window"
    step = arm["step"]
    if not (run / "ckpt" / f"step_{step:08d}" / "meta.json").is_file():
        return None
    saved = verified_window_checkpoint(run, phase, state, settings, original, arm)
    if saved is None:
        return None
    checkpoint, elapsed = saved
    points = list(range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL))
    events = complete_metric_lines((run / "metrics.jsonl").read_bytes())
    if not set(points) <= {row["step"] for _, row in events if row["kind"] == "recovery_weight_average"}:
        return None
    kind = failure["reason"].removeprefix("Averaged 64-update-window trial failed: ")
    history = holdout(run)
    top1, losses = ([history[point][key] for point in points] for key in ("top1", "loss"))
    if not all(math.isfinite(value) for value in top1 + losses):
        return None
    if kind == "full-count recovery or throughput" and arm["checkpoint"] is None:
        if (arm["reason"] not in {"integrated_trend_stop", "integrated_plateau", "integrated_ceiling"}
                or not averaged_top1_in_grace_band(top1, settings["min_top1"])
                or not all(0 < loss <= settings["max_loss"] for loss in losses)):
            return None
        failed = [index for index, value in enumerate(top1) if value < settings["min_top1"]]
    elif kind == "matched holdout" and arm["checkpoint"] == str(checkpoint):
        pair_path = work / f"{run.name}_pair.json"
        if not pair_path.is_file():
            return None
        pair = read(pair_path)
        window = pair["window"]
        if ((pair["source"], pair["checkpoint"], pair["passed"]) != (state["checkpoint"], str(checkpoint), False)
                or [row["step"] for row in window] != points or not acceptable(run, step, settings["max_loss"], settings["min_top1"])
                or any(not row["ce_gap"] <= .0065 or not row["top1_gap"] >= -.006 for row in window)):
            return None
        failed = [index for index, row in enumerate(window) if not row["passed"]]
    else:
        return None
    if not failed:
        return None
    return {**original, "endpoint": str(checkpoint), "tail_start": step, "tail_end": step + RECOVERY_INTERVAL * (1 + max(failed)),
            "candidate_seconds": elapsed, "cut_run": run.name, "recovery_weight_average_every": RECOVERY_INTERVAL,
            "averaged_window_tail": True, "fixed_tail_lr": 1e-5}


def averaged_window_settle_plan(root, work, state, settings, deadline):
    """Let a markedly improved fixed mask finish its first passing rolling window."""
    failure = work / AVERAGED_WINDOW_TAIL_RESULT
    if not failure.is_file() or (work / "accepted.json").is_file():
        return None
    receipt, original = read(failure), read(work / AVERAGED_WINDOW_TAIL_PLAN)
    if ((receipt["source"], receipt["reason"]) != (state["checkpoint"], TRAINING_CROP_STAGED_TAIL_MISS)
            or original != averaged_window_tail_plan(root, work, state, settings, deadline)):
        return None
    step = original["tail_end"]
    run = root / f"{original['cut_run']}_tail_{step}"
    checkpoint = complete_checkpoint(run, step).resolve()
    history = holdout(run)
    points = list(range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL))
    top1 = [history[point]["top1"] for point in points]
    failed = [point for point, value in zip(points, top1, strict=True) if value < settings["min_top1"]]
    previous_loss = holdout(Path(original["endpoint"]).parents[1])[original["tail_start"]]["loss"]
    if (len(failed) != 1 or failed[0] == step or min(top1) < settings["min_top1"] - .001
            or not 0 < history[step]["loss"] <= previous_loss - .003
            or not same_checkpoint_masks(Path(original["endpoint"]), checkpoint)):
        return None
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step))
    clock = read(work / "bounded_averaged_window/averaging_clock.json")
    spent = (checkpoint / "meta.json").stat().st_mtime - clock["wall_start"]
    elapsed = original["candidate_seconds"] + spent
    if (net < original["minimum_net"] or not 0 < spent < math.inf
            or 3600 * net / original["minimum_arm_rate"] - elapsed < 350):
        return None
    return {**original, "endpoint": str(checkpoint), "tail_start": step, "tail_end": step + 4 * RECOVERY_INTERVAL,
            "minimum_end": failed[0] + 3 * RECOVERY_INTERVAL, "candidate_seconds": elapsed, "settle_run": run.name}


def rank_window_after_incumbent(root, work, state, settings, deadline):
    """Keep the verified wider opening available when both original recovery recipes miss accuracy."""
    fallback = work / "bounded_incumbent_curvature/arm.json"
    if deadline is None or (work / "accepted.json").is_file() or not fallback.is_file():
        return None
    arm = read(fallback)
    prior = state["deadline_policy"]
    source, cycle, dose = state["checkpoint"], state["cycle"] + 1, prior["dose"]
    run = f"fast_c{cycle:03d}_deadline_bounded_incumbent_curvature"
    if ((arm["source"], arm["run"], arm["checkpoint"], arm.get("cut_cadence"), arm.get("defrost_ratio"), arm["target"])
            != (source, run, None, TRIMMED_SPLIT_CADENCE, TRIMMED_DEFROST, dose["target"])
            or arm["reason"] not in {"integrated_plateau", "integrated_trend_stop", "integrated_ceiling"}):
        return None
    remaining = deadline - arm["finished_at"]
    if not 0 < remaining < math.inf:
        return None
    required = (state["live_weights"] - settings["prunable_weights"] // 20) * 3600 / remaining
    proposal = rank_recovery_proposal(root, work, {**state, "cycle": cycle, "previous_checkpoint": source}, settings, required)
    if proposal is None or remaining < proposal[1]["comparison_seconds"] + CHECKPOINT_GRACE_SECONDS:
        return None
    pack = work / "bounded_margin/curvature/calibration.pt"
    sidecar = pack.with_suffix(".json")
    if not pack.is_file() or not sidecar.is_file():
        return None
    prior_arm = read(work / "bounded_pace_margin_recovery_curvature/arm.json")
    calibration, cut = read(sidecar), prior_arm["bounded_cut"]
    if ((calibration["source"], calibration["target"], calibration["budget"], calibration["risk_cap"],
         calibration["train_img_size"], calibration["label_smoothing"], calibration["initial_cut"]["pos_n"], calibration["sha256"])
            != (source, dose["target"], dose["budget"], dose["risk_cap"], 224, 0., dose["target"], cut["sha256"])
            or Path(cut["pack"]).resolve() != pack.resolve()):
        return None
    opening_seconds = sidecar.stat().st_mtime - (work / MARGIN_STARTUP_PLAN).stat().st_mtime
    if not 0 < opening_seconds < math.inf:
        return None
    return {**proposal[1], "source": source, "dose": dose, "defrost_ratio": TRIMMED_DEFROST,
            "train_img_size": 224, "risk_backfill_caps": [], "in_process_averaging": True, "calibration_seconds": opening_seconds,
            "pool_tier": {"pack": str(pack.resolve()), "sha256": cut["sha256"], "risk_cap": dose["risk_cap"]}}


def margin_window_plan(root, work, state, settings, deadline):
    """Use the verified full-resolution opening when the narrow fallback cannot deliver."""
    rank = rank_window_after_incumbent(root, work, state, settings, deadline)
    if rank is not None:
        return rank
    incumbent_path = work / INCUMBENT_RECOVERY_PATH
    if not incumbent_path.is_file() or (work / "accepted.json").is_file() or deadline is None:
        return None
    incumbent = read(incumbent_path)
    prior = state["deadline_policy"]
    dose, cadence, ratio = incumbent["dose"], incumbent["cut_cadence"], incumbent["defrost_ratio"]
    if (incumbent["source"], incumbent["method"], dose, cadence, ratio) != (
            state["checkpoint"], "curvature", prior["dose"], TRIMMED_SPLIT_CADENCE, TRIMMED_DEFROST):
        return None
    cycle = state["cycle"] + 1
    run = root / f"fast_c{cycle:03d}_deadline_bounded_incumbent_after_comparison_curvature"
    if not (run / "config.json").is_file() or not (run / "metrics.jsonl").is_file():
        return None
    config = read(run / "config.json")
    if (config["init"]["ckpt"], config["prune"]["adaptive_cut_target"], config["defrost"]["ratio"]) != (
            state["checkpoint"], dose["target"], ratio) or config["defrost"].get("repair_recent") is not True:
        return None
    events = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in events if row["kind"] == "prune"]
    returns = [row for row in events if row["kind"] == "defrost"]
    every, offset, _ = BOUNDED_SCHEDULE[cadence]
    target = dose["target"]
    if (not 2 <= len(cuts) <= cadence or [row["step"] for row in cuts] != [state["step"] + i * every for i in range(len(cuts))]
            or any(not 0 <= row["pos_n"] <= target or row["risk_cap"] != dose["risk_cap"] for row in cuts)
            or len(returns) > len(cuts) or any((row["step"], row["restored"]) != (cut["step"] + offset, round(ratio * cut["pos_n"]))
                                              for row, cut in zip(returns, cuts[:len(returns)], strict=True))):
        return None
    per_cut = target - round(ratio * target)
    maximum = sum(row["pos_n"] - round(ratio * row["pos_n"]) for row in cuts) + (cadence - len(cuts)) * per_cut
    floor = math.ceil(.98 * cadence * per_cut)
    terminal = work / "bounded_incumbent_after_comparison_curvature/arm.json"
    outcome = read(terminal) if terminal.is_file() else {}
    failed = (outcome.get("source"), outcome.get("run"), outcome.get("checkpoint")) == (state["checkpoint"], run.name, None)
    if maximum >= floor and not failed:
        return None
    remaining = incumbent["clock"]["remaining_seconds"]
    required = (state["live_weights"] - settings["prunable_weights"] // 20) * 3600 / max(1., remaining)
    match = margin_recovery_proposal(root, {**state, "cycle": cycle, "previous_checkpoint": state["checkpoint"]}, settings, required)
    if match is None or match[0] != dose or "averaged_recovery_rank_temperature" in match[1]:
        return None
    tested = read(work / AVERAGED_WINDOW_SETTLE_PLAN)
    return {**match[1], "source": state["checkpoint"], "dose": dose, "defrost_ratio": ratio,
            "train_img_size": tested["train_img_size"], "risk_backfill_caps": [], "pool_tier": tested["pool_tier"],
            "in_process_averaging": True, "fallback_maximum_net": maximum, "fallback_minimum_net": floor}


def moving_rank_window_plan(root, work, state, settings, deadline):
    """Use a same-parent rank comparison if the recovery-only arm failed and the baseline is exhausted."""
    fallback = work / "bounded_defrost_baseline_curvature/arm.json"
    blocker = work / "bounded_blocker.json"
    exhausted = work / INCUMBENT_RECOVERY_PATH
    source, cycle = state["checkpoint"], state["cycle"] + 1
    former_path = work / "bounded_margin_window/arm.json"
    if (deadline is None or (work / "accepted.json").is_file() or not former_path.is_file()
            or not any(path.is_file() for path in (fallback, blocker, exhausted))):
        return None
    if fallback.is_file():
        later = read(fallback)
        run = f"fast_c{cycle:03d}_deadline_bounded_defrost_baseline_curvature"
        if (later.get("source"), later.get("run")) != (source, run):
            return None
        if endpoint := later.get("checkpoint"):
            pair_path = work / f"{run}_pair.json"
            if not blocker.is_file() or read(blocker).get("source") != source or not pair_path.is_file():
                return None
            pair = read(pair_path)
            if (pair.get("source"), pair.get("checkpoint"), pair.get("passed")) != (source, endpoint, False):
                return None
    elif blocker.is_file():
        if read(blocker).get("source") != source:
            return None
    else:
        incumbent = work / "bounded_incumbent_curvature/arm.json"
        if not incumbent.is_file() or read(exhausted).get("source") != source:
            return None
        failed = read(incumbent)
        if ((failed.get("source"), failed.get("run"), failed.get("checkpoint"))
                != (source, f"fast_c{cycle:03d}_deadline_bounded_incumbent_curvature", None)):
            return None
    former = read(former_path)
    remaining = deadline - former["finished_at"]
    if not 0 < remaining < math.inf:
        return None
    reference = {**state, "cycle": cycle, "previous_checkpoint": source}
    needed = state["live_weights"] - settings["prunable_weights"] // 20
    proposal = moving_rank_proposal(root, work, reference, settings, needed * 3600 / remaining)
    if proposal is None or remaining < proposal[1]["comparison_seconds"] + CHECKPOINT_GRACE_SECONDS:
        return None
    dose, rank = proposal
    initial = read(work / MARGIN_WINDOW_PLAN)
    pack = Path(initial["pool_tier"]["pack"])
    if (not pack.is_file() or (initial["source"], initial["dose"], initial["pool_tier"]["sha256"])
            != (source, dose, former["bounded_cut"]["sha256"])):
        return None
    return {**rank, "source": source, "dose": dose, "train_img_size": 224, "risk_backfill_caps": [],
            "pool_tier": initial["pool_tier"], "calibration_seconds": initial["calibration_seconds"],
            "in_process_averaging": True}


def partial_defrost_resume_plan(root, work, state, settings, deadline, *, now=None):
    """Recover a full retained dose interrupted during a near-passing fixed-mask tail."""
    now = time.time() if now is None else now
    phase = work / "bounded_defrost_baseline_curvature"
    saved = work / PARTIAL_DEFROST_RESUME_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (
            25 if saved.is_file() else PARTIAL_DEFROST_RESUME_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", PARTIAL_DEFROST_RESUME_RESULT))
            or not all(path.is_file() for path in (work / MOVING_RANK_WINDOW_RESULT, work / "bounded_blocker.json",
                                                   phase / "recovery_plan.json"))):
        return None
    source, start = state["checkpoint"], state["step"]
    prior = state.get("deadline_policy", {})
    if (prior.get("active"), prior.get("cut_cadence"), prior.get("budget_carry"), prior.get("defrost_ratio")) != (
            "curvature", TRIMMED_SPLIT_CADENCE, True, TRIMMED_DEFROST):
        return None
    dose, cadence = prior["dose"], prior["cut_cadence"]
    failure = read(work / MOVING_RANK_WINDOW_RESULT)
    blocker = read(work / "bounded_blocker.json")
    if (failure.get("source"), failure.get("dose"), blocker.get("source")) != (source, dose, source):
        return None
    if not saved.is_file() and blocker.get("reason") not in {"Comparison time allowance exhausted", BOUNDED_COMPARISON_TIMEOUT}:
        return None
    run = root / f"fast_c{state['cycle'] + 1:03d}_deadline_bounded_defrost_baseline_curvature"
    config_path, metrics = run / "config.json", run / "metrics.jsonl"
    pack = work / "bounded_base/curvature/calibration.pt"
    if not all(p.is_file() for p in (config_path, metrics, pack, pack.with_suffix(".json"))):
        return None
    recovery, config, calibration = read(phase / "recovery_plan.json"), read(config_path), read(pack.with_suffix(".json"))
    recipe, prune, defrost = recovery["recipe"], config["prune"], config["defrost"]
    interval, offset, _ = BOUNDED_SCHEDULE[cadence]
    last_cut = interval * (cadence - 1)
    initial = {"sha256": calibration.get("sha256"), "method": "curvature"}
    gates = {key: settings[key] for key in ("min_top1", "max_loss")}
    if ((recovery["source"], recovery["step"], recipe["cut_cadence"], recipe["recovery_profile"],
         recipe["defrost_ratio"], recipe["adaptive_cut_target"], config["run"], config["init"]["ckpt"],
         calibration.get("source")) != (source, start, cadence, "early", DEFROST, dose["target"], run.name, source, source)
            or not initial["sha256"]
            or any(recipe.get(key) != value or config["train"]["recovery"].get(key) != value for key, value in gates.items())
            or any(prune.get(key) != value for key, value in {
                "bounded_method": "curvature", "bounded_pack": str(pack), "bounded_digest": initial["sha256"],
                "bounded_budget_carry": True, "bounded_risk_cap": dose["risk_cap"], "budget_pos": dose["budget"],
                "adaptive_cut_target": dose["target"], "every": interval, "until_offset": last_cut}.items())
            or any(defrost.get(key) != value for key, value in {
                "ratio": DEFROST, "every": interval, "offset": offset, "until_offset": last_cut + offset,
                "repair_recent": True}.items())):
        return None
    checkpoints = sorted(p for p in (run / "ckpt").glob("step_*") if p.name.removeprefix("step_").isdecimal())
    if not checkpoints:
        return None
    step = int(checkpoints[-1].name.removeprefix("step_"))
    end = start + config["train"]["steps"]
    if not start + last_cut + offset < step <= end:
        return None
    checkpoint = complete_checkpoint(run, step)
    tracker = read(checkpoint / "meta.json").get("tracker") or {}
    if (tracker.get("bounded_initial") != initial
            or not all((checkpoint / f"{component}.pt").is_file() for component in ("pruner", "defroster"))):
        return None
    identity = {"source": source, "run": run.name, "dose": dose, "end": end, "sha256": initial["sha256"],
                "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()}
    if saved.is_file():
        frozen = {key: value for key, value in read(saved).items() if key != "clock"}
        if (all(frozen.get(key) == value for key, value in identity.items()) and frozen["step"] <= step):
            return frozen
        return None
    if tracker.get(RECOVERY_DECISION) is not None or (phase / "arm.json").is_file():
        return None
    events = [row for _, row in complete_metric_lines(metrics.read_bytes()) if row["step"] <= step]
    cuts = [row for row in events if row["kind"] == "prune"]
    returns = [row for row in events if row["kind"] == "defrost"]
    if (any(row["kind"] in {"safety_stop", "bounded_net_shortfall"} for row in events)
            or [row["step"] for row in cuts] != list(range(start, start + last_cut + 1, interval))
            or [row["step"] for row in returns] != list(range(start + offset, start + last_cut + offset + 1, interval))
            or not retains_cut_dose(cuts, dose["target"], cadence, .98)
            or not carried_cuts_fit_budget(cuts, dose["budget"], dose["target"], dose["risk_cap"],
                                           carry_multiplier=prune.get("bounded_budget_carry_multiplier"),
                                           signed_spend_margin=prune.get("signed_spend_margin", 0.))
            or not recent_defrost_matches(returns, cuts, DEFROST, offset)):
        return None
    recent_holdout = next((row for row in reversed(events) if row["kind"] == "holdout"), None)
    if (recent_holdout is None or not 0 <= step - recent_holdout["step"] < RECOVERY_INTERVAL
            or not gates["min_top1"] - .001 <= recent_holdout["top1"] <= 1.
            or not 0 < recent_holdout["loss"] <= gates["max_loss"]):
        return None
    net = sum(row["pos_n"] for row in cuts) - sum(row["restored"] for row in returns)
    return {**identity, "checkpoint": str(checkpoint), "step": step, "net": net}


def historical_curvature_plan(root, work, state, settings, deadline, *, now=None):
    """Re-test the last sustained curvature recipe after both saved recovery paths fail."""
    now = time.time() if now is None else now
    phase = work / HISTORICAL_CURVATURE_PLAN
    miss = work / PARTIAL_DEFROST_RESUME_RESULT
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if phase.is_file() else HISTORICAL_CURVATURE_SECONDS)
            or not miss.is_file() or read(miss).get("source") != state["checkpoint"]
            or any((work / name).is_file() for name in ("accepted.json", HISTORICAL_CURVATURE_RESULT))):
        return None
    comparable = []
    for row in recent(root, state["cycle"], 12):
        policy = row.get("deadline_policy", {})
        if ((policy.get("active"), policy.get("cut_cadence", CADENCE), policy.get("defrost_ratio", DEFROST),
             policy.get("recovery_profile", "baseline")) != ("curvature", CADENCE, DEFROST, "baseline")
                or any(policy.get(key) for key in ("budget_carry", "row_cut_fraction", "refresh_reconstruction",
                                                  "limit_compensation", "repair_recent_defrost", "recovery_weight_average_every"))):
            continue
        path = Path(row["checkpoint"]).parents[1] / "config.json"
        if not path.is_file():
            continue
        cfg = read(path)
        prune, aug, optim = cfg["prune"], cfg["aug"], cfg["optim"]
        dose = policy["dose"]
        if ((prune.get("bounded_method"), prune["budget_pos"], prune.get("bounded_risk_cap"), prune["every"], prune["budget_neg"])
                != ("curvature", dose["budget"], dose["risk_cap"], BOUNDED_SCHEDULE[CADENCE][0], 0.)
                or not 0 < dose["risk_cap"] < math.inf or prune["exclude_groups"] != ["stem"]
                or aug["img_size"] != 224 or aug.get("train_img_size") is not None
                or any(aug.get(key) for key in ("mixup", "cutmix")) or cfg["defrost"]["ratio"] != DEFROST
                or not 0 <= aug["smoothing"] < 1
                or (optim["lr"], optim["recovery_lr"], optim.get("clip_grad"))
                != (settings["training_lr"], settings["extension_lr"], None)):
            continue
        comparable.append((row, dose, aug["smoothing"], cfg["model"]["drop_rate"]))
    routine = [entry for entry in comparable if not entry[0]["deadline_policy"]["comparison_complete"]][-2:]
    if len(routine) != 2:
        return None
    (first, earlier_dose, earlier_smoothing, earlier_dropout), (last, dose, smoothing, dropout) = routine
    if (last["cycle"] != first["cycle"] + 1 or (dose, smoothing, dropout) != (earlier_dose, earlier_smoothing, earlier_dropout)
            or not last["live_weights"] * .9 <= state["live_weights"] <= last["live_weights"]
            or not any(row["cycle"] < first["cycle"] and row["deadline_policy"]["comparison_complete"]
                       and (tier, smoothed, dropped) == (dose, smoothing, dropout)
                       for row, tier, smoothed, dropped in comparable)):
        return None
    rates = [row["net_removed"] * 3600 / max(1., row["accepted_at"] - row["wall_start"]) for row in (first, last)]
    minimum = math.ceil(.98 * min(first["net_removed"], last["net_removed"]))
    recovery_profile = "baseline"
    followup = root / f"cycle_{last['cycle'] + 1:03d}"
    early, failed = (followup / f"bounded_{label}_curvature/arm.json" for label in ("pace_early", "incumbent"))
    if early.is_file() and failed.is_file():
        better, baseline = read(early), read(failed)
        run = root / f"fast_c{last['cycle'] + 1:03d}_deadline_bounded_pace_early_curvature"
        identity = (last["checkpoint"], dose["target"], dose["budget"], dose["risk_cap"])
        if (all((arm["source"], arm["target"], arm["budget_per_cut"], arm["bounded_cut"]["risk_cap"]) == identity
                for arm in (better, baseline))
                and baseline["checkpoint"] is None and baseline["reason"] == "integrated_safety_stop"
                and better["recovery_profile"] == "early" and better["run"] == run.name and better["checkpoint"]
                and better["net"] >= minimum and retains_cut_dose(better["cuts"], dose["target"], CADENCE, .95)
                and acceptable(run, better["step"], settings["max_loss"], settings["min_top1"])):
            recovery_profile = "early"
    return {"source": state["checkpoint"], "dose": dose, "smoothing": smoothing, "drop_rate": dropout,
            "minimum_net": minimum, "recovery_profile": recovery_profile,
            "reference_cycles": [first["cycle"], last["cycle"]], "reference_rates": rates}


def run_historical_curvature(root, work, state, settings, compute, cycle_clock, request):
    phase = work / HISTORICAL_CURVATURE_PLAN
    if not phase.is_file():
        record(phase, {**request, "clock": meter_stamp(compute, compute.checkpoint())})
    frozen = read(phase)
    if any(frozen.get(key) != value for key, value in request.items()):
        raise ValueError("Historical curvature trial differs from its verified plan")

    def time_left():
        remaining = compute.checkpoint()
        available = min(HISTORICAL_CURVATURE_SECONDS - charged_since(compute, frozen["clock"], remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Historical curvature comparison reached its allowance")
        return available

    recipe = {key: settings[key] for key in ("max_loss", "min_top1", "training_lr", "extension_lr",
                                             "dynamic_recovery", "prunable_weights")}
    if "extension_schedule" in settings:
        recipe["extension_schedule"] = settings["extension_schedule"]
    recipe.update(recovery_profile=request["recovery_profile"], cut_cadence=CADENCE, defrost_ratio=DEFROST,
                  bounded_label_smoothing=request["smoothing"], bounded_drop_rate=request["drop_rate"],
                  bounded_train_img_size=224)
    directory = work / "bounded_historical_curvature"
    directory.mkdir(exist_ok=True)
    dose = request["dose"]
    try:
        pack = prepare_pack(root, directory, state["checkpoint"], dose, compute, time_left, block=True, curvature=True,
                            label_smoothing=request["smoothing"], model_drop_rate=request["drop_rate"], train_img_size=224)
        opening = read(Path(pack["pack"]).with_suffix(".json"))["initial_cut"]["pos_n"]
        gross = opening + (CADENCE - 1) * dose["target"]
        returns = round(DEFROST * opening) + (CADENCE - 1) * round(DEFROST * dose["target"])
        if gross - returns < request["minimum_net"] or gross < math.ceil(.95 * CADENCE * dose["target"]):
            raise QualityStop("The historical opening leaves too little room for the minimum retained dose")
        arm = cut_arm(root, work, state, recipe, compute, directory.name, "curvature", dose["budget"], dose["target"],
                      bounded_cut={**pack, "method": "curvature"}, timeout=time_left)
        if (not arm["checkpoint"] or arm["net"] < request["minimum_net"]
                or not retains_cut_dose(arm["cuts"], dose["target"], CADENCE, .95)
                or not qualify(root, work, state, recipe, compute, arm, time_left)):
            raise QualityStop("Historical curvature missed the removal or holdout gate")
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        record(work / HISTORICAL_CURVATURE_RESULT, {"source": state["checkpoint"], "reason": str(exc)})
        return None
    policy = {"bounded": True, "active": "curvature", "dose": dose, "failures": [], "wins": 1,
              "comparison_complete": True, "needs_comparison": False, "last_comparison": time.time(),
              "risk_limited": False, "measured": cut_measurements(arm["cuts"], dose),
              "recovery_profile": request["recovery_profile"], "bounded_label_smoothing": request["smoothing"],
              "bounded_drop_rate": request["drop_rate"], "bounded_train_img_size": 224,
              "historical_curvature_reference": request["reference_cycles"]}
    entire_cycle = work / "compute_start.json"
    return publish(root, work, state, recipe, compute, entire_cycle if entire_cycle.exists() else cycle_clock,
                   recent(root, state["cycle"]), {"cycle": state["cycle"] + 1, "wall_start": state["accepted_at"]}, arm, policy)


def saved_moving_rank_plan(root, work, state, settings, deadline, *, now=None):
    """Keep a recovered wide mask, or one that needs just one more passing check."""
    now = time.time() if now is None else now
    phase = work / "bounded_moving_rank_window"
    paths = (work / MOVING_RANK_WINDOW_PLAN, work / MOVING_RANK_WINDOW_RESULT, phase / "rank_clock.json", phase / "arm.json")
    if (deadline is None or any((work / name).is_file() for name in ("accepted.json", SAVED_MOVING_RANK_RESULT))
            or not all(path.is_file() for path in paths)):
        return None
    original, failure, clock, arm = (read(path) for path in paths)
    source, start, step = state["checkpoint"], state["step"], arm["step"]
    dose, cadence = original["dose"], original["cut_cadence"]
    run = root / f"fast_c{state['cycle'] + 1:03d}_deadline_{phase.name}"
    if ((original["source"], failure["source"], failure["dose"], failure["reason"], arm["source"], arm["run"]) != (
            source, source, dose, "Rank training during wide cuts failed: full-count recovery or throughput", source, run.name)
            or not original.get("averaged_recovery_rank_from_start")
            or (work / f"{run.name}_pair.json").is_file()
            or not retains_cut_dose(arm["cuts"], dose["target"], cadence, .98)
            or len(arm.get("defrosts", [])) != cadence):
        return None
    ratio = original["defrost_ratio"]
    if not all(row["restored"] == round(cut["pos_n"] * ratio) for row, cut in zip(arm["defrosts"], arm["cuts"], strict=True)):
        return None
    checkpoint = complete_checkpoint(run, step).resolve()
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step))
    if arm["bounded_cut"]["sha256"] != original["pool_tier"]["sha256"] or net < original["minimum_net"]:
        return None
    elapsed = (checkpoint / "meta.json").stat().st_mtime - clock["wall_start"] + original.get("calibration_seconds", 0.)
    if not 0 < elapsed < math.inf or not 0 < net * 3600 / elapsed < original["minimum_arm_rate"]:
        return None
    settle = arm["checkpoint"] is None
    if settle:
        history = holdout(run)
        steps = list(range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL))
        window = [history.get(point, {}) for point in steps]
        if (str(checkpoint) != arm["recovery"].get("checkpoint")
                or arm["reason"] not in {"integrated_trend_stop", "integrated_ceiling", "integrated_plateau"}
                or not all(0 < row.get("loss", 0.) <= settings["max_loss"] and math.isfinite(row.get("top1", math.nan)) for row in window)
                or not settings["min_top1"] - .0005 <= window[0]["top1"] < settings["min_top1"]
                or any(row["top1"] < settings["min_top1"] for row in window[1:])
                or not (checkpoint / "recovery_average.pt").is_file()):
            return None
        import torch

        anchors = torch.load(checkpoint / "recovery_average.pt", map_location="cpu", weights_only=True, mmap=True)
        if (anchors["step"], anchors["anchor_step"], anchors["anchors"], anchors["interval"]) != (step, step, None, RECOVERY_INTERVAL):
            return None
    elif (str(checkpoint) != arm["checkpoint"] or net != arm["net"]
          or not acceptable(run, step, settings["max_loss"], settings["min_top1"])):
        return None
    allowance = original["comparison_seconds"] - elapsed
    frozen = work / SAVED_MOVING_RANK_CONTROL
    if (allowance < 1200 or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if frozen.is_file() else allowance)):
        return None
    cfg = read(run / "config.json")
    train_cfg, optim = cfg["train"], cfg["optim"]
    averaging_start = optim.get("averaged_recovery_switch_step")
    if (not train_cfg.get("averaged_recovery_rank_from_start")
            or (train_cfg.get("averaged_recovery_margin_weight"), train_cfg.get("averaged_recovery_rank_temperature"),
                train_cfg.get("recovery_weight_average_every"), cfg["aug"].get("train_img_size"), cfg["aug"]["smoothing"]) != (
                original["averaged_recovery_margin_weight"], original["averaged_recovery_rank_temperature"], RECOVERY_INTERVAL, 224, 0.)
            or type(averaging_start) is not int or not start < averaging_start < step
            or (averaging_start - start) % RECOVERY_INTERVAL):
        return None
    return {"source": source, "run": run.name, "checkpoint": str(checkpoint), "step": step, "dose": dose, "cut_cadence": cadence,
            "candidate_seconds": elapsed, "allowance": allowance, "train_img_size": 224, "averaging_start": averaging_start,
            "end": step + RECOVERY_INTERVAL if settle else step, "minimum_net": original["minimum_net"],
            "initial_lr": optim["lr"], "switch": [optim["recovery_switch_step"], optim["recovery_lr"]],
            "averaged_lr": optim["averaged_recovery_lr"], "margin_weight": train_cfg["averaged_recovery_margin_weight"],
            "rank_temperature": train_cfg["averaged_recovery_rank_temperature"]}


def publish_saved_wide(root, work, state, settings, compute, cycle_clock, request, arm, receipt, rate):
    cycle = state["cycle"] + 1
    policy = {**state["deadline_policy"], "wins": 0, "comparison_complete": True, "needs_comparison": False,
              "last_comparison": time.time(),
              "measured": cut_measurements(arm["cuts"], request["dose"], cadence=request["cut_cadence"]),
              receipt: {"run": arm["run"], "cut_cadence": request["cut_cadence"], "candidate_rate": rate}}
    if "last_blocks" in request:
        policy[receipt]["last_blocks"] = request["last_blocks"]
    if "backbone_blocks" in request:
        policy[receipt]["backbone_blocks"] = request["backbone_blocks"]
    if "returned" in request:
        policy[receipt]["returned"] = request["returned"]
    if "anchor_checkpoint" in request:
        policy[receipt]["anchor_checkpoint"] = request["anchor_checkpoint"]
    entire_cycle = work / "compute_start.json"
    return publish(root, work, state, settings, compute, entire_cycle if entire_cycle.exists() else cycle_clock,
                   recent(root, state["cycle"]), {"cycle": cycle, "wall_start": state["accepted_at"]}, arm, policy)


def qualify_saved_moving_rank(root, work, state, settings, compute, cycle_clock, request):
    frozen = work / SAVED_MOVING_RANK_CONTROL
    if not frozen.is_file():
        record(frozen, {**request, "clock": meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    plan = read(frozen)
    if any(plan.get(key) != value for key, value in request.items()):
        raise ValueError("Saved rank control does not match the passing wide checkpoint")

    def time_left():
        remaining = compute.checkpoint()
        available = min(request["allowance"] - charged_since(compute, plan["clock"], remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Saved wide rank control reached its comparison allowance")
        return available

    parent, start, end = Path(state["checkpoint"]), state["step"], request["end"]
    options = {"eval_relative": True, "timeout": time_left, "skip_fixed_mask_collection": True, "label_smoothing": 0.,
               "train_img_size": request["train_img_size"], "step_lr": tuple(request["switch"]),
               "recovery_weight_average_every": RECOVERY_INTERVAL, "fixed_recovery_average_start": request["averaging_start"],
               "averaged_recovery_lr": request["averaged_lr"], "averaged_recovery_margin_weight": request["margin_weight"],
               "averaged_recovery_rank_temperature": request["rank_temperature"], "averaged_recovery_rank_from_start": True}
    for key, field in (("bounded_grad_clip", "grad_clip"), ("bounded_drop_rate", "model_drop_rate")):
        if key in settings:
            options[field] = settings[key]
    arm = read(work / "bounded_moving_rank_window/arm.json")
    elapsed = request["candidate_seconds"]
    try:
        if end > request["step"]:
            recipe = {**settings, "bounded_train_img_size": 224, "bounded_label_smoothing": 0.,
                      "fixed_tail_lr": request["averaged_lr"], "skip_fixed_mask_collection": True,
                      "fixed_recovery_average_start": request["step"], "recovery_weight_average_every": RECOVERY_INTERVAL,
                      "averaged_recovery_margin_weight": request["margin_weight"],
                      "averaged_recovery_rank_temperature": request["rank_temperature"], "averaged_recovery_rank_from_start": True}
            recipe.pop("recovery_full_resolution_offset", None)
            recipe.pop("recovery_smoothing_switch", None)

            def settle_time_left():
                remaining = min(time_left(), 450. - (time.time() - plan["wall_start"]))
                if remaining <= 20:
                    raise TrialTimeLimit("Saved wide rank recovery reached its final-check allowance")
                return remaining

            arm = continue_saved_split(root, state, recipe, compute, {**arm, "checkpoint": request["checkpoint"]},
                                       end, request["minimum_net"], settle_time_left)
            elapsed += (Path(arm["checkpoint"]) / "meta.json").stat().st_mtime - plan["wall_start"]
        control = train(f"fast_c{state['cycle'] + 1:03d}_control_saved_moving_rank_{end}", root, parent, None, start, end - start,
                        lr=request["initial_lr"], before_launch=lambda: check_launch(root, compute, 0), training_options=options)
        if not same_checkpoint_masks(parent, control):
            raise QualityStop("Saved rank control changed the parent mask")
        passed, window = matched_window(holdout(Path(arm["checkpoint"]).parents[1]), holdout(control.parents[1]), end)
        pair = {"source": str(parent), "checkpoint": arm["checkpoint"], "control": str(control), "passed": passed,
                "window": window, "rate_missed": True}
        record(work / f"{request['run']}_saved_pair.json", pair)
        if not passed:
            raise QualityStop("Saved wide rank recovery missed matched holdout")
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        if (isinstance(exc, RuntimeError) and not isinstance(exc, (TrialTimeLimit, QualityStop, TrainingInputsError))
                and "safety stop recorded" not in str(exc)):
            raise
        record(work / SAVED_MOVING_RANK_RESULT, {"source": state["checkpoint"], "reason": str(exc)})
        return None
    rate = arm["net"] * 3600 / elapsed
    return publish_saved_wide(root, work, state, settings, compute, cycle_clock, request, arm, "saved_moving_rank", rate)


def fixed_feature_tail_plan(root, work, state, settings, deadline, *, now=None):
    """Spend one short partial-backbone trial on a saved, near-passing full wide mask."""
    now = time.time() if now is None else now
    phase = work / "bounded_pace_margin_recovery_curvature"
    paths = (work / MOVING_RANK_WINDOW_RESULT, work / MARGIN_STARTUP_PLAN, work / "bounded_pace_trial.json", phase / "arm.json")
    saved = work / FIXED_FEATURE_TAIL_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if saved.is_file() else FIXED_FEATURE_TAIL_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", FIXED_FEATURE_TAIL_RESULT))
            or not all(path.is_file() for path in paths)):
        return None
    rank, opening, failure, arm = (read(path) for path in paths)
    original = opening["plan"].get("pace_trial") or {}
    source, start = state["checkpoint"], state["step"]
    dose, cadence = opening["plan"]["dose"], original.get("cut_cadence")
    run = root / f"fast_c{state['cycle'] + 1:03d}_deadline_{phase.name}"
    if ((rank.get("source"), opening["plan"]["source"], failure.get("source"), arm.get("source"), arm.get("run"),
         arm.get("checkpoint"), arm.get("train_img_size"), arm.get("cut_cadence"), arm.get("defrost_ratio")) != (
            source, source, source, source, run.name, None, 224, AVERAGED_WINDOW_CADENCE, TRIMMED_DEFROST)
            or (rank.get("dose"), failure.get("dose"), failure.get("reason"), cadence) != (
                dose, dose, "holdout", AVERAGED_WINDOW_CADENCE)
            or arm.get("reason") not in {"integrated_trend_stop", "integrated_plateau", "integrated_ceiling"}
            or arm["recovery"]["outcome"]["loss_fails"] or not arm["recovery"]["outcome"]["top1_fails"]
            or not original.get("averaged_recovery_margin_weight") or original.get("averaged_recovery_rank_temperature")):
        return None
    cut, step = arm["bounded_cut"], arm["step"]
    if ((arm["target"], arm["budget_per_cut"], cut["risk_cap"], cut.get("method"), cut.get("budget_carry"))
            != (dose["target"], dose["budget"], dose["risk_cap"], "curvature", True)
            or not cut.get("sha256") or not Path(cut["pack"]).is_file()
            or not retains_cut_dose(arm["cuts"], dose["target"], cadence, .98)
            or len(arm.get("defrosts", [])) != cadence):
        return None
    checkpoint = complete_checkpoint(run, step).resolve()
    if (str(checkpoint) != arm["recovery"]["checkpoint"]
            or terminal_recovery(run, step) != arm["recovery"]["outcome"]):
        return None
    history = holdout(run)
    window = [history.get(point, {}) for point in range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL)]
    if (any(not 0 < row.get("loss", 0.) <= settings["max_loss"] for row in window)
            or max(row["top1"] for row in window) < settings["min_top1"]
            or window[-1]["top1"] < settings["min_top1"] - .003):
        return None
    if not all(row["restored"] == round(cut_row["pos_n"] * TRIMMED_DEFROST)
               for row, cut_row in zip(arm["defrosts"], arm["cuts"], strict=True)):
        return None
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step))
    minimum = original["minimum_net"]
    scheduled = sum(row["pos_n"] - returned["restored"] for row, returned in zip(arm["cuts"], arm["defrosts"], strict=True))
    if (net < minimum or step - start < bounded_recovery_minimum(cadence)
            or net != scheduled and not saved_mask_removals_match(Path(source), checkpoint, settings["prunable_weights"],
                                                                   state["live_weights"], state["live_weights"] - net, scheduled)):
        return None
    elapsed = max(arm["seconds"], (checkpoint / "meta.json").stat().st_mtime - (work / MARGIN_STARTUP_PLAN).stat().st_mtime)
    floor = original["minimum_arm_rate"]
    config = read(run / "config.json")
    optim, train_cfg = config["optim"], config["train"]
    average_start, lr = optim.get("averaged_recovery_switch_step"), optim.get("averaged_recovery_lr")
    weight = train_cfg.get("averaged_recovery_margin_weight")
    if (not 0 < floor < math.inf or not 0 < elapsed < net * 3600 / floor - 180
            or type(average_start) is not int or not start < average_start < step
            or (average_start - start) % RECOVERY_INTERVAL or optim.get("recovery_switch_step", step) >= average_start
            or (optim.get("lr"), optim.get("recovery_lr"), lr, weight, train_cfg.get("recovery_weight_average_every")) != (
                settings["training_lr"], settings["extension_lr"], original["averaged_recovery_lr"],
                original["averaged_recovery_margin_weight"], RECOVERY_INTERVAL)):
        return None
    return {"source": source, "dose": dose, "cut_cadence": cadence, "cut_run": run.name, "endpoint": str(checkpoint),
            "step": step, "end": step + 3 * RECOVERY_INTERVAL, "minimum_net": minimum, "minimum_rate": floor,
            "already_spent": elapsed, "time_for_candidate": net * 3600 / floor - elapsed,
            "last_blocks": 2, "learning_rate": lr, "average_start": average_start, "margin_weight": weight,
            "prefix_lr_switch": optim["recovery_switch_step"],
            "pool_tier": {"sha256": cut["sha256"], "risk_cap": dose["risk_cap"]}}


def run_fixed_feature_tail(root, work, state, settings, compute, cycle_clock, request):
    plan = work / FIXED_FEATURE_TAIL_PLAN
    if not plan.is_file():
        record(plan, {**request, "clock": meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    frozen = read(plan)
    if any(frozen.get(key) != value for key, value in request.items()):
        raise ValueError("Fixed feature tail differs from the original wide mask")

    def time_left():
        remaining = compute.checkpoint()
        available = min(FIXED_FEATURE_TAIL_SECONDS - charged_since(compute, frozen["clock"], remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Fixed feature tail reached its comparison allowance")
        return available

    def candidate_time_left():
        left = request["time_for_candidate"] - (time.time() - frozen["wall_start"])
        if left <= 0:
            raise TrialTimeLimit("Fixed feature tail reached its candidate rate limit")
        # A child may stop and save in the regular grace interval. A save
        # after the rate limit is still rejected by its checkpoint timestamp.
        return min(time_left(), left + CHECKPOINT_GRACE_SECONDS)

    recipe = {**settings, "recovery_profile": "early", "bounded_train_img_size": 224, "bounded_label_smoothing": 0.}
    for key in ("recovery_full_resolution_offset", "recovery_smoothing_switch", "recovery_weight_average_every",
                "averaged_recovery_lr", "averaged_recovery_margin_weight", "averaged_recovery_rank_temperature",
                "averaged_recovery_rank_from_start"):
        recipe.pop(key, None)
    recipe.update(fixed_tail_blocks=request["last_blocks"], fixed_tail_lr=request["learning_rate"], skip_fixed_mask_collection=True)
    original = read(work / "bounded_pace_margin_recovery_curvature/arm.json")
    trial = {**original, "run": f"{request['cut_run']}_fixed_features", "checkpoint": request["endpoint"]}
    step, end = request["step"], request["end"]
    try:
        candidate = continue_saved_split(root, state, recipe, compute, trial, end, request["minimum_net"], candidate_time_left)
        elapsed = (Path(candidate["checkpoint"]) / "meta.json").stat().st_mtime - frozen["wall_start"] + request["already_spent"]
        rate = candidate["net"] * 3600 / elapsed if elapsed > 0 else 0.
        if not request["minimum_rate"] <= rate < math.inf:
            raise QualityStop("throughput")
        parent = Path(state["checkpoint"])
        start = state["step"]
        lr, switch = profile_lr(recipe, start)
        if switch != (request["prefix_lr_switch"], settings["extension_lr"]):
            raise ValueError("The no-cut prefix no longer matches the original learning rate")
        shared = {"timeout": time_left, "eval_relative": True, "skip_fixed_mask_collection": True, "label_smoothing": 0.,
                  "train_img_size": 224}
        if "bounded_grad_clip" in recipe:
            shared["grad_clip"] = recipe["bounded_grad_clip"]
        if "bounded_drop_rate" in recipe:
            shared["model_drop_rate"] = recipe["bounded_drop_rate"]
        control_name = f"fast_c{state['cycle'] + 1:03d}_control_fixed_features"
        prefix = {**shared, "step_lr": switch, "fixed_recovery_average_start": request["average_start"],
                  "recovery_weight_average_every": RECOVERY_INTERVAL, "averaged_recovery_lr": request["learning_rate"],
                  "averaged_recovery_margin_weight": request["margin_weight"]}
        control = train(f"{control_name}_prefix_{step}", root, parent, None, start, step - start, lr=lr,
                        before_launch=lambda: check_launch(root, compute, 0), training_options=prefix)
        if not same_checkpoint_masks(parent, control):
            raise QualityStop("The no-cut prefix changed the mask")
        reference = train(f"{control_name}_tail_{end}", root, control, None, step, end - step, lr=request["learning_rate"],
                          before_launch=lambda: check_launch(root, compute, 0),
                          training_options={**shared, "fixed_tail_blocks": request["last_blocks"]})
        if not same_checkpoint_masks(control, reference):
            raise QualityStop("The no-cut feature tail changed the mask")
        passed, window = matched_window(holdout(Path(candidate["checkpoint"]).parents[1]), holdout(reference.parents[1]), end)
        pair = {"source": str(parent), "checkpoint": candidate["checkpoint"], "control_prefix": str(control),
                "control": str(reference), "step": step, "last_blocks": request["last_blocks"],
                "prefix_average_start": request["average_start"], "prefix_margin_weight": request["margin_weight"],
                "window": window, "passed": passed}
        record(work / f"{candidate['run']}_pair.json", pair)
        if not passed:
            raise QualityStop("matched holdout")
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        if (isinstance(exc, RuntimeError) and not isinstance(exc, (TrialTimeLimit, QualityStop, TrainingInputsError))
                and "safety stop recorded" not in str(exc)):
            raise
        record(work / FIXED_FEATURE_TAIL_RESULT, {"source": state["checkpoint"], "reason": str(exc)})
        return None
    return publish_saved_wide(root, work, state, recipe, compute, cycle_clock, request, candidate, "fixed_feature_recovery", rate)


def qualified_integrated_feature_history(root, state):
    policy = state.get("deadline_policy", {})
    phases = {"integrated_feature_capacity": (INTEGRATED_FEATURE_CAPACITY_PHASE, INTEGRATED_FEATURE_CAPACITY_PLAN),
              "reanchored_feature": (REANCHORED_FEATURE_PHASE, REANCHORED_FEATURE_PLAN),
              "attenuated_feature": (ATTENUATED_FEATURE_PHASE, ATTENUATED_FEATURE_PLAN),
              "live_consensus_feature": (LIVE_CONSENSUS_FEATURE_PHASE, LIVE_CONSENSUS_FEATURE_PLAN),
              "energy_consensus_feature": (ENERGY_BOUNDED_CONSENSUS_PHASE, ENERGY_BOUNDED_CONSENSUS_PLAN),
              "stage_balanced_feature": (STAGE_BALANCED_FEATURE_PHASE, STAGE_BALANCED_FEATURE_PLAN),
              "continuous_stage_balanced_recovery": (CONTINUOUS_STAGE_BALANCED_PHASE, CONTINUOUS_STAGE_BALANCED_PLAN),
              "long_ramp_stage_balanced": (LONG_RAMP_STAGE_BALANCED_PHASE, LONG_RAMP_STAGE_BALANCED_PLAN),
              "postmask_return": (POSTMASK_RETURN_PHASE, POSTMASK_RETURN_PLAN),
              "compensated_return": (COMPENSATED_RETURN_PHASE, COMPENSATED_RETURN_PLAN)}
    for label in ("integrated_feature_capacity", "compensated_return", "postmask_return", "continuous_stage_balanced_recovery",
                  "long_ramp_stage_balanced", "stage_balanced_feature",
                  "reanchored_feature", "attenuated_feature",
                  "energy_consensus_feature", "live_consensus_feature", "integrated_feature_extension",
                  "integrated_feature_recovery", "post_stop_split"):
        evidence = policy.get(label, {})
        run = evidence.get("run")
        if not run:
            continue
        phase, plan_name = phases.get(label, (INTEGRATED_FEATURE_PHASE, INTEGRATED_FEATURE_PLAN))
        prefix = f"fast_c{state['cycle']:03d}_deadline_{phase}"
        if run != prefix and (not run.startswith(f"{prefix}_tail_") or run != f"{prefix}_tail_{state['step']}"):
            continue
        reference = root / f"cycle_{state['cycle']:03d}"
        receipt = reference / f"{run}_pair.json"
        plan = reference / plan_name
        if not receipt.is_file() or not plan.is_file():
            continue
        pair, earlier = read(receipt), read(plan)
        steps = list(range(state["step"] - 2 * RECOVERY_INTERVAL, state["step"] + 1, RECOVERY_INTERVAL))
        full = earlier.get("continuous_stage_balanced_recovery") or earlier.get("compensated_attenuation_long_ramp")
        if (pair.get("passed") is True and earlier.get("source") == state.get("previous_checkpoint")
                and pair.get("source") == earlier.get("anchor_checkpoint", earlier["source"])
                and pair.get("checkpoint") == state["checkpoint"]
                and [row.get("step") for row in pair.get("window", ())] == steps
                and all(row.get("passed") is True for row in pair["window"])
                and (earlier.get("cut_cadence"), earlier.get("last_blocks"), earlier.get("defrost_ratio"))
                == (AVERAGED_WINDOW_CADENCE, None if full else 2, DEFROST)):
            return earlier
    return None


def repeated_feature_capacity(root, state, qualified):
    """Use two comparable matched passes to justify another increase in the live target."""
    previous_path = root / f"cycle_{state['cycle'] - 1:03d}" / "accepted.json"
    if not previous_path.is_file():
        return None
    previous = read(previous_path)
    if previous.get("checkpoint") != state.get("previous_checkpoint"):
        return None
    earlier = qualified_integrated_feature_history(root, previous)
    keys = ("dose", "cut_cadence", "defrost_ratio", "last_blocks", "averaged_recovery_lr", "curvature",
            "compensated_attenuation", "live_panel_consensus", "live_panel_consensus_energy_cap", "live_stage2_cut_fraction",
            "continuous_stage_balanced_recovery", "compensated_attenuation_long_ramp", "recent_postmask_gradients", "carry_ceiling",
            "recent_compensated_returns")
    if earlier is None or any(earlier.get(key) != qualified.get(key) for key in keys):
        return None
    dose, cadence, ratio = qualified["dose"], qualified["cut_cadence"], qualified["defrost_ratio"]
    opening = dose["target"]
    baseline = max(state["net_removed"], previous["net_removed"])
    bounds = [record["deadline_policy"].get("measured") or {} for record in (previous, state)]
    for advance in (7, 6):
        target = (advance * opening + 4) // 5
        if target > 830640:
            continue
        projections = []
        for measured in bounds:
            if advance == 7:
                counts = carried_wider_count_floors(measured, qualified["curvature"], opening, target, cadence,
                                                   ceiling=qualified.get("carry_ceiling", .05))
            else:
                counts = measured.get("larger_count_floors", ()) if measured.get("observed_larger_target") == target else ()
            if len(counts) != cadence or counts[0] != opening or not all(type(count) is int and 0 < count <= target for count in counts):
                break
            projections.append(sum(count - round(ratio * count) for count in counts))
        if len(projections) == 2 and math.ceil(.96 * min(projections)) >= 1.10 * baseline:
            return dose, target, min(projections)
    return None


def integrated_feature_capacity_plan(root, work, state, settings, deadline, *, now=None):
    """Spend the proven spare signed capacity in live windows before trying the original dose."""
    now = time.time() if now is None else now
    path = work / INTEGRATED_FEATURE_CAPACITY_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else INTEGRATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", INTEGRATED_FEATURE_CAPACITY_RESULT))
            or (not path.is_file() and (work / INTEGRATED_FEATURE_PLAN).is_file())):
        return None
    qualified = qualified_integrated_feature_history(root, state)
    if qualified is None or qualified["dose"]["budget"] != .05 or not qualified["curvature"].get("live_activation_residual"):
        return None
    if path.is_file():
        frozen = read(path)
        if frozen["source"] != state["checkpoint"]:
            raise ValueError("Saved feature capacity comparison belongs to another parent")
        return {key: value for key, value in frozen.items() if key not in ("clock", "wall_start")}
    needed = state["live_weights"] - settings["prunable_weights"] // 20
    if needed <= 0:
        return None
    incumbent = qualified.get("incumbent_dose", qualified["dose"])
    cadence, ratio = qualified["cut_cadence"], qualified["defrost_ratio"]
    growth = repeated_feature_capacity(root, state, qualified)
    if growth is not None:
        incumbent, wider, projected = growth
        if wider in rejected_feature_capacity_targets(root, state, incumbent, ratio):
            growth = None
    if growth is None and qualified.get("recent_postmask_gradients"):
        return None
    if growth is None and "incumbent_dose" in qualified:
        incumbent = qualified["incumbent_dose"]
        wider = qualified["dose"]["target"]
        projected = state["net_removed"]
    elif growth is None:
        opening = incumbent["target"]
        measured = state["deadline_policy"].get("measured") or {}
        rejected = rejected_feature_capacity_targets(root, state, incumbent, ratio)
        wider = (7 * opening + 4) // 5
        if wider in rejected:
            wider = (6 * opening + 4) // 5
            counts = measured.get("larger_count_floors", ()) if measured.get("observed_larger_target") == wider else ()
        else:
            counts = carried_wider_count_floors(measured, qualified["curvature"], opening, wider, cadence, ceiling=.05)
        if (wider > 830640 or wider in rejected or len(counts) != cadence or counts[0] != opening
                or not all(type(count) is int and 0 < count <= wider for count in counts)):
            return None
        projected = sum(count - round(ratio * count) for count in counts)
    opening = incumbent["target"]
    minimum = max(math.ceil(.96 * projected), math.ceil(1.10 * cadence * (opening - round(ratio * opening))))
    if minimum > projected:
        return None
    return {key: qualified[key] for key in ("cut_cadence", "defrost_ratio", "last_blocks", "averaged_recovery_lr",
                                            "reference_train_images_per_second", "curvature")} | {
        "source": state["checkpoint"], "dose": {**incumbent, "target": wider}, "incumbent_dose": incumbent,
        "opening_floor": opening, "minimum_net": minimum, "minimum_rate": .75 * needed * 3600 / (deadline - now),
        "frozen_pack": None, "calibration_seconds": 0., "late_feature_final_check": True,
        **{key: qualified[key] for key in ("compensated_attenuation", "live_panel_consensus", "live_panel_consensus_energy_cap",
                                           "live_stage2_cut_fraction", "continuous_stage_balanced_recovery",
                                           "compensated_attenuation_long_ramp", "recent_postmask_gradients", "carry_ceiling",
                                           "recent_compensated_returns")
           if qualified.get(key)},
    }


def rejected_feature_capacity_targets(root, state, incumbent, ratio):
    rejected = set()
    accepted = state
    for cycle in range(state["cycle"], max(0, state["cycle"] - 3), -1):
        work = root / f"cycle_{cycle:03d}"
        result, plan = work / INTEGRATED_FEATURE_CAPACITY_RESULT, work / INTEGRATED_FEATURE_CAPACITY_PLAN
        if result.is_file() and plan.is_file():
            failure, frozen = read(result), read(plan)
            if (failure.get("source") == frozen.get("source") == accepted.get("previous_checkpoint")
                    and frozen.get("incumbent_dose") == incumbent and frozen.get("defrost_ratio") == ratio):
                rejected.add(frozen["dose"]["target"])
        previous = root / f"cycle_{cycle - 1:03d}" / "accepted.json"
        if not previous.is_file():
            break
        parent = read(previous)
        if parent.get("checkpoint") != accepted.get("previous_checkpoint"):
            break
        accepted = parent
    return rejected


def integrated_feature_plan(root, work, state, settings, deadline, *, now=None, qualified_only=False):
    """Use the verified fast tail inside the trainer, without a second checkpoint restore."""
    now = time.time() if now is None else now
    phase = work / INTEGRATED_FEATURE_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if phase.is_file() else INTEGRATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", INTEGRATED_FEATURE_RESULT))):
        return None
    source = state["checkpoint"]
    saved = read(phase) if phase.is_file() else None
    qualified = qualified_integrated_feature_history(root, state)
    replay_qualified = saved.get("late_feature_final_check") if saved is not None else qualified is not None
    if replay_qualified:
        if qualified is None:
            return None
        dose = qualified.get("incumbent_dose", qualified["dose"])
        capacity = work / INTEGRATED_FEATURE_CAPACITY_PLAN
        retained = bool(qualified.get("recent_postmask_gradients"))
        if retained:
            dose = qualified["dose"]
        if capacity.is_file():
            latest = read(capacity)
            if latest["source"] == source and latest["dose"]["target"] > qualified["dose"]["target"]:
                dose, retained = qualified["dose"], True
        nominal = qualified["cut_cadence"] * (dose["target"] - round(DEFROST * dose["target"]))
        needed = state["live_weights"] - settings["prunable_weights"] // 20
        if needed <= 0:
            return None
        minimum_rate = saved["minimum_rate"] if saved else .75 * needed * 3600 / (deadline - now)
        minimum = math.ceil(.96 * state["net_removed"]) if retained else math.ceil(.98 * nominal)
        if qualified.get("recent_postmask_gradients"):
            minimum = max(minimum, qualified["minimum_net"])
        return {key: qualified[key] for key in ("cut_cadence", "defrost_ratio", "last_blocks", "averaged_recovery_lr",
                                                "reference_train_images_per_second", "curvature")} | {
            "source": source, "dose": dose, "minimum_net": minimum, "minimum_rate": minimum_rate,
            "frozen_pack": None, "calibration_seconds": 0., "late_feature_final_check": True,
            **{key: qualified[key] for key in ("compensated_attenuation", "live_panel_consensus", "live_panel_consensus_energy_cap",
                                               "live_stage2_cut_fraction", "continuous_stage_balanced_recovery",
                                               "compensated_attenuation_long_ramp", "recent_postmask_gradients", "carry_ceiling",
                                               "recent_compensated_returns")
               if qualified.get(key)},
            **({"retained_qualified_dose": True} if retained else {}),
        }
    if qualified_only:
        return None
    historical = work / HISTORICAL_CURVATURE_RESULT
    if historical.is_file() and read(historical).get("source") == source:
        reference = work
        reference_source = source
    elif state.get("previous_checkpoint"):
        reference = root / f"cycle_{state['cycle']:03d}"
        reference_source = state["previous_checkpoint"]
        previous_historical = reference / HISTORICAL_CURVATURE_RESULT
        if not (state.get("deadline_policy", {}).get("historical_curvature_reference")
                or previous_historical.is_file() and read(previous_historical).get("source") == reference_source):
            return None
    else:
        return None
    anchor, result, earlier = (reference / name for name in (FIXED_FEATURE_TAIL_PLAN, FIXED_FEATURE_TAIL_RESULT, MOVING_RANK_WINDOW_PLAN))
    if not all(path.is_file() for path in (anchor, result, earlier)):
        return None
    feature, miss, rank = read(anchor), read(result), read(earlier)
    if ((feature.get("source"), miss.get("source"), rank.get("source")) != (reference_source,) * 3
            or (feature.get("last_blocks"), rank.get("cut_cadence"), rank.get("train_img_size")) != (2, AVERAGED_WINDOW_CADENCE, 224)
            or feature["dose"] != rank["dose"] or rank["defrost_ratio"] != TRIMMED_DEFROST):
        return None
    name = f"{feature['cut_run']}_fixed_features_tail_{feature['end']}"
    metrics = root / name / "metrics.jsonl"
    if not metrics.is_file():
        return None
    throughput = [row["img_s"] for _, row in complete_metric_lines(metrics.read_bytes())
                  if row["kind"] == "train" and row["step"] > feature["step"] + 50]
    if len(throughput) < 3 or min(throughput[:3]) < 300.:
        return None
    dose, cadence = rank["dose"], rank["cut_cadence"]
    nominal = cadence * (dose["target"] - round(DEFROST * dose["target"]))
    remaining = deadline - (phase.stat().st_mtime if phase.is_file() else now)
    needed = state["live_weights"] - settings["prunable_weights"] // 20
    floor = max(.75 * needed * 3600 / remaining, 1.15 * feature["minimum_rate"])
    if phase.is_file():
        floor = read(phase)["minimum_rate"]
    if not 0 < floor < math.inf or nominal * 3600 / floor < 1600:
        return None
    old = read(reference / "bounded_settings.json")
    keys = ("row_cut_fraction", "row_cut_fraction_max", "carry_multiplier", "emphasize_signed_strength", "refresh_reconstruction",
            "limit_compensation", "project_compensation", "repair_recent_defrost", "localize_compensation", "minimize_signed_spend",
            "signed_spend_margin", "activation_residual", "live_activation_residual")
    curvature = {key: old[key] for key in keys}
    return {"source": source, "dose": dose, "cut_cadence": cadence, "defrost_ratio": DEFROST, "last_blocks": feature["last_blocks"],
            "minimum_net": math.ceil(.98 * nominal), "minimum_rate": floor, "averaged_recovery_lr": feature["learning_rate"],
            "reference_train_images_per_second": min(throughput[:3]), "curvature": curvature,
            "frozen_pack": rank["pool_tier"] if source == reference_source else None,
            "calibration_seconds": rank["calibration_seconds"] if source == reference_source else 0.}


def reanchored_feature_plan(root, work, state, settings, deadline, *, now=None):
    """Use a recovered no-cut control as the next training source while preserving the original accepted cursor."""
    now = time.time() if now is None else now
    path = work / REANCHORED_FEATURE_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else INTEGRATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", REANCHORED_FEATURE_RESULT))):
        return None
    scaled_failure, wide_plan, wide_arm = (work / name for name in (SCALED_MASK_REPAIR_RESULT, INTEGRATED_FEATURE_PLAN,
                                                                  f"{INTEGRATED_FEATURE_PHASE}/arm.json"))
    if not all(item.is_file() for item in (scaled_failure, wide_plan, wide_arm)):
        return None
    parent = state["checkpoint"]
    failure, original, arm = (read(item) for item in (scaled_failure, wide_plan, wide_arm))
    if any(item.get("source") != parent for item in (failure, original, arm)):
        return None
    cycle = state["cycle"] + 1
    extension = work / INTEGRATED_FEATURE_EXTENSION
    if not extension.is_file():
        return None
    step = read(extension)["end"]
    anchor_run = root / f"fast_c{cycle:03d}_control_feature_extension_{step}"
    if path.is_file():
        frozen = read(path)
        if frozen["source"] != parent:
            raise ValueError("The reanchored feature branch belongs to another accepted checkpoint")
        anchor, step = Path(frozen["anchor_checkpoint"]), frozen["anchor_step"]
        anchor_run = anchor.parents[1]
    else:
        extended_step = step + 3 * RECOVERY_INTERVAL
        pair = work / f"fast_c{cycle:03d}_deadline_scaled_mask_repair_{extended_step}_pair.json"
        if pair.is_file() and read(pair).get("source") == parent:
            later = root / f"fast_c{cycle:03d}_control_signed_mask_repair_{extended_step}"
            if (read(pair).get("control") == str(complete_checkpoint(later, extended_step).resolve())
                    and acceptable(later, extended_step, settings["max_loss"], settings["min_top1"])):
                anchor_run, step = later, extended_step
        anchor = complete_checkpoint(anchor_run, step).resolve()
    if (complete_checkpoint(anchor_run, step).resolve() != anchor
            or not acceptable(anchor_run, step, settings["max_loss"], settings["min_top1"])
            or holdout(anchor_run)[step]["loss"] > state["holdout"]["loss"] - .005
            or not same_checkpoint_masks(Path(parent), anchor)):
        return None
    config = read(anchor_run / "config.json")
    if ((config["aug"].get("train_img_size"), config["aug"]["smoothing"], config["data"]["batch_size"]) != (224, 0., 64)
            or config["prune"]["enabled"] or config["defrost"]["enabled"]):
        return None
    if path.is_file():
        return {key: value for key, value in frozen.items() if key not in ("clock", "wall_start")}
    dose, cadence, ratio = original["dose"], original["cut_cadence"], original["defrost_ratio"]
    measured = cut_measurements(arm["cuts"], dose, cadence=cadence)
    counts = measured.get("larger_count_floors", ()) if measured else ()
    opening = dose["target"]
    nominal = cadence * (opening - round(ratio * opening))
    target, minimum = opening, original["minimum_net"]
    if len(counts) == cadence and counts[0] == opening:
        proposed = math.ceil(.96 * sum(count - round(ratio * count) for count in counts))
        if proposed >= 1.10 * nominal:
            target, minimum = measured["observed_larger_target"], proposed
    return {key: original[key] for key in ("source", "cut_cadence", "defrost_ratio", "last_blocks", "averaged_recovery_lr",
                                           "reference_train_images_per_second", "curvature")} | {
        "dose": {**dose, "target": target}, "anchor_checkpoint": str(anchor), "anchor_step": step, "anchor_opening_floor": opening,
        "minimum_net": minimum, "frozen_pack": None, "calibration_seconds": 0., "late_feature_final_check": True,
        **({"incumbent_dose": dose} if target > opening else {}),
    }


def near_quality_reanchored_dose(root, work, state, settings, plan, result, phase, top1_gap):
    files = (work / plan, work / result, work / phase / "arm.json")
    if not all(item.is_file() for item in files) or not (work / REANCHORED_FEATURE_PHASE / "calibration.pt").is_file():
        return None
    original, miss, arm = (read(item) for item in files)
    if (original["source"] != state["checkpoint"] or miss["source"] != state["checkpoint"]
            or arm["source"] != original["anchor_checkpoint"]
            or miss["reason"] not in ("Integrated feature recovery missed its removal or absolute holdout gate",
                                      "Integrated feature recovery missed matched holdout")):
        return None
    target, cadence = original["dose"]["target"], original["cut_cadence"]
    rows = arm["cuts"]
    if (not retains_cut_dose(rows, target, cadence, .96) or len(arm.get("defrosts", ())) != cadence
            or rows[0]["pos_n"] < original["anchor_opening_floor"]):
        return None
    limit = settings["min_top1"] - top1_gap
    scores = holdout(root / arm["run"])
    window = [scores.get(arm["step"] - index * RECOVERY_INTERVAL, {}) for index in (2, 1, 0)]
    if not all(row.get("top1", 0.) >= limit and 0 < row.get("loss", 0.) <= settings["max_loss"] for row in window):
        return None
    return original, miss, arm


def attenuated_feature_plan(root, work, state, settings, deadline, *, now=None):
    """Change the way a fully exercised reanchored cut reaches its mask after a recovery failure."""
    now = time.time() if now is None else now
    path = work / ATTENUATED_FEATURE_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else ATTENUATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", ATTENUATED_FEATURE_RESULT))):
        return None
    evidence = near_quality_reanchored_dose(root, work, state, settings, REANCHORED_FEATURE_PLAN,
                                         REANCHORED_FEATURE_RESULT, REANCHORED_FEATURE_PHASE, .006)
    if evidence is None:
        return None
    return {key: value for key, value in evidence[0].items() if key not in ("clock", "wall_start")} | {"compensated_attenuation": True}


def live_consensus_feature_plan(root, work, state, settings, deadline, *, now=None):
    """Prescreen live sign agreement after a full staged dose narrowly misses quality."""
    now = time.time() if now is None else now
    path = work / LIVE_CONSENSUS_FEATURE_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else ATTENUATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", LIVE_CONSENSUS_FEATURE_RESULT))):
        return None
    evidence = near_quality_reanchored_dose(root, work, state, settings, ATTENUATED_FEATURE_PLAN,
                                         ATTENUATED_FEATURE_RESULT, ATTENUATED_FEATURE_PHASE, .003)
    if evidence is None:
        return None
    original, miss, arm = evidence
    if original.get("compensated_attenuation") is not True:
        return None
    if miss["reason"] == "Integrated feature recovery missed matched holdout":
        pair_path = work / f"{arm['run']}_pair.json"
        if not pair_path.is_file():
            return None
        pair = read(pair_path)
        samples = pair.get("window", ())
        steps = list(range(arm["step"] - 2 * RECOVERY_INTERVAL, arm["step"] + 1, RECOVERY_INTERVAL))
        if (not arm["checkpoint"] or pair.get("source") != original["anchor_checkpoint"]
                or pair.get("checkpoint") != arm["checkpoint"] or pair.get("passed") is not False
                or [sample.get("step") for sample in samples] != steps
                or sum(sample.get("ce_gap", 0.) > .005 for sample in samples) < 2
                or not acceptable(root / arm["run"], arm["step"], settings["max_loss"], settings["min_top1"])):
            return None
    return {key: value for key, value in original.items() if key not in ("clock", "wall_start")} | {"live_panel_consensus": True}


def energy_bounded_consensus_feature_plan(root, work, state, settings, deadline, *, now=None):
    """Retest agreement within the ordinary activation ranking's measured penalty."""
    now = time.time() if now is None else now
    path = work / ENERGY_BOUNDED_CONSENSUS_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else ATTENUATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", ENERGY_BOUNDED_CONSENSUS_RESULT))):
        return None
    files = [work / name for name in (LIVE_CONSENSUS_FEATURE_PLAN, LIVE_CONSENSUS_FEATURE_RESULT, TARGETED_FEATURE_TAIL_RESULT)]
    arm_path = work / LIVE_CONSENSUS_FEATURE_PHASE / "arm.json"
    if not all(item.is_file() for item in (*files, arm_path)):
        return None
    original, failed, fallback = (read(item) for item in files)
    live = read(arm_path)
    if (any(item.get("source") != state["checkpoint"] for item in (original, failed, fallback))
            or original.get("live_panel_consensus") is not True or live.get("reason") != "integrated_safety_stop"
            or live.get("checkpoint") or live["source"] != original["anchor_checkpoint"]):
        return None
    evidence = near_quality_reanchored_dose(root, work, state, settings, ATTENUATED_FEATURE_PLAN,
                                         ATTENUATED_FEATURE_RESULT, ATTENUATED_FEATURE_PHASE, .003)
    if evidence is None:
        return None
    staged, _, ordinary = evidence
    inputs = {key: value for key, value in original.items() if key not in ("clock", "wall_start", "live_panel_consensus")}
    if inputs != {key: value for key, value in staged.items() if key not in ("clock", "wall_start")}:
        return None
    ordinary_by_step = {row["step"]: row for row in ordinary["cuts"]}
    ratios = []
    for row in live["cuts"][1:]:
        reference = ordinary_by_step.get(row["step"], {})
        if row["pos_n"] != reference.get("pos_n"):
            continue
        pair = [(cut.get("pos_selection_energy_penalty"), cut.get("pos_minimum_energy_penalty")) for cut in (row, reference)]
        if all(type(selected) in (float, int) and type(cheapest) in (float, int) and 0 <= selected < math.inf
               and 0 < cheapest < math.inf for selected, cheapest in pair):
            ratios.append(tuple(selected / cheapest for selected, cheapest in pair))
    if len(ratios) < 3 or median(a for a, _ in ratios) < .5 or median(b for _, b in ratios) > .1:
        return None
    return {**inputs, "live_panel_consensus": True, "live_panel_consensus_energy_cap": 1.10}


def stage_balanced_feature_plan(root, work, state, settings, deadline, *, now=None):
    """Try a higher count while reducing cuts in the disproportionately affected second stage."""
    now = time.time() if now is None else now
    path = work / STAGE_BALANCED_FEATURE_PLAN
    previous = work / ENERGY_BOUNDED_CONSENSUS_RESULT
    if (state["cycle"] != 382 or deadline is None
            or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else ATTENUATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", STAGE_BALANCED_FEATURE_RESULT))
            or not previous.is_file() or read(previous).get("source") != state["checkpoint"]):
        return None
    evidence = near_quality_reanchored_dose(root, work, state, settings, ATTENUATED_FEATURE_PLAN,
                                         ATTENUATED_FEATURE_RESULT, ATTENUATED_FEATURE_PHASE, .003)
    if evidence is None:
        return None
    staged, _, arm = evidence
    dose, cadence, returns = staged["dose"], staged["cut_cadence"], staged["defrost_ratio"]
    original, target = dose["target"], 183400
    if original != 157200 or dose["budget"] != .05 or cadence != 31:
        return None
    available = dose["budget"] - staged["curvature"]["signed_spend_margin"]
    counts = [original]
    for row in arm["cuts"][1:]:
        larger, low, high = (row.get(key) for key in ("pos_larger_target", "pos_min_target_spend", "pos_larger_minimum_spend"))
        if (row.get("pos_target") != original or type(larger) is not int or larger < target
                or any(type(cost) not in (int, float) for cost in (low, high)) or not 0 < low <= high < math.inf):
            return None
        counts.append(min(target, larger_count_floor(original, larger, low, high, available)))
    if len(counts) != cadence or sum(count == target for count in counts) * 3 < 2 * (cadence - 1):
        return None
    projected = sum(count - round(returns * count) for count in counts)
    minimum = math.ceil(.97 * projected)
    if minimum < 1.10 * cadence * (original - round(returns * original)):
        return None
    return {key: value for key, value in staged.items() if key not in ("clock", "wall_start")} | {
        "dose": {**dose, "target": target}, "anchor_opening_floor": original, "frozen_pack": None,
        "calibration_seconds": 0., "minimum_net": minimum, "live_stage2_cut_fraction": .18,
    }


def continuous_stage_balanced_recovery_plan(root, work, state, settings, deadline, *, now=None):
    """Keep whole-model adaptation active through the wider signed pruning schedule."""
    now = time.time() if now is None else now
    path = work / CONTINUOUS_STAGE_BALANCED_PLAN
    files = work / STAGE_BALANCED_FEATURE_PLAN, work / STAGE_BALANCED_FULL_TAIL_RESULT
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else ATTENUATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", CONTINUOUS_STAGE_BALANCED_RESULT))
            or not all(item.is_file() for item in files)):
        return None
    original, miss = (read(item) for item in files)
    if (original["source"] != state["checkpoint"]
            or miss != {"source": state["checkpoint"], "reason": "Saved split continuation failed the absolute holdout gate"}):
        return None
    return {key: value for key, value in original.items() if key not in ("clock", "wall_start", "late_feature_final_check")} | {
        "continuous_stage_balanced_recovery": True, "last_blocks": None, "averaged_recovery_lr": 1.5e-5,
    }


def continuous_stage_balanced_regression(root, work, state, *, require_checkpoint=True):
    """Detect an early quality regression under the same realized wide dose."""
    if (work / CONTINUOUS_STAGE_BALANCED_RESULT).is_file():
        return None
    files = work / CONTINUOUS_STAGE_BALANCED_PLAN, work / STAGE_BALANCED_FEATURE_PLAN
    if not all(path.is_file() for path in files):
        return None
    trial, reference = (read(path) for path in files)
    same = ("source", "anchor_checkpoint", "anchor_step", "dose", "cut_cadence", "defrost_ratio", "live_stage2_cut_fraction")
    if (trial.get("source") != state["checkpoint"] or trial.get("continuous_stage_balanced_recovery") is not True
            or any(trial.get(key) != reference.get(key) for key in same)):
        return None
    candidate, ordinary = (root / f"fast_c{state['cycle'] + 1:03d}_deadline_{phase}"
                           for phase in (CONTINUOUS_STAGE_BALANCED_PHASE, STAGE_BALANCED_FEATURE_PHASE))
    metrics = [run / "metrics.jsonl" for run in (candidate, ordinary)]
    if not all(path.is_file() for path in metrics):
        return None
    events = [[row for _, row in complete_metric_lines(path.read_bytes())] for path in metrics]
    left, right = [{row["step"]: row for row in rows if row["kind"] == "holdout"} for rows in events]
    if not left or left[max(left)]["top1"] >= .833:
        return None
    anchor = trial["anchor_step"]
    losses = {}
    for step in sorted(left.keys() & right.keys()):
        if not anchor < step <= anchor + 1250:
            continue
        top1, accuracy_gap, ce_gap = left[step]["top1"], left[step]["top1"] - right[step]["top1"], left[step]["loss"] - right[step]["loss"]
        if not (top1 <= .830 and accuracy_gap <= -.003 and math.isfinite(ce_gap) and ce_gap >= .010):
            continue
        dose = [tuple(sum(row[field] for row in rows if row["kind"] == kind and row["step"] <= step)
                      for kind, field in (("prune", "pos_n"), ("defrost", "restored"))) for rows in events]
        if dose[0] == dose[1] and dose[0][0] > 0:
            losses[step] = {"step": step, "ce_gap": ce_gap, "top1_gap": accuracy_gap, "top1": top1, "dose": list(dose[0])}
    windows = [(first, second) for first, second in pairwise(losses) if second - first == RECOVERY_INTERVAL]
    if not windows:
        return None
    first, step = windows[-1]
    result = {"source": state["checkpoint"], "reason": "Higher LR regressed against the equal-dose wider trial",
              "step": step, "window": [losses[first], losses[step]]}
    if not require_checkpoint:
        return result
    for path in sorted((candidate / "ckpt").glob("step_[0-9]*"), reverse=True):
        label = path.name.removeprefix("step_")
        if label.isdecimal() and int(label) >= step:
            try:
                return {**result, "checkpoint": str(complete_checkpoint(candidate, int(label)).resolve())}
            except (OSError, RuntimeError, ValueError):
                continue
    return None


def long_ramp_stage_balanced_plan(root, work, state, setting, deadline, *, now=None):
    """Spread the same signed dose across more of each training window."""
    now = time.time() if now is None else now
    path = work / LONG_RAMP_STAGE_BALANCED_PLAN
    original_path, failed = (work / name for name in (STAGE_BALANCED_FEATURE_PLAN, CONTINUOUS_STAGE_BALANCED_RESULT))
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else ATTENUATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", LONG_RAMP_STAGE_BALANCED_RESULT))
            or not original_path.is_file()):
        return None
    original = read(original_path)
    recent = read(failed) if failed.is_file() else continuous_stage_balanced_regression(root, work, state)
    if (original["source"] != state["checkpoint"] or recent is None or recent.get("source") != state["checkpoint"]
            or original.get("compensated_attenuation") is not True or original.get("live_stage2_cut_fraction") != .18):
        return None
    return {key: value for key, value in original.items() if key not in ("clock", "wall_start", "late_feature_final_check")} | {
        "compensated_attenuation_long_ramp": True, "last_blocks": None,
    }


def carried_postmask_count_gain(cuts, target, ratio, *, nominal, margin, multiplier):
    """Replay the same observed count prefixes while charging their full allowed spend."""
    spent = [cuts[0]["pos_sum"]]
    gain = 0
    for slot, cut in enumerate(cuts[1:], 2):
        minimum = cut.get("pos_min_target_spend")
        if type(minimum) not in (int, float) or not 0 < minimum < math.inf:
            return 0
        offer = budget_with_carry(nominal, slot, math.fsum(spent), minimum,
                                  multiplier=multiplier, signed_spend_margin=margin, ceiling=.075)
        if offer >= minimum:
            count = target
        elif offer + 1e-14 >= cut["budget_pos"]:
            count = cut["pos_n"]
        else:
            return 0
        gain += count - round(ratio * count) - (cut["pos_n"] - round(ratio * cut["pos_n"]))
        spent.append(offer)
    return gain


def postmask_shortfall_credit(run, original):
    """Admit the existing carried ceiling when a measured prefix can explain the count miss."""
    from sparsify.pruning.compensated_attenuation import LONG_RETURN_OFFSET

    events = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    stops = [row for row in events if row["kind"] == "bounded_net_shortfall"]
    if len(stops) != 1 or any(row["kind"] == "safety_stop" for row in events):
        return None
    stop, = stops
    target, nominal, risk = (original["dose"][key] for key in ("target", "budget", "risk_cap"))
    cadence, ratio, anchor = (original[key] for key in ("cut_cadence", "defrost_ratio", "anchor_step"))
    margin, multiplier = (original["curvature"][key] for key in ("signed_spend_margin", "carry_multiplier"))
    cuts = verified_attenuated_cuts(events, [row for row in events if row["kind"] == "prune"], anchor,
                                    long_ramp=True)
    returns = [row for row in events if row["kind"] == "defrost"]
    if (nominal != .05 or not 2 <= len(cuts) < cadence or len(cuts) != len(returns)
            or [row["step"] for row in cuts] != [anchor + 64 * offset for offset in range(len(cuts))]
            or not recent_defrost_matches(returns, cuts, ratio, LONG_RETURN_OFFSET)
            or not carried_cuts_fit_budget(cuts, nominal, target, risk, carry_multiplier=multiplier, signed_spend_margin=margin)):
        return None
    verified_stage2_allocation(events, cuts, anchor, target, original["live_stage2_cut_fraction"])
    saved = complete_checkpoint(run, stop["step"])
    checkpoint = read(saved / "meta.json")
    reserved_step = anchor + 64 * len(cuts)
    prior_steps = {row["step"] for row in cuts}
    pending = [row for row in events if row["kind"] in ("prune_staged", "prune_attenuation")
               and row["selection_step"] not in prior_steps]
    if len(pending) != 2 or stop["step"] != reserved_step:
        return None
    reservation, pulse = pending
    digest, count = (reservation.get(key) for key in ("attenuation_digest", "planned_count"))
    if (reservation["kind"] != "prune_staged" or pulse["kind"] != "prune_attenuation"
            or reservation["step"] != reserved_step or pulse["step"] != reserved_step
            or reservation["selection_step"] != reserved_step or pulse["selection_step"] != reserved_step
            or pulse["fraction"] != .25 or pulse["attenuation_digest"] != digest or not isinstance(digest, str)
            or type(count) is not int or not 0 < count <= target
            or not (saved / "compensated_attenuation.pt").is_file()
            or checkpoint.get("compensated_attenuation") != {"source": original["anchor_checkpoint"],
                                                             "selection_step": reserved_step, "digest": digest}):
        return None
    retained = sum(cut["pos_n"] - row["restored"] for cut, row in zip(cuts, returns, strict=True))
    maximum = retained + count - round(ratio * count) + (cadence - len(cuts) - 1) * (target - round(ratio * target))
    if (stop["minimum_net"], stop["maximum_net"]) != (original["minimum_net"], maximum) or maximum >= original["minimum_net"]:
        return None
    gain = carried_postmask_count_gain(cuts, target, ratio, nominal=nominal, margin=margin, multiplier=multiplier)
    if maximum + gain < original["minimum_net"]:
        return None
    return {"carry_ceiling": .075, "count_replay": {"observed_cuts": len(cuts), "maximum_prior_net": maximum,
                                                   "replayed_net_gain": gain, "terminal_reserved_count": count,
                                                   "checkpoint": str(saved.resolve())}}


def postmask_return_plan(root, work, state, deadline, *, now=None):
    """Change the return signal after the wider comparison fails."""
    from sparsify.pruning.compensated_attenuation import LONG_RETURN_OFFSET

    now = time.time() if now is None else now
    path = work / POSTMASK_RETURN_PLAN
    files = work / LONG_RAMP_STAGE_BALANCED_PLAN, work / LONG_RAMP_STAGE_BALANCED_RESULT
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else ATTENUATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", POSTMASK_RETURN_RESULT))
            or not all(item.is_file() for item in files)):
        return None
    original, miss = (read(item) for item in files)
    run = root / f"fast_c{state['cycle'] + 1:03d}_deadline_{LONG_RAMP_STAGE_BALANCED_PHASE}"
    if (original["source"] != state["checkpoint"] or miss["source"] != state["checkpoint"]
            or original.get("compensated_attenuation_long_ramp") is not True):
        return None
    next_plan = {key: value for key, value in original.items() if key not in ("clock", "wall_start")}
    next_plan["recent_postmask_gradients"] = True
    if miss["reason"] in ("Bounded cut cannot reach its frozen net minimum", f"Bounded cut cannot reach its frozen net minimum at {run}"):
        credit = postmask_shortfall_credit(run, original)
        return next_plan | credit if credit is not None else None
    arm_path = work / LONG_RAMP_STAGE_BALANCED_PHASE / "arm.json"
    if (miss["reason"] not in ("Integrated feature recovery missed its removal or absolute holdout gate",
                               "Integrated feature recovery missed matched holdout") or not arm_path.is_file()):
        return None
    arm = read(arm_path)
    if arm.get("run") != run.name or arm.get("source") != original["anchor_checkpoint"]:
        return None
    cuts, returns = arm["cuts"], arm.get("defrosts", [])
    cadence, ratio = original["cut_cadence"], original["defrost_ratio"]
    if (not retains_cut_dose(cuts, original["dose"]["target"], cadence, .95) or len(returns) != cadence
            or not recent_defrost_matches(returns, cuts, ratio, LONG_RETURN_OFFSET)
            or sum(cut["pos_n"] - row["restored"] for cut, row in zip(cuts, returns, strict=True)) < original["minimum_net"]):
        return None
    endpoint = arm["checkpoint"] or (arm.get("recovery") or {}).get("checkpoint")
    if not endpoint or str(complete_checkpoint(run, arm["step"]).resolve()) != endpoint:
        return None
    return next_plan


def compensated_return_plan(root, work, state, settings, deadline, *, now=None):
    """Test a survivor correction once the full post-mask trial misses quality."""
    from sparsify.pruning.compensated_attenuation import LONG_RETURN_OFFSET

    now = time.time() if now is None else now
    path = work / COMPENSATED_RETURN_PLAN
    files = work / POSTMASK_RETURN_PLAN, work / POSTMASK_RETURN_RESULT, work / POSTMASK_RETURN_PHASE / "arm.json"
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else ATTENUATED_FEATURE_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", COMPENSATED_RETURN_RESULT))
            or not all(item.is_file() for item in files)):
        return None
    original, miss, arm = (read(item) for item in files)
    run = root / f"fast_c{state['cycle'] + 1:03d}_deadline_{POSTMASK_RETURN_PHASE}"
    if (original["source"] != state["checkpoint"] or miss["source"] != state["checkpoint"]
            or original.get("recent_postmask_gradients") is not True
            or arm.get("run") != run.name or arm.get("source") != original["anchor_checkpoint"]
            or miss["reason"] not in ("Integrated feature recovery missed its removal or absolute holdout gate",
                                    "Integrated feature recovery missed matched holdout")):
        return None
    cuts, returns = arm["cuts"], arm.get("defrosts", [])
    cadence, ratio = original["cut_cadence"], original["defrost_ratio"]
    if (not retains_cut_dose(cuts, original["dose"]["target"], cadence, .95) or len(returns) != cadence
            or not recent_defrost_matches(returns, cuts, ratio, LONG_RETURN_OFFSET, postmask=True)):
        return None
    total, singletons = 0, 0
    for cut, returned in zip(cuts[1:], returns[1:], strict=True):
        blocks, victims, restarted = cut.get("compensation_local_blocks"), cut["pos_n"], returned["recent_restarted"]
        if type(blocks) is not int or not 1 <= blocks <= victims:
            return None
        total += restarted
        # Every nonsingleton block accounts for at least one of the excess victims.
        singletons += max(0, restarted - 2 * (victims - blocks))
    if total <= 0 or singletons < .8 * total:
        return None
    step = arm["step"]
    saved = complete_checkpoint(run, step).resolve()
    endpoint = arm["checkpoint"] or (arm.get("recovery") or {}).get("checkpoint")
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step))
    scores = holdout(run)
    window = [scores.get(point, {}) for point in range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL)]
    final_top1 = window[-1].get("top1", 0.)
    if (str(saved) != endpoint or (saved / "compensated_attenuation.pt").exists()
            or read(saved / "meta.json").get("recent_postmask_gradients") != {"pending_cut_step": None}
            or net < original["minimum_net"] or any(not 0 < row.get("loss", 0.) <= settings["max_loss"] for row in window)
            or not math.isfinite(final_top1) or final_top1 < settings["min_top1"] - .0025):
        return None
    return {key: value for key, value in original.items() if key not in ("clock", "wall_start")} | {
        "recent_compensated_returns": True,
        "singleton_return_evidence": {"checkpoint": str(saved), "staged_returns": total, "returned_lower_bound": singletons},
    }


def run_integrated_feature_comparison(root, work, state, settings, compute, cycle_clock, request):
    capacity = "opening_floor" in request
    reanchored = "anchor_checkpoint" in request
    attenuated = request.get("compensated_attenuation", False)
    live_consensus = request.get("live_panel_consensus", False)
    energy_cap = request.get("live_panel_consensus_energy_cap")
    stage2_fraction = request.get("live_stage2_cut_fraction")
    continuous = request.get("continuous_stage_balanced_recovery", False)
    long_ramp = request.get("compensated_attenuation_long_ramp", False)
    postmask = request.get("recent_postmask_gradients", False)
    compensated_returns = request.get("recent_compensated_returns", False)
    origin = state
    if reanchored:
        if compensated_returns:
            plan = work / COMPENSATED_RETURN_PLAN
            result = work / COMPENSATED_RETURN_RESULT
            phase_name = COMPENSATED_RETURN_PHASE
        elif postmask:
            plan = work / POSTMASK_RETURN_PLAN
            result = work / POSTMASK_RETURN_RESULT
            phase_name = POSTMASK_RETURN_PHASE
        elif long_ramp:
            plan = work / LONG_RAMP_STAGE_BALANCED_PLAN
            result = work / LONG_RAMP_STAGE_BALANCED_RESULT
            phase_name = LONG_RAMP_STAGE_BALANCED_PHASE
        elif continuous:
            plan = work / CONTINUOUS_STAGE_BALANCED_PLAN
            result = work / CONTINUOUS_STAGE_BALANCED_RESULT
            phase_name = CONTINUOUS_STAGE_BALANCED_PHASE
        elif stage2_fraction is not None:
            plan = work / STAGE_BALANCED_FEATURE_PLAN
            result = work / STAGE_BALANCED_FEATURE_RESULT
            phase_name = STAGE_BALANCED_FEATURE_PHASE
        elif energy_cap is not None:
            plan = work / ENERGY_BOUNDED_CONSENSUS_PLAN
            result = work / ENERGY_BOUNDED_CONSENSUS_RESULT
            phase_name = ENERGY_BOUNDED_CONSENSUS_PHASE
        elif live_consensus:
            plan = work / LIVE_CONSENSUS_FEATURE_PLAN
            result = work / LIVE_CONSENSUS_FEATURE_RESULT
            phase_name = LIVE_CONSENSUS_FEATURE_PHASE
        elif attenuated:
            plan = work / ATTENUATED_FEATURE_PLAN
            result = work / ATTENUATED_FEATURE_RESULT
            phase_name = ATTENUATED_FEATURE_PHASE
        else:
            plan = work / REANCHORED_FEATURE_PLAN
            result = work / REANCHORED_FEATURE_RESULT
            phase_name = REANCHORED_FEATURE_PHASE
        state = {**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]}
    elif capacity:
        plan = work / INTEGRATED_FEATURE_CAPACITY_PLAN
        result = work / INTEGRATED_FEATURE_CAPACITY_RESULT
        phase_name = INTEGRATED_FEATURE_CAPACITY_PHASE
    else:
        plan = work / INTEGRATED_FEATURE_PLAN
        result = work / INTEGRATED_FEATURE_RESULT
        phase_name = INTEGRATED_FEATURE_PHASE
    if not plan.is_file():
        record(plan, {**request, "clock": meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    frozen = read(plan)
    if any(frozen.get(key) != value for key, value in request.items()):
        raise ValueError("Integrated feature recovery differs from its frozen comparison")

    def time_left():
        remaining = compute.checkpoint()
        allowance = ATTENUATED_FEATURE_SECONDS if attenuated else INTEGRATED_FEATURE_SECONDS
        available = min(allowance - charged_since(compute, frozen["clock"], remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Integrated-feature comparison reached its allowance")
        return available

    scope = request["curvature"]
    recipe = {**settings, **scope, "recovery_profile": "early", "cut_cadence": request["cut_cadence"],
              "defrost_ratio": request["defrost_ratio"], "bounded_label_smoothing": 0., "bounded_train_img_size": 224,
              "averaged_fixed_tail_blocks": request["last_blocks"], "recovery_weight_average_every": RECOVERY_INTERVAL,
              "averaged_recovery_lr": request["averaged_recovery_lr"], "bounded_minimum_net": request["minimum_net"]}
    if continuous:
        recipe.update(recovery_profile="baseline", training_lr=2.5e-5, extension_lr=1.5e-5, continuous_stage_balanced_recovery=True)
        recipe.pop("late_feature_final_check", None)
    elif long_ramp:
        recipe.pop("late_feature_final_check", None)
    elif request.get("late_feature_final_check"):
        recipe["late_feature_final_check"] = True
    for key in ("recovery_full_resolution_offset", "recovery_smoothing_switch", "averaged_recovery_margin_weight",
                "averaged_recovery_rank_temperature", "averaged_recovery_rank_from_start", "carry_ceiling", "risk_backfill_caps"):
        recipe.pop(key, None)
    if reanchored:
        recipe["bounded_drop_rate"] = read(Path(state["checkpoint"]).parents[1] / "config.json")["model"]["drop_rate"]
    requested_pack = request["frozen_pack"]
    phase = work / phase_name
    phase.mkdir(exist_ok=True)
    options = continuous_pack_options(state["checkpoint"], recipe, recipe, rank_replay=True)
    dose = request["dose"]
    if capacity:
        options["also"] = work / INTEGRATED_FEATURE_PHASE, request["incumbent_dose"]
    try:
        if reanchored:
            if continuous or long_ramp:
                calibration = work / STAGE_BALANCED_FEATURE_PHASE
            else:
                calibration = phase if stage2_fraction is not None else work / REANCHORED_FEATURE_PHASE
            pack = {"pack": str(calibration / "calibration.pt"), "risk_cap": dose["risk_cap"], "loaded_calibration": True,
                    "row_cut_fraction": scope["row_cut_fraction"], "first_row_cut_fraction_max": scope["row_cut_fraction_max"],
                    "emphasize_signed_strength": scope["emphasize_signed_strength"], "minimize_signed_spend": True,
                    "signed_spend_margin": scope["signed_spend_margin"], "activation_residual": True,
                    "pruning_config": str(Path("configs/prune_moving.yaml").resolve()),
                    "opening_floor": request["anchor_opening_floor"]}
        elif requested_pack is None:
            pack = prepare_pack(root, phase, state["checkpoint"], dose, compute, time_left, **options)
            if capacity:
                opening = read(Path(pack["pack"]).with_suffix(".json"))["initial_cut"]["pos_n"]
                if not request["opening_floor"] <= opening <= dose["target"]:
                    raise QualityStop("The wider opening cannot retain the qualified signed count")
        else:
            path = Path(requested_pack["pack"])
            pack = prepare_pack(root, path.parent, state["checkpoint"], dose, compute, time_left, filename=path.name, **options)
            if pack["sha256"] != requested_pack["sha256"]:
                raise ValueError("Integrated late recovery has a different saved opening cut")
        cut = {**pack, "method": "curvature", "budget_carry": True}
        if attenuated:
            cut["compensated_attenuation"] = True
        if long_ramp:
            cut["compensated_attenuation_long_ramp"] = True
        if postmask:
            cut["recent_postmask_gradients"] = True
        if compensated_returns:
            cut["recent_compensated_returns"] = True
        if "carry_ceiling" in request:
            cut["carry_ceiling"] = request["carry_ceiling"]
        if live_consensus:
            cut["live_panel_consensus"] = True
        if energy_cap is not None:
            cut["live_panel_consensus_energy_cap"] = energy_cap
        if stage2_fraction is not None:
            cut["live_stage2_cut_fraction"] = stage2_fraction
        for key in ("row_cut_fraction_max", "carry_multiplier", "refresh_reconstruction", "limit_compensation",
                    "project_compensation", "repair_recent_defrost", "localize_compensation", "live_activation_residual"):
            cut[key] = scope[key]
        arm = cut_arm(root, work, state, recipe, compute, phase_name, "curvature",
                      dose["budget"], dose["target"], bounded_cut=cut, timeout=time_left)
        elapsed = arm["finished_at"] - frozen["wall_start"] + request["calibration_seconds"]
        rate = arm["net"] * 3600 / elapsed if elapsed > 0 else 0.
        if (not arm["checkpoint"] or arm["net"] < request["minimum_net"] or not 0 < rate < math.inf
                or not retains_cut_dose(arm["cuts"], dose["target"], request["cut_cadence"],
                                        0. if capacity or reanchored or request.get("retained_qualified_dose") else .98)
                or reanchored and arm["cuts"][0]["pos_n"] < request["anchor_opening_floor"]):
            raise QualityStop("Integrated feature recovery missed its removal or absolute holdout gate")
        if not qualify(root, work, state, recipe, compute, arm, time_left):
            raise QualityStop("Integrated feature recovery missed matched holdout")
    except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        if isinstance(exc, ValueError) and (not reanchored or str(exc) != "The trainer rejected its frozen calibration inputs"):
            raise
        if (isinstance(exc, RuntimeError) and not isinstance(exc, (TrialTimeLimit, QualityStop, TrainingInputsError))
                and "safety stop recorded" not in str(exc)):
            raise
        reason = str(exc)
        opening = phase / "calibration.json"
        if reanchored and isinstance(exc, QualityStop) and opening.is_file():
            count = read(opening)["initial_cut"]["pos_n"]
            if count < request["anchor_opening_floor"]:
                reason = f"The recovered anchor supplied {count} of {request['anchor_opening_floor']} required opening weights"
        record(result, {"source": origin["checkpoint"], "reason": reason})
        return None
    if reanchored:
        receipt = {CONTINUOUS_STAGE_BALANCED_PHASE: "continuous_stage_balanced_recovery",
                   LONG_RAMP_STAGE_BALANCED_PHASE: "long_ramp_stage_balanced",
                   POSTMASK_RETURN_PHASE: "postmask_return",
                   COMPENSATED_RETURN_PHASE: "compensated_return",
                   STAGE_BALANCED_FEATURE_PHASE: "stage_balanced_feature", ENERGY_BOUNDED_CONSENSUS_PHASE: "energy_consensus_feature",
                   LIVE_CONSENSUS_FEATURE_PHASE: "live_consensus_feature",
                   ATTENUATED_FEATURE_PHASE: "attenuated_feature", REANCHORED_FEATURE_PHASE: "reanchored_feature"}[phase_name]
        return publish_saved_wide(root, work, origin, recipe, compute, cycle_clock, request, arm, receipt, rate)
    if capacity:
        return publish_saved_wide(root, work, state, recipe, compute, cycle_clock, request, arm, "integrated_feature_capacity", rate)
    if attenuated or rate < request["minimum_rate"]:
        return publish_saved_wide(root, work, state, recipe, compute, cycle_clock, request, arm, "integrated_feature_recovery", rate)
    tier = {"sha256": pack["sha256"], "risk_cap": dose["risk_cap"]}
    arm = {**arm, "defrost_ratio": request["defrost_ratio"]}
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock,
                                   {**request, "pool_tier": tier, "in_process_averaging": True, "control_end": arm["step"]}, arm, rate)


def integrated_feature_extension_plan(root, work, state, settings, deadline, *, now=None):
    """Keep a wide mask one more interval when its two latest checks already pass."""
    now = time.time() if now is None else now
    phase = work / INTEGRATED_FEATURE_PHASE
    paths = (work / INTEGRATED_FEATURE_PLAN, work / INTEGRATED_FEATURE_RESULT, phase / "arm.json")
    if (deadline is None or any((work / name).is_file() for name in ("accepted.json", INTEGRATED_FEATURE_EXTENSION_RESULT))
            or not all(path.is_file() for path in paths)):
        return None
    plan, failure, arm = (read(path) for path in paths)
    source, step = state["checkpoint"], arm["step"]
    run = root / f"fast_c{state['cycle'] + 1:03d}_deadline_{INTEGRATED_FEATURE_PHASE}"
    if ((plan["source"], failure["source"], arm["source"], arm["run"]) != (source, source, source, run.name)
            or plan.get("late_feature_final_check")
            or failure["reason"] != "Integrated feature recovery missed its removal or absolute holdout gate"
            or arm["checkpoint"] is not None or arm["reason"] not in {"integrated_trend_stop", "integrated_ceiling", "integrated_plateau"}):
        return None
    cadence, dose, ratio = plan["cut_cadence"], plan["dose"], plan["defrost_ratio"]
    cuts, returns = arm["cuts"], arm["defrosts"]
    if (not retains_cut_dose(cuts, dose["target"], cadence, .98) or len(returns) != cadence
            or any(row["restored"] != round(ratio * cut["pos_n"]) for row, cut in zip(returns, cuts, strict=True))):
        return None
    checkpoint = complete_checkpoint(run, step).resolve()
    steps = list(range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL))
    scores = holdout(run)
    window = [scores.get(point, {}) for point in steps]
    saved = arm["recovery"]
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step))
    config = read(run / "config.json")
    optim = config["optim"]
    floor = settings["min_top1"]
    if (str(checkpoint) != saved["checkpoint"] or net < plan["minimum_net"]
            or not late_feature_window_one_check_away([row.get("loss", 0.) for row in window],
                                                      [row.get("top1", math.nan) for row in window], settings["max_loss"], floor)
            or not observed_feature_recovery(run, optim["averaged_recovery_switch_step"], plan["last_blocks"], steps)):
        return None
    averages = checkpoint / "recovery_average.pt"
    if not averages.is_file():
        return None
    import torch

    weights = torch.load(averages, map_location="cpu", weights_only=True, mmap=True)
    if (weights["step"], weights["anchor_step"], weights["anchors"], weights["interval"]) != (step, step, None, RECOVERY_INTERVAL):
        return None
    elapsed = (checkpoint / "meta.json").stat().st_mtime - plan["wall_start"] + plan["calibration_seconds"]
    allowance = INTEGRATED_FEATURE_SECONDS - elapsed
    phase_exists = (work / INTEGRATED_FEATURE_EXTENSION).is_file()
    if not 0 < elapsed < math.inf or allowance < 1800 or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if phase_exists else allowance):
        return None
    return {"source": source, "run": run.name, "checkpoint": str(checkpoint), "step": step, "end": step + RECOVERY_INTERVAL,
            "dose": dose, "cut_cadence": cadence, "last_blocks": plan["last_blocks"], "minimum_net": plan["minimum_net"],
            "candidate_seconds": elapsed, "allowance": allowance, "learning_rate": optim["averaged_recovery_lr"],
            "prefix_averaging_start": optim["averaged_recovery_switch_step"], "prefix_initial_lr": optim["lr"],
            "prefix_switch": [optim["recovery_switch_step"], optim["recovery_lr"]],
            "drop_rate": config["model"]["drop_rate"], "grad_clip": optim.get("clip_grad")}


def run_integrated_feature_extension(root, work, state, settings, compute, cycle_clock, request):
    path = work / INTEGRATED_FEATURE_EXTENSION
    if not path.is_file():
        record(path, {**request, "clock": meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    saved = read(path)
    if any(saved.get(key) != value for key, value in request.items()):
        raise ValueError("Saved feature extension belongs to a different checkpoint")

    def time_left():
        remaining = compute.checkpoint()
        available = min(request["allowance"] - charged_since(compute, saved["clock"], remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Saved feature recovery reached its comparison allowance")
        return available

    def tail_time_left():
        available = min(time_left(), 480. - (time.time() - saved["wall_start"]))
        if available <= 20:
            raise TrialTimeLimit("Saved feature recovery reached its candidate allowance")
        return available

    step, end = request["step"], request["end"]
    original = read(work / INTEGRATED_FEATURE_PHASE / "arm.json")
    trial = {**original, "checkpoint": request["checkpoint"]}
    recipe = {**settings, "bounded_train_img_size": 224, "bounded_label_smoothing": 0., "bounded_drop_rate": request["drop_rate"],
              "fixed_tail_lr": request["learning_rate"], "skip_fixed_mask_collection": True,
              "averaged_fixed_tail_blocks": request["last_blocks"], "recovery_weight_average_every": RECOVERY_INTERVAL,
              "fixed_recovery_average_start": step}
    for key in ("recovery_full_resolution_offset", "recovery_smoothing_switch", "bounded_grad_clip"):
        recipe.pop(key, None)
    shared = {"eval_relative": True, "skip_fixed_mask_collection": True, "label_smoothing": 0., "train_img_size": 224,
              "model_drop_rate": request["drop_rate"], "recovery_weight_average_every": RECOVERY_INTERVAL,
              "averaged_fixed_tail_blocks": request["last_blocks"], "timeout": time_left}
    if request["grad_clip"] is not None:
        recipe["bounded_grad_clip"] = shared["grad_clip"] = request["grad_clip"]
    try:
        candidate = continue_saved_split(root, state, recipe, compute, trial, end, request["minimum_net"], tail_time_left)
        parent, start = Path(state["checkpoint"]), state["step"]
        options = {**shared, "step_lr": tuple(request["prefix_switch"]), "averaged_recovery_lr": request["learning_rate"],
                   "fixed_recovery_average_start": request["prefix_averaging_start"]}
        name = f"fast_c{state['cycle'] + 1:03d}_control_feature_extension_{end}"
        reference = train(name, root, parent, None, start, end - start, lr=request["prefix_initial_lr"],
                          before_launch=lambda: check_launch(root, compute, 0), training_options=options)
        steps = list(range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
        if (not same_checkpoint_masks(parent, reference)
                or not observed_feature_recovery(reference.parents[1], request["prefix_averaging_start"], request["last_blocks"], steps)):
            raise QualityStop("Saved feature control changed its mask or recovery phase")
        passed, window = matched_window(holdout(Path(candidate["checkpoint"]).parents[1]), holdout(reference.parents[1]), end)
        pair = {"source": str(parent), "checkpoint": candidate["checkpoint"], "control": str(reference),
                "schedule": request, "passed": passed, "window": window}
        record(work / f"{candidate['run']}_pair.json", pair)
        if not passed:
            raise QualityStop("Saved feature recovery missed matched holdout")
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        if (isinstance(exc, RuntimeError) and not isinstance(exc, (TrialTimeLimit, QualityStop, TrainingInputsError))
                and "safety stop recorded" not in str(exc)):
            raise
        record(work / INTEGRATED_FEATURE_EXTENSION_RESULT, {"source": state["checkpoint"], "reason": str(exc)})
        return None
    elapsed = (Path(candidate["checkpoint"]) / "meta.json").stat().st_mtime - saved["wall_start"] + request["candidate_seconds"]
    return publish_saved_wide(root, work, state, recipe, compute, cycle_clock, request, candidate,
                              "integrated_feature_extension", candidate["net"] * 3600 / elapsed)


def wider_feature_tail_plan(root, work, state, settings, deadline, *, now=None, allow_completed=False):
    """Use both complete saved branches when the fast two-block tail leaves a matched quality gap."""
    now = time.time() if now is None else now
    path = work / WIDER_FEATURE_TAIL_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else WIDER_FEATURE_TAIL_SECONDS)
            or (work / "accepted.json").is_file() or ((not allow_completed) and (work / WIDER_FEATURE_TAIL_RESULT).is_file())):
        return None
    extension, failure = (work / name for name in (INTEGRATED_FEATURE_EXTENSION, INTEGRATED_FEATURE_EXTENSION_RESULT))
    if not extension.is_file() or not failure.is_file():
        return None
    trial, miss = read(extension), read(failure)
    source, step = state["checkpoint"], trial["end"]
    if (trial["source"] != source or miss != {"source": source, "reason": "Saved feature recovery missed matched holdout"}):
        return None
    name = f"{trial['run']}_tail_{step}"
    receipt = work / f"{name}_pair.json"
    if not receipt.is_file():
        return None
    pair = read(receipt)
    if pair.get("source") != source or pair.get("passed") is not False:
        return None
    window = pair.get("window", ())
    if ([row.get("step") for row in window] != [step - 500, step - 250, step]
            or not any(.005 < row["ce_gap"] <= .021 for row in window)
            or not all(-.008 <= row["top1_gap"] and row["ce_gap"] <= .021 for row in window)):
        return None
    candidate, control = Path(pair["checkpoint"]), Path(pair["control"])
    control_run = f"fast_c{state['cycle'] + 1:03d}_control_feature_extension_{step}"
    if (candidate != complete_checkpoint(root / name, step).resolve()
            or control != complete_checkpoint(root / control_run, step).resolve()
            or not acceptable(candidate.parents[1], step, settings["max_loss"], settings["min_top1"])):
        return None
    return {"source": source, "candidate": str(candidate), "control": str(control), "step": step,
            "end": step + 3 * RECOVERY_INTERVAL, "last_blocks": 8, "learning_rate": trial["learning_rate"],
            "drop_rate": trial["drop_rate"], "grad_clip": trial["grad_clip"], "dose": trial["dose"],
            "cut_cadence": trial["cut_cadence"], "minimum_net": trial["minimum_net"],
            "candidate_seconds": (candidate / "meta.json").stat().st_mtime - trial["wall_start"] + trial["candidate_seconds"]}


def targeted_feature_tail_plan(root, work, state, settings, deadline, *, now=None):
    """Use the measured concentrated mask changes in the saved C383 pair."""
    now = time.time() if now is None else now
    path = work / TARGETED_FEATURE_TAIL_PLAN
    wide_result, stage_result = (work / name for name in (WIDER_FEATURE_TAIL_RESULT, ATTENUATED_FEATURE_RESULT))
    if (state["cycle"] != 382 or deadline is None
            or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else WIDER_FEATURE_TAIL_SECONDS)
            or (work / TARGETED_FEATURE_TAIL_RESULT).is_file() or not all(item.is_file() for item in (wide_result, stage_result))):
        return None
    failed_wider, failed_staged = read(wide_result), read(stage_result)
    if (failed_wider != {"source": state["checkpoint"], "reason": "Saved split continuation failed the absolute holdout gate"}
            or failed_staged.get("source") != state["checkpoint"]):
        return None
    prior = wider_feature_tail_plan(root, work, state, settings, deadline, now=now, allow_completed=True)
    if prior is None or prior["step"] != 1016750:
        return None
    # Stage 2 block 17 is within 0.05 percentage points of the worst relative
    # loss and saves backward through 11 blocks. Stage 3 block 4 lost the most weights.
    return {key: value for key, value in prior.items() if key != "last_blocks"} | {"backbone_blocks": [[2, 17], [3, 4]]}


def stage_balanced_saved_tail_plan(root, work, state, settings, deadline, *, now=None):
    """Recover the largest verified mask without paying for the same cuts again."""
    now = time.time() if now is None else now
    path = work / STAGE_BALANCED_SAVED_TAIL_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else STAGE_BALANCED_SAVED_TAIL_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", STAGE_BALANCED_SAVED_TAIL_RESULT))):
        return None
    phase = work / STAGE_BALANCED_FEATURE_PHASE
    files = (work / STAGE_BALANCED_FEATURE_PLAN, work / STAGE_BALANCED_FEATURE_RESULT, phase / "arm.json")
    if not all(item.is_file() for item in files):
        return None
    original, miss, arm = (read(item) for item in files)
    if (original["source"] != state["checkpoint"] or miss["source"] != state["checkpoint"]
            or arm["source"] != original["anchor_checkpoint"] or miss["reason"] not in (
                "Integrated feature recovery missed its removal or absolute holdout gate",
                "Integrated feature recovery missed matched holdout") or arm["reason"] not in (
                    "integrated_trend_stop", "integrated_plateau", "integrated_ceiling", "base_accepted", "extension_accepted")):
        return None
    cadence, step = original["cut_cadence"], arm["step"]
    if (len(arm["cuts"]) != cadence or len(arm.get("defrosts", ())) != cadence or len(arm.get("stage2_allocation_screens", ())) != 2
            or not all(row.get("passed") is True for row in arm["stage2_allocation_screens"])):
        return None
    net = sum(cut["pos_n"] for cut in arm["cuts"]) - sum(row["restored"] for row in arm["defrosts"])
    if net < original["minimum_net"]:
        return None
    run = root / arm["run"]
    scores = holdout(run)
    recent = [scores.get(step - offset * RECOVERY_INTERVAL, {}) for offset in (2, 1, 0)]
    if (not all(row.get("top1", 0.) >= settings["min_top1"] - .006 and 0 < row.get("loss", 0.) <= settings["max_loss"]
                for row in recent) or recent[-1]["loss"] > .652 or recent[-1]["loss"] > recent[0]["loss"]):
        return None
    if miss["reason"] == "Integrated feature recovery missed matched holdout":
        pair_file = work / f"{arm['run']}_pair.json"
        if not pair_file.is_file():
            return None
        pair = read(pair_file)
        if (pair.get("passed") is not False or pair.get("source") != original["anchor_checkpoint"]
                or pair.get("checkpoint") != arm["checkpoint"] or len(pair.get("window", ())) != 3
                or any(row["ce_gap"] > .018 for row in pair["window"])):
            return None
    from pruning_saved_mask_repair import stage3_damage_blocks

    try:
        candidate = complete_checkpoint(run, step).resolve()
        blocks = stage3_damage_blocks(Path(state["checkpoint"]), candidate, net)
    except (OSError, RuntimeError, ValueError):
        return None
    config = read(run / "config.json")
    return {"source": state["checkpoint"], "candidate": str(candidate), "step": step, "end": step + 3 * RECOVERY_INTERVAL,
            "backbone_blocks": blocks, "stage_balanced": True, "anchor_checkpoint": original["anchor_checkpoint"],
            "anchor_step": original["anchor_step"], "prefix_blocks": original.get("last_blocks", 2),
            "learning_rate": original["averaged_recovery_lr"], "drop_rate": config["model"]["drop_rate"],
            "grad_clip": config["optim"].get("clip_grad"), "dose": original["dose"], "cut_cadence": cadence,
            "minimum_net": original["minimum_net"], "candidate_seconds": arm["seconds"]}


def stage_balanced_full_tail_plan(root, work, state, settings, deadline, *, now=None):
    """Let all layers recover the validated mask when the selected scope falls short."""
    now = time.time() if now is None else now
    path = work / STAGE_BALANCED_FULL_TAIL_PLAN
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else STAGE_BALANCED_SAVED_TAIL_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", STAGE_BALANCED_FULL_TAIL_RESULT))):
        return None
    files = (work / STAGE_BALANCED_SAVED_TAIL_PLAN, work / STAGE_BALANCED_SAVED_TAIL_RESULT)
    if not all(item.is_file() for item in files):
        return None
    prior, miss = (read(item) for item in files)
    if (prior.get("source") != state["checkpoint"] or not prior.get("stage_balanced")
            or miss != {"source": state["checkpoint"], "reason": "Saved split continuation failed the absolute holdout gate"}):
        return None
    original, step = Path(prior["candidate"]), prior["end"]
    name = f"{original.parents[1].name}_selected_backbone_tail_{step}"
    try:
        candidate = complete_checkpoint(root / name, step).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    candidate_seconds = (candidate / "meta.json").stat().st_mtime - prior["wall_start"] + prior["candidate_seconds"]
    return {key: value for key, value in prior.items() if key not in ("clock", "wall_start", "backbone_blocks")} | {
        "full_recovery": True, "candidate": str(candidate), "step": step, "learning_rate": 2e-5,
        "minimum_end": step + 3 * RECOVERY_INTERVAL, "end": step + 4 * RECOVERY_INTERVAL,
        "candidate_seconds": candidate_seconds, "prefix_candidate": str(original), "prefix_step": prior["step"],
        "prefix_backbone_blocks": prior["backbone_blocks"], "prefix_backbone_lr": prior["learning_rate"],
    }


def run_wider_feature_tail(root, work, state, settings, compute, cycle_clock, request):
    backbone_blocks = request.get("backbone_blocks")
    targeted = backbone_blocks is not None
    stage_balanced = request.get("stage_balanced", False)
    full_recovery = request.get("full_recovery", False)
    if full_recovery:
        path, result, phase = STAGE_BALANCED_FULL_TAIL_PLAN, STAGE_BALANCED_FULL_TAIL_RESULT, STAGE_BALANCED_FEATURE_PHASE
        allowance, receipt = STAGE_BALANCED_SAVED_TAIL_SECONDS, "stage_balanced_full_tail"
    elif stage_balanced:
        path, result, phase = STAGE_BALANCED_SAVED_TAIL_PLAN, STAGE_BALANCED_SAVED_TAIL_RESULT, STAGE_BALANCED_FEATURE_PHASE
        allowance, receipt = STAGE_BALANCED_SAVED_TAIL_SECONDS, "stage_balanced_saved_tail"
    else:
        path, result = (TARGETED_FEATURE_TAIL_PLAN, TARGETED_FEATURE_TAIL_RESULT) if targeted else (WIDER_FEATURE_TAIL_PLAN, WIDER_FEATURE_TAIL_RESULT)
        phase, allowance = INTEGRATED_FEATURE_PHASE, WIDER_FEATURE_TAIL_SECONDS
        receipt = "targeted_feature_tail" if targeted else "wider_feature_tail"
    path = work / path
    if not path.is_file():
        record(path, {**request, "clock": meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    frozen = read(path)
    if any(frozen.get(key) != value for key, value in request.items()):
        raise ValueError("The wider feature tail differs from its saved checkpoints or schedule")

    def time_left():
        remaining = compute.checkpoint()
        available = min(allowance - charged_since(compute, frozen["clock"], remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Wider feature recovery reached its comparison allowance")
        return available

    step, end = request["step"], request["end"]
    if full_recovery:
        scope, suffix = {}, "_full_model"
    elif targeted:
        scope, suffix = {"averaged_fixed_backbone_blocks": backbone_blocks}, "_selected_backbone"
    else:
        scope, suffix = {"averaged_fixed_tail_blocks": request["last_blocks"]}, ""
    recipe = {**settings, "bounded_train_img_size": 224, "bounded_label_smoothing": 0., "bounded_drop_rate": request["drop_rate"],
              "fixed_tail_lr": request["learning_rate"], "skip_fixed_mask_collection": True,
              "recovery_weight_average_every": RECOVERY_INTERVAL, "fixed_recovery_average_start": step, **scope}
    if targeted or full_recovery:
        recipe.pop("fixed_tail_blocks", None)
        recipe.pop("averaged_fixed_tail_blocks", None)
    for key in ("recovery_full_resolution_offset", "recovery_smoothing_switch", "bounded_grad_clip"):
        recipe.pop(key, None)
    if request["grad_clip"] is not None:
        recipe["bounded_grad_clip"] = request["grad_clip"]
    original = read(work / phase / "arm.json")
    candidate = Path(request["candidate"])
    recovery_state = ({**state, "checkpoint": request["anchor_checkpoint"], "step": request["anchor_step"]} if stage_balanced else state)
    try:
        trial = {**original, "checkpoint": str(candidate), "step": step, "run": candidate.parents[1].name + suffix}
        if full_recovery:
            trial["minimum_end"] = request["minimum_end"]
        chosen = continue_saved_split(root, recovery_state, recipe, compute,
                                     trial, end, request["minimum_net"], time_left)
        if full_recovery:
            end = chosen["step"]
        candidate_seconds = (Path(chosen["checkpoint"]) / "meta.json").stat().st_mtime - frozen["wall_start"] + request["candidate_seconds"]
        options = {"eval_relative": True, "skip_fixed_mask_collection": True, "label_smoothing": 0., "train_img_size": 224,
                   "model_drop_rate": request["drop_rate"], "recovery_weight_average_every": RECOVERY_INTERVAL,
                   "fixed_recovery_average_start": step, "timeout": time_left, **scope}
        if request["grad_clip"] is not None:
            options["grad_clip"] = request["grad_clip"]
        if stage_balanced:
            prefix_candidate, prefix_step = ((Path(request["prefix_candidate"]), request["prefix_step"])
                                             if full_recovery else (candidate, step))
            prefix = integrated_feature_schedule(read(prefix_candidate.parents[1] / "config.json"), recovery_state["step"], prefix_step,
                                                 request["prefix_blocks"])
            control = train_integrated_feature_control(root, recovery_state, prefix, compute, prefix_step, time_left)
            if full_recovery:
                blocks = request["prefix_backbone_blocks"]
                intermediate = {**options, "fixed_recovery_average_start": prefix_step, "averaged_fixed_backbone_blocks": blocks}
                compared = train(f"{control.parents[1].name}_selected_backbone_tail_{step}", root, control, None,
                                 prefix_step, step - prefix_step, lr=request["prefix_backbone_lr"],
                                 before_launch=lambda: check_launch(root, compute, 0), training_options=intermediate)
                intermediates = list(range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL))
                if (not same_checkpoint_masks(control, compared)
                        or not observed_feature_recovery(compared.parents[1], prefix_step, None, intermediates, backbone_blocks=blocks)):
                    raise QualityStop("The replayed stage 3 control changed its mask or recovery scope")
                control = compared
        else:
            control = Path(request["control"])
        reference = train(f"{control.parents[1].name}{suffix}_tail_{end}", root, control, None, step, end - step, lr=request["learning_rate"],
                          before_launch=lambda: check_launch(root, compute, 0), training_options=options)
        chosen_run, reference_run = Path(chosen["checkpoint"]).parents[1], reference.parents[1]
        steps = list(range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
        runs = (chosen_run, reference_run)
        same_scope = (all(observed_full_recovery(run, step, steps) for run in runs) if full_recovery
                      else all(observed_feature_recovery(run, step, request.get("last_blocks"), steps,
                                                        **({"backbone_blocks": backbone_blocks} if targeted else {})) for run in runs))
        if not same_checkpoint_masks(control, reference) or not same_scope:
            raise QualityStop("Wider feature recovery changed its control mask or matched scope")
        passed, window = matched_window(holdout(chosen_run), holdout(reference_run), end)
        record(work / f"{chosen['run']}_pair.json", {"source": state["checkpoint"], "checkpoint": chosen["checkpoint"],
                                                     "control": str(reference), "passed": passed, "window": window})
        if not passed:
            raise QualityStop("Wider feature recovery missed matched holdout")
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        if (isinstance(exc, RuntimeError) and not isinstance(exc, (TrialTimeLimit, QualityStop, TrainingInputsError))
                and "safety stop recorded" not in str(exc)):
            raise
        record(work / result, {"source": state["checkpoint"], "reason": str(exc)})
        return None
    return publish_saved_wide(root, work, state, recipe, compute, cycle_clock, request, chosen,
                              receipt, chosen["net"] * 3600 / candidate_seconds)


def signed_mask_repair_plan(root, work, state, settings, deadline, *, now=None):
    now = time.time() if now is None else now
    scaled = (work / SIGNED_MASK_REPAIR_RESULT).is_file()
    plan_name, result_name, artifact_name = ((SCALED_MASK_REPAIR_PLAN, SCALED_MASK_REPAIR_RESULT, "scaled_mask_repair.pt") if scaled
                                             else (SIGNED_MASK_REPAIR_PLAN, SIGNED_MASK_REPAIR_RESULT, "signed_mask_repair.pt"))
    path, artifact = work / plan_name, work / artifact_name
    prior_plan, prior_result = work / WIDER_FEATURE_TAIL_PLAN, work / WIDER_FEATURE_TAIL_RESULT
    if (deadline is None or deadline - now < CHECKPOINT_GRACE_SECONDS + (25 if path.is_file() else SIGNED_MASK_REPAIR_SECONDS)
            or any((work / name).is_file() for name in ("accepted.json", result_name))
            or not all(item.is_file() for item in (artifact, prior_plan, prior_result))):
        return None
    previous, outcome = read(prior_plan), read(prior_result)
    parent = state["checkpoint"]
    if previous["source"] != parent or outcome.get("source") != parent or not outcome.get("reason"):
        return None
    import torch

    from sparsify.pruning.saved_mask_repair import digest_file, repair_scale

    candidate, control, step = Path(previous["candidate"]), Path(previous["control"]), previous["step"]
    plan = torch.load(artifact, map_location="cpu", mmap=True, weights_only=True)
    scale = repair_scale(plan)
    net, returned = plan["net_before"], plan["returned"]
    if (plan["parent"]["path"] != parent or plan["candidate"]["path"] != str(candidate) or plan["step"] != step
            or not 0 < returned <= 3 * net // 20 or net < previous["minimum_net"]
            or any(complete_checkpoint(cp.parents[1], step).resolve() != cp for cp in (candidate, control))
            or not acceptable(candidate.parents[1], step, settings["max_loss"], settings["min_top1"])):
        return None
    if scaled:
        calibration = plan["scale_calibration"]
        original_repair = work / "signed_mask_repair.pt"
        if (read(work / SIGNED_MASK_REPAIR_RESULT).get("source") != parent or scale == .5
                or not original_repair.is_file() or calibration["original_plan_sha256"] != digest_file(original_repair)):
            return None
    else:
        calibration = {}
    return {key: previous[key] for key in ("source", "candidate", "control", "step", "end", "learning_rate", "drop_rate",
                                           "grad_clip", "dose", "cut_cadence")} | {
        "artifact": str(artifact), "sha256": digest_file(artifact), "returned": returned, "last_blocks": 2,
        "minimum_net": math.ceil(.998 * (net - returned)),
        "candidate_seconds": previous["candidate_seconds"] + plan["gradient"]["elapsed_seconds"],
        **({"restoration_scale": scale, "scale_calibration_seconds": calibration["elapsed_seconds"]} if scaled else {}),
    }


def run_signed_mask_repair(root, work, state, settings, compute, cycle_clock, request):
    from sparsify.pruning.saved_mask_repair import verify_repaired_checkpoint_mask

    scaled = "restoration_scale" in request
    path = work / (SCALED_MASK_REPAIR_PLAN if scaled else SIGNED_MASK_REPAIR_PLAN)
    if not path.is_file():
        record(path, {**request, "clock": meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    frozen = read(path)
    if any(frozen.get(key) != value for key, value in request.items()):
        raise ValueError("The signed mask repair differs from its calibrated selection or schedule")

    def time_left():
        remaining = compute.checkpoint()
        available = min(SIGNED_MASK_REPAIR_SECONDS - charged_since(compute, frozen["clock"], remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Signed mask repair reached its comparison allowance")
        return available

    candidate, control = (Path(request[key]) for key in ("candidate", "control"))
    step, end = request["step"], request["end"]
    span = end - step
    options = {"eval_relative": True, "skip_fixed_mask_collection": True, "label_smoothing": 0., "train_img_size": 224,
               "model_drop_rate": request["drop_rate"], "recovery_weight_average_every": RECOVERY_INTERVAL,
               "fixed_recovery_average_start": step, "averaged_fixed_tail_blocks": request["last_blocks"], "timeout": time_left}
    if request["grad_clip"] is not None:
        options["grad_clip"] = request["grad_clip"]
    gate = RecoveryGate(span, settings["max_loss"], settings["min_top1"])
    cycle = state["cycle"] + 1
    variant = "scaled_mask_repair" if scaled else "signed_mask_repair"
    name = f"fast_c{cycle:03d}_deadline_{variant}_{end}"
    try:
        checkpoint = train(name, root, candidate, None, step, span, lr=request["learning_rate"],
                           before_launch=lambda: check_launch(root, compute, 0),
                           training_options={**options, "gate": gate, "saved_mask_repair": (request["artifact"], request["sha256"]),
                                             **({"guard_at_start": True} if scaled else {})})
        run = checkpoint.parents[1]
        if not acceptable(run, end, settings["max_loss"], settings["min_top1"]):
            raise QualityStop("The signed repair missed the absolute holdout gate")
        elapsed = ((checkpoint / "meta.json").stat().st_mtime - frozen["wall_start"] + request["candidate_seconds"]
                   + request.get("scale_calibration_seconds", 0.))
        rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes()) if row["kind"] == "saved_mask_repair"]
        if (len(rows) != 1 or (rows[0]["step"], rows[0]["sha256"], rows[0]["returned"]) != (step, request["sha256"], request["returned"])
                or scaled and rows[0].get("restoration_scale") != request["restoration_scale"]
                or not verify_repaired_checkpoint_mask(candidate, checkpoint, Path(request["artifact"]))):
            raise QualityStop("The signed repair did not apply exactly its frozen weight restoration")
        net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, end))
        if net < request["minimum_net"]:
            raise QualityStop("The signed repair fell below its net removal floor")
        reference = train(f"fast_c{cycle:03d}_control_signed_mask_repair_{end}", root, control, None, step, span, lr=request["learning_rate"],
                          before_launch=lambda: check_launch(root, compute, 0), training_options=options)
        steps = list(range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
        if (not same_checkpoint_masks(control, reference)
                or not all(observed_feature_recovery(item, step, request["last_blocks"], steps) for item in (run, reference.parents[1]))):
            raise QualityStop("Signed repair changed its matched recovery schedule or control mask")
        passed, window = matched_window(holdout(run), holdout(reference.parents[1]), end)
        record(work / f"{name}_pair.json", {"source": state["checkpoint"], "checkpoint": str(checkpoint), "control": str(reference),
                                            "passed": passed, "window": window})
        if not passed:
            raise QualityStop("The signed repair missed matched holdout")
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        if (isinstance(exc, RuntimeError) and not isinstance(exc, (TrialTimeLimit, QualityStop, TrainingInputsError))
                and "safety stop recorded" not in str(exc)):
            raise
        result = work / (SCALED_MASK_REPAIR_RESULT if scaled else SIGNED_MASK_REPAIR_RESULT)
        record(result, {"source": state["checkpoint"], "reason": str(exc)})
        return None
    original = read(work / INTEGRATED_FEATURE_PHASE / "arm.json")
    recovery = {**original["recovery"], "checkpoint": str(checkpoint), "step": end, "run": name, "status": "passed", "censored": False,
                "outcome": {"offset": span, "status": "passed", "censored": False}}
    chosen = {**original, "checkpoint": str(checkpoint), "step": end, "run": name, "net": net,
              "reason": "extension_accepted", "recovery": recovery}
    return publish_saved_wide(root, work, state, settings, compute, cycle_clock, request, chosen, variant, net * 3600 / elapsed)


def run_long_window_recovery(root, work, state, settings, compute, cycle_clock, request, *, averaging=False,
                             saved_average=False):
    averaged_tail = request.get("averaged_window_tail", False)
    settle = request.get("settle_run")
    if settle:
        planner, result, phase = averaged_window_settle_plan, AVERAGED_WINDOW_SETTLE_RESULT, work / "bounded_averaged_window"
    elif averaged_tail:
        planner, result, phase = averaged_window_tail_plan, AVERAGED_WINDOW_TAIL_RESULT, work / "bounded_averaged_window"
    else:
        planner = long_window_average_plan if averaging else long_window_recovery_plan
        result = LONG_WINDOW_AVERAGE_SAVED_RESULT if saved_average else (
            LONG_WINDOW_AVERAGE_RESULT if averaging else LONG_WINDOW_RECOVERY_RESULT)
        phase = work / "bounded_long_window"
    if request != planner(root, work, state, settings, compute.deadline):
        raise QualityStop("Saved longer-window recovery no longer matches the original mask")
    clock = phase / ("settle_clock.json" if settle else "averaging_clock.json" if averaging else "recovery_clock.json")
    if not clock.is_file():
        record(clock, {**meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    started = read(clock)

    def time_left():
        remaining = compute.checkpoint()
        available = min(CONTINUOUS_CE_SECONDS - charged_since(compute, started, remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Saved longer-window recovery reached its time allowance")
        return available

    recipe = {**allocation_tail_recipe(settings, request, False), "bounded_train_img_size": request["train_img_size"]}
    recipe.pop("recovery_full_resolution_offset", None)
    trial = {**read(phase / "arm.json"), "checkpoint": request["endpoint"], "step": request["tail_start"]}
    if averaging:
        recipe["recovery_weight_average_every"] = request["recovery_weight_average_every"]
        if not averaged_tail:
            trial["run"] += "_averaged"
    if averaged_tail:
        recipe["skip_fixed_mask_collection"] = True
        recipe["fixed_tail_lr"] = request["fixed_tail_lr"]
    if settle:
        trial.update(run=settle, minimum_end=request["minimum_end"])
    try:
        arm = continue_saved_split(root, state, recipe, compute, trial, request["tail_end"], request["minimum_net"], time_left)
        elapsed = (Path(arm["checkpoint"]) / "meta.json").stat().st_mtime - started["wall_start"] + request["candidate_seconds"]
        rate = arm["net"] * 3600 / elapsed if elapsed > 0 else 0.
        minimum_rate = 1.15 * state["deadline_policy"]["post_stop_split"]["candidate_rate"] if saved_average else request["minimum_arm_rate"]
        if not minimum_rate <= rate < math.inf or not qualify(root, work, state, recipe, compute, arm, time_left):
            raise QualityStop(LONG_WINDOW_RATE_OR_PAIR_MISS)
    except (subprocess.CalledProcessError, RuntimeError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        if (isinstance(exc, RuntimeError) and not isinstance(exc, (TrialTimeLimit, TrainingInputsError, QualityStop))
                and "safety stop recorded" not in str(exc)):
            raise
        record(work / result, {"source": state["checkpoint"], "reason": str(exc)})
        raise QualityStop(str(exc)) from exc
    tier = {key: arm["bounded_cut"][key] for key in ("sha256", "risk_cap")}
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock,
                                   {**request, "pool_tier": tier, "control_end": arm["step"], "saved_average": saved_average},
                                   arm, rate, saved_reference=True)


def retry_long_window(root, work, state, settings, compute, cycle_clock):
    saved = (work / LONG_WINDOW_RESULT).is_file()
    filename = LONG_WINDOW_ENDPOINT_PLAN if saved else LONG_WINDOW_PLAN
    result = LONG_WINDOW_ENDPOINT_RESULT if saved else LONG_WINDOW_RESULT
    if (work / result).is_file():
        return None
    planner = long_window_endpoint_plan if saved else long_window_plan
    request = planner(root, work, state, settings, compute.deadline)
    recover = saved and request is None and not (work / LONG_WINDOW_RECOVERY_RESULT).is_file()
    averaging = saved and request is None and (work / LONG_WINDOW_RECOVERY_RESULT).is_file()
    saved_average = False
    variant = "long_window_saved" if saved else "long_window"
    if recover:
        request = long_window_recovery_plan(root, work, state, settings, compute.deadline)
        filename, result = LONG_WINDOW_RECOVERY_PLAN, LONG_WINDOW_RECOVERY_RESULT
    if averaging:
        filename, result = LONG_WINDOW_AVERAGE_PLAN, LONG_WINDOW_AVERAGE_RESULT
        request = long_window_average_plan(root, work, state, settings, compute.deadline)
        if (work / result).is_file():
            result = LONG_WINDOW_AVERAGE_SAVED_RESULT
            saved_average = (request is not None and not (work / result).is_file()
                             and saved_long_window_average(root, work, state, settings, request))
            if not saved_average:
                averaging = False
                filename, result, variant = AVERAGED_WINDOW_PLAN, AVERAGED_WINDOW_RESULT, "averaged_window"
                if (work / result).is_file():
                    filename, result = AVERAGED_WINDOW_TAIL_PLAN, AVERAGED_WINDOW_TAIL_RESULT
                    if (work / result).is_file():
                        filename, result = AVERAGED_WINDOW_SETTLE_PLAN, AVERAGED_WINDOW_SETTLE_RESULT
                        if (work / result).is_file():
                            return None
                        request = averaged_window_settle_plan(root, work, state, settings, compute.deadline)
                    else:
                        request = averaged_window_tail_plan(root, work, state, settings, compute.deadline)
                    averaging = True
                else:
                    request = averaged_window_plan(root, work, state, settings, compute.deadline)
    if request is None:
        return None
    path = work / filename
    if path.is_file() and read(path) != request:
        raise ValueError("Frozen longer gradient windows changed")
    if not path.is_file():
        record(path, request)
    try:
        if recover or averaging:
            return run_long_window_recovery(root, work, state, settings, compute, cycle_clock, request, averaging=averaging,
                                            saved_average=saved_average)
        return run_continuous_ce_trial(root, work, state, settings, compute, cycle_clock, request, variant=variant)
    except QualityStop:
        if not (work / result).is_file():
            raise
        return None


def row_live_activation_plan(root, work, state, deadline, reason, *, now=None, allow_completed=False):
    now = time.time() if now is None else now
    result = work / ROW_ACTIVATION_SPLIT_RESULT
    if (reason not in {"Activation residual ranking failed: absolute holdout",
                       "Activation residual ranking failed: matched holdout"}
            or deadline is None or deadline - now < ROW_CAPPED_SPLIT_SECONDS + CHECKPOINT_GRACE_SECONDS
            or not result.is_file() or ((work / ROW_LIVE_ACTIVATION_RESULT).is_file() and not allow_completed)
            or (work / "accepted.json").is_file()):
        return None
    failure, base = read(result), read(work / ROW_ACTIVATION_SPLIT_PLAN)
    if ((failure["source"], failure["reason"]) != (state["checkpoint"], reason)
            or row_activation_split_plan(root, work, state, deadline, base["failed_panel_baseline"], now=now,
                                         allow_completed=True) != base):
        return None
    phase = work / "bounded_row_activation_split_curvature"
    if not verified_row_split_net(root, work, state, base, phase, phase):
        return None
    calibration = read(phase / "calibration.json")
    energy = read(phase / "activation_energy.json")
    if (energy["target"] != base["dose"]["target"] or not 0 <= energy["candidate"] <= .85 * energy["baseline"]
            or energy["candidate"] != calibration["initial_cut"]["activation_energy"]):
        return None
    arm = read(phase / "arm.json")
    spend = live_activation_spend_replay(arm["cuts"], base["dose"]["budget"], base.get("carry_multiplier", 1.5))
    seconds = measured_pack_setup_seconds(phase, base["anchor_checkpoint"], calibration["sha256"])
    if spend is None or seconds <= 0:
        return None
    return {**base, "failed_activation": reason, "live_activation_residual": True, "replayed_activation_spend": spend,
            "frozen_activation_pack": str(phase / "calibration.pt"), "frozen_activation_sha256": calibration["sha256"],
            "activation_calibration_seconds": seconds}


def run_post_stop_split(root, work, state, settings, compute, cycle_clock, request):
    blocker = work / "bounded_blocker.json"
    if request.get("before_reduction"):
        block = completed_block_comparison(root, work, state)
        original_stop = block[0] if block is not None else None
    else:
        stopped = read(blocker)
        if stopped.get("source") != state["checkpoint"]:
            raise ValueError("Terminal split blocker belongs to a different source")
        original_stop = f"Bounded pruning has no qualified branch: {stopped['reason']}. See {blocker}"
    if (request["source"], request["cycle"], request["deadline"], request["original_stop"]) != (
            state["checkpoint"], state["cycle"] + 1, compute.deadline, original_stop):
        raise ValueError("Terminal split request differs from the accepted cursor or stopped comparison")
    row_split = work / ROW_CAPPED_SPLIT_PLAN
    row_affine = work / ROW_AFFINE_RECOVERY_PLAN
    row_strength = work / ROW_STRENGTH_SPLIT_PLAN
    row_refresh = work / ROW_REFRESH_SPLIT_PLAN
    row_compensation = work / ROW_COMPENSATION_SPLIT_PLAN
    row_projected = work / ROW_PROJECTED_SPLIT_PLAN
    row_recent_defrost = work / ROW_RECENT_DEFROST_PLAN
    row_local_compensation = work / ROW_LOCAL_COMPENSATION_PLAN
    row_minimum_spend = work / ROW_MINIMUM_SPEND_PLAN
    row_spend_margin = work / ROW_SPEND_MARGIN_PLAN
    row_training_panel = work / ROW_TRAINING_PANEL_PLAN
    row_maximum_panel = work / ROW_MAXIMUM_PANEL_PLAN
    row_live_activation = work / ROW_LIVE_ACTIVATION_PLAN
    if row_live_activation.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_live_activation), adaptive=True)
    row_activation = work / ROW_ACTIVATION_SPLIT_PLAN
    if row_activation.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_activation), adaptive=True)
    row_panel_baseline = work / ROW_PANEL_BASELINE_PLAN
    if row_panel_baseline.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_panel_baseline), adaptive=True)
    row_low_recovery = work / ROW_LOW_RECOVERY_PLAN
    if row_low_recovery.is_file():
        return run_trimmed_recovery_pair(root, work, state, settings, compute, cycle_clock, read(row_low_recovery),
                                         variant="row_low")
    row_full_recovery = work / ROW_FULL_RECOVERY_PLAN
    if row_full_recovery.is_file():
        return run_trimmed_recovery_pair(root, work, state, settings, compute, cycle_clock, read(row_full_recovery),
                                         variant="row_full")
    if row_maximum_panel.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_maximum_panel), adaptive=True)
    if row_training_panel.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_training_panel), adaptive=True)
    if row_spend_margin.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_spend_margin), adaptive=True)
    if row_minimum_spend.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_minimum_spend), adaptive=True)
    if row_local_compensation.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_local_compensation), adaptive=True)
    if row_recent_defrost.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_recent_defrost), adaptive=True)
    if row_projected.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_projected), adaptive=True)
    if row_compensation.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_compensation), adaptive=True)
    if row_refresh.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_refresh), adaptive=True)
    if row_strength.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_strength), adaptive=True)
    if row_affine.is_file():
        return run_trimmed_recovery_pair(root, work, state, settings, compute, cycle_clock, read(row_affine), variant="row_affine")
    carry_row = work / ROW_CARRY_SPLIT_PLAN
    if carry_row.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(carry_row), adaptive=True)
    adaptive_row = work / ROW_ADAPTIVE_SPLIT_PLAN
    if adaptive_row.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(adaptive_row), adaptive=True)
    if row_split.is_file():
        return run_row_capped_split(root, work, state, settings, compute, cycle_clock, read(row_split))
    early_head = work / TRIMMED_EARLY_HEAD_PLAN
    if early_head.is_file():
        return run_trimmed_recovery_pair(root, work, state, settings, compute, cycle_clock, read(early_head), variant="early_head")
    head = work / TRIMMED_HEAD_PLAN
    if head.is_file():
        return run_trimmed_recovery_pair(root, work, state, settings, compute, cycle_clock, read(head), variant="head")
    refresh = work / TRIMMED_REFRESH_PLAN
    if refresh.is_file():
        return run_trimmed_recovery_pair(root, work, state, settings, compute, cycle_clock, read(refresh))
    stabilization = work / TRIMMED_STABILIZATION_PLAN
    if stabilization.is_file():
        return run_trimmed_stabilization(root, work, state, settings, compute, cycle_clock, read(stabilization))
    trimmed = work / TRIMMED_CE_SPLIT_PLAN
    if trimmed.is_file():
        return run_trimmed_ce_split(root, work, state, settings, compute, cycle_clock, read(trimmed))
    ce_tail = work / CE_SPLIT_TAIL_PLAN
    if ce_tail.is_file() and not (work / CE_SPLIT_TAIL_RESULT).is_file():
        return run_paired_tail_trial(root, work, state, settings, compute, cycle_clock, read(ce_tail))
    intermediate = work / INTERMEDIATE_CE_SPLIT_PLAN
    if intermediate.is_file():
        return run_early_ce_split(root, work, state, settings, compute, cycle_clock, read(intermediate), intermediate=True)
    early_ce = work / EARLY_CE_SPLIT_PLAN
    if early_ce.is_file():
        return run_early_ce_split(root, work, state, settings, compute, cycle_clock, read(early_ce))
    switched_tail = work / SWITCHED_CE_TAIL
    if switched_tail.is_file() and not (work / SWITCHED_CE_TAIL_RESULT).is_file():
        return run_paired_tail_trial(root, work, state, settings, compute, cycle_clock, read(switched_tail))
    plain_tail, plain_tail_result = paired_tail_paths(work, True)
    if plain_tail.is_file() and not plain_tail_result.is_file():
        return run_paired_tail_trial(root, work, state, settings, compute, cycle_clock, read(plain_tail))
    if (work / PLAIN_CE_TRIAL_PLAN).is_file():
        return run_plain_ce_trial(root, work, state, settings, compute, cycle_clock, read(work / PLAIN_CE_TRIAL_PLAN))
    recovered_tail, recovered_tail_result = paired_tail_paths(work, False)
    if recovered_tail.is_file() and not recovered_tail_result.is_file():
        return run_paired_tail_trial(root, work, state, settings, compute, cycle_clock, read(recovered_tail))
    if (work / RECOVERED_ANCHOR_PLAN).is_file():
        return run_recovered_anchor_split(root, work, state, settings, compute, cycle_clock, read(work / RECOVERED_ANCHOR_PLAN))
    if (work / DROPOUT_TRIAL_PLAN).is_file():
        return run_split_dropout(root, work, state, settings, compute, cycle_clock, read(work / DROPOUT_TRIAL_PLAN))
    result_path = work / POST_STOP_SPLIT_RESULT
    if result_path.exists():
        reason = read(result_path)["reason"]
        saved = saved_split_count_miss(root, work, state, compute.deadline, reason)
        if saved is None:
            extension = split_extension_plan(root, work, state, compute.deadline, reason)
            if extension is None:
                raise QualityStop(reason)
            return extend_post_stop_split(root, work, state, settings, compute, cycle_clock, request, extension)
        arm, rate, _ = saved
        recipe = {**settings, "recovery_profile": "early"}
        if not qualify(root, work, state, recipe, compute, arm, None, existing_only=True):
            raise QualityStop(reason)
        return publish_post_stop_split(root, work, state, settings, compute, cycle_clock, request, arm, rate,
                                       accepted_after_count_miss=True)
    directory = work / "bounded_post_stop_split_curvature"
    directory.mkdir(exist_ok=True)
    phase_clock = directory / "phase_clock.json"
    if not phase_clock.exists():
        record(phase_clock, {**meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    start = read(phase_clock)
    dose, cadence = request["dose"], request["cut_cadence"]
    ratio = state["deadline_policy"].get("defrost_ratio", DEFROST)
    recipe = {**settings, "cut_cadence": cadence, "defrost_ratio": ratio, "recovery_profile": "early",
              "recovery_ceiling_updates": request["control_end"] - state["step"]}
    if control_schedule(recipe, state["step"])[0].get("control_schedule") != request["control_schedule"]:
        raise ValueError("Terminal split recovery schedule differs from the verified fixed-mask control")

    def time_left():
        remaining = compute.checkpoint()
        available = min(POST_STOP_SPLIT_SECONDS - charged_since(compute, start, remaining),
                        remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Terminal split reached its trial allowance")
        return available

    reason = "quality"
    arm, rate = None, 0.
    try:
        pack = prepare_pack(root, directory, state["checkpoint"], dose, compute, time_left, block=True, curvature=True)
        initial = read(Path(pack["pack"]).with_suffix(".json"))["initial_cut"]
        if initial["pos_n"] != dose["target"]:
            raise QualityStop("Terminal split could not fill its first signed-budget cut")
        arm = cut_arm(root, work, state, recipe, compute, directory.name, "curvature",
                      dose["budget"], dose["target"], bounded_cut={**pack, "method": "curvature"}, timeout=time_left)
        elapsed = arm["finished_at"] - start["wall_start"]
        rate = arm["net"] * 3600 / elapsed if elapsed > 0 else 0.
        if arm["checkpoint"]:
            reason = "throughput"
            if (arm["step"] <= request["control_end"] and len(arm["cuts"]) == cadence
                    and all(cut["pos_n"] > 0 for cut in arm["cuts"])
                    and arm["net"] >= request["minimum_net"] and rate >= request["minimum_arm_rate"]):
                reason = "matched holdout"
                if qualify(root, work, state, recipe, compute, arm, time_left, existing_only=True):
                    reason = None
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        reason = str(exc)
    if reason is not None:
        message = f"Bounded terminal split failed: {reason}"
        record(result_path, {"source": state["checkpoint"], "passed": False, "reason": message,
                             "run": directory.name if arm is None else arm["run"], "candidate_rate": rate})
        raise QualityStop(message)

    return publish_post_stop_split(root, work, state, settings, compute, cycle_clock, request, arm, rate)


def publish_post_stop_split(root, work, state, settings, compute, cycle_clock, request, arm, rate, *,
                            accepted_after_count_miss=False, extension_from=None, saved_reference=False,
                            calibration_source=None):
    cycle = state["cycle"] + 1
    dose, cadence = request["dose"], request["cut_cadence"]
    ratio = arm.get("defrost_ratio", state["deadline_policy"].get("defrost_ratio", DEFROST))
    policy = {"bounded": True, "active": "curvature", "dose": dose, "failures": [], "wins": 1,
              "measured": cut_measurements(arm["cuts"], dose, cadence=cadence), "comparison_complete": True,
              "last_comparison": time.time(), "needs_comparison": False, "risk_limited": False,
              "recovery_profile": "early", "defrost_ratio": ratio, "cut_cadence": cadence,
              "cut_cadence_changed_cycle": cycle, "recovery_profile_changed_cycle": cycle,
              "post_stop_split": {"run": arm["run"], "candidate_rate": rate, "control_end": request["control_end"]}}
    if accepted_after_count_miss:
        policy["post_stop_split"]["accepted_after_count_miss"] = True
    if extension_from is not None:
        policy["post_stop_split"].update(extension_from=extension_from, control_end=arm["step"])
    if request.get("staged_crop"):
        policy["post_stop_split"]["cut_run"] = request["source_run"]
    elif request.get("cut_run"):
        policy["post_stop_split"]["cut_run"] = request["cut_run"]
    if request.get("qualified_pair"):
        policy["post_stop_split"]["qualified_pair"] = request["qualified_pair"]
    if saved_reference:
        policy["post_stop_split"]["saved_reference"] = True
    if request.get("saved_average"):
        policy["post_stop_split"]["qualified_saved_average_below_trial_rate"] = True
    if request.get("in_process_averaging"):
        policy["recovery_weight_average_every"] = settings["recovery_weight_average_every"]
        for key in ("averaged_recovery_lr", "averaged_recovery_margin_weight", "averaged_recovery_rank_temperature",
                    "averaged_recovery_rank_from_start", "averaged_fixed_tail_blocks"):
            if key in settings:
                policy[key] = settings[key]
    if request.get("averaged_window_tail"):
        policy["post_stop_split"]["fixed_tail_lr"] = request["fixed_tail_lr"]
    if "post_stop_recovery_smoothing" in settings:
        policy["post_stop_split"]["recovery_label_smoothing"] = settings["post_stop_recovery_smoothing"]
    if settings.get("post_stop_recovery_affine"):
        policy["post_stop_split"]["recovery_affine"] = True
    if "post_stop_routine_candidate_seconds" in settings:
        policy["post_stop_split"]["routine_candidate_seconds"] = settings["post_stop_routine_candidate_seconds"]
    if calibration_source is not None:
        policy["post_stop_split"].update(calibration_source=calibration_source, control_end=arm["step"])
    if "bounded_drop_rate" in settings:
        policy["bounded_drop_rate"] = settings["bounded_drop_rate"]
        policy["post_stop_split"].update(control_end=arm["step"], model_drop_rate=settings["bounded_drop_rate"])
    if "bounded_label_smoothing" in settings:
        policy["bounded_label_smoothing"] = settings["bounded_label_smoothing"]
        policy["post_stop_split"].update(control_end=arm["step"], label_smoothing=settings["bounded_label_smoothing"])
    if "bounded_train_img_size" in settings:
        policy["bounded_train_img_size"] = settings["bounded_train_img_size"]
    if "recovery_full_resolution_offset" in settings:
        policy["recovery_full_resolution_offset"] = settings["recovery_full_resolution_offset"]
    if "recovery_smoothing_switch" in settings:
        policy["recovery_smoothing_switch"] = settings["recovery_smoothing_switch"]
    if arm.get("bounded_cut", {}).get("budget_carry"):
        policy.update(budget_carry=True, budget_carry_changed_cycle=cycle)
    if row_cap := arm.get("bounded_cut", {}).get("row_cut_fraction"):
        policy["row_cut_fraction"] = row_cap
        if row_max := arm["bounded_cut"].get("row_cut_fraction_max"):
            policy["row_cut_fraction_max"] = row_max
        if multiplier := arm["bounded_cut"].get("carry_multiplier"):
            policy["carry_multiplier"] = multiplier
    if arm.get("bounded_cut", {}).get("emphasize_signed_strength"):
        policy["emphasize_signed_strength"] = True
    if arm.get("bounded_cut", {}).get("refresh_reconstruction"):
        policy["refresh_reconstruction"] = True
    if arm.get("bounded_cut", {}).get("limit_compensation"):
        policy["limit_compensation"] = True
    if arm.get("bounded_cut", {}).get("project_compensation"):
        policy["project_compensation"] = True
    if arm.get("bounded_cut", {}).get("repair_recent_defrost"):
        policy["repair_recent_defrost"] = True
    if arm.get("bounded_cut", {}).get("localize_compensation"):
        policy["localize_compensation"] = True
    if arm.get("bounded_cut", {}).get("minimize_signed_spend"):
        policy["minimize_signed_spend"] = True
    if margin := arm.get("bounded_cut", {}).get("signed_spend_margin"):
        policy["signed_spend_margin"] = margin
    if arm.get("bounded_cut", {}).get("prefer_agreeing_panels"):
        policy["prefer_agreeing_panels"] = True
    if arm.get("bounded_cut", {}).get("maximize_agreeing_panels"):
        policy["maximize_agreeing_panels"] = True
    if arm.get("bounded_cut", {}).get("activation_residual"):
        policy["activation_residual"] = True
    if arm.get("bounded_cut", {}).get("live_activation_residual"):
        policy["live_activation_residual"] = True
    if panel_floor := arm.get("bounded_cut", {}).get("live_panel_floor"):
        policy["live_panel_floor"] = panel_floor
    if risk_caps := arm.get("bounded_cut", {}).get("risk_backfill_caps"):
        policy["risk_backfill_caps"] = risk_caps
    if arm.get("bounded_cut", {}).get("first_cut_only_spend_margin"):
        policy["first_cut_only_spend_margin"] = True
    cuts, cut = arm.get("cuts", []), arm.get("bounded_cut", {})
    tier = request.get("pool_tier", {})
    if tier.get("sha256") and (tier["sha256"], tier.get("risk_cap")) == (cut.get("sha256"), dose["risk_cap"]):
        policy["post_stop_split"]["calibrated_risk_cap"] = dose["risk_cap"]
    pair_path = work / f"{arm['run']}_pair.json"
    if cuts and cut.get("first_row_cut_fraction_max") and cuts[0].get("row_cut_base_shortfall") and pair_path.is_file():
        pair = read(pair_path)
        window = pair.get("window", [])
        steps = list(range(arm["step"] - 2 * RECOVERY_INTERVAL, arm["step"] + 1, RECOVERY_INTERVAL))
        if ((pair.get("source"), pair.get("checkpoint"), pair.get("passed")) == (state["checkpoint"], arm["checkpoint"], True)
                and [row["step"] for row in window] == steps and all(row.get("passed") is True for row in window)
                and row_cut_limits_match(cuts, cut)):
            policy.update(first_row_limit_qualified=True, first_row_limit_qualified_to=cuts[0]["row_cut_fraction"])
    if "bounded_grad_clip" in settings:
        policy["gradient_cap"] = settings["bounded_grad_clip"]
    entire_cycle = work / "compute_start.json"
    return publish(root, work, state, settings, compute, entire_cycle if entire_cycle.exists() else cycle_clock,
                   recent(root, state["cycle"]), {"cycle": cycle, "wall_start": state["accepted_at"]}, arm, policy)


def continuous_pack_options(source, settings, recipe, *, rank_replay=False):
    config = settings.get("pruning_calibration_config")
    if config is None and not rank_replay:
        config = Path(source).parents[1] / "config.json"
    options = {"block": True, "curvature": True, "label_smoothing": recipe["bounded_label_smoothing"],
               "pruning_config": Path(config) if config is not None else None,
               "row_cut_fraction": settings["row_cut_fraction"], "first_row_cut_fraction_max": settings["row_cut_fraction_max"],
               "activation_residual": True, "emphasize_signed_strength": settings.get("emphasize_signed_strength", False),
               "minimize_signed_spend": True, "signed_spend_margin": settings["signed_spend_margin"]}
    if "bounded_train_img_size" in recipe:
        options["train_img_size"] = recipe["bounded_train_img_size"]
    return options


def run_continuous_ce_trial(root, work, state, settings, compute, cycle_clock, request, *, variant="continuous"):
    result_name, branch, verify, observed = {
        "continuous": (CONTINUOUS_CE_RESULT, "bounded_continuous_ce", continuous_ce_plan, "observed_cuts"),
        "pool": (SCORE_POOL_RESULT, "bounded_continuous_ce_score_pool", score_pool_plan, None),
        "panels": (SCORE_PANEL_RESULT, "bounded_continuous_ce_score_panels", score_panel_plan, "score_pool_cuts"),
        "allocation": (SIGNED_ALLOCATION_RESULT, "bounded_continuous_ce_signed_allocation_exact", signed_allocation_plan, None),
        "risk": (ALLOCATION_RISK_RESULT, "bounded_continuous_ce_allocation_risk", allocation_risk_plan, "allocation_cuts"),
        "saved": (ALLOCATION_ENDPOINT_RESULT, "bounded_continuous_ce_allocation_risk", allocation_endpoint_plan, None),
        "smoothed": (SMOOTHED_ALLOCATION_RESULT, "bounded_smoothed_allocation", smoothed_allocation_plan, None),
        "energy": (SMOOTHED_ENERGY_RESULT, "bounded_smoothed_energy", smoothed_energy_plan, None),
        "crop": (TRAINING_CROP_RESULT, "bounded_training_crop", training_crop_plan, None),
        "crop_static": (TRAINING_CROP_RETRY_RESULT, "bounded_training_crop_static", training_crop_retry_plan, None),
        "crop_carry": (TRAINING_CROP_CARRY_RESULT, "bounded_training_crop_carry", training_crop_carry_plan, None),
        "crop_ceiling": (TRAINING_CROP_CEILING_RESULT, "bounded_training_crop_ceiling", training_crop_ceiling_plan, None),
        "crop_staged": (TRAINING_CROP_STAGED_RESULT, "bounded_training_crop_staged", training_crop_staged_plan, None),
        "crop_staged_saved": (TRAINING_CROP_STAGED_ENDPOINT_RESULT, "bounded_training_crop_staged", training_crop_staged_endpoint_plan, None),
        "long_window": (LONG_WINDOW_RESULT, "bounded_long_window", long_window_plan, None),
        "long_window_saved": (LONG_WINDOW_ENDPOINT_RESULT, "bounded_long_window", long_window_endpoint_plan, None),
        "averaged_window": (AVERAGED_WINDOW_RESULT, "bounded_averaged_window", averaged_window_plan, None),
        "margin_window": (MARGIN_WINDOW_RESULT, "bounded_margin_window", margin_window_plan, None),
        "moving_rank_window": (MOVING_RANK_WINDOW_RESULT, "bounded_moving_rank_window", moving_rank_window_plan, None),
    }[variant]
    smoothed = variant in {"smoothed", "energy"}
    staged = variant in {"crop_staged", "crop_staged_saved"}
    long_window = variant in {"long_window", "long_window_saved", "averaged_window", "margin_window", "moving_rank_window"}
    crop = staged or long_window or variant in {"crop", "crop_static", "crop_carry", "crop_ceiling"}
    fresh_crop = variant in {"long_window", "long_window_saved", "crop_carry", "crop_ceiling"}
    allocation_risk = smoothed or crop or variant in {"risk", "saved"}
    result = work / result_name
    if result.is_file():
        raise QualityStop(read(result)["reason"])
    evidence = {"observed_cuts": request[observed]} if observed else {}
    expected = verify(root, work, state, settings, compute.deadline, **evidence)
    if expected != request:
        raise QualityStop("Continuous CE trial no longer matches the original signed shortfall")
    directory = work / branch
    directory.mkdir(exist_ok=True)
    rank_window = variant in {"margin_window", "moving_rank_window"}
    rank_replay = rank_window and "averaged_recovery_rank_temperature" in request
    clock = directory / ("rank_clock.json" if rank_replay else "phase_clock.json")
    if not clock.is_file():
        record(clock, {**meter_stamp(compute, compute.checkpoint()), "wall_start": time.time()})
    start = read(clock)
    allowance = request.get("comparison_seconds")
    if allowance is None:
        allowance = read(work / "bounded_plan.json")["pace_trial"]["comparison_seconds"] if long_window else CONTINUOUS_CE_SECONDS

    def time_left():
        remaining = compute.checkpoint()
        available = min(allowance - charged_since(compute, start, remaining), remaining - CHECKPOINT_GRACE_SECONDS)
        if available <= 20:
            raise TrialTimeLimit("Continuous CE comparison reached its time allowance")
        return available

    recipe = {**settings, "cut_cadence": request["cut_cadence"], "defrost_ratio": request["defrost_ratio"],
              "bounded_label_smoothing": 0., "bounded_minimum_net": request["minimum_net"]}
    recipe.pop("recovery_smoothing_switch", None)
    if variant == "allocation" or allocation_risk:
        recipe.update(first_cut_only_spend_margin=False, live_activation_residual=True)
    if smoothed:
        recipe.update(bounded_label_smoothing=request["smoothing"], recovery_smoothing_switch=request["smoothing_switch"])
    if crop:
        recipe["bounded_train_img_size"] = request["train_img_size"]
    if staged:
        recipe["recovery_full_resolution_offset"] = request["recovery_full_resolution_offset"]
    if long_window:
        recipe.pop("recovery_full_resolution_offset", None)
    if request.get("in_process_averaging"):
        recipe["recovery_weight_average_every"] = RECOVERY_INTERVAL
    if rank_window:
        recipe.update(averaged_recovery_lr=request["averaged_recovery_lr"],
                      averaged_recovery_margin_weight=request["averaged_recovery_margin_weight"])
        if rank_replay:
            recipe["averaged_recovery_rank_temperature"] = request["averaged_recovery_rank_temperature"]
            if request.get("averaged_recovery_rank_from_start"):
                recipe["averaged_recovery_rank_from_start"] = True
    dose = request["dose"]
    pack_options = continuous_pack_options(state["checkpoint"], settings, recipe, rank_replay=rank_replay)
    try:
        if fresh_crop:
            pack = prepare_pack(root, directory, state["checkpoint"], dose, compute, time_left, **pack_options)
            first = read(Path(pack["pack"]).with_suffix(".json"))["initial_cut"]
        elif variant not in {"continuous", "crop"}:
            frozen = Path(request["pool_tier"]["pack"])
            pack = prepare_pack(root, frozen.parent, state["checkpoint"], dose, compute, time_left,
                                filename=frozen.name, **pack_options)
            if request.get("in_process_averaging") and pack["sha256"] != request["pool_tier"]["sha256"]:
                raise QualityStop("Averaged recovery requires the verified longer-window opening")
            first = read(Path(pack["pack"]).with_suffix(".json"))["initial_cut"]
        else:
            if crop:
                expanded = {**dose, "risk_cap": max(request["risk_backfill_caps"])}
                primary, alternative = directory / "original_risk", directory / "expanded_risk"
            else:
                expanded = {**dose, "budget": request["expanded_budget"]}
                primary, alternative = directory / "original_budget", directory / "expanded_budget"
            primary.mkdir(exist_ok=True)
            try:
                pack = prepare_pack(root, primary, state["checkpoint"], dose, compute, time_left,
                                    also=(alternative, expanded), **pack_options)
            except QualityStop:
                if not (alternative / "calibration.json").is_file():
                    raise
                pack = None
            first = read(Path(pack["pack"]).with_suffix(".json"))["initial_cut"] if pack is not None else {"pos_n": 0}
            if first["pos_n"] != dose["target"]:
                dose = expanded
                pack = prepare_pack(root, alternative, state["checkpoint"], dose, compute, time_left, **pack_options)
                first = read(Path(pack["pack"]).with_suffix(".json"))["initial_cut"]
        if first["pos_n"] != dose["target"]:
            if fresh_crop:
                raise QualityStop("the measured carried budget cannot fill the smaller-crop opening")
            if variant == "crop":
                raise QualityStop("neither verified Adam cap can fill the first cut at the smaller crop")
            raise QualityStop("neither verified signed budget can fill the first cut at the existing Adam cap")
        record(directory / "selected_budget.json", {"source": state["checkpoint"], "dose": dose,
                                                     "first_cut": first, "pack_sha256": pack["sha256"]})
        cut = {**pack, "method": "curvature", "budget_carry": True,
               "row_cut_fraction_max": settings["row_cut_fraction_max"]}
        if variant == "panels":
            cut["live_panel_floor"] = request["live_panel_floor"]
        if allocation_risk and request["risk_backfill_caps"]:
            caps = [cap for cap in request["risk_backfill_caps"] if cap > dose["risk_cap"]]
            if caps:
                cut["risk_backfill_caps"] = caps
        for key in ("carry_multiplier", "first_cut_only_spend_margin", "refresh_reconstruction",
                    "limit_compensation", "project_compensation",
                    "repair_recent_defrost", "localize_compensation", "live_activation_residual"):
            if recipe.get(key):
                cut[key] = recipe[key]
        arm = cut_arm(root, work, state, recipe, compute, directory.name, "curvature", dose["budget"], dose["target"],
                      bounded_cut=cut, timeout=time_left)
        elapsed = arm["finished_at"] - start["wall_start"] + request.get("calibration_seconds", 0.)
        rate = arm["net"] * 3600 / elapsed if elapsed > 0 else 0.
        prior_rate = state["deadline_policy"].get("post_stop_split", {}).get("candidate_rate", 0.)
        prior_rate = max(prior_rate, request.get("minimum_arm_rate", 0.))
        if variant in {"saved", "crop_staged_saved", "long_window_saved"}:
            prior_rate = 0.
            if (arm["checkpoint"], rate) != (request["saved_endpoint"], request["saved_candidate_rate"]):
                raise QualityStop("saved endpoint differs from the verified full-dose branch")
        if smoothed and request["plain_ce_candidate_rate"]:
            prior_rate = min(prior_rate, request["plain_ce_candidate_rate"])
        if (not arm["checkpoint"] or arm["net"] < request["minimum_net"]
                or not retains_cut_dose(arm["cuts"], dose["target"], request["cut_cadence"], .98 if allocation_risk else 1.)
                or not 0 < rate < math.inf or rate < prior_rate):
            raise QualityStop("full-count recovery or throughput")
        if request.get("in_process_averaging"):
            metrics = root / arm["run"] / "metrics.jsonl"
            averaged_steps = {row["step"] for _, row in complete_metric_lines(metrics.read_bytes())
                              if row["kind"] == "recovery_weight_average"}
            if not set(range(arm["step"] - 2 * RECOVERY_INTERVAL, arm["step"] + 1, RECOVERY_INTERVAL)) <= averaged_steps:
                raise QualityStop("The three recovery checks must use the averaged weights")
        if not qualify(root, work, state, recipe, compute, arm, time_left):
            raise QualityStop("matched holdout")
    except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
            raise
        descriptions = {"smoothed": "Smoothed allocation trial", "energy": "Smoothed energy trial",
                        "crop": "Training crop trial", "crop_static": "Static training crop trial",
                        "crop_carry": "Training crop carry trial", "crop_ceiling": "Training crop ceiling trial",
                        "crop_staged": "Staged training crop trial", "crop_staged_saved": "Staged training crop endpoint",
                        "long_window": "Longer gradient-window trial", "long_window_saved": "Longer gradient-window endpoint",
                        "averaged_window": "Averaged 64-update-window trial", "margin_window": "Margin recovery at wider count",
                        "moving_rank_window": "Rank training during wide cuts"}
        description = descriptions.get(variant, "Continuous CE trial")
        message = f"{description} failed: {exc}"
        record(result, {"source": state["checkpoint"], "reason": message, "dose": dose})
        raise QualityStop(message) from exc
    if crop:
        request = {**request, "pool_tier": {"sha256": pack["sha256"], "risk_cap": dose["risk_cap"]}}
    if request.get("in_process_averaging"):
        paid_calibration = request.get("calibration_seconds", 0.)
        calibration = 0. if paid_calibration else measured_pack_setup_seconds(Path(pack["pack"]).parent, state["checkpoint"], pack["sha256"])
        if calibration:
            recipe["post_stop_routine_candidate_seconds"] = elapsed + calibration
        elif paid_calibration:
            recipe["post_stop_routine_candidate_seconds"] = elapsed
    return publish_post_stop_split(root, work, state, recipe, compute, cycle_clock,
                                   {**request, "dose": dose, "control_end": arm["step"]}, arm, rate, saved_reference=True)


def legacy_regular_calendar_pause(root, work, state, plan, cycle_stamp, transition, deadline):
    original_deadline = plan.get("deadline")
    if (original_deadline is None or original_deadline > time.time() or deadline <= original_deadline
            or plan["compare"] or plan.get("pace_trial") or len(plan["methods"]) != 1):
        return False
    dose, method = plan["dose"], plan["methods"][0]
    saved = read(transition)
    if (saved.get("cause") not in {"Comparison time allowance exhausted", BOUNDED_COMPARISON_TIMEOUT}
            or saved.get("source") != state["checkpoint"] or saved.get("dose") != dose
            or saved.get("failed_cuts") or saved.get("arm_seconds") or saved.get("failures") != plan["failures"]):
        return False
    stopped = saved["stamp"]
    remaining = stopped.get("remaining_seconds")
    start, end = cycle_stamp.get("occupied_seconds"), stopped.get("occupied_seconds")
    # Older callers reserved checkpoint time twice. Allow for both reserves, and
    # require the occupied-time comparison to still have more than that left.
    if (remaining is None or not 0 <= remaining <= 2 * CHECKPOINT_GRACE_SECONDS + 20
            or start is None or end is None or not 0 <= end - start < COMPARE_SECONDS - 2 * CHECKPOINT_GRACE_SECONDS):
        return False
    label = f"bounded_regular_{method}"
    if (work / label / "arm.json").is_file():
        return False
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_{label}"
    try:
        config = read(run / "config.json")
        pruning = config["prune"]
        if (config["init"]["ckpt"], pruning["bounded_method"], pruning["adaptive_cut_target"],
                pruning["budget_pos"], pruning["bounded_risk_cap"]) != (
                state["checkpoint"], method, dose["target"], dose["budget"], dose["risk_cap"]):
            return False
        latest = (run / "ckpt" / "latest").read_text().strip().removeprefix("step_")
        if not latest.isdecimal() or int(latest) <= state["step"]:
            return False
        checkpoint = complete_checkpoint(run, int(latest))
        return all((checkpoint / f"{name}.pt").stat().st_size > 0
                   for name in ("model", "optimizer", "scheduler", "collector", "halt", "pruner", "defroster"))
    except (OSError, KeyError, RuntimeError, ValueError):
        return False


def resume_specialized_cycle(root, work, state, settings, compute, clock):
    live_consensus = live_consensus_feature_plan(root, work, state, settings, compute.deadline)
    if live_consensus is not None:
        recovered_consensus = run_integrated_feature_comparison(root, work, state, settings, compute, clock, live_consensus)
        if recovered_consensus is not None:
            return recovered_consensus
    attenuated = attenuated_feature_plan(root, work, state, settings, compute.deadline)
    if attenuated is not None:
        recovered_attenuation = run_integrated_feature_comparison(root, work, state, settings, compute, clock, attenuated)
        if recovered_attenuation is not None:
            return recovered_attenuation
    reanchored = reanchored_feature_plan(root, work, state, settings, compute.deadline)
    if reanchored is not None:
        recovered_anchor = run_integrated_feature_comparison(root, work, state, settings, compute, clock, reanchored)
        if recovered_anchor is not None:
            return recovered_anchor
    repair = signed_mask_repair_plan(root, work, state, settings, compute.deadline)
    if repair is not None:
        recovered_repair = run_signed_mask_repair(root, work, state, settings, compute, clock, repair)
        if recovered_repair is not None:
            return recovered_repair
    wider_tail = wider_feature_tail_plan(root, work, state, settings, compute.deadline)
    if wider_tail is not None:
        recovered_tail = run_wider_feature_tail(root, work, state, settings, compute, clock, wider_tail)
        if recovered_tail is not None:
            return recovered_tail
    targeted_tail = targeted_feature_tail_plan(root, work, state, settings, compute.deadline)
    if targeted_tail is not None:
        recovered_tail = run_wider_feature_tail(root, work, state, settings, compute, clock, targeted_tail)
        if recovered_tail is not None:
            return recovered_tail
    bounded_consensus = energy_bounded_consensus_feature_plan(root, work, state, settings, compute.deadline)
    if bounded_consensus is not None:
        recovered_consensus = run_integrated_feature_comparison(root, work, state, settings, compute, clock, bounded_consensus)
        if recovered_consensus is not None:
            return recovered_consensus
    stage_balanced = stage_balanced_feature_plan(root, work, state, settings, compute.deadline)
    if stage_balanced is not None:
        recovered_stage = run_integrated_feature_comparison(root, work, state, settings, compute, clock, stage_balanced)
        if recovered_stage is not None:
            return recovered_stage
    stage_saved_tail = stage_balanced_saved_tail_plan(root, work, state, settings, compute.deadline)
    if stage_saved_tail is not None:
        recovered_stage = run_wider_feature_tail(root, work, state, settings, compute, clock, stage_saved_tail)
        if recovered_stage is not None:
            return recovered_stage
    stage_full_tail = stage_balanced_full_tail_plan(root, work, state, settings, compute.deadline)
    if stage_full_tail is not None:
        recovered_stage = run_wider_feature_tail(root, work, state, settings, compute, clock, stage_full_tail)
        if recovered_stage is not None:
            return recovered_stage
    regression = continuous_stage_balanced_regression(root, work, state)
    if regression is not None:
        record(work / CONTINUOUS_STAGE_BALANCED_RESULT, regression)
    continuous = continuous_stage_balanced_recovery_plan(root, work, state, settings, compute.deadline)
    if continuous is not None:
        recovered_stage = run_integrated_feature_comparison(root, work, state, settings, compute, clock, continuous)
        if recovered_stage is not None:
            return recovered_stage
    long_ramp = long_ramp_stage_balanced_plan(root, work, state, settings, compute.deadline)
    if long_ramp is not None:
        recovered_stage = run_integrated_feature_comparison(root, work, state, settings, compute, clock, long_ramp)
        if recovered_stage is not None:
            return recovered_stage
    postmask = postmask_return_plan(root, work, state, compute.deadline)
    if postmask is not None:
        recovered_stage = run_integrated_feature_comparison(root, work, state, settings, compute, clock, postmask)
        if recovered_stage is not None:
            return recovered_stage
    compensated_returns = compensated_return_plan(root, work, state, settings, compute.deadline)
    if compensated_returns is not None:
        recovered_stage = run_integrated_feature_comparison(root, work, state, settings, compute, clock, compensated_returns)
        if recovered_stage is not None:
            return recovered_stage
    capacity = integrated_feature_capacity_plan(root, work, state, settings, compute.deadline)
    if capacity is not None:
        recovered_capacity = run_integrated_feature_comparison(root, work, state, settings, compute, clock, capacity)
        if recovered_capacity is not None:
            return recovered_capacity
    early_features = integrated_feature_plan(root, work, state, settings, compute.deadline, qualified_only=True)
    if early_features is not None:
        recovered_features = run_integrated_feature_comparison(root, work, state, settings, compute, clock, early_features)
        if recovered_features is not None:
            return recovered_features
    retimed = retry_long_window(root, work, state, settings, compute, clock)
    if retimed is not None:
        return retimed
    saved_margin = saved_margin_trial(root, work, state, settings, compute, clock)
    if saved_margin is not None:
        return saved_margin
    if not (work / MOVING_RANK_WINDOW_RESULT).is_file():
        moving_rank = moving_rank_window_plan(root, work, state, settings, compute.deadline)
        if moving_rank is not None:
            path = work / MOVING_RANK_WINDOW_PLAN
            if path.is_file() and read(path) != moving_rank:
                raise ValueError("The moving-rank window changed after it was frozen")
            if not path.is_file():
                record(path, moving_rank)
            try:
                return run_continuous_ce_trial(root, work, state, settings, compute, clock, moving_rank, variant="moving_rank_window")
            except QualityStop:
                if not (work / MOVING_RANK_WINDOW_RESULT).is_file():
                    raise
    saved_rank = saved_moving_rank_plan(root, work, state, settings, compute.deadline)
    if saved_rank is not None:
        matched_rank = qualify_saved_moving_rank(root, work, state, settings, compute, clock, saved_rank)
        if matched_rank is not None:
            return matched_rank
    feature_tail = fixed_feature_tail_plan(root, work, state, settings, compute.deadline)
    if feature_tail is not None:
        recovered_tail = run_fixed_feature_tail(root, work, state, settings, compute, clock, feature_tail)
        if recovered_tail is not None:
            return recovered_tail
    if not (work / MARGIN_WINDOW_RESULT).is_file():
        margin = margin_window_plan(root, work, state, settings, compute.deadline)
        if margin is not None:
            path = work / MARGIN_WINDOW_PLAN
            if path.is_file() and read(path) != margin:
                raise ValueError("The wider margin window changed after it was frozen")
            if not path.is_file():
                record(path, margin)
            try:
                return run_continuous_ce_trial(root, work, state, settings, compute, clock, margin, variant="margin_window")
            except QualityStop:
                if not (work / MARGIN_WINDOW_RESULT).is_file():
                    raise
    numeric = work / TRAINING_CROP_NUMERIC_PLAN
    if numeric.is_file():
        return publish_training_crop_numeric(root, work, state, settings, compute, clock, read(numeric))
    average = work / TRAINING_CROP_AVERAGE_PLAN
    if average.is_file():
        return run_training_crop_average(root, work, state, settings, compute, clock, read(average))
    staged_tail = work / TRAINING_CROP_STAGED_TAIL_PLAN
    if staged_tail.is_file():
        return run_allocation_tail(root, work, state, settings, compute, clock, read(staged_tail))
    for filename, variant in ((TRAINING_CROP_STAGED_ENDPOINT_PLAN, "crop_staged_saved"),
                              (TRAINING_CROP_STAGED_PLAN, "crop_staged"), (TRAINING_CROP_CEILING_PLAN, "crop_ceiling"),
                              (TRAINING_CROP_CARRY_PLAN, "crop_carry"),
                              (TRAINING_CROP_RETRY_PLAN, "crop_static"),
                              (TRAINING_CROP_PLAN, "crop")):
        crop = work / filename
        if crop.is_file():
            return run_continuous_ce_trial(root, work, state, settings, compute, clock, read(crop), variant=variant)
    for filename in (LATE_PLAIN_TAIL_PLAN, SMOOTHED_ALLOCATION_TAIL_PLAN, ALLOCATION_TAIL_PLAN):
        allocation_tail = work / filename
        if allocation_tail.is_file():
            return run_allocation_tail(root, work, state, settings, compute, clock, read(allocation_tail))
    allocation_trials = ((SMOOTHED_ENERGY_PLAN, "energy"), (SMOOTHED_ALLOCATION_PLAN, "smoothed"), (ALLOCATION_ENDPOINT_PLAN, "saved"),
                         (ALLOCATION_RISK_PLAN, "risk"), (SIGNED_ALLOCATION_PLAN, "allocation"),
                         (SCORE_PANEL_PLAN, "panels"), (SCORE_POOL_PLAN, "pool"), (CONTINUOUS_CE_PLAN, "continuous"))
    for filename, variant in allocation_trials:
        path = work / filename
        if path.is_file():
            return run_continuous_ce_trial(root, work, state, settings, compute, clock, read(path), variant=variant)
    post_stop = work / POST_STOP_SPLIT_PLAN
    if post_stop.is_file():
        return run_post_stop_split(root, work, state, settings, compute, clock, read(post_stop))
    return None


def run_cycle(root, work, state, settings, compute):
    sustained = settings.get("sustained_window")
    effective = work / "bounded_settings.json"
    if effective.exists():
        settings = read(effective)
        if sustained:
            settings = {**settings, "sustained_window": sustained}
    if "bounded_drop_rate" in state.get("deadline_policy", {}):
        settings = {**settings, "bounded_drop_rate": state["deadline_policy"]["bounded_drop_rate"]}
    if "bounded_label_smoothing" in state.get("deadline_policy", {}):
        settings = {**settings, "bounded_label_smoothing": state["deadline_policy"]["bounded_label_smoothing"]}
    if "recovery_smoothing_switch" in state.get("deadline_policy", {}):
        settings = {**settings, "recovery_smoothing_switch": state["deadline_policy"]["recovery_smoothing_switch"]}
    for key in ("bounded_train_img_size", "recovery_full_resolution_offset", "recovery_weight_average_every", "averaged_recovery_lr",
                "match_full_weight_averaging", "moving_recovery_average_offset", "deterministic_recovery_holdout",
                "averaged_recovery_margin_weight", "averaged_recovery_rank_temperature", "averaged_recovery_rank_from_start",
                "averaged_fixed_tail_blocks", "row_cut_fraction", "row_cut_fraction_max",
                "carry_multiplier", "carry_ceiling", "emphasize_signed_strength",
                "refresh_reconstruction", "limit_compensation", "project_compensation", "repair_recent_defrost",
                "localize_compensation", "minimize_signed_spend", "signed_spend_margin", "prefer_agreeing_panels",
                "first_cut_only_spend_margin", "maximize_agreeing_panels", "activation_residual", "live_activation_residual",
                "live_panel_floor", "risk_backfill_caps"):
        if key in state.get("deadline_policy", {}):
            settings = {**settings, key: state["deadline_policy"][key]}
    settings = cutting_settings_from_fixed_recovery(state, settings)
    if compute is None or compute.deadline is None or settings.get("mode") != "moving" or not settings.get("recovery_profile"):
        raise ValueError("Bounded pruning needs metered moving-mask recovery with a calendar deadline")
    pin_rollout(root, state, "bounded_pruning")
    clock = work / "bounded_clock.json"
    if not clock.exists():
        record(clock, meter_stamp(compute, compute.checkpoint()))
    if not sustained:
        intervention = resume_specialized_cycle(root, work, state, settings, compute, clock)
        if intervention is not None:
            return intervention
    stamp = read(clock)
    limit_seconds = COMPARE_SECONDS
    reserve_seconds = 0
    calendar_reserve_seconds = 0

    def time_left():
        remaining = limit_seconds - charged_since(compute, stamp, compute.checkpoint())
        remaining = min(remaining, compute.remaining_seconds - CHECKPOINT_GRACE_SECONDS - calendar_reserve_seconds)
        remaining -= reserve_seconds
        if remaining <= 20:
            raise TrialTimeLimit(BOUNDED_COMPARISON_TIMEOUT)
        return remaining

    def regular_time_left():
        remaining = compute.checkpoint()
        if remaining <= CHECKPOINT_GRACE_SECONDS + 20:
            raise DeadlineReached("Reached the final checkpoint window")
        remaining = COMPARE_SECONDS - charged_since(compute, stamp, remaining)
        if remaining <= 20:
            raise TrialTimeLimit(BOUNDED_COMPARISON_TIMEOUT)
        # The worker applies the campaign deadline and reserves its checkpoint grace.
        return remaining

    frozen_plan = cycle_plan(root, work, state, settings, compute)
    plan = frozen_plan if sustained else margin_startup_plan(root, work, state, settings, frozen_plan, compute)
    if "recovery_profile" in plan:
        settings = {**settings, "recovery_profile": plan["recovery_profile"]}
    if "gradient_cap" in plan:
        settings = {**settings, "bounded_grad_clip": plan["gradient_cap"]}
    cadence = plan.get("cut_cadence", CADENCE)
    carry_budget = plan.get("budget_carry", False)
    defrost_ratio = plan.get("defrost_ratio", DEFROST)
    if not effective.exists():
        record(effective, {**settings, "cut_cadence": cadence, "defrost_ratio": defrost_ratio, "bounded_plan": plan})
    elif settings["bounded_plan"] not in (frozen_plan, plan):
        raise ValueError("Frozen bounded settings differ from the cycle plan")
    dose, methods, compare = plan["dose"], plan["methods"], plan["compare"]
    trial = plan.get("pace_trial")
    split_trial = bool(trial and "cut_cadence" in trial)
    expanded_split_trial = bool(split_trial and trial.get("expanded_split"))
    same_dose_cadence_trial = bool(split_trial and trial.get("same_dose_cadence"))
    profile_trial = trial.get("recovery_profile") if trial else None
    carry_trial = bool(trial and trial.get("budget_carry"))
    defrost_trial = bool(trial and "defrost_ratio" in trial)
    averaged_lr_trial = trial.get("averaged_recovery_lr") if trial else None
    margin_trial = trial.get("averaged_recovery_margin_weight") if trial else None
    rank_trial = trial.get("averaged_recovery_rank_temperature") if trial else None
    rank_from_start = bool(trial and trial.get("averaged_recovery_rank_from_start"))
    aggregate_trial = trial.get("aggregate_opening_floor") if trial else None
    shared_trial_pack = margin_trial is None and (profile_trial is not None or carry_trial or defrost_trial
                                                   or same_dose_cadence_trial or averaged_lr_trial is not None)
    guarded_trial = split_trial or shared_trial_pack or aggregate_trial is not None
    previous = state.get("deadline_policy", {})
    failures, winners = list(plan["failures"]), []
    reason = "no candidate passed absolute and matched holdout quality"
    completed, costs = [], {}
    transition = work / "bounded_transition.json"
    trial_rejection = work / "bounded_pace_trial.json"
    rejected_defrost = None

    def request_comparison(cause, *, failed_cuts=None):
        if not transition.exists():
            checkpoint = meter_stamp(compute, compute.checkpoint())
            record(transition, {"source": state["checkpoint"], "cause": cause, "dose": dose,
                                "failed_cuts": failed_cuts or [], "failures": failures, "arm_seconds": costs,
                                "stamp": stamp if failed_cuts is not None else checkpoint})

    def check_alarm():
        if transition.exists():
            return True
        now = time.time()
        if now - previous["last_comparison"] < 3600:
            return False
        snapshot = hour_at(root, state, settings["prunable_weights"], compute.deadline, now)
        path = root / "bounded_pace.json"
        latched = path.is_file() and read(path)["last_alarm"] > previous["last_comparison"]
        if snapshot["stalled"] or latched:
            request_comparison("hourly_pace")
            return True
        return False

    def run_round(label, pack_label, paired, *, monitor=False, promoting=False, retaining=False, minimum_net=0,
                  minimum_rate=0., recovery_profile=None, gradient_cap=None, frozen_cut=None,
                  loaded_calibration=False, retained_fraction=1., minimum_live_spend=False, saved_aggregate_floor=0,
                  registered_recipe=None, also_calibrate=None):
        if not methods:
            return []
        phase_time_left = regular_time_left if label == "regular" else time_left
        recipe = {**settings, "cut_cadence": cadence, "defrost_ratio": defrost_ratio}
        if registered_recipe is not None:
            recipe.update(defrost_restore_fraction=registered_recipe["restore_fraction"],
                          defrost_return_step_divisor=registered_recipe["return_step_divisor"])
        if minimum_live_spend:
            recipe.update(live_activation_residual=False, first_cut_only_spend_margin=True)
        if recovery_profile is not None:
            recipe["recovery_profile"] = recovery_profile
        if promoting and averaged_lr_trial is not None:
            recipe["averaged_recovery_lr"] = averaged_lr_trial
        if promoting and margin_trial is not None:
            recipe.update(averaged_recovery_margin_weight=margin_trial, recovery_weight_average_every=RECOVERY_INTERVAL,
                          bounded_train_img_size=trial["bounded_train_img_size"], bounded_label_smoothing=0.)
            if rank_trial is not None:
                recipe["averaged_recovery_rank_temperature"] = rank_trial
            if rank_from_start:
                recipe["averaged_recovery_rank_from_start"] = True
            recipe.pop("recovery_full_resolution_offset", None)
            recipe.pop("recovery_smoothing_switch", None)
        if recipe["recovery_profile"] != "early":
            recipe.pop("averaged_recovery_lr", None)
        if promoting and "recovery_smoothing_switch" in trial:
            recipe["recovery_smoothing_switch"] = trial["recovery_smoothing_switch"]
        if promoting and trial.get("minimum_net"):
            recipe["bounded_minimum_net"] = trial["minimum_net"]
        if minimum_net and (registered_recipe is not None or label == "incumbent_after_comparison"):
            recipe["bounded_minimum_net"] = minimum_net
        if gradient_cap is not None:
            recipe = {**recipe, "bounded_grad_clip": gradient_cap}
        directory = work / f"bounded_{pack_label}"
        directory.mkdir(exist_ok=True)
        old_receipt = directory / "calibration.json"
        legacy_block = old_receipt.is_file() and read(old_receipt).get("block", False)
        misses = []
        planned_ceiling = trial.get("carry_ceiling", recipe.get("carry_ceiling")) if promoting else recipe.get("carry_ceiling")
        pack_options = ({"model_drop_rate": recipe["bounded_drop_rate"]} if "bounded_drop_rate" in recipe else {})
        if "pruning_calibration_config" in recipe:
            pack_options["pruning_config"] = Path(recipe["pruning_calibration_config"])
        if "bounded_label_smoothing" in recipe:
            pack_options["label_smoothing"] = recipe["bounded_label_smoothing"]
        if "bounded_train_img_size" in recipe:
            pack_options["train_img_size"] = recipe["bounded_train_img_size"]
        for method in methods:
            carry_ceiling = None
            if (method == "curvature" and cadence >= AVERAGED_WINDOW_CADENCE and dose["budget"] == .05 and carry_budget
                    and recipe.get("live_activation_residual") and not recipe.get("risk_backfill_caps")):
                carry_ceiling = planned_ceiling
            if promoting and "carry_ceiling" in trial and carry_ceiling != trial["carry_ceiling"]:
                raise QualityStop("The wider carry trial lost its frozen live inputs")
            aggregate_floor = (trial["minimum_net"] if promoting and aggregate_trial is not None
                               else saved_aggregate_floor or qualified_aggregate_net(previous, dose, method, cadence, defrost_ratio,
                                                                                    carry_ceiling=carry_ceiling))
            if monitor and check_alarm():
                raise PaceInterrupt("Hourly pace alarm at training boundary")
            token = PACE_INTERRUPT.set(check_alarm if monitor else None)
            try:
                if frozen_cut is not None:
                    shared = frozen_cut
                elif method in BLOCK_METHODS:
                    # The ordinary method and block fitting use different packs, even if a
                    # restart changes which methods remain eligible at this same dose.
                    block_dir = directory if method == "block" and legacy_block else directory / method
                    block_dir.mkdir(exist_ok=True)
                    options = {"curvature": True} if method == "curvature" else {}
                    strength = method == "curvature" and recipe.get("emphasize_signed_strength", False)
                    minimum_spend = method == "curvature" and recipe.get("minimize_signed_spend", False)
                    spend_margin = recipe.get("signed_spend_margin", 0.) if minimum_spend else 0.
                    prefer_panels = bool(spend_margin and recipe.get("prefer_agreeing_panels"))
                    maximize_panels = bool(prefer_panels and recipe.get("maximize_agreeing_panels"))
                    activation_residual = method == "curvature" and recipe.get("activation_residual")
                    first_row_max = recipe.get("row_cut_fraction_max") if activation_residual else None
                    receipt = block_dir / "calibration.json"
                    if first_row_max is not None and receipt.is_file():
                        first_row_max = read(receipt).get("first_row_cut_fraction_max")
                    if promoting and not shared_trial_pack and margin_trial is None and trial["incumbent"]["method"] == method:
                        options["also"] = (work / "bounded_incumbent" / method, trial["incumbent"]["dose"])
                    elif also_calibrate is not None:
                        other_dir, other_dose = also_calibrate
                        options["also"] = (other_dir / method, other_dose)
                    if loaded_calibration:
                        shared = {"pack": str(block_dir / "calibration.pt"), "risk_cap": dose["risk_cap"],
                                  "loaded_calibration": True}
                        if "pruning_config" in pack_options:
                            shared["pruning_config"] = str(pack_options["pruning_config"].resolve())
                        if method == "curvature" and "row_cut_fraction" in recipe:
                            shared["row_cut_fraction"] = recipe["row_cut_fraction"]
                        if strength:
                            shared["emphasize_signed_strength"] = True
                        if minimum_spend:
                            shared["minimize_signed_spend"] = True
                        if spend_margin:
                            shared["signed_spend_margin"] = spend_margin
                        if prefer_panels:
                            shared["prefer_agreeing_panels"] = True
                        if maximize_panels:
                            shared["maximize_agreeing_panels"] = True
                        if activation_residual:
                            shared["activation_residual"] = True
                        if first_row_max is not None:
                            shared["first_row_cut_fraction_max"] = first_row_max
                    else:
                        if method == "curvature" and "row_cut_fraction" in recipe:
                            options["row_cut_fraction"] = recipe["row_cut_fraction"]
                        if strength:
                            options["emphasize_signed_strength"] = True
                        if minimum_spend:
                            options["minimize_signed_spend"] = True
                        if spend_margin:
                            options["signed_spend_margin"] = spend_margin
                        if prefer_panels:
                            options["prefer_agreeing_panels"] = True
                        if maximize_panels:
                            options["maximize_agreeing_panels"] = True
                        if activation_residual:
                            options["activation_residual"] = True
                        if first_row_max is not None:
                            options["first_row_cut_fraction_max"] = first_row_max
                        shared = prepare_pack(root, block_dir, state["checkpoint"], dose, compute, phase_time_left,
                                              block=True, **options, **pack_options)
                else:
                    pair_dir = directory / "pair" if legacy_block else directory
                    pair_dir.mkdir(exist_ok=True)
                    shared = prepare_pack(root, pair_dir, state["checkpoint"], dose, compute, phase_time_left, **pack_options)
                if promoting and (split_trial or carry_trial or defrost_trial or averaged_lr_trial is not None
                                  or trial.get("observed_capacity_growth") or aggregate_trial is not None):
                    initial = read(Path(shared["pack"]).with_suffix(".json"))["initial_cut"]
                    opening_floor = aggregate_trial if aggregate_trial is not None else dose["target"]
                    if not opening_floor <= initial["pos_n"] <= dose["target"]:
                        raise QualityStop("The pace trial could not fill its first signed-budget cut")
                cached = work / f"bounded_regular_{method}/arm.json"
                arm_label = "regular" if label == "alarm" and cached.is_file() else label
                cut = {**shared, "method": method}
                if method == "curvature" and recipe.get("refresh_reconstruction"):
                    cut["refresh_reconstruction"] = True
                if method == "curvature" and recipe.get("limit_compensation"):
                    cut["limit_compensation"] = True
                if method == "curvature" and recipe.get("project_compensation"):
                    cut["project_compensation"] = True
                if method == "curvature" and recipe.get("repair_recent_defrost"):
                    cut["repair_recent_defrost"] = True
                if method == "curvature" and recipe.get("localize_compensation"):
                    cut["localize_compensation"] = True
                if method == "curvature" and recipe.get("first_cut_only_spend_margin"):
                    cut["first_cut_only_spend_margin"] = True
                if method == "curvature" and recipe.get("live_activation_residual"):
                    cut["live_activation_residual"] = True
                if method == "curvature" and recipe.get("live_panel_floor"):
                    cut["live_panel_floor"] = recipe["live_panel_floor"]
                if method == "curvature" and recipe.get("risk_backfill_caps"):
                    cut["risk_backfill_caps"] = recipe["risk_backfill_caps"]
                if method == "curvature" and "row_cut_fraction_max" in recipe:
                    cut["row_cut_fraction_max"] = recipe["row_cut_fraction_max"]
                    if carry_budget and "carry_multiplier" in recipe:
                        cut["carry_multiplier"] = recipe["carry_multiplier"]
                if carry_budget and method == "curvature":
                    cut["budget_carry"] = True
                    if carry_ceiling is not None:
                        cut["carry_ceiling"] = carry_ceiling
                extra = {}
                if "registered_recovery_stage" in recipe:
                    extra["extend_reference"] = partial(extend_registered_reference, root, work, state, recipe, compute)
                arm = cut_arm(root, work, state, recipe, compute, f"bounded_{arm_label}_{method}", method,
                              dose["budget"], dose["target"], bounded_cut=cut, timeout=phase_time_left, **extra)
            finally:
                PACE_INTERRUPT.reset(token)
            costs[arm["run"]] = arm["seconds"]
            seconds = arm["seconds"]
            if promoting and guarded_trial:
                if plan is frozen_plan:
                    comparison_start = plan["wall_start"]
                else:
                    comparison_start = plan.get("comparison_wall_start", (work / MARGIN_STARTUP_PLAN).stat().st_mtime)
                seconds = arm["finished_at"] - comparison_start
            rate = arm["net"] * 3600 / seconds if seconds > 0 and math.isfinite(seconds) else 0.
            faster = arm["net"] >= minimum_net and rate >= minimum_rate and (not promoting or (
                arm["net"] >= trial.get("minimum_net", 0)
                and rate >= trial.get("minimum_arm_rate", 0)))
            full = not retaining or retains_cut_dose(arm["cuts"], dose["target"], cadence, retained_fraction)
            if aggregate_floor:
                full = arm["net"] >= aggregate_floor and retains_cut_dose(arm["cuts"], dose["target"], cadence, 0.)
            elif cut.get("minimize_signed_spend"):
                scheduled_net = cadence * (dose["target"] - round(defrost_ratio * dose["target"]))
                full &= arm["net"] >= math.ceil(.98 * scheduled_net)
            if promoting and split_trial:
                minimum_cut = 1 if expanded_split_trial else dose["target"]
                if same_dose_cadence_trial:
                    full &= retains_cut_dose(arm["cuts"], dose["target"], cadence, trial.get("gross_fraction", 1.))
                else:
                    full &= len(arm["cuts"]) == cadence and all(minimum_cut <= row["pos_n"] <= dose["target"] for row in arm["cuts"])
            if aggregate_floor or promoting and (same_dose_cadence_trial or averaged_lr_trial is not None):
                returns = arm.get("defrosts", [])
                full &= len(returns) == len(arm["cuts"]) == cadence and all(
                    row["restored"] == round(cut_row["pos_n"] * defrost_ratio)
                    for row, cut_row in zip(returns, arm["cuts"], strict=True))
            if promoting and averaged_lr_trial is not None:
                full &= retains_cut_dose(arm["cuts"], dose["target"], cadence, .98)
            if promoting and shared_trial_pack:
                full &= len(arm["cuts"]) == cadence and all(cut["pos_n"] > 0 for cut in arm["cuts"])
            first_row_admitted = bool(cut.get("first_row_cut_fraction_max") is not None and arm["cuts"]
                                      and arm["cuts"][0].get("row_cut_base_shortfall"))
            prior_first_row = previous.get("first_row_limit_qualified_to", cut.get("first_row_cut_fraction_max"))
            needs_first_row_pair = first_row_admitted and (
                not previous.get("first_row_limit_qualified") or previous.get("active") != method or previous.get("dose") != dose
                or arm["cuts"][0]["row_cut_fraction"] > prior_first_row)
            if (arm["checkpoint"] and faster and full
                    and (not (paired or needs_first_row_pair) or qualify(root, work, state, recipe, compute, arm, phase_time_left))):
                winners.append({**arm, "recovery_profile": recipe["recovery_profile"],
                                "gradient_cap": recipe.get("bounded_grad_clip"),
                                "recovery_smoothing_switch": recipe.get("recovery_smoothing_switch"),
                                "loaded_calibration": loaded_calibration, "budget_carry": cut.get("budget_carry", False),
                                "defrost_ratio": defrost_ratio, "first_row_limit_compared": needs_first_row_pair,
                                **({"aggregate_net_floor": aggregate_floor} if aggregate_floor else {})})
            else:
                reason = "holdout"
                if arm["checkpoint"]:
                    reason = "throughput" if not faster else "underfill" if not full else reason
                # Falling below the retreat's minimum net count cannot rule out a larger dose.
                if not (minimum_net and reason == "throughput"):
                    failures.append({"method": method, "dose": dose, "live": state["live_weights"], "run": arm["run"],
                                     "cycle": state["cycle"] + 1, "reason": reason,
                                     "measured": cut_measurements(arm["cuts"], dose)})
                misses.extend(arm["cuts"])
            completed.append((method, dose))
        return misses

    def reduced(events):
        keep_supported = (plan.get("pace_driven") and settings.get("minimize_signed_spend")
                          and cadence in PACE_CADENCES)
        smaller = smaller_dose(events, dose, cadence=cadence, keep_well_supported=keep_supported)
        # A failed attempt can include an experimental, higher RMS cap. Only a passing tier can become the fallback.
        smaller["risk_cap"] = min(smaller["risk_cap"], previous.get("dose", dose)["risk_cap"])
        return smaller

    def matched_holdout_miss(run):
        path = work / f"{run}_pair.json"
        if not path.is_file():
            return False
        pair = read(path)
        return (pair.get("source") == state["checkpoint"] and pair.get("passed") is False
                and len(pair.get("window", [])) == 3)

    def try_minimum_spend_replay(incumbent, label, pack_label):
        nonlocal methods, limit_seconds
        if incumbent != "curvature" or not carry_budget or not settings.get("live_activation_residual"):
            return
        receipt = work / f"bounded_{label}_{incumbent}/arm.json"
        if not receipt.is_file():
            return
        arm = read(receipt)
        cut = arm.get("bounded_cut", {})
        if (cut.get("carry_ceiling") or (arm["source"], arm["target"], arm["budget_per_cut"], cut.get("risk_cap")) != (
                state["checkpoint"], dose["target"], dose["budget"], dose["risk_cap"],
            ) or not cut.get("live_activation_residual") or not cut.get("sha256") or not 0 < arm["seconds"] < math.inf):
            return
        replayed = full_count_minimum_spend_replay(arm["cuts"], dose, cadence, cut.get("carry_multiplier", 1.5))
        if replayed is None:
            return
        path = work / "bounded_minimum_live_spend_retry.json"
        identity = {"source": state["checkpoint"], "failed_run": arm["run"], "dose": dose,
                    "first_mask_sha256": cut["sha256"], "cut_cadence": cadence, "replayed_signed_spend": replayed}
        if path.is_file():
            retry = read(path)
            if any(retry.get(key) != value for key, value in identity.items()):
                raise ValueError("Saved minimum-spend retry belongs to a different candidate")
            if "rejection" in retry:
                costs.update(retry["arm_seconds"])
                return
        else:
            allowance = 2 * arm["seconds"] + 300
            if time_left() < allowance + CHECKPOINT_GRACE_SECONDS:
                return
            retry = {**identity, "limit_seconds": charged_since(compute, stamp, compute.checkpoint()) + allowance}
            record(path, retry)
        methods = [incumbent]
        old_limit, before, earlier = limit_seconds, len(failures), set(costs)
        limit_seconds = min(limit_seconds, retry["limit_seconds"])
        frozen = {key: value for key, value in cut.items() if key not in ("live_activation_residual", "loaded_calibration")}
        try:
            run_round("replay_minimum", pack_label, True, retaining=True, frozen_cut=frozen, minimum_live_spend=True)
            reason = None if winners else failures[-1]["reason"]
        except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
                raise
            reason = str(exc)
        finally:
            limit_seconds = old_limit
        if reason is not None:
            del failures[before:]
            record(path, {**retry, "rejection": reason,
                          "arm_seconds": {name: seconds for name, seconds in costs.items() if name not in earlier}})

    def try_recovery_change(incumbent, label, pack_label):
        nonlocal methods, limit_seconds, calendar_reserve_seconds
        early = (plan.get("early_profile_recovery") and settings["recovery_profile"] == "baseline"
                 and not (profile_trial == "early" and trial_rejection.is_file()))
        guard = plan.get("gradient_outlier_recovery") and "bounded_grad_clip" not in settings
        if not (early or guard):
            return
        failed_arm = work / f"bounded_{label}_{incumbent}/arm.json"
        if not failed_arm.is_file():
            return
        arm = read(failed_arm)
        if (arm["source"], arm["mode"]) != (state["checkpoint"], incumbent):
            raise ValueError("Same-dose recovery incumbent belongs to a different source or method")
        switch = state["step"] + PROFILE_OFFSETS["early"]
        if arm["checkpoint"] is not None or not arm["cuts"] or arm["cuts"][0]["pos_n"] != dose["target"]:
            return
        metrics = root / arm["run"] / "metrics.jsonl"
        events = [r for _, r in complete_metric_lines(metrics.read_bytes())]
        spike = {}
        if guard and arm["reason"] == "integrated_safety_stop":
            peak = logged_gradient_peak(events)
            threshold = gradient_outlier_threshold(root, state, dose)
            if peak >= threshold or (work / "bounded_guard_recovery.json").is_file():
                spike = {"observed_gradient_peak": peak, "gradient_outlier_threshold": threshold}
        if spike:
            variant, profile, cap = "guard", settings["recovery_profile"], ROBUST_GRADIENT_CAP
        elif (early and arm["step"] > switch
              and arm["reason"] in ("integrated_plateau", "integrated_trend_stop", "integrated_ceiling")
              and len(arm["cuts"]) == cadence and all(c["pos_n"] == dose["target"] for c in arm["cuts"])):
            variant, profile, cap = "early", "early", None
        else:
            return
        frozen = {key: value for key, value in arm["bounded_cut"].items() if key != "loaded_calibration"}
        first_cut = next((r for r in events if r["kind"] == "prune"), {})
        if (first_cut.get("first_mask_sha256"), first_cut.get("method"), frozen["method"]) != (
            frozen["sha256"], incumbent, incumbent
        ):
            raise ValueError("Same-dose recovery first cut differs from the incumbent's frozen selection")
        path = work / f"bounded_{variant}_recovery.json"
        identity = {"source": state["checkpoint"], "failed_run": arm["run"], "dose": dose,
                    "method": incumbent, "first_mask_sha256": frozen["sha256"], "variant": variant,
                    "recovery_profile": profile, "gradient_cap": cap}
        if path.is_file():
            trial = read(path)
            if variant == "early" and "variant" not in trial:
                trial.update(variant="early", recovery_profile="early", gradient_cap=None)
            if any(trial.get(k) != v for k, v in identity.items()):
                raise ValueError("Saved same-dose recovery differs from its failed incumbent")
            if "rejection" in trial:
                costs.update(trial["arm_seconds"])
                return trial
        else:
            if variant == "early":
                holdouts = holdout(root / arm["run"], allow_past_stop=True)
                if not recovery_window_passes(holdouts, switch, settings["max_loss"], settings["min_top1"]):
                    return
            remaining = time_left()
            if remaining < EARLY_RESERVE_SECONDS + EARLY_MIN_TRIAL_SECONDS:
                return
            elapsed = charged_since(compute, stamp, compute.checkpoint())
            trial = {**identity, **spike,
                     "limit_seconds": elapsed + min(EARLY_TRIAL_SECONDS, remaining - EARLY_RESERVE_SECONDS)}
            record(path, trial)
        methods = [incumbent]
        prior_limit, prior_failures, prior_costs = limit_seconds, len(failures), set(costs)
        limit_seconds = min(limit_seconds, trial["limit_seconds"])
        calendar_reserve_seconds = EARLY_RESERVE_SECONDS
        matched_miss = False
        try:
            run_round(variant, pack_label, True, retaining=True, recovery_profile=profile, gradient_cap=cap, frozen_cut=frozen)
        except (TrialTimeLimit, QualityStop, subprocess.CalledProcessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
                raise
            reason = (f"Same-dose recovery process exited with status {exc.returncode}"
                      if isinstance(exc, subprocess.CalledProcessError) else str(exc))
        else:
            reason = None if winners else failures[-1]["reason"]
            if reason == "holdout":
                matched_miss = matched_holdout_miss(failures[-1]["run"])
        finally:
            limit_seconds = prior_limit
            calendar_reserve_seconds = 0
        if reason is not None:
            del failures[prior_failures:]
            trial = {**trial, "rejection": reason, "matched_miss": matched_miss,
                     "arm_seconds": {name: seconds for name, seconds in costs.items() if name not in prior_costs}}
            record(path, trial)
        return trial

    def try_pace_retreat(incumbent, misses, matched_miss, *, recovery_profile=None, gradient_cap=None):
        nonlocal dose, methods, reserve_seconds
        path = work / "bounded_retreat.json"
        identity = {"source": state["checkpoint"], "failed_dose": dose, "method": incumbent}
        if recovery_profile is not None:
            identity["recovery_profile"] = recovery_profile
        if gradient_cap is not None:
            identity["gradient_cap"] = gradient_cap
        if path.is_file():
            retreat = read(path)
            if any(retreat.get(k) != v for k, v in identity.items()):
                raise ValueError("Saved pace retreat belongs to a different candidate")
            costs.update(retreat.get("arm_seconds", {}))
        else:
            if not matched_miss or (work / f"bounded_smaller_{incumbent}").is_dir():
                return
            needed = max(0, state["live_weights"] - settings["prunable_weights"] // 20)
            required = max(plan["pace_before"]["required"], needed * 3600 / max(1, compute.deadline - time.time()))
            retreat = pace_retreat(recent(root, state["cycle"], 2), state, dose, misses, required)
            same_profile_failures = failures if recovery_profile is None and gradient_cap is None else []
            if not retreat or not eligible_methods(retreat["dose"], same_profile_failures, (incumbent,)):
                return
            if time_left() < 2 * retreat["routine_seconds"] + 60:
                return
            retreat.update(identity)
            record(path, retreat)
        dose, methods = retreat["dose"], [incumbent]
        if "rejection" not in retreat:
            earlier = set(costs)
            reserve_seconds = retreat["routine_seconds"]
            try:
                run_round("retreat", "retreat", True, retaining=True, minimum_net=retreat["minimum_net"],
                          recovery_profile=recovery_profile, gradient_cap=gradient_cap)
            except (TrialTimeLimit, QualityStop, subprocess.CalledProcessError) as exc:
                if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
                    raise
                message = (f"Pace retreat process exited with status {exc.returncode}"
                           if isinstance(exc, subprocess.CalledProcessError) else str(exc))
                retreat["rejection"] = message
                retreat["arm_seconds"] = {run: seconds for run, seconds in costs.items() if run not in earlier}
                record(path, retreat)
            finally:
                reserve_seconds = 0

    def recover_qualified_dose(incumbent, misses, label, pack_label):
        nonlocal dose, methods, compare, defrost_ratio, rejected_defrost
        compare = True
        try_minimum_spend_replay(incumbent, label, pack_label)
        if winners:
            return
        while defrost_ratio < DEFROST:
            rejected_defrost = defrost_ratio
            fallback_ratio = DEFROST
            if defrost_ratio == .15:
                fallback_ratio = .25
            elif defrost_ratio == .25 and cadence == TRIMMED_SPLIT_CADENCE:
                fallback_ratio = TRIMMED_DEFROST
            label = "defrost_baseline" if fallback_ratio == DEFROST else f"defrost_{round(100 * fallback_ratio)}"
            defrost_ratio, methods = fallback_ratio, [incumbent]
            misses = run_round(label, pack_label, True)
            if winners:
                return
        retry = try_recovery_change(incumbent, label, pack_label)
        if winners:
            return
        if retry is not None and "followup" not in retry:
            retry["followup"] = "selector" if time_left() >= EARLY_FOLLOWUP_SECONDS else "smaller"
            record(work / f"bounded_{retry['variant']}_recovery.json", retry)
        if retry is not None and retry["followup"] == "smaller":
            smaller = reduced(misses)
            matched_miss = retry.get("matched_miss", False)
            profile = retry["recovery_profile"] if matched_miss else None
            cap = retry["gradient_cap"] if matched_miss else None
            try_pace_retreat(incumbent, misses, matched_miss, recovery_profile=profile, gradient_cap=cap)
            if not winners:
                dose, methods = smaller, [incumbent]
                run_round("smaller", "smaller", True, recovery_profile=profile, gradient_cap=cap)
            return
        alternatives = tuple(method for method in BLOCK_METHODS if method != incumbent)
        methods = eligible_methods(dose, failures, alternatives)
        matched_miss = False
        if methods:
            identity = {"source": state["checkpoint"], "dose": dose, "method": methods[0]}
            rejection = work / "bounded_rescue_rejection.json"
            if rejection.is_file():
                saved = read(rejection)
                if any(saved.get(key) != value for key, value in identity.items()):
                    raise ValueError("Saved same-dose rescue belongs to a different candidate")
            else:
                before_failures = len(failures)
                try:
                    nominal_net = cadence * (dose["target"] - round(defrost_ratio * dose["target"]))
                    minimum_net = math.ceil(SAME_DOSE_MIN_FRACTION * min(nominal_net, state.get("net_removed", nominal_net)))
                    run_round("rescue", "rescue", True, retaining=True, retained_fraction=SAME_DOSE_MIN_FRACTION,
                              minimum_net=minimum_net)
                except (QualityStop, subprocess.CalledProcessError) as exc:
                    if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
                        raise
                    reason = (f"Same-dose rescue process exited with status {exc.returncode}"
                              if isinstance(exc, subprocess.CalledProcessError) else str(exc))
                    saved = {**identity, "reason": reason}
                    record(rejection, saved)
                else:
                    saved = None
                    if not winners and len(failures) > before_failures and failures[-1]["reason"] == "holdout":
                        matched_miss = matched_holdout_miss(failures[-1]["run"])
            if saved:
                failures.append({**saved, "live": state["live_weights"], "cycle": state["cycle"] + 1})
        if not winners and misses:
            smaller = reduced(misses)
            try_pace_retreat(incumbent, misses, matched_miss)
            if not winners:
                dose, methods = smaller, [incumbent]
                run_round("smaller", "smaller", True)

    def try_saved_early(incumbent):
        nonlocal reserve_seconds
        if profile_trial != "early" or read(trial_rejection)["reason"] != "throughput":
            return
        arm = saved_early_endpoint(root, work, state, settings, incumbent, dose, cadence)
        if arm is None or time_left() < 2 * arm["seconds"]:
            return
        recipe = {**settings, "cut_cadence": cadence, "defrost_ratio": defrost_ratio, "recovery_profile": "early"}
        reserve_seconds = min(EARLY_RESERVE_SECONDS, arm["seconds"])
        try:
            if qualify(root, work, state, recipe, compute, arm, time_left):
                winners.append({**arm, "recovery_profile": settings["recovery_profile"],
                                "gradient_cap": settings.get("bounded_grad_clip"), "defrost_ratio": defrost_ratio,
                                "loaded_calibration": False, "budget_carry": carry_budget, "used_saved_early": True})
        except TrialTimeLimit:
            pass
        finally:
            reserve_seconds = 0

    sustained_result = None
    if sustained:
        from pruning_recovered_average import (
            midpoint_ready,
            registered_midpoint_decision,
        )
        from pruning_sustained import (
            REGISTRATION_VERSION,
            TAIL_RESULT,
            ParentCheckpointVerification,
            averaged_restart_ready,
            checkpoint_digest,
            recipe_digest,
            registered_arm_label,
            run_window,
        )

        registered = sustained.get("version") == REGISTRATION_VERSION
        use_midpoint = registered and midpoint_ready(work, state, compute.deadline)
        adopting_average = registered and averaged_restart_ready(work, state, compute.deadline)
        inherited_average = previous.get("sustained", {}).get("averaging", {})
        use_average = registered and (adopting_average or inherited_average)
        saved_plan = "sustained_average_plan.json" if use_average else "sustained_plan.json"
        treatment = sustained.get("outlier_recovery") if registered else None
        if treatment and (not use_average or settings.get("bounded_grad_clip") != treatment["gradient_cap"]):
            raise ValueError("Clipped recovery lost its averaged schedule or optimizer cap")

        if compute.remaining_seconds <= CHECKPOINT_GRACE_SECONDS + 25:
            raise ComputeStop("The final checkpoint window has arrived")
        if registered and not (work / saved_plan).is_file():
            durations = [row["cycle_compute_seconds"] for row in recent(root, state["cycle"], 4)]
            if durations and compute.remaining_seconds <= median(durations) + CHECKPOINT_GRACE_SECONDS:
                raise ComputeStop("The remaining time cannot fit a measured pruning cycle and final save")
        if compare or trial or plan.get("dose_retry") or methods != [previous["active"]]:
            raise ValueError("Sustained pruning requires a regular accepted parent recipe")
        if transition.exists() and legacy_regular_calendar_pause(root, work, state, plan, stamp, transition, compute.deadline):
            archived = work / "bounded_calendar_pause.json"
            if archived.exists():
                raise ValueError("An earlier regular calendar pause was already archived")
            transition.replace(archived)
        if transition.exists():
            raise ValueError("A different recovery decision was already frozen for this parent")
        parent_sha256 = None
        if use_average and not use_midpoint:
            stage_options = {}
            if not (treatment or adopting_average or (work / saved_plan).is_file()):
                stage_options["stage_reference"] = True
            with ParentCheckpointVerification(state["checkpoint"]) as verification:
                settings, average, control_seconds = registered_average_control(
                    root, work, state, settings, compute, cadence, timing=inherited_average.get("timing"),
                    parent_verification=verification, **stage_options,
                )
                parent_sha256 = verification.finish()

        def measure_sustained(target, label, pack, timing_name, baseline, registered_recipe=None, *, frozen_cut=None,
                              also_calibrate=None, shared_calibration_seconds=0.):
            nonlocal dose, stamp
            if compute.remaining_seconds <= CHECKPOINT_GRACE_SECONDS + 25:
                if baseline or registered:
                    raise ComputeStop("The final checkpoint window has arrived")
                return None, "incomplete", 0.
            dose = {**previous["dose"], "target": target}
            timing = work / f"{timing_name}_clock.json"
            if not timing.is_file():
                record(timing, read(clock) if baseline else meter_stamp(compute, compute.checkpoint()))
            stamp = read(timing)
            charge_path = work / f"{timing_name}_cost.json"
            prior_cost = read(charge_path) if charge_path.is_file() else None
            if prior_cost and "rejected" in prior_cost:
                return None, prior_cost["rejected"], prior_cost["control_seconds"]
            if prior_cost and prior_cost["incomplete"]:
                return None, "incomplete", prior_cost["control_seconds"]
            minimum = math.ceil(.98 * cadence * (target - round(defrost_ratio * target)))
            active = ActiveArm(work / "sustained_activity.json", state["checkpoint"], label) if registered else None
            activity = ACTIVE_ARM.set(active)
            try:
                run_round(label, pack, True, retaining=True, retained_fraction=.98, minimum_net=minimum,
                          registered_recipe=registered_recipe, frozen_cut=frozen_cut, also_calibrate=also_calibrate)
            except (ComputeStop, DeadlineReached):
                if registered or baseline or compute.remaining_seconds <= 0:
                    raise
                return None, "incomplete", 0.
            except (QualityStop, TrialTimeLimit, TrainingInputsError, subprocess.CalledProcessError, WorkerStalled) as error:
                if registered:
                    if isinstance(error, TrainingInputsError):
                        raise ValueError(f"{label}: {error}") from error
                    if isinstance(error, (subprocess.CalledProcessError, WorkerStalled)):
                        code = "stalled" if isinstance(error, WorkerStalled) else error.returncode
                        if code not in (-15, 143):
                            retries = work / f"{label}_failures.json"
                            codes = read(retries) if retries.is_file() else []
                            codes.append(code)
                            record(retries, codes)
                            if len(codes) >= 3:
                                raise ValueError(f"{label}: repeated worker failure {code}") from error
                        raise
                    if compute.remaining_seconds <= CHECKPOINT_GRACE_SECONDS + 25:
                        raise DeadlineReached("The final checkpoint window has arrived") from error
                    tail = work / "sustained_average_control_tail_result.json"
                    saved_tail = read(tail) if tail.is_file() else {}
                    tail_seconds = saved_tail["seconds"] if (
                        saved_tail.get("owner") == f"bounded_{label}_{methods[0]}" and "rejected" in saved_tail
                    ) else 0.
                    record(charge_path, {"rejected": str(error), "control_seconds": tail_seconds,
                                         "occupied_seconds": charged_since(compute, stamp, compute.checkpoint())})
                    return None, str(error), tail_seconds
                if isinstance(error, subprocess.CalledProcessError) and error.returncode in (-15, 143):
                    raise
                record(charge_path, {"incomplete": True, "reason": str(error), "control_seconds": 0.})
                return None, "incomplete", 0.
            finally:
                ACTIVE_ARM.reset(activity)
            if prior_cost is None:
                stage = work / f"bounded_{label}_{methods[0]}"
                arm_start, arm = read(stage / "clock.json"), read(stage / "arm.json")
                calibration = arm_start["occupied_seconds"] - stamp["occupied_seconds"]
                total = charged_since(compute, stamp, compute.checkpoint())
                prior_cost = {"incomplete": False, "calibration_seconds": max(0., calibration) + shared_calibration_seconds,
                              "control_seconds": max(0., total - calibration - arm["seconds"])}
                if shared_calibration_seconds:
                    prior_cost["shared_calibration_seconds"] = shared_calibration_seconds
                record(charge_path, prior_cost)
            if not winners:
                return None, failures[-1]["reason"] if failures else "quality or dose", prior_cost["control_seconds"]
            return {**winners.pop(), "calibration_seconds": prior_cost["calibration_seconds"]}, "matched holdout", prior_cost["control_seconds"]

        def measured_arm(target, baseline):
            name = f"sustained_{target}"
            return measure_sustained(target, "regular" if baseline else name, "base" if baseline else name, name, baseline)

        def registered_arm(recipe, label):
            pack = label
            frozen_cut = None
            also_calibrate = None
            shared_seconds = 0.
            if treatment and state["cycle"] == sustained["start_cycle"]:
                from pruning_outlier_recovery import frozen_outlier_cut

                frozen_cut = frozen_outlier_cut(root, state, sustained)
            if adopting_average:
                original = read(work / "sustained_plan.json")
                old_label = registered_arm_label(original, recipe)
                if (work / f"bounded_{old_label}/{methods[0]}/calibration.json").is_file():
                    pack = old_label
            elif use_average and frozen_cut is None and methods[0] in BLOCK_METHODS:
                opening = read(work / saved_plan)
                first, *challengers = opening["recipes"]
                other = challengers[0] if challengers else opening["reserve"]
                if other is not None and first["target"] != other["target"]:
                    if recipe == first:
                        other_dir = work / f"bounded_{registered_arm_label(opening, other)}"
                        also_calibrate = other_dir, {**previous["dose"], "target": other["target"]}
                    elif recipe == other:
                        origin = registered_arm_label(opening, first)
                        shared_seconds = reused_registered_calibration_seconds(work, origin, label, methods[0])
            return measure_sustained(recipe["target"], label, pack, label, False, recipe, frozen_cut=frozen_cut,
                                    also_calibrate=also_calibrate, shared_calibration_seconds=shared_seconds)

        def registered_tail(request, _entry):
            return recover_registered_tail(root, work, state, settings, compute, methods[0], request)

        def registered_rolling(request, _entry):
            return recover_registered_tail(root, work, state, settings, compute, methods[0], request,
                                           previous=read(work / TAIL_RESULT))

        identity = None
        if registered and not use_midpoint:
            if parent_sha256 is None:
                parent_sha256 = checkpoint_digest(state["checkpoint"], cache_for_next_branch=True)
            fixed = {key: value for key, value in settings.items() if key not in ("bounded_plan", "sustained_window")}
            fixed.update(cut_cadence=cadence, defrost_ratio=defrost_ratio, method=methods[0], dose=previous["dose"])
            identity = {"checkpoint_sha256": parent_sha256, "settings_sha256": recipe_digest(fixed),
                        "seed": 0, "split": "holdout", "precision": "bf16",
                        "method": methods[0], "cut_cadence": cadence, "defrost_ratio": defrost_ratio,
                        "control": control_schedule(settings, state["step"])[0]}
            if use_average:
                identity.update(averaging=average, common_control_seconds=control_seconds)
        if use_midpoint:
            chosen, sustained_result, _ = registered_midpoint_decision(work, state)
            settings = {**settings, "match_full_weight_averaging": True}
        else:
            chosen, sustained_result = run_window(root, work, state, sustained, settings["prunable_weights"],
                                                 time.time(), compute.deadline, registered_arm if registered else measured_arm,
                                                 identity=identity, recover=registered_tail if registered else None,
                                                 recover_rolling=registered_rolling if registered else None)
        if compute.remaining_seconds <= 0:
            raise ComputeStop("The calendar deadline arrived before publication")
        dose = {**previous["dose"], "target": chosen["target"]}
        winners.append(chosen)
        compare = sustained_result["comparison_completed"] if registered else True

    resumed = None if sustained else partial_defrost_resume_plan(root, work, state, settings, compute.deadline)
    if resumed is not None:
        resume_path = work / PARTIAL_DEFROST_RESUME_PLAN
        if not resume_path.is_file():
            record(resume_path, {**resumed, "clock": meter_stamp(compute, compute.checkpoint())})
        original = (stamp, limit_seconds, dose, methods, cadence, carry_budget, defrost_ratio)
        stamp, limit_seconds = read(resume_path)["clock"], PARTIAL_DEFROST_RESUME_SECONDS
        dose, methods, cadence, carry_budget, defrost_ratio = resumed["dose"], ["curvature"], TRIMMED_SPLIT_CADENCE, True, DEFROST
        minimum_net = math.ceil(.98 * cadence * (dose["target"] - round(DEFROST * dose["target"])))
        for attempt in range(2):
            try:
                run_round("defrost_baseline", "base", True, minimum_net=minimum_net)
            except TrialTimeLimit as exc:
                reason = str(exc)
                if attempt == 0:
                    # The candidate or control can commit an endpoint during the timeout grace.
                    continue
            except (QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
                if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
                    raise
                reason = str(exc)
            else:
                if not winners and failures:
                    reason = failures[-1]["reason"]
            break
        if winners:
            compare, rejected_defrost = True, TRIMMED_DEFROST
        else:
            record(work / PARTIAL_DEFROST_RESUME_RESULT, {**resumed, "reason": reason})
            stamp, limit_seconds, dose, methods, cadence, carry_budget, defrost_ratio = original

    if not winners and (historical := historical_curvature_plan(root, work, state, settings, compute.deadline)) is not None:
        recovered_historical = run_historical_curvature(root, work, state, settings, compute, clock, historical)
        if recovered_historical is not None:
            return recovered_historical
    if not winners and (integrated := integrated_feature_plan(root, work, state, settings, compute.deadline)) is not None:
        recovered_features = run_integrated_feature_comparison(root, work, state, settings, compute, clock, integrated)
        if recovered_features is not None:
            return recovered_features
    if not winners and (extension := integrated_feature_extension_plan(root, work, state, settings, compute.deadline)) is not None:
        recovered_extension = run_integrated_feature_extension(root, work, state, settings, compute, clock, extension)
        if recovered_extension is not None:
            return recovered_extension

    loaded_trial = plan.get("loaded_trial")
    loaded_request = loaded_trial or plan.get("loaded_calibration")
    if not winners and not compare and not transition.exists() and loaded_request:
        phase = "loaded_trial" if loaded_trial else "loaded_regular"
        rejected = work / f"bounded_{phase}_rejection.json"
        identity = {"source": state["checkpoint"], "dose": dose, "method": methods[0], "trial": loaded_request}
        if rejected.is_file():
            previous_trial = read(rejected)
            if any(previous_trial.get(k) != v for k, v in identity.items()):
                raise ValueError("Saved one-restore trial belongs to a different candidate")
            costs.update(previous_trial["arm_seconds"])
        else:
            prior_limit, before_failures = limit_seconds, len(failures)
            limit_seconds = PACE_TRIAL_SECONDS
            calendar_reserve_seconds = EARLY_RESERVE_SECONDS
            try:
                run_round(phase, phase, bool(loaded_trial), retaining=True, loaded_calibration=True,
                          minimum_net=loaded_request["minimum_net"],
                          minimum_rate=loaded_trial["minimum_arm_rate"] if loaded_trial else 0.,
                          retained_fraction=1. if loaded_trial else SAME_DOSE_MIN_FRACTION)
            except (TrialTimeLimit, QualityStop, TrainingInputsError, ValueError,
                    FileNotFoundError, subprocess.CalledProcessError) as exc:
                if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
                    raise
                reason = str(exc)
            else:
                reason = failures[-1]["reason"] if len(failures) > before_failures else "throughput"
            finally:
                limit_seconds = prior_limit
                calendar_reserve_seconds = 0
            if winners:
                compare = bool(loaded_trial)
            else:
                del failures[before_failures:]
                record(rejected, {**identity, "reason": reason, "arm_seconds": costs})

    if not winners and not compare and not transition.exists() and plan.get("dose_retry"):
        retry = plan["dose_retry"]
        identity = {"source": state["checkpoint"], "dose": retry["dose"], "method": retry["method"]}
        if retry.get("aggregate_net_floor"):
            identity["aggregate_net_floor"] = retry["aggregate_net_floor"]
        clock_path, outcome = work / "bounded_dose_retry_clock.json", work / "bounded_dose_retry_result.json"
        reserve = max(EARLY_RESERVE_SECONDS, retry["fallback_seconds"] + CHECKPOINT_GRACE_SECONDS)
        if outcome.is_file():
            saved = read(outcome)
            if any(saved.get(key) != value for key, value in identity.items()):
                raise ValueError("Saved dose retry belongs to a different checkpoint or dose")
            costs.update(saved["arm_seconds"])
        else:
            if not clock_path.is_file():
                available = time_left() - reserve
                if available >= EARLY_MIN_TRIAL_SECONDS:
                    prior = charged_since(compute, stamp, compute.checkpoint())
                    record(clock_path, {**identity, "limit_seconds": prior + min(available, EARLY_TRIAL_SECONDS)})
            if clock_path.is_file():
                frozen = read(clock_path)
                if any(frozen[key] != value for key, value in identity.items()):
                    raise ValueError("Dose retry clock belongs to a different checkpoint or dose")
                fallback, failure_count, previous_costs = dose, len(failures), set(costs)
                dose, limit_seconds, calendar_reserve_seconds = retry["dose"], frozen["limit_seconds"], reserve
                try:
                    run_round("dose_retry", "dose_retry", False, retaining=True, retained_fraction=SAME_DOSE_MIN_FRACTION,
                              minimum_net=state["net_removed"] + 1, saved_aggregate_floor=retry.get("aggregate_net_floor", 0))
                except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
                    if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
                        raise
                    retry_failure = str(exc)
                else:
                    retry_failure = failures[-1]["reason"] if len(failures) > failure_count else "throughput"
                finally:
                    limit_seconds, calendar_reserve_seconds = COMPARE_SECONDS, 0
                if not winners:
                    dose = fallback
                    del failures[failure_count:]
                    record(outcome, {**identity, "reason": retry_failure,
                                     "arm_seconds": {name: sec for name, sec in costs.items() if name not in previous_costs}})

    if (not winners and not compare and transition.is_file()
            and legacy_regular_calendar_pause(root, work, state, plan, stamp, transition, compute.deadline)):
        archived = work / "bounded_calendar_pause.json"
        if archived.exists():
            raise ValueError("An earlier regular calendar pause was already archived")
        transition.replace(archived)

    if not winners and not compare and not transition.exists():
        try:
            misses = run_round("regular", "base", False, monitor=not plan.get("pace_driven"))
            if not winners:
                request_comparison("regular_quality", failed_cuts=misses)
            elif not plan.get("pace_driven") and check_alarm():
                winners.clear()
        except (PaceInterrupt, TrialTimeLimit) as exc:
            request_comparison(str(exc))

    first_label, first_pack = "base", "base"
    prior_misses = []
    same_dose_recovery = False
    if not winners and transition.exists():
        recovery = read(transition)
        if recovery["source"] != state["checkpoint"]:
            raise ValueError("Pace comparison belongs to a different parent")
        stamp, dose, failures = recovery["stamp"], recovery["dose"], list(recovery["failures"])
        prior_misses = recovery.get("failed_cuts", [])
        if recovery["cause"] == "quality":
            # Older controllers already froze a reduced dose when a regular arm failed.
            first_label, first_pack = "smaller", "smaller"
        elif recovery["cause"] != "regular_quality":
            first_label = "alarm"
        else:
            same_dose_recovery = ((plan.get("pace_driven") or defrost_ratio < DEFROST)
                                  and previous.get("active") in BLOCK_METHODS and bool(prior_misses))
        if "arm_seconds" in recovery:
            costs.update(recovery["arm_seconds"])
        else:
            receipt = work / f"bounded_regular_{previous['active']}/arm.json"
            if receipt.is_file():
                arm = read(receipt)
                if (arm["source"], arm["mode"]) != (state["checkpoint"], previous["active"]):
                    raise ValueError("Saved regular arm belongs to a different parent or method")
                costs[arm["run"]] = arm["seconds"]
        choices = (*METHODS, previous["active"]) if previous.get("active") in BLOCK_METHODS else METHODS
        compare, methods = True, eligible_methods(dose, failures, choices)
        winners.clear()
        completed.clear()
    try:
        if trial and not winners:
            identity = {"source": state["checkpoint"], "dose": dose, "passed": False}
            if split_trial:
                identity["cut_cadence"] = cadence
            if expanded_split_trial:
                identity["expanded_split"] = True
            if same_dose_cadence_trial:
                identity["same_dose_cadence"] = True
            if profile_trial:
                identity["recovery_profile"] = profile_trial
            if carry_trial:
                identity["budget_carry"] = True
            if defrost_trial:
                identity["defrost_ratio"] = defrost_ratio
            if averaged_lr_trial is not None:
                identity["averaged_recovery_lr"] = averaged_lr_trial
            if margin_trial is not None:
                identity["averaged_recovery_margin_weight"] = margin_trial
            if rank_trial is not None:
                identity["averaged_recovery_rank_temperature"] = rank_trial
            if rank_from_start:
                identity["averaged_recovery_rank_from_start"] = True
            if aggregate_trial is not None:
                identity.update(aggregate_opening_floor=aggregate_trial, minimum_net=trial["minimum_net"])
            if "carry_ceiling" in trial:
                identity["carry_ceiling"] = trial["carry_ceiling"]
            if "recovery_smoothing_switch" in trial:
                identity["recovery_smoothing_switch"] = trial["recovery_smoothing_switch"]
            if trial_rejection.is_file():
                saved = read(trial_rejection)
                if any(saved.get(key) != value for key, value in identity.items()):
                    raise ValueError("Saved pace trial belongs to a different candidate")
                failures = saved.get("failures", failures)
                costs.update(saved.get("arm_seconds", {}))
            else:
                trial_error = None
                limit_seconds = trial.get("comparison_seconds", PACE_TRIAL_SECONDS)
                if guarded_trial:
                    calendar_reserve_seconds = EARLY_RESERVE_SECONDS
                earlier_failures = len(failures)
                try:
                    label = f"pace_{profile_trial}" if profile_trial else "base"
                    if carry_trial:
                        label = "pace_budget_carry"
                    if defrost_trial:
                        label = "pace_lower_defrost"
                    if same_dose_cadence_trial:
                        label = "pace_longer_cadence"
                    if averaged_lr_trial is not None:
                        label = "pace_averaged_recovery"
                    if margin_trial is not None:
                        label = "pace_margin_recovery"
                    if aggregate_trial is not None:
                        label = "pace_aggregate_capacity"
                    run_round(label, "margin" if margin_trial is not None else "base", True, promoting=True,
                              recovery_profile=profile_trial)
                except (TrialTimeLimit, QualityStop) as exc:
                    trial_error = str(exc)
                except (TrainingInputsError, ValueError) as exc:
                    if not guarded_trial:
                        raise
                    trial_error = str(exc)
                except subprocess.CalledProcessError as exc:
                    if exc.returncode in (-15, 143):
                        raise
                    trial_error = f"Challenger process exited with status {exc.returncode}"
                finally:
                    limit_seconds = COMPARE_SECONDS
                    calendar_reserve_seconds = 0
                if not winners:
                    if trial_error and not guarded_trial:
                        failures.append({"method": methods[0], "dose": dose, "live": state["live_weights"],
                                         "cycle": state["cycle"] + 1, "reason": trial_error})
                    why = trial_error or failures[-1]["reason"]
                    if guarded_trial:
                        del failures[earlier_failures:]
                    record(trial_rejection, {**identity, "failures": failures, "arm_seconds": costs,
                                             "reason": why})
            if not winners:
                if margin_trial is not None:
                    saved_margin = saved_margin_trial(root, work, state, settings, compute, clock)
                    if saved_margin is not None:
                        return saved_margin
                if same_dose_cadence_trial:
                    retimed = retry_long_window(root, work, state, settings, compute, clock)
                    if retimed is not None:
                        return retimed
                incumbent = trial["incumbent"]
                dose, methods = incumbent["dose"], [incumbent["method"]]
                cadence = incumbent.get("cut_cadence", CADENCE)
                carry_budget = incumbent.get("budget_carry", False)
                defrost_ratio = incumbent.get("defrost_ratio", DEFROST)
                compare = False
                pack_label = "base" if shared_trial_pack or margin_trial is not None else "incumbent"
                misses = run_round("incumbent", pack_label, False)
                if not winners and misses:
                    try_saved_early(incumbent["method"])
                if not winners and misses:
                    if incumbent["method"] in BLOCK_METHODS:
                        recover_qualified_dose(incumbent["method"], misses, "incumbent", pack_label)
                    else:
                        dose = reduced(misses)
                        compare, methods = True, [incumbent["method"]]
                        run_round("smaller", "smaller", True)
        elif same_dose_recovery:
            recover_qualified_dose(previous["active"], prior_misses, "regular", "base")
        elif compare and not winners:
            misses = prior_misses + run_round(first_label, first_pack, True)
            if not winners and first_label != "smaller" and misses:
                dose = reduced(misses)
                choices = (*METHODS, previous["active"]) if previous.get("active") in BLOCK_METHODS else METHODS
                methods = eligible_methods(dose, failures, choices)
                run_round("smaller", "smaller", True)
    except TrialTimeLimit as exc:
        reason = str(exc)
    if (not winners and reason == BOUNDED_COMPARISON_TIMEOUT and previous.get("bounded")
            and previous.get("active") in BLOCK_METHODS and compute.remaining_seconds > CHECKPOINT_GRACE_SECONDS + 25):
        # A spent experimental allowance must not prevent the qualified recipe from running.
        fallback_path = work / INCUMBENT_RECOVERY_PATH
        dose, methods = previous["dose"], [previous["active"]]
        cadence, defrost_ratio = previous.get("cut_cadence", CADENCE), previous.get("defrost_ratio", DEFROST)
        carry_budget, compare = previous.get("budget_carry", False), False
        identity = {"source": state["checkpoint"], "dose": dose, "method": methods[0], "cut_cadence": cadence,
                    "budget_carry": carry_budget, "defrost_ratio": defrost_ratio}
        if not fallback_path.is_file():
            record(fallback_path, {**identity, "clock": meter_stamp(compute, compute.checkpoint())})
        fallback = read(fallback_path)
        if any(fallback.get(key) != value for key, value in identity.items()):
            raise ValueError("The recovery after comparison belongs to a different qualified recipe")
        stamp, limit_seconds = fallback["clock"], INCUMBENT_RECOVERY_SECONDS
        reserve_seconds = calendar_reserve_seconds = 0
        minimum_net = (qualified_aggregate_net(previous, dose, methods[0], cadence, defrost_ratio,
                                               carry_ceiling=previous.get("carry_ceiling"))
                       or math.ceil(.98 * cadence * (dose["target"] - round(defrost_ratio * dose["target"]))))
        try:
            run_round("incumbent_after_comparison", "incumbent", False, retaining=True, minimum_net=minimum_net,
                      retained_fraction=.98)
        except (TrialTimeLimit, QualityStop, TrainingInputsError, subprocess.CalledProcessError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (-15, 143):
                raise
            reason = str(exc)
        else:
            if not winners:
                reason = "The previously qualified recipe missed its recovery or removal gate"
    if not winners:
        if compute.remaining_seconds <= CHECKPOINT_GRACE_SECONDS + 25:
            raise ComputeStop("The final checkpoint window has arrived with no further qualified pruning branch")
        record(work / "bounded_blocker.json", {"source": state["checkpoint"], "reason": reason, "failures": failures,
                                              "occupied_seconds": charged_since(compute, read(clock), compute.checkpoint())})
        raise QualityStop(f"Bounded pruning has no qualified branch: {reason}. See {work}/bounded_blocker.json")
    cycle_seconds = charged_since(compute, read(clock), compute.checkpoint())
    shared_seconds = max(0., cycle_seconds - sum(costs.values()))
    rates = {a["mode"]: a["net"] * 3600 / max(.001, a["seconds"] + shared_seconds) for a in winners}
    ranked_registration = sustained_result and "registration_sha256" in sustained_result
    if ranked_registration:
        rates = {a["mode"]: a["net"] * 3600 / (a["seconds"] + a["calibration_seconds"]
                                             + sustained_result["common_control_seconds"]) for a in winners}
    chosen = max(winners, key=lambda a: rates[a["mode"]])
    compare |= chosen.get("first_row_limit_compared", False)
    if ranked_registration:
        incomplete = sustained_result["incomplete_trials"] > 0
    else:
        incomplete = compare and not all((method, dose) in completed for method in methods)
    wins = 1
    same_recipe = (not ranked_registration or previous.get("sustained", {}).get("winner_recipe")
                   == sustained_result["winner_recipe"])
    if previous.get("active") == chosen["mode"] and previous.get("dose") == dose and same_recipe:
        wins += previous["wins"]
    policy = {"bounded": True, "active": chosen["mode"], "dose": dose, "failures": failures, "wins": 0 if incomplete else wins,
              "measured": cut_measurements(chosen["cuts"], dose, cadence=cadence),
              "last_comparison": time.time() if compare else previous["last_comparison"],
              "comparison_complete": compare and not incomplete, "needs_comparison": incomplete,
              "risk_limited": any(c["pos_n"] < dose["target"] and c["pos_sum"] < .99 * dose["budget"] for c in chosen["cuts"]),
              "comparison_rates_including_shared_cost": rates}
    if chosen.get("aggregate_net_floor"):
        policy["aggregate_net_floor"] = chosen["aggregate_net_floor"]
    if chosen.get("bounded_cut", {}).get("carry_ceiling"):
        policy["carry_ceiling"] = chosen["bounded_cut"]["carry_ceiling"]
    if "recovery_profile" in plan:
        policy["recovery_profile"] = chosen["recovery_profile"]
    if "bounded_drop_rate" in settings:
        policy["bounded_drop_rate"] = settings["bounded_drop_rate"]
    if "bounded_label_smoothing" in settings or "label_smoothing" in chosen:
        policy["bounded_label_smoothing"] = chosen.get("label_smoothing", settings.get("bounded_label_smoothing"))
    if "bounded_train_img_size" in settings or "train_img_size" in chosen:
        policy["bounded_train_img_size"] = chosen.get("train_img_size", settings.get("bounded_train_img_size"))
    if "recovery_full_resolution_offset" in settings and not chosen.get("averaged_recovery_margin_weight"):
        policy["recovery_full_resolution_offset"] = settings["recovery_full_resolution_offset"]
    smoothing_switch = chosen.get("recovery_smoothing_switch", settings.get("recovery_smoothing_switch"))
    if smoothing_switch is not None:
        policy["recovery_smoothing_switch"] = smoothing_switch
    if chosen.get("recovery_weight_average_every") is not None:
        policy["recovery_weight_average_every"] = chosen["recovery_weight_average_every"]
        if settings.get("match_full_weight_averaging"):
            policy["match_full_weight_averaging"] = True
        if chosen.get("moving_recovery_average_offset") is not None:
            policy["moving_recovery_average_offset"] = chosen["moving_recovery_average_offset"]
        if chosen.get("deterministic_recovery_holdout"):
            policy["deterministic_recovery_holdout"] = True
    if chosen.get("averaged_recovery_lr") is not None:
        policy["averaged_recovery_lr"] = chosen["averaged_recovery_lr"]
    if chosen.get("averaged_recovery_margin_weight") is not None:
        policy["averaged_recovery_margin_weight"] = chosen["averaged_recovery_margin_weight"]
    if chosen.get("averaged_recovery_rank_temperature") is not None:
        policy["averaged_recovery_rank_temperature"] = chosen["averaged_recovery_rank_temperature"]
    if chosen.get("averaged_recovery_rank_from_start"):
        policy["averaged_recovery_rank_from_start"] = True
    if chosen.get("averaged_fixed_tail_blocks") is not None:
        policy["averaged_fixed_tail_blocks"] = chosen["averaged_fixed_tail_blocks"]
    if chosen.get("used_saved_early"):
        policy["used_saved_early"] = chosen["run"]
    if chosen["loaded_calibration"] and loaded_trial:
        policy["loaded_calibration_qualified"] = {**loaded_trial, "run": chosen["run"],
                                                  "seconds": chosen["seconds"], "net": chosen["net"]}
    elif chosen["loaded_calibration"]:
        policy["loaded_calibration_qualified"] = loaded_request
    if loaded_trial:
        policy["loaded_trial_cycle"] = state["cycle"] + 1
    elif "loaded_trial_cycle" in previous:
        policy["loaded_trial_cycle"] = previous["loaded_trial_cycle"]
    if chosen["gradient_cap"] is not None:
        policy["gradient_cap"] = chosen["gradient_cap"]
    if cadence != CADENCE:
        policy["cut_cadence"] = cadence
    if "cut_cadence_changed_cycle" in previous:
        policy["cut_cadence_changed_cycle"] = previous["cut_cadence_changed_cycle"]
    if cadence != previous.get("cut_cadence", CADENCE):
        policy.update(failures=[], wins=1, cut_cadence_changed_cycle=state["cycle"] + 1)
    if chosen["budget_carry"]:
        policy["budget_carry"] = True
    if row_cap := chosen.get("bounded_cut", {}).get("row_cut_fraction"):
        policy["row_cut_fraction"] = row_cap
        if row_max := chosen["bounded_cut"].get("row_cut_fraction_max"):
            policy["row_cut_fraction_max"] = row_max
        if multiplier := chosen["bounded_cut"].get("carry_multiplier"):
            policy["carry_multiplier"] = multiplier
    if chosen.get("bounded_cut", {}).get("emphasize_signed_strength"):
        policy["emphasize_signed_strength"] = True
    if chosen.get("bounded_cut", {}).get("refresh_reconstruction"):
        policy["refresh_reconstruction"] = True
    if chosen.get("bounded_cut", {}).get("limit_compensation"):
        policy["limit_compensation"] = True
    if chosen.get("bounded_cut", {}).get("project_compensation"):
        policy["project_compensation"] = True
    if chosen.get("bounded_cut", {}).get("repair_recent_defrost"):
        policy["repair_recent_defrost"] = True
    if chosen.get("bounded_cut", {}).get("localize_compensation"):
        policy["localize_compensation"] = True
    if chosen.get("bounded_cut", {}).get("minimize_signed_spend"):
        policy["minimize_signed_spend"] = True
    if margin := chosen.get("bounded_cut", {}).get("signed_spend_margin"):
        policy["signed_spend_margin"] = margin
    if chosen.get("bounded_cut", {}).get("prefer_agreeing_panels"):
        policy["prefer_agreeing_panels"] = True
    if chosen.get("bounded_cut", {}).get("maximize_agreeing_panels"):
        policy["maximize_agreeing_panels"] = True
    if chosen.get("bounded_cut", {}).get("activation_residual"):
        policy["activation_residual"] = True
    if chosen.get("bounded_cut", {}).get("live_activation_residual"):
        policy["live_activation_residual"] = True
    if panel_floor := chosen.get("bounded_cut", {}).get("live_panel_floor"):
        policy["live_panel_floor"] = panel_floor
    if risk_caps := chosen.get("bounded_cut", {}).get("risk_backfill_caps"):
        policy["risk_backfill_caps"] = risk_caps
    if chosen.get("bounded_cut", {}).get("first_cut_only_spend_margin"):
        policy["first_cut_only_spend_margin"] = True
    if chosen.get("first_row_limit_compared") or (
        previous.get("first_row_limit_qualified") and chosen.get("bounded_cut", {}).get("first_row_cut_fraction_max")
    ):
        policy["first_row_limit_qualified"] = True
        if chosen.get("first_row_limit_compared"):
            policy["first_row_limit_qualified_to"] = chosen["cuts"][0]["row_cut_fraction"]
        elif "first_row_limit_qualified_to" in previous:
            policy["first_row_limit_qualified_to"] = previous["first_row_limit_qualified_to"]
    if "budget_carry_changed_cycle" in previous:
        policy["budget_carry_changed_cycle"] = previous["budget_carry_changed_cycle"]
    if chosen["budget_carry"] != previous.get("budget_carry", False):
        policy.update(failures=[], wins=1, budget_carry_changed_cycle=state["cycle"] + 1)
    if carry_trial and trial_rejection.is_file():
        policy["budget_carry_failed_live"] = state["live_weights"]
    elif "budget_carry_failed_live" in previous:
        policy["budget_carry_failed_live"] = previous["budget_carry_failed_live"]
    if chosen["defrost_ratio"] != DEFROST:
        policy["defrost_ratio"] = chosen["defrost_ratio"]
    if "defrost_ratio_changed_cycle" in previous:
        policy["defrost_ratio_changed_cycle"] = previous["defrost_ratio_changed_cycle"]
    previous_defrost = previous.get("defrost_ratio", DEFROST)
    if chosen["defrost_ratio"] != previous_defrost:
        policy.update(failures=[], wins=1, defrost_ratio_changed_cycle=state["cycle"] + 1)
    if rejected_defrost is None and defrost_trial and trial_rejection.is_file():
        rejected_defrost = trial["defrost_ratio"]
    if rejected_defrost is not None:
        policy["lower_defrost_failed_live"] = state["live_weights"]
        policy["lower_defrost_failed_ratio"] = rejected_defrost
    elif "lower_defrost_failed_live" in previous:
        policy["lower_defrost_failed_live"] = previous["lower_defrost_failed_live"]
        if "lower_defrost_failed_ratio" in previous:
            policy["lower_defrost_failed_ratio"] = previous["lower_defrost_failed_ratio"]
    if split_trial and trial_rejection.is_file():
        policy["split_cadence_failed_live"] = state["live_weights"]
    elif "split_cadence_failed_live" in previous:
        policy["split_cadence_failed_live"] = previous["split_cadence_failed_live"]
    if profile_trial and trial_rejection.is_file():
        incumbent = trial["incumbent"]
        policy["early_profile_failed"] = {"method": incumbent["method"], "cadence": incumbent.get("cut_cadence", CADENCE),
                                          "live_weights": state["live_weights"]}
    elif "early_profile_failed" in previous:
        policy["early_profile_failed"] = previous["early_profile_failed"]
    if "recovery_profile_changed_cycle" in previous:
        policy["recovery_profile_changed_cycle"] = previous["recovery_profile_changed_cycle"]
    if (chosen["recovery_profile"], chosen["gradient_cap"]) != (
        settings["recovery_profile"], settings.get("bounded_grad_clip")
    ):
        policy.update(failures=[], wins=1, recovery_profile_changed_cycle=state["cycle"]+1)
    if plan.get("pace_driven"):
        failed_cycle = (state["cycle"] + 1 if trial and trial_rejection.is_file()
                        else previous.get("pace_trial_failed_cycle"))
        if failed_cycle is not None:
            policy["pace_trial_failed_cycle"] = failed_cycle
    if sustained_result is not None:
        from pruning_sustained import published_sustained_policy

        policy["sustained"] = published_sustained_policy(sustained_result)
    dose_retry = None if sustained else qualified_dose_retry(state, policy, chosen, plan)
    if dose_retry is not None:
        policy["dose_retry"] = dose_retry
    entire_cycle = work / "compute_start.json"
    return publish(root, work, state, settings, compute, entire_cycle if entire_cycle.exists() else clock,
                   recent(root, state["cycle"]), plan, chosen, policy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read accepted quality and calendar throughput through the campaign cutoff")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--status", metavar="CAMPAIGN_ROOT", type=Path)
    output.add_argument("--save-cutoff", metavar="CAMPAIGN_ROOT", type=Path)
    parser.add_argument("--cutoff-at", type=float, help="Freeze at this Unix timestamp")
    args = parser.parse_args()
    if args.save_cutoff is not None:
        if args.cutoff_at is not None and not math.isfinite(args.cutoff_at):
            parser.error("--cutoff-at requires a finite Unix timestamp")
        print(save_cutoff_report(args.save_cutoff, time.time(), args.cutoff_at))
    else:
        print(json.dumps(campaign_status(args.status, time.time()), indent=2))
