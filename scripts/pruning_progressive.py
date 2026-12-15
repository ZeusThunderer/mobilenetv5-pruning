"""One signed moving-mask trajectory per stage, with a linear fixed-mask tail."""

import errno
import hashlib
import math
import os
import shutil
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import cache
from itertools import pairwise
from pathlib import Path

from fast_pruning import (
    ControllerReload,
    QualityStop,
    compression,
    controller_reload_requested,
    record,
    train,
    verify_control_anchor,
)
from pruning_campaign import (
    ResourceUnavailable,
    TrialTimeLimit,
    check_resources,
    complete_metric_lines,
    validate_training_inputs,
)
from pruning_compute import (
    CHECKPOINT_GRACE_SECONDS,
    DeadlineReached,
    charged_since,
    meter_stamp,
)
from pruning_pilot import checkpoint_masks, complete_checkpoint, holdout
from pruning_progress import ACTIVE_ARM, ActiveArm
from pruning_progressive_dose import (
    BranchPages,
    CandidateDoseVerification,
    dose_files,
    file_identities,
    verify_rejected_dose,
)
from pruning_sustained import AVERAGED_QUALITY_STOP, committed_before, recipe_digest
from pruning_sustained import read_receipt as read

from sparsify.oscache import drop_page_cache
from sparsify.pruning.stage2_costs import MSFA_LAYERS
from sparsify.train.branch_cache import (
    promote_prefetched_branch_files,
    reclaim_superseded_branch_files,
    resident_branch_hint,
)
from sparsify.train.checkpoint_format import FINAL_SAFETY_TOP1, PROTECTED_WIDE_CUTS
from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import (
    RAW_LOSS_LIMIT,
    RECOVERY_DECISION,
    RECOVERY_INTERVAL,
    RecoveryGate,
    recovery_window_passes,
)

CUT_INTERVAL, RETURN_OFFSET, PROTECTION_TICKS = 132, 69, 8
STAGE2_OPEN_OFFSETS = (CUT_INTERVAL,)
STAGE2_EXPANDED_OFFSETS = (CUT_INTERVAL, 2 * CUT_INTERVAL)
COMPACT_CUTS = 8
SHORT_CUTS = 4
COMPACT_WIDTHS = (SHORT_CUTS, COMPACT_CUTS)
OPENING_ONLY_CUTS = 1
STAGE3_PAIRED_CUTS = 2
EXTENDED_STAGE3_CUTS = PROTECTED_WIDE_CUTS[-1]
STAGE3_COMPACT_WIDTHS = (SHORT_CUTS, *PROTECTED_WIDE_CUTS)
STAGE3_WIDTHS = (OPENING_ONLY_CUTS, STAGE3_PAIRED_CUTS, *STAGE3_COMPACT_WIDTHS)
STAGE3_NEXT_WIDTH = dict(pairwise(STAGE3_WIDTHS))
STAGE3_WIDTH_RESERVES = {width: previous for previous, width in STAGE3_NEXT_WIDTH.items()}
RECOVERY_WIDTHS = STAGE3_WIDTHS
PROTECTED_CUT_GROUPS = ("stem", "classifier")
PROTECTED_PRUNING_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "prune_keep_classifier.yaml"
STAGE3_PRUNING_CONFIG = PROTECTED_PRUNING_CONFIG.with_name("prune_stage3.yaml")
FINAL_CONFIG = STAGE3_PRUNING_CONFIG.with_name("prune_final.yaml")
STAGE2_PREFIX = "blocks.2."
STAGE3_PREFIX = "blocks.3."
COMPACT_RESCUE_BASE_CE = .631
COMPACT_RESCUE_PARENT_CE_SLACK = .00025
RETURN_RATIO = .30
SIGNED_BUDGET = .05
RISK_CAP = 3.200899072908214e-05
SIGNED_MARGIN = .00436584
LAYER_CUT_FRACTION = .12
LAYER_CAPPED_CADENCE = "batch_layer_capped_cadence"
CAPPED_RECOVERY_ACCUMULATION = 2
CAPPED_RECOVERY_ACCEPTANCE = "progressive_layer_capped_cadence_recovery_pair"
FOUR_CUT_RECOVERY_ACCEPTANCE = "progressive_batch128_four_cut_incumbent_recovery_pair"
GIB = 2**30
MOVING_CHECKPOINT_BYTES = 5 * GIB
FIXED_CHECKPOINT_BYTES = math.ceil(3.862 * GIB)
# The full model and mask verification read about 1.65 GiB on MobileNetV5.
BUFFERED_CHECKPOINT_SCAN_BYTES = 2 * GIB
# The writer commits the next generation before rotating the previous one.
MIN_FREE = 12 * GIB
MIN_FREE_FIXED = 2 * FIXED_CHECKPOINT_BYTES + 7 * GIB // 4
WIDENED_MIN_FREE = MOVING_CHECKPOINT_BYTES + MIN_FREE_FIXED + FIXED_CHECKPOINT_BYTES
CALIBRATION_SECONDS = 600
LEGACY_CHECKPOINT_EVERY = 1000
HISTORICAL_CHECKPOINT_INTERVALS = (1250, 1750)
# The last periodic save follows the final return for both 15- and 30-cut stages.
CHECKPOINT_EVERY = 2000
COMMIT = "progressive_acceptance_commit.json"
PAIRED_CE_WORK = "paired_ce"
SKIPPED_CONTROL = {"passed": False, "skipped": True, "reason": "The moving arm did not pass the absolute gate"}
SKIPPED_STAGE2_CONTROL = {"passed": False, "skipped": True, "reason": "The moving arm retained too few Stage 2 removals"}
QUALITY_STOP_V1 = "Progressive pruning exhausted its registered attempts. The accepted checkpoint is retained."
QUALITY_STOP_V2 = "Progressive pruning v2 exhausted its registered attempts. The accepted checkpoint is retained."
QUALITY_STOP_V3 = "Progressive pruning after headroom recovery exhausted its registered attempts."
QUALITY_STOP_V4 = "Progressive pruning at the lower learning rate exhausted its registered attempts."
PROGRESSIVE_WORK = {1: "progressive", 2: "progressive_v2", 3: "progressive_v3", 4: "progressive_v4", 5: "final_v1"}
PROGRESSIVE_STOPS = {1: QUALITY_STOP_V1, 2: QUALITY_STOP_V2, 3: QUALITY_STOP_V3, 4: QUALITY_STOP_V4}


class Stage2MaskScopeError(ValueError):
    """The stage 2 candidate left a mask that cannot qualify for acceptance."""


def protected_pruning_policy(record):
    fields = ("pruning_config", "exclude_groups", "training_crop_scale")
    policy = {key: record[key] for key in fields if key in record}
    scope = record.get("stage3_only")
    configs = {str(PROTECTED_PRUNING_CONFIG)}
    if scope is True:
        configs.add(str(STAGE3_PRUNING_CONFIG))
        if record.get("final_v1") and record.get("live_msfa_cut_fraction") == .05:
            configs.add(str(FINAL_CONFIG))
    if (("stage3_only" in record and (scope is not True or not policy))
            or ("training_crop_scale" in record and scope is not True)
            or policy and (policy.get("pruning_config") not in configs
                           or policy.get("exclude_groups") != list(PROTECTED_CUT_GROUPS))):
        raise ValueError("The progressive pruning exclusions differ from the protected recipe")
    if scope is True:
        policy["stage3_only"] = True
    return policy


def continued_pruning_policy(previous):
    policy = protected_pruning_policy(previous)
    if policy.get("stage3_only") is True:
        policy["pruning_config"] = str(STAGE3_PRUNING_CONFIG)
    return policy


@cache
def pruning_slot_inventory():
    import torch

    from sparsify.models.mnv5 import build_model
    from sparsify.models.params import prunable

    with torch.device("meta"):
        slots = prunable(build_model(pretrained=False, grad_checkpointing=False))
    return tuple((item.name, item.group) for item in slots)


@cache
def protected_pruning_slots(stage3_only=False, *, stage2_live=False):
    prefixes = (STAGE2_PREFIX, STAGE3_PREFIX) if stage2_live else (STAGE3_PREFIX,)
    return {name: index for index, (name, group) in enumerate(pruning_slot_inventory())
            if group in PROTECTED_CUT_GROUPS or stage3_only and not name.startswith(prefixes)}


def verify_headroom_request(root, state, request, deadline):
    from pruning_progressive_headroom import lower_lr_evidence, verify_headroom

    evidence = verify_headroom(root, state, deadline)
    if (request.get("warm_anchor"), request.get("headroom_sha256")) != (evidence["checkpoint"], evidence["receipt_sha256"]):
        raise ValueError("The progressive registration differs from the verified headroom checkpoint")
    if "initial_target" in evidence and request.get("initial_target", request.get("stage", {}).get("target")) != evidence["initial_target"]:
        raise ValueError("The progressive registration differs from the qualified headroom dose")
    if request.get("version") == 4 or request.get("work") == PROGRESSIVE_WORK[4]:
        retry = lower_lr_evidence(root, state, deadline, evidence)
        stage = request.get("stage")
        lr = request.get("initial_lr") if stage is None else stage.get("lr")
        if (request.get("lower_lr_sha256"), lr) != (retry["sha256"], retry["lr"]):
            raise ValueError("The lower learning rate differs from the verified failed warm pair")
        if stage is not None:
            expected = Stage(int(Path(evidence["checkpoint"]).name.removeprefix("step_")), 15,
                             evidence.get("initial_target", 25344), lr=retry["lr"])
            if stage != asdict(expected):
                raise ValueError("The lower-rate stage differs from the verified warm source and dose")
        evidence = {**evidence, "lower_lr_sha256": retry["sha256"], "initial_lr": retry["lr"]}
    return evidence


def headroom_registration(root, state, settings, deadline):
    """Build a new request without changing the existing accepted cursor or trials."""
    previous = settings["progressive_pruning"]
    work = root / f"cycle_{state['cycle']+1:03d}"
    stop = read(root / "status.json")
    if (previous.get("version") != 2 or stop["state"] != "quality_stop" or stop["reason"] != QUALITY_STOP_V2
            or deadline <= time.time() or any((work / name).exists() for name in ("accepted.json", COMMIT))):
        raise ValueError("A fresh headroom registration requires a terminal v2 rejection with no pending acceptance")
    from pruning_progressive_headroom import verify_headroom

    evidence = verify_headroom(root, state, deadline)
    return {**previous, "version": 3, "initial_cycle": state["cycle"], "initial_checkpoint": state["checkpoint"],
            "warm_anchor": evidence["checkpoint"], "headroom_sha256": evidence["receipt_sha256"],
            "initial_target": evidence.get("initial_target", 25344), "candidate_first": True}


@dataclass(frozen=True)
class Stage:
    start: int
    cuts: int
    target: int
    lr: float = 7.5e-6
    floor_lr: float = 1.9e-6

    @property
    def interval(self):
        return CUT_INTERVAL

    @property
    def targets(self):
        return [self.target] * self.cuts

    @property
    def ratio(self):
        return RETURN_RATIO

    @property
    def nominal_net(self):
        return sum(n - round(self.ratio * n) for n in self.targets)

    @property
    def minimum_net(self):
        return math.ceil(.98 * self.nominal_net)

    @property
    def cut_steps(self):
        return [self.start + n * self.interval for n in range(self.cuts)]

    @property
    def return_steps(self):
        return [cut + RETURN_OFFSET for cut in self.cut_steps]

    @property
    def fixed(self):
        if self.cuts in RECOVERY_WIDTHS or self.cuts == 10:
            final_return = (self.cuts - 1) * self.interval + RETURN_OFFSET
            return self.start + (final_return // RECOVERY_INTERVAL + 1) * RECOVERY_INTERVAL
        return self.start + 2000 * (self.cuts // 15)

    @property
    def average_from(self):
        if self.cuts in RECOVERY_WIDTHS or self.cuts == 10:
            return self.fixed
        return self.fixed + RECOVERY_INTERVAL

    @property
    def end(self):
        if self.cuts in RECOVERY_WIDTHS or self.cuts == 10:
            return self.fixed + 3 * RECOVERY_INTERVAL
        return self.fixed + 1250

    @property
    def window(self):
        return holdout_window(self.end)

    @property
    def control_key(self):
        return control_key_at(self, self.end)


@dataclass(frozen=True)
class TenCutStage(Stage):
    """Keep legacy stages and their serialized identities unchanged."""

    counts: list[int] | None = None
    return_fraction: float = RETURN_RATIO

    def __post_init__(self):
        if (self.cuts != 10 or self.return_fraction not in (.25, RETURN_RATIO)
                or len(self.targets) != 10 or self.targets[0] != self.target
                or any(type(n) is not int or n <= 0 for n in self.targets)):
            raise ValueError("Invalid ten-cut cadence targets or return fraction")

    @property
    def interval(self):
        return 102

    @property
    def targets(self):
        return super().targets if self.counts is None else self.counts

    @property
    def ratio(self):
        return self.return_fraction


@dataclass(frozen=True)
class BudgetStage(Stage):
    """Reserve room for live slots that exhaust signed wdw before reaching the count cap."""

    minimum_fill_percent: int = 85

    def __post_init__(self):
        if (self.cuts != 8 or type(self.target) is not int or self.target <= 0
                or type(self.minimum_fill_percent) is not int or self.minimum_fill_percent != 85):
            raise ValueError("Invalid signed-budget stage")

    @property
    def minimum_net(self):
        return (self.minimum_fill_percent * self.nominal_net + 99) // 100


def stage_from_record(record):
    if "minimum_fill_percent" in record:
        return BudgetStage(**record)
    return (TenCutStage if record["cuts"] == 10 else Stage)(**record)


def holdout_window(end):
    return list(range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))


def recovery_ceiling(stage, plan):
    return stage.end + (2 * RECOVERY_INTERVAL if plan.get("continuous_compact_recovery") is True else 0)


def recovery_steps(stage, plan):
    return range(stage.window[0], recovery_ceiling(stage, plan) + 1, RECOVERY_INTERVAL)


def receipt_endpoint(stage, receipt):
    return receipt.get("endpoint", receipt.get("infeasible_at", stage.end))


def control_key_at(stage, end, *, training_seed=None, grad_accum_steps=None, recovery_schedule=None, training_crop_scale=None):
    schedule = (stage.start, end, stage.lr, stage.floor_lr)
    if training_seed is not None:
        schedule = (*schedule, training_seed)
    if grad_accum_steps is not None:
        schedule = (*schedule, ("grad_accum_steps", grad_accum_steps))
    if recovery_schedule is not None:
        schedule = (*schedule, ("recovery_schedule", recovery_schedule))
    if training_crop_scale is not None:
        schedule = (*schedule, ("training_crop_scale", training_crop_scale))
    return recipe_digest(schedule)[:10]


def comparison_control_key(plan, stage, end):
    recovery_schedule = None
    if plan.get("bind_control_schedule") is True:
        recovery_schedule = (stage.fixed, stage.average_from, stage.window[0], recovery_ceiling(stage, plan))
    if plan.get("control_strict_window_only") is True:
        recovery_schedule = (stage.fixed, stage.average_from, stage.window[0], recovery_ceiling(stage, plan),
                             holdout_window(end)[0], plan["early_control_holdout_every"])
    if "protected_width_fallback_sha256" in plan:
        recovery_schedule = (recovery_schedule, "protected_width_fallback", plan["protected_width_fallback_sha256"])
    return control_key_at(stage, end, training_seed=plan.get("training_seed"), grad_accum_steps=plan.get("grad_accum_steps"),
                          recovery_schedule=recovery_schedule, training_crop_scale=plan.get("training_crop_scale"))


def retry_stage(stage, control_passed, *, candidate_first=False):
    if control_passed or candidate_first:
        return replace(stage, target=stage.target // 2)
    return replace(stage, lr=stage.lr / 2, floor_lr=stage.floor_lr / 2)


def reserve_stage(stage, plan, control_passed):
    if "cadence_policy" in plan:
        return stage_from_record(plan["cadence_policy"]["reserve"]["stage"])
    cuts = plan.get("incumbent_cuts")
    target = plan.get("incumbent_target")
    lr = plan.get("incumbent_lr", stage.lr)
    if plan.get("stage2_second_cut") is True and cuts is None and not stage2_dose_reserve(plan):
        if (stage.cuts not in STAGE3_WIDTHS[1:] or target is not None or "incumbent_lr" in plan
                or plan.get("shared_reserve_calibration") is not True or plan.get("candidate_first") is not True):
            raise ValueError("The stage 2 comparison requires a same-dose stage 3 reserve")
        return stage
    if "incumbent_lr" in plan and (cuts is not None or target is None or type(lr) not in (int, float) or lr != 2 * stage.lr):
        raise ValueError("The lower-rate trial needs the accepted reserve learning rate")
    if cuts is not None:
        if plan.get("stage3_width_growth") is True:
            short = STAGE3_WIDTH_RESERVES.get(stage.cuts)
            if short is None:
                raise ValueError("Invalid protected cut schedule for the registered incumbent")
        else:
            short = SHORT_CUTS if plan.get("compact_width_growth") is True else 15
            if stage.cuts != 2 * short:
                raise ValueError("The registered incumbent must match the preceding cut schedule")
        if type(cuts) is not int or cuts != short or target is not None or not plan.get("candidate_first"):
            raise ValueError("The registered incumbent must match the preceding cut schedule")
        return replace(stage, cuts=cuts)
    if target is None:
        return retry_stage(stage, control_passed, candidate_first=plan.get("candidate_first", False))
    if type(target) is not int or not 1 < target < stage.target or not plan.get("candidate_first"):
        raise ValueError("The registered incumbent must be smaller than the dose under comparison")
    return replace(stage, target=target, lr=lr)


def growth_target(target, ceiling, *, interpolate=False):
    proposed = target + target // 8
    if ceiling is None or proposed < ceiling:
        return proposed
    if interpolate and target < ceiling:
        increment = (ceiling - target) // 2
        if increment >= math.ceil(target / 20):
            return target + increment
    return target


def effective_dose_ceiling(previous):
    """Retire a ceiling already surpassed by a qualified compact stage."""
    stage = previous.get("stage", {})
    ceiling = previous.get("dose_ceiling")
    if ceiling is not None and stage.get("cuts") in RECOVERY_WIDTHS and stage["target"] > ceiling:
        return None
    return ceiling


def dose_pace_review_after(state):
    review = state.get("deadline_policy", {}).get("progressive", {}).get("dose_pace_review_after")
    if review is None:
        return None
    if type(review) is not int or not state["cycle"] <= review <= state["cycle"] + 4:
        raise ValueError("Invalid compact dose pace review cycle")
    return review if review > state["cycle"] else None


def registered_pace_review(state, plan=None):
    prior = state.get("deadline_policy", {}).get("progressive", {}).get("stage", {})
    if prior.get("cuts") in (OPENING_ONLY_CUTS, STAGE3_PAIRED_CUTS) and (plan is None or "dose_pace_review_after" not in plan):
        return None
    return dose_pace_review_after(state)


def next_stage(previous, start, *, version, grow_dose=False, grow_wide=False, grow_compact=False, interpolate_dose=False):
    prior = Stage(**previous["stage"])
    if version == 1:
        return replace(prior, start=start, cuts=30)
    if "signed_repair_net" in previous:
        net = previous["signed_repair_net"]
        if (previous.get("stage3_only") is not True or prior.cuts != OPENING_ONLY_CUTS
                or type(net) is not int or not 0 < net < prior.nominal_net):
            raise ValueError("The signed-repair continuation lacks its verified effective dose")
        return replace(prior, start=start, target=round(net / (1 - RETURN_RATIO)))
    if prior.cuts in RECOVERY_WIDTHS:
        cut_limit = previous.get("cut_ceiling")
        if (grow_compact and version in (3, 4) and prior.cuts == SHORT_CUTS and prior.lr == prior.floor_lr
                and previous["attempt"] == 0 and previous.get("quality_streak", 0) >= 2
                and (cut_limit is None or COMPACT_CUTS < cut_limit)):
            return replace(prior, start=start, cuts=COMPACT_CUTS)
        increase = grow_dose and previous["attempt"] == 0 and previous.get("quality_streak", 0) >= 1
        ceiling = effective_dose_ceiling(previous)
        target = growth_target(prior.target, ceiling, interpolate=interpolate_dose) if increase else prior.target
        return replace(prior, start=start, target=target)
    if previous["attempt"] == 1:
        return replace(prior, start=start, cuts=prior.cuts if previous.get("retained_wide_dose") else 15)
    streak = previous.get("quality_streak", 0)
    ceiling = previous.get("cut_ceiling")
    cuts = 30 if streak >= 2 and (ceiling is None or 30 < ceiling) else prior.cuts
    target = prior.target
    wide_headroom = grow_wide and previous.get("wide_dose_growth") is True and prior.cuts == cuts == 30 and streak >= 2
    if grow_dose and (streak == 1 and cuts == 15 or wide_headroom):
        target = growth_target(target, previous.get("dose_ceiling"), interpolate=interpolate_dose)
    return replace(prior, start=start, cuts=cuts, target=target)


def stage3_width_challenger(state, *, measured_pair=False, max_width=STAGE3_PAIRED_CUTS, allow_scope_reserve=False):
    previous = state.get("deadline_policy", {}).get("progressive", {})
    ordinary_streak = state.get("reason") == "progressive_paired_holdout" and previous.get("quality_streak", 0) >= 2
    scope_reserve = (allow_scope_reserve and measured_pair and previous.get("attempt") == 1
                     and previous.get("scope_reserve_rejection_sha256") is not None)
    if (previous.get("stage3_only") is not True or not (ordinary_streak or measured_pair)
            or previous.get("attempt") != 0 and not scope_reserve
            or "signed_repair_net" in previous or previous.get("grad_accum_steps", 1) != 1
            or width_review_after(state) is not None):
        return None
    stage = Stage(**previous["stage"])
    ceiling = previous.get("cut_ceiling")
    width = STAGE3_NEXT_WIDTH.get(stage.cuts)
    if (width is None or width > max_width or stage.lr != stage.floor_lr
            or width == EXTENDED_STAGE3_CUTS and not measured_pair
            or previous.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION
            or ceiling is not None and ceiling <= width):
        return None
    return replace(stage, start=state["step"], cuts=width)


def stage2_second_cut_stage(state):
    previous = state.get("deadline_policy", {}).get("progressive", {})
    scoped_recovery = previous.get("stage2_second_cut") is True and state.get("reason") == "progressive_fixed_mask_tail"
    if (previous.get("stage3_only") is not True
            or previous.get("attempt") != 0 and previous.get("stage2_second_cut") is not True
            or state.get("reason") != "progressive_paired_holdout" and not scoped_recovery or previous.get("grad_accum_steps", 1) != 1
            or previous.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION
            or previous.get("live_stage2_cut_fraction") != .18
            or previous.get("stage2_second_cut") is False and previous.get("quality_streak", 0) < 2):
        return None
    stage = Stage(**previous["stage"])
    if stage.cuts not in STAGE3_WIDTHS[1:] or stage.lr != stage.floor_lr or state["net_removed"] < stage.minimum_net:
        return None
    return replace(stage, start=state["step"])


def stage2_offsets(plan, attempt=0):
    if plan.get("stage2_second_cut") is not True:
        return ()
    offsets = tuple(plan.get("stage2_live_offsets", STAGE2_OPEN_OFFSETS))
    if "cadence_policy" in plan and attempt == 1:
        return tuple(plan["cadence_policy"].get("reserve", {}).get("offsets", ()))
    if attempt == 0 or attempt == 1 and same_scope_reserve(plan):
        return offsets
    if attempt == 1:
        return tuple(plan.get("stage2_reserve_offsets", ()))
    return ()


def stage2_arm_attempt(plan, name):
    if plan.get("stage2_second_cut") is True:
        prefix = f"fast_c{plan['cycle']:03d}_{plan['work']}_candidate_"
        for attempt in (0, 1):
            if name == f"{prefix}{attempt}":
                return attempt
    return None


def stage2_arm_offsets(plan, name):
    attempt = stage2_arm_attempt(plan, name)
    return () if attempt is None else stage2_offsets(plan, attempt)


def stage2_max_count(plan, attempt):
    if attempt is None or not stage2_offsets(plan, attempt):
        return None
    key = "stage2_reserve_max_count" if attempt == 1 and plan.get("stage3_fixed_stage2_dose") is True else "live_stage2_max_count"
    return plan.get(key)


def stage2_second_cut_arm(plan, name):
    return bool(stage2_arm_offsets(plan, name))


def stage2_width_reserve(plan):
    return plan.get("stage3_width_growth") is True and plan.get("incumbent_cuts") in (STAGE3_PAIRED_CUTS, *COMPACT_WIDTHS)


def stage2_dose_reserve(plan):
    return "stage3_dose_predecessor_sha256" in plan and "incumbent_target" in plan


def same_scope_reserve(plan):
    return stage2_width_reserve(plan) or stage2_dose_reserve(plan)


def stage2_second_cut_result(plan, state, attempt):
    if plan.get("stage2_second_cut") is True:
        return bool(stage2_offsets(plan, attempt))
    if "stage2_second_cut" in state.get("deadline_policy", {}).get("progressive", {}):
        return False
    return None


def measured_rejection(opening):
    if opening is None:
        return False
    candidate = opening["candidate"]
    control = opening.get("control", {})
    return bool(candidate.get("signed_shortfall") or candidate.get("checkpoint")
                and (not candidate["passed"] or control.get("checkpoint") or control == SKIPPED_STAGE2_CONTROL))


def width_review_after(state):
    review = state.get("deadline_policy", {}).get("progressive", {}).get("stage3_width_review_after")
    if review is None:
        return None
    if type(review) is not int or not state["cycle"] <= review <= state["cycle"] + 3:
        raise ValueError("Invalid protected width review cycle")
    return review if review > state["cycle"] else None


def next_width_review(plan, state, attempt, opening):
    if (plan.get("defer_unmeasured_width_retry") is True or stage2_dose_reserve(plan)) and attempt == 1 and not measured_rejection(opening):
        return state["cycle"] + 4
    review = width_review_after(state)
    return review if review is not None and review > state["cycle"] + 1 else None


def capped_pair_has_headroom(plan, state, stage, decision):
    window, paired = decision["candidate"]["window"], decision["paired"]
    floor = plan["min_top1"]
    return ([row["step"] for row in window] == [row["step"] for row in paired] == stage.window
            and all(row["passed"] and row["ce_gap"] <= .0025 and row["top1_gap"] >= -.0015 for row in paired)
            and all(row["evaluator"] == DETERMINISTIC_HOLDOUT and floor + .0005 <= row["top1"] <= 1
                    and 0 < row["loss"] <= plan["max_loss"] and 0 < row["t"] <= state["accepted_at"] for row in window))


def compact_bracket_digest(plan, opening, decision):
    """Record a measured upper miss and a same-schedule passing half-dose reserve."""
    stage = Stage(**plan["stage"])
    if (stage.cuts not in COMPACT_WIDTHS or stage.lr != stage.floor_lr or not plan.get("candidate_first")
            or plan["source"] != plan["parent"] or "incumbent_target" in plan or "incumbent_cuts" in plan
            or opening["passed"] or opening["control"] != SKIPPED_CONTROL or not decision["passed"]):
        return None
    reserve = reserve_stage(stage, plan, False)
    original_digest = recipe_digest(plan)
    candidate = opening["candidate"]
    window = candidate.get("window", [])
    paired = decision["paired"]
    primary_end, reserve_end = stage.end, reserve.end
    if plan.get("continuous_compact_recovery") is True:
        primary_end = recovery_ceiling(stage, plan)
        reserve_end = decision.get("endpoint")
        accepted = decision["candidate"]
        if (opening.get("endpoint") != primary_end or candidate.get("endpoint") != primary_end
                or "infeasible_at" in candidate or type(reserve_end) is not int
                or reserve_end not in range(reserve.end, recovery_ceiling(reserve, plan) + 1, RECOVERY_INTERVAL)
                or accepted.get("endpoint") != reserve_end or decision["control"].get("endpoint") != reserve_end
                or [row["step"] for row in accepted.get("window", [])] != holdout_window(reserve_end)):
            return None
    if (candidate["passed"] or not candidate.get("checkpoint") or opening["stage"] != asdict(stage)
            or opening["plan_sha256"] != original_digest or min(opening["net"], opening["mask_net"]) < stage.minimum_net
            or decision["stage"] != asdict(reserve) or decision["plan_sha256"] != original_digest
            or [row["step"] for row in window] != holdout_window(primary_end)
            or [row["step"] for row in paired] != holdout_window(reserve_end)
            or not all(row["passed"] and row["ce_gap"] <= .0025 for row in paired)):
        return None
    floor = plan["min_top1"]
    if (not all(row.get("evaluator") == DETERMINISTIC_HOLDOUT and 0 < row["t"] < plan["deadline"]
                and 0 < row["loss"] <= plan["max_loss"] and floor - .0015 <= row["top1"] <= 1 for row in window)
            or sum(row["top1"] < floor for row in window) != 1
            or max(row["loss"] for row in window) - min(row["loss"] for row in window) > .003):
        return None
    return recipe_digest((original_digest, opening, decision))


def dose_ceiling(plan, state, attempt, opening=None, *, legacy=False):
    previous = state.get("deadline_policy", {}).get("progressive", {})
    ceiling = previous.get("dose_ceiling") if legacy else effective_dose_ceiling(previous)
    if "slower_stage3_dose_sha256" in plan:
        rejected = previous["stage"]["target"]
        return rejected if ceiling is None else min(ceiling, rejected)
    witnessed_reserve = ("incumbent_from_cycle" in plan or plan.get("wide_dose_growth") is True
                         or stage2_dose_reserve(plan)
                         or plan.get("interpolated_dose") is True or "incumbent_lr" in plan
                         or not legacy and "previous_comparison_sha256" in plan
                         or not legacy and plan.get("stage", {}).get("cuts") in RECOVERY_WIDTHS)
    if attempt == 1 and "incumbent_target" in plan and (not witnessed_reserve or measured_rejection(opening)):
        return min(ceiling, plan["stage"]["target"]) if ceiling is not None else plan["stage"]["target"]
    return ceiling


def retains_wide_reserve(plan, attempt):
    return attempt == 1 and plan.get("wide_dose_growth") is True and "incumbent_target" in plan


def cut_ceiling(plan, state, attempt, opening=None):
    previous = state.get("deadline_policy", {}).get("progressive", {}).get("cut_ceiling")
    if "slower_stage3_width_sha256" in plan:
        width = STAGE3_NEXT_WIDTH[plan["stage"]["cuts"]]
        return width if previous is None else min(previous, width)
    if attempt == 1 and "incumbent_cuts" in plan and measured_rejection(opening):
        return plan["stage"]["cuts"] if previous is None else min(previous, plan["stage"]["cuts"])
    return previous


def quality_streak(plan, state, result, attempt):
    """Require headroom in two accepted windows before doubling the number of cuts."""
    if plan.get("four_cut_dose_probe") is True:
        # A new dose must survive an ordinary repeat before its streak can grow it again.
        return 0
    candidate, paired = result["candidate"]["window"], result["paired"]
    if (attempt != 0 or len(candidate) != 3 or len(paired) != 3
            or max(row["ce_gap"] for row in paired) > .0025):
        return 0
    floor = plan["min_top1"]
    top1 = sorted(row["top1"] for row in candidate)
    if plan.get("continuous_compact_recovery") and plan["stage"]["cuts"] == SHORT_CUTS:
        if top1[0] < floor or top1[1] < floor + .0005 or min(row["top1_gap"] for row in paired) < -.0015:
            return 0
    elif top1[0] < floor + .001:
        return 0
    previous = {} if "headroom_sha256" in plan else state.get("deadline_policy", {}).get("progressive", {})
    if plan.get("stage3_width_growth") is True:
        return 0
    if plan.get("wide_dose_growth") is True and (previous.get("wide_dose_growth") is not True or any(
        plan["stage"][field] != previous.get("stage", {}).get(field) for field in ("cuts", "target")
    )):
        return 1
    return min(2, 1 + previous.get("quality_streak", 0))


def launch_authorized(state, settings, stop, deadline, *, root=None):
    request = settings.get("progressive_pruning")
    if not isinstance(request, dict) or type(request.get("version")) is not int or request["version"] not in PROGRESSIVE_WORK:
        return False
    version = request["version"]
    if version == 5:
        from pruning_final import launch_authorized as final_authorized

        return final_authorized(root, state, settings, stop, deadline)
    previous_stop = AVERAGED_QUALITY_STOP if version == 1 else PROGRESSIVE_STOPS[version - 1]
    if (not isinstance(state, dict) or deadline is None or time.time() >= deadline
            or stop["state"] != "quality_stop"):
        return False
    current_stop = PROGRESSIVE_STOPS[version] if version != 1 else None
    if root is not None and current_stop is not None and stop["reason"] == current_stop:
        from pruning_progressive_ce import can_reopen_reserve
        from pruning_progressive_compact_challenger import (
            CHALLENGER_REASONS,
            RESULT,
            WARM_ATTEMPT,
            passed_challenger,
            stage3_pair_resumable,
            warm_pair_admitted,
        )
        from pruning_progressive_rescue import can_reopen, can_reopen_late_reserve

        work = root / f"cycle_{state['cycle'] + 1:03d}" / PROGRESSIVE_WORK[version]
        registered = work / "progressive_plan.json"
        original = read(registered) if version >= 3 and registered.is_file() else None
        matching_registration = original is not None and original.get("registration_sha256") == recipe_digest(request)
        if matching_registration and any(passed_challenger(work, deadline, attempt=name) for name in CHALLENGER_REASONS):
            return True
        if matching_registration and stage3_pair_resumable(work, deadline):
            return True
        if matching_registration and warm_pair_admitted(work, deadline):
            return not (work / WARM_ATTEMPT / RESULT).is_file()
        if (can_reopen(work, state, deadline) or can_reopen_reserve(work, state, deadline)
                or version >= 3 and can_reopen(work, state, deadline, attempt=0)):
            return True
        if matching_registration:
            from pruning_progressive_opening import can_open
            from pruning_progressive_protected_fallback import (
                can_reopen_protected_fallback,
            )
            from pruning_progressive_reanchor import can_reanchor
            from pruning_progressive_rescue_batch import can_reopen_batch
            from pruning_progressive_rescue_ema import can_reopen_ema

            return (can_reopen_late_reserve(root, work, state, original, deadline)
                    or can_reopen_ema(root, work, state, original, deadline)
                    or can_reopen_batch(root, work, state, original, deadline)
                    or can_open(root, work, state, original, deadline)
                    or original.get("stage3_only") is True
                    and can_reopen_protected_fallback(work, state, original, deadline,
                                                      enabled=settings.get("progressive_protected_width_fallback") is True)
                    or original.get("stage3_only") is not True and can_reanchor(root, work, state, original, deadline))
        return False
    if (stop["reason"] != previous_stop
            or (request.get("initial_cycle"), request.get("initial_checkpoint")) != (state.get("cycle"), state.get("checkpoint"))):
        return False
    if version >= 3:
        if root is None:
            return False
        verify_headroom_request(root, state, request, deadline)
    return True


def stage_budget_seconds(stage):
    # Allow for two children at half a second per update, plus their setup and cleanup.
    return stage.end - stage.start + 480 + CHECKPOINT_GRACE_SECONDS


def can_register_four_cut_tail(plan, state):
    prior = state.get("deadline_policy", {}).get("progressive", {})
    return (plan.get("work") in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4])
            and plan.get("candidate_first") is True and plan.get("continuous_compact_recovery") is True
            and plan.get("continue_feasible_window") is True and plan.get("decision_holdout_only") is True
            and plan.get("max_layer_cut_fraction") == LAYER_CUT_FRACTION and plan.get("live_stage2_cut_fraction") == .18
            and plan.get("grad_accum_steps", 1) == 1 and plan["source"] == plan["parent"] == state["checkpoint"]
            and prior.get("registration_sha256") == plan["registration_sha256"]
            and (prior.get("four_cut_tail") is True or (state.get("reason") == FOUR_CUT_RECOVERY_ACCEPTANCE
                 and prior.get("stage", {}).get("cuts") == SHORT_CUTS and "compact_tail_sha256" in prior)))


def historical_dose_reserve(root, state, stage, registration, deadline, *, allow_recovered=False):
    """Prefer a same-rate acceptance, then the verified warm recovery for this lower-rate stage."""
    cursor = state
    recovered = None
    for cycle in range(state["cycle"] - 1, 0, -1):
        work = root / f"cycle_{cycle:03d}"
        try:
            row = read(work / "accepted.json")
            proof = row["deadline_policy"]["progressive"]
            if (row["cycle"] != cycle or row["checkpoint"] != cursor["previous_checkpoint"]
                    or row["accepted_at"] >= cursor["accepted_at"] or proof["registration_sha256"] != registration
                    or not committed_before(work, row, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
                break
            prior = Stage(**proof["stage"])
            if (row["step"] == prior.end and prior.cuts == stage.cuts and prior.lr == stage.lr and prior.floor_lr == stage.floor_lr
                    and stage.target // 2 < prior.target < stage.target):
                return replace(prior, start=stage.start), cycle
            if (allow_recovered and recovered is None and stage.cuts == prior.cuts == 15 and prior.lr == 2 * stage.lr
                    and prior.floor_lr == stage.floor_lr and 1 < prior.target < stage.target):
                retrial = lower_rate_dose_retrial(root, row, deadline)
                if retrial is not None and replace(retrial[0], start=stage.start) == stage and retrial[1] == prior:
                    recovered = replace(prior, start=stage.start), cycle
        except OSError as error:
            if error.errno == errno.ENODATA:
                raise
            break
        except (KeyError, TypeError, ValueError):
            break
        cursor = row
    return recovered


def lower_rate_dose_retrial(root, state, deadline):
    """Retry a proven larger dose after the initial warm pair accepted its smaller recovery."""
    previous = state.get("deadline_policy", {}).get("progressive", {})
    namespace = PROGRESSIVE_WORK[3]
    if (previous.get("work") != namespace or previous.get("attempt") != 1 or "rescue_sha256" not in previous
            or state.get("reason") != "progressive_fixed_mask_tail"):
        return None
    stage = Stage(**previous["stage"])
    work = root / f"cycle_{state['cycle']:03d}" / namespace
    original = read(work / "progressive_plan.json")
    if (original.get("headroom_sha256") is None or original.get("work") != namespace or original["cycle"] != state["cycle"]
            or original["source"] == original["parent"]
            or original["parent"] != state["previous_checkpoint"] or original["deadline"] != deadline
            or original["registration_sha256"] != previous["registration_sha256"]):
        return None
    primary = Stage(**original["stage"])
    recovery = read(work / "near_miss/plan.json")
    if (recovery["end"] != state["step"] or recipe_digest(recovery) != previous["rescue_sha256"]
            or reserve_stage(primary, original, False) != stage):
        return None
    earlier_work = root / f"cycle_{state['cycle'] - 1:03d}"
    earlier = read(earlier_work / "accepted.json")
    policy = earlier.get("deadline_policy", {}).get("progressive", {})
    if "stage" not in policy:
        return None
    earlier_stage = Stage(**policy["stage"])
    ceiling = previous.get("dose_ceiling")
    if (earlier["cycle"] != state["cycle"] - 1 or earlier["checkpoint"] != original["parent"]
            or earlier["step"] != earlier_stage.end
            or earlier["accepted_at"] >= state["accepted_at"] or earlier_stage.target != primary.target
            or not earlier_stage.cuts == primary.cuts == stage.cuts == 15
            or earlier_stage.lr != primary.lr or earlier_stage.floor_lr != primary.floor_lr
            or primary.lr != stage.lr or primary.floor_lr != stage.floor_lr or not 0 < stage.floor_lr < stage.lr / 2
            or stage.target >= primary.target or ceiling is not None and ceiling <= primary.target
            or not committed_before(earlier_work, earlier, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
        return None
    opening = read(work / "progressive_attempt_0.json")
    arm = opening["candidate"]
    first = primary.window[0]
    name = arm_name(root, original, "candidate_0", moving=True)
    primary_sha256 = recipe_digest(original)
    if (opening["passed"] or arm["passed"] or opening["control"] != SKIPPED_CONTROL
            or opening["plan_sha256"] != primary_sha256 or opening["stage"] != asdict(primary)
            or arm != read(work / "progressive_candidate_0.json") or arm["plan_sha256"] != primary_sha256
            or arm["stage"] != opening["stage"] or arm.get("infeasible_at") != first or arm["run"] != name):
        return None
    measured = holdout(root / name).get(first, {})
    threshold = original["min_top1"]
    if (measured.get("evaluator") != "deterministic_eager" or not threshold - .001 <= measured.get("top1", math.nan) < threshold
            or not 0 < measured.get("loss", math.nan) <= original["max_loss"]):
        return None
    return replace(primary, start=state["step"], lr=primary.lr / 2), stage


def witnessed_dose_followup(root, state, deadline):
    """Carry a witnessed dose or bracket a mild failure with the qualified reserve."""
    proof = state.get("deadline_policy", {}).get("progressive", {})
    namespace = proof.get("work")
    reason = state.get("reason")
    compact_bracket = proof.get("compact_bracket_sha256")
    capped_bracket = proof.get("max_layer_cut_fraction") == LAYER_CUT_FRACTION
    if (namespace in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]) and reason == "progressive_paired_holdout"
            and proof.get("attempt") == 1 and (compact_bracket or capped_bracket)):
        cycle = root / f"cycle_{state['cycle']:03d}"
        work = cycle / namespace
        receipts = [work / name for name in ("progressive_plan.json", "progressive_attempt_0.json", "progressive_attempt_1.json")]
        if not (cycle / "accepted.json").is_file() or not all(path.is_file() for path in receipts):
            return None
        original, opening, decision = map(read, receipts)
        accepted = Stage(**proof["stage"])
        extended_bracket = compact_bracket and original.get("continuous_compact_recovery") is True
        accepted_end = decision.get("endpoint") if extended_bracket else accepted.end
        if (original["work"] != namespace or original["cycle"] != state["cycle"] or original["deadline"] != deadline
                or original["registration_sha256"] != proof["registration_sha256"] or original["parent"] != state["previous_checkpoint"]
                or not decision["passed"] or asdict(accepted) != decision["stage"] or accepted_end != state["step"]
                or decision["plan_sha256"] != recipe_digest(original) or decision["net"] != state["net_removed"]
                or decision["candidate"]["checkpoint"] != state["checkpoint"] or recipe_digest(decision) != proof["decision_sha256"]
                or read(cycle / "accepted.json") != state
                or not committed_before(cycle, state, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
            return None
        if compact_bracket:
            if compact_bracket_digest(original, opening, decision) != compact_bracket:
                return None
            if extended_bracket and decision["candidate"]["window"][-1] != state.get("holdout"):
                return None
        else:
            from pruning_progressive_rescue import qualified_capped_dose_bracket

            if not qualified_capped_dose_bracket(root, work, state, original, opening, decision):
                return None
        target = (accepted.target + opening["stage"]["target"]) // 2
        if (ceiling := effective_dose_ceiling(proof)) is not None:
            target = min(target, ceiling - 1)
        if target < accepted.target + max(1, accepted.target // 8):
            return None
        incumbent = replace(accepted, start=state["step"])
        return replace(incumbent, target=target), incumbent
    if reason == "progressive_lower_rate_recovery_pair":
        from pruning_progressive_reanchor import accepted_lower_rate_comparison

        comparison = accepted_lower_rate_comparison(root, state, deadline)
        if comparison is None:
            return None
        accepted, failed = comparison
        # Close most of the dose gap while staying below the witnessed miss.
        target = accepted.target + 3 * (failed.target - accepted.target) // 4
        if (ceiling := proof.get("dose_ceiling")) is not None:
            target = min(target, ceiling - 1)
        if target < accepted.target + max(1, accepted.target // 8):
            return None
        incumbent = replace(accepted, start=state["step"])
        return replace(incumbent, target=target), incumbent
    if (namespace not in (PROGRESSIVE_WORK[2], PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4])
            or proof.get("attempt") != 0 or reason != "progressive_paired_holdout"):
        return None
    cycle = root / f"cycle_{state['cycle']:03d}"
    work = cycle / namespace
    path = work / "progressive_plan.json"
    if not path.is_file():
        return None
    original = read(path)
    if "incumbent_target" not in original or "previous_comparison_sha256" in original:
        return None
    repeat = "incumbent_lr" in original
    if repeat and "incumbent_from_cycle" in original:
        return None
    if not repeat and proof.get("quality_streak") != 0:
        return None
    stage = Stage(**original["stage"])
    reserve = reserve_stage(stage, original, False)
    if stage.cuts != 15:
        return None
    decision_path = work / "progressive_attempt_0.json"
    accepted_path = cycle / "accepted.json"
    if not decision_path.is_file() or not accepted_path.is_file():
        return None
    decision = read(decision_path)
    if (original.get("work") != namespace or original["cycle"] != state["cycle"]
            or original["deadline"] != deadline or original["source"] != original["parent"]
            or original["parent"] != state["previous_checkpoint"] or original["registration_sha256"] != proof["registration_sha256"]
            or asdict(stage) != proof["stage"] or stage.end != state["step"]
            or not decision["passed"] or decision["plan_sha256"] != recipe_digest(original)
            or decision["stage"] != asdict(stage) or recipe_digest(decision) != proof["decision_sha256"]
            or decision["candidate"]["checkpoint"] != state["checkpoint"] or decision["net"] != state["net_removed"]
            or read(accepted_path) != state
            or not committed_before(cycle, state, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
        return None
    start = state["step"]
    if repeat:
        return replace(stage, start=start), replace(reserve, start=start)
    earlier_work = root / f"cycle_{state['cycle'] - 1:03d}"
    earlier_path = earlier_work / "accepted.json"
    if not earlier_path.is_file():
        return None
    earlier = read(earlier_path)
    prior = earlier.get("deadline_policy", {}).get("progressive", {})
    if (earlier["cycle"] != state["cycle"] - 1 or earlier["checkpoint"] != state["previous_checkpoint"] or earlier["step"] != stage.start
            or earlier["accepted_at"] >= state["accepted_at"] or prior.get("registration_sha256") != proof["registration_sha256"]
            or prior.get("stage") is None or replace(Stage(**prior["stage"]), start=stage.start) != reserve
            or not committed_before(earlier_work, earlier, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
        return None
    return replace(reserve, start=start), None


def committed_capped_incumbent(root, state, deadline):
    """Replay the recorded decision after rotation has removed the no-cut checkpoint."""
    proof = state.get("deadline_policy", {}).get("progressive", {})
    namespace, attempt = proof.get("work"), proof.get("attempt")
    if (state.get("reason") != "progressive_paired_holdout" or namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4])
            or proof.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION or type(attempt) is not int or attempt not in (0, 1)):
        return None
    stage = Stage(**proof["stage"])
    if stage.cuts != 15:
        return None
    cycle = root / f"cycle_{state['cycle']:03d}"
    work = cycle / namespace
    plan = read(work / "progressive_plan.json")
    decision = read(work / f"progressive_attempt_{attempt}.json")
    parent = state["previous_checkpoint"]
    opening = Stage(**plan["stage"])
    expected = reserve_stage(opening, plan, False) if attempt == 1 else opening
    if (stage != expected or stage.end != state["step"] or plan["source"] != parent or plan["parent"] != parent
            or plan["cycle"] != state["cycle"] or plan["deadline"] != deadline or plan.get("candidate_first") is not True
            or any(plan.get(key) != proof.get(key) for key in ("work", "registration_sha256", "max_layer_cut_fraction",
                                                             "live_stage2_cut_fraction", "training_seed", "grad_accum_steps"))
            or not decision["passed"] or not decision["candidate"]["passed"] or decision["stage"] != asdict(stage)
            or decision["plan_sha256"] != recipe_digest(plan) or recipe_digest(decision) != proof["decision_sha256"]
            or decision["candidate"]["checkpoint"] != state["checkpoint"] or decision["net"] != state["net_removed"]
            or min(decision["net"], decision["mask_net"]) < stage.minimum_net
            or not capped_pair_has_headroom(plan, state, stage, decision)
            or decision["candidate"]["window"][-1] != state["holdout"] or read(cycle / "accepted.json") != state
            or not committed_before(cycle, state, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
        return None
    return stage, plan


def repeated_dose_followup(root, state, deadline, *, quality=None):
    """Grow a repeated 15-cut incumbent after two consecutive well-qualified pairs."""
    try:
        measured = committed_capped_incumbent(root, state, deadline)
        if measured is None:
            return None
        stage, plan = measured
        if quality is not None and quality != (plan["min_top1"], plan["max_loss"], plan["total"]):
            return None
        proof = state["deadline_policy"]["progressive"]
        incumbent = replace(stage, start=state["step"])
        version = 3 if proof["work"] == PROGRESSIVE_WORK[3] else 4
        ceiling = effective_dose_ceiling(proof)
        if (type(ceiling) is not int or ceiling <= stage.target
                or next_stage(proof, incumbent.start, version=version, grow_dose=True, interpolate_dose=True) != incumbent):
            return None
        target = growth_target(stage.target, ceiling, interpolate=True)
        if target <= stage.target:
            return None
        prior_cycle = state["cycle"] - 1
        prior = read(root / f"cycle_{prior_cycle:03d}" / "accepted.json")
        if (prior["cycle"] != prior_cycle or prior["checkpoint"] != state["previous_checkpoint"]
                or prior["step"] != stage.start or not 0 < prior["accepted_at"] < state["accepted_at"]
                or prior["live_weights"] - state["live_weights"] != state["net_removed"]):
            return None
        measured_prior = committed_capped_incumbent(root, prior, deadline)
        if measured_prior is None:
            return None
        prior_stage, prior_plan = measured_prior
        if (replace(prior_stage, start=stage.start) != stage or any(
            plan.get(key) != prior_plan.get(key) for key in ("work", "registration_sha256", "live_stage2_cut_fraction",
                                                            "training_seed", "grad_accum_steps", "max_loss", "min_top1", "total")
        )):
            return None
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None
    return replace(incumbent, target=target), incumbent


def accepted_dose_followup(root, state, deadline, *, quality=None):
    return witnessed_dose_followup(root, state, deadline) or repeated_dose_followup(root, state, deadline, quality=quality)


def control_source_holdout(plan, stage):
    source = Path(plan["source"])
    if (plan["source"] != plan["parent"] and "rewarm_sha256" not in plan) or source.name != f"step_{stage.start:08d}":
        return None
    run = source.parents[1]
    try:
        if complete_checkpoint(run, stage.start).resolve() != source:
            return None
        row = holdout(run, through_step=stage.start).get(stage.start)
    except (FileNotFoundError, RuntimeError):
        return None
    # The cadence parent has already passed its three-check mean loss gate.
    # This identity check applies the separate individual loss bound.
    limit = RAW_LOSS_LIMIT if "cadence_policy" in plan else plan["max_loss"]
    if (row is not None and row.get("evaluator") == DETERMINISTIC_HOLDOUT and 0 < row.get("t", math.inf) < plan["deadline"]
            and plan["min_top1"] <= row.get("top1", math.nan) <= 1
            and 0 < row.get("loss", math.nan) <= limit):
        return row
    return None


def reused_control_holdout(plan, stage):
    if "control_source_holdout_sha256" not in plan:
        return False
    source = control_source_holdout(plan, stage)
    if source is None or recipe_digest(source) != plan["control_source_holdout_sha256"]:
        raise ValueError("The no-cut control lost its accepted initial holdout")
    return True


def compact_rescue_parent_ce(plan, state):
    row = state.get("holdout")
    if (plan.get("four_cut_tail") is not True or plan.get("control_source_holdout_sha256") is None
            or plan["source"] != plan["parent"] or plan["source"] != state.get("checkpoint")
            or not isinstance(row, dict) or row.get("step") != state.get("step")
            or row.get("evaluator") != DETERMINISTIC_HOLDOUT
            or not 0 < row.get("t", math.nan) < min(state.get("accepted_at", 0.), plan["deadline"])
            or not plan["min_top1"] <= row.get("top1", math.nan) <= 1.
            or not 0 < row.get("loss", math.nan) <= plan["max_loss"]
            or plan["control_source_holdout_sha256"] != recipe_digest(row)):
        return None
    limit = min(plan["max_loss"], row["loss"] + COMPACT_RESCUE_PARENT_CE_SLACK)
    return limit if limit > COMPACT_RESCUE_BASE_CE else None


def compact_rescue_ce_limit(plan, state):
    if "compact_rescue_max_ce" not in plan:
        return min(plan["max_loss"], COMPACT_RESCUE_BASE_CE)
    limit = compact_rescue_parent_ce(plan, state)
    if (limit is None or plan["compact_rescue_max_ce"] != limit
            or not reused_control_holdout(plan, Stage(**plan["stage"]))):
        raise ValueError("The compact rescue CE differs from its accepted parent holdout")
    return limit


def moving_opening_digest(plan, stage):
    inputs = (plan["cycle"], plan["parent"], plan["source"], asdict(stage), plan["control_source_holdout_sha256"],
              plan.get("live_stage2_cut_fraction"))
    if "max_layer_cut_fraction" in plan:
        inputs = (*inputs, ("max_layer_cut_fraction", plan["max_layer_cut_fraction"]))
    return recipe_digest(inputs)


def skips_moving_opening_holdout(plan, stage):
    witness = plan.get("skip_moving_opening_sha256")
    return (witness is not None and "control_source_holdout_sha256" in plan and witness == moving_opening_digest(plan, stage)
            and reused_control_holdout(plan, stage))


def accepted_capped_recovery(root, state, proof, deadline):
    """Recover the paired qualification across compatible cycles run by an older controller."""
    registration, namespace = proof["registration_sha256"], proof.get("work")
    while (proof.get("max_layer_cut_fraction") == LAYER_CUT_FRACTION
           and proof.get("registration_sha256") == registration and proof.get("work") == namespace):
        if state.get("reason") == CAPPED_RECOVERY_ACCEPTANCE and proof.get("cadence_tail_sha256"):
            return True
        cycle = state["cycle"] - 1
        if cycle < 1 or not state.get("previous_checkpoint"):
            return False
        work = root / f"cycle_{cycle:03d}"
        try:
            parent = read(work / "accepted.json")
            if (parent["cycle"] != cycle or parent["checkpoint"] != state["previous_checkpoint"]
                    or not 0 < parent["accepted_at"] < state["accepted_at"]
                    or not committed_before(work, parent, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
                return False
            proof = parent["deadline_policy"]["progressive"]
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            return False
        state = parent
    return False


def registered_plan(root, work, state, settings, compute):
    request = settings["progressive_pruning"]
    version = request.get("version")
    if (type(version) is not int or version not in PROGRESSIVE_WORK or settings["mode"] != "moving" or compute.deadline is None
            or state["cycle"] < request["initial_cycle"]):
        raise ValueError("Progressive pruning needs its registered parent and calendar deadline")
    candidate_first = request.get("candidate_first", False)
    if type(candidate_first) is not bool or version >= 3 and not candidate_first:
        raise ValueError("Progressive candidate-first scheduling requires a boolean")
    parent, start = Path(state["checkpoint"]), state["step"]
    path = work / "progressive_plan.json"
    existing = read(path) if path.is_file() else None
    headroom = incumbent_target = incumbent_cuts = incumbent_from_cycle = incumbent_lr = previous_comparison = None
    previous = None
    pruning_policy = {}
    stage2_fraction = layer_fraction = fixed_recovery_accumulation = None
    width_deferred = False
    compact_width_growth = False
    stage3_width_growth = False
    slower_stage3_width = None
    stage3_dose_predecessor = slower_stage3_dose = None
    stage3_dose_bracket = False
    stage3_sixty_percent_dose = False
    stage3_fixed_stage2_dose = False
    use_stage2_scope_reserve = False
    live_stage2_max_count = stage2_reserve_max_count = None
    stage3_predecessor = None
    stage2_second_cut = False
    stage2_inherited = ()
    stage2_scope_predecessor = None
    interpolated_dose = False
    four_cut_dose_probe = False
    slower_dose_probe = None
    pace_review = None
    wide_dose_growth = version != 1 and candidate_first and (existing is None or existing.get("wide_dose_growth") is True)
    if state["cycle"] == request["initial_cycle"]:
        if str(parent) != request["initial_checkpoint"]:
            raise ValueError("The progressive pilot lost its original accepted parent")
        source = Path(request["warm_anchor"])
        start = int(source.name.removeprefix("step_"))
        if version >= 3:
            headroom = verify_headroom_request(root, state, request, compute.deadline)
        target = 50688 if version == 1 else request.get("initial_target", 25344)
        if type(target) is not int or target < 2:
            raise ValueError("The progressive pilot requires a target of at least two weights per cut")
        stage = Stage(start, 15, target)
        if version == 4:
            stage = replace(stage, lr=headroom["initial_lr"])
    else:
        previous = state.get("deadline_policy", {}).get("progressive")
        if not previous or previous["registration_sha256"] != recipe_digest(request):
            raise ValueError("Progressive continuation lacks its accepted predecessor")
        pruning_policy = continued_pruning_policy(previous)
        protected_widths = STAGE3_WIDTHS if pruning_policy.get("stage3_only") else (SHORT_CUTS,)
        if (pruning_policy and (version < 3 or previous["stage"]["cuts"] not in protected_widths)
                or previous["stage"]["cuts"] == EXTENDED_STAGE3_CUTS and pruning_policy.get("stage3_only") is not True):
            raise ValueError("Protected pruning requires its accepted cut schedule")
        stage2_fraction = previous.get("live_stage2_cut_fraction")
        if stage2_fraction is not None and (version < 3 or not candidate_first or stage2_fraction != .18):
            raise ValueError("Unregistered progressive stage 2 allocation")
        layer_fraction = previous.get("max_layer_cut_fraction")
        if layer_fraction is not None and (version < 3 or not candidate_first or layer_fraction != LAYER_CUT_FRACTION):
            raise ValueError("Unregistered progressive layer cut limit")
        if existing is None or "fixed_recovery_grad_accum_steps" in existing:
            fixed_recovery_accumulation = previous.get("fixed_recovery_grad_accum_steps")
            if fixed_recovery_accumulation is None and accepted_capped_recovery(root, state, previous, compute.deadline):
                fixed_recovery_accumulation = CAPPED_RECOVERY_ACCUMULATION
            if fixed_recovery_accumulation is not None and (
                type(fixed_recovery_accumulation) is not int or fixed_recovery_accumulation != CAPPED_RECOVERY_ACCUMULATION
                or layer_fraction != LAYER_CUT_FRACTION or not candidate_first or version < 3
            ):
                raise ValueError("Unregistered progressive fixed-mask recovery accumulation")
        quality = settings["min_top1"], settings["max_loss"], settings["prunable_weights"]
        fallback = None
        if version >= 3 and candidate_first and (existing is None or "dose_pace_review_after" in existing):
            pace_review = registered_pace_review(state, existing)
        if (not pruning_policy and pace_review is None and version >= 3 and candidate_first
                and (existing is None or "slower_dose_probe_sha256" in existing)):
            from pruning_progressive_compact_dose import slower_compact_probe_fallback

            if (fallback := slower_compact_probe_fallback(root, state, compute.deadline, quality=quality)) is not None:
                slower_dose_probe, pace_review = recipe_digest(state), state["cycle"] + 4
        grow_dose = pace_review is None and candidate_first and (existing is None or "incumbent_target" in existing)
        grow_compact = (not pruning_policy and pace_review is None and candidate_first
                        and (existing is None or existing.get("compact_width_growth") is True))
        interpolate = existing is None or existing.get("interpolated_dose") is True
        offer_stage2 = (settings.get("progressive_stage2_second_cut") is True if existing is None
                        else existing.get("stage2_second_cut") is True)
        if pruning_policy.get("stage3_only") is True and previous["stage"]["cuts"] in STAGE3_COMPACT_WIDTHS:
            from pruning_progressive_stage3 import (
                slower_dose_reserve,
                slower_width_reserve,
            )

            if (existing is None or "slower_stage3_width_sha256" in existing) and (
                narrower := slower_width_reserve(root, state, compute.deadline, quality=quality)
            ) is not None:
                fallback, slower_stage3_width = narrower
            if fallback is None and (existing is None or "slower_stage3_dose_sha256" in existing) and (
                lower := slower_dose_reserve(root, state, compute.deadline, quality=quality)
            ) is not None:
                fallback, slower_stage3_dose = lower
            if fallback is not None:
                stage2_second_cut = offer_stage2 and previous.get("stage2_second_cut") is True
        if version in (3, 4) and candidate_first and pace_review is None and offer_stage2 and fallback is None:
            scope_trial = stage2_second_cut_stage(state)
            if scope_trial is not None and (existing is not None or (
                compute.remaining_seconds > 2 * stage_budget_seconds(scope_trial)
                and shutil.disk_usage(root).free >= WIDENED_MIN_FREE
            )):
                fallback = scope_trial
                stage2_second_cut = True
        prior_cuts = previous["stage"]["cuts"]
        same_scope = stage2_second_cut is (previous.get("stage2_second_cut") is True)
        offer_scope_reserve = (previous.get("attempt") == 1 and "scope_reserve_rejection_sha256" in previous
                               and (settings.get("progressive_stage3_use_scope_reserve") is True if existing is None
                                    else existing.get("use_stage2_scope_reserve") is True))
        offer_sixty_percent = (settings.get("progressive_stage3_sixty_percent_dose") is True if existing is None
                               else existing.get("stage3_sixty_percent_dose") is True)
        offer_fixed_stage2 = (settings.get("progressive_stage3_fixed_stage2_dose") is True if existing is None
                              else existing.get("stage3_fixed_stage2_dose") is True)
        max_width = STAGE3_PAIRED_CUTS
        if existing is not None and existing.get("stage3_width_growth") is True:
            max_width = existing["stage"]["cuts"]
        elif settings.get("progressive_stage3_thirteen_cut") is True:
            max_width = EXTENDED_STAGE3_CUTS
        elif settings.get("progressive_stage3_eight_cut") is True:
            max_width = COMPACT_CUTS
        elif settings.get("progressive_stage3_four_cut") is True:
            max_width = SHORT_CUTS
        if (version in (3, 4) and candidate_first and pace_review is None
                and slower_stage3_width is None and slower_stage3_dose is None and same_scope and (
                existing is None or existing.get("stage3_width_growth") is True
        )):
            wider = stage3_width_challenger(state)
            witness = None
            measured = stage3_width_challenger(state, measured_pair=True, max_width=max_width,
                                                allow_scope_reserve=offer_scope_reserve)
            if wider is None and measured is not None and (existing is None or "stage3_paired_predecessor_sha256" in existing):
                from pruning_progressive_stage3 import accepted_width_pair

                witness = accepted_width_pair(root, state, compute.deadline, quality=quality, prior_cuts=prior_cuts,
                                              allow_scope_reserve=offer_scope_reserve)
                if witness is not None:
                    wider = measured
            if (wider is not None and wider.cuts == EXTENDED_STAGE3_CUTS and existing is None
                    and settings.get("progressive_stage3_observed_dose") is True):
                from pruning_progressive_stage3 import stage3_dose_probe

                increase = stage3_dose_probe(root, state, compute.deadline, quality=quality,
                                             sixty_percent=offer_sixty_percent, allow_scope_reserve=offer_scope_reserve,
                                             fixed_stage2=offer_fixed_stage2)
                if increase is not None and 5 * increase[0].target >= 7 * wider.target:
                    # A measured 40% dose increase adds no recovery steps.
                    wider = None
            if wider is not None and (existing is not None or (
                compute.remaining_seconds > 2 * stage_budget_seconds(wider)
                and shutil.disk_usage(root).free >= WIDENED_MIN_FREE
            )):
                stage3_width_growth = True
                stage3_predecessor = witness
                use_stage2_scope_reserve = offer_scope_reserve
                fallback = wider
        if stage2_second_cut:
            stage2_inherited = stage2_offsets(previous)
            live_stage2_max_count = previous.get("live_stage2_max_count")
        offer_scope = (settings.get("progressive_stage2_expand_scope") is True if existing is None
                       else "stage2_scope_predecessor_sha256" in existing)
        protected_growth = (version in (3, 4) and candidate_first and pace_review is None
                            and stage2_second_cut and same_scope and not stage3_width_growth
                            and slower_stage3_width is None and slower_stage3_dose is None and width_review_after(state) is None)
        scope_proposal = None
        if protected_growth and offer_scope and stage2_inherited == STAGE2_OPEN_OFFSETS:
            from pruning_progressive_stage3 import stage2_scope_probe

            proposal = stage2_scope_probe(root, state, compute.deadline, quality=quality)
            if proposal is not None and (existing is not None or (
                compute.remaining_seconds > 2 * stage_budget_seconds(proposal[0])
                and shutil.disk_usage(root).free >= WIDENED_MIN_FREE
            )):
                scope_proposal = proposal
        offer_dose = (settings.get("progressive_stage3_observed_dose") is True if existing is None
                      else "stage3_dose_predecessor_sha256" in existing)
        scope_has_priority = scope_proposal is not None and scope_proposal[2]
        if protected_growth and offer_dose and (not scope_has_priority or offer_sixty_percent):
            from pruning_progressive_stage3 import stage3_dose_probe

            bracket = (settings.get("progressive_stage3_bracket_dose") is True if existing is None
                       else existing.get("stage3_dose_bracket") is True)
            proposal = stage3_dose_probe(root, state, compute.deadline, quality=quality, bracket=bracket,
                                         sixty_percent=offer_sixty_percent, allow_scope_reserve=offer_scope_reserve,
                                         fixed_stage2=offer_fixed_stage2)
            sixty_percent_selected = proposal is not None and 5 * proposal[0].target >= 8 * proposal[1].target
            if proposal is not None and (not scope_has_priority or sixty_percent_selected) and (existing is not None or (
                compute.remaining_seconds > 2 * stage_budget_seconds(proposal[0])
                and shutil.disk_usage(root).free >= WIDENED_MIN_FREE
            )):
                fallback, reserve, stage3_dose_predecessor = proposal
                stage3_dose_bracket = bracket
                stage3_sixty_percent_dose = sixty_percent_selected
                use_stage2_scope_reserve = offer_scope_reserve
                incumbent_target = reserve.target
                if offer_fixed_stage2:
                    from sparsify.pruning.reconstruction import stage2_cut_limit

                    stage3_fixed_stage2_dose = True
                    stage2_reserve_max_count = live_stage2_max_count
                    live_stage2_max_count = stage2_cut_limit(reserve.target, stage2_fraction, stage2_reserve_max_count)
        if scope_proposal is not None and stage3_dose_predecessor is None:
            fallback, stage2_scope_predecessor, _ = scope_proposal
        source, stage = parent, fallback or next_stage(
            previous, start, version=version, grow_dose=grow_dose, grow_wide=wide_dose_growth,
            grow_compact=grow_compact, interpolate_dose=interpolate,
        )
        followup = None
        if (not pruning_policy and pace_review is None and version != 1 and candidate_first
                and (existing is None or "previous_comparison_sha256" in existing)):
            if existing is None or existing.get("four_cut_dose_probe") is not True:
                followup = accepted_dose_followup(root, state, compute.deadline, quality=quality)
            if followup is None and (existing is None or existing.get("four_cut_dose_probe") is True):
                from pruning_progressive_compact_dose import (
                    repeated_compact_dose_followup,
                )

                followup = repeated_compact_dose_followup(root, state, compute.deadline, quality=quality)
                four_cut_dose_probe = followup is not None
            if followup is not None and existing is None:
                proposed, reserve = followup
                needs_reserve_time = (state.get("reason") == "progressive_lower_rate_recovery_pair"
                                      or previous.get("max_layer_cut_fraction") == LAYER_CUT_FRACTION
                                      and not previous.get("compact_bracket_sha256")
                                      and reserve is not None and proposed.target > reserve.target)
                if needs_reserve_time and compute.remaining_seconds <= 3 * stage_budget_seconds(proposed) / 2:
                    # The wider dose and the incumbent share the same control and opening gradient pass.
                    followup = None
                    four_cut_dose_probe = False
        retrial = None
        if (not pruning_policy and pace_review is None and followup is None and version == 3 and candidate_first
                and (existing is None or "incumbent_lr" in existing and "incumbent_from_cycle" not in existing)
                and (existing is None or "previous_comparison_sha256" not in existing)):
            retrial = lower_rate_dose_retrial(root, state, compute.deadline)
        if followup is not None:
            stage, incumbent = followup
            previous_comparison = recipe_digest(state)
            if incumbent is not None:
                incumbent_target = incumbent.target
                if incumbent.lr != stage.lr:
                    incumbent_lr = incumbent.lr
        elif retrial is not None:
            stage, incumbent = retrial
            incumbent_target, incumbent_lr = incumbent.target, incumbent.lr
        elif stage.target > previous["stage"]["target"] and stage3_dose_predecessor is None:
            incumbent_target = previous["stage"]["target"]
            interpolated_dose = stage.target < growth_target(incumbent_target, None)
        if version != 1 and candidate_first and stage.cuts > previous["stage"]["cuts"]:
            compact_width_growth = stage.cuts == COMPACT_CUTS and not stage3_width_growth
            if stage3_width_growth:
                incumbent_cuts = previous["stage"]["cuts"]
            elif existing is None:
                width_deferred = (compute.remaining_seconds <= stage_budget_seconds(stage) + (2 * RECOVERY_INTERVAL if compact_width_growth else 0)
                                  or shutil.disk_usage(root).free < WIDENED_MIN_FREE)
            else:
                width_deferred = existing.get("width_deferred") is True
            if width_deferred:
                stage = replace(stage, cuts=previous["stage"]["cuts"])
            elif existing is None or "incumbent_cuts" in existing:
                incumbent_cuts = previous["stage"]["cuts"]
        if (version != 1 and candidate_first and stage.cuts == 15 and incumbent_target is None
                and (existing is None or "incumbent_from_cycle" in existing)):
            allow_recovered = (version == 3 and previous_comparison is None and stage2_fraction is None
                               and (existing is None or "incumbent_lr" in existing))
            inherited = historical_dose_reserve(root, state, stage, previous["registration_sha256"], compute.deadline,
                                                allow_recovered=allow_recovered)
            if inherited is not None:
                incumbent, incumbent_from_cycle = inherited
                incumbent_target = incumbent.target
                if incumbent.lr != stage.lr:
                    incumbent_lr = incumbent.lr
    base = {"registration_sha256": recipe_digest(request), "parent": str(parent), "source": str(source),
            "cycle": state["cycle"] + 1, "deadline": compute.deadline, "stage": asdict(stage),
            "total": settings["prunable_weights"], "max_loss": settings["max_loss"], "min_top1": settings["min_top1"]}
    if previous is not None and "training_seed" in previous and (existing is None or "training_seed" in existing):
        seed = previous["training_seed"]
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("The accepted predecessor has an invalid training seed")
        base["training_seed"] = seed
    if previous is not None and "grad_accum_steps" in previous and (existing is None or "grad_accum_steps" in existing):
        accumulation = previous["grad_accum_steps"]
        if type(accumulation) is not int or accumulation < 1:
            raise ValueError("The accepted predecessor has an invalid gradient accumulation count")
        base["grad_accum_steps"] = accumulation
    if candidate_first:
        base["candidate_first"] = True
    base.update(pruning_policy)
    if pruning_policy and (existing is None or existing.get("retire_expired_collector") is True):
        base["retire_expired_collector"] = True
    if stage2_fraction is not None:
        base["live_stage2_cut_fraction"] = stage2_fraction
    if layer_fraction is not None:
        base["max_layer_cut_fraction"] = layer_fraction
    if fixed_recovery_accumulation is not None:
        base["fixed_recovery_grad_accum_steps"] = fixed_recovery_accumulation
    if wide_dose_growth and stage.cuts == 30:
        base["wide_dose_growth"] = True
    if compact_width_growth:
        base["compact_width_growth"] = True
    if stage3_width_growth:
        base["stage3_width_growth"] = True
        if existing is None or existing.get("defer_unmeasured_width_retry") is True:
            base["defer_unmeasured_width_retry"] = True
    if slower_stage3_width is not None:
        base["slower_stage3_width_sha256"] = slower_stage3_width
    if stage3_predecessor is not None:
        base["stage3_paired_predecessor_sha256"] = stage3_predecessor
    if stage3_dose_predecessor is not None:
        base["stage3_dose_predecessor_sha256"] = stage3_dose_predecessor
    if stage3_dose_bracket:
        base["stage3_dose_bracket"] = True
    if stage3_sixty_percent_dose:
        base["stage3_sixty_percent_dose"] = True
    if stage3_fixed_stage2_dose:
        base["stage3_fixed_stage2_dose"] = True
    if use_stage2_scope_reserve:
        base["use_stage2_scope_reserve"] = True
    if slower_stage3_dose is not None:
        base["slower_stage3_dose_sha256"] = slower_stage3_dose
    if stage2_second_cut:
        base["stage2_second_cut"] = True
        if live_stage2_max_count is not None:
            base["live_stage2_max_count"] = live_stage2_max_count
        if stage2_reserve_max_count is not None:
            base["stage2_reserve_max_count"] = stage2_reserve_max_count
        precheck = (settings.get("progressive_stage2_control_precheck") is True if existing is None
                    else existing.get("stage2_control_precheck") is True)
        if precheck:
            base["stage2_control_precheck"] = True
        if stage3_dose_predecessor is None:
            base["shared_reserve_calibration"] = True
    if stage2_scope_predecessor is not None:
        base["stage2_scope_predecessor_sha256"] = stage2_scope_predecessor
    if stage2_scope_predecessor is not None or stage2_inherited == STAGE2_EXPANDED_OFFSETS:
        base["stage2_live_offsets"] = list(STAGE2_EXPANDED_OFFSETS)
        early_mask = (settings.get("progressive_stage2_early_mask_guard") is True if existing is None
                      else existing.get("stage2_early_mask_guard") is True)
        if early_mask:
            base["stage2_early_mask_guard"] = True
        if not stage3_width_growth and stage3_dose_predecessor is None:
            base["stage2_reserve_offsets"] = list(STAGE2_OPEN_OFFSETS)
    if interpolated_dose:
        base["interpolated_dose"] = True
    if four_cut_dose_probe:
        base["four_cut_dose_probe"] = True
    if slower_dose_probe is not None:
        base["slower_dose_probe_sha256"] = slower_dose_probe
    if pace_review is not None:
        base["dose_pace_review_after"] = pace_review
    if headroom is not None:
        base["headroom_sha256"] = headroom["receipt_sha256"]
        if version == 4:
            base["lower_lr_sha256"] = headroom["lower_lr_sha256"]
    if incumbent_target is not None:
        base["incumbent_target"] = incumbent_target
    compact_reserve = (version in (3, 4) and candidate_first and source == parent
                       and stage.cuts in RECOVERY_WIDTHS and stage.target >= 4)
    if (stage3_dose_predecessor is not None
            or not stage2_second_cut and (incumbent_target is not None or compact_reserve and incumbent_cuts is None)) and (
            existing is None or existing.get("joint_reserve_calibration") is True):
        base["joint_reserve_calibration"] = True
    if (compact_reserve and stage.lr == stage.floor_lr
            and (existing is None or existing.get("continuous_compact_recovery") is True)):
        base["continuous_compact_recovery"] = True
    if incumbent_lr is not None:
        base["incumbent_lr"] = incumbent_lr
    if previous_comparison is not None:
        base["previous_comparison_sha256"] = previous_comparison
    if incumbent_cuts is not None:
        base["incumbent_cuts"] = incumbent_cuts
        if existing is None or existing.get("shared_reserve_calibration") is True:
            base["shared_reserve_calibration"] = True
        if compact_width_growth and (existing is None or existing.get("bind_control_schedule") is True):
            base["bind_control_schedule"] = True
    if incumbent_from_cycle is not None:
        base["incumbent_from_cycle"] = incumbent_from_cycle
    if width_deferred:
        base["width_deferred"] = True
    if version != 1:
        base["work"] = PROGRESSIVE_WORK[version]
        if candidate_first:
            for key in ("stop_infeasible", "decision_holdout_only"):
                if existing is None or existing.get(key) is True:
                    base[key] = True
            if (base.get("continuous_compact_recovery") is True and base.get("stop_infeasible") is True
                    and (existing is None or existing.get("continue_feasible_window") is True)):
                base["continue_feasible_window"] = True
            if base.get("decision_holdout_only") and (existing is None or "control_source_holdout_sha256" in existing):
                source_holdout = control_source_holdout(base, stage)
                if source_holdout is not None and source_holdout == state.get("holdout"):
                    base["control_source_holdout_sha256"] = recipe_digest(source_holdout)
            if (existing is None or existing.get("four_cut_tail") is True) and can_register_four_cut_tail(base, state):
                base["four_cut_tail"] = True
                if ((existing is None or "compact_rescue_max_ce" in existing)
                        and (limit := compact_rescue_parent_ce(base, state)) is not None):
                    base["compact_rescue_max_ce"] = limit
            short_stage3 = stage.cuts in (OPENING_ONLY_CUTS, STAGE3_PAIRED_CUTS) and base.get("continue_feasible_window") is True
            if (version in (3, 4) and source == parent and (stage.cuts in (*STAGE3_COMPACT_WIDTHS, 15) or short_stage3)
                    and "control_source_holdout_sha256" in base
                    and (existing is None or "early_control_holdout_every" in existing)):
                base["early_control_holdout_every"] = 2 * RECOVERY_INTERVAL
            if (pruning_policy and base.get("continuous_compact_recovery") is True
                    and "early_control_holdout_every" in base
                    and (existing is None or existing.get("control_strict_window_only") is True)):
                base["control_strict_window_only"] = True
            if (version in (3, 4) and previous is not None and previous["attempt"] == 0 and source == parent
                    and (stage.cuts in STAGE3_COMPACT_WIDTHS or short_stage3) and "control_source_holdout_sha256" in base
                    and stage == replace(Stage(**previous["stage"]), start=start)
                    and (existing is None or "skip_moving_opening_sha256" in existing)):
                base["skip_moving_opening_sha256"] = moving_opening_digest(base, stage)
            checkpoint_every = min(CHECKPOINT_EVERY, stage.end - stage.start)
            if existing is None:
                base["checkpoint_every"] = checkpoint_every
            elif (type(interval := existing.get("checkpoint_every")) is int
                  and interval in (*HISTORICAL_CHECKPOINT_INTERVALS, CHECKPOINT_EVERY, checkpoint_every)):
                base["checkpoint_every"] = interval
    if existing is not None:
        plan = existing
        if (any(plan.get(key) != value for key, value in base.items())
                or protected_pruning_policy(plan) != pruning_policy
                or plan.get("retire_expired_collector") is not base.get("retire_expired_collector")
                or plan.get("control_strict_window_only") is not base.get("control_strict_window_only")
                or plan.get("candidate_first", False) is not candidate_first or plan.get("work") != base.get("work")
                or plan.get("stop_infeasible", False) is not base.get("stop_infeasible", False)
                or plan.get("checkpoint_every") != base.get("checkpoint_every")
                or plan.get("live_stage2_cut_fraction") != base.get("live_stage2_cut_fraction")
                or plan.get("max_layer_cut_fraction") != base.get("max_layer_cut_fraction")
                or plan.get("fixed_recovery_grad_accum_steps") != base.get("fixed_recovery_grad_accum_steps")
                or plan.get("decision_holdout_only", False) is not base.get("decision_holdout_only", False)
                or plan.get("training_seed") != base.get("training_seed")
                or plan.get("early_control_holdout_every") != base.get("early_control_holdout_every")
                or ("early_control_holdout_every" in plan and type(plan["early_control_holdout_every"]) is not int)
                or plan.get("incumbent_target") != base.get("incumbent_target")
                or plan.get("incumbent_lr") != base.get("incumbent_lr")
                or plan.get("previous_comparison_sha256") != base.get("previous_comparison_sha256")
                or plan.get("control_source_holdout_sha256") != base.get("control_source_holdout_sha256")
                or plan.get("skip_moving_opening_sha256") != base.get("skip_moving_opening_sha256")
                or plan.get("joint_reserve_calibration") is not base.get("joint_reserve_calibration")
                or plan.get("continuous_compact_recovery") is not base.get("continuous_compact_recovery")
                or plan.get("continue_feasible_window") is not base.get("continue_feasible_window")
                or plan.get("four_cut_tail") is not base.get("four_cut_tail")
                or "compact_rescue_max_ce" in plan and ("compact_rescue_max_ce" not in base
                                                       or plan["compact_rescue_max_ce"] != base["compact_rescue_max_ce"])
                or plan.get("four_cut_dose_probe") is not base.get("four_cut_dose_probe")
                or plan.get("slower_dose_probe_sha256") != base.get("slower_dose_probe_sha256")
                or plan.get("dose_pace_review_after") != base.get("dose_pace_review_after")
                or "dose_pace_review_after" in plan and type(plan["dose_pace_review_after"]) is not int
                or plan.get("incumbent_cuts") != base.get("incumbent_cuts")
                or plan.get("compact_width_growth") is not base.get("compact_width_growth")
                or plan.get("stage3_width_growth") is not base.get("stage3_width_growth")
                or plan.get("defer_unmeasured_width_retry") is not base.get("defer_unmeasured_width_retry")
                or plan.get("slower_stage3_width_sha256") != base.get("slower_stage3_width_sha256")
                or plan.get("stage3_paired_predecessor_sha256") != base.get("stage3_paired_predecessor_sha256")
                or plan.get("stage3_dose_predecessor_sha256") != base.get("stage3_dose_predecessor_sha256")
                or plan.get("stage3_dose_bracket") is not base.get("stage3_dose_bracket")
                or plan.get("stage3_sixty_percent_dose") is not base.get("stage3_sixty_percent_dose")
                or plan.get("stage3_fixed_stage2_dose") is not base.get("stage3_fixed_stage2_dose")
                or plan.get("use_stage2_scope_reserve") is not base.get("use_stage2_scope_reserve")
                or plan.get("slower_stage3_dose_sha256") != base.get("slower_stage3_dose_sha256")
                or plan.get("stage2_second_cut") is not base.get("stage2_second_cut")
                or plan.get("stage2_control_precheck") is not base.get("stage2_control_precheck")
                or plan.get("stage2_live_offsets") != base.get("stage2_live_offsets")
                or plan.get("live_stage2_max_count") != base.get("live_stage2_max_count")
                or plan.get("stage2_reserve_max_count") != base.get("stage2_reserve_max_count")
                or plan.get("stage2_early_mask_guard") is not base.get("stage2_early_mask_guard")
                or plan.get("stage2_reserve_offsets") != base.get("stage2_reserve_offsets")
                or plan.get("stage2_scope_predecessor_sha256") != base.get("stage2_scope_predecessor_sha256")
                or plan.get("bind_control_schedule") is not base.get("bind_control_schedule")
                or plan.get("wide_dose_growth") is not base.get("wide_dose_growth")
                or plan.get("interpolated_dose") is not base.get("interpolated_dose")
                or plan.get("shared_reserve_calibration") is not base.get("shared_reserve_calibration")
                or plan.get("incumbent_from_cycle") != base.get("incumbent_from_cycle")
                or plan.get("width_deferred") is not base.get("width_deferred")
                or plan.get("headroom_sha256") != base.get("headroom_sha256")
                or plan.get("lower_lr_sha256") != base.get("lower_lr_sha256")):
            raise ValueError("The registered progressive stage changed on resume")
    else:
        if source != parent and headroom is None and verify_control_anchor(root, state, source) != start:
            raise ValueError("The warm checkpoint changed its accepted mask or lineage")
        if compute.remaining_seconds <= stage_budget_seconds(stage) + recovery_ceiling(stage, base) - stage.end:
            raise DeadlineReached("The next progressive stage cannot finish before the cutoff")
        plan = {**base, "wall_start": state["accepted_at"], "clock": meter_stamp(compute, compute.checkpoint())}
        record(path, plan)
    return plan, stage


def native_branch_cache(root):
    identity = hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:16]
    return (Path("runs/.progressive-branch-cache") / identity).resolve()


def activity(work, plan, label, action, *args, on_metric=None, resident_branch=None, watch_terminal_from=None, **kwargs):
    activity_work = work.parent if "rejected_lower_rate_sha256" in plan else work
    cache = native_branch_cache(activity_work.resolve().parents[1]) if plan.get("candidate_first") is True else None
    token = ACTIVE_ARM.set(ActiveArm(activity_work / "progressive_activity.json", plan["parent"], label,
                                    on_metric=on_metric, native_branch_cache=cache, resident_branch=resident_branch,
                                    watch_terminal_from=watch_terminal_from))
    try:
        return action(*args, **kwargs)
    finally:
        ACTIVE_ARM.reset(token)


def progressive_gate(stage, plan):
    steps = stage.end - stage.start
    return RecoveryGate(steps, plan["max_loss"], plan["min_top1"], max_steps=recovery_ceiling(stage, plan) - stage.start,
                        stop_infeasible=plan.get("stop_infeasible", False),
                        continue_feasible_window=plan.get("continue_feasible_window", False))


def control_strict_start(plan, stage, endpoint):
    if plan.get("control_strict_window_only") is True and endpoint is not None:
        return holdout_window(endpoint)[0]
    return stage.window[0]


def training_options(stage, plan, *, cut, control_end=None):
    options = {"eval_relative": True, "checkpoint_every": plan.get("checkpoint_every", LEGACY_CHECKPOINT_EVERY),
               "linear_tail_lr": (stage.fixed, stage.floor_lr),
               "train_img_size": 224, "model_drop_rate": .2, "label_smoothing": 0.,
               "recovery_weight_average_every": RECOVERY_INTERVAL, "deterministic_recovery_holdout": True}
    if plan.get("final_v1"):
        options["final_v1"] = True
    if "training_seed" in plan:
        options["training_seed"] = plan["training_seed"]
    if "grad_accum_steps" in plan:
        options["grad_accum_steps"] = plan["grad_accum_steps"]
    if "training_crop_scale" in plan:
        options["training_crop_scale"] = plan["training_crop_scale"]
    if plan.get("decision_holdout_only"):
        start = stage.window[0] if cut is not None else control_strict_start(plan, stage, control_end)
        options["deterministic_recovery_holdout_start"] = start
        if start > stage.window[0]:
            options["early_holdout_until_step"] = stage.window[0]
    if cut is not None:
        if stage.cuts == OPENING_ONLY_CUTS or plan.get("retire_expired_collector") is True:
            cut = {**cut, "retire_expired_collector": True}
        options.update(gate=progressive_gate(stage, plan), adaptive_cut_target=stage.target,
                       moving_cadence=stage.cuts, moving_defrost_ratio=stage.ratio,
                       bounded_cadence=(stage.interval, RETURN_OFFSET, 11 if stage.cuts == 10 else PROTECTION_TICKS), bounded_cut=cut,
                       bounded_minimum_net=stage.minimum_net, moving_recovery_average_offset=stage.average_from - stage.start)
        if skips_moving_opening_holdout(plan, stage):
            options["eval_at_start"] = False
    else:
        options.update(fixed_recovery_average_start=stage.average_from, skip_fixed_mask_collection=True)
        if reused_control_holdout(plan, stage):
            options["eval_at_start"] = False
        if "early_control_holdout_every" in plan:
            options["early_holdout_every"] = plan["early_control_holdout_every"]
    return options


def timed_phase(work, compute, label, seconds):
    path = work / f"{label}_clock.json"
    if not path.is_file():
        record(path, meter_stamp(compute, compute.checkpoint()))
    stamp = read(path)

    def time_left():
        remaining = compute.checkpoint()
        if remaining <= CHECKPOINT_GRACE_SECONDS:
            raise DeadlineReached("The progressive stage reached the final checkpoint window")
        used = charged_since(compute, stamp, remaining)
        if used < 0:
            raise ValueError("The progressive phase has an invalid compute clock")
        available = seconds - used
        if available <= 25:
            raise TrialTimeLimit(f"The progressive {label} allowance is exhausted")
        # Let run_script enforce the shared cutoff and use its deadline exit path.
        return available

    return time_left


def calibration(root, work, plan, stage, compute, label, *, on_metric=None):
    from pruning_bounded import prepare_pack

    crop_scale = plan.get("training_crop_scale")
    if crop_scale is not None and read(Path(plan["source"]).parents[1] / "config.json")["aug"]["scale"] != crop_scale:
        raise ValueError("The calibration source has a different training crop area")
    dose = {"target": stage.target, "budget": SIGNED_BUDGET, "risk_cap": RISK_CAP}
    remaining = timed_phase(work, compute, label, math.inf if plan.get("final_v1") else CALIBRATION_SECONDS)
    name = arm_name(root, plan, label.replace("calibration_", "candidate_", 1), moving=True)
    directory = work / label
    reused = {"calibration_opening": ("primary", "calibration_0"),
              "calibration_reanchor": ("reserve", "calibration_1"), "calibration_allocation": ("primary", "calibration_0"),
              "calibration_compact": ("primary", "calibration_0"),
              "calibration_compact_warm_low": ("warm", "calibration_compact_warm"),
              "calibration_batch_reserve": ("batch_wide", "calibration_batch_wide"),
              "calibration_batch_accumulated": ("batch_wide", "calibration_batch_wide")}.get(label)
    if label == "calibration_protected_width_fallback":
        if ("protected_width_fallback_sha256" not in plan or "reused_fallback_calibration_sha256" not in plan
                or plan.get("fallback_calibration") not in ("calibration_0", "calibration_1")):
            raise ValueError("The protected fallback requires its frozen opening pack")
        reused = "fallback", plan["fallback_calibration"]
    if reused is not None and f"reused_{reused[0]}_calibration_sha256" in plan:
        role, source = reused
        directory = (work.parent if label == "calibration_allocation" else work) / source
        pack_path = directory / "calibration.pt"
        receipt_path = pack_path.with_suffix(".json")
        if (directory.resolve() != directory or pack_path.resolve() != pack_path or receipt_path.resolve() != receipt_path
                or not pack_path.is_file() or not receipt_path.is_file()
                or recipe_digest(read(receipt_path)) != plan[f"reused_{role}_calibration_sha256"]):
            raise ValueError(f"The progressive retry requires the complete registered {role} calibration")
    elif plan.get("lower_lr_sha256"):
        # The opening selection uses the same checkpoint and training examples at either learning rate.
        warm_calibration = work.parent / PROGRESSIVE_WORK[3] / label
        if (warm_calibration / "calibration.json").is_file():
            directory = warm_calibration
    also = None
    if label == "calibration_0" and plan.get("joint_reserve_calibration"):
        reserve = reserve_stage(stage, plan, control_passed=False)
        also = work / "calibration_1", {**dose, "target": reserve.target}
    if "joint_cadence_target" in plan:
        from pruning_progressive_batch_headroom import CADENCE_ATTEMPT, CAPPED_ATTEMPT

        if label == f"calibration_{CAPPED_ATTEMPT}":
            target = plan["joint_cadence_target"]
            if type(target) is not int or not 1 < target < stage.target or stage.cuts != COMPACT_CUTS:
                raise ValueError("Joint cadence calibration requires the registered lower cut target")
            also = work / f"calibration_{CADENCE_ATTEMPT}", {**dose, "target": target}
    if label == "calibration_1" and plan.get("shared_reserve_calibration"):
        reserve_cuts = plan.get("incumbent_cuts", plan["stage"]["cuts"] if plan.get("stage2_second_cut") is True else None)
        if (stage.cuts != reserve_cuts and not plan.get("cadence_policy")) or stage.target != plan["stage"]["target"]:
            raise ValueError("Shared calibration requires the registered reserve at the same dose")
        # Reconstruction depends on the parent and signed dose, with no input for cut count.
        directory = work / "calibration_0"
    layer_options = {"max_layer_cut_fraction": plan["max_layer_cut_fraction"]} if "max_layer_cut_fraction" in plan else {}
    cadence = plan.get("cadence_policy")
    if cadence and any(cadence[key]["calibrated"] for key in ("primary", "reserve") if key in cadence):
        layer_options["calibrate_stage2_costs"] = True
    if plan.get("stage2_second_cut") is True or (label == "calibration_protected_width_fallback"
                                                and plan.get("fallback_calibration_has_stage2") is True):
        layer_options["collect_stage2_live"] = True
    pack = activity(work, plan, label, prepare_pack, root, directory, plan["source"], dose, compute, remaining,
                    block=True, curvature=True, also=also, model_drop_rate=.2, train_img_size=224, label_smoothing=0.,
                    pruning_config=Path(plan.get("pruning_config", "configs/prune_moving.yaml")), row_cut_fraction=.005,
                    first_row_cut_fraction_max=.02, emphasize_signed_strength=True, minimize_signed_spend=True,
                    signed_spend_margin=SIGNED_MARGIN, activation_residual=True, calibrated_allocation=True, on_metric=on_metric,
                    before_launch=lambda: check_resources(root, minimum_free=minimum_arm_free(
                        root, plan, stage, name, moving=True)), **layer_options)
    receipt = read(Path(pack["pack"]).with_suffix(".json"))
    if receipt["training_images"] != 8000 or receipt["training_screen"]["images"] != 1024:
        raise ValueError("Progressive calibration lacks the registered disjoint training panels")
    if "exclude_groups" in plan and pack.get("exclude_groups") != plan["exclude_groups"]:
        raise ValueError("Progressive calibration has different excluded pruning groups")
    if plan.get("stage3_only") is True and pack.get("layer_prefix") != STAGE3_PREFIX:
        raise ValueError("Progressive calibration lost the accepted stage 3 scope")
    if receipt.get("training_crop_scale") != crop_scale:
        raise ValueError("Progressive calibration used a different training crop area")
    if (fraction := plan.get("live_stage2_cut_fraction")) is not None:
        pack["live_stage2_cut_fraction"] = fraction
    if "live_msfa_cut_fraction" in plan:
        pack["live_msfa_cut_fraction"] = plan["live_msfa_cut_fraction"]
    offsets = stage2_arm_offsets(plan, name)
    if offsets:
        pack["enable_stage2_live"] = True
        maximum = stage2_max_count(plan, stage2_arm_attempt(plan, name))
        if maximum is not None:
            pack["live_stage2_max_count"] = maximum
        if len(offsets) > 1:
            pack["stage2_live_offsets"] = list(offsets)
            if plan.get("stage2_early_mask_guard") is True:
                pack["stage2_early_mask_guard"] = True
    if cadence:
        arm = cadence["primary" if label == "calibration_0" else "reserve"]
        if not arm["calibrated"]:
            pack.pop("calibrate_stage2_costs", None)
        if stage.cuts == 10:
            pack["stage2_live_offsets"] = list(offsets)
            if stage.counts is not None:
                pack["cadence_targets"] = stage.counts
            if arm["repair"]:
                pack["cadence_repair"] = True
    return {**pack, "method": "curvature", "budget_carry": True, "row_cut_fraction_max": .02, "carry_multiplier": 2.,
            "refresh_reconstruction": True, "limit_compensation": True, "project_compensation": True,
            "localize_compensation": True, "repair_recent_defrost": True, "live_activation_residual": True}


def arm_name(root, plan, label, *, moving):
    prefix = f"fast_c{plan['cycle']:03d}_progressive"
    legacy = f"{prefix}_{label}"
    if plan.get("final_v1") or plan.get("work") in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]):
        return f"fast_c{plan['cycle']:03d}_{plan['work']}_{label}"
    if plan.get("work") != "progressive_v2":
        return legacy
    current = f"{prefix}_v2_{label}"
    config = root / legacy / "config.json"
    if moving or (root / current).exists() or not config.is_file():
        return current
    inputs = read(config)
    source = inputs.get("init", {}).get("ckpt")
    cadence = inputs.get("train", {}).get("ckpt_every")
    return legacy if (source and Path(source).resolve() == Path(plan["source"]).resolve()
                      and cadence == LEGACY_CHECKPOINT_EVERY) else current


def archival_control(plan, stage, name, *, moving):
    return (not moving and plan.get("work") == "progressive_v2"
            and name == f"fast_c{plan['cycle']:03d}_progressive_control_{stage.control_key}")


def checkpoint_interval(plan, stage, name, *, moving):
    if plan.get("continuous_compact_recovery"):
        return recovery_ceiling(stage, plan) - stage.start
    if archival_control(plan, stage, name, moving=moving):
        # The archival reference used the same trajectory and saved more often.
        return LEGACY_CHECKPOINT_EVERY
    return plan.get("checkpoint_every", LEGACY_CHECKPOINT_EVERY)


def checkpoint_credit(run, limit):
    """Space reclaimed by rotation of the arm's latest complete checkpoint."""
    directory = run / "ckpt"
    if directory.resolve() != directory:
        return 0
    steps = [int(path.name.removeprefix("step_")) for path in directory.glob("step_*")
             if path.name.removeprefix("step_").isdecimal()]
    if not steps:
        return 0
    try:
        tip = complete_checkpoint(run, max(steps))
    except (FileNotFoundError, RuntimeError):
        return 0
    if tip.resolve() != tip:
        return 0
    device = run.parent.stat().st_dev
    files = [path.stat() for path in tip.iterdir() if path.is_file() and not path.is_symlink()]
    return min(limit, sum(min(info.st_size, info.st_blocks * 512) for info in files
                          if info.st_nlink == 1 and info.st_dev == device))


def minimum_arm_free(root, plan, stage, name, *, moving):
    if not plan.get("candidate_first"):
        return MIN_FREE if moving else MIN_FREE_FIXED
    credit = checkpoint_credit(root / name, MOVING_CHECKPOINT_BYTES if moving else FIXED_CHECKPOINT_BYTES)
    if not moving:
        return MIN_FREE_FIXED - credit
    control_key = comparison_control_key(plan, stage, stage.end)
    control = root / arm_name(root, plan, f"control_{control_key}", moving=False)
    if "incumbent_cuts" in plan and stage.cuts > plan["incumbent_cuts"]:
        return WIDENED_MIN_FREE - credit - checkpoint_credit(control, FIXED_CHECKPOINT_BYTES)
    try:
        complete_checkpoint(control, stage.end)
    except (FileNotFoundError, RuntimeError):
        fixed_free = MIN_FREE_FIXED - checkpoint_credit(control, FIXED_CHECKPOINT_BYTES)
        return max(MIN_FREE, MOVING_CHECKPOINT_BYTES + fixed_free) - credit
    return MIN_FREE - credit


def run_compact_control(run, work, compute, label, endpoint, allowance, launch):
    """Keep a matched control recoverable when checkpoint I/O exhausts its allowance."""
    from sparsify.train.checkpoint import clear_stale_terminal_payloads

    retry = f"{label}_io_retry"
    exhausted = work / f"{retry}_exhausted.json"
    phase = retry if (work / f"{retry}_clock.json").is_file() else label
    timeout_reason = f"Matched control {run.name} could not save step {endpoint} within its retry allowance"

    def require_saved_endpoint():
        raise ResourceUnavailable(timeout_reason)

    while True:
        # The previous worker has exited. Reclaim private writes before the next space check.
        clear_stale_terminal_payloads(run)
        # A safety stop may have landed just before a forced shutdown, without a saved checkpoint.
        metrics = run / "metrics.jsonl"
        if metrics.is_file() and any(row["kind"] == "safety_stop"
                                     for _, row in complete_metric_lines(metrics.read_bytes())):
            raise QualityStop(f"{run}: safety stop recorded")
        if exhausted.is_file():
            try:
                complete_checkpoint(run, endpoint)
            except FileNotFoundError as error:
                raise ResourceUnavailable(timeout_reason) from error
            return launch(require_saved_endpoint)
        try:
            return launch(timed_phase(work, compute, phase, allowance))
        except TrialTimeLimit:
            # The worker may have committed the exact endpoint while it was being stopped.
            try:
                complete_checkpoint(run, endpoint)
            except FileNotFoundError:
                if phase == retry:
                    record(exhausted, {"reason": timeout_reason})
                else:
                    print(f"Resuming matched control {run.name} after a local timeout", flush=True)
                    phase = retry
            else:
                # The ordinary training entry point revalidates the recipe and committed holdouts.
                return launch(require_saved_endpoint)


def signed_width_shortfall(root, plan, stage, run):
    """Qualify an expanded signed schedule's rejection before a recovery checkpoint can exist."""
    from pruning_deadline import recent_defrost_matches, verified_stage2_allocation

    from sparsify.train.hooks import STAGE2_MASK_SHORTFALL, stage2_mask_shortfall

    dose_trial = stage2_dose_reserve(plan) or "cadence_policy" in plan
    offsets = stage2_arm_offsets(plan, run)
    maximum_count = stage2_max_count(plan, stage2_arm_attempt(plan, run))
    aggregate = "live_msfa_cut_fraction" in plan
    scope_trial = len(stage2_offsets(plan)) > 1 and bool(offsets)
    width_or_dose = ((dose_trial or plan.get("stage3_width_growth") is True)
                     and run == arm_name(root, plan, "candidate_0", moving=True))
    if not (scope_trial or width_or_dose or "cadence_policy" in plan) or stage.cuts not in (*STAGE3_COMPACT_WIDTHS, 10):
        return None
    try:
        rows = [row for _, row in complete_metric_lines((root / run / "metrics.jsonl").read_bytes())]
        cuts = [row for row in rows if row["kind"] == "prune"]
        stops = [row for row in rows if row["kind"] in ("bounded_net_shortfall", STAGE2_MASK_SHORTFALL)
                 or row["kind"] == "stage2_allocation_screen" and row.get("passed") is False]
        if len(stops) != 1 or [row["step"] for row in cuts] != stage.cut_steps[:len(cuts)]:
            return None
        stop, = stops
        if "cadence_policy" in plan or width_or_dose and dose_trial and plan.get("stage3_sixty_percent_dose") is True:
            first_cut = 0
        else:
            first_cut = 1 if scope_trial or dose_trial else STAGE3_WIDTH_RESERVES.get(stage.cuts)
        if first_cut is None:
            return None
        earliest = stage.cut_steps[first_cut]
        if not earliest <= stop["step"] <= stage.fixed or any(row["step"] > stop["step"] for row in cuts):
            return None
        if stop["kind"] == "stage2_allocation_screen":
            screens = verified_stage2_allocation(rows, cuts, stage.start, stage.targets, plan["live_stage2_cut_fraction"],
                                                 interval=stage.interval, positive_offsets=() if aggregate else offsets[1:], maximum_count=maximum_count, aggregate=aggregate)
            return stop if len(cuts) == stage.cut_steps.index(stop["step"]) and screens[-1] == stop else None
        if stop["kind"] == STAGE2_MASK_SHORTFALL:
            if plan.get("stage2_early_mask_guard") is not True or len(offsets) < 2:
                return None
            returns = [row for row in rows if row["kind"] == "defrost"]
            verified_stage2_allocation(rows, cuts, stage.start, stage.targets, plan["live_stage2_cut_fraction"],
                                       complete=True, interval=stage.interval, positive_offsets=() if aggregate else offsets[1:], maximum_count=maximum_count, aggregate=aggregate)
            expected = stage2_mask_shortfall(cuts, returns, stage.start, offsets)
            if (expected is not None and all(stop.get(key) == value for key, value in expected.items())
                    and not any(cut["neg_n"] or not 0 < cut["pos_n"] <= stage.targets[i] for i, cut in enumerate(cuts))
                    and recent_defrost_matches(returns, cuts, stage.ratio, RETURN_OFFSET)):
                return stop
            return None
        counts = [row["pos_n"] for row in cuts]
        if any(type(n) is not int or not 0 <= n <= stage.targets[i] for i, n in enumerate(counts)) or any(row["neg_n"] != 0 for row in cuts):
            return None
        counts.extend(stage.targets[len(cuts):])
        maximum = sum(n - round(stage.ratio * n) for n in counts)
        if maximum < stage.minimum_net and (stop.get("maximum_net"), stop.get("minimum_net")) == (maximum, stage.minimum_net):
            if maximum_count is not None:
                verified_stage2_allocation(rows, cuts, stage.start, stage.targets, plan["live_stage2_cut_fraction"],
                                           interval=stage.interval, positive_offsets=() if aggregate else offsets[1:], maximum_count=maximum_count, aggregate=aggregate)
            return stop
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def measure_arm(root, work, plan, stage, compute, label, *, cut=None, on_metric=None, control_end=None, resident_branch=None,
                watch_terminal_from=None):
    moving = cut is not None
    name = arm_name(root, plan, label, moving=moving)
    limit = recovery_ceiling(stage, plan)
    planned_end = limit if moving else control_end or stage.end
    allowance = .65 * (planned_end - stage.start) * plan.get("grad_accum_steps", 1) + 360
    if plan.get("final_v1"):
        # The calendar cutoff and WorkerProgress supervise these children. A slow save is not a failed dose.
        allowance = math.inf
    options = {**training_options(stage, plan, cut=cut, control_end=None if moving else planned_end),
               "checkpoint_every": checkpoint_interval(plan, stage, name, moving=moving)}
    if not moving and planned_end < limit:
        options.pop("checkpoint_every")
        options.update(staged_endpoint=planned_end, stop_at_stage=True)
    if archival_control(plan, stage, name, moving=moving):
        options.pop("deterministic_recovery_holdout_start", None)
    def launch(remaining):
        return activity(work, plan, label, train, name, root, Path(plan["source"]), None, stage.start, limit - stage.start,
                       moving_budget=SIGNED_BUDGET if cut else None, lr=stage.lr,
                       training_options={**options, "timeout": remaining}, on_metric=on_metric, resident_branch=resident_branch,
                       watch_terminal_from=watch_terminal_from,
                       before_launch=lambda: check_resources(root, minimum_free=minimum_arm_free(
                           root, plan, stage, name, moving=moving)))

    try:
        if not moving and plan.get("continuous_compact_recovery") is True:
            tip = run_compact_control(root / name, work, compute, label, planned_end, allowance, launch)
        else:
            tip = launch(timed_phase(work, compute, label, allowance))
    except (QualityStop, TrialTimeLimit) as error:
        receipt = {"run": name, "reason": str(error), "passed": False}
        if moving and (shortfall := signed_width_shortfall(root, plan, stage, name)) is not None:
            receipt["signed_shortfall"] = shortfall
        return receipt
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        return {"run": name, "reason": str(error), "passed": False}
    if plan.get("continuous_compact_recovery"):
        endpoint = int(tip.name.removeprefix("step_"))
        if endpoint not in range(stage.end, limit + 1, RECOVERY_INTERVAL) or not moving and endpoint != planned_end:
            raise ValueError("The continuous compact arm missed its registered endpoint")
        metrics = holdout(tip.parents[1])
        passed = recovery_window_passes(metrics, endpoint, plan["max_loss"], plan["min_top1"])
        receipt = {"run": name, "checkpoint": str(tip), "passed": passed, "endpoint": endpoint}
        if moving and not passed and endpoint < limit:
            return {**receipt, "infeasible_at": endpoint}
        return {**receipt, "window": [metrics[step] for step in holdout_window(endpoint)]}
    if tip.name != f"step_{stage.end:08d}":
        if cut is None or not plan.get("stop_infeasible") or tip.name not in {f"step_{step:08d}" for step in stage.window[:-1]}:
            raise ValueError("The progressive arm missed its registered deterministic recovery window")
        return {"run": name, "checkpoint": str(tip), "infeasible_at": int(tip.name.removeprefix("step_")), "passed": False}
    metrics = holdout(tip.parents[1])
    return {"run": name, "checkpoint": str(tip), "window": [metrics[step] for step in stage.window],
            "passed": recovery_window_passes(metrics, stage.end, plan["max_loss"], plan["min_top1"])}


def _read_physical_nonzeros(checkpoint, total):
    """Count Conv/Linear nonzeros and return the validated masks for dose verification."""
    import torch

    from sparsify.train.checkpoint import enough_memory_for_parent_pages

    started = time.perf_counter()
    model_path, mask_path = checkpoint / "model.pt", checkpoint / "halt.pt"
    # On a Windows drive, sequential reads avoid faults while walking the model and mask together.
    buffered = (enough_memory_for_parent_pages()
                and model_path.stat().st_size + mask_path.stat().st_size <= BUFFERED_CHECKPOINT_SCAN_BYTES)
    weights = torch.load(model_path, weights_only=True, map_location="cpu", mmap=not buffered)
    # MobileNetV5's 2D and 4D weight tensors are precisely its Linear and Conv2d inventory.
    values = [value for name, value in weights.items() if name.endswith(".weight") and value.ndim in (2, 4)]
    masks = checkpoint_masks(checkpoint, mmap=not buffered)
    if len(values) != len(masks) or sum(value.numel() for value in values) != total:
        raise ValueError("The saved weights disagree with the expected prunable inventory")
    count = 0
    for value, mask in zip(values, masks, strict=True):
        if mask.dtype != torch.bool or value.shape != mask.shape:
            raise ValueError("The saved weights disagree with their mask shapes")
        nonzero = value != 0
        if torch.any(nonzero & mask):
            raise ValueError("The saved checkpoint has nonzeros at frozen positions")
        count += int(torch.count_nonzero(nonzero))
    drop_page_cache(model_path)
    mode = "buffered" if buffered else "mapped"
    print(f"Verified physical nonzeros at {checkpoint.name} in {time.perf_counter() - started:.1f}s ({mode} reads)", flush=True)
    return count, masks


def physical_nonzeros(checkpoint, total):
    count, _ = _read_physical_nonzeros(checkpoint, total)
    drop_page_cache(checkpoint / "halt.pt")
    return count


def stage2_checkpoint_counts(checkpoint, *, keep_cached=False):
    import torch

    masks = checkpoint_masks(checkpoint)
    slots = pruning_slot_inventory()
    weights = torch.load(checkpoint / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    selected = [(index, name) for index, (name, _) in enumerate(slots) if name.startswith(STAGE2_PREFIX)]
    if not selected or len(slots) != len(masks):
        raise ValueError("The stage 2 comparison lost its physical tensor inventory")
    live = sum(int(torch.count_nonzero(weights[name])) for _, name in selected)
    halted = sum(int(torch.count_nonzero(masks[index])) for index, _ in selected)
    if not keep_cached:
        drop_page_cache(checkpoint / "model.pt")
        drop_page_cache(checkpoint / "halt.pt")
    return live, halted


@dataclass(frozen=True)
class Stage2Retention:
    net: int
    mask_net: int
    minimum: int

    @property
    def passed(self):
        return min(self.net, self.mask_net) >= self.minimum


def stage2_retention(plan, stage, moved, *, keep_parent_cached=False):
    checkpoint = Path(moved["checkpoint"])
    parent_options = {"keep_cached": True} if keep_parent_cached else {}
    parent_live, parent_halted = stage2_checkpoint_counts(Path(plan["parent"]), **parent_options)
    candidate_live, candidate_halted = stage2_checkpoint_counts(checkpoint)
    minimum = 1
    if "live_msfa_cut_fraction" in plan:
        return Stage2Retention(parent_live - candidate_live, candidate_halted - parent_halted, minimum)
    # Even full retention in all prior slots must leave a contribution from the last.
    for offset in stage2_arm_offsets(plan, moved["run"])[:-1]:
        earliest = stage.start + offset
        slot_target = stage.targets[offset // stage.interval]
        metrics_path = checkpoint.parents[1] / "metrics.jsonl"
        first_cut = next((row for _, row in complete_metric_lines(metrics_path.read_bytes())
                          if row["kind"] == "prune" and row["step"] == earliest), {})
        first_budget = first_cut.get("stage2_count")
        if type(first_budget) is not int or not 0 <= first_budget <= slot_target:
            raise ValueError("The added Stage 2 scope lacks the first eligible cut's signed count")
        maximum = stage2_max_count(plan, stage2_arm_attempt(plan, moved["run"]))
        if maximum is not None:
            from sparsify.pruning.reconstruction import stage2_cut_limit

            limit = stage2_cut_limit(slot_target, plan["live_stage2_cut_fraction"], maximum)
            if first_cut.get("stage2_limit") != limit or first_budget > limit:
                raise ValueError("The first live Stage 2 cut differs from the frozen absolute quota")
        minimum += first_budget
    return Stage2Retention(parent_live - candidate_live, candidate_halted - parent_halted, minimum)


def checked_stage2_retention(plan, stage, moved, snapshot=None, *, keep_parent_cached=False):
    parent = Path(plan["parent"])
    files = (*dose_files(Path(moved["checkpoint"]), parent), parent / "model.pt")
    identity = file_identities(files)
    if snapshot is not None:
        measured, before = snapshot
    else:
        before = identity
        measured = stage2_retention(plan, stage, moved, keep_parent_cached=keep_parent_cached)
        identity = file_identities(files)
    if before != identity:
        raise ValueError("A checkpoint or its cut ledger changed during Stage 2 retention verification")
    return measured, identity


def stage2_precheck_allowed(plan, moved):
    return (plan.get("stage2_control_precheck") is True and plan.get("candidate_first") is True
            and plan.get("continuous_compact_recovery") is True and moved["passed"] is True
            and bool(moved.get("checkpoint")) and "infeasible_at" not in moved
            and stage2_second_cut_arm(plan, moved.get("run")))


def verify_dose(plan, state, stage, path, *, endpoint=None):
    from pruning_bounded import saved_mask_removals_match
    from pruning_deadline import (
        carried_cuts_fit_budget,
        recent_defrost_matches,
        verified_stage2_allocation,
    )

    from sparsify.pruning.reconstruction import layer_cut_limit_matches

    if endpoint is None and plan.get("continuous_compact_recovery"):
        endpoint = int(path.name.removeprefix("step_"))
    end = stage.end if endpoint is None else endpoint
    if end not in recovery_steps(stage, plan) or path.name != f"step_{end:08d}":
        raise ValueError("The signed dose must come from a registered recovery checkpoint")
    run = path.parents[1]
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts, returns = ([row for row in rows if row["kind"] == kind] for kind in ("prune", "defrost"))
    scoped = plan.get("stage3_only") is True or "stage3_opening_audit_sha256" in plan
    stage2_offsets_used = stage2_arm_offsets(plan, run.name)
    live_stage2 = bool(stage2_offsets_used)
    protected = {}
    if protected_pruning_policy(plan):
        protected = protected_pruning_slots(scoped, stage2_live=True) if live_stage2 else protected_pruning_slots(scoped)
    aggregate = "live_msfa_cut_fraction" in plan
    if aggregate:
        from pruning_final import verify_extended_ledger

        protected = {name: index for name, index in protected.items() if name not in MSFA_LAYERS}
        verify_extended_ledger(plan, stage, cuts, returns)
    if any(cut["layer_removed"].get(name, 0) for cut in cuts for name in protected):
        raise ValueError("A signed cut changed a protected pruning group")
    ratio = stage.ratio if isinstance(stage, TenCutStage) else RETURN_RATIO
    target = stage.targets if isinstance(stage, TenCutStage) else stage.target
    if ([cut["step"] for cut in cuts] != stage.cut_steps or [row["step"] for row in returns] != stage.return_steps
            or not recent_defrost_matches(returns, cuts, ratio, RETURN_OFFSET)
            or not carried_cuts_fit_budget(cuts, SIGNED_BUDGET, target, RISK_CAP, carry_multiplier=2.,
                                                signed_spend_margin=SIGNED_MARGIN)
            or any(cut["neg_n"] or cut["noise_floor"] != 1e-8 or sum(cut["layer_removed"].values()) != cut["pos_n"] for cut in cuts)):
        raise ValueError("The progressive checkpoint disagrees with its signed cuts, returns or layer accounting")
    if live_stage2 and any(not name.startswith(STAGE3_PREFIX) for cut in cuts
                           if cut["step"] - stage.start not in stage2_offsets_used for name in cut["layer_removed"]):
        raise Stage2MaskScopeError("Stage 2 changed outside the registered live cut offsets")
    if not aggregate and len(stage2_offsets_used) > 1 and any(not cut.get("stage2_count") for cut in cuts
                                           if cut["step"] - stage.start in stage2_offsets_used[1:]):
        raise Stage2MaskScopeError("The added live cut removed no signed Stage 2 weights")
    if (fraction := plan.get("live_stage2_cut_fraction")) is not None:
        short_stage3 = stage.cuts in (OPENING_ONLY_CUTS, STAGE3_PAIRED_CUTS)
        screens = verified_stage2_allocation(rows, cuts, stage.start, stage.targets, fraction,
                                             complete=not short_stage3, interval=stage.interval,
                                             positive_offsets=() if aggregate else stage2_offsets_used[1:], aggregate=aggregate,
                                             maximum_count=stage2_max_count(plan, stage2_arm_attempt(plan, run.name)))
        if short_stage3 and len(screens) != stage.cuts - 1:
            raise ValueError("The compact stage disagrees with its live signed cut screens")
    elif any("live_stage2_cut_fraction" in cut for cut in cuts):
        raise ValueError("The progressive checkpoint has an unregistered stage 2 allocation")
    if (fraction := plan.get("max_layer_cut_fraction")) is not None:
        if any(not layer_cut_limit_matches(cut, fraction, stage.targets[i]) for i, cut in enumerate(cuts)):
            raise ValueError("The progressive checkpoint exceeded its registered layer cut limit")
    elif any("max_layer_cut_fraction" in cut for cut in cuts):
        raise ValueError("The progressive checkpoint has an unregistered layer cut limit")
    mask_net = sum(cut["pos_n"] for cut in cuts) - sum(row["restored"] for row in returns)
    if "cadence_policy" in plan:
        from sparsify.pruning.cadence_repair import verified_repair_count

        arm = plan["cadence_policy"]["primary" if stage2_arm_attempt(plan, run.name) == 0 else "reserve"]
        mask_net -= verified_repair_count(rows, enabled=arm["repair"], start=stage.start, endpoint=end,
                                         ledger_before=mask_net, minimum_net=stage.minimum_net, final=bool(plan.get("final_v1")))
        event = next((row for row in rows if row["kind"] == "cadence_repair"), None)
        tracker = read(path / "meta.json").get("tracker") or {}
        receipt = None if event is None else {k: v for k, v in event.items() if k not in ("kind", "t")}
        if tracker.get("cadence_repair") != receipt:
            raise ValueError("The saved repair differs from the verified return ledger")
    mask_path = path / "halt.pt"
    before = mask_path.stat()
    live, masks = _read_physical_nonzeros(path, plan["total"])
    try:
        if not live or compression(run, end) != plan["total"] / live:
            raise ValueError("The sparsity measurement disagrees with the saved model weights")
        options = {"protected_slots": tuple(protected.values())} if protected else {}
        if not saved_mask_removals_match(Path(plan["parent"]), path, plan["total"], state["live_weights"], live, mask_net,
                                         candidate_masks=masks, **options):
            if live_stage2:
                raise Stage2MaskScopeError("The stage 2 candidate changed a protected mask or failed physical dose verification")
            raise ValueError("The progressive mask dose disagrees with the saved checkpoint")
        after = mask_path.stat()
        if any(getattr(before, field) != getattr(after, field) for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")):
            raise ValueError("The saved candidate mask changed during dose verification")
    finally:
        drop_page_cache(mask_path)
    return mask_net, state["live_weights"] - live


def verify_arm(root, plan, stage, receipt, *, moving):
    from pruning_bounded import observed_full_recovery

    if not receipt.get("checkpoint"):
        if receipt["passed"]:
            raise ValueError("A passing progressive arm requires a saved checkpoint")
        if "signed_shortfall" in receipt and (not moving or receipt["signed_shortfall"] is None
                or signed_width_shortfall(root, plan, stage, receipt.get("run")) != receipt["signed_shortfall"]):
            raise ValueError("The early pruning rejection differs from its signed selection evidence")
        return {}, None
    run = root / receipt["run"]
    early = receipt.get("infeasible_at")
    continuous = plan.get("continuous_compact_recovery") is True
    limit = recovery_ceiling(stage, plan)
    endpoint = receipt_endpoint(stage, receipt) if continuous else stage.end if early is None else early
    if continuous and (type(endpoint) is not int or receipt.get("endpoint") != endpoint
                       or endpoint not in range(stage.end, limit + 1, RECOVERY_INTERVAL)):
        raise ValueError("The continuous compact arm uses an unregistered endpoint")
    early_steps = range(stage.end, limit, RECOVERY_INTERVAL) if continuous else stage.window[:-1]
    if early is not None and (not moving or not plan.get("stop_infeasible") or early not in early_steps
                              or early != endpoint or receipt["passed"]):
        raise ValueError("The progressive arm reports an unregistered early stop")
    tip = complete_checkpoint(run, endpoint).resolve()
    if str(tip) != receipt["checkpoint"] or tip.parents[2] != root:
        raise ValueError("The progressive arm differs from its saved checkpoint")
    inputs = arm_inputs(plan, stage, run.name, moving=moving, endpoint=endpoint)
    if continuous and not moving:
        inputs["train.staged_endpoint"] = endpoint if endpoint < limit else None
    if "checkpoint_every" in plan:
        inputs["train.ckpt_every"] = checkpoint_interval(plan, stage, run.name, moving=moving)
    validate_training_inputs(run, inputs)
    metrics = holdout(run)
    if moving and inputs.get("train.eval_at_start") is False and stage.start in metrics:
        raise ValueError("The compact moving arm recorded an unregistered initial holdout")
    verify_early_control_holdouts(metrics, stage, inputs["train.early_holdout_every"])
    if continuous:
        observed = range(stage.window[0], endpoint + 1, RECOVERY_INTERVAL)
        prefix = inputs.get("train.early_holdout_until_step")
        verifier_options = {}
        if prefix is not None:
            strict_start = inputs["train.deterministic_recovery_holdout_start"]
            if any(not inputs.get("train.min_holdout_top1", .82) <= metrics.get(step, {}).get("top1", math.nan) <= 1
                   or not 0 <= metrics.get(step, {}).get("loss", math.nan) <= .72
                   for step in range(prefix, strict_start, RECOVERY_INTERVAL)):
                raise ValueError("The matched control lacks its compiled safety checks")
            verifier_options["deterministic_start"] = strict_start
        if not observed_full_recovery(run, stage.average_from, observed, moving=moving, deterministic_holdout=True,
                                      **verifier_options):
            raise ValueError("The continuous compact arm lacks its deterministic holdouts")
        if moving:
            decision = read(tip / "meta.json").get("tracker", {}).get(RECOVERY_DECISION)
            expected = progressive_gate(stage, plan).decision(metrics, stage.start, endpoint, RECOVERY_INTERVAL)
            if (not expected or decision != expected or expected["status"] == "continue"
                    or (expected["status"] == "passed") != receipt["passed"]
                    or not receipt["passed"] and endpoint < limit and early is None):
                raise ValueError("The continuous compact arm disagrees with its terminal recovery decision")
        if early is not None:
            return {}, None
        if ([metrics.get(step) for step in holdout_window(endpoint)] != receipt["window"]
                or recovery_window_passes(metrics, endpoint, plan["max_loss"], plan["min_top1"]) != receipt["passed"]):
            raise ValueError("The continuous compact arm disagrees with its selected holdout window")
    elif early is not None:
        decision = read(tip / "meta.json").get("tracker", {}).get(RECOVERY_DECISION)
        expected = progressive_gate(stage, plan).decision(metrics, stage.start, early, RECOVERY_INTERVAL)
        observed = [step for step in stage.window if step <= early]
        if (not expected or expected.get("infeasible_step") not in observed or decision != expected
                or not observed_full_recovery(run, stage.average_from, observed, moving=True, deterministic_holdout=True)):
            raise ValueError("The early rejection disagrees with its deterministic holdout evidence")
        return {}, None
    elif (not observed_full_recovery(run, stage.average_from, stage.window, moving=moving, deterministic_holdout=True)
            or [metrics.get(step) for step in stage.window] != receipt["window"]
            or recovery_window_passes(metrics, stage.end, plan["max_loss"], plan["min_top1"]) != receipt["passed"]):
        raise ValueError("The progressive arm disagrees with its deterministic holdout window")
    config = read(run / "config.json")
    if config["train"].get("recovery_average_new_fraction") not in (None, .5):
        raise ValueError("The progressive arm changed its registered weight averaging fraction")
    return metrics, config


def verify_early_control_holdouts(metrics, stage, interval):
    if interval is None:
        return
    if type(interval) is not int or interval != 2 * RECOVERY_INTERVAL:
        raise ValueError("Invalid registered early control holdout interval")
    observed = [step for step in sorted(metrics) if stage.start < step < stage.window[0]]
    expected = list(range(stage.start + interval, stage.window[0], interval))
    if observed != expected or any(metrics[step].get("evaluator") is not None for step in observed):
        raise ValueError("The progressive control differs from its registered early holdouts")


def arm_inputs(plan, stage, name, *, moving, endpoint=None):
    decision_only = plan.get("decision_holdout_only") and not archival_control(plan, stage, name, moving=moving)
    limit = recovery_ceiling(stage, plan)
    inputs = {
        "init.ckpt": plan["source"], "init.damage": None, "init.selection": None,
        "prune.enabled": moving, "defrost.enabled": moving, "data.eval_splits": ["holdout"],
        "optim.lr": stage.lr, "optim.schedule": "linear_tail_recovery", "optim.recovery_start_step": stage.fixed,
        "optim.recovery_decay_steps": limit - stage.fixed, "optim.min_lr_ratio": stage.floor_lr / stage.lr,
        "train.recovery_weight_average_every": RECOVERY_INTERVAL, "train.eval_every": RECOVERY_INTERVAL,
        "train.steps": limit - stage.start,
        "train.moving_recovery_average_start": stage.average_from if moving else None,
        "train.fixed_recovery_average_start": None if moving else stage.average_from,
        "train.deterministic_recovery_holdout_start": (
            (stage.window[0] if moving else control_strict_start(plan, stage, endpoint)) if decision_only else None
        ),
        "train.early_holdout_every": None if moving else plan.get("early_control_holdout_every"),
    }
    if "training_seed" in plan:
        inputs["seed"] = plan["training_seed"]
    if "grad_accum_steps" in plan:
        inputs["train.grad_accum_steps"] = plan["grad_accum_steps"]
    if "training_crop_scale" in plan:
        inputs["aug.scale"] = plan["training_crop_scale"]
    if moving and stage.cuts == OPENING_ONLY_CUTS:
        inputs["prune.bounded_single_opening"] = True
    if moving and "exclude_groups" in plan:
        inputs["prune.exclude_groups"] = plan["exclude_groups"]
    if moving and plan.get("stage3_only") is True:
        inputs["prune.layer_prefix"] = STAGE3_PREFIX
    if moving and plan.get("stage2_second_cut") is True:
        offsets = stage2_arm_offsets(plan, name)
        inputs["prune.enable_stage2_live"] = bool(offsets)
        inputs["prune.stage2_live_offsets"] = list(offsets) if len(offsets) > 1 else None
        maximum = stage2_max_count(plan, stage2_arm_attempt(plan, name))
        if maximum is not None:
            inputs["prune.live_stage2_max_count"] = maximum
        if len(offsets) > 1 and plan.get("stage2_early_mask_guard") is True:
            inputs["prune.stage2_early_mask_guard"] = True
    if moving and "cadence_policy" in plan:
        arm = plan["cadence_policy"]["primary" if stage2_arm_attempt(plan, name) == 0 else "reserve"]
        inputs.update({"prune.every": stage.interval, "prune.until_offset": stage.cut_steps[-1] - stage.start,
                       "prune.adaptive_cut_target": stage.target, "defrost.ratio": stage.ratio, "defrost.offset": RETURN_OFFSET,
                       "defrost.every": stage.interval, "defrost.protect_ticks": 11 if stage.cuts == 10 else PROTECTION_TICKS,
                       "defrost.until_offset": stage.return_steps[-1] - stage.start, "train.bounded_minimum_net": stage.minimum_net,
                       "prune.cadence_targets": stage.targets if stage.cuts == 10 and stage.counts is not None else None,
                       "prune.calibrate_stage2_costs": arm["calibrated"],
                       "train.cadence_repair": arm["repair"]})
        if stage.cuts == 10:
            inputs["prune.stage2_live_offsets"] = list(stage2_arm_offsets(plan, name))
    if moving and plan.get("retire_expired_collector") is True:
        inputs["train.retire_expired_collector"] = True
    if not moving and plan.get("control_strict_window_only") is True:
        inputs["train.early_holdout_until_step"] = (
            stage.window[0] if inputs["train.deterministic_recovery_holdout_start"] > stage.window[0] else None
        )
        inputs.update({"collector.enabled": False, "train.eval_relative": True, "train.eval_at_start": False,
                       "train.max_holdout_loss": .72, "train.min_holdout_top1": .82})
    if plan.get("final_v1"):
        inputs.update({"train.final_v1": True, "train.min_holdout_top1": FINAL_SAFETY_TOP1,
                       "train.max_holdout_loss": .72, "prune.live_msfa_cut_fraction": plan.get("live_msfa_cut_fraction") if moving else None})
    skip_opening = skips_moving_opening_holdout(plan, stage) if moving else reused_control_holdout(plan, stage)
    if skip_opening:
        inputs["train.eval_at_start"] = False
    if moving and plan.get("continuous_compact_recovery"):
        inputs["train.recovery"] = {"min_steps": stage.end - stage.start, "max_steps": limit - stage.start,
                                    "max_loss": plan["max_loss"], "min_top1": plan["min_top1"], "stop_infeasible": True}
        if plan.get("continue_feasible_window") is True:
            inputs["train.recovery"]["continue_feasible_window"] = True
    for key in ("live_stage2_cut_fraction", "max_layer_cut_fraction"):
        if key in plan:
            inputs[f"prune.{key}"] = plan[key] if moving else None
    return inputs


def verify_decision(root, plan, state, stage, moved, control, *, dose_verification=None, stage2_precheck=None):
    from pruning_profile_study import matched_window

    deferred = plan.get("final_v1") is True and plan.get("defer_control") is True and control == {"deferred": True, "passed": False}
    if control.get("deferred") and not deferred:
        raise ValueError("This arm requires an immediate paired comparison")
    stage2_rejection = control == SKIPPED_STAGE2_CONTROL
    if stage2_rejection:
        if not stage2_precheck_allowed(plan, moved):
            raise ValueError("Skipping control for Stage 2 retention requires a registered absolute pass")
    elif control.get("skipped") and (control != SKIPPED_CONTROL or plan.get("candidate_first") is not True or moved["passed"]):
        raise ValueError("A progressive control may be skipped only after a registered absolute rejection")
    candidate_metrics, candidate_config = verify_arm(root, plan, stage, moved, moving=True)
    continuous = plan.get("continuous_compact_recovery") is True
    endpoint = receipt_endpoint(stage, moved) if continuous else stage.end
    if stage2_rejection:
        retention, _ = checked_stage2_retention(plan, stage, moved, stage2_precheck)
        if retention.passed:
            raise ValueError("The skipped control's candidate retained the required Stage 2 weights")
        return {"plan_sha256": recipe_digest(plan), "stage": asdict(stage), "candidate": moved, "control": control,
                "paired": [], "mask_net": 0, "net": 0, "passed": False, "endpoint": endpoint,
                "stage2_net": retention.net, "stage2_mask_net": retention.mask_net, "stage2_scope_ok": False}
    control_metrics, control_config = verify_arm(root, plan, stage, control, moving=False)
    if control_config is not None and verify_control_anchor(root, state, Path(control["checkpoint"])) != endpoint:
        raise ValueError("The progressive control differs from the accepted mask or pre-registered endpoint")
    if candidate_config is not None and control_config is not None and (
            any(candidate_config[key] != control_config[key] for key in ("seed", "data", "aug", "model", "optim"))
            or candidate_config.get("train", {}).get("grad_accum_steps", 1)
            != control_config.get("train", {}).get("grad_accum_steps", 1)):
        raise ValueError("The progressive pair used different training settings")
    paired, window = matched_window(candidate_metrics, control_metrics, endpoint)
    eligible = paired or deferred
    mask_net, net = 0, 0
    stage2_live = stage2_second_cut_arm(plan, moved.get("run"))
    retention = Stage2Retention(0, 0, 1)
    stage2_scope_ok = True
    if moved.get("checkpoint") and "infeasible_at" not in moved:
        verified = dose_verification.verified() if dose_verification is not None else None
        checkpoint = Path(moved["checkpoint"])
        try:
            if verified is not None:
                mask_net, net = verified
            elif not moved["passed"] and plan.get("work") in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]):
                mask_net, net = verify_rejected_dose(verify_dose, plan, state, stage, checkpoint, endpoint=endpoint)
            else:
                mask_net, net = verify_dose(plan, state, stage, checkpoint)
        except Stage2MaskScopeError:
            if not stage2_live:
                raise
            stage2_scope_ok = False
        if stage2_live and moved["passed"] and eligible and min(mask_net, net) >= stage.minimum_net:
            if stage2_precheck is None:
                retention = stage2_retention(plan, stage, moved)
            else:
                retention, _ = checked_stage2_retention(plan, stage, moved, stage2_precheck)
    result = {"plan_sha256": recipe_digest(plan), "stage": asdict(stage), "candidate": moved, "control": control,
              "paired": window, "mask_net": mask_net, "net": net,
              "passed": moved["passed"] and eligible and min(mask_net, net) >= stage.minimum_net}
    if deferred:
        result["provisional"] = True
    if stage2_live:
        if result["passed"] and len(stage2_arm_offsets(plan, moved["run"])) > 1:
            stage2_scope_ok = stage2_scope_ok and retention.passed
        result.update(stage2_net=retention.net, stage2_mask_net=retention.mask_net, stage2_scope_ok=stage2_scope_ok)
        result["passed"] = result["passed"] and stage2_scope_ok and retention.passed
    if continuous:
        result["endpoint"] = endpoint
    return result


def arm_receipt(path, measure, plan, stage, moving, *, endpoint=None):
    identity = {"plan_sha256": recipe_digest(plan),
                "stage": asdict(stage) if moving else comparison_control_key(plan, stage, endpoint or stage.end)}
    if path.is_file():
        receipt = read(path)
        if any(receipt.get(key) != value for key, value in identity.items()):
            raise ValueError("The progressive arm receipt belongs to a different plan")
        return receipt
    receipt = {**identity, **measure()}
    record(path, receipt)
    return receipt


def feasible_control_endpoint(run, plan, stage, step):
    """Use the two committed observations before a possible candidate pass."""
    # Include the final train row, which can remain visible during its evaluation.
    endpoint = next((end for end in range(stage.end, recovery_ceiling(stage, plan) + 1, RECOVERY_INTERVAL)
                     if end - 150 <= step <= end), None)
    if endpoint is None:
        return None
    try:
        prefix = holdout(run, through_step=endpoint - RECOVERY_INTERVAL)
        known = [prefix.get(end) for end in holdout_window(endpoint)[:-1]]
        if any(row is None or row.get("evaluator") != DETERMINISTIC_HOLDOUT for row in known):
            return None
        # A best-case final row asks only whether the observed prefix can still qualify.
        if recovery_window_passes({**prefix, endpoint: {"loss": 0., "top1": 1.}}, endpoint,
                                  plan["max_loss"], plan["min_top1"]):
            return endpoint
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        pass  # The ordinary restore remains available if advisory evidence is unreadable.
    return None


def compact_recovery_rejected(run, plan, stage, step, since):
    if step not in range(stage.end, recovery_ceiling(stage, plan) + 1, RECOVERY_INTERVAL):
        return False
    try:
        rows = complete_metric_lines((run / "metrics.jsonl").read_bytes())
        return any(isinstance(row, dict) and row.get("kind") == RECOVERY_DECISION and row.get("step") == step
                   and row.get("t", 0.) >= since and row.get("status") in ("trend_stop", "ceiling") for _, row in rows)
    except (OSError, TypeError, ValueError):
        return False


def opening_pool_shortfall(stage, receipt):
    """A missing full-target minimum is expected only if the positive pool is too small."""
    from pruning_deadline import bounded_cut_fits_limits, carried_cuts_fit_budget

    row = receipt["initial_cut"]
    if (row["pos_target"] != stage.target or row["signed_spend_margin"] != SIGNED_MARGIN
            or not bounded_cut_fits_limits(row, SIGNED_BUDGET, stage.target, RISK_CAP)):
        raise ValueError("Invalid signed opening limits")
    if row["pos_min_target_spend"] is not None:
        if not carried_cuts_fit_budget([row], SIGNED_BUDGET, stage.target, RISK_CAP, signed_spend_margin=SIGNED_MARGIN):
            raise ValueError("Invalid opening signed-spend margin")
        return None
    available = row["pos_available"]
    if (type(available) is not int or not 0 < row["pos_n"] <= available < stage.target
            or not 0 < row["pos_sum"] <= row["budget_pos"] <= SIGNED_BUDGET):
        raise ValueError("Invalid signed opening capacity evidence")
    return {"target": stage.target, "available": available, "selected": row["pos_n"],
            "calibration_sha256": recipe_digest(receipt)}


def run_attempt(root, work, plan, state, stage, compute, attempt, *, control_first=False):
    label = f"candidate_{attempt}"
    pages = initial_pages = None
    warming_endpoint = None
    candidate_started = None
    reserve_warming = False
    single_opening = stage.cuts == OPENING_ONLY_CUTS and plan.get("continuous_compact_recovery") is True
    stage3_pair = stage.cuts in (*STAGE3_WIDTHS[1:], 10) and plan.get("stage3_only") is True
    compact_pair = ((plan.get("four_cut_tail") is True or single_opening or stage3_pair) and plan.get("candidate_first") is True
                    and plan["source"] == plan["parent"])
    joint_reserve = (compact_pair and plan.get("joint_reserve_calibration") is True
                     and plan["source"] == state.get("checkpoint"))

    def after_calibration_restore(metric):
        if metric["kind"] == "calibration_restored" and metric["step"] == stage.start:
            initial_pages.start()

    def candidate_metric(metric):
        nonlocal pages, warming_endpoint, reserve_warming
        if metric.get("t", 0.) < candidate_started:
            return  # The observer also sees the old log before a resumable worker starts.
        if metric["kind"] in ("init", "prune", "holdout") or metric["step"] > stage.start:
            initial_pages.close()
        if pages is not None and metric["step"] > warming_endpoint:
            pages.close()
            pages = warming_endpoint = None
        run = root / arm_name(root, plan, label, moving=True)
        if metric["kind"] != "train":
            if not joint_reserve or not compact_recovery_rejected(run, plan, stage, metric["step"], candidate_started):
                return
            reserve_warming = True
        if plan.get("defer_control"):
            return
        if pages is None:
            warming_endpoint = metric["step"] if reserve_warming else feasible_control_endpoint(run, plan, stage, metric["step"])
            if warming_endpoint is None:
                return
            pages = BranchPages(source, cache, plan["deadline"])
            stack.callback(pages.close)
        pages.start()

    def candidate():
        nonlocal candidate_started
        calibration_options = {"on_metric": after_calibration_restore} if initial_pages is not None else {}
        try:
            cut = calibration(root, work, plan, stage, compute, f"calibration_{attempt}", **calibration_options)
        except (QualityStop, TrialTimeLimit) as error:
            return {"reason": str(error), "passed": False}
        if isinstance(stage, BudgetStage):
            # The trainer and the final ledger both require a finite cost for the
            # requested opening. Replaying a frozen undersized pool cannot supply it.
            path = Path(cut["pack"])
            shortfall = opening_pool_shortfall(stage, read(path.with_suffix(".json")))
            if shortfall is not None:
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != cut["sha256"]:
                        raise ValueError("Reconstruction calibration checksum changed")
                return {"passed": False, "reason": "Insufficient positive pool for the frozen opening",
                        "opening_shortfall": shortfall}
        if initial_pages is None:
            if joint_reserve and attempt == 1 and (hint := resident_branch_hint(Path(plan["source"]))) is not None:
                return measure_arm(root, work, plan, stage, compute, label, cut=cut, resident_branch=hint)
            return measure_arm(root, work, plan, stage, compute, label, cut=cut)
        try:
            candidate_started = time.time()
            options = {"watch_terminal_from": stage.end - 200} if joint_reserve or single_opening or stage3_pair else {}
            return measure_arm(root, work, plan, stage, compute, label, cut=cut,
                               on_metric=candidate_metric, resident_branch=initial_pages.ready(), **options)
        finally:
            initial_pages.close()

    def reference(on_metric=None, *, endpoint=None):
        key = comparison_control_key(plan, stage, endpoint or stage.end)
        name = f"control_{key}"
        options = {"on_metric": on_metric} if on_metric is not None else {}
        if endpoint is not None:
            options["control_end"] = endpoint
        if pages is not None and warming_endpoint != (endpoint or stage.end):
            pages.close()
        elif pages is not None and (resident := pages.ready()) is not None:
            def after_load(metric):
                if metric["kind"] == "init" or metric["step"] > stage.start:
                    pages.close()
                if on_metric is not None:
                    on_metric(metric)

            options.update(on_metric=after_load, resident_branch=resident)
        return arm_receipt(work / f"progressive_{name}.json",
                           lambda: measure_arm(root, work, plan, stage, compute, name, **options), plan, stage, False,
                           endpoint=endpoint)

    def cut_arm():
        return arm_receipt(work / f"progressive_{label}.json", candidate, plan, stage, True)

    path = work / f"progressive_attempt_{attempt}.json"
    with ExitStack() as stack:
        verification = stage2_precheck = None
        if compact_pair and (attempt == 0 or single_opening and attempt == "opening"):
            source, cache = Path(plan["source"]), native_branch_cache(root)
            initial_pages = BranchPages(source, cache, plan["deadline"])
            stack.callback(initial_pages.close)
        if control_first and not plan.get("candidate_first"):
            control = reference()
            if control["passed"]:
                verify_arm(root, plan, stage, control, moving=False)
                if verify_control_anchor(root, state, Path(control["checkpoint"])) != stage.end:
                    raise ValueError("The half-LR control differs from the accepted mask or registered endpoint")
            moved = cut_arm() if control["passed"] else {"passed": False, "reason": "The half-LR control missed absolute quality"}
        else:
            moved = cut_arm()
            if plan.get("candidate_first") and not moved["passed"]:
                if pages is not None and not reserve_warming:
                    pages.close()
                control = SKIPPED_CONTROL.copy()
            else:
                endpoint = receipt_endpoint(stage, moved) if plan.get("continuous_compact_recovery") else None
                control = None
                if stage2_precheck_allowed(plan, moved):
                    key = comparison_control_key(plan, stage, endpoint)
                    if path.is_file():
                        if read(path)["control"] == SKIPPED_STAGE2_CONTROL:
                            control = SKIPPED_STAGE2_CONTROL.copy()
                    elif not any((work / f"control_{key}{suffix}").is_file() for suffix in (
                        "_clock.json", "_io_retry_clock.json",
                    )) and not (work / f"progressive_control_{key}.json").is_file():
                        stage2_precheck = checked_stage2_retention(plan, stage, moved, keep_parent_cached=True)
                        if not stage2_precheck[0].passed:
                            control = SKIPPED_STAGE2_CONTROL.copy()
                if control is None and plan.get("final_v1") and plan.get("defer_control"):
                    control = {"deferred": True, "passed": False}
                if control is None:
                    if ((plan.get("final_v1") or plan.get("work") in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]))
                            and plan.get("candidate_first") and moved.get("checkpoint") and "live_weights" in state):
                        cache = native_branch_cache(root) if plan.get("source") == plan["parent"] else None
                        verification = stack.enter_context(CandidateDoseVerification(
                            plan, state, stage, Path(moved["checkpoint"]), prefetch_cache=cache,
                        ))
                    control = reference(verification.observe if verification is not None else None, endpoint=endpoint)
        options = {"dose_verification": verification} if verification is not None else {}
        if stage2_precheck is not None:
            options["stage2_precheck"] = stage2_precheck
        result = verify_decision(root, plan, state, stage, moved, control, **options)
    if path.is_file() and read(path) != result:
        raise ValueError("The progressive paired decision changed on replay")
    if not path.is_file():
        record(path, result)
    return result


def primary_attempt(root, work, plan, state, stage, compute, measured=None):
    """Keep the verified rejection and release its checkpoint only when needed for the reserve."""
    from pruning_progressive_rescue import (
        AFTER_HEADROOM,
        DIRECTORY,
        PRIMARY_DIRECTORY,
        recovery_directory,
    )

    rotation = work / "progressive_rejected_rotation.json"
    if rotation.is_file():
        witness = read(rotation)
        result = read(work / "progressive_attempt_0.json")
        if (result["passed"] or result["plan_sha256"] != recipe_digest(plan)
                or witness != {"result_sha256": recipe_digest(result), "checkpoint": result["candidate"]["checkpoint"]}):
            raise ValueError("The rotated candidate no longer matches its frozen rejection")
    else:
        result = measured if measured is not None else run_attempt(root, work, plan, state, stage, compute, 0)
        if result["passed"] or not result["candidate"].get("checkpoint"):
            return result
        for directory in (PAIRED_CE_WORK, PRIMARY_DIRECTORY, recovery_directory(AFTER_HEADROOM)):
            tail = work / directory
            if (tail / "plan.json").is_file() and (not (tail / "result.json").is_file() or read(tail / "result.json")["passed"]):
                return result
        reserve_recovery = work / DIRECTORY / "plan.json"
        measured_reserve = work / "progressive_attempt_1.json"
        if reserve_recovery.is_file() and measured_reserve.is_file():
            reserve = read(measured_reserve)
            if (reserve["plan_sha256"] != result["plan_sha256"] or reserve["passed"]
                    or reserve["control"] != SKIPPED_CONTROL
                    or read(reserve_recovery)["reserve_sha256"] != recipe_digest(reserve)):
                raise ValueError("The registered reserve recovery differs from its moving decision")
            return result
        control = result["control"]
        if plan.get("candidate_first"):
            if measured is None and plan.get("four_cut_tail") is True:
                from pruning_progressive_rescue import candidate_source

                if not (work / PRIMARY_DIRECTORY / "result.json").is_file() and candidate_source(work, state, plan, stage, result, 0):
                    return result
            if (measured is None and not plan.get("continuous_compact_recovery") and result["candidate"].get("passed")
                    and not (work / PAIRED_CE_WORK / "result.json").is_file()):
                from pruning_progressive_ce import can_start_extension

                if can_start_extension(root, work, stage, result, compute.deadline):
                    return result
            retry = reserve_stage(stage, plan, control["passed"])
            name = arm_name(root, plan, "candidate_1", moving=True)
            reserve = minimum_arm_free(root, plan, retry, name, moving=True)
        elif control["passed"]:
            reserve = MIN_FREE
        else:
            reserve = max(MIN_FREE_FIXED, FIXED_CHECKPOINT_BYTES + MIN_FREE)
        if shutil.disk_usage(root).free >= reserve:
            return result
    rotate_rejected_primary(root, work, plan, state, result)
    return result


def rotate_rejected_primary(root, work, plan, state, result):
    retired = Path(result["candidate"]["checkpoint"]).parent
    expected = root / arm_name(root, plan, "candidate_0", moving=True) / "ckpt"
    if (retired != expected or retired.resolve() != expected or Path(state["checkpoint"]).parent == retired
            or result["passed"] or result["plan_sha256"] != recipe_digest(plan)):
        raise ValueError("Refusing to rotate a checkpoint outside the rejected progressive arm")
    rotation = work / "progressive_rejected_rotation.json"
    witness = {"result_sha256": recipe_digest(result), "checkpoint": result["candidate"]["checkpoint"]}
    if rotation.is_file():
        if read(rotation) != witness:
            raise ValueError("The rotated candidate no longer matches its frozen rejection")
    else:
        record(rotation, witness)
    if retired.exists():
        with rotation.open("rb") as handle:
            os.fsync(handle.fileno())
        shutil.rmtree(retired)
        print(f"Rotated the rejected candidate checkpoint to make space for the registered reserve at {work}", flush=True)


def reclaim_failed_primary_recovery(root, work, plan, state, stage, result):
    from pruning_progressive_rescue import (
        keep_failed_primary_recovery,
        retire_failed_rescue_candidate,
    )

    if (result["passed"] or result["candidate"]["passed"] or result["control"] != SKIPPED_CONTROL
            or not result["candidate"].get("checkpoint") or (work.parent / "accepted.json").exists()):
        return False
    try:
        current = read(root / "accepted.json")
    except FileNotFoundError:
        return False
    if current["cycle"] != state["cycle"] or current["checkpoint"] != state["checkpoint"]:
        return False
    if keep_failed_primary_recovery(root, work, plan):
        return False
    if not retire_failed_rescue_candidate(root, work, state, plan, stage, result, attempt=0):
        return False
    verify_incumbent_rejection(root, work, plan, state, stage, result)
    rotate_rejected_primary(root, work, plan, state, result)
    return True


def pace_evidence(root, state, request, net, now, deadline, total):
    """Use complete non-overlapping four-stage windows after the pilot's acceptance."""
    previous = state.get("deadline_policy", {}).get("progressive", {})
    reset = request.get("version", 1) >= 3 and previous.get("registration_sha256") != recipe_digest(request)
    prior = [] if reset else previous.get("windows", [])
    current = state["cycle"] + 1
    completed = current - (request["initial_cycle"] + 1)
    if completed < 4 or completed % 4:
        return prior
    anchor = read(root / f"cycle_{current - 4:03d}" / "accepted.json")
    live = state["live_weights"] - net
    rate = (anchor["live_weights"] - live) * 3600 / max(1., now - anchor["accepted_at"])
    required = max(0, live - total // 20) * 3600 / max(1., deadline - now)
    return [*prior[-1:], {"first": current - 3, "last": current, "calendar_per_hour": rate, "required_per_hour": required,
                          "faster_than_baseline": rate > request["baseline_calendar_rate"], "on_pace": rate >= required}]


def feasible_milestone(windows, live, total, seconds):
    # Only use the slower observed window when there are two complete windows.
    rate = min(row["calendar_per_hour"] for row in windows) if len(windows) == 2 else 0.
    return max((ratio for ratio in (3, 5, 10, 20) if live - rate * seconds / 3600 <= total // ratio), default=None)


def reload_before_pruning_retry(root, plan):
    if controller_reload_requested(root):
        raise ControllerReload(f"Reloading the controller before the next retry in cycle {plan['cycle']}")


def run_cycle(root, cycle_work, state, settings, compute):
    from pruning_deadline import publish, recent
    from pruning_progressive_compact_challenger import (
        CHALLENGER_REASONS,
        passed_challenger,
        resume_stage3_challenger,
        run_warmed_challenger,
        stage3_pair_resumable,
        verified_challenger,
        warm_pair_admitted,
    )
    from pruning_progressive_rescue import (
        PRIMARY_DIRECTORY,
        pending_rescue_space,
        run_rescue,
        supports_primary,
    )
    from pruning_progressive_rescue_batch import ATTEMPT as LATE_RESERVE_BATCH
    from pruning_progressive_rescue_batch import run_batch
    from pruning_progressive_rescue_ema import ATTEMPT as LATE_RESERVE_EMA
    from pruning_progressive_rescue_ema import run_ema
    from pruning_progressive_tail import LATE_RESERVE, paired_tail_endpoint

    version = settings.get("progressive_pruning", {}).get("version", 1)
    work = cycle_work / PROGRESSIVE_WORK[version]
    work.mkdir(exist_ok=True)
    from pruning_dense_cadence import cadence_enabled, run_cadence

    if version == 5:
        from pruning_final import run_block

        return run_block(root, cycle_work, work, state, settings, compute)
    if cadence_enabled(work, state, settings):
        return run_cadence(root, cycle_work, work, state, settings, compute)
    plan, stage = registered_plan(root, work, state, settings, compute)
    if (version in (3, 4) and plan.get("candidate_first") is True and plan["source"] == plan["parent"]
            and reclaim_superseded_branch_files(Path(plan["source"]), native_branch_cache(root))):
        print(f"Reclaimed superseded native branch files before cycle {plan['cycle']}", flush=True)
    opening_stage = stage
    reanchor = None
    challenger = None
    if version >= 3 and plan.get("deadline") is not None:
        challenger = next((name for name in CHALLENGER_REASONS if passed_challenger(work, plan["deadline"], attempt=name)), None)
    if challenger is not None:
        reanchor = verified_challenger(root, work, state, plan, create=True, attempt=challenger)
    elif version >= 3 and plan.get("deadline") is not None and stage3_pair_resumable(work, plan["deadline"]):
        reanchor = resume_stage3_challenger(root, work, state, plan, compute)
        if reanchor is None:
            raise QualityStop(PROGRESSIVE_STOPS[version])
    elif version >= 3 and plan.get("deadline") is not None and warm_pair_admitted(work, plan["deadline"]):
        reanchor = run_warmed_challenger(root, work, state, plan, compute)
        if reanchor is None:
            raise QualityStop(PROGRESSIVE_STOPS[version])
    if reanchor is not None:
        _, stage, result = reanchor
        opening = result
    else:
        opening = result = primary_attempt(root, work, plan, state, stage, compute)
    candidate_first = plan.get("candidate_first", False)
    primary_supported = supports_primary(plan)
    reserve_started = any((work / name).is_file() for name in ("calibration_1_clock.json", "candidate_1_clock.json",
                                                             "progressive_attempt_1.json"))
    primary_tried = False
    rescue = ce_extension = None
    for attempt in (0, 1):
        if attempt == 1:
            reload_before_pruning_retry(root, plan)
            if result["candidate"].get("checkpoint"):
                if primary_supported:
                    reclaim_failed_primary_recovery(root, work, plan, state, opening_stage, result)
                result = primary_attempt(root, work, plan, state, opening_stage, compute, result)
            control_passed = result["control"]["passed"]
            stage = reserve_stage(stage, plan, control_passed)
            result = run_attempt(root, work, plan, state, stage, compute, attempt,
                                 control_first=not control_passed and not candidate_first)
        if result["passed"]:
            break
        reload_before_pruning_retry(root, plan)
        if candidate_first and not plan.get("continuous_compact_recovery") and result["candidate"]["passed"]:
            from pruning_progressive_ce import run_extension

            ce_extension = run_extension(root, work, state, plan, stage, result, compute, attempt=attempt)
            if ce_extension is not None:
                ce_plan, result = ce_extension
                break
        if (attempt == 0 and primary_supported and (not reserve_started or (work / PRIMARY_DIRECTORY / "plan.json").is_file())
                and result["candidate"].get("checkpoint") and result["control"] == SKIPPED_CONTROL):
            primary_tried = True
            rescue = run_rescue(root, work, state, plan, stage, result, compute, attempt=0)
            if rescue is not None:
                break
    if not result["passed"] and rescue is None:
        if candidate_first and result["candidate"].get("checkpoint") and result["control"] == SKIPPED_CONTROL:
            rescue = run_rescue(root, work, state, plan, stage, result, compute)
        if (rescue is None and primary_supported and not primary_tried and opening["candidate"].get("checkpoint")
                and opening["control"] == SKIPPED_CONTROL):
            rescue = run_rescue(root, work, state, plan, opening_stage, opening, compute, attempt=0)
            if rescue is not None:
                attempt, stage = 0, opening_stage
        if rescue is None:
            reload_before_pruning_retry(root, plan)
            previous = state.get("deadline_policy", {}).get("progressive", {})
            if (version >= 3 and candidate_first and previous.get("work") == PROGRESSIVE_WORK[version]
                    and plan.get("stage3_only") is not True
                    and plan.get("source") == state.get("checkpoint")):
                from pruning_progressive_reanchor import run_reanchor

                required = [space for attempt_number, recipe, decision in ((0, opening_stage, opening), (1, stage, result))
                            if (space := pending_rescue_space(root, work, state, plan, recipe, decision,
                                                              compute.deadline, attempt=attempt_number)) is not None]
                if required:
                    check_resources(root, minimum_free=min(required))
                reanchor = run_reanchor(root, work, state, plan, compute)
            if reanchor is None:
                if candidate_first and result["candidate"].get("checkpoint") and result["control"] == SKIPPED_CONTROL:
                    rescue = run_rescue(root, work, state, plan, stage, result, compute, attempt=LATE_RESERVE)
                    if rescue is None:
                        rescue = run_ema(root, work, state, plan, stage, result, compute)
                    if rescue is None:
                        rescue = run_batch(root, work, state, plan, stage, result, compute)
                if rescue is None:
                    from pruning_progressive_opening import run_opening

                    reanchor = run_opening(root, work, state, plan, compute)
                if rescue is None and reanchor is None and plan.get("stage3_only") is True:
                    from pruning_progressive_protected_fallback import (
                        run_protected_fallback,
                    )

                    reanchor = run_protected_fallback(root, work, state, plan, compute,
                                                     enabled=settings.get("progressive_protected_width_fallback") is True)
            if reanchor is not None:
                _, stage, result = reanchor
                attempt = 0
            elif rescue is None:
                raise QualityStop(PROGRESSIVE_STOPS[version])
    endpoint = result.get("endpoint", stage.end)
    if rescue is not None:
        rescue_plan, result = rescue
        endpoint = paired_tail_endpoint(rescue_plan, result["candidate"])
    if ce_extension is not None:
        endpoint = ce_plan["end"]
    actual_plan = plan if reanchor is None else reanchor[0]
    if reanchor is not None:
        endpoint = result.get("recovery_end", endpoint)
    request = settings["progressive_pruning"]
    now = time.time()
    windows = pace_evidence(root, state, request, result["net"], now, plan["deadline"], plan["total"])
    milestone = feasible_milestone(windows, state["live_weights"] - result["net"], plan["total"], max(0., plan["deadline"] - now))
    proof = {"stage": asdict(stage), "attempt": attempt, "decision_sha256": recipe_digest(result),
             "registration_sha256": plan["registration_sha256"], "windows": windows,
             "feasible_milestone": milestone,
             "sustained_speedup": len(windows) == 2 and all(row["faster_than_baseline"] for row in windows)}
    if version != 1:
        proof["work"] = PROGRESSIVE_WORK[version]
        recovered = any(value is not None for value in (ce_extension, rescue, reanchor))
        proof["quality_streak"] = 0 if recovered else quality_streak(plan, state, result, attempt)
        if (attempt == 1 and not recovered and plan.get("stage2_scope_predecessor_sha256")
                and measured_rejection(opening)):
            proof["scope_reserve_rejection_sha256"] = recipe_digest(opening)
        if plan.get("wide_dose_growth") is True and reanchor is None:
            proof["wide_dose_growth"] = True
        if retains_wide_reserve(plan, attempt):
            proof["retained_wide_dose"] = True
        if (ceiling := dose_ceiling(plan, state, attempt, opening)) is not None:
            proof["dose_ceiling"] = ceiling
        if (ceiling := cut_ceiling(plan, state, attempt, opening)) is not None:
            proof["cut_ceiling"] = ceiling
        if (review := next_width_review(plan, state, attempt, opening)) is not None:
            proof["stage3_width_review_after"] = review
        if attempt == 1 and not recovered and (bracket := compact_bracket_digest(plan, opening, result)) is not None:
            proof["compact_bracket_sha256"] = bracket
    if rescue is not None:
        proof["rescue_sha256"] = recipe_digest(rescue_plan)
        if rescue_plan.get("attempt") == LATE_RESERVE:
            proof["late_reserve_rescue"] = True
        if rescue_plan.get("attempt") == LATE_RESERVE_EMA:
            proof["late_reserve_ema"] = True
        if rescue_plan.get("attempt") == LATE_RESERVE_BATCH:
            proof["late_reserve_batch128"] = True
    if plan.get("four_cut_tail") is True:
        proof["four_cut_tail"] = True
    if "dose_pace_review_after" in plan:
        proof["dose_pace_review_after"] = plan["dose_pace_review_after"]
    if "live_stage2_cut_fraction" in actual_plan:
        proof["live_stage2_cut_fraction"] = actual_plan["live_stage2_cut_fraction"]
    if "max_layer_cut_fraction" in actual_plan:
        proof["max_layer_cut_fraction"] = actual_plan["max_layer_cut_fraction"]
    pruning_policy = protected_pruning_policy(actual_plan)
    if pruning_policy:
        proof.update(pruning_policy, control_checkpoint=result["control"]["checkpoint"])
    if "stage3_opening_audit_sha256" in actual_plan:
        proof["stage3_only"] = True
    if "training_seed" in actual_plan:
        proof["training_seed"] = actual_plan["training_seed"]
    if "grad_accum_steps" in actual_plan:
        proof["grad_accum_steps"] = actual_plan["grad_accum_steps"]
    if "fixed_recovery_grad_accum_steps" in actual_plan:
        proof["fixed_recovery_grad_accum_steps"] = actual_plan["fixed_recovery_grad_accum_steps"]
    if "allocation_tail_sha256" in actual_plan:
        proof["allocation_tail_sha256"] = actual_plan["allocation_tail_sha256"]
    if "rewarm_sha256" in actual_plan:
        proof["rewarm_sha256"] = actual_plan["rewarm_sha256"]
    if "compact_sha256" in actual_plan:
        proof["compact_sha256"] = actual_plan["compact_sha256"]
    if "compact_tail_sha256" in actual_plan:
        proof["compact_tail_sha256"] = actual_plan["compact_tail_sha256"]
    if "cadence_tail_sha256" in actual_plan:
        proof["cadence_tail_sha256"] = actual_plan["cadence_tail_sha256"]
    if "opening_audit_sha256" in actual_plan:
        proof["opening_audit_sha256"] = actual_plan["opening_audit_sha256"]
    if "signed_repair_net" in actual_plan:
        proof["signed_repair_net"] = actual_plan["signed_repair_net"]
    if "protected_width_fallback_sha256" in actual_plan:
        from pruning_progressive_protected_fallback import protected_width_review

        proof.update(protected_width_fallback_sha256=actual_plan["protected_width_fallback_sha256"],
                     stage3_width_review_after=protected_width_review(state), stage2_second_cut=False)
    if reanchor is None and (stage2_enabled := stage2_second_cut_result(plan, state, attempt)) is not None:
        proof["stage2_second_cut"] = stage2_enabled
        offsets = stage2_offsets(plan, attempt)
        if len(offsets) > 1:
            proof["stage2_live_offsets"] = list(offsets)
        if (maximum := stage2_max_count(plan, attempt)) is not None:
            proof["live_stage2_max_count"] = maximum
    if ce_extension is not None:
        proof["paired_ce_sha256"] = recipe_digest(ce_plan)
    reason = "progressive_fixed_mask_tail" if rescue is not None or ce_extension is not None else "progressive_paired_holdout"
    if reanchor is not None:
        proof["reanchor_sha256"] = result["reanchor_sha256"]
        if "comparison_inputs" in result:
            proof["comparison_inputs"] = result["comparison_inputs"]
        reason = reanchor_acceptance_reason(reanchor[0])
    picked = {"checkpoint": result["candidate"]["checkpoint"], "step": endpoint, "budget_per_cut": SIGNED_BUDGET,
              "cut_cadence": stage.cuts, "reason": reason, "recovery": {
                  "checkpoint": result["candidate"]["checkpoint"], "status": "progressive_verified", "attempt": attempt,
                  "recipe": {"max_loss": plan["max_loss"], "min_top1": plan["min_top1"]}}}
    clock = work / "cycle_clock.json"
    if not clock.is_file():
        record(clock, plan["clock"])
    accepted = publish(root, cycle_work, state, settings, compute, clock, recent(root, state["cycle"]), plan, picked,
                       {"active": "progressive", "bounded": True, "progressive": proof})
    if not committed_before(cycle_work, accepted, plan["deadline"], filename=COMMIT, check_rename_time=True):
        raise DeadlineReached("The progressive acceptance missed the cutoff witness")
    if (version in (3, 4) and reason in ("progressive_paired_holdout", "progressive_lower_rate_recovery_pair",
                                       "progressive_stage2_allocation_pair", "progressive_opening_only_pair")
            and actual_plan["source"] == actual_plan["parent"]
            and promote_prefetched_branch_files(Path(accepted["checkpoint"]), native_branch_cache(root))):
        print(f"Promoted prefetched branch files for {accepted['checkpoint']}", flush=True)
    return accepted


def verify_incumbent_rejection(root, work, plan, state, stage, result):
    candidate, control = result["candidate"], result["control"]
    control_key = comparison_control_key(plan, stage, result.get("endpoint", stage.end))
    if (result["stage"] != asdict(stage) or candidate != read(work / "progressive_candidate_0.json")
            or control not in (SKIPPED_CONTROL, SKIPPED_STAGE2_CONTROL)
            and control != read(work / f"progressive_control_{control_key}.json")):
        raise ValueError("The primary stage rejection differs from its measured arms")
    rotation = work / "progressive_rejected_rotation.json"
    if rotation.is_file():
        witness = {"result_sha256": recipe_digest(result), "checkpoint": candidate.get("checkpoint")}
        if not witness["checkpoint"] or read(rotation) != witness:
            raise ValueError("The rotated primary stage differs from its recorded rejection")
    elif verify_decision(root, plan, state, stage, candidate, control) != result:
        raise ValueError("The primary stage rejection differs from its replayed decision")


def reanchor_acceptance_reason(plan):
    if "protected_width_fallback_sha256" in plan:
        from pruning_progressive_protected_fallback import REASON

        return REASON
    if protected_pruning_policy(plan):
        from pruning_progressive_compact_challenger import (
            CHALLENGER_REASONS,
            NEW_STREAM_ATTEMPT,
            PROTECTED_ATTEMPT,
            SIGNED_REPAIR_ATTEMPT,
            STAGE3_ATTEMPT,
            WARM_ATTEMPT,
        )

        if "signed_repair_pair_sha256" in plan:
            return CHALLENGER_REASONS[SIGNED_REPAIR_ATTEMPT]
        if "stage3_opening_audit_sha256" in plan:
            return CHALLENGER_REASONS[STAGE3_ATTEMPT]
        if "preceding_fixed_rejection_sha256" in plan:
            return CHALLENGER_REASONS[WARM_ATTEMPT if "rewarm_sha256" in plan else NEW_STREAM_ATTEMPT]
        if "measured_larger_rejection_sha256" in plan:
            return CHALLENGER_REASONS[PROTECTED_ATTEMPT]
    if "opening_audit_sha256" in plan:
        return "progressive_opening_only_pair"
    if plan.get("batch_headroom") is True:
        if "cadence_tail_sha256" in plan:
            return CAPPED_RECOVERY_ACCEPTANCE
        if "capped_rejection_sha256" in plan:
            return "progressive_layer_capped_cadence_pair"
        if "accumulated_rejection_sha256" in plan:
            return "progressive_layer_capped_pair"
        if "reserve_rejection_sha256" in plan:
            return "progressive_batch_accumulated_pair"
        if "wide_rejection_sha256" in plan:
            return "progressive_batch_headroom_reserve_pair"
        return "progressive_batch_headroom_wide_pair"
    if "seed_retrial" in plan:
        return "progressive_seed_retrial_pair"
    if "continuous_retrial" in plan:
        return "progressive_continuous_retrial_pair"
    if "incumbent_four_rejection_sha256" in plan:
        if "compact_tail_sha256" in plan:
            return FOUR_CUT_RECOVERY_ACCEPTANCE
        return "progressive_batch128_four_cut_incumbent_pair"
    if "compact_tail_sha256" in plan:
        if plan.get("incumbent_compact") is True:
            return "progressive_batch128_compact_incumbent_recovery_pair"
        return "progressive_compact_recovery_pair"
    if "compact_sha256" in plan:
        return "progressive_compact_pair"
    if plan.get("incumbent_compact") is True:
        return "progressive_batch128_compact_incumbent_pair"
    if plan.get("incumbent_batch128") is True:
        return "progressive_batch128_incumbent_pair"
    if "rewarm_sha256" in plan:
        return "progressive_rewarm_pair"
    if "allocation_tail_sha256" in plan:
        return "progressive_stage2_allocation_recovery_pair"
    if "rejected_lower_rate_sha256" in plan:
        return "progressive_stage2_allocation_pair"
    if "failed_reanchor_sha256" in plan:
        return "progressive_lower_rate_recovery_pair"
    if "after_headroom_recovery_sha256" in plan:
        return "progressive_after_headroom_recovery_pair"
    return "progressive_reanchored_pair"


def verify_reanchored_pending(work, stage_work, state, pending, original, proof, cutoff):
    from pruning_progressive_compact_challenger import (
        CHALLENGER_REASONS,
        verified_challenger,
    )
    from pruning_progressive_opening import replay_opening
    from pruning_progressive_protected_fallback import (
        protected_width_review,
        replay_protected_fallback,
    )
    from pruning_progressive_reanchor import replay_reanchor

    challenger = next((name for name, reason in CHALLENGER_REASONS.items() if reason == pending["reason"]), None)
    protected_fallback = "protected_width_fallback_sha256" in proof
    if protected_fallback:
        plan, stage, result = replay_protected_fallback(work.parent, stage_work, state, original)
    elif challenger is not None:
        plan, stage, result = verified_challenger(work.parent, stage_work, state, original, attempt=challenger)
    else:
        replay = replay_opening if "opening_audit_sha256" in proof else replay_reanchor
        plan, stage, result = replay(work.parent, stage_work, state, original)
    previous = state.get("deadline_policy", {}).get("progressive", {})
    allowed_ceilings = (effective_dose_ceiling(previous), previous.get("dose_ceiling"))
    expected_policy = protected_pruning_policy(plan)
    if "stage3_opening_audit_sha256" in plan:
        expected_policy["stage3_only"] = True
    if (pending["reason"] != reanchor_acceptance_reason(plan) or proof.get("attempt") != 0 or proof.get("quality_streak") != 0
            or protected_pruning_policy(proof) != expected_policy
            or ("control_checkpoint" in proof or "comparison_inputs" in result)
            and proof.get("control_checkpoint") != result["control"]["checkpoint"]
            or proof.get("comparison_inputs") != result.get("comparison_inputs")
            or proof.get("training_seed") != plan.get("training_seed")
            or proof.get("grad_accum_steps") != plan.get("grad_accum_steps")
            or proof.get("fixed_recovery_grad_accum_steps") != plan.get("fixed_recovery_grad_accum_steps")
            or proof.get("live_stage2_cut_fraction") != plan.get("live_stage2_cut_fraction")
            or proof.get("max_layer_cut_fraction") != plan.get("max_layer_cut_fraction")
            or proof.get("allocation_tail_sha256") != plan.get("allocation_tail_sha256")
            or proof.get("rewarm_sha256") != plan.get("rewarm_sha256")
            or proof.get("compact_sha256") != plan.get("compact_sha256")
            or proof.get("compact_tail_sha256") != plan.get("compact_tail_sha256")
            or proof.get("cadence_tail_sha256") != plan.get("cadence_tail_sha256")
            or proof.get("opening_audit_sha256") != plan.get("opening_audit_sha256")
            or proof.get("signed_repair_net") != plan.get("signed_repair_net")
            or proof.get("protected_width_fallback_sha256") != plan.get("protected_width_fallback_sha256")
            or protected_fallback and (proof.get("stage2_second_cut") is not False
                                       or proof.get("stage3_width_review_after") != protected_width_review(state))
            or any(key in proof for key in ("rescue_sha256", "paired_ce_sha256", "retained_wide_dose", "wide_dose_growth",
                                           "compact_bracket_sha256", "stage2_live_offsets"))
            or proof["reanchor_sha256"] != result["reanchor_sha256"] or proof["decision_sha256"] != recipe_digest(result)
            or proof["registration_sha256"] != original["registration_sha256"] or asdict(stage) != proof["stage"]
            or proof.get("dose_ceiling") not in allowed_ceilings or proof.get("cut_ceiling") != previous.get("cut_ceiling")
            or not result["passed"] or plan["parent"] != state["checkpoint"] or pending["previous_checkpoint"] != state["checkpoint"]
            or result["candidate"]["checkpoint"] != pending["checkpoint"]
            or result.get("recovery_end", result.get("endpoint", stage.end)) != pending["step"]
            or result["net"] != pending["net_removed"] or state["live_weights"] - pending["live_weights"] != result["net"]):
        raise ValueError("Pending progressive checkpoint disagrees with its reanchored pair")
    return committed_before(work, pending, original["deadline"], cutoff=cutoff, filename=COMMIT, check_rename_time=True)


def verify_pending(work, state, pending, cutoff):
    proof = pending["deadline_policy"]["progressive"]
    if "signed_repair_net" in proof and "reanchor_sha256" not in proof:
        raise ValueError("A signed-repair dose requires its recorded paired recovery")
    namespace = proof.get("work", "progressive")
    if namespace not in PROGRESSIVE_WORK.values():
        raise ValueError("Pending progressive checkpoint uses an unregistered work directory")
    if namespace == PROGRESSIVE_WORK[5]:
        from pruning_final import verify_pending as verify_final_pending

        return verify_final_pending(work, state, pending, cutoff)
    stage_work = work / namespace
    plan = read(stage_work / "progressive_plan.json")
    if "cadence_policy" in plan or "cadence_policy" in proof:
        from pruning_dense_cadence import verify_cadence_pending

        return verify_cadence_pending(work, state, pending, cutoff, plan)
    policy = protected_pruning_policy(plan)
    protected_widths = STAGE3_WIDTHS if policy.get("stage3_only") else (SHORT_CUTS,)
    if plan.get("work", "progressive") != namespace:
        raise ValueError("Pending progressive checkpoint disagrees with its registered work directory")
    if "bind_control_schedule" in plan and (plan["bind_control_schedule"] is not True
            or plan.get("compact_width_growth") is not True or "incumbent_cuts" not in plan):
        raise ValueError("The registered control schedule key requires a compact width comparison")
    if "control_strict_window_only" in plan and (
        plan["control_strict_window_only"] is not True or not policy
        or plan["stage"]["cuts"] not in protected_widths or plan.get("continuous_compact_recovery") is not True
        or plan.get("decision_holdout_only") is not True or plan.get("early_control_holdout_every") != 2 * RECOVERY_INTERVAL
        or not plan.get("control_source_holdout_sha256")
    ):
        raise ValueError("A terminal-only strict control requires its protected compact schedule")
    if "continue_feasible_window" in plan and (plan["continue_feasible_window"] is not True
            or plan.get("continuous_compact_recovery") is not True or plan.get("stop_infeasible") is not True):
        raise ValueError("A feasible-window policy requires the registered continuous compact schedule")
    if (proof.get("four_cut_tail") is not plan.get("four_cut_tail") or "four_cut_tail" in plan
            and (plan["four_cut_tail"] is not True or not can_register_four_cut_tail(plan, state))):
        raise ValueError("The four-cut recovery policy lacks its accepted predecessor")
    if "compact_rescue_max_ce" in plan:
        compact_rescue_ce_limit(plan, state)
    four_cut_followup = None
    if "four_cut_dose_probe" in plan:
        from pruning_progressive_compact_dose import repeated_compact_dose_followup

        if (plan["four_cut_dose_probe"] is not True or plan.get("four_cut_tail") is not True
                or plan.get("previous_comparison_sha256") != recipe_digest(state) or "incumbent_target" not in plan):
            raise ValueError("The four-cut dose probe lacks its registered comparison and incumbent")
        quality = plan["min_top1"], plan["max_loss"], plan["total"]
        trial = Stage(**plan["stage"])
        four_cut_followup = repeated_compact_dose_followup(work.parent, state, plan["deadline"], quality=quality)
        if four_cut_followup != (trial, reserve_stage(trial, plan, False)):
            raise ValueError("The four-cut dose probe differs from its witnessed comparison")
    if "slower_dose_probe_sha256" in plan:
        from pruning_progressive_compact_dose import slower_compact_probe_fallback

        quality = plan["min_top1"], plan["max_loss"], plan["total"]
        if (plan["slower_dose_probe_sha256"] != recipe_digest(state) or plan.get("four_cut_tail") is not True
                or slower_compact_probe_fallback(work.parent, state, plan["deadline"], quality=quality) != Stage(**plan["stage"])):
            raise ValueError("The slower dose probe does not qualify its registered incumbent")
    pace_review = state["cycle"] + 4 if "slower_dose_probe_sha256" in plan else registered_pace_review(state, plan)
    if (plan.get("dose_pace_review_after") != pace_review or proof.get("dose_pace_review_after") != pace_review
            or any("dose_pace_review_after" in record and type(record["dose_pace_review_after"]) is not int
                   for record in (plan, proof))
            or pace_review is not None and (plan.get("four_cut_tail") is not True
                                             or any(key in plan for key in ("incumbent_target", "incumbent_cuts")))):
        raise ValueError("The compact dose pace review changed on acceptance")
    if "reanchor_sha256" in proof:
        return verify_reanchored_pending(work, stage_work, state, pending, plan, proof, cutoff)
    if plan["stage"]["cuts"] == EXTENDED_STAGE3_CUTS and policy.get("stage3_only") is not True:
        raise ValueError("The thirteen-cut schedule requires protected Stage 3 pruning")
    previous_policy = continued_pruning_policy(state.get("deadline_policy", {}).get("progressive", {}))
    if policy != previous_policy or policy != protected_pruning_policy(proof) or policy and plan["stage"]["cuts"] not in protected_widths:
        raise ValueError("Pending progressive checkpoint uses a different protected cut schedule")
    if proof.get("training_seed") != plan.get("training_seed"):
        raise ValueError("Pending progressive checkpoint uses a different training seed")
    if proof.get("grad_accum_steps") != plan.get("grad_accum_steps"):
        raise ValueError("Pending progressive checkpoint uses a different gradient accumulation count")
    if proof.get("fixed_recovery_grad_accum_steps") != plan.get("fixed_recovery_grad_accum_steps"):
        raise ValueError("Pending progressive checkpoint uses a different fixed-mask recovery accumulation count")
    if (proof.get("live_stage2_cut_fraction") != plan.get("live_stage2_cut_fraction")
            or state.get("deadline_policy", {}).get("progressive", {}).get("live_stage2_cut_fraction")
            != plan.get("live_stage2_cut_fraction")):
        raise ValueError("Pending progressive checkpoint uses a different stage 2 allocation")
    if (proof.get("max_layer_cut_fraction") != plan.get("max_layer_cut_fraction")
            or state.get("deadline_policy", {}).get("progressive", {}).get("max_layer_cut_fraction")
            != plan.get("max_layer_cut_fraction")):
        raise ValueError("Pending progressive checkpoint uses a different layer cut limit")
    previous_work = state.get("deadline_policy", {}).get("progressive", {}).get("work")
    if (namespace in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]) and plan["source"] != plan["parent"]
            or namespace == PROGRESSIVE_WORK[4] and previous_work != namespace):
        verify_headroom_request(work.parent, state, {**plan, "warm_anchor": plan["source"]}, plan["deadline"])
    stage = Stage(**plan["stage"])
    previous = state.get("deadline_policy", {}).get("progressive", {})
    slower_width = None
    if "slower_stage3_width_sha256" in plan:
        from pruning_progressive_stage3 import slower_width_reserve

        quality = plan["min_top1"], plan["max_loss"], plan["total"]
        slower_width = slower_width_reserve(work.parent, state, plan["deadline"], quality=quality)
        if (slower_width != (stage, plan["slower_stage3_width_sha256"]) or not plan.get("candidate_first")
                or plan.get("continuous_compact_recovery") is not True or plan["source"] != state["checkpoint"]
                or previous.get("registration_sha256") != plan["registration_sha256"]
                or any(key in plan for key in ("stage3_width_growth", "incumbent_target", "incumbent_cuts", "incumbent_lr"))):
            raise ValueError("The narrower schedule lacks its observed throughput comparison")
    slower_dose = None
    if "slower_stage3_dose_sha256" in plan:
        from pruning_progressive_stage3 import slower_dose_reserve

        quality = plan["min_top1"], plan["max_loss"], plan["total"]
        slower_dose = slower_dose_reserve(work.parent, state, plan["deadline"], quality=quality)
        if (slower_dose != (stage, plan["slower_stage3_dose_sha256"]) or not plan.get("candidate_first")
                or plan.get("continuous_compact_recovery") is not True or plan["source"] != state["checkpoint"]
                or previous.get("registration_sha256") != plan["registration_sha256"]
                or any(key in plan for key in ("stage3_width_growth", "incumbent_cuts", "incumbent_target", "incumbent_lr",
                                               "slower_stage3_width_sha256", "stage3_dose_predecessor_sha256"))):
            raise ValueError("The reduced dose lacks its observed throughput comparison")
    scoped_reserve = reserve_stage(stage, plan, False) if same_scope_reserve(plan) and plan.get("stage2_second_cut") else stage
    scoped_stage = stage2_second_cut_stage(state) if "stage2_second_cut" in plan else None
    if slower_width is not None and scoped_stage is not None and previous.get("stage2_second_cut") is True:
        scoped_stage = replace(scoped_stage, cuts=stage.cuts)
    if slower_dose is not None and scoped_stage is not None and previous.get("stage2_second_cut") is True:
        scoped_stage = replace(scoped_stage, target=stage.target)
    scoped_calibration = "joint_reserve_calibration" if stage2_dose_reserve(plan) else "shared_reserve_calibration"
    other_calibration = "shared_reserve_calibration" if stage2_dose_reserve(plan) else "joint_reserve_calibration"
    if "stage2_second_cut" in plan and (
            plan["stage2_second_cut"] is not True or namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4])
            or plan.get("candidate_first") is not True or plan.get("continuous_compact_recovery") is not True
            or plan["source"] != state["checkpoint"] or previous.get("registration_sha256") != plan["registration_sha256"]
            or scoped_reserve != scoped_stage or plan.get(scoped_calibration) is not True or other_calibration in plan
            or same_scope_reserve(plan) and previous.get("stage2_second_cut") is not True
            or not stage2_width_reserve(plan) and ("incumbent_cuts" in plan or "stage3_width_growth" in plan)
            or not stage2_dose_reserve(plan) and "incumbent_target" in plan or "incumbent_lr" in plan):
        raise ValueError("The stage 2 comparison lacks its qualified predecessor and reserve")
    if "stage2_control_precheck" in plan and (plan["stage2_control_precheck"] is not True
            or plan.get("stage2_second_cut") is not True):
        raise ValueError("A Stage 2 control precheck requires its registered live scope")
    previous_offsets = stage2_offsets(previous)
    scope_witness = plan.get("stage2_scope_predecessor_sha256")
    if scope_witness is not None:
        from pruning_progressive_stage3 import stage2_scope_probe

        quality = plan["min_top1"], plan["max_loss"], plan["total"]
        scope_proposal = stage2_scope_probe(work.parent, state, plan["deadline"], quality=quality)
        if (scope_proposal is None or scope_proposal[:2] != (stage, scope_witness)
                or previous_offsets != STAGE2_OPEN_OFFSETS or scoped_reserve != stage
                or width_review_after(state) is not None or slower_width is not None or slower_dose is not None):
            raise ValueError("Expanded Stage 2 scope lacks a measured same-dose predecessor")
    expected_offsets = expected_reserve = None
    if plan.get("stage2_second_cut") is True and (scope_witness is not None or previous_offsets == STAGE2_EXPANDED_OFFSETS):
        expected_offsets = list(STAGE2_EXPANDED_OFFSETS)
        if not same_scope_reserve(plan):
            expected_reserve = list(STAGE2_OPEN_OFFSETS)
    if (plan.get("stage2_live_offsets") != expected_offsets or plan.get("stage2_reserve_offsets") != expected_reserve
            or scope_witness is not None and (expected_reserve is None or not plan.get("stage2_second_cut"))):
        raise ValueError("The Stage 2 trial changed its primary or reserve cut offsets")
    if "stage2_early_mask_guard" in plan and (plan["stage2_early_mask_guard"] is not True or expected_offsets is None):
        raise ValueError("Early Stage 2 mask rejection requires its registered added cuts")
    bracket = plan.get("stage3_dose_bracket") is True
    if "stage3_dose_bracket" in plan and (not bracket or not stage2_dose_reserve(plan)):
        raise ValueError("A protected dose bracket requires its measured same-scope comparison")
    sixty_percent = plan.get("stage3_sixty_percent_dose") is True
    if "stage3_sixty_percent_dose" in plan and (not sixty_percent or not stage2_dose_reserve(plan)
            or 5 * stage.target < 8 * scoped_reserve.target):
        raise ValueError("A sixty-percent dose increase requires its measured same-scope reserve")
    fixed_stage2 = plan.get("stage3_fixed_stage2_dose") is True
    previous_maximum = previous.get("live_stage2_max_count") if plan.get("stage2_second_cut") is True else None
    expected_maximum = previous_maximum
    if "stage3_fixed_stage2_dose" in plan:
        from sparsify.pruning.reconstruction import stage2_cut_limit

        if not fixed_stage2 or not (stage2_dose_reserve(plan) and plan.get("stage2_second_cut") is True):
            raise ValueError("A fixed Stage 2 quota requires a registered same-scope dose increase")
        expected_maximum = stage2_cut_limit(scoped_reserve.target, plan["live_stage2_cut_fraction"], previous_maximum)
    if (plan.get("live_stage2_max_count") != expected_maximum
            or plan.get("stage2_reserve_max_count") != (previous_maximum if fixed_stage2 else None)):
        raise ValueError("The registered arms changed their absolute Stage 2 quota")
    use_scope_reserve = plan.get("use_stage2_scope_reserve") is True
    if "use_stage2_scope_reserve" in plan and (not use_scope_reserve or previous.get("attempt") != 1
            or "scope_reserve_rejection_sha256" not in previous or not (
                stage2_dose_reserve(plan) or "stage3_paired_predecessor_sha256" in plan)):
        raise ValueError("A Stage 2 scope reserve can only justify a measured dose or width increase")
    if "stage3_dose_predecessor_sha256" in plan:
        from pruning_progressive_stage3 import stage3_dose_probe

        quality = plan["min_top1"], plan["max_loss"], plan["total"]
        proposal = stage3_dose_probe(work.parent, state, plan["deadline"], quality=quality, bracket=bracket,
                                     sixty_percent=sixty_percent, allow_scope_reserve=use_scope_reserve,
                                     fixed_stage2=fixed_stage2)
        if (plan.get("stage2_second_cut") is not True or not stage2_dose_reserve(plan) or width_review_after(state) is not None
                or proposal != (stage, scoped_reserve, plan["stage3_dose_predecessor_sha256"])
                or any(key in plan for key in ("stage3_width_growth", "incumbent_cuts", "incumbent_lr", "interpolated_dose",
                                               "slower_stage3_width_sha256", "slower_stage3_dose_sha256"))):
            raise ValueError("The protected dose trial lacks its observed signed capacity and same-scope reserve")
    stage3_pair = False
    if "stage3_paired_predecessor_sha256" in plan:
        from pruning_progressive_stage3 import accepted_width_pair

        quality = plan["min_top1"], plan["max_loss"], plan["total"]
        incumbent_width = STAGE3_WIDTH_RESERVES.get(stage.cuts)
        witness = accepted_width_pair(work.parent, state, plan["deadline"], quality=quality, prior_cuts=incumbent_width,
                                       allow_scope_reserve=use_scope_reserve)
        if plan.get("stage3_width_growth") is not True or witness is None or witness != plan["stage3_paired_predecessor_sha256"]:
            raise ValueError("The stage 3 width comparison lost its committed paired predecessor")
        stage3_pair = True
    if "stage3_width_growth" in plan:
        if (plan["stage3_width_growth"] is not True or policy.get("stage3_only") is not True
                or namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4])
                or previous.get("registration_sha256") != plan["registration_sha256"]
                or plan["source"] != state["checkpoint"] or plan.get("candidate_first") is not True
                or plan.get("continuous_compact_recovery") is not True
                or plan.get("incumbent_cuts") != STAGE3_WIDTH_RESERVES.get(stage.cuts)
                or plan.get("shared_reserve_calibration") is not True
                or stage.cuts in STAGE3_COMPACT_WIDTHS and not stage3_pair
                or (plan.get("stage2_second_cut") is True) != (previous.get("stage2_second_cut") is True)
                or "joint_reserve_calibration" in plan
                or stage != stage3_width_challenger(state, measured_pair=stage3_pair, max_width=stage.cuts,
                                                    allow_scope_reserve=use_scope_reserve)):
            raise ValueError("The stage 3 width comparison lacks its qualified predecessor and reserve")
    elif policy.get("stage3_only") is True and previous.get("stage", {}).get("cuts") != stage.cuts and slower_width is None:
        raise ValueError("Stage 3 width changed without a registered comparison")
    if "defer_unmeasured_width_retry" in plan and (plan["defer_unmeasured_width_retry"] is not True
            or plan.get("stage3_width_growth") is not True):
        raise ValueError("A protected width review requires its frozen width comparison")
    if "compact_width_growth" in plan:
        version = 3 if namespace == PROGRESSIVE_WORK[3] else 4
        if (plan["compact_width_growth"] is not True or namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4])
                or plan.get("candidate_first") is not True or plan.get("continuous_compact_recovery") is not True
                or previous.get("registration_sha256") != plan["registration_sha256"]
                or plan["source"] != state["checkpoint"]):
            raise ValueError("The compact width comparison lacks its qualified predecessor")
        expected = next_stage(previous, state["step"], version=version, grow_compact=True)
        deferred = plan.get("width_deferred") is True
        if (expected.cuts != COMPACT_CUTS or stage != (replace(expected, cuts=SHORT_CUTS) if deferred else expected)
                or (deferred and "incumbent_cuts" in plan)
                or (not deferred and (plan.get("incumbent_cuts") != SHORT_CUTS or plan.get("shared_reserve_calibration") is not True
                                      or "joint_reserve_calibration" in plan))):
            raise ValueError("The compact width comparison differs from its registered reserve")
    interpolated = plan.get("interpolated_dose") is True
    if retains_wide_reserve(plan, 1) or interpolated:
        previous = state.get("deadline_policy", {}).get("progressive", {})
        if (previous.get("registration_sha256") != plan["registration_sha256"]
                or stage.start != state["step"] or plan["source"] != state["checkpoint"]
                or reserve_stage(stage, plan, False) != replace(Stage(**previous["stage"]), start=stage.start)):
            name = "interpolated" if interpolated else "wide"
            raise ValueError(f"The {name} dose reserve differs from the accepted predecessor")
        if interpolated and (stage.target != growth_target(plan["incumbent_target"], effective_dose_ceiling(previous), interpolate=True)
                             or stage.target >= growth_target(plan["incumbent_target"], None)):
            raise ValueError("The interpolated dose differs from the witnessed ceiling")
        if not interpolated and stage.cuts != 30:
            raise ValueError("The wide dose reserve requires 30 cuts")
    if "incumbent_cuts" in plan:
        previous = state.get("deadline_policy", {}).get("progressive", {})
        if (previous.get("registration_sha256") != plan["registration_sha256"] or stage.start != state["step"]
                or reserve_stage(stage, plan, False) != replace(Stage(**previous["stage"]), start=stage.start)):
            raise ValueError("The short reserve differs from the accepted predecessor")
    if "incumbent_from_cycle" in plan:
        recovered = "incumbent_lr" in plan
        inherited = historical_dose_reserve(work.parent, state, stage, plan["registration_sha256"], plan["deadline"],
                                            allow_recovered=recovered and namespace == PROGRESSIVE_WORK[3])
        if (stage.cuts != 15 or recovered and (namespace != PROGRESSIVE_WORK[3] or "previous_comparison_sha256" in plan
                                              or stage.start != state["step"] or plan["source"] != state["checkpoint"])
                or inherited != (reserve_stage(stage, plan, False), plan["incumbent_from_cycle"])):
            raise ValueError("The carried dose differs from the witnessed acceptance")
    if "previous_comparison_sha256" in plan:
        previous = state.get("deadline_policy", {}).get("progressive", {})
        quality = plan["min_top1"], plan["max_loss"], plan["total"]
        followup = four_cut_followup or accepted_dose_followup(work.parent, state, plan["deadline"], quality=quality)
        if (previous.get("work") != namespace or previous.get("registration_sha256") != plan["registration_sha256"]
                or plan["source"] != state["checkpoint"] or plan["previous_comparison_sha256"] != recipe_digest(state)
                or followup is None or followup[0] != stage
                or followup[1] is None and "incumbent_lr" in plan
                or followup[1] is not None and followup[1] != reserve_stage(stage, plan, False)):
            raise ValueError("The follow-up dose differs from the last witnessed comparison")
    elif "incumbent_lr" in plan and "incumbent_from_cycle" not in plan:
        earlier = state.get("deadline_policy", {}).get("progressive", {})
        retrial = lower_rate_dose_retrial(work.parent, state, plan["deadline"])
        if (namespace != PROGRESSIVE_WORK[3] or earlier.get("registration_sha256") != plan["registration_sha256"]
                or plan["source"] != state["checkpoint"] or retrial is None
                or (retrial[0], replace(retrial[1], start=stage.start)) != (stage, reserve_stage(stage, plan, False))):
            raise ValueError("The lower-rate trial differs from its witnessed larger dose or accepted reserve")
    if proof["attempt"] not in (0, 1):
        raise ValueError("Pending progressive checkpoint uses an unregistered attempt")
    offsets = stage2_offsets(plan, proof["attempt"])
    if (proof.get("stage2_second_cut") is not stage2_second_cut_result(plan, state, proof["attempt"])
            or proof.get("stage2_live_offsets") != (list(offsets) if len(offsets) > 1 else None)
            or proof.get("live_stage2_max_count") != stage2_max_count(plan, proof["attempt"])):
        raise ValueError("The pending checkpoint used a different live Stage 2 scope")
    initial = None
    if proof["attempt"] == 1:
        initial = read(stage_work / "progressive_attempt_0.json")
        first_control = initial["control"]
        stage2_rejection = first_control == SKIPPED_STAGE2_CONTROL
        control_skipped = first_control == SKIPPED_CONTROL or stage2_rejection
        if (initial["passed"] or initial["plan_sha256"] != recipe_digest(plan)
                or first_control.get("skipped") and (not control_skipped or plan.get("candidate_first") is not True
                    or initial["candidate"]["passed"] is not stage2_rejection
                    or stage2_rejection and not stage2_precheck_allowed(plan, initial["candidate"])
                    or initial["stage"] != asdict(stage)
                    or initial["candidate"] != read(stage_work / "progressive_candidate_0.json"))):
            raise ValueError("Pending progressive retry does not follow a registered rejection")
        if ("incumbent_cuts" in plan or "incumbent_from_cycle" in plan or "incumbent_lr" in plan or "stage2_second_cut" in plan
                or "previous_comparison_sha256" in plan and "incumbent_target" in plan
                or retains_wide_reserve(plan, 1) or interpolated):
            verify_incumbent_rejection(work.parent, stage_work, plan, state, stage, initial)
        stage = reserve_stage(stage, plan, first_control["passed"])
    if "scope_reserve_rejection_sha256" in proof and (initial is None or not plan.get("stage2_scope_predecessor_sha256")
            or not measured_rejection(initial) or proof["scope_reserve_rejection_sha256"] != recipe_digest(initial)
            or pending.get("reason") != "progressive_paired_holdout"):
        raise ValueError("The accepted Stage 2 scope reserve lost its measured primary rejection")
    result = read(stage_work / f"progressive_attempt_{proof['attempt']}.json")
    endpoint = result.get("endpoint", stage.end)
    rescued = "rescue_sha256" in proof
    late_rescue = [key for key in ("late_reserve_rescue", "late_reserve_ema", "late_reserve_batch128") if key in proof]
    if late_rescue and (len(late_rescue) != 1 or not rescued or proof[late_rescue[0]] is not True or proof["attempt"] != 1):
        raise ValueError("The late reserve acceptance must follow the registered reserve rejection")
    ce_extended = "paired_ce_sha256" in proof
    if ce_extended:
        from pruning_progressive_ce import replay as replay_ce

        if rescued or not plan.get("candidate_first") or result["passed"]:
            raise ValueError("The paired CE acceptance does not follow a rejected comparison")
        ce_plan, result = replay_ce(work.parent, stage_work, state, plan, stage, result, attempt=proof["attempt"])
        if recipe_digest(ce_plan) != proof["paired_ce_sha256"] or result["live_weights"] != pending["live_weights"]:
            raise ValueError("Pending paired CE acceptance changed the verified fixed-mask pair")
        endpoint = ce_plan["end"]
    elif rescued:
        from pruning_progressive_rescue import replay, supports_primary
        from pruning_progressive_tail import LATE_RESERVE, paired_tail_endpoint

        attempt = proof["attempt"]
        if (not plan.get("candidate_first") or result["passed"] or attempt == 0 and not supports_primary(plan)):
            raise ValueError("The near-miss acceptance does not follow a registered rejection")
        if proof.get("late_reserve_ema") is True or proof.get("late_reserve_batch128") is True:
            from pruning_progressive_rescue_batch import replay_batch
            from pruning_progressive_rescue_ema import replay_ema

            continuation = replay_batch if proof.get("late_reserve_batch128") is True else replay_ema
            replayed = continuation(work.parent, stage_work, state, plan, stage, result)
            if replayed is None:
                raise ValueError("The fixed-mask continuation lacks its measured passing result")
            rescue_plan, result = replayed
        else:
            recovery_attempt = LATE_RESERVE if proof.get("late_reserve_rescue") is True else attempt
            rescue_plan, result = replay(work.parent, stage_work, state, plan, stage, result, attempt=recovery_attempt)
        if recipe_digest(rescue_plan) != proof["rescue_sha256"] or result["live_weights"] != pending["live_weights"]:
            raise ValueError("Pending near-miss acceptance changed the verified fixed-mask pair")
        endpoint = paired_tail_endpoint(rescue_plan, result["candidate"])
    elif result["plan_sha256"] != recipe_digest(plan) or result["stage"] != asdict(stage):
        raise ValueError("Pending progressive checkpoint uses a different registered stage")
    if (not result["passed"] or recipe_digest(result) != proof["decision_sha256"]
            or proof["registration_sha256"] != plan["registration_sha256"] or plan["parent"] != state["checkpoint"]
            or result["candidate"]["checkpoint"] != pending["checkpoint"] or asdict(stage) != proof["stage"] or endpoint != pending["step"]
            or result["net"] != pending["net_removed"] or state["live_weights"] - pending["live_weights"] != result["net"]):
        raise ValueError("Pending progressive checkpoint disagrees with its paired decision")
    if not (rescued or ce_extended):
        candidate = read(stage_work / f"progressive_candidate_{proof['attempt']}.json")
        control_key = comparison_control_key(plan, stage, endpoint)
        control = read(stage_work / f"progressive_control_{control_key}.json")
        if verify_decision(work.parent, plan, state, stage, candidate, control) != result:
            raise ValueError("Pending progressive checkpoint disagrees with the verified training and control evidence")
    if "control_checkpoint" in proof and proof["control_checkpoint"] != result["control"]["checkpoint"]:
        raise ValueError("Pending progressive checkpoint changed its retained control")
    if namespace != PROGRESSIVE_WORK[1]:
        expected_streak = 0 if ce_extended or rescued else quality_streak(plan, state, result, proof["attempt"])
        if proof.get("quality_streak") != expected_streak:
            raise ValueError("Pending progressive checkpoint disagrees with the measured quality headroom")
        if proof.get("wide_dose_growth") is not plan.get("wide_dose_growth"):
            raise ValueError("Pending progressive checkpoint disagrees with the registered wide-dose policy")
        if proof.get("retained_wide_dose", False) is not retains_wide_reserve(plan, proof["attempt"]):
            raise ValueError("Pending progressive checkpoint disagrees with the qualified wide reserve")
        allowed_ceilings = (dose_ceiling(plan, state, proof["attempt"], initial),
                            dose_ceiling(plan, state, proof["attempt"], initial, legacy=True))
        if proof.get("dose_ceiling") not in allowed_ceilings:
            raise ValueError("Pending progressive checkpoint disagrees with the rejected dose ceiling")
        if proof.get("cut_ceiling") != cut_ceiling(plan, state, proof["attempt"], initial):
            raise ValueError("Pending progressive checkpoint disagrees with the rejected cut ceiling")
        if proof.get("stage3_width_review_after") != next_width_review(plan, state, proof["attempt"], initial):
            raise ValueError("Pending progressive checkpoint disagrees with the protected width review cycle")
        if "compact_bracket_sha256" in proof:
            bracket = None if initial is None or rescued or ce_extended else compact_bracket_digest(plan, initial, result)
            if bracket is None or bracket != proof["compact_bracket_sha256"]:
                raise ValueError("Pending progressive checkpoint disagrees with the compact dose bracket")
    return committed_before(work, pending, plan["deadline"], cutoff=cutoff, filename=COMMIT, check_rename_time=True)


def retire_progressive_calibrations(root, state, milestone=None):
    """Release verified binary calibration caches of a superseded accepted cycle."""
    policy = state.get("deadline_policy", {}).get("progressive", {})
    namespace = policy.get("work")
    cycle = state.get("cycle")
    if namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]) or type(cycle) is not int or cycle <= 1:
        return 0
    current = root / f"cycle_{cycle:03d}"
    earlier = root / f"cycle_{cycle - 1:03d}"
    try:
        if read(root / "accepted.json") != state or read(current / "accepted.json") != state:
            return 0
        prior = read(earlier / "accepted.json")
        prior_namespace = prior.get("deadline_policy", {}).get("progressive", {}).get("work")
        if (prior.get("cycle") != cycle - 1 or prior.get("checkpoint") != state.get("previous_checkpoint")
                or prior_namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4])
                or milestone is not None and prior["checkpoint"] == str(milestone)):
            return 0
        work = earlier / prior_namespace
        if work.resolve() != work:
            return 0
        current_plan = read(current / namespace / "progressive_plan.json")
        prior_plan = read(work / "progressive_plan.json")
        if current_plan.get("cycle") != cycle or prior_plan.get("cycle") != cycle - 1:
            return 0
        for directory, receipt, plan in ((current, state, current_plan), (earlier, prior, prior_plan)):
            deadline = plan["deadline"]
            if not committed_before(directory, receipt, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True):
                return 0
    except (OSError, ValueError, KeyError, TypeError):
        return 0

    released = 0
    for label in ("calibration_0", "calibration_1", "calibration_reanchor"):
        directory = work / label
        pack = directory / "calibration.pt"
        try:
            if not pack.is_file() or pack.resolve() != pack:
                continue
            manifest = read(directory / "calibration.json")
            recipe = read(work / "reanchor/retry_plan.json") if label == "calibration_reanchor" else prior_plan
            if manifest.get("source") != recipe["source"] or manifest.get("training_images") != 8000:
                continue
            info = pack.stat()
            if info.st_nlink != 1:
                continue
            with pack.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != manifest.get("sha256"):
                    continue
            pack.unlink()
            released += info.st_size
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return released


def cleanup_progressive(root, state, milestone):
    """Rotate checkpoints and superseded binary calibration caches after publication."""
    keep = {Path(state["checkpoint"]).parent}
    if milestone is not None:
        keep.add(milestone.parent)
    policy = state.get("deadline_policy", {}).get("progressive", {})
    if protected_pruning_policy(policy):
        for value in (state.get("previous_checkpoint"), policy.get("control_checkpoint"), *policy.get("comparison_inputs", [])):
            if value is not None:
                tip = Path(value)
                if tip.parent.name == "ckpt" and tip.parent.parent.parent == root:
                    keep.add(tip.parent)
    namespace = policy.get("work")
    if namespace == PROGRESSIVE_WORK[5]:
        from pruning_final import rotate_confirmed

        return rotate_confirmed(root, state, milestone)
    if namespace in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]):
        pattern = f"fast_c*_{namespace}_*/ckpt"
    else:
        pattern = "fast_c*_progressive_*/ckpt"
    for path in root.glob(pattern):
        if path not in keep:
            shutil.rmtree(path)
    if released := retire_progressive_calibrations(root, state, milestone):
        print(f"Reclaimed {released / 2**20:.1f} MiB of verified calibration cache after cycle {state['cycle']}", flush=True)
