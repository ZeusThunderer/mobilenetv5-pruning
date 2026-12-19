"""One fixed-mask recovery window after a close progressive rejection."""

import math
import os
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

from fast_pruning import train, verify_control_anchor
from pruning_bounded import observed_full_recovery
from pruning_campaign import TrialTimeLimit, check_resources, validate_training_inputs
from pruning_compute import CHECKPOINT_GRACE_SECONDS, DeadlineReached
from pruning_pilot import complete_checkpoint, holdout
from pruning_progressive import (
    CAPPED_RECOVERY_ACCUMULATION,
    COMMIT,
    FIXED_CHECKPOINT_BYTES,
    LAYER_CAPPED_CADENCE,
    LAYER_CUT_FRACTION,
    MIN_FREE_FIXED,
    OPENING_ONLY_CUTS,
    PROGRESSIVE_WORK,
    SHORT_CUTS,
    SKIPPED_CONTROL,
    STAGE3_PAIRED_CUTS,
    WIDENED_MIN_FREE,
    QualityStop,
    Stage,
    accepted_capped_recovery,
    activity,
    archival_control,
    arm_inputs,
    arm_name,
    capped_pair_has_headroom,
    checkpoint_credit,
    checkpoint_interval,
    compact_rescue_ce_limit,
    compact_rescue_parent_ce,
    comparison_control_key,
    control_source_holdout,
    control_strict_start,
    holdout_window,
    measure_arm,
    read,
    receipt_endpoint,
    recipe_digest,
    record,
    recovery_ceiling,
    reload_before_pruning_retry,
    reserve_stage,
    reused_control_holdout,
    stage2_arm_offsets,
    stage2_dose_reserve,
    timed_phase,
    training_options,
    verify_arm,
    verify_decision,
    verify_dose,
    verify_early_control_holdouts,
    verify_incumbent_rejection,
)
from pruning_progressive_dose import verify_rejected_dose
from pruning_progressive_headroom import _rotated_rejection
from pruning_progressive_tail import (
    CLIPPED_SINGLE_OPENING_RESERVE,
    LATE_RESERVE,
    NEAR_MISS_TAIL_VARIANT,
    SINGLE_OPENING_RESERVE,
    STEPS,
    arm,
    pair_result,
    paired_tail_endpoint,
    stage2_tail_binding,
    tail_run,
    verify_tail,
)
from pruning_sustained import committed_before

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import RECOVERY_INTERVAL

DIRECTORY = "near_miss"
PRIMARY_DIRECTORY = "near_miss_primary"
AFTER_HEADROOM = "after_headroom"
COMPACT = "compact"
COMPACT_SMOOTH = "compact_smooth"
COMPACT_FOUR = "compact_four"
COMPACT_DIRECTORY = "near_miss_compact"
TOP1_BAND = .001
SINGLE_OPENING_GRADIENT_CAP = 128.


def timely_receipt(path, deadline):
    return path.is_file() and path.resolve() == path and path.stat().st_ctime_ns / 1e9 < deadline


def reference_checkpoint(root, original, stage, step):
    if original.get("four_cut_tail") is True:
        key = comparison_control_key(original, stage, step)
        name = arm_name(root, original, f"control_{key}", moving=False)
        return root / name / "ckpt" / f"step_{step:08d}"
    uses_registered_key = "capped_rejection_sha256" in original or "fixed_recovery_grad_accum_steps" in original
    key = comparison_control_key(original, stage, stage.end) if uses_registered_key else stage.control_key
    if step == stage.end:
        name = arm_name(root, original, f"control_{key}", moving=False)
    else:
        name = f"fast_c{original['cycle']:03d}_{original['work']}_near_miss_control_prefix_{key}_{step}"
    return root / name / "ckpt" / f"step_{step:08d}"


def direct_control_allowed(original, stage, attempt, registered):
    return (attempt in (0, 1) and original.get("four_cut_tail") is True and original.get("stage3_only") is True
            and original.get("continuous_compact_recovery") is True and stage.lr == stage.floor_lr
            and original.get("grad_accum_steps", 1) == 1 and "control_source_holdout_sha256" in original
            and original.get("control_strict_window_only") is True
            and original.get("early_control_holdout_every") == 2 * RECOVERY_INTERVAL
            and (registered is None or "direct_control" in registered))


def minimum_recovery_free(root, original, stage, step, *, attempt=None, registered=None):
    """Reserve space for both tails and charge for a prefix only if it still needs saving."""
    if direct_control_allowed(original, stage, attempt, registered):
        return MIN_FREE_FIXED + FIXED_CHECKPOINT_BYTES
    prefix = reference_checkpoint(root, original, stage, step)
    if (prefix / "recovery_average.pt").is_file():
        try:
            if complete_checkpoint(prefix.parents[1], step).resolve() == prefix:
                return MIN_FREE_FIXED + FIXED_CHECKPOINT_BYTES
        except (FileNotFoundError, RuntimeError):
            pass
    return MIN_FREE_FIXED + 2 * FIXED_CHECKPOINT_BYTES


def supports_primary(plan):
    return plan.get("work") in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]) and plan.get("candidate_first") is True


def recovery_directory(attempt):
    return {0: PRIMARY_DIRECTORY, AFTER_HEADROOM: "near_miss_after_headroom", COMPACT: COMPACT_DIRECTORY,
            COMPACT_SMOOTH: "near_miss_compact_smooth", COMPACT_FOUR: "near_miss_compact_four",
            LATE_RESERVE: "near_miss_late_reserve",
            SINGLE_OPENING_RESERVE: "near_miss_single_opening_reserve",
            CLIPPED_SINGLE_OPENING_RESERVE: "near_miss_clipped_single_opening_reserve",
            LAYER_CAPPED_CADENCE: "near_miss_layer_capped_cadence"}.get(attempt, DIRECTORY)


def candidate_source(work, state, plan, stage, result, attempt):
    late_reserve = attempt == LATE_RESERVE
    single_opening_reserve = attempt in (SINGLE_OPENING_RESERVE, CLIPPED_SINGLE_OPENING_RESERVE)
    if single_opening_reserve:
        if stage.cuts != OPENING_ONLY_CUTS or plan.get("continuous_compact_recovery") is not True:
            return None
        attempt = 1
    if late_reserve:
        if (stage.cuts != SHORT_CUTS or plan.get("continuous_compact_recovery") is not True or "compact_rescue_max_ce" in plan
                or (work / DIRECTORY / "plan.json").exists()):
            return None
        attempt = 1
    if attempt == 0 and (plan.get("four_cut_dose_probe") is True
                         or "stage3_dose_predecessor_sha256" in plan
                         or plan.get("stage3_width_growth") is True and stage.cuts >= SHORT_CUTS):
        return None
    continuous = plan.get("continuous_compact_recovery") is True
    paired_width_reserve = (attempt == 1 and stage.cuts == STAGE3_PAIRED_CUTS and plan.get("stage3_width_growth") is True
                            and plan.get("incumbent_cuts") == stage.cuts)
    scoped_dose_reserve = attempt == 1 and plan.get("stage2_second_cut") is True and stage2_dose_reserve(plan)
    if continuous and (plan.get("four_cut_tail") is not True or attempt not in (0, 1)
            or not supports_primary(plan) or plan["source"] != plan["parent"]
            or stage.cuts not in (OPENING_ONLY_CUTS, SHORT_CUTS) and not (paired_width_reserve or scoped_dose_reserve)
            or stage.lr != stage.floor_lr or plan.get("grad_accum_steps", 1) != 1):
        return None
    after_headroom = attempt == AFTER_HEADROOM
    if after_headroom:
        if (stage.cuts != 15 or stage.lr != stage.floor_lr or plan.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION
                or plan.get("fixed_recovery_grad_accum_steps") != CAPPED_RECOVERY_ACCUMULATION):
            return None
        attempt = 0
    if attempt == COMPACT_SMOOTH:
        attempt = COMPACT
    if attempt == 0 and not supports_primary(plan):
        return None
    candidate = result["candidate"]
    if len(stage2_arm_offsets(plan, candidate.get("run"))) > 1:
        return None
    if (result["passed"] or candidate["passed"] or result["control"] != SKIPPED_CONTROL
            or not candidate.get("checkpoint") or result["stage"] != asdict(stage)
            or result["plan_sha256"] != recipe_digest(plan) or plan["parent"] != state["checkpoint"]
            or candidate != read(work / f"progressive_candidate_{attempt}.json")):
        return None
    step = receipt_endpoint(stage, candidate) if continuous else candidate.get("infeasible_at", stage.end)
    path = Path(candidate["checkpoint"])
    root = work.parents[1]
    name = arm_name(root, plan, f"candidate_{attempt}", moving=True)
    endpoints = range(stage.end, recovery_ceiling(stage, plan) + 1, RECOVERY_INTERVAL) if continuous else stage.window
    if (step not in endpoints or path != root / name / "ckpt" / f"step_{step:08d}"
            or not (path / "recovery_average.pt").is_file()):
        return None
    metrics = holdout(path.parents[1])
    if continuous:
        if result.get("endpoint") != step or candidate.get("run") != name:
            return None
        rows = [metrics.get(at, {}) for at in holdout_window(step)]
        floor = plan["min_top1"]
        max_ce = compact_rescue_parent_ce(plan, state) if late_reserve else compact_rescue_ce_limit(plan, state)
        if max_ce is None or not all(row.get("evaluator") == DETERMINISTIC_HOLDOUT
                and 0 < row.get("t", math.inf) < plan["deadline"] and 0 < row.get("loss", math.nan) <= max_ce for row in rows):
            return None
        top1 = [row.get("top1", math.nan) for row in rows]
        near_floor = round(floor - .0005, 4)
        if single_opening_reserve:
            parent_loss = state.get("holdout", {}).get("loss", math.nan)
            if (all(near_floor <= value <= 1 for value in top1) and sum(value < floor for value in top1) == 2
                    and 0 < parent_loss < math.inf
                    and rows[-1]["loss"] < min(rows[0]["loss"], parent_loss)):
                return path, step
        elif ((not late_reserve or any(row["loss"] > compact_rescue_ce_limit(plan, state) for row in rows))
                and all(floor <= value <= 1 for value in top1[:2]) and near_floor <= top1[-1] < floor):
            return path, step
        return None
    observed = [metrics[s] for s in stage.window if s <= step and s in metrics]
    band = .002 if after_headroom else TOP1_BAND
    if (len(observed) != sum(s <= step for s in stage.window)
            or sum(row["top1"] < plan["min_top1"] for row in observed) != 1
            or not all(plan["min_top1"] - band <= row["top1"] <= 1.
                       and math.isfinite(row["loss"]) and 0 < row["loss"] <= plan["max_loss"]
                       for row in observed)):
        return None
    if after_headroom and (step != stage.window[0] or observed[0]["loss"] > .631
                           or observed[0]["top1"] >= plan["min_top1"] - TOP1_BAND):
        return None
    if attempt == LAYER_CAPPED_CADENCE:
        warm = control_source_holdout(plan, stage)
        if (plan.get("batch_headroom") is not True or plan.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION
                or "capped_rejection_sha256" not in plan or stage.cuts != 15 or warm is None
                or recipe_digest(warm) != plan.get("control_source_holdout_sha256")):
            return None
    return path, step


def compact_tail_attempt(work, original):
    receipt = work / COMPACT_DIRECTORY / "result.json"
    if not receipt.is_file():
        return COMPACT
    data = read(receipt)
    if data["passed"] is True:
        return COMPACT
    candidate = data.get("candidate", {})
    window = candidate.get("window", [])
    floor = original["min_top1"]
    if (data["passed"] is False and "control" not in data and candidate.get("passed") is False
            and len(window) == 3 and all(0 < row["loss"] <= original["max_loss"] for row in window)
            and all(0 < row["t"] < original["deadline"] for row in window)
            and all(1 >= row["top1"] >= floor for row in window[:2])
            and floor - TOP1_BAND <= window[-1]["top1"] < floor
            and max(row["loss"] for row in window) - min(row["loss"] for row in window) <= .003
            and receipt.stat().st_ctime_ns / 1e9 < original["deadline"]):
        return COMPACT_SMOOTH
    return None


def can_reopen(work, state, deadline, *, attempt=1):
    tail = work / (PRIMARY_DIRECTORY if attempt == 0 else DIRECTORY)
    decision = work / f"progressive_attempt_{attempt}.json"
    if not decision.is_file():
        return False
    plan = read(work / "progressive_plan.json")
    finished = tail / "result.json"
    if finished.is_file() and (plan.get("four_cut_tail") is not True or read(finished)["passed"] is not True):
        return False
    result = read(decision)
    stage = Stage(**plan["stage"])
    frozen = (tail / "plan.json").is_file()
    if attempt == 1:
        stage = reserve_stage(stage, plan, False)
    else:
        reserve = work / "progressive_attempt_1.json"
        if (not supports_primary(plan) or reserve.is_file() and read(reserve)["passed"]
                or not reserve.is_file() and plan.get("four_cut_tail") is not True):
            return False
    if plan.get("candidate_first") is not True or plan["deadline"] != deadline:
        return False
    selected = candidate_source(work, state, plan, stage, result, attempt)
    if selected is None or frozen:
        return selected is not None
    return (has_time(stage, deadline - time.time()) and (attempt != 0
            or shutil.disk_usage(work).free >= minimum_recovery_free(work.parents[1], plan, stage, selected[1], attempt=attempt)))


def has_time(stage, seconds):
    return seconds > .50 * (stage.end - stage.start) + 2 * 750 + CHECKPOINT_GRACE_SECONDS


def late_reserve_witness(root, work, state, original):
    from pruning_progressive_reanchor import rejected_reanchor_witness

    if not reused_control_holdout(original, Stage(**original["stage"])):
        return None
    rejection = rejected_reanchor_witness(root, work, state, original)
    if rejection is not None:
        return recipe_digest((rejection, original["control_source_holdout_sha256"], compact_rescue_parent_ce(original, state)))
    return None


def can_reopen_late_reserve(root, work, state, original, deadline):
    result_path = work / "progressive_attempt_1.json"
    directory = work / recovery_directory(LATE_RESERVE)
    terminal = directory / "result.json"
    if (original.get("deadline") != deadline or original.get("candidate_first") is not True or not result_path.is_file()
            or terminal.is_file() and read(terminal)["passed"] is not True):
        return False
    stage = reserve_stage(Stage(**original["stage"]), original, False)
    selected = candidate_source(work, state, original, stage, read(result_path), LATE_RESERVE)
    return (selected is not None and ((directory / "plan.json").is_file() or has_time(stage, deadline - time.time())
            and shutil.disk_usage(root).free >= minimum_recovery_free(root, original, stage, selected[1]))
            and late_reserve_witness(root, work, state, original) is not None)


def pending_rescue_space(root, work, state, original, stage, result, deadline, *, attempt):
    tail = work / (PRIMARY_DIRECTORY if attempt == 0 else DIRECTORY)
    if (tail / "result.json").is_file() or not has_time(stage, deadline - time.time()):
        return None
    selected = candidate_source(work, state, original, stage, result, attempt)
    if selected is None:
        return None
    source, step = selected
    frozen = tail / "plan.json"
    registered = read(frozen) if frozen.is_file() else None
    minimum = minimum_recovery_free(root, original, stage, step, attempt=attempt, registered=registered)
    if shutil.disk_usage(root).free >= minimum:
        return None
    mask_net, net = verify_dose(original, state, stage, source, endpoint=step)
    return minimum if min(mask_net, net) >= stage.minimum_net else None


def freeze(root, work, state, original, stage, result, *, attempt=1, headroom_witness=None):
    if (attempt in (AFTER_HEADROOM, SINGLE_OPENING_RESERVE, CLIPPED_SINGLE_OPENING_RESERVE)) != bool(headroom_witness):
        raise ValueError("The additional fixed-mask trial requires its exhausted headroom evidence")
    selected = candidate_source(work.parent, state, original, stage, result, attempt)
    if selected is None:
        return None
    source, step = selected
    continuous = original.get("four_cut_tail") is True
    late_witness = None
    if attempt == LATE_RESERVE:
        late_witness = late_reserve_witness(root, work.parent, state, original)
        if late_witness is None:
            return None
    if continuous:
        receipt_attempt = 1 if attempt in (LATE_RESERVE, SINGLE_OPENING_RESERVE, CLIPPED_SINGLE_OPENING_RESERVE) else attempt
        receipts = tuple(work.parent / name for name in ("progressive_plan.json", f"progressive_candidate_{receipt_attempt}.json",
                                                         f"progressive_attempt_{receipt_attempt}.json"))
        if (not all(timely_receipt(path, original["deadline"]) for path in receipts)
                or read(receipts[0]) != original or read(receipts[2]) != result
                or verify_decision(root, original, state, stage, result["candidate"], SKIPPED_CONTROL) != result):
            raise ValueError("The four-cut recovery lost its timely signed-cut decision")
    else:
        verify_arm(root, original, stage, result["candidate"], moving=True)
    mask_net, net = verify_rejected_dose(verify_dose, original, state, stage, source, endpoint=step)
    if min(mask_net, net) < stage.minimum_net:
        return None
    if continuous and mask_net > stage.nominal_net:
        raise ValueError("The four-cut recovery exceeded its registered signed dose")
    reported_dose = "infeasible_at" not in result["candidate"] if continuous else step == stage.end
    if reported_dose and (result["mask_net"], result["net"]) != (mask_net, net):
        raise ValueError("The rejected candidate differs from its verified signed dose")
    frozen = work / "plan.json"
    registered = read(frozen) if frozen.is_file() else None
    plan = recovery_plan(root, original, stage, result, source, step, net, attempt, registered,
                         accepted_parent=state, mask_net=mask_net)
    if headroom_witness:
        plan["headroom_witness"] = headroom_witness
    if attempt == CLIPPED_SINGLE_OPENING_RESERVE:
        plan["gradient_clip"] = SINGLE_OPENING_GRADIENT_CAP
    if late_witness is not None:
        plan["rejected_reanchor_sha256"] = late_witness
    if attempt == COMPACT_SMOOTH:
        if compact_tail_attempt(work.parent, original) != COMPACT_SMOOTH:
            return None
        prior = work.parent / COMPACT_DIRECTORY
        prior_plan = read(prior / "plan.json")
        expected = recovery_plan(root, original, stage, result, source, step, net, COMPACT, prior_plan)
        candidate = read(prior / "result.json")["candidate"]
        tip = root / tail_run(expected, "candidate") / "ckpt" / f"step_{expected['end']:08d}"
        if (prior.resolve() != prior or prior_plan != expected or str(tip) != candidate["checkpoint"]
                or (prior / "plan.json").stat().st_ctime_ns / 1e9 >= original["deadline"]
                or verify_tail(tip, expected, "candidate") != candidate):
            raise ValueError("The stronger compact average lacks a verified completed recovery near miss")
        plan["rejected_compact_tail_sha256"] = recipe_digest(read(prior / "result.json"))
    if registered is not None:
        if registered != plan:
            raise ValueError("The registered near-miss recovery changed on resume")
        if continuous and not timely_receipt(frozen, original["deadline"]):
            raise ValueError("The four-cut recovery plan missed its cutoff witness")
    else:
        work.mkdir(exist_ok=True)
        record(frozen, plan)
    return plan


def capped_recovery_parent_digest(root, original, state):
    if (state is None or not supports_primary(original) or original.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION
            or state.get("cycle") != original["cycle"] - 1 or state.get("checkpoint") != original["parent"]):
        return None
    proof = state.get("deadline_policy", {}).get("progressive", {})
    if (proof.get("work") != original["work"] or proof.get("registration_sha256") != original["registration_sha256"]
            or not accepted_capped_recovery(root, state, proof, original["deadline"])):
        return None
    work = root / f"cycle_{state['cycle']:03d}"
    try:
        if (read(work / "accepted.json") == state and committed_before(work, state, original["deadline"],
                cutoff=original["deadline"], filename=COMMIT, check_rename_time=True)):
            return recipe_digest(state)
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None
    return None


def recovery_plan(root, original, stage, result, source, step, net, attempt, registered, *, accepted_parent=None, mask_net=None):
    control = reference_checkpoint(root, original, stage, step)
    plan = {"variant": NEAR_MISS_TAIL_VARIANT, "work": original["work"], "parent": original["parent"],
            "cycle": original["cycle"], "deadline": original["deadline"], "total": original["total"],
            "max_loss": original["max_loss"], "min_top1": original["min_top1"], "net": net, "lr": stage.lr,
            "start": step, "end": step + STEPS, "sources": {"candidate": str(source), "control": str(control)}}
    if "training_crop_scale" in original:
        plan["training_crop_scale"] = original["training_crop_scale"]
    if original.get("stage2_second_cut") is True:
        plan.update(stage2_tail_binding(original, result["candidate"]))
    if original.get("four_cut_tail") is True:
        receipt_key = "primary_sha256" if attempt == 0 else "reserve_sha256"
        if direct_control_allowed(original, stage, attempt, registered):
            plan["direct_control"] = {"start": stage.start, "average_from": stage.average_from,
                                      "strict_from": control_strict_start(original, stage, step),
                                      "early_until": stage.window[0]}
            plan["sources"]["control"] = original["parent"]
        return {**plan, receipt_key: recipe_digest(result), "attempt": attempt, "end": step + STEPS + RECOVERY_INTERVAL,
                "lr": stage.floor_lr, "grad_accum_steps": 1, "training_seed": original.get("training_seed", 0),
                "mask_net": mask_net, "minimum_net": stage.minimum_net, "skip_start_eval": True, "stop_infeasible": True,
                "first_check_top1_slack": TOP1_BAND}
    if attempt == 0:
        plan.update(attempt=0, lr=stage.floor_lr, primary_sha256=recipe_digest(result))
    elif attempt == AFTER_HEADROOM:
        plan.update(attempt=attempt, lr=stage.floor_lr, primary_sha256=recipe_digest(result))
    elif attempt in (COMPACT, COMPACT_SMOOTH, COMPACT_FOUR):
        plan.update(attempt=attempt, lr=stage.floor_lr, compact_sha256=recipe_digest(result), minimum_net=stage.minimum_net)
        if attempt == COMPACT_SMOOTH:
            plan["recovery_average_new_fraction"] = .25
    elif attempt == LAYER_CAPPED_CADENCE:
        plan.update(attempt=attempt, lr=stage.floor_lr, cadence_rejection_sha256=recipe_digest(result),
                    minimum_net=stage.minimum_net, grad_accum_steps=CAPPED_RECOVERY_ACCUMULATION,
                    training_seed=original["training_seed"])
    else:
        plan["reserve_sha256"] = recipe_digest(result)
    if "fixed_recovery_grad_accum_steps" in original:
        plan.update(lr=stage.floor_lr, grad_accum_steps=original["fixed_recovery_grad_accum_steps"],
                    training_seed=original.get("training_seed", 0))
    elif (attempt in (0, 1) and (registered is None or "accepted_recovery_parent_sha256" in registered)
          and (digest := capped_recovery_parent_digest(root, original, accepted_parent))):
        plan.update(lr=stage.floor_lr, grad_accum_steps=CAPPED_RECOVERY_ACCUMULATION,
                    training_seed=original.get("training_seed", 0), accepted_recovery_parent_sha256=digest)
    if ("grad_accum_steps" in plan and "early_control_holdout_every" in original
            and (registered is None or registered.get("spaced_prefix_holdouts") is True)):
        plan["spaced_prefix_holdouts"] = True
    if supports_primary(original) and (registered is None or registered.get("skip_start_eval") is True):
        plan["skip_start_eval"] = True
    if supports_primary(original) and (registered is None or registered.get("stop_infeasible") is True):
        plan["stop_infeasible"] = True
    if (attempt in (0, 1, AFTER_HEADROOM) and plan.get("grad_accum_steps") == CAPPED_RECOVERY_ACCUMULATION
            and plan.get("stop_infeasible") is True and (registered is None or "first_check_top1_slack" in registered)):
        plan.update(first_check_top1_slack=TOP1_BAND, end=plan["end"] + RECOVERY_INTERVAL)
    return plan


def qualified_capped_dose_bracket(root, work, state, original, opening, decision):
    """Use a strong half-dose pair and a physically verified first-check miss at the larger dose."""
    upper = Stage(**original["stage"])
    if (upper.cuts != 15 or upper.lr != upper.floor_lr or not supports_primary(original)
            or original.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION
            or "incumbent_target" in original or "incumbent_cuts" in original
            or original.get("continuous_compact_recovery") or opening["passed"] or opening["control"] != SKIPPED_CONTROL):
        return False
    reserve = reserve_stage(upper, original, False)
    floor = original["min_top1"]
    if decision["stage"] != asdict(reserve) or not capped_pair_has_headroom(original, state, reserve, decision):
        return False
    window = decision["candidate"]["window"]
    prior_cycle = root / f"cycle_{state['cycle'] - 1:03d}"
    rotation = work / "progressive_rejected_rotation.json"
    frozen = work / PRIMARY_DIRECTORY / "plan.json"
    arm = opening["candidate"]
    first = upper.window[0]
    run = root / arm_name(root, original, "candidate_0", moving=True)
    source = run / "ckpt" / f"step_{first:08d}"
    dose = run / f"rejected_dose_{first:08d}.json"
    if (arm["passed"] or arm.get("infeasible_at") != first or arm["run"] != run.name or arm["checkpoint"] != str(source)
            or opening["plan_sha256"] != recipe_digest(original) or arm["plan_sha256"] != opening["plan_sha256"]
            or arm["stage"] != asdict(upper)
            or not all(path.is_file() and path.resolve() == path and path.stat().st_ctime_ns / 1e9 <= state["accepted_at"]
                       for path in (rotation, frozen, dose, prior_cycle / "accepted.json"))):
        return False
    try:
        prior, plan, counts = (read(path) for path in (prior_cycle / "accepted.json", frozen, dose))
        proof = prior["deadline_policy"]["progressive"]
        if (prior["cycle"] != state["cycle"] - 1 or prior["checkpoint"] != original["parent"] or prior["step"] != upper.start
                or not 0 < prior["accepted_at"] < window[0]["t"] or prior["net_removed"] < upper.minimum_net
                or prior["live_weights"] - state["live_weights"] != decision["net"]
                or not committed_before(prior_cycle, prior, original["deadline"], cutoff=window[0]["t"],
                                        filename=COMMIT, check_rename_time=True)
                or replace(Stage(**proof["stage"]), start=upper.start) != upper
                or any(proof.get(key) != original.get(key) for key in
                       ("work", "registration_sha256", "max_layer_cut_fraction", "live_stage2_cut_fraction", "training_seed", "grad_accum_steps"))
                or type(net := plan["net"]) is not int or not upper.minimum_net <= net <= upper.nominal_net
                or counts["counts"] != [net, net]
                or plan != recovery_plan(root, original, upper, opening, source, first, net, 0, plan, accepted_parent=prior)):
            return False
        verify_incumbent_rejection(root, work, original, prior, upper, opening)
        _rotated_rejection(run, original, upper, arm)
        row = holdout(run)[first]
        return (row["evaluator"] == DETERMINISTIC_HOLDOUT and prior["accepted_at"] < row["t"] < window[0]["t"]
                and floor - TOP1_BAND <= row["top1"] < floor and 0 < row["loss"] <= original["max_loss"])
    except (FileNotFoundError, KeyError, TypeError, ValueError, RuntimeError):
        return False


def failed_recovery_registration(root, work, state, original, stage, result, attempt, *, paired):
    tail = work / (PRIMARY_DIRECTORY if attempt == 0 else DIRECTORY)
    accepted = root / "accepted.json"
    frozen, receipt = tail / "plan.json", tail / "result.json"
    if (type(attempt) is not int or attempt not in (0, 1) or root.resolve() != root
            or original.get("work") not in PROGRESSIVE_WORK.values() or original.get("cycle") != state["cycle"] + 1
            or work != root / f"cycle_{state['cycle'] + 1:03d}" / original["work"] or tail.resolve() != tail
            or not accepted.is_file() or read(accepted) != state or not frozen.is_file() or not receipt.is_file()
            or any((work.parent / name).exists() for name in ("accepted.json", COMMIT))):
        return None
    plan, outcome = read(frozen), read(receipt)
    failed = outcome.get("candidate")
    keys = {"candidate", "passed", "control", "paired", "live_weights", "net", "plan_sha256"} if paired else {"candidate", "passed"}
    if paired and plan.get("stage2_live") is True:
        keys.update(("stage2_net", "stage2_mask_net"))
    if (set(outcome) != keys or outcome["passed"] is not False or not isinstance(failed, dict)
            or failed.get("passed") is not paired or not failed.get("checkpoint")):
        return None
    moving = result["candidate"]
    continuous = original.get("four_cut_tail") is True
    step = receipt_endpoint(stage, moving) if continuous else moving.get("infeasible_at", stage.end)
    endpoints = range(stage.end, recovery_ceiling(stage, original) + 1, RECOVERY_INTERVAL) if continuous else stage.window
    reported_dose = "infeasible_at" not in moving if continuous else step == stage.end
    net = plan.get("net")
    mask_net = plan.get("mask_net") if continuous else net
    source = root / arm_name(root, original, f"candidate_{attempt}", moving=True) / "ckpt" / f"step_{step:08d}"
    primary = Stage(**original["stage"])
    expected_stage = primary if attempt == 0 else reserve_stage(primary, original, False)
    if (stage != expected_stage or step not in endpoints or original.get("candidate_first") is not True
            or original.get("parent") != state["checkpoint"] or result.get("control") != SKIPPED_CONTROL
            or result.get("passed") is not False or moving.get("passed") is not False
            or result.get("stage") != asdict(stage) or result.get("plan_sha256") != recipe_digest(original)
            or read(work / "progressive_plan.json") != original
            or read(work / f"progressive_attempt_{attempt}.json") != result
            or read(work / f"progressive_candidate_{attempt}.json") != moving or moving.get("checkpoint") != str(source)
            or type(net) is not int or net < stage.minimum_net
            or type(mask_net) is not int or not stage.minimum_net <= mask_net <= stage.nominal_net
            or reported_dose and (result.get("mask_net"), result.get("net")) != (mask_net, net)
            or plan != recovery_plan(root, original, stage, result, source, step, net, attempt, plan,
                                     accepted_parent=state, mask_net=mask_net)):
        raise ValueError("The rejected near-miss candidate differs from its frozen recovery")
    return tail, plan, outcome


def retire_failed_rescue_candidate(root, work, state, original, stage, result, *, attempt=1):
    """Retire only a measured, terminal near-miss output after recording its verification."""
    registration = failed_recovery_registration(root, work, state, original, stage, result, attempt, paired=False)
    if registration is None:
        return False
    tail, plan, outcome = registration
    failed = outcome["candidate"]
    end = failed.get("infeasible_at", plan["end"])
    run = root / tail_run(plan, "candidate")
    tip = run / "ckpt" / f"step_{end:08d}"
    protected = {Path(path).parent.resolve() for path in (*plan["sources"].values(), state["checkpoint"])}
    if (end not in range(plan["start"] + RECOVERY_INTERVAL, plan["end"] + 1, RECOVERY_INTERVAL)
            or failed["checkpoint"] != str(tip) or tip.resolve() != tip or tip.parent in protected):
        raise ValueError("Refusing to retire a checkpoint outside the rejected near-miss candidate")
    witness = tail / "rejected_candidate_rotation.json"
    proof = {"checkpoint": str(tip), "plan_sha256": recipe_digest(plan), "result_sha256": recipe_digest(outcome)}
    if witness.exists():
        if read(witness) != proof:
            raise ValueError("The rejected near-miss candidate differs from its rotation witness")
    else:
        if not tip.is_dir():
            return False
        if verify_tail(tip, plan, "candidate") != failed:
            raise ValueError("The rejected near-miss candidate differs from its saved decision")
        record(witness, proof)
    if not tip.is_dir():
        return True
    with witness.open("rb") as handle:
        os.fsync(handle.fileno())
    shutil.rmtree(tip)
    print(f"Rotated the verified rejected near-miss candidate checkpoint at {tip}", flush=True)
    return True


def retire_failed_rescue_pair(root, work, state, original, stage, result, *, attempt=1):
    """Retire a failed pair's terminal outputs and any private reference prefix."""
    registration = failed_recovery_registration(root, work, state, original, stage, result, attempt, paired=True)
    if registration is None:
        return False
    tail, plan, outcome = registration
    if outcome["plan_sha256"] != recipe_digest(plan):
        raise ValueError("The rejected near-miss pair differs from its frozen recovery")
    roles = ("candidate", "control")
    end = paired_tail_endpoint(plan, outcome["candidate"])
    tips = {role: root / tail_run(plan, role) / "ckpt" / f"step_{end:08d}" for role in roles}
    protected = {Path(path).parent.resolve() for path in (original["source"], state["checkpoint"], plan["sources"]["candidate"])}
    protected.update((root / arm_name(root, original, f"candidate_{attempt}", moving=True) / "ckpt").resolve()
                     for attempt in (0, 1))
    primary = work / PRIMARY_DIRECTORY / "plan.json"
    if primary.is_file():
        protected.update(Path(path).parent.resolve() for path in read(primary)["sources"].values())
    opening = read(work / "progressive_attempt_0.json")["candidate"]
    if opening.get("checkpoint"):
        primary_stage = Stage(**original["stage"])
        primary_step = receipt_endpoint(primary_stage, opening) if original.get("four_cut_tail") is True else opening.get("infeasible_at", primary_stage.end)
        protected.add(reference_checkpoint(root, original, primary_stage, primary_step).parent.resolve())
    prefix = Path(plan["sources"]["control"])
    if (prefix.resolve() != prefix or any(not isinstance(outcome[role], dict) or outcome[role].get("checkpoint") != str(tip)
                                          or tip.resolve() != tip or tip.parent in protected or tip.parent == prefix.parent
                                          for role, tip in tips.items())):
        raise ValueError("Refusing to retire a checkpoint outside the rejected near-miss pair")
    if plan["start"] < stage.end and prefix.parent not in protected:
        tips["prefix"] = prefix
    witness = tail / "rejected_pair_rotation.json"
    proof = {"checkpoints": {role: str(tip) for role, tip in tips.items()},
             "plan_sha256": recipe_digest(plan), "result_sha256": recipe_digest(outcome)}
    if witness.exists():
        if witness.resolve() != witness or read(witness) != proof:
            raise ValueError("The rejected near-miss pair differs from its rotation witness")
    else:
        if not all(tip.is_dir() for tip in (*tips.values(), prefix)):
            return False
        candidate = verify_tail(tips["candidate"], plan, "candidate")
        control = matched_rescue_control(root, tail, state, original, stage, plan, end, None)
        if pair_result(plan, state, candidate, control) != outcome:
            raise ValueError("The rejected near-miss pair differs from the verified fixed-mask pair")
        record(witness, proof)
    with witness.open("rb") as handle:
        os.fsync(handle.fileno())
    for role, tip in tips.items():
        if tip.is_dir():
            shutil.rmtree(tip)
            print(f"Rotated the verified rejected near-miss {role} checkpoint at {tip}", flush=True)
    return True


def keep_failed_primary_recovery(root, work, original):
    """Keep a close full-dose recovery available while the reserve has space."""
    if original.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION or shutil.disk_usage(root).free < WIDENED_MIN_FREE:
        return False
    tail = work / PRIMARY_DIRECTORY
    frozen, receipt = tail / "plan.json", tail / "result.json"
    if (not frozen.is_file() or not receipt.is_file() or (tail / "rejected_candidate_rotation.json").exists()
            or (work / "progressive_rejected_rotation.json").exists()):
        return False
    plan, result = read(frozen), read(receipt)
    candidate = result.get("candidate", {})
    if (result.get("passed") is not False or candidate.get("passed") is not False
            or plan.get("parent") != original["parent"] or plan.get("cycle") != original["cycle"]
            or plan.get("grad_accum_steps") != CAPPED_RECOVERY_ACCUMULATION):
        return False
    rows = candidate.get("window", [])
    floor = plan["min_top1"]
    if (not rows or not any(row["top1"] < floor for row in rows)
            or not all(floor - TOP1_BAND <= row["top1"] <= 1 and 0 < row["loss"] <= plan["max_loss"] for row in rows)):
        return False
    step = candidate.get("infeasible_at", plan["end"])
    tip = root / tail_run(plan, "candidate") / "ckpt" / f"step_{step:08d}"
    return candidate.get("checkpoint") == str(tip) and (tip / "meta.json").is_file()


def retire_failed_recovery(root, work, state, original, stage, result, attempt):
    if attempt == 0 and keep_failed_primary_recovery(root, work, original):
        return
    if (not retire_failed_rescue_candidate(root, work, state, original, stage, result, attempt=attempt)
            and (attempt == 1 or original.get("four_cut_tail") is True)):
        retire_failed_rescue_pair(root, work, state, original, stage, result, attempt=attempt)


def verify_prefix(root, state, original, stage, plan):
    path = Path(plan["sources"]["control"])
    run, step = path.parents[1], plan["start"]
    inputs = arm_inputs(original, stage, run.name, moving=False)
    inputs.update({"collector.enabled": False, "train.staged_endpoint": step if step < stage.end else None})
    if step < stage.end and not plan.get("spaced_prefix_holdouts"):
        inputs["train.early_holdout_every"] = None
    validate_training_inputs(run, inputs)
    steps = [s for s in stage.window if s <= step]
    metrics = holdout(run)
    verify_early_control_holdouts(metrics, stage, inputs["train.early_holdout_every"])
    if (complete_checkpoint(run, step).resolve() != path or verify_control_anchor(root, state, path) != step
            or not (path / "recovery_average.pt").is_file()
            or not observed_full_recovery(run, stage.average_from, steps, deterministic_holdout=True)
            or not all(s in metrics and math.isfinite(metrics[s]["top1"]) and math.isfinite(metrics[s]["loss"]) for s in steps)):
        raise ValueError("Near-miss reference differs from its original no-cut trajectory")
    moving = read(Path(plan["sources"]["candidate"]).parents[1] / "config.json")
    fixed = read(run / "config.json")
    if any(moving[key] != fixed[key] for key in ("seed", "data", "aug", "model", "optim")):
        raise ValueError("The near-miss prefix used different training settings")


def continuous_reference(root, work, state, original, stage, plan, compute):
    prefix_path = work / "control_prefix.json"
    checkpoint = Path(plan["sources"]["control"])
    step = plan["start"]
    if not prefix_path.is_file() and compute is not None:
        if not checkpoint.is_dir():
            check_resources(root, minimum_free=MIN_FREE_FIXED + FIXED_CHECKPOINT_BYTES)
        key = comparison_control_key(original, stage, step)
        prefix = measure_arm(root, work.parent, original, stage, compute, f"control_{key}", control_end=step)
        if not prefix.get("checkpoint"):
            raise QualityStop(prefix["reason"])
        record(prefix_path, prefix)
    else:
        prefix = read(prefix_path)
    if (prefix.get("checkpoint") != str(checkpoint) or not timely_receipt(prefix_path, plan["deadline"])
            or verify_control_anchor(root, state, checkpoint) != step):
        raise ValueError("The compact control prefix lost its registered checkpoint or its accepted mask")
    metrics, config = verify_arm(root, original, stage, prefix, moving=False)
    moving = read(Path(plan["sources"]["candidate"]).parents[1] / "config.json")
    if (any(not 0 < metrics[at]["t"] < plan["deadline"] for at in holdout_window(step))
            or any(config[key] != moving[key] for key in ("seed", "data", "aug", "model", "optim"))
            or config["train"].get("grad_accum_steps", 1) != moving["train"].get("grad_accum_steps", 1)
            or config["collector"]["enabled"] is not False):
        raise ValueError("The compact control prefix differs from the original moving schedule")


def reference(root, work, state, original, stage, plan, compute):
    if original.get("four_cut_tail") is True:
        continuous_reference(root, work, state, original, stage, plan, compute)
        return
    path = Path(plan["sources"]["control"])
    run, step = path.parents[1], plan["start"]
    if not path.exists():
        options = training_options(stage, original, cut=None)
        if step < stage.end:
            options.pop("checkpoint_every")
            if not plan.get("spaced_prefix_holdouts"):
                options.pop("early_holdout_every", None)
            options.update(staged_endpoint=step, stop_at_stage=True)
        else:
            options["checkpoint_every"] = checkpoint_interval(original, stage, run.name, moving=False)
            if archival_control(original, stage, run.name, moving=False):
                options.pop("deterministic_recovery_holdout_start", None)
        options["timeout"] = timed_phase(work, compute, "prefix", .65 * (step - stage.start) + 360)
        tip = activity(work.parent, original, "near_miss_control_prefix", train, run.name, root, Path(original["source"]), None,
                       stage.start, stage.end - stage.start, lr=stage.lr, training_options=options,
                       before_launch=lambda: check_resources(root, minimum_free=MIN_FREE_FIXED))
        if tip != path:
            raise ValueError("The near-miss reference stopped at a different checkpoint")
    verify_prefix(root, state, original, stage, plan)


def matched_rescue_control(root, work, state, original, stage, plan, end, compute):
    terminal_plan = {**plan, "end": end}
    run = root / tail_run(plan, "control")
    direct = plan.get("direct_control")
    if direct is not None:
        if not reused_control_holdout(original, stage):
            raise ValueError("The direct no-cut control lost the accepted opening holdout")
        source = read(Path(plan["sources"]["candidate"]).parents[1] / "config.json")
        original_opt = source["optim"]
        if (original_opt["schedule"] != "linear_tail_recovery" or original_opt["min_lr_ratio"] != 1
                or original_opt["warmup_steps"] > direct["start"]
                or source["train"].get("moving_recovery_average_start") != direct["average_from"]
                or source["train"].get("recovery_average_new_fraction") not in (None, .5)):
            raise ValueError("The direct no-cut control requires the original constant LR and averaging")
    elif compute is not None:
        reference(root, work, state, original, stage, plan, compute)
    elif original.get("four_cut_tail") is True:
        continuous_reference(root, work, state, original, stage, plan, None)
    else:
        verify_prefix(root, state, original, stage, plan)
    if compute is None:
        control = verify_tail(complete_checkpoint(run, end).resolve(), terminal_plan, "control")
    else:
        control = arm(root, work, terminal_plan, compute, "control")
    if direct is not None:
        config = read(run / "config.json")
        schedule_fields = {"schedule", "min_lr_ratio", "recovery_start_step", "recovery_decay_steps"}
        if (verify_control_anchor(root, state, Path(control["checkpoint"])) != end
                or any(config[key] != source[key] for key in ("seed", "data", "aug", "model"))
                or any(config["optim"].get(key) != original_opt.get(key)
                       for key in (original_opt.keys() | config["optim"].keys()) - schedule_fields)
                or config["train"].get("grad_accum_steps", 1) != source["train"].get("grad_accum_steps", 1)):
            raise ValueError("The direct no-cut control differs from the original optimizer or data stream")
    return control


def run_rescue(root, work, state, original, stage, result, compute, *, attempt=1, headroom_witness=None):
    work = work / recovery_directory(attempt)
    compact = attempt in (COMPACT, COMPACT_SMOOTH, COMPACT_FOUR)
    retain = compact or attempt in (LAYER_CAPPED_CADENCE, AFTER_HEADROOM, LATE_RESERVE, SINGLE_OPENING_RESERVE,
                                    CLIPPED_SINGLE_OPENING_RESERVE)
    if (work / "result.json").is_file():
        data = read(work / "result.json")
        if data["passed"]:
            return replay(root, work.parent, state, original, stage, result, attempt=attempt, headroom_witness=headroom_witness)
        reload_before_pruning_retry(root, original)
        if not retain:
            retire_failed_recovery(root, work.parent, state, original, stage, result, attempt)
        return None
    if not (work / "plan.json").is_file():
        selected = candidate_source(work.parent, state, original, stage, result, attempt)
        if selected is None or not has_time(stage, compute.deadline - time.time()):
            return None
        if compact:
            check_resources(root, minimum_free=MIN_FREE_FIXED)
        elif shutil.disk_usage(root).free < minimum_recovery_free(root, original, stage, selected[1], attempt=attempt):
            return None
    plan = freeze(root, work, state, original, stage, result, attempt=attempt, headroom_witness=headroom_witness)
    if plan is None:
        return None
    try:
        candidate = arm(root, work, plan, compute, "candidate")
        if candidate["passed"]:
            prefix = Path(plan["sources"]["control"])
            if compact and not prefix.is_dir():
                credit = checkpoint_credit(prefix.parents[1], FIXED_CHECKPOINT_BYTES)
                check_resources(root, minimum_free=MIN_FREE_FIXED + FIXED_CHECKPOINT_BYTES - credit)
            end = paired_tail_endpoint(plan, candidate)
            control = matched_rescue_control(root, work, state, original, stage, plan, end, compute)
            if original.get("four_cut_tail") is True and any(
                not 0 < row["t"] < plan["deadline"] for measured in (candidate, control) for row in measured["window"]
            ):
                raise ValueError("The four-cut recovery was measured outside its deadline")
            data = pair_result(plan, state, candidate, control)
        else:
            data = {"candidate": candidate, "passed": False}
    except (QualityStop, TrialTimeLimit) as error:
        data = {"passed": False, "reason": str(error)}
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        data = {"passed": False, "reason": str(error)}
    result_path = work / "result.json"
    record(result_path, data)
    if data["passed"] and original.get("four_cut_tail") is True and not timely_receipt(result_path, plan["deadline"]):
        raise DeadlineReached("The four-cut recovery decision missed the cutoff witness")
    if not data["passed"]:
        reload_before_pruning_retry(root, original)
        if not retain:
            retire_failed_recovery(root, work.parent, state, original, stage, result, attempt)
    return (plan, data) if data["passed"] else None


def replay(root, work, state, original, stage, result, *, attempt=1, headroom_witness=None):
    work = work / recovery_directory(attempt)
    if not (work / "plan.json").is_file():
        raise ValueError("Near-miss acceptance lacks a frozen recovery plan")
    plan = freeze(root, work, state, original, stage, result, attempt=attempt, headroom_witness=headroom_witness)
    if plan is None:
        raise ValueError("Near-miss acceptance lacks a qualifying candidate checkpoint")
    result_path = work / "result.json"
    saved = read(result_path)
    end = paired_tail_endpoint(plan, saved["candidate"])
    candidate = verify_tail(complete_checkpoint(root / tail_run(plan, "candidate"), end).resolve(), plan, "candidate")
    control = matched_rescue_control(root, work, state, original, stage, plan, end, None)
    data = pair_result(plan, state, candidate, control)
    if (not data["passed"] or data != saved or original.get("four_cut_tail") is True
            and (not timely_receipt(result_path, plan["deadline"])
                 or any(not 0 < row["t"] < plan["deadline"] for measured in (candidate, control) for row in measured["window"]))):
        raise ValueError("Near-miss acceptance disagrees with the verified fixed-mask pair")
    return plan, data
