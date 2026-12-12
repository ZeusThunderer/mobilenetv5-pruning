"""Qualify signed cuts from a measured fixed-mask accuracy refresh."""

import math
from dataclasses import asdict, replace
from pathlib import Path

from fast_pruning import verify_control_anchor
from pruning_bounded import observed_full_recovery
from pruning_campaign import validate_training_inputs
from pruning_pilot import complete_checkpoint, holdout
from pruning_progressive import (
    COMPACT_CUTS,
    Stage,
    control_source_holdout,
    read,
    recipe_digest,
    run_attempt,
    stage_budget_seconds,
)
from pruning_progressive_allocation import STAGE2_CAP
from pruning_progressive_reanchor import (
    _frozen,
    _paired_result,
    _reserve_calibration,
    _retry_plan,
    _success,
)
from pruning_progressive_rescue import (
    COMPACT,
    candidate_source,
    compact_tail_attempt,
    has_time,
    recovery_directory,
    run_rescue,
)
from pruning_progressive_rescue import (
    replay as replay_rescue,
)

from sparsify.train.recovery import RECOVERY_INTERVAL

DIRECTORY = "headroom_rewarm"
ATTEMPT = "rewarm"
PAIR = f"progressive_attempt_{ATTEMPT}.json"
WITNESS = f"{DIRECTORY}/acceptance.json"


def _refresh_plan(work, state, original):
    paths = [work / name / "result.json" for name in ("allocation_tail", "allocation_low_dropout")]
    if not all(path.is_file() for path in paths):
        raise ValueError("The rewarm probe lacks the two recorded candidate rejections")
    rejected = [read(path) for path in paths]
    start = state["step"]
    deadline = original["deadline"]
    if (original["source"] != state["checkpoint"] or original["parent"] != state["checkpoint"]
            or original["cycle"] != state["cycle"] + 1 or Stage(**original["stage"]).start != start
            or any(row["passed"] is not False or row["candidate"]["passed"] is not False for row in rejected)
            or any(path.stat().st_ctime_ns / 1e9 >= deadline for path in paths)):
        raise ValueError("The rewarm probe differs from its accepted parent or rejection evidence")
    return {"cycle": original["cycle"], "work": original["work"], "parent": state["checkpoint"],
            "accepted_sha256": recipe_digest(state), "rejections": [recipe_digest(row) for row in rejected],
            "deadline": deadline, "start": start, "end": start + 3000, "decay_from": start + 500,
            "lr": 7.5e-6, "lr_floor": 1.9e-6, "average_from": start + 2250,
            "min_top1": .837, "max_ce": .631, "candidate_first": True}


def _measure_refresh(root, state, plan):
    run = root / f"fast_c{plan['cycle']:03d}_{plan['work']}_headroom_rewarm"
    tip = complete_checkpoint(run, plan["end"])
    start, end, average = plan["start"], plan["end"], plan["average_from"]
    steps = range(average + RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL)
    source = read(Path(state["checkpoint"]).parents[1] / "config.json")
    inputs = {key: source[key] for key in ("seed", "data", "aug", "model")}
    inputs.update({"init.ckpt": plan["parent"], "init.selection": None, "init.saved_mask_repair": None,
                   "collector.enabled": False, "prune.enabled": False, "defrost.enabled": False,
                   "data.eval_splits": ["holdout"], "optim.schedule": "linear_tail_recovery", "optim.lr": plan["lr"],
                   "optim.recovery_start_step": plan["decay_from"], "optim.recovery_decay_steps": end - plan["decay_from"],
                   "optim.min_lr_ratio": plan["lr_floor"] / plan["lr"], "train.steps": end - start,
                   "train.eval_relative": True, "train.eval_at_start": False, "train.early_holdout_every": 500,
                   "train.eval_every": RECOVERY_INTERVAL, "train.recovery_weight_average_every": RECOVERY_INTERVAL,
                   "train.deterministic_recovery_holdout_start": steps.start})
    validate_training_inputs(run, inputs)
    if (tip.resolve() != tip or not (tip / "recovery_average.pt").is_file() or verify_control_anchor(root, state, tip) != end
            or not observed_full_recovery(run, average, steps, deterministic_holdout=True)):
        raise ValueError("The rewarm endpoint changed its mask, parent or deterministic schedule")
    measures = holdout(run)
    window = [measures[step] for step in steps]
    if not all(0 < row["t"] < plan["deadline"] and 0 <= row["top1"] <= 1 and 0 < row["loss"] < math.inf for row in window):
        raise ValueError("The rewarm endpoint has an invalid holdout window")
    passed = all(row["top1"] >= plan["min_top1"] for row in window) and window[-1]["loss"] <= plan["max_ce"]
    return {"plan_sha256": recipe_digest(plan), "checkpoint": str(tip), "passed": passed, "holdouts": window}


def followup_attempt(work, original):
    result = work / DIRECTORY / "result.json"
    if not result.is_file():
        return None
    measured = read(result)
    if measured["passed"] is True:
        return ATTEMPT
    holdouts = measured.get("holdouts", [])
    if (measured["passed"] is False and original["stage"]["cuts"] == 15 and len(holdouts) == 3
            and original["min_top1"] - .0025 <= holdouts[0]["top1"] < original["min_top1"]
            and all(0 < row["loss"] <= original["max_loss"] for row in holdouts)):
        return COMPACT
    return None


def _registered(root, work, state, original):
    trial = work / DIRECTORY
    result_path = trial / "result.json"
    attempt = followup_attempt(work, original)
    if attempt is None:
        return None
    refresh = _refresh_plan(work, state, original)
    path = trial / "plan.json"
    if (trial.resolve() != trial or read(path) != refresh
            or any(receipt.stat().st_ctime_ns / 1e9 >= original["deadline"] for receipt in (path, result_path))):
        raise ValueError("The rewarm receipt changed or missed the cutoff")
    measured = _measure_refresh(root, state, refresh)
    if measured != read(result_path) or (attempt == ATTEMPT) != measured["passed"]:
        raise ValueError("The recorded warm parent differs from its verified measurements")
    stage = Stage(**original["stage"])
    stage = replace(stage, start=refresh["end"]) if attempt == ATTEMPT else replace(stage, cuts=COMPACT_CUTS)
    plan = _retry_plan(original, {**refresh, "retry_stage": asdict(stage)}, measured)
    plan["live_stage2_cut_fraction"] = STAGE2_CAP
    if attempt == ATTEMPT:
        plan["rewarm_sha256"] = recipe_digest(measured)
        initial = measured["holdouts"][-1]
    else:
        pack = _reserve_calibration(work, original, stage, label="calibration_0")
        if pack is None:
            return None
        plan.update(source=state["checkpoint"], compact_sha256=recipe_digest(measured),
                    reused_primary_calibration_sha256=pack, checkpoint_every=stage.end - stage.start)
        initial = state["holdout"]
    if initial is not None and plan.get("decision_holdout_only") and control_source_holdout(plan, stage) == initial:
        plan.update(control_source_holdout_sha256=recipe_digest(initial),
                    early_control_holdout_every=2 * RECOVERY_INTERVAL)
    pair_plan = trial / "pair_plan.json"
    if pair_plan.is_file():
        if pair_plan.stat().st_ctime_ns / 1e9 >= original["deadline"]:
            raise ValueError("The rewarm pair was registered after the cutoff")
        _frozen(pair_plan, plan)
    elif (work / f"progressive_attempt_{attempt}.json").exists() or (work / WITNESS).exists():
        raise ValueError("The rewarm pair receipt has no frozen plan")
    return refresh, measured, plan, stage, attempt


def can_rewarm(root, work, state, original, remaining):
    attempt = followup_attempt(work, original)
    if remaining <= 0 or attempt is None:
        return False
    pair_path = work / f"progressive_attempt_{attempt}.json"
    registered = _registered(root, work, state, original)
    if registered is not None and pair_path.is_file() and read(pair_path)["passed"] is not True:
        if attempt != COMPACT:
            return False
        _, _, plan, stage, _ = registered
        tail_attempt = compact_tail_attempt(work, plan)
        if tail_attempt is None:
            return False
        directory = work / recovery_directory(tail_attempt)
        result = directory / "result.json"
        if result.is_file() and read(result)["passed"] is not True:
            return False
        return (candidate_source(work, state, plan, stage, read(pair_path), tail_attempt) is not None
                and ((directory / "plan.json").is_file() or has_time(stage, remaining)))
    return registered is not None and ((work / DIRECTORY / "pair_plan.json").is_file()
                                       or remaining > stage_budget_seconds(registered[3]))


def run_rewarm(root, work, state, original, compute):
    registered = _registered(root, work, state, original)
    if registered is None:
        return None
    refresh, measured, plan, stage, attempt = registered
    pair_path = work / f"progressive_attempt_{attempt}.json"
    if pair_path.is_file():
        pair = read(pair_path)
        if pair["passed"]:
            pair = _paired_result(root, work, state, plan, stage, pair, attempt=attempt)
    else:
        frozen = work / DIRECTORY / "pair_plan.json"
        if not frozen.is_file() and compute.remaining_seconds <= stage_budget_seconds(stage):
            return None
        _frozen(frozen, plan, create=True)
        pair = run_attempt(root, work, plan, state, stage, compute, attempt)
    if pair["passed"]:
        return _success(work / WITNESS, refresh, measured, plan, pair, create=True)
    if attempt != COMPACT:
        return None
    tail_attempt = compact_tail_attempt(work, plan)
    if tail_attempt is None:
        return None
    recovered = run_rescue(root, work, state, plan, stage, pair, compute, attempt=tail_attempt)
    if recovered is None:
        return None
    return _compact_acceptance(work, refresh, measured, plan, recovered, create=True)


def _compact_acceptance(work, refresh, measured, plan, recovered, *, create=False):
    tail_plan, pair = recovered
    directory = work / recovery_directory(tail_plan["attempt"])
    paths = [directory / name for name in ("plan.json", "result.json")]
    if (any(path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in paths)
            or any(not 0 < row["t"] < plan["deadline"] for role in ("candidate", "control") for row in pair[role]["window"])):
        raise ValueError("The compact recovery lacks timely acceptance evidence")
    return _success(work / WITNESS, refresh, measured, {**plan, "compact_tail_sha256": recipe_digest(tail_plan)},
                    {**pair, "recovery_end": tail_plan["end"]}, create=create)


def replay_rewarm(root, work, state, original):
    registered = _registered(root, work, state, original)
    path = work / WITNESS
    if registered is None:
        raise ValueError("The rewarm pair lacks timely acceptance evidence")
    refresh, measured, plan, stage, attempt = registered
    pair_path = work / f"progressive_attempt_{attempt}.json"
    if any(not item.is_file() or item.stat().st_ctime_ns / 1e9 >= original["deadline"] for item in (path, pair_path)):
        raise ValueError("The rewarm pair lacks timely acceptance evidence")
    pair = read(pair_path)
    if attempt == COMPACT and pair["passed"] is False:
        tail_attempt = compact_tail_attempt(work, plan)
        if tail_attempt is None:
            raise ValueError("The rewarm pair lacks a qualifying compact recovery")
        recovered = replay_rescue(root, work, state, plan, stage, pair, attempt=tail_attempt)
        return _compact_acceptance(work, refresh, measured, plan, recovered)
    pair = _paired_result(root, work, state, plan, stage, pair, attempt=attempt)
    return _success(path, refresh, measured, plan, pair)
