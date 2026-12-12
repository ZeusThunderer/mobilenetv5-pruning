"""Qualify a wider paired cut from the fixed-mask batch-128 recovery."""

import hashlib
import math
from dataclasses import asdict
from pathlib import Path

from fast_pruning import verify_control_anchor
from pruning_bounded import observed_full_recovery
from pruning_campaign import validate_training_inputs
from pruning_pilot import complete_checkpoint, holdout
from pruning_progressive import (
    CALIBRATION_SECONDS,
    COMPACT_CUTS,
    COMPACT_WIDTHS,
    SHORT_CUTS,
    Stage,
    control_source_holdout,
    moving_opening_digest,
    physical_nonzeros,
    read,
    recipe_digest,
    run_attempt,
    stage_budget_seconds,
)
from pruning_progressive_reanchor import _frozen, _paired_result, _retry_plan, _success

from sparsify.train.recovery import RECOVERY_INTERVAL

DIRECTORY = "effective_batch_128"
ATTEMPT = "batch_wide"
PAIR = f"progressive_attempt_{ATTEMPT}.json"
WITNESS = f"{DIRECTORY}/acceptance.json"


def probe_plan(state, original):
    start = state["step"]
    return {"parent": state["checkpoint"], "start": start, "end": start + 7 * RECOVERY_INTERVAL,
            "lr": 3.8e-6, "floor": 1.9e-6, "deadline": original["deadline"], "training_seed": 0,
            "effective_batch": 128, "grad_accum_steps": 2, "min_all_top1": .8355, "min_final_top1": .836,
            "max_ce": .631}


def _measure_probe(root, state, original, probe):
    run = root / f"fast_c{original['cycle']:03d}_{original['work']}_{DIRECTORY}"
    start, end = probe["start"], probe["end"]
    average_from, strict_start = end - 3 * RECOVERY_INTERVAL, end - 2 * RECOVERY_INTERVAL
    steps = range(strict_start, end + 1, RECOVERY_INTERVAL)
    base = read(Path(probe["parent"]).parents[1] / "config.json")
    validate_training_inputs(run, {
        **{key: base[key] for key in ("data", "aug", "model")},
        "seed": probe["training_seed"], "init.ckpt": probe["parent"], "init.damage": None,
        "init.selection": None, "init.saved_mask_repair": None, "collector.enabled": False,
        "prune.enabled": False, "defrost.enabled": False, "data.batch_size": 64, "data.eval_splits": ["holdout"],
        "optim.schedule": "linear_tail_recovery", "optim.lr": probe["lr"],
        "optim.recovery_start_step": start + 2 * RECOVERY_INTERVAL,
        "optim.recovery_decay_steps": end - start - 2 * RECOVERY_INTERVAL, "optim.min_lr_ratio": probe["floor"] / probe["lr"],
        "train.grad_accum_steps": probe["grad_accum_steps"], "train.steps": end - start,
        "train.eval_relative": True, "train.eval_at_start": False, "train.early_holdout_every": 2 * RECOVERY_INTERVAL,
        "train.eval_every": RECOVERY_INTERVAL, "train.recovery_weight_average_every": RECOVERY_INTERVAL,
        "train.deterministic_recovery_holdout_start": strict_start,
    })
    tip = complete_checkpoint(run, end)
    if (tip.resolve() != tip or not (tip / "recovery_average.pt").is_file()
            or verify_control_anchor(root, state, tip) != end
            or not observed_full_recovery(run, average_from, steps, deterministic_holdout=True)
            or physical_nonzeros(tip, original["total"]) != state["live_weights"]):
        raise ValueError("The batch-128 probe changed its registered mask, recovery cadence or nonzero count")
    measures = holdout(run)
    window = [measures[step] for step in steps]
    if not all(0 < row["t"] < probe["deadline"] and 0 <= row["top1"] <= 1
               and 0 < row["loss"] < math.inf for row in window):
        raise ValueError("The batch-128 probe has an invalid holdout window")
    passed = (min(row["top1"] for row in window) >= probe["min_all_top1"] and window[-1]["top1"] >= probe["min_final_top1"]
              and max(row["loss"] for row in window) <= probe["max_ce"])
    return {"plan_sha256": recipe_digest(probe), "checkpoint": str(tip), "window": window, "passed": passed}


def _cut_target(original, observed):
    incumbent = Stage(**original["stage"])
    if observed["passed"] is True:
        return 2 * incumbent.target
    rows = observed.get("window", [])
    # A stable window at the ordinary floor supports increasing the number of
    # cuts and a smaller increase in dose. The final comparison has the same gates.
    if (observed["passed"] is False and incumbent.cuts == SHORT_CUTS and len(rows) == 3
            and all(original["min_top1"] <= row["top1"] <= 1 and 0 < row["loss"] <= .631 for row in rows)
            and rows[-1]["top1"] >= .8355):
        return incumbent.target + incumbent.target // 2
    return None


def _registered(root, work, state, original):
    trial = work / DIRECTORY
    frozen, result_path = trial / "plan.json", trial / "result.json"
    if not result_path.is_file():
        return None
    declared = read(result_path)
    target = _cut_target(original, declared)
    if target is None:
        return None
    incumbent = Stage(**original["stage"])
    probe = probe_plan(state, original)
    if (incumbent.cuts not in COMPACT_WIDTHS or original.get("decision_holdout_only") is not True
            or original.get("stop_infeasible") is not True or not 1 < incumbent.target <= 12672
            or any(not path.is_file() or path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= probe["deadline"]
                   for path in (frozen, result_path)) or read(frozen) != probe):
        raise ValueError("The batch-128 probe lacks its original compact-stage registration or timely inputs")
    observed = _measure_probe(root, state, original, probe)
    if observed != declared:
        raise ValueError("The batch-128 probe differs from its verified measurements")
    stage = Stage(probe["end"], COMPACT_CUTS, target, lr=probe["floor"], floor_lr=probe["floor"])
    plan = _retry_plan(original, {**probe, "retry_stage": asdict(stage)}, observed)
    plan.update(training_seed=probe["training_seed"], rewarm_sha256=recipe_digest(observed), batch_headroom=True,
                continuous_compact_recovery=True)
    initial = control_source_holdout(plan, stage)
    if initial is None or initial != observed["window"][-1]:
        raise ValueError("The wider cut lost its verified opening measurement")
    plan.update(control_source_holdout_sha256=recipe_digest(initial), early_control_holdout_every=2 * RECOVERY_INTERVAL)
    plan["skip_moving_opening_sha256"] = moving_opening_digest(plan, stage)
    return probe, observed, plan, stage


def can_batch_wide(work, original, remaining):
    result = work / DIRECTORY / "result.json"
    if not result.is_file():
        return False
    target = _cut_target(original, read(result))
    if target is None:
        return False
    pair = work / PAIR
    if pair.is_file():
        return read(pair)["passed"] is True
    stage = Stage(original["stage"]["start"], COMPACT_CUTS, target)
    needed = stage_budget_seconds(stage) + CALIBRATION_SECONDS + 2 * RECOVERY_INTERVAL
    return (work / DIRECTORY / "pair_plan.json").is_file() or remaining > needed


def run_batch_wide(root, work, state, original, compute):
    if not (work / DIRECTORY / "result.json").is_file() or not can_batch_wide(work, original, compute.remaining_seconds):
        return None
    probe, observed, plan, stage = _registered(root, work, state, original)
    _frozen(work / DIRECTORY / "pair_plan.json", plan, create=True)
    path = work / PAIR
    result = read(path) if path.is_file() else run_attempt(root, work, plan, state, stage, compute, ATTEMPT)
    if result["passed"] is not True:
        return None
    return _acceptance(root, work, state, probe, observed, plan, stage, create=True)


def _acceptance(root, work, state, probe, observed, plan, stage, *, create=False):
    pack = work / f"calibration_{ATTEMPT}/calibration.pt"
    manifest_path = pack.with_suffix(".json")
    trail = (work / PAIR, work / DIRECTORY / "pair_plan.json", pack, manifest_path)
    if any(not path.is_file() or path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in trail):
        raise ValueError("The wider pair lacks its timely registration and decision")
    _frozen(trail[1], plan)
    result = _paired_result(root, work, state, plan, stage, read(trail[0]), attempt=ATTEMPT)
    manifest = read(manifest_path)
    with pack.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if (manifest.get("sha256") != digest or manifest.get("source") != plan["source"] or manifest.get("target") != stage.target
            or manifest.get("training_images") != 8000 or manifest.get("training_screen", {}).get("images") != 1024):
        raise ValueError("The wider cut calibration differs from its verified warm source")
    validate_training_inputs(root / result["candidate"]["run"], {
        "init.ckpt": plan["source"], "prune.bounded_pack": str(pack), "prune.bounded_digest": digest,
        "prune.bounded_method": "curvature", "prune.adaptive_cut_target": stage.target,
    })
    witness = work / WITNESS
    acceptance = _success(witness, probe, observed, plan, result, create=create)
    if witness.resolve() != witness or witness.stat().st_ctime_ns / 1e9 >= plan["deadline"]:
        raise ValueError("The wider pair acceptance missed its cutoff witness")
    return acceptance


def replay_batch_wide(root, work, state, original):
    registered = _registered(root, work, state, original)
    if registered is None:
        raise ValueError("The wider pair lacks its qualifying batch-128 probe")
    return _acceptance(root, work, state, *registered)
