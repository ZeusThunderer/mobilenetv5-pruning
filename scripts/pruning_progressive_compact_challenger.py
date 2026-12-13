"""Adopt a separately measured four-cut pair after the one-opening recipes miss."""

import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path

from pruning_campaign import validate_training_inputs
from pruning_progressive import (
    OPENING_ONLY_CUTS,
    SHORT_CUTS,
    Stage,
    comparison_control_key,
    control_source_holdout,
    read,
    receipt_endpoint,
    recipe_digest,
    record,
)
from pruning_progressive_rescue import timely_receipt

ATTEMPT = "compact_challenger"
RESULT = "result.json"
ACCEPTANCE = "acceptance.json"


def challenger_plan(work, state, original):
    baseline = Stage(**original["stage"])
    deadline = original["deadline"]
    if (original["cycle"] != state["cycle"] + 1 or original["parent"] != state["checkpoint"]
            or original["source"] != state["checkpoint"] or baseline.start != state["step"]
            or baseline.cuts != OPENING_ONLY_CUTS or baseline.lr != baseline.floor_lr
            or original["work"] != "progressive_v3" or original.get("four_cut_tail") is not True
            or original.get("candidate_first") is not True):
        raise ValueError("The compact challenger requires the original single-opening v3 plan")
    rejections = []
    for number in (0, 1):
        path = work / f"progressive_attempt_{number}.json"
        if not timely_receipt(path, deadline):
            raise ValueError("The compact challenger lacks a timely incumbent rejection")
        rejected = read(path)
        if (rejected["plan_sha256"] != recipe_digest(original) or rejected["passed"] is not False
                or rejected["candidate"]["passed"] is not False or not rejected["candidate"].get("checkpoint")):
            raise ValueError("The original candidate or reserve lacks a complete rejection")
        rejections.append(recipe_digest(rejected))
    stage = Stage(state["step"], SHORT_CUTS, round(7 * baseline.target / 5), lr=baseline.lr, floor_lr=baseline.floor_lr)
    fields = ("cycle", "work", "parent", "source", "deadline", "registration_sha256", "total", "training_seed",
              "max_loss", "min_top1", "candidate_first", "live_stage2_cut_fraction", "max_layer_cut_fraction",
              "control_source_holdout_sha256", "four_cut_tail", "stop_infeasible", "decision_holdout_only",
              "continuous_compact_recovery", "continue_feasible_window")
    plan = {key: original[key] for key in fields}
    plan.update(stage=asdict(stage), checkpoint_every=stage.end - stage.start, early_control_holdout_every=500,
                parent_accepted_sha256=recipe_digest(state), previous_plan_sha256=recipe_digest(original),
                rejected_one_opening_pairs=rejections)
    if plan["control_source_holdout_sha256"] != recipe_digest(control_source_holdout(plan, stage)):
        raise ValueError("The compact challenger lost its accepted strict starting holdout")
    return plan, stage


def passed_challenger(work, deadline):
    result = work / ATTEMPT / RESULT
    observed = read(result) if timely_receipt(result, deadline) else None
    return isinstance(observed, dict) and observed.get("passed") is True


def adopted_challenger(work):
    return (work / ATTEMPT / ACCEPTANCE).is_file()


def verified_challenger(root, work, state, original, *, create=False):
    from pruning_progressive_reanchor import _paired_result

    directory = work / ATTEMPT
    deadline = original["deadline"]
    plan_path = directory / "plan.json"
    result_path = directory / RESULT
    decision_path = directory / f"progressive_attempt_{ATTEMPT}.json"
    candidate_path = directory / f"progressive_candidate_{ATTEMPT}.json"
    calibration_path = directory / f"calibration_{ATTEMPT}" / "calibration.json"
    pack_path = calibration_path.with_suffix(".pt")
    if not all(timely_receipt(path, deadline) for path in (
        plan_path, result_path, decision_path, candidate_path, calibration_path, pack_path,
    )):
        raise ValueError("The compact challenger lacks its timely plan, calibration or measurements")
    plan, stage = challenger_plan(work, state, original)
    if read(plan_path) != plan:
        raise ValueError("The compact challenger plan differs from its registered inputs")
    result, expected = read(result_path), read(decision_path)
    spent = result.pop("occupied_seconds", None)
    if result != expected or type(spent) not in (int, float) or not 0 < spent < math.inf or result["passed"] is not True:
        raise ValueError("The compact challenger result differs from the measured pair")
    endpoint = receipt_endpoint(stage, result["candidate"])
    key = comparison_control_key(plan, stage, endpoint)
    if not timely_receipt(directory / f"progressive_control_{key}.json", deadline):
        raise ValueError("The compact challenger lacks its timely matched control")
    calibration = read(calibration_path)
    with pack_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if calibration["sha256"] != digest or calibration["source"] != plan["source"] or calibration["target"] != stage.target:
        raise ValueError("The compact challenger changed its signed opening")
    validate_training_inputs(Path(result["candidate"]["checkpoint"]).parents[1],
                             {"prune.bounded_pack": str(pack_path), "prune.bounded_digest": digest})
    decision = _paired_result(root, directory, state, plan, stage, result, attempt=ATTEMPT)
    proof = {"plan_sha256": recipe_digest(plan), "decision_sha256": recipe_digest(decision), "pack_sha256": digest,
             "result_sha256": recipe_digest(read(result_path)), "passed": True}
    witness = directory / ACCEPTANCE
    if create and not witness.exists():
        if time.time() >= deadline:
            raise ValueError("The compact challenger acceptance missed the deadline")
        record(witness, proof)
    if not timely_receipt(witness, deadline) or read(witness) != proof:
        raise ValueError("The compact challenger acceptance witness is incomplete or changed")
    return plan, stage, {**decision, "reanchor_sha256": recipe_digest(proof)}
