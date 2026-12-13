"""Adopt a separately measured four-cut pair after the one-opening recipes miss."""

import hashlib
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

from pruning_campaign import validate_training_inputs
from pruning_progressive import (
    OPENING_ONLY_CUTS,
    PROTECTED_CUT_GROUPS,
    PROTECTED_PRUNING_CONFIG,
    SHORT_CUTS,
    Stage,
    arm_name,
    comparison_control_key,
    complete_metric_lines,
    control_source_holdout,
    holdout,
    read,
    receipt_endpoint,
    recipe_digest,
    record,
)
from pruning_progressive_rescue import timely_receipt

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT

ATTEMPT = "compact_challenger"
PROTECTED_ATTEMPT = "keep_classifier_reserve"
PROTECTED_TARGET = 28_512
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


def protected_dose_evidence(stage, physical_net):
    return {"mask_net": stage.nominal_net, "physical_net": physical_net, "exact_dose": physical_net == stage.nominal_net,
            "classifier_mask_unchanged": True, "cut_counts": [stage.target] * stage.cuts}


def protected_dose_verified(result, stage):
    # Fine-tuning can change physical zeros outside the mask. Verify the signed
    # schedule exactly and apply the registered minimum to the physical dose.
    physical = result.get("net")
    return (result.get("mask_net") == stage.nominal_net and type(physical) is int and physical >= stage.minimum_net
            and result.get("verification") == protected_dose_evidence(stage, physical)
            and result.get("qualified_exact_dose") is (physical == stage.nominal_net))


def protected_reserve_plan(root, work, state, original):
    plan, stage = challenger_plan(work, state, original)
    larger = work / "keep_classifier"
    previous = work / ATTEMPT / "plan.json"
    if not all(timely_receipt(path, plan["deadline"]) for path in (previous, larger / "plan.json", larger / RESULT)):
        raise ValueError("The protected reserve lacks its measured larger-dose comparison")
    if read(previous) != plan:
        raise ValueError("The protected reserve changed the original compact challenger")
    plan.update(pruning_config=str(PROTECTED_PRUNING_CONFIG), exclude_groups=list(PROTECTED_CUT_GROUPS))
    rejected = read(larger / RESULT)
    if (read(larger / "plan.json") != plan or rejected["plan_sha256"] != recipe_digest(plan)
            or rejected.get("passed") is not False or rejected.get("qualified_exact_dose") is not False
            or rejected["candidate"]["passed"] is not False
            or rejected["verification"] != protected_dose_evidence(stage, stage.nominal_net)):
        raise ValueError("The larger protected dose lacks its verified quality rejection")
    original_rows = holdout(root / arm_name(root, plan, f"candidate_{ATTEMPT}", moving=True))
    protected_run = root / arm_name(root, plan, "candidate_keep_classifier", moving=True)
    if Path(rejected["candidate"]["checkpoint"]).parents[1] != protected_run:
        raise ValueError("The larger protected rejection came from a different run")
    protected_rows = holdout(protected_run)
    gains = [step for step in stage.window if all(
        rows.get(step, {}).get("evaluator") == DETERMINISTIC_HOLDOUT for rows in (original_rows, protected_rows)
    ) and protected_rows[step]["top1"] - original_rows[step]["top1"] >= .001]
    if len(gains) < 2:
        raise ValueError("The protected reserve lacks two matched larger-dose accuracy improvements")
    stage = replace(stage, target=PROTECTED_TARGET)
    plan.update(stage=asdict(stage), measured_larger_rejection_sha256=recipe_digest(rejected), improved_strict_steps=gains)
    return plan, stage


def passed_challenger(work, deadline, *, attempt=ATTEMPT):
    result = work / attempt / RESULT
    observed = read(result) if timely_receipt(result, deadline) else None
    if not isinstance(observed, dict) or observed.get("passed") is not True:
        return False
    if attempt != PROTECTED_ATTEMPT:
        return True
    stage = Stage(**observed["stage"])
    return (stage.cuts == SHORT_CUTS and stage.target == PROTECTED_TARGET
            and protected_dose_verified(observed, stage))


def adopted_challenger(work, *, attempt=ATTEMPT):
    return (work / attempt / ACCEPTANCE).is_file()


def verified_challenger(root, work, state, original, *, create=False, attempt=ATTEMPT):
    from pruning_progressive_reanchor import _paired_result

    if attempt not in (ATTEMPT, PROTECTED_ATTEMPT):
        raise ValueError("Unknown compact challenger")
    protected = attempt == PROTECTED_ATTEMPT
    directory = work / attempt
    deadline = original["deadline"]
    plan_path = directory / "plan.json"
    result_path = directory / RESULT
    decision_path = directory / f"progressive_attempt_{attempt}.json"
    candidate_path = directory / f"progressive_candidate_{attempt}.json"
    calibration_path = directory / f"calibration_{attempt}" / "calibration.json"
    pack_path = calibration_path.with_suffix(".pt")
    if not all(timely_receipt(path, deadline) for path in (
        plan_path, result_path, decision_path, candidate_path, calibration_path, pack_path,
    )):
        raise ValueError("The compact challenger lacks its timely plan, calibration or measurements")
    plan, stage = protected_reserve_plan(root, work, state, original) if protected else challenger_plan(work, state, original)
    if read(plan_path) != plan:
        raise ValueError("The compact challenger plan differs from its registered inputs")
    result, expected = read(result_path), read(decision_path)
    spent = result.pop("occupied_seconds", None)
    if protected:
        if not protected_dose_verified(result, stage):
            raise ValueError("The protected reserve did not verify its signed and physical dose")
        del result["qualified_exact_dose"], result["verification"]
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
    run = Path(result["candidate"]["checkpoint"]).parents[1]
    inputs = {"prune.bounded_pack": str(pack_path), "prune.bounded_digest": digest}
    if protected:
        if (calibration.get("exclude_groups") != plan["exclude_groups"]
                or calibration.get("pruning_config") != plan["pruning_config"]):
            raise ValueError("The protected reserve opening changed its pruning exclusions")
        inputs["prune.exclude_groups"] = plan["exclude_groups"]
        rows = complete_metric_lines((run / "metrics.jsonl").read_bytes())
        if [row["pos_n"] for _, row in rows if row["kind"] == "prune"] != [stage.target] * stage.cuts:
            raise ValueError("The protected reserve did not realize all four full cuts")
    validate_training_inputs(run, inputs)
    decision = _paired_result(root, directory, state, plan, stage, result, attempt=attempt)
    if protected and (decision["mask_net"] != stage.nominal_net or decision["net"] < stage.minimum_net):
        raise ValueError("The protected reserve checkpoint did not retain the registered dose")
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
