"""Adopt a separately measured four-cut pair after the one-opening recipes miss."""

import hashlib
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

from pruning_campaign import validate_training_inputs
from pruning_compute import DeadlineReached, charged_since, meter_stamp
from pruning_progressive import (
    OPENING_ONLY_CUTS,
    PROTECTED_CUT_GROUPS,
    PROTECTED_PRUNING_CONFIG,
    RECOVERY_INTERVAL,
    SHORT_CUTS,
    SKIPPED_CONTROL,
    Stage,
    arm_name,
    comparison_control_key,
    complete_metric_lines,
    control_source_holdout,
    holdout,
    protected_pruning_policy,
    read,
    receipt_endpoint,
    recipe_digest,
    record,
    run_attempt,
    stage_budget_seconds,
    verify_decision,
)
from pruning_progressive_dose import file_identities
from pruning_progressive_rescue import timely_receipt
from pruning_progressive_signed_repair import DIRECTORY as SIGNED_REPAIR_ATTEMPT
from pruning_progressive_signed_repair import REASON as SIGNED_REPAIR_REASON
from pruning_progressive_signed_repair import (
    passed_signed_repair,
    verified_signed_repair,
)
from pruning_progressive_stage3 import ARM as STAGE3_ARM
from pruning_progressive_stage3 import DIRECTORY as STAGE3_ATTEMPT
from pruning_progressive_stage3 import (
    stage3_challenger_plan,
    stage3_cut_layers_match,
    verify_stage3_calibration,
)

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT

ATTEMPT = "compact_challenger"
PROTECTED_ATTEMPT = "keep_classifier_reserve"
NEW_STREAM_ATTEMPT = "new_training_stream"
HEADROOM = "protected_batch128_headroom"
WARM_ATTEMPT = "protected_warm_pair"
CHALLENGER_REASONS = {
    PROTECTED_ATTEMPT: "progressive_protected_classifier_pair",
    NEW_STREAM_ATTEMPT: "progressive_protected_training_stream_pair",
    WARM_ATTEMPT: "progressive_protected_warm_pair",
    STAGE3_ATTEMPT: "progressive_stage3_opening_pair",
    SIGNED_REPAIR_ATTEMPT: SIGNED_REPAIR_REASON,
}
PROTECTED_TARGET = 28_512
RESULT = "result.json"
ACCEPTANCE = "acceptance.json"
WARM_COMPONENTS = ("model.pt", "optimizer.pt", "scheduler.pt", "halt.pt", "recovery_average.pt", "meta.json")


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


def new_training_stream_plan(work, state, original):
    from pruning_progressive_tail import NEAR_MISS_TAIL_VARIANT, verify_tail

    baseline = Stage(**original["stage"])
    deadline = original["deadline"]
    if (original["cycle"] != state["cycle"] + 1 or original["work"] != "progressive_v3"
            or original["parent"] != original["source"] or original["parent"] != state["checkpoint"]
            or not protected_pruning_policy(original) or original.get("four_cut_tail") is not True
            or baseline.start != state["step"] or baseline.cuts != SHORT_CUTS
            or original.get("early_control_holdout_every") != 2 * RECOVERY_INTERVAL):
        raise ValueError("The new training stream requires the protected four-cut cadence")
    previous = work / "near_miss_protected_low_lr"
    plan_path, result_path = previous / "plan.json", previous / RESULT
    if not all(timely_receipt(path, deadline) for path in (plan_path, result_path)):
        raise ValueError("The lower-rate retry has no timely terminal receipt")
    failed_plan, failure = read(plan_path), read(result_path)
    if (failed_plan.get("variant") != NEAR_MISS_TAIL_VARIANT or failed_plan.get("attempt") != "protected_low_lr"
            or failed_plan.get("lr") != baseline.floor_lr / 2
            or any(failed_plan.get(key) != original[key] for key in ("cycle", "work", "parent", "deadline",
                                                                   "min_top1", "max_loss", "training_seed"))):
        raise ValueError("The lower-rate retry differs from the protected stage")
    failed = failure["candidate"]
    tip = Path(failed["checkpoint"])
    if (failure["passed"] is not False or failure.get("control") is not None or failed["passed"] is not False
            or failed.get("infeasible_at") != failed_plan["start"] + RECOVERY_INTERVAL
            or verify_tail(tip, failed_plan, "candidate") != failed):
        raise ValueError("The new training stream requires the verified early fixed-mask stop")
    stage = replace(baseline, target=5 * baseline.target // 6)
    plan = {key: value for key, value in original.items()
            if key not in ("joint_reserve_calibration", "skip_moving_opening_sha256", "clock", "wall_start")}
    plan.update(stage=asdict(stage), training_seed=(original["training_seed"] + 1) % 2**32,
                preceding_fixed_rejection_sha256=recipe_digest((failed_plan, failure)),
                original_plan_sha256=recipe_digest(original), retire_expired_collector=True, control_strict_window_only=True)
    return plan, stage, [failed_plan["sources"]["candidate"], str(tip)]


def warmed_challenger_plan(root, work, state, original):
    from pruning_progressive_batch_headroom import (
        _incumbent_pair_stage,
        _measure_probe,
        probe_plan,
    )

    plan, stage, inputs = new_training_stream_plan(work, state, original)
    prior = work / NEW_STREAM_ATTEMPT
    headroom = work / HEADROOM
    prior_plan, prior_result, warm_plan, warm_result = (
        prior / "plan.json", prior / RESULT, headroom / "plan.json", headroom / RESULT,
    )
    if not all(timely_receipt(path, plan["deadline"]) for path in (prior_plan, prior_result, warm_plan, warm_result)):
        raise ValueError("The protected warm pair lacks timely rejection and headroom receipts")
    if read(prior_plan) != plan:
        raise ValueError("The preceding rejected training stream changed its registered plan")
    rejected = read(prior_result)
    decision = {key: value for key, value in rejected.items() if key != "occupied_seconds"}
    candidate, control = decision["candidate"], decision["control"]
    if (decision["passed"] is not False or candidate["passed"] is not False or control != SKIPPED_CONTROL
            or decision != verify_decision(root, plan, state, stage, candidate, control)):
        raise ValueError("The protected warm pair requires the verified training-stream quality rejection")
    probe = {**probe_plan(state, original), "name": f"fast_c{plan['cycle']:03d}_{plan['work']}_{HEADROOM}",
             "training_seed": original["training_seed"], "prior_recovery_sha256": recipe_digest(rejected)}
    if read(warm_plan) != probe:
        raise ValueError("The headroom plan differs from the accepted source and verified rejection")
    reported = read(warm_result)
    spent = reported.get("occupied_seconds")
    observed = _measure_probe(root, state, original, probe)
    if (type(spent) not in (int, float) or not 0 < spent < math.inf
            or reported != {**observed, "qualified_for_pair": True, "occupied_seconds": spent}
            or _incumbent_pair_stage(stage, probe, observed) != stage):
        raise ValueError("The fixed-mask warm checkpoint did not qualify for the same protected cut")
    stage = replace(stage, start=probe["end"])
    source = Path(observed["checkpoint"])
    # The Windows volume can have a different Linux device number after remount.
    identities = [identity[1:] for identity in file_identities(source / name for name in WARM_COMPONENTS)]
    plan.pop("compact_rescue_max_ce", None)
    plan.update(source=str(source), stage=asdict(stage), rewarm_sha256=recipe_digest((probe, reported, identities)),
                control_source_holdout_sha256=recipe_digest(observed["window"][-1]))
    return plan, stage, [*inputs, candidate["checkpoint"], plan["source"]]


def warm_pair_admitted(work, deadline):
    probe = work / HEADROOM / RESULT
    if not timely_receipt(probe, deadline):
        return False
    observed = read(probe)
    return isinstance(observed, dict) and observed.get("qualified_for_pair") is True


def run_warmed_challenger(root, work, state, original, compute):
    directory = work / WARM_ATTEMPT
    terminal = directory / RESULT
    if terminal.is_file():
        if not passed_challenger(work, original["deadline"], attempt=WARM_ATTEMPT):
            return None
        return verified_challenger(root, work, state, original, create=True, attempt=WARM_ATTEMPT)
    plan, stage, _ = warmed_challenger_plan(root, work, state, original)
    frozen, clock = directory / "plan.json", directory / "comparison_clock.json"
    if not frozen.is_file():
        if compute.remaining_seconds <= stage_budget_seconds(stage) + 2 * RECOVERY_INTERVAL:
            raise DeadlineReached("The protected warm pair cannot finish before the cutoff")
        directory.mkdir(exist_ok=True)
        record(frozen, plan)
    if read(frozen) != plan:
        raise ValueError("The protected warm pair changed after registration")
    if not clock.is_file():
        record(clock, meter_stamp(compute, compute.checkpoint()))
    result = run_attempt(root, directory, plan, state, stage, compute, WARM_ATTEMPT)
    record(terminal, {**result, "occupied_seconds": charged_since(compute, read(clock), compute.checkpoint())})
    if not passed_challenger(work, original["deadline"], attempt=WARM_ATTEMPT):
        return None
    return verified_challenger(root, work, state, original, create=True, attempt=WARM_ATTEMPT)


def stage3_pair_resumable(work, deadline):
    directory = work / STAGE3_ATTEMPT
    return (not (directory / RESULT).is_file()
            and all(timely_receipt(directory / name, deadline) for name in (
                "plan.json", "comparison_clock.json", f"calibration_{STAGE3_ARM}/calibration.json",
                f"calibration_{STAGE3_ARM}/calibration.pt",
            )))


def resume_stage3_challenger(root, work, state, original, compute):
    directory = work / STAGE3_ATTEMPT
    plan, stage, _ = stage3_challenger_plan(work, state, original)
    if read(directory / "plan.json") != plan:
        raise ValueError("The stage 3 comparison changed after registration")
    pack = directory / f"calibration_{STAGE3_ARM}/calibration.pt"
    calibration = read(pack.with_suffix(".json"))
    with pack.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != calibration["sha256"]:
            raise ValueError("The stage 3 signed pack changed on resume")
    verify_stage3_calibration(work, plan, calibration, pack)
    result = run_attempt(root, directory, plan, state, stage, compute, STAGE3_ARM)
    spent = charged_since(compute, read(directory / "comparison_clock.json"), compute.checkpoint())
    record(directory / RESULT, {**result, "occupied_seconds": spent})
    if not passed_challenger(work, plan["deadline"], attempt=STAGE3_ATTEMPT):
        return None
    return verified_challenger(root, work, state, original, create=True, attempt=STAGE3_ATTEMPT)


def passed_challenger(work, deadline, *, attempt=ATTEMPT):
    if attempt == SIGNED_REPAIR_ATTEMPT:
        return passed_signed_repair(work, deadline)
    result = work / attempt / RESULT
    observed = read(result) if timely_receipt(result, deadline) else None
    if not isinstance(observed, dict) or observed.get("passed") is not True:
        return False
    if attempt in (NEW_STREAM_ATTEMPT, WARM_ATTEMPT, STAGE3_ATTEMPT):
        if not (observed.get("candidate", {}).get("checkpoint") and observed.get("control", {}).get("checkpoint")):
            return False
        stage = Stage(**observed["stage"])
        arm = STAGE3_ARM if attempt == STAGE3_ATTEMPT else attempt
        decision = result.with_name(f"progressive_attempt_{arm}.json")
        return (observed.get("mask_net") == stage.nominal_net and observed.get("net", 0) >= stage.minimum_net
                and timely_receipt(decision, deadline)
                and read(decision) == {key: value for key, value in observed.items() if key != "occupied_seconds"})
    if attempt != PROTECTED_ATTEMPT:
        return True
    stage = Stage(**observed["stage"])
    return (stage.cuts == SHORT_CUTS and stage.target == PROTECTED_TARGET
            and protected_dose_verified(observed, stage))


def adopted_challenger(work, *, attempt=ATTEMPT):
    return (work / attempt / ACCEPTANCE).is_file()


def verified_challenger(root, work, state, original, *, create=False, attempt=ATTEMPT):
    from pruning_progressive_reanchor import _paired_result

    if attempt == SIGNED_REPAIR_ATTEMPT:
        return verified_signed_repair(root, work, state, original, create=create)
    if attempt != ATTEMPT and attempt not in CHALLENGER_REASONS:
        raise ValueError("Unknown compact challenger")
    protected = attempt == PROTECTED_ATTEMPT
    comparison_inputs = None
    directory = work / attempt
    arm = STAGE3_ARM if attempt == STAGE3_ATTEMPT else attempt
    deadline = original["deadline"]
    plan_path = directory / "plan.json"
    result_path = directory / RESULT
    decision_path = directory / f"progressive_attempt_{arm}.json"
    candidate_path = directory / f"progressive_candidate_{arm}.json"
    calibration_path = directory / f"calibration_{arm}" / "calibration.json"
    pack_path = calibration_path.with_suffix(".pt")
    if not all(timely_receipt(path, deadline) for path in (
        plan_path, result_path, decision_path, candidate_path, calibration_path, pack_path,
    )):
        raise ValueError("The compact challenger lacks its timely plan, calibration or measurements")
    if attempt == STAGE3_ATTEMPT:
        plan, stage, comparison_inputs = stage3_challenger_plan(work, state, original)
    elif attempt == WARM_ATTEMPT:
        plan, stage, comparison_inputs = warmed_challenger_plan(root, work, state, original)
    elif attempt == NEW_STREAM_ATTEMPT:
        plan, stage, comparison_inputs = new_training_stream_plan(work, state, original)
    elif protected:
        plan, stage = protected_reserve_plan(root, work, state, original)
    else:
        plan, stage = challenger_plan(work, state, original)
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
    if attempt in (WARM_ATTEMPT, STAGE3_ATTEMPT):
        inputs["train.eval_at_start"] = True
    if protected_pruning_policy(plan):
        if (calibration.get("exclude_groups") != plan["exclude_groups"]
                or calibration.get("pruning_config") != plan["pruning_config"]):
            raise ValueError("The protected reserve opening changed its pruning exclusions")
        inputs["prune.exclude_groups"] = plan["exclude_groups"]
        cuts = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes()) if row["kind"] == "prune"]
        if [row["pos_n"] for row in cuts] != [stage.target] * stage.cuts:
            raise ValueError("The protected comparison did not realize all registered cuts")
        if attempt == STAGE3_ATTEMPT:
            verify_stage3_calibration(work, plan, calibration, pack_path)
            if not stage3_cut_layers_match(cuts) or cuts[0].get("first_mask_sha256") != digest:
                raise ValueError("The stage 3 opening differs from the verified signed subset")
    validate_training_inputs(run, inputs)
    decision = _paired_result(root, directory, state, plan, stage, result, attempt=arm)
    if protected_pruning_policy(plan) and (decision["mask_net"] != stage.nominal_net or decision["net"] < stage.minimum_net):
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
    accepted = {**decision, "reanchor_sha256": recipe_digest(proof)}
    if comparison_inputs is not None:
        accepted["comparison_inputs"] = comparison_inputs
    return plan, stage, accepted
