"""Qualify one archived positive opening separately from its later live cuts."""

import time
from dataclasses import asdict, replace
from pathlib import Path

from pruning_campaign import complete_metric_lines
from pruning_progressive import (
    OPENING_ONLY_CUTS,
    Stage,
    arm_name,
    read,
    receipt_endpoint,
    recipe_digest,
    reserve_stage,
    run_attempt,
    stage_budget_seconds,
)
from pruning_progressive_reanchor import _paired_result
from pruning_progressive_rescue import timely_receipt
from pruning_progressive_rescue_batch import DIRECTORY as BATCH_DIRECTORY
from pruning_progressive_rescue_ema import _frozen, _measured_arm

ATTEMPT = "opening"
DIRECTORY = "opening_only"
AUDIT = "opening-margin-audit.json"
PARENT_FIELDS = (
    "work", "cycle", "deadline", "total", "max_loss", "min_top1", "parent", "source", "registration_sha256",
    "live_stage2_cut_fraction", "max_layer_cut_fraction", "fixed_recovery_grad_accum_steps", "training_seed",
    "grad_accum_steps", "control_source_holdout_sha256", "early_control_holdout_every", "checkpoint_every",
)


def _plan(root, work, state, original):
    audit_path = work / AUDIT
    if "exclude_groups" in original or not audit_path.is_file():
        return None
    deadline = original["deadline"]
    batch = work / BATCH_DIRECTORY
    reserve_path = work / "progressive_attempt_1.json"
    calibration = work / "calibration_0" / "calibration.json"
    receipts = (audit_path, calibration, reserve_path, batch / "plan.json", batch / "result.json")
    if (original.get("four_cut_tail") is not True or original.get("candidate_first") is not True
            or original["source"] != original["parent"] or original["parent"] != state["checkpoint"]
            or not all(timely_receipt(path, deadline) for path in receipts)):
        return None

    audit, pack = read(audit_path), read(calibration)
    stage = Stage(**original["stage"])
    origin = root / arm_name(root, original, "candidate_0", moving=True)
    opened = [row for row in audit["openings"] if row["run"] == str(origin)]
    if (audit["source"] != state["checkpoint"] or audit["source_step"] != stage.start or audit["split"] != "train"
            or stage.start != state["step"] or len(opened) != 1 or len(audit["panels"]) != 2):
        return None
    opening = opened[0]
    if (opening["target"] != stage.target or opening["positive_removals"] != stage.target
            or opening["negative_removals"] or opening["pack"] != str(calibration.with_suffix(".pt"))
            or opening["pack_sha256"] != pack["sha256"] or pack["source"] != state["checkpoint"]
            or len(opening["panels"]) != 2 or not all(row["wrong_to_correct"] > row["correct_to_wrong"]
                and row["near_boundary_images"] > 0 and row["near_boundary_mean_margin_delta"] > 0 for row in opening["panels"])):
        return None

    prior, failure = (read(batch / name) for name in ("plan.json", "result.json"))
    rejected = failure.get("candidate", {})
    reserve = read(reserve_path)
    reserve_recipe = reserve_stage(stage, original, False)
    if (failure.get("passed") is not False or "control" in failure or rejected.get("passed") is not False
            or not rejected.get("checkpoint") or prior["parent"] != state["checkpoint"] or prior["deadline"] != deadline
            or prior["reserve_sha256"] != recipe_digest(reserve)
            or prior["start"] != receipt_endpoint(reserve_recipe, reserve["candidate"])
            or prior["sources"]["candidate"] != reserve["candidate"]["checkpoint"]):
        return None
    terminal = _measured_arm(root, batch, prior, None, "candidate")
    _frozen(batch / "result.json", {"candidate": terminal, "passed": False}, deadline)

    stage = replace(stage, cuts=OPENING_ONLY_CUTS)
    plan = {key: original[key] for key in PARENT_FIELDS if key in original}
    plan.update(stage=asdict(stage), candidate_first=True, decision_holdout_only=True, continuous_compact_recovery=True,
                stop_infeasible=True, continue_feasible_window=True, opening_audit_sha256=recipe_digest(audit),
                rejected_batch_sha256=recipe_digest((prior, failure)), reused_primary_calibration_sha256=recipe_digest(pack))
    return plan, stage


def can_open(root, work, state, original, deadline):
    directory = work / DIRECTORY
    terminal = directory / "result.json"
    if (deadline is None or original.get("deadline") != deadline or deadline <= time.time()
            or terminal.is_file() and read(terminal)["passed"] is not True):
        return False
    trial = _plan(root, work, state, original)
    return trial is not None and ((directory / "plan.json").is_file()
           or deadline - time.time() > stage_budget_seconds(trial[1]) + 500)


def verify_opening_pack(work, plan, candidate):
    if not candidate.get("checkpoint"):
        return
    calibration = work / "calibration_0" / "calibration.json"
    pack = read(calibration)
    run = Path(candidate["checkpoint"]).parents[1]
    config = read(run / "config.json")["prune"]
    cuts = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes()) if row["kind"] == "prune"]
    if (recipe_digest(pack) != plan["reused_primary_calibration_sha256"]
            or config.get("bounded_pack") != str(calibration.with_suffix(".pt"))
            or config.get("bounded_digest") != pack["sha256"] or len(cuts) != 1
            or cuts[0].get("first_mask_sha256") != pack["sha256"]):
        raise ValueError("The measured opening differs from the audited signed calibration")


def _finish(directory, plan, stage, decision, *, create=False):
    receipt = {"plan_sha256": recipe_digest(plan), "decision_sha256": recipe_digest(decision), "passed": decision["passed"]}
    _frozen(directory / "result.json", receipt, plan["deadline"], create=create)
    if decision["passed"]:
        return plan, stage, {**decision, "reanchor_sha256": recipe_digest(receipt)}
    return None


def run_opening(root, work, state, original, compute):
    directory = work / DIRECTORY
    terminal = directory / "result.json"
    if terminal.is_file():
        return replay_opening(root, work, state, original) if read(terminal)["passed"] is True else None
    trial = _plan(root, work, state, original)
    if trial is None:
        return None
    plan, stage = trial
    frozen = directory / "plan.json"
    if not frozen.is_file() and compute.remaining_seconds <= stage_budget_seconds(stage) + 500:
        return None
    directory.mkdir(exist_ok=True)
    _frozen(frozen, plan, plan["deadline"], create=True)
    decision = run_attempt(root, work, plan, state, stage, compute, ATTEMPT)
    verify_opening_pack(work, plan, decision["candidate"])
    return _finish(directory, plan, stage, decision, create=True)


def replay_opening(root, work, state, original):
    trial = _plan(root, work, state, original)
    if trial is None:
        raise ValueError("The accepted opening has no verified selection evidence")
    plan, stage = trial
    directory = work / DIRECTORY
    _frozen(directory / "plan.json", plan, plan["deadline"])
    decision_path = work / f"progressive_attempt_{ATTEMPT}.json"
    if not timely_receipt(decision_path, plan["deadline"]):
        raise ValueError("The accepted opening missed its cutoff witness")
    decision = _paired_result(root, work, plan, state, stage, read(decision_path), attempt=ATTEMPT)
    verify_opening_pack(work, plan, decision["candidate"])
    return _finish(directory, plan, stage, decision)
