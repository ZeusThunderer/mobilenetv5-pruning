"""One signed allocation change after a smaller, same-rate dose degraded accuracy."""

import math
from dataclasses import asdict

from pruning_pilot import holdout
from pruning_progressive import (
    SKIPPED_CONTROL,
    Stage,
    arm_name,
    read,
    recipe_digest,
    run_attempt,
    stage_budget_seconds,
    verify_arm,
)
from pruning_progressive_reanchor import (
    FALLBACK_RESULT,
    PAIR_RECEIPT,
    _failure,
    _frozen,
    _paired_result,
    _reserve_calibration,
    _success,
)

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT

ATTEMPT = "allocation"
RESULT = "result.json"
PAIR = f"progressive_attempt_{ATTEMPT}.json"
STAGE2_CAP = .18


def stage2_fraction(run, stage):
    from pruning_campaign import complete_metric_lines

    rows = (row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes()))
    cuts = [row for row in rows if row["kind"] == "prune"]
    if ([cut["step"] for cut in cuts] != stage.cut_steps or len(cuts) < 3 or any(
        cut["pos_n"] != stage.target or cut["neg_n"] != 0 or sum(cut["layer_removed"].values()) != cut["pos_n"]
        or any(type(value) is not int or value < 0 for value in cut["layer_removed"].values()) for cut in cuts
    )):
        raise ValueError("The original dose lacks a complete signed layer allocation")
    live = cuts[1:]
    stage2 = sum(value for cut in live for name, value in cut["layer_removed"].items() if name.startswith("blocks.2."))
    return stage2 / (len(live) * stage.target)


def expected_plan(root, work, state, original, reanchor, probe, fallback):
    outcome_path = work / "reanchor" / FALLBACK_RESULT
    if "live_stage2_cut_fraction" in original or not outcome_path.is_file():
        return None
    outcome = read(outcome_path)
    if outcome.get("passed") is not False:
        return None
    decision_path = work / PAIR_RECEIPT
    failed = read(decision_path)
    small, full = Stage(**fallback["stage"]), Stage(**original["stage"])
    candidate = failed["candidate"]
    if candidate.get("infeasible_at") != small.window[0] or not candidate.get("checkpoint"):
        return None
    if (outcome != {**_failure(reanchor, probe), "decision_sha256": recipe_digest(failed)}
            or any(path.stat().st_ctime_ns / 1e9 >= original["deadline"] for path in (outcome_path, decision_path))
            or failed["passed"] or failed["control"] != SKIPPED_CONTROL or failed["stage"] != asdict(small)
            or failed["plan_sha256"] != recipe_digest(fallback) or candidate != read(work / "progressive_candidate_reanchor.json")
            or fallback["source"] != original["source"] or small.start != full.start or small.lr != full.lr
            or small.floor_lr != full.floor_lr or full.cuts != small.cuts or full.cuts != 15 or small.target >= full.target):
        raise ValueError("Stage 2 allocation requires the verified rejected smaller dose at the same learning rate")
    verify_arm(root, fallback, small, candidate, moving=True)
    primary = read(work / "progressive_attempt_0.json")
    if recipe_digest(primary) != reanchor["rejections"][0]:
        raise ValueError("Stage 2 allocation lost its original larger-dose comparison")
    full_run = root / primary["candidate"]["run"]
    small_run = root / candidate["run"]
    primary_end = primary["candidate"].get("infeasible_at", full.end)
    large_metrics = holdout(full_run)
    large_rows = [large_metrics.get(step, {}) for step in full.window if step <= primary_end]
    small_row = holdout(small_run).get(full.window[0], {})
    threshold = original["min_top1"]
    if (not large_rows or any(row.get("evaluator") != DETERMINISTIC_HOLDOUT
                             or not 0 < row.get("t", math.inf) < original["deadline"] for row in (*large_rows, small_row))
            or any(not threshold - .001 <= row["top1"] <= 1 or not 0 < row["loss"] <= original["max_loss"] for row in large_rows)
            or sum(row["top1"] < threshold for row in large_rows) != 1
            or not 0 <= small_row["top1"] < threshold - .001 or small_row["top1"] > large_rows[0]["top1"] - .001
            or not 0 < small_row["loss"] <= large_rows[0]["loss"]):
        return None
    concentration = stage2_fraction(full_run, full)
    if concentration < .30:
        return None
    calibration = _reserve_calibration(work, original, full, label="calibration_0")
    if calibration is None:
        return None
    shared = {key: value for key, value in fallback.items() if key != "reused_reserve_calibration_sha256"}
    return {**shared, "stage": asdict(full), "live_stage2_cut_fraction": STAGE2_CAP,
            "reused_primary_calibration_sha256": calibration, "original_stage2_fraction": concentration,
            "rejected_lower_rate_sha256": recipe_digest(outcome)}


def registered_plan(root, work, state, original, reanchor, probe, fallback):
    trial = work / ATTEMPT
    path = trial / "plan.json"
    expected = expected_plan(root, work, state, original, reanchor, probe, fallback)
    if path.is_file():
        if expected is None or trial.resolve() != trial or path.stat().st_ctime_ns / 1e9 >= original["deadline"]:
            raise ValueError("The frozen stage 2 allocation lost its verified evidence or cutoff")
        _frozen(path, expected)
    elif expected is not None:
        stage = Stage(**expected["stage"])
        arms = ((f"candidate_{ATTEMPT}", True), (f"control_{stage.control_key}", False))
        if (trial.is_symlink() or trial.exists() and (not trial.is_dir() or any(trial.iterdir())) or any(
            (root / arm_name(root, expected, label, moving=moving)).exists() for label, moving in arms
        )):
            raise ValueError("Stage 2 allocation conflicts with an existing run or receipt")
    return expected


def allocation_rejection(trial, reanchor, probe, plan):
    paths = (trial / RESULT, trial / PAIR)
    outcome, decision = (read(path) for path in paths)
    expected = {**_failure(reanchor, probe), "retry_plan_sha256": recipe_digest(plan), "decision_sha256": recipe_digest(decision)}
    if (outcome != expected or decision["passed"] is not False or decision["plan_sha256"] != recipe_digest(plan)
            or any(path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in paths)):
        raise ValueError("The rejected allocation differs from its measured decision")
    return decision


def can_allocate(root, work, state, original, reanchor, fallback, remaining):
    trial = work / ATTEMPT
    probe = read(work / "reanchor/probe.json")
    plan = registered_plan(root, work, state, original, reanchor, probe, fallback)
    if plan is None:
        return False
    stage = Stage(**plan["stage"])
    if (trial / RESULT).is_file() and read(trial / RESULT)["passed"] is not True:
        from pruning_progressive_allocation_tail import can_allocation_tail

        decision = allocation_rejection(trial, reanchor, probe, plan)
        return can_allocation_tail(root, work, state, plan, stage, decision, remaining)
    return (trial / "plan.json").is_file() or remaining > stage_budget_seconds(stage)


def allocation_tail_acceptance(work, reanchor, probe, plan, tail, *, create=False):
    from pruning_progressive_allocation_tail import DIRECTORY, LOW_DROPOUT

    tail_plan, result = tail
    trial = LOW_DROPOUT if tail_plan["attempt"] == LOW_DROPOUT else DIRECTORY
    path = work / trial / "acceptance.json"
    if not create and (not path.is_file() or path.stat().st_ctime_ns / 1e9 >= plan["deadline"]):
        raise ValueError("The allocation recovery lacks a timely acceptance witness")
    return _success(path, reanchor, probe, {**plan, "allocation_tail_sha256": recipe_digest(tail_plan)},
                    {**result, "recovery_end": tail_plan["end"]}, create=create)


def replay_allocation(root, work, state, original, reanchor, probe, fallback):
    trial = work / ATTEMPT
    plan = registered_plan(root, work, state, original, reanchor, probe, fallback)
    if (plan is None or not (trial / RESULT).is_file() or (trial / RESULT).stat().st_ctime_ns / 1e9 >= original["deadline"]):
        raise ValueError("Stage 2 allocation lacks a verifiable result before the cutoff")
    stage = Stage(**plan["stage"])
    if read(trial / RESULT)["passed"] is not True:
        from pruning_progressive_allocation_tail import replay_allocation_tail

        decision = allocation_rejection(trial, reanchor, probe, plan)
        tail = replay_allocation_tail(root, work, state, plan, stage, decision)
        if tail is None:
            raise ValueError("The allocation recovery did not pass the registered comparison")
        return allocation_tail_acceptance(work, reanchor, probe, plan, tail)
    result = _paired_result(root, trial, state, plan, stage, read(trial / PAIR), attempt=ATTEMPT)
    return _success(trial / RESULT, reanchor, probe, plan, result)


def run_allocation(root, work, state, original, reanchor, probe, fallback, compute):
    trial = work / ATTEMPT
    if (trial / RESULT).is_file() and read(trial / RESULT)["passed"] is True:
        return replay_allocation(root, work, state, original, reanchor, probe, fallback)
    plan = registered_plan(root, work, state, original, reanchor, probe, fallback)
    if plan is None:
        return None
    stage = Stage(**plan["stage"])
    plan_path = trial / "plan.json"
    if not plan_path.is_file():
        if compute.remaining_seconds <= stage_budget_seconds(stage):
            return None
        trial.mkdir(exist_ok=True)
        _frozen(plan_path, plan, create=True)
    if not (trial / PAIR).is_file():
        run_attempt(root, trial, plan, state, stage, compute, ATTEMPT)
    result = read(trial / PAIR)
    if result["passed"] is not True:
        from pruning_progressive_allocation_tail import run_allocation_tail

        _frozen(trial / RESULT, {**_failure(reanchor, probe), "retry_plan_sha256": recipe_digest(plan),
                                "decision_sha256": recipe_digest(result)}, create=True)
        decision = allocation_rejection(trial, reanchor, probe, plan)
        tail = run_allocation_tail(root, work, state, plan, stage, decision, compute)
        return allocation_tail_acceptance(work, reanchor, probe, plan, tail, create=True) if tail is not None else None
    result = _paired_result(root, trial, state, plan, stage, result, attempt=ATTEMPT)
    return _success(trial / RESULT, reanchor, probe, plan, result, create=True)
