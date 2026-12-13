"""One matched fixed-mask EMA continuation after a late-reserve near miss."""

import math
import shutil
import time
from pathlib import Path

from fast_pruning import QualityStop, verify_control_anchor
from pruning_campaign import TrialTimeLimit
from pruning_compute import DeadlineReached
from pruning_pilot import complete_checkpoint
from pruning_progressive import (
    FIXED_CHECKPOINT_BYTES,
    Stage,
    compact_rescue_parent_ce,
    read,
    recipe_digest,
    record,
    reserve_stage,
)
from pruning_progressive_rescue import (
    LATE_RESERVE,
    continuous_reference,
    freeze,
    has_time,
    minimum_recovery_free,
    recovery_directory,
    timely_receipt,
)
from pruning_progressive_tail import STEPS, arm, pair_result, tail_run, verify_tail

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import RECOVERY_INTERVAL

DIRECTORY = "near_miss_late_reserve_ema"
ATTEMPT = "late_reserve_ema"
PREFIX_ATTEMPT = "late_reserve_ema_prefix"
TOP1_SHORTFALL = .0015
EMA_FRACTION = .25


def _timely_window(measured, steps, deadline, *, max_ce=math.inf):
    window = measured["window"]
    return [row["step"] for row in window] == list(steps) and all(
        row.get("evaluator") == DETERMINISTIC_HOLDOUT and 0 < row["t"] < deadline
        and 0 <= row["top1"] <= 1 and 0 < row["loss"] < math.inf and row["loss"] <= max_ce for row in window
    )


def _plans(root, work, state, original, stage, result):
    if original["parent"] != state["checkpoint"] or original["cycle"] != state["cycle"] + 1:
        return None
    late = work / recovery_directory(LATE_RESERVE)
    path = late / "result.json"
    deadline = original["deadline"]
    if not timely_receipt(late / "plan.json", deadline) or not timely_receipt(path, deadline):
        return None
    previous = read(path)
    failed = previous.get("candidate", {})
    if (previous.get("passed") is not False or failed.get("passed") is not False or "control" in previous
            or not failed.get("checkpoint") or type(step := failed.get("infeasible_at")) is not int):
        return None

    saved = read(late / "plan.json")
    start = saved["start"]
    early_checks = range(start + RECOVERY_INTERVAL, start + 3 * RECOVERY_INTERVAL, RECOVERY_INTERVAL)
    ceiling = compact_rescue_parent_ce(original, state)
    floor = original["min_top1"]
    if (ceiling is None or step != early_checks[-1] or not _timely_window(failed, early_checks, deadline, max_ce=ceiling)
            or failed["window"][0]["top1"] < floor
            or not round(floor - TOP1_SHORTFALL, 4) <= failed["window"][-1]["top1"] < floor):
        return None

    late_plan = freeze(root, late, state, original, stage, result, attempt=LATE_RESERVE)
    if late_plan is None:
        return None
    tip = complete_checkpoint(root / tail_run(late_plan, "candidate"), step).resolve()
    if failed["checkpoint"] != str(tip) or verify_tail(tip, late_plan, "candidate") != failed:
        raise ValueError("The EMA continuation lost its measured fixed-mask rejection")

    prefix_plan = {**late_plan, "attempt": PREFIX_ATTEMPT, "end": step}
    control_tip = root / tail_run(prefix_plan, "control") / "ckpt" / f"step_{step:08d}"
    # The EMA trial uses exactly three new checks and has no extension.
    ema_plan = {key: value for key, value in late_plan.items() if key != "first_check_top1_slack"}
    ema_plan.update(attempt=ATTEMPT, start=step, end=step + STEPS, recovery_average_new_fraction=EMA_FRACTION,
                    sources={"candidate": str(tip), "control": str(control_tip)},
                    late_reserve_plan_sha256=recipe_digest(late_plan), late_reserve_result_sha256=recipe_digest(previous),
                    control_prefix_plan_sha256=recipe_digest(prefix_plan))
    return late_plan, prefix_plan, ema_plan


def _frozen(path, expected, deadline, *, create=False):
    if create and not path.exists():
        if time.time() >= deadline:
            raise DeadlineReached("The EMA continuation missed its registered cutoff")
        record(path, expected)
        if not timely_receipt(path, deadline):
            raise DeadlineReached("The EMA continuation missed its registered cutoff")
    if not timely_receipt(path, deadline) or read(path) != expected:
        raise ValueError(f"The EMA continuation lost its timely registered evidence at {path}")


def _enough_for_pair(root, original, stage, late_plan, remaining):
    space = minimum_recovery_free(root, original, stage, late_plan["start"]) + FIXED_CHECKPOINT_BYTES
    return has_time(stage, remaining - 2 * RECOVERY_INTERVAL) and shutil.disk_usage(root).free >= space


def can_reopen_ema(root, work, state, original, deadline):
    directory = work / DIRECTORY
    terminal = directory / "result.json"
    reserve = work / "progressive_attempt_1.json"
    if (original.get("deadline") != deadline or deadline <= time.time() or not reserve.is_file()
            or terminal.is_file() and read(terminal)["passed"] is not True):
        return False
    stage = reserve_stage(Stage(**original["stage"]), original, False)
    plans = _plans(root, work, state, original, stage, read(reserve))
    if plans is None:
        return False
    if (path := directory / "plan.json").is_file():
        _frozen(path, plans[2], deadline)
        return True
    return _enough_for_pair(root, original, stage, plans[0], deadline - time.time())


def _measured_arm(root, directory, plan, compute, role):
    path = directory / f"{role}.json"
    if path.is_file() or compute is None:
        measured = read(path)
        step = measured.get("infeasible_at", plan["end"])
        tip = complete_checkpoint(root / tail_run(plan, role), step).resolve()
        if measured != verify_tail(tip, plan, role):
            raise ValueError("The saved EMA arm differs from its fixed-mask checkpoint")
    else:
        measured = arm(root, directory, plan, compute, role)
        step = measured.get("infeasible_at", plan["end"])
    steps = range(plan["start"] + RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL)
    if not _timely_window(measured, steps, plan["deadline"]):
        raise ValueError("The EMA arm lacks its registered pre-cutoff holdouts")
    _frozen(path, measured, plan["deadline"], create=compute is not None)
    return measured


def _matched_prefix(root, work, state, original, stage, late_plan, prefix_plan, compute):
    directory = work / DIRECTORY
    continuous_reference(root, directory, state, original, stage, late_plan, compute)
    segment = directory / "matched_prefix"
    if compute is not None:
        segment.mkdir(exist_ok=True)
    control = _measured_arm(root, segment, prefix_plan, compute, "control")
    checkpoint = Path(control["checkpoint"])
    candidate_run = root / tail_run(late_plan, "candidate")
    moving = read(candidate_run / "config.json")
    fixed = read(checkpoint.parents[1] / "config.json")
    if (verify_control_anchor(root, state, checkpoint) != prefix_plan["end"]
            or any(moving[key] != fixed[key] for key in ("seed", "data", "aug", "model", "optim"))
            or moving["train"].get("grad_accum_steps", 1) != fixed["train"].get("grad_accum_steps", 1)):
        raise ValueError("The EMA control prefix differs from the original fixed-mask recovery")


def run_ema(root, work, state, original, stage, result, compute):
    directory = work / DIRECTORY
    terminal = directory / "result.json"
    if original["deadline"] != compute.deadline:
        return None
    if terminal.is_file():
        return replay_ema(root, work, state, original, stage, result) if read(terminal)["passed"] is True else None
    plans = _plans(root, work, state, original, stage, result)
    if plans is None:
        return None
    late_plan, prefix_plan, plan = plans
    if (not (directory / "plan.json").is_file()
            and not _enough_for_pair(root, original, stage, late_plan, compute.remaining_seconds)):
        return None
    directory.mkdir(exist_ok=True)
    _frozen(directory / "plan.json", plan, plan["deadline"], create=True)
    try:
        candidate = _measured_arm(root, directory, plan, compute, "candidate")
        if candidate["passed"]:
            _matched_prefix(root, work, state, original, stage, late_plan, prefix_plan, compute)
            control = _measured_arm(root, directory, plan, compute, "control")
            data = pair_result(plan, state, candidate, control)
        else:
            data = {"candidate": candidate, "passed": False}
    except (QualityStop, TrialTimeLimit) as error:
        data = {"passed": False, "reason": str(error)}
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        data = {"passed": False, "reason": str(error)}
    _frozen(terminal, data, plan["deadline"], create=True)
    return (plan, data) if data["passed"] else None


def replay_ema(root, work, state, original, stage, result):
    directory = work / DIRECTORY
    terminal = directory / "result.json"
    if not terminal.is_file() or read(terminal)["passed"] is not True:
        return None
    plans = _plans(root, work, state, original, stage, result)
    if plans is None:
        raise ValueError("The accepted EMA continuation lost its qualifying reserve rejection")
    late_plan, prefix_plan, plan = plans
    _frozen(directory / "plan.json", plan, plan["deadline"])
    candidate = _measured_arm(root, directory, plan, None, "candidate")
    _matched_prefix(root, work, state, original, stage, late_plan, prefix_plan, None)
    control = _measured_arm(root, directory, plan, None, "control")
    data = pair_result(plan, state, candidate, control)
    if not data["passed"]:
        raise ValueError("The accepted EMA continuation no longer passes its paired gates")
    _frozen(terminal, data, plan["deadline"])
    return plan, data
