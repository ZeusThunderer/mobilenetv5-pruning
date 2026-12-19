"""One measured batch-128 recovery after a late-reserve EMA rejection."""

import shutil
import time

from fast_pruning import QualityStop
from pruning_campaign import TrialTimeLimit
from pruning_compute import CHECKPOINT_GRACE_SECONDS
from pruning_progressive import (
    Stage,
    compact_rescue_parent_ce,
    read,
    recipe_digest,
    reserve_stage,
)
from pruning_progressive_rescue import (
    continuous_reference,
    minimum_recovery_free,
    timely_receipt,
)
from pruning_progressive_rescue_ema import DIRECTORY as EMA_DIRECTORY
from pruning_progressive_rescue_ema import (
    TOP1_SHORTFALL,
    _frozen,
    _measured_arm,
    _plans,
    _timely_window,
)
from pruning_progressive_tail import (
    BATCH128_TAIL_ALLOWANCE,
    LATE_RESERVE_BATCH128,
    pair_result,
)

from sparsify.train.recovery import RECOVERY_INTERVAL

DIRECTORY = "near_miss_late_reserve_batch128"
ATTEMPT = LATE_RESERVE_BATCH128
BATCH_STEPS = 6 * RECOVERY_INTERVAL


def _plan(root, work, state, original, stage, result):
    ema_directory = work / EMA_DIRECTORY
    terminal = ema_directory / "result.json"
    deadline = original["deadline"]
    if not timely_receipt(ema_directory / "plan.json", deadline) or not timely_receipt(terminal, deadline):
        return None
    previous = read(terminal)
    failed = previous.get("candidate", {})
    if (previous.get("passed") is not False or failed.get("passed") is not False or "control" in previous
            or not failed.get("checkpoint") or type(step := failed.get("infeasible_at")) is not int):
        return None

    saved = read(ema_directory / "plan.json")
    ceiling = compact_rescue_parent_ce(original, state)
    floor = original["min_top1"]
    if (ceiling is None or step != saved["start"] + RECOVERY_INTERVAL
            or not _timely_window(failed, (step,), deadline, max_ce=ceiling)
            or not round(floor - TOP1_SHORTFALL, 4) <= failed["window"][0]["top1"] < floor):
        return None

    plans = _plans(root, work, state, original, stage, result)
    if plans is None:
        return None
    late_plan, _, ema_plan = plans
    _frozen(ema_directory / "plan.json", ema_plan, deadline)
    candidate = _measured_arm(root, ema_directory, ema_plan, None, "candidate")
    _frozen(terminal, {"candidate": candidate, "passed": False}, deadline)
    batch_plan = {key: value for key, value in late_plan.items() if key not in ("stop_infeasible", "first_check_top1_slack")}
    batch_plan.update(attempt=ATTEMPT, end=late_plan["start"] + BATCH_STEPS, grad_accum_steps=2,
                      ema_plan_sha256=recipe_digest(ema_plan), ema_rejection_sha256=recipe_digest(previous),
                      late_reserve_plan_sha256=recipe_digest(late_plan))
    return late_plan, batch_plan


def _enough_for_pair(root, original, stage, late_plan, remaining):
    prefix_allowance = .65 * (late_plan["start"] - stage.start) + 360
    required = 2 * BATCH128_TAIL_ALLOWANCE + prefix_allowance + CHECKPOINT_GRACE_SECONDS
    return remaining > required and shutil.disk_usage(root).free >= minimum_recovery_free(
        root, original, stage, late_plan["start"],
    )


def can_reopen_batch(root, work, state, original, deadline):
    directory = work / DIRECTORY
    terminal = directory / "result.json"
    reserve = work / "progressive_attempt_1.json"
    if (original.get("deadline") != deadline or deadline <= time.time() or not reserve.is_file()
            or terminal.is_file() and read(terminal)["passed"] is not True):
        return False
    stage = reserve_stage(Stage(**original["stage"]), original, False)
    plans = _plan(root, work, state, original, stage, read(reserve))
    if plans is None:
        return False
    late_plan, plan = plans
    if (path := directory / "plan.json").is_file():
        _frozen(path, plan, deadline)
        return True
    return _enough_for_pair(root, original, stage, late_plan, deadline - time.time())


def run_batch(root, work, state, original, stage, result, compute):
    directory = work / DIRECTORY
    terminal = directory / "result.json"
    if original["deadline"] != compute.deadline:
        return None
    if terminal.is_file():
        return replay_batch(root, work, state, original, stage, result) if read(terminal)["passed"] is True else None
    plans = _plan(root, work, state, original, stage, result)
    if plans is None:
        return None
    late_plan, plan = plans
    if (not (directory / "plan.json").is_file()
            and not _enough_for_pair(root, original, stage, late_plan, compute.remaining_seconds)):
        return None
    directory.mkdir(exist_ok=True)
    _frozen(directory / "plan.json", plan, plan["deadline"], create=True)
    try:
        candidate = _measured_arm(root, directory, plan, compute, "candidate")
        if candidate["passed"]:
            continuous_reference(root, directory, state, original, stage, late_plan, compute)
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


def replay_batch(root, work, state, original, stage, result):
    directory = work / DIRECTORY
    terminal = directory / "result.json"
    if not terminal.is_file() or read(terminal)["passed"] is not True:
        return None
    plans = _plan(root, work, state, original, stage, result)
    if plans is None:
        raise ValueError("The accepted batch-128 continuation lost its measured EMA rejection")
    late_plan, plan = plans
    _frozen(directory / "plan.json", plan, plan["deadline"])
    candidate = _measured_arm(root, directory, plan, None, "candidate")
    continuous_reference(root, directory, state, original, stage, late_plan, None)
    control = _measured_arm(root, directory, plan, None, "control")
    data = pair_result(plan, state, candidate, control)
    if not data["passed"]:
        raise ValueError("The accepted batch-128 continuation no longer passes its paired gates")
    _frozen(terminal, data, plan["deadline"])
    return plan, data
