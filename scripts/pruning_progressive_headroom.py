"""Replay the fixed-mask headroom probe before using its checkpoint for pruning."""

import argparse
import fcntl
import math
import signal
import time
from dataclasses import asdict
from pathlib import Path

from fast_pruning import QualityStop, train, verify_control_anchor
from pruning_bounded import observed_full_recovery
from pruning_campaign import (
    TrialTimeLimit,
    check_resources,
    stop_campaign,
    validate_training_inputs,
)
from pruning_compute import ComputeBudget
from pruning_pilot import complete_checkpoint, holdout, same_checkpoint_masks
from pruning_progressive import (
    COMMIT,
    MIN_FREE_FIXED,
    PROGRESSIVE_WORK,
    QUALITY_STOP_V2,
    QUALITY_STOP_V3,
    SKIPPED_CONTROL,
    Stage,
    activity,
    arm_inputs,
    arm_name,
    checkpoint_interval,
    holdout_window,
    progressive_gate,
    read,
    receipt_endpoint,
    recipe_digest,
    record,
    recovery_ceiling,
    reserve_stage,
    stage_budget_seconds,
    timed_phase,
    verify_arm,
    verify_headroom_request,
)

from sparsify.train.recovery import RECOVERY_INTERVAL, recovery_window_passes

MIN_TOP1 = .837
MAX_CE = .631
SPAN = 3 * RECOVERY_INTERVAL
DIRECT_DIRECTORY = "parent_headroom"
DIRECT_UPDATES = 5 * RECOVERY_INTERVAL
DIRECT_ALLOWANCE = 1400


def rejection_rotation(work, attempt):
    name = "progressive_rejected_rotation.json" if attempt == 0 else "progressive_rejected_reserve_rotation.json"
    return work / name


def _rotated_rejection(run, registration, stage, receipt):
    if registration.get("continuous_compact_recovery"):
        limit = recovery_ceiling(stage, registration)
        endpoint = receipt_endpoint(stage, receipt)
        inputs = arm_inputs(registration, stage, run.name, moving=True)
        inputs["train.ckpt_every"] = checkpoint_interval(registration, stage, run.name, moving=True)
        validate_training_inputs(run, inputs)
        metrics = holdout(run)
        steps = range(stage.window[0], endpoint + 1, RECOVERY_INTERVAL)
        decision = progressive_gate(stage, registration).decision(metrics, stage.start, endpoint, RECOVERY_INTERVAL)
        if (receipt.get("endpoint") != endpoint or endpoint not in range(stage.end, limit + 1, RECOVERY_INTERVAL)
                or not decision or decision["status"] in ("passed", "continue")
                or endpoint < limit and receipt.get("infeasible_at") != endpoint
                or endpoint == limit and [metrics.get(step) for step in holdout_window(endpoint)] != receipt.get("window")
                or not observed_full_recovery(run, stage.average_from, steps, moving=True, deterministic_holdout=True)):
            raise ValueError("The rotated compact candidate differs from its measured absolute rejection")
        return
    validate_training_inputs(run, {"init.ckpt": registration["source"], "prune.enabled": True, "defrost.enabled": True,
                                   "optim.lr": stage.lr, "optim.schedule": "linear_tail_recovery",
                                   "train.steps": stage.end - stage.start,
                                   "train.moving_recovery_average_start": stage.average_from})
    metrics = holdout(run)
    early = receipt.get("infeasible_at")
    steps = stage.window if early is None else [step for step in stage.window if step <= early]
    if early is None:
        missed = ([metrics.get(step) for step in steps] == receipt.get("window")
                  and not recovery_window_passes(metrics, stage.end, registration["max_loss"], registration["min_top1"]))
    else:
        if not registration.get("stop_infeasible") or early not in stage.window[:-1]:
            raise ValueError("The rotated candidate reports an unregistered early stop")
        decision = progressive_gate(stage, registration).decision(metrics, stage.start, early, RECOVERY_INTERVAL)
        missed = bool(decision and decision.get("infeasible_step") in steps)
    if not missed or not observed_full_recovery(run, stage.average_from, steps, moving=True, deterministic_holdout=True):
        raise ValueError("The rotated candidate differs from its measured absolute rejection")


def _rejections(root, work, registration, stage):
    plan_sha = recipe_digest(registration)
    decisions = []
    for attempt, recipe in enumerate((stage, reserve_stage(stage, registration, False))):
        result = read(work / f"progressive_attempt_{attempt}.json")
        receipt = read(work / f"progressive_candidate_{attempt}.json")
        name = arm_name(root, registration, f"candidate_{attempt}", moving=True)
        step = receipt_endpoint(recipe, receipt)
        tip = root / name / "ckpt" / f"step_{step:08d}"
        identity = {"plan_sha256": plan_sha, "stage": asdict(recipe)}
        if (result.get("passed") is not False or receipt.get("passed") is not False
                or result.get("candidate") != receipt or result.get("control") != SKIPPED_CONTROL or result.get("paired") != []
                or any(result.get(key) != value or receipt.get(key) != value for key, value in identity.items())
                or receipt.get("run") != name or receipt.get("checkpoint") != str(tip) or tip.resolve() != tip):
            raise ValueError("Headroom probe requires both registered absolute rejections")
        digest = recipe_digest(result)
        rotation = rejection_rotation(work, attempt)
        if rotation.is_file():
            if read(rotation) != {"result_sha256": digest, "checkpoint": str(tip)}:
                raise ValueError("The rejected checkpoint differs from its rotation witness")
            if not tip.exists():
                _rotated_rejection(root / name, registration, recipe, receipt)
                decisions.append(digest)
                continue
        verify_arm(root, registration, recipe, receipt, moving=True)
        decisions.append(digest)
    return decisions


def _verify_headroom(root, state, deadline):
    root = Path(root).resolve()
    cycle = state["cycle"] + 1
    work = root / f"cycle_{cycle:03d}" / "progressive_v2"
    registration = read(work / "progressive_plan.json")
    if (registration.get("work") != "progressive_v2" or registration.get("candidate_first") is not True
            or registration.get("cycle") != cycle or registration.get("parent") != state["checkpoint"]
            or type(deadline) not in (int, float) or not math.isfinite(deadline) or registration.get("deadline") != deadline):
        raise ValueError("Headroom probe does not belong to the registered v2 parent and deadline")
    stage = Stage(**registration["stage"])
    name = f"fast_c{cycle:03d}_progressive_control_{stage.control_key}"
    run = root / name
    source = complete_checkpoint(run, stage.end).resolve()
    metrics = holdout(run)
    previous_window = [metrics[step] for step in stage.window]
    reference = {"run": name, "checkpoint": str(source), "window": previous_window,
                 "passed": recovery_window_passes(metrics, stage.end, registration["max_loss"], registration["min_top1"])}
    _, reference_config = verify_arm(root, registration, stage, reference, moving=False)

    start, end = stage.end, stage.end + SPAN
    probe = work / "headroom"
    plan = {"progressive_plan_sha256": recipe_digest(registration), "parent": state["checkpoint"],
            "source": str(source), "start": start, "end": end, "lr": stage.lr, "deadline": deadline,
            "previous_window": previous_window, "min_top1": MIN_TOP1, "max_ce": MAX_CE,
            "rejections": _rejections(root, work, registration, stage)}
    if read(probe / "plan.json") != plan:
        raise ValueError("The headroom plan differs from its registered source and rejections")

    run = root / f"fast_c{cycle:03d}_progressive_v2_control_headroom"
    tip = complete_checkpoint(run, end)
    inputs = {key: reference_config[key] for key in ("seed", "data", "aug", "model")}
    inputs.update({f"optim.{key}": value for key, value in reference_config["optim"].items()
                   if key not in ("schedule", "min_lr_ratio", "recovery_start_step", "recovery_decay_steps")})
    inputs.update({"init.ckpt": str(source), "init.damage": None, "init.selection": None,
                   "init.saved_mask_repair": None, "init.saved_mask_repair_sha256": None,
                   "prune.enabled": False, "defrost.enabled": False, "collector.enabled": False,
                   "optim.schedule": "constant", "optim.averaged_recovery_lr": None,
                   "train.steps": SPAN, "train.eval_every": RECOVERY_INTERVAL, "train.eval_relative": True,
                   "train.recovery_weight_average_every": RECOVERY_INTERVAL,
                   "train.averaged_recovery_margin_weight": None, "train.label_smoothing_switch": None,
                   "train.full_resolution_after": None})
    validate_training_inputs(run, inputs)
    steps = range(start + RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL)
    if (tip.resolve() != tip or not (tip / "recovery_average.pt").is_file() or not same_checkpoint_masks(source, tip)
            or verify_control_anchor(root, state, tip) != end
            or not observed_full_recovery(run, start, steps, deterministic_holdout=True)):
        raise ValueError("The headroom checkpoint differs from its fixed-mask recovery schedule")
    metrics = holdout(run)
    window = [metrics[step] for step in steps]
    path = probe / "result.json"
    result = read(path)
    passed = all(row["top1"] >= MIN_TOP1 for row in window) and window[-1]["loss"] <= MAX_CE
    if (not all(0 <= row["top1"] <= 1 and 0 < row["loss"] < math.inf and 0 < row["t"] < deadline for row in window)
            or path.stat().st_ctime_ns / 1e9 >= deadline or result.get("passed") is not passed
            or result != {"plan_sha256": recipe_digest(plan), "checkpoint": str(tip), "window": window, "passed": passed}):
        raise ValueError("The headroom result does not match its deterministic window before the cutoff")
    return {**result, "source": str(source), "previous_window": previous_window, "receipt_sha256": recipe_digest(result)}


def verify_headroom_probe(root, state, deadline) -> dict:
    """Verify the complete probe, including outcomes below the headroom threshold."""
    try:
        return _verify_headroom(root, state, deadline)
    except RuntimeError as error:
        raise ValueError(f"Invalid headroom evidence: {error}") from error


def verify_headroom(root, state, deadline) -> dict:
    """Return the qualified warm source and its receipt identity without advancing the cursor."""
    root = Path(root).resolve()
    if (direct_work(root, state) / "plan.json").is_file():
        return verify_direct_headroom(root, state, deadline)
    result = verify_headroom_probe(root, state, deadline)
    if not result["passed"]:
        raise ValueError("The headroom result does not match a qualifying deterministic window before the cutoff")
    return {key: result[key] for key in ("checkpoint", "receipt_sha256")}


def lower_lr_evidence(root, state, deadline, headroom):
    """Use a different training schedule only after both warm moving arms miss quality."""
    cycle = state["cycle"] + 1
    work = root / f"cycle_{cycle:03d}" / PROGRESSIVE_WORK[3]
    plan = read(work / "progressive_plan.json")
    stage = Stage(**plan["stage"])
    if (plan.get("work") != PROGRESSIVE_WORK[3] or plan.get("candidate_first") is not True
            or plan["cycle"] != cycle or plan["deadline"] != deadline or plan["parent"] != state["checkpoint"]
            or plan["source"] != headroom["checkpoint"] or plan.get("headroom_sha256") != headroom["receipt_sha256"]
            or stage != Stage(int(Path(headroom["checkpoint"]).name.removeprefix("step_")), 15,
                              headroom.get("initial_target", 25344))):
        raise ValueError("The lower learning rate requires the original warm pair and its qualified dose")
    lr = stage.lr / 2
    digest = recipe_digest({"plan_sha256": recipe_digest(plan), "lr": lr,
                            "rejections": _rejections(root, work, plan, stage)})
    return {"sha256": digest, "lr": lr, "prior_registration_sha256": plan["registration_sha256"]}


def lower_lr_registration(root, state, settings, deadline):
    """Register one lower-rate pair and keep the warm source and its accepted parent."""
    request = settings["progressive_pruning"]
    stop = read(root / "status.json")
    cycle = root / f"cycle_{state['cycle'] + 1:03d}"
    if (request.get("version") != 3 or stop["state"] != "quality_stop" or stop["reason"] != QUALITY_STOP_V3
            or request.get("initial_cycle") != state["cycle"] or deadline <= time.time()
            or read(root / "accepted.json") != state or any((cycle / name).exists() for name in ("accepted.json", COMMIT))):
        raise ValueError("The lower-rate restart requires the terminal warm pair and no pending acceptance")
    headroom = verify_headroom_request(root, state, request, deadline)
    evidence = lower_lr_evidence(root, state, deadline, headroom)
    if evidence["prior_registration_sha256"] != recipe_digest(request):
        raise ValueError("The lower-rate restart differs from the active warm registration")
    stage = Stage(int(Path(headroom["checkpoint"]).name.removeprefix("step_")), 15, request["initial_target"])
    if deadline - time.time() <= stage_budget_seconds(stage):
        raise ValueError("The lower-rate matched pair cannot finish before the cutoff")
    return {**request, "version": 4, "lower_lr_sha256": evidence["sha256"], "initial_lr": evidence["lr"]}


def direct_work(root, state):
    return root / f"cycle_{state['cycle'] + 1:03d}" / "progressive_v2" / DIRECT_DIRECTORY


def direct_plan(root, state, deadline):
    work = direct_work(root, state).parent
    original = read(work / "progressive_plan.json")
    cycle, start = state["cycle"] + 1, state["step"]
    source = state["checkpoint"]
    stage = Stage(**original["stage"])
    if (original.get("work") != "progressive_v2" or original.get("candidate_first") is not True
            or original["cycle"] != cycle or original["deadline"] != deadline or stage.start != start
            or original["source"] != source or original["parent"] != source):
        raise ValueError("Fixed-mask headroom requires the original accepted parent after a v2 rejection")
    prior = state["deadline_policy"]["progressive"]
    if prior["registration_sha256"] != original["registration_sha256"]:
        raise ValueError("Fixed-mask headroom lost its registered accepted predecessor")
    return {"cycle": cycle, "work": original["work"], "parent": source, "candidate_first": True, "deadline": deadline,
            "start": start, "end": start + DIRECT_UPDATES, "average_from": start + 2 * RECOVERY_INTERVAL,
            "lr": stage.floor_lr, "initial_target": min(stage.target, prior["stage"]["target"]),
            "min_top1": MIN_TOP1, "max_ce": MAX_CE, "progressive_plan_sha256": recipe_digest(original),
            "rejections": _rejections(root, work, original, stage)}


def direct_endpoint(root, plan):
    run = root / f"fast_c{plan['cycle']:03d}_progressive_v2_control_parent_headroom"
    return complete_checkpoint(run, plan["end"])


def direct_result(root, state, plan):
    return fixed_mask_probe_result(root, state, plan, direct_endpoint(root, plan))


def fixed_mask_probe_result(root, state, plan, tip):
    run, source = tip.parents[1], Path(plan["parent"])
    average = plan["average_from"]
    steps = range(average + RECOVERY_INTERVAL, plan["end"] + 1, RECOVERY_INTERVAL)
    config = read(source.parents[1] / "config.json")
    inputs = {key: config[key] for key in ("seed", "data", "aug", "model")}
    inputs.update({"init.ckpt": str(source), "init.damage": None, "init.selection": None, "init.saved_mask_repair": None,
                   "prune.enabled": False, "defrost.enabled": False, "collector.enabled": False, "optim.lr": plan["lr"],
                   "optim.schedule": "constant", "optim.averaged_recovery_lr": None, "train.eval_relative": True,
                   "train.steps": DIRECT_UPDATES, "train.eval_every": RECOVERY_INTERVAL,
                   "train.fixed_recovery_average_start": average, "train.recovery_weight_average_every": RECOVERY_INTERVAL,
                   "train.deterministic_recovery_holdout_start": steps.start, "train.label_smoothing_switch": None,
                   "train.averaged_recovery_margin_weight": None, "train.full_resolution_after": None})
    if "floor_lr" in plan:
        inputs.update({"optim.schedule": "linear_tail_recovery", "optim.min_lr_ratio": plan["floor_lr"] / plan["lr"],
                       "optim.recovery_start_step": plan["decay_from"], "optim.recovery_decay_steps": plan["end"] - plan["decay_from"]})
    validate_training_inputs(run, inputs)
    if (tip.resolve() != tip or not (tip / "recovery_average.pt").is_file()
            or verify_control_anchor(root, state, tip) != plan["end"]
            or not observed_full_recovery(run, average, steps, deterministic_holdout=True)):
        raise ValueError("The direct headroom checkpoint differs from its fixed-mask recovery plan")
    metrics = holdout(run)
    window = [metrics[step] for step in steps]
    if not all(0 <= row["top1"] <= 1 and 0 < row["loss"] < math.inf and 0 < row["t"] < plan["deadline"] for row in window):
        raise ValueError("The direct headroom result has invalid deterministic measurements")
    passed = all(row["top1"] >= plan["min_top1"] for row in window) and window[-1]["loss"] <= plan["max_ce"]
    return {"plan_sha256": recipe_digest(plan), "checkpoint": str(tip), "window": window, "passed": passed}


def fixed_mask_probe_options(plan, timeout):
    options = {"fixed_recovery_average_start": plan["average_from"], "recovery_weight_average_every": RECOVERY_INTERVAL,
               "skip_fixed_mask_collection": True, "eval_relative": True, "deterministic_recovery_holdout": True,
               "deterministic_recovery_holdout_start": plan["average_from"] + RECOVERY_INTERVAL,
               "train_img_size": 224, "model_drop_rate": .2, "label_smoothing": 0., "timeout": timeout}
    if "training_seed" in plan:
        options["training_seed"] = plan["training_seed"]
    return options


def verify_direct_headroom(root, state, deadline):
    work = direct_work(root, state)
    plan = direct_plan(root, state, deadline)
    if read(work / "plan.json") != plan:
        raise ValueError("The direct headroom plan differs from its registered parent and rejections")
    result = direct_result(root, state, plan)
    path = work / "result.json"
    if not result["passed"] or read(path) != result or path.stat().st_ctime_ns / 1e9 >= deadline:
        raise ValueError("The direct headroom result did not qualify before the cutoff")
    return {"checkpoint": result["checkpoint"], "receipt_sha256": recipe_digest(result), "initial_target": plan["initial_target"]}


def run_direct_headroom(root, state, compute):
    work = direct_work(root, state)
    plan = direct_plan(root, state, compute.deadline)
    cycle = work.parents[1]
    status = read(root / "status.json")
    tail = work.parent / "near_miss/result.json"
    if (status["state"] != "quality_stop" or status["reason"] != QUALITY_STOP_V2
            or read(root / "accepted.json") != state or any((cycle / name).exists() for name in ("accepted.json", COMMIT))
            or tail.is_file() and read(tail)["passed"]):
        raise ValueError("Direct headroom requires a terminal v2 rejection with no pending acceptance")
    if compute.remaining_seconds <= stage_budget_seconds(Stage(plan["end"], 15, plan["initial_target"])) + DIRECT_ALLOWANCE:
        raise ValueError("Insufficient time to check headroom and run a new matched pair")
    work.mkdir(parents=True, exist_ok=True)
    path, result_path = work / "plan.json", work / "result.json"
    if path.is_file():
        if read(path) != plan:
            raise ValueError("The registered direct headroom plan changed on resume")
    else:
        record(path, plan)
    if result_path.is_file():
        result = read(result_path)
        if result.get("checkpoint") and result != direct_result(root, state, plan):
            raise ValueError("The direct headroom receipt changed on resume")
        return result
    run = f"fast_c{plan['cycle']:03d}_progressive_v2_control_parent_headroom"
    options = fixed_mask_probe_options(plan, timed_phase(work, compute, "candidate", DIRECT_ALLOWANCE))

    def before_launch():
        check_resources(root, minimum_free=MIN_FREE_FIXED)

    try:
        tip = activity(work.parent, plan, run, train, run, root, Path(plan["parent"]), None, plan["start"], DIRECT_UPDATES,
                       lr=plan["lr"], training_options=options, before_launch=before_launch)
        if tip != direct_endpoint(root, plan):
            raise ValueError("The direct headroom probe ended before its registered checkpoint")
        result = direct_result(root, state, plan)
    except (QualityStop, TrialTimeLimit) as error:
        result = {"plan_sha256": recipe_digest(plan), "passed": False, "reason": str(error)}
    record(result_path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one verified fixed-mask probe from the last accepted parent")
    parser.add_argument("--direct-campaign", type=Path, required=True)
    args = parser.parse_args()
    root = args.direct_campaign.resolve()
    lock = Path(__file__).resolve().parents[1] / "runs/cadence189_inputs/gpu0.lock"
    with lock.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state, status = (read(root / name) for name in ("accepted.json", "status.json"))
        signal.signal(signal.SIGTERM, stop_campaign)
        with ComputeBudget(root / "compute.json", 7 * 24 * 3600,
                           initial_charge_seconds=0, deadline=status["deadline"]) as compute:
            result = run_direct_headroom(root, state, compute)
    print(result, flush=True)
