"""One fixed-mask recovery probe and fresh signed pair after an ordinary terminal stop."""

import errno
import hashlib
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from fast_pruning import QualityStop, train
from pruning_campaign import TrialTimeLimit, check_resources, validate_training_inputs
from pruning_pilot import complete_checkpoint, holdout
from pruning_profile_study import matched_window
from pruning_progressive import (
    COMMIT,
    COMPACT_WIDTHS,
    FIXED_CHECKPOINT_BYTES,
    MIN_FREE,
    MIN_FREE_FIXED,
    MOVING_CHECKPOINT_BYTES,
    PROGRESSIVE_WORK,
    SKIPPED_CONTROL,
    Stage,
    activity,
    arm_name,
    checkpoint_credit,
    control_key_at,
    control_source_holdout,
    read,
    receipt_endpoint,
    recipe_digest,
    record,
    recovery_steps,
    reserve_stage,
    run_attempt,
    stage_budget_seconds,
    timed_phase,
    verify_decision,
    verify_dose,
)
from pruning_progressive_headroom import (
    DIRECT_ALLOWANCE,
    DIRECT_UPDATES,
    MAX_CE,
    MIN_TOP1,
    _rejections,
    _rotated_rejection,
    fixed_mask_probe_options,
    fixed_mask_probe_result,
    rejection_rotation,
)
from pruning_progressive_rescue import DIRECTORY as RESERVE_TAIL
from pruning_progressive_rescue import PRIMARY_DIRECTORY as PRIMARY_TAIL
from pruning_progressive_rescue import candidate_source
from pruning_progressive_tail import NEAR_MISS_TAIL_VARIANT
from pruning_sustained import committed_before

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import RECOVERY_INTERVAL, recovery_window_passes

ATTEMPT = "reanchor"
PAIR_RECEIPT = f"progressive_attempt_{ATTEMPT}.json"
CANDIDATE_RECEIPT = f"progressive_candidate_{ATTEMPT}.json"
FALLBACK_PLAN = "fallback_plan.json"
FALLBACK_RESULT = "fallback_result.json"
COMPACT_PROBE_RESULT = "compact_probe_retry.json"
ALTERNATE_RATE = "alternate_rate_probe"
ALTERNATE_RATE_RESULT = "alternate_rate_retry.json"


def _near_miss_failures(work, state, original, recipes, rejections):
    failures = {}
    for attempt, (name, stage, rejection) in enumerate(zip((PRIMARY_TAIL, RESERVE_TAIL), recipes, rejections, strict=True)):
        result = read(work / f"progressive_attempt_{attempt}.json")
        candidate = result["candidate"]
        if "reason" in candidate or receipt_endpoint(stage, candidate) not in recovery_steps(stage, original):
            raise ValueError("The original moving arm was not a measured absolute rejection")
        directory = work / name
        frozen, receipt = directory / "plan.json", directory / "result.json"
        if frozen.exists() or receipt.exists():
            plan, outcome = read(frozen), read(receipt)
            key = "primary_sha256" if attempt == 0 else "reserve_sha256"
            if (outcome.get("passed") is not False or plan.get(key) != rejection
                    or plan.get("variant") != NEAR_MISS_TAIL_VARIANT or plan.get("parent") != original["parent"]
                    or any(plan.get(field) != original[field] for field in ("cycle", "deadline", "work"))
                    or plan.get("sources", {}).get("candidate") != candidate["checkpoint"]):
                raise ValueError("An existing near-miss path lacks a terminal rejection from the same trial")
            failures[name] = {"plan_sha256": recipe_digest(plan), "result_sha256": recipe_digest(outcome)}
            continue
        chosen = candidate_source(work, state, original, stage, result, attempt)
        if chosen is not None:
            tip, step = chosen
            if min(verify_dose(original, state, stage, tip, endpoint=step)) >= stage.minimum_net:
                raise ValueError("An eligible near-miss recovery has no terminal result")
    return failures


def _plan(root, work, state, original, deadline):
    namespace = original.get("work")
    previous = state.get("deadline_policy", {}).get("progressive", {})
    stage = Stage(**original["stage"])
    accepted_work = root / f"cycle_{state['cycle']:03d}"
    if (namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4])
            or work != root / f"cycle_{state['cycle'] + 1:03d}" / namespace or work.resolve() != work
            or (work / ATTEMPT).resolve() != work / ATTEMPT
            or read(work / "progressive_plan.json") != original or original.get("candidate_first") is not True
            or original.get("cycle") != state["cycle"] + 1 or stage.start != state["step"]
            or original.get("source") != state["checkpoint"] or original.get("parent") != state["checkpoint"]
            or previous.get("work") != namespace or previous.get("registration_sha256") != original["registration_sha256"]
            or type(deadline) not in (int, float) or not math.isfinite(deadline) or original.get("deadline") != deadline
            or read(accepted_work / "accepted.json") != state
            or not committed_before(accepted_work, state, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
        raise ValueError("Reanchoring requires an ordinary v3 or v4 pair at the registered accepted parent")

    incumbent = Stage(**previous["stage"])
    reserve = reserve_stage(stage, original, False)
    end = stage.start + DIRECT_UPDATES
    retry = Stage(end, min(15, stage.cuts), min(incumbent.target, reserve.target), lr=incumbent.lr, floor_lr=incumbent.floor_lr)
    if (type(retry.target) is not int or retry.target < 2 or not 0 < retry.floor_lr <= retry.lr < math.inf
            or not 0 < stage.floor_lr <= stage.lr < math.inf):
        raise ValueError("Reanchoring requires a valid accepted dose and learning rate")
    rejections = _rejections(root, work, original, stage)
    failures = _near_miss_failures(work, state, original, (stage, reserve), rejections)
    plan = {"progressive_plan_sha256": recipe_digest(original), "accepted_sha256": recipe_digest(state),
            "registration_sha256": original["registration_sha256"],
            "cycle": original["cycle"], "work": namespace, "parent": original["parent"], "deadline": deadline,
            "candidate_first": True, "start": stage.start, "end": end, "average_from": stage.start + 2 * RECOVERY_INTERVAL,
            "lr": stage.floor_lr, "min_top1": MIN_TOP1, "max_ce": MAX_CE, "rejections": rejections,
            "near_miss_failures": failures, "retry_stage": asdict(retry)}
    frozen = work / ATTEMPT / "plan.json"
    if (stage.cuts in COMPACT_WIDTHS and stage.lr == stage.floor_lr
            and (not frozen.is_file() or read(frozen).get("compact_absolute_probe") is True)):
        plan.update(compact_absolute_probe=True, min_top1=original["min_top1"])
    return plan


def _admit(root, work, state, original, deadline):
    directory = work / ATTEMPT
    if original.get("deadline") != deadline or any((work.parent / name).exists() for name in ("accepted.json", COMMIT)):
        return None
    try:
        settings = read(root / "settings.json")
        request = settings["progressive_pruning"]
        version = request.get("version")
        if (read(root / "accepted.json") != state or settings.get("mode") != "moving"
                or type(version) is not int or version not in (3, 4) or PROGRESSIVE_WORK[version] != original.get("work")
                or request["initial_cycle"] >= state["cycle"] or recipe_digest(request) != original["registration_sha256"]):
            return None
        plan = _plan(root, work, state, original, deadline)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        # A terminal stop can have no complete, measured rejections. An existing recovery
        # plan, however, must continue to match the evidence that originally authorized it.
        if getattr(error, "errno", None) == errno.ENODATA or (directory / "plan.json").exists():
            raise
        return None
    if (directory / "plan.json").is_file() and read(directory / "plan.json") != plan:
        raise ValueError("The frozen reanchor plan differs from its accepted parent or rejection evidence")
    if not (directory / "plan.json").is_file() and any((directory / name).exists() for name in (
            "probe.json", "retry_plan.json", "result.json", FALLBACK_PLAN, FALLBACK_RESULT,
            COMPACT_PROBE_RESULT, ALTERNATE_RATE_RESULT)):
        raise ValueError("Reanchor evidence exists without its original frozen plan")
    return plan


def _probe_name(plan):
    return f"fast_c{plan['cycle']:03d}_{plan['work']}_reanchor_probe"


def _compact_probe_retry(plan, probe):
    if (plan.get("compact_absolute_probe") is not True or probe.get("passed") is not False
            or not probe.get("checkpoint")):
        return False
    window = probe.get("window", [])
    floor = plan["min_top1"]
    return (len(window) == 3 and floor - .002 <= window[0]["top1"] < floor
            and window[1]["top1"] >= floor and window[2]["top1"] >= floor + .0005
            and all(0 < row["loss"] <= plan["max_ce"] for row in window))


def _alternate_plan(plan, baseline):
    window = baseline.get("window", [])
    if (plan.get("compact_absolute_probe") is not True or baseline.get("passed") is not False
            or baseline.get("plan_sha256") != recipe_digest(plan) or not baseline.get("checkpoint")
            or len(window) != 3 or sum(row["top1"] < plan["min_top1"] for row in window) < 2
            or not all(plan["min_top1"] - .003 <= row["top1"] <= 1 and 0 < row["loss"] <= plan["max_ce"] for row in window)):
        return None
    name = f"fast_c{plan['cycle']:03d}_{plan['work']}_{ALTERNATE_RATE}"
    return {**plan, "lr": 2 * plan["lr"], "floor_lr": plan["lr"], "decay_from": plan["average_from"],
            "reference_probe_sha256": recipe_digest(baseline), "name": name}


def _alternate_qualifies_as_source(plan, baseline, result):
    if result.get("passed") is True or _compact_probe_retry(plan, result):
        return True
    window = result.get("window", [])
    floor = plan["min_top1"]
    return (result.get("passed") is False and len(window) == 3 and window[-1]["top1"] >= floor + .0005
            and all(0 < row["loss"] <= plan["max_ce"] for row in window)
            and all(floor - .0002 <= row["top1"] < floor and row["top1"] >= reference["top1"] + .001
                    for row, reference in zip(window[:2], baseline["window"][:2], strict=True)))


def _alternate_probe(root, work, state, plan, baseline):
    directory = work / ALTERNATE_RATE
    result_path = directory / "result.json"
    expected = _alternate_plan(plan, baseline)
    if expected is None or not result_path.is_file():
        return None
    plan_path = directory / "plan.json"
    if (directory.resolve() != directory or not plan_path.is_file() or read(plan_path) != expected
            or any(path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in (plan_path, result_path))):
        raise ValueError("The alternate-rate probe differs from its fixed-mask comparison plan")
    result = read(result_path)
    if result.get("passed") is False and not _alternate_qualifies_as_source(plan, baseline, result):
        return None
    verified = _measure_probe(root, state, expected)
    if verified != result or not _alternate_qualifies_as_source(plan, baseline, verified):
        raise ValueError("The alternate-rate probe differs from its verified holdouts and mask")
    return verified


def _selected_probe(root, work, state, plan, baseline):
    if baseline.get("passed") is True:
        return "result.json", baseline
    if _compact_probe_retry(plan, baseline):
        return COMPACT_PROBE_RESULT, baseline
    alternate = _alternate_probe(root, work, state, plan, baseline)
    return (ALTERNATE_RATE_RESULT, alternate) if alternate is not None else (None, baseline)


def _minimum_seconds(root, work, plan, *, outcome="result.json"):
    directory = work / ATTEMPT
    probe_path = directory / "probe.json"
    if (directory / outcome).is_file() or (work / PAIR_RECEIPT).is_file():
        return 0
    retry = Stage(**plan["retry_stage"])
    run = root / arm_name(root, plan, f"candidate_{ATTEMPT}", moving=True)
    calibration = work / f"calibration_{ATTEMPT}" / "calibration.json"
    if (run / "config.json").is_file() or calibration.is_file() or (work / CANDIDATE_RECEIPT).is_file():
        return 0
    frozen = directory / "retry_plan.json"
    accepts_later = plan.get("compact_absolute_probe") is True and retry.lr == retry.floor_lr and (
        not frozen.is_file() or read(frozen).get("continuous_compact_recovery") is True
    )
    enough_for_pair = stage_budget_seconds(retry) + (2 * RECOVERY_INTERVAL if accepts_later else 0)
    probe_run = root / _probe_name(plan)
    if probe_path.is_file() or (probe_run / "ckpt" / f"step_{plan['end']:08d}").is_dir():
        return enough_for_pair
    return enough_for_pair + DIRECT_ALLOWANCE


def _pending_alternate(root, work, plan, probe, remaining):
    alternate = _alternate_plan(plan, probe)
    if alternate is None or (work / ALTERNATE_RATE / "result.json").exists():
        return None
    needed = _minimum_seconds(root, work, plan, outcome=ALTERNATE_RATE_RESULT)
    return alternate if remaining > needed + DIRECT_ALLOWANCE else None


def can_reanchor(root, work, state, original, deadline) -> bool:
    """Check whether a terminal ordinary stop can enter or resume the single recovery."""
    from pruning_progressive_rewarm import can_rewarm, followup_attempt

    plan = _admit(root, work, state, original, deadline)
    if plan is None:
        return False
    if followup_attempt(work, original) is not None:
        return can_rewarm(root, work, state, original, deadline - time.time())
    directory = work / ATTEMPT
    probe_path = directory / "probe.json"
    probe = read(probe_path) if probe_path.is_file() else {}
    if probe_path.is_file() and type(probe.get("passed")) is not bool:
        return False
    outcome, _ = _selected_probe(root, work, state, plan, probe)
    if probe.get("passed") is False and outcome is None:
        if _pending_alternate(root, work, plan, probe, deadline - time.time()) is not None:
            return True
        retry = _fallback_from_receipts(root, work, state, original, plan)
        if retry is None:
            return False
        remaining = deadline - time.time()
        if _fallback_can_run(root, work, retry, remaining):
            return True
        from pruning_progressive_allocation import can_allocate

        return can_allocate(root, work, state, original, plan, retry, remaining)
    outcome = outcome or "result.json"
    result_path = directory / outcome
    for path in (result_path, work / PAIR_RECEIPT):
        if path.is_file() and read(path)["passed"] is not True:
            return False
    needed = _minimum_seconds(root, work, plan, outcome=outcome)
    return needed == 0 or deadline - time.time() > needed


def _frozen(path, expected, *, create=False):
    if create and not path.exists():
        record(path, expected)
    elif read(path) != expected:
        raise ValueError(f"The reanchor evidence changed at {path}")


def _measure_probe(root, state, plan):
    run = root / plan.get("name", _probe_name(plan))
    tip = complete_checkpoint(run, plan["end"])
    validate_training_inputs(run, {"data.eval_splits": ["holdout"], "init.saved_mask_repair_sha256": None,
                                   "train.moving_recovery_average_start": None, "train.staged_endpoint": None})
    return fixed_mask_probe_result(root, state, plan, tip)


def _verified_probe(root, state, plan, path):
    probe = _measure_probe(root, state, plan)
    _frozen(path, probe)
    if path.stat().st_ctime_ns / 1e9 >= plan["deadline"]:
        raise ValueError("The reanchor probe receipt arrived after the registered cutoff")
    return probe


def _probe_resources(root, work, state, plan):
    run = root / _probe_name(plan)
    need = FIXED_CHECKPOINT_BYTES + max(MIN_FREE, MOVING_CHECKPOINT_BYTES + MIN_FREE_FIXED)
    need -= checkpoint_credit(run, FIXED_CHECKPOINT_BYTES)
    free = shutil.disk_usage(root).free
    if free < need and not (run / "config.json").exists():
        result = read(work / "progressive_attempt_0.json")
        stage = Stage(**result["stage"])
        candidate = result["candidate"]
        step = receipt_endpoint(stage, candidate)
        name = arm_name(root, plan, "candidate_0", moving=True)
        tip = root / name / "ckpt" / f"step_{step:08d}"
        credit = checkpoint_credit(root / name, MOVING_CHECKPOINT_BYTES)
        if credit >= need - free:
            if (candidate["checkpoint"] != str(tip) or complete_checkpoint(root / name, step).resolve() != tip
                    or tip.resolve() != tip or tip.parent in (Path(state["checkpoint"]).parent, run / "ckpt")
                    or tip != max(tip.parent.glob("step_*"))
                    or recipe_digest(result) != plan["rejections"][0]):
                raise ValueError("Refusing to rotate a checkpoint outside the verified rejected primary arm")
            # Confirm GPU availability before dropping any saved checkpoint.
            check_resources(root, minimum_free=need - credit)
            _frozen(rejection_rotation(work, 0), {"result_sha256": recipe_digest(result), "checkpoint": str(tip)}, create=True)
            shutil.rmtree(tip)
            print(f"Rotated the verified rejected primary checkpoint to make space for the reanchor at {work}", flush=True)
    check_resources(root, minimum_free=need)


def _run_probe(root, work, state, plan, compute):
    alternate = "floor_lr" in plan
    directory = work / (ALTERNATE_RATE if alternate else ATTEMPT)
    name = plan.get("name", _probe_name(plan))
    time_left = timed_phase(directory, compute, "probe", DIRECT_ALLOWANCE)
    options = fixed_mask_probe_options(plan, time_left)
    if alternate:
        options.update(linear_tail_lr=(plan["decay_from"], plan["floor_lr"]), checkpoint_every=DIRECT_UPDATES)

    def before_launch():
        time_left()
        if alternate:
            check_resources(root, minimum_free=MIN_FREE_FIXED)
        else:
            _probe_resources(root, work, state, plan)

    try:
        tip = activity(work, plan, name, train, name, root, Path(plan["parent"]), None, plan["start"], DIRECT_UPDATES,
                       lr=plan["lr"], training_options=options, before_launch=before_launch)
        if tip != complete_checkpoint(root / name, plan["end"]):
            raise ValueError("The reanchor probe stopped before its registered endpoint")
        result = _measure_probe(root, state, plan)
    except (QualityStop, TrialTimeLimit) as error:
        result = {"plan_sha256": recipe_digest(plan), "passed": False, "reason": str(error)}
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        result = {"plan_sha256": recipe_digest(plan), "passed": False, "reason": str(error)}
    record(directory / ("result.json" if alternate else "probe.json"), result)
    return result


def _retry_plan(original, plan, probe, *, frozen=None, alternate=False):
    fields = ("parent", "registration_sha256", "cycle", "deadline", "total", "max_loss", "min_top1", "candidate_first",
              "work", "stop_infeasible", "decision_holdout_only", "checkpoint_every", "live_stage2_cut_fraction")
    retry = {**{field: original[field] for field in fields if field in original}, "source": probe["checkpoint"],
             "stage": plan["retry_stage"], "reanchor_plan_sha256": recipe_digest(plan), "reanchor_probe_sha256": recipe_digest(probe)}
    stage = Stage(**retry["stage"])
    compact = _compact_probe_retry(plan, probe)
    if frozen is not None and compact:
        retry["compact_probe_retry"] = True
    if (frozen is not None and plan.get("compact_absolute_probe") is True and (probe.get("passed") is True or compact or alternate)
            and stage.cuts in COMPACT_WIDTHS and stage.lr == stage.floor_lr
            and retry.get("decision_holdout_only") is True and retry.get("stop_infeasible") is True
            and (not frozen.is_file() or read(frozen).get("continuous_compact_recovery") is True)):
        retry["continuous_compact_recovery"] = True
    return retry


def _failure(plan, probe):
    return {"plan_sha256": recipe_digest(plan), "probe_sha256": recipe_digest(probe), "passed": False}


def _failed_tail_measured(work, name, plan):
    paths = [work / name / filename for filename in ("plan.json", "result.json")]
    tail_plan, outcome = (read(path) for path in paths)
    failure = plan["near_miss_failures"][name]
    if (failure != {"plan_sha256": recipe_digest(tail_plan), "result_sha256": recipe_digest(outcome)}
            or any(path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in paths)):
        return False
    candidate = outcome.get("candidate", {})
    window = candidate.get("window", [])
    until = candidate.get("infeasible_at", tail_plan["end"])
    steps = list(range(tail_plan["start"] + RECOVERY_INTERVAL, until + 1, RECOVERY_INTERVAL))
    return (outcome.get("passed") is False and candidate.get("passed") is False and candidate.get("checkpoint")
            and bool(window) and [row.get("step") for row in window] == steps
            and tail_plan["start"] < until <= tail_plan["end"]
            and all(row.get("evaluator") == DETERMINISTIC_HOLDOUT and 0 < row.get("t", math.inf) < plan["deadline"]
                    and 0 <= row.get("top1", math.nan) <= 1 and 0 < row.get("loss", math.nan) < math.inf for row in window)
            and any(row["top1"] < tail_plan["min_top1"] or row["loss"] > tail_plan["max_loss"] for row in window))


def _reserve_calibration(work, original, reserve, *, label="calibration_1"):
    pack = work / label / "calibration.pt"
    receipt = pack.with_suffix(".json")
    if any(not path.is_file() or path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= original["deadline"]
           for path in (receipt, pack)):
        return None
    manifest = read(receipt)
    initial = manifest.get("initial_cut", {})
    if (manifest.get("source") != original["source"] or manifest.get("target") != reserve.target
            or manifest.get("training_images") != 8000 or manifest.get("training_screen", {}).get("images") != 1024
            or initial.get("pos_n") != reserve.target or initial.get("neg_n") != 0
            or not 0 < initial.get("pos_sum", math.nan) <= manifest.get("budget", 0)):
        return None
    with pack.open("rb") as handle:
        return recipe_digest(manifest) if hashlib.file_digest(handle, "sha256").hexdigest() == manifest.get("sha256") else None


def _fallback_plan(work, state, original, plan, probe):
    """Change only the reserve learning rate after a measured, failed warm-up."""
    if set(plan.get("near_miss_failures", {})) != {PRIMARY_TAIL, RESERVE_TAIL}:
        return None
    prior = Stage(**state["deadline_policy"]["progressive"]["stage"])
    stage = Stage(**original["stage"])
    reserve = reserve_stage(stage, original, False)
    if (prior.end != state["step"] or prior.cuts != 15 or stage.cuts != 15 or reserve.cuts != 15
            or not 2 <= reserve.target < stage.target == prior.target or not 0 < prior.floor_lr <= prior.lr < math.inf
            or not prior.lr == stage.lr == reserve.lr / 2 or not prior.floor_lr == stage.floor_lr == reserve.floor_lr
            or not all(_failed_tail_measured(work, name, plan) for name in (PRIMARY_TAIL, RESERVE_TAIL))):
        return None
    calibration_sha256 = _reserve_calibration(work, original, reserve)
    if calibration_sha256 is None:
        return None
    retry = _retry_plan(original, plan, probe)
    retry_stage = Stage(stage.start, 15, reserve.target, prior.lr, prior.floor_lr)
    retry.update(source=original["parent"], stage=asdict(retry_stage),
                 failed_reanchor_sha256=recipe_digest(_failure(plan, probe)), reused_reserve_calibration_sha256=calibration_sha256)
    source_digest = original.get("control_source_holdout_sha256")
    if source_digest is not None:
        source = control_source_holdout(retry, retry_stage)
        if source is None or source != state.get("holdout") or recipe_digest(source) != source_digest:
            raise ValueError("The reanchor fallback lost the accepted control source holdout")
        retry.update(control_source_holdout_sha256=source_digest, early_control_holdout_every=2 * RECOVERY_INTERVAL)
    return retry


def _fallback_from_receipts(root, work, state, original, plan, *, measured_probe=None):
    directory = work / ATTEMPT
    frozen, probe_path = directory / FALLBACK_PLAN, directory / "probe.json"
    probe = read(probe_path)
    if probe.get("passed") is not False or not probe.get("checkpoint") or "reason" in probe:
        return None
    if measured_probe is None:
        probe = _verified_probe(root, state, plan, probe_path)
    elif measured_probe != probe or probe_path.stat().st_ctime_ns / 1e9 >= plan["deadline"]:
        raise ValueError("The reanchor fallback probe differs from its measured result before the cutoff")
    retry = _fallback_plan(work, state, original, plan, probe)
    if frozen.is_file():
        if retry is None or frozen.stat().st_ctime_ns / 1e9 >= plan["deadline"]:
            raise ValueError("The frozen reanchor fallback lost its verified inputs or cutoff")
        _frozen(frozen, retry)
        stage = Stage(**retry["stage"])
        paths = (work / CANDIDATE_RECEIPT, work / PAIR_RECEIPT, work / f"progressive_control_{stage.control_key}.json")
        if any(path.is_file() and read(path).get("plan_sha256") != recipe_digest(retry) for path in paths):
            raise ValueError("The reanchor fallback found an arm receipt from a different plan")
    elif retry is not None:
        stage = Stage(**retry["stage"])
        candidate, control = f"candidate_{ATTEMPT}", f"control_{stage.control_key}"
        branches = [root / arm_name(root, retry, label, moving=moving) for label, moving in ((candidate, True), (control, False))]
        receipts = [work / f"progressive_{control}.json", work / CANDIDATE_RECEIPT, work / PAIR_RECEIPT,
                    work / f"calibration_{ATTEMPT}", directory / "retry_plan.json", directory / FALLBACK_RESULT,
                    *(work / f"{label}_clock.json" for label in (candidate, control, f"calibration_{ATTEMPT}"))]
        if any(path.exists() or path.is_symlink() for path in (*branches, *receipts)):
            raise ValueError("The reanchor fallback conflicts with an existing candidate or control")
    if retry is not None and (directory / "result.json").is_file():
        _frozen(directory / "result.json", _failure(plan, probe))
    return retry


def _fallback_can_run(root, work, retry, remaining):
    pair, result = work / PAIR_RECEIPT, work / ATTEMPT / FALLBACK_RESULT
    if result.is_file():
        return read(result)["passed"] is True
    stage = Stage(**retry["stage"])
    candidate = root / arm_name(root, retry, f"candidate_{ATTEMPT}", moving=True)
    return (remaining > stage_budget_seconds(stage) or (candidate / "config.json").is_file()
            or (work / CANDIDATE_RECEIPT).is_file() or pair.is_file())


def _paired_arms(root, work, plan, stage, *, attempt=ATTEMPT):
    candidate = read(work / f"progressive_candidate_{attempt}.json")
    endpoint = receipt_endpoint(stage, candidate) if plan.get("continuous_compact_recovery") else stage.end
    if type(endpoint) is not int or endpoint < stage.end or endpoint not in recovery_steps(stage, plan):
        raise ValueError("Reanchor acceptance uses an unregistered recovery endpoint")
    control_key = control_key_at(stage, endpoint)
    control = read(work / f"progressive_control_{control_key}.json")
    sha = recipe_digest(plan)
    arms = ((candidate, f"candidate_{attempt}", asdict(stage), True),
            (control, f"control_{control_key}", control_key, False))
    for receipt, label, identity, moving in arms:
        name = arm_name(root, plan, label, moving=moving)
        path = root / name / "ckpt" / f"step_{endpoint:08d}"
        window = receipt.get("window", [])
        if (receipt.get("plan_sha256") != sha or receipt.get("stage") != identity or receipt.get("run") != name
                or receipt.get("checkpoint") != str(path) or path.resolve() != path or receipt.get("skipped")
                or len(window) != len(stage.window) or not all(0 < row.get("t", math.inf) < plan["deadline"] for row in window)):
            raise ValueError("Reanchor acceptance lacks the registered fresh candidate and paired control")
    return candidate, control


def _paired_result(root, work, state, plan, stage, expected, *, attempt=ATTEMPT):
    candidate, control = _paired_arms(root, work, plan, stage, attempt=attempt)
    result = verify_decision(root, plan, state, stage, candidate, control)
    if result != expected or result["passed"] is not True:
        raise ValueError("The reanchored candidate and control did not pass the registered comparison")
    return result


def _success(path, plan, probe, retry_plan, result, *, create=False):
    proof = {"plan_sha256": recipe_digest(plan), "probe_sha256": recipe_digest(probe),
             "retry_plan_sha256": recipe_digest(retry_plan), "decision_sha256": recipe_digest(result), "passed": True}
    digest = recipe_digest(proof)
    _frozen(path, {**proof, "reanchor_sha256": digest}, create=create)
    return retry_plan, Stage(**retry_plan["stage"]), {**result, "reanchor_sha256": digest}


def _replay(root, work, state, original, plan):
    directory = work / ATTEMPT
    _frozen(directory / "plan.json", plan)
    probe = _verified_probe(root, state, plan, directory / "probe.json")
    outcome, selected = _selected_probe(root, work, state, plan, probe)
    if outcome is not None:
        frozen = directory / "retry_plan.json"
        retry_plan = _retry_plan(original, plan, selected, frozen=frozen, alternate=outcome == ALTERNATE_RATE_RESULT)
        _frozen(frozen, retry_plan)
        if outcome != "result.json":
            _frozen(directory / "result.json", _failure(plan, probe))
        result_path = directory / outcome
        if outcome != "result.json" and any(
            not path.is_file() or path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in (frozen, result_path)
        ):
            raise ValueError("The additional probe retry lacks its pre-cutoff evidence")
    else:
        retry_plan = _fallback_from_receipts(root, work, state, original, plan, measured_probe=probe)
        if retry_plan is not None and (work / "allocation/result.json").is_file():
            from pruning_progressive_allocation import replay_allocation

            return replay_allocation(root, work, state, original, plan, probe, retry_plan)
        result_path = directory / FALLBACK_RESULT
        if retry_plan is None or not result_path.is_file() or result_path.stat().st_ctime_ns / 1e9 >= plan["deadline"]:
            raise ValueError("The fixed-mask reanchor probe missed its headroom thresholds without a verified fallback")
    stage = Stage(**retry_plan["stage"])
    result = _paired_result(root, work, state, retry_plan, stage, read(work / PAIR_RECEIPT))
    return _success(result_path, plan, selected, retry_plan, result)


def replay_reanchor(root, work, state, original):
    """Rebuild a successful receipt without opening a new compute or acceptance window."""
    from pruning_progressive_rewarm import WITNESS, replay_rewarm

    plan = _plan(root, work, state, original, original["deadline"])
    if (work / WITNESS).is_file():
        return replay_rewarm(root, work, state, original)
    return _replay(root, work, state, original, plan)


def accepted_lower_rate_comparison(root, state, deadline):
    """Find the accepted reserve and its narrowly rejected larger comparison after checkpoint rotation."""
    if state.get("reason") != "progressive_lower_rate_recovery_pair":
        return None
    proof = state["deadline_policy"]["progressive"]
    namespace = proof["work"]
    index = state["cycle"]
    if namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]) or proof.get("attempt") != 0:
        raise ValueError("The accepted lower-rate comparison has an invalid registration")
    cycle, prior_cycle = root / f"cycle_{index:03d}", root / f"cycle_{index - 1:03d}"
    work = cycle / namespace
    directory = work / ATTEMPT
    prior = read(prior_cycle / "accepted.json")
    previous = prior["deadline_policy"]["progressive"]
    registration = proof["registration_sha256"]
    if (read(cycle / "accepted.json") != state or prior["cycle"] != index - 1
            or not 0 < prior["accepted_at"] < state["accepted_at"] < deadline
            or any(not committed_before(folder, row, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)
                   for folder, row in ((cycle, state), (prior_cycle, prior)))
            or previous["work"] != namespace or previous["registration_sha256"] != registration
            or prior["checkpoint"] != state["previous_checkpoint"]):
        raise ValueError("The accepted lower-rate comparison lost its committed parent or cutoff witness")

    original = read(work / "progressive_plan.json")
    plan, probe, retry = (read(directory / filename) for filename in ("plan.json", "probe.json", FALLBACK_PLAN))
    defeat = _failure(plan, probe)
    _frozen(directory / "result.json", defeat)
    parent = prior["checkpoint"]
    failed, accepted, incumbent = Stage(**original["stage"]), Stage(**retry["stage"]), Stage(**previous["stage"])
    reserve = reserve_stage(failed, original, False)
    manifest = read(work / "calibration_1/calibration.json")
    expected = _retry_plan(original, plan, probe)
    expected.update(source=parent, stage=asdict(Stage(failed.start, 15, reserve.target, incumbent.lr, incumbent.floor_lr)),
                    failed_reanchor_sha256=recipe_digest(defeat), reused_reserve_calibration_sha256=recipe_digest(manifest))
    if "control_source_holdout_sha256" in original:
        expected.update(control_source_holdout_sha256=recipe_digest(prior["holdout"]), early_control_holdout_every=2 * RECOVERY_INTERVAL)
    if (work.resolve() != work or directory.resolve() != directory or original["cycle"] != index
            or original["work"] != namespace or original["deadline"] != deadline or original["source"] != parent
            or original["parent"] != parent or original["registration_sha256"] != registration
            or original.get("candidate_first") is not True or retry != expected or probe.get("passed") is not False
            or not probe.get("checkpoint") or "reason" in probe or probe["plan_sha256"] != recipe_digest(plan)
            or plan["progressive_plan_sha256"] != recipe_digest(original) or plan["accepted_sha256"] != recipe_digest(prior)
            or not all((directory / filename).stat().st_ctime_ns / 1e9 < deadline
                       for filename in ("plan.json", "probe.json", "result.json", FALLBACK_PLAN, FALLBACK_RESULT))
            or failed.start != prior["step"] or incumbent.end != prior["step"] or accepted.end != state["step"]
            or not incumbent.cuts == failed.cuts == reserve.cuts == accepted.cuts == 15
            or not 2 <= accepted.target == reserve.target < failed.target == incumbent.target
            or not 0 < incumbent.floor_lr <= incumbent.lr < math.inf
            or not incumbent.lr == failed.lr == accepted.lr == reserve.lr / 2
            or not incumbent.floor_lr == failed.floor_lr == reserve.floor_lr == accepted.floor_lr
            or manifest["source"] != parent or manifest["target"] != accepted.target
            or original.get("control_source_holdout_sha256") != expected.get("control_source_holdout_sha256")):
        raise ValueError("The accepted lower-rate comparison differs from its original recipe or rejected warm-up")

    decision = read(work / PAIR_RECEIPT)
    _, _, measured = _success(directory / FALLBACK_RESULT, plan, probe, retry, decision)
    accepted_arm, control = _paired_arms(root, work, retry, accepted)
    candidate_metrics, control_metrics = ({row["step"]: row for row in arm["window"]} for arm in (accepted_arm, control))
    paired, window = matched_window(candidate_metrics, control_metrics, accepted.end)
    if (decision.get("passed") is not True or decision["plan_sha256"] != recipe_digest(retry)
            or decision["stage"] != asdict(accepted) or proof["stage"] != decision["stage"]
            or proof["reanchor_sha256"] != measured["reanchor_sha256"] or proof["decision_sha256"] != recipe_digest(measured)
            or accepted_arm != decision["candidate"] or not accepted_arm["passed"] or control != decision["control"]
            or accepted_arm["checkpoint"] != state["checkpoint"] or accepted_arm["window"][-1] != state["holdout"]
            or any(row.get("evaluator") != DETERMINISTIC_HOLDOUT for arm in (accepted_arm, control) for row in arm["window"])
            or not recovery_window_passes(candidate_metrics, accepted.end, retry["max_loss"], retry["min_top1"])
            or not paired or window != decision["paired"]
            or not accepted.minimum_net <= decision["mask_net"] <= accepted.nominal_net
            or not accepted.minimum_net <= decision["net"] == state["net_removed"] == prior["live_weights"] - state["live_weights"]):
        raise ValueError("The accepted lower-rate result differs from its paired decision or verified dose")

    opening = read(work / "progressive_attempt_0.json")
    arm = opening["candidate"]
    run = root / arm_name(root, original, "candidate_0", moving=True)
    end = arm.get("infeasible_at", failed.end)
    if (recipe_digest(opening) != plan["rejections"][0] or opening.get("passed") is not False
            or opening["plan_sha256"] != recipe_digest(original) or opening["stage"] != asdict(failed)
            or arm != read(work / "progressive_candidate_0.json") or arm.get("passed") is not False
            or opening["control"] != SKIPPED_CONTROL or arm["run"] != run.name or end not in failed.window
            or arm["checkpoint"] != str(run / "ckpt" / f"step_{end:08d}")):
        raise ValueError("The accepted lower-rate comparison lost its original larger-dose rejection")
    _rotated_rejection(run, original, failed, arm)
    metrics = holdout(run)
    rows = [metrics[step] for step in failed.window if step <= end]
    threshold = original["min_top1"]
    if (not all(0 < row.get("t", math.inf) < deadline and 0 <= row.get("top1", math.nan) <= 1
                and 0 < row.get("loss", math.nan) < math.inf for row in rows)):
        raise ValueError("The original larger-dose rejection has invalid holdout evidence")
    if min(row["top1"] for row in rows) < threshold - .001 or max(row["loss"] for row in rows) > original["max_loss"]:
        return None
    return (accepted, failed) if any(row["top1"] < threshold for row in rows) else None


def run_reanchor(root, work, state, original, compute):
    """Resume or run the registered recovery once, returning only an independently verified pass."""
    from pruning_progressive_rewarm import followup_attempt, run_rewarm

    plan = _admit(root, work, state, original, compute.deadline)
    if plan is None:
        return None
    if followup_attempt(work, original) is not None:
        return run_rewarm(root, work, state, original, compute)
    directory = work / ATTEMPT
    result_path, probe_path = directory / "result.json", directory / "probe.json"
    if result_path.is_file():
        if read(result_path)["passed"] is True:
            return _replay(root, work, state, original, plan)
        if not probe_path.is_file() or read(probe_path)["passed"] is True:
            return None
    needed = _minimum_seconds(root, work, plan)
    if needed and compute.remaining_seconds <= needed:
        return None
    directory.mkdir(exist_ok=True)
    _frozen(directory / "plan.json", plan, create=True)
    if probe_path.is_file():
        probe = read(probe_path)
        if probe.get("checkpoint"):
            probe = _verified_probe(root, state, plan, probe_path)
    else:
        probe = _run_probe(root, work, state, plan, compute)
    outcome, selected = _selected_probe(root, work, state, plan, probe)
    if probe["passed"] is not True:
        _frozen(result_path, _failure(plan, probe), create=True)
    if outcome is None and (alternate := _pending_alternate(root, work, plan, probe, compute.remaining_seconds)) is not None:
        alternate_dir = work / ALTERNATE_RATE
        alternate_dir.mkdir(exist_ok=True)
        _frozen(alternate_dir / "plan.json", alternate, create=True)
        _run_probe(root, work, state, alternate, compute)
        outcome, selected = _selected_probe(root, work, state, plan, probe)
    if outcome is None:
        retry_plan = _fallback_from_receipts(root, work, state, original, plan, measured_probe=probe)
        if retry_plan is None:
            return None
        if not _fallback_can_run(root, work, retry_plan, compute.remaining_seconds):
            from pruning_progressive_allocation import run_allocation

            return run_allocation(root, work, state, original, plan, probe, retry_plan, compute)
        _frozen(directory / FALLBACK_PLAN, retry_plan, create=True)
        result_path = directory / FALLBACK_RESULT
        if result_path.is_file():
            return _replay(root, work, state, original, plan)
    else:
        if not selected.get("checkpoint"):
            raise ValueError("A passing reanchor probe requires its fixed-mask checkpoint")
        if outcome != "result.json":
            result_path = directory / outcome
            if result_path.is_file():
                return _replay(root, work, state, original, plan) if read(result_path)["passed"] is True else None
        needed = _minimum_seconds(root, work, plan, outcome=outcome)
        if needed and compute.remaining_seconds <= needed:
            return None
        frozen = directory / "retry_plan.json"
        retry_plan = _retry_plan(original, plan, selected, frozen=frozen, alternate=outcome == ALTERNATE_RATE_RESULT)
        _frozen(frozen, retry_plan, create=True)
    stage = Stage(**retry_plan["stage"])
    pair_path = work / PAIR_RECEIPT
    if not pair_path.is_file():
        run_attempt(root, work, retry_plan, state, stage, compute, ATTEMPT)
    result = read(pair_path)
    if result["passed"] is not True:
        record(result_path, {**_failure(plan, selected), "decision_sha256": recipe_digest(result)})
        if outcome is None:
            from pruning_progressive_allocation import run_allocation

            return run_allocation(root, work, state, original, plan, probe, retry_plan, compute)
        return None
    result = _paired_result(root, work, state, retry_plan, stage, result)
    return _success(result_path, plan, selected, retry_plan, result, create=True)
