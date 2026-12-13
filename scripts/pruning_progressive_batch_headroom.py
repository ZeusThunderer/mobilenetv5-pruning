"""Qualify paired cuts from verified fixed-mask batch-128 recoveries."""

import hashlib
import math
import shutil
from dataclasses import asdict, replace
from pathlib import Path

from fast_pruning import QualityStop, train, verify_control_anchor
from pruning_bounded import observed_full_recovery
from pruning_campaign import (
    EarlyQualityStop,
    TrialTimeLimit,
    check_resources,
    complete_metric_lines,
    validate_training_inputs,
)
from pruning_pilot import complete_checkpoint, holdout
from pruning_progressive import (
    CALIBRATION_SECONDS,
    CAPPED_RECOVERY_ACCUMULATION,
    CHECKPOINT_EVERY,
    COMPACT_CUTS,
    COMPACT_WIDTHS,
    FIXED_CHECKPOINT_BYTES,
    LAYER_CAPPED_CADENCE,
    LAYER_CUT_FRACTION,
    MIN_FREE_FIXED,
    SHORT_CUTS,
    SKIPPED_CONTROL,
    Stage,
    activity,
    arm_name,
    comparison_control_key,
    control_source_holdout,
    holdout_window,
    moving_opening_digest,
    physical_nonzeros,
    read,
    receipt_endpoint,
    recipe_digest,
    record,
    recovery_ceiling,
    run_attempt,
    stage_budget_seconds,
    timed_phase,
    verify_decision,
    verify_dose,
)
from pruning_progressive_dose import file_identities, verify_rejected_dose
from pruning_progressive_reanchor import (
    _frozen,
    _paired_result,
    _reserve_calibration,
    _retry_plan,
    _success,
)
from pruning_progressive_tail import (
    NEAR_MISS_TAIL_VARIANT,
    arm,
    pair_result,
    paired_tail_endpoint,
    tail_run,
    verify_tail,
)

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import RECOVERY_INTERVAL, paired_holdout_passes

DIRECTORY = "effective_batch_128"
ATTEMPT = "batch_wide"
PAIR = f"progressive_attempt_{ATTEMPT}.json"
RESERVE_ATTEMPT = "batch_reserve"
RESERVE_PAIR = f"progressive_attempt_{RESERVE_ATTEMPT}.json"
ACCUMULATED_ATTEMPT = "batch_accumulated"
ACCUMULATED_PAIR = f"progressive_attempt_{ACCUMULATED_ATTEMPT}.json"
CAPPED_ATTEMPT = "batch_layer_capped"
CAPPED_PAIR = f"progressive_attempt_{CAPPED_ATTEMPT}.json"
CADENCE_ATTEMPT = LAYER_CAPPED_CADENCE
CADENCE_PAIR = f"progressive_attempt_{CADENCE_ATTEMPT}.json"
WITNESS = f"{DIRECTORY}/acceptance.json"
INCUMBENT = "batch128_incumbent"
INCUMBENT_PAIR = f"progressive_attempt_{INCUMBENT}.json"
INCUMBENT_ALLOWANCE = 2100
INCUMBENT_REBOUND_SLACK = .0002
INCUMBENT_COMPACT_TOP1_SLACK = .001
INCUMBENT_COMPACT_MAX_CE = .628
INCUMBENT_TAIL = "batch128_incumbent_fixed_tail"
INCUMBENT_TAIL_BUDGET = 4800
INCUMBENT_TAIL_CONTROL_BUDGET = 3400
INCUMBENT_FOUR = "batch128_incumbent_four"
INCUMBENT_FOUR_PAIR = f"progressive_attempt_{INCUMBENT_FOUR}.json"
INCUMBENT_FOUR_TAIL = "batch128_incumbent_four_fixed_tail"


def probe_plan(state, original):
    start = state["step"]
    return {"parent": state["checkpoint"], "start": start, "end": start + 7 * RECOVERY_INTERVAL,
            "lr": 3.8e-6, "floor": 1.9e-6, "deadline": original["deadline"], "training_seed": 0,
            "effective_batch": 128, "grad_accum_steps": 2, "min_all_top1": .8355, "min_final_top1": .836,
            "max_ce": .631}


def _verified_probe_nonzeros(checkpoint, total):
    files = (checkpoint / "model.pt", checkpoint / "halt.pt")
    try:
        identity = file_identities(files)
    except FileNotFoundError:
        return physical_nonzeros(checkpoint, total)
    receipt = checkpoint.parents[1] / f"physical_nonzeros_{checkpoint.name}.json"
    digest = recipe_digest({"checkpoint": str(checkpoint), "total": total, "files": identity})
    try:
        saved = read(receipt) if receipt.resolve() == receipt else None
    except (OSError, ValueError):
        saved = None
    if isinstance(saved, dict) and saved.get("inputs_sha256") == digest:
        count = saved.get("nonzeros")
        if type(count) is int and 0 < count <= total and file_identities(files) == identity:
            return count
    count = physical_nonzeros(checkpoint, total)
    if file_identities(files) != identity:
        raise ValueError("The batch-128 checkpoint changed during physical verification")
    if receipt.resolve() == receipt:
        try:
            record(receipt, {"inputs_sha256": digest, "nonzeros": count})
        except OSError:
            pass
    return count


def _measure_probe(root, state, original, probe):
    run = root / probe.get("name", f"fast_c{original['cycle']:03d}_{original['work']}_{DIRECTORY}")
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
            or _verified_probe_nonzeros(tip, original["total"]) != state["live_weights"]):
        raise ValueError("The batch-128 probe changed its registered mask, recovery cadence or nonzero count")
    measures = holdout(run)
    window = [measures[step] for step in steps]
    if not all(0 < row["t"] < probe["deadline"] and 0 <= row["top1"] <= 1
               and 0 < row["loss"] < math.inf for row in window):
        raise ValueError("The batch-128 probe has an invalid holdout window")
    return {"plan_sha256": recipe_digest(probe), "checkpoint": str(tip), "window": window,
            "passed": _probe_window_passes(probe, window)}


def _probe_window_passes(probe, window):
    return (min(row["top1"] for row in window) >= probe["min_all_top1"] and window[-1]["top1"] >= probe["min_final_top1"]
            and max(row["loss"] for row in window) <= probe["max_ce"])


def _incumbent_probe_rebounds(probe, observed):
    window = observed.get("window", [])
    if observed["passed"] is not False or len(window) != 3:
        return False
    first, second, last = window
    floor = probe["min_all_top1"]
    return (round(floor - INCUMBENT_REBOUND_SLACK, 4) <= first["top1"] < floor <= second["top1"] <= 1
            and probe["min_final_top1"] <= last["top1"] <= 1
            and all(0 < row["loss"] <= probe["max_ce"] for row in window)
            and last["loss"] <= first["loss"])


def _incumbent_pair_stage(stage, probe, observed):
    if observed["passed"] is True or _incumbent_probe_rebounds(probe, observed):
        return stage
    window = observed.get("window", [])
    if observed["passed"] is not False or len(window) != 3 or stage.cuts != 15 or stage.lr != stage.floor_lr:
        return None
    first, second, last = window
    floor = probe["min_all_top1"]
    if (round(floor - INCUMBENT_COMPACT_TOP1_SLACK, 4) <= first["top1"] <= 1
            and all(floor <= row["top1"] <= 1 for row in (second, last))
            and max(second["top1"], last["top1"]) >= probe["min_final_top1"]
            and 0 < first["loss"] <= probe["max_ce"]
            and 0 < last["loss"] <= second["loss"] <= INCUMBENT_COMPACT_MAX_CE):
        # Preserve the total cut dose to the nearest achievable integer count.
        return replace(stage, cuts=COMPACT_CUTS, target=round(stage.cuts * stage.target / COMPACT_CUTS))
    return None


def _infeasible_probe_prefix(run, stage, probe):
    if not (run / "metrics.jsonl").is_file():
        return []
    metrics = holdout(run)
    window = []
    for step in (probe["end"] - 2 * RECOVERY_INTERVAL, probe["end"] - RECOVERY_INTERVAL):
        row = metrics.get(step, {})
        if (row.get("evaluator") != DETERMINISTIC_HOLDOUT or not 0 < row.get("t", math.inf) < probe["deadline"]
                or not 0 <= row.get("top1", math.nan) <= 1 or not 0 < row.get("loss", math.nan) < math.inf):
            break
        window.append(row)
    if not window:
        return []
    best = [*window, *([{"top1": 1., "loss": math.nextafter(0., 1.)}] * (3 - len(window)))]
    optimistic = {"window": best, "passed": _probe_window_passes(probe, best)}
    return window if _incumbent_pair_stage(stage, probe, optimistic) is None else []


def _incumbent_pair_seconds(stage):
    return stage_budget_seconds(stage) + (2 * RECOVERY_INTERVAL if stage.cuts in COMPACT_WIDTHS else 0)


def incumbent_probe_ready(work, stage, remaining):
    directory = work / INCUMBENT
    frozen, observed, pair = directory / "plan.json", directory / "probe.json", work / INCUMBENT_PAIR
    if pair.is_file():
        result = read(pair)
        return (result["passed"] is True or _incumbent_tail_ready(work, directory, result, remaining)
                or _incumbent_four_ready(work, directory, remaining))
    if observed.is_file():
        retry = _incumbent_pair_stage(stage, read(frozen), read(observed)) if frozen.is_file() else None
        return retry is not None and ((directory / "retry_plan.json").is_file() or remaining > _incumbent_pair_seconds(retry))
    return frozen.is_file() or remaining > stage_budget_seconds(stage) + INCUMBENT_ALLOWANCE


def _incumbent_tail_source(root, retry, stage, rejection, attempt=INCUMBENT):
    four = attempt == INCUMBENT_FOUR
    candidate = rejection["candidate"]
    if (retry.get("incumbent_compact") is not True or retry.get("continuous_compact_recovery") is not True
            or retry.get("fixed_recovery_grad_accum_steps") != CAPPED_RECOVERY_ACCUMULATION
            or retry.get("max_layer_cut_fraction") != LAYER_CUT_FRACTION
            or stage.cuts != (SHORT_CUTS if four else COMPACT_CUTS)
            or stage.lr != stage.floor_lr or rejection["passed"] is not False
            or candidate["passed"] is not False or rejection["control"] != SKIPPED_CONTROL
            or not candidate.get("checkpoint")):
        return None
    step = receipt_endpoint(stage, candidate)
    run = root / arm_name(root, retry, f"candidate_{attempt}", moving=True)
    tip = run / "ckpt" / f"step_{step:08d}"
    if (step not in range(stage.end, recovery_ceiling(stage, retry) + 1, RECOVERY_INTERVAL)
            or candidate["checkpoint"] != str(tip) or candidate["run"] != run.name):
        return None
    measures = holdout(run)
    window = [measures.get(at, {}) for at in holdout_window(step)]
    floor = retry["min_top1"]
    if not all(row.get("evaluator") == DETERMINISTIC_HOLDOUT and 0 < row.get("t", math.inf) < retry["deadline"]
               and round(floor - INCUMBENT_COMPACT_TOP1_SLACK, 4) <= row.get("top1", math.nan) <= 1
               and 0 < row.get("loss", math.nan) <= .631 for row in window):
        return None
    scores = [row["top1"] for row in window]
    if four and not (min(scores[:2]) >= floor and round(floor - .0005, 4) <= scores[-1] < floor):
        return None
    if not four and not any(score >= floor for score in scores):
        return None
    return tip, step, window


def _incumbent_tail_ready(work, directory, rejection, remaining, attempt=INCUMBENT):
    four = attempt == INCUMBENT_FOUR
    tail = work / (INCUMBENT_FOUR_TAIL if four else INCUMBENT_TAIL)
    result, candidate = tail / "result.json", tail / "candidate.json"
    if result.is_file():
        return read(result)["passed"] is True
    if candidate.is_file():
        return (read(candidate)["passed"] is True
                and ((tail / "control_prefix.json").is_file() or remaining > INCUMBENT_TAIL_CONTROL_BUDGET))
    retry_path = directory / ("four_plan.json" if four else "retry_plan.json")
    if not retry_path.is_file() or (remaining <= INCUMBENT_TAIL_BUDGET and not (tail / "plan.json").is_file()):
        return False
    retry = read(retry_path)
    return _incumbent_tail_source(work.parents[1], retry, Stage(**retry["stage"]), rejection, attempt) is not None


def _incumbent_tail_plan(root, work, state, retry, stage, rejection, attempt=INCUMBENT):
    four = attempt == INCUMBENT_FOUR
    selected = _incumbent_tail_source(root, retry, stage, rejection, attempt)
    if selected is None:
        return None
    tip, step, window = selected
    candidate = rejection["candidate"]
    evidence = (work / f"progressive_attempt_{attempt}.json", work / INCUMBENT / ("four_plan.json" if four else "retry_plan.json"),
                work / f"progressive_candidate_{attempt}.json")
    if (any(not path.is_file() or path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= retry["deadline"] for path in evidence)
            or candidate != read(evidence[2]) or complete_checkpoint(tip.parents[1], step).resolve() != tip
            or verify_decision(root, retry, state, stage, candidate, SKIPPED_CONTROL) != rejection):
        raise ValueError("The compact tail lost its registered signed-cut rejection")
    mask_net, net = verify_rejected_dose(verify_dose, retry, state, stage, tip, endpoint=step)
    if not stage.minimum_net <= net == mask_net <= stage.nominal_net:
        raise ValueError("The compact tail requires a physically verified incumbent dose")
    key = comparison_control_key(retry, stage, step)
    control = root / arm_name(root, retry, f"control_{key}", moving=False) / "ckpt" / tip.name
    directory = INCUMBENT_FOUR_TAIL if four else INCUMBENT_TAIL
    frozen = work / directory / "plan.json"
    # The first diagnostic used the original compact arm label. Retain its identity on adoption.
    label = "compact" if not four and frozen.is_file() and read(frozen).get("attempt") == "compact" else directory
    plan = {"variant": NEAR_MISS_TAIL_VARIANT, "attempt": label, "work": retry["work"], "parent": retry["parent"],
            "cycle": retry["cycle"], "deadline": retry["deadline"], "start": step, "end": step + 4 * RECOVERY_INTERVAL,
            "net": net, "minimum_net": math.ceil(.98 * net), "total": retry["total"], "max_loss": retry["max_loss"],
            "min_top1": retry["min_top1"], "lr": stage.floor_lr, "grad_accum_steps": 1 if four else CAPPED_RECOVERY_ACCUMULATION,
            "training_seed": retry["training_seed"], "sources": {"candidate": str(tip), "control": str(control)},
            "skip_start_eval": True, "stop_infeasible": True, "first_check_top1_slack": INCUMBENT_COMPACT_TOP1_SLACK,
            "original_comparison_sha256": recipe_digest(rejection), "original_recipe_sha256": recipe_digest(retry),
            "opening_window_sha256": recipe_digest(window), "mask_net": mask_net}
    return plan, f"control_{key}"


def _verify_incumbent_tail_arm(root, plan, role, measured, receipt):
    tip = Path(measured["checkpoint"])
    if (tip.parents[1] != root / tail_run(plan, role) or receipt.resolve() != receipt
            or receipt.stat().st_ctime_ns / 1e9 >= plan["deadline"]
            or any(not 0 < row["t"] < plan["deadline"] for row in measured["window"])
            or verify_tail(tip, plan, role) != measured):
        raise ValueError(f"The compact {role} tail differs from its timely fixed-mask receipt")


def _incumbent_tail_pair(root, work, state, retry, stage, rejection, compute, attempt=INCUMBENT):
    from pruning_progressive_rescue import continuous_reference

    directory = work / (INCUMBENT_FOUR_TAIL if attempt == INCUMBENT_FOUR else INCUMBENT_TAIL)
    frozen, candidate_path, result_path = (directory / name for name in ("plan.json", "candidate.json", "result.json"))
    if compute is None and not result_path.is_file():
        return None
    if compute is None and not all(path.is_file() for path in (frozen, candidate_path)):
        raise ValueError("The compact tail is missing its frozen plan or candidate")
    registered = _incumbent_tail_plan(root, work, state, retry, stage, rejection, attempt)
    if registered is None:
        return None
    plan, _ = registered
    if not frozen.is_file():
        check_resources(root, minimum_free=MIN_FREE_FIXED + 2 * FIXED_CHECKPOINT_BYTES)
        directory.mkdir(exist_ok=True)
    _frozen(frozen, plan, create=compute is not None)
    if not candidate_path.is_file():
        candidate = arm(root, directory, plan, compute, "candidate")
        record(candidate_path, candidate)
    else:
        candidate = read(candidate_path)
    _verify_incumbent_tail_arm(root, plan, "candidate", candidate, candidate_path)
    if candidate["passed"] is not True:
        return None

    continuous_reference(root, directory, state, retry, stage, plan, compute)

    endpoint = paired_tail_endpoint(plan, candidate)
    control_plan = {**plan, "end": endpoint}
    if result_path.is_file():
        saved = read(result_path)
        _verify_incumbent_tail_arm(root, control_plan, "control", saved["control"], result_path)
        result = pair_result(plan, state, candidate, saved["control"])
        if saved != result:
            raise ValueError("The compact tail result differs from the replayed matched pair")
    else:
        control = arm(root, directory, control_plan, compute, "control")
        if any(not 0 < row["t"] < plan["deadline"] for row in control["window"]):
            raise ValueError("The compact control tail was measured outside its deadline")
        result = pair_result(plan, state, candidate, control)
        record(result_path, result)
    if result["passed"] is not True:
        return None
    if any(path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in (frozen, result_path)):
        raise ValueError("The compact tail lost its pre-cutoff registration or decision")
    return plan, {**result, "recovery_end": endpoint}


def _recover_incumbent_mask(root, work, state, probe, observed, retry, stage, rejection, compute, attempt=INCUMBENT):
    directory = work / INCUMBENT
    if compute is not None and not _incumbent_tail_ready(work, directory, rejection, compute.remaining_seconds, attempt):
        return None
    try:
        recovered = _incumbent_tail_pair(root, work, state, retry, stage, rejection, compute, attempt)
    except (QualityStop, TrialTimeLimit) as error:
        if compute is None:
            raise
        tail_dir = work / (INCUMBENT_FOUR_TAIL if attempt == INCUMBENT_FOUR else INCUMBENT_TAIL)
        record(tail_dir / "result.json", {"passed": False, "reason": str(error)})
        return None
    if recovered is None:
        return None
    tail, result = recovered
    _verify_calibration(root, work, retry, stage, attempt, rejection["candidate"]["run"])
    return _verified_acceptance(directory / "acceptance.json", probe, observed,
                                {**retry, "compact_tail_sha256": recipe_digest(tail)}, result, create=compute is not None)


def _incumbent_four_stage(stage):
    return replace(stage, cuts=SHORT_CUTS, target=stage.target * COMPACT_CUTS // SHORT_CUTS)


def _incumbent_four_ready(work, directory, remaining):
    decision = work / INCUMBENT_FOUR_PAIR
    if decision.is_file():
        result = read(decision)
        return result["passed"] is True or _incumbent_tail_ready(work, directory, result, remaining, INCUMBENT_FOUR)
    tail_candidate = work / INCUMBENT_TAIL / "candidate.json"
    retry = directory / "retry_plan.json"
    if not tail_candidate.is_file() or read(tail_candidate)["passed"] is not False or not retry.is_file():
        return False
    stage = Stage(**read(retry)["stage"])
    return ((directory / "four_plan.json").is_file()
            or remaining > _incumbent_pair_seconds(_incumbent_four_stage(stage)) + CALIBRATION_SECONDS)


def incumbent_four_plan(root, work, state, retry, stage, rejection):
    tail_dir = work / INCUMBENT_TAIL
    failed_path, tail_path = tail_dir / "candidate.json", tail_dir / "plan.json"
    if not failed_path.is_file() or read(failed_path)["passed"] is not False:
        return None
    registered = _incumbent_tail_plan(root, work, state, retry, stage, rejection)
    if registered is None:
        return None
    tail, _ = registered
    _frozen(tail_path, tail)
    if tail_path.resolve() != tail_path or tail_path.stat().st_ctime_ns / 1e9 >= tail["deadline"]:
        raise ValueError("The four-cut comparison lacks its timely fixed-mask recovery plan")
    failed = read(failed_path)
    _verify_incumbent_tail_arm(root, tail, "candidate", failed, failed_path)
    selected = _incumbent_four_stage(stage)
    if selected.nominal_net != stage.nominal_net:
        return None
    plan = {**retry, "stage": asdict(selected), "incumbent_four_rejection_sha256": recipe_digest((tail, failed)),
            "bind_control_schedule": True, "continue_feasible_window": True}
    plan["skip_moving_opening_sha256"] = moving_opening_digest(plan, selected)
    return plan, selected


def _run_incumbent_four(root, work, state, probe, observed, retry, stage, rejection, compute):
    directory = work / INCUMBENT
    pair, frozen = work / INCUMBENT_FOUR_PAIR, directory / "four_plan.json"
    if compute is None and not pair.is_file():
        return None
    if compute is not None and not _incumbent_four_ready(work, directory, compute.remaining_seconds):
        return None
    registered = incumbent_four_plan(root, work, state, retry, stage, rejection)
    if registered is None:
        return None
    plan, stage = registered
    _verify_calibration(root, work, retry, Stage(**retry["stage"]), INCUMBENT, rejection["candidate"]["run"])
    _frozen(frozen, plan, create=compute is not None)
    result = read(pair) if pair.is_file() else run_attempt(root, work, plan, state, stage, compute, INCUMBENT_FOUR)
    if result["passed"] is not True:
        return _recover_incumbent_mask(root, work, state, probe, observed, plan, stage, result, compute, INCUMBENT_FOUR)
    return _acceptance(root, work, state, probe, observed, plan, stage, create=compute is not None)


def _incumbent_retry_plan(original, probe, observed, selected):
    stage = replace(selected, start=probe["end"])
    retry = _retry_plan(original, {**probe, "retry_stage": asdict(stage)}, observed)
    retry.update(incumbent_batch128=True, rewarm_sha256=recipe_digest(observed), early_control_holdout_every=2 * RECOVERY_INTERVAL)
    if _incumbent_probe_rebounds(probe, observed):
        retry["incumbent_rebound"] = True
    if stage.cuts == COMPACT_CUTS:
        retry.update(incumbent_compact=True, continuous_compact_recovery=True)
    initial = control_source_holdout(retry, stage)
    if initial is None or initial != observed["window"][-1]:
        raise ValueError("The incumbent cut lost the registered batch-128 opening measurement")
    retry["control_source_holdout_sha256"] = recipe_digest(initial)
    retry["skip_moving_opening_sha256"] = moving_opening_digest(retry, stage)
    return retry, stage


def run_incumbent_probe(root, work, state, original, stage, witness, compute=None):
    """One fixed-mask batch-128 warm-up followed by the same-size batch-64 comparison."""
    directory = work / INCUMBENT
    plan_path, result_path = directory / "plan.json", directory / "probe.json"
    if compute is not None and not incumbent_probe_ready(work, stage, compute.remaining_seconds):
        return None
    name = f"fast_c{original['cycle']:03d}_{original['work']}_{INCUMBENT}"
    probe = {**probe_plan(state, original), "name": name, "training_seed": original.get("training_seed", 0),
             "prior_recovery_sha256": witness}
    start, end = probe["start"], probe["end"]
    has_observation = result_path.is_file()
    if not has_observation:
        if compute is None:
            return None
        directory.mkdir(exist_ok=True)
        _frozen(plan_path, probe, create=True)
        time_left = timed_phase(directory, compute, "probe", INCUMBENT_ALLOWANCE)
        options = {"grad_accum_steps": probe["grad_accum_steps"], "training_seed": probe["training_seed"],
                   "linear_tail_lr": (start + 2 * RECOVERY_INTERVAL, probe["floor"]), "checkpoint_every": end - start,
                   "fixed_recovery_average_start": end - 3 * RECOVERY_INTERVAL,
                   "deterministic_recovery_holdout_start": end - 2 * RECOVERY_INTERVAL,
                   "recovery_weight_average_every": RECOVERY_INTERVAL, "deterministic_recovery_holdout": True,
                   "skip_fixed_mask_collection": True, "eval_relative": True, "eval_at_start": False,
                   "early_holdout_every": 2 * RECOVERY_INTERVAL, "train_img_size": 224,
                   "model_drop_rate": .2, "label_smoothing": 0., "timeout": time_left}

        def before_launch():
            time_left()
            check_resources(root, minimum_free=MIN_FREE_FIXED)

        def stop_infeasible(metric=None):
            if ((metric is None or metric["step"] >= end - 2 * RECOVERY_INTERVAL)
                    and _infeasible_probe_prefix(root / name, stage, probe)):
                raise EarlyQualityStop("The strict batch-128 headroom window cannot qualify")

        try:
            stop_infeasible()
            activity(work, probe, name, train, name, root, Path(probe["parent"]), None, start, end - start, lr=probe["lr"],
                     training_options=options, before_launch=before_launch, on_metric=stop_infeasible,
                     watch_terminal_from=end - 2 * RECOVERY_INTERVAL - 50)
            observed = _measure_probe(root, state, original, probe)
        except EarlyQualityStop as error:
            observed = {"plan_sha256": recipe_digest(probe), "passed": False, "reason": str(error),
                        "window": _infeasible_probe_prefix(root / name, stage, probe)}
        except (QualityStop, TrialTimeLimit) as error:
            observed = {"plan_sha256": recipe_digest(probe), "passed": False, "reason": str(error)}
        except RuntimeError as error:
            if "safety stop recorded" not in str(error):
                raise
            observed = {"plan_sha256": recipe_digest(probe), "passed": False, "reason": str(error)}
        record(result_path, observed)
    else:
        observed = read(result_path)
        _frozen(plan_path, probe)
    selected = _incumbent_pair_stage(stage, probe, observed)
    if selected is None:
        return None
    if any(path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= probe["deadline"] for path in (plan_path, result_path)):
        raise ValueError("The incumbent batch-128 probe lacks timely fixed-mask evidence")
    if has_observation and _measure_probe(root, state, original, probe) != observed:
        raise ValueError("The incumbent batch-128 probe disagrees with its verified holdout or mask")
    retry, stage = _incumbent_retry_plan(original, probe, observed, selected)
    frozen, pair = directory / "retry_plan.json", work / INCUMBENT_PAIR
    if compute is not None and not frozen.is_file() and compute.remaining_seconds <= _incumbent_pair_seconds(stage):
        return None
    _frozen(frozen, retry, create=compute is not None)
    if not pair.is_file():
        if compute is None:
            return None
        run_attempt(root, work, retry, state, stage, compute, INCUMBENT)
    rejection = read(pair)
    if not rejection["passed"]:
        recovered = _recover_incumbent_mask(root, work, state, probe, observed, retry, stage, rejection, compute)
        if recovered is None:
            return _run_incumbent_four(root, work, state, probe, observed, retry, stage, rejection, compute)
        return recovered
    return _acceptance(root, work, state, probe, observed, retry, stage, create=compute is not None)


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
        result = read(pair)
        if result["passed"] is True:
            return True
        if _near_rejection_source(work, original, result, ATTEMPT) is None:
            return False
        reserve = work / RESERVE_PAIR
        if reserve.is_file():
            measured = read(reserve)
            if measured["passed"] is True:
                return True
            if _near_rejection_source(work, original, measured, RESERVE_ATTEMPT) is None:
                return False
            accumulated = work / ACCUMULATED_PAIR
            if accumulated.is_file():
                measured = read(accumulated)
                if measured["passed"] is True:
                    return True
                capped = work / CAPPED_PAIR
                if capped.is_file():
                    measured = read(capped)
                    if measured["passed"] is True:
                        return True
                    cadence = work / CADENCE_PAIR
                    if cadence.is_file():
                        measured = read(cadence)
                        return measured["passed"] is True or _cadence_recovery_ready(work, original, measured, remaining)
                    if _near_rejection_source(work, original, measured, CAPPED_ATTEMPT) is None:
                        return False
                    stage = _cadence_stage(original, Stage(**measured["stage"]))
                    return (work / DIRECTORY / "cadence_plan.json").is_file() or remaining > _capped_time(stage)
                if _concentrated_rejection(work, original, measured) is None:
                    return False
                stage = Stage(original["stage"]["start"], COMPACT_CUTS, target)
                return (work / DIRECTORY / "capped_plan.json").is_file() or remaining > _capped_time(stage)
            stage = Stage(original["stage"]["start"], COMPACT_CUTS, target)
            return (work / DIRECTORY / "accumulated_plan.json").is_file() or remaining > _accumulated_time(stage)
        stage = Stage(original["stage"]["start"], SHORT_CUTS, target)
        return (work / DIRECTORY / "reserve_plan.json").is_file() or remaining > stage_budget_seconds(stage) + 2 * RECOVERY_INTERVAL
    stage = Stage(original["stage"]["start"], COMPACT_CUTS, target)
    needed = stage_budget_seconds(stage) + CALIBRATION_SECONDS + 2 * RECOVERY_INTERVAL
    return (work / DIRECTORY / "pair_plan.json").is_file() or remaining > needed


def _near_rejection_source(work, original, result, attempt):
    candidate = result["candidate"]
    if (result["passed"] is not False or candidate.get("passed") is not False or result.get("control") != SKIPPED_CONTROL
            or not candidate.get("checkpoint")):
        return None
    stage = Stage(**result["stage"])
    root = work.parents[1]
    run = root / arm_name(root, original, f"candidate_{attempt}", moving=True)
    end = receipt_endpoint(stage, candidate)
    source = run / "ckpt" / f"step_{end:08d}"
    width = SHORT_CUTS if attempt == RESERVE_ATTEMPT else COMPACT_CUTS
    if (stage.cuts != width or candidate.get("run") != run.name or candidate["checkpoint"] != str(source)
            or source.resolve() != source or end not in range(stage.end, stage.end + 3 * RECOVERY_INTERVAL, RECOVERY_INTERVAL)):
        raise ValueError("The wider rejection differs from its registered candidate")
    measures = holdout(run, through_step=end)
    steps = range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL)
    rows = [measures.get(step, {}) for step in steps]
    floor = original["min_top1"]
    best_floor = floor - .0004 if attempt in (RESERVE_ATTEMPT, CAPPED_ATTEMPT) else floor
    warm = read(work / DIRECTORY / "result.json")["window"][-1] if attempt == CAPPED_ATTEMPT else None
    if (all(row.get("evaluator") == DETERMINISTIC_HOLDOUT and 0 < row.get("t", math.inf) < original["deadline"]
            and floor - .0015 <= row.get("top1", math.nan) <= 1 and 0 < row.get("loss", math.nan) <= original["max_loss"]
            and (paired_holdout_passes(row, warm) if warm is not None else row["loss"] <= .631) for row in rows)
            and min(row["top1"] for row in rows) < floor and max(row["top1"] for row in rows) >= best_floor):
        return source, end
    return None


def _verified_rejection(root, work, state, original, plan, stage, result, attempt):
    source = _near_rejection_source(work, original, result, attempt)
    if source is None:
        return None
    rejected = work / f"progressive_attempt_{attempt}.json"
    if (rejected.resolve() != rejected or rejected.stat().st_ctime_ns / 1e9 >= plan["deadline"]
            or result != verify_decision(root, plan, state, stage, result["candidate"], SKIPPED_CONTROL)):
        raise ValueError("The batch follow-up lacks a timely, verified predecessor rejection")
    tip, endpoint = source
    if "infeasible_at" in result["candidate"]:
        measured = verify_rejected_dose(verify_dose, plan, state, stage, tip, endpoint=endpoint)
    else:
        measured = result["mask_net"], result["net"]
    return recipe_digest(result) if min(measured) >= stage.minimum_net else None


def _reserve_plan(root, work, state, original, plan, stage, result):
    rejection = _verified_rejection(root, work, state, original, plan, stage, result, ATTEMPT)
    if rejection is None:
        return None
    pack = _reserve_calibration(work, plan, stage, label=f"calibration_{ATTEMPT}")
    if pack is None:
        raise ValueError("The batch reserve lost the shared warm calibration")
    reserve = replace(stage, cuts=SHORT_CUTS)
    retry = {**plan, "stage": asdict(reserve), "wide_rejection_sha256": rejection,
             "reused_batch_wide_calibration_sha256": pack}
    retry["skip_moving_opening_sha256"] = moving_opening_digest(retry, reserve)
    return retry, reserve


def _accumulated_time(stage):
    return 2 * stage_budget_seconds(stage) + 4 * RECOVERY_INTERVAL


def _accumulated_plan(root, work, state, original, plan, stage, result, probe):
    rejection = _verified_rejection(root, work, state, original, plan, stage, result, RESERVE_ATTEMPT)
    if rejection is None:
        return None
    wider = replace(stage, cuts=COMPACT_CUTS)
    retry = {**plan, "stage": asdict(wider), "reserve_rejection_sha256": rejection,
             "grad_accum_steps": probe["grad_accum_steps"]}
    retry["skip_moving_opening_sha256"] = moving_opening_digest(retry, wider)
    return retry, wider


def _concentrated_rejection(work, original, result):
    candidate = result["candidate"]
    if (result["passed"] is not False or candidate.get("passed") is not False or result.get("control") != SKIPPED_CONTROL
            or not candidate.get("checkpoint")):
        return None
    stage = Stage(**result["stage"])
    root = work.parents[1]
    run = root / arm_name(root, original, f"candidate_{ACCUMULATED_ATTEMPT}", moving=True)
    endpoint = receipt_endpoint(stage, candidate)
    source = run / "ckpt" / f"step_{endpoint:08d}"
    if (stage.cuts != COMPACT_CUTS or candidate.get("run") != run.name or candidate["checkpoint"] != str(source)
            or source.resolve() != source or endpoint not in range(stage.end, stage.end + 3 * RECOVERY_INTERVAL, RECOVERY_INTERVAL)):
        raise ValueError("The concentrated rejection differs from its registered candidate")
    rows = holdout(run, through_step=endpoint)
    if not any(row.get("evaluator") == DETERMINISTIC_HOLDOUT and 0 < row.get("t", math.inf) < original["deadline"]
               and row["top1"] < original["min_top1"]
               for step, row in rows.items() if stage.window[0] <= step <= endpoint):
        return None
    cuts = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes()) if row["kind"] == "prune"]
    limit = math.floor(LAYER_CUT_FRACTION * stage.target)
    if ([cut["step"] for cut in cuts] != stage.cut_steps
            or sum(max(cut["layer_removed"].values(), default=0) > limit for cut in cuts[1:]) < 3):
        return None
    return source, endpoint


def _capped_time(stage):
    return stage_budget_seconds(stage) + CALIBRATION_SECONDS + 2 * RECOVERY_INTERVAL


def _capped_plan(root, work, state, original, plan, stage, result):
    rejection = _concentrated_rejection(work, original, result)
    if rejection is None:
        return None
    path = work / ACCUMULATED_PAIR
    if (path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= plan["deadline"]
            or result != verify_decision(root, plan, state, stage, result["candidate"], SKIPPED_CONTROL)):
        raise ValueError("The layer-capped pair lacks its verified accumulated rejection")
    tip, endpoint = rejection
    measured = (verify_rejected_dose(verify_dose, plan, state, stage, tip, endpoint=endpoint)
                if "infeasible_at" in result["candidate"] else (result["mask_net"], result["net"]))
    if min(measured) < stage.minimum_net:
        return None
    retry = {key: value for key, value in plan.items() if key not in ("reused_batch_wide_calibration_sha256", "grad_accum_steps")}
    retry.update(accumulated_rejection_sha256=recipe_digest(result), max_layer_cut_fraction=LAYER_CUT_FRACTION)
    frozen = work / DIRECTORY / "capped_plan.json"
    if not frozen.is_file() or "joint_cadence_target" in read(frozen):
        retry["joint_cadence_target"] = original["stage"]["target"]
    retry["skip_moving_opening_sha256"] = moving_opening_digest(retry, stage)
    return retry, stage


def _cadence_stage(original, stage):
    return replace(stage, cuts=15, target=original["stage"]["target"])


def _cadence_plan(root, work, state, original, plan, stage, result):
    rejection = _verified_rejection(root, work, state, original, plan, stage, result, CAPPED_ATTEMPT)
    if rejection is None:
        return None
    cadence = _cadence_stage(original, stage)
    retry = {key: value for key, value in plan.items() if key != "continuous_compact_recovery"}
    retry.update(stage=asdict(cadence), capped_rejection_sha256=rejection, checkpoint_every=CHECKPOINT_EVERY)
    retry["skip_moving_opening_sha256"] = moving_opening_digest(retry, cadence)
    return retry, cadence


def _cadence_recovery_ready(work, original, result, remaining):
    from pruning_progressive_rescue import (
        candidate_source,
        has_time,
        minimum_recovery_free,
        recovery_directory,
    )

    plan = read(work / DIRECTORY / "cadence_plan.json")
    stage = Stage(**plan["stage"])
    recovery = work / recovery_directory(CADENCE_ATTEMPT)
    if (recovery / "result.json").is_file():
        return read(recovery / "result.json")["passed"] is True
    selected = candidate_source(work, {"checkpoint": original["parent"]}, plan, stage, result, CADENCE_ATTEMPT)
    return selected is not None and ((recovery / "plan.json").is_file() or has_time(stage, remaining)
                                     and shutil.disk_usage(work).free >= minimum_recovery_free(work.parents[1], plan, stage, selected[1]))


def run_batch_wide(root, work, state, original, compute):
    if not (work / DIRECTORY / "result.json").is_file() or not can_batch_wide(work, original, compute.remaining_seconds):
        return None
    probe, observed, plan, stage = _registered(root, work, state, original)
    _frozen(work / DIRECTORY / "pair_plan.json", plan, create=True)
    path = work / PAIR
    result = read(path) if path.is_file() else run_attempt(root, work, plan, state, stage, compute, ATTEMPT)
    if result["passed"] is True:
        return _acceptance(root, work, state, probe, observed, plan, stage, create=True)
    retry = _reserve_plan(root, work, state, original, plan, stage, result)
    if retry is None:
        return None
    plan, stage = retry
    frozen, path = work / DIRECTORY / "reserve_plan.json", work / RESERVE_PAIR
    if not frozen.is_file() and compute.remaining_seconds <= stage_budget_seconds(stage) + 2 * RECOVERY_INTERVAL:
        return None
    _frozen(frozen, plan, create=True)
    result = read(path) if path.is_file() else run_attempt(root, work, plan, state, stage, compute, RESERVE_ATTEMPT)
    if result["passed"] is True:
        return _acceptance(root, work, state, probe, observed, plan, stage, create=True)
    accumulated = _accumulated_plan(root, work, state, original, plan, stage, result, probe)
    if accumulated is None:
        return None
    plan, stage = accumulated
    frozen, path = work / DIRECTORY / "accumulated_plan.json", work / ACCUMULATED_PAIR
    if not frozen.is_file() and compute.remaining_seconds <= _accumulated_time(stage):
        return None
    _frozen(frozen, plan, create=True)
    result = read(path) if path.is_file() else run_attempt(root, work, plan, state, stage, compute, ACCUMULATED_ATTEMPT)
    if result["passed"] is True:
        return _acceptance(root, work, state, probe, observed, plan, stage, create=True)
    capped = _capped_plan(root, work, state, original, plan, stage, result)
    if capped is None:
        return None
    plan, stage = capped
    frozen, path = work / DIRECTORY / "capped_plan.json", work / CAPPED_PAIR
    if not frozen.is_file() and compute.remaining_seconds <= _capped_time(stage):
        return None
    _frozen(frozen, plan, create=True)
    result = read(path) if path.is_file() else run_attempt(root, work, plan, state, stage, compute, CAPPED_ATTEMPT)
    if result["passed"] is True:
        return _acceptance(root, work, state, probe, observed, plan, stage, create=True)
    cadence = _cadence_plan(root, work, state, original, plan, stage, result)
    if cadence is None:
        return None
    plan, stage = cadence
    frozen, path = work / DIRECTORY / "cadence_plan.json", work / CADENCE_PAIR
    if not frozen.is_file() and compute.remaining_seconds <= _capped_time(stage):
        return None
    _frozen(frozen, plan, create=True)
    result = read(path) if path.is_file() else run_attempt(root, work, plan, state, stage, compute, CADENCE_ATTEMPT)
    if result["passed"] is True:
        return _acceptance(root, work, state, probe, observed, plan, stage, create=True)
    from pruning_progressive_rescue import run_rescue

    tail = run_rescue(root, work, state, plan, stage, result, compute, attempt=CADENCE_ATTEMPT)
    return None if tail is None else _cadence_acceptance(root, work, probe, observed, plan, stage, result, tail, create=True)


def _acceptance(root, work, state, probe, observed, plan, stage, *, create=False):
    directory = work / DIRECTORY
    if plan.get("incumbent_batch128") is True:
        directory = work / INCUMBENT
        attempt, filename = INCUMBENT, "retry_plan.json"
        if "incumbent_four_rejection_sha256" in plan:
            attempt, filename = INCUMBENT_FOUR, "four_plan.json"
    elif "capped_rejection_sha256" in plan:
        attempt, filename = CADENCE_ATTEMPT, "cadence_plan.json"
    elif "accumulated_rejection_sha256" in plan:
        attempt, filename = CAPPED_ATTEMPT, "capped_plan.json"
    elif "reserve_rejection_sha256" in plan:
        attempt, filename = ACCUMULATED_ATTEMPT, "accumulated_plan.json"
    elif "wide_rejection_sha256" in plan:
        attempt, filename = RESERVE_ATTEMPT, "reserve_plan.json"
    else:
        attempt, filename = ATTEMPT, "pair_plan.json"
    trail = (work / f"progressive_attempt_{attempt}.json", directory / filename)
    if any(not path.is_file() or path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in trail):
        raise ValueError("The wider pair lacks its timely registration and decision")
    _frozen(trail[1], plan)
    result = _paired_result(root, work, state, plan, stage, read(trail[0]), attempt=attempt)
    _verify_calibration(root, work, plan, stage, attempt, result["candidate"]["run"])
    return _verified_acceptance(directory / "acceptance.json", probe, observed, plan, result, create=create)


def _verify_calibration(root, work, plan, stage, attempt, run):
    pack_attempt = attempt if attempt in (CAPPED_ATTEMPT, CADENCE_ATTEMPT, INCUMBENT, INCUMBENT_FOUR) else ATTEMPT
    pack = work / f"calibration_{pack_attempt}/calibration.pt"
    manifest_path = pack.with_suffix(".json")
    if any(not path.is_file() or path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= plan["deadline"]
           for path in (pack, manifest_path)):
        raise ValueError("The wider cut lacks its timely frozen calibration")
    manifest = read(manifest_path)
    with pack.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if (manifest.get("sha256") != digest or manifest.get("source") != plan["source"] or manifest.get("target") != stage.target
            or manifest.get("max_layer_cut_fraction") != plan.get("max_layer_cut_fraction")
            or manifest.get("training_images") != 8000 or manifest.get("training_screen", {}).get("images") != 1024):
        raise ValueError("The wider cut calibration differs from its verified warm source")
    validate_training_inputs(root / run, {
        "init.ckpt": plan["source"], "prune.bounded_pack": str(pack), "prune.bounded_digest": digest,
        "prune.bounded_method": "curvature", "prune.adaptive_cut_target": stage.target,
        "prune.max_layer_cut_fraction": plan.get("max_layer_cut_fraction"),
    })


def _verified_acceptance(witness, probe, observed, plan, result, *, create):
    acceptance = _success(witness, probe, observed, plan, result, create=create)
    if witness.resolve() != witness or witness.stat().st_ctime_ns / 1e9 >= plan["deadline"]:
        raise ValueError("The wider pair acceptance missed its cutoff witness")
    return acceptance


def _cadence_acceptance(root, work, probe, observed, plan, stage, rejection, recovered, *, create=False):
    from pruning_progressive_rescue import recovery_directory

    tail, result = recovered
    recovery = work / recovery_directory(CADENCE_ATTEMPT)
    paths = (work / CADENCE_PAIR, recovery / "plan.json", recovery / "result.json")
    if (any(path.resolve() != path or path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in paths)
            or any(not 0 < row["t"] < plan["deadline"] for role in ("candidate", "control") for row in result[role]["window"])):
        raise ValueError("The cadence recovery lacks timely acceptance evidence")
    _verify_calibration(root, work, plan, stage, CADENCE_ATTEMPT, rejection["candidate"]["run"])
    retry = {**plan, "cadence_tail_sha256": recipe_digest(tail)}
    return _verified_acceptance(work / WITNESS, probe, observed, retry, {**result, "recovery_end": tail["end"]}, create=create)


def replay_batch_wide(root, work, state, original):
    registered = _registered(root, work, state, original)
    if registered is None:
        raise ValueError("The wider pair lacks its qualifying batch-128 probe")
    probe, observed, plan, stage = registered
    result = read(work / PAIR)
    if result["passed"] is not True:
        _frozen(work / DIRECTORY / "pair_plan.json", plan)
        retry = _reserve_plan(root, work, state, original, plan, stage, result)
        if retry is None:
            raise ValueError("The accepted batch reserve lost its qualifying wider rejection")
        plan, stage = retry
        result = read(work / RESERVE_PAIR)
        if result["passed"] is not True:
            _frozen(work / DIRECTORY / "reserve_plan.json", plan)
            accumulated = _accumulated_plan(root, work, state, original, plan, stage, result, probe)
            if accumulated is None:
                raise ValueError("The accumulated batch pair lost its qualifying reserve rejection")
            plan, stage = accumulated
            result = read(work / ACCUMULATED_PAIR)
            if result["passed"] is not True:
                _frozen(work / DIRECTORY / "accumulated_plan.json", plan)
                capped = _capped_plan(root, work, state, original, plan, stage, result)
                if capped is None:
                    raise ValueError("The layer-capped pair lost its qualifying accumulated rejection")
                plan, stage = capped
                result = read(work / CAPPED_PAIR)
                if result["passed"] is not True:
                    _frozen(work / DIRECTORY / "capped_plan.json", plan)
                    cadence = _cadence_plan(root, work, state, original, plan, stage, result)
                    if cadence is None:
                        raise ValueError("The layer-capped cadence lost its qualifying rejection")
                    plan, stage = cadence
                    result = read(work / CADENCE_PAIR)
                    if result["passed"] is not True:
                        from pruning_progressive_rescue import replay

                        _frozen(work / DIRECTORY / "cadence_plan.json", plan)
                        recovered = replay(root, work, state, plan, stage, result, attempt=CADENCE_ATTEMPT)
                        return _cadence_acceptance(root, work, probe, observed, plan, stage, result, recovered)
    return _acceptance(root, work, state, probe, observed, plan, stage)
