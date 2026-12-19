"""Qualify signed cuts from a measured fixed-mask accuracy refresh."""

import math
from dataclasses import asdict, replace
from pathlib import Path

from fast_pruning import verify_control_anchor
from pruning_bounded import observed_full_recovery
from pruning_campaign import validate_training_inputs
from pruning_pilot import complete_checkpoint, holdout
from pruning_progressive import (
    COMPACT_CUTS,
    SHORT_CUTS,
    Stage,
    control_source_holdout,
    read,
    recipe_digest,
    run_attempt,
    stage_budget_seconds,
    verify_arm,
    verify_dose,
)
from pruning_progressive_allocation import STAGE2_CAP
from pruning_progressive_dose import verify_rejected_dose
from pruning_progressive_reanchor import (
    _frozen,
    _paired_result,
    _plan,
    _reserve_calibration,
    _retry_plan,
    _success,
    _verified_probe,
)
from pruning_progressive_rescue import (
    COMPACT,
    COMPACT_FOUR,
    COMPACT_SMOOTH,
    candidate_source,
    compact_tail_attempt,
    freeze,
    has_time,
    recovery_directory,
    reference,
    reference_checkpoint,
    run_rescue,
    verify_prefix,
)
from pruning_progressive_rescue import (
    replay as replay_rescue,
)
from pruning_progressive_tail import tail_run, verify_tail

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import RECOVERY_INTERVAL

DIRECTORY = "headroom_rewarm"
ATTEMPT = "rewarm"
PAIR = f"progressive_attempt_{ATTEMPT}.json"
WITNESS = f"{DIRECTORY}/acceptance.json"
WARM_COMPACT = "compact_warm"
WARM_LOW = "compact_warm_low"
WARM_LOW_CONTROL = "compact_warm_low_control"


def _warm_compact_rejection(work, plan):
    directory = work / recovery_directory(COMPACT_SMOOTH)
    paths = [directory / name for name in ("plan.json", "result.json")]
    if not all(path.is_file() and path.stat().st_ctime_ns / 1e9 < plan["deadline"] for path in paths):
        return None
    result = read(paths[-1])
    candidate = result.get("candidate", {})
    window = candidate.get("window", [])
    floor = plan["min_top1"]
    if (result.get("passed") is False and "control" not in result and candidate.get("passed") is False
            and len(window) == 3 and all(0 < row["t"] < plan["deadline"] and 0 < row["loss"] <= plan["max_loss"] for row in window)
            and all(1 >= row["top1"] >= floor for row in window[:2])
            and floor - .0002 <= window[-1]["top1"] < floor):
        return result
    return None


def _warm_compact_source_qualifies(probe, plan, parent):
    window = probe.get("window", [])
    return (probe.get("passed") is False and len(window) == 3
            and all(plan["min_top1"] + .0005 <= row["top1"] <= 1 and 0 < row["loss"] <= parent["loss"] for row in window)
            and window[-1]["top1"] >= parent["top1"])


def _warm_compact_plan(root, work, state, original, plan, stage, pair):
    rejected = _warm_compact_rejection(work, plan)
    if rejected is None:
        return None
    smoother = work / recovery_directory(COMPACT_SMOOTH)
    tail = freeze(root, smoother, state, plan, stage, pair, attempt=COMPACT_SMOOTH)
    if tail is None:
        return None
    tip = root / tail_run(tail, "candidate") / "ckpt" / f"step_{tail['end']:08d}"
    if verify_tail(tip, tail, "candidate") != rejected["candidate"]:
        raise ValueError("The rejected compact tail differs from its fixed-mask checkpoint")

    evidence = _plan(root, work, state, original, original["deadline"])
    probe_dir = work / "reanchor"
    _frozen(probe_dir / "plan.json", evidence)
    probe = _verified_probe(root, state, evidence, probe_dir / "probe.json")
    if not _warm_compact_source_qualifies(probe, plan, state["holdout"]):
        return None
    initial = probe["window"][-1]
    warmed = replace(stage, start=evidence["end"])
    retry = _retry_plan(plan, {**evidence, "retry_stage": asdict(warmed)}, probe)
    retry["rewarm_sha256"] = recipe_digest(probe)
    retry["compact_sha256"] = recipe_digest({"rejected_tail": rejected, "warm_anchor": probe})
    if plan.get("decision_holdout_only") and control_source_holdout(retry, warmed) == initial:
        retry.update(control_source_holdout_sha256=recipe_digest(initial), early_control_holdout_every=2 * RECOVERY_INTERVAL)
    return retry, warmed


def _warm_low_source(work, state, warm, stage, result):
    source = candidate_source(work, state, warm, stage, result, WARM_COMPACT)
    if source is None or source[1] != stage.window[0]:
        return None
    initial = control_source_holdout(warm, stage)
    final = holdout(source[0].parents[1]).get(source[1], {})
    if (initial is None or final.get("evaluator") != DETERMINISTIC_HOLDOUT or not 0 < final["t"] < warm["deadline"]
            or final["loss"] - initial["loss"] < .002 or stage.lr <= stage.floor_lr):
        return None
    return source


def _warm_low_plan(root, work, state, warm, stage, result):
    source = _warm_low_source(work, state, warm, stage, result)
    if source is None:
        return None
    verify_arm(root, warm, stage, result["candidate"], moving=True)
    if min(verify_rejected_dose(verify_dose, warm, state, stage, source[0], endpoint=source[1])) < stage.minimum_net:
        return None
    calibration = _reserve_calibration(work, warm, stage, label=f"calibration_{WARM_COMPACT}")
    if calibration is None:
        return None
    retry = replace(stage, lr=stage.floor_lr)
    expected = {**warm, "stage": asdict(retry), "reused_warm_calibration_sha256": calibration,
                "compact_sha256": recipe_digest({"prior_plan": warm, "prior_result": result})}
    return expected, retry


def _warm_low_control_source(work, state, plan, stage, result, remaining):
    directory = work / WARM_LOW_CONTROL
    receipt = work / WARM_LOW / "result.json"
    if ((directory / "result.json").exists() or not receipt.is_file()
            or receipt.stat().st_ctime_ns / 1e9 >= plan["deadline"]
            or not ((directory / "plan.json").is_file() or has_time(stage, remaining))):
        return None
    source = candidate_source(work, state, plan, stage, result, WARM_LOW)
    if source is not None and source[1] == stage.window[0]:
        return source
    return None


def _control_observations(probe, deadline):
    step = probe["start"]
    cut, fixed = (holdout(Path(probe["sources"][role]).parents[1])[step] for role in ("candidate", "control"))
    if any(row["evaluator"] != DETERMINISTIC_HOLDOUT or not 0 < row["t"] < deadline for row in (cut, fixed)):
        raise ValueError("The fixed-mask diagnostic lacks timely deterministic evidence")
    return {"plan_sha256": recipe_digest(probe), "candidate": cut, "control": fixed,
            "top1_gap": cut["top1"] - fixed["top1"], "ce_gap": cut["loss"] - fixed["loss"]}


def _probe_warm_low_control(root, work, state, plan, stage, result, compute):
    source = _warm_low_control_source(work, state, plan, stage, result, compute.remaining_seconds)
    if source is None:
        return
    candidate, step = source
    verify_arm(root, plan, stage, result["candidate"], moving=True)
    mask_net, net = verify_rejected_dose(verify_dose, plan, state, stage, candidate, endpoint=step)
    if min(mask_net, net) < stage.minimum_net:
        return
    directory = work / WARM_LOW_CONTROL
    if directory.resolve() != directory:
        raise ValueError("The fixed-mask diagnostic directory changed")
    control = reference_checkpoint(root, plan, stage, step)
    probe_plan = {"start": step, "sources": {"candidate": str(candidate), "control": str(control)},
                  "comparison_sha256": recipe_digest(plan), "rejection_sha256": recipe_digest(result),
                  "physical_net": net}
    directory.mkdir(exist_ok=True)
    registered = directory / "plan.json"
    _frozen(registered, probe_plan, create=True)
    reference(root, directory, state, plan, stage, probe_plan, compute)
    if registered.stat().st_ctime_ns / 1e9 >= plan["deadline"]:
        raise ValueError("The fixed-mask diagnostic was registered after the cutoff")
    _frozen(directory / "result.json", _control_observations(probe_plan, plan["deadline"]), create=True)


def _short_control_evidence(work, plan):
    directory = work / WARM_LOW_CONTROL
    files = [directory / name for name in ("plan.json", "result.json")]
    if not all(path.is_file() and path.stat().st_ctime_ns / 1e9 < plan["deadline"] for path in files):
        return None
    probe, observed = map(read, files)
    control = observed["control"]
    if (observed["plan_sha256"] == recipe_digest(probe) and probe["comparison_sha256"] == recipe_digest(plan)
            and plan["min_top1"] + .0005 <= control["top1"] <= 1 and 0 < control["loss"] <= plan["max_loss"]
            and observed["top1_gap"] <= -.001 and observed["ce_gap"] >= .002):
        return probe, observed
    return None


def _short_plan(root, work, state, plan, stage, result):
    evidence = _short_control_evidence(work, plan)
    if evidence is None:
        return None
    probe, observed = evidence
    source = candidate_source(work, state, plan, stage, result, WARM_LOW)
    if source is None or stage.cuts != COMPACT_CUTS or source[1] != stage.window[0]:
        return None
    candidate, step = source
    control = reference_checkpoint(root, plan, stage, step)
    if (probe["start"] != step or probe["sources"] != {"candidate": str(candidate), "control": str(control)}
            or probe["rejection_sha256"] != recipe_digest(result) or probe["physical_net"] < stage.minimum_net):
        raise ValueError("The shorter comparison lost its matched pruning evidence")
    verify_prefix(root, state, plan, stage, probe)
    if _control_observations(probe, plan["deadline"]) != observed:
        raise ValueError("The shorter comparison's recorded control has changed")
    short = replace(stage, start=step, cuts=SHORT_CUTS, target=stage.target * stage.cuts // SHORT_CUTS)
    retry = _retry_plan(plan, {**probe, "retry_stage": asdict(short)}, {"checkpoint": str(control)})
    retry.update(checkpoint_every=short.end - short.start, rewarm_sha256=recipe_digest(observed),
                 compact_sha256=recipe_digest({"comparison": result, "control": observed}))
    if control_source_holdout(retry, short) == observed["control"]:
        retry.update(control_source_holdout_sha256=recipe_digest(observed["control"]), early_control_holdout_every=2 * RECOVERY_INTERVAL)
    return retry, short


def _warm_decision(root, work, state, plan, stage, attempt, compute):
    trial = work / attempt
    decision, frozen = trial / "result.json", trial / "plan.json"
    if trial.resolve() != trial or any(
        p.is_file() and p.stat().st_ctime_ns / 1e9 >= plan["deadline"] for p in (decision, frozen)
    ):
        raise ValueError("The warm compact comparison missed its registered cutoff")
    if compute is not None:
        trial.mkdir(exist_ok=True)
    _frozen(frozen, plan, create=compute is not None)
    if decision.is_file():
        return read(decision)
    if compute is None:
        raise ValueError("The warm compact acceptance lacks a paired decision")
    verdict = run_attempt(root, work, plan, state, stage, compute, attempt)
    _frozen(decision, verdict, create=True)
    return verdict


def _run_warm_compact(root, work, state, original, plan, stage, pair, refresh, measured, *, compute=None):
    if (compute is not None and not (work / WARM_COMPACT / "plan.json").is_file()
            and compute.remaining_seconds <= stage_budget_seconds(stage)):
        return None
    registered = _warm_compact_plan(root, work, state, original, plan, stage, pair)
    if registered is None:
        return None
    retry, warmed = registered
    attempt = WARM_COMPACT
    verdict = _warm_decision(root, work, state, retry, warmed, attempt, compute)
    if not verdict["passed"]:
        attempt = WARM_LOW
        if (compute is not None and not (work / attempt / "plan.json").is_file()
                and compute.remaining_seconds <= stage_budget_seconds(warmed)):
            return None
        lower = _warm_low_plan(root, work, state, retry, warmed, verdict)
        if lower is None:
            return None
        retry, warmed = lower
        verdict = _warm_decision(root, work, state, retry, warmed, attempt, compute)
        if not verdict["passed"]:
            if compute is not None:
                _probe_warm_low_control(root, work, state, retry, warmed, verdict, compute)
            attempt = COMPACT_FOUR
            if (compute is not None and not (work / attempt / "plan.json").is_file()
                    and compute.remaining_seconds <= stage_budget_seconds(warmed)):
                return None
            short = _short_plan(root, work, state, retry, warmed, verdict)
            if short is None:
                return None
            retry, warmed = short
            verdict = _warm_decision(root, work, state, retry, warmed, attempt, compute)
            if not verdict["passed"]:
                if compute is None:
                    recovered = replay_rescue(root, work, state, retry, warmed, verdict, attempt=attempt)
                else:
                    recovered = run_rescue(root, work, state, retry, warmed, verdict, compute, attempt=attempt)
                return _compact_acceptance(work, refresh, measured, retry, recovered, create=compute is not None) if recovered else None
    verdict = _paired_result(root, work, state, retry, warmed, verdict, attempt=attempt)
    return _success(work / WITNESS, refresh, measured, retry, verdict, create=compute is not None)


def _refresh_plan(work, state, original):
    paths = [work / name / "result.json" for name in ("allocation_tail", "allocation_low_dropout")]
    if not all(path.is_file() for path in paths):
        raise ValueError("The rewarm probe lacks the two recorded candidate rejections")
    rejected = [read(path) for path in paths]
    start = state["step"]
    deadline = original["deadline"]
    if (original["source"] != state["checkpoint"] or original["parent"] != state["checkpoint"]
            or original["cycle"] != state["cycle"] + 1 or Stage(**original["stage"]).start != start
            or any(row["passed"] is not False or row["candidate"]["passed"] is not False for row in rejected)
            or any(path.stat().st_ctime_ns / 1e9 >= deadline for path in paths)):
        raise ValueError("The rewarm probe differs from its accepted parent or rejection evidence")
    return {"cycle": original["cycle"], "work": original["work"], "parent": state["checkpoint"],
            "accepted_sha256": recipe_digest(state), "rejections": [recipe_digest(row) for row in rejected],
            "deadline": deadline, "start": start, "end": start + 3000, "decay_from": start + 500,
            "lr": 7.5e-6, "lr_floor": 1.9e-6, "average_from": start + 2250,
            "min_top1": .837, "max_ce": .631, "candidate_first": True}


def _measure_refresh(root, state, plan):
    run = root / f"fast_c{plan['cycle']:03d}_{plan['work']}_headroom_rewarm"
    tip = complete_checkpoint(run, plan["end"])
    start, end, average = plan["start"], plan["end"], plan["average_from"]
    steps = range(average + RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL)
    source = read(Path(state["checkpoint"]).parents[1] / "config.json")
    inputs = {key: source[key] for key in ("seed", "data", "aug", "model")}
    inputs.update({"init.ckpt": plan["parent"], "init.selection": None, "init.saved_mask_repair": None,
                   "collector.enabled": False, "prune.enabled": False, "defrost.enabled": False,
                   "data.eval_splits": ["holdout"], "optim.schedule": "linear_tail_recovery", "optim.lr": plan["lr"],
                   "optim.recovery_start_step": plan["decay_from"], "optim.recovery_decay_steps": end - plan["decay_from"],
                   "optim.min_lr_ratio": plan["lr_floor"] / plan["lr"], "train.steps": end - start,
                   "train.eval_relative": True, "train.eval_at_start": False, "train.early_holdout_every": 500,
                   "train.eval_every": RECOVERY_INTERVAL, "train.recovery_weight_average_every": RECOVERY_INTERVAL,
                   "train.deterministic_recovery_holdout_start": steps.start})
    validate_training_inputs(run, inputs)
    if (tip.resolve() != tip or not (tip / "recovery_average.pt").is_file() or verify_control_anchor(root, state, tip) != end
            or not observed_full_recovery(run, average, steps, deterministic_holdout=True)):
        raise ValueError("The rewarm endpoint changed its mask, parent or deterministic schedule")
    measures = holdout(run)
    window = [measures[step] for step in steps]
    if not all(0 < row["t"] < plan["deadline"] and 0 <= row["top1"] <= 1 and 0 < row["loss"] < math.inf for row in window):
        raise ValueError("The rewarm endpoint has an invalid holdout window")
    passed = all(row["top1"] >= plan["min_top1"] for row in window) and window[-1]["loss"] <= plan["max_ce"]
    return {"plan_sha256": recipe_digest(plan), "checkpoint": str(tip), "passed": passed, "holdouts": window}


def followup_attempt(work, original):
    result = work / DIRECTORY / "result.json"
    if not result.is_file():
        return None
    measured = read(result)
    if measured["passed"] is True:
        return ATTEMPT
    holdouts = measured.get("holdouts", [])
    if (measured["passed"] is False and original["stage"]["cuts"] == 15 and len(holdouts) == 3
            and original["min_top1"] - .0025 <= holdouts[0]["top1"] < original["min_top1"]
            and all(0 < row["loss"] <= original["max_loss"] for row in holdouts)):
        return COMPACT
    return None


def _registered(root, work, state, original):
    trial = work / DIRECTORY
    result_path = trial / "result.json"
    attempt = followup_attempt(work, original)
    if attempt is None:
        return None
    refresh = _refresh_plan(work, state, original)
    path = trial / "plan.json"
    if (trial.resolve() != trial or read(path) != refresh
            or any(receipt.stat().st_ctime_ns / 1e9 >= original["deadline"] for receipt in (path, result_path))):
        raise ValueError("The rewarm receipt changed or missed the cutoff")
    measured = _measure_refresh(root, state, refresh)
    if measured != read(result_path) or (attempt == ATTEMPT) != measured["passed"]:
        raise ValueError("The recorded warm parent differs from its verified measurements")
    stage = Stage(**original["stage"])
    stage = replace(stage, start=refresh["end"]) if attempt == ATTEMPT else replace(stage, cuts=COMPACT_CUTS)
    plan = _retry_plan(original, {**refresh, "retry_stage": asdict(stage)}, measured)
    plan["live_stage2_cut_fraction"] = STAGE2_CAP
    if attempt == ATTEMPT:
        plan["rewarm_sha256"] = recipe_digest(measured)
        initial = measured["holdouts"][-1]
    else:
        pack = _reserve_calibration(work, original, stage, label="calibration_0")
        if pack is None:
            return None
        plan.update(source=state["checkpoint"], compact_sha256=recipe_digest(measured),
                    reused_primary_calibration_sha256=pack, checkpoint_every=stage.end - stage.start)
        initial = state["holdout"]
    if initial is not None and plan.get("decision_holdout_only") and control_source_holdout(plan, stage) == initial:
        plan.update(control_source_holdout_sha256=recipe_digest(initial),
                    early_control_holdout_every=2 * RECOVERY_INTERVAL)
    pair_plan = trial / "pair_plan.json"
    if pair_plan.is_file():
        if pair_plan.stat().st_ctime_ns / 1e9 >= original["deadline"]:
            raise ValueError("The rewarm pair was registered after the cutoff")
        _frozen(pair_plan, plan)
    elif (work / f"progressive_attempt_{attempt}.json").exists() or (work / WITNESS).exists():
        raise ValueError("The rewarm pair receipt has no frozen plan")
    return refresh, measured, plan, stage, attempt


def can_rewarm(root, work, state, original, remaining):
    attempt = followup_attempt(work, original)
    if remaining <= 0 or attempt is None:
        return False
    pair_path = work / f"progressive_attempt_{attempt}.json"
    registered = _registered(root, work, state, original)
    if registered is not None and pair_path.is_file() and read(pair_path)["passed"] is not True:
        if attempt != COMPACT:
            return False
        _, _, plan, stage, _ = registered
        tail_attempt = compact_tail_attempt(work, plan)
        if tail_attempt is None:
            return False
        directory = work / recovery_directory(tail_attempt)
        result = directory / "result.json"
        if result.is_file() and read(result)["passed"] is not True:
            trial = work / WARM_COMPACT
            decision = trial / "result.json"
            probe = work / "reanchor/probe.json"
            if (tail_attempt != COMPACT_SMOOTH or _warm_compact_rejection(work, plan) is None
                    or not probe.is_file() or not _warm_compact_source_qualifies(read(probe), plan, state["holdout"])):
                return False
            if not decision.is_file() or read(decision)["passed"] is True:
                return (trial / "plan.json").is_file() or remaining > stage_budget_seconds(stage)
            warm = read(trial / "plan.json")
            warm_stage = Stage(**warm["stage"])
            low = work / WARM_LOW
            low_result = low / "result.json"
            if low_result.is_file() and (low_verdict := read(low_result))["passed"] is False:
                low_plan = read(low / "plan.json")
                low_stage = Stage(**low_plan["stage"])
                if _warm_low_control_source(work, state, low_plan, low_stage, low_verdict, remaining) is not None:
                    return True
                short = work / COMPACT_FOUR
                short_result = short / "result.json"
                if short_result.is_file() and (rejected := read(short_result))["passed"] is False:
                    tail = work / recovery_directory(COMPACT_FOUR)
                    result = tail / "result.json"
                    if result.is_file() and read(result)["passed"] is not True:
                        return False
                    plan = read(short / "plan.json")
                    stage = Stage(**plan["stage"])
                    return (candidate_source(work, state, plan, stage, rejected, COMPACT_FOUR) is not None
                            and ((tail / "plan.json").is_file() or has_time(stage, remaining)))
                return (_short_control_evidence(work, low_plan) is not None
                        and ((short / "plan.json").is_file() or remaining > stage_budget_seconds(low_stage)))
            return (_warm_low_source(work, state, warm, warm_stage, read(decision)) is not None
                    and ((low / "plan.json").is_file() or remaining > stage_budget_seconds(warm_stage)))
        return (candidate_source(work, state, plan, stage, read(pair_path), tail_attempt) is not None
                and ((directory / "plan.json").is_file() or has_time(stage, remaining)))
    return registered is not None and ((work / DIRECTORY / "pair_plan.json").is_file()
                                       or remaining > stage_budget_seconds(registered[3]))


def run_rewarm(root, work, state, original, compute):
    registered = _registered(root, work, state, original)
    if registered is None:
        return None
    refresh, measured, plan, stage, attempt = registered
    pair_path = work / f"progressive_attempt_{attempt}.json"
    if pair_path.is_file():
        pair = read(pair_path)
        if pair["passed"]:
            pair = _paired_result(root, work, state, plan, stage, pair, attempt=attempt)
    else:
        frozen = work / DIRECTORY / "pair_plan.json"
        if not frozen.is_file() and compute.remaining_seconds <= stage_budget_seconds(stage):
            return None
        _frozen(frozen, plan, create=True)
        pair = run_attempt(root, work, plan, state, stage, compute, attempt)
    if pair["passed"]:
        return _success(work / WITNESS, refresh, measured, plan, pair, create=True)
    if attempt != COMPACT:
        return None
    tail_attempt = compact_tail_attempt(work, plan)
    if tail_attempt is None:
        return None
    recovered = run_rescue(root, work, state, plan, stage, pair, compute, attempt=tail_attempt)
    if recovered is None:
        if tail_attempt != COMPACT_SMOOTH:
            return None
        return _run_warm_compact(root, work, state, original, plan, stage, pair, refresh, measured, compute=compute)
    return _compact_acceptance(work, refresh, measured, plan, recovered, create=True)


def _compact_acceptance(work, refresh, measured, plan, recovered, *, create=False):
    tail_plan, pair = recovered
    directory = work / recovery_directory(tail_plan["attempt"])
    paths = [directory / name for name in ("plan.json", "result.json")]
    if (any(path.stat().st_ctime_ns / 1e9 >= plan["deadline"] for path in paths)
            or any(not 0 < row["t"] < plan["deadline"] for role in ("candidate", "control") for row in pair[role]["window"])):
        raise ValueError("The compact recovery lacks timely acceptance evidence")
    return _success(work / WITNESS, refresh, measured, {**plan, "compact_tail_sha256": recipe_digest(tail_plan)},
                    {**pair, "recovery_end": tail_plan["end"]}, create=create)


def replay_rewarm(root, work, state, original):
    registered = _registered(root, work, state, original)
    path = work / WITNESS
    if registered is None:
        raise ValueError("The rewarm pair lacks timely acceptance evidence")
    refresh, measured, plan, stage, attempt = registered
    pair_path = work / f"progressive_attempt_{attempt}.json"
    if any(not item.is_file() or item.stat().st_ctime_ns / 1e9 >= original["deadline"] for item in (path, pair_path)):
        raise ValueError("The rewarm pair lacks timely acceptance evidence")
    pair = read(pair_path)
    if attempt == COMPACT and pair["passed"] is False:
        if (work / WARM_COMPACT / "plan.json").is_file():
            accepted = _run_warm_compact(root, work, state, original, plan, stage, pair, refresh, measured)
            if accepted is None:
                raise ValueError("The warm compact acceptance lacks its qualifying source or paired decision")
            return accepted
        tail_attempt = compact_tail_attempt(work, plan)
        if tail_attempt is None:
            raise ValueError("The rewarm pair lacks a qualifying compact recovery")
        recovered = replay_rescue(root, work, state, plan, stage, pair, attempt=tail_attempt)
        return _compact_acceptance(work, refresh, measured, plan, recovered)
    pair = _paired_result(root, work, state, plan, stage, pair, attempt=attempt)
    return _success(path, refresh, measured, plan, pair)
