"""Qualify pruning recipes against the accepted calendar progress."""
import argparse
import errno
import fcntl
import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from threading import Event

from fast_pruning import ComputeStop, QualityStop, record, terminal_recovery
from pruning_pilot import complete_checkpoint, holdout, saved_training_files

from sparsify.oscache import drop_page_cache
from sparsify.train.recovery import (
    RAW_LOSS_LIMIT,
    RECOVERY_INTERVAL,
    valid_reference_stage,
)

WINDOW = 4
REGISTRATION_VERSION = 2
MILESTONES = (3, 5, 10, 20)
LEGACY_HOLD = "The sustained trial missed its comparison or four-cycle calendar gate"
CONTINUATION = "sustained_continuation"
REGISTERED_QUALITY_STOP = "No registered pruning recipe passed the quality and removal gates"
AVERAGED_QUALITY_STOP = "No registered early-averaging recipe passed the quality and removal gates"
TAIL_PLAN = "sustained_tail_plan.json"
TAIL_RESULT = "sustained_tail_result.json"
ROLLING_PLAN = "sustained_rolling_plan.json"
ROLLING_RESULT = "sustained_rolling_result.json"
TAIL_ABSOLUTE_FAILURE = "Saved split continuation failed the absolute holdout gate"
PARENT_HASH_READ_BYTES = 8 * 2**20
PARENT_HASH_BYTES_PER_SECOND = 32 * 2**20


def published_sustained_policy(decision):
    fields = ("source", "phase", "pace", "paired", "winner", "last_trial_cycle", "repair_cycle",
              "comparison_qualified", "incomplete_trials", "comparison_completed", "qualification",
              "registration_sha256", "winner_recipe", "calendar_anchor", "pilot_anchor", "repair_rate", "feasible_milestone",
              "qualified_windows", "last_window_cycle", "pace_trial_dose_bracket", "averaging", "cut_run",
              "tail", "rolling", "recovered_midpoint_sha256", "low_lr_recovery_sha256", "reanchored_comparison_sha256",
              "reanchored_recipe")
    return {key: decision[key] for key in fields if key in decision}


def window_pace(before, after, now, total, deadline, *, complete_cycles=False):
    end = after["accepted_at"] if complete_cycles else now
    elapsed = end - before["accepted_at"]
    if elapsed <= 0 or end > now or deadline <= now:
        raise ValueError("A pace window needs positive elapsed and remaining calendar time")
    net = before["live_weights"] - after["live_weights"]
    rate = net * 3600 / elapsed
    required = max(0, after["live_weights"] - total // 20) * 3600 / (deadline - now)
    return {"removed": net, "seconds": elapsed, "per_hour": rate, "required": required, "on_pace": rate >= required}


def plan_window(root, state, option, total, now, deadline):
    first, source = option["start_cycle"], option["source"]
    cycle = state["cycle"]
    if cycle < first or not 0 < option["incumbent"] < option["challenger"] or deadline != option["deadline"]:
        raise ValueError("Invalid sustained pruning registration")
    policy = state["deadline_policy"]
    active = policy["dose"]["target"]
    if cycle == first:
        if state["checkpoint"] != source or active != option["incumbent"]:
            raise ValueError("The registered parent or incumbent has changed")
        previous = {}
    else:
        previous = policy.get("sustained", {})
        if previous.get("source") != source or previous.get("paired") is not True:
            raise ValueError("Missing qualified parent for the sustained window")
    compared = previous.get("comparison_qualified", False)
    phase = "pilot" if compared else "comparison"
    repair = previous.get("repair_cycle")
    pace = None
    # The first parent may already carry partly trained weights at registration.
    # Four complete subsequent cycles give a steady-state calendar measurement.
    if cycle - first > WINDOW:
        before = json.loads((root / f"cycle_{cycle-WINDOW:03d}/accepted.json").read_bytes())
        pace = window_pace(before, state, now, total, deadline)
        if pace["on_pace"] and compared:
            phase, repair = "production", None
        elif not pace["on_pace"] and repair is None:
            phase, repair = "requalify", cycle + 1
        elif repair is not None and cycle - repair + 1 >= WINDOW:
            phase = "hold"
        elif compared:
            phase = "pilot"
    if previous.get("incomplete_trials", 0) >= 2:
        phase = "hold"
    compare = phase in {"comparison", "requalify"}
    alternative = option["challenger"] if active != option["challenger"] else option["incumbent"]
    return {"source": source, "parent": state["checkpoint"], "phase": phase, "pace": pace,
            "targets": [active, alternative] if compare else [active],
            "last_trial_cycle": cycle + 1 if compare else previous.get("last_trial_cycle"),
            "repair_cycle": repair, "comparison_qualified": compared, "incomplete_trials": previous.get("incomplete_trials", 0)}


def choose_arm(arms, parent, common_control_seconds=0.):
    if not arms:
        raise QualityStop("No arm passed the sustained pruning quality and removal gates")
    if (not math.isfinite(common_control_seconds) or common_control_seconds < 0
            or any(a["source"] != parent or not math.isfinite(a["seconds"]) or a["seconds"] <= 0 or a["net"] <= 0
                   or not math.isfinite(a["calibration_seconds"]) or a["calibration_seconds"] < 0 for a in arms)):
        raise ValueError("Invalid parent, count or duration in sustained arm comparison")
    def rate(arm):
        return arm["net"] / (arm["seconds"] + arm["calibration_seconds"] + common_control_seconds)

    incumbent = arms[0]
    best = max(arms, key=rate)
    return best if rate(best) >= 1.05 * rate(incumbent) else incumbent


def recipe_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def checkpoint_digest_files(path):
    files, config = saved_training_files(Path(path))
    return (*files, config) if config is not None else files


def checkpoint_digest(path, *, cache_for_next_branch=False, digest_file=hashlib.file_digest):
    """Hash the accepted training files in stable order, streaming one file at a time."""
    reusable = ()
    if cache_for_next_branch:
        from sparsify.train.checkpoint import (
            NEXT_BRANCH_COMPONENTS,
            enough_memory_for_parent_pages,
        )

        reusable = NEXT_BRANCH_COMPONENTS if enough_memory_for_parent_pages() else ()
    components = {}
    for component in checkpoint_digest_files(path):
        with component.open("rb") as f:
            components[component.name] = digest_file(f, "sha256").hexdigest()
        if component.stem not in reusable:
            drop_page_cache(component)
    return recipe_digest(components)


def checkpoint_signature(path):
    result = []
    for component in checkpoint_digest_files(path):
        stat = component.stat()
        result.append((component, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(result)


class ParentCheckpointVerification:
    """Read the full parent alongside late control updates and recheck it before use."""

    def __init__(self, path):
        self.path = Path(path)
        self.executor = self.future = None
        self.cancel = Event()
        self.foreground = Event()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.executor is not None:
            self.cancel.set()
            self.executor.shutdown(wait=True, cancel_futures=True)

    def observe(self, metric, minimum_step):
        step = metric.get("step")
        if self.executor is None and type(step) is int and step >= minimum_step:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parent-checkpoint")
            try:
                self.future = self.executor.submit(self._read)
            except (OSError, RuntimeError):
                # The foreground verification remains available if a thread cannot start.
                pass

    def _paced_digest(self, stream, algorithm):
        digest = hashlib.new(algorithm)
        buffer = bytearray(PARENT_HASH_READ_BYTES)
        view = memoryview(buffer)
        while not self.cancel.is_set():
            started = time.monotonic()
            size = stream.readinto(buffer)
            if not size:
                return digest
            digest.update(view[:size])
            if not self.foreground.is_set():
                self.cancel.wait(max(0., size / PARENT_HASH_BYTES_PER_SECOND - (time.monotonic() - started)))
        raise InterruptedError("Parent checkpoint verification cancelled")

    def _read(self):
        started = time.monotonic()
        signature = checkpoint_signature(self.path)
        digest = checkpoint_digest(self.path, cache_for_next_branch=True, digest_file=self._paced_digest)
        return signature, digest, time.monotonic() - started

    def finish(self):
        started = time.monotonic()
        self.foreground.set()
        if self.future is not None:
            try:
                signature, digest, elapsed = self.future.result()
                if signature == checkpoint_signature(self.path):
                    print(f"Parent checkpoint SHA-256 took {elapsed:.1f}s, "
                          f"with {time.monotonic() - started:.1f}s after the control", flush=True)
                    return digest
            except (OSError, ValueError):
                pass
        digest = checkpoint_digest(self.path, cache_for_next_branch=True)
        print(f"Verified parent checkpoint SHA-256 after the control in {time.monotonic() - started:.1f}s", flush=True)
        return digest


def pruning_recipe(value):
    result = {"restore_fraction": .5, "return_step_divisor": 1, **value}
    if (set(result) != {"target", "restore_fraction", "return_step_divisor"}
            or type(result["target"]) is not int or result["target"] <= 0
            or type(result["restore_fraction"]) not in (int, float) or not 0 < result["restore_fraction"] <= .5
            or type(result["return_step_divisor"]) is not int or result["return_step_divisor"] not in (1, 2, 4)):
        raise ValueError("Invalid sustained recipe")
    return result


def registered_arm_label(plan, recipe):
    return f"sustained_{recipe['target']}_{recipe_digest([recipe_digest(plan), recipe])[:12]}"


def registered_cut_receipt(work, state, plan, recipe):
    identity = plan["identity"]
    method, cadence, returns = (identity[key] for key in ("method", "cut_cadence", "defrost_ratio"))
    label = f"bounded_{registered_arm_label(plan, recipe)}_{method}"
    run = f"fast_c{state['cycle']+1:03d}_deadline_{label}"
    receipt = read_receipt(work / label / "arm.json")
    target = recipe["target"]
    expected = {"run": run, "mode": method, "source": state["checkpoint"], "target": target,
                "cut_cadence": cadence, "defrost_ratio": returns,
                "defrost_restore_fraction": recipe["restore_fraction"],
                "defrost_return_step_divisor": recipe["return_step_divisor"]}
    if average := identity.get("averaging"):
        expected.update(recovery_weight_average_every=average["interval"],
                        moving_recovery_average_offset=average["start"] - state["step"],
                        recovery_ceiling_updates=average["end"] - state["step"])
        if "staged_endpoint" in average:
            expected["registered_recovery_stage"] = average["staged_endpoint"]
    if plan.get("outlier_recovery") and receipt["bounded_cut"]["sha256"] != plan["registration"]["outlier_recovery"]["pack_sha256"]:
        raise ValueError("Clipped recovery changed the frozen first selection")
    counts = [cut["pos_n"] for cut in receipt["cuts"]]
    restored = [event["restored"] for event in receipt["defrosts"]]
    minimum = math.ceil(.98 * cadence * (target - round(returns * target)))
    if (any(receipt.get(key) != value for key, value in expected.items())
            or receipt.get("deterministic_recovery_holdout", False) != (average or {}).get("deterministic_recovery_holdout", False)
            or not receipt["checkpoint"] or Path(receipt["checkpoint"]).parents[1].name != run
            or receipt["step"] <= state["step"]
            or not math.isfinite(receipt["seconds"]) or receipt["seconds"] <= 0
            or len(counts) != cadence or not all(0 < n <= target for n in counts)
            or sum(counts) < math.ceil(.98 * target * cadence)
            or len(restored) != cadence or not all(0 <= n <= round(returns * cut)
                                                   for n, cut in zip(restored, counts, strict=True))
            or min(receipt["net"], sum(counts) - sum(restored)) < minimum):
        raise ValueError(f"Evidence differs from the registered pruning arm {label}")
    return receipt, minimum


def valid_pair_window(window, end):
    return ([row["step"] for row in window] == list(range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
            and all(type(row["passed"]) is bool and math.isfinite(row["ce_gap"]) and math.isfinite(row["top1_gap"])
                    for row in window))


def matched_tail_end(window, end):
    """Keep the passing suffix and replace at most two near-miss observations."""
    if (not valid_pair_window(window, end) or not window[-1]["passed"]
            or any(row["ce_gap"] > .0075 or row["top1_gap"] < -.005 - 1e-12
                   or row["passed"] != (row["ce_gap"] <= .005 + 1e-12) for row in window)):
        return None
    failed = max((i + 1 for i, row in enumerate(window) if not row["passed"]), default=0)
    return end + failed * RECOVERY_INTERVAL if failed else None


def registered_pair_receipt(work, state, plan, arm):
    pair = read_receipt(work / f"{arm['run']}_pair.json")
    schedule = plan["identity"]["control"].get("control_schedule")
    if average := plan["identity"].get("averaging"):
        stage, end = average.get("staged_endpoint"), average["end"]
        if stage is not None and (average["interval"] != RECOVERY_INTERVAL or not valid_reference_stage(stage, end)):
            raise ValueError("The averaged plan has a different staged reference ceiling")
        full_reference = arm.get("full_reference_at_launch", False)
        if type(full_reference) is not bool or full_reference and stage is None:
            raise ValueError("The pruning arm has an invalid staged reference")
        coverage = stage if stage is not None and arm["step"] <= stage and not full_reference else end
        if (pair["averaging_start"] != average["start"] or pair["control_prefix"] != state["checkpoint"]
                or pair["control_coverage_end"] != coverage
                or not average["start"] + 3 * average["interval"] <= arm["step"] <= average["end"]):
            raise ValueError("The averaged control differs from the registered pruning arm")
        pair = {**pair, "first_control_per_step": True, "controls": [
            {"source": pair["control_prefix"], "checkpoint": pair["control"], "end": pair["control_coverage_end"],
             "control_schedule": pair.get("control_schedule"), "mask_positions_verified": True}]}
    if treatment := plan["registration"].get("outlier_recovery"):
        for checkpoint in (arm["checkpoint"], pair["control"]):
            optim = read_receipt(Path(checkpoint).parents[1] / "config.json")["optim"]
            if optim.get("clip_grad") != treatment["gradient_cap"] or optim.get("clip_grad_before_collect"):
                raise ValueError("Clipped recovery requires the registered post-collection cap in both arms")
    window, controls = pair["window"], pair["controls"]
    if ((pair["source"], pair["checkpoint"]) != (state["checkpoint"], arm["checkpoint"])
            or pair.get("control_schedule") != schedule or pair.get("first_control_per_step") is not True
            or not valid_pair_window(window, arm["step"]) or not controls or controls[-1]["end"] < arm["step"]
            or pair["passed"] is not all(row["passed"] for row in window)
            or any(row["passed"] and (row["ce_gap"] > .005 + 1e-12 or row["top1_gap"] < -.005 - 1e-12)
                   for row in window)):
        raise ValueError(f"Matched control differs from the registered pruning arm {arm['run']}")
    source, step = state["checkpoint"], state["step"]
    for control in controls:
        if (control["source"] != source or control["end"] <= step
                or control.get("mask_positions_verified") is not True or control.get("control_schedule") != schedule):
            raise ValueError(f"Matched control differs from the registered pruning arm {arm['run']}")
        source, step = control["checkpoint"], control["end"]
    return pair


def registered_arm_evidence(work, state, plan, recipe, arm):
    receipt, _ = registered_cut_receipt(work, state, plan, recipe)
    pair = registered_pair_receipt(work, state, plan, receipt)
    if not pair["passed"] or any(arm.get(key) != value for key, value in receipt.items()):
        raise ValueError(f"Evidence differs from the registered pruning arm {receipt['run']}")
    return recipe_digest({"arm": receipt, "pair": pair})


def registered_tail_request(work, state, plan, entry):
    recipe = entry["recipe"]
    label = registered_arm_label(plan, recipe)
    if entry["passed"] or entry["reason"] != "holdout" or entry["label"] != label:
        return None
    directory = f"bounded_{label}_{plan['identity'].get('method', '')}"
    run = f"fast_c{state['cycle']+1:03d}_deadline_{directory}"
    path = work / f"{run}_pair.json"
    if not path.is_file() or not read_receipt(path).get("window"):
        return None
    arm, minimum = registered_cut_receipt(work, state, plan, recipe)
    pair = registered_pair_receipt(work, state, plan, arm)
    end = matched_tail_end(pair["window"], arm["step"])
    if end is None:
        return None
    return {"label": label, "step": arm["step"], "end": end, "checkpoint": arm["checkpoint"],
            "parent": state["checkpoint"], "minimum_net": minimum, "net": arm["net"],
            "arm_seconds": arm["seconds"], "proof_sha256": recipe_digest({"arm": arm, "pair": pair})}


def rolling_tail_bounds(history, step, max_loss, min_top1):
    steps = range(step - 2 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL)
    if not all(s in history for s in steps):
        return None
    rows = [history[s] for s in steps]
    if (not all(math.isfinite(row["loss"]) and 0 < row["loss"] <= RAW_LOSS_LIMIT
                and math.isfinite(row["top1"]) and row["top1"] >= min_top1 - .0005 - 1e-12 for row in rows)
            or sum(row["loss"] for row in rows) / len(rows) > max_loss):
        return None
    misses = [s for s in steps if history[s]["top1"] < min_top1]
    if len(misses) != 1:
        return None
    first = misses[0] + 3 * RECOVERY_INTERVAL
    return first, first + RECOVERY_INTERVAL


def rolling_tail_request(work, tail):
    if tail["candidate"] is not None or tail["reason"] != TAIL_ABSOLUTE_FAILURE:
        return None
    original = tail["request"]
    start = original["end"]
    run = Path(original["checkpoint"]).parents[1]
    run = run.with_name(f"{run.name}_tail_{start}")
    settings = read_receipt(work / "bounded_settings.json")
    history = holdout(run)
    bounds = rolling_tail_bounds(history, start, settings["max_loss"], settings["min_top1"])
    if bounds is None or terminal_recovery(run, start)["status"] not in ("trend_stop", "ceiling"):
        return None
    checkpoint = complete_checkpoint(run, start).resolve()
    original_config = read_receipt(run / "config.json")
    if (original_config["init"]["ckpt"] != original["checkpoint"]
            or any(original_config[part]["enabled"] is not False for part in ("prune", "defrost", "collector"))):
        raise ValueError("The registered rolling tail has a different saved training source")
    first, end = bounds
    return {"label": original["label"], "parent": original["parent"], "checkpoint": str(checkpoint),
            "step": start, "minimum_end": first, "end": end, "minimum_net": original["minimum_net"],
            "arm_seconds": original["arm_seconds"], "initial_tail_sha256": recipe_digest(tail),
            "holdout": [history[s] for s in range(start - 2 * RECOVERY_INTERVAL, start + 1, RECOVERY_INTERVAL)]}


def registered_tail_evidence(work, state, plan, entry, request, arm, *, previous=None):
    base = previous["request"] if previous is not None else request
    if registered_tail_request(work, state, plan, entry) != base:
        raise ValueError("The registered pruning tail lost its original matched evidence")
    if previous is not None and rolling_tail_request(work, previous) != request:
        raise ValueError("The registered rolling tail has a different saved recovery history")
    receipt, _ = registered_cut_receipt(work, state, plan, entry["recipe"])
    final_pair = registered_pair_receipt(work, state, plan, arm)
    original = registered_pair_receipt(work, state, plan, receipt)
    run = f"{Path(request['checkpoint']).parents[1].name}_tail_{request['end']}"
    mutable = {"checkpoint", "step", "run", "net", "seconds", "reason", "recovery", "rate", "finished_at"}
    if (arm["run"] != run or not request.get("minimum_end", request["end"]) <= arm["step"] <= request["end"]
            or Path(arm["checkpoint"]).parents[1].name != run or not final_pair["passed"]
            or final_pair["controls"][:len(original["controls"])] != original["controls"]
            or arm["net"] < request["minimum_net"] or not arm["seconds"] >= request["arm_seconds"]
            or any(arm.get(key) != val for key, val in receipt.items() if key not in mutable)):
        raise ValueError("The registered pruning tail differs from the cut or its matching control")
    return recipe_digest({"request": request, "arm": arm, "pair": final_pair})


def tail_result(work, state, plan, entries, *, previous=None):
    result = read_receipt(work / (ROLLING_RESULT if previous is not None else TAIL_RESULT))
    request = read_receipt(work / (ROLLING_PLAN if previous is not None else TAIL_PLAN))
    entry, = (row for row in entries if row["label"] == request["label"])
    arm, seconds = result["candidate"], result["control_seconds"]
    expected = (rolling_tail_request(work, previous) if previous is not None
                else registered_tail_request(work, state, plan, entry))
    if (result["request"] != request or not math.isfinite(seconds) or seconds < 0
            or expected != request
            or arm is not None and (registered_tail_evidence(work, state, plan, entry, request, arm, previous=previous)
                                    != result["evidence_sha256"])):
        raise ValueError("The registered pruning tail evidence has changed")
    return entry, result


def registered_winner(work, state, policy):
    prefix = "sustained_average" if policy.get("averaging") else "sustained"
    plan = read_receipt(work / f"{prefix}_plan.json")
    journal = read_receipt(work / f"{prefix}_arms.json")
    result = read_receipt(work / f"{prefix}_result.json")
    if (plan["parent"] != state["checkpoint"] or recipe_digest(plan) != journal["plan_sha256"]
            or recipe_digest(plan["registration"]) != plan["registration_sha256"]
            or policy["registration_sha256"] != plan["registration_sha256"]
            or policy.get("averaging") != plan["identity"].get("averaging")
            or result["winner_recipe"] != policy["winner_recipe"] or result["arms"] != journal["arms"]
            or result.get("cut_run") != policy.get("cut_run")
            or result.get("tail") != policy.get("tail") or result.get("rolling") != policy.get("rolling")):
        raise ValueError("Acceptance differs from its registered pruning decision")
    eligible = [row for row in journal["arms"] if row["passed"]]
    common = plan["identity"].get("common_control_seconds", 0.) + sum(row["control_seconds"] for row in journal["arms"])
    if "tail" in result:
        entry, tail = tail_result(work, state, plan, journal["arms"])
        if result["tail"] != tail:
            raise ValueError("Acceptance differs from its registered pruning tail")
        common += tail["control_seconds"]
        if tail["candidate"] is not None:
            eligible.append({**entry, "candidate": tail["candidate"]})
        if "rolling" in result:
            entry, rolling = tail_result(work, state, plan, journal["arms"], previous=tail)
            if rolling != result["rolling"]:
                raise ValueError("Acceptance differs from its registered rolling tail")
            common += rolling["control_seconds"]
            if rolling["candidate"] is not None:
                eligible.append({**entry, "candidate": rolling["candidate"]})
    won = [row for row in eligible if row["recipe"] == policy["winner_recipe"]]
    if len(won) != 1:
        raise ValueError("Acceptance has no unique registered pruning winner")
    entry, = won
    arm = entry["candidate"]
    candidates = [row["candidate"] for row in eligible]
    if choose_arm(candidates, state["checkpoint"], common) is not arm or common != result["common_control_seconds"]:
        raise ValueError("Acceptance differs from the ranked registered pruning arms")
    if entry["passed"] and registered_arm_evidence(work, state, plan, entry["recipe"], arm) != entry["evidence_sha256"]:
        raise ValueError("Acceptance evidence changed for the registered pruning winner")
    return plan, arm


def committed_before(work, accepted, deadline, *, cutoff=None, filename="sustained_acceptance_commit.json", check_rename_time=False):
    """Witness the completed atomic receipt before allowing a cursor promotion."""
    path = work / filename
    proof = recipe_digest(accepted)
    if path.is_file():
        witness = read_receipt(path)
        if witness["receipt_sha256"] != proof or not accepted["accepted_at"] <= witness["at"] < deadline:
            raise ValueError("The registered pruning acceptance has an invalid commit witness")
        written = max(witness["at"], path.stat().st_ctime_ns / 1e9) if check_rename_time else witness["at"]
        return written < deadline and (cutoff is None or written <= cutoff)
    at = time.time()
    if cutoff is not None or not accepted["accepted_at"] <= at < deadline:
        return False
    record(path, {"receipt_sha256": proof, "at": at})
    return not check_rename_time or path.stat().st_ctime_ns / 1e9 < deadline


def read_receipt(path):
    return json.loads(path.read_bytes())


def register_continuation(root, challenger, reserve, pace_challenger, run_until, now):
    """Replace the unstarted legacy cycle under the launcher's GPU lock."""
    at = datetime.fromisoformat(run_until)
    if at.utcoffset() is None or at.timestamp() <= now:
        raise ValueError("The continuation needs a future deadline with a UTC offset")
    current = read_receipt(root / "settings.json")
    state, stop = (read_receipt(root / name) for name in ("accepted.json", "status.json"))
    archive = root / CONTINUATION
    before = archive / "settings.json"
    original = read_receipt(before) if before.is_file() else current
    legacy = original["sustained_window"]
    option = {"version": REGISTRATION_VERSION, "start_cycle": state["cycle"], "source": state["checkpoint"],
              "incumbent": {"target": state["deadline_policy"]["dose"]["target"]}, "started_at": legacy["started_at"],
              "deadline": at.timestamp(), "challenger": pruning_recipe(challenger)}
    for key, value in (("reserve", reserve), ("pace_challenger", pace_challenger)):
        if value is not None:
            option[key] = pruning_recipe(value)
    registered_plan(root, state, option, original["prunable_weights"], now, option["deadline"])
    folder = f"cycle_{state['cycle']+1:03d}"
    work, archived = root / folder, archive / folder
    frozen = archived if archived.is_dir() else work
    hold = read_receipt(frozen / "sustained_plan.json")
    if ({p.name for p in frozen.iterdir()} - {
            "sustained_plan.json", "bounded_plan.json", "bounded_settings.json", "bounded_clock.json"}
            or hold["registration"] != legacy or hold["parent"] != state["checkpoint"] or hold["phase"] != "hold"
            or hold.get("pace") is not None or hold.get("incomplete_trials", 0) < 2
            or stop["state"] != "quality_stop" or stop["reason"] != LEGACY_HOLD
            or legacy.get("version") == REGISTRATION_VERSION):
        raise ValueError("The existing cycle is not the unstarted legacy hold")
    identity = {"window": option, "hold_sha256": recipe_digest(hold), "stop": stop,
                "parent_sha256": checkpoint_digest(state["checkpoint"])}
    manifest = archive / "registration.json"
    if manifest.is_file() and read_receipt(manifest) != identity:
        raise ValueError("A different continuation is already registered")
    if current.get("sustained_window") == option:
        if not archived.is_dir() or not manifest.is_file():
            raise ValueError("The active continuation has no frozen legacy hold")
        return option
    if current != original or (archived.is_dir() and work.exists()):
        raise ValueError("Campaign settings or cycle changed during continuation registration")
    archive.mkdir(exist_ok=True)
    if not before.is_file():
        record(before, current)
    if not manifest.is_file():
        record(manifest, identity)
    if not archived.is_dir():
        work.rename(archived)
    record(root / "settings.json", {**current, "run_until": run_until, "sustained_window": option})
    return option


def continuation_authorized(root, state, option, stop, now, deadline):
    if (not option or option.get("version") != REGISTRATION_VERSION or deadline is None
            or not now < deadline == option.get("deadline")):
        return False
    if option.get("outlier_recovery") and state["cycle"] == option["start_cycle"]:
        from pruning_outlier_recovery import authorized_outlier_recovery

        return authorized_outlier_recovery(root, state, option, stop)
    if stop.get("reason") == AVERAGED_QUALITY_STOP or stop.get("state") == "input_error":
        from pruning_recovered_average import midpoint_ready

        work = root / f"cycle_{state['cycle']+1:03d}"
        if stop.get("state") == "input_error":
            missing = work / "sustained_result.json"
            projection_error = str(FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), str(missing)))
            if stop.get("reason") != projection_error or missing.exists() or (work / "accepted.json").exists():
                return False
        return midpoint_ready(work, state, deadline) and read_receipt(work / "sustained_plan.json")["registration"] == option
    if stop.get("reason") == REGISTERED_QUALITY_STOP:
        work = root / f"cycle_{state['cycle']+1:03d}"
        if (work / "accepted.json").is_file():
            return False
        try:
            plan = read_receipt(work / "sustained_plan.json")
            journal = read_receipt(work / "sustained_arms.json")
            recipes = plan["recipes"] + ([plan["reserve"]] if plan["reserve"] is not None else [])
            entries = journal["arms"]
            if (plan["parent"] != state["checkpoint"] or plan["registration"] != option
                    or plan["deadline"] != deadline or journal["plan_sha256"] != recipe_digest(plan)
                    or [row["recipe"] for row in entries] != recipes or any(row["passed"] for row in entries)):
                return False
            if (work / ROLLING_RESULT).is_file():
                return averaged_restart_ready(work, state, deadline)
            if (work / TAIL_RESULT).is_file():
                _, tail = tail_result(work, state, plan, entries)
                return rolling_tail_request(work, tail) is not None
            return any(registered_tail_request(work, state, plan, row) for row in entries)
        except (OSError, KeyError, ValueError, RuntimeError):
            return False
    if (state["cycle"] != option.get("start_cycle") or state["checkpoint"] != option.get("source")
            or stop.get("reason") != LEGACY_HOLD):
        return False
    archive = root / CONTINUATION
    try:
        identity = read_receipt(archive / "registration.json")
        hold = read_receipt(archive / f"cycle_{state['cycle']+1:03d}" / "sustained_plan.json")
        return (identity["window"] == option and identity["stop"] == stop and hold["parent"] == state["checkpoint"]
                and identity["hold_sha256"] == recipe_digest(hold)
                and identity["parent_sha256"] == checkpoint_digest(state["checkpoint"]))
    except (OSError, KeyError, ValueError):
        return False


def averaged_restart_ready(work, state, deadline):
    path = work / "sustained_average_precontrol_result.json"
    if not path.is_file() or not (work / ROLLING_RESULT).is_file():
        return False
    rolling = read_receipt(work / ROLLING_RESULT)
    control = read_receipt(path)
    return (rolling["candidate"] is None and rolling["reason"] == TAIL_ABSOLUTE_FAILURE
            and rolling["request"]["parent"] == state["checkpoint"]
            and (control["source"], control["start"], control["deadline"]) == (state["checkpoint"], state["step"], deadline))


def registered_calendar_state(root, state, first, registration, pilot_anchor):
    """Recover the calendar window from older accepted receipts when needed."""
    previous = state["deadline_policy"].get("sustained", {})
    last_window = previous.get("last_window_cycle")
    if "calendar_anchor" in previous or not previous.get("averaging"):
        return previous.get("calendar_anchor", pilot_anchor), last_window
    for cycle in range(state["cycle"], first, -1):
        if cycle != state["cycle"]:
            path = root / f"cycle_{cycle:03d}/accepted.json"
            if not path.is_file():
                break
            previous = read_receipt(path).get("deadline_policy", {}).get("sustained", {})
        if previous.get("registration_sha256") != registration:
            break
        if last_window is None:
            last_window = previous.get("last_window_cycle")
        if "calendar_anchor" in previous:
            return previous["calendar_anchor"], last_window
        if previous.get("comparison_completed") and (
            previous.get("comparison_qualified") and previous.get("pilot_anchor") == cycle
            or previous.get("phase") == "requalify" and previous.get("qualification") == "reserve_passed"
        ):
            return cycle, last_window
    return pilot_anchor, last_window


def routine_reference_coverage_updates(rows, state, *, average_from, first, end):
    """Choose initial reference coverage from recent consecutive comparable acceptances."""
    if not rows or (rows[-1]["cycle"], rows[-1]["checkpoint"]) != (state["cycle"], state["checkpoint"]):
        return None
    active = state.get("deadline_policy", {})
    policy = active.get("sustained", {})
    calendar, reviewed = policy.get("calendar_anchor"), policy.get("last_window_cycle")
    if type(calendar) is not int or not policy.get("registration_sha256") or not policy.get("winner_recipe"):
        return None
    keys = ("active", "dose", "cut_cadence", "defrost_ratio", "recovery_profile", "gradient_cap",
            "bounded_train_img_size", "bounded_drop_rate", "bounded_label_smoothing", "recovery_smoothing_switch",
            "recovery_full_resolution_offset", "recovery_weight_average_every", "deterministic_recovery_holdout")
    offsets = []
    for parent, endpoint in reversed(list(pairwise(rows[-(WINDOW + 1):]))):
        details = endpoint.get("deadline_policy", {})
        registered = details.get("sustained", {})
        reference = registered.get("averaging", {})
        offset = endpoint["step"] - parent["step"]
        if (endpoint["cycle"] != parent["cycle"] + 1 or endpoint.get("previous_checkpoint") != parent["checkpoint"]
                or endpoint.get("net_removed", 0) <= 0 or parent["accepted_at"] >= endpoint["accepted_at"]
                or any(details.get(key) != active.get(key) for key in keys)
                or any(registered.get(key) != policy[key] for key in ("registration_sha256", "winner_recipe"))
                or registered.get("paired") is not True or registered.get("comparison_qualified") is not True
                or registered.get("comparison_completed") is not False or registered.get("qualification") != "incumbent_passed"
                or reference.get("timing") != "late" or reference.get("interval") != RECOVERY_INTERVAL
                or reference.get("start") != parent["step"] + average_from
                or reference.get("end") != parent["step"] + end
                or not first <= offset <= end or offset % RECOVERY_INTERVAL):
            break
        offsets.append(offset)
    late = sum(offset > end - 2 * RECOVERY_INTERVAL for offset in offsets)
    # C394's estimated split overhead exceeded two unused 500-update tails.
    if late and len(offsets) - late <= 2 * late:
        return end
    if len(offsets) != WINDOW or (policy.get("phase") != "production_below_target"
            and state["cycle"] - calendar >= WINDOW and (reviewed is None or state["cycle"] - reviewed >= WINDOW)):
        return None  # Require a full routine window before moving the stage earlier.
    stage = max(offsets)
    return stage if valid_reference_stage(stage, end) and end - stage > 2 * RECOVERY_INTERVAL else None


def registered_plan(root, state, option, total, now, deadline):
    registered = recipe_digest(option)
    if now >= deadline:
        raise ComputeStop("The registered pruning deadline has arrived")
    first, source, cycle = option["start_cycle"], option["source"], state["cycle"]
    incumbent = pruning_recipe(option["incumbent"])
    challenger = pruning_recipe(option["challenger"])
    reserve = pruning_recipe(option["reserve"]) if option.get("reserve") else None
    repair = pruning_recipe(option["pace_challenger"]) if option.get("pace_challenger") else None
    if (deadline != option["deadline"] or cycle < first or incumbent == challenger
            or reserve in (incumbent, challenger)):
        raise ValueError("Invalid pruning comparison registration")
    previous = state["deadline_policy"].get("sustained", {}) if cycle > first else {}
    if cycle == first and state["checkpoint"] != source or cycle > first and previous.get("registration_sha256") != registered:
        raise ValueError("The accepted parent differs from the pruning registration")
    active = pruning_recipe(previous.get("winner_recipe", incumbent))
    if state["deadline_policy"]["dose"]["target"] != active["target"]:
        raise ValueError("The accepted dose differs from the sustained recipe")

    # A passing reserve restarts qualification for its dose. The calendar review
    # retains the time and removals from the completed cycles.
    repair_reserve = previous.get("phase") == "requalify" and previous.get("repair_rate") is not None
    reserve_pilot = (previous.get("paired") is True and previous.get("averaging") is not None
                     and previous.get("qualification") == "reserve_passed"
                     and (repair_reserve or (previous.get("phase") in ("pilot", "production", "production_below_target")
                                             and previous.get("comparison_completed") is False)))
    compared = previous.get("comparison_qualified", False) or reserve_pilot
    anchor = cycle if reserve_pilot else previous.get("pilot_anchor")
    calendar_anchor, last_window = registered_calendar_state(root, state, first, registered, anchor)
    windows = previous.get("qualified_windows", 0)
    repair_rate = previous.get("repair_rate")
    feasible = previous.get("feasible_milestone")
    below_target = previous.get("phase") == "production_below_target"
    if below_target and last_window is None:
        # A legacy below-target receipt can lack the end of its evaluated window.
        last_window = cycle
    pace = None
    phase = "comparison"
    if below_target:
        phase = "production_below_target"
    elif compared:
        phase = "production" if windows else "pilot"
    if compared and calendar_anchor is not None and cycle - calendar_anchor >= WINDOW:
        before = json.loads((root / f"cycle_{cycle-WINDOW:03d}/accepted.json").read_bytes())
        pace = window_pace(before, state, now, total, deadline, complete_cycles=True)
        # Report overlapping windows without spending the comparison on reused cycles.
        if last_window is None or cycle - last_window >= WINDOW:
            if pace["on_pace"]:
                if anchor is not None and cycle - anchor >= WINDOW:
                    phase = "production"
                    windows += 1
                    last_window = cycle
                    feasible = None
            elif not below_target:
                last_window = cycle
                if repair_rate is None:
                    phase, repair_rate, windows = "requalify", pace["per_hour"], 0
                else:
                    rate = min(repair_rate, pace["per_hour"])
                    feasible = max((m for m in MILESTONES if
                                    max(0, state["live_weights"] - total // m) <= rate * (deadline - now) / 3600),
                                   default=None)
                    phase, windows = "production_below_target", 0

    recipes = [active]
    dose_bracket = None
    outlier_recovery = cycle == first and option.get("outlier_recovery") is not None
    if phase in ("comparison", "requalify") and not outlier_recovery:
        if repair is not None and sum(repair[k] != active[k] for k in active) != 1:
            repair = None
        if phase == "requalify" and repair is None:
            targets = {r["target"] for r in (incumbent, challenger, reserve) if r is not None}
            other = min(targets - {active["target"]}, key=lambda t: (abs(t - active["target"]), t), default=None)
            if other is not None and abs(other - active["target"]) > 1:
                dose_bracket = sorted((active["target"], other))
                repair = {**active, "target": sum(dose_bracket) // 2}
        alternatives = (repair, challenger, incumbent, reserve) if phase == "requalify" else (challenger, incumbent, reserve)
        recipes.extend([next(recipe for recipe in alternatives if recipe is not None and recipe != active)])
    fallbacks = [r for r in (reserve, incumbent, challenger) if r is not None and r not in recipes]
    if active == reserve:
        # A promoted reserve needs the closest remaining dose if its own trial fails.
        fallbacks.sort(key=lambda r: (abs(r["target"] - active["target"]), r["target"]))
    fallback = None if outlier_recovery else next(iter(fallbacks), None)
    return {"registration_sha256": registered, "source": source, "parent": state["checkpoint"], "phase": phase,
            "recipes": recipes, "reserve": fallback, "pace": pace, "repair_rate": repair_rate,
            "feasible_milestone": feasible, "qualified_windows": windows, "last_window_cycle": last_window,
            "calendar_anchor": calendar_anchor, "pilot_anchor": anchor, "comparison_qualified": compared,
            "pace_trial_dose_bracket": dose_bracket,
            "last_trial_cycle": cycle + 1 if len(recipes) > 1 or outlier_recovery else previous.get("last_trial_cycle"),
            **({"outlier_recovery": True} if outlier_recovery else {})}


def run_registered_window(root, work, state, option, total, now, deadline, evaluate, identity, recover, recover_rolling):
    averaging = identity.get("averaging")
    prefix = "sustained_average" if averaging else "sustained"
    path = work / f"{prefix}_plan.json"
    plan = {**registered_plan(root, state, option, total, now, deadline),
            "deadline": deadline, "identity": identity, "registration": option}
    outlier_recovery = plan.get("outlier_recovery")
    if outlier_recovery and (averaging is None or identity["checkpoint_sha256"] != option["outlier_recovery"]["parent_sha256"]):
        raise ValueError("Clipped recovery requires the original parent bytes and an averaged control")
    adoption = averaging is not None and not state["deadline_policy"].get("sustained", {}).get("averaging")
    if adoption:
        plan.update(recipes=plan["recipes"][:1], reserve=None)
    if path.is_file():
        existing = json.loads(path.read_bytes())
        if any(existing.get(key) != plan[key] for key in ("registration", "parent", "deadline", "identity")):
            raise ValueError("Saved pruning plan has a different experiment identity")
        # A restart finishes the originally registered arms, even if elapsed time changed the rate.
        plan = existing
    else:
        record(path, plan)

    journal = work / f"{prefix}_arms.json"
    owner = recipe_digest(plan)
    saved = json.loads(journal.read_bytes()) if journal.is_file() else {"plan_sha256": owner, "arms": []}
    if saved["plan_sha256"] != owner:
        raise ValueError("Saved pruning results have a different experiment identity")
    entries = saved["arms"]
    recipes = plan["recipes"]
    possible = recipes + ([plan["reserve"]] if plan["reserve"] is not None else [])
    if [row["recipe"] for row in entries] != possible[:len(entries)]:
        raise ValueError("Saved pruning results do not follow the registered order")

    def try_recipe(recipe):
        i = possible.index(recipe)
        label = registered_arm_label(plan, recipe)
        if i < len(entries):
            entry = entries[i]
            if entry["label"] != label:
                raise ValueError("Saved pruning arm has a different label")
        else:
            arm, reason, control_seconds = evaluate(recipe, label)
            if reason == "incomplete":
                raise RuntimeError(f"Unfinished pruning arm {label} must resume before a decision")
            entry = {"recipe": recipe, "label": label, "target": recipe["target"], "candidate": arm,
                     "passed": arm is not None, "reason": reason, "control_seconds": control_seconds}
            if arm is not None:
                entry["evidence_sha256"] = registered_arm_evidence(work, state, plan, recipe, arm)
        arm, control_seconds = entry["candidate"], entry["control_seconds"]
        if ((arm is not None) != entry["passed"] or not math.isfinite(control_seconds) or control_seconds < 0
                or arm is not None and (arm["source"] != plan["parent"] or arm["target"] != recipe["target"]
                                        or arm["step"] <= state["step"])):
            raise ValueError("Saved pruning arm differs from its parent or recipe")
        if i >= len(entries):
            entries.append(entry)
            record(journal, saved)
        elif arm is not None and registered_arm_evidence(work, state, plan, recipe, arm) != entry["evidence_sha256"]:
            raise ValueError("Evidence changed for a saved registered pruning arm")
        return arm

    tail_path = work / TAIL_RESULT

    def finish_tail(path, entry, request, evaluate_tail, *, previous=None):
        arm, reason, seconds = evaluate_tail(request, entry)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid registered pruning tail duration")
        result = {"request": request, "candidate": arm, "reason": reason, "control_seconds": seconds}
        if arm is not None:
            result["evidence_sha256"] = registered_tail_evidence(work, state, plan, entry, request, arm, previous=previous)
        record(path, result)
        return entry, result

    def try_tail():
        if tail_path.is_file():
            return tail_result(work, state, plan, entries)
        if recover is None:
            return None, None
        path = work / TAIL_PLAN
        requests = [(row, request) for row in entries if (request := registered_tail_request(work, state, plan, row))]
        if path.is_file():
            frozen = read_receipt(path)
            requests = [(row, request) for row, request in requests if request == frozen]
            if len(requests) != 1:
                raise ValueError("The registered pruning tail plan has changed")
        if not requests:
            return None, None
        common = sum(row["control_seconds"] for row in entries)
        entry, request = max(requests, key=lambda pair: pair[1]["net"] / (pair[1]["arm_seconds"] + common))
        if not path.is_file():
            record(path, request)
        return finish_tail(tail_path, entry, request, recover)

    def try_rolling(entry, tail):
        if tail is None or recover_rolling is None:
            return None
        if (work / ROLLING_RESULT).is_file():
            return tail_result(work, state, plan, entries, previous=tail)[1]
        if (request := rolling_tail_request(work, tail)) is not None:
            path = work / ROLLING_PLAN
            if path.is_file() and read_receipt(path) != request:
                raise ValueError("The registered rolling tail has changed")
            if not path.is_file():
                record(path, request)
            return finish_tail(work / ROLLING_RESULT, entry, request, recover_rolling, previous=tail)[1]
        return None

    eligible = [(recipe, arm) for recipe in recipes if (arm := try_recipe(recipe)) is not None]
    reserve = plan["reserve"]
    reserve_started = reserve is not None and (len(entries) > len(recipes)
                                               or (work / f"{registered_arm_label(plan, reserve)}_clock.json").is_file())
    tail_entry, tail, rolling = (None, None, None)
    if not averaging and not eligible and (tail_path.is_file() or not reserve_started):
        tail_entry, tail = try_tail()
    if not eligible and tail is not None and (not reserve_started or (work / ROLLING_RESULT).is_file()):
        rolling = try_rolling(tail_entry, tail)
    candidate = (rolling or tail or {}).get("candidate")
    if not eligible and candidate is None and reserve is not None:
        arm = try_recipe(reserve)
        if arm is not None:
            eligible.append((reserve, arm))
        elif not averaging and tail is None:
            tail_entry, tail = try_tail()
    if not eligible and rolling is None:
        rolling = try_rolling(tail_entry, tail)
    if (candidate := (rolling or tail or {}).get("candidate")) is not None:
        eligible.append((tail_entry["recipe"], candidate))
    comparison = len(recipes) == 2 or adoption
    if not eligible:
        raise QualityStop(AVERAGED_QUALITY_STOP if averaging else REGISTERED_QUALITY_STOP)
    common = identity.get("common_control_seconds", 0.) + sum(row["control_seconds"] for row in entries) + sum(
        result["control_seconds"] for result in (tail, rolling) if result is not None)
    chosen = choose_arm([arm for _, arm in eligible], state["checkpoint"], common)
    winner = next(recipe for recipe, arm in eligible if arm is chosen)
    fallback = winner == reserve
    qualified = (comparison or outlier_recovery) and not fallback
    qualification = "registered_passed" if qualified else "reserve_passed" if fallback else "incumbent_passed"
    if tail and tail["candidate"] is chosen:
        qualification = "matched_tail_passed"
    if rolling and rolling["candidate"] is chosen:
        qualification = "rolling_paired_passed"
    if adoption:
        qualification = "early_average_passed"
    if outlier_recovery:
        qualification = "outlier_recovery_passed"
    decision = {**plan, "paired": True, "winner": winner["target"], "winner_recipe": winner, "arms": entries,
                "targets": [r["target"] for r in recipes], "common_control_seconds": common, "incomplete_trials": 0,
                "comparison_completed": comparison,
                "qualification": qualification,
                "comparison_qualified": qualified or (plan["comparison_qualified"] and not fallback)}
    if tail:
        decision["tail"] = tail
    if rolling:
        decision["rolling"] = rolling
    if qualification in ("matched_tail_passed", "rolling_paired_passed"):
        decision["cut_run"] = Path(tail["request"]["checkpoint"]).parents[1].name
    if averaging:
        decision["averaging"] = averaging
    if qualified:
        next_cycle = state["cycle"] + 1
        decision.update(calendar_anchor=next_cycle, pilot_anchor=next_cycle, qualified_windows=0, last_window_cycle=None)
    elif fallback:
        decision.update(pilot_anchor=None, qualified_windows=0)
        if plan["phase"] == "requalify":
            decision["calendar_anchor"] = state["cycle"] + 1
    record(work / f"{prefix}_result.json", decision)
    return chosen, decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Register a continuation of an unstarted legacy hold")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-until", required=True)
    parser.add_argument("--challenger", type=json.loads, required=True)
    parser.add_argument("--reserve", type=json.loads)
    parser.add_argument("--pace-challenger", type=json.loads)
    args = parser.parse_args()
    with Path("runs/cadence189_inputs/gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(register_continuation(args.root.resolve(), args.challenger, args.reserve,
                                               args.pace_challenger, args.run_until, time.time()), indent=2))


def run_window(root, work, state, option, total, now, deadline, evaluate, *, identity=None, recover=None,
               recover_rolling=None):
    if option.get("version") == REGISTRATION_VERSION:
        if identity is None:
            raise ValueError("A registered comparison needs a parent and training identity")
        return run_registered_window(root, work, state, option, total, now, deadline, evaluate, identity, recover,
                                     recover_rolling)
    path = work / "sustained_plan.json"
    plan = {**plan_window(root, state, option, total, now, deadline), "registration": option, "deadline": deadline}
    if path.is_file():
        old = json.loads(path.read_bytes())
        if (old["registration"], old["parent"], old["deadline"]) != (option, state["checkpoint"], deadline):
            raise ValueError("Sustained comparison registration changed during the cycle")
        if plan["phase"] != "hold" and old["targets"] != plan["targets"][:len(old["targets"])]:
            raise ValueError("Resuming would discard a registered comparison arm")
    record(path, plan)
    if plan["phase"] == "hold":
        raise QualityStop("The sustained trial missed its comparison or four-cycle calendar gate")
    results, eligible = [], []

    def try_target(target, baseline):
        arm, why, control_seconds = evaluate(target, baseline)
        if arm is not None:
            eligible.append(arm)
        results.append({"target": target, "passed": arm is not None, "reason": why, "control_seconds": control_seconds,
                        **({k: arm[k] for k in ("run", "source", "step", "seconds", "calibration_seconds", "net")} if arm else {})})
        record(work / "sustained_arms.json", {"parent": plan["parent"], "arms": results})

    for i, target in enumerate(plan["targets"]):
        try_target(target, i == 0)
    comparison = len(plan["targets"]) == 2
    completed = comparison and all(row["reason"] != "incomplete" for row in results)
    conclusive = completed and bool(eligible)
    if not eligible:
        # A bounded fallback avoids repeatedly halving a cut into an immaterial acceptance.
        for target in (option["incumbent"], round(.8 * option["incumbent"])):
            if target not in {row["target"] for row in results}:
                try_target(target, False)
                if eligible:
                    break
    common = sum(row["control_seconds"] for row in results)
    chosen = choose_arm(eligible, state["checkpoint"], common)
    qualification = ("registered_passed" if conclusive else "reserve_passed" if len(results) > len(plan["targets"])
                     else "interrupted" if comparison else "incumbent_passed")
    decision = {**plan, "paired": True, "winner": chosen["target"], "arms": results, "common_control_seconds": common,
                "comparison_completed": completed, "qualification": qualification,
                "comparison_qualified": conclusive if comparison else plan["comparison_qualified"],
                "incomplete_trials": 0 if completed else plan["incomplete_trials"] + int(comparison)}
    record(work / "sustained_result.json", decision)
    return chosen, decision
