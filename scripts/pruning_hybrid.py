"""One continuous C450 worker with a paired pilot and signed, gradual, monotone edits."""
import argparse
import hashlib
import itertools
import json
import os
import signal
import time
from pathlib import Path

import torch
from pruning_lamp import (
    SEED,
    SIGNED,
    load_model,
    network,
    train_update,
    training_batches,
)

from sparsify.data.memmap import MemmapImages
from sparsify.data.seeding import seed_step
from sparsify.models.params import param_groups, prunable
from sparsify.pruning.hybrid import (
    BUDGET,
    FADE,
    GATHER,
    MIN_CUT,
    PERIOD,
    SignedWindow,
    calibration_with_grams,
    group_probe,
)
from sparsify.pruning.lamp import LampMask, calibrate, live_count
from sparsify.train import ce_recovery as recovery
from sparsify.train import trajectory
from sparsify.train.evaluate import (
    AUDITED_RMSNORM_PATH,
    DETERMINISTIC_HOLDOUT,
    autotune_headroom,
    evaluate_deterministic_holdout,
    holdout_cuda_runtime,
)
from sparsify.train.holdout_diagnostics import ScoreChanges
from sparsify.train.hybrid import (
    BASE_SHA,
    CE_GUARD,
    EXECUTION,
    LEVELS,
    PILOT_STEPS,
    POLICY,
    RECOVERY_LR_CAP,
    RECOVERY_STEPS,
    REPAIR_CE,
    REPAIR_TOP1,
    START,
    Block,
    Controller,
    assess,
    ce_only,
    continued_grade,
    continued_lr,
    decide,
    retain,
)
from sparsify.train.lamp import BATCH, DEADLINE, FREEZE, MATCH, POLISH_AT, TOTAL
from sparsify.train.lamp_checkpoint import (
    digest,
    export_model,
    headroom,
    read,
    record,
    restore,
    save_tensors,
    snapshot,
)

ROOT = Path("runs/hybrid_c450")
MODELS = SIGNED.parent / "hybrid_c450/ckpt"
SNAPS = MODELS.parent / "resume"
SETTINGS = {
    "version": 1, "start": START, "source_sha256": BASE_SHA, "live": MATCH, "total": TOTAL,
    "method": "signed_activation_adam", "labels_only": True, "seed": SEED, "batch": BATCH,
    "gather": GATHER, "fade": FADE, "min_cut": MIN_CUT, "signed_budget": BUDGET,
    "eligible": ["blocks.2", "blocks.3"], "groups": ["pw", "attn"], "pilot_steps": PILOT_STEPS,
    "ema_every": 10, "ema_decay": .90, "peak_lr": 1.9e-6, "betas": [.9, .98], "weight_decay": .05,
    "calibration_images": 256, "eval_split": "holdout", "top1_floor": .813,
    "ce_guard": CE_GUARD, "strict_mean_ce": .690, "strict_max_ce": .700, "paired_limit": .005,
    "polish_at": POLISH_AT, "freeze": FREEZE, "deadline": DEADLINE,
}
EXPERIMENT = hashlib.sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()
CONTINUATION = {
    "policy": POLICY, "parent_experiment": EXPERIMENT, "levels": list(LEVELS), "cut": MIN_CUT,
    "recovery_ce": REPAIR_CE, "recovery_top1": REPAIR_TOP1, "fixed_peak_lr": 3.2e-6,
    "repair_peak_lr": 4.5e-6, "fit": "masked_64_train_panels", "stage2_cap": .10,
    "min_top1": .813, "max_ce": CE_GUARD, "observations": 3,
}
POLICY_SHA = hashlib.sha256(json.dumps(CONTINUATION, sort_keys=True).encode()).hexdigest()
EXECUTION_SETTINGS = {
    "execution": EXECUTION, "base_policy_sha256": POLICY_SHA,
    "recovery_steps": RECOVERY_STEPS, "recovery_lr_cap": RECOVERY_LR_CAP,
    "recovery": "first_miss_keep_adam_and_ema_cosine", "refresh_peak_lr": 4.5e-6,
    "early_exit": "first_failed_observation", "ramp_snapshot_min_cuts": 4,
    "stage2_cap_by_parent_compression": [[3., .10], [4., .25]],
    "working_parent": "equal_count_lower_mean_worst_last_ce_max_top1_gap_0.001",
}
EXECUTION_SHA = hashlib.sha256(json.dumps(EXECUTION_SETTINGS, sort_keys=True).encode()).hexdigest()


def stage2_cap(live):
    # A perpetual 10% ceiling leaves too many Stage 2 weights for 20x,
    # even if every Stage 3 weight disappears. This is a cap, never a quota.
    (start, low), (end, high) = EXECUTION_SETTINGS["stage2_cap_by_parent_compression"]
    progress = min(1., max(0., (TOTAL / live - start) / (end - start)))
    return low + progress * (high - low)


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    config = ROOT / "config.json"
    if config.exists() and read(config) != SETTINGS:
        raise ValueError("A different recipe already owns this run")
    if not config.exists():
        base = read(SIGNED / "cycle_450/accepted.json")
        audit = read(SIGNED / ".holdout-evaluation.json")
        if (base["step"] != START or base["live_weights"] != MATCH or base["holdout"]["top1"] != .8231
                or digest(Path(base["checkpoint"]) / "model.pt") != BASE_SHA
                or audit["implementation"] != AUDITED_RMSNORM_PATH):
            raise ValueError("Unexpected C450 weights, receipt or holdout audit")
        record(ROOT / "audit.json", audit)
        record(ROOT / "baseline.json", {**base, "model_sha256": BASE_SHA})
        record(config, SETTINGS)
    if not (ROOT / "cursor.json").exists():
        record(ROOT / "cursor.json", {"experiment": EXPERIMENT, "started_at": None, "step": START,
               "stage": Block("control", PILOT_STEPS).as_dict(), "offset": 0, "data_start": START,
               "window": [], "best": {}, "closed": False, "cuts": []})
    cursor = read(ROOT / "cursor.json")
    if cursor["experiment"] != EXPERIMENT:
        raise ValueError("Another run owns this cursor")
    return cursor


def event(cursor, kind, **values):
    row = dict(kind=kind, t=time.time(), pid=os.getpid(), step=cursor["step"], offset=cursor["offset"],
               stage=cursor["stage"]["mode"], **values)
    if "trajectory" in cursor:
        state = cursor["trajectory"]
        row.update(execution=trajectory.revision(cursor), allocation=state["allocation"],
                   paired="reference" in state, peak_lr=state["peak"])
        row.setdefault("schedule", cursor["stage"])
    elif "controller" in cursor:
        row["execution"] = EXECUTION
        row.setdefault("schedule", cursor["stage"])
    line = json.dumps(row, allow_nan=False)
    print(line, flush=True)
    with (ROOT / "metrics.jsonl").open("a") as out:
        out.write(line + "\n")
    record(ROOT / "status.json", row)


def trajectory_progress(cursor, now):
    """Use committed counts only, including the cost of the control and all reversals."""
    state = cursor.get("trajectory")
    if not state:
        return None
    end = min(now, FREEZE)
    elapsed = max(0., end - state["start"])
    duration = min(elapsed, trajectory.LIMIT)
    net, prior = state["net"], 0
    if elapsed > duration:
        with (ROOT / "metrics.jsonl").open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                entry = json.loads(line)
                if (entry["kind"] == "transition" and entry.get("execution") in
                        (trajectory.REVISION, trajectory.CE_REVISION)
                        and state["start"] <= entry["t"] <= end - duration):
                    prior = entry["net"]
    live = cursor["best"]["frontier"]["live_weights"]
    detail = recovery.intervals(state["ce"], end, cursor["stage"]["mode"]) if "ce" in state else {}
    return {**detail, "net": net, "elapsed_s": round(elapsed, 1),
            "net_per_hour": round(net * 3600 / elapsed) if elapsed else None,
            "window_s": round(duration, 1), "window_net": net - prior,
            "window_per_hour": round((net - prior) * 3600 / duration) if duration else None,
            "seconds_since_gain": max(0, round(end - state["last_gain"])),
            "remaining_to_3x": max(0, live - TOTAL // 3)}


def status(now):
    cursor = read(ROOT / "cursor.json")
    latest = read(ROOT / "status.json") if (ROOT / "status.json").exists() else None
    try:
        command = Path(f"/proc/{latest['pid']}/cmdline").read_bytes().split(b"\0") if latest else []
        worker = any(part.endswith(b"/pruning_hybrid.py") for part in command) and b"--status" not in command
    except OSError:
        worker = False
    best = cursor["best"].get("frontier", read(ROOT / "baseline.json"))
    net = MATCH - best["live_weights"]
    hours = (min(now, FREEZE) - cursor["started_at"]) / 3600 if cursor["started_at"] else 0
    left = (POLISH_AT - now) / 3600
    last = ROOT / "last_holdout.json"
    return {"worker_pid_matches": worker, "last_event_age_s": round(now - latest["t"], 1) if latest else None,
            "event": latest, "resume_step": cursor["step"], "last_holdout": read(last) if last.exists() else None,
            "controller": cursor.get("controller"), "resume_schedule": cursor["stage"],
            "execution": trajectory.revision(cursor) if "trajectory" in cursor else cursor.get("execution"),
            "trajectory_progress": trajectory_progress(cursor, now),
            "trajectory": {k: v for k, v in cursor.get("trajectory", {}).items()
                           if k not in ("anchor", "reference", "control_batches", "ce")},
            "ce_recovery": {k: v for k, v in cursor.get("trajectory", {}).get("ce", {}).items()
                            if k not in ("timeline", "trail")},
            "intermediate_steps": [r["step"] for r in cursor.get("trajectory", {}).get("ce", {}).get("trail", [])],
            "top1_only": {k: cursor["top1_only"][k] for k in ("step", "live_weights", "min_top1", "max_ce")}
                         if "top1_only" in cursor else None,
            "schedule": latest.get("schedule", cursor["stage"]) if latest else cursor["stage"],
            "training_parent_step": parent(cursor)["step"],
            "confirmed_net_from_c450": net, "confirmed_per_hour": net / hours if hours > 0 else None,
            "required_per_hour_to_20x": max(0, best["live_weights"] - TOTAL // 20) / left if left > 0 else None,
            "strict_step": cursor["best"].get("strict", {}).get("step", START),
            "best": {k: best[k] for k in ("checkpoint", "compression", "live_weights", "holdout")},
            "freeze": FREEZE, "gpu_deadline": DEADLINE}


def parent(cursor):
    if "anchor" in cursor.get("trajectory", {}):
        return cursor["trajectory"]["anchor"]
    if "working" in cursor["best"] and cursor["stage"]["mode"] != "polish":
        return cursor["best"]["working"]
    return cursor["best"].get("frontier") or read(ROOT / "baseline.json")


def start_from_best(cursor, model, average, optimizer):
    source = parent(cursor)
    path = Path(source["checkpoint"]) / "model.pt"
    expected = source["model_sha256"] if cursor["best"] else BASE_SHA
    if digest(path) != expected:
        raise ValueError("Accepted weights changed")
    load_model(model, path)
    average.load_state_dict(model.state_dict())
    optimizer.state.clear()
    mask = LampMask(model)
    if mask.total != TOTAL or mask.live != source["live_weights"]:
        raise ValueError("Incorrect physical source mask")
    return mask


def activation_scales(cursor, average):
    path = ROOT / "activation.pt"
    if "activation_sha256" in cursor:
        if digest(path) != cursor["activation_sha256"]:
            raise ValueError("Altered activation scales")
        return torch.load(path, map_location="cuda:0", weights_only=True)
    if cursor["offset"]:
        raise ValueError("Missing original calibration")
    shift = trajectory.RECIPE["calibration_offset"] if "trajectory" in cursor else 4000
    loader = training_batches(cursor["data_start"] + shift, 0)
    batches = ((x.cuda().float().div_(255).contiguous(memory_format=torch.channels_last), y.cuda())
               for x, y in loader)
    sample = itertools.islice(batches, SETTINGS["calibration_images"] // BATCH)
    scales = (calibration_with_grams(average, sample) if "controller" in cursor or "trajectory" in cursor
              else calibrate(average, sample, gradients=False))
    if not (ROOT / "sensitivity.json").exists():
        pair = list(itertools.islice(batches, 2))
        probe = group_probe(average, *(torch.cat(z) for z in zip(*pair, strict=True)),
                            {name: values[:2] for name, values in scales.items()})
        record(ROOT / "sensitivity.json", probe)
        event(cursor, "sensitivity", **probe)
    save_tensors(path, scales)
    cursor["activation_sha256"] = digest(path)
    record(ROOT / "cursor.json", cursor)
    return scales


@torch.no_grad()
def holdout(model, data, cursor, live, audited):
    start = time.monotonic()
    observer = ScoreChanges() if "ce" in cursor.get("trajectory", {}) else None
    result = evaluate_deterministic_holdout(model, data.batches(128, "cuda:0"), rmsnorm_bypass=audited,
                                            per_sample=observer is not None, score_observer=observer)
    if result["n"] != 10000:
        raise ValueError("Incomplete holdout")
    if observer is not None:
        scores = observer.consume(result, ROOT, parent(cursor))
        if cursor["offset"] == cursor["stage"]["steps"]:
            cursor["_scores"] = scores  # Consumed before committing the transition.
    result.update(step=cursor["step"], train_step=cursor["data_start"] + cursor["offset"],
                  live_weights=live, evaluator=DETERMINISTIC_HOLDOUT, **cursor["runtime"],
                  sec=time.monotonic() - start, forward_path=AUDITED_RMSNORM_PATH if audited else "standard")
    record(ROOT / "last_holdout.json", result)
    event(cursor, "holdout", **{k: v for k, v in result.items() if k != "step"})
    return result


def save_cursor(cursor):
    record(ROOT / "cursor.json", cursor)
    for key, name in (("frontier", "accepted"), ("strict", "strict")):
        if key in cursor["best"]:
            record(ROOT / f"{name}.json", cursor["best"][key])
    if "top1_only" in cursor:
        record(ROOT / "top1_only.json", cursor["top1_only"])


def checkpoint(cursor, model, average, mask, optimizer):
    path = SNAPS / f"resume-{1 - cursor.get('slot', 1)}.pt"
    headroom("/mnt/d", max(0, 2_650_000_000 - (path.stat().st_size if path.exists() else 0)))
    snapshot(SNAPS, cursor, model, average, mask, optimizer)
    trail = cursor.get("trajectory", {}).get("ce", {}).get("trail", [])
    if trail and not cursor["offset"]:
        recovery.seal(trail[-1], cursor["resume_sha256"])
        record(SNAPS / "cursor.json", cursor)
    save_cursor(cursor)
    event(cursor, "checkpoint", live_weights=mask.live, slot=cursor["slot"])


def free_slot(best, anchor=None, preserve=None):
    used = {Path(v["checkpoint"]) for v in best.values()}
    if anchor:
        used.add(Path(anchor["checkpoint"]))
    spare = [i for i in range(6) if MODELS / f"slot_{i}" not in used]
    if spare:
        # Rotate inactive slots first. If new accuracy tiers fill all six
        # slots the active tiers always take precedence over older history.
        return min(spare, key=lambda i: preserve.get(f"slot_{i}", 0) if preserve else 0)
    raise RuntimeError("No inactive model slot")


def publish(cursor, grade, average, live, *, node=None, scores=None):
    if live_count(prunable(average)) != live:
        raise ValueError("Incorrect physical EMA count")
    row = dict(step=cursor["step"], live_weights=live, compression=TOTAL / live,
               holdout=cursor["window"][-1], window=cursor["window"], experiment=EXPERIMENT,
               schedule=cursor["stage"], parent_step=parent(cursor)["step"],
               parent_live=parent(cursor)["live_weights"], cuts=cursor["cuts"], **grade)
    if cursor["stage"]["mode"] == "pilot":
        row["control"] = cursor["control"]
    if "trajectory" in cursor:
        state = cursor["trajectory"]
        row.update(policy=POLICY, policy_sha256=POLICY_SHA, execution=trajectory.revision(cursor),
                   execution_sha256=cursor["execution_sha256"], paired="reference" in state,
                   allocation=state["allocation"], peak_lr=state["peak"], data_start=cursor["data_start"],
                   parent_sha256=parent(cursor)["model_sha256"])
        if "reference" in state:
            row.update(control=state["reference"], control_batches=state["control_batches"],
                       batch_digests=cursor["batch_digests"])
        if "ce" in state:
            row["stages"] = [*state["ce"]["trail"], node]
            row["cuts"] = [cut for stage in row["stages"] for cut in stage["cuts"]]
            rebuilt = recovery.validate_receipt(row, stage2_cap)
        else:
            rebuilt = trajectory.validate_receipt(row, Block(**row["schedule"]))
        if rebuilt != grade:
            raise ValueError("Inconsistent trajectory receipt")
    elif "controller" in cursor:
        row.update(policy=POLICY, policy_sha256=POLICY_SHA)
        if cursor["stage"]["mode"] != "recover" or "recovery_lr" in cursor:
            row.update(execution=EXECUTION, execution_sha256=EXECUTION_SHA)
        if "recovery_lr" in cursor:
            row["recovery_lr"] = cursor["recovery_lr"]
    if retain(cursor["best"], row) == cursor["best"]:
        return
    headroom("/mnt/d", 1_250_000_000)
    anchor = cursor.get("trajectory", {}).get("anchor")
    reserved = cursor.get("trajectory", {}).get("ce", {}).get("reserve", {})
    row = export_model(MODELS, average, row, slot=free_slot(cursor["best"], anchor, reserved))
    row["accepted_at"] = time.time()
    if row["accepted_at"] < FREEZE:
        if scores is not None:
            ScoreChanges.save(ROOT, row, scores)
        cursor["best"] = retain(cursor["best"], row)


def switch(cursor, block):
    cursor.update(stage=block.as_dict(), offset=0, window=[], closed=False,
                  data_start=cursor["control_start"] if block.mode == "pilot" else cursor["step"])
    for key in ("abort", "panel_ce", "panel_warn", "batch_digests"):
        cursor.pop(key, None)
    cursor.pop("activation_sha256", None)
    cursor.pop("resume_sha256", None)
    cursor.pop("recovery_lr", None)
    if block.mode != "recover" or "ce" in cursor.get("trajectory", {}):
        cursor["cuts"] = []
    if "trajectory" in cursor or block.mode != "recover":
        cursor.pop("slot", None)
    if block.mode != "pilot":
        cursor.pop("control", None)
        cursor.pop("control_start", None)


def stage_live(cursor):
    trail = cursor.get("trajectory", {}).get("ce", {}).get("trail", [])
    return trail[-1]["live_weights"] if trail else parent(cursor)["live_weights"]


def check_resume(cursor, mask, block):
    offset = cursor["offset"]
    if not 0 <= offset < block.steps or mask.total != TOTAL:
        raise ValueError("Invalid hybrid resume point")
    if not cursor["closed"] and offset < block.ramp and 0 < offset % PERIOD < GATHER:
        raise ValueError("Partial gradient history was not saved")
    pending = sum(map(len, mask.pending.values()))
    expected = block.count if not cursor["closed"] and offset < block.ramp and offset % PERIOD >= GATHER else 0
    spent = sum(row["requested"] for row in cursor["cuts"])
    if pending != expected or mask.live - pending != stage_live(cursor) - spent:
        raise ValueError("Stored dose and physical mask disagree")
    if "trajectory" in cursor and 0 < offset < block.ramp:
        raise ValueError("A protected ramp must be replayed from its start")


@torch.no_grad()
def monitor_panel(average, batches):
    """Fixed augmented training examples outside the current 5k stream. No fitting."""
    losses = []
    for x, y in batches:
        x = x.to("cuda:0").float().div_(255).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = average(x)
        losses.append(torch.nn.functional.cross_entropy(logits.float(), y.cuda()))
    value = torch.stack(losses).mean()
    if not torch.isfinite(value):
        raise FloatingPointError("Nonfinite trajectory probe")
    return float(value)


def paired_batch(cursor, batch, offset):
    """Witness replay of image bytes, labels and seeds in the two matched arms."""
    state = cursor["trajectory"]
    key = str(offset)
    witness = hashlib.sha256()
    witness.update(str(cursor["data_start"] + offset).encode())
    for tensor in batch:
        witness.update(tensor.contiguous().numpy().tobytes())
    value = witness.hexdigest()
    if "reference" in state and value != state["control_batches"][key]:
        raise ValueError("Paired training crops or labels changed")
    cursor.setdefault("batch_digests", {})[key] = value


def train_block(cursor, block, model, average, optimizer, mask, forward, data, audited, stopping):
    check_resume(cursor, mask, block)
    state = cursor.get("trajectory")
    continued = state is not None or "controller" in cursor
    active = not cursor["closed"] and cursor["offset"] < block.ramp
    ce = (state or {}).get("ce")
    if ce and active and not cursor["offset"]:
        now = time.time()
        limit = min(POLISH_AT, state["since"] + trajectory.LIMIT) if ce["trail"] else POLISH_AT
        if now + recovery.estimate(ce, "prune") >= limit:
            cursor["abort"] = "insufficient_time_for_window"
            return True
        event(cursor, "selection_policy", warning=ce["warning"], ranking_enabled=ce["ranking"],
              continuation=bool(ce["trail"]), source_step=parent(cursor)["step"])
    scales = activation_scales(cursor, average) if active else None
    control = state is not None and block.mode == "control"
    gather_until = 2 * PERIOD if control else block.ramp
    window = SignedWindow(mask) if active or control and cursor["offset"] < gather_until else None
    if state is not None:
        panel = list(itertools.islice(
            training_batches(cursor["data_start"] + trajectory.RECIPE["diagnostic_offset"], 0),
            trajectory.RECIPE["diagnostic_batches"]))
        if "panel_ce" not in cursor:
            cursor["panel_ce"] = monitor_panel(average, panel)
            event(cursor, "train_baseline", ce=cursor["panel_ce"], source_step=parent(cursor)["step"])
    batches = training_batches(cursor["data_start"] + cursor["offset"], 8)
    averaged = dict(average.named_parameters())
    params = list(model.parameters())
    accum, count, start = 0., 0, time.monotonic()
    for offset in range(cursor["offset"] + 1, block.steps + 1):
        if time.time() >= FREEZE:
            return False
        within = (offset - 1) % PERIOD + 1
        gathering = not cursor["closed"] and offset <= gather_until and within <= GATHER
        batch = next(batches)
        if state is not None and "anchor" in state and offset in trajectory.WITNESSES:
            paired_batch(cursor, batch, offset)
        seed_step(SEED, cursor["data_start"] + offset)
        if state is not None:
            lr = trajectory.rate(state["peak"], offset, block.steps)
        else:
            lr = continued_lr(block, offset, cursor.get("recovery_lr")) if continued else block.lr(offset)
        metrics = train_update(forward, None, model, mask, optimizer, batch, lr, 0.,
                               cursor["runtime"]["micro"], collect=window if gathering else None)
        cursor.update(step=cursor["step"] + 1, offset=offset)
        if control and gathering and within == GATHER:
            window.count = 0
            torch._foreach_zero_(window.grads)
        elif gathering and within == GATHER:
            limits = {"stage2_cap": stage2_cap(stage_live(cursor))} if continued else {}
            if state is not None:
                limits.update(ordinal=1 + len(cursor["cuts"]), allocation=state["allocation"])
                if ce:
                    limits.update(rerank=ce["ranking"] and ce["warning"]["protect"])
            info = window.select(mask, optimizer, scales, block.count, conservative=bool(block.attempt), **limits)
            if "signed_sum" in info:
                cursor["cuts"].append(info)
            else:
                cursor["closed"] = True
            event(cursor, "selection", live_weights=mask.live, **info)
            if state is not None and cursor["closed"]:
                cursor["abort"] = "protected_pool_shortfall"
                return True
            if continued and cursor["closed"] and not cursor["cuts"]:
                return True
        elif mask.pending:
            before = mask.live
            if continued:
                window.transfer(PERIOD - within + 1)
            mask.fade(PERIOD - within + 1, averaged)
            if not mask.pending:
                event(cursor, "prune", live_weights=mask.live, removed=before - mask.live)
        if offset % SETTINGS["ema_every"] == 0:
            with torch.no_grad():
                torch._foreach_lerp_(list(averaged.values()), params, 1 - SETTINGS["ema_decay"])
        if state is not None and offset == gather_until:
            del window, scales
        accum, count = accum + metrics, count + 1
        if offset in (1, 10) or offset % 50 == 0:
            event(cursor, "train", live_weights=mask.live, lr=lr, loss=float(accum[0] / count),
                  img_s=count * BATCH / (time.monotonic() - start),
                  peak_gb=torch.cuda.max_memory_allocated() / 1e9)
            accum, count, start = 0., 0, time.monotonic()
        if state is not None and offset in trajectory.RECIPE["probe_steps"]:
            value = monitor_panel(average, panel)
            delta = value - cursor["panel_ce"]
            warning = delta > trajectory.RECIPE["warn_ce_delta"]
            event(cursor, "train_probe", ce=value, delta_ce=delta, live_weights=mask.live)
            if delta > trajectory.RECIPE["abort_ce_delta"] or warning and cursor.get("panel_warn"):
                cursor["abort"] = "train_divergence"
                return True
            cursor["panel_warn"] = warning
        if block.evaluate(offset):
            if mask.pending or live_count(mask.items) != mask.live:
                raise ValueError("Unsettled holdout mask")
            result = holdout(average, data, cursor, mask.live, audited)
            cursor["window"].append(result)
            if state is None and continued and (result["top1"] < .813 or result["loss"] > CE_GUARD):
                return True
        if offset == block.steps:
            return True
        if state is not None:
            # The opening must replay as a whole to preserve the row quotas.
            if stopping and offset < gather_until:
                return False
            if stopping or offset == block.steps // 2:
                checkpoint(cursor, model, average, mask, optimizer)
                if stopping:
                    return False
            continue
        # A compensated fade must finish before saving. A hard interruption
        # replays from the previous complete cursor, never from half a transfer.
        safe_stop = stopping and (not gathering or within == GATHER) and (not continued or not mask.pending)
        # A short attempt can be replayed from its committed parent and
        # calibration. Persist longer ramps, every graceful stop and the
        # original pilot protocol. Never publish a recovery cursor alone.
        ramp_snapshot = offset == block.ramp and (
            not continued or block.cuts >= EXECUTION_SETTINGS["ramp_snapshot_min_cuts"])
        recovery_snapshot = offset == 1 and block.mode == "recover" and not continued
        if safe_stop or ramp_snapshot or recovery_snapshot:
            if time.time() < FREEZE:
                checkpoint(cursor, model, average, mask, optimizer)
            if safe_stop:
                return False


def enable_continuation(cursor):
    """Keep the original pilot and checkpoint identity while recording the new recipe separately."""
    if "pilot" not in cursor["best"] or cursor["stage"]["mode"] in ("pilot", "control"):
        return
    path = ROOT / f"{POLICY}.json"
    if path.exists() and read(path) != CONTINUATION:
        raise ValueError("Unrecognized continuation recipe")
    execution_path = ROOT / f"{EXECUTION}.json"
    if execution_path.exists():
        if read(execution_path) != EXECUTION_SETTINGS:
            raise ValueError("Changed hybrid execution settings")
    else:
        record(execution_path, EXECUTION_SETTINGS)
    if cursor.get("execution_sha256", EXECUTION_SHA) != EXECUTION_SHA:
        raise ValueError("Incompatible execution revision")
    cursor.update(execution=EXECUTION, execution_sha256=EXECUTION_SHA)
    if "controller" in cursor:
        if cursor.get("policy_sha256") != POLICY_SHA or not path.exists():
            raise ValueError("Changed continuation recipe")
        Controller(**cursor["controller"])
        return
    record(path, CONTINUATION)
    controller = Controller()
    cursor.update(controller=controller.as_dict(), policy_sha256=POLICY_SHA)
    block = Block(**cursor["stage"])
    if block.mode == "prune" and block.count * block.cuts > 2 * MIN_CUT:
        # Retire an unconfirmed 500k opening on first upgrade only.
        switch(cursor, controller.cut(parent(cursor)["live_weights"]))
    save_cursor(cursor)
    event(cursor, "upgrade", policy=POLICY, source_step=parent(cursor)["step"], schedule=cursor["stage"])


def enable_trajectory(cursor, options):
    """Migrate once at the last accepted EMA, retaining all legacy freeze receipts."""
    path = ROOT / f"{trajectory.REVISION}.json"
    if "trajectory" in cursor:
        if "ce" in cursor["trajectory"]:
            validate_ce_cursor(cursor)
            return
        if (cursor.get("execution_sha256") != trajectory.SHA or cursor.get("policy_sha256") != POLICY_SHA
                or read(path) != trajectory.RECIPE):
            raise ValueError("Unrecognized trajectory settings")
        # Early migrations retained the historical label with the new recipe digest.
        cursor["execution"] = trajectory.REVISION
        # A microbatch or forward-path change invalidates both sides of a comparison.
        if cursor["runtime"] == options or "anchor" not in cursor["trajectory"]:
            return
    elif "controller" not in cursor or "frontier" not in cursor["best"]:
        return
    if path.exists() and read(path) != trajectory.RECIPE:
        raise ValueError("Changed protected trajectory settings")
    if not path.exists():
        record(path, trajectory.RECIPE)
    source = parent(cursor)
    if digest(Path(source["checkpoint"]) / "model.pt") != source["model_sha256"]:
        raise ValueError("Invalid trajectory source")
    now = time.time()
    if "trajectory" not in cursor:
        record(ROOT / "before_trajectory.json", cursor)
    cursor.pop("controller", None)
    cursor.update(trajectory=trajectory.new_state(now, source), execution=trajectory.REVISION,
                  execution_sha256=trajectory.SHA, runtime=options)
    switch(cursor, Block("control", trajectory.STEPS))
    save_cursor(cursor)
    event(cursor, "trajectory_start", source_step=source["step"], source_sha256=source["model_sha256"],
          live_weights=source["live_weights"], revision_sha256=trajectory.SHA)


def validate_ce_cursor(cursor):
    state = cursor["trajectory"]
    ce = state["ce"]
    best = cursor["best"]["frontier"]
    if (cursor["execution"] != trajectory.CE_REVISION or cursor["execution_sha256"] != trajectory.CE_SHA
            or cursor["policy_sha256"] != POLICY_SHA or "anchor" in state or "reference" in state
            or read(ROOT / f"{trajectory.CE_REVISION}.json") != trajectory.CE_RECIPE
            or state["net"] - ce["initial_net"] != ce["initial_live"] - best["live_weights"]
            or sum(r["gain"] for r in ce["timeline"]) != state["net"] - ce["initial_net"]
            or parent(cursor)["live_weights"] != best["live_weights"]):
        raise ValueError("Invalid CE policy, parent or cumulative credit")
    trail = ce["trail"]
    if trail:
        source = parent(cursor)
        recovery.validate_chain(trail, source["step"], source["live_weights"], source["model_sha256"],
                                stage2_cap, provisional=True)
        expected = recovery.REPAIR if len(trail) == 1 else trajectory.protected_block(stage_live(cursor), 1)
        if ("slot" not in cursor or cursor["data_start"] != trail[-1]["step"]
                or cursor["stage"] != expected.as_dict()
                or not cursor["offset"] and cursor["resume_sha256"] != trail[-1]["snapshot_sha256"]):
            raise ValueError("Incomplete CE continuation checkpoint")
    elif cursor["stage"]["mode"] == "recover":
        raise ValueError("Missing recovery history")


def enable_ce(cursor):
    """Keep the live mask and Adam. A partial selection or matched comparison finishes under v1."""
    state = cursor.get("trajectory")
    block = Block(**cursor["stage"])
    if (not state or "ce" in state or "anchor" in state or "reference" in state
            or block.mode not in ("prune", "refresh") or cursor["window"]
            or cursor["offset"] and cursor["offset"] < block.ramp):
        return
    if cursor["execution_sha256"] != trajectory.SHA or cursor["policy_sha256"] != POLICY_SHA:
        raise ValueError("Unexpected trajectory migration source")
    source = parent(cursor)
    if digest(Path(source["checkpoint"]) / "model.pt") != source["model_sha256"]:
        raise ValueError("Changed CE migration parent")
    path = ROOT / f"{trajectory.CE_REVISION}.json"
    if path.exists() and read(path) != trajectory.CE_RECIPE:
        raise ValueError("CE recipe changed")
    if not path.exists():
        record(path, trajectory.CE_RECIPE)
    record(ROOT / "before_ce_recovery.json", cursor)
    now = time.time()
    start = now
    if cursor["offset"]:
        with (ROOT / "metrics.jsonl").open() as events:
            for line in events:
                if line.endswith("\n"):
                    row = json.loads(line)
                    if row["kind"] == "transition" and row["step"] == cursor["data_start"]:
                        start = row["t"]
    recovery.initialize(state, cursor["best"]["frontier"], now, start)
    reserve = {}
    pair = ROOT / "trajectory_pair.json"
    if pair.exists():
        prior = read(pair)
        if prior["action"] == "accept":
            paired_step = prior["window"][-1]["step"]
            for meta in MODELS.glob("slot_*/meta.json"):
                if read(meta)["step"] == paired_step:
                    reserve[meta.parent.name] = 1
    reserve[Path(cursor["best"]["frontier"]["checkpoint"]).name] = 2
    state["ce"]["reserve"] = reserve
    state["ce"]["warning"] = recovery.warning(source)
    cursor.update(execution=trajectory.CE_REVISION, execution_sha256=trajectory.CE_SHA)
    validate_ce_cursor(cursor)
    save_cursor(cursor)
    event(cursor, "ce_start", source_step=source["step"], live_weights=stage_live(cursor)
          - sum(c["requested"] for c in cursor["cuts"]), imported_fades=len(cursor["cuts"]),
          warning=state["ce"]["warning"], revision_sha256=trajectory.CE_SHA)


def save_top1_only(cursor, grade, average, node):
    """Keep an experimental export outside the confirmed slots and the freeze selector."""
    if not ce_only(grade) or node["live_weights"] >= parent(cursor)["live_weights"]:
        return
    previous = cursor.get("top1_only")
    row = dict(step=node["step"], live_weights=node["live_weights"], compression=TOTAL / node["live_weights"],
               window=node["window"], holdout=node["window"][-1], experiment=EXPERIMENT,
               execution=trajectory.CE_REVISION, execution_sha256=trajectory.CE_SHA,
               stages=[*cursor["trajectory"]["ce"]["trail"], node], provisional=True, **grade)

    def rank(r):
        return (-r["live_weights"], r["min_top1"], -r["max_ce"], -r["mean_ce"])

    if previous and rank(row) <= rank(previous):
        return
    if live_count(prunable(average)) != row["live_weights"]:
        raise ValueError("Incorrect provisional EMA count")
    slot = 1 - previous["slot"] if previous else 0
    # Do not let an optional model export take the reserve for a mandatory checkpoint.
    try:
        headroom("/mnt/d", 3_900_000_000)
    except OSError:
        event(cursor, "provisional_metrics_only", reason="disk_reserve", measurements=row)
        return
    row["slot"] = slot
    cursor["top1_only"] = export_model(MODELS / "top1_only", average, row, slot=slot)


def finish_ce(cursor, model, average, mask, optimizer):
    state = cursor["trajectory"]
    ce = state["ce"]
    source = parent(cursor)
    old_slot = cursor.get("slot", 1)
    scores = cursor.pop("_scores", None)
    node = recovery.stage(cursor, source, mask.live, time.time())
    if "abort" in cursor:
        grade = {"passed": False, "reason": cursor["abort"]}
    else:
        grade = recovery.measure(node)
        if grade["passed"]:
            publish(cursor, grade, average, mask.live, node=node, scores=scores)
        else:
            save_top1_only(cursor, grade, average, node)
    if time.time() >= FREEZE:
        return mask
    action, upcoming = recovery.plan(state, node, grade, cursor["best"]["frontier"], time.time())
    event(cursor, "decision", source_step=source["step"], action=action, live_weights=mask.live,
          upcoming=upcoming.as_dict(), measured_peak_lr=node["peak_lr"], measured_allocation=node["allocation"],
          provisional=ce_only(grade), **grade)
    switch(cursor, upcoming)
    carry = action in ("recover", "continue_once") or (
        action == "accept" and parent(cursor)["step"] == cursor["step"])
    ce["warning"] = recovery.warning({**node, **grade} if ce["trail"] else parent(cursor))
    if carry:
        cursor["slot"] = old_slot
        checkpoint(cursor, model, average, mask, optimizer)
    else:
        save_cursor(cursor)
        mask = start_from_best(cursor, model, average, optimizer)
    event(cursor, "transition", live_weights=mask.live, source_step=parent(cursor)["step"],
          carry_adam=carry, net=state["net"], seconds_since_gain=time.time() - state["last_gain"],
          intermediate_steps=[x["step"] for x in ce["trail"]], warning=ce["warning"],
          ranking_enabled=ce["ranking"], disabled_reason=ce["disabled_reason"])
    return mask


def finish_trajectory(cursor, model, average, mask, optimizer):
    """Qualify the complete window, then commit a replayable transition."""
    state = cursor["trajectory"]
    if "ce" in state:
        return finish_ce(cursor, model, average, mask, optimizer)
    block = Block(**cursor["stage"])
    source = parent(cursor)
    old_slot = cursor.get("slot", 1)
    if "abort" in cursor:
        grade = {"passed": False, "reason": cursor["abort"]}
    else:
        grade = trajectory.grade(cursor["window"], mask.live, source["live_weights"], state.get("reference"))
    if grade["passed"]:
        publish(cursor, grade, average, mask.live)
    if time.time() >= FREEZE:
        return mask
    if block.mode == "control" and "abort" in cursor:
        # No valid paired baseline exists. Never start a paired cut without one.
        state.update(peak=trajectory.RECIPE["refresh_lr"], allocation=1)
        action, upcoming = "rollback", Block("refresh", trajectory.STEPS)
    else:
        action, upcoming = trajectory.plan(state, block, grade, mask.live, source["live_weights"], time.time())
    event(cursor, "decision", action=action, source_step=source["step"], live_weights=mask.live,
          upcoming=upcoming.as_dict(), **grade)
    if action == "control":
        state.update(reference=cursor["window"], control_passed=grade["passed"],
                     control_start=cursor["data_start"], control_batches=cursor["batch_digests"])
    elif "anchor" in state:
        result = {"source_step": source["step"], "source_sha256": source["model_sha256"],
                  "control": state.get("reference", []), "window": cursor["window"], "grade": grade,
                  "control_passed": state.get("control_passed", False), "action": action,
                  "control_batches": state.get("control_batches"), "batch_digests": cursor.get("batch_digests"),
                  "cuts": cursor["cuts"], "runtime": cursor["runtime"], "sha256": trajectory.SHA}
        record(ROOT / "trajectory_pair.json", result)
        for key in ("anchor", "control_start", "reference", "control_batches", "control_passed"):
            state.pop(key, None)
    if time.time() >= POLISH_AT:
        upcoming = Block("polish", trajectory.STEPS)
        state.update(peak=trajectory.RECIPE["refresh_lr"])
        state.pop("anchor", None)
        state.pop("reference", None)
    switch(cursor, upcoming)
    if action == "control" and upcoming.mode == "prune":
        cursor["data_start"] = state["control_start"]
    carry = upcoming.mode == "recover" or action == "accept" and parent(cursor)["step"] == cursor["step"]
    if carry:
        # Commit new stage and the exact optimizer, raw parameters and EMA in
        # the inactive slot before advancing the authoritative WSL cursor.
        cursor["slot"] = old_slot
        checkpoint(cursor, model, average, mask, optimizer)
    else:
        save_cursor(cursor)
        mask = start_from_best(cursor, model, average, optimizer)
    event(cursor, "transition", live_weights=mask.live, source_step=parent(cursor)["step"],
          carry_adam=carry, net=state["net"], seconds_since_gain=time.time() - state["last_gain"])
    return mask


def run(cursor, micro, eager):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 5070 Ti":
        raise RuntimeError("The single reserved 5070 Ti must be visible")
    stopping = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.append(True))
    SNAPS.mkdir(parents=True, exist_ok=True)
    options = {"micro": micro, "eager": eager}
    if cursor.get("runtime", options) != options and cursor["stage"]["mode"] in ("pilot", "control"):
        switch(cursor, Block("control", PILOT_STEPS))
    if "trajectory" not in cursor:
        enable_continuation(cursor)
    enable_trajectory(cursor, options)
    cursor.update(started_at=cursor["started_at"] or time.time(), runtime=options)
    save_cursor(cursor)
    event(cursor, "loading", experiment=EXPERIMENT, source_step=parent(cursor)["step"], **options)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    autotune_headroom()
    model, average = network(True), network(False)
    optimizer = torch.optim.AdamW(param_groups(model, SETTINGS["peak_lr"], SETTINGS["weight_decay"]),
                                  betas=tuple(SETTINGS["betas"]), fused=True)
    if "slot" in cursor:
        mask = restore(SNAPS, cursor, model, average, optimizer)
    else:
        mask = start_from_best(cursor, model, average, optimizer)
    enable_ce(cursor)
    data = MemmapImages("data/imagenet", "holdout", drop_cache=True)
    audited = read(ROOT / "audit.json")["runtime"] == holdout_cuda_runtime(torch.cuda.get_device_name(0))
    event(cursor, "restored", live_weights=mask.live, audited=audited)
    if not cursor.get("baseline_checked"):
        probe = holdout(average, data, cursor, mask.live, audited)
        reference = read(ROOT / "baseline.json")["holdout"]
        if probe["top1"] != reference["top1"] or abs(probe["loss"] - reference["loss"]) > 1e-6:
            raise ValueError("C450 holdout did not reproduce")
        cursor["baseline_checked"] = True
        save_cursor(cursor)
    forward = model if eager else torch.compile(model)
    while time.time() < FREEZE:
        # A new recovery inherits its state in memory. Save an initialized
        # optimizer and a nonzero offset if a stop arrives at this boundary.
        starting_recovery = cursor["stage"]["mode"] == "recover" and not cursor["offset"]
        if stopping and not starting_recovery:
            break
        if "controller" not in cursor and "trajectory" not in cursor:
            enable_continuation(cursor)
        block = Block(**cursor["stage"])
        if not train_block(cursor, block, model, average, optimizer, mask, forward, data, audited, stopping):
            break
        if time.time() >= FREEZE:
            break
        if "trajectory" in cursor:
            mask = finish_trajectory(cursor, model, average, mask, optimizer)
            if time.time() < FREEZE:
                enable_ce(cursor)
            continue
        source_live = parent(cursor)["live_weights"]
        if "controller" in cursor:
            controller = Controller(**cursor["controller"])
            if not cursor["window"] and cursor["closed"] and not cursor["cuts"]:
                grade = {"passed": False, "reason": "empty_pool"}
            else:
                grade = continued_grade(cursor["window"], mask.live)
            action, upcoming = controller.next(block, grade, mask.live, source_live)
            cursor["controller"] = controller.as_dict()
        else:
            grade = assess(cursor["window"], mask.live, cursor["control"] if block.mode == "pilot" else None)
            action, upcoming = decide(block, grade, mask.live, source_live)
        event(cursor, "decision", live_weights=mask.live, action=action, controller=cursor.get("controller"),
              upcoming=upcoming.as_dict(), **grade)
        if action == "control":
            cursor.update(control=cursor["window"], control_start=cursor["data_start"])
        if action == "accept":
            publish(cursor, grade, average, mask.live)
            if time.time() >= FREEZE:
                break
        if time.time() >= POLISH_AT:
            upcoming = Block("polish", 2000)
        switch(cursor, upcoming)
        if upcoming.mode == "recover":
            if "controller" in cursor:
                # The raw parameters, EMA and Adam moments still match the
                # exact mask. A fresh warmup here damaged both evening retries.
                cursor["recovery_lr"] = min(RECOVERY_LR_CAP, optimizer.param_groups[0]["lr"])
            else:
                model.load_state_dict(average.state_dict())
                optimizer.state.clear()
        else:
            save_cursor(cursor)
            if action == "accept" and parent(cursor)["step"] == cursor["step"]:
                # The verified export is exactly this EMA. Avoid hashing and
                # reading it back from Windows between consecutive blocks.
                model.load_state_dict(average.state_dict())
                optimizer.state.clear()
            else:
                mask = start_from_best(cursor, model, average, optimizer)
        event(cursor, "transition", live_weights=mask.live, source_step=parent(cursor)["step"],
              schedule=upcoming.as_dict())
    event(cursor, "stopped" if stopping else "deadline", live_weights=mask.live)


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(status(time.time()), indent=2))
    elif time.time() < FREEZE:
        cursor = prepare()
        if args.prepare:
            print(json.dumps(cursor, indent=2))
            return
        runtime = ROOT / "runtime.json"
        options = read(runtime) if runtime.exists() else {"micro": BATCH, "eager": False}
        try:
            run(cursor, **options)
        except torch.cuda.OutOfMemoryError:
            if not options["eager"]:
                options["eager"] = True
            elif options["micro"] > 16:
                options["micro"] //= 2
            record(runtime, options)
            raise


if __name__ == "__main__":
    main()
