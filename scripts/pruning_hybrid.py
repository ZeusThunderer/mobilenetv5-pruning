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
    group_probe,
)
from sparsify.pruning.lamp import LampMask, calibrate, live_count
from sparsify.train.evaluate import (
    AUDITED_RMSNORM_PATH,
    DETERMINISTIC_HOLDOUT,
    autotune_headroom,
    evaluate_deterministic_holdout,
    holdout_cuda_runtime,
)
from sparsify.train.hybrid import (
    BASE_SHA,
    CE_GUARD,
    PILOT_STEPS,
    START,
    Block,
    assess,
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
    line = json.dumps(row, allow_nan=False)
    print(line, flush=True)
    with (ROOT / "metrics.jsonl").open("a") as out:
        out.write(line + "\n")
    record(ROOT / "status.json", row)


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
            "confirmed_net_from_c450": net, "confirmed_per_hour": net / hours if hours > 0 else None,
            "required_per_hour_to_20x": max(0, best["live_weights"] - TOTAL // 20) / left if left > 0 else None,
            "strict_step": cursor["best"].get("strict", {}).get("step", START),
            "best": {k: best[k] for k in ("checkpoint", "compression", "live_weights", "holdout")},
            "freeze": FREEZE, "gpu_deadline": DEADLINE}


def parent(cursor):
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
    loader = training_batches(cursor["data_start"] + 4000, 0)
    batches = ((x.cuda().float().div_(255).contiguous(memory_format=torch.channels_last), y.cuda())
               for x, y in loader)
    scales = calibrate(average, itertools.islice(batches, SETTINGS["calibration_images"] // BATCH), gradients=False)
    if not (ROOT / "sensitivity.json").exists():
        pair = list(itertools.islice(batches, 2))
        probe = group_probe(average, *(torch.cat(z) for z in zip(*pair, strict=True)), scales)
        record(ROOT / "sensitivity.json", probe)
        event(cursor, "sensitivity", **probe)
    save_tensors(path, scales)
    cursor["activation_sha256"] = digest(path)
    record(ROOT / "cursor.json", cursor)
    return scales


@torch.no_grad()
def holdout(model, data, cursor, live, audited):
    start = time.monotonic()
    result = evaluate_deterministic_holdout(model, data.batches(128, "cuda:0"), rmsnorm_bypass=audited)
    if result["n"] != 10000:
        raise ValueError("Incomplete holdout")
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


def checkpoint(cursor, model, average, mask, optimizer):
    path = SNAPS / f"resume-{1 - cursor.get('slot', 1)}.pt"
    headroom("/mnt/d", max(0, 2_650_000_000 - (path.stat().st_size if path.exists() else 0)))
    snapshot(SNAPS, cursor, model, average, mask, optimizer)
    save_cursor(cursor)
    event(cursor, "checkpoint", live_weights=mask.live, slot=cursor["slot"])


def free_slot(best):
    used = {Path(v["checkpoint"]) for v in best.values()}
    return next(i for i in range(6) if MODELS / f"slot_{i}" not in used)


def publish(cursor, grade, average, live):
    if live_count(prunable(average)) != live:
        raise ValueError("Incorrect physical EMA count")
    row = dict(step=cursor["step"], live_weights=live, compression=TOTAL / live,
               holdout=cursor["window"][-1], window=cursor["window"], experiment=EXPERIMENT,
               schedule=cursor["stage"], parent_step=parent(cursor)["step"],
               parent_live=parent(cursor)["live_weights"], cuts=cursor["cuts"], **grade)
    if cursor["stage"]["mode"] == "pilot":
        row["control"] = cursor["control"]
    if retain(cursor["best"], row) == cursor["best"]:
        return
    headroom("/mnt/d", 1_250_000_000)
    row = export_model(MODELS, average, row, slot=free_slot(cursor["best"]))
    row["accepted_at"] = time.time()
    if row["accepted_at"] < FREEZE:
        cursor["best"] = retain(cursor["best"], row)


def switch(cursor, block):
    cursor.update(stage=block.as_dict(), offset=0, window=[], closed=False,
                  data_start=cursor["control_start"] if block.mode == "pilot" else cursor["step"])
    cursor.pop("activation_sha256", None)
    cursor.pop("resume_sha256", None)
    if block.mode != "recover":
        cursor["cuts"] = []
        cursor.pop("slot", None)
    if block.mode != "pilot":
        cursor.pop("control", None)
        cursor.pop("control_start", None)


def check_resume(cursor, mask, block):
    offset = cursor["offset"]
    if not 0 <= offset < block.steps or mask.total != TOTAL:
        raise ValueError("Invalid hybrid resume point")
    if not cursor["closed"] and offset < block.ramp and 0 < offset % PERIOD < GATHER:
        raise ValueError("Partial gradient history was not saved")
    pending = sum(map(len, mask.pending.values()))
    expected = block.count if not cursor["closed"] and offset < block.ramp and offset % PERIOD >= GATHER else 0
    spent = sum(row["requested"] for row in cursor["cuts"])
    if pending != expected or mask.live - pending != parent(cursor)["live_weights"] - spent:
        raise ValueError("Stored dose and physical mask disagree")


def train_block(cursor, block, model, average, optimizer, mask, forward, data, audited, stopping):
    check_resume(cursor, mask, block)
    active = not cursor["closed"] and cursor["offset"] < block.ramp
    scales = activation_scales(cursor, average) if active else None
    window = SignedWindow(mask) if active else None
    batches = training_batches(cursor["data_start"] + cursor["offset"], 8)
    averaged = dict(average.named_parameters())
    params = list(model.parameters())
    accum, count, start = 0., 0, time.monotonic()
    for offset in range(cursor["offset"] + 1, block.steps + 1):
        if time.time() >= FREEZE:
            return False
        within = (offset - 1) % PERIOD + 1
        gathering = not cursor["closed"] and offset <= block.ramp and within <= GATHER
        batch = next(batches)
        seed_step(SEED, cursor["data_start"] + offset)
        metrics = train_update(forward, None, model, mask, optimizer, batch, block.lr(offset), 0.,
                               cursor["runtime"]["micro"], collect=window if gathering else None)
        cursor.update(step=cursor["step"] + 1, offset=offset)
        if gathering and within == GATHER:
            info = window.select(mask, optimizer, scales, block.count, conservative=bool(block.attempt))
            if "signed_sum" in info:
                cursor["cuts"].append(info)
            else:
                cursor["closed"] = True
            event(cursor, "selection", live_weights=mask.live, **info)
        elif mask.pending:
            before = mask.live
            mask.fade(PERIOD - within + 1, averaged)
            if not mask.pending:
                event(cursor, "prune", live_weights=mask.live, removed=before - mask.live)
        if offset % SETTINGS["ema_every"] == 0:
            with torch.no_grad():
                torch._foreach_lerp_(list(averaged.values()), params, 1 - SETTINGS["ema_decay"])
        accum, count = accum + metrics, count + 1
        if offset in (1, 10) or offset % 50 == 0:
            event(cursor, "train", live_weights=mask.live, lr=block.lr(offset), loss=float(accum[0] / count),
                  img_s=count * BATCH / (time.monotonic() - start),
                  peak_gb=torch.cuda.max_memory_allocated() / 1e9)
            accum, count, start = 0., 0, time.monotonic()
        if block.evaluate(offset):
            if mask.pending or live_count(mask.items) != mask.live:
                raise ValueError("Unsettled holdout mask")
            cursor["window"].append(holdout(average, data, cursor, mask.live, audited))
        if offset == block.steps:
            return True
        safe_stop = stopping and (not gathering or within == GATHER)
        if safe_stop or offset == block.ramp or offset == 1 and block.mode == "recover":
            if time.time() < FREEZE:
                checkpoint(cursor, model, average, mask, optimizer)
            if safe_stop:
                return False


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
    cursor.update(started_at=cursor["started_at"] or time.time(), runtime=options)
    save_cursor(cursor)
    event(cursor, "loading", experiment=EXPERIMENT, **options)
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
    while not stopping and time.time() < FREEZE:
        block = Block(**cursor["stage"])
        if not train_block(cursor, block, model, average, optimizer, mask, forward, data, audited, stopping):
            break
        if time.time() >= FREEZE:
            break
        grade = assess(cursor["window"], mask.live, cursor["control"] if block.mode == "pilot" else None)
        action, upcoming = decide(block, grade, mask.live, parent(cursor)["live_weights"])
        event(cursor, "decision", live_weights=mask.live, action=action, **grade)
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
            model.load_state_dict(average.state_dict())
            optimizer.state.clear()
        else:
            save_cursor(cursor)
            mask = start_from_best(cursor, model, average, optimizer)
        event(cursor, "transition", live_weights=mask.live, schedule=upcoming.as_dict())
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
