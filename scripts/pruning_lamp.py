"""One lock-protected 5070 Ti worker for the independent C429 LAMP + KD run."""
import argparse
import hashlib
import json
import os
import signal
import time
from pathlib import Path

import torch

from sparsify.data.loaders import train_loader
from sparsify.data.memmap import MemmapImages
from sparsify.data.seeding import seed_step
from sparsify.data.transforms import AugCfg
from sparsify.models.mnv5 import build_model
from sparsify.models.params import param_groups, prunable
from sparsify.oscache import drop_page_cache
from sparsify.pruning.lamp import LampMask, calibrate, live_count
from sparsify.train.evaluate import (
    AUDITED_RMSNORM_PATH,
    DETERMINISTIC_HOLDOUT,
    autotune_headroom,
    evaluate_deterministic_holdout,
    holdout_cuda_runtime,
)
from sparsify.train.lamp import (
    ANCHOR,
    BATCH,
    DEADLINE,
    FREEZE,
    INTERVAL,
    MATCH,
    MILESTONES,
    POLISH_AT,
    START_STEP,
    TOTAL,
    Stage,
    decision,
    distillation_loss,
    linear_stage,
    next_stage,
    qualify,
    rank,
    repair_stage,
    retain,
    retry_after_miss,
    strong_window,
    unsafe_probe,
)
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

ROOT = Path("runs/lamp_kd_v2")
SIGNED = Path("/mnt/d/efficient-nn-runs/week_moving_production")
MODELS = SIGNED.parent / "lamp_kd" / "ckpt"
ANCHOR_FILE = Path("runs/lamp_kd/inputs/c429.pt")
TEACHER_FILE = Path("runs/ft_long/ckpt/step_00150000_prune_start/model.pt")
SEED = 17
SETTINGS = {
    "version": 2, "teacher_step": 150_000, "start_step": START_STEP, "seed": SEED,
    "anchor_sha256": "6a9b5a53eb63a9813360c55f1d302f4086f67c2ec53facced43ba19de5bba21a",
    "teacher_sha256": "44680117e3e605bd530dfffd8a8f14a41d3171724f3ab25596d3b1ea0b649b52",
    "method": "activation_lamp_kd", "temperature": 3., "alpha": .35, "recovery_alpha": .15,
    "batch_size": BATCH, "prunable": TOTAL, "anchor": ANCHOR, "targets": list(MILESTONES),
    "protected": ["stem", "dw", "spatial", "row_max"], "ema_decay": .95, "ema_every": 20,
    "fade_steps": INTERVAL, "calibration_start": START_STEP + 4, "calibration_images": 256,
    "polish_at": POLISH_AT, "freeze": FREEZE, "deadline": DEADLINE, "eval_split": "holdout",
    "aug": {"img_size": 224, "eval_crop_pct": 1.0},
}
EXPERIMENT = hashlib.sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()
POLICY = "fixed_tail_v2"


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    ANCHOR_FILE.parent.mkdir(exist_ok=True, parents=True)
    config = ROOT / "config.json"
    if config.exists() and read(config) != SETTINGS:
        raise ValueError("A different recipe already owns this run")
    if not config.exists():
        anchor, match = (read(SIGNED / f"cycle_{i}/accepted.json") for i in (429, 450))
        if (anchor["live_weights"], anchor["step"], match["live_weights"], match["holdout"]["top1"]) != (
                ANCHOR, START_STEP, MATCH, .8231):
            raise ValueError("Wrong baseline receipts")
        if not ANCHOR_FILE.exists():
            import shutil

            headroom("/mnt/c", 1_200_000_000)
            pending = ANCHOR_FILE.with_suffix(".partial")
            shutil.copyfile(Path(anchor["checkpoint"]) / "model.pt", pending)
            if digest(pending) != SETTINGS["anchor_sha256"]:
                raise ValueError("Wrong C429 model")
            pending.replace(ANCHOR_FILE)
        audit = read(SIGNED / ".holdout-evaluation.json")
        if audit["implementation"] != AUDITED_RMSNORM_PATH:
            raise ValueError("Unrecognized holdout implementation")
        record(ROOT / "audit.json", audit)
        record(ROOT / "baseline.json", {"anchor": anchor, "match": match})
        record(config, SETTINGS)
    if digest(ANCHOR_FILE) != SETTINGS["anchor_sha256"] or digest(TEACHER_FILE) != SETTINGS["teacher_sha256"]:
        raise ValueError("Input model digest mismatch")
    if not (ROOT / "cursor.json").exists():
        record(ROOT / "cursor.json", {"experiment": EXPERIMENT, "step": START_STEP, "offset": 0,
               "stage": linear_stage(ANCHOR).as_dict(), "best": {}, "window": [], "started_at": None})
    cursor = read(ROOT / "cursor.json")
    if cursor["experiment"] != EXPERIMENT:
        raise ValueError("Another run owns this cursor")
    return cursor


def event(cursor, kind, **values):
    row = dict(kind=kind, t=time.time(), pid=os.getpid(), step=cursor["step"], offset=cursor["offset"],
               stage=cursor["stage"]["mode"], target=cursor["stage"]["target"], **values)
    line = json.dumps(row, allow_nan=False)
    print(line, flush=True)
    with (ROOT / "metrics.jsonl").open("a") as out:
        out.write(line + "\n")
    record(ROOT / "status.json", row)


def load_model(model, path):
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu", mmap=True))


def network(training):
    with torch.device("meta"):
        model = build_model(pretrained=False, drop_rate=.2 if training else 0., grad_checkpointing=training)
    return model.to_empty(device="cuda:0").to(memory_format=torch.channels_last).train(training).requires_grad_(training)


def training_batches(step, workers):
    aug = AugCfg(scale=(.5, 1.), auto_augment="rand-m3-inc1-mstd1.0", re_prob=0, mixup=0, smoothing=0)
    loader, sampler = train_loader("data/imagenet", aug, BATCH, SEED, workers, split="train", pin_memory=False)
    if sampler.n != 1_271_167:
        raise ValueError("Unexpected ImageNet training split")
    per_epoch = sampler.n // BATCH
    epoch, offset = divmod(step, per_epoch)
    while True:
        sampler.set_position(epoch, offset * BATCH)
        yield from loader
        epoch, offset = epoch + 1, 0


def activation_scales(model, cursor):
    """Keep calibration separate from augmentation and the live stream position."""
    import itertools

    path = ROOT / "activation.pt"
    if "activation_sha256" not in cursor:
        if cursor["step"] != START_STEP:
            raise ValueError("Missing calibration from C429")
        loader = training_batches(SETTINGS["calibration_start"], 4)
        batches = ((x.cuda().float().div_(255).contiguous(memory_format=torch.channels_last), y.cuda())
                   for x, y in itertools.islice(loader, SETTINGS["calibration_images"] // BATCH))
        scales = calibrate(model, batches, gradients=False)
        save_tensors(path, scales)
        cursor["activation_sha256"] = digest(path)
        record(ROOT / "cursor.json", cursor)
    if digest(path) != cursor["activation_sha256"]:
        raise ValueError("Unexpected C429 activation statistics")
    return torch.load(path, map_location="cuda:0", weights_only=True)


@torch.no_grad()
def holdout(model, data, cursor, live, audited):
    start = time.monotonic()
    result = evaluate_deterministic_holdout(model, data.batches(128, "cuda:0"), rmsnorm_bypass=audited)
    if result["n"] != 10000:
        raise ValueError("Incomplete holdout")
    result.update(step=cursor["step"], live_weights=live, evaluator=DETERMINISTIC_HOLDOUT,
                  sec=time.monotonic() - start, forward_path=AUDITED_RMSNORM_PATH if audited else "standard")
    event(cursor, "holdout", **{k: v for k, v in result.items() if k != "step"})
    return result


def best_live(cursor):
    return cursor["best"].get("81.30", {}).get("live_weights", ANCHOR)


def status(now):
    """Read the actual worker and the confirmed cursor separately, without taking the GPU."""
    cursor = read(ROOT / "cursor.json")
    latest = read(ROOT / "status.json")
    pid = latest["pid"]
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        worker = any(part.endswith(b"/pruning_lamp.py") for part in command) and b"--status" not in command
    except OSError:
        worker = False
    confirmed = cursor["best"].get("81.30")
    signed = read(ROOT / "baseline.json")["match"]
    champion = confirmed if confirmed and confirmed["live_weights"] <= signed["live_weights"] else signed
    pilot = ROOT.parent / "lamp_kd/cursor.json"
    started = (read(pilot).get("started_at") if pilot.exists() else None) or cursor["started_at"]
    elapsed = max(0., min(now, FREEZE) - started) / 3600 if started else 0
    remaining = max(0., POLISH_AT - now) / 3600
    net = ANCHOR - best_live(cursor)
    needed = max(0, best_live(cursor) - TOTAL // 20)
    last_eval = None
    with (ROOT / "metrics.jsonl").open() as events:
        for line in events:
            if line.endswith("\n") and '"kind": "holdout"' in line:
                last_eval = json.loads(line)
    return {"worker_pid_matches": worker, "last_event_age_s": round(now - latest["t"], 1), "event": latest,
            "resume_step": cursor["step"], "last_holdout": last_eval, "confirmed_lamp": confirmed is not None,
            "confirmed_net_from_c429": net, "confirmed_per_hour": net / elapsed if elapsed else None,
            "required_per_hour_to_20x": needed / remaining if remaining else None,
            "best_overall": {k: champion[k] for k in ("checkpoint", "compression", "live_weights", "holdout")},
            "freeze": FREEZE, "gpu_deadline": DEADLINE}


def start_from_best(model, average, optimizer, cursor):
    best = cursor["best"].get("81.30")
    path = Path(best["checkpoint"]) / "model.pt" if best else ANCHOR_FILE
    if best and digest(path) != best["model_sha256"]:
        raise ValueError("Invalid accepted model")
    load_model(model, path)
    average.load_state_dict(model.state_dict())
    optimizer.state.clear()
    mask = LampMask(model)
    if mask.live != best_live(cursor) or mask.total != TOTAL:
        raise ValueError("Wrong C429 or accepted physical mask")
    return mask


def switch(cursor, stage):
    cursor.update(stage=stage.as_dict(), offset=0, window=[])
    cursor.pop("early_window", None)
    cursor.pop("probe", None)
    cursor.pop("resume_sha256", None)
    if stage.mode not in ("recover", "repair"):
        cursor.pop("slot", None)


def publish(cursor, stage, result, average):
    row = dict(step=cursor["step"], live_weights=stage.target, compression=TOTAL / stage.target,
               holdout=cursor["window"][-1], window=cursor["window"], experiment=EXPERIMENT,
               schedule=stage.as_dict(), policy=POLICY, completed_steps=cursor["offset"], **result)
    old = cursor["best"].get("81.30")
    if old and rank(row) <= rank(old):
        return
    headroom("/mnt/d", 1_200_000_000)
    row = export_model(MODELS, average, row)
    row["accepted_at"] = time.time()
    if row["accepted_at"] >= FREEZE:
        return
    cursor["best"] = retain(cursor["best"], row)
    event(cursor, "qualified", live_weights=stage.target, compression=row["compression"],
          min_top1=result["min_top1"], mean_ce=result["mean_ce"], checkpoint=row["checkpoint"])


def checkpoint(cursor, model, average, mask, optimizer):
    slot = 1 - cursor.get("slot", 1)
    path = ROOT / f"resume-{slot}.pt"
    headroom("/mnt/c", max(0, 2_650_000_000 - (path.stat().st_size if path.exists() else 0)))
    snapshot(ROOT, cursor, model, average, mask, optimizer)
    previous = ROOT / f"resume-{1 - slot}.pt"
    if previous.exists():
        drop_page_cache(previous)
    event(cursor, "checkpoint", live_weights=mask.live, slot=cursor["slot"])


def assessment(cursor, stage, probe):
    """Keep the predeclared early window separate from the full tail's last three probes."""
    offset = cursor["offset"]
    if stage.early_check(offset):
        early = cursor.setdefault("early_window", [])
        early.append(probe)
        if offset == stage.ramp + 2000:
            cursor.pop("early_window")
            # A pre-upgrade checkpoint can lack the beginning of this window.
            if len(early) == 3:
                result = qualify(early, stage.target)
                finish = strong_window(result)
                event(cursor, "early_assessment", finish=finish, **result)
                if finish:
                    cursor["window"] = early
                    return result
    elif offset >= stage.steps - 500:
        cursor["window"].append(probe)
        if offset == stage.steps:
            return qualify(cursor["window"], stage.target)
    return None


def train_update(forward, teacher, model, mask, optimizer, batch, lr, alpha, micro, collect=None):
    for group in optimizer.param_groups:
        group["lr"] = lr
    x, y = batch
    x = x.to("cuda:0").float().div_(255).contiguous(memory_format=torch.channels_last)
    y = y.to("cuda:0")
    metrics = 0.
    for images, labels in zip(x.split(micro), y.split(micro), strict=True):
        if alpha:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ref = teacher(images)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = forward(images)
        if alpha:
            loss, ce, kl = distillation_loss(logits, ref, labels, alpha, SETTINGS["temperature"])
        else:
            loss = torch.nn.functional.cross_entropy(logits.float(), labels)
            ce, kl = loss.detach(), loss.new_zeros(())
        (loss * (micro / BATCH)).backward()
        metrics = metrics + torch.stack((loss.detach(), ce, kl)) * (micro / BATCH)
    if not torch.isfinite(metrics).all():
        raise FloatingPointError("Non-finite training loss")
    if collect is not None:
        collect()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    mask.project()
    return metrics


def run(cursor, micro, eager):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 5070 Ti":
        raise RuntimeError("The single reserved 5070 Ti must be visible")
    stopping = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.append(True))
    if cursor["started_at"] is None:
        cursor["started_at"] = time.time()
        record(ROOT / "cursor.json", cursor)
    event(cursor, "loading", micro=micro, eager=eager, experiment=EXPERIMENT)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    autotune_headroom()
    teacher = network(False)
    load_model(teacher, TEACHER_FILE)
    model, average = network(True), network(False)
    optimizer = torch.optim.AdamW(param_groups(model, 6e-6, .05), betas=(.9, .98), fused=True)
    if "slot" in cursor:
        mask = restore(ROOT, cursor, model, average, optimizer)
    else:
        mask = start_from_best(model, average, optimizer, cursor)
    stage = Stage(**cursor["stage"])
    if mask.total != TOTAL or mask.live != stage.live_at(cursor["offset"]):
        raise ValueError("Stored count disagrees with the schedule")
    scales = activation_scales(average, cursor)
    if cursor["offset"] % INTERVAL and cursor["offset"] < stage.ramp:
        end = cursor["offset"] + INTERVAL - cursor["offset"] % INTERVAL
        if mask.live - sum(map(len, mask.pending.values())) != stage.live_at(end):
            raise ValueError("Stored fade differs from the schedule")
    data = MemmapImages("data/imagenet", "holdout", drop_cache=True)
    audited = read(ROOT / "audit.json")["runtime"] == holdout_cuda_runtime(torch.cuda.get_device_name(0))
    event(cursor, "restored", live_weights=mask.live, audited=audited, policy=POLICY)
    if cursor["step"] == START_STEP:
        result = holdout(average, data, cursor, mask.live, audited)
        reference = read(ROOT / "baseline.json")["anchor"]["holdout"]
        if result["top1"] != reference["top1"] or abs(result["loss"] - reference["loss"]) > 1e-6:
            raise ValueError("The deterministic C429 holdout did not reproduce")
    forward = model if eager else torch.compile(model)
    batches = training_batches(cursor["step"], 8)
    averaged = dict(average.named_parameters())
    params = list(model.parameters())
    accum, count, start = 0., 0, time.monotonic()
    while not stopping and time.time() < FREEZE:
        parent_ce = cursor["best"].get("81.30", {}).get("mean_ce", 0.)
        if repair := repair_stage(stage, cursor.get("probe"), parent_ce):
            if mask.live != repair.target:
                raise ValueError("The recovery probe belongs to another mask")
            event(cursor, "pause_cuts", live_weights=mask.live, probe=cursor["probe"],
                  cancelled=sum(map(len, mask.pending.values())), schedule=repair.as_dict())
            mask.pending.clear()
            switch(cursor, repair)
            stage = repair
            cursor["repair_policy"] = {"policy": POLICY, "alpha": 0., "retry_alpha": .10,
                                       "keep_optimizer": True, "trigger_top1": .813, "trigger_ce": .700,
                                       "retry_warning_ce": max(.685, parent_ce + .010), "step": cursor["step"]}
            checkpoint(cursor, model, average, mask, optimizer)
        if time.time() >= POLISH_AT and stage.mode != "polish" and (
                cursor["offset"] < stage.ramp or stage.steps - cursor["offset"] > 3000):
            stage = next_stage(best_live(cursor), polish=True)
            switch(cursor, stage)
            record(ROOT / "cursor.json", cursor)
            mask = start_from_best(model, average, optimizer, cursor)
            event(cursor, "polish", live_weights=mask.live)
        offset = cursor["offset"] + 1
        if offset <= stage.ramp and offset % INTERVAL == 1:
            target = stage.live_at(offset + INTERVAL - 1)
            t0 = time.monotonic()
            groups = mask.cut(target, scales=scales, gradual=True)
            event(cursor, "selected", apply_at=cursor["step"] + INTERVAL, live_weights=mask.live,
                  scheduled=mask.live - target, groups=groups, sec=time.monotonic() - t0)
        batch = next(batches)
        seed_step(SEED, cursor["step"] + 1)
        alpha = stage.teacher_fraction(offset, SETTINGS)
        metrics = train_update(forward, teacher, model, mask, optimizer, batch, stage.lr(offset), alpha, micro)
        cursor.update(step=cursor["step"] + 1, offset=offset)
        if mask.pending:
            before = mask.live
            mask.fade(INTERVAL - (offset - 1) % INTERVAL, averaged)
            if not mask.pending:
                event(cursor, "prune", live_weights=mask.live, removed=before - mask.live)
        if offset % SETTINGS["ema_every"] == 0:
            with torch.no_grad():
                torch._foreach_lerp_(list(averaged.values()), params, 1 - SETTINGS["ema_decay"])
        accum, count = accum + metrics, count + 1
        if offset in (1, 10) or offset % 50 == 0 or stopping:
            loss, ce, kl = (accum / count).tolist()
            event(cursor, "train", live_weights=mask.live, lr=stage.lr(offset), alpha=alpha,
                  loss=loss, ce=ce, kl=kl, img_s=count * BATCH / (time.monotonic() - start),
                  peak_gb=torch.cuda.max_memory_allocated() / 1e9)
            accum, count, start = 0., 0, time.monotonic()
        grade = None
        if stage.evaluate_at(offset):
            if live_count(mask.items) != mask.live:
                raise ValueError("Unexpected physical student zeros")
            result = holdout(average, data, cursor, mask.live, audited)
            if offset <= stage.ramp and unsafe_probe(result, cursor.get("probe")):
                upcoming = retry_after_miss(stage, best_live(cursor))
                event(cursor, "rollback", live_weights=mask.live, reason="ramp_quality", next=upcoming.as_dict())
                switch(cursor, upcoming)
                record(ROOT / "cursor.json", cursor)
                mask = start_from_best(model, average, optimizer, cursor)
                stage = upcoming
                continue
            cursor["probe"] = result
            grade = assessment(cursor, stage, result)
        if grade is not None:
            action, upcoming = decision(stage, grade, best_live(cursor))
            event(cursor, "decision", live_weights=mask.live, action=action, **grade)
            if action == "accept":
                if live_count(prunable(average)) != stage.target:
                    raise ValueError("EMA physical mask mismatch")
                publish(cursor, stage, grade, average)
                if time.time() >= FREEZE:
                    break
            if action == "recover":
                switch(cursor, upcoming)
                model.load_state_dict(average.state_dict())
                optimizer.state.clear()
                # Persist the new fixed mask with fresh moments after the first update.
            else:
                if time.time() >= POLISH_AT:
                    upcoming = next_stage(best_live(cursor), polish=True)
                switch(cursor, upcoming)
                record(ROOT / "cursor.json", cursor)
                if cursor["best"]:
                    record(ROOT / "accepted.json", cursor["best"]["81.30"])
                mask = start_from_best(model, average, optimizer, cursor)
            stage = upcoming
            event(cursor, "transition", live_weights=mask.live, schedule=stage.as_dict())
        elif (offset == 1 and stage.mode == "recover" or offset == INTERVAL and stage.target == MATCH
              or offset % 2000 == 0 or offset == stage.steps - 500):
            checkpoint(cursor, model, average, mask, optimizer)
    if stopping and cursor["offset"] and time.time() < FREEZE:
        checkpoint(cursor, model, average, mask, optimizer)
    event(cursor, "stopped" if stopping else "deadline", live_weights=mask.live)


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Verify inputs and create the initial cursor on CPU")
    mode.add_argument("--status", action="store_true", help="Inspect live progress and confirmed calendar throughput")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(status(time.time()), indent=2))
        return
    if time.time() >= FREEZE:
        return
    cursor = prepare()
    if args.prepare:
        print(json.dumps(cursor, indent=2))
        return
    runtime = ROOT / "runtime.json"
    options = read(runtime) if runtime.exists() else {"micro": BATCH, "eager": args.eager}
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
