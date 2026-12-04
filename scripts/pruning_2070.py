"""Run advisory fixed-mask training on the RTX 2070 while production stays on the 5070 Ti."""

import argparse
import errno
import fcntl
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from pathlib import Path

from fast_pruning import record
from pruning_campaign import MIN_FREE, complete_metric_lines

from sparsify.oscache import drop_page_cache
from sparsify.train.config import load, to_dict

BATCH_SIZE = 64
MICROBATCHES = (16, 8, 4)
DEFAULT_LR = 7.5e-6
SMALL_LR = 3.75e-6
BENCHMARK_SECONDS = 30 * 60
MIN_SPEED_SAMPLES = 3
SLOWDOWN_LIMIT = 0.05
SAMPLE_SECONDS = 30
RECENT_SECONDS = 180
PRIMARY_STALL_SECONDS = 120
LOCK = Path("runs/.pruning_2070.lock")
CHECKPOINT_FILES = ("meta.json", "model.pt", "optimizer.pt", "scheduler.pt", "halt.pt")


class PrimaryStalled(RuntimeError):
    """The primary campaign stopped reporting during side-worker preparation."""


@contextmanager
def worker_lock(path=LOCK):
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("An RTX 2070 worker is already active") from exc
        yield file


def checkpoint_step(path, *, fp16=False):
    names = CHECKPOINT_FILES + (("scaler.pt",) if fp16 else ())
    for name in names:
        file = path / name
        if not file.is_file() or not file.stat().st_size:
            raise RuntimeError(f"Incomplete checkpoint {path}: missing or empty {name}")
    meta = json.loads((path / "meta.json").read_text())
    step = meta["step"]
    if type(step) is not int or step < 0 or type(meta["removed_since_defrost"]) is not int:
        raise ValueError(f"Invalid checkpoint metadata at {path}")
    return step


def pin_checkpoint(source, target, *, baseline=None, deadline=None):
    # Campaign rotation unlinks completed checkpoint directories. Links to these immutable
    # files keep both LR arms on the same parent and avoid reading it all before training.
    target.mkdir()
    names = CHECKPOINT_FILES + (("scaler.pt",) if (source / "scaler.pt").exists() else ())
    for name in names:
        origin, copy = source / name, target / name
        try:
            os.link(origin, copy)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            with origin.open("rb") as reader, copy.open("xb") as writer:
                while chunk := reader.read(8 * 2**20):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("Benchmark time exhausted during checkpoint staging")
                    if primary_stalled(baseline, seconds=60):
                        raise PrimaryStalled("Primary stalled during checkpoint staging")
                    writer.write(chunk)
            drop_page_cache(copy, sync=True)


def recipe(base, run, source, *, microbatch, workers, steps, lr, eval_every):
    cfg = to_dict(load(base, [
        "device=cuda:0",
        f"data.batch_size={microbatch}",
        f"data.eval_batch_size={microbatch}",
        f"data.workers={workers}",
        "model.compile=false",
        f"optim.lr={lr}",
        "optim.schedule=constant",
        f"train.steps={steps}",
        "train.precision=fp16",
        f"train.grad_accum_steps={BATCH_SIZE // microbatch}",
        "train.log_every=10",
        "train.ckpt_every=0",
        "train.keep_last=1",
        "train.save_best=false",
        "train.save_final=true",
        "train.save_on_error=false",
        "train.patience=0",
        "train.recovery=null",
        "train.recovery_prefix=null",
        "train.checkpoint_offset=null",
        "collector.enabled=false",
        "prune.enabled=false",
        "prune.fresh_window=false",
        "defrost.enabled=false",
    ]))
    cfg["run"] = str(run)
    cfg["init"] = {"ckpt": str(source), "damage": None, "selection": None}
    cfg["data"]["eval_splits"] = ["holdout"] if eval_every else []
    cfg["train"].update(
        eval_every=eval_every, eval_at_start=bool(eval_every), eval_relative=True,
        guard_at_start=False, max_holdout_loss=0.72 if eval_every else None,
        min_holdout_top1=0.82 if eval_every else None,
    )
    return cfg


def rtx_2070_uuid():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True, timeout=15,
    )
    matches = []
    for line in output.splitlines():
        uuid, _, name = line.partition(",")
        if name.strip().endswith("RTX 2070") and uuid.strip().startswith("GPU-"):
            matches.append(uuid.strip())
    if len(matches) != 1:
        raise RuntimeError("Expected exactly one RTX 2070 in nvidia-smi")
    return matches[0]


def metric_rows(path):
    try:
        return [row for _, row in complete_metric_lines(path.read_bytes())]
    except FileNotFoundError:
        return []


def steady_rates(rows, *, since=-math.inf, until=math.inf, checkpoint_every=0, phase=0):
    """Measure full logging intervals clear of warm-up, evaluation and checkpoints."""
    rates = []
    previous = None
    interrupted = False
    for row in rows:
        if row["kind"] != "train":
            interrupted |= row["kind"] in {"holdout", "train10pc", "val", "checkpoint"}
            continue
        if previous is not None:
            checkpoint_due = checkpoint_every > 0 and (
                (previous["step"] - 1 - phase) // checkpoint_every
                < (row["step"] - 1 - phase) // checkpoint_every
            )
            rate = row["img_s"]
            if not (interrupted or checkpoint_due) and (
                since <= previous["t"] < row["t"] <= until and math.isfinite(rate) and rate > 0
            ):
                rates.append(rate)
        previous = row
        interrupted = False
    return rates


def primary_baseline(path, campaign, *, now):
    paths = [path] if path else (campaign.glob("fast_c*/metrics.jsonl") if campaign else ())
    recent = []
    for metrics in paths:
        with suppress(FileNotFoundError):
            modified = metrics.stat().st_mtime
            if modified >= now - RECENT_SECONDS:
                recent.append((modified, metrics))
    for _, metrics in sorted(recent, reverse=True):
        try:
            cfg = json.loads((metrics.parent / "config.json").read_text())
            every = cfg["train"]["ckpt_every"]
            phase = 0
            if cfg["train"].get("recovery") or cfg["train"].get("eval_relative"):
                meta = Path(cfg["init"]["ckpt"]) / "meta.json"
                phase = json.loads(meta.read_text())["step"]
        except (FileNotFoundError, RuntimeError):
            continue
        rates = steady_rates(
            metric_rows(metrics), since=now - RECENT_SECONDS, until=now, checkpoint_every=every, phase=phase,
        )[-MIN_SPEED_SAMPLES:]
        if len(rates) == MIN_SPEED_SAMPLES:
            return {
                "metrics": str(metrics), "img_s": statistics.median(rates), "samples": rates,
                "checkpoint_every": every, "phase": phase,
            }
    return None


def contention(baseline, rows):
    train = [row for row in rows if row["kind"] == "train"]
    if baseline is None or len(train) < 2:
        return None
    rates = steady_rates(
        metric_rows(Path(baseline["metrics"])), since=train[0]["t"], until=train[-1]["t"],
        checkpoint_every=baseline["checkpoint_every"], phase=baseline["phase"],
    )[-MIN_SPEED_SAMPLES:]
    if len(rates) < MIN_SPEED_SAMPLES:
        return None
    overlap = statistics.median(rates)
    base = baseline["img_s"]
    return {"img_s": overlap, "samples": rates, "slowdown": (base - overlap) / base}


def wait_training(process, metrics, baseline, deadline):
    try:
        while True:
            remaining = deadline - time.monotonic() if deadline is not None else math.inf
            if remaining <= 0:
                return "timeout"
            try:
                process.wait(timeout=min(SAMPLE_SECONDS, remaining))
                return None
            except subprocess.TimeoutExpired:
                if primary_stalled(baseline):
                    return "primary_slowdown"
                try:
                    overlap = contention(baseline, metric_rows(metrics))
                except OSError as exc:
                    if exc.errno != errno.ENOMEM:
                        raise
                    return "primary_slowdown"
                if overlap and overlap["slowdown"] > SLOWDOWN_LIMIT:
                    return "primary_slowdown"
    finally:
        if process.poll() is None:
            # The trainer starts a new session. Its loader processes share only its group.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def primary_stalled(baseline, *, seconds=PRIMARY_STALL_SECONDS):
    if baseline is None:
        return False
    try:
        latest = Path(baseline["metrics"]).stat().st_mtime
    except OSError as exc:
        return exc.errno == errno.ENOMEM
    return time.time() - latest > seconds


def run_attempt(run, cfg, gpu, lock, baseline, deadline):
    run.mkdir()
    record(run / "recipe.json", cfg)
    metrics_path = run / "metrics.jsonl"
    log_path = run / "train.log"
    started = time.monotonic()
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "scripts/train.py", "--config", str(run / "recipe.json")],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            pass_fds=(lock.fileno(),),
        )
        status = wait_training(process, metrics_path, baseline, deadline)

    rows = metric_rows(metrics_path)
    output = log_path.read_text(errors="replace")
    overlap = contention(baseline, rows)
    if status is None and overlap and overlap["slowdown"] > SLOWDOWN_LIMIT:
        status = "primary_slowdown"
    if status is None and process.returncode != 0:
        status = (
            "cuda_oom" if re.search(r"(?:torch(?:\.cuda)?\.OutOfMemoryError|CUDA (?:error: )?out of memory)", output)
            else "failed"
        )
    if status is None and any(row["kind"] == "safety_stop" for row in rows):
        status = "holdout_safety_stop"

    source = Path(cfg["init"]["ckpt"])
    start = checkpoint_step(source)
    end = start + cfg["train"]["steps"]
    endpoint = run / "ckpt" / f"step_{end:08d}"
    if status is None:
        try:
            status = "complete" if checkpoint_step(endpoint, fp16=True) == end else "incomplete"
        except (RuntimeError, ValueError, KeyError):
            status = "incomplete"
    rates = steady_rates(rows)
    trained = [row for row in rows if row["kind"] == "train"]
    peaks = re.search(
        r"peak host RSS: main ([\d.]+) GiB, largest child ([\d.]+) GiB \| peak GPU alloc ([\d.]+) GiB", output,
    )
    saves = re.findall(r"^checkpoint .*? \([\d.]+ GiB, ([\d.]+) s\)$", output, re.MULTILINE)
    result = {
        "status": status, "exit_code": process.returncode, "seconds": time.monotonic() - started,
        "train_log": str(log_path), "metrics": str(metrics_path),
        "steps": cfg["train"]["steps"], "parent_step": start, "last_logged_step": trained[-1]["step"] if trained else None,
        "microbatch": cfg["data"]["batch_size"], "workers": cfg["data"]["workers"], "lr": cfg["optim"]["lr"],
        "img_s": statistics.median(rates) if rates else None, "loader_wait": (
            statistics.median(row["loader_wait"] for row in trained[1:]) if len(trained) > 1 else None
        ),
        "overlap": overlap,
        "load_seconds": next((row.get("load_seconds") for row in rows if row["kind"] == "init"), None),
        "save_seconds": [float(value) for value in saves],
        "host_rss_gib": {"trainer": float(peaks[1]), "largest_reaped_child": float(peaks[2])} if peaks else None,
        "gpu_peak_alloc_gib": max(
            [row["gpu_mem_gb"] for row in trained] + ([float(peaks[3])] if peaks else []), default=None,
        ),
        "checkpoint": str(endpoint) if status == "complete" else None,
        "holdout": {row["step"]: row for row in rows if row["kind"] == "holdout"},
    }
    record(run / "result.json", result)
    print(
        f"{run.name}: {status}, speed {result['img_s']} img/s, load {result['load_seconds']} s, "
        f"saves {result['save_seconds']} s, GPU peak {result['gpu_peak_alloc_gib']} GiB, "
        f"host RSS {result['host_rss_gib']}, 5070 Ti overlap {overlap}",
        flush=True,
    )
    return result


def benchmark(run, workers=2):
    microbatch_iter = iter(MICROBATCHES)
    microbatch = next(microbatch_iter)
    while microbatch is not None:
        result = run(microbatch, workers)
        status = result["status"]
        if status == "cuda_oom":
            microbatch = next(microbatch_iter, None)
        elif status == "primary_slowdown":
            if workers == 1:
                return "diagnostics_only"
            workers = 1
        else:
            return status
    return "cuda_oom"


def advisory_comparison(results, step, steps, interval):
    first, second = results
    targets = range(step, step + steps + 1, interval)
    checked = []
    for target in targets:
        if target not in first["holdout"] or target not in second["holdout"]:
            continue
        a, b = first["holdout"][target], second["holdout"][target]
        checked.append({"step": target, "delta_loss": b["loss"] - a["loss"], "delta_top1": b["top1"] - a["top1"]})
    return {"complete": all(r["status"] == "complete" for r in results) and len(checked) == len(targets),
            "lower_lr_minus_reference": checked}


def work(args):
    accepted = json.loads(args.accepted.read_text()) if args.accepted else None
    source = (Path(accepted["checkpoint"]) if accepted else args.checkpoint).resolve()
    start = checkpoint_step(source)
    if accepted is not None and accepted["step"] != start:
        raise ValueError("Accepted cursor and checkpoint step differ")
    out = args.out.resolve()
    campaign = args.primary_campaign or (args.accepted.parent if args.accepted else None)
    protected = [source.parents[1] if source.parent.name == "ckpt" else source]
    if campaign:
        protected.append(campaign.resolve())
    if args.accepted:
        protected.append(args.accepted.resolve().parent)
    if args.primary_metrics:
        protected.append(args.primary_metrics.resolve().parent)
    if any(out.is_relative_to(path) for path in protected):
        raise ValueError("Choose an isolated output directory outside the source run and primary campaign")

    with worker_lock() as lock:
        deadline = time.monotonic() + args.seconds if args.mode == "benchmark" else None
        gpu = rtx_2070_uuid()
        out.mkdir(parents=True, exist_ok=False)
        snapshot = out / "parent"
        if source.stat().st_dev != out.stat().st_dev:
            check_disk(out, source, campaign)
        baseline = primary_baseline(args.primary_metrics, campaign, now=time.time())
        try:
            pin_checkpoint(source, snapshot, baseline=baseline, deadline=deadline)
        except (PrimaryStalled, TimeoutError) as exc:
            status = "diagnostics_only" if isinstance(exc, PrimaryStalled) else "timeout"
            record(out / "result.json", {
                "status": status, "reason": str(exc), "attempts": [], "baseline": baseline,
                "source": str(source),
            })
            print(f"RTX 2070 {status}: {exc}", flush=True)
            return 0 if status == "diagnostics_only" else 1
        if checkpoint_step(snapshot) != start:
            raise RuntimeError("Pinned checkpoint step differs from the selected parent")
        baseline = primary_baseline(args.primary_metrics, campaign, now=time.time())
        print(f"RTX 2070 {gpu}, parent {source} at step {start}, 5070 Ti baseline {baseline}", flush=True)
        result = {
            "status": "running", "advisory_only": True, "mode": args.mode, "source": str(source),
            "parent": str(snapshot), "parent_step": start, "steps": args.steps, "gpu": gpu, "baseline": baseline,
            "attempts": [],
        }
        record(out / "result.json", result)

        def attempt(microbatch, workers, lr=args.lr, name=None):
            if deadline is not None and time.monotonic() >= deadline:
                return {"status": "timeout"}
            check_disk(out, snapshot, campaign)
            run = out / (name or f"microbatch_{microbatch}_workers_{workers}")
            cfg = recipe(
                args.config, run, snapshot, microbatch=microbatch, workers=workers, steps=args.steps, lr=lr,
                eval_every=0 if args.mode == "benchmark" else args.eval_every,
            )
            info = run_attempt(run, cfg, gpu, lock, baseline, deadline)
            result["attempts"].append(info)
            record(out / "result.json", result)
            return info

        try:
            if args.mode == "benchmark":
                status = benchmark(attempt, workers=args.workers)
                if status == "complete":
                    last = result["attempts"][-1]
                    if last["img_s"] is None:
                        status = "insufficient_training_metrics"
                    elif last["overlap"] is None:
                        status = "primary_overlap_unverified"
            elif args.mode == "compare":
                a = attempt(args.microbatch, args.workers, DEFAULT_LR, "lr_7p5e-6")
                status = a["status"]
                if status == "complete":
                    b = attempt(args.microbatch, args.workers, SMALL_LR, "lr_3p75e-6")
                    comparison = advisory_comparison([a, b], start, args.steps, args.eval_every)
                    result["comparison"] = comparison
                    status = b["status"] if b["status"] != "complete" or comparison["complete"] else "incomplete"
            else:
                attempt_info = attempt(args.microbatch, args.workers, name=args.mode)
                status = attempt_info["status"]
                if status == "complete" and start + args.steps not in attempt_info["holdout"]:
                    status = "incomplete"
        except BaseException:
            result["status"] = "interrupted"
            record(out / "result.json", result)
            raise
        result["status"] = status
        record(out / "result.json", result)
        print(f"RTX 2070 {args.mode} result: {status} ({out / 'result.json'})", flush=True)
        return 0 if status in {"complete", "diagnostics_only", "primary_overlap_unverified"} else 1


def check_disk(output, source, campaign):
    size = sum((source / name).stat().st_size for name in CHECKPOINT_FILES)
    reserve = MIN_FREE if campaign and campaign.exists() and campaign.stat().st_dev == output.stat().st_dev else 0
    if shutil.disk_usage(output).free < size + reserve:
        raise RuntimeError(f"Insufficient free disk space for the worker checkpoint at {output}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("benchmark", "compare", "control", "continuation"))
    parent = parser.add_mutually_exclusive_group(required=True)
    parent.add_argument("--accepted", type=Path, help="Production accepted.json, read only")
    parent.add_argument("--checkpoint", type=Path, help="Explicit complete checkpoint directory")
    primary = parser.add_mutually_exclusive_group()
    primary.add_argument("--primary-campaign", type=Path, help="Campaign directory for automatic 5070 Ti metrics")
    primary.add_argument("--primary-metrics", type=Path, help="One specific active 5070 Ti metrics.jsonl")
    parser.add_argument("--out", required=True, type=Path, help="New directory outside the production campaign")
    parser.add_argument("--config", type=Path, default=Path("configs/restart_control.yaml"))
    parser.add_argument("--steps", type=int, help="Optimizer steps per arm (benchmark 100, comparisons 500)")
    parser.add_argument("--seconds", type=int, default=BENCHMARK_SECONDS, help="Total benchmark cap in seconds")
    parser.add_argument("--microbatch", type=int, choices=MICROBATCHES, default=16, help="Non-benchmark microbatch")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2, help="Initial loader worker count")
    parser.add_argument("--lr", type=float, choices=(DEFAULT_LR, SMALL_LR), default=DEFAULT_LR)
    parser.add_argument("--eval-every", type=int, default=250, help="Optimizer steps between holdout checks")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 100 if args.mode == "benchmark" else 500
    if args.steps < 1 or args.eval_every < 1 or not 1 <= args.seconds <= BENCHMARK_SECONDS:
        parser.error("Positive steps and holdout interval required, with a benchmark cap at most 1800 seconds")
    if args.mode != "benchmark" and args.steps % args.eval_every:
        parser.error("Steps must be a multiple of the holdout interval")
    return args


def cancel(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, cancel)
    try:
        raise SystemExit(work(parse_args()))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
