"""Measure whether one extra uncut recovery window qualifies a moving-mask trial."""

import argparse
import json
import math
import time
from pathlib import Path

from fast_pruning import compression, record
from pruning_cadence import compare, evaluation_checkpoint
from pruning_campaign import check_resources, ensure_training, run_link
from pruning_pilot import holdout, recovered

STEPS = 1000


def train(root, name, source, end, *, lr=None):
    check_resources(root)
    run = run_link(name, root)
    try:
        endpoint = ensure_training(
            name, source, None, end, STEPS, max_recovery_loss=0.72, lr=lr
        )
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        return run, None, holdout(run, allow_past_stop=True)
    return run, endpoint.resolve(), holdout(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moving", type=Path, required=True)
    parser.add_argument("--control-comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--lr", type=float)
    args = parser.parse_args()
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr must be finite and positive")
    base = json.loads(args.moving.read_text())
    reference = json.loads(args.control_comparison.read_text())
    if base["source"] != reference["source"] or not base["checkpoint"]:
        raise ValueError(
            "Extension requires both complete endpoints from the same accepted parent"
        )
    source = Path(base["checkpoint"])
    start = json.loads((source / "meta.json").read_text())["step"]
    control_run = Path(reference["control_run"])
    control_parent = evaluation_checkpoint(control_run, start)
    if control_parent is None:
        raise ValueError("No complete paired control endpoint")
    last, control_last = holdout(source.parents[1])[start], holdout(control_run)[start]
    if last["loss"] > 0.70 or last["top1"] < 0.835 or not recovered(last, control_last):
        raise ValueError("The final moving-mask check does not qualify for extension")

    root, end = args.out.resolve(), start + STEPS
    root.mkdir(parents=True, exist_ok=True)
    suffix = "_tuned" if args.lr is not None else ""
    control_name = f"week_control193_extra{suffix}"
    if args.control_only:
        _, endpoint, rows = train(
            root, control_name, control_parent.resolve(), end, lr=args.lr
        )
        record(
            root / "control_extension.json",
            {
                "checkpoint": str(endpoint) if endpoint else None,
                "window": compare(rows, rows, end),
            },
        )
        return 0
    started = root / "started.json"
    if not started.exists():
        record(started, {"time": time.time()})
    run, endpoint, rows = train(
        root, f"week_moving193_extra{suffix}", source, end, lr=args.lr
    )
    timing = root / "cut_seconds.json"
    if not timing.exists():
        record(
            timing, {"seconds": time.time() - json.loads(started.read_text())["time"]}
        )
    seconds = base["elapsed_seconds"] + json.loads(timing.read_text())["seconds"]
    window = compare(rows, rows, end)
    result = dict(base) | {
        "passed": False,
        "extension_only": window,
        "elapsed_seconds": seconds,
        "accepted_weights_per_hour": None,
        "extension_lr": args.lr,
    }
    if endpoint is not None and window.get("absolute"):
        _, _, control = train(
            root, control_name, control_parent.resolve(), end, lr=args.lr
        )
        paired = compare(rows, control, end)
        ratio = compression(run, end)
        if ratio != base["compression"]:
            raise RuntimeError("Recovery extension unexpectedly changed compression")
        result.update(
            recovery=paired,
            passed=paired["passed"],
            checkpoint=str(endpoint),
            accepted_weights_per_hour=base["net_removed"] * 3600 / seconds
            if paired["passed"]
            else None,
        )
    record(root / "comparison.json", result)
    print(
        f"Extended recovery: {'passed' if result['passed'] else 'missed'}", flush=True
    )
    return 0 if result["passed"] else 20


if __name__ == "__main__":
    raise SystemExit(main())
