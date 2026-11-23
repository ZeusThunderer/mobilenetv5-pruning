"""Compare fresh within-training mask updates with the measured no-cut control."""

import argparse
import json
import math
import time
from pathlib import Path

from fast_pruning import compression, record
from pruning_cadence import compare
from pruning_campaign import check_resources, prepare_training, run_link, run_script
from pruning_pilot import holdout
from pruning_week import PRUNABLE_WEIGHTS

from sparsify.train.config import load, to_dict

CONFIG = "configs/prune_moving.yaml"
STEPS = 2000


def summarize(run, control, source_ratio, start, seconds):
    end = start + STEPS
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    cuts = [row for row in rows if row["kind"] == "prune"]
    returns = [row for row in rows if row["kind"] == "defrost"]
    stopped = any(row["kind"] == "safety_stop" for row in rows)
    window = compare(holdout(run, allow_past_stop=True), control, end)
    ratio = compression(run, end) if window["complete"] else None
    net = (
        round(PRUNABLE_WEIGHTS / source_ratio) - round(PRUNABLE_WEIGHTS / ratio)
        if ratio is not None
        else 0
    )
    exercised = (
        [row["step"] - start for row in cuts] == [250, 500, 750, 1000]
        and [row["step"] - start for row in returns] == [375, 625, 875, 1125]
        and all(row["pos_n"] + row["neg_n"] > 0 for row in cuts)
        and sum(row["restored"] for row in returns) > 0
    )
    passed = exercised and not stopped and net > 0 and window["passed"]
    return {
        "passed": passed,
        "recovery": window,
        "cuts": cuts,
        "returns": returns,
        "compression": ratio,
        "net_removed": net,
        "elapsed_seconds": seconds,
        "accepted_weights_per_hour": net * 3600 / seconds
        if seconds > 0 and passed
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-pos", type=float, required=True)
    parser.add_argument("--name", default="week_moving193")
    args = parser.parse_args()
    if not math.isfinite(args.budget_pos) or not 0 < args.budget_pos <= 0.1:
        parser.error("--budget-pos must be in (0, 0.1]")
    if not args.name.replace("_", "").isalnum():
        parser.error("--name must use alphanumeric characters and underscores")

    reference = json.loads(args.control_comparison.read_text())
    root, source = args.out.resolve(), Path(reference["source"])
    start = json.loads((source / "meta.json").read_text())["step"]
    control_run = Path(reference["control_run"])
    raw_control = json.loads((control_run / "config.json").read_text())
    options = [
        f"run={args.name}",
        "device=cuda:0",
        f"prune.budget_pos={args.budget_pos}",
    ]
    expected = to_dict(load(CONFIG, options + [f"init.ckpt={source}"]))
    if raw_control["init"]["ckpt"] != str(source) or any(
        raw_control[key] != expected[key]
        for key in ("seed", "data", "aug", "optim", "model")
    ):
        raise ValueError("Archived control has different training inputs")
    control = holdout(control_run)
    if not compare(control, control, start + STEPS)["complete"]:
        raise ValueError("Archived control does not have a complete recovery window")
    source_ratio = compression(control_run, start)

    run = run_link(args.name, root)
    if (run / "config.json").exists():
        recorded = json.loads((run / "config.json").read_text())
        expected["init"]["selection_sha256"] = None
        if recorded != expected:
            raise ValueError("Existing moving-mask trial has different inputs")
    started = root / "started.json"
    if not started.exists():
        record(started, {"time": time.time()})
    try:
        finished, resume = prepare_training(run, start, start + STEPS)
        if finished is None:
            check_resources(root)
            run_script(
                "scripts/train.py",
                "--config",
                CONFIG,
                "--init",
                source,
                *resume,
                "--set",
                *options,
            )
            finished, _ = prepare_training(run, start, start + STEPS)
        if finished is None or any(
            not (finished / name).is_file() for name in ("pruner.pt", "defroster.pt")
        ):
            raise RuntimeError("Complete moving-mask endpoint not available")
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        finished = None

    elapsed = time.time() - json.loads(started.read_text())["time"]
    result = summarize(run, control, source_ratio, start, elapsed)
    result.update(
        source=str(source),
        budget_pos=args.budget_pos,
        checkpoint=str(finished.resolve()) if finished else None,
    )
    record(root / "comparison.json", result)
    print(
        f"Moving-mask quality: {'passed' if result['passed'] else 'missed'}", flush=True
    )
    return 0 if result["passed"] else 20


if __name__ == "__main__":
    raise SystemExit(main())
