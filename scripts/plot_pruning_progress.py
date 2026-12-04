"""Plot accepted weekly compression, holdout quality, and measured rejection time."""

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from pruning_campaign import complete_metric_lines


def load(path):
    return json.loads(path.read_text())


def rejected_hours(cycle, root):
    """Elapsed log time within rejected branches. Startup and final saves may be outside the logs."""
    seen = set()
    seconds = 0
    for decision in cycle.glob("attempt_*/result.json"):
        run = load(decision).get("run")
        if not run:
            continue
        for name in (run, run.removesuffix("_ext")):
            if name in seen:
                continue
            seen.add(name)
            path = root / name / "metrics.jsonl"
            if path.is_file():
                timestamps = [row["t"] for _, row in complete_metric_lines(path.read_bytes()) if "t" in row]
                if timestamps:
                    seconds += max(timestamps) - min(timestamps)
    return seconds / 3600


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    accepted = [
        (path.parent, row)
        for path in sorted(args.campaign.glob("cycle_*/accepted.json"))
        if (row := load(path)).get("cycle_compute_seconds", 0) > 0
    ]
    if not accepted:
        parser.error("No accepted cycles with elapsed compute measurements")
    matplotlib.use("Agg")
    _, rows = zip(*accepted, strict=True)
    durations = [row["cycle_compute_seconds"] / 3600 for row in rows]
    elapsed = []
    for time in durations:
        elapsed.append(time + (elapsed[-1] if elapsed else 0))
    cycles = [row["cycle"] for row in rows]
    fig, (factor, quality, compute) = plt.subplots(3, 1, figsize=(11, 9), layout="constrained")
    factor.plot(elapsed, [row["compression"] for row in rows], marker=".", color="#275889")
    factor.set(xlabel="Hours charged to recorded cycles", ylabel="Compression (×)")
    quality.plot(cycles, [100 * row["holdout"]["top1"] for row in rows], marker=".", color="#1f785e")
    quality.axhline(83.5, linestyle="--", color="0.5", label="Top-1 floor")
    quality.set(ylabel="Holdout top-1 (%)", xlabel="Accepted cycle")
    quality.legend(loc="best")
    rejected = [min(duration, rejected_hours(path, args.campaign)) for (path, _), duration in zip(accepted, durations, strict=True)]
    compute.bar(cycles, durations, color="#759dca", label="Total charged")
    compute.bar(cycles, rejected, color="#bb6447", label="Rejected branch time visible in logs")
    compute.set(xlabel="Accepted cycle", ylabel="Hours per cycle")
    compute.legend(loc="best")
    for axis in (factor, quality, compute):
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Weekly MobileNetV5 pruning campaign")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
