"""Compare within-training mask updates from the recovered no-cut parent."""

import argparse
import json
import time
from pathlib import Path

from fast_pruning import compression, record
from pruning_cadence import compare
from pruning_campaign import check_resources, ensure_training, run_link
from pruning_moving import STEPS, summarize
from pruning_pilot import complete_checkpoint, holdout


def train(root, name, source, end, lr, moving_budget=None):
    check_resources(root)
    run = run_link(name, root)
    try:
        endpoint = ensure_training(
            name,
            source,
            None,
            end,
            STEPS,
            max_recovery_loss=0.72,
            lr=lr,
            moving_budget=moving_budget,
        )
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        return run, None
    return run, endpoint.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source, root = args.source.resolve(), args.out.resolve()
    start = json.loads((source / "meta.json").read_text())["step"]
    control_parent = source.parents[1]
    if complete_checkpoint(control_parent, start).resolve() != source:
        raise ValueError("The recovered no-cut parent is incomplete")
    rows = holdout(control_parent)
    config = json.loads((control_parent / "config.json").read_text())
    if (
        config["prune"]["enabled"]
        or config["defrost"]["enabled"]
        or config["init"].get("selection")
        or not compare(rows, rows, start)["passed"]
    ):
        raise ValueError("Parent must pass its unchanged-mask recovery window")
    ratio, lr = compression(control_parent, start), config["optim"]["lr"]
    budget = 0.00625
    root.mkdir(parents=True, exist_ok=True)
    started, timing = root / "started.json", root / "cut_seconds.json"
    if not started.exists():
        record(started, {"time": time.time()})
    end = start + STEPS
    run, endpoint = train(root, "week_reanchor_cut", source, end, lr, budget)
    if not timing.exists():
        record(
            timing, {"seconds": time.time() - json.loads(started.read_text())["time"]}
        )
    seconds = json.loads(timing.read_text())["seconds"]
    cut_rows = holdout(run, allow_past_stop=True)
    result = summarize(run, cut_rows, ratio, start, seconds)
    if endpoint is not None and result["passed"]:
        control, _ = train(root, "week_reanchor_control", source, end, lr)
        reference = holdout(control, allow_past_stop=True)
        result = summarize(run, reference, ratio, start, seconds)
    result.update(
        checkpoint=str(endpoint) if endpoint else None,
        source=str(source),
        budget_pos=budget,
        training_lr=lr,
        extension_lr=lr,
    )
    record(root / "comparison.json", result)
    print(
        f"Recovered-parent comparison: {'passed' if result['passed'] else 'missed'}",
        flush=True,
    )
    return 0 if result["passed"] else 20


if __name__ == "__main__":
    raise SystemExit(main())
