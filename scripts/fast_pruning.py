"""Run continuous positive-wdw cuts with an absolute holdout quality floor.

This is an exploratory speed trial. Every cut trains with augmentation and labels, and
all checkpoints use the existing atomic checkpoint writer. Edit settings.json between
cycles to change the next budget or gradient coverage.
"""

import argparse
import json
import shutil
from pathlib import Path

from pruning_campaign import (
    RUNS,
    check_resources,
    ensure_gradient,
    ensure_selection,
    ensure_training,
    run_link,
)
from pruning_pilot import holdout


def record(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def acceptable(run: Path, step: int, max_loss: float, min_top1: float) -> bool:
    results = holdout(run)
    steps = (step - 500, step - 250, step)
    if any(s not in results for s in steps):
        return False
    window = [results[s] for s in steps]
    return sum(row["loss"] for row in window) / len(window) <= max_loss and all(
        row["loss"] <= 0.70 and row["top1"] >= min_top1 for row in window
    )


def train(
    name: str, root: Path, source: Path, selection: Path | None, step: int, steps: int
) -> Path:
    run_link(name, root)
    # A post-cut CE spike near 0.70 can recover by the 2k–3k endpoint. Keep
    # the separate 0.69 acceptance rule; this bound only stops runaway trials.
    return ensure_training(
        name, source, selection, step + steps, steps, max_recovery_loss=0.72
    ).resolve()


def compression(run: Path, step: int) -> float:
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    return next(
        row["compression"]
        for row in reversed(rows)
        if row["kind"] == "sparsity" and row["step"] == step
    )


def campaign(start: Path, root: Path, cycles: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    settings = root / "settings.json"
    if not settings.exists():
        record(
            settings,
            {
                "budget": 0.0316228,
                "images": 400000,
                "max_count": 3000000,
                "max_loss": 0.675,
                "min_top1": 0.835,
            },
        )
    cursor = root / "accepted.json"
    if cursor.exists():
        state = json.loads(cursor.read_text())
        if state["initial"] != str(start.resolve()):
            raise RuntimeError("The campaign starts from a different checkpoint")
    else:
        state = {
            "initial": str(start.resolve()),
            "cycle": 0,
            "step": json.loads((start / "meta.json").read_text())["step"],
            "checkpoint": str(start.resolve()),
        }
    for cycle in range(state["cycle"] + 1, cycles + 1):
        check_resources(root)
        source = Path(state["checkpoint"])
        step = state["step"]
        work = root / f"cycle_{cycle:03d}"
        work.mkdir(exist_ok=True)
        effective = work / "settings.json"
        if not effective.exists():
            record(effective, json.loads(settings.read_text()))
        values = json.loads(effective.read_text())
        if (
            values["images"] not in (100000, 400000)
            or not 0 < values["budget"] <= 0.1
            or values["max_count"] < 1
            or not 0 < values["max_loss"] < 0.70
            or not 0.82 < values["min_top1"] <= 1
            or (
                values.get("name_suffix")
                and (
                    not values["name_suffix"].startswith("_")
                    or not values["name_suffix"][1:].isalnum()
                )
            )
        ):
            raise ValueError(f"Invalid settings: {values}")
        gradient = ensure_gradient(source, work, cycle, values["images"] // 1000)
        for attempt in range(3):
            budget = values["budget"] / 2**attempt
            attempt_work = work / f"attempt_{attempt}"
            attempt_work.mkdir(exist_ok=True)
            selection = ensure_selection(
                source,
                gradient,
                attempt_work,
                budget,
                values["max_count"],
                images=values["images"],
            )
            name = f"fast_c{cycle:03d}_a{attempt}{values.get('name_suffix', '')}"
            try:
                endpoint = train(name, root, source, selection, step, 2000)
            except RuntimeError as exc:
                if "safety stop recorded" not in str(exc):
                    raise
                print(f"Cycle {cycle} budget {budget:g}: safety stop", flush=True)
                continue
            end = step + 2000
            chosen = endpoint
            run = RUNS / name
            base_ok = acceptable(run, end, values["max_loss"], values["min_top1"])
            extension = f"{name}_ext"
            extension_end = end + 1000
            extension_ckpt = RUNS / extension / "ckpt" / f"step_{extension_end:08d}"
            extension_ok = False
            if not base_ok or extension_ckpt.exists():
                extended = train(extension, root, endpoint, None, end, 1000)
                extension_run = RUNS / extension
                extension_ok = acceptable(
                    extension_run, extension_end, values["max_loss"], values["min_top1"]
                )
                if extension_ok and (
                    not base_ok
                    or holdout(extension_run)[extension_end]["loss"]
                    < holdout(run)[end]["loss"]
                ):
                    chosen, end, run = extended, extension_end, extension_run
            if base_ok or extension_ok:
                break
            print(
                f"Cycle {cycle} budget {budget:g} missed the holdout floor", flush=True
            )
        else:
            raise RuntimeError(
                f"Cycle {cycle} failed three budgets; accepted checkpoint retained"
            )
        result = {
            "initial": state["initial"],
            "cycle": cycle,
            "step": end,
            "checkpoint": str(chosen),
            "budget": budget,
            "compression": compression(run, end),
            "holdout": holdout(run)[end],
        }
        record(work / "accepted.json", result)
        record(cursor, result)
        print(
            f"Accepted cycle {cycle}: {result['compression']:.5f}x at step {end}",
            flush=True,
        )
        for checkpoint_root in root.glob("fast_c*/ckpt"):
            if checkpoint_root != chosen.parent:
                shutil.rmtree(checkpoint_root)
        for payload in root.glob("cycle_*/grads/fresh.pt"):
            payload.unlink()
        for payload in root.glob("cycle_*/attempt_*/selection.json"):
            payload.unlink()
        state = result
        if result["compression"] >= 20:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=120)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("cycles must be positive")
    campaign(args.start.resolve(), args.out.resolve(), args.cycles)


if __name__ == "__main__":
    main()
