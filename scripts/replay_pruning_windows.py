"""Replay strict recovery windows from completed moving-pruning cycles.

Each cycle keeps its recorded parent and observed training trajectories. This
estimates work avoided within cycles, without predicting downstream results.
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from sparsify.train.recovery import recovery_window_passes

EVAL_EVERY = 250
BASE_STEPS = 2000
HOLDOUT_IMAGES = 10_000


@dataclass
class Metrics:
    holdout: dict = field(default_factory=dict)
    compression: dict = field(default_factory=dict)
    safety_stop: int | None = None
    last_mask_change: int = 0

    @classmethod
    def load(cls, path):
        result = cls()
        with path.open() as lines:
            for line in lines:
                row = json.loads(line)
                step, kind = row["step"], row["kind"]
                if kind == "holdout":
                    result.holdout[step] = row
                elif kind == "sparsity":
                    result.compression[step] = row["compression"]
                elif kind == "safety_stop" and result.safety_stop is None:
                    result.safety_stop = step
                elif kind in ("prune", "defrost"):
                    result.last_mask_change = max(step, result.last_mask_change)
        return result

    def first_pass(self, first, last, parent_compression, max_loss, min_top1):
        for step in range(first, last + 1, EVAL_EVERY):
            if self.safety_stop is not None and step >= self.safety_stop:
                break
            if (
                step - 2 * EVAL_EVERY >= self.last_mask_change
                and self.compression.get(step, 0) > parent_compression
                and recovery_window_passes(
                    self.holdout, step, max_loss, min_top1, every=EVAL_EVERY
                )
            ):
                return self.holdout[step]
        return None


def one_image_miss(metrics, step, max_loss, min_top1):
    # Validate both CE limits and the complete window before examining top-1.
    if not recovery_window_passes(metrics, step, max_loss, 0, every=EVAL_EVERY):
        return None
    window = [metrics[s] for s in range(step - 2 * EVAL_EVERY, step + 1, EVAL_EVERY)]
    misses = [row for row in window if row["top1"] < min_top1]
    if (
        len(misses) == 1
        and round((min_top1 - misses[0]["top1"]) * HOLDOUT_IMAGES, 8) == 1
    ):
        return {
            "step": step,
            "failing_step": misses[0]["step"],
            "top1": misses[0]["top1"],
            "min_top1": min_top1,
            "mean_loss": sum(row["loss"] for row in window) / len(window),
            "max_loss": max(row["loss"] for row in window),
        }
    return None


def replay(root, through_cycle=None, *, base_first=1750, extension_first=500):
    observed_steps = replayed_steps = attempts = 0
    saved_seconds = 0.0
    recovered, one_image, accepted_cycles = [], [], []
    for path in sorted(root.glob("cycle_*/accepted.json")):
        work = path.parent
        cycle = int(work.name.removeprefix("cycle_"))
        if through_cycle is not None and cycle > through_cycle:
            continue
        accepted = json.loads(path.read_text())
        settings = json.loads((work / "settings.json").read_text())
        if settings["mode"] != "moving":
            raise ValueError(f"{work} is not a moving-pruning cycle")
        limits = settings["max_loss"], settings["min_top1"]
        actual_step = accepted["step"]
        actual_attempt = accepted["attempt"]
        cycle_steps = 0
        choice = None
        for attempt in range(actual_attempt + 1):
            name = f"fast_c{cycle:03d}_a{attempt}{settings.get('name_suffix', '')}"
            base = Metrics.load(root / name / "metrics.jsonl")
            start = min(base.holdout)
            parent_compression = base.compression[start]
            extension_path = root / f"{name}_ext" / "metrics.jsonl"
            extension = (
                Metrics.load(extension_path) if extension_path.is_file() else None
            )
            end = actual_step
            if attempt < actual_attempt:
                decision = json.loads(
                    (work / f"attempt_{attempt}/result.json").read_text()
                )
                rejected_phase = extension if decision["run"] == f"{name}_ext" else base
                if rejected_phase is None:
                    raise ValueError(f"Missing metrics for {decision['run']}")
                end = max(rejected_phase.holdout)
                if decision["reason"] == "holdout_floor":
                    miss = one_image_miss(rejected_phase.holdout, end, *limits)
                    if miss is not None:
                        one_image.append({"cycle": cycle, "attempt": attempt, **miss})
            elif end not in base.holdout and (
                extension is None or end not in extension.holdout
            ):
                raise ValueError(f"Missing accepted holdout at step {end} for {name}")

            if choice is None:
                base_end = start + BASE_STEPS
                candidate = base.first_pass(
                    start + base_first, min(base_end, end), parent_compression, *limits
                )
                if candidate is None and extension is not None:
                    candidate = extension.first_pass(
                        base_end + extension_first, end, parent_compression, *limits
                    )
                if candidate is not None:
                    choice = (
                        attempt,
                        candidate,
                        cycle_steps + candidate["step"] - start,
                    )
            cycle_steps += end - start

        observed_steps += cycle_steps
        # A recorded acceptance may fall outside the replay's configured window.
        replayed_steps += cycle_steps if choice is None else choice[2]
        if choice is not None:
            chosen_attempt, chosen_row, _ = choice
            delta = accepted["holdout"]["t"] - chosen_row["t"]
            saved_seconds += delta
            if chosen_attempt < actual_attempt:
                recovered.append(
                    {
                        "cycle": cycle,
                        "attempt": chosen_attempt,
                        "step": chosen_row["step"],
                        "steps_saved": cycle_steps - choice[2],
                        "estimated_seconds_saved": round(delta, 1),
                    }
                )
        attempts += actual_attempt + 1
        accepted_cycles.append(cycle)

    if not accepted_cycles or (
        through_cycle is not None and through_cycle not in accepted_cycles
    ):
        raise ValueError("No completed accepted cycle matches the requested endpoint")
    return {
        "first_cycle": min(accepted_cycles),
        "through_cycle": max(accepted_cycles),
        "accepted_cycles": len(accepted_cycles),
        "attempts": attempts,
        "rejected_attempts": attempts - len(accepted_cycles),
        "one_image_only_rejections": one_image,
        "replay": {
            "base_first": base_first,
            "extension_first": extension_first,
            "observed_steps": observed_steps,
            "replayed_steps": replayed_steps,
            "steps_saved": observed_steps - replayed_steps,
            "estimated_seconds_saved": round(saved_seconds, 1),
            "recovered_attempts": recovered,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "campaign", type=Path, help="Campaign directory with saved metrics"
    )
    parser.add_argument(
        "--through-cycle", type=int, help="Include completed cycles through this number"
    )
    parser.add_argument("--base-first", type=int, choices=(1750, 2000), default=1750)
    parser.add_argument(
        "--extension-first", type=int, choices=(500, 750, 1000), default=500
    )
    args = parser.parse_args()
    try:
        result = replay(
            args.campaign,
            args.through_cycle,
            base_first=args.base_first,
            extension_first=args.extension_first,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
