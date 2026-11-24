"""The strict three-evaluation holdout gate for pruning recovery."""

import math
from dataclasses import dataclass

COMPLETE_STEP = "recovery_complete_step"


def recovery_window_passes(
    results: dict[int, dict], step: int, max_loss: float, min_top1: float, *, every: int = 250,
) -> bool:
    steps = (step - 2 * every, step - every, step)
    if every <= 0 or any(s not in results for s in steps):
        return False
    window = [results[s] for s in steps]
    return sum(row["loss"] for row in window) / len(window) <= max_loss and all(
        math.isfinite(row["loss"]) and row["loss"] <= 0.70
        and math.isfinite(row["top1"]) and row["top1"] >= min_top1
        for row in window
    )


@dataclass(frozen=True)
class RecoveryGate:
    min_steps: int
    max_loss: float
    min_top1: float

    def __post_init__(self) -> None:
        if type(self.min_steps) is not int or self.min_steps <= 0:
            raise ValueError("Recovery requires a positive minimum number of steps")
        if any(not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value)
               for value in (self.max_loss, self.min_top1)):
            raise ValueError("Recovery requires finite mean loss and top-1 limits")
        if self.max_loss <= 0 or not 0 <= self.min_top1 <= 1:
            raise ValueError("Invalid recovery loss or top-1 limit")

    def passes(self, results: dict[int, dict], start: int, step: int, every: int) -> bool:
        return (
            step - start >= max(self.min_steps, 2 * every)
            and recovery_window_passes(results, step, self.max_loss, self.min_top1, every=every)
        )
