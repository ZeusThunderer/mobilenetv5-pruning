"""The strict three-evaluation holdout gate for pruning recovery."""

import math
from dataclasses import dataclass

COMPLETE_STEP = "recovery_complete_step"
RECOVERY_DECISION = "recovery_decision"
RECOVERY_INTERVAL = 250
RECOVERY_LOOKAHEAD = 1000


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
    max_steps: int | None = None
    window_trial: bool = False

    def __post_init__(self) -> None:
        if type(self.window_trial) is not bool or (self.window_trial and self.max_steps is None):
            raise ValueError("Window trial requires a dynamic recovery ceiling")
        if type(self.min_steps) is not int or self.min_steps <= 0:
            raise ValueError("Recovery requires a positive minimum number of steps")
        if any(not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value)
               for value in (self.max_loss, self.min_top1)):
            raise ValueError("Recovery requires finite mean loss and top-1 limits")
        if self.max_loss <= 0 or not 0 <= self.min_top1 <= 1:
            raise ValueError("Invalid recovery loss or top-1 limit")
        if self.max_steps is not None and (
            type(self.max_steps) is not int or self.max_steps % RECOVERY_INTERVAL
            or not self.min_steps <= self.max_steps or self.max_steps < RECOVERY_LOOKAHEAD
        ):
            raise ValueError("Invalid dynamic recovery step limit")

    def passes(self, results: dict[int, dict], start: int, step: int, every: int) -> bool:
        return (
            step - start >= max(self.min_steps, 2 * every)
            and recovery_window_passes(results, step, self.max_loss, self.min_top1, every=every)
        )

    def decision(self, results: dict[int, dict], start: int, step: int, every: int) -> dict | None:
        """Decide one interval at a time from the current extension's holdout history."""
        if self.max_steps is None or every != RECOVERY_INTERVAL:
            raise ValueError("Dynamic recovery requires holdout every 250 steps and a ceiling")
        offset = step - start
        if self.passes(results, start, step, every):
            return {"offset": offset, "status": "passed", "censored": False}
        if offset < max(RECOVERY_LOOKAHEAD, self.min_steps):
            return None
        steps = range(step - 4 * every, step + every, every)
        if not all(s in results for s in steps):
            raise ValueError("Dynamic recovery requires five consecutive holdout evaluations")
        losses = [results[s]["loss"] for s in steps]
        top1s = [results[s]["top1"] for s in steps]
        if not all(math.isfinite(value) for value in losses + top1s):
            raise ValueError("Dynamic recovery requires finite holdout evaluations")
        mean_losses = [sum(losses[i:i + 3]) / 3 for i in range(3)]
        min_top1s = [min(top1s[i:i + 3]) for i in range(3)]

        # For the next window, the most recent two observations remain in place.
        next_loss_limit = min(0.70, 3 * self.max_loss - sum(losses[-2:]))
        loss_trend = (losses[-1] - losses[-3]) / 2
        next_loss = losses[-1] + loss_trend
        projected_mean_loss = 2 * mean_losses[-1] - mean_losses[0]
        loss_fails = mean_losses[-1] > self.max_loss or max(losses[-3:]) > 0.70
        loss_near = (
            max(losses[-2:]) <= 0.70 and loss_trend < 0
            and mean_losses[-1] < mean_losses[-2]
            and (
                (losses[-1] < losses[-2] and next_loss <= next_loss_limit)
                or (mean_losses[-2] < mean_losses[0] and projected_mean_loss <= self.max_loss)
            )
        )
        loss_plateau = (
            losses[-1] >= losses[-2]
            and mean_losses[0] <= mean_losses[1] <= mean_losses[2]
        )

        # A below-floor result still has to age out of the three-check gate.
        # Allow one more observation when the projection reaches the sample floor.
        top1_trend = (top1s[-1] - top1s[-3]) / 2
        next_top1 = top1s[-1] + top1_trend
        if not all(math.isfinite(value) for value in (next_loss_limit, next_loss, projected_mean_loss, next_top1)):
            raise ValueError("Dynamic recovery requires finite holdout projections")
        top1_fails = min_top1s[-1] < self.min_top1
        top1_near = min(top1s[-2:]) >= self.min_top1 or (
            top1_trend > 0 and top1s[-1] > top1s[-2]
            and (next_top1 >= self.min_top1 or math.isclose(next_top1, self.min_top1, rel_tol=0, abs_tol=1e-12))
        )
        top1_plateau = (
            top1s[-1] < self.min_top1 and top1s[-1] <= top1s[-2]
            and min_top1s[0] >= min_top1s[1] >= min_top1s[2]
        )

        # One prospective check of a shrinking window miss after a short-lived
        # low raw CE. The oldest raw value is about to leave the window.
        window_trial = (
            self.window_trial and offset == RECOVERY_LOOKAHEAD and offset < self.max_steps
            and loss_fails and not loss_near and not top1_fails
            and max(losses[-2:]) <= 0.70 and losses[-1] <= losses[-2]
            and mean_losses[0] > mean_losses[1] > mean_losses[2] > self.max_loss
            and mean_losses[2] - self.max_loss < mean_losses[1] - mean_losses[2]
            and projected_mean_loss <= self.max_loss
        )
        near = (not loss_fails or loss_near or window_trial) and (not top1_fails or top1_near)
        if near:
            status = "continue" if offset < self.max_steps else "ceiling"
        elif (loss_fails and loss_plateau) or (top1_fails and top1_plateau):
            status = "plateau"
        else:
            status = "trend_stop"
        return {
            "offset": offset,
            "status": status,
            "censored": status == "ceiling",
            **({"window_trial": True} if window_trial else {}),
            "mean_losses": mean_losses,
            "min_top1s": min_top1s,
            "loss_fails": loss_fails,
            "top1_fails": top1_fails,
            "next_loss_limit": next_loss_limit,
            "projected_next_loss": next_loss,
            "projected_mean_loss_in_two_intervals": projected_mean_loss,
            "projected_next_top1": next_top1,
        }
