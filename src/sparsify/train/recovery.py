"""The strict three-evaluation holdout gate for pruning recovery."""

import math
from dataclasses import dataclass

COMPLETE_STEP = "recovery_complete_step"
RECOVERY_DECISION = "recovery_decision"
RECOVERY_INTERVAL = 250
RECOVERY_LOOKAHEAD = 1000
RECOVERY_GRACE_V1 = "rolling_ce_v1"
RECOVERY_GRACE_AVERAGED = "averaged_top1_v1"
RECOVERY_GRACE_LATE_FEATURE = "late_feature_top1_v1"
RECOVERY_GRACE_LIMIT = 1750
LATE_FEATURE_GRACE_LIMIT = RECOVERY_GRACE_LIMIT + RECOVERY_INTERVAL
RAW_LOSS_LIMIT = 0.70
GRACE_MIN_TOP1 = 0.835


def paired_holdout_passes(candidate, reference):
    return candidate["loss"] <= reference["loss"] + .005 and candidate["top1"] >= reference["top1"] - .005


def valid_reference_stage(stage, end, *, allow_one_interval=False):
    every = RECOVERY_INTERVAL
    shortest = every if allow_one_interval else 2 * every
    return type(stage) is int and type(end) is int and end - stage in range(shortest, 5 * every, every)


def paired_recovery_extension(previous, current, stage, end):
    """Permit only the scheduled rows from a committed stage to the original ceiling."""
    if not valid_reference_stage(stage, end) or not isinstance(previous, dict) or not isinstance(current, dict):
        return False
    key = "paired_holdout"
    old, new = previous.get(key), current.get(key)
    steps = range(stage, end + 1, RECOVERY_INTERVAL)
    return (isinstance(old, list) and bool(old) and isinstance(new, list)
            and len(new) == len(old) + len(steps) - 1 and new[:len(old)] == old
            and all(isinstance(row, dict) and row.get("step") == step
                    for row, step in zip(new[len(old)-1:], steps, strict=True))
            and {k: v for k, v in previous.items() if k != key} == {k: v for k, v in current.items() if k != key})


def require_paired_coverage(gate, start, end):
    if gate is not None and gate.paired_holdout is not None:
        every = RECOVERY_INTERVAL
        first = start + max(0, math.ceil(gate.min_steps / every) - 2) * every
        if [row["step"] for row in gate.paired_holdout] != list(range(first, end + 1, every)):
            raise ValueError("Saved control must cover every possible three-point recovery window")


def averaged_top1_in_grace_band(top1s, minimum):
    best = max(top1s)
    return (minimum > min(top1s) >= minimum - .0025
            and (best >= minimum or best >= minimum - .0005 and top1s[-1] >= minimum - .001))


def late_feature_window_one_check_away(losses, top1s, max_loss, min_top1):
    return (len(losses) == len(top1s) == 3
            and all(0 < loss <= min(max_loss, RAW_LOSS_LIMIT) for loss in losses)
            and all(math.isfinite(top1) for top1 in top1s)
            and min_top1 - .001 <= top1s[0] < min_top1 <= min(top1s[1:]))


def recovery_window_passes(
    results: dict[int, dict], step: int, max_loss: float, min_top1: float, *, every: int = 250,
) -> bool:
    steps = (step - 2 * every, step - every, step)
    if every <= 0 or any(s not in results for s in steps):
        return False
    window = [results[s] for s in steps]
    return sum(row["loss"] for row in window) / len(window) <= max_loss and all(
        math.isfinite(row["loss"]) and row["loss"] <= RAW_LOSS_LIMIT
        and math.isfinite(row["top1"]) and row["top1"] >= min_top1
        for row in window
    )


@dataclass(frozen=True)
class RecoveryGate:
    """Use the training start for pass eligibility and the extension start for trend decisions."""

    min_steps: int
    max_loss: float
    min_top1: float
    max_steps: int | None = None
    window_trial: bool = False
    grace_policy: str | None = None
    grace_max_steps: int | None = None
    trend_offset: int = 0
    stop_infeasible: bool = False
    paired_holdout: list[dict] | None = None
    first_check_top1_slack: float | None = None
    continue_feasible_window: bool = False

    @property
    def fixed_three_check_window(self) -> bool:
        return (self.stop_infeasible and self.min_steps == self.max_steps == 3 * RECOVERY_INTERVAL
                and self.trend_offset == 0 and not self.window_trial and self.paired_holdout is None)

    def __post_init__(self) -> None:
        if self.paired_holdout is not None and (self.max_steps is None or self.grace_max_steps is not None
                or not isinstance(self.paired_holdout, list) or not self.paired_holdout
                or not all(isinstance(row, dict) and row.keys() == {"step", "loss", "top1"}
                           and type(row["step"]) is int and row["step"] >= 0
                           and all(type(row[key]) in (int, float) and math.isfinite(row[key]) for key in ("loss", "top1"))
                           for row in self.paired_holdout)):
            raise ValueError("A paired recovery window requires a finite reference and a fixed recovery ceiling")
        if type(self.window_trial) is not bool or (self.window_trial and self.max_steps is None):
            raise ValueError("Window trial requires a dynamic recovery ceiling")
        if type(self.stop_infeasible) is not bool or self.stop_infeasible and (
            self.max_steps is None or self.grace_max_steps is not None
        ):
            raise ValueError("Infeasible-window stopping requires a fixed recovery ceiling")
        if self.first_check_top1_slack is not None and (
            type(self.first_check_top1_slack) is not float or not 0 < self.first_check_top1_slack <= .001
            or self.min_steps != 3 * RECOVERY_INTERVAL or self.max_steps != 4 * RECOVERY_INTERVAL
            or not self.stop_infeasible or self.trend_offset != 0 or self.window_trial or self.paired_holdout is not None
        ):
            raise ValueError("First-check top-1 slack requires one extra fixed recovery check")
        if type(self.min_steps) is not int or self.min_steps <= 0:
            raise ValueError("Recovery requires a positive minimum number of steps")
        if type(self.continue_feasible_window) is not bool or self.continue_feasible_window and (
            not self.stop_infeasible or self.max_steps != self.min_steps + 2 * RECOVERY_INTERVAL
            or self.trend_offset != 0 or self.window_trial or self.paired_holdout is not None
            or self.first_check_top1_slack is not None
        ):
            raise ValueError("Continuing a feasible window requires a fixed two-interval extension")
        if any(not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value)
               for value in (self.max_loss, self.min_top1)):
            raise ValueError("Recovery requires finite mean loss and top-1 limits")
        if self.max_loss <= 0 or not 0 <= self.min_top1 <= 1:
            raise ValueError("Invalid recovery loss or top-1 limit")
        if type(self.trend_offset) is not int or self.trend_offset < 0 or self.trend_offset % RECOVERY_INTERVAL or (
            self.trend_offset and self.max_steps is None
        ):
            raise ValueError("Invalid dynamic recovery trend offset")
        if self.max_steps is not None and (
            type(self.max_steps) is not int or self.max_steps % RECOVERY_INTERVAL
            or self.min_steps > self.trend_offset + self.max_steps
            or self.max_steps < RECOVERY_LOOKAHEAD and not self.fixed_three_check_window
        ):
            raise ValueError("Invalid dynamic recovery step limit")
        if self.grace_policy not in (None, RECOVERY_GRACE_V1, RECOVERY_GRACE_AVERAGED, RECOVERY_GRACE_LATE_FEATURE) or (
            (self.grace_policy is None) != (self.grace_max_steps is None)
        ):
            raise ValueError("Recovery grace requires a supported policy and an explicit step limit")
        late_feature = self.grace_policy == RECOVERY_GRACE_LATE_FEATURE
        if late_feature and (self.trend_offset != 2000 or self.grace_max_steps != LATE_FEATURE_GRACE_LIMIT):
            raise ValueError("Late feature grace requires the integrated recovery horizon and one extra check")
        limit = LATE_FEATURE_GRACE_LIMIT if late_feature else RECOVERY_GRACE_LIMIT
        if self.grace_max_steps is not None and (
            type(self.grace_max_steps) is not int or self.grace_max_steps % RECOVERY_INTERVAL
            or self.max_steps is None or not self.max_steps <= min(self.grace_max_steps, RECOVERY_GRACE_LIMIT)
            or self.grace_max_steps > limit
        ):
            raise ValueError("Invalid recovery grace step limit")

    def passes(self, results: dict[int, dict], start: int, step: int, every: int) -> bool:
        if not self._absolute_passes(results, start, step, every):
            return False
        if self.paired_holdout is None:
            return True
        reference = {row["step"]: row for row in self.paired_holdout}
        return all(s in reference and paired_holdout_passes(results[s], reference[s])
                   for s in range(step - 2 * every, step + 1, every))

    def _absolute_passes(self, results, start, step, every):
        return (
            step - start >= max(self.min_steps, 2 * every)
            and recovery_window_passes(results, step, self.max_loss, self.min_top1, every=every)
        )

    def grace_eligible(
        self, results: dict[int, dict], start: int, step: int, every: int = RECOVERY_INTERVAL,
    ) -> bool:
        """Check the holdout evidence for one more interval from the original training start."""
        offset = step - start - self.trend_offset
        if (
            self.grace_max_steps is None or every != RECOVERY_INTERVAL or offset % every
            or offset < max(RECOVERY_LOOKAHEAD, self.min_steps - self.trend_offset)
            or offset + every > self.grace_max_steps
        ):
            return False
        steps = range(step - 4 * every, step + every, every)
        if not all(s in results for s in steps):
            return False
        losses = [results[s]["loss"] for s in steps]
        top1s = [results[s]["top1"] for s in steps]
        if not all(math.isfinite(value) for value in losses + top1s):
            return False
        if offset == RECOVERY_GRACE_LIMIT:
            return self.grace_policy == RECOVERY_GRACE_LATE_FEATURE and late_feature_window_one_check_away(
                losses[-3:], top1s[-3:], self.max_loss, self.min_top1,
            )
        if (self.grace_policy in (RECOVERY_GRACE_AVERAGED, RECOVERY_GRACE_LATE_FEATURE) and max(losses[-3:]) <= RAW_LOSS_LIMIT
                and sum(losses[-3:]) / 3 <= self.max_loss and averaged_top1_in_grace_band(top1s[-3:], self.min_top1)):
            return True
        return (
            max(losses[-2:]) <= RAW_LOSS_LIMIT
            and min(top1s[-3:]) >= max(self.min_top1, GRACE_MIN_TOP1)
            # Each shifted mean drops exactly when its entering loss is smaller than its leaving loss.
            and losses[3] < losses[0]
            and losses[4] < losses[1]
        )

    def decision(self, results: dict[int, dict], start: int, step: int, every: int) -> dict | None:
        """Decide one interval at a time from the current extension's holdout history."""
        if self.max_steps is None or every != RECOVERY_INTERVAL:
            raise ValueError("Dynamic recovery requires holdout every 250 steps and a ceiling")
        offset = step - start - self.trend_offset
        if self.grace_max_steps is not None and offset > self.grace_max_steps:
            raise ValueError("Dynamic recovery evaluation exceeds the grace step limit")
        if self.passes(results, start, step, every):
            return {"offset": offset, "status": "passed", "censored": False}
        end = start + self.trend_offset + self.max_steps
        if (self.first_check_top1_slack is not None and step == start + every and (row := results.get(step)) is not None
                and (not math.isfinite(row["loss"]) or not 0 < row["loss"] <= RAW_LOSS_LIMIT
                     or not math.isfinite(row["top1"]) or row["top1"] < self.min_top1 - self.first_check_top1_slack)):
            return {"offset": offset, "status": "trend_stop", "censored": False, "infeasible_step": step}
        if self.stop_infeasible and end - 2 * every <= step < end:
            # Every remaining three-sample window contains these observed steps.
            reference = {row["step"]: row for row in self.paired_holdout or ()}
            for sample in range(end - 2 * every, step + 1, every):
                row = results.get(sample)
                if row is not None and (not math.isfinite(row["loss"]) or row["loss"] > RAW_LOSS_LIMIT
                                        or not math.isfinite(row["top1"]) or row["top1"] < self.min_top1):
                    return {"offset": offset, "status": "trend_stop", "censored": False, "infeasible_step": sample}
                if row is not None and sample in reference and not paired_holdout_passes(row, reference[sample]):
                    return {"offset": offset, "status": "trend_stop", "censored": False, "infeasible_step": sample,
                            "paired_holdout_passed": False}
        if self.continue_feasible_window:
            if offset < self.min_steps:
                return None
            stopped = step >= end
            return {"offset": offset, "status": "ceiling" if stopped else "continue", "censored": stopped}
        if (self.fixed_three_check_window or self.first_check_top1_slack is not None) and step == end:
            return {"offset": offset, "status": "ceiling", "censored": True}
        if self.paired_holdout is not None and self._absolute_passes(results, start, step, every):
            stopped = offset >= self.max_steps
            return {"offset": offset, "status": "ceiling" if stopped else "continue", "censored": stopped,
                    "paired_holdout_passed": False}
        if offset < max(RECOVERY_LOOKAHEAD, self.min_steps - self.trend_offset):
            return None
        steps = range(step - 4 * every, step + every, every)
        if not all(s in results for s in steps):
            terminal = range(step - 2 * every, step + every, every)
            # At a fixed ceiling the final window decides acceptance. The
            # omitted opening evaluation is only needed to project another one.
            if self.stop_infeasible and step == end and all(
                s in results and all(math.isfinite(results[s][key]) for key in ("loss", "top1")) for s in terminal
            ):
                return {"offset": offset, "status": "ceiling", "censored": True}
            raise ValueError("Dynamic recovery requires five consecutive holdout evaluations")
        losses = [results[s]["loss"] for s in steps]
        top1s = [results[s]["top1"] for s in steps]
        if not all(math.isfinite(value) for value in losses + top1s):
            raise ValueError("Dynamic recovery requires finite holdout evaluations")
        mean_losses = [sum(losses[i:i + 3]) / 3 for i in range(3)]
        min_top1s = [min(top1s[i:i + 3]) for i in range(3)]

        # For the next window, the most recent two observations remain in place.
        next_loss_limit = min(RAW_LOSS_LIMIT, 3 * self.max_loss - sum(losses[-2:]))
        loss_trend = (losses[-1] - losses[-3]) / 2
        next_loss = losses[-1] + loss_trend
        projected_mean_loss = 2 * mean_losses[-1] - mean_losses[0]
        loss_fails = mean_losses[-1] > self.max_loss or max(losses[-3:]) > RAW_LOSS_LIMIT
        loss_near = (
            max(losses[-2:]) <= RAW_LOSS_LIMIT and loss_trend < 0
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
            and max(losses[-2:]) <= RAW_LOSS_LIMIT and losses[-1] <= losses[-2]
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
        grace = {}
        may_extend = status in ("trend_stop", "ceiling") or (
            status == "plateau" and self.grace_policy in (RECOVERY_GRACE_AVERAGED, RECOVERY_GRACE_LATE_FEATURE)
        )
        if may_extend and self.grace_eligible(results, start, step, every):
            grace = {"grace_policy": self.grace_policy, "would_stop": status}
            status = "continue"
        return {
            "offset": offset,
            "status": status,
            "censored": status == "ceiling",
            **({"window_trial": True} if window_trial else {}),
            **grace,
            "mean_losses": mean_losses,
            "min_top1s": min_top1s,
            "loss_fails": loss_fails,
            "top1_fails": top1_fails,
            "next_loss_limit": next_loss_limit,
            "projected_next_loss": next_loss,
            "projected_mean_loss_in_two_intervals": projected_mean_loss,
            "projected_next_top1": next_top1,
        }
