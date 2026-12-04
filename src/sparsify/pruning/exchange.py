"""One matched recovery experiment at a fixed count of unmasked weights."""

import math
from dataclasses import dataclass

import torch

from .damage import _read_selection


@dataclass
class Cohort:
    tensor: int
    coordinates: tuple[torch.Tensor, ...]
    scores: torch.Tensor


class FixedDensityExchange:
    """Train one audited cut, then exchange its worst removals for reserve weights."""

    @torch.no_grad()
    def __init__(self, cut, reserve, state, start, offset, *, resume=None):
        if (
            state.pruner is not None
            or state.defroster is not None
            or state.step < start
        ):
            raise ValueError("Fixed-density exchange requires exclusive mask control")
        self.start = start
        self.offset = offset
        self.path = str(cut)
        self.completed = state.step >= start + offset
        if (resume is None and state.step != start) or (
            resume is not None and resume["completed"] != self.completed
        ):
            raise ValueError("Exchange state differs from the checkpoint step")

        self.cut, self.cut_info = self.read_cohort(cut, state)
        self.reserve, _ = self.read_cohort(reserve, state)
        cut_by_tensor = {entry.tensor: entry for entry in self.cut}
        for entry in self.reserve:
            previous = cut_by_tensor.get(entry.tensor)
            if previous is None:
                continue
            shape = state.halt.params[entry.tensor].shape
            overlaps = torch.zeros(shape, device=state.device, dtype=torch.bool)
            overlaps[previous.coordinates] = True
            if overlaps[entry.coordinates].any():
                raise ValueError("The reserve overlaps the initial cut")

        if state.step == start:
            self.validate_live(state, self.cut)
            self.validate_live(state, self.reserve)
        elif not self.completed:
            self.validate_live(state, self.reserve)
            for entry in self.cut:
                masked = state.halt.masks[entry.tensor][entry.coordinates]
                if not masked.all():
                    raise ValueError("The checkpoint is missing an initial cut")
        else:
            returned = removed = 0
            for entry in self.cut:
                restored = ~state.halt.masks[entry.tensor][entry.coordinates]
                protected = state.halt.protect[entry.tensor][entry.coordinates] > 0
                if not torch.equal(restored, protected):
                    raise ValueError(
                        "The checkpoint has inconsistent exchange protection"
                    )
                returned += int(restored.sum())
            for entry in self.reserve:
                removed += int(state.halt.masks[entry.tensor][entry.coordinates].sum())
            if returned != removed:
                raise ValueError("The checkpoint exchange changed the net cut")

        self.sums = (
            []
            if self.completed
            else [
                torch.zeros_like(entry.scores, dtype=torch.float32)
                for entry in self.cut
            ]
        )
        if resume is not None:
            for dest, saved in zip(self.sums, resume["sums"], strict=True):
                if dest.shape != saved.shape or saved.dtype != torch.float32:
                    raise ValueError("The checkpoint has an incompatible gradient sum")
                dest.copy_(saved)
        self.reserve_order = (
            None
            if self.completed
            else torch.cat([entry.scores for entry in self.reserve]).argsort(
                stable=True
            )
        )

    def read_cohort(self, path, state):
        info, picks = _read_selection(path, state.prunables)
        entries = []
        for tensor, rows in picks.items():
            p = state.halt.params[tensor]
            indices = torch.tensor([row[0] for row in rows], device=p.device)
            coords = torch.unravel_index(indices, p.shape)
            scores = [row[2] for row in rows]
            if any(
                score is None or not math.isfinite(score) or score <= 0
                for score in scores
            ):
                raise ValueError("Exchange requires finite positive wdw")
            if state.step == self.start:
                expected = torch.tensor(
                    [row[1] for row in rows], device=p.device, dtype=torch.float64
                )
                if not torch.equal(p[coords].double(), expected):
                    raise ValueError(
                        f"Exchange source weights changed in {state.prunables[tensor].name}"
                    )
            entries.append(
                Cohort(tensor, coords, torch.tensor(scores, device=p.device))
            )
        return entries, info

    def state_dict(self):
        return {"completed": self.completed, "sums": self.sums}

    @staticmethod
    def validate_live(state, cohort):
        for entry in cohort:
            i, coords = entry.tensor, entry.coordinates
            p = state.halt.params[i][coords]
            if not (
                state.halt.prunable(i)[coords] & torch.isfinite(p) & (p != 0)
            ).all():
                raise ValueError(
                    f"Exchange coordinate is masked, protected or invalid in {state.prunables[i].name}"
                )

    @torch.no_grad()
    def apply_initial(self, state):
        if state.step != self.start:
            return None
        self.validate_live(state, self.cut)
        for entry in self.cut:
            i, coords = entry.tensor, entry.coordinates
            state.halt.params[i][coords] = 0
            state.halt.masks[i][coords] = True
        return {"method": "audited_selection", "path": self.path, **self.cut_info}

    @torch.no_grad()
    def collect(self, state):
        if self.completed:
            return
        for entry, total in zip(self.cut, self.sums, strict=True):
            grad = state.halt.params[entry.tensor].grad
            if grad is not None:
                total.add_(grad[entry.coordinates])

    @torch.no_grad()
    def apply(self, state):
        if self.completed:
            return None
        if state.step != self.start + self.offset:
            raise ValueError("Exchange called at the wrong step")
        self.validate_live(state, self.reserve)
        groups = {
            id(p): group
            for group in state.optimizer.param_groups
            for p in group["params"]
        }
        gains = []
        for entry, total in zip(self.cut, self.sums, strict=True):
            p, coords = state.halt.params[entry.tensor], entry.coordinates
            if not state.halt.masks[entry.tensor][coords].all():
                raise ValueError("An initial cut coordinate was already returned")
            group = groups[id(p)]
            moment = state.optimizer.state.get(p, {})
            if not moment:
                gains.append(torch.zeros_like(total))
                continue
            beta1, beta2 = group["betas"]
            step = float(moment["step"])
            mean = moment["exp_avg"][coords] / (1 - beta1**step)
            variance = moment["exp_avg_sq"][coords] / (1 - beta2**step)
            gains.append(
                group["lr"]
                * (total / self.offset)
                * mean
                / (variance.sqrt() + group["eps"])
            )

        gains = torch.cat(gains)
        gains.masked_fill_(~torch.isfinite(gains), 0)
        count = min(int((gains > 0).sum()), self.reserve_order.numel())
        best, order = torch.topk(gains, count)
        restored = torch.zeros_like(gains, dtype=torch.bool)
        restored[order] = True
        removed = torch.zeros_like(self.reserve_order, dtype=torch.bool)
        removed[self.reserve_order[:count]] = True
        removed_scores = torch.cat([entry.scores for entry in self.reserve])
        for entry, take in zip(
            self.cut, restored.split([len(c.scores) for c in self.cut]), strict=True
        ):
            coords = tuple(axis[take] for axis in entry.coordinates)
            state.halt.masks[entry.tensor][coords] = False
            state.halt.protect[entry.tensor][coords] = 1
        for entry, take in zip(
            self.reserve,
            removed.split([len(c.scores) for c in self.reserve]),
            strict=True,
        ):
            coords = tuple(axis[take] for axis in entry.coordinates)
            state.halt.params[entry.tensor][coords] = 0
            state.halt.masks[entry.tensor][coords] = True

        self.completed = True
        self.sums = []
        return {
            "method": "fixed_density_exchange",
            "removed": count,
            "restored": count,
            "net_removed": self.cut_info["n"],
            "reserve_original_sum_wdw": float(removed_scores[removed].double().sum()),
            "restore_gain_sum": float(best.double().sum()),
        }
