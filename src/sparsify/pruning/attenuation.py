"""Gradually attenuate an audited cohort before permanently masking it."""

import torch

from .damage import _read_selection


class AttenuatedSelection:
    """Apply at post-optimizer offsets ``interval`` through ``finish`` inclusive.

    A checkpoint at an event step includes that event. The checkpoint step and
    mask are sufficient to reconstruct progress without additional saved state.
    """

    @torch.no_grad()
    def __init__(self, path, state, start, interval, finish):
        if (
            any(type(value) is not int for value in (start, interval, finish))
            or start < 0
            or interval <= 0
            or finish < interval
            or finish % interval
        ):
            raise ValueError(
                "Attenuation requires a nonnegative start and a positive finish divisible by its interval"
            )
        if (
            state.pruner is not None
            or state.defroster is not None
            or state.step < start
        ):
            raise ValueError(
                "Attenuation requires its source and exclusive mask control"
            )

        self.start = start
        self.interval = interval
        self.finish = finish
        offset = state.step - start
        self.next_offset = (offset // interval + 1) * interval
        self.entries = []

        info, picks = _read_selection(path, state.prunables)
        self.count = info["n"]
        self.sum_wdw = info["sum"]
        for i, rows in picks.items():
            param = state.halt.params[i]
            indices = torch.tensor([row[0] for row in rows], device=param.device)
            coordinates = torch.unravel_index(indices, param.shape)
            values = self._validated_values(
                state, i, coordinates, finished=offset >= finish
            )
            if offset == 0:
                expected = torch.tensor(
                    [row[1] for row in rows], device=param.device, dtype=torch.float64
                )
                if not (values != 0).all() or not torch.equal(
                    values.double(), expected
                ):
                    raise ValueError(
                        f"Attenuation original weights differ in {state.prunables[i].name}"
                    )
            if offset < finish:
                self.entries.append((i, coordinates))

    @staticmethod
    def _validated_values(state, i, coordinates, *, finished=False):
        values = state.halt.params[i][coordinates]
        masked = state.halt.masks[i][coordinates]
        unprotected = state.halt.protect[i][coordinates] == 0
        if finished:
            valid = masked & (values == 0) & unprotected
            required = "unprotected masked zeros"
        else:
            valid = ~masked & unprotected & torch.isfinite(values)
            required = "live, unprotected, finite weights"
        if not valid.all():
            raise ValueError(
                f"Attenuation requires {required} in {state.prunables[i].name}"
            )
        return values

    @torch.no_grad()
    def apply_due(self, state):
        offset = state.step - self.start
        if self.next_offset > self.finish or offset < self.next_offset:
            return None
        if offset != self.next_offset:
            raise ValueError(
                f"Attenuation missed its event at step {self.start + self.next_offset}"
            )

        values = [
            self._validated_values(state, i, coords) for i, coords in self.entries
        ]
        remaining = self.finish - offset
        factor = remaining / (remaining + self.interval)
        for (i, coords), selected in zip(self.entries, values, strict=True):
            if remaining:
                state.halt.params[i][coords] = selected * factor
            else:
                state.halt.params[i][coords] = 0
                state.halt.masks[i][coords] = True
        self.next_offset += self.interval
        event = {
            "method": "attenuated_selection",
            "offset": offset,
            "factor": factor,
            "attenuated": self.count,
            "n": 0,
            "of": state.halt.n_total(),
        }
        if not remaining:
            self.entries.clear()
            event.update(n=self.count, sum_wdw=self.sum_wdw)
        return event
