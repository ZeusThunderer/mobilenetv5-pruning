"""Deliberate damage for pipeline validation (step 2.5 b): break the net, check the same pipeline recovers it."""
import json
import math
from pathlib import Path

import torch

from .halt import HaltWeights


@torch.no_grad()
def magnitude_masks(params: list[torch.Tensor], fraction: float) -> list[torch.Tensor]:
    """Per tensor, the `fraction` of weights with the smallest |w| (exact count, ties broken by topk).

    Per tensor, not global: layer scales differ by orders of magnitude, and a global cut would empty some layers.
    """
    out = []
    for p in params:
        k = int(fraction * p.numel())
        m = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        if k:
            m[p.detach().abs().flatten().topk(k, largest=False, sorted=False).indices] = True
        out.append(m.view_as(p))
    return out


def apply(spec: str, halt: HaltWeights) -> dict:
    """`spec` = "magnitude:<fraction>". Pruned weights go into the mask, so they stay 0 while training."""
    kind, _, arg = spec.partition(":")
    if kind != "magnitude":
        raise ValueError(f"unknown damage {spec!r}")
    n = halt.prune(magnitude_masks(halt.params, float(arg)))
    return {"method": kind, "fraction": float(arg), "n": n, "of": halt.n_total()}


def _read_selection(path, items):
    selection = json.loads(Path(path).read_text())
    lookup = {it.name: (i, it) for i, it in enumerate(items)}
    picks, seen = {}, set()
    for row in selection["weights"]:
        name, index = row["name"], row["index"]
        if name not in lookup:
            raise ValueError(f"Unknown prunable parameter {name}")
        i, it = lookup[name]
        if it.group == "stem" or type(index) is not int or not 0 <= index < it.param.numel():
            raise ValueError(f"Ineligible selection {name}[{index}]")
        if (name, index) in seen:
            raise ValueError(f"Duplicate selection {name}[{index}]")
        seen.add((name, index))
        picks.setdefault(i, []).append((index, row["value"], row.get("wdw")))
    if len(seen) != selection["info"]["n"] or not seen:
        raise ValueError("Empty selection or count mismatch")
    return selection["info"], picks


@torch.no_grad()
def apply_selection(path, halt: HaltWeights, items) -> dict:
    """Validate every original weight, then apply the audited mask atomically."""
    info, picks = _read_selection(path, items)
    masks = [None] * len(items)
    for i, rows in picks.items():
        p = items[i].param
        indices = torch.tensor([r[0] for r in rows], device=p.device)
        coords = torch.unravel_index(indices, p.shape)
        expected = torch.tensor([r[1] for r in rows], device=p.device, dtype=torch.float64)
        values = p[coords]
        if (not bool(torch.isfinite(values).all()) or not torch.equal(values.double(), expected)
                or bool(halt.masks[i][coords].any())):
            raise ValueError(f"Selection does not match live checkpoint: {items[i].name}")
        mask = torch.zeros(p.shape, device=p.device, dtype=torch.bool)
        mask.reshape(-1)[indices] = True
        masks[i] = mask
    n = halt.prune(masks)
    return {"method": "audited_selection", "path": str(path), "n": n,
            "sum_wdw": info["sum"], "of": halt.n_total()}


class ScheduledSelection:
    """Apply one fixed cohort in parts before training batches at the given offsets."""

    @torch.no_grad()
    def __init__(self, path, state, start, offsets):
        if (not offsets or any(type(offset) is not int for offset in offsets)
                or offsets != sorted(set(offsets)) or offsets[0] != 0):
            raise ValueError("Selection offsets must strictly increase from zero")
        if state.pruner is not None or state.defroster is not None or state.step < start:
            raise ValueError("Scheduled selection requires its source and exclusive mask control")
        _, picks = _read_selection(path, state.prunables)
        self.parts = {start + offset: [] for offset in offsets}
        for i, rows in picks.items():
            if any(score is None or not math.isfinite(score) or score <= 0 for _, _, score in rows):
                raise ValueError("Scheduled selection requires finite positive wdw for each weight")
            rows.sort(key=lambda row: (row[2], row[0]))
            p = state.halt.params[i]
            for j, (step, entries) in enumerate(self.parts.items()):
                group = rows[j::len(offsets)]
                if not group:
                    continue
                indices = torch.tensor([row[0] for row in group], device=p.device)
                coords = torch.unravel_index(indices, p.shape)
                values = p[coords]
                if step < state.step:
                    valid = (state.halt.masks[i][coords] & (values == 0)).all()
                else:
                    valid = (
                        ~state.halt.masks[i][coords]
                        & (state.halt.protect[i][coords] == 0)
                        & torch.isfinite(values)
                    ).all()
                    if state.step == start:
                        expected = torch.tensor([row[1] for row in group], device=p.device, dtype=torch.float64)
                        valid = valid and torch.equal(values.double(), expected)
                if not valid:
                    raise ValueError(f"Selection does not match checkpoint state: {state.prunables[i].name}")
                entries.append((i, indices, math.fsum(row[2] for row in group)))
        if any(not entries for entries in self.parts.values()):
            raise ValueError("Selection is too small for the number of scheduled cuts")

    @torch.no_grad()
    def apply_due(self, state):
        entries = self.parts.get(state.step)
        if entries is None:
            return None
        masks = [None] * len(state.halt.params)
        for i, indices, _ in entries:
            p = state.halt.params[i]
            coords = torch.unravel_index(indices, p.shape)
            if not (
                ~state.halt.masks[i][coords]
                & (state.halt.protect[i][coords] == 0)
                & torch.isfinite(p[coords])
            ).all():
                raise ValueError(f"Scheduled weight is no longer eligible: {state.prunables[i].name}")
            mask = torch.zeros(p.shape, device=p.device, dtype=torch.bool)
            mask.reshape(-1)[indices] = True
            masks[i] = mask
        return {
            "method": "scheduled_selection",
            "n": state.halt.prune(masks),
            "sum_wdw": math.fsum(score for _, _, score in entries),
            "of": state.halt.n_total(),
        }
