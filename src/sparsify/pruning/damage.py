"""Deliberate damage for pipeline validation (step 2.5 b): break the net, check the same pipeline recovers it."""
import json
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


@torch.no_grad()
def apply_selection(path, halt: HaltWeights, items) -> dict:
    """Apply an audited named selection only when every selected weight still matches exactly.

    Validate the whole file before mutating anything. Names, not saved tensor positions, identify parameters;
    row-major flat indices work for channels_last parameters as well. Exclude stem as in the audit.
    """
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
        picks.setdefault(i, []).append((index, row["value"]))
    if len(seen) != selection["info"]["n"] or not seen:
        raise ValueError("Empty selection or count mismatch")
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
            "sum_wdw": selection["info"]["sum"], "of": halt.n_total()}
