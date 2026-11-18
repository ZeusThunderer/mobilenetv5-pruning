"""Zero weights temporarily and measure the loss change (steps 3.2, 3.5, 3.6).

Restores are bit-exact (the original values are saved, not recomputed). Sign convention as in the pruner:
wdw > 0 ⇒ zeroing should *lower* the loss, so the first-order prediction of Δloss is −Σwdw, and the
"true utility" of a weight is −Δloss.
"""
from collections.abc import Callable
from contextlib import contextmanager

import torch

from ..pruning.select import select_budget
from .cohorts import ND, cells


@contextmanager
def zeroed(params: list[torch.Tensor], masks: list[torch.Tensor | None]):
    """Zero `params[i][masks[i]]` inside the block; restore the exact values after."""
    saved = []
    with torch.no_grad():
        for p, m in zip(params, masks, strict=True):
            if m is None or not bool(m.any()):
                saved.append(None)
                continue
            saved.append(p[m].clone())
            p.masked_fill_(m, 0)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, m, v in zip(params, masks, saved, strict=True):
                if v is not None:
                    p[m] = v


def at(t: torch.Tensor, flat_index: int) -> tuple[int, ...]:
    """Multi-index of a row-major flat index (works for any memory format, e.g. channels_last weights)."""
    return tuple(int(i) for i in torch.unravel_index(torch.tensor(flat_index), t.shape))


@contextmanager
def zeroed_one(param: torch.Tensor, flat_index: int):
    """Zero one weight; `flat_index` is row-major (as `reshape(-1)` sees it), whatever the memory format."""
    ix = at(param, flat_index)
    with torch.no_grad():
        v = param[ix].clone()
        param[ix] = 0
    try:
        yield
    finally:
        with torch.no_grad():
            param[ix] = v


def stratified_sample(wdw: list[Callable[[], torch.Tensor]], n_per_cell: int, seed: int = 0) -> list[dict]:
    """Up to `n_per_cell` weights per (|wdw| decade, sign) cell, uniform within the cell across all tensors.

    `wdw[i]()` gives tensor i's wdw (recomputed on demand). Returns dicts {tensor, index, cell}.
    """
    counts = torch.stack([torch.bincount(c[c >= 0], minlength=2 * ND).cpu() for c in (cells(f()) for f in wdw)])
    total = counts.sum(0)
    g = torch.Generator().manual_seed(seed)
    picks: dict[int, list[tuple[int, int]]] = {}  # tensor → [(cell, rank within that tensor's cell)]
    for c in range(2 * ND):
        if total[c] == 0:
            continue
        k = min(n_per_cell, int(total[c]))
        ranks = torch.randperm(int(total[c]), generator=g)[:k]
        bounds = counts[:, c].cumsum(0)
        for r in ranks.tolist():
            t = int(torch.searchsorted(bounds, r, right=True))
            before = int(bounds[t - 1]) if t else 0
            picks.setdefault(t, []).append((c, r - before))
    out = []
    for t, items in sorted(picks.items()):
        cc = cells(wdw[t]()).reshape(-1)
        for c, r in items:
            idx = (cc == c).nonzero().squeeze(1)[r]
            out.append({"tensor": t, "index": int(idx), "cell": c})
    return out


def cohort_masks(wdw: list[Callable[[], torch.Tensor]], alive: list[Callable[[], torch.Tensor]], sign: int,
                 budget: float, floor: float = 0.0) -> tuple[list[torch.Tensor], dict]:
    """The pruner's selection for one sign: smallest |wdw| above `floor` first, until Σ|wdw| reaches `budget`.

    `sign=0` ignores the sign: smallest |wdw| of both signs (the sub-floor cohort, where the sign is noise)."""
    scores = [lambda f=f: f().abs() if sign == 0 else f().mul(sign) for f in wdw]
    return select_budget(scores, alive, budget=budget, floor=floor)


def linearity_curve(
    params: list[torch.Tensor],
    wdw: list[Callable[[], torch.Tensor]],
    loss_fn: Callable[[], float],
    budgets: list[float],
    sign: int,
    floor: float = 0.0,
    base: float | None = None,
    eligible: list[Callable[[], torch.Tensor]] | None = None,
) -> list[dict]:
    """Remove the target cohort of growing Σ|wdw| (one sign), measure Δloss, restore. `loss_fn()` = mean loss.

    `sign=0`: both signs by |wdw| (`predicted` = 0; Σ|wdw| bounds the first-order effect either way)."""
    base = loss_fn() if base is None else base
    alive = eligible if eligible is not None else [lambda p=p: p != 0 for p in params]
    out = []
    for b in budgets:
        masks, info = cohort_masks(wdw, alive, sign, b, floor)
        with zeroed(params, masks):
            loss = loss_fn()
        out.append(
            {
                "budget": b,
                "sign": sign,
                "floor": floor,
                "n": info["n"],
                "sum_abs_wdw": info["sum"],
                "threshold": info["threshold"],
                "predicted": -sign * info["sum"],
                "actual": loss - base,
                "loss": loss,
            }
        )
        del masks
    return out
