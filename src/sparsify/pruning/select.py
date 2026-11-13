"""Global budgeted selection over many tensors, one tensor at a time (296M weights: no global concat/sort, no
per-element index arrays kept across tensors). A log-histogram finds the boundary bin; only elements inside
that bin are sorted exactly. Scores/eligibility may be given as callables so callers never materialize all
scores at once (each pass recomputes them — cheap elementwise work)."""
import math
from collections.abc import Callable, Sequence

import torch

Src = Sequence[torch.Tensor] | Sequence[Callable[[], torch.Tensor]]


def _get(x):
    return x() if callable(x) else x


@torch.no_grad()
def select_budget(scores: Src, eligible: Src, *, budget: float | None = None, max_count: int | None = None,
                  floor: float = 0.0, largest: bool = False, bins: int = 4096) -> tuple[list[torch.Tensor], dict]:
    """Pick eligible elements with score > floor in score order (smallest first, or largest first) while
    Σscore ≤ budget and count ≤ max_count. Returns per-tensor bool masks (shaped like the scores) and stats.

    Exact: equals sorting all candidates globally and taking the longest admissible prefix.
    """
    assert budget is not None or max_count is not None
    budget = math.inf if budget is None else float(budget)
    max_count = math.inf if max_count is None else int(max_count)
    n_t = len(scores)

    def cand(t):
        s = _get(scores[t])
        return s, _get(eligible[t]) & (s > floor)

    # pass 0: value range over candidates
    lo_v, hi_v, dev = math.inf, -math.inf, None
    for t in range(n_t):
        s, c = cand(t)
        dev = s.device
        v = s[c]
        if v.numel():
            lo_v, hi_v = min(lo_v, float(v.min())), max(hi_v, float(v.max()))
    if hi_v == -math.inf:
        return [torch.zeros_like(_get(e), dtype=torch.bool) for e in eligible], {"n": 0, "sum": 0.0, "threshold": None}
    lo = math.log10(floor) if floor > 0 else math.log10(lo_v)
    span = max(math.log10(hi_v) - lo, 1e-12) * (1 + 1e-9)

    def bin_of(v):
        b = ((torch.log10(v.double()) - lo) / span * bins).long().clamp_(0, bins - 1)
        return bins - 1 - b if largest else b  # bin 0 = taken first

    # pass 1: histogram of counts and sums
    counts = torch.zeros(bins, dtype=torch.float64, device=dev)
    sums = torch.zeros(bins, dtype=torch.float64, device=dev)
    for t in range(n_t):
        s, c = cand(t)
        v = s[c]
        if v.numel():
            b = bin_of(v)
            counts += torch.bincount(b, minlength=bins).double()
            sums += torch.bincount(b, weights=v.double(), minlength=bins)
    ccount, csum = counts.cumsum(0), sums.cumsum(0)
    over = (csum > budget) | (ccount > max_count)
    k = int(over.nonzero()[0]) if over.any() else bins  # first bin that doesn't fit entirely
    base_n = int(ccount[k - 1]) if k else 0
    base_s = float(csum[k - 1]) if k else 0.0

    # pass 2: masks for full bins < k; collect the boundary bin's elements
    masks, edge_v, edge_t, edge_i = [], [], [], []
    for t in range(n_t):
        s, c = cand(t)
        # contiguous on purpose: for a channels_last weight (3×3 convs), zeros_like(c) is non-contiguous, its
        # reshape(-1) is a copy, and the writes below would be silently lost
        m = torch.zeros(c.shape, dtype=torch.bool, device=c.device)
        if k < bins:
            flat_c = c.reshape(-1)
            b_full = torch.full_like(flat_c, bins, dtype=torch.long)
            b_full[flat_c] = bin_of(s.reshape(-1)[flat_c])
            m.reshape(-1).copy_(b_full < k)
            at = (b_full == k).nonzero().squeeze(1)
            if at.numel():
                edge_v.append(s.reshape(-1)[at].double())
                edge_i.append(at)
                edge_t.append(torch.full((at.numel(),), t, device=dev))
            del b_full
        else:
            m.copy_(c)
        masks.append(m)
    if k == bins:
        return masks, {"n": int(ccount[-1]), "sum": float(csum[-1]), "threshold": None}

    ev, et, ei = torch.cat(edge_v), torch.cat(edge_t), torch.cat(edge_i)
    order = ev.argsort(descending=largest)
    ev, et, ei = ev[order], et[order], ei[order]
    pref = ev.cumsum(0)
    ok = (pref <= budget - base_s) & (torch.arange(1, len(ev) + 1, device=dev) <= max_count - base_n)
    r = int(ok.sum())
    for t in et[:r].unique().tolist():
        masks[t].reshape(-1)[ei[:r][et[:r] == t]] = True
    total = base_s + (float(pref[r - 1]) if r else 0.0)
    return masks, {"n": base_n + r, "sum": total, "threshold": float(ev[r]) if r < len(ev) else None}
