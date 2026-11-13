"""Cohort tables: per-weight quantities aggregated by |wdw| decade × sign (and layer group), one tensor at a time.

A cell is `(decade, sign)` of a *reference* wdw: decade d holds |wdw| in [10^d, 10^(d+1)). Exact zeros (pruned or
dead weights) belong to no cell. Every statistic is a per-cell mean of some per-weight value, so it streams with
`bincount` and never needs a model-sized array.
"""
import math

import torch

DMIN, DMAX = -20, 2  # decades covered; values outside are clamped into the edge decades
ND = DMAX - DMIN


def cells(wdw: torch.Tensor) -> torch.Tensor:
    """Cell id per element: (decade − DMIN)·2 + (wdw > 0); −1 for exact zeros."""
    a = wdw.abs()
    d = torch.floor(torch.log10(a.clamp_min(1e-38))).long().clamp_(DMIN, DMAX - 1) - DMIN
    c = d * 2 + (wdw > 0).long()
    return c.masked_fill_(a == 0, -1)


def cell_name(c: int) -> tuple[int, int]:
    """→ (decade, sign)."""
    return c // 2 + DMIN, 1 if c % 2 else -1


class CohortTable:
    """Running per-cell sums of named per-weight values (+ counts), optionally split by group."""

    def __init__(self):
        self.count: dict[str, torch.Tensor] = {}
        self.sums: dict[tuple[str, str], torch.Tensor] = {}

    def add(self, c: torch.Tensor, group: str = "all", **values: torch.Tensor) -> None:
        keep = c >= 0
        cc = c[keep]
        for g in dict.fromkeys(("all", group)):
            cnt = torch.bincount(cc, minlength=2 * ND).double().cpu()
            self.count[g] = self.count.get(g, 0) + cnt
            for k, v in values.items():
                s = torch.bincount(cc, weights=v[keep].double(), minlength=2 * ND).cpu()
                self.sums[(g, k)] = self.sums.get((g, k), 0) + s

    def mean(self, key: str, group: str = "all") -> torch.Tensor:
        return self.sums[(group, key)] / self.count[group].clamp_min(1)

    def rows(self, group: str = "all", keys=None, min_count: int = 1) -> list[dict]:
        """Non-empty cells as dicts: decade, sign, count, and for every key its per-cell mean (and `sum_<key>`)."""
        keys = keys if keys is not None else sorted({k for g, k in self.sums if g == group})
        out = []
        cnt = self.count.get(group)
        if cnt is None:
            return out
        for c in range(2 * ND):
            if cnt[c] < min_count:
                continue
            d, s = cell_name(c)
            r = {"decade": d, "sign": s, "count": int(cnt[c])}
            for k in keys:
                r[k] = float(self.sums[(group, k)][c] / cnt[c])
                r[f"sum_{k}"] = float(self.sums[(group, k)][c])
            out.append(r)
        return out

    def groups(self) -> list[str]:
        return list(self.count)


def noise_floor(rows: list[dict], key: str = "agree", chance: float = 0.6) -> float | None:
    """Top of the highest decade where `key` (a sign-agreement rate) is still near chance, over both signs."""
    worst = {}
    for r in rows:
        worst[r["decade"]] = min(worst.get(r["decade"], 1.0), r[key])
    noisy = [d for d, v in worst.items() if v < chance]
    return 10.0 ** (max(noisy) + 1) if noisy else None


def log10_or_nan(x: float) -> float:
    return math.log10(x) if x > 0 else float("nan")
