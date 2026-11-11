"""Signed, sum-budgeted wdw pruner (vectorized port of the seminar's DumbUnstructuredPruner, both signs).

wdw = w · g (g = EMA gradient). Zeroing w changes the loss by ≈ −wdw, so:
  * wdw > 0: removal should *lower* the loss — the cheap side; budget = Σwdw removed per tick.
  * wdw < 0: removal should raise the loss by |wdw| — budget much smaller, but non-zero (else pruning crawls).
Within each sign, smallest |wdw| above `noise_floor` go first (closest to "free").
"""
from dataclasses import dataclass, field

import torch

from .collector import GradientsCollector
from .halt import HaltWeights
from .select import select_budget


@dataclass
class SignedPruner:
    budget_pos: float
    budget_neg: float = 0.0
    noise_floor: float = 0.0
    max_count: int | None = None  # per sign, per tick
    history: list = field(default_factory=list)

    @torch.no_grad()
    def wdw(self, halt: HaltWeights, collector: GradientsCollector) -> list[torch.Tensor]:
        return [p.detach().float() * g for p, g in zip(halt.params, collector.grads, strict=True)]

    @torch.no_grad()
    def __call__(self, halt: HaltWeights, collector: GradientsCollector, step: int | None = None) -> dict:
        n = len(halt.params)
        params, grads = halt.params, collector.grads
        elig = [lambda i=i: halt.prunable(i) for i in range(n)]
        stats = {"step": step}
        select = [torch.zeros_like(m) for m in halt.masks]
        for sign, budget in ((+1, self.budget_pos), (-1, self.budget_neg)):
            key = "pos" if sign > 0 else "neg"
            if budget <= 0:
                stats.update({f"{key}_n": 0, f"{key}_sum": 0.0, f"{key}_thr": None})
                continue
            scores = [lambda i=i, sg=sign: params[i].detach().float().mul(grads[i]).mul_(sg) for i in range(n)]
            masks, info = select_budget(scores, elig, budget=budget, max_count=self.max_count,
                                        floor=self.noise_floor)
            for s, m in zip(select, masks, strict=True):
                s |= m
            del masks
            stats.update({f"{key}_n": info["n"], f"{key}_sum": info["sum"], f"{key}_thr": info["threshold"]})
        halt.prune(select)
        self.history.append(stats)
        return stats

    def state_dict(self) -> dict:
        return {"budget_pos": self.budget_pos, "budget_neg": self.budget_neg, "noise_floor": self.noise_floor,
                "max_count": self.max_count, "history": self.history}

    def load_state_dict(self, d: dict) -> None:
        for k, v in d.items():
            setattr(self, k, v)
