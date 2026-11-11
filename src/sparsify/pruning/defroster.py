"""Defrost (restore) pruned weights by expected one-step gain under Adam. First version; tuned in step 4.

A pruned weight sits at 0. If released, AdamW moves it by Δw = −lr·m̂/(√v̂+eps) (no decay at w=0), so the loss
changes by ≈ g·Δw. Expected gain = −g·Δw = lr·g·m̂/(√v̂+eps); only gain > 0 is worth restoring. g = EMA gradient
from the collector, m̂/v̂ = bias-corrected Adam moments (kept for pruned weights on purpose).
"""
from dataclasses import dataclass, field

import torch

from .collector import GradientsCollector
from .halt import HaltWeights
from .select import select_budget


@dataclass
class Defroster:
    ratio: float = 0.5          # restore ≈ ratio × (removed since last defrost); schedule 0.5 → 0.75 → 0.9
    protect_ticks: int = 4      # restored weights can't be pruned again for this many prune ticks
    history: list = field(default_factory=list)

    @torch.no_grad()
    def gain_fns(self, halt: HaltWeights, collector: GradientsCollector, optimizer: torch.optim.Optimizer):
        """Per-tensor callables computing the expected one-step gain (computed on demand, never all at once)."""
        group_of = {id(p): gr for gr in optimizer.param_groups for p in gr["params"]}

        def gain(p, g):
            st = optimizer.state.get(p, {})
            if "exp_avg" not in st:
                return torch.zeros_like(g)
            gr = group_of[id(p)]
            b1, b2 = gr["betas"]
            t = float(st["step"])
            m_hat = st["exp_avg"] / (1 - b1 ** t)
            v_hat = st["exp_avg_sq"] / (1 - b2 ** t)
            return (gr["lr"] * g) * m_hat / v_hat.sqrt_().add_(gr["eps"])

        return [lambda p=p, g=g: gain(p, g) for p, g in zip(halt.params, collector.grads, strict=True)]

    @torch.no_grad()
    def __call__(self, halt: HaltWeights, collector: GradientsCollector, optimizer: torch.optim.Optimizer,
                 n_removed: int, step: int | None = None) -> dict:
        n_target = round(self.ratio * n_removed)
        if n_target <= 0:
            return {"step": step, "restored": 0}
        gains = self.gain_fns(halt, collector, optimizer)
        masks, info = select_budget(gains, halt.masks, max_count=n_target, floor=0.0, largest=True)
        n = halt.restore(masks, self.protect_ticks)
        stats = {"step": step, "restored": n, "target": n_target, "gain_sum": info["sum"]}
        self.history.append(stats)
        return stats

    def state_dict(self) -> dict:
        return {"ratio": self.ratio, "protect_ticks": self.protect_ticks, "history": self.history}

    def load_state_dict(self, d: dict) -> None:
        for k, v in d.items():
            setattr(self, k, v)
