"""Signed, sum-budgeted wdw pruner (vectorized port of the seminar's DumbUnstructuredPruner, both signs).

wdw = w · g (g = EMA gradient). Zeroing w changes the loss by ≈ −wdw, so:
  * wdw > 0: removal should *lower* the loss — the cheap side; budget = Σwdw removed per tick.
  * wdw < 0: removal should raise the loss by |wdw| — budget much smaller, but non-zero (else pruning crawls).
Within each sign, smallest |wdw| above `noise_floor` go first (closest to "free").
"""
import math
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
    exclude: tuple[int, ...] = ()  # tensor indices never pruned (config `prune.exclude_groups`, e.g. the stem)
    history: list = field(default_factory=list)

    @torch.no_grad()
    def wdw(self, halt: HaltWeights, collector: GradientsCollector) -> list[torch.Tensor]:
        return [p.detach().float() * g for p, g in zip(halt.params, collector.grads, strict=True)]

    @torch.no_grad()
    def __call__(self, halt: HaltWeights, collector: GradientsCollector, step: int | None = None,
                 *, optimizer=None, max_rms_wdw: float | None = None) -> dict:
        n = len(halt.params)
        params, grads = halt.params, collector.grads
        excl = set(self.exclude)
        elig = [lambda i=i: torch.zeros_like(halt.masks[i]) if i in excl else halt.prunable(i) for i in range(n)]
        stats = {"step": step}
        if max_rms_wdw is not None:
            if not math.isfinite(max_rms_wdw) or max_rms_wdw <= 0:
                raise ValueError("The RMS wdw cap must be finite and positive")
            if optimizer is None:
                raise ValueError("The RMS wdw screen requires Adam second moments")
            beta2 = {id(p): group["betas"][1] for group in optimizer.param_groups
                     if "betas" in group for p in group["params"]}
            for i, p in enumerate(params):
                if i in excl:
                    continue
                moment = optimizer.state.get(p, {})
                if "exp_avg_sq" not in moment or id(p) not in beta2 or float(moment["step"]) <= 0:
                    raise ValueError("The RMS wdw screen requires initialized Adam second moments")
                v = moment["exp_avg_sq"]
                limit = max_rms_wdw ** 2 * (1 - beta2[id(p)] ** float(moment["step"]))
                # Compare |w| sqrt(v_hat) with the cap in squared units, one tensor at a time.
                elig[i] = lambda i=i, p=p, v=v, limit=limit: (
                    halt.prunable(i) & (v > 0) & (p.float().square().mul_(v) <= limit)
                )
            stats["max_rms_wdw"] = max_rms_wdw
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

    def retarget(self, alive: int, target_alive: int, ticks_left: int, n_last: int, defrost_ratio: float,
                 max_scale: float = 2.0) -> float:
        """Rate controller (config `prune.target_compression` / `target_step`): rescale both Σ budgets (ratio kept)
        so the next tick removes about the gross count that puts the net alive count on the geometric path to
        `target_alive` in `ticks_left` ticks. Selection itself is unchanged (Σ budgets, smallest |wdw| first);
        only the size of the budgets follows the schedule. Scale per tick clipped to [1/max_scale, max_scale]."""
        if alive <= target_alive:
            scale = 1 / max_scale
        else:
            net_frac = 1 - (target_alive / alive) ** (1 / max(ticks_left, 1))
            want = alive * net_frac / max(1 - defrost_ratio, 0.05)
            scale = max_scale if n_last <= 0 else min(max(want / n_last, 1 / max_scale), max_scale)
        self.budget_pos *= scale
        self.budget_neg *= scale
        return scale

    def state_dict(self) -> dict:  # settings saved for the record; `apply_hparams` re-applies the config's on load
        return {"budget_pos": self.budget_pos, "budget_neg": self.budget_neg, "noise_floor": self.noise_floor,
                "max_count": self.max_count, "history": self.history}

    def load_state_dict(self, d: dict) -> None:
        for k, v in d.items():
            setattr(self, k, v)
