"""Signed, sum-budgeted wdw pruner (vectorized port of the seminar's DumbUnstructuredPruner, both signs).

wdw = w · g (g = EMA gradient). Zeroing w changes the loss by ≈ −wdw, so:
  * wdw > 0: removal should *lower* the loss — the cheap side; budget = Σwdw removed per tick.
  * wdw < 0: removal should raise the loss by |wdw| — budget much smaller, but non-zero (else pruning crawls).
Within each sign, smallest |wdw| above `noise_floor` go first (closest to "free").
"""
import math
from dataclasses import dataclass, field

import torch

from .adaptive import adaptive_masks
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
                 *, optimizer=None, max_rms_wdw: float | None = None, rms_backfill_cap: float | None = None,
                 adaptive_cut_target: int | None = None) -> dict:
        if adaptive_cut_target is not None:
            if max_rms_wdw is not None or rms_backfill_cap is not None:
                raise ValueError("Adaptive RMS selection requires exclusive control of the ceiling")
            selected, stats = adaptive_masks(self, halt, collector, optimizer, adaptive_cut_target)
            halt.prune(selected)
            stats["step"] = step
            self.history.append(stats)
            return stats
        n = len(halt.params)
        params, grads = halt.params, collector.grads
        excl = set(self.exclude)
        elig = [lambda i=i: torch.zeros_like(halt.masks[i]) if i in excl else halt.prunable(i) for i in range(n)]
        stats = {"step": step}
        wider = None
        if rms_backfill_cap is not None:
            if max_rms_wdw is None or not math.isfinite(rms_backfill_cap) or rms_backfill_cap <= max_rms_wdw:
                raise ValueError("The backfill RMS cap must exceed the primary cap")
            wider = elig.copy()
            stats.update(rms_backfill_cap=rms_backfill_cap, rms_backfill_n=0, rms_backfill_sum=0.0)

        def in_band(i, p, v, lower, upper):
            squared = p.float().square().mul_(v)
            return halt.prunable(i) & (squared > lower) & (squared <= upper)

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
                step_count = float(moment.get("step", 0))
                if "exp_avg_sq" not in moment or id(p) not in beta2 or step_count <= 0:
                    raise ValueError("The RMS wdw screen requires initialized Adam second moments")
                v = moment["exp_avg_sq"]
                correction = 1 - beta2[id(p)] ** step_count
                limit = max_rms_wdw ** 2 * correction
                # Compare |w| sqrt(v_hat) with the cap in squared units, one tensor at a time.
                elig[i] = lambda i=i, p=p, v=v, limit=limit: (
                    halt.prunable(i) & (v > 0) & (p.float().square().mul_(v) <= limit)
                )
                if wider is not None:
                    upper = rms_backfill_cap ** 2 * correction
                    wider[i] = lambda i=i, p=p, v=v, lo=limit, hi=upper: in_band(i, p, v, lo, hi)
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
            if sign > 0 and wider is not None and info["threshold"] is None:
                left = budget - info["sum"]
                count = None if self.max_count is None else self.max_count - info["n"]
                if left > self.noise_floor and (count is None or count > 0):
                    extra, more = select_budget(scores, wider, budget=left, max_count=count, floor=self.noise_floor)
                    for s, m in zip(select, extra, strict=True):
                        s |= m
                    del extra
                    stats.update(rms_backfill_n=more["n"], rms_backfill_sum=more["sum"],
                                 rms_backfill_thr=more["threshold"])
                    # The two disjoint bands have independent score cutoffs.
                    info["n"] += more["n"]
                    info["sum"] += more["sum"]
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
