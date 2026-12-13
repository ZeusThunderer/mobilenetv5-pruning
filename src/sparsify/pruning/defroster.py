"""Defrost (restore) pruned weights by expected one-step gain under Adam. First version; tuned in step 4.

A pruned weight sits at 0. If released, AdamW moves it by Δw = −lr·m̂/(√v̂+eps) (no decay at w=0), so the loss
changes by ≈ g·Δw. Expected gain = −g·Δw = lr·g·m̂/(√v̂+eps); only gain > 0 is worth restoring. g = EMA gradient
from the collector, m̂/v̂ = bias-corrected Adam moments (kept for pruned weights on purpose).
"""
from dataclasses import dataclass, field

import torch

from .collector import GradientsCollector
from .halt import HaltWeights
from .return_compensation import ReturnCompensation, plan_return_compensation
from .select import select_budget

RecentVictims = dict[int, tuple[torch.Tensor, torch.Tensor]]
RECENT_RETURN_PROBES = (.15, .20, .25, .30)


def _victim_items(victims):
    if not isinstance(victims, dict):
        raise TypeError("Recent victims require a map of tensor slots to sparse indices and values")
    for slot, pair in victims.items():
        if type(slot) is not int or slot < 0 or not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("Invalid recent victim tensor slot or sparse selection")
        indices, values = pair
        if (not isinstance(indices, torch.Tensor) or indices.dtype != torch.long or indices.ndim != 1
                or not isinstance(values, torch.Tensor) or not values.is_floating_point()
                or values.shape != indices.shape):
            raise ValueError("Recent victims require matching flat int64 indices and floating-point values")
        yield slot, indices, values


def _matrix(tensor):
    return tensor if tensor.ndim == 2 else tensor[:, :, 0, 0]


@dataclass
class Defroster:
    ratio: float = 0.5          # restore ≈ ratio × (removed since last defrost); schedule 0.5 → 0.75 → 0.9
    protect_ticks: int = 4      # restored weights can't be pruned again for this many prune ticks
    history: list = field(default_factory=list)
    pending_recent: tuple[int, RecentVictims] | None = field(default=None, repr=False)
    recent_gradient_prefix: tuple[int, int, dict[int, torch.Tensor]] | None = field(default=None, repr=False)
    recent_compensation: tuple[int, str, ReturnCompensation] | None = field(default=None, repr=False)
    restore_fraction: float = .5
    return_step_divisor: int = 1
    returned_updates: dict[int, torch.Tensor] = field(default_factory=dict, repr=False)
    _update_cache: tuple | None = field(default=None, init=False, repr=False)
    cadence_repair: dict | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if (type(self.restore_fraction) not in (int, float) or not 0 < self.restore_fraction <= .5
                or type(self.return_step_divisor) is not int or self.return_step_divisor not in (1, 2, 4)
                or self.return_step_divisor > 1 and not 0 < self.protect_ticks <= 255):
            raise ValueError("Invalid newly restored weight update policy")

    def _track_updates(self, masks):
        if self.return_step_divisor == 1:
            return
        for slot, mask in enumerate(masks):
            if mask is not None:
                indices = mask.flatten().nonzero().flatten()
                old = self.returned_updates.get(slot)
                self.returned_updates[slot] = indices if old is None else torch.cat((old.to(indices.device), indices)).unique()
        self._update_cache = None

    def clear_returned_updates(self):
        self.cadence_repair = None
        self.returned_updates = {}
        self._update_cache = None

    @torch.no_grad()
    def before_optimizer(self, halt):
        if self.return_step_divisor == 1 or not self.returned_updates:
            return ()
        if self._update_cache is None or halt.protection_updates != self._update_cache[0]:
            targets = []
            retained = {}
            for slot, ids in self.returned_updates.items():
                p = halt.params[slot]
                ids = ids.to(p.device)
                coords = torch.unravel_index(ids, p.shape)
                ticks = halt.protect[slot][coords]
                active = (ticks > 0) & ~halt.masks[slot][coords]
                keep = ids[active]
                if keep.numel():
                    retained[slot] = keep
                    multipliers = 1 / (1 + (self.return_step_divisor - 1) * ticks[active].float() / self.protect_ticks)
                    targets.append((p, tuple(coord[active] for coord in coords), multipliers))
            self.returned_updates = retained
            self._update_cache = halt.protection_updates, targets
        return [(p, coords, multiplier, p[coords]) for p, coords, multiplier in self._update_cache[1]]

    @staticmethod
    @torch.no_grad()
    def scale_optimizer_update(snapshots):
        for p, coords, multiplier, before in snapshots:
            p[coords] = before + multiplier * (p[coords] - before)

    def _last_recent_cut(self):
        return next((row["recent_cut_step"] for row in reversed(self.history) if "recent_cut_step" in row), -1)

    def stage_recent_victims(self, cut_step: int, victims: RecentVictims) -> None:
        """Queue one cut's verified original weights, keyed by their HaltWeights tensor slot."""
        if type(cut_step) is not int or cut_step <= self._last_recent_cut() or self.pending_recent is not None:
            raise ValueError("Cannot replace pending recent victims or stage an already consumed cut")
        copied = {slot: (indices.detach().clone(), values.detach().to(dtype=torch.float32, copy=True))
                  for slot, indices, values in _victim_items(victims)}
        self.pending_recent = cut_step, copied

    @torch.no_grad()
    def capture_recent_gradient_prefix(self, collector, cut_step: int, mask_step: int) -> None:
        """Snapshot only the pending victims' means at the last update before masking."""
        steps = mask_step - cut_step
        if (self.pending_recent is None or self.pending_recent[0] != cut_step
                or self.recent_gradient_prefix is not None or steps < 0 or steps != collector.steps
                or collector.beta != 0.):
            raise ValueError("Post-mask gradient prefix requires the pending cut and its full unweighted prefix")
        observed = {}
        if steps:
            for slot, indices, _ in _victim_items(self.pending_recent[1]):
                grad = _matrix(collector.grads[slot])
                ids = indices.to(grad.device)
                observed[slot] = grad[ids // grad.shape[1], ids % grad.shape[1]]
        self.recent_gradient_prefix = cut_step, steps, observed

    def verify_recent_gradient_prefix(self, collector, cut_step, step, *, expected_steps=None):
        prefix = self.recent_gradient_prefix
        if (not isinstance(prefix, tuple) or len(prefix) != 3 or type(prefix[0]) is not int or prefix[0] != cut_step
                or type(prefix[1]) is not int or not 0 <= prefix[1] <= collector.steps
                or collector.beta != 0. or collector.steps != step - cut_step
                or expected_steps is not None and prefix[1] != expected_steps):
            raise ValueError("Post-mask gradient prefix does not match the pending cut and collector window")
        _, steps, observed = prefix
        victims = self.pending_recent[1]
        if (not isinstance(observed, dict) or observed.keys() != (victims.keys() if steps else set())
                or any(not isinstance(grad, torch.Tensor) or grad.dtype != torch.float32
                       or grad.shape != victims[slot][0].shape for slot, grad in observed.items())):
            raise ValueError("Post-mask gradient prefix does not match the pending victim tensors")
        return steps, observed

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
                 n_removed: int, step: int | None = None, *, recent_cut_step: int | None = None,
                 recent_postmask_gradients: bool = False, recent_compensated_returns: bool = False) -> dict:
        n_target = round(self.ratio * n_removed)
        if recent_cut_step is not None:
            return self._defrost_recent(halt, collector, optimizer, n_removed, max(0, n_target), step,
                                        recent_cut_step, recent_postmask_gradients, recent_compensated_returns)
        if n_target <= 0:
            return {"step": step, "restored": 0}
        gains = self.gain_fns(halt, collector, optimizer)
        masks, info = select_budget(gains, halt.masks, max_count=n_target, floor=0.0, largest=True)
        n = halt.restore(masks, self.protect_ticks)
        self._track_updates(masks)
        stats = {"step": step, "restored": n, "target": n_target, "gain_sum": info["sum"]}
        self.history.append(stats)
        return stats

    def _defrost_recent(self, halt, collector, optimizer, n_removed, target, step, cut_step, postmask, compensated):
        pending = self.pending_recent
        if (type(cut_step) is not int or type(step) is not int or step <= cut_step
                or not isinstance(pending, tuple) or len(pending) != 2 or type(pending[0]) is not int
                or pending[0] != cut_step or cut_step <= self._last_recent_cut()):
            raise ValueError("Recent defrost requires the pending cut at its expected earlier step")
        if collector.steps < 1:
            raise ValueError("Recent defrost requires fresh training gradients after the cut")
        victims = sorted(_victim_items(pending[1]))
        if sum(indices.numel() for _, indices, _ in victims) != n_removed:
            raise ValueError("Recent victim count differs from weights removed since the previous defrost")
        prefix_steps, prefix = self.verify_recent_gradient_prefix(collector, cut_step, step) if postmask else (0, {})
        postmask_steps = collector.steps - prefix_steps
        if postmask_steps < 1:
            raise ValueError("Recent defrost requires training gradients after masking")
        saved = self.recent_compensation
        if (saved is not None) != bool(compensated and prefix_steps) or saved is not None and saved[0] != cut_step:
            raise ValueError("Recent compensation does not match the pending post-mask return")

        candidates = []
        for slot, indices, values in victims:
            if slot >= len(halt.params) or slot >= len(collector.grads):
                raise ValueError("Recent victim slot is outside the current model")
            param, grad = halt.params[slot], collector.grads[slot]
            if not (param.ndim == 2 or param.ndim == 4 and param.shape[2:] == (1, 1)):
                raise ValueError("Recent defrost requires linear or pointwise convolution weights")
            if grad.dtype != torch.float32 or grad.shape != param.shape or values.dtype != torch.float32:
                raise ValueError("Recent defrost requires matching FP32 originals and gradients")
            indices, originals = indices.to(param.device), values.to(param.device)
            if (not torch.all((indices >= 0) & (indices < param.numel()))
                    or indices.unique().numel() != indices.numel()
                    or not torch.all(torch.isfinite(originals) & (originals != 0))):
                raise ValueError("Recent defrost has invalid or duplicate victim indices or originals")
            row, col = indices // param.shape[1], indices % param.shape[1]
            if not torch.all(_matrix(halt.masks[slot])[row, col] & (_matrix(param)[row, col] == 0)):
                raise ValueError("Recent defrost victims must still be halted at zero")

            restart = (originals * self.restore_fraction).to(param.dtype)
            gradient = _matrix(grad)[row, col]
            if prefix_steps:
                # Subtract the live part of the unweighted mean without touching the full collector.
                gradient.mul_(collector.steps).add_(prefix[slot].to(gradient.device), alpha=-prefix_steps)
                gradient.div_(postmask_steps)
            benefit = -restart.double() * gradient
            helpful = torch.isfinite(benefit) & (benefit > 0)
            candidates.append((slot, row[helpful], col[helpful], restart[helpful], benefit[helpful]))

        recent, restarted, benefit, prefixes = self._select_recent(candidates, target, n_removed)
        correction, corrected, correction_cost, correction_benefit = {}, 0, 0., 0.
        if saved is not None:
            correction, corrected, correction_cost, correction_benefit = plan_return_compensation(
                saved[2], recent, halt, collector, prefix_steps,
            )
        remaining = target - restarted
        masks, gain_sum = [None] * len(halt.params), 0.
        if remaining:
            # Keep full eligibility masks transient, as the Adam selector runs per tensor.
            def eligible(slot):
                halted = halt.masks[slot]
                if slot in recent:
                    row, col, _, _ = recent[slot]
                    halted = halted.clone()
                    _matrix(halted)[row, col] = False
                return halted

            gains = self.gain_fns(halt, collector, optimizer)
            masks, info = select_budget(gains, [lambda slot=slot: eligible(slot) for slot in range(len(halt.params))],
                                        max_count=remaining, floor=0., largest=True)
            gain_sum = info["sum"]
        for slot, (row, col, _, _) in recent.items():
            if masks[slot] is None:
                masks[slot] = torch.zeros_like(halt.masks[slot])
            _matrix(masks[slot])[row, col] = True

        restored = halt.restore(masks, self.protect_ticks)
        self._track_updates(masks)
        for slot, (row, col, value, _) in recent.items():
            _matrix(halt.params[slot])[row, col] = value
        for slot, (indices, value) in correction.items():
            weight = _matrix(halt.params[slot])
            weight[indices // weight.shape[1], indices % weight.shape[1]] = value
        stats = {"step": step, "restored": restored, "target": target, "gain_sum": gain_sum,
                 "recent_cut_step": cut_step, "recent_gradient_steps": collector.steps,
                 "recent_restarted": restarted, "recent_signed_benefit": benefit,
                 "recent_benefit_prefixes": prefixes}
        if postmask:
            stats["recent_postmask_gradient_steps"] = postmask_steps
        if compensated:
            stats.update(recent_compensated_returns=corrected, recent_compensation_cost=correction_cost,
                         recent_compensation_benefit=correction_benefit)
        if self.restore_fraction != .5:
            stats["restore_fraction"] = self.restore_fraction
        if self.return_step_divisor != 1:
            stats["return_step_divisor"] = self.return_step_divisor
        self.history.append(stats)
        self.pending_recent = None
        self.recent_gradient_prefix = None
        self.recent_compensation = None
        return stats

    @staticmethod
    def _select_recent(candidates, target, removed):
        if not candidates or not target:
            return {}, 0, 0., []
        scores = torch.cat([group[4] for group in candidates])
        ranked = scores.argsort(descending=True, stable=True)[:target]
        if not ranked.numel():
            return {}, 0, 0., []
        selected = ranked.sort().values
        # Report how much of the observed signed benefit smaller return counts retain.
        probes = [(ratio, round(removed * ratio)) for ratio in RECENT_RETURN_PROBES]
        probes = [(ratio, count) for ratio, count in probes if 0 < count <= ranked.numel()]
        total = scores[selected].sum().reshape(1)
        if probes:
            ends = ranked.new_tensor([count - 1 for _, count in probes])
            total = torch.cat((total, scores[ranked].cumsum(0)[ends]))
        benefit, *observed = total.tolist()
        prefixes = [{"fraction": ratio, "count": count, "signed_benefit": value}
                    for (ratio, count), value in zip(probes, observed, strict=True)]
        ends = selected.new_tensor([group[4].numel() for group in candidates]).cumsum(0)
        counts = torch.searchsorted(selected, ends).diff(prepend=ends.new_zeros(1)).tolist()
        recent, start = {}, 0
        for (slot, row, col, value, score), ids in zip(candidates, selected.split(counts), strict=True):
            if ids.numel():
                local = ids - start
                recent[slot] = row[local], col[local], value[local], score[local]
            start += score.numel()
        return recent, selected.numel(), benefit, prefixes

    def state_dict(self) -> dict:
        result = {"ratio": self.ratio, "protect_ticks": self.protect_ticks, "history": self.history}
        if self.pending_recent is not None:
            result["pending_recent"] = self.pending_recent
        if self.recent_gradient_prefix is not None:
            result["recent_gradient_prefix"] = self.recent_gradient_prefix
        if self.recent_compensation is not None:
            result["recent_compensation"] = self.recent_compensation
        if self.cadence_repair is not None:
            result["cadence_repair"] = self.cadence_repair
        if self.returned_updates:
            result["returned_updates"] = self.returned_updates
        return result

    def load_state_dict(self, d: dict) -> None:
        for key in ("ratio", "protect_ticks", "history"):
            if key in d:
                setattr(self, key, d[key])
        self.cadence_repair = d.get("cadence_repair")
        self.pending_recent = d.get("pending_recent")
        self.recent_gradient_prefix = d.get("recent_gradient_prefix")
        self.recent_compensation = d.get("recent_compensation")
        saved = d.get("returned_updates", {})
        if isinstance(saved, list):
            cohorts = {}
            for _, indices in saved:
                for slot, ids in indices.items():
                    cohorts.setdefault(slot, []).append(ids)
            saved = {slot: torch.cat(parts).unique() for slot, parts in cohorts.items()}
        self.returned_updates = saved
        self._update_cache = None
