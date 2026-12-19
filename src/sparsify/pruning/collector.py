"""EMA of gradients in fp32 (port of the seminar's GradientsCollector)."""
import torch


class GradientsCollector:
    """g ← (1−b)·g + b·grad with b = max(1/steps, beta): a plain mean for the first 1/beta steps, then an EMA.

    Call `collect()` after `backward()` and before `optimizer.step()`.
    """

    def __init__(self, params: list[torch.Tensor], beta: float, collect_sqr: bool = False):
        self.params = params
        self.beta = beta
        self.steps = 0
        self.revision = 0
        self.grads = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        self.grads_sqr = [torch.zeros_like(p, dtype=torch.float32) for p in params] if collect_sqr else None
        self.panel_indices = ()
        self.panel_half = 0
        self.panel_history = {}

    def configure_panels(self, indices, window: int) -> None:
        indices = tuple(indices)
        if (self.beta != 0. or window < 2 or window % 2 or not indices
                or indices != tuple(sorted(set(indices))) or not 0 <= indices[0] <= indices[-1] < len(self.params)):
            raise ValueError("Training panels require an even, unweighted gradient window and valid layers")
        self.panel_indices, self.panel_half = indices, window // 2
        if self.panel_history and (self.panel_history["layers"], self.panel_history["half"]) != (indices, self.panel_half):
            raise ValueError("Saved training panels use different layers or window length")

    @property
    def panels_ready(self) -> bool:
        return (self.panel_half > 0 and self.steps == 2 * self.panel_half
                and self.panel_history.get("second_n") == self.panel_half)

    @torch.no_grad()
    def reset(self) -> None:
        """Start a new gradient window without changing the buffers or beta."""
        self.revision += 1
        if self.grads:
            torch._foreach_zero_(self.grads)
        if self.grads_sqr:
            torch._foreach_zero_(self.grads_sqr)
        self.steps = 0
        self.panel_history = {}

    @torch.no_grad()
    def collect(self, *, track_panels=True) -> None:
        pairs = [(g, p.grad) for g, p in zip(self.grads, self.params, strict=True) if p.grad is not None]
        if not pairs:
            return
        self.revision += 1
        self.steps += 1
        b = max(1.0 / self.steps, self.beta)
        dst, src = [g for g, _ in pairs], [s.float() for _, s in pairs]
        torch._foreach_lerp_(dst, src, b)
        if self.grads_sqr is not None:
            sq = [s for s, (_, p) in zip(self.grads_sqr, zip(self.grads, self.params, strict=True), strict=True)
                  if p.grad is not None]
            torch._foreach_lerp_(sq, torch._foreach_mul(src, src), b)
        if self.panel_half and track_panels:
            self._collect_panels()

    def _collect_panels(self) -> None:
        if self.steps > 2 * self.panel_half:
            return
        gradients = [self.params[i].grad for i in self.panel_indices]
        if any(grad is None or grad.dtype != torch.float32 for grad in gradients):
            self.panel_history = {}
            return
        if self.steps == 1:
            self.panel_history = {"layers": self.panel_indices, "half": self.panel_half,
                                  "first": {}, "second": {}, "second_n": 0}
        if not self.panel_history:
            return
        if self.steps == self.panel_half:
            for i in self.panel_indices:
                g = self.grads[i]
                self.panel_history["first"][i] = torch.where(g.isfinite(), g.sign(), 0.).to(torch.int8)
        if self.steps > self.panel_half:
            second = self.panel_history["second"]
            n = self.steps - self.panel_half
            if self.panel_history["second_n"] != n - 1:
                self.panel_history = {}
                return
            if n == 1:
                second.update((i, g.clone()) for i, g in zip(self.panel_indices, gradients, strict=True))
            else:
                torch._foreach_lerp_([second[i] for i in self.panel_indices], gradients, 1. / n)
            self.panel_history["second_n"] = n

    def std(self) -> list[torch.Tensor]:
        assert self.grads_sqr is not None, "collect_sqr=False"
        return [(s - g.square()).clamp_(min=0).sqrt_() for g, s in zip(self.grads, self.grads_sqr, strict=True)]

    def state_dict(self) -> dict:
        return {"beta": self.beta, "steps": self.steps, "grads": self.grads, "grads_sqr": self.grads_sqr,
                **({"panels": self.panel_history} if self.panel_history else {})}

    def load_state_dict(self, d: dict) -> None:
        self.revision += 1
        self.beta, self.steps = d["beta"], d["steps"]
        for dst, src in zip(self.grads, d["grads"], strict=True):
            dst.copy_(src)
        if self.grads_sqr is not None and d["grads_sqr"] is not None:
            for dst, src in zip(self.grads_sqr, d["grads_sqr"], strict=True):
                dst.copy_(src)
        panels = d.get("panels")
        self.panel_history = {**panels, **{
            group: {i: observed.to(self.params[i].device, copy=True) for i, observed in panels[group].items()}
            for group in ("first", "second")
        }} if panels else {}
