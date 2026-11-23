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
        self.grads = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        self.grads_sqr = [torch.zeros_like(p, dtype=torch.float32) for p in params] if collect_sqr else None

    @torch.no_grad()
    def reset(self) -> None:
        """Start a new gradient window without changing the buffers or beta."""
        if self.grads:
            torch._foreach_zero_(self.grads)
        if self.grads_sqr:
            torch._foreach_zero_(self.grads_sqr)
        self.steps = 0

    @torch.no_grad()
    def collect(self) -> None:
        pairs = [(g, p.grad) for g, p in zip(self.grads, self.params, strict=True) if p.grad is not None]
        if not pairs:
            return
        self.steps += 1
        b = max(1.0 / self.steps, self.beta)
        dst, src = [g for g, _ in pairs], [s.float() for _, s in pairs]
        torch._foreach_lerp_(dst, src, b)
        if self.grads_sqr is not None:
            sq = [s for s, (_, p) in zip(self.grads_sqr, zip(self.grads, self.params, strict=True), strict=True)
                  if p.grad is not None]
            torch._foreach_lerp_(sq, torch._foreach_mul(src, src), b)

    def std(self) -> list[torch.Tensor]:
        assert self.grads_sqr is not None, "collect_sqr=False"
        return [(s - g.square()).clamp_(min=0).sqrt_() for g, s in zip(self.grads, self.grads_sqr, strict=True)]

    def state_dict(self) -> dict:
        return {"beta": self.beta, "steps": self.steps, "grads": self.grads, "grads_sqr": self.grads_sqr}

    def load_state_dict(self, d: dict) -> None:
        self.beta, self.steps = d["beta"], d["steps"]
        for dst, src in zip(self.grads, d["grads"], strict=True):
            dst.copy_(src)
        if self.grads_sqr is not None and d["grads_sqr"] is not None:
            for dst, src in zip(self.grads_sqr, d["grads_sqr"], strict=True):
                dst.copy_(src)
