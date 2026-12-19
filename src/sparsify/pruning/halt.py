"""Persistent pruning mask + post-defrost protection (extension of the seminar's HaltWeights)."""
import torch


class HaltWeights:
    """`masks[i]` True = weight is pruned (held at exactly 0). `protect[i]` > 0 = not prunable for that many ticks.

    Usage per step: `optimizer.step()` → `apply()` (re-zero what the optimizer moved, incl. weight decay).
    Adam moments of pruned weights are left alone: the defroster needs them.
    """

    def __init__(self, params: list[torch.Tensor]):
        self.params = params
        self.masks = [torch.zeros_like(p, dtype=torch.bool) for p in params]
        self.protect = [torch.zeros_like(p, dtype=torch.uint8) for p in params]
        self.protection_updates = 0

    @torch.no_grad()
    def apply(self) -> None:
        for p, m in zip(self.params, self.masks, strict=True):
            p.masked_fill_(m, 0)

    @torch.no_grad()
    def prune(self, select: list[torch.Tensor | None]) -> int:
        n = 0
        for p, m, s in zip(self.params, self.masks, select, strict=True):
            if s is None:
                continue
            m |= s
            p.masked_fill_(s, 0)
            n += int(s.sum())
        return n

    @torch.no_grad()
    def restore(self, select: list[torch.Tensor | None], protect_ticks: int) -> int:
        """Unmask (weights restart from 0 and are trained again); protect them for `protect_ticks` prune ticks."""
        n = 0
        for m, pr, s in zip(self.masks, self.protect, select, strict=True):
            if s is None:
                continue
            m &= ~s
            pr.masked_fill_(s, min(protect_ticks, 255))
            n += int(s.sum())
        return n

    @torch.no_grad()
    def tick(self) -> None:
        for pr in self.protect:
            pr.sub_((pr > 0).to(torch.uint8))
        self.protection_updates += 1

    @torch.no_grad()
    def rebase_protection(self, old_interval: int, new_interval: int) -> None:
        if old_interval == new_interval:
            return
        for pr in self.protect:
            steps = (pr.to(torch.int32) + 1) * old_interval
            ticks = (steps + new_interval - 1) // new_interval - 1
            if (ticks > 255).any():
                raise ValueError("Rescaled protection counter exceeds uint8 capacity")
            pr.copy_(ticks.masked_fill_(pr == 0, 0))
        self.protection_updates += 1

    def prunable(self, i: int) -> torch.Tensor:
        """Bool mask of weights the pruner may remove now: alive and not protected."""
        return ~self.masks[i] & (self.protect[i] == 0)

    def n_pruned(self) -> int:
        return sum(int(m.sum()) for m in self.masks)

    def n_total(self) -> int:
        return sum(m.numel() for m in self.masks)

    def state_dict(self) -> dict:
        return {"masks": self.masks, "protect": self.protect}

    def load_state_dict(self, d: dict) -> None:
        for dst, src in zip(self.masks + self.protect, d["masks"] + d["protect"], strict=True):
            dst.copy_(src)
        self.protection_updates += 1
