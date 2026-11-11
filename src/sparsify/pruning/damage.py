"""Deliberate damage for pipeline validation (step 2.5 b): break the net, check the same pipeline recovers it."""
import torch

from .halt import HaltWeights


@torch.no_grad()
def magnitude_masks(params: list[torch.Tensor], fraction: float) -> list[torch.Tensor]:
    """Per tensor, the `fraction` of weights with the smallest |w| (exact count, ties broken by topk).

    Per tensor, not global: layer scales differ by orders of magnitude, and a global cut would empty some layers.
    """
    out = []
    for p in params:
        k = int(fraction * p.numel())
        m = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        if k:
            m[p.detach().abs().flatten().topk(k, largest=False, sorted=False).indices] = True
        out.append(m.view_as(p))
    return out


def apply(spec: str, halt: HaltWeights) -> dict:
    """`spec` = "magnitude:<fraction>". Pruned weights go into the mask, so they stay 0 while training."""
    kind, _, arg = spec.partition(":")
    if kind != "magnitude":
        raise ValueError(f"unknown damage {spec!r}")
    n = halt.prune(magnitude_masks(halt.params, float(arg)))
    return {"method": kind, "fraction": float(arg), "n": n, "of": halt.n_total()}
