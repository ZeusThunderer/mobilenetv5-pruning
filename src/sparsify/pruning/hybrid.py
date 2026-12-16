"""Fresh signed training gradients with activation and Adam risk constraints."""
from collections import Counter

import torch

from .lamp import LampMask, live_count
from .reconstruction import cap_row_cuts

GATHER = 75
FADE = 50
PERIOD = GATHER + FADE
MIN_CUT = 75_000
BUDGET = .05


def eligible(it):
    return (it.name.startswith(("blocks.2.", "blocks.3.")) and it.group in ("pw", "attn")
            and (it.param.ndim == 2 or it.param.shape[-2:] == (1, 1)))


class SignedWindow:
    """Gather exactly one fresh window before each fade. Do not mix in gradients from a fade."""

    def __init__(self, mask):
        self.items = [it for it in mask.items if eligible(it)]
        self.grads = [torch.zeros_like(it.param, dtype=torch.float32) for it in self.items]
        self.count = 0

    @torch.no_grad()
    def __call__(self):
        if self.count >= GATHER:
            raise ValueError("Unconsumed gradient window")
        torch._foreach_add_(self.grads, [it.param.grad for it in self.items])
        self.count += 1

    @torch.no_grad()
    def select(self, mask, optimizer, scales, count, conservative=False):
        if self.count != GATHER or mask.pending or count < MIN_CUT:
            raise ValueError("A full fresh window and a complete dose are required")
        parts = []
        for it, grad in zip(self.items, self.grads, strict=True):
            state = optimizer.state[it.param]
            v = state["exp_avg_sq"].flatten(1)
            w = it.param.detach().flatten(1)
            if w.dtype != torch.float32 or v.dtype != w.dtype:
                raise ValueError("Hybrid ranking requires fp32 parameters and moments")
            live = w != 0
            signed = w * (grad.flatten(1) / GATHER)
            # Even the worst possible selected prefix must respect the signed budget.
            allowed = live & (signed > 1e-8) & (signed <= (BUDGET - 1e-7) / count)
            energy = (w * scales[it.name][0]).square()
            allowed.scatter_(1, energy.argmax(1, keepdim=True), False)
            allowed &= live.sum(1, keepdim=True) > 1
            relative = energy * live.sum(1, keepdim=True) / energy.sum(1, keepdim=True).clamp_min(1e-30)
            # Use a smooth penalty rather than the old eligibility cliff at 3.2e-5.
            risk = w.square() * v / (1 - .98 ** state["step"].float())
            cost = risk / (3.2e-5 ** 2) + (2. if conservative else 1.) * relative
            valid = cap_row_cuts(cost, live, allowed & torch.isfinite(cost), .01)
            ids = valid.flatten().nonzero().flatten()
            if not len(ids):
                continue
            n = min(len(ids), int(.12 * count))
            lows, idx = cost.flatten()[ids].topk(n, largest=False)
            ids = ids[idx]
            parts.append((it, ids, lows, signed.flatten()[ids]))
        self.count = 0
        torch._foreach_zero_(self.grads)
        return allocate(mask, parts, count, conservative)


@torch.no_grad()
def allocate(mask, parts, count, conservative):
    """Select the cheapest full cut subject to a Stage 2 cap, then atomically stage it."""
    if mask.pending or count < MIN_CUT:
        raise ValueError("Invalid pending selection")
    limit = int(count * (.10 if conservative else .20))
    chosen = {}
    groups = Counter()
    spend = 0.
    pool = 0
    for stage2, maximum in ((True, limit), (False, count)):
        subset = [p for p in parts if p[0].name.startswith("blocks.2.") == stage2]
        if not subset:
            continue
        scores = torch.cat([p[2] for p in subset])
        n = min(maximum, len(scores))
        pool += n
        indices = scores.topk(n, largest=False).indices
        chosen[stage2] = (subset, scores, indices)
    info = {"pool": pool, "requested": count}
    if pool < count:
        return info
    costs = torch.cat([s[i] for _, s, i in chosen.values()])
    selected = torch.zeros_like(costs, dtype=torch.bool)
    selected[costs.topk(count, largest=False).indices] = True
    pending = {}
    for (subset, scores, indices), keep in zip(
            chosen.values(), selected.split([len(p[2]) for p in chosen.values()]), strict=True):
        used = torch.zeros_like(scores, dtype=torch.bool)
        used[indices[keep]] = True
        for (it, ids, _, signed), use in zip(subset, used.split([len(p[1]) for p in subset]), strict=True):
            ids = ids[use]
            if not len(ids):
                continue
            if (mask.zeros[it.name].flatten()[ids].any() or not (signed[use] > 1e-8).all()
                    or it.param.flatten()[ids].eq(0).any()):
                raise ValueError("Invalid signed coordinates")
            spend += float(signed[use].sum(dtype=torch.float64))
            groups[it.group] += len(ids)
            pending[it.name] = ids
    if sum(map(len, pending.values())) != count or not 0 < spend <= BUDGET or live_count(mask.items) != mask.live:
        raise ValueError("Invalid signed dose or physical mask")
    mask.pending = pending
    return dict(info, signed_sum=spend, groups=dict(groups),
                stage2=sum(len(v) for k, v in pending.items() if k.startswith("blocks.2.")))


@torch.no_grad()
def group_probe(model, images, labels, scales, count=8192):
    """Compare equal abrupt edits on training data only, restoring every original coordinate."""
    import torch.nn.functional as F

    mask = LampMask(model)
    groups = {it.group for it in mask.items}

    def forward():
        with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda):
            return torch.cat([model(x).float() for x in images.split(32)])

    reference = forward()
    result = {"base_ce": float(F.cross_entropy(reference, labels)), "count": count, "n": len(labels)}
    for group in ("pw", "msfa", "classifier"):
        mask.protected = groups - {group}
        mask.cut(mask.live - count, scales=scales, gradual=True)
        changed = []
        try:
            for it in mask.items:
                if it.name in mask.pending:
                    ids = mask.pending[it.name]
                    flat = it.param.view(-1)
                    changed.append((flat, ids, flat[ids]))
                    flat[ids] = 0
            logits = forward()
            result[group] = {"ce": float(F.cross_entropy(logits, labels)),
                             "kl": float(F.kl_div(logits.log_softmax(1), reference.softmax(1),
                                                  reduction="batchmean"))}
        finally:
            for flat, ids, values in changed:
                flat[ids] = values
            mask.pending.clear()
    return result
