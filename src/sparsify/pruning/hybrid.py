"""Fresh signed training gradients with activation and Adam risk constraints."""
import math
import time
from collections import Counter

import torch

from ..models.params import prunable
from .block_reconstruction import sparse_survivor_update
from .lamp import LampMask, calibrate, live_count
from .reconstruction import BLOCK, block_gram, cap_row_cuts, sample_inputs

GATHER = 75
FADE = 50
PERIOD = GATHER + FADE
MIN_CUT = 75_000
BUDGET = .05
ROW_FLOOR = 16


def projection(name, group):
    return name.split(".attn.")[-1].split(".")[0] if group == "attn" else group


def residual_choice(weights, ids, extra, gradient, gram, check):
    """Compare equal-size masks within the protected shortlist of one layer."""
    def fit(proposed):
        return sparse_survivor_update(weights, proposed, gradient, gram, check, residual=True)

    baseline = fit(ids)
    cost = float(baseline[2])
    if not math.isfinite(cost):
        raise ValueError("Nonfinite residual on the protected mask")
    start = time.monotonic()
    chosen, result = ids, baseline
    if len(extra):
        # A joint solve ranks candidates. Resolve the actual subset before
        # using it because a survivor of the subset may have been a victim.
        pool = torch.cat((ids, extra[:len(ids)]))
        scores = fit(pool)[3]
        proposal = pool[scores.topk(len(ids), largest=False).indices]
        fitted = fit(proposal)
        if float(fitted[2]) < cost:
            chosen, result = proposal, fitted
    return chosen, result[:2], cost, float(result[2]), time.monotonic() - start


def protected_candidates(cost, energy, live, allowed, initial, ordinal):
    """Reserve a survivor in every occupied column and reconstruction group.

    A cumulative 1% quota per fade is rounded down from the original fan-in.
    No fractional allowance is spent twice when a trajectory resumes.
    """
    rows, width = live.shape
    counts = live.sum(1)
    if ordinal < 1 or initial.shape != counts.shape or (counts > initial).any():
        raise ValueError("Invalid reference row counts")
    valid = allowed & live & torch.isfinite(cost)
    before = valid.sum()
    valid &= (counts > ROW_FLOOR)[:, None]
    after_floor = valid.sum()
    priority = energy.masked_fill(~live, -torch.inf)
    valid.scatter_(0, priority.argmax(0, keepdim=True), False)
    after_columns = valid.sum()
    # Reserve one live anchor even when several victims in a group are proposed together.
    groups = torch.nn.functional.pad(priority, (0, -width % BLOCK), value=-torch.inf)
    anchors = groups.reshape(rows, -1, BLOCK).argmax(2)
    anchors += torch.arange(anchors.shape[1], device=live.device) * BLOCK
    valid.scatter_(1, anchors, False)
    after_groups = valid.sum()
    limits = (initial * ordinal // 100 - (initial - counts)).clamp_min(0)
    limits = torch.minimum(limits, (counts - ROW_FLOOR).clamp_min(0))
    k = min(width, max(1, width * ordinal // 100))
    values, ids = cost.masked_fill(~valid, torch.inf).topk(k, dim=1, largest=False)
    keep = torch.isfinite(values) & (torch.arange(k, device=live.device) < limits[:, None])
    return torch.zeros_like(valid).scatter_(1, ids, keep), torch.stack(
        (before, after_floor, after_columns, after_groups, keep.sum()))


def eligible(it):
    return (it.name.startswith(("blocks.2.", "blocks.3.")) and it.group in ("pw", "attn")
            and (it.param.ndim == 2 or it.param.shape[-2:] == (1, 1)))


@torch.no_grad()
def calibration_with_grams(model, batches):
    """Use the same four training batches as the RMS calibration, split by batch parity."""
    modules = dict(model.named_modules())
    stats = {}
    handles = []

    def hook(name):
        def capture(module, inputs):
            gram = block_gram(sample_inputs(module, inputs, samples=1024).float())
            panels = stats.setdefault(name, [None, None])
            if panels[panel] is None:
                panels[panel] = gram
            else:
                panels[panel].add_(gram)
        return capture

    def stream():
        nonlocal panel
        for i, batch in enumerate(batches):
            panel = i % 2
            yield batch

    panel = 0
    try:
        for item in prunable(model):
            if eligible(item):
                module = modules[item.name.rsplit(".", 1)[0]]
                handles.append(module.register_forward_pre_hook(hook(item.name)))
        scales = calibrate(model, stream(), gradients=False)
    finally:
        for handle in handles:
            handle.remove()
    for name, panels in stats.items():
        if any(x is None for x in panels):
            raise ValueError("Both training panels are required")
        scales[name] = (*scales[name], *panels)
    return scales


class SignedWindow:
    """Gather exactly one fresh window before each fade. Do not mix in gradients from a fade."""

    def __init__(self, mask):
        self.items = [it for it in mask.items if eligible(it)]
        self.grads = [torch.zeros_like(it.param, dtype=torch.float32) for it in self.items]
        self.count = 0
        self.transfers = {}
        self.initial = {}

    @torch.no_grad()
    def __call__(self):
        if self.count >= GATHER:
            raise ValueError("Unconsumed gradient window")
        torch._foreach_add_(self.grads, [it.param.grad for it in self.items])
        self.count += 1

    @torch.no_grad()
    def select(self, mask, optimizer, scales, count, conservative=False, stage2_cap=None,
               *, ordinal=0, allocation=0, rerank=None):
        if self.count != GATHER or mask.pending or count < MIN_CUT:
            raise ValueError("A full fresh window and a complete dose are required")
        parts = []
        coverage = []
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
            if ordinal:
                if ordinal == 1:
                    self.initial[it.name] = live.sum(1)
                if allocation:
                    # A failed cut changes the ordering toward less depleted layers
                    # and better populated local reconstruction groups.
                    density = live.float().mean().clamp_min(.01)
                    cost = cost * (1 + .1 * allocation / density)
                    if allocation >= 2:
                        n = torch.nn.functional.pad(live, (0, -w.shape[1] % BLOCK))
                        n = n.view(len(w), -1, BLOCK).sum(2).clamp_min(1)
                        cost *= (1 + 4 / n).repeat_interleave(BLOCK, 1)[:, :w.shape[1]]
                valid, sizes = protected_candidates(cost, energy, live, allowed, self.initial[it.name], ordinal)
                coverage.append(sizes)
            else:
                valid = cap_row_cuts(cost, live, allowed & torch.isfinite(cost), .01)
            ids = valid.flatten().nonzero().flatten()
            if not len(ids):
                continue
            n = min(len(ids), int(.12 * count))
            lows, idx = cost.flatten()[ids].topk(n, largest=False)
            ids = ids[idx]
            parts.append((it, ids, lows, signed.flatten()[ids]))
        unused = {} if rerank is not None else None
        info = allocate(mask, parts, count, conservative, stage2_cap, unused=unused)
        if coverage:
            names = ("before", "after_floor", "after_columns", "after_groups", "before_topk")
            info["candidates"] = dict(zip(names, torch.stack(coverage).sum(0).tolist(), strict=True))
            info.update(ordinal=ordinal, allocation=allocation, row_floor=ROW_FLOOR)
        if mask.pending:
            breakdown = {}
            spend = original = retained = overhead = 0.
            replaced = 0
            for it, grad in zip(self.items, self.grads, strict=True):
                if it.name not in mask.pending:
                    continue
                if len(scales[it.name]) != 4:
                    if unused is not None:
                        raise ValueError("Missing training panels for protected reranking")
                    continue
                _, _, gram, check = scales[it.name]
                w, g = it.param.flatten(1), grad.flatten(1) / GATHER
                victims = mask.pending[it.name]
                if unused is None:
                    ids, delta = sparse_survivor_update(w, victims, g, gram, check)
                else:
                    extra = unused[it.name] if rerank else victims[:0]
                    victims, (ids, delta), before, after, seconds = residual_choice(
                        w, victims, extra, g, gram, check)
                    signed = w.view(-1)[victims] * g.view(-1)[victims]
                    if (mask.zeros[it.name].view(-1)[victims].any() or not (signed > 1e-8).all()
                            or len(victims) != len(mask.pending[it.name])):
                        raise ValueError("Invalid replacement in protected shortlist")
                    mask.pending[it.name] = victims
                    amount = float(signed.sum(dtype=torch.float64))
                    spend += amount
                    original += before
                    retained += after
                    replaced += int(after < before)
                    overhead += seconds
                    key = f"{it.name.split('.')[1]}/{projection(it.name, it.group)}"
                    entry = breakdown.setdefault(key, {"removed": 0, "signed_sum": 0., "before": 0., "after": 0.})
                    entry["removed"] += len(victims)
                    entry["signed_sum"] += amount
                    entry["before"] += before
                    entry["after"] += after
                if len(ids):
                    self.transfers[it.name] = (it.param.view(-1), ids, delta / FADE)
            if unused is not None:
                if not 0 < spend <= BUDGET or retained > original:
                    raise ValueError("Residual selector violated the original budget")
                for it, ids, _, _ in parts:
                    key = f"{it.name.split('.')[1]}/{projection(it.name, it.group)}"
                    entry = breakdown.setdefault(key, {"removed": 0, "signed_sum": 0., "before": 0., "after": 0.})
                    entry["shortlist"] = entry.get("shortlist", 0) + len(ids)
                info.update(signed_sum=spend, residual_before=original, residual_after=retained,
                            reranked_layers=replaced, rerank_seconds=overhead if rerank else 0.,
                            rerank=rerank, projections=breakdown)
            info["compensated"] = sum(len(v[1]) for v in self.transfers.values())
        self.count = 0
        torch._foreach_zero_(self.grads)
        return info

    @torch.no_grad()
    def transfer(self, remaining):
        for param, ids, increment in self.transfers.values():
            param[ids] += increment
        if remaining == 1:
            self.transfers.clear()


@torch.no_grad()
def allocate(mask, parts, count, conservative, stage2_cap=None, *, unused=None):
    """Select the cheapest full cut subject to a Stage 2 cap, then atomically stage it."""
    if mask.pending or count < MIN_CUT:
        raise ValueError("Invalid pending selection")
    fraction = (.10 if conservative else .20) if stage2_cap is None else stage2_cap
    if not 0 < fraction <= .25:
        raise ValueError("Invalid Stage 2 fraction")
    limit = int(count * fraction)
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
            if unused is not None:
                unused[it.name] = ids[~use]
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
    return dict(info, signed_sum=spend, groups=dict(groups), stage2_limit=limit,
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
