"""Signed pruning of disjoint input pairs, with optional least-squares compensation."""
import math

import torch
from torch.nn.functional import pad

from .adaptive import adaptive_masks
from .block_reconstruction import fit_block_survivors

BLOCK = 64


def block_gram(samples):
    """Uncentred input second moments. Each block contains at most 64 channels."""
    x = pad(samples.detach().float(), (0, -samples.shape[-1] % BLOCK))
    x = x.reshape(x.shape[0], -1, BLOCK).transpose(0, 1)
    with torch.autocast(x.device.type, enabled=False):
        return x.transpose(1, 2).bmm(x)


def channel_pairs(gram, width):
    """Pair strongest absolute correlations without reusing an input within a block."""
    diagonal = gram.diagonal(dim1=1, dim2=2)
    norm = diagonal.clamp_min(0).sqrt()
    correlation = gram.abs() / (norm.unsqueeze(2) * norm.unsqueeze(1)).clamp_min(1e-30)
    score = torch.triu(correlation, diagonal=1).nan_to_num(0., posinf=0.)
    channel = torch.arange(BLOCK, device=gram.device)
    valid = (torch.arange(len(gram), device=gram.device)[:, None] * BLOCK + channel < width) & (diagonal > 0)
    score *= valid[:, :, None] & valid[:, None, :]
    ridge = .01 * diagonal.sum(1) / valid.sum(1).clamp_min(1)
    partner = torch.full_like(diagonal, -1, dtype=torch.long)
    gain = torch.zeros_like(diagonal)
    blocks = torch.arange(len(gram), device=gram.device)
    for _ in range(min(BLOCK, width) // 2):
        value, index = score.flatten(1).max(1)
        active = value > 0
        b, left, right = blocks[active], index[active] // BLOCK, index[active] % BLOCK
        partner[b, left], partner[b, right] = b * BLOCK + right, b * BLOCK + left
        gain[b, left] = gram[b, left, right] / (diagonal[b, right] + ridge[b])
        gain[b, right] = gram[b, left, right] / (diagonal[b, left] + ridge[b])
        score[b, left, :] = score[b, right, :] = 0
        score[b, :, left] = score[b, :, right] = 0
    return partner.flatten()[:width], gain.flatten()[:width]


def matrix(tensor):
    return tensor[:, :, 0, 0] if tensor.ndim == 4 else tensor


@torch.no_grad()
def select_edits(state, layout, target, risk_cap, *, block=False):
    pruner, halt = state.pruner, state.halt
    if pruner.budget_neg:
        raise ValueError("Reconstruction requires a positive-only signed budget")
    allowed = {}
    betas = {id(p): g["betas"][1] for g in state.optimizer.param_groups for p in g["params"]}
    for i, item in enumerate(state.prunables):
        if item.name not in layout or i in pruner.exclude:
            continue
        weights = matrix(item.param)
        if block:
            gram = layout[item.name]
            live = matrix(halt.prunable(i)) & torch.isfinite(weights) & (weights != 0)
            # Keep one adjustable survivor per occupied input block.
            width = weights.shape[1]
            pad_width = -width % BLOCK
            diagonal = gram.diagonal(dim1=1, dim2=2).clamp_min(0).sqrt().flatten()[:width]
            importance = (weights.abs() * diagonal).masked_fill(~live, -torch.inf)
            reserve = pad(importance, (0, pad_width), value=-torch.inf).reshape(len(weights), -1, BLOCK)
            anchors = reserve.argmax(dim=-1) + torch.arange(reserve.shape[1], device=weights.device) * BLOCK
            keep = live.scatter(1, anchors.clamp_max(width - 1), False)
            allowed[i] = keep.reshape(item.param.shape)
            continue
        partner, gain = layout[item.name]
        other = partner.clamp_min(0)
        live = matrix(halt.prunable(i)) & torch.isfinite(weights) & (weights != 0)
        scores = weights * matrix(state.collector.grads[i])
        fitted = weights[:, other] + weights * gain
        positive = torch.isfinite(scores) & (scores > pruner.noise_floor) & torch.isfinite(fitted) & (fitted != 0)
        moment = state.optimizer.state[item.param]
        correction = 1 - betas[id(item.param)] ** float(moment["step"])
        risk = weights.abs() * (matrix(moment["exp_avg_sq"]) / correction).sqrt()
        positive &= torch.isfinite(risk) & (risk <= risk_cap)
        # If both members can be victims, prefer the lower signed cost and break ties by channel.
        other_scores = scores[:, other]
        prefer = (scores < other_scores) | ((scores == other_scores) & (torch.arange(len(other), device=other.device) < other))
        keep = live & live[:, other] & (partner >= 0) & positive & (~positive[:, other] | prefer)
        allowed[i] = keep.reshape(item.param.shape)
    masks, stats = adaptive_masks(pruner, halt, state.collector, state.optimizer, target, risk_cap=risk_cap, allowed=allowed)
    edits = {}
    for item, mask, grad in zip(state.prunables, masks, state.collector.grads, strict=True):
        if item.name not in layout:
            continue
        weights = matrix(item.param)
        row, col = matrix(mask).nonzero(as_tuple=True)
        if row.numel():
            edits[item.name] = {"index": row * weights.shape[1] + col, "value": weights[row, col],
                                "wdw": weights[row, col] * matrix(grad)[row, col]}
            if not block:
                other = layout[item.name][0][col]
                edits[item.name]["survivor_value"] = weights[row, other]
    stats.update(risk_cap=risk_cap, noise_floor=pruner.noise_floor)
    return edits, stats


@torch.no_grad()
def apply_edits(state, layout, edits, stats, method):
    if method not in ("direct", "compensated", "block"):
        raise ValueError("Unknown reconstruction method")
    pending, count, spent = [], 0, 0.
    by_name = {item.name: (i, item) for i, item in enumerate(state.prunables)}
    for name, edit in edits.items():
        i, item = by_name[name]
        if i in state.pruner.exclude or item.group == "stem" or not (
            item.param.ndim == 2 or item.param.ndim == 4 and item.param.shape[2:] == (1, 1)
        ):
            raise ValueError(f"Ineligible reconstruction layer {name}")
        w, mask = matrix(item.param), matrix(state.halt.masks[i])
        protect = matrix(state.halt.protect[i])
        index, original, score = (edit[k] for k in ("index", "value", "wdw"))
        if index.dtype != torch.long or not torch.all((index >= 0) & (index < w.numel())):
            raise ValueError(f"Invalid reconstruction indexes in {name}")
        row, col = index // w.shape[1], index % w.shape[1]
        if (not torch.equal(w[row, col], original) or (mask[row, col] | (protect[row, col] != 0)).any()
                or not torch.all(torch.isfinite(score) & (score > state.pruner.noise_floor))
                or not torch.all(torch.isfinite(original) & (original != 0))):
            raise ValueError(f"Stale, protected or invalid reconstruction selection in {name}")
        count += index.numel()
        spent += float(score.sum(dtype=torch.float64))
        if method == "block":
            if index.unique().numel() != index.numel() or name not in layout:
                raise ValueError(f"Duplicate or uncalibrated reconstruction selection in {name}")
            pending.append((w, mask, row, col, protect, layout[name]))
            continue
        survivor = edit["survivor_value"]
        partner, gain = layout[name]
        other = partner[col]
        coords = torch.cat((index, row * w.shape[1] + other))
        if (not torch.all((other >= 0) & (other < w.shape[1])) or coords.unique().numel() != coords.numel()
                or not torch.equal(w[row, other], survivor)
                or (mask[row, other] | (protect[row, other] != 0)).any()
                or not torch.all(survivor != 0)):
            raise ValueError(f"Stale, protected or overlapping reconstruction selection in {name}")
        fitted = survivor + original * gain[col] if method == "compensated" else survivor
        if not torch.all(torch.isfinite(fitted) & (fitted != 0)):
            raise ValueError(f"Invalid reconstruction survivor in {name}")
        pending.append((w, mask, row, col, other, fitted))
    if (count != stats["pos_n"] or count > stats["cut_target"] or spent > state.pruner.budget_pos
            or not math.isclose(spent, stats["pos_sum"], rel_tol=1e-10, abs_tol=1e-15)):
        raise ValueError("Reconstruction selection differs from the verified signed dose")
    for w, mask, row, col, other, fitted in pending:
        if method == "block":
            rows, inverse = row.unique(return_inverse=True)
            weights = w[rows]
            victims = torch.zeros_like(weights, dtype=torch.bool)
            victims[inverse, col] = True
            survivors = ~(mask[rows] | victims) & (other[rows] == 0) & (weights != 0)
            fitted = fit_block_survivors(weights, victims, survivors, fitted)
            if not torch.isfinite(fitted).all():
                raise ValueError("Block reconstruction produced nonfinite survivor weights")
            w[rows] = fitted
        elif method == "compensated":
            w[row, other] = fitted
        w[row, col] = 0
        mask[row, col] = True
    # Adam moments are gradient estimates. Keep them on surviving weights and for future defrost.


def apply_initial(state, layout, edits, stats, method, digest, *, resume):
    identity = {"sha256": digest, "method": method}
    if resume:
        if state.tracker.get("bounded_initial") != identity:
            raise ValueError("Checkpoint does not contain this initial pruning intervention")
        return
    if "bounded_initial" in state.tracker:
        raise ValueError("Duplicate initial pruning intervention")
    apply_edits(state, layout, edits, stats, method)
    state.halt.tick()
    state.removed_since_defrost += stats["pos_n"]
    state.pruner.history.append({**stats, "step": state.step})
    state.tracker["bounded_initial"] = identity
