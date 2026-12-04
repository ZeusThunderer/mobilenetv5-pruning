"""Undo part of a staged survivor fit when its block's only victim returns."""

import torch

from .reconstruction import BLOCK, matrix

ReturnCompensation = dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def _positions_by_layer(flags):
    """Pack dynamic indices with one nonzero and one count transfer per device."""
    sizes = [flag.numel() for flag in flags]
    packed = torch.cat([flag.flatten() for flag in flags]).nonzero().flatten()
    ends = packed.new_tensor(sizes).cumsum(0)
    counts = torch.searchsorted(packed, ends).diff(prepend=ends.new_zeros(1)).tolist()
    start = 0
    for selected, size in zip(packed.split(counts), sizes, strict=True):
        yield selected - start
        start += size


def _block_keys(indices, width):
    return (indices // width) * ((width + BLOCK - 1) // BLOCK) + indices % width // BLOCK


@torch.no_grad()
def capture_return_compensation(layers, slots, collector) -> ReturnCompensation:
    """Save sparse changed survivors, with FP32 gradient means through the masking update."""
    by_device = {}
    for name, layer in layers.items():
        slot = slots[name]
        grad = matrix(collector.grads[slot])
        if grad.dtype != torch.float32 or grad.numel() > torch.iinfo(torch.int32).max:
            raise ValueError("Recent compensation requires FP32 gradients and int32 survivor coordinates")
        indices = layer["survivors"].to(grad.device)
        victim_blocks = _block_keys(layer["victims"].to(grad.device), grad.shape[1]).sort().values
        survivor_blocks = _block_keys(indices, grad.shape[1])
        right = torch.searchsorted(victim_blocks, survivor_blocks, right=True)
        left = torch.searchsorted(victim_blocks, survivor_blocks)
        delta = layer["after"].to(grad.device) - layer["before"].to(grad.device)
        flags = (right - left == 1) & (delta != 0)
        by_device.setdefault(grad.device, []).append((slot, grad, indices, delta, flags))

    captured = {}
    for entries in by_device.values():
        positions = _positions_by_layer([entry[-1] for entry in entries])
        for (slot, grad, indices, delta, _), selected in zip(entries, positions, strict=True):
            if selected.numel():
                indices = indices[selected]
                prefix = grad[indices // grad.shape[1], indices % grad.shape[1]]
                captured[slot] = indices.to(torch.int32), delta[selected].float(), prefix
    return captured


@torch.no_grad()
def plan_return_compensation(saved, recent, halt, collector, prefix_steps):
    """Validate blocks against the fresh signed bound before changing weights or masks."""
    by_device = {}
    for slot, (row, col, _, benefit) in recent.items():
        if slot not in saved:
            continue
        weight = matrix(halt.params[slot])
        if weight.dtype != torch.float32:
            raise ValueError("Recent compensation requires FP32 survivor weights")
        width = weight.shape[1]
        indices, delta, prefix = (value.to(weight.device) for value in saved[slot])
        columns = col[:, None] // BLOCK * BLOCK + torch.arange(BLOCK, device=weight.device)
        flat = row[:, None] * width + columns.clamp_max(width - 1)
        position = torch.searchsorted(indices, flat.to(indices.dtype)).clamp_max_(indices.numel() - 1)
        found = (columns < width) & (indices[position] == flat)
        columns = columns.clamp_max_(width - 1)
        current = weight[row[:, None], columns]
        proposed = (current.double() - .5 * delta[position]).float()
        change = proposed.double() - current.double()
        gradients = matrix(collector.grads[slot])[row[:, None], columns]
        gradients.mul_(collector.steps).add_(prefix[position], alpha=-prefix_steps)
        gradients.div_(collector.steps - prefix_steps)
        live = ~matrix(halt.masks[slot])[row[:, None], columns]
        unprotected = matrix(halt.protect[slot])[row[:, None], columns] == 0
        valid = live & unprotected & torch.isfinite(current) & (current != 0) & torch.isfinite(proposed) & (proposed != 0)
        cost = (change * gradients).masked_fill(~found, 0).sum(dim=1)
        changed = found & (change != 0)
        allowed = ((~found | valid).all(dim=1) & changed.any(dim=1)
                   & torch.isfinite(cost) & (cost <= .5 * benefit))
        flags = changed & allowed[:, None]
        totals = torch.stack((allowed.sum(), cost.masked_fill(~allowed, 0).sum(), benefit.masked_fill(~allowed, 0).sum()))
        by_device.setdefault(weight.device, []).append((slot, flat, proposed, flags, totals))

    changes, totals = {}, []
    for entries in by_device.values():
        totals.append(torch.stack([entry[-1] for entry in entries]).sum(dim=0).tolist())
        positions = _positions_by_layer([entry[-2] for entry in entries])
        for (slot, flat, proposed, _, _), selected in zip(entries, positions, strict=True):
            if selected.numel():
                changes[slot] = flat.flatten()[selected], proposed.flatten()[selected]
    count = sum(int(values[0]) for values in totals)
    return changes, count, sum((values[1] for values in totals), 0.), sum((values[2] for values in totals), 0.)
