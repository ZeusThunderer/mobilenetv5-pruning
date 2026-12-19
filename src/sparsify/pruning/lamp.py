"""Global layer-adaptive magnitude pruning of an already sparse model."""
from collections import Counter

import numpy as np
import torch

from ..models.params import prunable


def live_count(items):
    return int(torch.stack([torch.count_nonzero(it.param) for it in items]).sum())


class LampMask:
    """A mask is reconstructed from physical zeros, including those in the source checkpoint."""

    @torch.no_grad()
    def __init__(self, model, protected=("stem", "dw")):
        self.items = prunable(model)
        self.total = sum(it.param.numel() for it in self.items)
        self.protected = protected
        self.zeros = {it.name: it.param.eq(0).contiguous() for it in self.items}
        self.live = live_count(self.items)
        self.pending = {}

    @torch.no_grad()
    def project(self, average=None):
        for it in self.items:
            mask = self.zeros[it.name]
            it.param.masked_fill_(mask, 0)
            if average is not None:
                average[it.name].masked_fill_(mask, 0)

    @torch.no_grad()
    def cut(self, target, average=None, *, scales=None, normalize=True, gradual=False, moments=None):
        """Stable layer order resolves ties. Stage all decisions before mutating any weight."""
        if self.pending or type(target) is not int or not 0 < target <= self.live:
            raise ValueError("Invalid monotonic LAMP target")
        if moments is not None and (scales is None or normalize):
            raise ValueError("The Adam product needs activation scales and no second normalization")
        current = live_count(self.items)
        if current > self.live or current < target:
            raise ValueError("Physical weight count is inconsistent with the mask or target")
        if current == target == self.live:
            return {}
        remove = current - target
        parts = []
        for it in self.items:
            if it.group in self.protected or it.param.ndim == 4 and it.param.shape[-2:] != (1, 1):
                continue
            flat = it.param.detach().flatten()
            ids = flat.nonzero().flatten()
            # LAMP ranks the live magnitudes in ascending order. The denominator
            # is the energy remaining after deleting all smaller coordinates.
            limit = min(remove, ids.numel() - 1)
            if limit <= 0:
                continue
            magnitude = flat[ids].float().abs()
            if scales is not None:
                inputs, outputs = scales[it.name]
                width = it.param.shape[1]
                magnitude.mul_(inputs[ids % width]).mul_(outputs[ids // width])
            if moments is not None:
                # Combine relative contribution to this layer with absolute
                # gradient sensitivity. A second LAMP denominator would remove
                # the cross-layer scale of the Adam factor.
                v = moments[it.name]
                if v.shape != it.param.shape or v.dtype != torch.float32:
                    raise ValueError(f"Incorrect Adam second moment for {it.name}")
                risk = flat[ids].float().abs() * v.flatten()[ids].sqrt()
                magnitude = risk * magnitude / magnitude.norm().clamp_min(1e-14)
                if not torch.isfinite(magnitude).all() or not magnitude.any():
                    raise FloatingPointError(f"Invalid sensitivity scores in {it.name}")
            mag, order = magnitude.sort(stable=True)
            if normalize:
                energy = (mag / mag[-1]).square()
                tail = energy.flip(0).cumsum(0).flip(0)
            # Keep at least one original nonzero in each occupied output row.
            # The protected coordinates must still contribute to the LAMP denominator.
            matrix = it.param.detach().flatten(1)
            width = matrix.shape[1]
            survivors = width - 1 - matrix.abs().flip(1).argmax(1)
            prefix = ids[order[:limit + len(survivors)]]
            allowed = (prefix % width != survivors[prefix // width]).nonzero().flatten()[:limit]
            if not len(allowed):
                continue
            scores = (energy[allowed] / tail[allowed] if normalize else mag[allowed]).cpu().numpy()
            if not np.isfinite(scores).all():
                raise FloatingPointError(f"Invalid LAMP scores in {it.name}")
            # Each score sequence is monotone. No layer can contribute more
            # than 'remove'. Keep only these prefixes off the training GPU.
            parts.append((it, scores, prefix[allowed].int().cpu()))
        if sum(len(s) for _, s, _ in parts) < remove:
            raise ValueError("LAMP target would empty a layer or touch a protected weight")
        counts = []
        if remove:
            pool = np.concatenate([s for _, s, _ in parts])
            pool.partition(remove - 1)
            threshold = pool[remove - 1]
            del pool
            counts = [int(s.searchsorted(threshold)) for _, s, _ in parts]
            ties = remove - sum(counts)
            for i, (_, scores, _) in enumerate(parts):
                extra = min(ties, int(scores.searchsorted(threshold, "right")) - counts[i])
                counts[i] += extra
                ties -= extra
            if ties:
                raise RuntimeError("Inconsistent global LAMP rank")
        if current != self.live:
            for it in self.items:
                self.zeros[it.name].logical_or_(it.param == 0)
        changes = Counter()
        for (it, _, ids), n in zip(parts, counts, strict=True):
            if n:
                self.pending[it.name] = ids[:n].to(device=it.param.device, dtype=torch.long)
                changes[it.group] += n
        self.live = current
        if not gradual:
            self.fade(1, average)
        return dict(changes)

    @torch.no_grad()
    def fade(self, remaining, average=None):
        """Telescope from 1 to 0 across the interval, then enforce permanent zeros."""
        if remaining <= 0:
            raise ValueError("Invalid remaining ramp")
        for it in self.items:
            if it.name not in self.pending:
                continue
            indices = self.pending[it.name]
            if remaining == 1:
                self.zeros[it.name].view(-1)[indices] = True
            else:
                flat = it.param.view(-1)
                flat[indices] *= (remaining - 1) / remaining
        if remaining == 1:
            self.project(average)
            self.live -= sum(len(ids) for ids in self.pending.values())
            self.pending = {}
            if live_count(self.items) != self.live:
                raise RuntimeError("LAMP did not realize the requested physical count")


def calibrate(model, batches, *, gradients=True):
    """Estimate input RMS and output gradient energy on labeled training crops."""
    from torch.nn import functional as F

    sums = {}
    modules = dict(model.named_modules())
    handles = []

    def hook(name):
        def collect(module, args, output):
            x = args[0].detach().float()
            axes = (0, 2, 3) if x.ndim == 4 else (0,)
            if name not in sums:
                sums[name] = [torch.zeros(x.shape[1], device=x.device),
                              torch.zeros(output.shape[1], device=x.device)]
            sx, sy = sums[name]
            sx.add_(x.square().mean(axes))

            def gradient(g):
                sy.add_(g.detach().float().square().sum(axes))

            if gradients:
                output.register_hook(gradient)
        return collect

    was_training = model.training
    model.eval()
    try:
        for it in prunable(model):
            if it.param.ndim == 2 or it.param.shape[-2:] == (1, 1):
                handles.append(modules[it.name.rsplit(".", 1)[0]].register_forward_hook(hook(it.name)))
        for x, y in batches:
            with torch.set_grad_enabled(gradients):
                with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                    logits = model(x)
                if gradients:
                    F.cross_entropy(logits.float(), y).backward()
                    model.zero_grad(set_to_none=True)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return {name: (x.sqrt().clamp_min_(1e-10), g.sqrt().clamp_min_(1e-15) if gradients else torch.ones_like(g))
            for name, (x, g) in sums.items()}
