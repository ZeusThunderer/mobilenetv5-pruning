"""Fit survivor weights to preserve linear outputs after a fixed mask change."""

import math

import torch
from torch.nn.functional import pad


def _as_blocks(slab, width):
    padded = pad(slab, (0, -slab.shape[-1] % width))
    return padded.reshape(slab.shape[0], -1, width).transpose(0, 1)


def _masked_cg(matrix, removed, free, inverse_diagonal, max_iterations):
    # Multiplication on the right applies the symmetric Gram matrix to each row.
    residual = removed.bmm(matrix).masked_fill(~free, 0)
    update = torch.zeros_like(residual)
    direction = residual * inverse_diagonal
    energy = (residual * direction).sum(dim=-1, keepdim=True)
    threshold = energy * (8 * torch.finfo(matrix.dtype).eps) ** 2

    for _ in range(max_iterations):
        product = direction.bmm(matrix).masked_fill(~free, 0)
        curvature = (direction * product).sum(dim=-1, keepdim=True)
        active = (energy > threshold) & (curvature > 0)
        step = torch.where(active, energy / curvature, 0)
        update.add_(step * direction)
        residual.sub_(step * product)
        preconditioned = residual * inverse_diagonal
        next_energy = (residual * preconditioned).sum(dim=-1, keepdim=True)
        beta = torch.where(active, next_energy / energy, 0)
        direction = torch.where(active, preconditioned + beta * direction, 0)
        energy = next_energy

    return update


@torch.no_grad()
def fit_block_survivors(weights, victims, survivors, gram, *, damping=0.01, max_iterations=16, row_chunk=256):
    """Return a fitted copy of 2-D weights for the supplied disjoint masks.

    Each square input block describes an uncentred activation Gram matrix, in
    the same column order as the weights. Remove all victims and fit only the
    selected survivor coordinates. For each row and block, solve
    `(G_SS + λI) Δw_S = G_SP w_P`, with S the survivors and P the victims.
    Set λ to damping times the mean diagonal over the real input channels.
    Other weights, including previously halted or protected coordinates, are
    copied verbatim. Iterate over row slabs to share each Gram matrix across
    rows without allocating a row-specific square matrix.
    """
    if weights.ndim != 2 or not weights.is_floating_point() or weights.shape[1] == 0:
        raise ValueError("Expected floating-point weights with shape [rows, inputs]")
    if any(mask.shape != weights.shape or mask.dtype != torch.bool or mask.device != weights.device
           for mask in (victims, survivors)):
        raise ValueError("Expected boolean victim and survivor masks matching the weights")
    if (victims & survivors).any():
        raise ValueError("Victims and survivors must be disjoint")
    if (gram.ndim != 3 or not gram.is_floating_point() or gram.device != weights.device
            or gram.shape[-1] == 0 or gram.shape[-2] != gram.shape[-1]
            or gram.shape[0] != (weights.shape[1] + gram.shape[-1] - 1) // gram.shape[-1]):
        raise ValueError("Expected square input Gram blocks covering the weight columns")
    if not math.isfinite(damping) or damping <= 0 or max_iterations < 1 or row_chunk < 1:
        raise ValueError("Damping, iteration limit and row chunk must be positive")

    width = gram.shape[-1]
    dtype = torch.float64 if torch.float64 in (weights.dtype, gram.dtype) else torch.float32
    matrix = gram.to(dtype)
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    if not (torch.isfinite(matrix).all() & (diagonal >= 0).all()):
        raise ValueError("Gram blocks must be finite with non-negative diagonals")
    channels = torch.arange(gram.shape[0] * width, device=gram.device).reshape(-1, width) < weights.shape[1]
    mean_diagonal = diagonal.masked_fill(~channels, 0).sum(dim=-1) / channels.sum(dim=-1)
    scale = torch.where(mean_diagonal > 0, mean_diagonal, 1)
    # Normalize each system before CG, leaving the solution unchanged. A dead
    # block has a zero right-hand side, so its arbitrary ridge is harmless.
    matrix = matrix / scale[:, None, None]
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(damping)
    inverse_diagonal = diagonal.reciprocal().unsqueeze(1)
    fitted = torch.empty_like(weights)

    with torch.autocast(weights.device.type, enabled=False):
        for start in range(0, weights.shape[0], row_chunk):
            rows = slice(start, start + row_chunk)
            removed_weights = weights[rows].to(dtype).masked_fill(~victims[rows], 0)
            free = _as_blocks(survivors[rows], width)
            update = _masked_cg(matrix, _as_blocks(removed_weights, width), free, inverse_diagonal, max_iterations)
            update = update.transpose(0, 1).flatten(start_dim=1)[:, :weights.shape[1]]
            updated = (weights[rows] + update).to(weights.dtype)
            fitted[rows] = torch.where(victims[rows], 0, torch.where(survivors[rows], updated, weights[rows]))

    return fitted
