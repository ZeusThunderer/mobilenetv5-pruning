"""Rank signed pruning candidates by curvature subject to their true spend."""

import math

import torch


def _smallest(values, count, tie_break=None):
    if count == values.numel():
        return torch.arange(count, device=values.device)

    # topk can choose an arbitrary subset of tied values. Use its boundary
    # only, then resolve ties by cost and original index.
    boundary = values.topk(count, largest=False, sorted=False).values.max()
    below = (values < boundary).nonzero().flatten()
    tied = (values == boundary).nonzero().flatten()
    remaining = count - below.numel()
    if tie_break is not None and remaining < tied.numel():
        tied = tied[_smallest(tie_break[tied], remaining)]
    return torch.cat((below, tied[:remaining]))


def _totals(cost, risk, selected):
    spend, curvature = torch.stack((cost[selected].sum(), risk[selected].sum())).tolist()
    return spend, curvature


@torch.no_grad()
def ranked_signed_prefix(score, curvature, target, budget):
    """Return unique indices of at most target cost-positive pruning candidates.

    Spend is measured in the original signed-score units and accumulated in
    FP64. Prefer the full target whenever it is affordable. If the cheapest
    target is too expensive, return the longest affordable cheapest prefix.

    For a feasible target, bracket the budget with Lagrangian proposals using
    curvature plus a signed-cost penalty. Keep the feasible proposal with the
    lowest total curvature. This compares supported rankings without solving
    the general constrained subset problem. Resolve ranking ties by true
    signed cost, then by input index. The returned order is unspecified.
    """
    if (score.ndim != 1 or score.dtype != torch.float32 or curvature.shape != score.shape
            or curvature.device != score.device or not curvature.is_floating_point()):
        raise ValueError("Expected matching compact FP32 scores and floating-point curvatures")
    if type(target) is not int or target < 0 or not math.isfinite(budget) or budget < 0:
        raise ValueError("Target and signed budget must be finite and nonnegative")
    if not ((torch.isfinite(score) & (score > 0) & torch.isfinite(curvature) & (curvature >= 0)).all()):
        raise ValueError("Scores must be finite and positive and curvatures finite and nonnegative")

    count = min(target, score.numel())
    if not count or not budget:
        return torch.empty(0, dtype=torch.long, device=score.device)

    cost = score.double()
    cheapest = _smallest(cost, count)
    cheapest_spend = float(cost[cheapest].sum())
    if cheapest_spend > budget:
        # Sort only the cheapest target candidates. Their full-pool boundary
        # ties have already been resolved by original index.
        cheapest = cheapest[cost[cheapest].argsort(stable=True)]
        prefix_spend = cost[cheapest].cumsum(dim=0)
        affordable = int(torch.searchsorted(prefix_spend, budget, right=True))
        while affordable and float(cost[cheapest[:affordable]].sum()) > budget:
            affordable -= 1
        return cheapest[:affordable]

    risk = curvature.double()
    risk = risk / risk.max().clamp_min(torch.finfo(risk.dtype).tiny)
    best = cheapest
    best_spend = cheapest_spend
    best_curvature = float(risk[best].sum())

    proposal = _smallest(risk, count, cost)
    rejected_spend, rejected_curvature = _totals(cost, risk, proposal)
    if rejected_spend <= budget:
        return proposal

    for _ in range(16):
        # Both endpoints minimize a penalized ranking. Their intersection
        # either reveals a new supported ranking or closes the bracket.
        spend_gap = rejected_spend - best_spend
        curvature_gap = best_curvature - rejected_curvature
        if spend_gap <= 0 or curvature_gap <= 0:
            break
        penalty = curvature_gap / spend_gap
        proposal = _smallest(risk.add(cost, alpha=penalty), count, cost)
        spend, total_curvature = _totals(cost, risk, proposal)
        if spend <= budget:
            if (total_curvature, spend) >= (best_curvature, best_spend):
                break
            best, best_spend, best_curvature = proposal, spend, total_curvature
        else:
            if spend >= rejected_spend:
                break
            rejected_spend, rejected_curvature = spend, total_curvature

    return best
