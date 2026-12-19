"""Rank signed pruning candidates by curvature subject to their true spend."""

import math
from functools import partial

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


def _smallest_with_quota(values, count, tie_break=None, *, restricted, members, limit):
    if count <= limit or members.numel() <= limit:
        return _smallest(values, count, tie_break)
    eligible = ~restricted
    if limit:
        member_tie = None if tie_break is None else tie_break[members]
        kept = members[_smallest(values[members], limit, member_tie)]
        eligible[kept] = True
    indices = eligible.nonzero().flatten()
    pool_tie = None if tie_break is None else tie_break[indices]
    return indices[_smallest(values[indices], count, pool_tie)]


def _smallest_with_layer_quota(values, count, tie_break=None, *, layers, starts, layer_limit, restricted, stage_limit, msfa_quota):
    if tie_break is None:
        order = values.argsort(stable=True)
    else:
        ties = tie_break.argsort(stable=True)
        order = ties[values[ties].argsort(stable=True)]
    # A stable grouping keeps each layer in the same score and tie order.
    ranked_layers = layers[order]
    grouped = ranked_layers.argsort(stable=True)
    within_layer = torch.arange(order.numel(), device=order.device) - starts[ranked_layers[grouped]]
    keep = torch.empty_like(order, dtype=torch.bool)
    keep[grouped] = within_layer < layer_limit
    if restricted is not None:
        in_stage = restricted[order] & keep
        keep &= ~in_stage | (in_stage.cumsum(0) <= stage_limit)
    if msfa_quota is not None:
        members, limit = msfa_quota
        in_msfa = members[order] & keep
        keep &= ~in_msfa | (in_msfa.cumsum(0) <= limit)
    return order[keep][:count]


def _totals(cost, risk, selected):
    spend, curvature = torch.stack((cost[selected].sum(), risk[selected].sum())).tolist()
    return spend, curvature


def _most_agreement(cost, curvature, count, budget, cheapest, agreement):
    agreeing = agreement.nonzero().flatten()
    disagreeing = (~agreement).nonzero().flatten()
    lower = int(agreement[cheapest].sum())
    upper = min(count, agreeing.numel())
    if lower == upper:
        return cheapest

    agree_cost, disagree_cost = cost[agreeing], cost[disagreeing]
    agree_prefix = agree_cost.topk(upper, largest=False).values.cumsum(0)
    disagree_prefix = disagree_cost.topk(count - lower, largest=False).values.cumsum(0)
    agree_prefix = torch.cat((cost.new_zeros(1), agree_prefix))
    disagree_prefix = torch.cat((cost.new_zeros(1), disagree_prefix))

    def subset(agree_count):
        parts = []
        for indices, values, n in ((agreeing, agree_cost, agree_count),
                                   (disagreeing, disagree_cost, count - agree_count)):
            if n:
                parts.append(indices[_smallest(values, n, curvature[indices])])
        return torch.cat(parts).sort().values

    # Each extra agreement replaces a disagreeing cost with the next agreeing
    # cost. Beyond the cheapest set, these marginal costs are nonnegative.
    floor = lower
    rounding = math.ulp(budget) * (count + 1)
    while lower < upper:
        middle = (lower + upper + 1) // 2
        spend = float(agree_prefix[middle] + disagree_prefix[count - middle])
        if abs(spend - budget) <= rounding:
            spend = float(cost[subset(middle)].sum())
        if spend <= budget:
            lower = middle
        else:
            upper = middle - 1

    while lower > floor:
        chosen = subset(lower)
        if float(cost[chosen].sum()) <= budget:
            return chosen
        lower -= 1
    return cheapest


def carried_budget_cap(nominal, slot, spent, *, multiplier=1.5, ceiling=.05):
    """The signed budget available at this cut, including unspent earlier allowance."""
    return min(ceiling, multiplier * nominal, slot * nominal - spent)


def wider_carry_ceiling_valid(ceiling, nominal, cadence):
    return type(ceiling) in (float, int) and ceiling == .075 and nominal == .05 and type(cadence) is int and cadence >= 31


def risk_backfill_valid(base, caps):
    return (isinstance(caps, (list, tuple)) and 0 < len(caps) <= 2
            and all(type(cap) in (int, float) and base < cap <= base * 1.25 for cap in caps)
            and list(caps) == sorted(set(caps)))


def budget_with_carry(nominal, slot, spent, minimum_spend, *, multiplier=1.5, signed_spend_margin=0., ceiling=.05):
    """Leave room for curvature ranking and carry surplus budget into later cuts."""
    if type(signed_spend_margin) not in (int, float) or not 0 <= signed_spend_margin < math.inf:
        raise ValueError("Invalid signed spend margin")
    offer = (minimum_spend + signed_spend_margin if signed_spend_margin
             else max(.60 * nominal, 1.02 * minimum_spend))
    return min(carried_budget_cap(nominal, slot, spent, multiplier=multiplier, ceiling=ceiling), offer)


def live_reconstruction_spend_cap(offer, minimum_spend, *, signed_spend_margin=0.):
    ceiling = minimum_spend + signed_spend_margin if signed_spend_margin else 1.02 * minimum_spend
    return min(offer, ceiling)


@torch.no_grad()
def ranked_signed_prefix(score, curvature, target, budget, *, stats=None, budget_window=None, carry_multiplier=1.5,
                         minimize_signed_spend=False, signed_spend_margin=0., maximize_agreement: torch.Tensor | None = None,
                         use_carried_slack=False, carry_ceiling=.05, agreement_energy_cap=None, stage2_quota=None,
                         layer_quota=None, msfa_quota=None):
    """Return unique indices of at most target cost-positive pruning candidates.

    Spend is measured in the original signed-score units and accumulated in
    FP64. Prefer the full target whenever it is affordable. If the cheapest
    target is too expensive, return the longest affordable cheapest prefix.

    For a feasible target, bracket the budget with Lagrangian proposals using
    curvature plus a signed-cost penalty. Keep the feasible proposal with the
    lowest total curvature. This compares supported rankings without solving
    the general constrained subset problem. Resolve ranking ties by true
    signed cost, then by input index. The returned order is unspecified.

    ``minimize_signed_spend`` selects the cheapest feasible full set, breaking
    equal-cost ties by curvature and then by input index. A positive
    ``signed_spend_margin`` instead lets curvature ranking use up to the exact
    minimum plus that margin, within the original signed budget ceilings.
    A boolean ``maximize_agreement`` vector in that mode prioritizes the most
    agreeing candidates, then the least signed spend at that count.
    ``use_carried_slack`` caps the ranking at the signed margin or the default
    2% over the exact local minimum, inside the already available carried offer.
    ``agreement_energy_cap`` limits agreement-biased proposals to a multiple of
    the ordinary ranking's raw energy and to the cheapest cohort's raw energy.
    ``stage2_quota`` is a boolean membership vector and an absolute limit for
    its members. The live ranking and its signed minimum both obey the limit.
    ``layer_quota`` provides contiguous candidate counts by layer and an
    absolute limit per layer. The stage quota may cover whole layers.

    When supplied, ``stats`` receives exact minimum signed costs for the full
    target and half target in this candidate pool. Missing capacity is ``None``.
    Live minimum-spend windows also measure 20%, 40%, and 60% larger targets when the pool supports them.
    """
    if (score.ndim != 1 or score.dtype != torch.float32 or curvature.shape != score.shape
            or curvature.device != score.device or not curvature.is_floating_point()):
        raise ValueError("Expected matching compact FP32 scores and floating-point curvatures")
    if type(target) is not int or target < 0 or not math.isfinite(budget) or budget < 0:
        raise ValueError("Target and signed budget must be finite and nonnegative")
    if type(use_carried_slack) is not bool or use_carried_slack and (
        budget_window is None or not minimize_signed_spend
    ):
        raise ValueError("Live ranking requires a minimum-spend carried window")
    if (type(signed_spend_margin) not in (int, float) or not 0 <= signed_spend_margin < math.inf
            or signed_spend_margin and not minimize_signed_spend):
        raise ValueError("A positive signed spend margin requires minimum signed spend mode")
    if maximize_agreement is not None and (
            not minimize_signed_spend or not signed_spend_margin or not isinstance(maximize_agreement, torch.Tensor)
            or maximize_agreement.shape != score.shape or maximize_agreement.device != score.device
            or maximize_agreement.dtype != torch.bool):
        raise ValueError("Maximum agreement requires a matching boolean vector and a positive signed spend margin")
    if agreement_energy_cap is not None and (
        maximize_agreement is None or not use_carried_slack
        or type(agreement_energy_cap) not in (int, float) or not 1 <= agreement_energy_cap < math.inf
    ):
        raise ValueError("An agreement energy cap requires live activation ranking and a finite factor at least one")
    if not ((torch.isfinite(score) & (score > 0) & torch.isfinite(curvature) & (curvature >= 0)).all()):
        raise ValueError("Scores must be finite and positive and curvatures finite and nonnegative")

    available = score.numel()
    smallest = _smallest
    restricted, stage_limit = None, None
    if stage2_quota is not None:
        if not isinstance(stage2_quota, tuple) or len(stage2_quota) != 2:
            raise ValueError("Stage 2 quota requires candidate membership and an absolute limit")
        restricted, limit = stage2_quota
        if (not use_carried_slack or maximize_agreement is not None or not isinstance(restricted, torch.Tensor)
                or restricted.dtype != torch.bool or restricted.shape != score.shape or restricted.device != score.device
                or type(limit) is not int or limit < 0):
            raise ValueError("Stage 2 quota requires live activation ranking without panel consensus")
        members = restricted.nonzero().flatten()
        available -= max(0, members.numel() - limit)
        stage_limit = limit
        smallest = partial(_smallest_with_quota, restricted=restricted, members=members, limit=limit)
    if msfa_quota is not None and (restricted is None or layer_quota is None):
        raise ValueError("MSFA requires disjoint stage and layer limits")
    if layer_quota is not None:
        if not isinstance(layer_quota, tuple) or len(layer_quota) != 2:
            raise ValueError("Layer quota requires candidate counts by layer and an absolute limit")
        sizes, layer_limit = layer_quota
        if (not minimize_signed_spend or maximize_agreement is not None or not isinstance(sizes, (tuple, list))
                or any(type(size) is not int or size <= 0 for size in sizes) or sum(sizes) != score.numel()
                or type(layer_limit) is not int or layer_limit < 0):
            raise ValueError("Layer quota requires contiguous layers and minimum signed spend without panel consensus")
        counts = torch.as_tensor(sizes, dtype=torch.long, device=score.device)
        starts = counts.cumsum(0) - counts
        layers = torch.repeat_interleave(torch.arange(len(sizes), device=score.device), counts, output_size=score.numel())
        available = sum(min(size, layer_limit) for size in sizes)
        if restricted is not None:
            stage_layers = restricted[starts]
            if not torch.equal(restricted, stage_layers[layers]):
                raise ValueError("A combined stage quota must cover whole layers")
            stage_capacity = int(counts.clamp_max(layer_limit)[stage_layers].sum())
            available -= max(0, stage_capacity - stage_limit)
        if msfa_quota is not None:
            mask, limit = msfa_quota
            if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != score.shape
                    or mask.device != score.device or type(limit) is not int or limit < 0
                    or not torch.equal(mask, mask[starts][layers]) or torch.any(mask & restricted)):
                raise ValueError("MSFA quota must cover disjoint whole layers")
            available -= max(0, int(counts.clamp_max(layer_limit)[mask[starts]].sum()) - limit)
        smallest = partial(_smallest_with_layer_quota, layers=layers, starts=starts, layer_limit=layer_limit,
                           restricted=restricted, stage_limit=stage_limit, msfa_quota=msfa_quota)
    count = min(target, available)
    half = target // 2
    if stats is not None:
        stats.update(pos_min_target_spend=0. if target == 0 else None, pos_min_half_spend=0. if half == 0 else None)
    if (not count and not signed_spend_margin) or (not budget and stats is None):
        return torch.empty(0, dtype=torch.long, device=score.device)

    cost = score.double()
    cheapest = smallest(cost, count) if count else torch.empty(0, dtype=torch.long, device=score.device)
    if maximize_agreement is not None and agreement_energy_cap is None:
        # Match the coordinate order used to audit the stored spend.
        cheapest = cheapest.sort().values
    cheapest_scores = cost[cheapest]
    minimum = cheapest_scores.sum()
    if stats is not None and 0 < half < count:
        half_minimum = cheapest_scores.topk(half, largest=False, sorted=False).values.sum()
        cheapest_spend, half_spend = torch.stack((minimum, half_minimum)).tolist()
        stats["pos_min_half_spend"] = half_spend
    else:
        cheapest_spend = float(minimum)
        if stats is not None and half == count:
            stats["pos_min_half_spend"] = cheapest_spend
    if stats is not None and count == target:
        stats["pos_min_target_spend"] = cheapest_spend
        if use_carried_slack:
            probes, measured = [], []
            for name, numerator in (("larger", 6), ("wider", 7), ("sixty_percent", 8)):
                probe_target = (numerator * target + 4) // 5
                if 0 < target < probe_target <= available:
                    probes.append((name, probe_target))
                    # Keep the current absolute stage quota for a conservative
                    # larger-prefix bound under any future fraction-derived limit.
                    values = (cost.topk(probe_target, largest=False, sorted=False).values if smallest is _smallest
                              else cost[smallest(cost, probe_target)])
                    measured.append(values.sum())
            if measured:
                for (name, probe_target), minimum_spend in zip(probes, torch.stack(measured).tolist(), strict=True):
                    stats[f"pos_{name}_target"] = probe_target
                    stats[f"pos_{name}_minimum_spend"] = minimum_spend
    if budget_window is not None:
        slot, spent = budget_window
        budget = budget_with_carry(budget, slot, spent, cheapest_spend, multiplier=carry_multiplier,
                                   signed_spend_margin=signed_spend_margin, ceiling=carry_ceiling)
        if budget < 0 or stats is None:
            raise ValueError("Invalid signed budget carry")
        stats["budget_pos"] = budget
        stats["pos_carry_min_spend"] = cheapest_spend
        if carry_ceiling != .05:
            stats["pos_carry_ceiling"] = carry_ceiling
        if use_carried_slack:
            budget = live_reconstruction_spend_cap(budget, cheapest_spend, signed_spend_margin=signed_spend_margin)
            stats["pos_selection_cap"] = budget
    elif signed_spend_margin:
        budget = min(budget, cheapest_spend + signed_spend_margin)
    if signed_spend_margin and stats is not None:
        stats.update(budget_pos=budget, signed_spend_margin=signed_spend_margin)
    if not count or cheapest_spend > budget:
        # Sort only the cheapest target candidates. Their full-pool boundary
        # ties have already been resolved by original index.
        if count:
            cheapest = cheapest[cost[cheapest].argsort(stable=True)]
            prefix_spend = cost[cheapest].cumsum(dim=0)
            affordable = int(torch.searchsorted(prefix_spend, budget, right=True))
            while affordable and float(cost[cheapest[:affordable]].sum()) > budget:
                affordable -= 1
            cheapest = cheapest[:affordable]
        if agreement_energy_cap is not None:
            return _energy_bounded_agreement(cost, curvature, budget, cheapest, cheapest,
                                             maximize_agreement, agreement_energy_cap, stats)
        return cheapest

    if maximize_agreement is not None and agreement_energy_cap is None:
        curvature_seed = _smallest(cost, count, curvature).sort().values
        if float(cost[curvature_seed].sum()) <= budget:
            cheapest = curvature_seed
        best = _most_agreement(cost, curvature, count, budget, cheapest, maximize_agreement)
        if use_carried_slack:
            _record_energy_penalty(stats, curvature, cheapest, best)
        return best

    if minimize_signed_spend:
        cheapest = smallest(cost, count, curvature)
        if not signed_spend_margin and not use_carried_slack:
            return cheapest

    best = _lowest_curvature(cost, curvature, count, budget, cheapest, cheapest_spend, smallest=smallest)
    if agreement_energy_cap is not None:
        return _energy_bounded_agreement(cost, curvature, budget, best, cheapest,
                                         maximize_agreement, agreement_energy_cap, stats)
    if use_carried_slack:
        _record_energy_penalty(stats, curvature, cheapest, best)
    return best


def _lowest_curvature(cost, curvature, count, budget, cheapest, cheapest_spend, *, smallest=_smallest):
    risk = curvature.double()
    risk = risk / risk.max().clamp_min(torch.finfo(risk.dtype).tiny)
    best = cheapest
    best_spend = cheapest_spend
    best_curvature = float(risk[best].sum())

    proposal = smallest(risk, count, cost)
    rejected_spend, rejected_curvature = _totals(cost, risk, proposal)
    if rejected_spend <= budget:
        best = proposal
    else:
        for _ in range(16):
            # Both endpoints minimize a penalized ranking. Their intersection
            # either reveals a new supported ranking or closes the bracket.
            spend_gap = rejected_spend - best_spend
            curvature_gap = best_curvature - rejected_curvature
            if spend_gap <= 0 or curvature_gap <= 0:
                break
            penalty = curvature_gap / spend_gap
            proposal = smallest(risk.add(cost, alpha=penalty), count, cost)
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


def _energy_bounded_agreement(cost, curvature, budget, baseline, cheapest, agreement, cap, stats):
    baseline, cheapest = baseline.sort().values, cheapest.sort().values
    lowest_spend, lowest_energy, baseline_energy, baseline_agreeing, baseline_spend = torch.stack((
        cost[cheapest].sum(), curvature[cheapest].sum(dtype=torch.float64),
        curvature[baseline].sum(dtype=torch.float64), agreement[baseline].sum(dtype=torch.float64),
        cost[baseline].sum(),
    )).tolist()
    count = baseline.numel()
    bound = min(lowest_energy, cap * baseline_energy)
    best = baseline
    best_rank = (-baseline_agreeing, baseline_energy, baseline_spend)
    if baseline_agreeing < min(count, int(agreement.sum())):
        for multiplier in (1.5, 3., 6.):
            biased = curvature.double() * torch.where(agreement, 1., multiplier)
            proposal = _lowest_curvature(cost, biased, count, budget, cheapest, lowest_spend).sort().values
            spend, energy, agreeing = torch.stack((
                cost[proposal].sum(), curvature[proposal].sum(dtype=torch.float64),
                agreement[proposal].sum(dtype=torch.float64),
            )).tolist()
            rank = (-agreeing, energy, spend)
            if spend <= budget and energy <= bound and agreeing > baseline_agreeing and rank < best_rank:
                best, best_rank = proposal, rank
    stats.update(baseline_count=count, baseline_agreeing=int(baseline_agreeing),
                 baseline_activation_penalty=baseline_energy, live_panel_consensus_energy_cap=cap,
                 pos_minimum_energy_penalty=lowest_energy, pos_selection_energy_penalty=best_rank[1])
    return best


def _record_energy_penalty(stats, curvature, cheapest, selected):
    minimum_penalty, selected_penalty = torch.stack(
        (curvature[cheapest].sum(dtype=torch.float64), curvature[selected].sum(dtype=torch.float64)),
    ).tolist()
    stats.update(pos_minimum_energy_penalty=minimum_penalty, pos_selection_energy_penalty=selected_penalty)
