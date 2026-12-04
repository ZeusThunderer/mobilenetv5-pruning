"""Find the lowest Adam RMS ceiling at which a signed sum can buy the target count."""

import math
import struct

import torch

from .select import select_budget

# A histogram of the high bits of nonnegative FP32 values brackets the exact search.
RISK_SHIFT = 20
RISK_BINS = 2048
SHORTLIST_LIMIT = 2_000_000


def _affords(values, count, budget):
    if values.numel() < count:
        return False
    cheapest = torch.topk(values, count, largest=False, sorted=False).values
    return float(cheapest.sum(dtype=torch.float64)) <= budget


def _ceiling(candidates, device, count, budget):
    histogram = torch.zeros(2 * RISK_BINS, device=device, dtype=torch.int64)
    for score, risk in candidates():
        bucket = risk.contiguous().view(torch.int32).long() >> RISK_SHIFT
        bucket += (score.double() <= budget / count).long() * RISK_BINS
        histogram += torch.bincount(bucket, minlength=2 * RISK_BINS)
    expensive, affordable = histogram.reshape(2, RISK_BINS).cpu()
    counts = (expensive + affordable).cumsum(0)
    total = int(counts[-1])
    if total < count:
        return None, total

    # 'count' individually affordable weights guarantee that their total fits. All ties in
    # the boundary bin are included. If the guarantee is unavailable, search the full pool.
    def boundary(cumulative):
        return int(torch.searchsorted(cumulative, count).clamp_max(RISK_BINS - 1))

    lo = boundary(counts) << RISK_SHIFT
    bin_hi = boundary(affordable.cumsum(0))
    hi = min(((bin_hi + 1) << RISK_SHIFT) - 1, 0x7f7fffff)

    def limit(bits):
        return struct.unpack("!f", struct.pack("!I", bits))[0]

    if int(counts[bin_hi]) <= SHORTLIST_LIMIT:
        costs, risks = [], []
        for score, risk in candidates(limit(hi)):
            costs.append(score)
            risks.append(risk)
        risk, order = torch.cat(risks).sort()
        cost = torch.cat(costs)[order]
        if not _affords(cost, count, budget):
            return None, total
        left, right = count - 1, cost.numel() - 1
        while left < right:
            mid = (left + right) // 2
            if _affords(cost[:mid + 1], count, budget):
                right = mid
            else:
                left = mid + 1
        return float(risk[left]), total

    # Pathological distributions (including all risks equal) need only O(count) retained
    # scores in addition to one tensor. Integer bisection includes every representable RMS.
    def feasible(bits):
        kept = torch.empty(0, device=device, dtype=torch.float32)
        for score, _ in candidates(limit(bits)):
            if score.numel() > count:
                score = torch.topk(score, count, largest=False, sorted=False).values
            kept = torch.cat((kept, score))
            if kept.numel() > count:
                kept = torch.topk(kept, count, largest=False, sorted=False).values
        return _affords(kept, count, budget)

    if not feasible(hi):
        return None, total
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid + 1
    return limit(lo), total


def adaptive_masks(pruner, halt, collector, optimizer, target, *, risk_cap=None, allowed=None):
    if type(target) is not int or target < 1 or optimizer is None:
        raise ValueError("Adaptive cuts require a positive count and initialized Adam moments")
    budgets = (pruner.budget_pos, pruner.budget_neg)
    if not all(math.isfinite(b) and b >= 0 for b in budgets) or not budgets[0]:
        raise ValueError("Invalid adaptive signed budgets")
    count = min(target, pruner.max_count) if pruner.max_count is not None else target
    if count < 1:
        raise ValueError("Invalid adaptive count cap")
    if risk_cap is not None and (not math.isfinite(risk_cap) or risk_cap <= 0):
        raise ValueError("Invalid qualified RMS ceiling")
    indices = [i for i in range(len(halt.params)) if i not in pruner.exclude and (allowed is None or i in allowed)]
    betas = {id(p): group["betas"][1] for group in optimizer.param_groups for p in group["params"]}
    risks = []
    for i in indices:
        p = halt.params[i]
        moment = optimizer.state.get(p, {})
        steps = float(moment.get("step", 0))
        if "exp_avg_sq" not in moment or id(p) not in betas or steps <= 0:
            raise ValueError("Uninitialized Adam second moment for adaptive cut")
        v, correction = moment["exp_avg_sq"], 1 - betas[id(p)] ** steps
        risks.append(lambda p=p, v=v, correction=correction: p.float().abs() * (v / correction).sqrt())
    def select_sign(sign, budget, n):
        if not budget or not n or not indices:
            return [], {"n": 0, "sum": 0., "thr": None, "rms_ceiling": None, "available": 0, "target": n,
                        "limit": "disabled" if not budget or not n else "pool"}
        scores = [lambda i=i: halt.params[i].float() * collector.grads[i] * sign for i in indices]

        def pool(i, risk):
            ok = halt.prunable(i) & torch.isfinite(risk)
            if allowed is not None:
                ok &= allowed[i]
            if risk_cap is not None:
                ok &= risk <= risk_cap
            return ok

        def candidates(ceiling=None):
            for j, i in enumerate(indices):
                s, risk = scores[j](), risks[j]()
                ok = pool(i, risk) & torch.isfinite(s) & (s > pruner.noise_floor)
                if ceiling is not None:
                    ok &= risk <= ceiling
                yield s[ok], risk[ok]

        feasible, available = _ceiling(candidates, halt.params[0].device, n, budget)
        ceiling = risk_cap if feasible is None else feasible

        def eligible(j):
            risk = risks[j]()
            ok = pool(indices[j], risk) & torch.isfinite(scores[j]())
            return ok if ceiling is None else ok & (risk <= ceiling)

        filters = [lambda j=j: eligible(j) for j in range(len(indices))]
        selected, info = select_budget(scores, filters, budget=budget, floor=pruner.noise_floor, max_count=n)
        # Verify the realized signed sum and membership before changing any live parameter.
        totals = torch.zeros(3, dtype=torch.float64, device=halt.params[0].device)
        for j, mask in enumerate(selected):
            s = scores[j]()[mask]
            totals[0] += s.numel()
            totals[1] += s.sum(dtype=torch.float64)
            totals[2] += ((s <= pruner.noise_floor) | ~torch.isfinite(s)).sum() + (mask & ~eligible(j)).sum()
        actual, spent, invalid = totals.tolist()
        if invalid or actual != info["n"] or actual > n or spent > budget or not math.isfinite(spent):
            raise RuntimeError("Adaptive selection disagrees with verified signed budget or eligibility")
        if feasible is not None and actual != n:
            raise RuntimeError("Adaptive selection failed to reach its feasible count")
        binding = "target" if actual == n else "pool" if actual == available else "budget"
        if binding == "target" and target > count and sign > 0:
            binding = "count_cap"
        return selected, {"n": int(actual), "sum": spent, "thr": info["threshold"], "rms_ceiling": ceiling,
                          "available": available, "target": n, "limit": binding}

    # Recycle unspent negative slots, and enforce the fraction on the realized gross cuts.
    neg, neg_info = select_sign(-1, budgets[1], count // 4)
    pos, pos_info = select_sign(1, budgets[0], count - neg_info["n"])
    if neg_info["n"] > pos_info["n"] // 3:
        del neg
        neg, neg_info = select_sign(-1, budgets[1], pos_info["n"] // 3)
    masks = [None] * len(halt.masks)
    stats = {"cut_target": count, "requested_cut_target": target, "budget_pos": budgets[0], "budget_neg": budgets[1]}
    for name, selected, result in (("pos", pos, pos_info), ("neg", neg, neg_info)):
        for i, mask in zip(indices, selected, strict=False):
            if masks[i] is None:
                masks[i] = mask
            else:
                masks[i] |= mask
        stats.update({f"{name}_{k}": v for k, v in result.items()})
    return [torch.zeros_like(m) if s is None else s for m, s in zip(halt.masks, masks, strict=True)], stats
