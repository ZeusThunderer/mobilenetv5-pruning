"""Signed pruning of disjoint input pairs, with optional least-squares compensation."""
import math

import torch
from torch.nn.functional import pad

from .adaptive import adaptive_masks
from .block_reconstruction import fit_block_survivors, fit_block_survivors_and_solver
from .stage2_costs import MSFA_FRACTION, MSFA_LAYERS

BLOCK = 64
BLOCK_METHODS = ("block", "curvature")
INITIAL_LAYOUT_BATCHES = 8
INITIAL_LAYOUT_SAMPLES = 256


def block_gram(samples):
    """Uncentred input second moments. Each block contains at most 64 channels."""
    x = pad(samples.detach().float(), (0, -samples.shape[-1] % BLOCK))
    x = x.reshape(x.shape[0], -1, BLOCK).transpose(0, 1)
    with torch.autocast(x.device.type, enabled=False):
        return x.transpose(1, 2).bmm(x)


def sample_inputs(module, data, *, samples=None):
    x = data[0].detach()
    if isinstance(module, torch.nn.Conv2d):
        n, _, h, w = x.shape
        p = sample_positions(n * h * w, x.device, samples)
        return x[p // (h * w), :, p // w % h, p % w]
    x = x.reshape(-1, x.shape[-1])
    if samples is None:
        return x[::max(1, len(x) // INITIAL_LAYOUT_SAMPLES)][:INITIAL_LAYOUT_SAMPLES]
    return x[sample_positions(len(x), x.device, samples)]


def sample_positions(size, device, samples):
    if samples is None:
        stride = max(1, size // INITIAL_LAYOUT_SAMPLES)
        return torch.arange(0, size, stride, device=device)[:INITIAL_LAYOUT_SAMPLES]
    count = min(samples, size)
    return (torch.arange(count, device=device) * size + size // 2) // count


@torch.no_grad()
def refresh_block_layout(model, layout, training_inputs, *, dtype=torch.bfloat16, samples=None):
    """Mix the frozen input moments with equally weighted observations from the current batch."""
    if samples is not None and (type(samples) is not int or samples <= INITIAL_LAYOUT_SAMPLES):
        raise ValueError("The refreshed ranking requires more samples than the frozen input panel")
    fresh = {}
    handles = []
    buffers = [(value, value.clone()) for value in model.buffers()]
    devices = [training_inputs.device] if training_inputs.is_cuda else []

    def capture(name):
        def hook(module, inputs):
            observed = sample_inputs(module, inputs, samples=samples)
            weight = INITIAL_LAYOUT_BATCHES * min(INITIAL_LAYOUT_SAMPLES, len(observed)) / len(observed)
            fresh[name] = block_gram(observed), weight
        return hook

    try:
        for name, module in model.named_modules():
            weight = f"{name}.weight"
            if weight in layout:
                handles.append(module.register_forward_pre_hook(capture(weight)))
        with torch.random.fork_rng(devices=devices), torch.autocast(training_inputs.device.type, dtype=dtype,
                                                                  enabled=training_inputs.is_cuda):
            model(training_inputs)
    finally:
        for handle in handles:
            handle.remove()
        for value, saved in buffers:
            value.copy_(saved)
    if fresh.keys() != layout.keys():
        raise ValueError("The current training batch did not cover the frozen reconstruction layers")
    return {name: layout[name].add(gram, alpha=weight) for name, (gram, weight) in fresh.items()}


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


def block_candidates(weights, live, gram):
    """Reserve an adjustable survivor in each occupied input block."""
    width = weights.shape[1]
    diagonal = gram.diagonal(dim1=1, dim2=2).clamp_min(0)
    importance = (weights.abs() * diagonal.sqrt().flatten()[:width]).masked_fill(~live, -torch.inf)
    ranking = pad(importance, (0, -width % BLOCK), value=-torch.inf).reshape(len(weights), -1, BLOCK)
    anchors = ranking.argmax(dim=-1)
    blocks = torch.arange(ranking.shape[1], device=weights.device)
    columns = (anchors + blocks * BLOCK).clamp_max(width - 1)
    return live.scatter(1, columns, False), anchors, diagonal


def cap_row_cuts(scores, live, eligible, fraction):
    """Keep the cheapest signed coordinates up to each output's live-input limit."""
    limits = (live.sum(dim=1) * fraction).ceil().to(torch.long)
    width = math.ceil(scores.shape[1] * fraction)
    costs, columns = scores.masked_fill(~eligible, torch.inf).topk(width, dim=1, largest=False)
    positions = torch.arange(width, device=scores.device)
    kept = torch.isfinite(costs) & (positions[None, :] < limits[:, None])
    return torch.zeros_like(eligible).scatter_(1, columns, kept)


def widen_row_cuts(edits, stats, base, maximum, select):
    """Try wider limits on the same gradient when the base cap cannot fill the cut."""
    shortfall = stats["cut_target"] - stats["pos_n"]
    if maximum is None or shortfall <= 0:
        return edits, stats
    for fraction in dict.fromkeys((min(base * 2, maximum), maximum)):
        wider, candidate = select(fraction)
        if candidate["pos_n"] > stats["pos_n"]:
            edits, stats = wider, {**candidate, "row_cut_base_shortfall": shortfall}
        if stats["pos_n"] == stats["cut_target"]:
            break
    return edits, stats


def curvature_penalty(scores, rms, discount, *, emphasize_signed_strength=False, activation_energy=None):
    penalty = (rms.square() if activation_energy is None else activation_energy) * discount
    if emphasize_signed_strength:
        penalty *= (rms / scores).clamp_min(1.)
    return penalty


def agreeing_positive_panels(value, first, second):
    sign = value.sign()
    return (first == sign) & (second.sign() == sign) & second.isfinite() & (sign != 0)


def layer_cut_limit_matches(stats, fraction, target, edits=None):
    counts = stats.get("layer_removed")
    limit = math.floor(fraction * target)
    return (stats.get("max_layer_cut_fraction") == fraction and stats.get("layer_count_limit") == limit
            and type(stats.get("layer_count_limit")) is int
            and isinstance(counts, dict) and all(type(n) is int and 0 < n <= limit for n in counts.values())
            and sum(counts.values()) == stats.get("pos_n")
            and (edits is None or counts == {name: edit["index"].numel() for name, edit in edits.items()}))


def stage2_cut_limit(target, fraction, maximum=None):
    fractional_limit = math.floor(target * fraction)
    if maximum is None:
        return fractional_limit
    if type(maximum) is not int or maximum <= 0:
        raise ValueError("An absolute Stage 2 cut limit must be a positive integer")
    return min(fractional_limit, maximum)


def select_curvature_edits(state, layout, target, risk_cap, *, budget_window=None, row_cut_fraction=None, carry_multiplier=1.5,
                           emphasize_signed_strength=False, minimize_signed_spend=False, signed_spend_margin=0.,
                           panel_agreement=None, prefer_agreeing_panels=False, maximize_agreeing_panels=False,
                           activation_residual=False, live_panel_floor=None, carry_ceiling=.05,
                           live_panel_consensus=False, compare_panel_consensus=False,
                           live_panel_consensus_energy_cap=None, live_stage2_cut_fraction=None, live_stage2_max_count=None, live_msfa_cut_fraction=None, layer_costs=None,
                           max_layer_cut_fraction=None):
    from .curvature_selection import (
        budget_with_carry,
        live_reconstruction_spend_cap,
        ranked_signed_prefix,
    )

    pruner, halt = state.pruner, state.halt
    use_carried_slack = activation_residual and budget_window is not None
    panels = state.collector.panel_history if live_panel_floor is not None or live_panel_consensus else None
    betas = {id(p): g["betas"][1] for g in state.optimizer.param_groups for p in g["params"]}
    candidates = []
    for i, item in enumerate(state.prunables):
        if item.name not in layout or i in pruner.exclude:
            continue
        w, gram = matrix(item.param), layout[item.name]
        live = matrix(halt.prunable(i)) & torch.isfinite(w) & (w != 0)
        allowed, anchors, diagonal = block_candidates(w, live, gram)
        adam = state.optimizer.state[item.param]
        correction = 1 - betas[id(item.param)] ** float(adam["step"])
        risk = w.abs() * (matrix(adam["exp_avg_sq"]) / correction).sqrt()
        scores = w * matrix(state.collector.grads[i])
        eligible_score = scores > pruner.noise_floor
        agrees = None
        if panels and i in panels["first"]:
            agrees = agreeing_positive_panels(w, matrix(panels["first"][i]), matrix(panels["second"][i]))
            if live_panel_floor is not None:
                eligible_score |= (scores > live_panel_floor) & agrees
        if live_panel_consensus and agrees is None:
            raise ValueError(f"Missing live training gradient panels for {item.name}")
        allowed &= torch.isfinite(scores) & eligible_score & (risk <= risk_cap)
        if row_cut_fraction is not None:
            allowed = cap_row_cuts(scores, ~matrix(halt.masks[i]) & (w != 0), allowed, row_cut_fraction)
        index = allowed.flatten().nonzero().flatten()
        if not index.numel():
            continue
        row, col = index // w.shape[1], index % w.shape[1]
        block, local = col // BLOCK, col % BLOCK
        anchor = anchors[row, block]
        widths = (w.shape[1] - torch.arange(len(gram), device=w.device) * BLOCK).clamp_max(BLOCK)
        stabilized = diagonal + (.01 * diagonal.sum(dim=1) / widths).unsqueeze(1)
        covariance = gram[block, local, anchor].square()
        product = stabilized[block, local] * stabilized[block, anchor]
        discount = (1 - covariance / product.clamp_min(1e-30)).clamp(.05, 1)
        rms = risk[row, col]
        signed = scores[row, col]
        energy = w[row, col].square() * diagonal[block, local] if activation_residual else None
        penalty = curvature_penalty(signed, rms, discount, emphasize_signed_strength=emphasize_signed_strength,
                                    activation_energy=energy)
        if layer_costs is not None:
            penalty = penalty * layer_costs[item.name]
        agreement = None
        if panel_agreement is not None:
            panel = panel_agreement.get(item.name)
            if panel is None or panel.dtype != torch.bool or panel.shape != item.param.shape or panel.device != w.device:
                raise ValueError(f"Missing or incompatible training gradient panel for {item.name}")
            agreement = matrix(panel)[row, col]
            if prefer_agreeing_panels and not maximize_agreeing_panels:
                penalty = torch.where(agreement, penalty, 4 * penalty)
        if live_panel_consensus:
            agreement = agrees[row, col]
        candidates.append((item.name, w, index, signed, rms, penalty, agreement))

    count = min(target, pruner.max_count) if pruner.max_count is not None else target
    stats = {"cut_target": count, "requested_cut_target": target, "budget_pos": pruner.budget_pos, "budget_neg": 0.,
             "neg_n": 0, "neg_sum": 0., "neg_thr": None, "neg_rms_ceiling": None, "neg_available": 0,
             "neg_target": count // 4, "neg_limit": "disabled", "pos_target": count,
             "risk_cap": risk_cap, "noise_floor": pruner.noise_floor}
    sizes = [c[2].numel() for c in candidates]
    layer_limit = math.floor(max_layer_cut_fraction * count) if max_layer_cut_fraction is not None else None
    capacity = [min(size, layer_limit) for size in sizes] if layer_limit is not None else sizes
    stats.update(pos_n=0, pos_sum=0., pos_thr=None, pos_rms_ceiling=None, pos_available=sum(capacity), pos_limit="pool",
                 pos_min_target_spend=None, pos_min_half_spend=None)
    if layer_costs is not None or layer_limit is not None:
        stats["layer_removed"] = {}
    if layer_limit is not None:
        stats.update(max_layer_cut_fraction=max_layer_cut_fraction, layer_count_limit=layer_limit)
    if row_cut_fraction is not None:
        stats["row_cut_fraction"] = row_cut_fraction
    if emphasize_signed_strength:
        stats["emphasize_signed_strength"] = True
    if minimize_signed_spend:
        stats["minimize_signed_spend"] = True
    if prefer_agreeing_panels:
        stats["prefer_agreeing_panels"] = True
    if maximize_agreeing_panels:
        stats["maximize_agreeing_panels"] = True
    if activation_residual:
        stats["activation_residual"] = True
    if panel_agreement is not None or live_panel_consensus:
        stats["panel_agreement_selected"] = 0
        stats["panel_agreement_available"] = int(torch.stack([part[6].sum() for part in candidates]).sum()) if candidates else 0
    if live_panel_consensus:
        stats.update(live_panel_consensus=True, panel_half_updates=state.collector.panel_half)
    if compare_panel_consensus:
        stats.update(baseline_count=0, baseline_agreeing=0)
    if live_stage2_cut_fraction is not None:
        stage2_limit = stage2_cut_limit(target, live_stage2_cut_fraction, live_stage2_max_count)
        stage2_available = sum(size for candidate, size in zip(candidates, capacity, strict=True)
                               if candidate[0].startswith("blocks.2."))
        stats.update(live_stage2_cut_fraction=live_stage2_cut_fraction, stage2_count=0, stage2_limit=stage2_limit,
                     pos_available=sum(capacity) - max(0, stage2_available - stage2_limit))
    if live_msfa_cut_fraction is not None:
        msfa_limit = math.floor(target * live_msfa_cut_fraction)
        msfa_available = sum(size for candidate, size in zip(candidates, capacity, strict=True)
                             if candidate[0] in MSFA_LAYERS)
        stats.update(msfa_count=0, msfa_limit=msfa_limit,
                     pos_available=stats["pos_available"] - max(0, msfa_available - msfa_limit))
    if not candidates:
        if live_panel_consensus_energy_cap is not None:
            stats.update(baseline_activation_penalty=0., live_panel_consensus_energy_cap=live_panel_consensus_energy_cap,
                         pos_minimum_energy_penalty=0., pos_selection_energy_penalty=0.)
        if budget_window is not None:
            slot, spent = budget_window
            stats.update(budget_pos=budget_with_carry(pruner.budget_pos, slot, spent, 0., multiplier=carry_multiplier,
                                                      signed_spend_margin=signed_spend_margin, ceiling=carry_ceiling),
                         pos_carry_min_spend=0.)
            if carry_ceiling != .05:
                stats["pos_carry_ceiling"] = carry_ceiling
            if use_carried_slack:
                stats["pos_selection_cap"] = live_reconstruction_spend_cap(stats["budget_pos"], 0.,
                                                                          signed_spend_margin=signed_spend_margin)
        if signed_spend_margin:
            stats["signed_spend_margin"] = signed_spend_margin
        return {}, stats
    score = torch.cat([c[3] for c in candidates])
    penalty = torch.cat([c[5] for c in candidates])
    quota = None
    if live_stage2_cut_fraction is not None:
        members = torch.cat([torch.full_like(c[3], c[0].startswith("blocks.2."), dtype=torch.bool) for c in candidates])
        quota = members, stage2_limit
    maximize = torch.cat([c[6] for c in candidates]) if maximize_agreeing_panels or live_panel_consensus else None
    ranking = {"budget_window": budget_window, "carry_multiplier": carry_multiplier,
               "minimize_signed_spend": minimize_signed_spend, "signed_spend_margin": signed_spend_margin,
               "use_carried_slack": use_carried_slack, "carry_ceiling": carry_ceiling}
    if live_msfa_cut_fraction is not None:
        msfa = torch.cat([torch.full_like(c[3], c[0] in MSFA_LAYERS, dtype=torch.bool) for c in candidates])
        ranking["msfa_quota"] = msfa, msfa_limit
    if compare_panel_consensus and live_panel_consensus_energy_cap is None:
        baseline = ranked_signed_prefix(score, penalty, count, pruner.budget_pos, stats={}, **ranking)
        stats.update(baseline_count=baseline.numel(), baseline_agreeing=int(maximize[baseline].sum()))
    chosen = ranked_signed_prefix(score, penalty, count, pruner.budget_pos, stats=stats,
                                  maximize_agreement=maximize, agreement_energy_cap=live_panel_consensus_energy_cap,
                                  stage2_quota=quota, layer_quota=None if layer_limit is None else (sizes, layer_limit),
                                  **ranking).sort().values
    if not chosen.numel():
        return {}, {**stats, "pos_limit": "budget"}
    offsets = torch.as_tensor(sizes, device=score.device).cumsum(0)
    split = torch.searchsorted(chosen, offsets).diff(prepend=offsets.new_zeros(1)).tolist()
    edits, offset, maximum_risk = {}, 0, 0.
    agreed = []
    for (name, w, index, scores, risk, _, agreement), group in zip(candidates, chosen.split(split), strict=True):
        local = group - offset
        offset += index.numel()
        if local.numel():
            ids = index[local]
            edits[name] = {"index": ids, "value": w[ids // w.shape[1], ids % w.shape[1]], "wdw": scores[local]}
            maximum_risk = max(maximum_risk, float(risk[local].max()))
            if agreement is not None:
                agreed.append(agreement[local].sum())
    n = chosen.numel()
    limit = "target" if n == target else "count_cap" if n == count else "pool" if n == stats["pos_available"] else "budget"
    stats.update(pos_n=n, pos_sum=float(score[chosen].sum(dtype=torch.float64)), pos_thr=float(score[chosen].max()),
                 pos_rms_ceiling=maximum_risk, pos_limit=limit)
    if agreed:
        stats["panel_agreement_selected"] = int(torch.stack(agreed).sum())
    if quota is not None:
        stats["stage2_count"] = int(members[chosen].sum())
    if live_msfa_cut_fraction is not None:
        stats["msfa_count"] = int(msfa[chosen].sum())
    if layer_costs is not None or layer_limit is not None:
        stats["layer_removed"] = {name: edit["index"].numel() for name, edit in edits.items()}
    return edits, stats


@torch.no_grad()
def select_edits(state, layout, target, risk_cap, *, block=False, curvature=False, budget_window=None,
                 row_cut_fraction=None, carry_multiplier=1.5, emphasize_signed_strength=False, minimize_signed_spend=False,
                 signed_spend_margin=0., panel_agreement=None, prefer_agreeing_panels=False, maximize_agreeing_panels=False,
                 activation_residual=False, live_panel_floor=None, carry_ceiling=.05, live_panel_consensus=False,
                 compare_panel_consensus=False, live_panel_consensus_energy_cap=None, live_stage2_cut_fraction=None,
                 live_stage2_max_count=None, live_msfa_cut_fraction=None, layer_costs=None, max_layer_cut_fraction=None):
    pruner, halt = state.pruner, state.halt
    if live_panel_floor is not None and (
        not curvature or type(live_panel_floor) not in (int, float) or not 0 < live_panel_floor < pruner.noise_floor
        or not state.collector.panels_ready
    ):
        raise ValueError("Sub-floor selection requires two complete FP32 training panels")
    if pruner.budget_neg:
        raise ValueError("Reconstruction requires a positive-only signed budget")
    if row_cut_fraction is not None and (not curvature or type(row_cut_fraction) not in (int, float) or not 0 < row_cut_fraction <= 1):
        raise ValueError("A row cut limit requires curvature ranking and a fraction in (0, 1]")
    if carry_multiplier != 1.5 and (not curvature or budget_window is None
                                    or type(carry_multiplier) not in (int, float) or not 1.5 < carry_multiplier <= 2.):
        raise ValueError("Additional signed carry requires a bounded curvature budget window")
    if carry_ceiling != .05 and (
        carry_ceiling != .075 or pruner.budget_pos != .05 or budget_window is None or not curvature or not activation_residual
    ):
        raise ValueError("A wider live spend ceiling requires carried activation-ranked curvature at a .05 nominal budget")
    if type(emphasize_signed_strength) is not bool or emphasize_signed_strength and not curvature:
        raise ValueError("Signed-strength ranking requires bounded curvature")
    if type(minimize_signed_spend) is not bool or minimize_signed_spend and not curvature:
        raise ValueError("Minimum signed spend requires bounded curvature")
    if (type(signed_spend_margin) not in (int, float) or not math.isfinite(signed_spend_margin)
            or signed_spend_margin < 0 or signed_spend_margin and not minimize_signed_spend):
        raise ValueError("A signed spend margin requires bounded minimum-spend curvature")
    if (type(prefer_agreeing_panels) is not bool or prefer_agreeing_panels and (panel_agreement is None or not signed_spend_margin)
            or panel_agreement is not None and (not isinstance(panel_agreement, dict) or not curvature or budget_window is not None)):
        raise ValueError("Training gradient panels require a frozen curvature cut with signed budget room")
    if type(maximize_agreeing_panels) is not bool or maximize_agreeing_panels and not prefer_agreeing_panels:
        raise ValueError("Maximum panel agreement requires training gradient panels")
    if type(activation_residual) is not bool or activation_residual and (
        not curvature or not minimize_signed_spend or panel_agreement is not None
        or (budget_window is None and not signed_spend_margin)
    ):
        raise ValueError("Activation ranking requires minimum-spend curvature with a frozen margin or carried budget")
    if live_panel_consensus and (
        not activation_residual or not minimize_signed_spend or not signed_spend_margin or budget_window is None
        or live_panel_floor is not None or panel_agreement is not None
        or not state.collector.panels_ready or state.collector.panel_half != 32
    ):
        raise ValueError("Live consensus requires two complete FP32 panels and minimum-spend carried activation ranking")
    if compare_panel_consensus and not live_panel_consensus:
        raise ValueError("A live panel comparison requires the consensus ranking")
    if live_panel_consensus_energy_cap is not None and (
        not live_panel_consensus or type(live_panel_consensus_energy_cap) not in (int, float)
        or not 1 <= live_panel_consensus_energy_cap < math.inf
    ):
        raise ValueError("The live panel energy cap requires consensus and a finite factor at least one")
    if live_stage2_cut_fraction is not None and (
        type(live_stage2_cut_fraction) not in (int, float) or not 0 < live_stage2_cut_fraction < 1
        or not activation_residual or budget_window is None or live_panel_floor is not None or live_panel_consensus
    ):
        raise ValueError("A live stage 2 quota requires carried activation ranking without panel selection or backfill")
    if live_msfa_cut_fraction is not None and (
        live_msfa_cut_fraction != MSFA_FRACTION or live_stage2_cut_fraction != .22 or max_layer_cut_fraction != .12
        or not MSFA_LAYERS.issubset(layout) or live_stage2_max_count is not None or not curvature
    ):
        raise ValueError("MSFA allocation requires both registered pointwise layers and the extended live quotas")
    if live_stage2_max_count is not None and live_stage2_cut_fraction is None:
        raise ValueError("An absolute Stage 2 cut limit requires its fractional quota")
    if layer_costs is not None and not activation_residual:
        raise ValueError("Calibrated layer costs require activation-residual ranking")
    if max_layer_cut_fraction is not None and (
        type(max_layer_cut_fraction) not in (int, float) or not 0 < max_layer_cut_fraction < 1
        or not activation_residual or live_panel_floor is not None or live_panel_consensus or maximize_agreeing_panels
    ):
        raise ValueError("A layer cut limit requires activation ranking without panel consensus or backfill")
    if curvature:
        if not block:
            raise ValueError("Curvature ranking requires block activation statistics")
        return select_curvature_edits(state, layout, target, risk_cap, budget_window=budget_window,
                                      row_cut_fraction=row_cut_fraction, carry_multiplier=carry_multiplier,
                                      emphasize_signed_strength=emphasize_signed_strength,
                                      minimize_signed_spend=minimize_signed_spend, signed_spend_margin=signed_spend_margin,
                                      panel_agreement=panel_agreement, prefer_agreeing_panels=prefer_agreeing_panels,
                                      maximize_agreeing_panels=maximize_agreeing_panels, activation_residual=activation_residual,
                                      live_panel_floor=live_panel_floor, carry_ceiling=carry_ceiling,
                                      live_panel_consensus=live_panel_consensus, compare_panel_consensus=compare_panel_consensus,
                                      live_panel_consensus_energy_cap=live_panel_consensus_energy_cap,
                                      live_stage2_cut_fraction=live_stage2_cut_fraction, live_stage2_max_count=live_stage2_max_count,
                                      live_msfa_cut_fraction=live_msfa_cut_fraction, layer_costs=layer_costs,
                                      max_layer_cut_fraction=max_layer_cut_fraction)
    if budget_window is not None:
        raise ValueError("Signed budget carry requires curvature ranking")
    allowed = {}
    betas = {id(p): g["betas"][1] for g in state.optimizer.param_groups for p in g["params"]}
    for i, item in enumerate(state.prunables):
        if item.name not in layout or i in pruner.exclude:
            continue
        weights = matrix(item.param)
        if block:
            live = matrix(halt.prunable(i)) & torch.isfinite(weights) & (weights != 0)
            keep, _, _ = block_candidates(weights, live, layout[item.name])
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


def _survivor_projection(delta, gradient):
    return (delta * gradient).masked_fill_(delta == 0, 0).sum(dim=1)


def _project_survivor_rows(original, delta, live, gradient, cost, allowance, solve, dtype):
    direction = solve(gradient, live)
    denominator = _survivor_projection(direction, gradient)
    multiplier = (cost - allowance) / denominator
    valid = (denominator > 0) & torch.isfinite(denominator) & torch.isfinite(multiplier)
    exact = original + delta - multiplier[:, None] * direction
    rounded = exact.to(dtype)
    actual = _survivor_projection((rounded.double() - original).masked_fill(~live, 0), gradient)

    # A boundary solution can round to the wrong side. Move it inward by the
    # observed excess and one storage-precision unit of the projected magnitude.
    overshot = valid & torch.isfinite(actual) & (actual > allowance)
    magnitude = _survivor_projection(exact.abs().masked_fill(~live, 0), gradient.abs())
    backoff = ((actual - allowance).clamp_min(0) + torch.finfo(dtype).eps * magnitude) / denominator
    inward = (exact - backoff[:, None] * direction).to(dtype)
    candidate = torch.where(overshot[:, None], inward, rounded)
    final = _survivor_projection((candidate.double() - original).masked_fill(~live, 0), gradient)
    feasible = valid & torch.isfinite(final) & (final <= allowance)
    return candidate, feasible


def _limit_block_compensation(weights, fitted, survivors, gradient, rows, benefit, *, solve=None):
    # Work in row slabs, as in the least-squares fit, to bound FP64 scratch memory.
    metrics = benefit.new_zeros(5)
    for start in range(0, weights.shape[0], 256):
        slab = slice(start, start + 256)
        original, live = weights[slab].double(), survivors[slab]
        grad, allowance = gradient[rows[slab]], benefit[slab] * .5
        delta = (fitted[slab].double() - original).masked_fill_(~live, 0)
        cost = _survivor_projection(delta, grad)
        over = cost > allowance
        finite = torch.isfinite(cost)
        limited = over | ~finite
        scale = torch.where(over & finite, allowance / cost, 1.)
        rounded = (original + delta * scale[:, None]).to(weights.dtype)
        projected_rows = torch.zeros_like(limited)
        if solve is not None:
            selected = (over & finite).nonzero().flatten()
            if selected.numel():
                projected, feasible = _project_survivor_rows(
                    original[selected], delta[selected], live[selected], grad[selected], cost[selected],
                    allowance[selected], solve, weights.dtype,
                )
                rounded[selected] = torch.where(feasible[:, None], projected, rounded[selected])
                projected_rows[selected] = feasible
        candidate = torch.where(live & limited[:, None], rounded, fitted[slab])
        actual_delta = (candidate.double() - original).masked_fill_(~live, 0)
        actual_cost = _survivor_projection(actual_delta, grad)
        reverted = limited & (~torch.isfinite(actual_cost) | (actual_cost > allowance))
        fitted[slab] = torch.where(live & reverted[:, None], weights[slab], candidate)
        metrics += torch.stack((limited.sum(), reverted.sum(), actual_cost.masked_fill(reverted, 0).sum(),
                                cost.sum(), (projected_rows & ~reverted).sum()))
    return metrics


@torch.no_grad()
def apply_edits(state, layout, edits, stats, method, *, budget_limit=None, limit_compensation=False,
                project_compensation=False, localize_compensation=False, live_panel_floor=None,
                stage_local_fit=None):
    if stage_local_fit is not None and not localize_compensation:
        raise ValueError("Staged compensation requires a localized fit")
    if method not in ("direct", "compensated", *BLOCK_METHODS):
        raise ValueError("Unknown reconstruction method")
    if limit_compensation and method != "curvature":
        raise ValueError("The compensation limit requires live curvature pruning")
    if project_compensation and not limit_compensation:
        raise ValueError("Compensation projection requires the live curvature compensation limit")
    if localize_compensation and not project_compensation:
        raise ValueError("Localized compensation requires projection")
    if live_panel_floor is not None and (
        method != "curvature" or not 0 < live_panel_floor < state.pruner.noise_floor or not state.collector.panels_ready
    ):
        raise ValueError("Sub-floor edits require two complete FP32 training panels")
    block_fit = method in BLOCK_METHODS
    pending, count, spent, below = [], 0, 0., 0
    by_name = {item.name: (i, item) for i, item in enumerate(state.prunables)}
    indexed, bounds = [], {}
    for name, edit in edits.items():
        i, item = by_name[name]
        if i in state.pruner.exclude or item.group == "stem" or not (
            item.param.ndim == 2 or item.param.ndim == 4 and item.param.shape[2:] == (1, 1)
        ):
            raise ValueError(f"Ineligible reconstruction layer {name}")
        w, mask = matrix(item.param), matrix(state.halt.masks[i])
        protect = matrix(state.halt.protect[i])
        index, original, score = (edit[k] for k in ("index", "value", "wdw"))
        if index.dtype != torch.long:
            raise ValueError(f"Invalid reconstruction indexes in {name}")
        valid = ((index >= 0) & (index < w.numel())).all()
        bounds.setdefault(valid.device, []).append((name, valid))
        indexed.append((name, i, w, mask, protect, index, original, score))
    for entries in bounds.values():
        valid = torch.stack([flag for _, flag in entries]).tolist()
        for (name, _), in_bounds in zip(entries, valid, strict=True):
            if not in_bounds:
                raise ValueError(f"Invalid reconstruction indexes in {name}")

    block_checks = {}
    block_spend = [0.] * len(indexed)
    for order, (name, i, w, mask, protect, index, original, score) in enumerate(indexed):
        row, col = index // w.shape[1], index % w.shape[1]
        valid_score = score > state.pruner.noise_floor
        if live_panel_floor is not None and not valid_score.all():
            panels = state.collector.panel_history
            if i in panels["first"]:
                first, second = (matrix(panels[group][i])[row, col] for group in ("first", "second"))
                current = matrix(state.collector.grads[i])[row, col]
                backfill = (~valid_score & (score > live_panel_floor) & (score == original * current)
                            & agreeing_positive_panels(original, first, second))
                below += int(backfill.sum())
                valid_score |= backfill
        count += index.numel()
        if block_fit:
            if name not in layout:
                raise ValueError(f"Duplicate or uncalibrated reconstruction selection in {name}")
            if original.shape != index.shape or score.shape != index.shape:
                raise ValueError(f"Stale, protected or invalid reconstruction selection in {name}")
            ordered = index.flatten().sort().values
            distinct = (ordered[1:] != ordered[:-1]).all()
            current = ((w[row, col] == original) & ~mask[row, col] & (protect[row, col] == 0)
                       & torch.isfinite(score) & valid_score & torch.isfinite(original) & (original != 0)).all()
            gradient = matrix(state.collector.grads[i]) if limit_compensation else None
            same_gradient = distinct.new_ones(())
            if gradient is not None:
                if gradient.dtype != torch.float32:
                    raise ValueError(f"Curvature selection differs from the current FP32 gradient in {name}")
                same_gradient = (original * gradient[row, col] == score).all()
            checks = torch.stack((current, distinct, same_gradient, score.sum(dtype=torch.float64)))
            block_checks.setdefault(checks.device, []).append((order, name, checks))
            pending.append((w, mask, row, col, protect, layout[name], gradient, score))
            continue
        if (not torch.equal(w[row, col], original) or (mask[row, col] | (protect[row, col] != 0)).any()
                or not torch.all(torch.isfinite(score) & valid_score)
                or not torch.all(torch.isfinite(original) & (original != 0))):
            raise ValueError(f"Stale, protected or invalid reconstruction selection in {name}")
        spent += float(score.sum(dtype=torch.float64))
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
        pending.append((w, mask, row, col, other, fitted, None, None))
    # Finish every validation before writing survivor weights or masks. Transfer
    # the small results together so no layer needs its own CUDA synchronization.
    for entries in block_checks.values():
        results = torch.stack([checks for _, _, checks in entries]).tolist()
        for (order, name, _), (current, distinct, same_gradient, cost) in zip(entries, results, strict=True):
            if not current:
                raise ValueError(f"Stale, protected or invalid reconstruction selection in {name}")
            if not distinct:
                raise ValueError(f"Duplicate or uncalibrated reconstruction selection in {name}")
            if not same_gradient:
                raise ValueError(f"Curvature selection differs from the current FP32 gradient in {name}")
            block_spend[order] = cost
    if block_fit:
        for cost in block_spend:
            spent += cost
    limit = state.pruner.budget_pos if budget_limit is None else budget_limit
    if (count != stats["pos_n"] or count > stats["cut_target"] or not 0 <= spent <= limit
            or not math.isclose(spent, stats["pos_sum"], rel_tol=1e-10, abs_tol=1e-15)):
        raise ValueError("Reconstruction selection differs from the verified signed dose")
    if live_panel_floor is not None:
        stats.update(live_panel_floor=live_panel_floor, panel_backfill_n=below, panel_half_updates=state.collector.panel_half)
    compensation_metrics, local_counts = {}, []
    for name, (w, mask, row, col, other, fit_data, gradient, score) in zip(edits, pending, strict=True):
        if block_fit:
            rows, inverse = row.unique(return_inverse=True)
            weights = w[rows]
            victims = torch.zeros_like(weights, dtype=torch.bool)
            victims[inverse, col] = True
            survivors = ~(mask[rows] | victims) & (other[rows] == 0) & (weights != 0)
            if localize_compensation:
                block_width = fit_data.shape[-1]
                touched_blocks = victims.new_zeros((rows.numel(), fit_data.shape[0]))
                touched_blocks[inverse, col // block_width] = True
                columns = torch.arange(weights.shape[1], device=weights.device) // block_width
                survivors &= touched_blocks[:, columns]
                local_counts.append(torch.stack((touched_blocks.sum(), survivors.sum())))
            if project_compensation:
                fitted, solve = fit_block_survivors_and_solver(weights, victims, survivors, fit_data)
            else:
                fitted = fit_block_survivors(weights, victims, survivors, fit_data)
                solve = None
            if not torch.isfinite(fitted).all():
                raise ValueError("Block reconstruction produced nonfinite survivor weights")
            if gradient is not None:
                benefit = score.new_zeros(rows.shape, dtype=torch.float64).index_add_(0, inverse, score.double())
                metrics = _limit_block_compensation(
                    weights, fitted, survivors, gradient, rows, benefit, solve=solve,
                )
                compensation_metrics.setdefault(metrics.device, []).append(metrics)
            if localize_compensation:
                local_rows, local_columns = survivors.nonzero(as_tuple=True)
                survivor_rows = rows[local_rows]
                replacement = fitted[local_rows, local_columns]
                if stage_local_fit is not None:
                    stage_local_fit(name, survivor_rows * w.shape[1] + local_columns,
                                    weights[local_rows, local_columns], replacement)
                    continue
                w[survivor_rows, local_columns] = replacement
            else:
                w[rows] = fitted
        elif method == "compensated":
            w[row, other] = fit_data
        w[row, col] = 0
        mask[row, col] = True
    if limit_compensation:
        # Transfer one small array per device after all fits. Keep the per-layer
        # FP64 costs for the same host-side summation used by the signed receipt.
        measured = [row for layers in compensation_metrics.values() for row in torch.stack(layers).tolist()]
        unlimited = [row[3] for row in measured]
        stats.update(compensation_limited_rows=sum(int(row[0]) for row in measured),
                     compensation_reverted_rows=sum(int(row[1]) for row in measured),
                     compensation_projected_cost=math.fsum(row[2] for row in measured),
                     compensation_unlimited_cost=math.fsum(unlimited) if all(map(math.isfinite, unlimited)) else None)
        if project_compensation:
            stats["compensation_projected_rows"] = sum(int(row[4]) for row in measured)
    if localize_compensation:
        blocks, survivors = torch.stack(local_counts).sum(0).tolist() if local_counts else (0, 0)
        stats.update(compensation_local_blocks=blocks, compensation_local_survivors=survivors)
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
