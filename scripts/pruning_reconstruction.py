"""Freeze one common first cut and activation-based input pairs at an accepted parent."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np
import torch
from fast_pruning import record

from sparsify.data.packed import PackedImageNet
from sparsify.diagnostics import grads
from sparsify.pruning.block_reconstruction import fit_block_survivors
from sparsify.pruning.reconstruction import (
    BLOCK,
    INITIAL_LAYOUT_BATCHES,
    apply_edits,
    block_gram,
    channel_pairs,
    matrix,
    sample_inputs,
    select_edits,
    widen_row_cuts,
)
from sparsify.pruning.stage2_costs import (
    MSFA_LAYERS,
    probe_target,
    validate_stage2_costs,
)
from sparsify.train.config import load
from sparsify.train.evaluate import (
    autotune_headroom,
    evaluate,
    evaluate_deterministic_holdout,
)
from sparsify.train.loop import soft_ce
from sparsify.train.state import aug_cfg, build_state

TRAIN_PANEL_MARGIN_RADIUS = .25
STAGE2_PREFIX = "blocks.2."
STAGE3_PREFIX = "blocks.3."
STAGE2_LIVE_LAYOUT_LAYERS = "stage2_live_layout_layers"
STAGE2_LIVE_LAYOUT_SHA256 = "stage2_live_layout_sha256"


def validate_stage2_live_calibration(pruning, *, block, curvature, activation_residual, calibrated_allocation,
                                    baseline_output):
    if (getattr(pruning, "layer_prefix", None) != STAGE3_PREFIX
            or not {"stem", "classifier"}.issubset(getattr(pruning, "exclude_groups", ()) or ())
            or not (block and curvature and activation_residual and calibrated_allocation)
            or baseline_output is not None):
        raise ValueError("Stage 2 live calibration requires protected Stage 3 doses with calibrated block curvature")


def validate_stage2_live_joint_dose(output, budget, target, risk_cap, also):
    other, other_budget, other_target, other_risk = also
    if (output.with_suffix(".json").resolve() == other.with_suffix(".json").resolve()
            or other_budget != budget or other_risk != risk_cap
            or type(target) is not int or type(other_target) is not int
            or min(target, other_target) < 1 or target == other_target):
        raise ValueError("Stage 2 live joint calibration requires distinct outputs and targets at the same budget and risk")


def stage2_live_layout_count(receipt):
    if STAGE2_LIVE_LAYOUT_LAYERS not in receipt:
        return None
    count = receipt[STAGE2_LIVE_LAYOUT_LAYERS]
    if type(count) is not int or count < 1:
        raise ValueError("Frozen reconstruction receipt has an invalid Stage 2 live layout count")
    return count


def stage2_live_layout_digest(layout):
    """Hash the sorted layer names, tensor dimensions and little-endian FP32 Gram values."""
    digest = hashlib.sha256()
    for name, gram in sorted(layout.items()):
        digest.update(json.dumps((name, tuple(gram.shape)), separators=(",", ":")).encode())
        digest.update(memoryview(gram.contiguous().numpy().astype("<f4", copy=False)).cast("B"))
    return digest.hexdigest()


def stage2_live_layout_checksum(receipt):
    if STAGE2_LIVE_LAYOUT_SHA256 not in receipt:
        return None
    digest = receipt[STAGE2_LIVE_LAYOUT_SHA256]
    if (stage2_live_layout_count(receipt) is None or not isinstance(digest, str)
            or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("Frozen reconstruction receipt has an invalid Stage 2 live layout checksum")
    return digest


def _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                     maximize_agreeing_panels, activation_residual=False, max_layer_cut_fraction=None):
    if type(minimize_signed_spend) is not bool or minimize_signed_spend and not curvature:
        raise ValueError("Minimum signed spend requires curvature ranking and a boolean setting")
    if (type(signed_spend_margin) not in (int, float) or not math.isfinite(signed_spend_margin)
            or signed_spend_margin < 0):
        raise ValueError("Signed spend margin must be finite and nonnegative")
    if signed_spend_margin and not minimize_signed_spend:
        raise ValueError("Positive signed spend margin requires minimum signed spend")
    if type(prefer_agreeing_panels) is not bool or prefer_agreeing_panels and (not curvature or not signed_spend_margin):
        raise ValueError("Panel agreement preference requires curvature ranking and a positive signed spend margin")
    if type(maximize_agreeing_panels) is not bool or maximize_agreeing_panels and not prefer_agreeing_panels:
        raise ValueError("Maximizing panel agreement requires panel agreement preference and a positive signed spend margin")
    if type(activation_residual) is not bool or activation_residual and (
        not curvature or not signed_spend_margin or prefer_agreeing_panels
    ):
        raise ValueError("Activation residual ranking requires bounded curvature and a positive signed spend margin")
    options = {"minimize_signed_spend": True} if minimize_signed_spend else {}
    if signed_spend_margin:
        options["signed_spend_margin"] = float(signed_spend_margin)
    if prefer_agreeing_panels:
        options["prefer_agreeing_panels"] = True
    if maximize_agreeing_panels:
        options["maximize_agreeing_panels"] = True
    if activation_residual:
        options["activation_residual"] = True
    if max_layer_cut_fraction is not None:
        if type(max_layer_cut_fraction) not in (int, float) or not 0 < max_layer_cut_fraction < 1 or not activation_residual:
            raise ValueError("A layer cut limit requires activation residual ranking and a fraction in (0, 1)")
        options["max_layer_cut_fraction"] = max_layer_cut_fraction
    return options


def compensated_residual(weights, index, available, gram):
    """Fraction of diagonal deletion energy left after fitting the live input coefficients."""
    victims = torch.zeros_like(available)
    victims.view(-1)[index] = True
    updated = fit_block_survivors(weights, victims, available & ~victims, gram)
    width = gram.shape[-1]
    delta = torch.nn.functional.pad(updated - weights, (0, -weights.shape[1] % width))
    delta = delta.reshape(weights.shape[0], -1, width)
    energy = torch.einsum("rbi,bij,rbj->", delta, gram, delta).clamp_min(0)
    diagonal = gram.diagonal(dim1=-2, dim2=-1).flatten()[:weights.shape[1]]
    raw = (weights.square() * victims * diagonal).sum()
    return torch.where(raw > 0, energy / raw, 1.)


@torch.no_grad()
def measure_layer_costs(state, layout, edits):
    residuals = {}
    for i, item in enumerate(state.prunables):
        if item.name not in edits:
            continue
        weight = matrix(item.param)
        selected = edits[item.name]["index"]
        victim_rows, columns = selected // weight.shape[1], selected % weight.shape[1]
        rows = victim_rows.unique()
        rows = rows[::math.ceil(rows.numel() / 16)][:16].contiguous()
        local = torch.searchsorted(rows, victim_rows).clamp_max(rows.numel() - 1)
        keep = rows[local] == victim_rows
        index = local[keep] * weight.shape[1] + columns[keep]
        weights = weight[rows]
        allowed = matrix(state.halt.prunable(i))[rows] & (weights != 0)
        residuals[item.name] = compensated_residual(weights, index, allowed, layout[item.name])
    fractions = dict(zip(residuals, torch.stack(list(residuals.values())).tolist(), strict=True)) if residuals else {}
    fractions = {name: max(.05, fraction) for name, fraction in fractions.items() if math.isfinite(fraction)}
    reference = median(fractions.values()) if fractions else 1.
    return {name: min(4., max(.25, fractions.get(name, reference) / reference)) for name in layout}


@torch.no_grad()
def measure_stage2_costs(state, layout, target, risk_cap, row_fraction, options):
    """Score proposed Stage 2 deletions on the same fresh gradient without applying any edits."""
    slots = {i for i, item in enumerate(state.prunables) if item.name in layout}
    if (not slots or not slots.issubset(state.pruner.exclude) or len(slots) != len(layout)
            or any(not name.startswith(STAGE2_PREFIX) and name not in MSFA_LAYERS for name in layout)):
        raise ValueError("Stage 2 cost probe requires a separate set of protected layers")
    probe = copy(state)
    probe.pruner = copy(state.pruner)
    probe.pruner.exclude = tuple(i for i in range(len(state.prunables)) if i not in slots)
    count = probe_target(target)
    edits, stats = select_edits(probe, layout, count, risk_cap, block=True, curvature=True,
                                row_cut_fraction=row_fraction, **options)
    return {
        "stage2_layer_costs": measure_layer_costs(probe, layout, edits),
        "stage2_cost_probe": {"target": count, "selected": stats["pos_n"], "signed_spend": stats["pos_sum"],
                              "layer_counts": {name: edit["index"].numel() for name, edit in edits.items()}},
    }


@dataclass(frozen=True)
class TrainingPanelScore:
    loss: float
    labels: torch.Tensor
    correct: torch.Tensor
    margin: torch.Tensor


@torch.no_grad()
def score_training_panel(state, batches, *, deterministic=False):
    cfg = state.cfg
    labels, correct, margins = [], [], []

    def observe(logits, target, leaders):
        matches = leaders[:, 0] == target
        rival = torch.where(matches, leaders[:, 1], leaders[:, 0])
        target_scores = logits.gather(1, target[:, None]).flatten().float()
        rival_scores = logits.gather(1, rival[:, None]).flatten().float()
        labels.append(target)
        correct.append(matches)
        margins.append(target_scores - rival_scores)

    evaluator = evaluate_deterministic_holdout if deterministic else evaluate
    result = evaluator(state.model, ((x.to(state.device), y.to(state.device)) for x, y in batches),
                       smoothing=cfg.aug.smoothing, score_observer=observe)
    score = TrainingPanelScore(result["loss"], torch.cat(labels).cpu(), torch.cat(correct).cpu(), torch.cat(margins).cpu())
    if not math.isfinite(score.loss) or not torch.isfinite(score.margin).all():
        raise ValueError("Nonfinite classification score in the independent training panel")
    return score


def compare_training_panel(baseline, edited):
    """Measure paired decision changes on a fixed, labelled training panel."""
    if not torch.equal(baseline.labels, edited.labels):
        raise ValueError("The reconstruction comparison changed its training labels")
    margin_delta = edited.margin - baseline.margin
    near_boundary = baseline.margin.abs() <= TRAIN_PANEL_MARGIN_RADIUS
    return {"correct_to_wrong": int((baseline.correct & ~edited.correct).sum()),
            "wrong_to_correct": int((~baseline.correct & edited.correct).sum()),
            "mean_margin_delta": float(margin_delta.mean()), "near_boundary_images": int(near_boundary.sum()),
            "near_boundary_mean_margin_delta": float(margin_delta[near_boundary].mean()) if near_boundary.any() else None,
            "baseline_ties": int((baseline.margin == 0).sum()), "edited_ties": int((edited.margin == 0).sum())}


@torch.no_grad()
def compare_train_cut(state, layout, indices, batches, baseline, original, calibrated):
    if baseline.labels.numel() != len(indices):
        raise ValueError("The scored training panel is incomplete")
    weights = {item.name: (matrix(item.param), matrix(mask))
               for item, mask in zip(state.prunables, state.halt.masks, strict=True)}
    measurements = []
    for edits, stats in (original, calibrated):
        saved = {}
        try:
            for name, edit in edits.items():
                weight, mask = weights[name]
                rows = (edit["index"] // weight.shape[1]).unique()
                saved[name] = (rows, weight[rows], mask[rows])
            apply_edits(state, layout, edits, stats, "curvature")
            measurements.append(score_training_panel(state, batches))
        finally:
            for name, (rows, values, masks) in saved.items():
                weight, mask = weights[name]
                weight[rows], mask[rows] = values, masks
    counts = [stats["pos_n"] for _, stats in (original, calibrated)]
    minimum = math.ceil(.98 * original[1]["requested_cut_target"])
    choose_calibrated = ((counts[1] >= minimum and (counts[0] < minimum or measurements[1].loss <= measurements[0].loss))
                         or counts[0] < minimum and counts[1] > counts[0])
    return {"images": len(indices), "indices_sha256": hashlib.sha256(json.dumps(indices).encode()).hexdigest(),
            "baseline_ce": baseline.loss, "ordinary_delta_ce": measurements[0].loss - baseline.loss,
            "calibrated_delta_ce": measurements[1].loss - baseline.loss, "ordinary_count": counts[0],
            "ordinary_decision_changes": compare_training_panel(baseline, measurements[0]),
            "calibrated_decision_changes": compare_training_panel(baseline, measurements[1]),
            "calibrated_count": counts[1], "calibrated_selected": choose_calibrated}


def freeze_pack(state, layout, parent, output, budget, target, risk_cap, *, block, images, unobserved, curvature=False,
                model_drop_rate=None, pruning_config=None, label_smoothing=None, row_cut_fraction=None,
                emphasize_signed_strength=False, minimize_signed_spend=False, signed_spend_margin=0.,
                prefer_agreeing_panels=False, panel_agreement=None, maximize_agreeing_panels=False,
                activation_residual=False, measure_activation_energy=False, first_row_cut_fraction_max=None,
                train_img_size=None, shared_calibration_origin=None, independent_panel=None, max_layer_cut_fraction=None,
                stage2_live_layout=None, calibrate_stage2_costs=False):
    ranking = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual, max_layer_cut_fraction)
    if prefer_agreeing_panels and panel_agreement is None:
        raise ValueError("Panel agreement preference requires observed training panels")
    if panel_agreement is not None and not curvature:
        raise ValueError("Training panel agreement requires curvature ranking")
    if first_row_cut_fraction_max is not None and (
        not curvature or type(row_cut_fraction) not in (int, float)
        or type(first_row_cut_fraction_max) not in (int, float) or not 0 < row_cut_fraction < first_row_cut_fraction_max <= 1
    ):
        raise ValueError("Adaptive first row limit requires a bounded curvature row range")
    state.pruner.budget_pos, state.pruner.budget_neg, state.pruner.max_count = budget, 0., target
    options = dict(ranking)
    if panel_agreement is not None:
        options.update(panel_agreement=panel_agreement, prefer_agreeing_panels=prefer_agreeing_panels)
    if emphasize_signed_strength:
        options["emphasize_signed_strength"] = True

    def select(fraction, **changes):
        return select_edits(state, layout, target, risk_cap, block=block, curvature=curvature,
                            row_cut_fraction=fraction, **options, **changes)

    edits, stats = select(row_cut_fraction)
    if first_row_cut_fraction_max is not None:
        edits, stats = widen_row_cuts(edits, stats, row_cut_fraction, first_row_cut_fraction_max, select)
    extra = {}
    if independent_panel is not None:
        indices, batches, baseline, calibration_hash = independent_panel
        costs = measure_layer_costs(state, layout, edits)

        def weighted(fraction):
            return select(fraction, layer_costs=costs)

        adjusted = weighted(row_cut_fraction)
        if first_row_cut_fraction_max is not None:
            adjusted = widen_row_cuts(*adjusted, row_cut_fraction, first_row_cut_fraction_max, weighted)
        measured = compare_train_cut(state, layout, indices, batches, baseline, (edits, stats), adjusted)
        if measured["calibrated_selected"]:
            edits, stats = adjusted
        else:
            costs = dict.fromkeys(layout, 1.)
            stats["layer_removed"] = {name: edit["index"].numel() for name, edit in edits.items()}
        extra = {"layer_costs": costs, "training_screen": {**measured, "calibration_indices_sha256": calibration_hash}}
    if measure_activation_energy:
        widths = {item.name: item.param.shape[1] for item in state.prunables}
        energy = []
        for name, edit in edits.items():
            diagonal = layout[name].diagonal(dim1=-2, dim2=-1).flatten()
            column = edit["index"] % widths[name]
            energy.append((edit["value"].double().square() * diagonal[column].double()).sum())
        stats["activation_energy"] = float(torch.stack(energy).sum()) if energy else 0.
    identity = {"source": str(parent), "target": target, "budget": budget, "risk_cap": risk_cap, "block": block}
    if curvature:
        identity["curvature"] = True
    if model_drop_rate is not None:
        identity["model_drop_rate"] = model_drop_rate
    if pruning_config is not None:
        identity["pruning_config"] = str(pruning_config)
        identity["exclude_groups"] = list(state.cfg.prune.exclude_groups)
        if (layer_prefix := getattr(state.cfg.prune, "layer_prefix", None)) is not None:
            identity["layer_prefix"] = layer_prefix
    if label_smoothing is not None:
        identity["label_smoothing"] = label_smoothing
    if train_img_size is not None:
        identity["train_img_size"] = train_img_size
    crop_scale = getattr(getattr(getattr(state, "cfg", None), "aug", None), "scale", None)
    if crop_scale is not None and tuple(crop_scale) != (.08, 1.):
        identity["training_crop_scale"] = list(crop_scale)
    if row_cut_fraction is not None:
        identity["row_cut_fraction"] = row_cut_fraction
    if first_row_cut_fraction_max is not None:
        identity["first_row_cut_fraction_max"] = first_row_cut_fraction_max
    if emphasize_signed_strength:
        identity["emphasize_signed_strength"] = True
    identity.update(ranking)
    if calibrate_stage2_costs:
        if stage2_live_layout is None or independent_panel is None or not activation_residual:
            raise ValueError("Stage 2 cost calibration requires live Stage 2 inputs and calibrated allocation")
        extra.update(measure_stage2_costs(state, stage2_live_layout, target, risk_cap, row_cut_fraction, options))
    if stage2_live_layout is not None:
        stage2_live_layout = {name: gram.cpu() for name, gram in stage2_live_layout.items()}
        identity[STAGE2_LIVE_LAYOUT_LAYERS] = len(stage2_live_layout)
        identity[STAGE2_LIVE_LAYOUT_SHA256] = stage2_live_layout_digest(stage2_live_layout)
    payload = {**identity, **extra, "layout": {k: v.cpu() if block else tuple(x.cpu() for x in v) for k, v in layout.items()},
               "edits": {k: {field: x.cpu() for field, x in v.items()} for k, v in edits.items()}, "stats": stats}
    if stage2_live_layout is not None:
        payload["stage2_live_layout"] = stage2_live_layout
    validate_stage2_costs(payload, enabled=calibrate_stage2_costs, layout=stage2_live_layout)
    tmp = output.with_suffix(".partial")
    torch.save(payload, tmp)
    with tmp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    os.replace(tmp, output)
    receipt = {**identity, **extra, "sha256": digest, "training_images": images, "layers": len(layout),
               "unobserved": unobserved, "initial_cut": stats}
    if shared_calibration_origin is not None:
        receipt["shared_calibration_origin"] = str(shared_calibration_origin.resolve())
    record(output.with_suffix(".json"), receipt)


def calibration_receipt(path, source, budget, target, risk_cap, *, block, curvature, row_cut_fraction=None,
                        emphasize_signed_strength=False, minimize_signed_spend=False, signed_spend_margin=0.,
                        prefer_agreeing_panels=False, pruning_config=None, maximize_agreeing_panels=False,
                        activation_residual=False, first_row_cut_fraction_max=None, train_img_size=None,
                        max_layer_cut_fraction=None):
    ranking = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual, max_layer_cut_fraction)
    receipt = json.loads(path.with_suffix(".json").read_text())
    expected = {"source": str(Path(source).resolve()), "budget": budget, "target": target, "risk_cap": risk_cap}
    if pruning_config is not None:
        expected["pruning_config"] = str(Path(pruning_config).resolve())
    if (not isinstance(receipt, dict) or not path.is_file()
            or any(receipt.get(k) != v for k, v in expected.items())
            or receipt.get("block", False) != block or receipt.get("curvature", False) != curvature
            or receipt.get("row_cut_fraction") != row_cut_fraction
            or receipt.get("first_row_cut_fraction_max") != first_row_cut_fraction_max
            or receipt.get("max_layer_cut_fraction") != max_layer_cut_fraction
            or receipt.get("train_img_size") != train_img_size
            or receipt.get("emphasize_signed_strength", False) != emphasize_signed_strength
            or receipt.get("minimize_signed_spend", False) is not ranking.get("minimize_signed_spend", False)
            or type(receipt.get("signed_spend_margin", 0.)) not in (int, float)
            or receipt.get("signed_spend_margin", 0.) != ranking.get("signed_spend_margin", 0.)
            or receipt.get("prefer_agreeing_panels", False) is not prefer_agreeing_panels
            or receipt.get("activation_residual", False) is not activation_residual
            or receipt.get("maximize_agreeing_panels", False) is not maximize_agreeing_panels):
        raise ValueError("Frozen reconstruction inputs do not match this branch")
    digest = receipt.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Frozen reconstruction receipt has an invalid checksum")
    stage2_live_layout_count(receipt)
    stage2_live_layout_checksum(receipt)
    validate_stage2_costs(receipt, enabled=False)
    return receipt


def _agreeing_panels(weight, midpoint, total):
    # Comparing the sums gives the sign of total - midpoint without allocating
    # an FP32 tensor for the second panel. Only the original-shape bool mask survives.
    positive = (weight > 0) & (weight < torch.inf) & (midpoint > 0) & (total > midpoint) & (total < torch.inf)
    negative = (weight < 0) & (weight > -torch.inf) & (midpoint < 0) & (total < midpoint) & (total > -torch.inf)
    return positive.logical_or_(negative)


def collect_and_freeze(state, parent, output, budget, target, risk_cap, *, block, curvature=False, also=None,
                       model_drop_rate=None, pruning_config=None, label_smoothing=None, row_cut_fraction=None,
                       emphasize_signed_strength=False, baseline_output=None, minimize_signed_spend=False,
                       signed_spend_margin=0., prefer_agreeing_panels=False, maximize_agreeing_panels=False,
                       activation_residual=False, first_row_cut_fraction_max=None, calibrated_allocation=False,
                       max_layer_cut_fraction=None, collect_stage2_live=False, calibrate_stage2_costs=False):
    if calibrate_stage2_costs and not collect_stage2_live:
        raise ValueError("Stage 2 cost calibration requires live Stage 2 collection")
    ranking = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual, max_layer_cut_fraction)
    cfg = state.cfg
    if collect_stage2_live:
        validate_stage2_live_calibration(cfg.prune if pruning_config is not None else None, block=block,
                                         curvature=curvature, activation_residual=activation_residual,
                                         calibrated_allocation=calibrated_allocation, baseline_output=baseline_output)
        if also is not None:
            validate_stage2_live_joint_dose(output, budget, target, risk_cap, also)
    restored = time.monotonic()
    autotune_headroom(3., cfg.device)
    labels = PackedImageNet(cfg.data.root, "train").labels
    seed = state.step
    indices = grads.shuffled_subset(labels, 10 if calibrated_allocation else 8, seed)
    if calibrated_allocation:
        if not (block and curvature and activation_residual) or baseline_output is not None:
            raise ValueError("Layer allocation requires calibrated positive activation cuts")
        indices, screen = indices[:8000], indices[8000:9024]
        if len(screen) != 1024 or set(indices).intersection(screen):
            raise ValueError("The two training panels must be disjoint and complete")
    loader = grads.list_loader(cfg.data.root, indices, aug_cfg(cfg), seed, cfg.data.batch_size, 4)
    modules = dict(state.model.named_modules())
    grams, widths, handles = {}, {}, []
    stage2_grams, stage2_widths = {}, {}

    def collect(name, destination):
        @torch.no_grad()
        def hook(module, inputs):
            batch = block_gram(sample_inputs(module, inputs))
            if name in destination:
                destination[name].add_(batch)
            else:
                destination[name] = batch
        return hook

    for i, item in enumerate(state.prunables):
        mod = modules[item.name.removesuffix(".weight")]
        if not (isinstance(mod, torch.nn.Linear)
                or isinstance(mod, torch.nn.Conv2d) and mod.kernel_size == (1, 1) and mod.groups == 1):
            continue
        msfa = collect_stage2_live and getattr(cfg.prune, "collect_msfa", False) and item.name in MSFA_LAYERS
        if collect_stage2_live and (item.name.startswith(STAGE2_PREFIX) or msfa) and item.group not in cfg.prune.exclude_groups:
            stage2_widths[item.name] = item.param.shape[1]
            handles.append(mod.register_forward_pre_hook(collect(item.name, stage2_grams)))
        elif i not in state.pruner.exclude:
            widths[item.name] = item.param.shape[1]
            handles.append(mod.register_forward_pre_hook(collect(item.name, grams)))
    calls = 0

    def forward(x):
        nonlocal calls
        calls += 1
        if calls <= INITIAL_LAYOUT_BATCHES:
            return state.model(x)
        while handles:
            handles.pop().remove()
        return state.fwd(x)

    midpoint = 0

    def save_midpoint(images, sums):
        nonlocal midpoint
        midpoint = images
        for item, dest, grad in zip(state.prunables, state.collector.grads, sums, strict=True):
            if item.name in widths:
                if dest.dtype != torch.float32 or grad is not None and grad.dtype != torch.float32:
                    raise ValueError("Calibration panels require FP32 training gradient sums")
                if grad is None:
                    dest.zero_()
                else:
                    dest.copy_(grad)

    snapshots = {"snapshots": (4000,), "on_snapshot": save_midpoint} if prefer_agreeing_panels else {}
    try:
        n = grads.grad_sums(state.model, forward, state.halt.params, (state.gpu_train(x, y) for x, y in loader),
                            lambda logits, y: soft_ce(logits, y, cfg.aug.smoothing), dropout_seed=seed, **snapshots)
    finally:
        for handle in handles:
            handle.remove()
    if n != len(indices) or not grams:
        raise ValueError("Incomplete train-only reconstruction calibration")
    if prefer_agreeing_panels and not 0 < midpoint < n:
        raise ValueError("Incomplete train-only calibration panels")
    measured = time.monotonic()
    panel_agreement = {}
    for i, (p, dest) in enumerate(zip(state.halt.params, state.collector.grads, strict=True)):
        if prefer_agreeing_panels and (name := state.prunables[i].name) in grams:
            if p.grad is None or p.grad.dtype != torch.float32:
                raise ValueError("Calibration panels require FP32 training gradient sums")
            panel_agreement[name] = _agreeing_panels(p, dest, p.grad)
        dest.copy_(p.grad).div_(n)
    for p in state.model.parameters():
        p.grad = None
    layout = grams if block else {name: channel_pairs(g, widths[name]) for name, g in grams.items()}
    options = {"block": block, "curvature": curvature, "images": n, "unobserved": sorted(widths.keys() - layout.keys()),
               **ranking}
    if collect_stage2_live:
        if (not stage2_grams or stage2_grams.keys() != stage2_widths.keys()
                or getattr(cfg.prune, "collect_msfa", False) and not MSFA_LAYERS.issubset(stage2_grams)
                or any(not name.startswith(STAGE3_PREFIX) for name in layout)
                or any(gram.dtype != torch.float32 or gram.shape != (math.ceil(stage2_widths[name] / BLOCK), BLOCK, BLOCK)
                       for name, gram in stage2_grams.items())
                or not torch.stack([gram.isfinite().all() for gram in stage2_grams.values()]).all()):
            raise ValueError("Incomplete or invalid Stage 2 live reconstruction layout")
        if calibrate_stage2_costs:
            options.update(stage2_live_layout=stage2_grams, calibrate_stage2_costs=True)
        else:
            options["stage2_live_layout"] = {name: gram.cpu() for name, gram in stage2_grams.items()}
            stage2_grams.clear()
    if prefer_agreeing_panels:
        options["panel_agreement"] = panel_agreement
    if model_drop_rate is not None:
        options["model_drop_rate"] = model_drop_rate
    if pruning_config is not None:
        options["pruning_config"] = pruning_config
    if label_smoothing is not None:
        options["label_smoothing"] = label_smoothing
    if getattr(cfg.aug, "train_img_size", None) is not None:
        options["train_img_size"] = cfg.aug.train_img_size
    if row_cut_fraction is not None:
        options["row_cut_fraction"] = row_cut_fraction
    if first_row_cut_fraction_max is not None:
        options["first_row_cut_fraction_max"] = first_row_cut_fraction_max
    if emphasize_signed_strength:
        options["emphasize_signed_strength"] = True
    if activation_residual:
        options["measure_activation_energy"] = True
    options_panel = {}
    if calibrated_allocation:
        panel_loader = grads.list_loader(cfg.data.root, screen, aug_cfg(cfg), seed, cfg.data.batch_size, 2, augment=False)
        batches = list(panel_loader)
        baseline = score_training_panel(state, batches)
        calibration_hash = hashlib.sha256(json.dumps(indices).encode()).hexdigest()
        options_panel["independent_panel"] = (screen, batches, baseline, calibration_hash)
    # Publish the other dose first, with its origin in the same atomic receipt.
    if also is not None:
        freeze_pack(state, layout, parent, *also, shared_calibration_origin=output, **options, **options_panel)
    if baseline_output is not None:
        if activation_residual:
            comparison_options = ("activation_residual", "max_layer_cut_fraction")
        else:
            comparison_options = (("prefer_agreeing_panels", "maximize_agreeing_panels") if prefer_agreeing_panels
                                  else ("emphasize_signed_strength",))
        baseline_options = {key: value for key, value in options.items() if key not in comparison_options}
        freeze_pack(state, layout, parent, baseline_output, budget, target, risk_cap, **baseline_options)
    freeze_pack(state, layout, parent, output, budget, target, risk_cap, **options, **options_panel)
    return measured - restored, time.monotonic() - measured


def prepare_loaded(state, parent, output, budget, target, risk_cap, *, block, curvature=False,
                   row_cut_fraction=None, label_smoothing=None, emphasize_signed_strength=False,
                   minimize_signed_spend=False, signed_spend_margin=0., prefer_agreeing_panels=False,
                   pruning_config=None, maximize_agreeing_panels=False, activation_residual=False,
                   first_row_cut_fraction_max=None, max_layer_cut_fraction=None):
    """Calibrate on a restored training branch and leave its optimizer and fresh gradient window intact."""
    options = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual, max_layer_cut_fraction)
    if pruning_config is not None:
        options["pruning_config"] = Path(pruning_config).resolve()
    if first_row_cut_fraction_max is not None:
        options["first_row_cut_fraction_max"] = first_row_cut_fraction_max
    if state.collector is None or state.collector.steps or any(p.grad is not None for p in state.model.parameters()):
        raise ValueError("Loaded-state calibration requires a fresh training branch")
    buffers = [(value, value.detach().clone()) for value in state.model.buffers()]
    settings = state.pruner.budget_pos, state.pruner.budget_neg, state.pruner.max_count
    py_rng, np_rng = random.getstate(), np.random.get_state()
    devices = [state.device] if state.device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            return collect_and_freeze(state, parent, output, budget, target, risk_cap, block=block, curvature=curvature,
                                      row_cut_fraction=row_cut_fraction, label_smoothing=label_smoothing,
                                      emphasize_signed_strength=emphasize_signed_strength, **options)
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        for p in state.model.parameters():
            p.grad = None
        with torch.no_grad():
            for value, saved in buffers:
                value.copy_(saved)
        state.collector.reset()
        state.pruner.budget_pos, state.pruner.budget_neg, state.pruner.max_count = settings


def prepare(parent, output, budget, target, risk_cap, *, block=False, curvature=False, also=None, model_drop_rate=None,
            pruning_config=None, label_smoothing=None, row_cut_fraction=None, emphasize_signed_strength=False,
            baseline_output=None, minimize_signed_spend=False, signed_spend_margin=0., prefer_agreeing_panels=False,
            maximize_agreeing_panels=False, activation_residual=False, first_row_cut_fraction_max=None, train_img_size=None,
            calibrated_allocation=False, max_layer_cut_fraction=None, report_restore=False, collect_stage2_live=False,
            calibrate_stage2_costs=False):
    options = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual, max_layer_cut_fraction)
    from train import load_training_checkpoint

    if curvature and not block:
        raise ValueError("Curvature ranking requires block reconstruction")
    if baseline_output is not None and (
        not (emphasize_signed_strength or prefer_agreeing_panels or activation_residual)
        or not curvature or output.resolve() == baseline_output.resolve()
    ):
        raise ValueError("A ranking comparison requires distinct output paths for both curvature recipes")
    if row_cut_fraction is not None:
        options["row_cut_fraction"] = row_cut_fraction
    if first_row_cut_fraction_max is not None:
        options["first_row_cut_fraction_max"] = first_row_cut_fraction_max
    if emphasize_signed_strength:
        options["emphasize_signed_strength"] = True
    if baseline_output is not None:
        options["baseline_output"] = baseline_output
    if calibrated_allocation:
        options["calibrated_allocation"] = True
    if calibrate_stage2_costs:
        if not collect_stage2_live:
            raise ValueError("Stage 2 cost calibration requires live Stage 2 collection")
        options["calibrate_stage2_costs"] = True
    started = time.monotonic()
    cfg = load(parent.parents[1] / "config.json")
    if pruning_config is not None:
        pruning_config = pruning_config.resolve()
        pruning = load(pruning_config).prune
        cfg.prune.noise_floor, cfg.prune.exclude_groups = pruning.noise_floor, pruning.exclude_groups
        cfg.prune.layer_prefix = getattr(pruning, "layer_prefix", None)
        cfg.prune.collect_msfa = getattr(pruning, "collect_msfa", False)
    if collect_stage2_live:
        validate_stage2_live_calibration(cfg.prune if pruning_config is not None else None, block=block,
                                         curvature=curvature, activation_residual=activation_residual,
                                         calibrated_allocation=calibrated_allocation, baseline_output=baseline_output)
        if also is not None:
            validate_stage2_live_joint_dose(output, budget, target, risk_cap, also)
        options["collect_stage2_live"] = True
    if model_drop_rate is not None:
        if not 0 <= model_drop_rate < 1:
            raise ValueError("Invalid calibration classifier dropout")
        cfg.model.drop_rate = model_drop_rate
    if label_smoothing is not None:
        if not 0 <= label_smoothing < 1:
            raise ValueError("Invalid calibration label smoothing")
        cfg.aug.smoothing = label_smoothing
    if train_img_size is not None:
        cfg.aug.train_img_size = train_img_size
    cfg.model.pretrained, cfg.model.head, cfg.device = False, None, "cuda:0"
    cfg.prune.enabled = cfg.collector.enabled = True
    train_cfg = getattr(cfg, "train", None)
    # Calibration collects full-model gradients at the accepted weights.
    # Discard the parent recovery settings together before building the collector.
    for key in ("head_only", "recovery_affine", "averaged_recovery_rank_from_start", "averaged_fixed_backbone_only"):
        if getattr(train_cfg, key, False):
            setattr(train_cfg, key, False)
    for key in ("head_only_after", "fixed_tail_blocks", "recovery_weight_average_every", "fixed_recovery_average_start",
                "moving_recovery_average_start", "averaged_fixed_tail_blocks", "averaged_fixed_backbone_blocks",
                "averaged_recovery_margin_weight", "averaged_recovery_rank_temperature", "fixed_recovery_sam_radius"):
        if getattr(train_cfg, key, None) is not None:
            setattr(train_cfg, key, None)
    optimizer = getattr(cfg, "optim", None)
    if getattr(optimizer, "averaged_recovery_lr", None) is not None:
        optimizer.averaged_recovery_lr = optimizer.averaged_recovery_switch_step = None
    state = build_state(cfg)
    load_training_checkpoint(state, parent, branch=True, fresh_gradients=True, adam_second_moments_only=True)
    restored = time.monotonic()
    if report_restore:
        from pruning_progress import CALIBRATION_RESTORE_SUFFIX

        try:
            record(output.with_suffix(CALIBRATION_RESTORE_SUFFIX), {"kind": "calibration_restored", "step": state.step,
                                                                      "t": time.time(), "pid": os.getpid(), "parent": str(parent)})
        except OSError as error:
            print(f"Could not record calibration restore progress: {error}", file=sys.stderr, flush=True)
    gradients, selection = collect_and_freeze(state, parent, output, budget, target, risk_cap,
                                              block=block, curvature=curvature, also=also, model_drop_rate=model_drop_rate,
                                              pruning_config=pruning_config, label_smoothing=label_smoothing, **options)
    print(f"Calibration seconds build and restore {restored-started:.1f}, gradients {gradients:.1f}, "
          f"selection and write {selection:.1f}, packs {1 + (also is not None) + (baseline_output is not None)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--risk-cap", type=float, required=True)
    parser.add_argument("--calibrated-allocation", action="store_true", help="Calibrate layer costs on disjoint training panels")
    parser.add_argument("--calibrate-stage2-costs", action="store_true", help="Estimate Stage 2 reconstruction costs from train")
    parser.add_argument("--collect-stage2-live", action="store_true", help="Save Stage 2 Grams for live cuts in a Stage 3 pack")
    parser.add_argument("--block", action="store_true", help="Fit all available survivors inside 64-input blocks")
    parser.add_argument("--curvature", action="store_true", help="Rank block candidates by discounted Adam curvature")
    parser.add_argument("--model-drop-rate", type=float, help="Use the trial's classifier dropout during gradient collection")
    parser.add_argument("--pruning-config", type=Path, help="Use this moving recipe's score floor and excluded groups")
    parser.add_argument("--label-smoothing", type=float, help="Match the branch's training loss for calibration")
    parser.add_argument("--row-cut-fraction", type=float, help="Limit victims per output by its live input count")
    parser.add_argument("--first-row-cut-fraction-max", type=float,
                        help="Widen the first row limit on the same gradient only when the base cap underfills")
    parser.add_argument("--emphasize-signed-strength", action="store_true", help="Penalize weak signed effects in curvature ranking")
    parser.add_argument("--minimize-signed-spend", action="store_true", help="Prioritize minimum signed spend for curvature cuts")
    parser.add_argument("--signed-spend-margin", type=float, default=0.,
                        help="Allow this much signed spend above the minimum")
    parser.add_argument("--prefer-agreeing-panels", action="store_true", help="Prefer victims with positive signed scores in both training panels")
    parser.add_argument("--maximize-agreeing-panels", action="store_true",
                        help="Maximize agreeing victims within the signed spend margin")
    parser.add_argument("--activation-residual", action="store_true",
                        help="Rank the first cut by the estimated perturbation of layer outputs")
    parser.add_argument("--max-layer-cut-fraction", type=float, help="Limit each tensor to this fraction of the cut target")
    parser.add_argument("--baseline-output", type=Path, help="Save the original curvature ranking from the same gradients")
    parser.add_argument("--also", nargs=4, metavar=("OUTPUT", "BUDGET", "TARGET", "RISK_CAP"),
                        help="Freeze another selection using exactly the same parent and training gradients")
    parser.add_argument("--train-img-size", type=int, help="Use this crop size when collecting training gradients")
    parser.add_argument("--report-restore", action="store_true", help="Report the completed parent restore to the controller")
    args = parser.parse_args()
    if args.calibrate_stage2_costs and not args.collect_stage2_live:
        parser.error("--calibrate-stage2-costs requires --collect-stage2-live")
    if args.minimize_signed_spend and not args.curvature:
        parser.error("--minimize-signed-spend requires --curvature")
    try:
        ranking = _ranking_options(args.minimize_signed_spend, args.curvature, args.signed_spend_margin,
                                   args.prefer_agreeing_panels, args.maximize_agreeing_panels, args.activation_residual,
                                   args.max_layer_cut_fraction)
    except ValueError as exc:
        parser.error(str(exc))
    also = None
    if args.also:
        output, budget, target, risk_cap = args.also
        if Path(output).resolve() == args.output.resolve():
            parser.error("Choose different outputs for the two doses")
        also = Path(output), float(budget), int(target), float(risk_cap)
    prepare(args.checkpoint.resolve(), args.output, args.budget, args.target, args.risk_cap,
            block=args.block, curvature=args.curvature, also=also, model_drop_rate=args.model_drop_rate,
            pruning_config=args.pruning_config, label_smoothing=args.label_smoothing, row_cut_fraction=args.row_cut_fraction,
            emphasize_signed_strength=args.emphasize_signed_strength, baseline_output=args.baseline_output,
            first_row_cut_fraction_max=args.first_row_cut_fraction_max, train_img_size=args.train_img_size,
            report_restore=args.report_restore, collect_stage2_live=args.collect_stage2_live,
            **({"calibrate_stage2_costs": True} if args.calibrate_stage2_costs else {}),
            **({"calibrated_allocation": True} if args.calibrated_allocation else {}), **ranking)


if __name__ == "__main__":
    main()
