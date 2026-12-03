"""Freeze one common first cut and activation-based input pairs at an accepted parent."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from fast_pruning import record

from sparsify.data.packed import PackedImageNet
from sparsify.diagnostics import grads
from sparsify.pruning.reconstruction import (
    INITIAL_LAYOUT_BATCHES,
    block_gram,
    channel_pairs,
    sample_inputs,
    select_edits,
    widen_row_cuts,
)
from sparsify.train.config import load
from sparsify.train.evaluate import autotune_headroom
from sparsify.train.loop import soft_ce
from sparsify.train.state import aug_cfg, build_state


def _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                     maximize_agreeing_panels, activation_residual=False):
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
    return options


def freeze_pack(state, layout, parent, output, budget, target, risk_cap, *, block, images, unobserved, curvature=False,
                model_drop_rate=None, pruning_config=None, label_smoothing=None, row_cut_fraction=None,
                emphasize_signed_strength=False, minimize_signed_spend=False, signed_spend_margin=0.,
                prefer_agreeing_panels=False, panel_agreement=None, maximize_agreeing_panels=False,
                activation_residual=False, measure_activation_energy=False, first_row_cut_fraction_max=None,
                train_img_size=None):
    ranking = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual)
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

    def select(fraction):
        return select_edits(state, layout, target, risk_cap, block=block, curvature=curvature,
                            row_cut_fraction=fraction, **options)

    edits, stats = select(row_cut_fraction)
    if first_row_cut_fraction_max is not None:
        edits, stats = widen_row_cuts(edits, stats, row_cut_fraction, first_row_cut_fraction_max, select)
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
    if label_smoothing is not None:
        identity["label_smoothing"] = label_smoothing
    if train_img_size is not None:
        identity["train_img_size"] = train_img_size
    if row_cut_fraction is not None:
        identity["row_cut_fraction"] = row_cut_fraction
    if first_row_cut_fraction_max is not None:
        identity["first_row_cut_fraction_max"] = first_row_cut_fraction_max
    if emphasize_signed_strength:
        identity["emphasize_signed_strength"] = True
    identity.update(ranking)
    payload = {**identity, "layout": {k: v.cpu() if block else tuple(x.cpu() for x in v) for k, v in layout.items()},
               "edits": {k: {field: x.cpu() for field, x in v.items()} for k, v in edits.items()}, "stats": stats}
    tmp = output.with_suffix(".partial")
    torch.save(payload, tmp)
    with tmp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    os.replace(tmp, output)
    record(output.with_suffix(".json"), {**identity, "sha256": digest, "training_images": images, "layers": len(layout),
                                         "unobserved": unobserved, "initial_cut": stats})


def calibration_receipt(path, source, budget, target, risk_cap, *, block, curvature, row_cut_fraction=None,
                        emphasize_signed_strength=False, minimize_signed_spend=False, signed_spend_margin=0.,
                        prefer_agreeing_panels=False, pruning_config=None, maximize_agreeing_panels=False,
                        activation_residual=False, first_row_cut_fraction_max=None, train_img_size=None):
    ranking = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual)
    receipt = json.loads(path.with_suffix(".json").read_text())
    expected = {"source": str(Path(source).resolve()), "budget": budget, "target": target, "risk_cap": risk_cap}
    if pruning_config is not None:
        expected["pruning_config"] = str(Path(pruning_config).resolve())
    if (not isinstance(receipt, dict) or not path.is_file()
            or any(receipt.get(k) != v for k, v in expected.items())
            or receipt.get("block", False) != block or receipt.get("curvature", False) != curvature
            or receipt.get("row_cut_fraction") != row_cut_fraction
            or receipt.get("first_row_cut_fraction_max") != first_row_cut_fraction_max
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
                       activation_residual=False, first_row_cut_fraction_max=None):
    ranking = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual)
    cfg = state.cfg
    restored = time.monotonic()
    autotune_headroom(3., cfg.device)
    labels = PackedImageNet(cfg.data.root, "train").labels
    seed = state.step
    indices = grads.shuffled_subset(labels, 8, seed)
    loader = grads.list_loader(cfg.data.root, indices, aug_cfg(cfg), seed, cfg.data.batch_size, 4)
    modules = dict(state.model.named_modules())
    grams, widths, handles = {}, {}, []

    def collect(name):
        @torch.no_grad()
        def hook(module, inputs):
            batch = block_gram(sample_inputs(module, inputs))
            if name in grams:
                grams[name].add_(batch)
            else:
                grams[name] = batch
        return hook

    for i, item in enumerate(state.prunables):
        mod = modules[item.name.removesuffix(".weight")]
        if i not in state.pruner.exclude and (isinstance(mod, torch.nn.Linear)
                or isinstance(mod, torch.nn.Conv2d) and mod.kernel_size == (1, 1) and mod.groups == 1):
            widths[item.name] = item.param.shape[1]
            handles.append(mod.register_forward_pre_hook(collect(item.name)))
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
    # Publish the fallback first. A completed primary receipt means both packs were written.
    if also is not None:
        freeze_pack(state, layout, parent, *also, **options)
    if baseline_output is not None:
        if activation_residual:
            comparison_options = ("activation_residual",)
        else:
            comparison_options = (("prefer_agreeing_panels", "maximize_agreeing_panels") if prefer_agreeing_panels
                                  else ("emphasize_signed_strength",))
        baseline_options = {key: value for key, value in options.items() if key not in comparison_options}
        freeze_pack(state, layout, parent, baseline_output, budget, target, risk_cap, **baseline_options)
    freeze_pack(state, layout, parent, output, budget, target, risk_cap, **options)
    return measured - restored, time.monotonic() - measured


def prepare_loaded(state, parent, output, budget, target, risk_cap, *, block, curvature=False,
                   row_cut_fraction=None, label_smoothing=None, emphasize_signed_strength=False,
                   minimize_signed_spend=False, signed_spend_margin=0., prefer_agreeing_panels=False,
                   pruning_config=None, maximize_agreeing_panels=False, activation_residual=False,
                   first_row_cut_fraction_max=None):
    """Calibrate on a restored training branch and leave its optimizer and fresh gradient window intact."""
    options = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual)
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
            maximize_agreeing_panels=False, activation_residual=False, first_row_cut_fraction_max=None, train_img_size=None):
    options = _ranking_options(minimize_signed_spend, curvature, signed_spend_margin, prefer_agreeing_panels,
                               maximize_agreeing_panels, activation_residual)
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
    started = time.monotonic()
    cfg = load(parent.parents[1] / "config.json")
    if pruning_config is not None:
        pruning_config = pruning_config.resolve()
        pruning = load(pruning_config).prune
        cfg.prune.noise_floor, cfg.prune.exclude_groups = pruning.noise_floor, pruning.exclude_groups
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
    if getattr(train_cfg, "head_only", False):
        train_cfg.head_only = False
    if getattr(train_cfg, "head_only_after", None) is not None:
        train_cfg.head_only_after = None
    if getattr(train_cfg, "recovery_affine", False):
        train_cfg.recovery_affine = False
    if getattr(train_cfg, "fixed_tail_blocks", None) is not None:
        train_cfg.fixed_tail_blocks = None
    if getattr(train_cfg, "averaged_fixed_tail_blocks", None) is not None:
        train_cfg.averaged_fixed_tail_blocks = None
    if getattr(train_cfg, "recovery_weight_average_every", None) is not None:
        train_cfg.recovery_weight_average_every = None
    if getattr(train_cfg, "fixed_recovery_average_start", None) is not None:
        train_cfg.fixed_recovery_average_start = None
    if getattr(train_cfg, "averaged_recovery_margin_weight", None) is not None:
        train_cfg.averaged_recovery_margin_weight = None
    if getattr(train_cfg, "averaged_recovery_rank_temperature", None) is not None:
        train_cfg.averaged_recovery_rank_temperature = None
    if getattr(train_cfg, "averaged_recovery_rank_from_start", False):
        train_cfg.averaged_recovery_rank_from_start = False
    optimizer = getattr(cfg, "optim", None)
    if getattr(optimizer, "averaged_recovery_lr", None) is not None:
        optimizer.averaged_recovery_lr = optimizer.averaged_recovery_switch_step = None
    state = build_state(cfg)
    load_training_checkpoint(state, parent, branch=True, fresh_gradients=True, adam_second_moments_only=True)
    restored = time.monotonic()
    gradients, selection = collect_and_freeze(state, parent, output, budget, target, risk_cap,
                                              block=block, curvature=curvature, also=also, model_drop_rate=model_drop_rate,
                                              pruning_config=pruning_config, label_smoothing=label_smoothing, **options)
    print(f"Calibration seconds build and restore {restored-started:.1f}, gradients {gradients:.1f}, "
          f"selection and write {selection:.1f}, packs {1 + (also is not None) + (baseline_output is not None)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--risk-cap", type=float, required=True)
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
    parser.add_argument("--baseline-output", type=Path, help="Save the original curvature ranking from the same gradients")
    parser.add_argument("--also", nargs=4, metavar=("OUTPUT", "BUDGET", "TARGET", "RISK_CAP"),
                        help="Freeze another selection using exactly the same parent and training gradients")
    parser.add_argument("--train-img-size", type=int, help="Use this crop size when collecting training gradients")
    args = parser.parse_args()
    if args.minimize_signed_spend and not args.curvature:
        parser.error("--minimize-signed-spend requires --curvature")
    try:
        ranking = _ranking_options(args.minimize_signed_spend, args.curvature, args.signed_spend_margin,
                                   args.prefer_agreeing_panels, args.maximize_agreeing_panels, args.activation_residual)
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
            **ranking)
