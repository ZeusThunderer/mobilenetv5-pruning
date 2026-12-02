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
)
from sparsify.train.config import load
from sparsify.train.evaluate import autotune_headroom
from sparsify.train.loop import soft_ce
from sparsify.train.state import aug_cfg, build_state


def _signed_spend_options(minimize_signed_spend, curvature, signed_spend_margin):
    if type(minimize_signed_spend) is not bool or minimize_signed_spend and not curvature:
        raise ValueError("Minimum signed spend requires curvature ranking and a boolean setting")
    if (type(signed_spend_margin) not in (int, float) or not math.isfinite(signed_spend_margin)
            or signed_spend_margin < 0):
        raise ValueError("Signed spend margin must be finite and nonnegative")
    if signed_spend_margin and not minimize_signed_spend:
        raise ValueError("Positive signed spend margin requires minimum signed spend")
    options = {"minimize_signed_spend": True} if minimize_signed_spend else {}
    if signed_spend_margin:
        options["signed_spend_margin"] = float(signed_spend_margin)
    return options


def freeze_pack(state, layout, parent, output, budget, target, risk_cap, *, block, images, unobserved, curvature=False,
                model_drop_rate=None, pruning_config=None, label_smoothing=None, row_cut_fraction=None,
                emphasize_signed_strength=False, minimize_signed_spend=False, signed_spend_margin=0.):
    spend_options = _signed_spend_options(minimize_signed_spend, curvature, signed_spend_margin)
    state.pruner.budget_pos, state.pruner.budget_neg, state.pruner.max_count = budget, 0., target
    options = dict(spend_options)
    if row_cut_fraction is not None:
        options["row_cut_fraction"] = row_cut_fraction
    if emphasize_signed_strength:
        options["emphasize_signed_strength"] = True
    edits, stats = select_edits(state, layout, target, risk_cap, block=block, curvature=curvature, **options)
    identity = {"source": str(parent), "target": target, "budget": budget, "risk_cap": risk_cap, "block": block}
    if curvature:
        identity["curvature"] = True
    if model_drop_rate is not None:
        identity["model_drop_rate"] = model_drop_rate
    if pruning_config is not None:
        identity["pruning_config"] = str(pruning_config)
    if label_smoothing is not None:
        identity["label_smoothing"] = label_smoothing
    if row_cut_fraction is not None:
        identity["row_cut_fraction"] = row_cut_fraction
    if emphasize_signed_strength:
        identity["emphasize_signed_strength"] = True
    identity.update(spend_options)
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
                        emphasize_signed_strength=False, minimize_signed_spend=False, signed_spend_margin=0.):
    spend_options = _signed_spend_options(minimize_signed_spend, curvature, signed_spend_margin)
    receipt = json.loads(path.with_suffix(".json").read_text())
    expected = {"source": str(Path(source).resolve()), "budget": budget, "target": target, "risk_cap": risk_cap}
    if (not isinstance(receipt, dict) or not path.is_file()
            or any(receipt.get(k) != v for k, v in expected.items())
            or receipt.get("block", False) != block or receipt.get("curvature", False) != curvature
            or receipt.get("row_cut_fraction") != row_cut_fraction
            or receipt.get("emphasize_signed_strength", False) != emphasize_signed_strength
            or receipt.get("minimize_signed_spend", False) is not spend_options.get("minimize_signed_spend", False)
            or type(receipt.get("signed_spend_margin", 0.)) not in (int, float)
            or receipt.get("signed_spend_margin", 0.) != spend_options.get("signed_spend_margin", 0.)):
        raise ValueError("Frozen reconstruction inputs do not match this branch")
    digest = receipt.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Frozen reconstruction receipt has an invalid checksum")
    return receipt


def collect_and_freeze(state, parent, output, budget, target, risk_cap, *, block, curvature=False, also=None,
                       model_drop_rate=None, pruning_config=None, label_smoothing=None, row_cut_fraction=None,
                       emphasize_signed_strength=False, baseline_output=None, minimize_signed_spend=False,
                       signed_spend_margin=0.):
    spend_options = _signed_spend_options(minimize_signed_spend, curvature, signed_spend_margin)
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

    try:
        n = grads.grad_sums(state.model, forward, state.halt.params, (state.gpu_train(x, y) for x, y in loader),
                            lambda logits, y: soft_ce(logits, y, cfg.aug.smoothing), dropout_seed=seed)
    finally:
        for handle in handles:
            handle.remove()
    if n != len(indices) or not grams:
        raise ValueError("Incomplete train-only reconstruction calibration")
    measured = time.monotonic()
    for p, dest in zip(state.halt.params, state.collector.grads, strict=True):
        dest.copy_(p.grad).div_(n)
    for p in state.model.parameters():
        p.grad = None
    layout = grams if block else {name: channel_pairs(g, widths[name]) for name, g in grams.items()}
    options = {"block": block, "curvature": curvature, "images": n, "unobserved": sorted(widths.keys() - layout.keys()),
               **spend_options}
    if model_drop_rate is not None:
        options["model_drop_rate"] = model_drop_rate
    if pruning_config is not None:
        options["pruning_config"] = pruning_config
    if label_smoothing is not None:
        options["label_smoothing"] = label_smoothing
    if row_cut_fraction is not None:
        options["row_cut_fraction"] = row_cut_fraction
    if emphasize_signed_strength:
        options["emphasize_signed_strength"] = True
    # Publish the fallback first. A completed primary receipt means both packs were written.
    if also is not None:
        freeze_pack(state, layout, parent, *also, **options)
    if baseline_output is not None:
        baseline_options = {key: value for key, value in options.items() if key != "emphasize_signed_strength"}
        freeze_pack(state, layout, parent, baseline_output, budget, target, risk_cap, **baseline_options)
    freeze_pack(state, layout, parent, output, budget, target, risk_cap, **options)
    return measured - restored, time.monotonic() - measured


def prepare_loaded(state, parent, output, budget, target, risk_cap, *, block, curvature=False,
                   row_cut_fraction=None, label_smoothing=None, emphasize_signed_strength=False,
                   minimize_signed_spend=False, signed_spend_margin=0.):
    """Calibrate on a restored training branch and leave its optimizer and fresh gradient window intact."""
    spend_options = _signed_spend_options(minimize_signed_spend, curvature, signed_spend_margin)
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
                                      emphasize_signed_strength=emphasize_signed_strength, **spend_options)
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
            baseline_output=None, minimize_signed_spend=False, signed_spend_margin=0.):
    options = _signed_spend_options(minimize_signed_spend, curvature, signed_spend_margin)
    from train import load_training_checkpoint

    if curvature and not block:
        raise ValueError("Curvature ranking requires block reconstruction")
    if baseline_output is not None and (not emphasize_signed_strength or not curvature or output.resolve() == baseline_output.resolve()):
        raise ValueError("A ranking comparison requires distinct output paths for both curvature recipes")
    if row_cut_fraction is not None:
        options["row_cut_fraction"] = row_cut_fraction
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
    cfg.model.pretrained, cfg.model.head, cfg.device = False, None, "cuda:0"
    cfg.prune.enabled = cfg.collector.enabled = True
    train_cfg = getattr(cfg, "train", None)
    if getattr(train_cfg, "head_only", False):
        train_cfg.head_only = False
    if getattr(train_cfg, "head_only_after", None) is not None:
        train_cfg.head_only_after = None
    if getattr(train_cfg, "recovery_affine", False):
        train_cfg.recovery_affine = False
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
    parser.add_argument("--emphasize-signed-strength", action="store_true", help="Penalize weak signed effects in curvature ranking")
    parser.add_argument("--minimize-signed-spend", action="store_true", help="Prioritize minimum signed spend for curvature cuts")
    parser.add_argument("--signed-spend-margin", type=float, default=0.,
                        help="Allow this much signed spend above the minimum")
    parser.add_argument("--baseline-output", type=Path, help="Save the original curvature ranking from the same gradients")
    parser.add_argument("--also", nargs=4, metavar=("OUTPUT", "BUDGET", "TARGET", "RISK_CAP"),
                        help="Freeze another selection using exactly the same parent and training gradients")
    args = parser.parse_args()
    if args.minimize_signed_spend and not args.curvature:
        parser.error("--minimize-signed-spend requires --curvature")
    try:
        spend_options = _signed_spend_options(args.minimize_signed_spend, args.curvature, args.signed_spend_margin)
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
            **spend_options)
