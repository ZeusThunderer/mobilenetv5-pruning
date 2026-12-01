"""Freeze one common first cut and activation-based input pairs at an accepted parent."""
import argparse
import hashlib
import os
from pathlib import Path

import torch
from fast_pruning import record
from train import load_training_checkpoint

from sparsify.data.packed import PackedImageNet
from sparsify.diagnostics import grads
from sparsify.pruning.reconstruction import block_gram, channel_pairs, select_edits
from sparsify.train.config import load
from sparsify.train.evaluate import autotune_headroom
from sparsify.train.loop import soft_ce
from sparsify.train.state import aug_cfg, build_state


def sample_inputs(module, data):
    x = data[0].detach()
    if isinstance(module, torch.nn.Conv2d):
        n, _, h, w = x.shape
        stride = max(1, n * h * w // 256)
        p = torch.arange(0, n * h * w, stride, device=x.device)[:256]
        return x[p // (h * w), :, p // w % h, p % w]
    x = x.reshape(-1, x.shape[-1])
    return x[::max(1, len(x) // 256)][:256]


def prepare(parent, output, budget, target, risk_cap, *, block=False):
    cfg = load(parent.parents[1] / "config.json")
    cfg.model.pretrained, cfg.model.head, cfg.device = False, None, "cuda:0"
    cfg.prune.enabled = cfg.collector.enabled = True
    state = build_state(cfg)
    load_training_checkpoint(state, parent, branch=True, fresh_gradients=True)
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
        if calls <= 8:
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
    for p, dest in zip(state.halt.params, state.collector.grads, strict=True):
        dest.copy_(p.grad).div_(n)
    for p in state.model.parameters():
        p.grad = None
    layout = grams if block else {name: channel_pairs(g, widths[name]) for name, g in grams.items()}
    state.pruner.budget_pos, state.pruner.budget_neg, state.pruner.max_count = budget, 0., target
    edits, stats = select_edits(state, layout, target, risk_cap, block=block)
    identity = {"source": str(parent), "target": target, "budget": budget, "risk_cap": risk_cap, "block": block}
    payload = {**identity, "layout": {k: v.cpu() if block else tuple(x.cpu() for x in v) for k, v in layout.items()},
               "edits": {k: {field: x.cpu() for field, x in v.items()} for k, v in edits.items()}, "stats": stats}
    tmp = output.with_suffix(".partial")
    torch.save(payload, tmp)
    with tmp.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    os.replace(tmp, output)
    record(output.with_suffix(".json"), {**identity, "sha256": digest, "training_images": n, "layers": len(layout),
                                         "unobserved": sorted(widths.keys() - layout.keys()), "initial_cut": stats})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--risk-cap", type=float, required=True)
    parser.add_argument("--block", action="store_true", help="Fit all available survivors inside 64-input blocks")
    args = parser.parse_args()
    prepare(args.checkpoint.resolve(), args.output, args.budget, args.target, args.risk_cap, block=args.block)
