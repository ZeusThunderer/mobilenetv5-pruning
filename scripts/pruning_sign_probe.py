"""Measure the incremental smoothed holdout loss of three negative signed budgets at a frozen parent."""

import argparse
from pathlib import Path

import torch
from fast_pruning import record
from pruning_deadline import RATIOS
from pruning_matched_loss import scaled
from train import load_training_checkpoint

from sparsify.data.memmap import MemmapImages
from sparsify.data.packed import PackedImageNet
from sparsify.diagnostics import grads
from sparsify.pruning.adaptive import adaptive_masks
from sparsify.train.config import load
from sparsify.train.evaluate import autotune_headroom, evaluate
from sparsify.train.loop import soft_ce
from sparsify.train.state import aug_cfg, build_state


def measure(parent, budget, target):
    cfg = load(parent.parents[1] / "config.json")
    cfg.model.pretrained, cfg.model.head = False, None
    cfg.prune.enabled = cfg.collector.enabled = True
    if getattr(getattr(cfg, "train", None), "fixed_tail_blocks", None) is not None:
        cfg.train.fixed_tail_blocks = None
    if getattr(getattr(cfg, "train", None), "averaged_fixed_tail_blocks", None) is not None:
        cfg.train.averaged_fixed_tail_blocks = None
    cfg.device = "cuda:0"
    state = build_state(cfg)
    load_training_checkpoint(state, parent, branch=True, fresh_gradients=True)
    autotune_headroom(3., cfg.device)
    seed = state.step
    labels = PackedImageNet(cfg.data.root, "train").labels
    indices = grads.shuffled_subset(labels, 8, seed)
    loader = grads.list_loader(cfg.data.root, indices, aug_cfg(cfg), seed, cfg.data.batch_size, 4)
    params = state.halt.params
    n = grads.grad_sums(state.model, state.fwd, params, (state.gpu_train(x, y) for x, y in loader),
                        lambda logits, y: soft_ce(logits, y, cfg.aug.smoothing), dropout_seed=seed)
    for p, dest in zip(params, state.collector.grads, strict=True):
        dest.copy_(p.grad).div_(n)
    for p in state.model.parameters():
        p.grad = None
    state.pruner.budget_pos, state.pruner.budget_neg = budget, 0.
    state.pruner.max_count = min(830640, target)
    amount = state.pruner.max_count
    mm = MemmapImages(cfg.data.root, "holdout", cfg.aug.img_size, cfg.aug.eval_crop_pct, drop_cache=True)

    def loss():
        return evaluate(state.fwd, mm.batches(cfg.data.batch_size, cfg.device), smoothing=cfg.aug.smoothing)["loss"]

    with torch.no_grad():
        previous = None
        positive_ce = None
        matched, counts = {}, {}
        for ratio in RATIOS:
            state.pruner.budget_neg = budget * ratio
            pos, info = adaptive_masks(state.pruner, state.halt, state.collector, state.optimizer, amount)
            neg = []
            for mask, p, g in zip(pos, params, state.collector.grads, strict=True):
                negative = mask & (p * g < -state.pruner.noise_floor)
                mask &= ~negative
                neg.append(negative)
            same = previous is not None and all(torch.equal(a, b) for a, b in zip(previous, pos, strict=True))
            previous = pos
            with scaled(params, pos, 1.):
                if not same:
                    positive_ce = loss()
                with scaled(params, neg, 1.):
                    mixed_ce = loss()
            matched[ratio] = {"positive_count": info["pos_n"], "positive_ce": positive_ce, "mixed_ce": mixed_ce}
            counts[ratio] = info["neg_n"]
            del neg
    # Give the controller all three incremental losses on one reference, including when
    # a smaller negative budget returns some of its unused slots to the positive sign.
    baseline = matched[RATIOS[0]]["positive_ce"]
    losses = {r: baseline + (pair["mixed_ce"] - pair["positive_ce"]) for r, pair in matched.items()}
    return {"source": str(parent), "positive_budget": budget, "target": target, "baseline": baseline,
            "losses": losses, "counts": counts, "matched_holdouts": matched, "training_images": n,
            "smoothing": cfg.aug.smoothing}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--target", type=int, required=True)
    args = parser.parse_args()
    record(args.output, measure(args.checkpoint.resolve(), args.budget, args.target))
