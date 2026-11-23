"""Check selected cuts on the same augmented sample and dropout draws as their measured derivative."""

import argparse
import json
import math
from contextlib import contextmanager
from pathlib import Path

import torch
from diag import load_model, precision, wdw_fns
from fast_pruning import record
from pruning_outliers import eligible_mask

from sparsify.data.packed import PackedImageNet
from sparsify.data.seeding import seed_step
from sparsify.data.transforms import AugCfg, GpuBatch
from sparsify.diagnostics import grads
from sparsify.pruning.select import select_budget
from sparsify.train.loop import soft_ce


@contextmanager
def scaled(params, masks, alpha):
    with torch.no_grad():
        original = [p[m].clone() for p, m in zip(params, masks, strict=True)]
        for p, m, w in zip(params, masks, original, strict=True):
            p[m] = w * (1 - alpha)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, m, w in zip(params, masks, original, strict=True):
                p[m] = w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gradient", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=0.0125)
    parser.add_argument("--images", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (
        not 0 < args.images <= 50000
        or not math.isfinite(args.budget)
        or args.budget <= 0
    ):
        parser.error("Provide at most 50000 samples and a positive finite budget")
    meta = json.loads(args.gradient.with_suffix(".json").read_text())
    if (
        Path(meta["ckpt"]).resolve() != args.checkpoint.resolve()
        or meta["objective"] != "train"
    ):
        raise ValueError("Expected a training gradient from the specified checkpoint")
    precision(fp32=False)
    model, fwd, items, config = load_model(
        args.checkpoint, args.device, train=True, compile_=False
    )
    params = [item.param for item in items]
    dump = grads.load_dump(args.gradient)
    if dump["n"] != meta["n"]:
        raise ValueError("Gradient count differs from its metadata")
    root = meta["root"]
    aug = AugCfg(**(config["aug"] | {"scale": tuple(config["aug"]["scale"])}))
    labels = PackedImageNet(root, "train").labels
    indices = grads.shuffled_subset(labels, meta["per_class"], meta["subset_seed"])[
        : args.images
    ]
    loader = grads.list_loader(
        root, indices, aug, meta["aug_seed"], meta["batch_size"], 4
    )
    gpu = GpuBatch(aug, device=args.device)

    def batches():
        for images, labels in loader:
            yield gpu(images, labels)

    def objective(logits, labels):
        return soft_ce(logits, labels, meta["smoothing"])

    n = grads.grad_sums(
        model, fwd, params, batches(), objective, dropout_seed=meta["dropout_seed"]
    )
    model.train()

    @torch.no_grad()
    def measure():
        values = []
        for batch, (images, labels) in enumerate(batches()):
            seed_step(meta["dropout_seed"], batch)
            with torch.autocast(
                images.device.type, dtype=torch.bfloat16, enabled=images.is_cuda
            ):
                loss = objective(fwd(images), labels)
            values.append(float(loss) * len(labels))
        return math.fsum(values) / n

    scores = wdw_fns(items, dump, args.device)
    masks_file = torch.load(
        args.checkpoint / "halt.pt", map_location="cpu", mmap=True, weights_only=True
    )
    eligible = [
        eligible_mask(item) & ~masked.to(args.device) & (protected.to(args.device) == 0)
        for item, masked, protected in zip(
            items, masks_file["masks"], masks_file["protect"], strict=True
        )
    ]
    cases = []
    for sign in (1, -1):
        masks, info = select_budget(
            [lambda score=score, sign=sign: sign * score() for score in scores],
            eligible,
            budget=args.budget,
            floor=1e-8,
        )
        with torch.no_grad():
            predicted = -math.fsum(
                float((p[m].double() * p.grad[m]).sum()) / n
                for p, m in zip(params, masks, strict=True)
                if p.grad is not None and m.any()
            )
        cases.append((sign, masks, info, predicted))
    for p in model.parameters():
        p.grad = None

    base = measure()
    results = []
    for sign, masks, info, predicted in cases:
        for alpha in (0.1, 1.0):
            with scaled(params, masks, alpha):
                actual = measure() - base
            results.append(
                {
                    "sign": sign,
                    "alpha": alpha,
                    "n": info["n"],
                    "matched_prediction": alpha * predicted,
                    "matched_actual": actual,
                }
            )
            print(results[-1], flush=True)
    record(
        args.output,
        {
            "images": n,
            "base": base,
            "restore_delta": measure() - base,
            "cases": results,
        },
    )


if __name__ == "__main__":
    main()
