"""Measure equal-count positive-wdw cuts in the largest parameter groups."""

import argparse
import json
from pathlib import Path

import torch
from diag import load_model, precision, wdw_fns
from fast_pruning import record
from pruning_outliers import (
    COUNT,
    FLOOR,
    eligible_mask,
    holdout_measure,
    quality_delta,
    select_positive_count,
    write_selection,
)
from pruning_pilot import validate_gradient

from sparsify.diagnostics.grads import load_dump
from sparsify.diagnostics.perturb import zeroed


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gradient", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    source, output = args.checkpoint.resolve(), args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "screen.json").exists() or (output / "selection.json").exists():
        raise FileExistsError(f"Screen output already exists at {output}")

    gradient = load_dump(args.gradient)
    meta = json.loads(args.gradient.with_suffix(".json").read_text())
    validate_gradient(source, meta, gradient["n"], 400000)
    precision(fp32=True)
    _, fwd, items, config = load_model(source, args.device, train=False, compile_=False)
    params = [item.param for item in items]
    halt = torch.load(
        source / "halt.pt", map_location="cpu", mmap=True, weights_only=True
    )
    eligible = [
        eligible_mask(item) & ~masked.to(args.device) & (protected.to(args.device) == 0)
        for item, masked, protected in zip(
            items, halt["masks"], halt["protect"], strict=True
        )
    ]
    scores = wdw_fns(items, gradient, args.device)
    measure = holdout_measure(fwd, config, args.device, 64)
    uncut = measure()
    arms = {}
    best_masks = None
    best = None
    for group in ("global", "pw", "attn"):
        match = [
            i
            for i, item in enumerate(items)
            if group == "global" or item.group == group
        ]
        cohort, info = select_positive_count(
            [scores[i] for i in match],
            [eligible[i] for i in match],
            args.count,
            floor=FLOOR,
        )
        masks = [None] * len(items)
        for index, mask in zip(match, cohort, strict=True):
            masks[index] = mask
        with zeroed(params, masks):
            cut = measure()
        arms[group] = {"selection": info, "metrics": cut | quality_delta(cut, uncut)}
        print(f"{group}: {arms[group]}", flush=True)
        if best is None or (
            cut["top1"] >= uncut["top1"] - 0.005
            and cut["plain_ce"] < arms[best]["metrics"]["plain_ce"]
            and cut["smoothed_ce"] <= arms[best]["metrics"]["smoothed_ce"]
        ):
            best, best_masks = group, masks

    if best != "global":
        chosen_info = arms[best]["selection"] | {
            "checkpoint": str(source),
            "group": best,
            "floor": FLOOR,
            "max_count": args.count,
            "gradient_seconds": meta["elapsed_seconds"],
        }
        staged = output / ".selection.json.tmp"
        write_selection(
            staged,
            items,
            [
                mask if mask is not None else torch.zeros_like(param, dtype=torch.bool)
                for mask, param in zip(best_masks, params, strict=True)
            ],
            scores,
            chosen_info,
        )
        staged.rename(output / "selection.json")
    record(
        output / "screen.json",
        {
            "checkpoint": str(source),
            "count": args.count,
            "uncut": uncut,
            "arms": arms,
            "best": best,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
