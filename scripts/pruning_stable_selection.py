"""Select a fixed-size cut using both non-overlapping halves of one gradient pass."""

import argparse
import json
import math
from pathlib import Path

import torch
from diag import load_model, precision, wdw_fns
from pruning_outliers import (
    COUNT,
    FLOOR,
    SMOOTHING,
    eligible_mask,
    holdout_measure,
    new_output,
    quality_delta,
    select_positive_count,
    write_selection,
)
from pruning_pilot import validate_gradient

from sparsify.diagnostics.grads import load_dump
from sparsify.diagnostics.perturb import zeroed

PREFIX_TARGET = 100_000
FULL_IMAGES = 200_000


def load_halves(checkpoint, gradient):
    prefix_path = gradient.with_stem(f"{gradient.stem}@{PREFIX_TARGET}")
    prefix_meta = json.loads(prefix_path.with_suffix(".json").read_text())
    full_meta = json.loads(gradient.with_suffix(".json").read_text())
    if (
        full_meta["split"] != "train"
        or full_meta["objective"] != "train"
        or full_meta["no_aug"]
        or full_meta["smoothing"] != SMOOTHING
    ):
        raise ValueError("Expected an augmented, smoothed training gradient")
    batch = full_meta["batch_size"]
    if (
        type(batch) is not int
        or batch < 1
        or PREFIX_TARGET not in full_meta["snapshots"]
    ):
        raise ValueError("Expected a 100k snapshot and a positive batch size")
    prefix_count = ((PREFIX_TARGET + batch - 1) // batch) * batch
    if prefix_count >= FULL_IMAGES:
        raise ValueError("The snapshot must leave a nonempty second half")

    different = {"name", "n", "snapshot_target", "elapsed_seconds"}
    if (
        {key: val for key, val in prefix_meta.items() if key not in different}
        != {key: val for key, val in full_meta.items() if key not in different}
        or full_meta["snapshot_target"] is not None
        or prefix_meta["snapshot_target"] != PREFIX_TARGET
        or prefix_meta["name"] != f"{full_meta['name']}@{PREFIX_TARGET}"
    ):
        raise ValueError(
            "Use the 100k snapshot and 200k final dump of the same training pass"
        )
    prefix_elapsed, full_elapsed = (
        prefix_meta["elapsed_seconds"],
        full_meta["elapsed_seconds"],
    )
    if not 0 <= prefix_elapsed <= full_elapsed or not math.isfinite(full_elapsed):
        raise ValueError("Invalid elapsed time for the gradient pass")

    prefix, full = load_dump(prefix_path), load_dump(gradient)
    validate_gradient(checkpoint, prefix_meta, prefix["n"], prefix_count)
    validate_gradient(checkpoint, full_meta, full["n"], FULL_IMAGES)
    return prefix, full, prefix_path, full_elapsed


@torch.no_grad()
def run_selection(
    checkpoint,
    gradient,
    output,
    *,
    count=COUNT,
    floor=FLOOR,
    device="cuda:0",
    holdout_output=None,
    batch_size=64,
):
    if count <= 0 or batch_size <= 0 or not math.isfinite(floor) or floor <= 0:
        raise ValueError("Count, holdout batch size and floor must be positive")
    outputs = [output] if holdout_output is None else [output, holdout_output]
    if len({path.resolve() for path in outputs}) != len(outputs) or any(
        path.exists() or path.is_symlink() for path in outputs
    ):
        raise ValueError("Choose distinct, unused output paths")

    prefix, full, prefix_path, elapsed = load_halves(checkpoint, gradient)
    precision(fp32=True)
    _, fwd, items, config = load_model(checkpoint, device, train=False, compile_=False)
    params = [item.param for item in items]
    for path, dump in ((prefix_path, prefix), (gradient, full)):
        if len(params) != len(dump["sums"]) or any(
            p.shape != grad.shape or grad.dtype != torch.float32
            for p, grad in zip(params, dump["sums"], strict=True)
        ):
            raise ValueError(f"Unexpected FP32 gradient coverage in {path}")

    halt = torch.load(
        checkpoint / "halt.pt", map_location="cpu", mmap=True, weights_only=True
    )
    eligible = []
    for item, masked, protected in zip(
        items, halt["masks"], halt["protect"], strict=True
    ):
        if masked.shape != item.param.shape or protected.shape != item.param.shape:
            raise ValueError(f"Halt state does not match checkpoint: {item.name}")
        eligible.append(
            eligible_mask(item) & ~masked.to(device) & (protected.to(device) == 0)
        )

    n_a, n_b = prefix["n"], full["n"] - prefix["n"]

    def half_scores(i):
        sum_a = prefix["sums"][i].to(device)
        sum_b = full["sums"][i].to(device) - sum_a
        param = params[i].detach().float()
        return param * (sum_a / n_a), param * (sum_b / n_b)

    def ranking_score(i):
        a, b = half_scores(i)
        score = torch.maximum(a, b)
        return score.masked_fill_(
            ~((a > floor) & (b > floor) & torch.isfinite(score)), -torch.inf
        )

    ranking = [lambda i=i: ranking_score(i) for i in range(len(items))]
    masks, ranking_info = select_positive_count(ranking, eligible, count, floor=floor)
    full_scores = wdw_fns(items, full, device)
    half_a, half_b, combined = [], [], []
    for i, mask in enumerate(masks):
        if not mask.any():
            continue
        a, b = half_scores(i)
        half_a.append(float(a[mask].sum(dtype=torch.float64)))
        half_b.append(float(b[mask].sum(dtype=torch.float64)))
        combined.append(float(full_scores[i]()[mask].sum(dtype=torch.float64)))
    info = {
        "n": count,
        "sum": math.fsum(combined),
        "floor": floor,
        "max_count": count,
        "ranking": "max_half_wdw_with_both_above_floor",
        "ranking_sum": ranking_info["sum"],
        "ranking_threshold": ranking_info["threshold"],
        "half_images": [n_a, n_b],
        "half_wdw_sums": [math.fsum(half_a), math.fsum(half_b)],
        "checkpoint": str(checkpoint.resolve()),
        "prefix_gradient": str(prefix_path),
        "full_gradient": str(gradient),
        "gradient_seconds": elapsed,
    }
    write_selection(output, items, masks, full_scores, info)

    if holdout_output is not None:
        measure = holdout_measure(fwd, config, device, batch_size)
        uncut = measure()
        with zeroed(params, masks):
            cut = measure()
        report = {
            "selection": str(output),
            "info": info,
            "uncut": uncut,
            "cut": cut | quality_delta(cut, uncut),
        }
        with new_output(holdout_output) as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--gradient",
        type=Path,
        required=True,
        help="Final 200k dump with its sibling NAME@100000.pt snapshot",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--floor", type=float, default=FLOOR)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--holdout-output", type=Path, help="Also write reversible full-holdout metrics"
    )
    parser.add_argument(
        "--batch-size", type=int, default=64, help="Holdout evaluation batch size"
    )
    args = parser.parse_args()
    info = run_selection(**vars(args))
    print(f"Selected {info['n']:,} weights, combined wdw {info['sum']:.8g}", flush=True)


if __name__ == "__main__":
    main()
