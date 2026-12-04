"""Screen an equal-count positive-wdw cut that leaves the largest live weights in place.

Use the step-189000 anchor and the validated cadence input link for its 400k-image
gradient. This compares reversible cuts on the full 10k holdout and writes metrics.
Pass --export-variant to save audited selection JSON if the variant's smoothed CE is lower.
"""

import argparse
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from diag import load_model, precision, wdw_fns
from pruning_pilot import validate_gradient

from sparsify.data.memmap import MemmapImages
from sparsify.diagnostics.grads import load_dump
from sparsify.diagnostics.perturb import zeroed
from sparsify.pruning.select import select_budget
from sparsify.train.evaluate import evaluate

STEP = 189000
COUNT = 3_322_557
FLOOR = 1e-8
BUDGET = 0.05
MAX_COUNT = 8_000_000
RECONSTRUCTED_SUM = 0.04999998886
GRADIENT_IMAGES = 400_000
HOLDOUT_IMAGES = 10_000
SMOOTHING = 0.1


@torch.no_grad()
def largest_live_weights(param: torch.Tensor) -> torch.Tensor:
    """Take floor(live / 100), breaking magnitude ties by ascending flat index."""
    magnitude = param.detach().reshape(-1).abs()
    count = int(torch.count_nonzero(magnitude)) // 100
    if not count:
        return torch.zeros_like(magnitude, dtype=torch.bool).reshape(param.shape)
    boundary = magnitude.topk(count, sorted=False).values.min()
    mask = magnitude > boundary
    remaining = count - int(mask.sum())
    tied = (magnitude == boundary).nonzero().flatten()
    mask[tied[:remaining]] = True
    return mask.reshape(param.shape)


def select_positive_count(scores, eligible, count: int, *, floor: float = FLOOR):
    """Select the lowest positive scores. Resolve the boundary tie by tensor and flat index."""
    masks, info = select_budget(scores, eligible, max_count=count, floor=floor)
    if info["n"] != count:
        raise ValueError(
            f"Requested {count:,} candidates, but only {info['n']:,} qualify"
        )
    boundary = info["threshold"]
    if boundary is None:
        return masks, info

    boundary_indices = []
    remaining = 0
    for mask, score, allowed in zip(masks, scores, eligible, strict=True):
        values = score() if callable(score) else score
        valid = allowed() if callable(allowed) else allowed
        tied = ((values == boundary) & valid).reshape(-1).nonzero().flatten()
        flat = mask.view(-1)
        remaining += int(flat[tied].sum())
        flat[tied] = False
        boundary_indices.append(tied)
    for mask, indices in zip(masks, boundary_indices, strict=True):
        take = min(remaining, indices.numel())
        mask.view(-1)[indices[:take]] = True
        remaining -= take
        if remaining == 0:
            break
    return masks, info


def eligible_mask(item):
    if item.group == "stem":
        return torch.zeros_like(item.param, dtype=torch.bool)
    return item.param.detach() != 0


def cohorts(
    items,
    scores,
    *,
    count: int = COUNT,
    budget: float = BUDGET,
    max_count: int = MAX_COUNT,
):
    eligible = [lambda item=item: eligible_mask(item) for item in items]
    standard, standard_info = select_budget(
        scores, eligible, budget=budget, max_count=max_count, floor=FLOOR
    )
    if standard_info["n"] != count:
        raise ValueError(
            f"Standard selector produced {standard_info['n']:,} weights, expected {count:,}"
        )
    excluded = [
        largest_live_weights(item.param)
        if item.group != "stem"
        else torch.zeros_like(mask)
        for item, mask in zip(items, standard, strict=True)
    ]
    variant_eligible = [
        lambda live=live, skip=skip: live() & ~skip
        for live, skip in zip(eligible, excluded, strict=True)
    ]
    variant, variant_info = select_positive_count(scores, variant_eligible, count)
    tensors = {}
    for item, score, live, skip, a, b in zip(
        items, scores, eligible, excluded, standard, variant, strict=True
    ):
        tensors[item.name] = {
            "live_eligible": int(live().sum()),
            "magnitude_excluded": int(skip.sum()),
            "positive_candidates_excluded": int((skip & (score() > FLOOR)).sum()),
            "standard_selected_excluded": int((a & skip).sum()),
            "standard_selected": int(a.sum()),
            "variant_selected": int(b.sum()),
            "overlap": int((a & b).sum()),
        }
    overlap = sum(row["overlap"] for row in tensors.values())
    return (
        standard,
        variant,
        {
            "standard": standard_info,
            "variant": variant_info,
            "overlap": overlap,
            "overlap_fraction": overlap / count,
            "tensors": tensors,
        },
    )


def quality_delta(metrics, reference):
    return {
        "delta_smoothed_ce": metrics["smoothed_ce"] - reference["smoothed_ce"],
        "delta_plain_ce": metrics["plain_ce"] - reference["plain_ce"],
        "delta_top1_pp": 100 * (metrics["top1"] - reference["top1"]),
    }


def evaluate_arms(params, standard, variant, measure):
    uncut = measure()
    with zeroed(params, standard):
        control = measure()
    with zeroed(params, variant):
        filtered = measure()
    return {
        "uncut": uncut,
        "standard": control | quality_delta(control, uncut),
        "variant": filtered | quality_delta(filtered, uncut),
        "variant_minus_standard": quality_delta(filtered, control),
    }


@contextmanager
def new_output(path: Path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            "w", dir=path.parent, encoding="utf-8", delete=False
        ) as file:
            temporary = Path(file.name)
            yield file
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink()


def write_selection(path, items, masks, scores, info):
    """Write the audited format one tensor at a time, with originals and wdw for staged use."""
    with new_output(path) as file:
        file.write('{"info":' + json.dumps(info, allow_nan=False) + ',"weights":[\n')
        separator = ""
        total = 0
        for item, mask, score in zip(items, masks, scores, strict=True):
            indices = mask.reshape(-1).nonzero().flatten()
            if not indices.numel():
                continue
            values = item.param.detach().reshape(-1)[indices].tolist()
            wdws = score().reshape(-1)[indices].tolist()
            for index, value, wdw in zip(indices.tolist(), values, wdws, strict=True):
                row = {"name": item.name, "index": index, "value": value, "wdw": wdw}
                file.write(
                    separator + json.dumps(row, allow_nan=False, separators=(",", ":"))
                )
                separator = ",\n"
                total += 1
        if total != info["n"]:
            raise ValueError(f"Exported {total:,} weights, expected {info['n']:,}")
        file.write("\n]}\n")


def holdout_measure(fwd, config, device, batch_size):
    """Return a repeatable FP32 measurement on all holdout images."""
    aug = config["aug"]
    holdout = MemmapImages(
        config["data"]["root"], "holdout", aug["img_size"], aug["eval_crop_pct"]
    )
    if len(holdout) != HOLDOUT_IMAGES:
        raise ValueError(f"Expected the full {HOLDOUT_IMAGES:,}-image holdout")

    def measure():
        result = evaluate(
            fwd,
            holdout.batches(batch_size, device),
            amp=False,
            per_sample=True,
            smoothing=SMOOTHING,
        )
        return {
            "images": result["n"],
            "smoothed_ce": result["loss"],
            "plain_ce": float(result["ce"].double().mean()),
            "top1": result["top1"],
        }

    return measure


def run_screen(checkpoint, gradient, device, batch_size):
    if json.loads((checkpoint / "meta.json").read_text())["step"] != STEP:
        raise ValueError(f"The outlier comparison requires the step-{STEP} checkpoint")
    gradient_meta = json.loads(gradient.with_suffix(".json").read_text())
    if (
        gradient_meta["split"] != "train"
        or gradient_meta["objective"] != "train"
        or gradient_meta["smoothing"] != SMOOTHING
        or gradient_meta["no_aug"]
    ):
        raise ValueError(
            "The comparison requires the augmented smoothed training gradient"
        )
    dump = load_dump(gradient)
    validate_gradient(checkpoint, gradient_meta, dump["n"], GRADIENT_IMAGES)
    precision(fp32=True)
    model, fwd, items, config = load_model(
        checkpoint, device, train=False, compile_=False
    )
    model.eval()
    if [item.param.shape for item in items] != [
        tensor.shape for tensor in dump["sums"]
    ]:
        raise ValueError("Unexpected gradient coverage")
    scores = wdw_fns(items, dump, device)
    standard, variant, selections = cohorts(items, scores)
    if not math.isclose(
        selections["standard"]["sum"], RECONSTRUCTED_SUM, rel_tol=0, abs_tol=1e-7
    ):
        raise ValueError(
            "The standard cut does not reproduce the historical positive-wdw sum"
        )

    measure = holdout_measure(fwd, config, device, batch_size)
    quality = evaluate_arms([item.param for item in items], standard, variant, measure)
    report = {
        "checkpoint": str(checkpoint),
        "gradient": str(gradient),
        "gradient_recorded_source": gradient_meta.get(
            "original_ckpt", gradient_meta["ckpt"]
        ),
        "gradient_images": GRADIENT_IMAGES,
        "holdout_images": HOLDOUT_IMAGES,
        "batch_size": batch_size,
        "precision": "fp32",
        "smoothing": SMOOTHING,
        "floor": FLOOR,
        "standard_budget": BUDGET,
        "excluded_live_magnitude_fraction": 0.01,
        "selection": selections,
        "quality": quality,
    }
    return report, items, variant, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gradient", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export-variant", type=Path)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    outputs = [args.output] + ([args.export_variant] if args.export_variant else [])
    if any(path.exists() or path.is_symlink() for path in outputs) or len(
        {path.resolve() for path in outputs}
    ) != len(outputs):
        parser.error("Choose distinct, unused output paths")

    report, items, variant, scores = run_screen(
        args.checkpoint, args.gradient, args.device, args.batch_size
    )
    if (
        args.export_variant
        and report["quality"]["variant_minus_standard"]["delta_smoothed_ce"] < 0
    ):
        info = report["selection"]["variant"] | {"floor": FLOOR, "max_count": COUNT}
        write_selection(args.export_variant, items, variant, scores, info)
        report["variant_selection"] = str(args.export_variant)
    with new_output(args.output) as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(report["quality"], indent=2), flush=True)


if __name__ == "__main__":
    main()
