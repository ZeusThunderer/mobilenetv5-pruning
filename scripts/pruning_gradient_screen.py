"""Compare 100k/200k/400k gradient cuts at equal density on the full holdout.

Collect the inputs in one `diag.py grads` pass. An exported cohort is a
candidate for a separate recovery trial, based on immediate damage alone.
"""

import argparse
import json
import math
from pathlib import Path

from diag import load_model, precision, wdw_fns
from pruning_outliers import (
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
from sparsify.pruning.select import select_budget

PREFIXES = {"100k": 100_000, "200k": 200_000}
FULL_IMAGES = 400_000
MAX_EXCESS_CE = 0.001
MAX_TOP1_DROP_PP = 0.20


def snapshot_inputs(checkpoint, full):
    targets = PREFIXES | {"400k": None}
    inputs = {}
    for label, target in targets.items():
        path = full.with_stem(f"{full.stem}@{target}") if target else full
        if not path.is_file():
            raise FileNotFoundError(path)
        inputs[label] = path, json.loads(path.with_suffix(".json").read_text())

    full_meta = inputs["400k"][1]
    if (
        full_meta["objective"] != "train"
        or full_meta["split"] != "train"
        or full_meta["no_aug"]
        or full_meta["smoothing"] != SMOOTHING
    ):
        raise ValueError("Expected an augmented, smoothed training gradient")
    batch = full_meta["batch_size"]
    if batch < 1 or full_meta["snapshots"] != list(PREFIXES.values()):
        raise ValueError("Expected a positive batch size and 100k and 200k snapshots")

    different = {"name", "n", "snapshot_target", "elapsed_seconds"}
    common = {key: value for key, value in full_meta.items() if key not in different}
    previous_elapsed = 0
    for label, (path, meta) in inputs.items():
        target = targets[label]
        if {
            key: value for key, value in meta.items() if key not in different
        } != common or meta["snapshot_target"] != target:
            raise ValueError(
                f"{path.name} is from a different pass; use the same training pass"
            )
        expected = (
            min(FULL_IMAGES, ((target + batch - 1) // batch) * batch)
            if target
            else FULL_IMAGES
        )
        validate_gradient(checkpoint, meta, meta["n"], expected)
        elapsed = meta["elapsed_seconds"]
        if not math.isfinite(elapsed) or elapsed < previous_elapsed:
            raise ValueError(f"Invalid elapsed time for {path.name}")
        previous_elapsed = elapsed
    return inputs


def evaluate_prefixes(
    items, scores_for, measure, *, budget, max_count, export_candidate=None
):
    params = [item.param for item in items]
    eligible = [lambda item=item: eligible_mask(item) for item in items]
    uncut = measure()
    full_masks, full_info = select_budget(
        scores_for("400k"), eligible, budget=budget, max_count=max_count, floor=FLOOR
    )
    count = full_info["n"]
    if not count:
        raise ValueError("The full gradient selected no weights")
    with zeroed(params, full_masks):
        full = measure()
    del full_masks

    arms = {"400k": {"selection": full_info, **full, **quality_delta(full, uncut)}}
    shortest = None
    for label in PREFIXES:
        scores = scores_for(label)
        masks, info = select_positive_count(scores, eligible, count)
        with zeroed(params, masks):
            quality = measure()
        relative = quality_delta(quality, full)
        comparable = (
            relative["delta_smoothed_ce"] <= MAX_EXCESS_CE
            and relative["delta_plain_ce"] <= MAX_EXCESS_CE
            and relative["delta_top1_pp"] >= -MAX_TOP1_DROP_PP - 1e-10
        )
        arms[label] = {
            "selection": info,
            **quality,
            **quality_delta(quality, uncut),
            "versus_400k": relative,
            "comparable_to_full": comparable,
        }
        if comparable and shortest is None:
            shortest = label
            if export_candidate is not None:
                write_selection(
                    export_candidate,
                    items,
                    masks,
                    scores,
                    info | {"floor": FLOOR, "max_count": count},
                )
        del masks, scores
    return {"uncut": uncut, "arms": arms, "shortest_comparable": shortest}


def run_screen(
    checkpoint, gradient, device, batch_size, budget, max_count, export_candidate
):
    inputs = snapshot_inputs(checkpoint, gradient)
    precision(fp32=True)
    model, fwd, items, config = load_model(
        checkpoint, device, train=False, compile_=False
    )
    model.eval()

    def scores_for(label):
        path, record = inputs[label]
        dump = load_dump(path)
        validate_gradient(checkpoint, record, dump["n"], record["n"])
        if [item.param.shape for item in items] != [
            value.shape for value in dump["sums"]
        ]:
            raise ValueError(f"Unexpected gradient coverage in {path}")
        return wdw_fns(items, dump, device)

    result = evaluate_prefixes(
        items,
        scores_for,
        holdout_measure(fwd, config, device, batch_size),
        budget=budget,
        max_count=max_count,
        export_candidate=export_candidate,
    )
    return {
        "checkpoint": str(checkpoint),
        "gradients": {
            label: {
                "path": str(path),
                "images": meta["n"],
                "seconds": meta["elapsed_seconds"],
            }
            for label, (path, meta) in inputs.items()
        },
        "precision": "fp32",
        "smoothing": SMOOTHING,
        "batch_size": batch_size,
        "full_budget": budget,
        "max_count": max_count,
        "floor": FLOOR,
        "limits_vs_400k": {
            "excess_ce": MAX_EXCESS_CE,
            "top1_drop_pp": MAX_TOP1_DROP_PP,
        },
        "candidate_path": str(export_candidate)
        if result["shortest_comparable"] and export_candidate
        else None,
        **result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gradient", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export-candidate", type=Path)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--max-count", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if (
        not math.isfinite(args.budget)
        or min(args.budget, args.max_count, args.batch_size) <= 0
    ):
        parser.error("Budget, count cap and batch size must be positive")
    outputs = [
        path for path in (args.output, args.export_candidate) if path is not None
    ]
    if any(path.exists() or path.is_symlink() for path in outputs) or len(
        {path.resolve() for path in outputs}
    ) != len(outputs):
        parser.error("Choose distinct, unused output paths")
    report = run_screen(
        args.checkpoint,
        args.gradient,
        args.device,
        args.batch_size,
        args.budget,
        args.max_count,
        args.export_candidate,
    )
    with new_output(args.output) as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Shortest comparable gradient: {report['shortest_comparable']}", flush=True)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
