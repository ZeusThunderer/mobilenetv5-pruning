"""Compare one recovery LR against an archived unchanged-mask continuation."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from fast_pruning import record, train
from pruning_campaign import complete_metric_lines
from pruning_pilot import complete_checkpoint

from sparsify.train.config import load, to_dict
from sparsify.train.recovery import recovery_window_passes

STEPS = 1000
EVERY = 250
MAX_MEAN_CE = 0.690
MIN_TOP1 = 0.835
OFFSETS = (0, 250, 500, 750, 1000)


def read_json(path):
    return json.loads(path.read_text())


def verify_generated_recipe(recipe, path=None):
    """Round-trip generated JSON through the same loader as scripts/train.py."""
    if path is not None:
        if to_dict(load(path)) != recipe:
            raise ValueError(f"Training config round trip differs at {path}")
        return
    with TemporaryDirectory(prefix="efficient-nn-recipe-") as directory:
        generated = Path(directory) / "recipe.json"
        generated.write_text(json.dumps(recipe))
        verify_generated_recipe(recipe, generated)


def verify_parent(parent, reference, manifest):
    source = Path(manifest["source"]).resolve()
    step = manifest["step"]
    if (
        manifest["method"] != "hardlink"
        or not Path(manifest["source"]).is_absolute()
        or Path(manifest["snapshot"]).resolve() != parent
        or Path(reference["init"]["ckpt"]).resolve() != source
        or complete_checkpoint(parent.parents[1], step).resolve() != parent
    ):
        raise ValueError("Reference and candidate must share the recorded parent")
    for folder in (parent, source) if source.exists() else (parent,):
        files = manifest["files"]
        if set(files) != {file.name for file in folder.iterdir()}:
            raise ValueError(f"Checkpoint inventory changed at {folder}")
        for file in folder.iterdir():
            info = file.stat()
            identity = files[file.name]
            if (
                not file.is_file()
                or info.st_size <= 0
                or (info.st_ino, info.st_size) != (identity["inode"], identity["bytes"])
            ):
                raise ValueError(f"Checkpoint file identity changed at {file}")
            if info.st_dev != identity["dev"]:
                # Windows exposes the same volume with different st_dev numbers
                # in the interactive and systemd WSL mount namespaces.
                digest = manifest.get("sha256", {}).get(file.name)
                if digest is None:
                    raise ValueError(f"Checkpoint digest required for remounted {file}")
                with file.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError(f"Checkpoint file identity changed at {file}")
    return source, step


def matching_recipe(reference, candidate):
    def semantics(config):
        return {
            **{key: value for key, value in config.items() if key != "run"},
            "optim": {
                key: value for key, value in config["optim"].items() if key != "lr"
            },
            "init": {
                key: value for key, value in config["init"].items() if key != "ckpt"
            },
        }

    for config in (reference, candidate):
        if (
            config["prune"]["enabled"]
            or config["defrost"]["enabled"]
            or any(value for key, value in config["init"].items() if key != "ckpt")
            or config["train"].get("recovery")
            or config["train"]["steps"] != STEPS
            or config["train"]["eval_every"] != EVERY
            or config["optim"]["schedule"] != "constant"
        ):
            raise ValueError("Both branches must run the full unchanged-mask interval")
    left, right = semantics(reference), semantics(candidate)
    differences = sorted(
        key for key in left.keys() | right.keys() if left.get(key) != right.get(key)
    )
    if differences:
        raise ValueError(
            f"Recovery configs differ outside LR or checkpoint alias: {differences}"
        )


def expected_recipe(parent, name, lr):
    config = to_dict(
        load(
            "configs/restart_control.yaml",
            [
                f"run={name}",
                "device=cuda:0",
                f"init.ckpt={parent}",
                "init.selection=null",
                f"optim.lr={lr}",
                f"train.steps={STEPS}",
                f"train.eval_every={EVERY}",
                f"train.ckpt_every={STEPS}",
                "train.keep_last=1",
                "train.max_holdout_loss=0.72",
                "train.min_holdout_top1=0.82",
            ],
        )
    )
    config["init"]["selection_sha256"] = None
    return config


def inspect_run(run, config, start, source, *, partial=False):
    history = [
        row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())
    ]
    starts = [
        (row["step"], Path(row["ckpt"]).resolve())
        for row in history
        if row["kind"] == "init"
    ]
    if starts != [(start, source)] or Path(config["init"]["ckpt"]).resolve() != source:
        raise ValueError(f"{run} did not start at the verified checkpoint")
    if any(
        row["kind"] in {"prune", "defrost", "damage", "attenuation"} for row in history
    ):
        raise ValueError(f"Mask changed in {run}")
    stop = next((row for row in history if row["kind"] == "safety_stop"), None)
    if (stop is not None) != partial:
        raise ValueError(f"Unexpected safety state in {run}")
    end = stop["step"] if stop else start + STEPS
    steps = {start + offset for offset in OFFSETS if start + offset <= end}
    results = {row["step"]: row for row in history if row["kind"] == "holdout"}
    density = {
        row["step"]: {
            key: value
            for key, value in row.items()
            if key.startswith("density/") or key == "compression"
        }
        for row in history
        if row["kind"] == "sparsity"
    }
    if set(results) != steps or set(density) != steps:
        raise ValueError(
            f"Missing or unexpected aligned holdout/sparsity rows in {run}"
        )
    initial_density = density[start]
    if "density/all" not in initial_density or any(
        row != initial_density for row in density.values()
    ):
        raise ValueError(f"Logged weight counts changed in {run}")
    logged_lr = {row["step"]: row["lr"] for row in history if row["kind"] == "train"}
    every = config["train"]["log_every"]
    expected_steps = set(range(start + every, end + 1, every))
    if set(logged_lr) != expected_steps or any(
        lr != config["optim"]["lr"] for lr in logged_lr.values()
    ):
        raise ValueError(f"Logged optimizer LR does not match {run}/config.json")
    return results, initial_density, stop


def mask_counts(parent, endpoint, reference_endpoint):
    import torch

    torch.set_num_threads(min(torch.get_num_threads(), 4))

    def read_mask(checkpoint):
        return torch.load(
            checkpoint / "halt.pt", map_location="cpu", mmap=True, weights_only=True
        )["masks"]

    masks = read_mask(parent)
    for other in (endpoint, reference_endpoint):
        if other is not None and not all(
            torch.equal(left, right)
            for left, right in zip(masks, read_mask(other), strict=True)
        ):
            raise ValueError(f"Saved mask coordinates changed at {other}")
    return {
        "masked_weights": sum(int(mask.count_nonzero()) for mask in masks),
        "prunable_weights": sum(mask.numel() for mask in masks),
        "candidate_endpoint_verified": endpoint is not None,
        "reference_endpoint_verified": reference_endpoint is not None,
    }


def strict_windows(rows, start):
    windows = {}
    for offset in OFFSETS[2:]:
        end = start + offset
        steps = range(end - 2 * EVERY, end + 1, EVERY)
        if any(step not in rows for step in steps):
            continue
        window = [rows[step] for step in steps]
        windows[offset] = {
            "mean_ce": sum(row["loss"] for row in window) / len(window),
            "max_ce": max(row["loss"] for row in window),
            "min_top1": min(row["top1"] for row in window),
            "passed": recovery_window_passes(rows, end, MAX_MEAN_CE, MIN_TOP1),
        }
    return windows


def compare_holdout(reference, candidate, start, *, safety_stop=False):
    reference_windows = strict_windows(reference, start)
    candidate_windows = strict_windows(candidate, start)
    ref_first = next(
        (offset for offset, row in reference_windows.items() if row["passed"]), None
    )
    cand_first = next(
        (offset for offset, row in candidate_windows.items() if row["passed"]), None
    )
    ref_final = reference_windows[STEPS]
    cand_final = candidate_windows.get(STEPS)
    ce_gain = (
        None if cand_final is None else ref_final["mean_ce"] - cand_final["mean_ce"]
    )
    top1_gain = (
        None
        if cand_final is None
        else (cand_final["min_top1"] - ref_final["min_top1"]) * 100
    )
    checks = {
        "safety_stop": not safety_stop,
        "final_strict_window": cand_final is not None and cand_final["passed"],
        "lower_final_mean_ce": ce_gain is not None and ce_gain > 0,
        "final_min_top1_at_least_reference": top1_gain is not None and top1_gain >= 0,
        "first_pass_no_later": cand_first is not None
        and (ref_first is None or cand_first <= ref_first),
    }
    paired = []
    for offset in OFFSETS:
        baseline = reference[start + offset]
        trial = candidate.get(start + offset)
        paired.append(
            {
                "offset": offset,
                "reference_ce": baseline["loss"],
                "reference_top1": baseline["top1"],
                "candidate_ce": trial["loss"] if trial else None,
                "candidate_top1": trial["top1"] if trial else None,
                "ce_delta": trial["loss"] - baseline["loss"] if trial else None,
                "top1_delta_pp": (trial["top1"] - baseline["top1"]) * 100
                if trial
                else None,
            }
        )
    return {
        "passed": all(checks.values()),
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "paired_holdout": paired,
        "reference_windows": reference_windows,
        "candidate_windows": candidate_windows,
        "reference_earliest_passing_offset": ref_first,
        "candidate_earliest_passing_offset": cand_first,
        "final_mean_ce_gain": ce_gain,
        "final_min_top1_gain_pp": top1_gain,
    }


def run_comparison(parent, reference, out, lr, *, check_only=False):
    name = f"{out.name}_candidate"
    if not out.name or not out.name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(
            "Output basename must contain only letters, digits, hyphens, and underscores"
        )
    manifest = read_json(out / "parent.json")
    reference_config = read_json(reference / "config.json")
    source, start = verify_parent(parent, reference_config, manifest)
    reference_lr = reference_config["optim"]["lr"]
    if not 0 < lr < reference_lr or not math.isfinite(lr):
        raise ValueError(
            "Candidate LR must be finite, positive, and lower than the reference LR"
        )
    recipe = expected_recipe(parent, name, lr)
    matching_recipe(reference_config, recipe)
    reference_rows, reference_density, _ = inspect_run(
        reference, reference_config, start, source
    )
    run = out / name
    inputs = {
        "start_step": start,
        "source": str(source),
        "parent": str(parent),
        "parent_manifest": str(out / "parent.json"),
        "reference": str(reference),
        "reference_lr": reference_lr,
        "candidate": str(run),
        "candidate_lr": lr,
    }
    if check_only:
        return {**inputs, "reference_windows": strict_windows(reference_rows, start)}
    result_path = out / "comparison.json"
    if result_path.is_file():
        report = read_json(result_path)
        if any(report.get(key) != value for key, value in inputs.items()):
            raise ValueError(
                f"Existing comparison has different inputs at {result_path}"
            )
        return report
    timing = out / "started.json"
    if not timing.is_file():
        record(timing, {**inputs, "started_at": time.time()})
    started = read_json(timing)
    if any(started.get(key) != value for key, value in inputs.items()):
        raise ValueError(f"Existing trial has different inputs at {timing}")
    try:
        endpoint = train(name, out, parent, None, start, STEPS, lr=lr)
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        endpoint = None
    finished_at = time.time()
    candidate_config = read_json(run / "config.json")
    if candidate_config != recipe:
        raise ValueError("Candidate configuration differs from the verified recipe")
    candidate_rows, candidate_density, stop = inspect_run(
        run, candidate_config, start, parent, partial=endpoint is None
    )
    if candidate_density != reference_density:
        raise ValueError("Candidate and reference logged different weight counts")
    end = start + STEPS
    reference_endpoint = reference / "ckpt" / f"step_{end:08d}"
    if reference_endpoint.exists():
        reference_endpoint = complete_checkpoint(reference, end)
    else:
        reference_endpoint = None
    if endpoint is not None and endpoint != complete_checkpoint(run, end).resolve():
        raise ValueError("Candidate did not save the expected endpoint")
    mask = mask_counts(parent, endpoint, reference_endpoint)
    verdict = compare_holdout(
        reference_rows, candidate_rows, start, safety_stop=stop is not None
    )
    report = {
        **inputs,
        **verdict,
        "recommendation": "use_candidate_extension_lr"
        if verdict["passed"]
        else "keep_reference_extension_lr",
        "candidate_checkpoint": str(endpoint) if endpoint else None,
        "candidate_safety_stop": stop,
        "mask": mask,
        "timing": {
            "started_at": started["started_at"],
            "training_finished_at": finished_at,
            "elapsed_seconds": finished_at - started["started_at"],
            "reference_logged_seconds": reference_rows[end]["t"]
            - reference_rows[start]["t"]
            + reference_rows[start]["sec"],
        },
    }
    record(result_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument(
        "--check-only", action="store_true", help="Validate inputs without training"
    )
    args = parser.parse_args()
    report = run_comparison(
        args.parent.resolve(),
        args.reference.resolve(),
        args.out.resolve(),
        args.lr,
        check_only=args.check_only,
    )
    print(json.dumps(report, indent=2))
    return 0 if args.check_only or report["passed"] else 20


if __name__ == "__main__":
    raise SystemExit(main())
