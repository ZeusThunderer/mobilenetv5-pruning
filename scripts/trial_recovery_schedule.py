"""Train one fixed-mask recovery trajectory and compare it with a matched constant-LR run."""

import argparse
import fcntl
import json
import math
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import yaml
from compare_recovery_lr import (
    EVERY,
    MAX_MEAN_CE,
    MIN_TOP1,
    STEPS,
    expected_recipe,
    mask_counts,
    read_json,
    verify_generated_recipe,
    verify_parent,
)
from fast_pruning import record
from pruning_campaign import (
    archive_interrupted_run,
    complete_metric_lines,
    prepare_training,
)
from pruning_pilot import complete_checkpoint, run_script

from sparsify.train.recovery import recovery_window_passes
from sparsify.train.state import lr_lambda

REFERENCE_LR = 7.5e-6
LINEAR_LR = 1.0e-5
LINEAR_FLOOR = 5.0e-6
EXTENDED_STEPS = 1250


def make_recipe(reference_config, parent, run, start, schedule, steps):
    config = (
        deepcopy(reference_config)
        if reference_config
        else expected_recipe(parent, str(run), REFERENCE_LR)
    )
    config["run"] = str(run)
    config["init"]["ckpt"] = str(parent)
    # The original stop gate is scored offline so every scheduled evaluation is observed.
    config["train"].update(steps=steps, ckpt_every=steps, recovery=None)
    if schedule == "linear":
        config["optim"].update(
            lr=LINEAR_LR,
            schedule="linear_recovery",
            recovery_start_step=start,
            recovery_decay_steps=STEPS,
            min_lr_ratio=LINEAR_FLOOR / LINEAR_LR,
        )
    return config


def verify_fixed_mask_recipe(config):
    training, optimizer = config["train"], config["optim"]
    if (
        config["data"]["eval_splits"] != ["holdout"]
        or config["prune"]["enabled"]
        or config["defrost"]["enabled"]
        or any(value for key, value in config["init"].items() if key != "ckpt")
        or training["eval_every"] != EVERY
        or not training["eval_at_start"]
        or training["patience"]
        or training["max_holdout_loss"] != 0.72
        or training["min_holdout_top1"] != 0.82
        or training.get("guard_at_start", True)
        or not training["save_final"]
    ):
        raise ValueError(
            "Expected a fixed-mask holdout recipe with the production safety limits"
        )
    recovery = training.get("recovery")
    if recovery is not None and recovery != {
        "min_steps": 500,
        "max_loss": MAX_MEAN_CE,
        "min_top1": MIN_TOP1,
    }:
        raise ValueError("Archived run used different recovery gates")
    if optimizer["schedule"] == "constant" and optimizer["lr"] != REFERENCE_LR:
        raise ValueError(f"Constant reference must use LR {REFERENCE_LR}")


def inspect_run(run, config, source, start):
    recent = (run / "metrics.jsonl").read_bytes()
    history = [row for _, row in complete_metric_lines(recent)]
    init = [row for row in history if row["kind"] == "init"]
    if (
        len(init) != 1
        or init[0]["step"] != start
        or Path(init[0]["ckpt"]).resolve() != source
    ):
        raise ValueError(f"{run} did not initialize once from the matched parent")
    if Path(config["init"]["ckpt"]).resolve() != source:
        raise ValueError(f"Checkpoint provenance differs in {run}/config.json")
    if any(
        row["kind"] in {"prune", "defrost", "damage", "attenuation"} for row in history
    ):
        raise ValueError(f"Mask changes recorded in {run}")

    def rows_for(kind):
        rows = [row for row in history if row["kind"] == kind]
        indexed = {row["step"]: row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"Repeated {kind} evaluations or events in {run}")
        return indexed

    nominal_end = start + config["train"]["steps"]
    safety = rows_for("safety_stop")
    recovered = rows_for("recovery_stop")
    stops = safety | recovered
    if len(safety) + len(recovered) > 1:
        raise ValueError(f"{run} has multiple terminal events")
    end = next(iter(stops), nominal_end)
    if end < start or end > nominal_end or (end - start) % EVERY:
        raise ValueError(f"Unaligned or out-of-range endpoint in {run}")
    expected_evals = list(range(start, end + 1, EVERY))
    holdout, sparsity = rows_for("holdout"), rows_for("sparsity")
    if list(holdout) != expected_evals or list(sparsity) != expected_evals:
        raise ValueError(
            f"Missing or unexpected holdout or sparsity evaluations in {run}"
        )
    if recovered and (
        config["train"].get("recovery") is None
        or end < start + 2 * EVERY
        or not recovery_window_passes(holdout, end, MAX_MEAN_CE, MIN_TOP1, every=EVERY)
    ):
        raise ValueError(f"Unverified early recovery stop in {run}")

    densities = [
        {
            key: value
            for key, value in row.items()
            if key.startswith("density/") or key == "compression"
        }
        for row in sparsity.values()
    ]
    density = densities[0]
    if not {"density/all", "compression"} <= density.keys() or any(
        row != density for row in densities
    ):
        raise ValueError(f"Logged density changed or is missing in {run}")

    logged_lr = rows_for("train")
    log_every = config["train"]["log_every"]
    first_log = (start // log_every + 1) * log_every
    optimizer = SimpleNamespace(**config["optim"])
    multiplier = lr_lambda(optimizer)
    if list(logged_lr) != list(range(first_log, end + 1, log_every)) or any(
        not math.isclose(row["lr"], optimizer.lr * multiplier(step), rel_tol=1e-10)
        for step, row in logged_lr.items()
    ):
        raise ValueError(
            f"Logged optimizer LR differs from the verified recipe in {run}"
        )
    return holdout, density, next(iter(safety.values()), None), init[0]["t"]


def compare(candidate, reference, start, steps, *, safety_stop):
    def describe(rows):
        windows = {}
        for end in range(start + 2 * EVERY, start + steps + 1, EVERY):
            samples = (end - 2 * EVERY, end - EVERY, end)
            if not all(step in rows for step in samples):
                continue
            window = [rows[step] for step in samples]
            windows[end - start] = {
                "mean_ce": sum(row["loss"] for row in window) / len(window),
                "max_ce": max(row["loss"] for row in window),
                "min_top1": min(row["top1"] for row in window),
                "passed": recovery_window_passes(
                    rows, end, MAX_MEAN_CE, MIN_TOP1, every=EVERY
                ),
            }
        first = next((offset for offset, row in windows.items() if row["passed"]), None)
        confirmation = "no_first_pass"
        if first is not None:
            following = windows.get(first + EVERY)
            confirmation = "unobserved" if following is None else (
                "confirmed" if following["passed"] else "reversed"
            )
        return {
            "observed_through_offset": max(rows) - start,
            "first_passing_offset": first,
            "confirmation_after_250": confirmation,
            "windows": windows,
        }

    trial = describe(candidate)
    baseline = describe(reference) if reference else None
    reference_final = baseline["windows"].get(STEPS) if baseline else None
    candidate_final = trial["windows"].get(STEPS)
    deadline = baseline["first_passing_offset"] if baseline else None
    deadline = min(deadline, STEPS) if deadline is not None else STEPS
    first = trial["first_passing_offset"]
    checks = {
        "no_safety_stop": not safety_stop,
        "passed_by_reference_deadline": first is not None and first <= deadline,
        "passing_window_at_1000": candidate_final is not None
        and candidate_final["passed"],
        "mean_ce_at_1000_no_higher": candidate_final["mean_ce"]
        <= reference_final["mean_ce"]
        if candidate_final and reference_final
        else None,
        "min_top1_at_1000_no_lower": candidate_final["min_top1"]
        >= reference_final["min_top1"]
        if candidate_final and reference_final
        else None,
    }
    return {
        "candidate": trial,
        "reference": baseline,
        "matched_deadline_offset": deadline,
        "checks": checks,
        "matched_passed": all(checks.values()) if baseline else None,
        "holdout": [
            {
                "offset": offset,
                "step": start + offset,
                "candidate": candidate.get(start + offset),
                "reference": reference.get(start + offset),
            }
            for offset in range(0, steps + 1, EVERY)
        ],
    }


def file_identity(path):
    stat = path.stat()
    if not path.is_file() or stat.st_size <= 0:
        raise ValueError(f"Missing or empty input file {path}")
    return {
        "path": str(path.resolve()),
        "inode": stat.st_ino,
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def data_identity(config):
    from sparsify.data.memmap import paths

    root = Path(config["data"]["root"])
    holdout = paths(
        root, "holdout", config["aug"]["img_size"], config["aug"]["eval_crop_pct"]
    )
    files = [root / name for name in ("train.bin", "train.npz", "synsets.txt")]
    return [file_identity(path) for path in (*files, *holdout)]


def verify_checkpoint_parent(parent, reference_config, manifest_path):
    start = read_json(parent / "meta.json")["step"]
    if type(start) is not int or start < 0 or start % EVERY:
        raise ValueError("Parent must start at a 250-step evaluation boundary")
    if complete_checkpoint(parent.parents[1], start).resolve() != parent:
        raise ValueError(f"Expected a complete standard checkpoint at {parent}")
    source = (
        Path(reference_config["init"]["ckpt"]).resolve() if reference_config else parent
    )
    if manifest_path:
        manifest = read_json(manifest_path)
        original = Path(manifest["source"]).resolve()
        if source not in (parent, original):
            raise ValueError("Reference and candidate must share the recorded parent")
        verify_parent(parent, {"init": {"ckpt": str(original)}}, manifest)
    elif source != parent:
        raise ValueError(
            "Supply the parent manifest when using a preserved alias of the reference checkpoint"
        )
    return source, start


def run_trial(
    parent, reference, out, schedule, steps, *, manifest_path=None, check_only=False
):
    run = out / "candidate"
    reference_config = read_json(reference / "config.json") if reference else None
    source, start = verify_checkpoint_parent(parent, reference_config, manifest_path)
    recipe = make_recipe(reference_config, parent, run, start, schedule, steps)
    verify_fixed_mask_recipe(recipe)
    data = data_identity(recipe)
    reference_rows, reference_density, reference_endpoint, reference_started = (
        {},
        None,
        None,
        None,
    )
    if reference_config:
        verify_fixed_mask_recipe(reference_config)
        if reference_config["optim"]["schedule"] != "constant":
            raise ValueError("Reference trajectory must use a constant 7.5e-6 LR")
        reference_rows, reference_density, safety, reference_started = inspect_run(
            reference, reference_config, source, start
        )
        ref_end = max(reference_rows)
        if safety or ref_end < start + STEPS:
            raise ValueError(
                "Reference requires a full 1000-step trajectory within the safety limits"
            )
        if any(file["mtime_ns"] / 1e9 > reference_started + 0.1 for file in data):
            raise ValueError(
                "Current training or holdout data was modified after the reference started"
            )
        if (reference / "ckpt" / f"step_{ref_end:08d}").exists():
            reference_endpoint = complete_checkpoint(reference, ref_end)

    inputs = {
        "parent": str(parent),
        "parent_manifest": str(manifest_path) if manifest_path else None,
        "parent_files": [file_identity(path) for path in sorted(parent.iterdir())],
        "start_step": start,
        "reference_run": str(reference) if reference else None,
        "reference_init": str(source) if reference else None,
        "reference_config": reference_config,
        "candidate_run": str(run),
        "candidate_config": recipe,
        "schedule": schedule,
        "max_steps": steps,
        "data": data,
        "gates": {
            "max_mean_ce": MAX_MEAN_CE,
            "max_point_ce": 0.70,
            "min_top1": MIN_TOP1,
        },
    }
    if check_only:
        verify_generated_recipe(recipe)
        return inputs | {"reference_holdout": list(reference_rows.values())}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return train_trial(
            out,
            run,
            parent,
            recipe,
            start,
            steps,
            inputs,
            reference_rows,
            reference_density,
            reference_endpoint,
            reference_started,
        )


def recover_legacy_recipe_failure(run, recipe):
    """Archive a launch that failed while interpreting a JSON recipe as YAML."""
    config_path = run / "config.json"
    if run.is_symlink() or not config_path.is_file() or config_path.is_symlink():
        return False
    legacy = yaml.safe_load(json.dumps(recipe))
    if legacy == recipe or read_json(config_path) != legacy:
        return False
    for path in run.iterdir():
        if path == config_path:
            continue
        if path.is_symlink():
            return False
        if path.name == "metrics.jsonl" and path.is_file() and path.stat().st_size == 0:
            continue
        if path.name in {"ckpt", "tb"} and path.is_dir() and not any(path.iterdir()):
            continue
        return False
    archive_interrupted_run(run)
    return True


def train_trial(
    out,
    run,
    parent,
    recipe,
    start,
    steps,
    inputs,
    reference_rows,
    reference_density,
    reference_endpoint,
    reference_started,
):
    timing, result = out / "started.json", out / "comparison.json"
    if not timing.exists():
        if run.exists():
            raise ValueError(f"Untracked candidate directory already exists at {run}")
        record(timing, {"inputs": inputs, "started_at": time.time()})
    started = read_json(timing)
    if started["inputs"] != inputs:
        raise ValueError(f"Inputs differ from the existing trial at {timing}")
    if result.exists():
        return read_json(result)
    config_path = out / "recipe.json"
    if config_path.exists() and read_json(config_path) != recipe:
        raise ValueError(f"Existing generated recipe differs at {config_path}")
    record(config_path, recipe)
    verify_generated_recipe(recipe, config_path)
    saved_config = run / "config.json"
    if saved_config.exists() and read_json(saved_config) != recipe:
        if not recover_legacy_recipe_failure(run, recipe):
            raise ValueError(
                "Existing candidate configuration differs from the verified recipe"
            )
        started.setdefault("failed_initial_started_at", started["started_at"])
        started["started_at"] = time.time()
        record(timing, started)
    metrics = run / "metrics.jsonl"

    def stopped_safely():
        return metrics.exists() and any(
            row["kind"] == "safety_stop"
            for _, row in complete_metric_lines(metrics.read_bytes())
        )

    if not stopped_safely():
        completed, resume = prepare_training(run, start, start + steps)
        if completed is None:
            run_script("scripts/train.py", "--config", config_path, *resume)
    finished = time.time()
    if read_json(saved_config) != recipe or data_identity(recipe) != inputs["data"]:
        raise ValueError("Candidate recipe or data changed during the trial")
    if [file_identity(path) for path in sorted(parent.iterdir())] != inputs[
        "parent_files"
    ]:
        raise ValueError("Parent checkpoint files changed during the trial")
    rows, density, stop, init_time = inspect_run(run, recipe, parent, start)
    if reference_density is not None and density != reference_density:
        raise ValueError("Reference and candidate logged different densities")
    endpoint = complete_checkpoint(run, max(rows)).resolve()
    mask = mask_counts(parent, endpoint, reference_endpoint)
    unmasked_fraction = 1.0 - mask["masked_weights"] / mask["prunable_weights"]
    if density["density/all"] > unmasked_fraction + 1e-12:
        raise ValueError(
            "Logged nonzero density exceeds the fraction of unmasked weights"
        )
    verdict = compare(rows, reference_rows, start, steps, safety_stop=stop is not None)
    report = (
        inputs
        | verdict
        | {
            "candidate_checkpoint": str(endpoint),
            "candidate_safety_stop": stop,
            "density": density,
            "mask": mask,
            "timing": {
                "started_at": started["started_at"],
                "failed_initial_started_at": started.get("failed_initial_started_at"),
                "candidate_initialized_at": init_time,
                "candidate_finished_at": finished,
                "candidate_elapsed_seconds": finished - started["started_at"],
                "candidate_through_last_eval_seconds": rows[max(rows)]["t"] - init_time,
                "reference_initialized_at": reference_started,
                "reference_through_last_eval_seconds": reference_rows[
                    max(reference_rows)
                ]["t"]
                - reference_started
                if reference_rows
                else None,
            },
        }
    )
    record(result, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument(
        "--parent-manifest",
        type=Path,
        help="Hardlink manifest for an archived parent alias",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Existing constant-LR run with at least 1000 logged steps",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schedule", choices=("linear", "constant"), default="linear")
    parser.add_argument(
        "--steps", type=int, choices=(STEPS, EXTENDED_STEPS), default=EXTENDED_STEPS
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs without creating or training a run",
    )
    args = parser.parse_args()
    if not args.reference and args.schedule != "constant":
        parser.error(
            "linear recovery requires --reference; omit it only to create a new constant reference"
        )
    if not args.reference and args.parent_manifest:
        parser.error("--parent-manifest requires --reference")
    report = run_trial(
        args.parent.resolve(),
        args.reference.resolve() if args.reference else None,
        args.out.resolve(),
        args.schedule,
        args.steps,
        manifest_path=args.parent_manifest.resolve() if args.parent_manifest else None,
        check_only=args.check_only,
    )
    print(json.dumps(report, indent=2))
    return (
        20
        if report.get("matched_passed") is False or report.get("candidate_safety_stop")
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
