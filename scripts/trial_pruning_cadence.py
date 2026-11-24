"""Qualify a finer moving-pruning cadence against the archived cycle-42 attempt.

Run execution under the weekly RTX 5070 Ti lock and compute ledger. The trial
keeps its own checkpoints and never promotes a checkpoint to production.
"""

import argparse
import fcntl
import json
import math
import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from compare_recovery_lr import read_json, verify_generated_recipe, verify_parent
from fast_pruning import record
from pruning_campaign import (
    check_resources,
    complete_metric_lines,
    prepare_training,
    run_link,
    run_script,
)
from pruning_pilot import GPU, recovered

from sparsify.train.recovery import RecoveryGate, recovery_window_passes

REFERENCE_EVERY = 250
EVERY = 132
RETURN_OFFSET = 69
CUTS = 8
PROTECT_TICKS = 8
TARGET_GROSS = 1_875_956
COUNT_TOLERANCE = 0.02
BASE_STEPS = 2000
EXTENSION_STEPS = 1000
MAX_CE = 0.690
MIN_TOP1 = 0.835
WINDOWS = (1750, 2000, 2500, 2750, 3000)


def event_offsets(*, every, offset, count):
    cuts = list(range(every, (count + 1) * every, every))
    return cuts, [step + offset for step in cuts]


def rebase_protection(counters):
    """Round the first eligible inherited prune tick up to the finer grid."""
    steps = (counters.to(dtype=int) + 1) * REFERENCE_EVERY
    rebased = (steps + EVERY - 1) // EVERY - 1
    if (rebased > 255).any():
        raise ValueError("Rescaled protection counter exceeds uint8 capacity")
    return rebased.masked_fill(counters == 0, 0).to(counters.dtype)


def candidate_parent(parent, out):
    """Create a trial-only checkpoint with identical weights and adapted counters."""
    import torch

    target = out / "cadence_parent" / "ckpt" / parent.name
    manifest = target.parent / "source.json"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent, prefix=".rebasing-") as directory:
            staging = Path(directory)
            for file in parent.iterdir():
                if file.name != "halt.pt":
                    os.link(file, staging / file.name)
            halt = torch.load(
                parent / "halt.pt", map_location="cpu", mmap=True, weights_only=True
            )
            halt["protect"] = [
                rebase_protection(counters) for counters in halt["protect"]
            ]
            torch.save(halt, staging / "halt.pt")
            info = (staging / "halt.pt").stat()
            record(
                manifest,
                {"source": str(parent), "inode": info.st_ino, "bytes": info.st_size},
            )
            staging.replace(target)
    saved = read_json(manifest)
    halt_info = (target / "halt.pt").stat()
    if saved != {
        "source": str(parent),
        "inode": halt_info.st_ino,
        "bytes": halt_info.st_size,
    }:
        raise ValueError(f"Rescaled protection checkpoint changed at {target}")
    if {file.name for file in parent.iterdir()} != {
        file.name for file in target.iterdir()
    }:
        raise ValueError(f"Incomplete candidate checkpoint at {target}")
    for file in parent.iterdir():
        if file.name != "halt.pt" and not file.samefile(target / file.name):
            raise ValueError(f"Branch checkpoint file changed at {target / file.name}")
    return target


def read_trace(run, start, end):
    path = run / "metrics.jsonl"
    rows = [row for _, row in complete_metric_lines(path.read_bytes())]
    inits = [row for row in rows if row["kind"] == "init"]
    if len(inits) != 1 or inits[0]["step"] != start:
        raise ValueError(f"Unexpected branch start at {run}")
    rows = [row for row in rows if start <= row["step"] <= end]
    evaluations = {row["step"]: row for row in rows if row["kind"] == "holdout"}
    stops = [row for row in rows if row["kind"] == "safety_stop"]
    final = stops[0]["step"] if stops else end
    if set(evaluations) != set(range(start, final + 1, REFERENCE_EVERY)):
        raise ValueError(f"Missing or unexpected holdout checkpoints at {run}")
    densities = {
        row["step"]: row["density/all"] for row in rows if row["kind"] == "sparsity"
    }
    if not stops and set(densities) != set(evaluations):
        raise ValueError(f"Missing or unexpected density measurements at {run}")
    return {
        "rows": rows,
        "holdout": evaluations,
        "density": densities,
        "stopped": bool(stops),
        "logged_seconds": evaluations[final]["t"] - inits[0]["t"],
    }


def mask_events(rows, start, *, every, offset, count):
    cuts = [row for row in rows if row["kind"] == "prune"]
    returns = [row for row in rows if row["kind"] == "defrost"]
    expected_cuts, expected_returns = event_offsets(
        every=every, offset=offset, count=count
    )
    if [row["step"] - start for row in cuts] != expected_cuts or [
        row["step"] - start for row in returns
    ] != expected_returns:
        raise ValueError("Mask event timing did not match the configured cadence")
    for cut, returned in zip(cuts, returns, strict=True):
        if cut["neg_n"] or cut["pos_n"] <= 0 or cut["collector_steps"] != every:
            raise ValueError(
                "Trial requires a positive cut in every fresh gradient window"
            )
        if returned["target"] != round(0.5 * cut["pos_n"]):
            raise ValueError("Return target did not match half the preceding cut")
    gross = sum(row["pos_n"] for row in cuts)
    restored = sum(row["restored"] for row in returns)
    return {
        "gross_removed": gross,
        "restored": restored,
        "net_removed": gross - restored,
        "fully_returned": all(row["restored"] == row["target"] for row in returns),
        "cuts": cuts,
        "returns": returns,
    }


def paired_window(candidate, control, step):
    steps = tuple(range(step - 500, step + 1, REFERENCE_EVERY))
    gaps = [
        {
            "step": at,
            "ce": candidate[at]["loss"] - control[at]["loss"],
            "top1_pp": 100 * (candidate[at]["top1"] - control[at]["top1"]),
        }
        for at in steps
    ]
    return {
        "gaps": gaps,
        "passed": recovery_window_passes(candidate, step, MAX_CE, MIN_TOP1)
        and recovery_window_passes(control, step, MAX_CE, MIN_TOP1)
        and all(recovered(candidate[at], control[at]) for at in steps),
    }


def check_density(trace, start, end, net, total):
    density = trace["density"]
    if round(total * density[start]) - round(total * density[end]) != net:
        raise ValueError("Logged density and mask event counts disagree")


def verify_trial_parent(parent, base_config, manifest):
    # A live original on the same mount proves hard-link identity even when
    # DrvFS remounts changed st_dev. A rotated original still requires digests.
    source = Path(manifest["source"])
    if source.is_dir() and all(
        (parent / name).is_file()
        and (source / name).is_file()
        and (parent / name).samefile(source / name)
        for name in manifest["files"]
    ):
        manifest = deepcopy(manifest)
        for name, identity in manifest["files"].items():
            identity["dev"] = (parent / name).stat().st_dev
    return verify_parent(parent, base_config, manifest)


def branch_config(reference, name, parent, *, moving=False, control_steps=None):
    config = deepcopy(reference)
    config["run"], config["init"]["ckpt"] = name, str(parent)
    if moving:
        config["prune"].update(
            every=EVERY,
            until_offset=CUTS * EVERY,
            max_count=round(TARGET_GROSS / CUTS),
            budget_pos=config["prune"]["budget_pos"] / 2,
        )
        config["defrost"].update(
            every=EVERY,
            offset=RETURN_OFFSET,
            protect_ticks=PROTECT_TICKS,
        )
    if control_steps is not None:
        config["prune"].update(enabled=False, fresh_window=False)
        config["defrost"]["enabled"] = False
        config["train"].pop("recovery", None)
        config["train"].update(steps=control_steps, ckpt_every=control_steps)
    return config


def run_branch(
    out, reference, label, parent, start, *, moving=False, control_steps=None
):
    name = f"{out.name}_{label}"
    config = branch_config(
        reference, name, parent, moving=moving, control_steps=control_steps
    )
    end = start + config["train"]["steps"]
    gate = (
        RecoveryGate(**config["train"]["recovery"])
        if "recovery" in config["train"]
        else None
    )
    run = run_link(name, out)
    recipe = out / f"{label}_recipe.json"
    for path in (recipe, run / "config.json"):
        if path.exists() and read_json(path) != config:
            raise ValueError(f"Branch configuration changed at {path}")
    record(recipe, config)
    verify_generated_recipe(config, recipe)
    metrics = run / "metrics.jsonl"
    timing = out / f"{label}_time.json"
    seconds = read_json(timing)["occupied_seconds"] if timing.exists() else 0
    endpoint = None
    try:
        if metrics.exists() and any(
            row["kind"] == "safety_stop"
            for _, row in complete_metric_lines(metrics.read_bytes())
        ):
            raise RuntimeError(f"{run}: safety stop recorded")
        endpoint, resume = prepare_training(run, start, end, gate)
        if endpoint is None:
            check_resources(out)
            started = monotonic()
            try:
                run_script("scripts/train.py", "--config", recipe, *resume)
            finally:
                seconds += monotonic() - started
                record(timing, {"occupied_seconds": seconds})
            endpoint, _ = prepare_training(run, start, end, gate)
        if endpoint is None:
            raise RuntimeError(
                f"Training did not save a qualifying or final checkpoint at {run}"
            )
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        endpoint = None
    if read_json(run / "config.json") != config:
        raise ValueError(
            f"Training configuration differs from the planned branch at {run}"
        )
    if seconds <= 0:
        raise ValueError(f"Missing measured training duration at {timing}")
    actual_end = int(endpoint.name.removeprefix("step_")) if endpoint else end
    trace = read_trace(run, start, actual_end)
    trace["occupied_seconds"] = seconds
    return endpoint.resolve() if endpoint else None, trace


def fixed_trace(trace, start, total):
    if any(row["kind"] in {"prune", "defrost"} for row in trace["rows"]):
        raise ValueError("Unexpected mask event on the fixed-mask branch")
    check_density(trace, start, max(trace["holdout"]), 0, total)


def comparison(args):
    parent, out = args.parent.resolve(), args.out.resolve()
    base, extension = args.reference.resolve(), args.reference_extension.resolve()
    base_config, ext_config = [
        read_json(run / "config.json") for run in (base, extension)
    ]
    pinned = read_json(args.manifest)
    source, start = verify_trial_parent(parent, base_config, pinned)
    base_end = start + BASE_STEPS
    if read_json(parent / "meta.json")["removed_since_defrost"]:
        raise ValueError("Inherited pending returns prevent a matched comparison")
    if (
        base_config["device"] != "cuda:0"
        or ext_config["device"] != "cuda:0"
        or base_config["train"]["steps"] != BASE_STEPS
        or ext_config["train"]["steps"] != EXTENSION_STEPS
        or ext_config["init"]["ckpt"] != str(base / "ckpt" / f"step_{base_end:08d}")
        or any(
            base_config[key] != ext_config[key]
            for key in ("seed", "model", "data", "aug")
        )
        or not base_config["prune"]["fresh_window"]
        or base_config["prune"]["budget_neg"] != 0
        or base_config["prune"]["noise_floor"] != 1e-8
        or base_config["defrost"]["ratio"] != 0.5
        or base_config["defrost"]["until_offset"] != 1125
    ):
        raise ValueError(
            "Reference does not match the archived moving and fixed-mask recipe"
        )
    reference = read_trace(base, start, base_end)
    if Path(reference["rows"][0]["ckpt"]).resolve() != source:
        raise ValueError("Archived reference initialized from a different checkpoint")
    events = mask_events(reference["rows"], start, every=250, offset=125, count=4)
    if events["gross_removed"] != TARGET_GROSS or not events["fully_returned"]:
        raise ValueError(
            "Reference does not contain the expected full-size mask update"
        )
    check_density(reference, start, base_end, events["net_removed"], args.total)
    tail = read_trace(extension, base_end, base_end + EXTENSION_STEPS)
    if reference["stopped"] or tail["stopped"]:
        raise ValueError("A complete reference trajectory is required")
    fixed_trace(tail, base_end, args.total)
    ref_seconds = reference["logged_seconds"] + tail["logged_seconds"]
    inputs = {
        "parent": str(parent),
        "reference": str(base),
        "reference_extension": str(extension),
        "start_step": start,
        "reference_events": events,
        "prunable_weights": args.total,
        "reference_logged_seconds": ref_seconds,
        "minimum_weights_per_hour": args.min_rate,
        "candidate_offsets": list(
            event_offsets(every=EVERY, offset=RETURN_OFFSET, count=CUTS)
        ),
    }
    if args.check_only:
        moving_name = f"{out.name}_moving"
        moving_parent = out / "cadence_parent" / "ckpt" / parent.name
        base_checkpoint = out / moving_name / "ckpt" / f"step_{base_end:08d}"
        verify_generated_recipe(
            branch_config(base_config, moving_name, moving_parent, moving=True)
        )
        verify_generated_recipe(
            branch_config(ext_config, f"{out.name}_extension", base_checkpoint)
        )
        return inputs
    if not out.name or not out.name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(
            "Choose an output basename with letters, numbers, hyphens or underscores"
        )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "comparison.json"
        if path.exists():
            report = read_json(path)
            if report["inputs"] != inputs:
                raise ValueError("Existing cadence comparison has different inputs")
            return report
        return run_comparison(
            out, parent, inputs, reference, tail, base_config, ext_config
        )


def run_comparison(out, parent, inputs, reference, tail, base_config, ext_config):
    start, total = inputs["start_step"], inputs["prunable_weights"]
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    endpoint, candidate = run_branch(
        out,
        base_config,
        "moving",
        candidate_parent(parent, out),
        start,
        moving=True,
    )
    verdict = {
        "inputs": inputs,
        "passed": False,
        "scope": "one_parent_qualification",
        "candidate_base_holdout": candidate["holdout"],
        "candidate_base_occupied_seconds": candidate["occupied_seconds"],
    }
    path = out / "comparison.json"
    if candidate["stopped"]:
        verdict["reason"] = "safety_stop"
        record(path, verdict)
        return verdict
    base_end = max(candidate["holdout"])
    try:
        events = mask_events(
            candidate["rows"], start, every=EVERY, offset=RETURN_OFFSET, count=CUTS
        )
    except ValueError as error:
        verdict.update(reason="invalid_mask_trace", detail=str(error))
        record(path, verdict)
        return verdict
    check_density(candidate, start, base_end, events["net_removed"], total)
    verdict["candidate_events"] = events
    match_counts = events["fully_returned"] and all(
        abs(events[key] / inputs["reference_events"][key] - 1) <= COUNT_TOLERANCE
        for key in ("gross_removed", "net_removed")
    )
    if not match_counts:
        verdict["reason"] = "different_removal_counts"
        record(path, verdict)
        return verdict
    rows, spent = candidate["holdout"], candidate["occupied_seconds"]
    candidate_seconds = candidate["logged_seconds"]
    end = base_end
    if not recovery_window_passes(rows, end, MAX_CE, MIN_TOP1):
        endpoint, extended = run_branch(
            out, ext_config, "extension", endpoint, base_end
        )
        spent += extended["occupied_seconds"]
        candidate_seconds += extended["logged_seconds"]
        if not extended["stopped"]:
            fixed_trace(extended, base_end, total)
        rows, end = extended["holdout"], max(extended["holdout"])
    absolute = endpoint is not None and recovery_window_passes(
        rows, end, MAX_CE, MIN_TOP1
    )
    rate = events["net_removed"] * 3600 / spent
    ref_windows = [
        offset
        for offset in WINDOWS
        if recovery_window_passes(
            reference["holdout"] if offset <= BASE_STEPS else tail["holdout"],
            start + offset,
            MAX_CE,
            MIN_TOP1,
        )
    ]
    timely = not ref_windows or end <= start + ref_windows[0]
    verdict.update(
        {
            "candidate_offset": end - start,
            "candidate_checkpoint": str(endpoint) if endpoint else None,
            "candidate_holdout": rows,
            "candidate_occupied_seconds": spent,
            "candidate_logged_seconds": candidate_seconds,
            "candidate_weights_per_hour": rate,
            "reference_passing_offsets": ref_windows,
            "passed_absolute": absolute,
        }
    )
    if not absolute or not timely or rate < inputs["minimum_weights_per_hour"]:
        verdict["reason"] = "absolute_quality_or_rate"
        record(path, verdict)
        return verdict

    # A failed candidate does not need a fresh control. A passing candidate
    # still has to demonstrate quality relative to training without new cuts.
    ctrl_end = min(start + BASE_STEPS, end)
    ctrl_parent, control = run_branch(
        out,
        base_config,
        "control",
        parent,
        start,
        control_steps=ctrl_end - start,
    )
    spent_control = control["occupied_seconds"]
    if not control["stopped"]:
        fixed_trace(control, start, total)
        if end > ctrl_end:
            _, control = run_branch(
                out,
                ext_config,
                "control_extension",
                ctrl_parent,
                ctrl_end,
                control_steps=end - ctrl_end,
            )
            spent_control += control["occupied_seconds"]
            if not control["stopped"]:
                fixed_trace(control, ctrl_end, total)
    paired = (
        {"passed": False, "safety_stop": True}
        if control["stopped"]
        else paired_window(rows, control["holdout"], end)
    )
    verdict.update(
        {
            "passed": paired["passed"],
            "reason": "qualifies_for_confirmation"
            if paired["passed"]
            else "paired_quality",
            "paired": paired,
            "control_occupied_seconds": spent_control,
        }
    )
    record(path, verdict)
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reference-extension", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--min-rate", required=True, type=float)
    parser.add_argument("--total", type=int, default=295_889_472)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-only", action="store_true")
    action.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if (
        not math.isfinite(args.min_rate)
        or args.min_rate <= 0
        or args.total <= TARGET_GROSS
    ):
        parser.error(
            "Rate must be finite and positive and total must exceed the trial cut"
        )
    report = comparison(args)
    print(json.dumps(report, indent=2))
    return 0 if args.check_only or report["passed"] else 20


if __name__ == "__main__":
    raise SystemExit(main())
