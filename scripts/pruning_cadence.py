"""Compare one cut and four smaller cuts from the same checkpoint and selection."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from fast_pruning import record
from pruning_campaign import (
    RUNS,
    check_resources,
    prepare_training,
    run_link,
    run_script,
)
from pruning_pilot import complete_checkpoint, holdout, recovered

from sparsify.train.config import load, to_dict

STEPS = 3000
MEASURE_AT = (2000, 3000)
CONFIG = "configs/restart_control.yaml"


def train_branch(root, name, source, start, selection=None, offsets=None, digest=None):
    run = run_link(name, root)
    overrides = [
        f"run={name}",
        "device=cuda:0",
        f"train.steps={STEPS}",
        "train.ckpt_every=1000",
        "train.keep_last=2",
        "train.max_holdout_loss=0.72",
        "train.min_holdout_top1=0.82",
    ]
    if selection is not None:
        overrides += [
            f"init.selection={selection}",
            f"init.selection_offsets={json.dumps(offsets)}",
        ]
    if (run / "metrics.jsonl").exists():
        prior = json.loads((run / "config.json").read_text())
        expected = to_dict(load(CONFIG, overrides + [f"init.ckpt={source}"]))
        prior_digest = prior["init"].pop("selection_sha256", None)
        if prior_digest != digest or prior != expected:
            raise ValueError(f"Existing branch has different inputs: {run}")
    try:
        finished, resume = prepare_training(run, start, start + STEPS)
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        return "safety_stop"
    if finished is not None:
        return "finished"

    check_resources(root)
    run_script(
        "scripts/train.py",
        "--config",
        CONFIG,
        "--init",
        source,
        *resume,
        "--set",
        *overrides,
    )
    try:
        holdout(run)
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        return "safety_stop"
    complete_checkpoint(run, start + STEPS)
    return "finished"


def compare(rows, control, step):
    window = range(step - 500, step + 1, 250)
    if any(s not in rows or s not in control for s in window):
        return {"complete": False, "passed": False}
    samples = [rows[s] for s in window]
    mean_loss = math.fsum(row["loss"] for row in samples) / len(samples)
    absolute = mean_loss <= 0.69 and all(
        row["loss"] <= 0.70 and row["top1"] >= 0.835 for row in samples
    )
    paired = all(recovered(rows[s], control[s]) for s in window)
    return {
        "complete": True,
        "absolute": absolute,
        "paired": paired,
        "passed": absolute and paired,
        "mean_loss": mean_loss,
        "min_top1": min(row["top1"] for row in samples),
        "samples": [
            {
                "step": s,
                "loss": rows[s]["loss"],
                "top1": rows[s]["top1"],
                "loss_gap": rows[s]["loss"] - control[s]["loss"],
                "top1_gap": rows[s]["top1"] - control[s]["top1"],
            }
            for s in window
        ],
    }


def read_cuts(run, start, offsets, expected_count, status):
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    # A restart may replay events after the last committed checkpoint.
    cuts = {
        row["step"] - start: row
        for row in rows
        if row["kind"] == "damage" and row["method"] == "scheduled_selection"
    }
    if status == "finished" and (
        sorted(cuts) != offsets
        or sum(row["n"] for row in cuts.values()) != expected_count
    ):
        raise RuntimeError(f"Applied cohort differs from plan in {run}")
    return list(cuts.values())


def endpoint_stats(run, start, accepted_windows, count):
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    initial = next(row["t"] for row in rows if row["kind"] == "init")
    densities = {
        row["step"]: row["compression"] for row in rows if row["kind"] == "sparsity"
    }
    stats = {}
    for offset in MEASURE_AT:
        key = str(offset)
        endpoint = run / "ckpt" / f"step_{start + offset:08d}"
        if endpoint.is_dir() and start + offset in densities:
            meta = complete_checkpoint(run, start + offset) / "meta.json"
            seconds = meta.stat().st_mtime - initial
            stats[key] = {
                "compression": densities[start + offset],
                "seconds_from_loaded_checkpoint_to_save": seconds,
                "accepted_weights_per_hour_including_2488s_gradient": (
                    count * 3600 / (seconds + 2488)
                    if accepted_windows[key]["passed"] and seconds > 0
                    else None
                ),
            }
    return stats


def evaluate_train_subset(run, start):
    values = {}
    config = json.loads((run / "config.json").read_text())
    crop = config["aug"]["eval_crop_pct"]
    for offset in MEASURE_AT:
        if not (run / "ckpt" / f"step_{start + offset:08d}").exists():
            continue
        endpoint = complete_checkpoint(run, start + offset)
        output = endpoint / f"eval_train10pc_c{round(crop * 100)}.json"
        if not output.exists():
            run_script(
                "scripts/eval_ckpt.py",
                "--ckpt",
                endpoint,
                "--split",
                "train10pc",
                "--device",
                "cuda:0",
            )
        values[str(offset)] = json.loads(output.read_text())
    return values


def selection_info(selection):
    # The selector emits the small info object first, before millions of rows.
    with selection.open() as file:
        prefix = file.read(4096)
    if not prefix.startswith('{"info":'):
        raise ValueError("Selection does not start with the selector's info object")
    info, _ = json.JSONDecoder().raw_decode(prefix[len('{"info":') :].lstrip())
    return info


def next_experiment(result):
    if not any(window["passed"] for window in result["control"].values()):
        return "retune_control"
    choices = []
    for label in ("staged", "once"):
        for offset, stats in result[label]["endpoints"].items():
            rate = stats["accepted_weights_per_hour_including_2488s_gradient"]
            if rate is not None and result["control"][offset]["passed"]:
                choices.append((rate, int(offset), label))
    if not choices:
        return "screen_weight_outliers"
    _, _, label = max(choices)
    return f"repeat_{label}_from_accepted_checkpoint"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="cadence189")
    ap.add_argument("--expected-count", type=int, required=True)
    args = ap.parse_args()
    root, source, selection = (
        args.out.resolve(),
        args.source.resolve(),
        args.selection.resolve(),
    )
    start = json.loads((source / "meta.json").read_text())["step"]
    root.mkdir(parents=True, exist_ok=True)
    with selection.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    info = selection_info(selection)
    if info["n"] != args.expected_count or not math.isclose(
        info["sum"], 0.05, abs_tol=1e-7
    ):
        raise ValueError(f"Unexpected reconstructed cohort: {info}")
    control_name = args.prefix + "_control"
    run = train_branch(root, control_name, source, start)
    control = holdout(RUNS / control_name, allow_past_stop=True)
    result = {
        "source": str(source),
        "selection": str(selection),
        "selection_sha256": digest,
        "selection_info": info,
        "steps": STEPS,
        "control_status": run,
        "control": {str(k): compare(control, control, start + k) for k in MEASURE_AT},
    }
    record(root / "comparison.json", result)
    if run != "finished":
        return
    for label, offsets in (("staged", [0, 250, 500, 750]), ("once", [0])):
        name = f"{args.prefix}_{label}"
        status = train_branch(root, name, source, start, selection, offsets, digest)
        branch = RUNS / name
        rows = holdout(branch, allow_past_stop=True)
        windows = {str(k): compare(rows, control, start + k) for k in MEASURE_AT}
        result[label] = {
            "run": name,
            "status": status,
            "offsets": offsets,
            "cuts": read_cuts(branch, start, offsets, args.expected_count, status),
            "recovery": windows,
            "endpoints": endpoint_stats(branch, start, windows, args.expected_count),
        }
        record(root / "comparison.json", result)
    result["next_experiment"] = next_experiment(result)
    record(root / "comparison.json", result)
    result["train10pc"] = {}
    for name in (control_name, result["staged"]["run"], result["once"]["run"]):
        result["train10pc"][name] = evaluate_train_subset(RUNS / name, start)
        record(root / "comparison.json", result)


if __name__ == "__main__":
    main()
