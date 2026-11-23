"""Measure one fixed-density exchange against archived matched recovery runs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from fast_pruning import record
from pruning_cadence import (
    CONFIG,
    branch_overrides,
    compare,
    reuse_control,
    selection_info,
)
from pruning_campaign import check_resources, prepare_training, run_link, run_script
from pruning_pilot import holdout

from sparsify.train.config import load, to_dict

STEPS = 2000
EXCHANGE_AT = 500


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def evaluate(run, start, control, fixed):
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    exchange = [
        row
        for row in rows
        if row["kind"] == "damage" and row["method"] == "fixed_density_exchange"
    ]
    if len(exchange) > 1:
        raise RuntimeError("Multiple exchange events in committed metrics")
    metrics = holdout(run, allow_past_stop=True)
    end = start + STEPS
    window = compare(metrics, control, end)
    baseline = compare(fixed, control, end)
    sparsity = [row for row in rows if row["kind"] == "sparsity" and row["step"] == end]
    exercised = bool(exchange and exchange[0]["restored"])
    if exercised and (
        exchange[0]["step"] != start + EXCHANGE_AT
        or exchange[0]["removed"] != exchange[0]["restored"]
    ):
        raise RuntimeError("Exchange event differs from the planned intervention")
    return {
        "exchange": exchange[0] if exchange else None,
        "recovery": window,
        "fixed_recovery": baseline,
        "endpoint": sparsity[-1] if sparsity else None,
        "passed": exercised
        and window["passed"]
        and not any(row["kind"] == "safety_stop" for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--reserve", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive, reserve, root = (
        args.archive.resolve(),
        args.reserve.resolve(),
        args.out.resolve(),
    )
    reference = json.loads((archive / "comparison.json").read_text())
    source = Path(reference["source"])
    selection = Path(reference["selection"])
    selection_sha = digest(selection)
    if selection_sha != reference["selection_sha256"]:
        raise ValueError("Archived selection differs from the matched reference")
    reserve_sha = digest(reserve)
    cut_count = selection_info(selection)["n"]
    if (
        cut_count != reference["selection_info"]["n"]
        or selection_info(reserve)["n"] != 500000
    ):
        raise ValueError("Unexpected cut or reserve size")
    start = json.loads((source / "meta.json").read_text())["step"]
    control = reuse_control(Path(reference["control_run"]), source, start)
    fixed = holdout(archive / reference["once"]["run"])
    if not compare(fixed, control, start + STEPS)["complete"]:
        raise ValueError("Archived fixed cut is missing a matched recovery window")
    name = "week_exchange_189k"
    run = run_link(name, root)
    settings = branch_overrides(name, selection, [0]) + [
        f"train.steps={STEPS}",
        "train.keep_last=1",
        f"init.exchange_reserve={reserve}",
        f"init.exchange_offset={EXCHANGE_AT}",
    ]
    if (run / "metrics.jsonl").exists():
        existing = json.loads((run / "config.json").read_text())
        expected = to_dict(load(CONFIG, settings + [f"init.ckpt={source}"]))
        expected["init"].update(
            selection_sha256=selection_sha, exchange_sha256=reserve_sha
        )
        if existing != expected:
            raise ValueError(f"Existing exchange branch has different inputs: {run}")
    began = time.time()
    try:
        finished, resume = prepare_training(run, start, start + STEPS)
        if finished is None:
            check_resources(root)
            run_script(
                "scripts/train.py",
                "--config",
                CONFIG,
                "--init",
                source,
                *resume,
                "--set",
                *settings,
            )
            finished, _ = prepare_training(run, start, start + STEPS)
        if finished is None or not (finished / "exchange.pt").is_file():
            raise RuntimeError("Complete exchange endpoint not available")
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        finished = None

    result = evaluate(run, start, control, fixed)
    if result["passed"] and result["exchange"]["net_removed"] != cut_count:
        raise RuntimeError("Exchange net count differs from the archived cut")
    seconds = time.time() - began
    result.update(
        checkpoint=str(finished.resolve()) if finished else None,
        cut_count=cut_count,
        selection_sha256=selection_sha,
        reserve_sha256=reserve_sha,
        last_invocation_seconds=seconds,
        reference_gradient_seconds=reference["gradient_seconds"],
    )
    record(root / "comparison.json", result)
    print(f"Exchange quality: {'passed' if result['passed'] else 'missed'}", flush=True)
    return 0 if result["passed"] else 20


if __name__ == "__main__":
    raise SystemExit(main())
