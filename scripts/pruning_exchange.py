"""Measure a fixed-density exchange or replacement cut against matched runs."""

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
ATTENUATION_INTERVAL = 25
ATTENUATION_STEPS = 1000


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def evaluate(run, start, control, fixed, count, *, exchange_expected, attenuate=False):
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
    initial = [
        row
        for row in rows
        if row["kind"] == "damage"
        and row["method"]
        in {"audited_selection", "scheduled_selection", "attenuated_selection"}
    ]
    mask_step = start + (ATTENUATION_STEPS if attenuate else 0)
    cut_applied = (
        len(initial) == 1
        and initial[0]["step"] == mask_step
        and initial[0]["n"] == count
    )
    if attenuate:
        events = [row["step"] - start for row in rows if row["kind"] == "attenuation"]
        cut_applied = cut_applied and events == list(
            range(ATTENUATION_INTERVAL, ATTENUATION_STEPS, ATTENUATION_INTERVAL)
        )
    metrics = holdout(run, allow_past_stop=True)
    end = start + STEPS
    window = compare(metrics, control, end)
    baseline = compare(fixed, control, end)
    sparsity = [row for row in rows if row["kind"] == "sparsity" and row["step"] == end]
    exercised = bool(exchange and exchange[0]["restored"])
    if exercised and (
        exchange[0]["step"] != start + EXCHANGE_AT
        or exchange[0]["removed"] != exchange[0]["restored"]
        or exchange[0]["net_removed"] != count
    ):
        raise RuntimeError("Exchange event differs from the planned intervention")
    return {
        "exchange": exchange[0] if exchange else None,
        "recovery": window,
        "fixed_recovery": baseline,
        "endpoint": sparsity[-1] if sparsity else None,
        "passed": cut_applied
        and (exercised if exchange_expected else not exchange)
        and window["passed"]
        and not any(row["kind"] == "safety_stop" for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    variant = parser.add_mutually_exclusive_group(required=True)
    variant.add_argument("--reserve", type=Path)
    variant.add_argument(
        "--selection", type=Path, help="Equal-count replacement for the archived cut"
    )
    variant.add_argument(
        "--attenuate", action="store_true", help="Gradually attenuate the archived cut"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive, root = args.archive.resolve(), args.out.resolve()
    reference = json.loads((archive / "comparison.json").read_text())
    source = Path(reference["source"])
    selection = Path(reference["selection"])
    selection_sha = digest(selection)
    if selection_sha != reference["selection_sha256"]:
        raise ValueError("Archived selection differs from the matched reference")
    reserve = args.reserve.resolve() if args.reserve else None
    reserve_sha = None
    if reserve is not None:
        if selection_info(reserve)["n"] != 500000:
            raise ValueError("Unexpected reserve size")
        reserve_sha = digest(reserve)
    elif args.selection is not None:
        selection = args.selection.resolve()
        selection_sha = digest(selection)
        if selection_info(selection)["checkpoint"] != str(source):
            raise ValueError(
                "Replacement selection requires the same parent as the archived cut"
            )
    info = selection_info(selection)
    cut_count = info["n"]
    if cut_count != reference["selection_info"]["n"]:
        raise ValueError("Unexpected cut size")
    start = json.loads((source / "meta.json").read_text())["step"]
    control = reuse_control(
        Path(reference["control_run"]), source, start, steps=reference["steps"]
    )
    fixed = holdout(archive / reference["once"]["run"])
    if not compare(fixed, control, start + STEPS)["complete"]:
        raise ValueError("Archived fixed cut is missing a matched recovery window")
    if args.attenuate:
        name = "week_attenuation193"
    else:
        name = "week_exchange_189k" if reserve is not None else "week_stable_189k"
    run = run_link(name, root)
    settings = branch_overrides(name, selection, [0]) + [
        f"train.steps={STEPS}",
        "train.keep_last=1",
    ]
    if reserve is not None:
        settings += [
            f"init.exchange_reserve={reserve}",
            f"init.exchange_offset={EXCHANGE_AT}",
        ]
    if args.attenuate:
        settings += [
            f"init.attenuation_steps={ATTENUATION_STEPS}",
            f"init.attenuation_interval={ATTENUATION_INTERVAL}",
        ]
    if (run / "metrics.jsonl").exists():
        existing = json.loads((run / "config.json").read_text())
        expected = to_dict(load(CONFIG, settings + [f"init.ckpt={source}"]))
        expected["init"]["selection_sha256"] = selection_sha
        if reserve is not None:
            expected["init"]["exchange_sha256"] = reserve_sha
        if existing != expected:
            raise ValueError(f"Existing matched branch has different inputs: {run}")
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
        if finished is None or (
            reserve is not None and not (finished / "exchange.pt").is_file()
        ):
            raise RuntimeError("Complete matched endpoint not available")
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        finished = None

    result = evaluate(
        run,
        start,
        control,
        fixed,
        cut_count,
        exchange_expected=reserve is not None,
        attenuate=args.attenuate,
    )
    seconds = time.time() - began
    result.update(
        checkpoint=str(finished.resolve()) if finished else None,
        cut_count=cut_count,
        selection_sha256=selection_sha,
        reserve_sha256=reserve_sha,
        last_invocation_seconds=seconds,
        reference_gradient_seconds=info.get(
            "gradient_seconds", reference["gradient_seconds"]
        ),
    )
    if args.attenuate:
        result.update(
            compression=result["endpoint"]["compression"]
            if result["endpoint"]
            else None,
            budget_pos=info["sum"],
            accepted_weights_per_hour=cut_count
            * 3600
            / (seconds + result["reference_gradient_seconds"])
            if result["passed"]
            else None,
        )
    record(root / "comparison.json", result)
    print(f"Matched recovery: {'passed' if result['passed'] else 'missed'}", flush=True)
    return 0 if result["passed"] else 20


if __name__ == "__main__":
    raise SystemExit(main())
