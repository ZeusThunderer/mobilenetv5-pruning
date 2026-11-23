"""Run continuous positive-wdw cuts with an absolute holdout quality floor.

This is an exploratory speed trial. Every cut trains with augmentation and labels, and
all checkpoints use the existing atomic checkpoint writer. Each cycle starts from the
last accepted budget and tests a 1.5x increase after two first-attempt acceptances.
Edit the campaign's settings.json to override a future cycle's budget or settings.
The first accepted checkpoint at or above 20x is retained as the campaign continues.
"""

import argparse
import fcntl
import json
import math
import os
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

from pruning_campaign import (
    RUNS,
    check_resources,
    ensure_gradient,
    ensure_selection,
    ensure_training,
    run_link,
)
from pruning_compute import ComputeBudget
from pruning_pilot import holdout

MAX_BUDGET = 0.1


class QualityStop(RuntimeError):
    """Every budget in the cycle failed its holdout checks."""


class ComputeStop(RuntimeError):
    """The remaining allocation cannot cover another attempt."""


def record(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def twentyfold_checkpoint(root: Path, accepted: dict) -> Path | None:
    """Recover or record the first accepted 20x checkpoint before rotation."""
    marker = root / "milestone_20x.json"
    new = not marker.exists()
    if new and accepted.get("compression", 0) < 20:
        return None
    milestone = accepted if new else json.loads(marker.read_text())
    if milestone["initial"] != accepted["initial"]:
        raise ValueError("The 20x milestone belongs to a different campaign")
    checkpoint = Path(milestone["checkpoint"]).resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Missing 20x milestone checkpoint: {checkpoint}")
    if new:
        record(marker, accepted)
        print(f"20x milestone retained at {checkpoint}", flush=True)
    return checkpoint


def acceptable(run: Path, step: int, max_loss: float, min_top1: float) -> bool:
    results = holdout(run)
    steps = (step - 500, step - 250, step)
    if any(s not in results for s in steps):
        return False
    window = [results[s] for s in steps]
    return sum(row["loss"] for row in window) / len(window) <= max_loss and all(
        row["loss"] <= 0.70 and row["top1"] >= min_top1 for row in window
    )


def train(
    name: str,
    root: Path,
    source: Path,
    selection: Path | None,
    step: int,
    steps: int,
    *,
    moving_budget: float | None = None,
    attenuation: bool = False,
    lr: float | None = None,
) -> Path:
    run_link(name, root)
    # A post-cut CE spike near 0.70 can recover by the 2k–3k endpoint. Keep
    # the separate 0.69 acceptance rule; this bound only stops runaway trials.
    options = {"max_recovery_loss": 0.72}
    if moving_budget is not None:
        options["moving_budget"] = moving_budget
    if attenuation:
        options["attenuation"] = True
    if lr is not None:
        options["lr"] = lr
    return ensure_training(
        name, source, selection, step + steps, steps, **options
    ).resolve()


def compression(run: Path, step: int) -> float:
    rows = [
        json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()
    ]
    return next(
        row["compression"]
        for row in reversed(rows)
        if row["kind"] == "sparsity" and row["step"] == step
    )


def effective_settings(root: Path, work: Path, state: dict) -> dict:
    path = work / "settings.json"
    if path.exists():
        frozen = json.loads(path.read_text())
        # Before the controller, a cycle could be paused with only this snapshot.
        if "budget_controller" in frozen or any(
            child != path for child in work.iterdir()
        ):
            return frozen

    values = json.loads((root / "settings.json").read_text())
    operator_budget = values["budget"]
    previous = state.get("budget_controller", {})
    previous_operator_budget = previous.get("operator_budget")
    if previous_operator_budget is None and state["cycle"]:
        old_settings = root / f"cycle_{state['cycle']:03d}/settings.json"
        if old_settings.exists():
            previous_operator_budget = json.loads(old_settings.read_text())["budget"]

    last_budget = state.get("budget")
    streak = previous.get("first_attempt_acceptances", 0)
    fallback = None
    measured_rate = state.get("accepted_weights_per_hour")
    required_rate = state.get("required_weights_per_hour")
    rate_calls_for_raise = values.get("mode", "fixed") == "fixed" or (
        measured_rate is not None
        and required_rate is not None
        and measured_rate < required_rate
    )
    if last_budget is None:
        reason = "initial_budget"
    elif (
        previous_operator_budget is not None
        and operator_budget != previous_operator_budget
    ):
        reason = "operator_override"
        streak = 0
    elif streak >= 2 and last_budget < MAX_BUDGET and rate_calls_for_raise:
        reason = "raise_after_two_first_attempt_acceptances"
        values["budget"] = min(1.5 * last_budget, MAX_BUDGET)
        fallback = last_budget
        streak = 0
    else:
        reason = "last_accepted_budget"
        values["budget"] = last_budget

    values["budget_controller"] = {
        "operator_budget": operator_budget,
        "reason": reason,
        "first_attempt_acceptances": streak,
        "fallback_budget": fallback,
    }
    return values


def recover(
    name: str,
    root: Path,
    source: Path,
    selection: Path | None,
    step: int,
    values: dict,
    *,
    moving_budget: float | None = None,
    attenuation: bool = False,
) -> tuple[Path | None, int, Path, str]:
    end = step + 2000
    run = RUNS / name
    try:
        if moving_budget is None and not attenuation:
            endpoint = train(name, root, source, selection, step, 2000)
        else:
            variant = (
                {"attenuation": True}
                if attenuation
                else {"moving_budget": moving_budget}
            )
            endpoint = train(name, root, source, selection, step, 2000, **variant)
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        return None, end, run, "base_safety_stop"

    base_ok = acceptable(run, end, values["max_loss"], values["min_top1"])
    extension = f"{name}_ext"
    extension_run = RUNS / extension
    extension_end = end + 1000
    extension_ckpt = extension_run / "ckpt" / f"step_{extension_end:08d}"
    if not base_ok or extension_ckpt.exists():
        try:
            lr = values.get("extension_lr")
            options = {"lr": lr} if lr is not None else {}
            extended = train(extension, root, endpoint, None, end, 1000, **options)
        except RuntimeError as exc:
            if "safety stop recorded" not in str(exc):
                raise
            if base_ok:
                return endpoint, end, run, "base_accepted_after_extension_safety_stop"
            return None, extension_end, extension_run, "extension_safety_stop"

        if acceptable(
            extension_run, extension_end, values["max_loss"], values["min_top1"]
        ) and (
            not base_ok
            or holdout(extension_run)[extension_end]["loss"] < holdout(run)[end]["loss"]
        ):
            return extended, extension_end, extension_run, "extension_accepted"

    if base_ok:
        return endpoint, end, run, "base_accepted"
    return None, extension_end, extension_run, "holdout_floor"


def campaign(
    start: Path,
    root: Path,
    cycles: int,
    *,
    compute: ComputeBudget | None = None,
    attempt_seconds: float = 0,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    settings = root / "settings.json"
    if not settings.exists():
        record(
            settings,
            {
                "budget": 0.0316228,
                "images": 400000,
                "max_count": 3000000,
                "max_loss": 0.675,
                "min_top1": 0.835,
            },
        )
    cursor = root / "accepted.json"
    if cursor.exists():
        state = json.loads(cursor.read_text())
        if state["initial"] != str(start.resolve()):
            raise RuntimeError("The campaign starts from a different checkpoint")
    else:
        state = {
            "initial": str(start.resolve()),
            "cycle": 0,
            "step": json.loads((start / "meta.json").read_text())["step"],
            "checkpoint": str(start.resolve()),
        }
    milestone = twentyfold_checkpoint(root, state)
    for cycle in range(state["cycle"] + 1, cycles + 1):
        source = Path(state["checkpoint"])
        step = state["step"]
        work = root / f"cycle_{cycle:03d}"
        work.mkdir(exist_ok=True)
        effective = work / "settings.json"
        values = effective_settings(root, work, state)
        mode = values.get("mode", "fixed")
        if (
            mode not in ("fixed", "moving", "attenuation")
            or (mode != "moving" and values["images"] not in (100000, 400000))
            or not 0 < values["budget"] <= MAX_BUDGET
            or (mode != "moving" and values["max_count"] < 1)
            or not 0 < values["max_loss"] < 0.70
            or not 0.82 < values["min_top1"] <= 1
            or (
                "extension_lr" in values
                and (
                    not math.isfinite(values["extension_lr"])
                    or values["extension_lr"] <= 0
                )
            )
            or (
                "prunable_weights" in values
                and (
                    type(values["prunable_weights"]) is not int
                    or values["prunable_weights"] < 1
                )
            )
            or (
                values.get("name_suffix")
                and (
                    not values["name_suffix"].startswith("_")
                    or not values["name_suffix"][1:].isalnum()
                )
            )
        ):
            raise ValueError(f"Invalid settings: {values}")
        if not effective.exists() or values != json.loads(effective.read_text()):
            record(effective, values)
        controller = values.get(
            "budget_controller",
            {
                "operator_budget": values["budget"],
                "reason": "legacy_cycle_settings",
                "first_attempt_acceptances": 0,
                "fallback_budget": None,
            },
        )
        retry_budget = controller["fallback_budget"] or values["budget"] / 2
        budgets = (values["budget"], retry_budget, retry_budget / 2)
        gradient = None
        clock = work / "compute_start.json"
        for attempt, budget in enumerate(budgets):
            attempt_work = work / f"attempt_{attempt}"
            attempt_work.mkdir(exist_ok=True)
            decision = attempt_work / "result.json"
            if decision.exists():
                rejected = json.loads(decision.read_text())
                if rejected["budget"] != budget:
                    raise RuntimeError(
                        f"Recorded rejection budget differs at {attempt_work}"
                    )
                continue
            if compute is not None:
                remaining = compute.checkpoint()
                if remaining <= attempt_seconds:
                    raise ComputeStop(
                        f"{remaining / 3600:.2f} GPU hours remain, "
                        f"below the {attempt_seconds / 3600:.2f} hour attempt allowance"
                    )
                if not clock.exists():
                    record(clock, {"remaining_seconds": remaining})
            check_resources(root)
            selection = None
            if mode != "moving":
                if gradient is None:
                    gradient = ensure_gradient(
                        source, work, cycle, values["images"] // 1000
                    )
                selection = ensure_selection(
                    source,
                    gradient,
                    attempt_work,
                    budget,
                    values["max_count"],
                    images=values["images"],
                )
            name = f"fast_c{cycle:03d}_a{attempt}{values.get('name_suffix', '')}"
            chosen, end, run, reason = recover(
                name,
                root,
                source,
                selection,
                step,
                values,
                moving_budget=budget if mode == "moving" else None,
                attenuation=mode == "attenuation",
            )
            if (
                chosen is not None
                and mode == "moving"
                and (compression(run, end) <= state.get("compression", 1))
            ):
                chosen = None
                reason = "no_net_pruning"
            if chosen is not None:
                break
            record(decision, {"budget": budget, "reason": reason, "run": run.name})
            print(f"Cycle {cycle} budget {budget:g} rejected ({reason})", flush=True)
        else:
            raise QualityStop(
                f"Cycle {cycle} failed three budgets; accepted checkpoint retained"
            )
        result = {
            "initial": state["initial"],
            "cycle": cycle,
            "step": end,
            "checkpoint": str(chosen),
            "budget": budget,
            "attempt": attempt,
            "reason": reason,
            "budget_controller": {
                **controller,
                "first_attempt_acceptances": controller["first_attempt_acceptances"] + 1
                if attempt == 0
                else 0,
            },
            "compression": compression(run, end),
            "holdout": holdout(run)[end],
        }
        total = values.get("prunable_weights")
        if compute is not None and total is not None and state.get("compression"):
            remaining = compute.checkpoint()
            used = json.loads(clock.read_text())["remaining_seconds"] - remaining
            live = round(total / result["compression"])
            net = round(total / state["compression"]) - live
            result.update(
                live_weights=live,
                net_removed=net,
                cycle_compute_seconds=used,
                accepted_weights_per_hour=net * 3600 / used if used > 0 else None,
                required_weights_per_hour=max(0, live - total // 20) * 3600 / remaining
                if remaining > 0
                else None,
            )
        record(work / "accepted.json", result)
        record(cursor, result)
        if milestone is None:
            milestone = twentyfold_checkpoint(root, result)
        print(
            f"Accepted cycle {cycle}: {result['compression']:.5f}x at step {end}",
            flush=True,
        )
        retained_roots = {chosen.parent}
        if milestone is not None:
            retained_roots.add(milestone.parent)
        for checkpoint_root in root.glob("fast_c*/ckpt"):
            if checkpoint_root.resolve() not in retained_roots:
                shutil.rmtree(checkpoint_root)
        for payload in root.glob("cycle_*/grads/fresh.pt"):
            payload.unlink()
        for payload in root.glob("cycle_*/attempt_*/selection.json"):
            payload.unlink()
        state = result


def run_campaign(
    start: Path,
    root: Path,
    cycles: int,
    *,
    compute: ComputeBudget | None = None,
    attempt_seconds: float = 0,
) -> int:
    """Write a durable launcher status while holding the campaign's local lock."""
    root.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    status = root / "status.json"
    with (RUNS / ".fast_pruning.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {"pid": os.getpid(), "started": time.time()}
        record(status, {**identity, "state": "running"})
        try:
            with compute if compute is not None else nullcontext():
                campaign(
                    start,
                    root,
                    cycles,
                    compute=compute,
                    attempt_seconds=attempt_seconds,
                )
        except ComputeStop as exc:
            record(status, {**identity, "state": "compute_limit", "reason": str(exc)})
            print(exc, flush=True)
            return 0
        except QualityStop as exc:
            record(status, {**identity, "state": "quality_stop", "reason": str(exc)})
            print(exc, flush=True)
            return 20
        except (ValueError, FileNotFoundError) as exc:
            record(status, {**identity, "state": "input_error", "reason": str(exc)})
            return 21
        except Exception as exc:
            record(status, {**identity, "state": "error", "reason": str(exc)})
            raise
        record(status, {**identity, "state": "cycle_limit"})
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=120)
    parser.add_argument("--compute-ledger", type=Path)
    parser.add_argument("--compute-hours", type=float, default=168)
    parser.add_argument("--charged-seconds", type=float, default=0)
    parser.add_argument("--attempt-seconds", type=float, default=0)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("cycles must be positive")
    if not 0 <= args.attempt_seconds < float("inf"):
        parser.error("attempt-seconds must be finite and nonnegative")
    compute = None
    if args.compute_ledger is not None:
        compute = ComputeBudget(
            args.compute_ledger,
            args.compute_hours * 3600,
            initial_charge_seconds=args.charged_seconds,
        )
    return run_campaign(
        args.start.resolve(),
        args.out.resolve(),
        args.cycles,
        compute=compute,
        attempt_seconds=args.attempt_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
