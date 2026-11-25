"""Compare recovery profiles and qualify any change before production uses it."""

import json
import math
import subprocess
from pathlib import Path

from fast_pruning import (
    PROFILE_BUDGET,
    acceptable,
    check_launch,
    compression,
    profile_lr,
    record,
    recover_in_process,
    train,
)
from pruning_campaign import RUNS, TrialTimeLimit, complete_metric_lines
from pruning_pilot import complete_checkpoint, holdout, recovered

ALLOWANCE = 4 * 3600
PROFILE_ALLOWANCE = 2.5 * 3600


def read(path):
    return json.loads(path.read_text())


def matched_window(candidate, control, end):
    rows = []
    for step in range(end - 500, end + 1, 250):
        left, right = candidate.get(step), control.get(step)
        if not left or not right or not all(
            math.isfinite(row[key]) for row in (left, right) for key in ("loss", "top1")
        ):
            return False, []
        rows.append({
            "step": step, "ce_gap": left["loss"] - right["loss"],
            "top1_gap": left["top1"] - right["top1"], "passed": recovered(left, right),
        })
    return all(row["passed"] for row in rows), rows


def study(root, state, values, compute, *, cadence=False):
    """Use the main GPU and its ledger. This study never publishes an accepted cursor."""
    result_dir = root / "recovery_profile_study"
    result_dir.mkdir(exist_ok=True)
    label = f"{'cadence' if cadence else 'lr'}_c{state['cycle']:03d}"
    completed = result_dir / ("cadence.json" if cadence else "lr.json")
    if completed.is_file():
        return read(completed)
    plan_path = result_dir / f"{label}_plan.json"
    parent, start = Path(state["checkpoint"]), state["step"]
    modes = (
        [(values["recovery_profile"], 4), (values["recovery_profile"], 8)]
        if cadence else [(profile, 4) for profile in ("baseline", "early", "low")]
    )
    prior_seconds = read(result_dir / "lr.json")["charged_seconds"] if cadence else 0
    seconds = min(ALLOWANCE - prior_seconds, ALLOWANCE if cadence else PROFILE_ALLOWANCE)
    left = compute.checkpoint()
    if not plan_path.exists():
        record(plan_path, {"parent": str(parent), "start_remaining": left})
    plan = read(plan_path)
    if plan["parent"] != str(parent):
        raise ValueError("Recovery study parent changed")
    cutoff = plan["start_remaining"] - seconds

    def time_left():
        remaining = min(compute.remaining_seconds, compute.remaining_seconds - cutoff)
        if remaining <= 30:
            raise TrialTimeLimit("No further recovery study time is available")
        return remaining

    def before_launch():
        time_left()
        check_launch(root, compute, 30)

    def timed(path, fn):
        if path.exists():
            return read(path)
        timer = path.with_suffix(".clock.json")
        if not timer.exists():
            record(timer, {"start_remaining": compute.checkpoint()})
        outcome = fn()
        outcome["elapsed_seconds"] = read(timer)["start_remaining"] - compute.checkpoint()
        record(path, outcome)
        return outcome

    candidates = []
    comparisons = []
    winner = None
    try:
        for profile, cut_cadence in modes:
            arm = str(cut_cadence) if cadence else profile
            name = f"fast_{label}_{arm}"
            config = {**values, "recovery_profile": profile, "cut_cadence": cut_cadence}
            anchor, prefix, prefix_cost = parent, None, 0
            if profile == "early" and not cadence:
                baseline = RUNS / f"fast_{label}_baseline"
                anchor = complete_checkpoint(baseline, start + 1250).resolve()
                rows = holdout(baseline, allow_past_stop=True)
                prefix = {"start": start, "holdout": [rows[s] for s in range(start, start + 1251, 250)]}
                baseline_record = read(result_dir / f"{label}_baseline.json")
                prefix_cost = max(rows[start + 1250]["t"], (anchor / "meta.json").stat().st_mtime) - rows[start]["t"]
                prefix_cost += baseline_record["startup_seconds"]

            def run_candidate(name=name, anchor=anchor, config=config, prefix=prefix, profile=profile,
                              cut_cadence=cut_cadence):
                checkpoint, end, run, reason = recover_in_process(
                    name, root, anchor, start, config, PROFILE_BUDGET, {"planned_steps": 1250},
                    before_launch=before_launch, timeout=time_left, prefix=prefix,
                    checkpoint_offset=1250 if profile == "baseline" and not cadence else None,
                )
                factor = compression(run, end)
                total = values["prunable_weights"]
                net = round(total / state["compression"]) - round(total / factor)
                rows = holdout(run, allow_past_stop=True)
                events = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
                init = next(row for row in events if row["kind"] == "init")
                return {
                    "profile": profile, "cut_cadence": cut_cadence, "step": end, "run": name, "net_removed": net,
                    "checkpoint": str(checkpoint) if checkpoint and net > 0 else None,
                    "reason": reason,
                    "startup_seconds": max(0, init.get("load_seconds", 0) + rows[min(rows)]["t"] - init["t"]),
                }

            item = timed(result_dir / f"{label}_{arm}.json", run_candidate)
            candidates.append({
                **item, "net_per_hour": item["net_removed"] * 3600 / max(1, item["elapsed_seconds"] + prefix_cost),
            })
            # An early safety stop may prevent a usable prefix. Low-LR remains independent.
            if not cadence and profile == "baseline" and item["reason"].endswith("safety_stop") and item["step"] <= start + 1250:
                modes.remove(("early", 4))
    except (TrialTimeLimit, subprocess.CalledProcessError) as exc:
        print(f"Optional recovery study stopped: {exc}", flush=True)

    for item in sorted(candidates, key=lambda c: c["net_per_hour"], reverse=True):
        if not item["checkpoint"]:
            continue
        if cadence and item["cut_cadence"] == 4:
            break
        profile, end = item["profile"], item["step"]
        name = f"{item['run']}_paired"
        lr, step_lr = profile_lr({**values, "recovery_profile": profile}, start)

        def run_control(name=name, end=end, lr=lr, step_lr=step_lr, item=item, profile=profile):
            train(name, root, parent, None, start, end - start, lr=lr, before_launch=before_launch,
                  training_options={"step_lr": step_lr, "timeout": time_left})
            control = RUNS / name
            passed, rows = matched_window(holdout(RUNS / item["run"]), holdout(control), end)
            return {
                "profile": profile, "window": rows,
                "paired_passed": passed and compression(control, end) == state["compression"],
                "candidate_passed": acceptable(RUNS / item["run"], end, values["max_loss"], values["min_top1"]),
            }

        try:
            pair = timed(result_dir / f"{label}_{item['cut_cadence'] if cadence else profile}_paired.json", run_control)
        except TrialTimeLimit:
            break
        except subprocess.CalledProcessError as exc:
            pair = {"profile": profile, "paired_passed": False, "reason": f"control_exit_{exc.returncode}"}
        except RuntimeError as exc:
            if "safety stop recorded" not in str(exc):
                raise
            pair = {"profile": profile, "paired_passed": False, "reason": "control_safety_stop"}
        comparisons.append(pair)
        if pair["paired_passed"] and pair["candidate_passed"]:
            winner = item
            break
    result = {
        "parent": str(parent), "cycle": state["cycle"], "charged_seconds": plan["start_remaining"] - compute.checkpoint(),
        "candidates": candidates, "comparisons": comparisons, "winner": winner,
    }
    record(completed, result)
    return result
