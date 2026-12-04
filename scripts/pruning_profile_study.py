"""Compare recovery profiles and qualify any change before production uses it."""

import json
import math
import subprocess
from pathlib import Path

from fast_pruning import (
    MAX_BUDGET,
    PROFILE_BUDGET,
    acceptable,
    check_launch,
    compression,
    profile_lr,
    record,
    recover_in_process,
    train,
)
from pruning_campaign import (
    RUNS,
    ResourceUnavailable,
    TrialTimeLimit,
    complete_metric_lines,
)
from pruning_compute import (
    CHECKPOINT_GRACE_SECONDS,
    charged_since,
    meter_stamp,
    occupied_at,
)
from pruning_pilot import complete_checkpoint, holdout, recovered

ALLOWANCE = 4 * 3600
PROFILE_ALLOWANCE = 2.5 * 3600
DEFROST_ALLOWANCE = 2 * 3600
RMS_WDW_CAP = 5e-7
RMS_BACKFILL_CAP = 3e-6


def read(path):
    return json.loads(path.read_text())


def defrost_recipe(values):
    return {key: values.get(key) for key in (
        "recovery_profile", "cut_cadence", "training_lr", "extension_lr", "max_loss", "min_top1",
        "prunable_weights",
    )}


def rms_recipe(values):
    return {**defrost_recipe(values), "defrost_ratio": values.get("defrost_ratio", 0.5)}


def next_rms_trial(root, work, values, incumbent, budget):
    """Resume a frozen comparison, or test a wider band once the qualified screen runs short."""
    studies = root / "recovery_profile_study"
    if (work / "adam_rms_trial/plan.json").is_file() or not (studies / "adam_rms.json").is_file():
        return "adam_rms"
    if not values.get("adam_rms_backfill_comparison") or values.get("max_rms_wdw") != RMS_WDW_CAP:
        return None
    if (work / "adam_rms_backfill_trial/plan.json").is_file():
        return "adam_rms_backfill"
    if (studies / "adam_rms_backfill.json").is_file():
        return None
    rows = complete_metric_lines((incumbent.parents[1] / "metrics.jsonl").read_bytes())
    cuts = [row for _, row in rows if row["kind"] == "prune" and row.get("max_rms_wdw") == RMS_WDW_CAP]
    per_cut = budget * 4 / values["cut_cadence"]
    exhausted = sum(row["pos_thr"] is None and row["pos_sum"] < 0.9 * per_cut for row in cuts)
    return "adam_rms_backfill" if len(cuts) == values["cut_cadence"] and exhausted >= 2 else None


def compare_rms_cut(root, work, state, values, compute, incumbent, budget, incumbent_seconds, planned_steps,
                    *, backfill=False):
    """Challenge an already passing cut on the same parent. Charge both extra branches to this cycle."""
    kind = "adam_rms_backfill" if backfill else "adam_rms"
    directory = work / f"{kind}_trial"
    directory.mkdir(exist_ok=True)
    decision = root / "recovery_profile_study" / f"{kind}.json"
    decision.parent.mkdir(exist_ok=True)
    parent, start = Path(state["checkpoint"]), state["step"]
    identity = {
        "parent": str(parent), "incumbent": str(incumbent), "base_budget": budget, "recipe": rms_recipe(values),
        "budget": budget if backfill else min(4 * budget, MAX_BUDGET),
        "max_rms_wdw": RMS_WDW_CAP, "planned_steps": planned_steps,
    }
    screen = {"max_rms_wdw": RMS_WDW_CAP}
    if backfill:
        if values.get("max_rms_wdw") != RMS_WDW_CAP or "rms_backfill_cap" in values:
            raise ValueError("RMS backfill requires a passing primary-screen incumbent")
        screen["rms_backfill_cap"] = identity["rms_backfill_cap"] = RMS_BACKFILL_CAP
    if decision.exists():
        result = read(decision)
        if any(result.get(k) != v for k, v in identity.items()):
            raise ValueError("RMS comparison differs from the frozen parent or recipe")
        return result

    def occupied():
        return occupied_at(compute, compute.checkpoint())

    plan_path = directory / "plan.json"
    total = values["prunable_weights"]
    live = round(total / state["compression"])
    if not plan_path.exists():
        base_end = int(incumbent.name.removeprefix("step_"))
        net = live - round(total / compression(incumbent.parents[1], base_end))
        if net <= 0 or incumbent_seconds <= 0:
            raise ValueError("RMS comparison requires a measured passing incumbent")
        record(plan_path, {**identity, "start_occupied": occupied(), "incumbent_seconds": incumbent_seconds,
                           "incumbent_net": net, "incumbent_per_hour": net * 3600 / incumbent_seconds})
    plan = read(plan_path)
    if any(plan.get(k) != v for k, v in identity.items()):
        raise ValueError("RMS trial inputs changed while the comparison was running")

    def time_left():
        reserve = CHECKPOINT_GRACE_SECONDS if getattr(compute, "deadline", None) is not None else 0
        left = min(compute.remaining_seconds - reserve, 2 * 3600 - (occupied() - plan["start_occupied"]))
        if left <= 30:
            raise TrialTimeLimit("RMS comparison exhausted its two-hour allowance")
        return left

    def before_launch():
        time_left()
        check_launch(root, compute, 30)

    result = {**plan, "cycle": state["cycle"] + 1, "passed": False}
    prefix = "fast_rms_fill" if backfill else "fast_rms"
    name = f"{prefix}_c{result['cycle']:03d}"
    candidate_path = directory / "candidate.json"
    try:
        if not candidate_path.exists():
            chosen, end, run, reason = recover_in_process(
                name, root, parent, start, {**values, **screen}, plan["budget"],
                {"planned_steps": planned_steps}, before_launch=before_launch, timeout=time_left,
            )
            seconds = occupied() - plan["start_occupied"]
            net = live - round(total / compression(run, end))
            passed = chosen is not None and net > 0 and acceptable(run, end, values["max_loss"], values["min_top1"])
            record(candidate_path, {"run": name, "step": end, "checkpoint": str(chosen) if passed else None,
                                    "reason": reason, "net_removed": net, "seconds": seconds,
                                    "per_hour": net * 3600 / seconds if passed and seconds > 0 else 0})
        candidate = read(candidate_path)
        result["candidate"] = candidate
        if candidate["checkpoint"] and candidate["per_hour"] > plan["incumbent_per_hour"]:
            end = candidate["step"]
            if str(complete_checkpoint(RUNS / name, end).resolve()) != candidate["checkpoint"]:
                raise ValueError("RMS candidate checkpoint differs from its measured endpoint")
            lr, switch = profile_lr(values, start)
            control = train(f"{name}_paired", root, parent, None, start, end - start, lr=lr,
                            before_launch=before_launch, training_options={"step_lr": switch, "timeout": time_left})
            passed, window = matched_window(holdout(RUNS / name), holdout(control.parents[1]), end)
            result.update(control=str(control), window=window,
                          passed=passed and compression(control.parents[1], end) == state["compression"])
    except (TrialTimeLimit, subprocess.CalledProcessError, ResourceUnavailable) as exc:
        result["reason"] = str(exc)
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        result["reason"] = "control_safety_stop"
    result["charged_seconds"] = occupied() - plan["start_occupied"]
    record(decision, result)
    return result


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


def study(root, state, values, compute, *, cadence=False, defrost=False):
    """Use the main GPU and its ledger. This study never publishes an accepted cursor."""
    result_dir = root / "recovery_profile_study"
    result_dir.mkdir(exist_ok=True)
    kind = "defrost" if defrost else "cadence" if cadence else "lr"
    label = f"{kind}_c{state['cycle']:03d}"
    completed = result_dir / f"{kind}.json"
    if completed.is_file():
        return read(completed)
    plan_path = result_dir / f"{label}_plan.json"
    parent, start = Path(state["checkpoint"]), state["step"]
    if defrost:
        if values.get("cut_cadence") != 8:
            raise ValueError("Defrost study requires the eight-cut recipe")
        modes = [(values["recovery_profile"], values["cut_cadence"], ratio) for ratio in (0.5, 0.35)]
        budget = min(values["budget"], state["budget"])
        seconds = DEFROST_ALLOWANCE
    elif cadence:
        modes = [(values["recovery_profile"], count, None) for count in (4, 8)]
        budget = PROFILE_BUDGET
        seconds = ALLOWANCE - read(result_dir / "lr.json")["charged_seconds"]
    else:
        modes = [(profile, 4, None) for profile in ("baseline", "early", "low")]
        budget = PROFILE_BUDGET
        seconds = PROFILE_ALLOWANCE
    left = compute.checkpoint()
    inputs = {"parent": str(parent)}
    if defrost:
        inputs["recipe"] = defrost_recipe(values)
        inputs["budget"] = budget
    if not plan_path.exists():
        record(plan_path, {**inputs, **meter_stamp(compute, left, "start_remaining")})
    plan = read(plan_path)
    if any(plan.get(key) != value for key, value in inputs.items()):
        if not defrost:
            raise ValueError(f"Recovery study inputs changed at {plan_path}")
        result = {
            **inputs, "cycle": state["cycle"], "charged_seconds": charged_since(compute, plan, left, "start_remaining"),
            "candidates": [], "comparisons": [], "winner": None, "reason": "recipe_changed",
        }
        record(completed, result)
        return result

    def time_left():
        left = compute.remaining_seconds
        remaining = min(left, seconds - charged_since(compute, plan, left, "start_remaining"))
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
            record(timer, meter_stamp(compute, compute.checkpoint(), "start_remaining"))
        outcome = fn()
        outcome["elapsed_seconds"] = charged_since(compute, read(timer), compute.checkpoint(), "start_remaining")
        record(path, outcome)
        return outcome

    candidates = []
    comparisons = []
    winner = None
    try:
        for profile, cut_cadence, ratio in modes:
            arm = str(round(100 * ratio)) if defrost else str(cut_cadence) if cadence else profile
            name = f"fast_{label}_{arm}"
            config = {**values, "recovery_profile": profile, "cut_cadence": cut_cadence}
            if defrost:
                config["defrost_ratio"] = ratio
            anchor, prefix, prefix_cost = parent, None, 0
            if profile == "early" and kind == "lr":
                baseline = RUNS / f"fast_{label}_baseline"
                anchor = complete_checkpoint(baseline, start + 1250).resolve()
                rows = holdout(baseline, allow_past_stop=True)
                prefix = {"start": start, "holdout": [rows[s] for s in range(start, start + 1251, 250)]}
                baseline_record = read(result_dir / f"{label}_baseline.json")
                prefix_cost = max(rows[start + 1250]["t"], (anchor / "meta.json").stat().st_mtime) - rows[start]["t"]
                prefix_cost += baseline_record["startup_seconds"]

            def run_candidate(name=name, anchor=anchor, config=config, prefix=prefix, profile=profile,
                              cut_cadence=cut_cadence, ratio=ratio):
                checkpoint, end, run, reason = recover_in_process(
                    name, root, anchor, start, config, budget, {"planned_steps": 1250},
                    before_launch=before_launch, timeout=time_left, prefix=prefix,
                    checkpoint_offset=1250 if profile == "baseline" and kind == "lr" else None,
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
                    **({"defrost_ratio": ratio, "budget": budget} if defrost else {}),
                }

            item = timed(result_dir / f"{label}_{arm}.json", run_candidate)
            candidates.append({
                **item, "net_per_hour": item["net_removed"] * 3600 / max(1, item["elapsed_seconds"] + prefix_cost),
            })
            # An early safety stop may prevent a usable prefix. Low-LR remains independent.
            if kind == "lr" and profile == "baseline" and item["reason"].endswith("safety_stop") and item["step"] <= start + 1250:
                modes.remove(("early", 4, None))
    except (TrialTimeLimit, subprocess.CalledProcessError) as exc:
        print(f"Optional recovery study stopped: {exc}", flush=True)

    if defrost:
        eligible = []
        if len(candidates) == 2:
            incumbent, challenger = candidates
            if incumbent["checkpoint"] and challenger["net_per_hour"] > incumbent["net_per_hour"]:
                eligible = [challenger]
    else:
        eligible = sorted(candidates, key=lambda c: c["net_per_hour"], reverse=True)
    for item in eligible:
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

        arm = item["run"].removeprefix(f"fast_{label}_")
        try:
            pair = timed(result_dir / f"{label}_{arm}_paired.json", run_control)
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
        **inputs, "cycle": state["cycle"],
        "charged_seconds": charged_since(compute, plan, compute.checkpoint(), "start_remaining"),
        "candidates": candidates, "comparisons": comparisons, "winner": winner,
    }
    record(completed, result)
    return result
