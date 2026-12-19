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
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

from pruning_campaign import (
    BOUNDED_SCHEDULE,
    RUNS,
    ResourceUnavailable,
    check_resources,
    ensure_gradient,
    ensure_selection,
    ensure_training,
    run_link,
    validate_training_inputs,
)
from pruning_compute import (
    CHECKPOINT_GRACE_SECONDS,
    ComputeBudget,
    DeadlineReached,
    charged_since,
    meter_stamp,
    occupied_at,
)
from pruning_pilot import complete_checkpoint, holdout, recovered, same_checkpoint_masks

from sparsify.train.recovery import (
    LATE_FEATURE_GRACE_LIMIT,
    RECOVERY_DECISION,
    RECOVERY_GRACE_AVERAGED,
    RECOVERY_GRACE_LATE_FEATURE,
    RECOVERY_GRACE_LIMIT,
    RECOVERY_GRACE_V1,
    RECOVERY_INTERVAL,
    RECOVERY_LOOKAHEAD,
    RecoveryGate,
    recovery_window_passes,
    require_paired_coverage,
)

MAX_BUDGET = 0.1
INITIAL_RECOVERY_CEILING = 1250
MAX_RECOVERY_CEILING = 2000
RECOVERY_INTERVAL_SECONDS = 150
PROFILE_OFFSETS = {"baseline": 2000, "early": 1250, "low": 0}
PROFILE_BUDGET = 0.003848676770925521
CONTROLLER_RELOAD_EXIT = 22


class QualityStop(RuntimeError):
    """Every budget in the cycle failed its holdout checks."""


class RejectedCut(QualityStop):
    """The accepted mask can continue from this unchanged-mask trajectory."""

    def __init__(self, reason, control, *, advance):
        super().__init__(reason)
        self.control = control
        self.advance = advance


class ComputeStop(RuntimeError):
    """The remaining allocation cannot cover another attempt."""


class ControllerReload(RuntimeError):
    """A verified release was requested at the next checkpoint boundary."""


class InvalidPendingAcceptance(RuntimeError):
    """A staged acceptance disagrees with its checkpoint or campaign."""


def record(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def controller_reload_requested(root: Path) -> bool:
    loaded = os.environ.get("SPARSIFY_CONTROLLER_GENERATION")
    if loaded is None:
        return False
    try:
        requested = (root / "controller-reload").read_text().strip()
    except OSError:
        return False
    return bool(requested and requested != loaded)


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
    return recovery_window_passes(holdout(run), step, max_loss, min_top1)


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
    recovery_min_steps: int | None = None,
    recovery_max_loss: float | None = None,
    recovery_min_top1: float | None = None,
    recovery_max_steps: int | None = None,
    recovery_window_trial: bool = False,
    recovery_schedule: dict | None = None,
    training_options: dict | None = None,
    before_launch: Callable[[], None] | None = None,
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
    if recovery_min_steps is not None:
        options.update(
            recovery_min_steps=recovery_min_steps,
            recovery_max_loss=recovery_max_loss,
            recovery_min_top1=recovery_min_top1,
        )
    if recovery_max_steps is not None:
        options["recovery_max_steps"] = recovery_max_steps
    if recovery_window_trial:
        options["recovery_window_trial"] = True
    if recovery_schedule is not None:
        options["recovery_schedule"] = recovery_schedule
    if before_launch is not None:
        options["before_launch"] = before_launch
    if training_options:
        options.update(training_options)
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
    # The production ratio comes from the study and the frozen cycle settings.
    values.pop("defrost_ratio", None)
    values.pop("max_rms_wdw", None)
    values.pop("rms_backfill_cap", None)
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
    past_milestone = False
    if values.get("adaptive_recovery") and state["cycle"] >= 3:
        window = [state]
        for offset in (1, 2):
            prior = root / f"cycle_{state['cycle'] - offset:03d}" / "accepted.json"
            if prior.is_file():
                window.append(json.loads(prior.read_text()))
        past_milestone = (
            state.get("compression", 0) >= 20
            and len(window) == 3
            and all(
                row.get("reason") == "base_accepted" and row.get("attempt") == 0
                for row in window[:2]
            )
        )
        if len(window) == 3 and all(
            row.get("cycle_compute_seconds", 0) > 0
            and row.get("net_removed") is not None
            for row in window
        ):
            measured_rate = (
                sum(row["net_removed"] for row in window)
                * 3600
                / sum(row["cycle_compute_seconds"] for row in window)
            )
    rate_calls_for_raise = (
        values.get("mode", "fixed") == "fixed"
        or past_milestone
        or (
            measured_rate is not None
            and required_rate is not None
            and measured_rate < required_rate
        )
    )
    if last_budget is None:
        reason = "initial_budget"
    elif (
        previous_operator_budget is not None
        and operator_budget != previous_operator_budget
    ):
        reason = "operator_override"
        streak = 0
    elif (
        streak >= (3 if values.get("recovery_profile") else 2)
        and last_budget < MAX_BUDGET and rate_calls_for_raise
    ):
        reason = (
            "raise_after_three_first_attempt_acceptances"
            if values.get("recovery_profile") else "raise_after_two_first_attempt_acceptances"
        )
        values["budget"] = min((1.25 if values.get("recovery_profile") else 1.5) * last_budget, MAX_BUDGET)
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
        **(
            {"review_rate_per_hour": measured_rate}
            if values.get("adaptive_recovery")
            else {}
        ),
    }
    return values


def recovery_horizon(root, work, state, source, step, values, attempt, budget, *, tested_steps=None):
    """Freeze a ceiling and the observations that selected it before starting a cut."""
    setting = values["dynamic_recovery"]
    maximum = setting["max_steps"]
    path = work / "recovery_plan.json"
    saved = json.loads(path.read_text()) if path.is_file() else None
    recipe = {
        key: values.get(key)
        for key in ("max_loss", "min_top1", "training_lr", "extension_lr", "extension_schedule")
    }
    if values.get("recovery_profile"):
        grace = RECOVERY_GRACE_V1
        if values.get("recovery_weight_average_every") and (saved is None or saved["recipe"].get("grace_policy") != RECOVERY_GRACE_V1):
            grace = RECOVERY_GRACE_AVERAGED
        if values.get("late_feature_final_check"):
            grace = RECOVERY_GRACE_LATE_FEATURE
        recipe.update(recovery_profile=values["recovery_profile"], cut_cadence=values.get("cut_cadence", 4),
                      grace_policy=grace)
    if "defrost_ratio" in values:
        recipe["defrost_ratio"] = values["defrost_ratio"]
    for key in ("defrost_restore_fraction", "defrost_return_step_divisor"):
        if key in values:
            recipe[key] = values[key]
    if "max_rms_wdw" in values:
        recipe["max_rms_wdw"] = values["max_rms_wdw"]
    if "rms_backfill_cap" in values:
        recipe["rms_backfill_cap"] = values["rms_backfill_cap"]
    if "bounded_grad_clip" in values:
        recipe["bounded_grad_clip"] = values["bounded_grad_clip"]
    if "bounded_label_smoothing" in values:
        recipe["bounded_label_smoothing"] = values["bounded_label_smoothing"]
    if "recovery_smoothing_switch" in values:
        recipe["recovery_smoothing_switch"] = values["recovery_smoothing_switch"]
    if "bounded_minimum_net" in values:
        recipe["bounded_minimum_net"] = values["bounded_minimum_net"]
    if "recovery_weight_average_every" in values:
        recipe["recovery_weight_average_every"] = values["recovery_weight_average_every"]
    if "moving_recovery_average_offset" in values:
        recipe["moving_recovery_average_offset"] = values["moving_recovery_average_offset"]
    if values.get("deterministic_recovery_holdout"):
        recipe["deterministic_recovery_holdout"] = True
    if "averaged_fixed_tail_blocks" in values:
        recipe["averaged_fixed_tail_blocks"] = values["averaged_fixed_tail_blocks"]
    if "averaged_recovery_lr" in values:
        recipe["averaged_recovery_lr"] = values["averaged_recovery_lr"]
    for key in ("averaged_recovery_margin_weight", "averaged_recovery_rank_temperature", "averaged_recovery_rank_from_start"):
        if key in values:
            recipe[key] = values[key]
    bounded_cut = values.get("bounded_cut", {})
    if "carry_ceiling" in bounded_cut:
        recipe["carry_ceiling"] = bounded_cut["carry_ceiling"]
    if "recovery_ceiling_updates" in values:
        recipe["recovery_ceiling_updates"] = values["recovery_ceiling_updates"]
    if "registered_recovery_stage" in values:
        recipe["registered_recovery_stage"] = values["registered_recovery_stage"]
    if "paired_holdout" in values:
        recipe["paired_holdout"] = values["paired_holdout"]
    if values.get("stop_infeasible_recovery"):
        recipe["stop_infeasible_recovery"] = True
    if "adaptive_cut_target" in values:
        recipe.update(adaptive_cut_target=values["adaptive_cut_target"], negative_budget=values["negative_budget"])
    identity = {
        "source": str(source.resolve()), "step": step, "attempt": attempt,
        "budget": budget, "recipe": recipe, "maximum_steps": maximum,
    }
    if setting.get("window_trial"):
        identity["window_trial_requested"] = True
    if tested_steps is not None:
        identity["tested_steps"] = tested_steps
    if saved is not None:
        ceilings = range(INITIAL_RECOVERY_CEILING, maximum + 1, RECOVERY_INTERVAL)
        if any(saved.get(key) != value for key, value in identity.items()) or saved.get("planned_steps") not in ceilings:
            raise RuntimeError(f"Recovery plan inputs differ at {path}")
        return saved

    cycle = state["cycle"] + 1
    history = []
    for number in range(max(1, cycle - 3), cycle + 1):
        previous = root / f"cycle_{number:03d}"
        prior_attempts = range(attempt if number == cycle else 3)
        paths = [previous / f"attempt_{i}/result.json" for i in prior_attempts]
        cursor_record = number == state["cycle"] and "recovery_horizon" in state
        if number < cycle and not cursor_record:
            paths.append(previous / "accepted.json")
        rows = [json.loads(item.read_text()) for item in paths if item.is_file()]
        if cursor_record:
            rows.append(state)
        for row in rows:
            horizon = row.get("recovery_horizon")
            if horizon is not None and (
                horizon["recipe"] == recipe and budget / 2 <= row["budget"] <= budget * 2
                and row["reason"] != "no_net_pruning"
                and horizon["status"] in ("passed", "ceiling", "trend_stop", "plateau")
            ):
                history.append({
                    "cycle": number, "attempt": horizon["attempt"], "budget": row["budget"],
                    "steps": horizon["steps"], "planned_steps": horizon["planned_steps"],
                    "status": horizon["status"], "censored": horizon["censored"],
                })
    recent = history[-3:]
    ceiling = INITIAL_RECOVERY_CEILING if not recent else min(recent[-1]["planned_steps"], maximum)
    comparable = [row for row in recent if row["planned_steps"] == ceiling]
    late = [row["censored"] or (row["status"] == "passed" and row["steps"] == ceiling) for row in comparable]
    early = [row["status"] == "passed" and row["steps"] <= ceiling - 2 * RECOVERY_INTERVAL for row in comparable]
    reason = "initial_ceiling" if not recent else "retained_ceiling"
    if sum(late) >= 2 and late[-1] and ceiling < maximum:
        ceiling += RECOVERY_INTERVAL
        reason = "two_late_or_censored_recoveries"
    elif sum(early) >= 2 and early[-1] and ceiling > INITIAL_RECOVERY_CEILING:
        ceiling -= RECOVERY_INTERVAL
        reason = "two_early_recoveries"
    if tested_steps is not None:
        ceiling, reason = tested_steps, "qualified_profile_study"
    plan = {**identity, "planned_steps": ceiling, "plan_reason": reason, "recent": recent}
    if setting.get("window_trial"):
        plan["window_trial"] = not (root / "recovery_window_trial.json").exists()
    record(path, plan)
    return plan


def terminal_recovery(run: Path, step: int) -> dict:
    path = run / "ckpt" / f"step_{step:08d}" / "meta.json"
    return json.loads(path.read_text())["tracker"][RECOVERY_DECISION]


def record_window_trial(root: Path, plan: dict, run: Path) -> None:
    """Consume the one campaign-wide trial only if it purchased an extra interval."""
    if not plan.get("window_trial") or not run.name.endswith("_ext"):
        return
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line]
    triggers = [row for row in rows if row["kind"] == RECOVERY_DECISION and row.get("window_trial")]
    if not triggers:
        return
    if len(triggers) != 1 or triggers[0]["offset"] != RECOVERY_LOOKAHEAD or triggers[0]["status"] != "continue":
        raise ValueError(f"Ambiguous window trial at {run}")
    rows_by_step = {row["step"]: row for row in rows if row["kind"] == "holdout"}
    followup = triggers[0]["step"] + RECOVERY_INTERVAL
    result = {
        "source": plan["source"], "run": str(run.resolve()), "trigger": triggers[0],
        "followup_step": followup, "followup_holdout": rows_by_step.get(followup),
        "passed_after_250": recovery_window_passes(
            rows_by_step, followup, plan["recipe"]["max_loss"], plan["recipe"]["min_top1"],
        ) if followup in rows_by_step else None,
    }
    path = root / "recovery_window_trial.json"
    if path.exists():
        if json.loads(path.read_text()) != result:
            raise RuntimeError(f"A different window trial is already recorded at {path}")
    else:
        record(path, result)


def reported_recovery_outcome(recipe: dict, outcome: dict, start: int, step: int) -> dict:
    if any(key in recipe for key in ("recovery_ceiling_updates", "moving_recovery_average_offset")):
        return {**outcome, "offset": step - start - 2000}
    return outcome


def recovery_summary(plan: dict, run: Path, step: int, reason: str) -> dict:
    summary = {**plan, "status": reason, "run": run.name, "step": step, "steps": 0, "censored": False}
    checkpoint = run / "ckpt" / f"step_{step:08d}"
    if checkpoint.is_dir():
        summary["checkpoint"] = str(checkpoint.resolve())
    if plan["recipe"].get("recovery_profile"):
        if reason.endswith("safety_stop"):
            summary.update(steps=max(0, step - plan["step"] - 2000), status="safety_stop")
        else:
            outcome = reported_recovery_outcome(plan["recipe"], terminal_recovery(run, step), plan["step"], step)
            summary.update(status=outcome["status"], steps=max(0, outcome["offset"]),
                           censored=outcome["censored"], outcome=outcome)
    elif run.name.endswith("_ext"):
        if reason == "extension_safety_stop":
            start = min(holdout(run, allow_past_stop=True))
            summary.update(steps=step - start, status="safety_stop")
        else:
            outcome = terminal_recovery(run, step)
            summary.update(status=outcome["status"], steps=outcome["offset"],
                           censored=outcome["censored"], outcome=outcome)
    return summary


def recovery_time(plan: dict) -> int:
    limit = RECOVERY_GRACE_LIMIT if plan["recipe"].get("recovery_profile") else plan["planned_steps"]
    extra_intervals = (limit - RECOVERY_LOOKAHEAD) // RECOVERY_INTERVAL
    return extra_intervals * RECOVERY_INTERVAL_SECONDS


def matches_reported_recovery(horizon: dict, run: Path, step: int) -> bool:
    outcome = terminal_recovery(run, step)
    if outcome == horizon["outcome"]:
        return True
    anchor = Path(horizon.get("source") or "").name.removeprefix("step_")
    return anchor.isdecimal() and reported_recovery_outcome(horizon["recipe"], outcome, int(anchor), step) == horizon["outcome"]


def pending_dynamic_acceptance(work: Path, state: dict, *, cutoff=None) -> dict | None:
    """Finish publishing a dynamic acceptance saved just before a launcher died."""
    path = work / "accepted.json"
    if not path.is_file():
        return None
    pending = json.loads(path.read_text())
    policy = pending.get("deadline_policy", {})
    sustained = policy.get("sustained", {})
    registered = "registration_sha256" in sustained
    progressive = "progressive" in policy
    if not progressive:
        from pruning_progressive import PROGRESSIVE_WORK

        if any((work / name / "progressive_plan.json").is_file() for name in PROGRESSIVE_WORK.values()):
            raise InvalidPendingAcceptance(f"Pending acceptance is missing its progressive pruning policy at {path}")
    if not registered and not progressive:
        for name in ("sustained_average_plan.json", "sustained_plan.json"):
            plan = work / name
            if plan.is_file() and json.loads(plan.read_bytes()).get("registration", {}).get("version") == 2:
                raise InvalidPendingAcceptance(f"Pending acceptance is missing its registered pruning policy at {path}")
    if "recovery_horizon" not in pending or "previous_checkpoint" not in pending:
        if registered or progressive:
            raise InvalidPendingAcceptance(f"Pending registered acceptance is missing recovery evidence at {path}")
        return None
    chosen = Path(pending["checkpoint"]).resolve()
    run, step = chosen.parents[1], pending["step"]
    horizon = pending["recovery_horizon"]
    if (
        pending["initial"] != state["initial"] or pending["cycle"] != state["cycle"] + 1
        or pending["previous_checkpoint"] != state["checkpoint"] or step <= state["step"]
        or complete_checkpoint(run, step) != chosen or horizon["checkpoint"] != str(chosen)
        or holdout(run)[step] != pending["holdout"] or compression(run, step) != pending["compression"]
        or not acceptable(run, step, horizon["recipe"]["max_loss"], horizon["recipe"]["min_top1"])
        or (horizon["status"] == "passed" and not matches_reported_recovery(horizon, run, step))
    ):
        raise InvalidPendingAcceptance(f"Pending acceptance differs from its checkpoint or current parent at {path}")
    if registered:
        from pruning_deadline import verify_registered_acceptance
        from pruning_sustained import committed_before

        if "reanchored_comparison_sha256" in sustained:
            recipe = sustained.get("reanchored_recipe", {})
            if any(key not in recipe or policy.get(key) != recipe[key] for key in ("dose", "cut_cadence", "defrost_ratio", "recovery_profile")):
                raise InvalidPendingAcceptance(f"Pending acceptance changed the verified reanchored recipe at {path}")
        total = json.loads((work / "bounded_settings.json").read_text())["prunable_weights"]
        live, net = pending["live_weights"], pending["net_removed"]
        if live != round(total / pending["compression"]):
            raise InvalidPendingAcceptance(f"Pending acceptance has a different registered net count at {path}")
        deadline = verify_registered_acceptance(work, state, sustained, chosen, step, total, live, net)
        if not committed_before(work, pending, deadline, cutoff=cutoff):
            return None
    if progressive:
        if policy["progressive"].get("tail") is True:
            from pruning_progressive_tail import verify_pending_tail as verify_pending
        else:
            from pruning_progressive import verify_pending

        if not verify_pending(work, state, pending, cutoff):
            return None
    return pending


def cleanup_cycle(root: Path, chosen: Path, milestone: Path | None) -> None:
    retained_roots = {chosen.parent}
    if milestone is not None:
        retained_roots.add(milestone.parent)
    for campaign in ("deadline_adaptive", "bounded_pruning"):
        rollback = root / campaign / "rollback/accepted.json"
        if rollback.is_file():
            retained_roots.add(Path(json.loads(rollback.read_text())["checkpoint"]).parent.resolve())
    for name in ("adam_rms.json", "adam_rms_backfill.json"):
        rms_decision = root / "recovery_profile_study" / name
        if not rms_decision.is_file():
            continue
        comparison = json.loads(rms_decision.read_text())
        if comparison["passed"]:
            retained_roots.add(Path(comparison["incumbent"]).parent.resolve())
    for pattern in ("fast_c*/ckpt", "fast_lr_c*/ckpt", "fast_defrost_c*/ckpt", "fast_rms_*/ckpt"):
        for checkpoint_root in root.glob(pattern):
            if checkpoint_root.resolve() not in retained_roots:
                shutil.rmtree(checkpoint_root)
    for payload in root.glob("cycle_*/grads/fresh.pt"):
        payload.unlink()
    for payload in root.glob("cycle_*/attempt_*/selection.json"):
        payload.unlink()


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
    horizon: dict | None = None,
    compute: ComputeBudget | None = None,
    attempt_seconds: float = 0,
) -> tuple[Path | None, int, Path, str]:
    if horizon is not None and values.get("recovery_profile") and moving_budget is not None:
        return recover_in_process(
            name, root, source, step, values, moving_budget, horizon,
            before_launch=lambda: check_launch(root, compute, attempt_seconds + recovery_time(horizon)),
        )
    end = step + 2000
    run = RUNS / name
    gate = {}
    if values.get("adaptive_recovery") and moving_budget is not None:
        gate = {
            "recovery_max_loss": values["max_loss"],
            "recovery_min_top1": values["min_top1"],
        }
    try:
        options = {}
        if attenuation:
            options["attenuation"] = True
        if moving_budget is not None:
            options["moving_budget"] = moving_budget
        if "training_lr" in values:
            options["lr"] = values["training_lr"]
        if gate:
            options.update(gate, recovery_min_steps=1750)
        if horizon is not None:
            options["before_launch"] = lambda: check_launch(root, compute, attempt_seconds + recovery_time(horizon))
        endpoint = train(name, root, source, selection, step, 2000, **options)
        if gate:
            end = int(endpoint.name.removeprefix("step_"))
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        if horizon is not None:
            end = max(holdout(run, allow_past_stop=True))
        return None, end, run, "base_safety_stop"

    base_ok = acceptable(run, end, values["max_loss"], values["min_top1"])
    extension = f"{name}_ext"
    extension_run = RUNS / extension
    extension_steps = horizon["planned_steps"] if horizon is not None else 1000
    extension_end = end + extension_steps
    extension_ckpt = extension_run / "ckpt" / f"step_{extension_end:08d}"
    if not base_ok or extension_ckpt.exists():
        try:
            lr = values.get("extension_lr")
            options = {"lr": lr} if lr is not None else {}
            if gate:
                options.update(gate, recovery_min_steps=500)
            if horizon is not None:
                options["recovery_max_steps"] = extension_steps
                if horizon.get("window_trial"):
                    options["recovery_window_trial"] = True
                options["before_launch"] = lambda: check_launch(
                    root, compute, extension_steps // RECOVERY_INTERVAL * RECOVERY_INTERVAL_SECONDS,
                )
            if "extension_schedule" in values:
                options["recovery_schedule"] = values["extension_schedule"]
            extended = train(extension, root, endpoint, None, end, extension_steps, **options)
            if gate:
                extension_end = int(extended.name.removeprefix("step_"))
        except RuntimeError as exc:
            if "safety stop recorded" not in str(exc):
                raise
            if base_ok:
                return endpoint, end, run, "base_accepted_after_extension_safety_stop"
            if horizon is not None:
                extension_end = max(holdout(extension_run, allow_past_stop=True))
                record_window_trial(root, horizon, extension_run)
            return None, extension_end, extension_run, "extension_safety_stop"

        if horizon is not None:
            record_window_trial(root, horizon, extension_run)

        if acceptable(
            extension_run, extension_end, values["max_loss"], values["min_top1"]
        ) and (
            not base_ok
            or holdout(extension_run)[extension_end]["loss"] < holdout(run)[end]["loss"]
        ):
            return extended, extension_end, extension_run, "extension_accepted"
        if horizon is not None and not base_ok:
            status = terminal_recovery(extension_run, extension_end)["status"]
            if status == "passed":
                raise RuntimeError(f"Recovery endpoint for {extension_run} failed its holdout gate")
            return None, extension_end, extension_run, f"extension_{status}"

    if base_ok:
        return endpoint, end, run, "base_accepted"
    return None, extension_end, extension_run, "holdout_floor"


def profile_lr(values: dict, start: int) -> tuple[float, tuple[int, float] | None]:
    switch = PROFILE_OFFSETS[values["recovery_profile"]]
    low = values["extension_lr"]
    return (values["training_lr"], (start + switch, low)) if switch else (low, None)


def recovery_smoothing_switch(values: dict, start: int) -> dict:
    switch = values.get("recovery_smoothing_switch")
    return {"label_smoothing_switch": {"step": start + switch["offset"], "value": switch["value"]}} if switch else {}


def recovery_resolution_switch(values: dict, start: int) -> dict:
    offset = values.get("recovery_full_resolution_offset")
    if offset is None:
        return {}
    if type(offset) is not int or offset <= 0 or values.get("bounded_train_img_size") is None:
        raise ValueError("Full-resolution recovery requires a positive offset and an initial training crop")
    return {"full_resolution_after": start + offset}


def bounded_recovery_minimum(cadence: int) -> int:
    interval, return_offset, _ = BOUNDED_SCHEDULE[cadence]
    last_return = (cadence - 1) * interval + return_offset
    first_recovery_eval = RECOVERY_INTERVAL * math.ceil(last_return / RECOVERY_INTERVAL) + RECOVERY_INTERVAL
    return max(1750, first_recovery_eval + 2 * RECOVERY_INTERVAL)


def recover_in_process(
    name, root, parent, anchor, values, budget, horizon, *, before_launch=None,
    checkpoint_offset=None, prefix=None, timeout=None, extend_reference=None,
):
    """Train through mask updates and the LR switch in one child with a continuous holdout history."""
    run = RUNS / name
    step = int(parent.name.removeprefix("step_"))
    ceiling = values.get("recovery_ceiling_updates")
    cadence = values.get("cut_cadence", 4)
    minimum = 1750
    if prefix is None and values.get("bounded_cut") and cadence in BOUNDED_SCHEDULE:
        minimum = bounded_recovery_minimum(cadence)
    delayed_average = values.get("moving_recovery_average_offset")
    if delayed_average is not None:
        if (type(delayed_average) is not int or not values.get("bounded_cut") or prefix is not None
                or values.get("recovery_weight_average_every") != RECOVERY_INTERVAL):
            raise ValueError("Delayed confirmation requires an averaged bounded moving cut")
        minimum = max(minimum, delayed_average + 3 * RECOVERY_INTERVAL)
        if ceiling is None:
            ceiling = 2000 + RECOVERY_GRACE_LIMIT
    grace_policy = horizon.get("recipe", {}).get("grace_policy", RECOVERY_GRACE_V1)
    grace_limit = RECOVERY_GRACE_LIMIT
    if grace_policy == RECOVERY_GRACE_LATE_FEATURE:
        if (ceiling is not None or prefix is not None or not values.get("bounded_cut")
                or values.get("averaged_fixed_tail_blocks") is None
                or values.get("recovery_weight_average_every") != RECOVERY_INTERVAL):
            raise ValueError("The final feature holdout requires an integrated bounded cut and averaged recovery")
        grace_limit = LATE_FEATURE_GRACE_LIMIT
    if ceiling is None:
        gate = RecoveryGate(
            minimum, values["max_loss"], values["min_top1"], horizon["planned_steps"], trend_offset=2000,
            grace_policy=grace_policy, grace_max_steps=grace_limit,
        )
        ceiling = 2000 + grace_limit
    else:
        paired = values.get("paired_holdout")
        earliest = max(2000, minimum)
        limit = 2000 + RECOVERY_GRACE_LIMIT
        if delayed_average is not None and paired:
            earliest = minimum
            limit += RECOVERY_INTERVAL
        if type(ceiling) is not int or not earliest <= ceiling <= limit or ceiling % RECOVERY_INTERVAL:
            raise ValueError("Fixed-control coverage must end at a scheduled recovery evaluation")
        gate = RecoveryGate(minimum, values["max_loss"], values["min_top1"], RECOVERY_LOOKAHEAD,
                            trend_offset=ceiling - RECOVERY_LOOKAHEAD,
                            stop_infeasible=values.get("stop_infeasible_recovery", False),
                            paired_holdout=paired)
    lr, step_lr = profile_lr(values, anchor)
    options = {
        "gate": gate, "step_lr": step_lr, "recovery_prefix": prefix, "checkpoint_offset": checkpoint_offset,
        "moving_cadence": cadence,
        "timeout": timeout,
        **recovery_smoothing_switch(values, anchor),
        **recovery_resolution_switch(values, anchor),
    }
    if "bounded_grad_clip" in values:
        options["grad_clip"] = values["bounded_grad_clip"]
    if "bounded_drop_rate" in values:
        options["model_drop_rate"] = values["bounded_drop_rate"]
    if "bounded_label_smoothing" in values:
        options["label_smoothing"] = values["bounded_label_smoothing"]
    if "bounded_train_img_size" in values:
        options["train_img_size"] = values["bounded_train_img_size"]
    if prefix is None and "defrost_ratio" in values:
        options["moving_defrost_ratio"] = values["defrost_ratio"]
    if prefix is None:
        for key in ("defrost_restore_fraction", "defrost_return_step_divisor"):
            if key in values:
                options[key] = values[key]
    if prefix is None and "adaptive_cut_target" in values:
        options.update(adaptive_cut_target=values["adaptive_cut_target"], moving_negative_budget=values["negative_budget"])
        if "bounded_cut" in values:
            options["bounded_cut"] = values["bounded_cut"]
            if "bounded_minimum_net" in values:
                options["bounded_minimum_net"] = values["bounded_minimum_net"]
            if "recovery_weight_average_every" in values:
                options["recovery_weight_average_every"] = values["recovery_weight_average_every"]
            if delayed_average is not None:
                options["moving_recovery_average_offset"] = delayed_average
            if "deterministic_recovery_holdout" in values:
                options["deterministic_recovery_holdout"] = values["deterministic_recovery_holdout"]
            if "averaged_recovery_lr" in values:
                averaged_lr = values["averaged_recovery_lr"]
                already_scheduled = values.get("continuous_stage_balanced_recovery") and step_lr is not None and averaged_lr == step_lr[1]
                if not already_scheduled:
                    options["averaged_recovery_lr"] = averaged_lr
            for key in ("averaged_recovery_margin_weight", "averaged_recovery_rank_temperature", "averaged_recovery_rank_from_start",
                        "averaged_fixed_tail_blocks"):
                if key in values:
                    options[key] = values[key]
    if prefix is None and "max_rms_wdw" in values:
        options["max_rms_wdw"] = values["max_rms_wdw"]
        if "rms_backfill_cap" in values:
            options["rms_backfill_cap"] = values["rms_backfill_cap"]

    def train_phase(**stage_options):
        return train(
            name, root, parent, None, step, anchor + ceiling - step,
            moving_budget=None if prefix else values.get("bounded_budget_per_cut", budget * 4 / cadence), lr=lr,
            before_launch=before_launch, training_options={**options, **stage_options},
        )

    stage = values.get("registered_recovery_stage")
    if (stage is None) != (extend_reference is None):
        raise ValueError("A staged candidate requires its registered reference continuation")
    try:
        if stage is None:
            checkpoint = train_phase()
        else:
            config = run / "config.json"
            saved_training = json.loads(config.read_text())["train"] if config.is_file() else None
            original = gate.paired_holdout
            if original is None or original[-1]["step"] != stage:
                raise ValueError("Staged training lacks the registered paired holdout prefix")

            def full_gate(paired):
                if paired[:len(original)] != original:
                    raise ValueError("Reference continuation changed the candidate's original paired holdouts")
                continued = replace(gate, paired_holdout=paired)
                require_paired_coverage(continued, anchor, anchor + ceiling)
                return continued

            saved_gate = (saved_training or {}).get("recovery") or {}
            continuous = saved_training is not None and saved_training.get("staged_endpoint") is None
            paired = extend_reference(existing_only=True) if saved_training is None or continuous else None
            if continuous and (paired is None or saved_gate.get("paired_holdout") != paired):
                raise ValueError("The continuous candidate's completed reference changed on resume")
            if paired is not None:
                checkpoint = train_phase(gate=full_gate(paired))
            else:
                # The config is updated before the tail worker loads the saved stage.
                resuming_tail = len(saved_gate.get("paired_holdout") or ()) > len(original)
                if not resuming_tail:
                    checkpoint = train_phase(staged_endpoint=stage, stop_at_stage=True)
                    if checkpoint.name == f"step_{stage:08d}":
                        tracker = json.loads((checkpoint / "meta.json").read_text()).get("tracker") or {}
                        resuming_tail = RECOVERY_DECISION not in tracker
                if resuming_tail:
                    checkpoint = train_phase(staged_endpoint=stage, stop_at_stage=False, gate=full_gate(extend_reference()))
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        return None, max(holdout(run, allow_past_stop=True)), run, "integrated_safety_stop"
    end = int(checkpoint.name.removeprefix("step_"))
    status = terminal_recovery(run, end)["status"]
    if status != "passed":
        return None, end, run, f"integrated_{status}"
    if not acceptable(run, end, values["max_loss"], values["min_top1"]):
        raise ValueError(f"Integrated recovery lacks passing quality: {checkpoint}")
    return checkpoint, end, run, "base_accepted" if end <= anchor + 2000 else "extension_accepted"


def check_time(compute: ComputeBudget | None, attempt_seconds: float) -> float | None:
    if compute is None:
        return None
    remaining = compute.checkpoint()
    if getattr(compute, "deadline", None) is not None:
        if remaining <= CHECKPOINT_GRACE_SECONDS:
            raise ComputeStop("The calendar allocation has reached its final checkpoint window")
        return remaining
    if remaining <= attempt_seconds:
        raise ComputeStop(
            f"{remaining / 3600:.2f} GPU hours remain, "
            f"below the {attempt_seconds / 3600:.2f} hour attempt allowance"
        )
    return remaining


def check_launch(root: Path, compute: ComputeBudget | None, seconds: float) -> None:
    remaining = check_time(compute, seconds)
    if remaining is not None:
        review_progress(root, compute, remaining)
    check_resources(root)


def review_progress(root: Path, compute: ComputeBudget, remaining: float) -> dict | None:
    settings = root / "settings.json"
    cursor_path = root / "accepted.json"
    if not settings.is_file() or not cursor_path.is_file():
        return None
    config = json.loads(settings.read_text())
    cursor = json.loads(cursor_path.read_text())
    total = config.get("prunable_weights")
    if not config.get("recovery_profile") or not total or not cursor.get("compression"):
        return None
    live = round(total / cursor["compression"])
    path = root / "throughput_review.json"
    occupied = occupied_at(compute, remaining)
    deadline = getattr(compute, "deadline", None)
    calendar = deadline is not None
    clock = "sampled_at" if calendar else "occupied_seconds"
    sampled = deadline - remaining if calendar else occupied
    required = max(0, live - total // 20) * 3600 / remaining if remaining else None
    previous = json.loads(path.read_text()) if path.is_file() else None
    if previous is not None and ("sampled_at" in previous) != calendar:
        # A legacy occupied-time sample has no timestamp for a calendar interval.
        previous = None
    rate = None
    if previous is not None:
        elapsed = sampled - previous[clock]
        if elapsed < 7200:
            return {**previous, "required_per_hour": required}
        rate = (previous["live_weights"] - live) * 3600 / elapsed
    result = {
        "occupied_seconds": occupied, "live_weights": live, "cycle": cursor["cycle"],
        "net_per_hour": rate, "required_per_hour": required,
    }
    if calendar:
        result[clock] = sampled
    journal = root / "throughput_reviews"
    journal.mkdir(exist_ok=True)
    name = f"calendar-{int(sampled)}.json" if calendar else f"{int(occupied):09d}.json"
    record(journal / name, result)
    record(path, result)
    if rate is not None and result["required_per_hour"] is not None:
        hour = "calendar hour" if calendar else "occupied hour"
        print(f"Throughput review: {rate:,.0f} accepted weights per {hour} from cycle {previous['cycle']} "
              f"to {cursor['cycle']}; 20x requires {result['required_per_hour']:,.0f}/h", flush=True)
    return result


def replay_legacy_extension(
    root, work, state, values, rejected, attempt, compute, attempt_seconds
):
    """On a policy upgrade, replay one eligible saved cut's recovery before cutting again."""
    decision = work / "window_review.json"
    previous = json.loads(decision.read_text()) if decision.is_file() else {}
    if previous and (previous["attempt"] != attempt or previous.get("passed") is False):
        return None
    name = f"fast_c{state['cycle'] + 1:03d}_a{attempt}{values.get('name_suffix', '')}"
    if rejected["reason"] != "holdout_floor" or rejected["run"] != f"{name}_ext":
        return None
    start = state["step"] + 2000
    base_run, old_extension = root / name, root / rejected["run"]
    if not (base_run / "ckpt" / f"step_{start:08d}").is_dir():
        return None
    parent = complete_checkpoint(base_run, start)
    budget = rejected["budget"]
    validate_training_inputs(
        base_run,
        {
            "init.ckpt": state["checkpoint"],
            "prune.enabled": True,
            "defrost.enabled": True,
            "prune.budget_pos": budget,
            "init.selection": None,
            "train.steps": 2000,
        },
    )
    inputs = {
        "init.ckpt": str(parent),
        "prune.enabled": False,
        "defrost.enabled": False,
        "init.selection": None,
        "train.steps": 1000,
    }
    if "extension_lr" in values:
        inputs["optim.lr"] = values["extension_lr"]
    validate_training_inputs(old_extension, inputs)
    limits = (values["max_loss"], values["min_top1"])
    if not any(
        acceptable(old_extension, start + delta, *limits) for delta in (500, 750)
    ):
        return None
    record(
        decision,
        {"attempt": attempt, "budget": budget, "source": str(parent), "passed": None},
    )
    check_time(compute, attempt_seconds)
    check_resources(root)
    label = name + "_window"
    try:
        chosen = train(
            label,
            root,
            parent,
            None,
            start,
            1000,
            lr=values.get("extension_lr"),
            recovery_min_steps=500,
            recovery_max_loss=limits[0],
            recovery_min_top1=limits[1],
        )
    except RuntimeError as exc:
        if "safety stop recorded" not in str(exc):
            raise
        record(
            decision,
            {
                "attempt": attempt,
                "budget": budget,
                "passed": False,
                "reason": "safety_stop",
            },
        )
        return None
    end = int(chosen.name.removeprefix("step_"))
    run = root / label
    ratio = compression(run, end)
    passed = (
        acceptable(run, end, *limits)
        and ratio == compression(base_run, start)
        and ratio > state["compression"]
    )
    record(
        decision,
        {
            "attempt": attempt,
            "budget": budget,
            "source": str(parent),
            "checkpoint": str(chosen),
            "passed": passed,
            "step": end,
        },
    )
    return (chosen, end, run, "legacy_extension_recovered") if passed else None


def reanchor(root, work, name, state, values, compute, attempt_seconds):
    """Qualify rescue cuts against matched training from an unchanged-mask parent."""

    dynamic = values.get("dynamic_recovery") is not None

    def fixed_mask(label, source, start, steps, lr, schedule=None, **options):
        try:
            if schedule is not None:
                options["recovery_schedule"] = schedule
            if dynamic:
                options["before_launch"] = lambda: check_launch(root, compute, attempt_seconds)
            else:
                check_launch(root, compute, attempt_seconds)
            return train(label, root, source, None, start, steps, lr=lr, **options)
        except RuntimeError as exc:
            if "safety stop recorded" not in str(exc):
                raise
            raise QualityStop(
                f"Unchanged-mask branch {label} triggered a safety stop"
            ) from exc

    unattended = values.get("unattended_quality_recovery") is True
    retry_path = work / "retry.json"
    if unattended and retry_path.is_file():
        return retry_reanchor(root, work, name, state, values, compute, attempt_seconds, fixed_mask)
    try:
        parent, step = reanchor_control(work, name, state, values, fixed_mask)
        result = qualify_reanchor_cut(root, work, name, state, values, compute, attempt_seconds, fixed_mask, parent, step)
        return result, work
    except RejectedCut as rejection:
        if not unattended:
            raise
        save_retry(work, state, values, 1, rejection)
    return retry_reanchor(root, work, name, state, values, compute, attempt_seconds, fixed_mask)


def reanchor_control(work, name, state, values, fixed_mask):
    source, start = Path(state["checkpoint"]), state["step"]
    control_name = f"{name}_control"
    control_run = RUNS / control_name
    if values.get("recovery_profile"):
        lr, step_lr = profile_lr(values, start)
        parent = fixed_mask(control_name, source, start, 2000, lr, training_options={"step_lr": step_lr})
    else:
        parent = fixed_mask(control_name, source, start, 2000, values.get("training_lr"))
    end = start + 2000
    same_density = compression(control_run, end) == state["compression"]
    control_ok = acceptable(control_run, end, values["max_loss"], values["min_top1"])
    record(
        work / "control.json",
        {
            "source": str(source),
            "checkpoint": str(parent),
            "same_density": same_density,
            "passed": control_ok,
            "holdout": holdout(control_run)[end],
        },
    )
    extension_request = work / "control_extension_request.json"
    if not same_density or (
        not control_ok and (
            not values.get("dynamic_recovery") or "extension_lr" not in values
            or not (extension_request.is_file() or values.get("unattended_quality_recovery"))
        )
    ):
        raise QualityStop("Unchanged-mask control failed its density or quality check")
    if not control_ok:
        extension_steps = 1250
        expected = {
            "source": state["checkpoint"],
            "control_checkpoint": str(parent),
            "max_steps": extension_steps,
        }
        if not extension_request.is_file() and values.get("unattended_quality_recovery"):
            record(extension_request, expected)
        try:
            request = json.loads(extension_request.read_text())
        except json.JSONDecodeError as exc:
            raise QualityStop(f"Invalid control extension request at {extension_request}") from exc
        if request != expected or type(request["max_steps"]) is not int:
            raise QualityStop(f"Control extension request differs from current inputs at {extension_request}")
        try:
            validate_training_inputs(control_run, {
                "init.ckpt": state["checkpoint"],
                "init.selection": None,
                "init.damage": None,
                "init.selection_offsets": None,
                "prune.enabled": False,
                "defrost.enabled": False,
            })
        except RuntimeError as exc:
            raise QualityStop(f"Control extension is ineligible: {exc}") from exc

        extension_name = f"{control_name}_ext"
        extension_run = RUNS / extension_name
        extension_result = work / "control_extension.json"
        try:
            parent = fixed_mask(
                extension_name, parent, end, extension_steps, values["extension_lr"],
                recovery_min_steps=500, recovery_max_loss=values["max_loss"],
                recovery_min_top1=values["min_top1"], recovery_max_steps=extension_steps,
            )
        except QualityStop:
            rows = holdout(extension_run, allow_past_stop=True)
            stop_step = max(rows, default=end)
            record(extension_result, {
                **expected, "run": extension_name, "step": stop_step, "passed": False,
                "reason": "safety_stop", "holdout": rows.get(stop_step),
            })
            raise
        end = int(parent.name.removeprefix("step_"))
        same_density = compression(extension_run, end) == state["compression"]
        control_ok = acceptable(extension_run, end, values["max_loss"], values["min_top1"])
        record(extension_result, {
            **expected, "run": extension_name, "step": end, "checkpoint": str(parent),
            "same_density": same_density, "passed": same_density and control_ok,
            "holdout": holdout(extension_run)[end],
        })
        if not same_density:
            raise QualityStop("Unchanged-mask control extension failed its density or quality check")
        if not control_ok:
            raise RejectedCut("Unchanged-mask control extension failed its density or quality check", parent, advance=True)
    return parent, end


def qualify_reanchor_cut(root, work, name, state, values, compute, attempt_seconds, fixed_mask, parent, anchor_step):
    budget = min(values["budget"], state.get("budget", values["budget"]))
    horizon = None
    options = {}
    if values.get("dynamic_recovery"):
        attempt = work / "attempt_3"
        attempt.mkdir(exist_ok=True)
        horizon = recovery_horizon(root, attempt, state, parent, anchor_step, values, 3, budget)
        options.update(horizon=horizon, compute=compute, attempt_seconds=attempt_seconds)
    else:
        check_launch(root, compute, attempt_seconds)
    chosen, end, run, reason = recover(
        name, root, parent, None, anchor_step, values, moving_budget=budget, **options
    )
    outcome = recovery_summary(horizon, run, end, reason) if horizon is not None else None
    outcome_field = {"recovery_horizon": outcome} if outcome is not None else {}
    if chosen is not None and compression(run, end) <= state["compression"]:
        chosen, reason = None, "no_net_pruning"
    if chosen is None:
        record(
            work / "reanchor.json",
            {"budget": budget, "reason": reason, "passed": False, **outcome_field},
        )
        raise RejectedCut(
            "One cut from the recovered parent missed quality or net compression", parent, advance=True
        )
    reference = f"{name}_paired"
    if values.get("recovery_profile"):
        lr, step_lr = profile_lr(values, anchor_step)
        control = fixed_mask(reference, parent, anchor_step, end - anchor_step, lr,
                             training_options={"step_lr": step_lr})
    else:
        base_steps = min(end - anchor_step, 2000)
        base = fixed_mask(reference, parent, anchor_step, base_steps, values.get("training_lr"))
        control = base
        if end > anchor_step + base_steps:
            reference += "_ext"
            control = fixed_mask(
                reference, base, anchor_step + base_steps, end - anchor_step - base_steps,
                values.get("extension_lr"), values.get("extension_schedule"),
            )
    reference_rows, cut_rows = holdout(RUNS / reference), holdout(run)
    steps = range(end - 500, end + 1, 250)
    if values.get("unattended_quality_recovery"):
        if verify_control_anchor(root, state, control) != end:
            raise ValueError(f"Paired branches reached different steps at {work}")
        for rows in (reference_rows, cut_rows):
            if any(s not in rows or not all(math.isfinite(rows[s][key]) for key in ("loss", "top1")) for s in steps):
                raise ValueError(f"Missing or nonfinite paired comparison at {work}")
    paired = all(
        s in reference_rows
        and s in cut_rows
        and recovered(cut_rows[s], reference_rows[s])
        for s in steps
    )
    record(
        work / "reanchor.json",
        {
            "budget": budget,
            "reason": reason,
            "passed": paired,
            "reference": reference,
            "step": end,
            "cut_run": run.name,
            **outcome_field,
        },
    )
    if not paired:
        raise RejectedCut("The reanchored cut missed the three paired control checks", control, advance=False)
    return chosen, end, run, f"reanchor_{reason}", budget


def unattended_recovery_enabled(settings):
    enabled = settings.get("unattended_quality_recovery", False)
    if type(enabled) is not bool or enabled and (
        settings.get("mode") != "moving" or not settings.get("adaptive_recovery")
        or not settings.get("dynamic_recovery") or not settings.get("extension_lr")
    ):
        raise ValueError("Unattended quality recovery requires moving cuts and bounded fixed-mask recovery")
    return enabled


def save_retry(work, state, values, number, rejection):
    """Publish the next trajectory before retiring any superseded checkpoints."""
    plan = {
        "round": number, "accepted": state["checkpoint"], "control": str(rejection.control.resolve()),
        "advance": rejection.advance, "reason": str(rejection),
        "budget": min(values["budget"], state.get("budget", values["budget"])) / 2,
    }
    directory = work / f"retry_{number:03d}"
    directory.mkdir(exist_ok=True)
    path = directory / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError(f"Conflicting retry plan at {path}")
    record(path, plan)
    record(work / "retry.json", plan)
    print(f"Retry {number} after {rejection}. Control {plan['control']}, cut budget {plan['budget']:g}", flush=True)


def verify_control_anchor(root, state, checkpoint):
    """Verify the complete tip and its fixed-mask lineage back to the accepted model."""
    accepted = Path(state["checkpoint"]).resolve()
    tip = checkpoint.resolve()
    step = int(tip.name.removeprefix("step_"))
    if step <= state["step"] or complete_checkpoint(tip.parents[1], step) != tip:
        raise ValueError(f"Invalid retry checkpoint at {tip}")
    if not same_checkpoint_masks(accepted, tip):
        raise ValueError(f"Retry control changed the accepted mask at {tip}")
    current, current_step = tip, step
    while current != accepted:
        run = current.parents[1]
        if run.parent != root.resolve() or current.parent.name != "ckpt":
            raise ValueError(f"Retry control falls outside the campaign at {current}")
        validate_training_inputs(run, {
            "prune.enabled": False, "defrost.enabled": False,
            "init.damage": None, "init.selection": None, "init.selection_offsets": None,
            "init.attenuation_steps": None, "init.exchange_reserve": None,
        })
        cfg = json.loads((run / "config.json").read_text())
        current = Path(cfg["init"]["ckpt"]).resolve()
        parent_step = state["step"] if current == accepted else int(current.name.removeprefix("step_"))
        if not state["step"] <= parent_step < current_step:
            raise ValueError(f"Retry control has an invalid training step at {current}")
        current_step = parent_step
    return step


def retry_reanchor(root, work, name, state, values, compute, attempt_seconds, fixed_mask):
    while True:
        plan = json.loads((work / "retry.json").read_text())
        number = plan["round"]
        if type(number) is not int or number < 1:
            raise ValueError(f"Invalid retry round at {work}")
        directory = work / f"retry_{number:03d}"
        if (plan["accepted"] != state["checkpoint"]
            or json.loads((directory / "plan.json").read_text()) != plan
            or plan["budget"] != min(values["budget"], state.get("budget", values["budget"])) / 2):
            raise ValueError(f"Retry plan differs from the accepted cycle at {directory}")
        parent = Path(plan["control"])
        step = verify_control_anchor(root, state, parent)
        # Keep the input of the current round, its outputs and the accepted cursor.
        # Completed rounds retain all metrics and plans for audit.
        for old in root.glob(f"{name}_r*/ckpt"):
            index, _, phase = old.parent.name.removeprefix(f"{name}_r").partition("_")
            if (index.isdecimal() and int(index) < number and phase in ("", "ext", "paired", "paired_ext", "refresh")
                and old != parent.parent and not old.is_symlink() and not old.parent.is_symlink()):
                shutil.rmtree(old)
        label = f"{name}_r{number:03d}"
        if plan["advance"] or not acceptable(parent.parents[1], step, values["max_loss"], values["min_top1"]):
            parent = fixed_mask(
                label + "_refresh", parent, step, 1250, values["extension_lr"],
                recovery_min_steps=500, recovery_max_loss=values["max_loss"],
                recovery_min_top1=values["min_top1"], recovery_max_steps=1250,
            )
            step = verify_control_anchor(root, state, parent)
            if not acceptable(parent.parents[1], step, values["max_loss"], values["min_top1"]):
                save_retry(work, state, values, number + 1, RejectedCut(
                    "The unchanged mask needs further recovery on later training data", parent, advance=True,
                ))
                continue
        try:
            result = qualify_reanchor_cut(
                root, directory, label, state, {**values, "budget": plan["budget"]},
                compute, attempt_seconds, fixed_mask, parent, step,
            )
        except RejectedCut as rejection:
            save_retry(work, state, values, number + 1, rejection)
            continue
        return result, directory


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
        if controller_reload_requested(root):
            raise ControllerReload(f"Reloading the controller at accepted cycle {state['cycle']}")
        source = Path(state["checkpoint"])
        step = state["step"]
        work = root / f"cycle_{cycle:03d}"
        work.mkdir(exist_ok=True)
        pending = pending_dynamic_acceptance(work, state)
        if pending is not None:
            record(cursor, pending)
            if milestone is None:
                milestone = twentyfold_checkpoint(root, pending)
            if "progressive" in pending.get("deadline_policy", {}):
                from pruning_progressive import cleanup_progressive

                cleanup_progressive(root, pending, milestone)
            else:
                cleanup_cycle(root, Path(pending["checkpoint"]), milestone)
            state = pending
            continue
        effective = work / "settings.json"
        frozen = json.loads((effective if effective.exists() else settings).read_text())
        global_settings = json.loads(settings.read_text()) if effective.exists() else frozen
        if global_settings.get("progressive_pruning"):
            from pruning_progressive import (
                PROGRESSIVE_WORK,
                cleanup_progressive,
                run_cycle,
            )

            prog = global_settings["progressive_pruning"]
            directory = PROGRESSIVE_WORK[prog.get("version", 1)]
            uses_warm_headroom = prog.get("version", 1) >= 3 and state["cycle"] == prog["initial_cycle"]
            if (not uses_warm_headroom and "progressive" in state.get("deadline_policy", {})
                    and not (work / directory / "progressive_plan.json").exists()):
                # Resume rotation if the launcher stopped just after publishing the last cursor.
                cleanup_progressive(root, state, milestone)
            state = run_cycle(root, work, state, global_settings, compute)
            record(cursor, state)
            if milestone is None:
                milestone = twentyfold_checkpoint(root, state)
            cleanup_progressive(root, state, milestone)
            continue
        bounded = ((work / "bounded_plan.json").is_file() or global_settings.get("bounded_pruning") is True
                   or (root / "bounded_pruning/rollback/accepted.json").is_file())
        if bounded or (work / "deadline_plan.json").is_file() or (not effective.exists() and frozen.get("deadline_adaptive") is True):
            if bounded:
                from pruning_bounded import run_cycle
            else:
                from pruning_deadline import run_cycle

            state = run_cycle(root, work, state, global_settings if bounded else frozen, compute)
            record(cursor, state)
            if milestone is None:
                milestone = twentyfold_checkpoint(root, state)
            cleanup_cycle(root, Path(state["checkpoint"]), milestone)
            continue
        values = effective_settings(root, work, state)
        clock = work / "compute_start.json"
        if compute is not None and values.get("recovery_profile") and not clock.exists():
            record(clock, meter_stamp(compute, compute.checkpoint()))
        study_candidate = None
        defrost_comparison = values.get("defrost_comparison", False)
        rms_comparison = values.get("adam_rms_comparison", False)
        backfill_comparison = values.get("adam_rms_backfill_comparison", False)
        if type(backfill_comparison) is not bool or (backfill_comparison and not rms_comparison):
            raise ValueError("The RMS backfill comparison requires the primary RMS comparison")
        rms_decision = root / "recovery_profile_study" / "adam_rms.json"
        if type(rms_comparison) is not bool or rms_comparison and (
            compute is None or values.get("mode") != "moving" or not values.get("recovery_profile")
            or not values.get("dynamic_recovery") or not values.get("prunable_weights")
        ):
            raise ValueError("Adam RMS comparison requires a metered moving-mask campaign with integrated recovery")
        if type(defrost_comparison) is not bool or defrost_comparison and (
            compute is None or values.get("mode") != "moving" or not values.get("recovery_profile")
            or not values.get("adaptive_recovery") or not values.get("dynamic_recovery")
            or not values.get("prunable_weights")
        ):
            raise ValueError("Defrost comparison requires moving-mask profile recovery and the weekly ledger")
        if not effective.exists() and (values.get("recovery_comparison") or defrost_comparison):
            if compute is None:
                raise ValueError("Recovery comparison requires the weekly compute ledger")
            from pruning_profile_study import defrost_recipe, study

            if values.get("recovery_comparison"):
                lr_study = study(root, state, values, compute)
                profile_result = lr_study["winner"]
                if profile_result is not None:
                    values["recovery_profile"] = profile_result["profile"]
                    if lr_study["parent"] == state["checkpoint"]:
                        study_candidate = profile_result
                        values["budget"] = PROFILE_BUDGET
                review = review_progress(root, compute, compute.checkpoint())
                if (root / "recovery_profile_study" / "cadence.json").is_file() or (
                    review and review["cycle"] > lr_study["cycle"]
                    and review["net_per_hour"] is not None
                    and (review["required_per_hour"] or 0) > 0
                    and review["net_per_hour"] < review["required_per_hour"]
                ):
                    cadence_study = study(root, state, values, compute, cadence=True)
                    cadence = cadence_study["winner"]
                    if cadence:
                        values["cut_cadence"] = cadence["cut_cadence"]
                        if cadence_study["parent"] == state["checkpoint"]:
                            study_candidate = cadence
                            values["budget"] = PROFILE_BUDGET
            if (
                defrost_comparison and study_candidate is None and values.get("cut_cadence") == 8
                and state.get("compression") and state.get("budget")
            ):
                defrost_study = study(root, state, values, compute, defrost=True)
                if defrost_study["recipe"] == defrost_recipe(values):
                    winner = defrost_study["winner"]
                    if winner is not None:
                        values["defrost_ratio"] = winner["defrost_ratio"]
                    if defrost_study["parent"] == state["checkpoint"]:
                        study_candidate = winner or next((
                            item for item in defrost_study["candidates"]
                            if item["defrost_ratio"] == 0.5 and item["checkpoint"]
                        ), None)
                        if study_candidate is not None:
                            values["budget"] = study_candidate["budget"]
            if study_candidate is not None:
                study_candidate = {**study_candidate, "parent": state["checkpoint"]}
                record(work / "qualified_profile.json", study_candidate)
        elif (work / "qualified_profile.json").is_file():
            study_candidate = json.loads((work / "qualified_profile.json").read_text())
        if rms_comparison and not effective.exists() and rms_decision.is_file():
            from pruning_profile_study import rms_recipe

            comparison = json.loads(rms_decision.read_text())
            if comparison["passed"] and comparison["recipe"] == rms_recipe(values):
                values["max_rms_wdw"] = comparison["max_rms_wdw"]
                fill_path = rms_decision.with_name("adam_rms_backfill.json")
                if backfill_comparison and fill_path.is_file():
                    fill = json.loads(fill_path.read_text())
                    if (fill["passed"] and fill["recipe"] == comparison["recipe"]
                            and fill["max_rms_wdw"] == values["max_rms_wdw"]):
                        values["rms_backfill_cap"] = fill["rms_backfill_cap"]
        mode = values.get("mode", "fixed")
        dynamic = values.get("dynamic_recovery")
        profile = values.get("recovery_profile")
        schedule = values.get("extension_schedule")
        if (
            mode not in ("fixed", "moving", "attenuation")
            or (profile is not None and (
                not isinstance(profile, str) or profile not in PROFILE_OFFSETS
                or not isinstance(dynamic, dict) or dynamic.get("max_steps") != RECOVERY_GRACE_LIMIT
                or schedule is not None
                or not 0 < values.get("extension_lr", 0) <= values.get("training_lr", 0)
                or values.get("cut_cadence", 4) not in (4, 8)
            ))
            or type(values.get("adaptive_recovery", False)) is not bool
            or (values.get("adaptive_recovery") and mode != "moving")
            or ("defrost_ratio" in values and (
                profile is None or mode != "moving" or type(values["defrost_ratio"]) not in (int, float)
                or not 0 < values["defrost_ratio"] <= 1
            ))
            or (dynamic is not None and (
                not values.get("adaptive_recovery") or not isinstance(dynamic, dict)
                or not {"max_steps"} <= set(dynamic) <= {"max_steps", "window_trial"}
                or type(dynamic.get("window_trial", False)) is not bool
                or type(dynamic["max_steps"]) is not int
                or not INITIAL_RECOVERY_CEILING <= dynamic["max_steps"] <= MAX_RECOVERY_CEILING
                or dynamic["max_steps"] % RECOVERY_INTERVAL
            ))
            or (schedule is not None and (
                not values.get("adaptive_recovery") or "extension_lr" not in values
                or not isinstance(schedule, dict) or set(schedule) != {"decay_steps", "min_lr_ratio"}
                or type(schedule["decay_steps"]) is not int or schedule["decay_steps"] <= 0
                or type(schedule["min_lr_ratio"]) not in (int, float) or not 0 < schedule["min_lr_ratio"] <= 1
            ))
            or (mode != "moving" and values["images"] not in (100000, 400000))
            or not 0 < values["budget"] <= MAX_BUDGET
            or (mode != "moving" and values["max_count"] < 1)
            or not 0 < values["max_loss"] < 0.70
            or not 0.82 < values["min_top1"] <= 1
            or any(
                key in values and (not math.isfinite(values[key]) or values[key] <= 0)
                for key in ("training_lr", "extension_lr")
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
        budgets = (values["budget"], retry_budget)
        if not profile:
            budgets += (retry_budget / 2,)
        elif compute is not None:
            review = review_progress(root, compute, compute.checkpoint())
            if review and review["cycle"] == state["cycle"] and review["net_per_hour"] == 0:
                # One cut may be in flight already. Use the unchanged mask to
                # isolate stalled recovery before spending on another smaller cut.
                diagnosis = work / "stall_diagnosis.json"
                if not diagnosis.exists():
                    record(diagnosis, review)
                budgets = budgets[:1]
        gradient = None
        outcome = None
        retry_round = None
        for attempt, budget in enumerate(budgets):
            attempt_work = work / f"attempt_{attempt}"
            attempt_work.mkdir(exist_ok=True)
            if attempt == 0 and study_candidate:
                chosen = Path(study_candidate["checkpoint"]).resolve()
                end = study_candidate["step"]
                run = chosen.parents[1]
                if (
                    budget != study_candidate.get("budget", PROFILE_BUDGET) or study_candidate["profile"] != profile
                    or study_candidate["parent"] != state["checkpoint"]
                    or study_candidate["cut_cadence"] != values.get("cut_cadence", 4)
                    or study_candidate.get("defrost_ratio", 0.5) != values.get("defrost_ratio", 0.5)
                    or not run.is_relative_to(root.resolve())
                    or complete_checkpoint(run, end) != chosen
                    or compression(run, end) <= state["compression"]
                    or not acceptable(run, end, values["max_loss"], values["min_top1"])
                ):
                    raise ValueError(f"Qualified profile checkpoint differs at {chosen}")
                reason = "defrost_study_accepted" if "defrost_ratio" in study_candidate else "profile_study_accepted"
                horizon = recovery_horizon(
                    root, attempt_work, state, source, step, values, attempt, budget, tested_steps=1250,
                )
                outcome = recovery_summary(horizon, run, end, reason)
                break
            decision = attempt_work / "result.json"
            if decision.exists():
                rejected = json.loads(decision.read_text())
                if rejected["budget"] != budget:
                    raise RuntimeError(
                        f"Recorded rejection budget differs at {attempt_work}"
                    )
                if (
                    mode == "moving"
                    and not values.get("adaptive_recovery")
                    and json.loads(settings.read_text()).get("adaptive_recovery")
                    is True
                ):
                    replay = replay_legacy_extension(
                        root,
                        work,
                        state,
                        values,
                        rejected,
                        attempt,
                        compute,
                        attempt_seconds,
                    )
                    if replay is not None:
                        chosen, end, run, reason = replay
                        break
                continue
            horizon = None
            options = {}
            if dynamic is not None:
                horizon = recovery_horizon(root, attempt_work, state, source, step, values, attempt, budget)
                options.update(horizon=horizon, compute=compute, attempt_seconds=attempt_seconds)
            if compute is not None:
                remaining = compute.checkpoint() if horizon is not None else check_time(compute, attempt_seconds)
                if not clock.exists():
                    record(clock, meter_stamp(compute, remaining))
            if horizon is None:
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
                **options,
            )
            outcome = recovery_summary(horizon, run, end, reason) if horizon is not None else None
            if (
                chosen is not None
                and mode == "moving"
                and (compression(run, end) <= state.get("compression", 1))
            ):
                chosen = None
                reason = "no_net_pruning"
            if chosen is not None:
                break
            record(decision, {
                "budget": budget, "reason": reason, "run": run.name,
                **({"recovery_horizon": outcome} if outcome is not None else {}),
            })
            print(f"Cycle {cycle} budget {budget:g} rejected ({reason})", flush=True)
        else:
            rescue_values = values
            if mode == "moving" and not values.get("adaptive_recovery"):
                # An upgrade can arrive while an older cycle is training. All
                # three frozen attempts stay intact. Only the new control and
                # paired rescue may adopt the operator's new recovery policy.
                rescue_policy = work / "reanchor_settings.json"
                if rescue_policy.is_file():
                    rescue_values = json.loads(rescue_policy.read_text())
                elif json.loads(settings.read_text()).get("adaptive_recovery") is True:
                    rescue_values = {**values, "adaptive_recovery": True}
                    record(rescue_policy, rescue_values)
            if not rescue_values.get("adaptive_recovery"):
                raise QualityStop(
                    f"Cycle {cycle} failed three budgets; accepted checkpoint retained"
                )
            attempt = len(budgets)
            name = f"fast_c{cycle:03d}_reanchor{values.get('name_suffix', '')}"
            unattended = unattended_recovery_enabled(json.loads(settings.read_text()))
            rescue_values = {**rescue_values, "unattended_quality_recovery": unattended}
            if unattended_recovery_enabled(rescue_values) and compute is None:
                raise ValueError("Unattended quality recovery requires a compute ledger")
            (chosen, end, run, reason, budget), decision_work = reanchor(
                root, work, name, state, rescue_values, compute, attempt_seconds
            )
            if decision_work != work:
                retry_round = json.loads((decision_work / "plan.json").read_text())["round"]
            outcome = json.loads((decision_work / "reanchor.json").read_text()).get("recovery_horizon") if dynamic else None
        rms_trial = None
        if rms_comparison and attempt == 0 and study_candidate is None and values.get("cut_cadence") == 8:
            from pruning_profile_study import next_rms_trial

            rms_trial = next_rms_trial(root, work, values, chosen, budget)
        if rms_trial:
            from pruning_profile_study import compare_rms_cut

            used = charged_since(compute, json.loads(clock.read_text()), compute.checkpoint())
            comparison = compare_rms_cut(root, work, state, values, compute, chosen, budget, used,
                                         horizon["planned_steps"], backfill=rms_trial == "adam_rms_backfill")
            if comparison["passed"]:
                candidate = comparison["candidate"]
                end, run = candidate["step"], RUNS / candidate["run"]
                chosen = complete_checkpoint(run, end).resolve()
                if (str(chosen) != candidate["checkpoint"] or compression(run, end) <= state["compression"]
                        or not acceptable(run, end, values["max_loss"], values["min_top1"])):
                    raise ValueError("RMS comparison differs from the passing checkpoint")
                budget, reason = comparison["budget"], f"{rms_trial}_study_accepted"
                recipe = {**values, "max_rms_wdw": comparison["max_rms_wdw"]}
                if "rms_backfill_cap" in comparison:
                    recipe["rms_backfill_cap"] = comparison["rms_backfill_cap"]
                trial_plan = recovery_horizon(root, work / f"{rms_trial}_trial", state, source, step, recipe, 0, budget,
                                              tested_steps=comparison["planned_steps"])
                outcome = recovery_summary(trial_plan, run, end, reason)
        result = {
            "initial": state["initial"],
            "cycle": cycle,
            "step": end,
            "checkpoint": str(chosen),
            "budget": budget,
            "attempt": attempt,
            "reason": reason,
            **({"retry_round": retry_round} if retry_round is not None else {}),
            "budget_controller": {
                **controller,
                "first_attempt_acceptances": controller["first_attempt_acceptances"] + 1
                if attempt == 0 and reason != "legacy_extension_recovered"
                else 0,
            },
            "compression": compression(run, end),
            "holdout": holdout(run)[end],
            **({"recovery_horizon": outcome, "previous_checkpoint": state["checkpoint"]} if outcome is not None else {}),
        }
        total = values.get("prunable_weights")
        if compute is not None and total is not None and state.get("compression"):
            remaining = compute.checkpoint()
            used = charged_since(compute, json.loads(clock.read_text()), remaining)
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
        summary = f"Accepted cycle {cycle}: {result['compression']:.5f}x at step {end}"
        rate = result.get("accepted_weights_per_hour")
        required = result.get("required_weights_per_hour")
        if rate is not None and required is not None:
            summary += (
                f", {result['net_removed']:,} net weights, {rate / 1e6:.2f}M/h"
                f" (20x needs {required / 1e6:.2f}M/h), "
                f"top-1 {result['holdout']['top1']:.2%}, {reason} from cut attempt {attempt + 1}"
            )
        print(summary, flush=True)
        cleanup_cycle(root, chosen, milestone)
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
        if generation := os.environ.get("SPARSIFY_CONTROLLER_GENERATION"):
            identity["controller_generation"] = generation
        deadline = getattr(compute, "deadline", None)
        if deadline is not None:
            identity["deadline"] = deadline
        record(status, {**identity, "state": "running"})
        try:
            with compute if compute is not None else nullcontext():
                if deadline is not None and compute.remaining_seconds <= CHECKPOINT_GRACE_SECONDS:
                    raise ComputeStop("The calendar allocation has reached its final checkpoint window")
                settings_file = root / "settings.json"
                if deadline is not None and settings_file.exists():
                    config = json.loads(settings_file.read_text())
                    if (config.get("bounded_pruning") or config.get("progressive_pruning")
                            or (root / "bounded_pruning/rollback/accepted.json").is_file()):
                        from pruning_bounded import watch

                        compute.on_heartbeat = lambda: watch(root, config["prunable_weights"], deadline)
                        compute.on_heartbeat()
                campaign(
                    start,
                    root,
                    cycles,
                    compute=compute,
                    attempt_seconds=attempt_seconds,
                )
        except (ComputeStop, DeadlineReached) as exc:
            record(status, {**identity, "state": "compute_limit", "reason": str(exc)})
            print(exc, flush=True)
            return 0
        except ControllerReload as exc:
            record(status, {**identity, "state": "running", "reason": str(exc)})
            print(exc, flush=True)
            return CONTROLLER_RELOAD_EXIT
        except QualityStop as exc:
            record(status, {**identity, "state": "quality_stop", "reason": str(exc)})
            print(exc, flush=True)
            return 20
        except ResourceUnavailable as exc:
            record(status, {**identity, "state": "resource_wait", "reason": str(exc)})
            print(exc, flush=True)
            return os.EX_TEMPFAIL
        except (InvalidPendingAcceptance, ValueError, FileNotFoundError) as exc:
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
