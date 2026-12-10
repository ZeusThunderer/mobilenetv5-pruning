"""One signed moving-mask trajectory per stage, with a linear fixed-mask tail."""

import math
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from fast_pruning import QualityStop, compression, record, train, verify_control_anchor
from pruning_campaign import TrialTimeLimit, check_resources, complete_metric_lines
from pruning_compute import (
    CHECKPOINT_GRACE_SECONDS,
    DeadlineReached,
    charged_since,
    meter_stamp,
)
from pruning_pilot import complete_checkpoint, holdout
from pruning_progress import ACTIVE_ARM, ActiveArm
from pruning_sustained import AVERAGED_QUALITY_STOP, committed_before, recipe_digest
from pruning_sustained import read_receipt as read

from sparsify.train.recovery import (
    RECOVERY_INTERVAL,
    RecoveryGate,
    recovery_window_passes,
)

CUT_INTERVAL, RETURN_OFFSET, PROTECTION_TICKS = 132, 69, 8
RETURN_RATIO = .30
SIGNED_BUDGET = .05
RISK_CAP = 3.200899072908214e-05
SIGNED_MARGIN = .00436584
MIN_FREE = 12 * 2**30  # Two sequential 5 GiB checkpoints and temporary data.
CALIBRATION_SECONDS = 600
COMMIT = "progressive_acceptance_commit.json"


@dataclass(frozen=True)
class Stage:
    start: int
    cuts: int
    target: int
    lr: float = 7.5e-6
    floor_lr: float = 1.9e-6

    @property
    def nominal_net(self):
        return (self.target - round(RETURN_RATIO * self.target)) * self.cuts

    @property
    def minimum_net(self):
        return math.ceil(.98 * self.nominal_net)

    @property
    def cut_steps(self):
        return [self.start + n * CUT_INTERVAL for n in range(self.cuts)]

    @property
    def return_steps(self):
        return [cut + RETURN_OFFSET for cut in self.cut_steps]

    @property
    def fixed(self):
        return self.start + 2000 * (self.cuts // 15)

    @property
    def average_from(self):
        return self.fixed + RECOVERY_INTERVAL

    @property
    def end(self):
        return self.fixed + 1250

    @property
    def window(self):
        return list(range(self.end - 2 * RECOVERY_INTERVAL, self.end + 1, RECOVERY_INTERVAL))

    @property
    def control_key(self):
        return recipe_digest((self.start, self.end, self.lr, self.floor_lr))[:10]


def retry_stage(stage, control_passed):
    if control_passed:
        return replace(stage, target=stage.target // 2)
    return replace(stage, lr=stage.lr / 2, floor_lr=stage.floor_lr / 2)


def launch_authorized(state, settings, stop, deadline):
    request = settings.get("progressive_pruning")
    return (isinstance(request, dict) and request.get("version") == 1 and isinstance(state, dict) and deadline is not None
            and time.time() < deadline and stop["state"] == "quality_stop" and stop["reason"] == AVERAGED_QUALITY_STOP
            and (request.get("initial_cycle"), request.get("initial_checkpoint")) == (state.get("cycle"), state.get("checkpoint")))


def registered_plan(root, work, state, settings, compute):
    request = settings["progressive_pruning"]
    if (request["version"] != 1 or settings["mode"] != "moving" or compute.deadline is None
            or state["cycle"] < request["initial_cycle"]):
        raise ValueError("Progressive pruning needs its registered parent and calendar deadline")
    parent, start = Path(state["checkpoint"]), state["step"]
    if state["cycle"] == request["initial_cycle"]:
        if str(parent) != request["initial_checkpoint"]:
            raise ValueError("The progressive pilot lost its original accepted parent")
        source = Path(request["warm_anchor"])
        start = int(source.name.removeprefix("step_"))
        stage = Stage(start, 15, 50688)
    else:
        previous = state.get("deadline_policy", {}).get("progressive")
        if not previous or previous["registration_sha256"] != recipe_digest(request):
            raise ValueError("Progressive continuation lacks its accepted predecessor")
        prior = Stage(**previous["stage"])
        source, stage = parent, replace(prior, start=start, cuts=30)
    path = work / "progressive_plan.json"
    base = {"registration_sha256": recipe_digest(request), "parent": str(parent), "source": str(source),
            "cycle": state["cycle"] + 1, "deadline": compute.deadline, "stage": asdict(stage),
            "total": settings["prunable_weights"], "max_loss": settings["max_loss"], "min_top1": settings["min_top1"]}
    if path.is_file():
        plan = read(path)
        if any(plan.get(key) != value for key, value in base.items()):
            raise ValueError("The registered progressive stage changed on resume")
    else:
        if source != parent and verify_control_anchor(root, state, source) != start:
            raise ValueError("The warm checkpoint changed its accepted mask or lineage")
        # Leave time for both children and the final cutoff even when the calendar is nearly exhausted.
        canonical_seconds = .50 * (stage.end - stage.start) * 2 + 480
        if compute.remaining_seconds <= canonical_seconds + CHECKPOINT_GRACE_SECONDS:
            raise DeadlineReached("The next progressive stage cannot finish before the cutoff")
        plan = {**base, "wall_start": state["accepted_at"], "clock": meter_stamp(compute, compute.checkpoint())}
        record(path, plan)
    return plan, stage


def activity(work, plan, label, action, *args, **kwargs):
    token = ACTIVE_ARM.set(ActiveArm(work / "progressive_activity.json", plan["parent"], label))
    try:
        return action(*args, **kwargs)
    finally:
        ACTIVE_ARM.reset(token)


def training_options(stage, plan, *, cut):
    options = {"eval_relative": True, "checkpoint_every": 1000, "linear_tail_lr": (stage.fixed, stage.floor_lr),
               "train_img_size": 224, "model_drop_rate": .2, "label_smoothing": 0.,
               "recovery_weight_average_every": RECOVERY_INTERVAL, "deterministic_recovery_holdout": True}
    if cut is not None:
        steps = stage.end - stage.start
        gate = RecoveryGate(steps, plan["max_loss"], plan["min_top1"], max_steps=steps)
        options.update(gate=gate, adaptive_cut_target=stage.target, moving_cadence=stage.cuts, moving_defrost_ratio=RETURN_RATIO,
                       bounded_cadence=(CUT_INTERVAL, RETURN_OFFSET, PROTECTION_TICKS), bounded_cut=cut,
                       bounded_minimum_net=stage.minimum_net, moving_recovery_average_offset=stage.average_from - stage.start)
    else:
        options.update(fixed_recovery_average_start=stage.average_from, skip_fixed_mask_collection=True)
    return options


def timed_phase(work, compute, label, seconds):
    path = work / f"{label}_clock.json"
    if not path.is_file():
        record(path, meter_stamp(compute, compute.checkpoint()))
    stamp = read(path)

    def time_left():
        remaining = compute.checkpoint()
        if remaining <= CHECKPOINT_GRACE_SECONDS:
            raise DeadlineReached("The progressive stage reached the final checkpoint window")
        used = charged_since(compute, stamp, remaining)
        if used < 0:
            raise ValueError("The progressive phase has an invalid compute clock")
        available = seconds - used
        if available <= 25:
            raise TrialTimeLimit(f"The progressive {label} allowance is exhausted")
        # Let run_script enforce the shared cutoff and use its deadline exit path.
        return available

    return time_left


def calibration(root, work, plan, stage, compute, label):
    from pruning_bounded import prepare_pack

    dose = {"target": stage.target, "budget": SIGNED_BUDGET, "risk_cap": RISK_CAP}
    remaining = timed_phase(work, compute, label, CALIBRATION_SECONDS)
    pack = activity(work, plan, label, prepare_pack, root, work / label, plan["source"], dose, compute, remaining,
                    block=True, curvature=True, model_drop_rate=.2, train_img_size=224, label_smoothing=0.,
                    pruning_config=Path("configs/prune_moving.yaml"), row_cut_fraction=.005,
                    first_row_cut_fraction_max=.02, emphasize_signed_strength=True, minimize_signed_spend=True,
                    signed_spend_margin=SIGNED_MARGIN, activation_residual=True, calibrated_allocation=True,
                    before_launch=lambda: check_resources(root, minimum_free=MIN_FREE))
    receipt = read(Path(pack["pack"]).with_suffix(".json"))
    if receipt["training_images"] != 8000 or receipt["training_screen"]["images"] != 1024:
        raise ValueError("Progressive calibration lacks the registered disjoint training panels")
    return {**pack, "method": "curvature", "budget_carry": True, "row_cut_fraction_max": .02, "carry_multiplier": 2.,
            "refresh_reconstruction": True, "limit_compensation": True, "project_compensation": True,
            "localize_compensation": True, "repair_recent_defrost": True, "live_activation_residual": True}


def measure_arm(root, work, plan, stage, compute, label, *, cut=None):
    from pruning_bounded import observed_full_recovery

    name = f"fast_c{plan['cycle']:03d}_progressive_{label}"
    allowance = .65 * (stage.end - stage.start) + 360
    remaining = timed_phase(work, compute, label, allowance)
    options = {**training_options(stage, plan, cut=cut), "timeout": remaining}
    try:
        tip = activity(work, plan, label, train, name, root, Path(plan["source"]), None, stage.start, stage.end - stage.start,
                       moving_budget=SIGNED_BUDGET if cut else None, lr=stage.lr, training_options=options,
                       before_launch=lambda: check_resources(root, minimum_free=MIN_FREE))
    except (QualityStop, TrialTimeLimit) as error:
        return {"run": name, "reason": str(error), "passed": False}
    except RuntimeError as error:
        if "safety stop recorded" not in str(error):
            raise
        return {"run": name, "reason": str(error), "passed": False}
    if tip.name != f"step_{stage.end:08d}" or not observed_full_recovery(
        tip.parents[1], stage.average_from, stage.window, moving=cut is not None, deterministic_holdout=True
    ):
        raise ValueError("The progressive arm missed its registered deterministic recovery window")
    metrics = holdout(tip.parents[1])
    return {"run": name, "checkpoint": str(tip), "window": [metrics[step] for step in stage.window],
            "passed": recovery_window_passes(metrics, stage.end, plan["max_loss"], plan["min_top1"])}


def verify_dose(plan, state, stage, path):
    from pruning_bounded import saved_mask_removals_match
    from pruning_deadline import carried_cuts_fit_budget, recent_defrost_matches

    run = path.parents[1]
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts, returns = ([row for row in rows if row["kind"] == kind] for kind in ("prune", "defrost"))
    if ([cut["step"] for cut in cuts] != stage.cut_steps or [row["step"] for row in returns] != stage.return_steps
            or not recent_defrost_matches(returns, cuts, RETURN_RATIO, RETURN_OFFSET)
            or not carried_cuts_fit_budget(cuts, SIGNED_BUDGET, stage.target, RISK_CAP, carry_multiplier=2., signed_spend_margin=SIGNED_MARGIN)
            or any(cut["neg_n"] or cut["noise_floor"] != 1e-8 or sum(cut["layer_removed"].values()) != cut["pos_n"] for cut in cuts)):
        raise ValueError("The progressive checkpoint disagrees with its signed cuts, returns or layer accounting")
    mask_net = sum(cut["pos_n"] for cut in cuts) - sum(row["restored"] for row in returns)
    live = round(plan["total"] / compression(run, stage.end))
    if not saved_mask_removals_match(Path(plan["parent"]), path, plan["total"], state["live_weights"], live, mask_net):
        raise ValueError("The progressive mask dose disagrees with the saved checkpoint")
    return mask_net, state["live_weights"] - live


def arm_receipt(path, measure, plan, stage, moving):
    identity = {"plan_sha256": recipe_digest(plan), "stage": asdict(stage) if moving else stage.control_key}
    if path.is_file():
        receipt = read(path)
        if any(receipt.get(key) != value for key, value in identity.items()):
            raise ValueError("The progressive arm receipt belongs to a different plan")
        if receipt.get("checkpoint"):
            tip = Path(receipt["checkpoint"])
            metrics = holdout(tip.parents[1])
            if (complete_checkpoint(tip.parents[1], stage.end).resolve() != tip
                    or [metrics.get(step) for step in stage.window] != receipt["window"]):
                raise ValueError("The progressive arm receipt no longer matches its checkpoint")
        return receipt
    receipt = {**identity, **measure()}
    record(path, receipt)
    return receipt


def run_attempt(root, work, plan, state, stage, compute, attempt, *, control_first=False):
    from pruning_profile_study import matched_window

    label = f"candidate_{attempt}"

    def candidate():
        try:
            cut = calibration(root, work, plan, stage, compute, f"calibration_{attempt}")
        except (QualityStop, TrialTimeLimit) as error:
            return {"reason": str(error), "passed": False}
        return measure_arm(root, work, plan, stage, compute, label, cut=cut)

    def reference():
        name = f"control_{stage.control_key}"
        measured = arm_receipt(work / f"progressive_{name}.json",
                               lambda: measure_arm(root, work, plan, stage, compute, name), plan, stage, False)
        if measured.get("checkpoint") and verify_control_anchor(root, state, Path(measured["checkpoint"])) != stage.end:
            raise ValueError("The progressive control differs from the accepted mask or pre-registered endpoint")
        return measured

    def cut_arm():
        return arm_receipt(work / f"progressive_{label}.json", candidate, plan, stage, True)

    if control_first:
        control = reference()
        moved = cut_arm() if control["passed"] else {"passed": False, "reason": "The half-LR control missed absolute quality"}
    else:
        moved, control = cut_arm(), reference()
    paired, window = matched_window({row["step"]: row for row in moved.get("window", ())},
                                    {row["step"]: row for row in control.get("window", ())}, stage.end)
    mask_net, net = verify_dose(plan, state, stage, Path(moved["checkpoint"])) if moved.get("checkpoint") else (0, 0)
    result = {"plan_sha256": recipe_digest(plan), "stage": asdict(stage), "candidate": moved, "control": control,
              "paired": window, "mask_net": mask_net, "net": net,
              "passed": moved["passed"] and paired and min(mask_net, net) >= stage.minimum_net}
    path = work / f"progressive_attempt_{attempt}.json"
    if path.is_file() and read(path) != result:
        raise ValueError("The progressive paired decision changed on replay")
    if not path.is_file():
        record(path, result)
    return result


def pace_evidence(root, state, request, net, now, deadline, total):
    """Use complete non-overlapping four-stage windows after the pilot's acceptance."""
    prior = state.get("deadline_policy", {}).get("progressive", {}).get("windows", [])
    current = state["cycle"] + 1
    completed = current - (request["initial_cycle"] + 1)
    if completed < 4 or completed % 4:
        return prior
    anchor = read(root / f"cycle_{current - 4:03d}" / "accepted.json")
    live = state["live_weights"] - net
    rate = (anchor["live_weights"] - live) * 3600 / max(1., now - anchor["accepted_at"])
    required = max(0, live - total // 20) * 3600 / max(1., deadline - now)
    return [*prior[-1:], {"first": current - 3, "last": current, "calendar_per_hour": rate, "required_per_hour": required,
                          "faster_than_baseline": rate > request["baseline_calendar_rate"], "on_pace": rate >= required}]


def feasible_milestone(windows, live, total, seconds):
    # Only use the slower observed window when there are two complete windows.
    rate = min(row["calendar_per_hour"] for row in windows) if len(windows) == 2 else 0.
    return max((ratio for ratio in (3, 5, 10, 20) if live - rate * seconds / 3600 <= total // ratio), default=None)


def run_cycle(root, cycle_work, state, settings, compute):
    from pruning_deadline import publish, recent

    work = cycle_work / "progressive"
    work.mkdir(exist_ok=True)
    plan, stage = registered_plan(root, work, state, settings, compute)
    result = run_attempt(root, work, plan, state, stage, compute, 0)
    attempt = 0
    if not result["passed"]:
        control_passed = result["control"]["passed"]
        stage = retry_stage(stage, control_passed)
        result = run_attempt(root, work, plan, state, stage, compute, 1, control_first=not control_passed)
        attempt = 1
    if not result["passed"]:
        raise QualityStop("Progressive pruning exhausted its registered attempts. The accepted checkpoint is retained.")
    request = settings["progressive_pruning"]
    now = time.time()
    windows = pace_evidence(root, state, request, result["net"], now, plan["deadline"], plan["total"])
    milestone = feasible_milestone(windows, state["live_weights"] - result["net"], plan["total"], max(0., plan["deadline"] - now))
    proof = {"stage": asdict(stage), "attempt": attempt, "decision_sha256": recipe_digest(result),
             "registration_sha256": plan["registration_sha256"], "windows": windows,
             "feasible_milestone": milestone,
             "sustained_speedup": len(windows) == 2 and all(row["faster_than_baseline"] for row in windows)}
    picked = {"checkpoint": result["candidate"]["checkpoint"], "step": stage.end, "budget_per_cut": SIGNED_BUDGET,
              "cut_cadence": stage.cuts, "reason": "progressive_paired_holdout", "recovery": {
                  "checkpoint": result["candidate"]["checkpoint"], "status": "progressive_verified", "attempt": attempt,
                  "recipe": {"max_loss": plan["max_loss"], "min_top1": plan["min_top1"]}}}
    clock = work / "cycle_clock.json"
    if not clock.is_file():
        record(clock, plan["clock"])
    accepted = publish(root, cycle_work, state, settings, compute, clock, recent(root, state["cycle"]), plan, picked,
                       {"active": "progressive", "bounded": True, "progressive": proof})
    if not committed_before(cycle_work, accepted, plan["deadline"], filename=COMMIT):
        raise DeadlineReached("The progressive acceptance missed the cutoff witness")
    return accepted


def verify_pending(work, state, pending, cutoff):
    proof = pending["deadline_policy"]["progressive"]
    plan = read(work / "progressive/progressive_plan.json")
    result = read(work / "progressive" / f"progressive_attempt_{proof['attempt']}.json")
    if (not result["passed"] or result["plan_sha256"] != recipe_digest(plan) or recipe_digest(result) != proof["decision_sha256"]
            or proof["registration_sha256"] != plan["registration_sha256"] or plan["parent"] != state["checkpoint"]
            or result["candidate"]["checkpoint"] != pending["checkpoint"] or result["stage"] != proof["stage"]
            or result["net"] != pending["net_removed"] or state["live_weights"] - pending["live_weights"] != result["net"]):
        raise ValueError("Pending progressive checkpoint disagrees with its paired decision")
    return committed_before(work, pending, plan["deadline"], cutoff=cutoff, filename=COMMIT)


def cleanup_progressive(root, state, milestone):
    """Rotate only checkpoints created by this recipe after verified publication."""
    keep = {Path(state[key]).parent for key in ("checkpoint", "previous_checkpoint")}
    if milestone is not None:
        keep.add(milestone.parent)
    for path in root.glob("fast_c*_progressive_*/ckpt"):
        if path not in keep:
            shutil.rmtree(path)
