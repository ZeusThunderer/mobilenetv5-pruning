"""Recover a completed progressive cut using one additional paired fixed-mask window."""

import argparse
import math
import signal
import time
from dataclasses import asdict
from pathlib import Path

from fast_pruning import train
from pruning_bounded import observed_full_recovery
from pruning_campaign import check_resources, stop_campaign, validate_training_inputs
from pruning_compute import ComputeBudget
from pruning_pilot import complete_checkpoint, holdout, same_checkpoint_masks
from pruning_profile_study import matched_window
from pruning_progressive import (
    COMMIT,
    FIXED_CHECKPOINT_BYTES,
    LAYER_CAPPED_CADENCE,
    MIN_FREE,
    MIN_FREE_FIXED,
    QUALITY_STOP_V2,
    SIGNED_BUDGET,
    SKIPPED_CONTROL,
    Stage,
    activity,
    checkpoint_credit,
    holdout_window,
    physical_nonzeros,
    read,
    recipe_digest,
    record,
    retry_stage,
    run_compact_control,
    stage2_checkpoint_counts,
    stage2_second_cut_arm,
    timed_phase,
    verify_decision,
)
from pruning_progressive_headroom import MIN_TOP1, verify_headroom_probe
from pruning_sustained import committed_before
from pruning_week import WEEK_SECONDS

from sparsify.train.branch_cache import resident_branch_hint
from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import (
    COMPLETE_STEP,
    RECOVERY_DECISION,
    RECOVERY_INTERVAL,
    RecoveryGate,
    recovery_window_passes,
)

STEPS = 3 * RECOVERY_INTERVAL
TAIL_DIRECTORY = "progressive/dec11_tail"
RESERVE_TAIL_DIRECTORY = "progressive_v2/reserve_tail"
RESERVE_TAIL_VARIANT = "v2_reserve"
NEAR_MISS_TAIL_VARIANT = "progressive_near_miss"
LATE_RESERVE = "late_reserve"
SINGLE_OPENING_RESERVE = "single_opening_reserve"
CLIPPED_SINGLE_OPENING_RESERVE = "clipped_single_opening_reserve"
PROTECTED_LOW_LR = "protected_low_lr"
LATE_RESERVE_BATCH128 = "late_reserve_batch128"
BATCH128_TAIL_ALLOWANCE = 2100
PAIRED_CE_VARIANT = "progressive_paired_ce"


def stage2_tail_binding(original, candidate):
    """Carry the moving arm's effective Stage 2 scope into its fixed-mask plan."""
    if original.get("stage2_second_cut") is not True:
        return {}
    checkpoint = candidate.get("checkpoint")
    if not checkpoint:
        raise ValueError("The Stage 2 recovery plan needs its moving checkpoint")
    run = Path(checkpoint).parent.parent.name
    if candidate.get("run", run) != run:
        raise ValueError("The fixed-mask source differs from its moving arm")
    return {"stage2_live": True} if stage2_second_cut_arm(original, run) else {}


def freeze(root, work, state, deadline):
    primary = work.parent
    original_plan = read(primary / "progressive_plan.json")
    trial = read(primary / "progressive_attempt_0.json")
    stage = Stage(**original_plan["stage"])
    if (original_plan["parent"] != state["checkpoint"] or original_plan["cycle"] != state["cycle"] + 1
            or trial["passed"] or not trial["candidate"].get("checkpoint") or not trial["control"].get("checkpoint")
            or min(trial["net"], trial["mask_net"]) < stage.minimum_net):
        raise ValueError("Fixed-mask recovery requires a completed rejected pair at the current accepted parent")
    plan = {"parent": state["checkpoint"], "cycle": original_plan["cycle"], "start": stage.end, "end": stage.end + STEPS,
            "lr": stage.floor_lr, "deadline": deadline, "total": original_plan["total"], "net": trial["net"],
            "max_loss": original_plan["max_loss"], "min_top1": original_plan["min_top1"],
            "sources": {role: trial[role]["checkpoint"] for role in ("candidate", "control")},
            "comparison_sha256": recipe_digest(trial), **stage2_tail_binding(original_plan, trial["candidate"])}
    path = work / "plan.json"
    if path.is_file():
        if read(path) != plan:
            raise ValueError("The saved fixed-mask continuation has different inputs")
    else:
        if verify_decision(root, original_plan, state, stage, trial["candidate"], trial["control"]) != trial:
            raise ValueError("The original progressive comparison failed evidence replay")
        record(path, plan)
    return plan


def reserve_tail_plan(root, work, state, deadline):
    """Rebuild the reserve continuation from the rejected dose and the completed no-cut probe."""
    control = verify_headroom_probe(root, state, deadline)
    if control["passed"] or all(row["top1"] >= MIN_TOP1 for row in control["window"]):
        raise ValueError("The reserve tail requires a completed probe that missed the top-1 headroom threshold")
    original = read(work.parent / "progressive_plan.json")
    trial = read(work.parent / "progressive_attempt_1.json")
    stage = retry_stage(Stage(**original["stage"]), False, candidate_first=True)
    candidate = trial["candidate"]
    missed = candidate.get("window", [])
    paired, _ = matched_window({row["step"]: row for row in missed},
                               {row["step"]: row for row in control["previous_window"]}, stage.end)
    if (trial["passed"] or candidate["passed"] or trial["control"] != SKIPPED_CONTROL
            or candidate.get("infeasible_at") is not None or len(missed) != 3
            or sum(row["top1"] < original["min_top1"] for row in missed) != 1 or not paired
            or min(trial["net"], trial["mask_net"]) < stage.minimum_net
            or verify_decision(root, original, state, stage, candidate, trial["control"]) != trial):
        raise ValueError("The original reserve must retain its signed dose and miss only one absolute top-1 check")
    plan = {"variant": RESERVE_TAIL_VARIANT, "parent": state["checkpoint"], "cycle": original["cycle"],
            "registration_sha256": original["registration_sha256"], "start": stage.end, "end": stage.end + STEPS,
            "lr": stage.lr, "deadline": deadline, "total": original["total"], "net": trial["net"],
            "max_loss": original["max_loss"], "min_top1": original["min_top1"],
            "sources": {"candidate": candidate["checkpoint"], "control": control["source"]},
            "control_checkpoint": control["checkpoint"], "headroom_sha256": control["receipt_sha256"],
            "comparison_sha256": recipe_digest(trial), **stage2_tail_binding(original, candidate)}
    if (work / "plan.json").exists() and read(work / "plan.json") != plan:
        raise ValueError("The saved reserve continuation has different evidence")
    return plan, stage


def tail_run(plan, role):
    if plan.get("variant") == NEAR_MISS_TAIL_VARIANT:
        phase = plan.get("attempt")
        label = {0: "near_miss_primary", "allocation": "allocation_tail",
                 "after_headroom": "near_miss_after_headroom",
                 "allocation_low_dropout": "allocation_low_dropout", "compact": "near_miss_compact",
                 "compact_smooth": "near_miss_compact_smooth", "compact_four": "near_miss_compact_four",
                 LATE_RESERVE: "near_miss_late_reserve",
                 SINGLE_OPENING_RESERVE: "near_miss_single_opening_reserve",
                 CLIPPED_SINGLE_OPENING_RESERVE: "near_miss_clipped_single_opening_reserve",
                 PROTECTED_LOW_LR: "near_miss_protected_low_lr",
                 "late_reserve_ema": "near_miss_late_reserve_ema",
                 "late_reserve_ema_prefix": "near_miss_late_reserve_ema_prefix",
                 LATE_RESERVE_BATCH128: "near_miss_late_reserve_batch128",
                 "batch128_incumbent_fixed_tail": "batch128_incumbent_fixed_tail",
                 "batch128_incumbent_four_fixed_tail": "batch128_incumbent_four_fixed_tail",
                 LAYER_CAPPED_CADENCE: "near_miss_layer_capped_cadence"}.get(phase, "near_miss")
        return f"fast_c{plan['cycle']:03d}_{plan['work']}_{label}_{role}"
    if plan.get("variant") == PAIRED_CE_VARIANT:
        label = "paired_ce_reserve" if plan.get("attempt") == 1 else "paired_ce"
        return f"fast_c{plan['cycle']:03d}_{plan['work']}_{label}_{role}"
    label = f"v2_reserve_tail_{role}" if plan.get("variant") == RESERVE_TAIL_VARIANT else f"dec11_tail_{role}"
    return f"fast_c{plan['cycle']:03d}_progressive_{label}"


def verify_start_holdout(plan, parent):
    step = plan["start"]
    row = holdout(parent.parents[1]).get(step, {})
    if (parent.name != f"step_{step:08d}" or row.get("evaluator") != DETERMINISTIC_HOLDOUT
            or not 0 <= row.get("top1", math.nan) <= 1 or not 0 < row.get("loss", math.nan) < math.inf):
        raise ValueError("Skipping the initial evaluation requires a finite deterministic holdout at the source checkpoint")


def near_miss_candidate_gate(plan, role):
    if plan.get("variant") == NEAR_MISS_TAIL_VARIANT and role == "candidate" and plan.get("stop_infeasible") is True:
        return RecoveryGate(STEPS, plan["max_loss"], plan["min_top1"], max_steps=plan["end"] - plan["start"],
                            stop_infeasible=True, first_check_top1_slack=plan.get("first_check_top1_slack"))
    return None


def paired_tail_endpoint(plan, candidate):
    if "first_check_top1_slack" not in plan:
        return plan["end"]
    window = candidate.get("window", [])
    step = window[-1]["step"] if window else None
    if (candidate["passed"] is not True or step not in (plan["start"] + STEPS, plan["end"])
            or Path(candidate["checkpoint"]).name != f"step_{step:08d}"):
        raise ValueError("The matched control must end at a passing candidate recovery checkpoint")
    return step


def arm(root, work, plan, compute, role):
    start, end = plan["start"], plan["end"]
    parent = Path(plan["sources"][role])
    direct = plan.get("direct_control") if role == "control" else None
    train_start = start if direct is None else direct["start"]
    average_from = start if direct is None else direct["average_from"]
    reserve = plan.get("variant") == RESERVE_TAIL_VARIANT
    near_miss = plan.get("variant") == NEAR_MISS_TAIL_VARIANT
    paired_ce = plan.get("variant") == PAIRED_CE_VARIANT
    automatic = near_miss or paired_ce
    if reserve and role != "candidate":
        raise ValueError("The reserve continuation must reuse its completed headroom control")
    run = tail_run(plan, role)
    allowance = 1400 if end - start > STEPS and "first_check_top1_slack" in plan else 1100
    if plan.get("attempt") == LATE_RESERVE_BATCH128:
        allowance = BATCH128_TAIL_ALLOWANCE
    if direct is not None:
        allowance = .65 * (end - train_start) + 360
    options = {"fixed_recovery_average_start": average_from, "recovery_weight_average_every": RECOVERY_INTERVAL,
               "skip_fixed_mask_collection": True, "eval_relative": True, "deterministic_recovery_holdout": True,
               "train_img_size": 224, "model_drop_rate": plan.get("model_drop_rate", .2),
               "label_smoothing": 0.}
    if "recovery_average_new_fraction" in plan:
        options["recovery_average_new_fraction"] = plan["recovery_average_new_fraction"]
    for key in ("grad_accum_steps", "training_seed", "training_crop_scale"):
        if key in plan:
            options[key] = plan[key]
    if "gradient_clip" in plan:
        options["grad_clip"] = plan["gradient_clip"]
    if paired_ce:
        prefix = plan["prefix"][role]
        options.update(recovery_prefix=prefix, gate=RecoveryGate(end - prefix["start"], plan["max_loss"], plan["min_top1"]))
    if gate := near_miss_candidate_gate(plan, role):
        options["gate"] = gate
    if plan.get("skip_start_eval") is True:
        verify_start_holdout({**plan, "start": train_start}, parent)
        options["eval_at_start"] = False
    if direct is not None:
        options.update(deterministic_recovery_holdout_start=direct["strict_from"], early_holdout_every=2 * RECOVERY_INTERVAL)
        if direct["early_until"] < direct["strict_from"]:
            options["early_holdout_until_step"] = direct["early_until"]

    def before_launch():
        free = MIN_FREE_FIXED - checkpoint_credit(root / run, FIXED_CHECKPOINT_BYTES) if reserve or automatic else MIN_FREE
        check_resources(root, minimum_free=free)

    label = run if automatic else "v2_reserve_tail_candidate" if reserve else f"dec11_tail_{role}"
    activity_work = work.parent if automatic else work
    hints = {}
    if near_miss and (resident := resident_branch_hint(parent)) is not None:
        hints["resident_branch"] = resident
    def launch(time_left):
        return activity(activity_work, plan, label, train, run, root, parent, None, train_start, end - train_start,
                        lr=plan["lr"], training_options={**options, "timeout": time_left}, before_launch=before_launch, **hints)

    if direct is not None:
        tip = run_compact_control(root / run, work, compute, role, end, allowance, launch)
    else:
        tip = launch(timed_phase(work, compute, role, .7 * (end - start) + 360 if paired_ce else allowance))
    return verify_tail(tip, plan, role)


def verify_tail(tip, plan, role):
    start, end = plan["start"], plan["end"]
    parent = Path(plan["sources"][role])
    run = tip.parents[1]
    direct = plan.get("direct_control") if role == "control" else None
    train_start = start if direct is None else direct["start"]
    average_from = start if direct is None else direct["average_from"]
    stages = list(range(start + RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
    gate = near_miss_candidate_gate(plan, role)
    step = end
    tracker = None
    if gate is not None:
        meta = read(tip / "meta.json")
        step, tracker = meta["step"], meta.get("tracker") or {}
        if step not in stages:
            raise ValueError("The candidate recovery stopped outside its registered holdout window")
        stages = [at for at in stages if at <= step]
    inputs = {"init.ckpt": str(parent), "init.damage": None, "init.selection": None,
              "prune.enabled": False, "defrost.enabled": False, "optim.lr": plan["lr"],
              "optim.schedule": "constant", "data.eval_splits": ["holdout"], "train.steps": end - train_start,
              "model.drop_rate": plan.get("model_drop_rate", .2), "aug.train_img_size": 224, "aug.smoothing": 0.}
    if plan.get("variant") in (RESERVE_TAIL_VARIANT, NEAR_MISS_TAIL_VARIANT, PAIRED_CE_VARIANT):
        inputs.update({"init.saved_mask_repair": None, "collector.enabled": False,
                       "train.eval_every": RECOVERY_INTERVAL, "train.eval_relative": True,
                       "train.recovery_weight_average_every": RECOVERY_INTERVAL,
                       "train.recovery_average_new_fraction": plan.get("recovery_average_new_fraction"),
                       "train.averaged_recovery_margin_weight": None, "train.label_smoothing_switch": None,
                       "train.full_resolution_after": None, "optim.averaged_recovery_lr": None})
        if not (tip / "recovery_average.pt").is_file():
            raise ValueError(f"The {role} reserve tail lacks its saved recovery average")
    if plan.get("variant") == PAIRED_CE_VARIANT:
        prefix = plan["prefix"][role]
        inputs.update({"train.eval_at_start": False, "train.recovery_prefix": prefix,
                       "train.recovery": {"min_steps": end - prefix["start"], "max_loss": plan["max_loss"], "min_top1": plan["min_top1"]}})
        source = read(parent.parents[1] / "config.json")
        inputs.update({key: source[key] for key in ("seed", "data", "aug", "model")})
    if plan.get("skip_start_eval") is True:
        verify_start_holdout({**plan, "start": train_start}, parent)
        inputs["train.eval_at_start"] = False
    if direct is not None:
        strict_start = direct["strict_from"]
        inputs.update({"train.deterministic_recovery_holdout_start": strict_start, "train.early_holdout_every": 2 * RECOVERY_INTERVAL,
                       "train.early_holdout_until_step": direct["early_until"] if direct["early_until"] < strict_start else None,
                       "train.max_holdout_loss": .72, "train.min_holdout_top1": .82})
    if "grad_accum_steps" in plan:
        inputs["train.grad_accum_steps"] = plan["grad_accum_steps"]
    if "training_seed" in plan:
        inputs["seed"] = plan["training_seed"]
    if "training_crop_scale" in plan:
        inputs["aug.scale"] = plan["training_crop_scale"]
    if "gradient_clip" in plan:
        inputs.update({"optim.clip_grad": plan["gradient_clip"], "optim.clip_grad_before_collect": True})
    if gate is not None:
        inputs["train.recovery"] = {"min_steps": STEPS, "max_steps": gate.max_steps, "max_loss": plan["max_loss"],
                                    "min_top1": plan["min_top1"], "stop_infeasible": True}
        if gate.first_check_top1_slack is not None:
            inputs["train.recovery"]["first_check_top1_slack"] = gate.first_check_top1_slack
    validate_training_inputs(run, inputs)
    metrics = holdout(run)
    witnessed = stages
    witness_options = {}
    if direct is not None:
        every = RECOVERY_INTERVAL
        expected = [*range(train_start + 2 * every, direct["early_until"], 2 * every),
                    *range(direct["early_until"], end + 1, every)]
        if (sorted(metrics) != expected
                or any(not .82 <= row["top1"] <= 1 or not 0 < row["loss"] <= .72 or not 0 < row["t"] < plan["deadline"]
                       or row.get("evaluator") != (DETERMINISTIC_HOLDOUT if step >= strict_start else None)
                       for step, row in metrics.items())):
            raise ValueError("The direct no-cut control lacks its registered safety checks")
        witnessed = [step for step in expected if step > average_from]
        witness_options["deterministic_start"] = strict_start
        stages = holdout_window(end)
    if (complete_checkpoint(run, step).resolve() != tip or not same_checkpoint_masks(parent, tip)
            or not observed_full_recovery(run, average_from, witnessed, deterministic_holdout=True, **witness_options)):
        raise ValueError(f"The {role} tail differs from its fixed mask or deterministic schedule")
    if plan.get("variant") == PAIRED_CE_VARIANT:
        if any(metrics.get(row["step"]) != row for row in plan["prefix"][role]["holdout"]):
            raise ValueError(f"The {role} tail changed a retained deterministic holdout")
        stages = range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL)
    window = {step: metrics[step] for step in stages}
    if not all(math.isfinite(row["top1"]) and 0 < row["loss"] < math.inf for row in window.values()):
        raise ValueError(f"Nonfinite {role} holdout")
    passing_endpoint = step == end or "first_check_top1_slack" in plan and step == start + STEPS
    passed = passing_endpoint and recovery_window_passes(metrics, step, plan["max_loss"], plan["min_top1"])
    result = {"checkpoint": str(tip), "window": list(window.values()), "passed": passed}
    if gate is not None:
        expected = gate.decision(metrics, start, step, RECOVERY_INTERVAL)
        if (expected is None or tracker.get(RECOVERY_DECISION) != expected or passed != (expected["status"] == "passed")
                or passed != (tracker.get(COMPLETE_STEP) == step)
                or step < end and not passed and expected.get("infeasible_step") not in stages):
            raise ValueError("The candidate recovery disagrees with its saved deterministic decision")
        if step < end and not passed:
            result["infeasible_at"] = step
    return result


def pair_result(plan, state, candidate, control):
    configs = [read(Path(row["checkpoint"]).parents[1] / "config.json") for row in (candidate, control)]
    if any(configs[0][key] != configs[1][key] for key in ("seed", "data", "aug", "model", "optim")):
        raise ValueError("The fixed-mask pair used different training settings")
    end = paired_tail_endpoint(plan, candidate)
    if "first_check_top1_slack" in plan and Path(control["checkpoint"]).name != f"step_{end:08d}":
        raise ValueError("The control checkpoint does not match the candidate recovery endpoint")
    paired, window = matched_window({row["step"]: row for row in candidate["window"]},
                                    {row["step"]: row for row in control["window"]}, end)
    checkpoint = Path(candidate["checkpoint"])
    live = physical_nonzeros(checkpoint, plan["total"])
    net = state["live_weights"] - live
    minimum = max(plan.get("minimum_net", 0), math.ceil(.98 * plan["net"]))
    result = {"plan_sha256": recipe_digest(plan), "candidate": candidate, "control": control, "paired": window,
              "live_weights": live, "net": net, "passed": candidate["passed"] and paired and net >= minimum}
    if plan.get("stage2_live") is True:
        parent = Path(plan["parent"])
        if parent != Path(state["checkpoint"]):
            raise ValueError("The fixed-mask Stage 2 pair used a different accepted parent")
        parent_live, parent_halted = stage2_checkpoint_counts(parent)
        candidate_live, candidate_halted = stage2_checkpoint_counts(checkpoint)
        stage2_net = parent_live - candidate_live
        stage2_mask_net = candidate_halted - parent_halted
        result.update(stage2_net=stage2_net, stage2_mask_net=stage2_mask_net)
        result["passed"] = result["passed"] and min(stage2_net, stage2_mask_net) > 0
    return result


def replay_tail(root, work, state, deadline):
    if work.name == "reserve_tail":
        plan, stage = reserve_tail_plan(root, work, state, deadline)
        if read(work / "plan.json") != plan:
            raise ValueError("The reserve continuation has no matching frozen plan")
    else:
        plan = freeze(root, work, state, deadline)
        original_plan = read(work.parent / "progressive_plan.json")
        original = read(work.parent / "progressive_attempt_0.json")
        stage = Stage(**original_plan["stage"])
        if verify_decision(root, original_plan, state, stage, original["candidate"], original["control"]) != original:
            raise ValueError("The original signed cuts or paired checkpoints changed")

    def restore(role):
        if role == "control" and plan.get("variant") == RESERVE_TAIL_VARIANT:
            return verify_tail(Path(plan["control_checkpoint"]), plan, role)
        run = root / tail_run(plan, role)
        return verify_tail(complete_checkpoint(run, plan["end"]).resolve(), plan, role)

    result = pair_result(plan, state, restore("candidate"), restore("control"))
    if not result["passed"] or result != read(work / "result.json"):
        raise ValueError("The fixed-mask continuation has no verified acceptance")
    return plan, stage, result


def tail_policy(plan, stage, result):
    proof = {"tail": True, "plan_sha256": recipe_digest(plan), "decision_sha256": recipe_digest(result), "windows": []}
    if plan.get("variant") == RESERVE_TAIL_VARIANT:
        proof.update(tail_variant=RESERVE_TAIL_VARIANT, work="progressive_v2", registration_sha256=plan["registration_sha256"],
                     stage=asdict(stage), attempt=1, quality_streak=0)
    return proof


def verify_pending_tail(cycle_work, state, pending, cutoff):
    proof = pending["deadline_policy"]["progressive"]
    variant = proof.get("tail_variant")
    if variant not in (None, RESERVE_TAIL_VARIANT):
        raise ValueError("Pending tail acceptance refers to an unknown fixed-mask continuation")
    work = cycle_work / (RESERVE_TAIL_DIRECTORY if variant else TAIL_DIRECTORY)
    recorded = read(work / "plan.json")
    plan, stage, result = replay_tail(cycle_work.parent, work, state, recorded["deadline"])
    if (proof["decision_sha256"] != recipe_digest(result) or proof["plan_sha256"] != recipe_digest(plan)
            or result["candidate"]["checkpoint"] != pending["checkpoint"] or result["net"] != pending["net_removed"]
            or result["live_weights"] != pending["live_weights"] or plan["end"] != pending["step"]
            or variant == RESERVE_TAIL_VARIANT and proof != tail_policy(plan, stage, result)):
        raise ValueError("Pending tail acceptance disagrees with its verified pair")
    return committed_before(cycle_work, pending, plan["deadline"], cutoff=cutoff, filename=COMMIT, check_rename_time=True)


def publish_tail(root, work, state, compute):
    from fast_pruning import pending_dynamic_acceptance
    from pruning_deadline import publish, recent

    cycle_work = work.parent.parent
    reserve = work.name == "reserve_tail"
    if (cycle_work / "accepted.json").exists():
        accepted = pending_dynamic_acceptance(cycle_work, state)
        if accepted is None:
            raise ValueError("The pending tail acceptance has no committed witness")
        variant = accepted.get("deadline_policy", {}).get("progressive", {}).get("tail_variant")
        if reserve != (variant == RESERVE_TAIL_VARIANT):
            raise ValueError("The pending acceptance belongs to a different continuation")
    else:
        plan, stage, result = replay_tail(root, work, state, compute.deadline)
        proof = tail_policy(plan, stage, result)
        picked = {"checkpoint": result["candidate"]["checkpoint"], "step": plan["end"], "budget_per_cut": SIGNED_BUDGET,
                  "cut_cadence": stage.cuts, "reason": "progressive_fixed_mask_tail", "recovery": {
                      "checkpoint": result["candidate"]["checkpoint"], "status": "progressive_verified", "attempt": int(reserve),
                      "recipe": {"max_loss": plan["max_loss"], "min_top1": plan["min_top1"]}}}
        values = {**plan, "prunable_weights": plan["total"]}
        clock = work / "candidate_clock.json"
        if reserve:
            clock = work / "acceptance_cycle_clock.json"
            record(clock, read(work.parent / "progressive_plan.json")["clock"])
        accepted = publish(root, cycle_work, state, values, compute, clock, recent(root, state["cycle"]),
                           {**plan, "wall_start": state["accepted_at"]}, picked,
                           {"active": "progressive", "bounded": True, "progressive": proof})
        if not committed_before(cycle_work, accepted, compute.deadline, filename=COMMIT, check_rename_time=True):
            raise ValueError("The tail acceptance could not commit before its deadline")
    if reserve:
        print(f"Verified reserve-tail acceptance pending at {cycle_work / 'accepted.json'}.", flush=True)
    else:
        record(root / "accepted.json", accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--reserve-tail", action="store_true", help="Continue the v2 reserve against the completed headroom control")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="Replay and publish an already qualified continuation")
    mode.add_argument("--check-plan", action="store_true", help="Verify the reserve-tail inputs without writing or training")
    args = parser.parse_args()
    if args.check_plan and not args.reserve_tail:
        parser.error("--check-plan requires --reserve-tail")
    root = args.root.resolve()
    state = read(root / "accepted.json")
    directory = RESERVE_TAIL_DIRECTORY if args.reserve_tail else TAIL_DIRECTORY
    work = root / f"cycle_{state['cycle']+1:03d}" / directory
    if args.reserve_tail and not args.publish:
        status = read(root / "status.json")
        if status["state"] != "quality_stop" or status["reason"] != QUALITY_STOP_V2:
            raise ValueError("The reserve continuation requires the stopped v2 controller")
        if (work.parent.parent / "accepted.json").exists() or not time.time() < args.deadline < math.inf:
            raise ValueError("The reserve continuation requires time before cutoff and no pending acceptance")
        if (work / "result.json").exists():
            raise ValueError("The reserve continuation already finished")
    if args.check_plan:
        plan, _ = reserve_tail_plan(root, work, state, args.deadline)
        print(plan, flush=True)
        return
    work.mkdir(exist_ok=True)
    if not args.publish and (work / "result.json").exists():
        raise ValueError("The fixed-mask continuation already finished")
    with ComputeBudget(root / "compute.json", WEEK_SECONDS, deadline=args.deadline) as compute:
        if args.publish:
            publish_tail(root, work, state, compute)
            return
        if args.reserve_tail:
            plan, _ = reserve_tail_plan(root, work, state, args.deadline)
            if not (work / "plan.json").exists():
                record(work / "plan.json", plan)
        else:
            plan = freeze(root, work, state, args.deadline)
        moved = arm(root, work, plan, compute, "candidate")
        result = {"plan_sha256": recipe_digest(plan), "candidate": moved, "passed": False}
        if moved["passed"]:
            if args.reserve_tail:
                control = verify_tail(Path(plan["control_checkpoint"]), plan, "control")
            else:
                control = arm(root, work, plan, compute, "control")
            result = pair_result(plan, state, moved, control)
        record(work / "result.json", result)
        print(f"Progressive tail qualified: {result['passed']}. Evidence: {work / 'result.json'}", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_campaign)
    main()
