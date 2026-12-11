"""Recover a completed progressive cut using one additional paired fixed-mask window."""

import argparse
import math
import signal
from pathlib import Path

from fast_pruning import train
from pruning_bounded import observed_full_recovery
from pruning_campaign import check_resources, stop_campaign, validate_training_inputs
from pruning_compute import ComputeBudget
from pruning_pilot import complete_checkpoint, holdout, same_checkpoint_masks
from pruning_profile_study import matched_window
from pruning_progressive import (
    COMMIT,
    MIN_FREE,
    SIGNED_BUDGET,
    Stage,
    activity,
    physical_nonzeros,
    read,
    recipe_digest,
    record,
    timed_phase,
    verify_decision,
)
from pruning_sustained import committed_before
from pruning_week import WEEK_SECONDS

from sparsify.train.recovery import RECOVERY_INTERVAL, recovery_window_passes

STEPS = 3 * RECOVERY_INTERVAL
TAIL_DIRECTORY = "progressive/dec11_tail"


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
            "comparison_sha256": recipe_digest(trial)}
    path = work / "plan.json"
    if path.is_file():
        if read(path) != plan:
            raise ValueError("The saved fixed-mask continuation has different inputs")
    else:
        if verify_decision(root, original_plan, state, stage, trial["candidate"], trial["control"]) != trial:
            raise ValueError("The original progressive comparison failed evidence replay")
        record(path, plan)
    return plan


def arm(root, work, plan, compute, role):
    start, end = plan["start"], plan["end"]
    parent = Path(plan["sources"][role])
    label = f"dec11_tail_{role}"
    run = f"fast_c{plan['cycle']:03d}_progressive_{label}"
    time_left = timed_phase(work, compute, role, 1100)
    options = {"fixed_recovery_average_start": start, "recovery_weight_average_every": RECOVERY_INTERVAL,
               "skip_fixed_mask_collection": True, "eval_relative": True, "deterministic_recovery_holdout": True,
               "train_img_size": 224, "model_drop_rate": .2, "label_smoothing": 0., "timeout": time_left}
    tip = activity(work, plan, label, train, run, root, parent, None, start, end - start, lr=plan["lr"],
                   training_options=options, before_launch=lambda: check_resources(root, minimum_free=MIN_FREE))
    return verify_tail(tip, plan, role)


def verify_tail(tip, plan, role):
    start, end = plan["start"], plan["end"]
    parent = Path(plan["sources"][role])
    run = tip.parents[1]
    stages = list(range(start + RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
    validate_training_inputs(run, {"init.ckpt": str(parent), "init.damage": None, "init.selection": None,
                                  "prune.enabled": False, "defrost.enabled": False, "optim.lr": plan["lr"],
                                  "optim.schedule": "constant", "data.eval_splits": ["holdout"], "train.steps": end - start,
                                  "model.drop_rate": .2, "aug.train_img_size": 224, "aug.smoothing": 0.})
    if (complete_checkpoint(run, end).resolve() != tip or not same_checkpoint_masks(parent, tip)
            or not observed_full_recovery(run, start, stages, deterministic_holdout=True)):
        raise ValueError(f"The {role} tail differs from its fixed mask or deterministic schedule")
    metrics = holdout(run)
    window = {step: metrics[step] for step in stages}
    if not all(math.isfinite(row["top1"]) and 0 < row["loss"] < math.inf for row in window.values()):
        raise ValueError(f"Nonfinite {role} holdout")
    return {"checkpoint": str(tip), "window": list(window.values()),
            "passed": recovery_window_passes(metrics, end, plan["max_loss"], plan["min_top1"])}


def pair_result(plan, state, candidate, control):
    configs = [read(Path(row["checkpoint"]).parents[1] / "config.json") for row in (candidate, control)]
    if any(configs[0][key] != configs[1][key] for key in ("seed", "data", "aug", "model", "optim")):
        raise ValueError("The fixed-mask pair used different training settings")
    paired, window = matched_window({row["step"]: row for row in candidate["window"]},
                                    {row["step"]: row for row in control["window"]}, plan["end"])
    live = physical_nonzeros(Path(candidate["checkpoint"]), plan["total"])
    net = state["live_weights"] - live
    return {"plan_sha256": recipe_digest(plan), "candidate": candidate, "control": control, "paired": window,
            "live_weights": live, "net": net, "passed": candidate["passed"] and paired and net >= math.ceil(.98 * plan["net"])}


def replay_tail(root, work, state, deadline):
    plan = freeze(root, work, state, deadline)
    original_plan = read(work.parent / "progressive_plan.json")
    original = read(work.parent / "progressive_attempt_0.json")
    stage = Stage(**original_plan["stage"])
    if verify_decision(root, original_plan, state, stage, original["candidate"], original["control"]) != original:
        raise ValueError("The original signed cuts or paired checkpoints changed")

    def restore(role):
        run = root / f"fast_c{plan['cycle']:03d}_progressive_dec11_tail_{role}"
        return verify_tail(complete_checkpoint(run, plan["end"]).resolve(), plan, role)

    result = pair_result(plan, state, restore("candidate"), restore("control"))
    if not result["passed"] or result != read(work / "result.json"):
        raise ValueError("The fixed-mask continuation has no verified acceptance")
    return plan, stage, result


def verify_pending_tail(cycle_work, state, pending, cutoff):
    work = cycle_work / TAIL_DIRECTORY
    recorded = read(work / "plan.json")
    plan, _, result = replay_tail(cycle_work.parent, work, state, recorded["deadline"])
    proof = pending["deadline_policy"]["progressive"]
    if (proof["decision_sha256"] != recipe_digest(result) or proof["plan_sha256"] != recipe_digest(plan)
            or result["candidate"]["checkpoint"] != pending["checkpoint"] or result["net"] != pending["net_removed"]
            or result["live_weights"] != pending["live_weights"] or plan["end"] != pending["step"]):
        raise ValueError("Pending tail acceptance disagrees with its verified pair")
    return committed_before(cycle_work, pending, plan["deadline"], cutoff=cutoff, filename=COMMIT, check_rename_time=True)


def publish_tail(root, work, state, compute):
    from fast_pruning import pending_dynamic_acceptance
    from pruning_deadline import publish, recent

    cycle_work = work.parent.parent
    if (cycle_work / "accepted.json").exists():
        accepted = pending_dynamic_acceptance(cycle_work, state)
        if accepted is None:
            raise ValueError("The pending tail acceptance has no committed witness")
    else:
        plan, stage, result = replay_tail(root, work, state, compute.deadline)
        proof = {"tail": True, "plan_sha256": recipe_digest(plan), "decision_sha256": recipe_digest(result), "windows": []}
        picked = {"checkpoint": result["candidate"]["checkpoint"], "step": plan["end"], "budget_per_cut": SIGNED_BUDGET,
                  "cut_cadence": stage.cuts, "reason": "progressive_fixed_mask_tail", "recovery": {
                      "checkpoint": result["candidate"]["checkpoint"], "status": "progressive_verified", "attempt": 0,
                      "recipe": {"max_loss": plan["max_loss"], "min_top1": plan["min_top1"]}}}
        values = {**plan, "prunable_weights": plan["total"]}
        accepted = publish(root, cycle_work, state, values, compute, work / "candidate_clock.json", recent(root, state["cycle"]),
                           {**plan, "wall_start": state["accepted_at"]}, picked,
                           {"active": "progressive", "bounded": True, "progressive": proof})
        if not committed_before(cycle_work, accepted, compute.deadline, filename=COMMIT, check_rename_time=True):
            raise ValueError("The tail acceptance could not commit before its deadline")
    record(root / "accepted.json", accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--publish", action="store_true", help="Replay and publish an already qualified continuation")
    args = parser.parse_args()
    root = args.root.resolve()
    state = read(root / "accepted.json")
    work = root / f"cycle_{state['cycle']+1:03d}" / TAIL_DIRECTORY
    work.mkdir(exist_ok=True)
    if not args.publish and (work / "result.json").exists():
        raise ValueError("The fixed-mask continuation already finished")
    with ComputeBudget(root / "compute.json", WEEK_SECONDS, deadline=args.deadline) as compute:
        if args.publish:
            publish_tail(root, work, state, compute)
            return
        plan = freeze(root, work, state, args.deadline)
        moved = arm(root, work, plan, compute, "candidate")
        result = {"plan_sha256": recipe_digest(plan), "candidate": moved, "passed": False}
        if moved["passed"]:
            control = arm(root, work, plan, compute, "control")
            result = pair_result(plan, state, moved, control)
        record(work / "result.json", result)
        print(f"Progressive tail qualified: {result['passed']}. Evidence: {work / 'result.json'}", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_campaign)
    main()
