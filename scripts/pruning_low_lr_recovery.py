"""Stage a matched low-LR recovery from a rejected averaged production cycle."""

import argparse
import fcntl
import hashlib
import math
from copy import deepcopy
from pathlib import Path

from fast_pruning import (
    acceptable,
    compression,
    pending_dynamic_acceptance,
    terminal_recovery,
)
from pruning_bounded import observed_full_recovery, same_checkpoint_masks
from pruning_campaign import complete_metric_lines
from pruning_compute import ComputeBudget
from pruning_deadline import publish, read, recent, record
from pruning_pilot import complete_checkpoint, holdout
from pruning_profile_study import matched_window
from pruning_sustained import (
    AVERAGED_QUALITY_STOP,
    REGISTRATION_VERSION,
    published_sustained_policy,
    recipe_digest,
    registered_arm_label,
)

from sparsify.train.recovery import RECOVERY_INTERVAL

RECEIPT = "sustained_low_lr_acceptance.json"
MAXIMUM_SECONDS = 4550


def constant_rate(source, run):
    config = deepcopy(source)
    config.update(run=run, device="cuda:0")
    optim = config["optim"]
    optim.update(lr=optim.pop("recovery_lr"), schedule="constant")
    del optim["recovery_switch_step"]
    return config


def original_comparison(work, state):
    plan, journal, control, settings = (read(work / name) for name in (
        "sustained_average_plan.json", "sustained_average_arms.json", "sustained_average_precontrol_result.json",
        "bounded_settings.json",
    ))
    deadline, start = plan["deadline"], state["step"]
    parent = state["checkpoint"]
    identity, registration = plan["identity"], plan["registration"]
    average = identity["averaging"]
    recipes = [*plan["recipes"], plan["reserve"]]
    if (registration["version"] != REGISTRATION_VERSION or registration != settings["sustained_window"]
            or recipe_digest(registration) != plan["registration_sha256"] or plan["parent"] != parent
            or registration["deadline"] != deadline or journal["plan_sha256"] != recipe_digest(plan)
            or (control["source"], control["start"], control["end"], control["deadline"]) != (parent, start, average["end"], deadline)
            or len(control["controls"]) != 1 or len(recipes) != 2 or recipes[1] is None
            or len(journal["arms"]) != len(recipes) or average["interval"] != RECOVERY_INTERVAL
            or average.get("staged_endpoint") is not None):
        raise ValueError("Low-LR recovery requires the original rejected two-arm plan and its full reference")
    for recipe, entry in zip(recipes, journal["arms"], strict=True):
        if (entry["recipe"] != recipe or entry["label"] != registered_arm_label(plan, recipe)
                or entry["target"] != recipe["target"] or entry["candidate"] is not None
                or entry["passed"] is not False or entry["reason"] != "holdout"):
            raise ValueError("Low-LR recovery requires two measured holdout rejections")

    root = work.parent
    arm_name = f"bounded_{journal['arms'][0]['label']}_{identity['method']}"
    rejected = read(work / arm_name / "arm.json")
    run = f"fast_c{state['cycle'] + 1:03d}_deadline_{arm_name}"
    recipe = recipes[0]
    if (rejected["run"], rejected["source"], rejected["target"], rejected["checkpoint"]) != (run, parent, recipe["target"], None):
        raise ValueError("Low-LR recovery changed the rejected candidate")
    candidate = read(root / run / "config.json")
    reference = read(Path(control["controls"][0]["checkpoint"]).parents[1] / "config.json")
    optim = candidate["optim"]
    limits = candidate["train"]["recovery"]
    if (optim != reference["optim"] or optim["schedule"] != "step_recovery"
            or (optim["lr"], optim["recovery_lr"], optim["recovery_switch_step"]) != (1.5e-5, 7.5e-6, start + 1250)
            or any(config["init"]["ckpt"] != parent or config["data"]["eval_splits"] != ["holdout"]
                   for config in (candidate, reference))
            or candidate["train"].get("staged_endpoint") is not None
            or any(limits[key] != settings[key] for key in ("max_loss", "min_top1"))):
        raise ValueError("Low-LR recovery has different original training or holdout settings")
    return plan, journal, recipe, rejected, candidate, reference


def replay_comparison(work, state, trial):
    plan, journal, recipe, original_arm, original_candidate, original_reference = original_comparison(work, state)
    start = state["step"]
    prefix = f"fast_c{state['cycle'] + 1:03d}_diagnostic_low_lr"
    candidate_cfg = constant_rate(original_candidate, prefix)
    gate = candidate_cfg["train"]["recovery"]
    del gate["paired_holdout"]
    opening = original_arm["bounded_cut"]
    pack = Path(opening["pack"])
    pack_receipt = read(pack.with_suffix(".json"))
    if ((original_candidate["prune"]["bounded_pack"], original_candidate["prune"]["bounded_digest"]) != (str(pack), opening["sha256"])
            or (pack_receipt["source"], pack_receipt["target"], pack_receipt["sha256"])
            != (state["checkpoint"], recipe["target"], opening["sha256"])):
        raise ValueError("Low-LR recovery changed the registered opening selection")
    with pack.open("rb") as stream:
        pack_file_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = plan["identity"]
    average = identity["averaging"]
    frozen = {"source": state["checkpoint"], "start": start, "end": average["end"], "deadline": plan["deadline"],
              "first_lr": candidate_cfg["optim"]["lr"], "first_pack_sha256": opening["sha256"],
              "first_pack_file_sha256": pack_file_digest, "failed_plan_sha256": recipe_digest(plan),
              "failed_arms_sha256": recipe_digest(journal), "candidate_config_sha256": recipe_digest(candidate_cfg),
              "reference_original_config_sha256": recipe_digest(original_reference), "maximum_seconds": MAXIMUM_SECONDS}
    result = read(trial / "result.json")
    step, seconds = result["step"], result["seconds"]
    every = RECOVERY_INTERVAL
    steps = range(step - 2 * every, step + 1, every)
    if (read(trial / "plan.json") != frozen or result["plan_sha256"] != recipe_digest(frozen)
            or result["passed"] is not True or result["absolute_passed"] is not True
            or not math.isfinite(seconds) or not 0 < seconds <= MAXIMUM_SECONDS
            or not average["start"] < steps[0] <= step <= average["end"] or (step - start) % every):
        raise ValueError("Low-LR recovery has no passing result within its original averaging and time bounds")

    reference_cfg = constant_rate(original_reference, f"{prefix}_control")
    reference_cfg["train"].update(steps=step - start, ckpt_every=step - start)
    candidate, reference = (complete_checkpoint(trial / cfg["run"], step).resolve() for cfg in (candidate_cfg, reference_cfg))
    for cp, key, cfg in ((candidate, "candidate", candidate_cfg), (reference, "reference", reference_cfg)):
        if str(cp) != result[key] or read(cp.parents[1] / "config.json") != cfg:
            raise ValueError(f"Low-LR {key} has a different endpoint or training configuration")
    run = candidate.parents[1]
    control_run = reference.parents[1]
    outcome = terminal_recovery(run, step)
    history = holdout(run)
    paired, window = matched_window(history, holdout(control_run), step)
    if (not acceptable(run, step, gate["max_loss"], gate["min_top1"]) or outcome != result["outcome"]
            or outcome["status"] != "passed" or history[step] != result["candidate_holdout"]
            or (paired, window) != (True, result["window"])
            or not observed_full_recovery(run, average["start"], steps, moving=True)
            or not observed_full_recovery(control_run, average["start"], steps)
            or not same_checkpoint_masks(Path(state["checkpoint"]), reference)):
        raise ValueError("Low-LR recovery failed the measured absolute, paired or reference-mask checks")

    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in rows if row["kind"] == "prune"]
    returns = [row for row in rows if row["kind"] == "defrost"]
    cadence, ratio, target = identity["cut_cadence"], identity["defrost_ratio"], recipe["target"]
    counts = [row["pos_n"] for row in cuts]
    restored = [row["restored"] for row in returns]
    physical = sum(counts) - sum(restored)
    settings = read(work / "bounded_settings.json")
    net = state["live_weights"] - round(settings["prunable_weights"] / compression(run, step))
    floor = math.ceil(.98 * cadence * (target - round(ratio * target)))
    if (len(cuts) != cadence or len(returns) != cadence
            or (cuts[0]["step"], cuts[0].get("first_mask_sha256"), counts[0]) != (start, opening["sha256"], target)
            or any(not 0 < n <= target or cut.get("neg_n", 0) != 0 for n, cut in zip(counts, cuts, strict=True))
            or any(not 0 <= restored_count <= round(ratio * cut_count)
                   for restored_count, cut_count in zip(restored, counts, strict=True))
            or sum(counts) < math.ceil(.98 * target * cadence) or min(net, physical) < floor
            or net < candidate_cfg["train"]["bounded_minimum_net"] or net != result["net_removed"]):
        raise ValueError("Low-LR recovery did not deliver the registered net pruning dose")

    recovery = deepcopy(original_arm["recovery"])
    recovery.update(step=step, steps=outcome["offset"], checkpoint=str(candidate), run=run.name,
                    status="passed", censored=False, outcome=outcome)
    recovery["recipe"].update(training_lr=frozen["first_lr"], extension_lr=frozen["first_lr"], recovery_profile="low")
    del recovery["recipe"]["paired_holdout"]
    arm = {**original_arm, "checkpoint": str(candidate), "step": step, "run": run.name, "net": net, "seconds": seconds,
           "rate": net * 3600 / seconds, "reason": "matched_low_lr_recovery", "recovery_profile": "low",
           "recovery": recovery, "cuts": cuts, "defrosts": returns}
    proof = {"trial": str(trial), "plan_sha256": recipe_digest(frozen), "result_sha256": recipe_digest(result)}
    cycle = state["cycle"] + 1
    decision = {**plan, "phase": "pilot", "paired": True, "winner": target, "winner_recipe": recipe,
                "comparison_completed": True, "comparison_qualified": True, "qualification": "low_lr_recovery_passed",
                "last_trial_cycle": cycle, "pilot_anchor": cycle, "calendar_anchor": cycle, "qualified_windows": 0,
                "last_window_cycle": None, "repair_rate": None, "feasible_milestone": None, "incomplete_trials": 0,
                "pace": None, "pace_trial_dose_bracket": None, "averaging": average, "low_lr_recovery_sha256": recipe_digest(proof)}
    return arm, decision, proof


def registered_low_lr_decision(work, state):
    receipt = read(work / RECEIPT)
    arm, decision, proof = replay_comparison(work, state, Path(receipt["trial"]))
    if proof != receipt:
        raise ValueError("The registered low-LR recovery evidence has changed")
    return arm, decision


def stage_low_lr_acceptance(root, trial, compute):
    state, stop, settings = (read(root / name) for name in ("accepted.json", "status.json", "settings.json"))
    work = root / f"cycle_{state['cycle'] + 1:03d}"
    if (stop["state"], stop["reason"], stop["deadline"]) != ("quality_stop", AVERAGED_QUALITY_STOP, compute.deadline):
        raise ValueError("The current campaign is not at the registered averaged quality stop")
    bounded = read(work / "bounded_plan.json")
    if (bounded["cycle"], bounded["source"], bounded["deadline"]) != (state["cycle"] + 1, state["checkpoint"], compute.deadline):
        raise ValueError("The original cycle plan has a different parent or deadline")
    chosen, decision, proof = replay_comparison(work, state, trial.resolve())
    if decision["registration"] != settings["sustained_window"] or decision["deadline"] != compute.deadline:
        raise ValueError("The low-LR comparison has a different campaign registration or deadline")
    policy = {**state["deadline_policy"], "recovery_profile": "low", "sustained": published_sustained_policy(decision)}
    if policy["dose"]["target"] != chosen["target"]:
        raise ValueError("The low-LR comparison changed the incumbent pruning dose")
    if (work / "accepted.json").is_file():
        pending = pending_dynamic_acceptance(work, state)
        if pending and pending["deadline_policy"] == policy and pending["checkpoint"] == chosen["checkpoint"]:
            return pending
        raise ValueError("This cycle already has a different pending acceptance")
    path = work / RECEIPT
    if path.is_file() and read(path) != proof:
        raise ValueError("This cycle already has different staged low-LR evidence")
    if not path.is_file():
        record(path, proof)
    return publish(root, work, state, settings, compute, work / "bounded_clock.json", recent(root, state["cycle"]),
                   bounded, chosen, policy)


def main():
    from datetime import datetime

    from pruning_week import WEEK_SECONDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    deadline = datetime.fromisoformat(read(root / "settings.json")["run_until"]).timestamp()
    with Path("runs/cadence189_inputs/gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ComputeBudget(root / "compute.json", WEEK_SECONDS, deadline=deadline) as compute:
            stage_low_lr_acceptance(root, args.trial, compute)


if __name__ == "__main__":
    main()
