"""Accept a paired pruning recovery from the completed fixed-mask reference."""

import argparse
import fcntl
import hashlib
import math
import time
from datetime import datetime
from pathlib import Path

from fast_pruning import (
    acceptable,
    pending_dynamic_acceptance,
    terminal_recovery,
    verify_control_anchor,
)
from pruning_bounded import (
    control_schedule,
    observed_full_recovery,
    retains_cut_dose,
    same_checkpoint_masks,
)
from pruning_campaign import BOUNDED_SCHEDULE, complete_metric_lines
from pruning_compute import ComputeBudget
from pruning_deadline import (
    CADENCE,
    bounded_cut_fits_limits,
    carried_cuts_fit_budget,
    publish,
    read,
    recent,
    record,
)
from pruning_pilot import complete_checkpoint, holdout
from pruning_profile_study import matched_window
from pruning_reconstruction import calibration_receipt
from pruning_sustained import (
    AVERAGED_QUALITY_STOP,
    REGISTRATION_VERSION,
    published_sustained_policy,
    recipe_digest,
    registered_arm_label,
)

from sparsify.train.recovery import RECOVERY_INTERVAL

RECEIPT = "sustained_reanchored_acceptance.json"
MAXIMUM_SECONDS = 4450
OPENING_FIELDS = (
    "row_cut_fraction", "first_row_cut_fraction_max", "emphasize_signed_strength",
    "minimize_signed_spend", "signed_spend_margin", "activation_residual",
)


def comparison_plan(work, state):
    original, journal, control, settings = (read(work / name) for name in (
        "sustained_average_plan.json", "sustained_average_arms.json",
        "sustained_average_control_tail_result.json", "bounded_settings.json",
    ))
    parent, deadline = state["checkpoint"], original["deadline"]
    registration, identity = original["registration"], original["identity"]
    recipes = [*original["recipes"], original["reserve"]]
    average = identity["averaging"]
    if (original["parent"] != parent or registration != settings["sustained_window"]
            or registration["version"] != REGISTRATION_VERSION or registration["deadline"] != deadline
            or original["registration_sha256"] != recipe_digest(registration)
            or journal["plan_sha256"] != recipe_digest(original) or len(recipes) != 2 or recipes[1] is None
            or len(journal["arms"]) != 2 or average["interval"] != RECOVERY_INTERVAL
            or average.get("staged_endpoint") is None):
        raise ValueError("Reanchoring requires two registered staged arms and their completed reference")
    cycle = state["cycle"] + 1
    arms = []
    for recipe, entry in zip(recipes, journal["arms"], strict=True):
        label = registered_arm_label(original, recipe)
        name = f"bounded_{label}_{identity['method']}"
        arm = read(work / name / "arm.json")
        if ((entry["recipe"], entry["label"], entry["target"]) != (recipe, label, recipe["target"])
                or entry["passed"] is not False or entry["reason"] != "holdout" or entry["candidate"] is not None
                or (arm["run"], arm["source"], arm["target"], arm["checkpoint"])
                != (f"fast_c{cycle:03d}_deadline_{name}", parent, recipe["target"], None)):
            raise ValueError("Reanchoring requires two measured holdout rejections")
        arms.append(arm)

    anchor = Path(control["control"]).resolve()
    step = verify_control_anchor(work.parent, state, anchor)
    if ((control["source"], control["deadline"], control["end"]) != (parent, deadline, step)
            or step != average["end"] or not same_checkpoint_masks(Path(parent), anchor)):
        raise ValueError("The completed fixed-mask reference differs from the original pruning plan")
    quality = holdout(anchor.parents[1], through_step=step)[step]
    if quality["top1"] < settings["min_top1"] + .002 or quality["loss"] > state["holdout"]["loss"] + .001:
        raise ValueError("The completed fixed-mask reference lacks the required holdout margin")
    old_dose = state["deadline_policy"]["dose"]
    target = (6 * old_dose["target"] + 4) // 5
    cadence, ratio = settings["cut_cadence"], settings["defrost_ratio"]
    old_cuts = arms[0]["cuts"][1:]
    if (identity["method"] != "curvature" or (cadence, ratio) != (15, .3)
            or recipes[0]["target"] != old_dose["target"] or len(old_cuts) != cadence - 1
            or any(row.get("pos_larger_target") != target or row.get("pos_larger_minimum_spend") is None
                   or not 0 < row["pos_larger_minimum_spend"] <= row["pos_selection_cap"] for row in old_cuts)):
        raise ValueError("The original moving cuts do not support the proposed signed dose")
    options = {key: value for key, value in arms[0]["bounded_cut"].items() if key not in ("pack", "sha256", "risk_cap")}
    plan = {"cycle": cycle, "accepted": parent, "anchor": str(anchor), "anchor_step": step, "anchor_holdout": quality,
            "deadline": deadline, "dose": {**old_dose, "target": target}, "cut_cadence": cadence, "defrost_ratio": ratio,
            "minimum_net": math.ceil(.98 * cadence * (target - round(ratio * target))), "opening_and_live_options": options,
            "recovery_profile": settings["recovery_profile"], "lr": settings["extension_lr"], "first_possible_end": step + 3000,
            "ceiling": step + 3750, "averaging_start": step + 2250, "max_loss": settings["max_loss"], "min_top1": settings["min_top1"],
            "maximum_occupied_seconds": MAXIMUM_SECONDS, "failed_plan_sha256": recipe_digest(original)}
    return plan, original, settings


def longer_window_plan(work, state):
    base, original, settings = comparison_plan(work, state)
    initial = work.parent / f"c{base['cycle']:03d}_reanchored_comparison"
    previous = read(initial / "result.json")
    arm = previous["arm"]
    ratio = base["defrost_ratio"]
    prior_target, prior_cadence = base["dose"]["target"], base["cut_cadence"]
    if (read(initial / "plan.json") != base or previous["plan_sha256"] != recipe_digest(base)
            or previous["dose_passed"] is not False or previous["paired_passed"] is not False
            or arm["checkpoint"] is not None or arm["source"] != base["anchor"] or arm["target"] != prior_target
            or arm["recovery"]["status"] not in ("trend_stop", "ceiling")
            or not retains_cut_dose(arm["cuts"], prior_target, prior_cadence, .98) or len(arm["defrosts"]) != prior_cadence
            or sum(row["pos_n"] for row in arm["cuts"]) - sum(row["restored"] for row in arm["defrosts"]) < base["minimum_net"]):
        raise ValueError("The shorter gradient windows must first deliver the dose and miss the absolute holdout gate")
    target = prior_target * prior_cadence // CADENCE
    nominal = CADENCE * (target - round(ratio * target))
    interval, offset, _ = BOUNDED_SCHEDULE[CADENCE]
    plan = {**base, "dose": {**base["dose"], "target": target}, "cut_cadence": CADENCE,
            "minimum_net": math.ceil(.98 * nominal), "nominal_net": nominal, "interval": interval,
            "return_offset": offset, "previous_result_sha256": recipe_digest(previous)}
    return plan, original, {**settings, "cut_cadence": CADENCE}


def verified_opening(trial, plan, settings, arm, cfg):
    pack = trial / "signed_calibration/calibration.pt"
    pruning_config = Path(plan["accepted"]).parents[1] / "config.json"
    pruning = read(pruning_config)["prune"]
    floor, groups = pruning["noise_floor"], pruning["exclude_groups"]
    inputs = {"plan_sha256": recipe_digest(plan), "pruning_config": str(pruning_config), "signed_floor": floor,
              "exclude_groups": groups}
    if read(trial / "signed_calibration_inputs.json") != inputs or not 0 < floor < math.inf:
        raise ValueError("The registered signed floor or eligible groups changed")
    options, dose = plan["opening_and_live_options"], plan["dose"]
    receipt = calibration_receipt(pack, plan["anchor"], dose["budget"], dose["target"], dose["risk_cap"],
                                  block=True, curvature=True, pruning_config=pruning_config,
                                  train_img_size=settings.get("bounded_train_img_size"),
                                  **{key: options[key] for key in OPENING_FIELDS if key in options})
    with pack.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (receipt["sha256"] != digest or receipt["initial_cut"]["noise_floor"] != floor
            or receipt.get("model_drop_rate") != settings.get("bounded_drop_rate")
            or receipt.get("label_smoothing") != settings.get("bounded_label_smoothing")
            or arm["bounded_cut"] != {**options, "pack": str(pack), "sha256": digest, "risk_cap": dose["risk_cap"]}
            or (cfg["bounded_pack"], cfg["bounded_digest"], cfg["noise_floor"], cfg["exclude_groups"])
            != (str(pack), digest, floor, groups)):
        raise ValueError("The reanchored arm changed the frozen opening selection")
    return digest, floor


def verify_cut_events(run, arm, plan, digest, floor):
    dose, cadence, ratio = plan["dose"], plan["cut_cadence"], plan["defrost_ratio"]
    target, budget, risk = (dose[key] for key in ("target", "budget", "risk_cap"))
    rows = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]
    cuts = [row for row in rows if row["kind"] == "prune"]
    returns = [row for row in rows if row["kind"] == "defrost"]
    interval, offset, _ = BOUNDED_SCHEDULE[cadence]
    expected = [plan["anchor_step"] + interval * i for i in range(cadence)]
    options = plan["opening_and_live_options"]
    valid_budget = (carried_cuts_fit_budget(cuts, budget, target, risk, carry_multiplier=options.get("carry_multiplier"),
                                          signed_spend_margin=options.get("signed_spend_margin", 0.)) if options.get("budget_carry")
                    else all(bounded_cut_fits_limits(row, budget, target, risk) for row in cuts))
    if ([row["step"] for row in cuts] != expected or [row["step"] for row in returns] != [at + offset for at in expected]
            or not retains_cut_dose(cuts, target, cadence, .98) or not valid_budget
            or cuts[0].get("first_mask_sha256") != digest
            or any(row["method"] != "curvature" or row["noise_floor"] != floor for row in cuts)
            or any(not 0 <= restored["restored"] <= round(cut["pos_n"] * ratio)
                   for cut, restored in zip(cuts, returns, strict=True))
            or len(arm["cuts"]) != cadence or len(arm["defrosts"]) != cadence
            or any(any(event.get(key) != value for key, value in saved.items())
                   for event, saved in zip([*cuts, *returns], [*arm["cuts"], *arm["defrosts"]], strict=True))
            or sum(row["pos_n"] for row in cuts) - sum(row["restored"] for row in returns) < plan["minimum_net"]
            or arm["net"] < plan["minimum_net"]):
        raise ValueError("The reanchored arm did not deliver the registered signed removal dose")


def verify_pair(work, trial, plan, settings, arm):
    root = work.parent
    start, boundary, end = plan["anchor_step"], plan["averaging_start"], arm["step"]
    every = RECOVERY_INTERVAL
    candidate = Path(arm["checkpoint"])
    run = root / arm["run"]
    if (not plan["first_possible_end"] <= end <= plan["ceiling"] or (end - start) % every
            or complete_checkpoint(run, end).resolve() != candidate):
        raise ValueError("The reanchored candidate has a different recovery endpoint")
    pair = read(trial / f"{arm['run']}_pair.json")
    control = Path(pair["control"])
    reference = control.parents[1]
    schedule = control_schedule(settings, start)[0]
    if ((pair["source"], pair["control_prefix"], pair["checkpoint"], pair["control_coverage_end"], pair["averaging_start"])
            != (plan["anchor"], plan["anchor"], str(candidate), end, boundary)
            or pair.get("control_schedule") != schedule.get("control_schedule") or reference.parent != root
            or complete_checkpoint(reference, end).resolve() != control):
        raise ValueError("The matched control differs from the reanchored parent or horizon")
    moving, fixed = (read(directory / "config.json") for directory in (run, reference))
    training = moving["train"]
    gate = training["recovery"]
    if (any(moving[key] != fixed[key] for key in ("device", "seed", "data", "model", "aug", "optim"))
            or moving["data"]["eval_splits"] != ["holdout"] or moving["optim"]["schedule"] != "constant"
            or moving["optim"]["lr"] != plan["lr"] or moving["init"] != fixed["init"] or moving["init"]["ckpt"] != plan["anchor"]
            or any(fixed[group]["enabled"] is not False for group in ("prune", "defrost", "collector"))
            or not moving["prune"]["enabled"] or not moving["defrost"]["enabled"] or moving["defrost"]["ratio"] != plan["defrost_ratio"]
            or training["steps"] != plan["ceiling"] - start or fixed["train"]["steps"] != end - start
            or training.get("staged_endpoint") is not None or "paired_holdout" in gate
            or training["moving_recovery_average_start"] != boundary or training["bounded_minimum_net"] != plan["minimum_net"]
            or (gate["min_steps"], gate["max_loss"], gate["min_top1"])
            != (plan["first_possible_end"] - start, plan["max_loss"], plan["min_top1"])
            or any(cfg["train"]["recovery_weight_average_every"] != every or cfg["train"]["eval_every"] != every for cfg in (moving, fixed))):
        raise ValueError("The reanchored arm and its control used different training or holdout settings")
    digest, floor = verified_opening(trial, plan, settings, arm, moving["prune"])
    verify_cut_events(run, arm, plan, digest, floor)
    steps = range(end - 2 * every, end + 1, every)
    if (terminal_recovery(run, end)["status"] != "passed" or not acceptable(run, end, plan["max_loss"], plan["min_top1"])
            or not observed_full_recovery(run, boundary, steps, moving=True) or not observed_full_recovery(reference, boundary, steps)
            or not same_checkpoint_masks(Path(plan["anchor"]), control)
            or pair["passed"] is not True or matched_window(holdout(run), holdout(reference), end) != (True, pair["window"])):
        raise ValueError("The reanchored arm failed the measured absolute, paired or fixed-mask checks")
    return pair


def replay_comparison(work, state, *, longer_windows=False):
    cycle = state["cycle"] + 1
    directory = "longer_gradient_comparison" if longer_windows else "reanchored_comparison"
    trial = work.parent / f"c{cycle:03d}_{directory}"
    planner = longer_window_plan if longer_windows else comparison_plan
    plan, original, settings = planner(work, state)
    digest = recipe_digest(plan)
    result = read(trial / "result.json")
    clock = read(trial / "clock.json")
    seconds, finished = result["occupied_seconds"], result["finished_at"]
    if (read(trial / "plan.json") != plan or result["plan_sha256"] != digest or clock["plan_sha256"] != digest
            or result["dose_passed"] is not True or result["paired_passed"] is not True
            or not 0 <= clock["start_occupied"] < math.inf or not 0 < seconds <= plan["maximum_occupied_seconds"]
            or not state["accepted_at"] < finished < plan["deadline"] or finished > time.time()):
        raise ValueError("There is no passing reanchored comparison within the registered deadline and allowance")
    target = plan["dose"]["target"]
    ranking = "long_window" if longer_windows else "signed_floor"
    label = f"reanchored_{target}_{ranking}_curvature"
    arm = read(trial / label / "arm.json")
    if (arm != result["arm"] or not arm["checkpoint"] or not 0 < arm["seconds"] <= seconds
            or (arm["run"], arm["source"], arm["mode"], arm["target"], arm["budget_per_cut"], arm["negative_ratio"],
                arm.get("cut_cadence", CADENCE), arm["defrost_ratio"])
            != (f"fast_c{cycle:03d}_deadline_{label}", plan["anchor"], "curvature", target, plan["dose"]["budget"], 0.,
                plan["cut_cadence"], plan["defrost_ratio"])):
        raise ValueError("The reanchored result differs from the registered moving arm")
    pair = verify_pair(work, trial, plan, settings, arm)
    proof = {"plan_sha256": digest, "result_sha256": recipe_digest(result), "pair_sha256": recipe_digest(pair),
             "clock_sha256": recipe_digest(clock)}
    if longer_windows:
        proof["longer_windows"] = True
    average = {"start": plan["averaging_start"], "end": plan["ceiling"], "interval": RECOVERY_INTERVAL, "timing": "late"}
    recipe = {key: plan[key] for key in ("dose", "cut_cadence", "defrost_ratio", "recovery_profile")}
    decision = {**original, "phase": "pilot", "paired": True, "winner": target,
                "winner_recipe": {**original["recipes"][0], "target": target}, "comparison_completed": True,
                "comparison_qualified": True, "qualification": "reanchored_comparison_passed", "last_trial_cycle": cycle,
                "pilot_anchor": cycle, "calendar_anchor": cycle, "qualified_windows": 0, "last_window_cycle": None,
                "repair_rate": None, "feasible_milestone": None, "incomplete_trials": 0, "pace": None,
                "pace_trial_dose_bracket": None, "averaging": average, "reanchored_comparison_sha256": recipe_digest(proof),
                "reanchored_recipe": recipe}
    return arm, decision, proof


def registered_reanchored_decision(work, state):
    receipt = read(work / RECEIPT)
    arm, decision, proof = replay_comparison(work, state, longer_windows=receipt.get("longer_windows") is True)
    if proof != receipt:
        raise ValueError("The staged reanchored comparison evidence has changed")
    return arm, decision


def stage_reanchored_acceptance(root, compute, *, longer_windows=False):
    state, stop, settings = (read(root / name) for name in ("accepted.json", "status.json", "settings.json"))
    cycle = state["cycle"] + 1
    work = root / f"cycle_{cycle:03d}"
    if (stop["state"], stop["reason"], stop["deadline"]) != ("quality_stop", AVERAGED_QUALITY_STOP, compute.deadline):
        raise ValueError("The campaign is not at the registered averaged quality stop")
    bounded = read(work / "bounded_plan.json")
    if (bounded["cycle"], bounded["source"], bounded["deadline"]) != (cycle, state["checkpoint"], compute.deadline):
        raise ValueError("The original cycle plan has a different parent or deadline")
    arm, decision, proof = replay_comparison(work, state, longer_windows=longer_windows)
    if decision["registration"] != settings["sustained_window"] or decision["deadline"] != compute.deadline:
        raise ValueError("The reanchored comparison has a different campaign registration or deadline")
    policy = state["deadline_policy"]
    policy = {**policy, **decision["reanchored_recipe"], "sustained": published_sustained_policy(decision)}
    if longer_windows:
        policy["cut_cadence_changed_cycle"] = cycle
    if (work / "accepted.json").is_file():
        pending = pending_dynamic_acceptance(work, state)
        if pending and pending["deadline_policy"] == policy and pending["checkpoint"] == arm["checkpoint"]:
            return pending
        raise ValueError("This pruning cycle already has a different pending acceptance")
    receipt = work / RECEIPT
    if receipt.is_file() and read(receipt) != proof:
        raise ValueError("This pruning cycle already has different staged reanchored evidence")
    if not receipt.is_file():
        record(receipt, proof)
    return publish(root, work, state, settings, compute, work / "bounded_clock.json", recent(root, state["cycle"]),
                   bounded, arm, policy)


def main():
    from pruning_week import WEEK_SECONDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--longer-windows", action="store_true", help="Verify the eight-cut comparison with 132-update gradient windows")
    args = parser.parse_args()
    root = args.root.resolve()
    deadline = datetime.fromisoformat(read(root / "settings.json")["run_until"]).timestamp()
    with Path("runs/cadence189_inputs/gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ComputeBudget(root / "compute.json", WEEK_SECONDS, deadline=deadline) as compute:
            stage_reanchored_acceptance(root, compute, longer_windows=args.longer_windows)


if __name__ == "__main__":
    main()
