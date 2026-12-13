"""A bounded candidate-first cadence with one reserve and measured promotions."""
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import pruning_progressive as p
from pruning_campaign import complete_metric_lines
from pruning_compute import DeadlineReached, meter_stamp
from pruning_deadline import publish, recent
from pruning_sustained import committed_before, recipe_digest

from sparsify.train.checkpoint_format import DENSE_STAGE2_OFFSETS

PROFILE = "progressive_dense_cadence"
CAP = 7721
PILOT_TARGET = 48263
# A diagnostic may require a second candidate and a different terminal control.
# Reserve the full allowances, even if an exact control is shared.
STUDY_RESERVE = 4500
PILOT_LR = 1.9e-6
QUALITY = (.835, .69, 295889472)


def cadence_enabled(work, state, settings):
    path = work / "progressive_plan.json"
    if path.exists():
        return "cadence_policy" in p.read(path)
    return (settings.get(PROFILE) is True or "cadence_policy" in state.get("deadline_policy", {}).get("progressive", {}))


def arm(stage, slots, *, calibrated, repair=False):
    offsets = DENSE_STAGE2_OFFSETS if stage.cuts == 10 else p.STAGE2_EXPANDED_OFFSETS
    if (stage.cuts not in (8, 10) or not 1 <= slots <= len(offsets) or stage.lr != stage.floor_lr
            or repair and stage.cuts != 10 or stage.target <= 0):
        raise ValueError("Invalid protected cadence arm")
    return {"stage": asdict(stage), "offsets": list(offsets[:slots]), "calibrated": calibrated, "repair": repair}


def rebase(recipe, start):
    return {**recipe, "stage": {**recipe["stage"], "start": start}}


def identity(recipe):
    # Late repair only runs after a miss. Toggling it cannot justify repeating an arm.
    return recipe_digest({**rebase(recipe, 0), "repair": False})


def accepted(root, cycle):
    return p.read(root / f"cycle_{cycle:03d}" / "accepted.json")


def calendar_window(left, right, deadline, total, baseline):
    seconds = right["accepted_at"] - left["accepted_at"]
    if seconds <= 0 or right["cycle"] - left["cycle"] != 4:
        raise ValueError("Calendar evidence requires four ordered acceptances")
    rate = (left["live_weights"] - right["live_weights"]) * 3600 / seconds
    required = max(0, right["live_weights"] - total // 20) * 3600 / max(1., deadline - right["accepted_at"])
    return {"first": left["cycle"] + 1, "last": right["cycle"], "calendar_per_hour": rate,
            "required_per_hour": required, "faster_than_baseline": rate >= 1.05 * baseline, "on_pace": rate >= required}


def adaptive_targets(stage, rows, *, generous=False):
    """Use only the previous passing arm's prefixes. New live signed checks still govern each edit."""
    if stage.cuts != 10 or [row["step"] for row in rows] != stage.cut_steps:
        raise ValueError("Missing or duplicated cadence gradient windows")
    counts = [stage.target]
    for row, incumbent in zip(rows[1:], stage.targets[1:], strict=True):
        if row["pos_n"] != incumbent or row["neg_n"] or row["collector_steps"] != stage.interval:
            return None
        cap = min(row["pos_selection_cap"], p.SIGNED_BUDGET) * (.85 if generous else .65)
        low, best = row["pos_min_target_spend"], incumbent
        if not 0 < low < math.inf or not 0 < cap < math.inf:
            return None
        for field, factor in (("larger", 6), ("wider", 7), ("sixty_percent", 8)):
            cost = row.get(f"pos_{field}_minimum_spend")
            target = row.get(f"pos_{field}_target")
            if (target != (factor * incumbent + 4) // 5 or type(cost) not in (int, float)
                    or not low < cost < math.inf):
                break
            if cost > cap:
                # The cheapest sorted prefix with the old fixed quotas is convex.
                best = max(best, incumbent + math.floor((target - incumbent) * (cap - low) / (cost - low)))
                break
            best = target
        counts.append(best)
    if sum(counts) < 1.05 * sum(stage.targets):
        return None
    return counts


def evidence(root, state):
    proof = state["deadline_policy"]["progressive"]
    work = root / f"cycle_{state['cycle']:03d}" / proof["work"]
    result = p.read(work / f"progressive_attempt_{proof['attempt']}.json")
    if (recipe_digest(result) != proof["decision_sha256"] or not result["passed"]
            or result["candidate"]["checkpoint"] != state["checkpoint"] or result["net"] != state["net_removed"]):
        raise ValueError("Unverified accepted cadence evidence")
    return result


def estimate_ce(root, state):
    values = [accepted(root, i)["holdout"]["loss"] for i in range(state["cycle"] - 3, state["cycle"] + 1)]
    return {"from_c424": values[-1] - accepted(root, 424)["holdout"]["loss"],
            "last_four_mean": mean(values), "last_four_change": values[-1] - values[0]}


def initial_policy(root, state, clock):
    previous = state["deadline_policy"]["progressive"]
    stage = p.stage_from_record(previous["stage"])
    if stage.lr != PILOT_LR or stage.floor_lr != PILOT_LR:
        raise ValueError("The ten-cut pilot requires the qualified low learning rate")
    if stage.cuts == 8 and previous.get("stage2_second_cut"):
        base = state
    else:
        # A late protective fallback may have cut the width after this qualified pair.
        base = accepted(root, 428)
    prior = base["deadline_policy"]["progressive"]
    measured = evidence(root, base)
    if (not prior.get("stage3_only") or not measured.get("stage2_scope_ok")
            or prior["stage"]["cuts"] != 8 or prior.get("live_stage2_max_count") != CAP):
        raise ValueError("Missing qualified eight-cut reserve")
    original = replace(p.Stage(**prior["stage"]), start=state["step"])
    reserve = arm(original, len(p.stage2_offsets(prior)), calibrated=False)
    pilot = arm(p.TenCutStage(state["step"], 10, PILOT_TARGET, PILOT_LR, PILOT_LR), 2,
                calibrated=True, repair=True)
    # A particularly expensive crisis must not make any subsequent rate look fast.
    baseline = max(base["calendar_weights_per_hour"], accepted(root, 428)["calendar_weights_per_hour"])
    return {"primary": pilot, "reserve": reserve, "purpose": "pilot", "baseline": baseline,
            "reference": reserve, "window_anchor": state["cycle"] + 1, "studies": [],
            "study_budget": .05 * clock["remaining_seconds"], "study_reserved": 0, "backoff": 0,
            "parent_sha256": recipe_digest(state)}


def fallback(root, start):
    ref = accepted(root, 426)
    prior = ref["deadline_policy"]["progressive"]
    # C426 predated the absolute cap. Its fractional limit was exactly 7,721.
    if (prior["stage"]["cuts"] != 8 or prior["stage"]["target"] != 42895
            or prior.get("live_stage2_max_count") not in (None, CAP)
            or prior.get("stage2_live_offsets") != list(p.STAGE2_EXPANDED_OFFSETS[:2])
            or not evidence(root, ref).get("stage2_scope_ok")):
        raise ValueError("Missing the qualified C426 low-dose fallback")
    return arm(replace(p.Stage(**prior["stage"]), start=start), 2, calibrated=False)


def next_policy(root, state, clock, deadline):
    proof = state["deadline_policy"]["progressive"]
    old = proof.get("cadence_policy")
    if old is None:
        return initial_policy(root, state, clock)
    result = evidence(root, state)
    start, cycle = state["step"], state["cycle"]
    current = rebase(old.get("incumbent", old["winner"]), start)
    if current["stage"]["cuts"] == 10:
        current["repair"] = True
    reference = rebase(old["reference"], start)
    stage = p.stage_from_record(current["stage"])
    other = rebase(old["backup"], start)
    policy = {k: old[k] for k in ("baseline", "window_anchor", "studies", "study_budget", "study_reserved", "backoff")}
    policy.update(primary=current, reserve=other, reference=reference, purpose="repeat", parent_sha256=recipe_digest(state))
    if policy["primary"]["repair"] and policy["reserve"]["repair"]:
        policy["reserve"] = {**other, "repair": False}
    if old["backoff"]:
        policy["backoff"] -= 1
        return policy
    # Keep both the pilot and a new dose stable for two entire post-pilot windows.
    n = cycle - old["window_anchor"]
    if stage.cuts == 8:
        # After a failed pilot, retry at lower pressure only on another parent.
        failures = old.get("pilot_failures", 0)
        if failures >= 2:
            # Retry a failed lower dose only after a measurable improvement in the parent.
            window = result["candidate"]["window"]
            if (min(row["top1"] for row in window) < .836 or max(row["ce_gap"] for row in result["paired"]) > .0025
                    or estimate_ce(root, state)["last_four_change"] > .0025):
                return policy
        retry_count = 42895 if failures else PILOT_TARGET
        trial = p.TenCutStage(start, 10, retry_count, PILOT_LR, PILOT_LR)
        policy.update(primary=arm(trial, 2, calibrated=True, repair=True), reserve=current,
                      reference=current, purpose="pilot", window_anchor=cycle + 1)
        return policy
    if n < 8 or n % 4:
        return policy
    windows = [calendar_window(accepted(root, last - 4), accepted(root, last), deadline, QUALITY[2], old["baseline"])
               for last in (cycle - 4, cycle)]
    rate = min(w["calendar_per_hour"] for w in windows)
    if rate < 1.05 * old["baseline"] and identity(current) != identity(reference):
        spare = fallback(root, start) if reference["stage"]["cuts"] == 8 else current
        policy.update(primary=reference, reserve=current if identity(spare) == identity(reference) else spare,
                      purpose="rollback", backoff=2, window_anchor=cycle + 1)
        return policy

    # A study spends at most one extra candidate and one terminal control.
    # A failed primary still gets only its distinct pre-registered reserve.
    room = (old["study_reserved"] + STUDY_RESERVE <= old["study_budget"]
            and clock["remaining_seconds"] > 2 * STUDY_RESERVE)
    if room and "scope" not in old["studies"] and len(current["offsets"]) == 2:
        policy.update(purpose="scope", primary=arm(stage, 1, calibrated=True),
                      reserve={**current, "repair": False}, reference=current)
        return policy
    good = (min(r["top1"] for r in result["candidate"]["window"]) >= .8352
            and all(row["ce_gap"] <= .0045 and row["top1_gap"] >= -.0025 for row in result["paired"])
            and estimate_ce(root, state)["last_four_change"] <= .005)
    if not good:
        return policy
    if room and "returns" not in old["studies"] and stage.ratio == .30:
        policy.update(purpose="returns", primary=arm(replace(stage, return_fraction=.25),
                      len(current["offsets"]), calibrated=True), reserve={**current, "repair": False}, reference=current)
        return policy

    # Only widen the sensitive group after qualifying two offsets and observing their effect.
    if ("scope" in old["studies"] and "expanded" not in old["studies"] and len(current["offsets"]) == 2
            and max(r["ce_gap"] for r in result["paired"]) <= .0025):
        policy.update(purpose="expanded", primary=arm(stage, 3, calibrated=True, repair=True),
                      reserve={**current, "repair": False}, reference=current, window_anchor=cycle + 1)
        return policy
    run = Path(state["checkpoint"]).parents[1]
    rows = [r for _, r in complete_metric_lines((run / "metrics.jsonl").read_bytes()) if r["kind"] == "prune"]
    prior = p.stage_from_record(proof["stage"])
    generous = (max(row["ce_gap"] for row in result["paired"]) <= .0015
                and min(row["top1"] for row in result["candidate"]["window"]) >= .836)
    targets = adaptive_targets(prior, rows, generous=generous)
    if targets:
        proposal = arm(replace(stage, counts=targets), len(current["offsets"]), calibrated=True, repair=True)
        policy.update(primary=proposal, reserve={**current, "repair": False}, reference=current, purpose="dose",
                      baseline=rate, window_anchor=cycle + 1)
    return policy


def build_plan(root, state, settings, deadline, clock):
    request = settings["progressive_pruning"]
    previous = state["deadline_policy"]["progressive"]
    if ((settings["min_top1"], settings["max_loss"], settings["prunable_weights"]) != QUALITY
            or settings["mode"] != "moving" or request.get("version") != 3 or not request.get("candidate_first")
            or previous.get("registration_sha256") != recipe_digest(request)
            or not previous.get("stage3_only") or previous.get("training_crop_scale") != [.5, 1.]
            or previous.get("grad_accum_steps", 1) != 1 or previous.get("training_seed") != 1
            or state["cycle"] < 428 or accepted(root, state["cycle"]) != state
            or not committed_before(root / f"cycle_{state['cycle']:03d}", state, deadline,
                                    cutoff=deadline, filename=p.COMMIT, check_rename_time=True)):
        raise ValueError("The cadence requires a committed protected parent and the original quality gates")
    policy = next_policy(root, state, clock, deadline)
    if policy["primary"]["repair"] and policy["reserve"]["repair"]:
        policy["reserve"] = {**policy["reserve"], "repair": False}
    if identity(policy["primary"]) == identity(policy["reserve"]):
        raise ValueError("The reserve duplicates the primary cadence")
    stage = p.stage_from_record(policy["primary"]["stage"])
    reserve = p.stage_from_record(policy["reserve"]["stage"])
    base = {"registration_sha256": recipe_digest(request), "parent": state["checkpoint"], "source": state["checkpoint"],
                "cycle": state["cycle"] + 1, "deadline": deadline, "stage": asdict(stage), "total": QUALITY[2],
                "max_loss": QUALITY[1], "min_top1": QUALITY[0], "training_seed": 1, "candidate_first": True,
                "pruning_config": str(p.STAGE3_PRUNING_CONFIG), "exclude_groups": list(p.PROTECTED_CUT_GROUPS),
                "training_crop_scale": [.5, 1.], "stage3_only": True, "retire_expired_collector": True,
                "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12, "stage2_second_cut": True,
                "live_stage2_max_count": CAP, "stage2_control_precheck": True, "stage2_live_offsets": policy["primary"]["offsets"],
                "stage2_early_mask_guard": True, "continuous_compact_recovery": True, "work": p.PROGRESSIVE_WORK[3],
                "stop_infeasible": True, "decision_holdout_only": True, "continue_feasible_window": True,
                "early_control_holdout_every": 500, "control_strict_window_only": True, "checkpoint_every": 1750,
                "wall_start": state["accepted_at"], "clock": clock, "cadence_policy": policy}
    if stage.target == reserve.target:
        base["shared_reserve_calibration"] = True
    else:
        base["joint_reserve_calibration"] = True
    if p.control_source_holdout(base, stage) != state["holdout"]:
        raise ValueError("Cadence registration lost the qualified parent holdout")
    base["control_source_holdout_sha256"] = recipe_digest(state["holdout"])
    if policy["purpose"] == "repeat" and state["holdout"]["loss"] <= base["max_loss"]:
        base["skip_moving_opening_sha256"] = p.moving_opening_digest(base, stage)
    return base


def register(root, work, state, settings, compute):
    path = work / "progressive_plan.json"
    frozen = p.read(path) if path.exists() else None
    clock = frozen["clock"] if frozen is not None else meter_stamp(compute, compute.checkpoint())
    plan = build_plan(root, state, settings, compute.deadline, clock)
    if frozen is not None:
        if plan != frozen:
            raise ValueError("The registered protected cadence has changed")
        return frozen
    if compute.remaining_seconds <= p.stage_budget_seconds(p.stage_from_record(plan["stage"])) + 500:
        raise DeadlineReached("Insufficient time to measure a new cadence")
    p.record(path, plan)
    return plan


def phase_cost(work, plan, index, result, finish):
    """Charge both recipes for the common work when comparing their deployment costs."""
    def stamp(label):
        return p.read(work / f"{label}_clock.json")["occupied_seconds"]

    first = stamp("candidate_0")
    start = stamp(f"candidate_{index}")
    control = stamp(f"control_{result['control']['stage']}")
    calibration = first - plan["clock"]["occupied_seconds"]
    end = finish["occupied_seconds"]
    if index == 0:
        cost = end - plan["clock"]["occupied_seconds"]
    else:
        shared = p.read(work / "cadence_finish_0.json")["occupied_seconds"] - control
        cost = calibration + end - start + max(0., shared)
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError("Invalid occupied time for cadence comparison")
    return cost


def choose(work, plan, decisions):
    if len(decisions) == 1 or not decisions[1]["passed"]:
        return 0
    if not decisions[0]["passed"]:
        return 1
    if decisions[0]["control"] != decisions[1]["control"] or decisions[0]["endpoint"] != decisions[1]["endpoint"]:
        return 1
    rates = [row["net"] / phase_cost(work, plan, i, row, p.read(work / f"cadence_finish_{i}.json"))
             for i, row in enumerate(decisions)]
    return 0 if rates[0] >= 1.05 * rates[1] else 1


def outcome(root, state, plan, decisions, winner):
    policy = plan["cadence_policy"]
    chosen = policy["primary" if winner == 0 else "reserve"]
    other = policy["reserve" if winner == 0 else "primary"]
    study = policy["purpose"] in ("scope", "returns")
    used = study and len(decisions) == 2
    studies = list(policy["studies"])
    if used or policy["purpose"] == "expanded":
        studies.append(policy["purpose"])
    history = state["deadline_policy"]["progressive"].get("cadence_policy", {})
    failures = history.get("pilot_failures", 0)
    progress = {"winner": chosen, "reference": policy["reference"], "baseline": policy["baseline"],
                "window_anchor": policy["window_anchor"], "study_budget": policy["study_budget"],
                "study_reserved": policy["study_reserved"] + (STUDY_RESERVE if used else 0),
                "studies": studies, "backoff": policy["backoff"], "purpose": policy["purpose"],
                "pilot_failures": failures, "attempts": [recipe_digest(row) for row in decisions]}
    if policy["purpose"] == "rollback" and winner == 0:
        progress["pilot_failures"] += int(chosen["stage"]["cuts"] == 8)
    if winner == 1 and not decisions[0]["passed"]:
        # Never route a failed challenger straight back in as the next fallback.
        other = fallback(root, state["step"])
        if identity(other) == identity(chosen):
            # A lighter eight-cut schedule remains distinct from the failed pilot.
            other = arm(replace(p.stage_from_record(other["stage"]), target=30639), 2, calibrated=False)
        progress.update(backoff=2, window_anchor=plan["cycle"], reference=chosen,
                        pilot_failures=failures + int(policy["purpose"] == "pilot"))
        if history and chosen["stage"]["cuts"] == 10 and identity(chosen) == identity(history["winner"]):
            progress["reference"] = history["reference"]
    if used:
        progress["comparison"] = [{"passed": row["passed"], "net": row["net"], "endpoint": row["endpoint"],
                                   "paired": row["paired"], "shared_control": row["control"] == decisions[0]["control"]}
                                  for row in decisions]
        if winner == 1 or not decisions[1]["passed"]:
            # A lone passing challenger may advance the checkpoint. Promotion
            # still requires a measurable advantage over a qualified incumbent.
            other = history["backup"]
            progress["incumbent"] = policy["reference"]
            progress["reference"] = history["reference"]
            if winner == 0:
                progress["window_anchor"] = plan["cycle"]
        else:
            progress.update(window_anchor=plan["cycle"], backoff=0)
    progress["backup"] = other
    return progress


def proof_for(root, state, plan, decisions, winner, now):
    row = decisions[winner]
    policy = outcome(root, state, plan, decisions, winner)
    selected = policy["winner"]
    live = state["live_weights"] - row["net"]
    current = {"cycle": plan["cycle"], "live_weights": live, "accepted_at": now}
    windows = []
    n = current["cycle"] - policy["window_anchor"]
    for end in range(current["cycle"] - n % 4 - 4, current["cycle"] - n % 4 + 1, 4):
        if end - 4 >= policy["window_anchor"]:
            right = current if end == current["cycle"] else accepted(root, end)
            windows.append(calendar_window(accepted(root, end - 4), right, plan["deadline"], plan["total"], policy["baseline"]))
    loss = row["candidate"]["window"][-1]["loss"]
    recent_ce = [accepted(root, i)["holdout"]["loss"] for i in range(state["cycle"] - 2, state["cycle"] + 1)]
    return {"stage": selected["stage"], "attempt": winner, "decision_sha256": recipe_digest(row),
            "registration_sha256": plan["registration_sha256"], "work": plan["work"],
            "windows": windows, "sustained_speedup": len(windows) == 2 and all(w["faster_than_baseline"] for w in windows),
            "feasible_milestone": p.feasible_milestone(windows, live, plan["total"], plan["deadline"] - now),
            "control_checkpoint": row["control"]["checkpoint"], "training_seed": plan["training_seed"],
            "stage2_second_cut": True, "live_stage2_max_count": CAP, "stage2_live_offsets": selected["offsets"],
            "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12, **p.protected_pruning_policy(plan),
            "cadence_policy": policy, "cadence_measured_at": now,
            "ce_from_c424": loss - accepted(root, 424)["holdout"]["loss"], "ce_last_four": mean([*recent_ce, loss])}


def run_cadence(root, cycle_work, work, state, settings, compute):
    plan = register(root, work, state, settings, compute)
    if p.reclaim_superseded_branch_files(Path(plan["source"]), p.native_branch_cache(root)):
        print(f"Reclaimed superseded native branch files before cycle {plan['cycle']}", flush=True)
    policy = plan["cadence_policy"]
    decisions = []
    for index, key in enumerate(("primary", "reserve")):
        stage = p.stage_from_record(policy[key]["stage"])
        if index:
            p.reload_before_pruning_retry(root, plan)
        result = p.run_attempt(root, work, plan, state, stage, compute, index)
        marker = work / f"cadence_finish_{index}.json"
        if not marker.exists():
            p.record(marker, meter_stamp(compute, compute.checkpoint()))
        decisions.append(result)
        if result["passed"] and policy["purpose"] not in ("scope", "returns"):
            break
    winner = choose(work, plan, decisions)
    result = decisions[winner]
    if not result["passed"]:
        raise p.QualityStop("Cadence primary and reserve failed. The accepted checkpoint is retained.")
    now = time.time()
    proof = proof_for(root, state, plan, decisions, winner, now)
    chosen = {"checkpoint": result["candidate"]["checkpoint"], "step": result["endpoint"],
              "budget_per_cut": p.SIGNED_BUDGET, "cut_cadence": proof["stage"]["cuts"],
              "reason": "progressive_paired_holdout", "recovery": {
                  "checkpoint": result["candidate"]["checkpoint"], "status": "progressive_verified", "attempt": winner,
                  "recipe": {"max_loss": plan["max_loss"], "min_top1": plan["min_top1"]}}}
    clock = work / "cycle_clock.json"
    if not clock.exists():
        p.record(clock, plan["clock"])
    if p.read(clock) != plan["clock"]:
        raise ValueError("The charged cadence clock changed")
    result = publish(root, cycle_work, state, settings, compute, clock, recent(root, state["cycle"]), plan, chosen,
                     {"active": "progressive", "bounded": True, "progressive": proof})
    if not committed_before(cycle_work, result, plan["deadline"], filename=p.COMMIT, check_rename_time=True):
        raise DeadlineReached("Cadence publication missed the cutoff")
    if p.promote_prefetched_branch_files(Path(result["checkpoint"]), p.native_branch_cache(root)):
        print(f"Promoted prefetched branch files for {result['checkpoint']}", flush=True)
    return result


def verify_cadence_pending(cycle_work, state, pending, cutoff, plan):
    root, work = cycle_work.parent, cycle_work / plan["work"]
    settings = p.read(root / "settings.json")
    proof = pending["deadline_policy"]["progressive"]
    if plan != build_plan(root, state, settings, plan["deadline"], plan["clock"]):
        raise ValueError("Pending cadence differs from the accepted parent or signed registration")
    decisions = []
    for index, key in enumerate(("primary", "reserve")):
        stage = p.stage_from_record(plan["cadence_policy"][key]["stage"])
        recorded = p.read(work / f"progressive_attempt_{index}.json")
        candidate = p.read(work / f"progressive_candidate_{index}.json")
        control = recorded["control"]
        if not control.get("skipped"):
            name = p.comparison_control_key(plan, stage, recorded["endpoint"])
            control = p.read(work / f"progressive_control_{name}.json")
        if (recorded["stage"] != asdict(stage) or candidate != recorded["candidate"]
                or p.verify_decision(root, plan, state, stage, candidate, control) != recorded):
            raise ValueError("Pending cadence differs from its verified cut and control")
        decisions.append(recorded)
        if recorded["passed"] and plan["cadence_policy"]["purpose"] not in ("scope", "returns"):
            break
    winner = choose(work, plan, decisions)
    row = decisions[winner]
    now = proof["cadence_measured_at"]
    if (not row["passed"] or proof != proof_for(root, state, plan, decisions, winner, now)
            or not state["accepted_at"] <= now <= pending["accepted_at"] or pending["step"] != row["endpoint"]
            or pending["attempt"] != winner or pending["checkpoint"] != row["candidate"]["checkpoint"]
            or pending["holdout"] != row["candidate"]["window"][-1] or pending["net_removed"] != row["net"]
            or state["live_weights"] - pending["live_weights"] != row["net"]):
        raise ValueError("Unverified cadence acceptance")
    return committed_before(cycle_work, pending, plan["deadline"], cutoff=cutoff, filename=p.COMMIT, check_rename_time=True)
