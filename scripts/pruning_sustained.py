"""Qualify a small set of pruning doses against the accepted calendar progress."""
import json
import math

from fast_pruning import QualityStop, record

WINDOW = 4


def window_pace(before, after, now, total, deadline):
    elapsed = now - before["accepted_at"]
    if elapsed <= 0 or deadline <= now:
        raise ValueError("A pace window needs positive elapsed and remaining calendar time")
    net = before["live_weights"] - after["live_weights"]
    rate = net * 3600 / elapsed
    required = max(0, after["live_weights"] - total // 20) * 3600 / (deadline - now)
    return {"removed": net, "seconds": elapsed, "per_hour": rate, "required": required, "on_pace": rate >= required}


def plan_window(root, state, option, total, now, deadline):
    first, source = option["start_cycle"], option["source"]
    cycle = state["cycle"]
    if cycle < first or not 0 < option["incumbent"] < option["challenger"] or deadline != option["deadline"]:
        raise ValueError("Invalid sustained pruning registration")
    policy = state["deadline_policy"]
    active = policy["dose"]["target"]
    if cycle == first:
        if state["checkpoint"] != source or active != option["incumbent"]:
            raise ValueError("The registered parent or incumbent has changed")
        previous = {}
    else:
        previous = policy.get("sustained", {})
        if previous.get("source") != source or previous.get("paired") is not True:
            raise ValueError("Missing qualified parent for the sustained window")
    compared = previous.get("comparison_qualified", False)
    phase = "pilot" if compared else "comparison"
    repair = previous.get("repair_cycle")
    pace = None
    # The first parent may already carry partly trained weights at registration.
    # Four complete subsequent cycles give a steady-state calendar measurement.
    if cycle - first > WINDOW:
        before = json.loads((root / f"cycle_{cycle-WINDOW:03d}/accepted.json").read_bytes())
        pace = window_pace(before, state, now, total, deadline)
        if pace["on_pace"] and compared:
            phase, repair = "production", None
        elif not pace["on_pace"] and repair is None:
            phase, repair = "requalify", cycle + 1
        elif repair is not None and cycle - repair + 1 >= WINDOW:
            phase = "hold"
        elif compared:
            phase = "pilot"
    if previous.get("incomplete_trials", 0) >= 2:
        phase = "hold"
    compare = phase in {"comparison", "requalify"}
    alternative = option["challenger"] if active != option["challenger"] else option["incumbent"]
    return {"source": source, "parent": state["checkpoint"], "phase": phase, "pace": pace,
            "targets": [active, alternative] if compare else [active],
            "last_trial_cycle": cycle + 1 if compare else previous.get("last_trial_cycle"),
            "repair_cycle": repair, "comparison_qualified": compared, "incomplete_trials": previous.get("incomplete_trials", 0)}


def choose_arm(arms, parent, common_control_seconds=0.):
    if not arms:
        raise QualityStop("No arm passed the sustained pruning quality and removal gates")
    if any(a["source"] != parent or not math.isfinite(a["seconds"]) or a["seconds"] <= 0 or a["net"] <= 0 for a in arms):
        raise ValueError("Invalid parent, count or duration in sustained arm comparison")
    def rate(arm):
        return arm["net"] / (arm["seconds"] + arm["calibration_seconds"] + common_control_seconds)

    incumbent = arms[0]
    best = max(arms, key=rate)
    return best if rate(best) >= 1.05 * rate(incumbent) else incumbent


def run_window(root, work, state, option, total, now, deadline, evaluate):
    path = work / "sustained_plan.json"
    plan = {**plan_window(root, state, option, total, now, deadline), "registration": option, "deadline": deadline}
    if path.is_file():
        old = json.loads(path.read_bytes())
        if (old["registration"], old["parent"], old["deadline"]) != (option, state["checkpoint"], deadline):
            raise ValueError("Sustained comparison registration changed during the cycle")
        if plan["phase"] != "hold" and old["targets"] != plan["targets"][:len(old["targets"])]:
            raise ValueError("Resuming would discard a registered comparison arm")
    record(path, plan)
    if plan["phase"] == "hold":
        raise QualityStop("The sustained trial missed its comparison or four-cycle calendar gate")
    results, eligible = [], []

    def try_target(target, baseline):
        arm, why, control_seconds = evaluate(target, baseline)
        if arm is not None:
            eligible.append(arm)
        results.append({"target": target, "passed": arm is not None, "reason": why, "control_seconds": control_seconds,
                        **({k: arm[k] for k in ("run", "source", "step", "seconds", "calibration_seconds", "net")} if arm else {})})
        record(work / "sustained_arms.json", {"parent": plan["parent"], "arms": results})

    for i, target in enumerate(plan["targets"]):
        try_target(target, i == 0)
    comparison = len(plan["targets"]) == 2
    conclusive = comparison and bool(eligible) and all(row["reason"] != "incomplete" for row in results)
    if not eligible:
        # A bounded fallback avoids repeatedly halving a cut into an immaterial acceptance.
        for target in (option["incumbent"], round(.8 * option["incumbent"])):
            if target not in {row["target"] for row in results}:
                try_target(target, False)
                if eligible:
                    break
    common = sum(row["control_seconds"] for row in results)
    chosen = choose_arm(eligible, state["checkpoint"], common)
    decision = {**plan, "paired": True, "winner": chosen["target"], "arms": results, "common_control_seconds": common,
                "comparison_qualified": conclusive if comparison else plan["comparison_qualified"],
                "incomplete_trials": 0 if conclusive else plan["incomplete_trials"] + int(comparison)}
    record(work / "sustained_result.json", decision)
    return chosen, decision
