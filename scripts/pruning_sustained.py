"""Qualify pruning recipes against the accepted calendar progress."""
import argparse
import fcntl
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

from fast_pruning import ComputeStop, QualityStop, record

from sparsify.oscache import drop_page_cache
from sparsify.train.recovery import RECOVERY_INTERVAL

WINDOW = 4
REGISTRATION_VERSION = 2
MILESTONES = (3, 5, 10, 20)
LEGACY_HOLD = "The sustained trial missed its comparison or four-cycle calendar gate"
CONTINUATION = "sustained_continuation"
REGISTERED_QUALITY_STOP = "No registered pruning recipe passed the quality and removal gates"
TAIL_PLAN = "sustained_tail_plan.json"
TAIL_RESULT = "sustained_tail_result.json"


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
    if (not math.isfinite(common_control_seconds) or common_control_seconds < 0
            or any(a["source"] != parent or not math.isfinite(a["seconds"]) or a["seconds"] <= 0 or a["net"] <= 0
                   or not math.isfinite(a["calibration_seconds"]) or a["calibration_seconds"] < 0 for a in arms)):
        raise ValueError("Invalid parent, count or duration in sustained arm comparison")
    def rate(arm):
        return arm["net"] / (arm["seconds"] + arm["calibration_seconds"] + common_control_seconds)

    incumbent = arms[0]
    best = max(arms, key=rate)
    return best if rate(best) >= 1.05 * rate(incumbent) else incumbent


def recipe_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def checkpoint_digest(path):
    """Hash the accepted training files in stable order, streaming one file at a time."""
    path = Path(path)
    optional = {"collector.pt": "collector", "pruner.pt": "prune", "defroster.pt": "defrost"}
    names = ("model.pt", "halt.pt", "optimizer.pt", "scheduler.pt", "meta.json", *optional)
    components = {}
    config = path.parents[1] / "config.json"
    disabled = [name for name in optional if not (path / name).is_file()]
    if disabled:
        raw = config.read_bytes()
        settings = json.loads(raw)
        if any(settings.get(optional[name], {}).get("enabled") is not False for name in disabled):
            raise ValueError(f"Checkpoint lacks an enabled training component: {path}")
        components["config.json"] = hashlib.sha256(raw).hexdigest()
    for name in names:
        if name in disabled:
            continue
        component = path / name
        with component.open("rb") as f:
            components[name] = hashlib.file_digest(f, "sha256").hexdigest()
        drop_page_cache(component)
    return recipe_digest(components)


def pruning_recipe(value):
    result = {"restore_fraction": .5, "return_step_divisor": 1, **value}
    if (set(result) != {"target", "restore_fraction", "return_step_divisor"}
            or type(result["target"]) is not int or result["target"] <= 0
            or type(result["restore_fraction"]) not in (int, float) or not 0 < result["restore_fraction"] <= .5
            or type(result["return_step_divisor"]) is not int or result["return_step_divisor"] not in (1, 2, 4)):
        raise ValueError("Invalid sustained recipe")
    return result


def registered_arm_label(plan, recipe):
    return f"sustained_{recipe['target']}_{recipe_digest([recipe_digest(plan), recipe])[:12]}"


def registered_cut_receipt(work, state, plan, recipe):
    identity = plan["identity"]
    method, cadence, returns = (identity[key] for key in ("method", "cut_cadence", "defrost_ratio"))
    label = f"bounded_{registered_arm_label(plan, recipe)}_{method}"
    run = f"fast_c{state['cycle']+1:03d}_deadline_{label}"
    receipt = read_receipt(work / label / "arm.json")
    target = recipe["target"]
    expected = {"run": run, "mode": method, "source": state["checkpoint"], "target": target,
                "cut_cadence": cadence, "defrost_ratio": returns,
                "defrost_restore_fraction": recipe["restore_fraction"],
                "defrost_return_step_divisor": recipe["return_step_divisor"]}
    counts = [cut["pos_n"] for cut in receipt["cuts"]]
    restored = [event["restored"] for event in receipt["defrosts"]]
    minimum = math.ceil(.98 * cadence * (target - round(returns * target)))
    if (any(receipt.get(key) != value for key, value in expected.items())
            or not receipt["checkpoint"] or Path(receipt["checkpoint"]).parents[1].name != run
            or receipt["step"] <= state["step"]
            or not math.isfinite(receipt["seconds"]) or receipt["seconds"] <= 0
            or len(counts) != cadence or not all(0 < n <= target for n in counts)
            or sum(counts) < math.ceil(.98 * target * cadence)
            or len(restored) != cadence or not all(0 <= n <= round(returns * cut)
                                                   for n, cut in zip(restored, counts, strict=True))
            or min(receipt["net"], sum(counts) - sum(restored)) < minimum):
        raise ValueError(f"Evidence differs from the registered pruning arm {label}")
    return receipt, minimum


def valid_pair_window(window, end):
    return ([row["step"] for row in window] == list(range(end - 2 * RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
            and all(type(row["passed"]) is bool and math.isfinite(row["ce_gap"]) and math.isfinite(row["top1_gap"])
                    for row in window))


def matched_tail_end(window, end):
    """Keep the passing suffix and replace at most two near-miss observations."""
    if (not valid_pair_window(window, end) or not window[-1]["passed"]
            or any(row["ce_gap"] > .0075 or row["top1_gap"] < -.005 - 1e-12
                   or row["passed"] != (row["ce_gap"] <= .005 + 1e-12) for row in window)):
        return None
    failed = max((i + 1 for i, row in enumerate(window) if not row["passed"]), default=0)
    return end + failed * RECOVERY_INTERVAL if failed else None


def registered_pair_receipt(work, state, plan, arm):
    pair = read_receipt(work / f"{arm['run']}_pair.json")
    schedule = plan["identity"]["control"].get("control_schedule")
    window, controls = pair["window"], pair["controls"]
    if ((pair["source"], pair["checkpoint"]) != (state["checkpoint"], arm["checkpoint"])
            or pair.get("control_schedule") != schedule or pair.get("first_control_per_step") is not True
            or not valid_pair_window(window, arm["step"]) or not controls or controls[-1]["end"] < arm["step"]
            or pair["passed"] is not all(row["passed"] for row in window)
            or any(row["passed"] and (row["ce_gap"] > .005 + 1e-12 or row["top1_gap"] < -.005 - 1e-12)
                   for row in window)):
        raise ValueError(f"Matched control differs from the registered pruning arm {arm['run']}")
    source, step = state["checkpoint"], state["step"]
    for control in controls:
        if (control["source"] != source or control["end"] <= step
                or control.get("mask_positions_verified") is not True or control.get("control_schedule") != schedule):
            raise ValueError(f"Matched control differs from the registered pruning arm {arm['run']}")
        source, step = control["checkpoint"], control["end"]
    return pair


def registered_arm_evidence(work, state, plan, recipe, arm):
    receipt, _ = registered_cut_receipt(work, state, plan, recipe)
    pair = registered_pair_receipt(work, state, plan, receipt)
    if not pair["passed"] or any(arm.get(key) != value for key, value in receipt.items()):
        raise ValueError(f"Evidence differs from the registered pruning arm {receipt['run']}")
    return recipe_digest({"arm": receipt, "pair": pair})


def registered_tail_request(work, state, plan, entry):
    recipe = entry["recipe"]
    label = registered_arm_label(plan, recipe)
    if entry["passed"] or entry["reason"] != "holdout" or entry["label"] != label:
        return None
    directory = f"bounded_{label}_{plan['identity'].get('method', '')}"
    run = f"fast_c{state['cycle']+1:03d}_deadline_{directory}"
    path = work / f"{run}_pair.json"
    if not path.is_file() or not read_receipt(path).get("window"):
        return None
    arm, minimum = registered_cut_receipt(work, state, plan, recipe)
    pair = registered_pair_receipt(work, state, plan, arm)
    end = matched_tail_end(pair["window"], arm["step"])
    if end is None:
        return None
    return {"label": label, "step": arm["step"], "end": end, "checkpoint": arm["checkpoint"],
            "parent": state["checkpoint"], "minimum_net": minimum, "net": arm["net"],
            "arm_seconds": arm["seconds"], "proof_sha256": recipe_digest({"arm": arm, "pair": pair})}


def registered_tail_evidence(work, state, plan, entry, request, arm):
    if registered_tail_request(work, state, plan, entry) != request:
        raise ValueError("The registered pruning tail lost its original matched evidence")
    receipt, _ = registered_cut_receipt(work, state, plan, entry["recipe"])
    final_pair = registered_pair_receipt(work, state, plan, arm)
    original = registered_pair_receipt(work, state, plan, receipt)
    run = f"{receipt['run']}_tail_{request['end']}"
    mutable = {"checkpoint", "step", "run", "net", "seconds", "reason", "recovery", "rate", "finished_at"}
    if ((arm["run"], arm["step"]) != (run, request["end"])
            or Path(arm["checkpoint"]).parents[1].name != run or not final_pair["passed"]
            or final_pair["controls"][:len(original["controls"])] != original["controls"]
            or arm["net"] < request["minimum_net"] or not arm["seconds"] >= request["arm_seconds"]
            or any(arm.get(key) != val for key, val in receipt.items() if key not in mutable)):
        raise ValueError("The registered pruning tail differs from the cut or its matching control")
    return recipe_digest({"request": request, "arm": arm, "pair": final_pair})


def tail_result(work, state, plan, entries):
    result = read_receipt(work / TAIL_RESULT)
    request = read_receipt(work / TAIL_PLAN)
    entry, = (row for row in entries if row["label"] == request["label"])
    arm, seconds = result["candidate"], result["control_seconds"]
    if (result["request"] != request or not math.isfinite(seconds) or seconds < 0
            or registered_tail_request(work, state, plan, entry) != request
            or arm is not None and (registered_tail_evidence(work, state, plan, entry, request, arm)
                                    != result["evidence_sha256"])):
        raise ValueError("The registered pruning tail evidence has changed")
    return entry, result


def registered_winner(work, state, policy):
    plan = read_receipt(work / "sustained_plan.json")
    journal = read_receipt(work / "sustained_arms.json")
    result = read_receipt(work / "sustained_result.json")
    if (plan["parent"] != state["checkpoint"] or recipe_digest(plan) != journal["plan_sha256"]
            or recipe_digest(plan["registration"]) != plan["registration_sha256"]
            or policy["registration_sha256"] != plan["registration_sha256"]
            or result["winner_recipe"] != policy["winner_recipe"] or result["arms"] != journal["arms"]
            or result.get("tail") != policy.get("tail")):
        raise ValueError("Acceptance differs from its registered pruning decision")
    eligible = [row for row in journal["arms"] if row["passed"]]
    common = sum(row["control_seconds"] for row in journal["arms"])
    if "tail" in result:
        entry, tail = tail_result(work, state, plan, journal["arms"])
        if result["tail"] != tail:
            raise ValueError("Acceptance differs from its registered pruning tail")
        common += tail["control_seconds"]
        if tail["candidate"] is not None:
            eligible.append({**entry, "candidate": tail["candidate"]})
    won = [row for row in eligible if row["recipe"] == policy["winner_recipe"]]
    if len(won) != 1:
        raise ValueError("Acceptance has no unique registered pruning winner")
    entry, = won
    arm = entry["candidate"]
    candidates = [row["candidate"] for row in eligible]
    if choose_arm(candidates, state["checkpoint"], common) is not arm or common != result["common_control_seconds"]:
        raise ValueError("Acceptance differs from the ranked registered pruning arms")
    if entry["passed"] and registered_arm_evidence(work, state, plan, entry["recipe"], arm) != entry["evidence_sha256"]:
        raise ValueError("Acceptance evidence changed for the registered pruning winner")
    return plan, arm


def committed_before(work, accepted, deadline, *, cutoff=None):
    """Witness the completed atomic receipt before allowing a cursor promotion."""
    path = work / "sustained_acceptance_commit.json"
    proof = recipe_digest(accepted)
    if path.is_file():
        witness = read_receipt(path)
        if witness["receipt_sha256"] != proof or not accepted["accepted_at"] <= witness["at"] < deadline:
            raise ValueError("The registered pruning acceptance has an invalid commit witness")
        return cutoff is None or witness["at"] <= cutoff
    at = time.time()
    if cutoff is not None or not accepted["accepted_at"] <= at < deadline:
        return False
    record(path, {"receipt_sha256": proof, "at": at})
    return True


def read_receipt(path):
    return json.loads(path.read_bytes())


def register_continuation(root, challenger, reserve, pace_challenger, run_until, now):
    """Replace the unstarted legacy cycle under the launcher's GPU lock."""
    at = datetime.fromisoformat(run_until)
    if at.utcoffset() is None or at.timestamp() <= now:
        raise ValueError("The continuation needs a future deadline with a UTC offset")
    current = read_receipt(root / "settings.json")
    state, stop = (read_receipt(root / name) for name in ("accepted.json", "status.json"))
    archive = root / CONTINUATION
    before = archive / "settings.json"
    original = read_receipt(before) if before.is_file() else current
    legacy = original["sustained_window"]
    option = {"version": REGISTRATION_VERSION, "start_cycle": state["cycle"], "source": state["checkpoint"],
              "incumbent": {"target": state["deadline_policy"]["dose"]["target"]}, "started_at": legacy["started_at"],
              "deadline": at.timestamp(), "challenger": pruning_recipe(challenger)}
    for key, value in (("reserve", reserve), ("pace_challenger", pace_challenger)):
        if value is not None:
            option[key] = pruning_recipe(value)
    registered_plan(root, state, option, original["prunable_weights"], now, option["deadline"])
    folder = f"cycle_{state['cycle']+1:03d}"
    work, archived = root / folder, archive / folder
    frozen = archived if archived.is_dir() else work
    hold = read_receipt(frozen / "sustained_plan.json")
    if ({p.name for p in frozen.iterdir()} - {
            "sustained_plan.json", "bounded_plan.json", "bounded_settings.json", "bounded_clock.json"}
            or hold["registration"] != legacy or hold["parent"] != state["checkpoint"] or hold["phase"] != "hold"
            or hold.get("pace") is not None or hold.get("incomplete_trials", 0) < 2
            or stop["state"] != "quality_stop" or stop["reason"] != LEGACY_HOLD
            or legacy.get("version") == REGISTRATION_VERSION):
        raise ValueError("The existing cycle is not the unstarted legacy hold")
    identity = {"window": option, "hold_sha256": recipe_digest(hold), "stop": stop,
                "parent_sha256": checkpoint_digest(state["checkpoint"])}
    manifest = archive / "registration.json"
    if manifest.is_file() and read_receipt(manifest) != identity:
        raise ValueError("A different continuation is already registered")
    if current.get("sustained_window") == option:
        if not archived.is_dir() or not manifest.is_file():
            raise ValueError("The active continuation has no frozen legacy hold")
        return option
    if current != original or (archived.is_dir() and work.exists()):
        raise ValueError("Campaign settings or cycle changed during continuation registration")
    archive.mkdir(exist_ok=True)
    if not before.is_file():
        record(before, current)
    if not manifest.is_file():
        record(manifest, identity)
    if not archived.is_dir():
        work.rename(archived)
    record(root / "settings.json", {**current, "run_until": run_until, "sustained_window": option})
    return option


def continuation_authorized(root, state, option, stop, now, deadline):
    if (not option or option.get("version") != REGISTRATION_VERSION or deadline is None
            or not now < deadline == option.get("deadline")):
        return False
    if stop.get("reason") == REGISTERED_QUALITY_STOP:
        work = root / f"cycle_{state['cycle']+1:03d}"
        if (work / TAIL_RESULT).is_file() or (work / "accepted.json").is_file():
            return False
        try:
            plan = read_receipt(work / "sustained_plan.json")
            journal = read_receipt(work / "sustained_arms.json")
            recipes = plan["recipes"] + ([plan["reserve"]] if plan["reserve"] is not None else [])
            return (plan["parent"] == state["checkpoint"] and plan["registration"] == option
                    and plan["deadline"] == deadline and journal["plan_sha256"] == recipe_digest(plan)
                    and [row["recipe"] for row in journal["arms"]] == recipes
                    and not any(row["passed"] for row in journal["arms"])
                    and any(registered_tail_request(work, state, plan, row) for row in journal["arms"]))
        except (OSError, KeyError, ValueError):
            return False
    if (state["cycle"] != option.get("start_cycle") or state["checkpoint"] != option.get("source")
            or stop.get("reason") != LEGACY_HOLD):
        return False
    archive = root / CONTINUATION
    try:
        identity = read_receipt(archive / "registration.json")
        hold = read_receipt(archive / f"cycle_{state['cycle']+1:03d}" / "sustained_plan.json")
        return (identity["window"] == option and identity["stop"] == stop and hold["parent"] == state["checkpoint"]
                and identity["hold_sha256"] == recipe_digest(hold)
                and identity["parent_sha256"] == checkpoint_digest(state["checkpoint"]))
    except (OSError, KeyError, ValueError):
        return False


def registered_plan(root, state, option, total, now, deadline):
    registered = recipe_digest(option)
    if now >= deadline:
        raise ComputeStop("The registered pruning deadline has arrived")
    first, source, cycle = option["start_cycle"], option["source"], state["cycle"]
    incumbent = pruning_recipe(option["incumbent"])
    challenger = pruning_recipe(option["challenger"])
    reserve = pruning_recipe(option["reserve"]) if option.get("reserve") else None
    repair = pruning_recipe(option["pace_challenger"]) if option.get("pace_challenger") else None
    if (deadline != option["deadline"] or cycle < first or incumbent == challenger
            or reserve in (incumbent, challenger)):
        raise ValueError("Invalid pruning comparison registration")
    previous = state["deadline_policy"].get("sustained", {}) if cycle > first else {}
    if cycle == first and state["checkpoint"] != source or cycle > first and previous.get("registration_sha256") != registered:
        raise ValueError("The accepted parent differs from the pruning registration")
    active = pruning_recipe(previous.get("winner_recipe", incumbent))
    if state["deadline_policy"]["dose"]["target"] != active["target"]:
        raise ValueError("The accepted dose differs from the sustained recipe")

    compared = previous.get("comparison_qualified", False)
    anchor = previous.get("pilot_anchor")
    last_window = previous.get("last_window_cycle")
    windows = previous.get("qualified_windows", 0)
    repair_rate = previous.get("repair_rate")
    feasible = previous.get("feasible_milestone")
    below_target = previous.get("phase") == "production_below_target"
    pace = None
    phase = "production_below_target" if below_target else "pilot" if compared else "comparison"
    if compared and anchor is not None and cycle - anchor >= WINDOW:
        before = json.loads((root / f"cycle_{cycle-WINDOW:03d}/accepted.json").read_bytes())
        pace = window_pace(before, state, now, total, deadline)
        if not below_target and pace["on_pace"]:
            phase = "production"
            if last_window is None or cycle - last_window >= WINDOW:
                windows += 1
                last_window = cycle
        elif not below_target and repair_rate is None:
            phase, repair_rate, windows = "requalify", pace["per_hour"], 0
        elif not below_target:
            rate = min(repair_rate, pace["per_hour"])
            feasible = max((m for m in MILESTONES if
                            max(0, state["live_weights"] - total // m) <= rate * (deadline - now) / 3600),
                           default=None)
            phase, windows = "production_below_target", 0

    recipes = [active]
    dose_bracket = None
    if phase in ("comparison", "requalify"):
        if repair is not None and sum(repair[k] != active[k] for k in active) != 1:
            repair = None
        if phase == "requalify" and repair is None:
            targets = {r["target"] for r in (incumbent, challenger, reserve) if r is not None}
            other = min(targets - {active["target"]}, key=lambda t: (abs(t - active["target"]), t), default=None)
            if other is not None and abs(other - active["target"]) > 1:
                dose_bracket = sorted((active["target"], other))
                repair = {**active, "target": sum(dose_bracket) // 2}
        alternatives = (repair, challenger, incumbent, reserve) if phase == "requalify" else (challenger, incumbent, reserve)
        recipes.extend([next(recipe for recipe in alternatives if recipe is not None and recipe != active)])
    fallback = next((r for r in (reserve, incumbent, challenger) if r is not None and r not in recipes), None)
    return {"registration_sha256": registered, "source": source, "parent": state["checkpoint"], "phase": phase,
            "recipes": recipes, "reserve": fallback, "pace": pace, "repair_rate": repair_rate,
            "feasible_milestone": feasible, "qualified_windows": windows, "last_window_cycle": last_window,
            "pilot_anchor": anchor, "comparison_qualified": compared,
            "pace_trial_dose_bracket": dose_bracket,
            "last_trial_cycle": cycle + 1 if len(recipes) > 1 else previous.get("last_trial_cycle")}


def run_registered_window(root, work, state, option, total, now, deadline, evaluate, identity, recover):
    path = work / "sustained_plan.json"
    plan = {**registered_plan(root, state, option, total, now, deadline),
            "deadline": deadline, "identity": identity, "registration": option}
    if path.is_file():
        existing = json.loads(path.read_bytes())
        if any(existing.get(key) != plan[key] for key in ("registration", "parent", "deadline", "identity")):
            raise ValueError("Saved pruning plan has a different experiment identity")
        # A restart finishes the originally registered arms, even if elapsed time changed the rate.
        plan = existing
    else:
        record(path, plan)

    journal = work / "sustained_arms.json"
    owner = recipe_digest(plan)
    saved = json.loads(journal.read_bytes()) if journal.is_file() else {"plan_sha256": owner, "arms": []}
    if saved["plan_sha256"] != owner:
        raise ValueError("Saved pruning results have a different experiment identity")
    entries = saved["arms"]
    recipes = plan["recipes"]
    possible = recipes + ([plan["reserve"]] if plan["reserve"] is not None else [])
    if [row["recipe"] for row in entries] != possible[:len(entries)]:
        raise ValueError("Saved pruning results do not follow the registered order")

    def try_recipe(recipe):
        i = possible.index(recipe)
        label = registered_arm_label(plan, recipe)
        if i < len(entries):
            entry = entries[i]
            if entry["label"] != label:
                raise ValueError("Saved pruning arm has a different label")
        else:
            arm, reason, control_seconds = evaluate(recipe, label)
            if reason == "incomplete":
                raise RuntimeError(f"Unfinished pruning arm {label} must resume before a decision")
            entry = {"recipe": recipe, "label": label, "target": recipe["target"], "candidate": arm,
                     "passed": arm is not None, "reason": reason, "control_seconds": control_seconds}
            if arm is not None:
                entry["evidence_sha256"] = registered_arm_evidence(work, state, plan, recipe, arm)
        arm, control_seconds = entry["candidate"], entry["control_seconds"]
        if ((arm is not None) != entry["passed"] or not math.isfinite(control_seconds) or control_seconds < 0
                or arm is not None and (arm["source"] != plan["parent"] or arm["target"] != recipe["target"]
                                        or arm["step"] <= state["step"])):
            raise ValueError("Saved pruning arm differs from its parent or recipe")
        if i >= len(entries):
            entries.append(entry)
            record(journal, saved)
        elif arm is not None and registered_arm_evidence(work, state, plan, recipe, arm) != entry["evidence_sha256"]:
            raise ValueError("Evidence changed for a saved registered pruning arm")
        return arm

    tail_path = work / TAIL_RESULT

    def try_tail():
        if tail_path.is_file():
            return tail_result(work, state, plan, entries)
        if recover is None:
            return None, None
        path = work / TAIL_PLAN
        requests = [(row, request) for row in entries if (request := registered_tail_request(work, state, plan, row))]
        if path.is_file():
            frozen = read_receipt(path)
            requests = [(row, request) for row, request in requests if request == frozen]
            if len(requests) != 1:
                raise ValueError("The registered pruning tail plan has changed")
        if not requests:
            return None, None
        common = sum(row["control_seconds"] for row in entries)
        entry, request = max(requests, key=lambda pair: pair[1]["net"] / (pair[1]["arm_seconds"] + common))
        if not path.is_file():
            record(path, request)
        arm, reason, seconds = recover(request, entry)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid registered pruning tail duration")
        result = {"request": request, "candidate": arm, "reason": reason, "control_seconds": seconds}
        if arm is not None:
            result["evidence_sha256"] = registered_tail_evidence(work, state, plan, entry, request, arm)
        record(tail_path, result)
        return entry, result

    eligible = [(recipe, arm) for recipe in recipes if (arm := try_recipe(recipe)) is not None]
    reserve = plan["reserve"]
    reserve_started = reserve is not None and (len(entries) > len(recipes)
                                               or (work / f"{registered_arm_label(plan, reserve)}_clock.json").is_file())
    tail_entry, tail = (None, None)
    if not eligible and (tail_path.is_file() or not reserve_started):
        tail_entry, tail = try_tail()
    if not eligible and reserve is not None and (tail is None or tail["candidate"] is None):
        arm = try_recipe(reserve)
        if arm is not None:
            eligible.append((reserve, arm))
        elif tail is None:
            tail_entry, tail = try_tail()
    if tail is not None and tail["candidate"] is not None:
        eligible.append((tail_entry["recipe"], tail["candidate"]))
    comparison = len(recipes) == 2
    if not eligible:
        raise QualityStop(REGISTERED_QUALITY_STOP)
    common = sum(row["control_seconds"] for row in entries) + (tail["control_seconds"] if tail else 0)
    chosen = choose_arm([arm for _, arm in eligible], state["checkpoint"], common)
    winner = next(recipe for recipe, arm in eligible if arm is chosen)
    fallback = winner == reserve
    qualified = comparison and not fallback
    qualification = "registered_passed" if qualified else "reserve_passed" if fallback else "incumbent_passed"
    if tail and tail["candidate"] is chosen:
        qualification = "matched_tail_passed"
    decision = {**plan, "paired": True, "winner": winner["target"], "winner_recipe": winner, "arms": entries,
                "targets": [r["target"] for r in recipes], "common_control_seconds": common, "incomplete_trials": 0,
                "comparison_completed": comparison,
                "qualification": qualification,
                "comparison_qualified": qualified or (plan["comparison_qualified"] and not fallback)}
    if tail:
        decision["tail"] = tail
    if qualified:
        decision.update(pilot_anchor=state["cycle"] + 1, qualified_windows=0, last_window_cycle=None)
    elif fallback:
        decision.update(pilot_anchor=None, qualified_windows=0, last_window_cycle=None)
    record(work / "sustained_result.json", decision)
    return chosen, decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Register a continuation of an unstarted legacy hold")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-until", required=True)
    parser.add_argument("--challenger", type=json.loads, required=True)
    parser.add_argument("--reserve", type=json.loads)
    parser.add_argument("--pace-challenger", type=json.loads)
    args = parser.parse_args()
    with Path("runs/cadence189_inputs/gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(register_continuation(args.root.resolve(), args.challenger, args.reserve,
                                               args.pace_challenger, args.run_until, time.time()), indent=2))


def run_window(root, work, state, option, total, now, deadline, evaluate, *, identity=None, recover=None):
    if option.get("version") == REGISTRATION_VERSION:
        if identity is None:
            raise ValueError("A registered comparison needs a parent and training identity")
        return run_registered_window(root, work, state, option, total, now, deadline, evaluate, identity, recover)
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
    completed = comparison and all(row["reason"] != "incomplete" for row in results)
    conclusive = completed and bool(eligible)
    if not eligible:
        # A bounded fallback avoids repeatedly halving a cut into an immaterial acceptance.
        for target in (option["incumbent"], round(.8 * option["incumbent"])):
            if target not in {row["target"] for row in results}:
                try_target(target, False)
                if eligible:
                    break
    common = sum(row["control_seconds"] for row in results)
    chosen = choose_arm(eligible, state["checkpoint"], common)
    qualification = ("registered_passed" if conclusive else "reserve_passed" if len(results) > len(plan["targets"])
                     else "interrupted" if comparison else "incumbent_passed")
    decision = {**plan, "paired": True, "winner": chosen["target"], "arms": results, "common_control_seconds": common,
                "comparison_completed": completed, "qualification": qualification,
                "comparison_qualified": conclusive if comparison else plan["comparison_qualified"],
                "incomplete_trials": 0 if completed else plan["incomplete_trials"] + int(comparison)}
    record(work / "sustained_result.json", decision)
    return chosen, decision
