"""Bounded continuation for an unpaired CE miss. Only a verified export earns credit."""
import hashlib
import json
import math
from statistics import mean

from ..pruning.hybrid import BUDGET, MIN_CUT, ROW_FLOOR
from . import trajectory as t
from .hybrid import CE_GUARD, TOP1_FLOOR, Block, ce_only
from .lamp import FREEZE, POLISH_AT

RULES = t.CE_RECIPE
REPAIR = Block("recover", t.RECIPE["recovery_steps"])
REFRESH = Block("refresh", t.STEPS)
POLISH = Block("polish", t.STEPS)


def warning(row):
    correct = round(row["min_top1"] * 10000) - round(TOP1_FLOOR * 10000)
    margin = CE_GUARD - max(x["loss"] for x in row["window"])
    return {"spare_correct": correct, "spare_ce": margin,
            "protect": correct <= RULES["warning_correct"] or margin <= RULES["warning_ce"] + 1e-12}


def initialize(state, frontier, now, block_start):
    if "anchor" in state or "reference" in state or "ce" in state:
        raise ValueError("CE migration requires a settled unpaired trajectory")
    state["ce"] = {
        "start": now, "initial_live": frontier["live_weights"], "initial_net": state["net"],
        "initial_ce": frontier["mean_ce"], "block_start": block_start,
        "trail": [], "timeline": [], "durations": {}, "streak": 0, "last_dose": 2,
        "ranking": True, "costs": [], "warning": warning(frontier),
        "last_rotation": state["since"], "disabled_reason": None,
    }


def estimate(ce, mode):
    samples = ce["durations"].get(mode)
    if samples:
        return mean(samples)
    return RULES["repair_seconds" if mode == "recover" else "reference_seconds"]


def can_repair(result):
    return (not result["passed"] and not result.get("reason") and "pairs" not in result
            and result["observations"] == 3 and result["max_ce"] <= RULES["repair_max"]
            and result["min_top1"] >= RULES["repair_min_top1"])


def improving(first, repaired):
    return (ce_only(first) and ce_only(repaired) and first["max_ce"] <= RULES["repair_max"]
            and repaired["mean_ce"] < first["mean_ce"] and repaired["max_ce"] < first["max_ce"])


def _disable(ce, reason):
    if ce["ranking"]:
        ce.update(ranking=False, disabled_reason=reason)


def _timing(state, node, result, net, frontier, now):
    ce = state["ce"]
    mode = node["schedule"]["mode"]
    elapsed = max(0., now - ce["block_start"])
    if not result.get("reason") and elapsed:
        timings = ce["durations"].setdefault(mode, [])
        timings.append(elapsed)
        del timings[:-RULES["duration_samples"]]
    if mode == "prune" and any(c.get("rerank") for c in node["cuts"]):
        cost = sum(x["rerank_seconds"] for x in node["cuts"])
        samples = ce["costs"]
        samples.append([cost, elapsed, net])
        del samples[:-2]
        if len(samples) == 2:
            seconds = sum(s[1] for s in samples)
            rate = sum(s[2] for s in samples) / max(1., seconds)
            if (sum(s[0] for s in samples) > 2 * RULES["reference_seconds"] * RULES["overhead_fraction"]
                    and rate <= 2 * MIN_CUT / RULES["reference_seconds"]):
                _disable(ce, "reranking_cost")
    ce["timeline"].append({
        "start": ce["block_start"], "t": now, "mode": mode, "gain": net,
        "direct": mode == "prune" and not ce["trail"] and net > 0,
        "min_top1": result.get("min_top1"), "max_ce": result.get("max_ce"),
        "frontier_ce": frontier["mean_ce"], "step": node["step"],
    })
    ce["block_start"] = now
    if now - max(state["last_gain"], ce["start"]) >= 2 * t.LIMIT and not net:
        _disable(ce, "two_empty_intervals")


def intervals(ce, now, active=None):
    """Two disjoint trailing windows. Incomplete intervals cannot certify a sustained rate."""
    result = []
    for end in (now - t.LIMIT, now):
        left = end - t.LIMIT
        start = max(left, ce["start"])
        elapsed = max(0., end - start)
        rows = [r for r in ce["timeline"] if start < r["t"] <= end]
        previous = [r for r in ce["timeline"] if r["t"] <= start]
        before = previous[-1]["frontier_ce"] if previous else ce["initial_ce"]
        gain = sum(x["gain"] for x in rows)
        attempts = sum(x["mode"] == "prune" for x in rows)
        repairs = [r for r in ce["timeline"] if r["mode"] == "recover"]
        if active == "recover":
            repairs.append({"start": ce["block_start"], "t": now})
        result.append({
            "seconds": round(elapsed, 1), "net": gain,
            "net_per_hour": round(gain * 3600 / elapsed) if elapsed else None,
            "direct_rate": sum(x["direct"] for x in rows) / attempts if attempts else None,
            "repair_seconds": round(sum(max(0., min(end, r["t"]) - max(start, r["start"]))
                                        for r in repairs), 1),
            "min_top1": min((x["min_top1"] for x in rows if x["min_top1"] is not None), default=None),
            "max_ce": max((x["max_ce"] for x in rows if x["max_ce"] is not None), default=None),
            "ce_per_million": (rows[-1]["frontier_ce"] - before) * 1e6 / gain if gain else None,
            "target_met": left >= ce["start"] and gain >= RULES["target_per_window"],
        })
    return {"intervals": result, "sustained": all(x["target_met"] for x in result)}


def plan(state, node, result, frontier, now):
    """Schedule from the confirmed ancestor. Neither a repair nor a bridge earns partial credit."""
    ce = state["ce"]
    mode = node["schedule"]["mode"]
    trail = ce["trail"]
    passed = result["passed"]
    expected = ce["initial_live"] - (state["net"] - ce["initial_net"])
    if passed and mode in ("prune", "recover"):
        gain = expected - node["live_weights"]
        if gain <= 0 or frontier["live_weights"] != node["live_weights"]:
            raise ValueError("Missing or duplicate confirmed deletion credit")
    else:
        if expected != frontier["live_weights"]:
            raise ValueError("Uncommitted frontier change")
        gain = 0
    _timing(state, node, result, gain, frontier, now)
    live = frontier["live_weights"]
    block_seconds = estimate(ce, "prune")
    time_left = min(state["since"] + t.LIMIT, POLISH_AT) - now
    expired = now - state["since"] >= t.LIMIT
    if gain:
        dose = node["schedule"]["cuts"]
        direct = not trail and mode == "prune" and dose >= RULES["base_fades"]
        if direct:
            ce["last_dose"] = dose
        room = (CE_GUARD - result["max_ce"] > RULES["warning_ce"] + 1e-12
                and round(result["min_top1"] * 10000) > 8130 + RULES["warning_correct"])
        ce["streak"] = ce["streak"] + 1 if direct and room else 0
        promote = ce["streak"] >= RULES["direct_passes"]
        if promote:
            ce["streak"] = 0
        state.update(net=state["net"] + gain, failures=0, last_gain=now, since=now,
                     cuts=min(t.MAX_CUTS, dose + int(promote)) if direct else RULES["base_fades"],
                     peak=t.PEAK if not state["allocation"] else t.RECIPE["retry_lr"])
        action = "accept"
    elif mode in ("refresh", "polish"):
        ce["streak"] = 0
        state["peak"] = t.RECIPE["retry_lr"] if passed else t.RECIPE["refresh_lr"]
        action = "accept" if passed else "rollback"
    else:
        ce["streak"] = 0
        if not expired and state["failures"] == 0:
            if (not trail and mode == "prune" and can_repair(result)
                    and time_left >= estimate(ce, "recover")):
                state["peak"] = t.RECIPE["refresh_lr"]
                trail.append(node)
                return "recover", REPAIR
            if (mode == "recover" and len(trail) == 1 and not result.get("reason")
                    and improving(measure(trail[0]), result) and time_left >= block_seconds
                    and node["live_weights"] > t.TARGET):
                state["peak"] = t.RECIPE["retry_lr"]
                trail.append(node)
                return "continue_once", t.protected_block(node["live_weights"], 1)
        state["failures"] += 1
        state["allocation"] = 1 + state["allocation"] % RULES["allocation_trials"]
        state["cuts"] = ce["last_dose"] if state["cuts"] > ce["last_dose"] else 1
        state["peak"] = t.RECIPE["retry_lr"]
        action = "rollback"
    rotate = (not gain and mode not in ("refresh", "polish")
              and (expired or state["failures"] >= 2 or len(trail) == 2 or result.get("reason")))
    ce["trail"] = []
    if mode == "polish" or now + block_seconds >= POLISH_AT or live <= t.TARGET:
        state["peak"] = t.RECIPE["refresh_lr"]
        return action, POLISH
    if rotate:
        state.update(failures=0, since=now, rotations=state["rotations"] + 1,
                     peak=t.RECIPE["refresh_lr"])
        ce["last_rotation"] = now
        return action, REFRESH
    return action, t.protected_block(live, state["cuts"])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def measure(node):
    return t.grade(node["window"], node["live_weights"], node["source_live"])


def seal(node, snapshot_sha=None):
    if snapshot_sha is not None:
        node["snapshot_sha256"] = snapshot_sha
    node["receipt_sha256"] = fingerprint({k: v for k, v in node.items() if k != "receipt_sha256"})


def stage(cursor, parent, live, now):
    state = cursor["trajectory"]
    ce = state["ce"]
    history = ce["trail"]
    origin = history[-1] if history else parent
    node = {"source_step": origin["step"], "source_live": origin["live_weights"],
            "source_sha256": origin["receipt_sha256"] if history else parent["model_sha256"],
            "step": cursor["step"], "schedule": cursor["stage"], "data_start": cursor["data_start"],
            "window": cursor["window"], "live_weights": live, "cuts": cursor["cuts"],
            "allocation": state["allocation"], "peak_lr": state["peak"],
            "started_at": ce["block_start"], "ended_at": now, "warning": ce["warning"]}
    seal(node)
    return node


def _valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _verify_cut(cut, ordinal, allocation, cap):
    if (cut["ordinal"] != ordinal or cut["requested"] != MIN_CUT or cut["row_floor"] != ROW_FLOOR
            or cut["allocation"] != allocation or cut["candidates"]["before_topk"] < MIN_CUT
            or not 0 < cut["signed_sum"] <= BUDGET
            or not 0 <= cut["stage2"] <= int(cap * MIN_CUT)
            or sum(cut["groups"].values()) != MIN_CUT):
        raise ValueError("Invalid signed cut in CE history")
    if "projections" in cut:
        groups = cut["projections"]
        if (sum(v["removed"] for v in groups.values()) != MIN_CUT
                or sum(v["removed"] for k, v in groups.items() if k.startswith("2/")) != cut["stage2"]
                or not math.isclose(sum(v["signed_sum"] for v in groups.values()), cut["signed_sum"])
                or not 0 <= cut["residual_after"] <= cut["residual_before"] < math.inf):
            raise ValueError("Inconsistent residual accounting")


def validate_chain(nodes, parent_step, parent_live, parent_sha, stage2_cap, *, provisional=False):
    """Check all intermediate decisions independently of mutable worker state."""
    if not 1 <= len(nodes) <= (2 if provisional else 3) or not _valid_sha(parent_sha):
        raise ValueError("Missing or repeated CE path")
    results = []
    for index, node in enumerate(nodes):
        mode = node["schedule"]["mode"]
        block = Block(**node["schedule"])
        expected = (Block("prune", t.STEPS, MIN_CUT, block.cuts, 1) if mode == "prune"
                    else {"refresh": REFRESH, "polish": POLISH, "recover": REPAIR}.get(mode))
        intermediate = provisional or index + 1 < len(nodes)
        if (node["receipt_sha256"] != fingerprint({k: v for k, v in node.items() if k != "receipt_sha256"})
                or node["source_step"] != parent_step or node["source_live"] != parent_live
                or node["source_sha256"] != parent_sha or node["allocation"] not in (0, 1, 2)
                or node["peak_lr"] not in (t.PEAK, t.RECIPE["retry_lr"], t.RECIPE["refresh_lr"])
                or not 0 < node["started_at"] <= node["ended_at"] < FREEZE
                or node["data_start"] < parent_step or node["step"] != node["data_start"] + block.steps
                or node["live_weights"] != parent_live - block.cuts * MIN_CUT
                or block != expected or len(node["cuts"]) != block.cuts or block.cuts > t.MAX_CUTS
                or node["window"][-1]["step"] != node["step"]
                or any(x["train_step"] != x["step"] for x in node["window"])
                or intermediate != _valid_sha(node.get("snapshot_sha256"))
                or mode == "prune" and node["started_at"] >= POLISH_AT):
            raise ValueError("Invalid CE stage identity or schedule")
        if index and (node["data_start"] != parent_step or node["started_at"] < nodes[index - 1]["ended_at"]
                      or node["allocation"] != nodes[0]["allocation"]):
            raise ValueError("Discontinuous CE trajectory")
        if (index == 0 and mode == "recover" or intermediate and index == 0 and mode != "prune"
                or index == 1 and (block != REPAIR or node["peak_lr"] != t.RECIPE["refresh_lr"])
                or index == 2 and (mode != "prune" or block.cuts != 1
                                   or node["peak_lr"] != t.RECIPE["retry_lr"])):
            raise ValueError("Invalid CE repair or continuation")
        for ordinal, cut in enumerate(node["cuts"], 1):
            _verify_cut(cut, ordinal, node["allocation"], stage2_cap(parent_live))
        grade = measure(node)
        if intermediate and (not can_repair(grade) or index == 1 and not improving(results[0], grade)):
            raise ValueError("Unqualified intermediate stage")
        results.append(grade)
        parent_step, parent_live, parent_sha = node["step"], node["live_weights"], node["receipt_sha256"]
    return results[-1]


def validate_receipt(row, stage2_cap):
    nodes = row["stages"]
    grade = validate_chain(nodes, row["parent_step"], row["parent_live"], row["parent_sha256"], stage2_cap)
    last = nodes[-1]
    if (row["execution"] != t.CE_REVISION or row["execution_sha256"] != t.CE_SHA
            or row["paired"] or "control" in row or not grade["passed"]
            or row["cuts"] != [cut for node in nodes for cut in node["cuts"]]
            or any(row[k] != last[k] for k in ("window", "step", "schedule", "live_weights",
                                               "data_start", "peak_lr", "allocation"))
            or not last["ended_at"] <= row.get("accepted_at", last["ended_at"]) < FREEZE
            or row["parent_live"] - row["live_weights"] != len(row["cuts"]) * MIN_CUT):
        raise ValueError("Unqualified CE publication")
    return grade
