"""Bounded paired qualification and continuous protected hybrid pruning."""
import hashlib
import json
from math import cos, pi

from ..pruning.hybrid import BUDGET, MIN_CUT, ROW_FLOOR
from .hybrid import CE_GUARD, TARGET, TRAJECTORY_STEPS, Block, assess
from .lamp import POLISH_AT

REVISION = "protected_trajectory_1"
STEPS = TRAJECTORY_STEPS
PEAK = 1.9e-6
LIMIT = 2 * 3600
MAX_CUTS = 4
WITNESSES = (1, 125, 250, 2500, 4500, 4750, 5000)
RECIPE = {
    "execution": REVISION, "steps": STEPS, "peak_lr": PEAK, "warmup": 100, "lr_floor": .08,
    "paired_opening": 2, "cut": MIN_CUT, "max_cuts": MAX_CUTS, "budget": BUDGET,
    "pair_delta": .005, "ce_limit": CE_GUARD, "min_top1": .813,
    "checks": [4500, 4750, 5000], "max_repeat_seconds": LIMIT, "max_failed_cuts": 2,
    "protect": {"row_floor": ROW_FLOOR, "column": True, "group": 64, "cumulative_fraction": .01},
    "calibration_offset": 6000, "diagnostic_offset": 8000, "diagnostic_batches": 4,
    "probe_steps": [250, 1500, 3000, 4000], "warn_ce_delta": .20, "abort_ce_delta": .50,
    "refresh_lr": 6e-7, "retry_lr": 1.1e-6, "recovery_steps": 2500,
    "witnesses": list(WITNESSES),
    "allocation": ["protected", "layer_density", "layer_and_group_density"],
}
SHA = hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest()

# Never mutate the recipe or hash used to validate the paired opening.
CE_REVISION = "protected_ce_2"
CE_RECIPE = {
    "execution": CE_REVISION, "predecessor": SHA, "warning_ce": .001376, "warning_correct": 7,
    "repair_max": .725, "repair_min_top1": .809, "continuation_fades": 1,
    "direct_passes": 2, "base_fades": 2, "allocation_trials": 2, "shortlist_ratio": 2,
    "overhead_fraction": .05, "reference_seconds": 2427, "repair_seconds": 1250,
    "target_per_window": 300_000, "window_seconds": LIMIT, "duration_samples": 3,
    "selector": "joint_train_residual", "receipts": "linked_windows_1",
}
CE_SHA = hashlib.sha256(json.dumps(CE_RECIPE, sort_keys=True).encode()).hexdigest()


def revision(cursor):
    return CE_REVISION if "ce" in cursor.get("trajectory", {}) else REVISION


def new_state(now, source):
    return {"start": now, "last_gain": now, "since": now, "failures": 0, "allocation": 0,
            "cuts": 2, "peak": PEAK, "anchor": source, "net": 0, "rotations": 0}


def rate(peak, offset, steps=STEPS):
    if offset <= 100:
        return peak * (.2 + .8 * offset / 100)
    return peak * (.08 + .92 * (1 + cos(pi * (offset - 100) / (steps - 100))) / 2)


def protected_block(live, cuts):
    left = live - TARGET
    if left <= 0:
        return Block("polish", STEPS)
    n = min(cuts, (left + MIN_CUT - 1) // MIN_CUT)
    return Block("prune", STEPS, MIN_CUT, n, 1)


def grade(window, live, source_live, reference=None):
    """The control is at the current anchor density, which can differ from C450."""
    result = assess(window, live, reference, control_live=source_live)
    return {**result, "max_ce": max(r["loss"] for r in window), "observations": len(window)}


def plan(state, block, result, live, parent_live, now):
    """Return a decision and schedule. A failed paired arm cannot qualify by unpaired repair."""
    if block.mode == "control":
        return "control", protected_block(parent_live, 2)
    paired = "reference" in state
    passed = result["passed"]
    amount = parent_live - live
    if now >= POLISH_AT or block.mode == "polish":
        return ("accept" if passed else "rollback"), Block("polish", STEPS)
    if passed and amount > 0:
        state.update(last_gain=now, since=now, failures=0, net=state["net"] + amount)
        # Grow one increment only after a full direct pass with room for
        # another comparable change. A marginal pass keeps the current dose.
        cuts = amount // MIN_CUT
        room = result["max_ce"] <= CE_GUARD - .001 and result["min_top1"] >= .815
        if paired and not state["control_passed"]:
            room = False
        state["cuts"] = min(MAX_CUTS, cuts + int(room and block.mode == "prune"))
        state["peak"] = PEAK if not state["allocation"] else RECIPE["retry_lr"]
        return "accept", protected_block(live, state["cuts"])
    if block.mode == "refresh":
        # Always leave the fixed-mask phase. A rejected refresh cannot
        # schedule another one, even when the time budget is exhausted.
        state.update(peak=RECIPE["retry_lr"] if passed else RECIPE["refresh_lr"], since=now)
        return ("accept" if passed else "rollback"), protected_block(parent_live, state["cuts"])
    if (not paired and block.mode == "prune" and amount > 0 and not result.get("reason")
            and state["failures"] == 0 and now - state["since"] < LIMIT
            and result["max_ce"] <= .725 and result["min_top1"] >= .809):
        state["peak"] = RECIPE["refresh_lr"]
        return "recover", Block("recover", RECIPE["recovery_steps"])
    state["failures"] += 1
    state["allocation"] = 1 + state["allocation"] % 2
    state["cuts"] = max(1, state["cuts"] - 1)
    state["peak"] = RECIPE["retry_lr"]
    if (state["failures"] >= 2 or now - state["since"] >= LIMIT
            or paired and not state["control_passed"] or result.get("reason")):
        state.update(failures=0, since=now, rotations=state["rotations"] + 1,
                     peak=RECIPE["refresh_lr"])
        return "rollback", Block("refresh", STEPS)
    return "rollback", protected_block(parent_live, state["cuts"])


def validate_receipt(row, block):
    """Rebuild the grade without relying on the current controller or mutable cursor."""
    if (row["execution_sha256"] != SHA or block.mode not in ("control", "prune", "refresh", "recover", "polish")
            or block.steps != (RECIPE["recovery_steps"] if block.mode == "recover" else STEPS)
            or row["peak_lr"] not in (PEAK, RECIPE["retry_lr"], RECIPE["refresh_lr"])
            or row["window"][-1]["train_step"] != row["data_start"] + block.steps
            or any(r["train_step"] != row["data_start"] + block.steps + r["step"] - row["step"]
                   for r in row["window"])):
        raise ValueError("Invalid trajectory schedule")
    cuts = row["cuts"]
    if block.mode == "recover":
        if not 1 <= len(cuts) <= MAX_CUTS:
            raise ValueError("Missing recovery mask history")
    elif len(cuts) != block.cuts or block.cuts > MAX_CUTS:
        raise ValueError("Wrong number of fades")
    for index, cut in enumerate(cuts, start=1):
        if (cut["ordinal"] != index or cut["requested"] != MIN_CUT or cut["row_floor"] != ROW_FLOOR
                or cut["allocation"] != row["allocation"] or cut["allocation"] not in (0, 1, 2)
                or cut["candidates"]["before_topk"] < MIN_CUT):
            raise ValueError("Invalid protected fade")
    ref = row.get("control")
    if row["paired"] != (ref is not None):
        raise ValueError("Missing paired measurements")
    if ref is not None and (block != protected_block(row["parent_live"], 2) or row["peak_lr"] != PEAK
                            or row["allocation"] or ref[-1]["step"] != row["step"] - STEPS
                            or row["control_batches"] != row["batch_digests"]
                            or set(row["batch_digests"]) != set(map(str, WITNESSES))
                            or any(len(digest) != 64 for digest in row["batch_digests"].values())
                            or ref[0]["step"] != row["data_start"] + STEPS - 500
                            or any(r["train_step"] != r["step"] for r in ref)):
        raise ValueError("Wrong paired control")
    return grade(row["window"], row["live_weights"], row["parent_live"], ref)
