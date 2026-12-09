"""Register one clipped, same-dose trial after an exhausted averaged pruning cycle."""

import argparse
import fcntl
import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

from fast_pruning import record
from pruning_campaign import complete_metric_lines
from pruning_sustained import (
    AVERAGED_QUALITY_STOP,
    REGISTRATION_VERSION,
    read_receipt,
    recipe_digest,
    registered_arm_label,
    registered_plan,
)

OUTLIER_ARCHIVE = "sustained_outlier_recovery"
RECOVERY_CLIP = 1024


def metrics(run):
    return [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes())]


def exhausted_outlier_evidence(root, work, state, window):
    from pruning_bounded import GRADIENT_OUTLIER, logged_gradient_peak

    plan = read_receipt(work / "sustained_average_plan.json")
    journal = read_receipt(work / "sustained_average_arms.json")
    plan_hash = recipe_digest(plan)
    recipes = plan["recipes"] + ([plan["reserve"]] if plan["reserve"] is not None else [])
    entries = journal["arms"]
    identity = plan["identity"]
    expected_arms = [(recipe, registered_arm_label(plan, recipe)) for recipe in recipes]
    if ((work / "accepted.json").exists() or plan["parent"] != state["checkpoint"] or plan["registration"] != window
            or plan["registration_sha256"] != recipe_digest(window) or plan["deadline"] != window["deadline"]
            or journal["plan_sha256"] != plan_hash or len(recipes) < 2
            or [(row["recipe"], row["label"]) for row in entries] != expected_arms
            or any(row["passed"] or row["candidate"] is not None for row in entries)
            or identity["control"].get("control_schedule", {}).get("gradient_cap") is not None
            or identity["averaging"]["timing"] != "late"):
        raise ValueError("Clipped recovery requires the exhausted registered averaged arms")

    recipe = recipes[0]
    label = registered_arm_label(plan, recipe)
    method = identity["method"]
    arm_path = Path(f"bounded_{label}_{method}") / "arm.json"
    arm = read_receipt(work / arm_path)
    dose = state["deadline_policy"]["dose"]["target"]
    cadence, ratio = identity["cut_cadence"], identity["defrost_ratio"]
    cuts, returns = arm["cuts"], arm["defrosts"]
    run = root / f"fast_c{state['cycle']+1:03d}_deadline_bounded_{label}_{method}"
    minimum = math.ceil(.98 * cadence * (dose - round(ratio * dose)))
    if (entries[0]["reason"] != "holdout" or recipe["target"] != dose
            or (arm["source"], arm["run"], arm["target"], arm["mode"]) != (state["checkpoint"], run.name, dose, method)
            or len(cuts) != cadence or len(returns) != cadence
            or sum(row["pos_n"] for row in cuts) - sum(row["restored"] for row in returns) < minimum):
        raise ValueError("Clipped recovery requires a rejected incumbent with a complete registered dose")

    control = read_receipt(work / "sustained_average_precontrol_result.json")
    reference, = control["controls"]
    if ((control["source"], control["start"], control["end"], control["deadline"]) !=
            (state["checkpoint"], state["step"], identity["averaging"]["end"], window["deadline"])
            or reference["source"] != state["checkpoint"] or reference["end"] != control["end"]
            or reference["mask_positions_verified"] is not True):
        raise ValueError("Clipped recovery requires the original same-parent reference")
    events = metrics(run)
    peak = logged_gradient_peak(row for row in events if row["step"] >= returns[-1]["step"])
    reference_peak = logged_gradient_peak(metrics(Path(reference["checkpoint"]).parents[1]))
    if peak < GRADIENT_OUTLIER or not 0 < reference_peak < RECOVERY_CLIP:
        raise ValueError("Clipped recovery requires a post-return gradient outlier above the matched reference")

    frozen = arm["bounded_cut"]
    relative = Path(frozen["pack"]).relative_to(root / work.name)
    pack = work / relative
    receipt = read_receipt(pack.with_suffix(".json"))
    first = next(row for row in events if row["kind"] == "prune")
    if (frozen["method"] != method or first["method"] != method or first["first_mask_sha256"] != frozen["sha256"]
            or (receipt["source"], receipt["target"], receipt["sha256"]) != (state["checkpoint"], dose, frozen["sha256"])):
        raise ValueError("Clipped recovery requires the original signed calibration")
    with pack.open("rb") as file:
        file_hash = hashlib.file_digest(file, "sha256").hexdigest()
    return {"gradient_cap": RECOVERY_CLIP, "parent_sha256": identity["checkpoint_sha256"], "failed_plan_sha256": plan_hash,
            "failed_journal_sha256": recipe_digest(journal), "arm_receipt": str(arm_path), "arm_sha256": recipe_digest(arm),
            "pack": str(relative), "pack_sha256": frozen["sha256"], "pack_file_sha256": file_hash,
            "gradient_peak": peak, "reference_peak": reference_peak}


def register_outlier_recovery(root, now):
    """Keep the old receipts and accepted cursor under the launcher's exclusive lock."""
    state, stop, current = (read_receipt(root / name) for name in ("accepted.json", "status.json", "settings.json"))
    if stop.get("state") != "quality_stop" or stop.get("reason") != AVERAGED_QUALITY_STOP:
        raise ValueError("Clipped recovery requires the original quality stop")
    archive = root / OUTLIER_ARCHIVE
    before = archive / "settings.json"
    original = read_receipt(before) if before.is_file() else current
    window = original["sustained_window"]
    deadline = datetime.fromisoformat(original["run_until"])
    if (window["version"] != REGISTRATION_VERSION or "outlier_recovery" in window or original.get("bounded_grad_clip") is not None
            or state["deadline_policy"].get("gradient_cap") is not None
            or deadline.utcoffset() is None or not now < deadline.timestamp() == window["deadline"] == stop.get("deadline")
            or state["deadline_policy"]["sustained"]["registration_sha256"] != recipe_digest(window)):
        raise ValueError("The archived pruning registration or deadline differs from the accepted parent")
    work = root / f"cycle_{state['cycle']+1:03d}"
    archived = archive / work.name
    frozen = archived if archived.is_dir() else work
    evidence = exhausted_outlier_evidence(root, frozen, state, window)
    plan = read_receipt(frozen / "sustained_average_plan.json")
    option = {**window, "start_cycle": state["cycle"], "source": state["checkpoint"], "incumbent": plan["recipes"][0],
              "challenger": plan["reserve"] or plan["recipes"][1], "outlier_recovery": evidence}
    option.pop("reserve", None)
    registered_plan(root, state, option, original["prunable_weights"], now, window["deadline"])
    updated = {**original, "sustained_window": option, "bounded_grad_clip": RECOVERY_CLIP}
    manifest = archive / "registration.json"
    identity = {"window": option, "stop": stop, "parent_receipt_sha256": recipe_digest(state)}
    if manifest.is_file() and read_receipt(manifest) != identity:
        raise ValueError("The one clipped recovery was already registered for different evidence")
    if current == updated and manifest.is_file() and archived.is_dir():
        return option
    if current != original or (archived.exists() and work.exists()):
        raise ValueError("The campaign changed during clipped recovery registration")
    archive.mkdir(exist_ok=True)
    if not before.is_file():
        record(before, original)
    if not manifest.is_file():
        record(manifest, identity)
    if not archived.is_dir():
        work.rename(archived)
    record(root / "settings.json", updated)
    return option


def authorized_outlier_recovery(root, state, option, stop):
    archive = root / OUTLIER_ARCHIVE
    try:
        identity = read_receipt(archive / "registration.json")
        expected = {"window": option, "stop": stop, "parent_receipt_sha256": recipe_digest(state)}
        if identity != expected or (state["cycle"], state["checkpoint"]) != (option["start_cycle"], option["source"]):
            return False
        original = read_receipt(archive / "settings.json")["sustained_window"]
        work = archive / f"cycle_{state['cycle']+1:03d}"
        return (exhausted_outlier_evidence(root, work, state, original) == option["outlier_recovery"]
                and read_receipt(root / "settings.json").get("bounded_grad_clip") == RECOVERY_CLIP)
    except (OSError, KeyError, TypeError, ValueError, StopIteration):
        return False


def frozen_outlier_cut(root, state, option):
    evidence = option["outlier_recovery"]
    work = root / OUTLIER_ARCHIVE / f"cycle_{state['cycle']+1:03d}"
    arm = read_receipt(work / evidence["arm_receipt"])
    pack = work / evidence["pack"]
    with pack.open("rb") as file:
        file_hash = hashlib.file_digest(file, "sha256").hexdigest()
    if (arm["source"] != state["checkpoint"] or recipe_digest(arm) != evidence["arm_sha256"]
            or file_hash != evidence["pack_file_sha256"]):
        raise ValueError("The archived first-cut calibration changed")
    return {**arm["bounded_cut"], "pack": str(pack)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    with Path("runs/cadence189_inputs/gpu0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(register_outlier_recovery(args.root.resolve(), now=time.time()), indent=2))
