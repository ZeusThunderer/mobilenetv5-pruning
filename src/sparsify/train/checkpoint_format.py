"""Checkpoint layout and receipts for completed bounded gradient windows."""

import json
from pathlib import Path

ATTENUATION_COMPONENT = "compensated_attenuation"
RECENT_POSTMASK = "recent_postmask_gradients"
EXPIRED_COLLECTOR = "expired_single_opening_collector"
CUT_INTERVAL = 132
RETURN_OFFSET = 69
PROTECTED_WIDE_CUTS = (8, 13)
PROTECTED_WIDE_CUT_OFFSETS = tuple((width - 1) * CUT_INTERVAL for width in PROTECTED_WIDE_CUTS)
DENSE_CUTS = 10
DENSE_INTERVAL, DENSE_PROTECTION = 102, 11
DENSE_CADENCE = (DENSE_INTERVAL, RETURN_OFFSET, DENSE_PROTECTION)
DENSE_LAST_CUT = (DENSE_CUTS - 1) * DENSE_INTERVAL
DENSE_STAGE2_OFFSETS = tuple(i * DENSE_INTERVAL for i in range(1, 4))
DENSE_STAGE2_MAX_COUNT = 7721
FINAL_OFFSETS = tuple(range(DENSE_INTERVAL, DENSE_LAST_CUT + 1, DENSE_INTERVAL))
FINAL_TOP1 = .813
FINAL_SAFETY_TOP1 = .812


def valid_dense_targets(targets, opening):
    return (type(opening) is int and opening > 0
            and (targets is None or type(targets) is list and len(targets) == DENSE_CUTS and targets[0] == opening
             and all(type(target) is int and target > 0 for target in targets)))


def dense_schedule(prune, defrost):
    """Return the ten-cut identity shared by training, resume and collector retirement."""
    offsets, targets = prune.get("stage2_live_offsets"), prune.get("cadence_targets")
    target, maximum = prune.get("adaptive_cut_target"), prune.get("live_stage2_max_count")
    extended = prune.get("live_msfa_cut_fraction") is not None
    if extended and (prune["live_msfa_cut_fraction"] != .05 or maximum is not None
                     or prune.get("calibrate_stage2_costs") is not True or defrost.get("ratio") != .30):
        return None
    if (type(prune.get("every")) is not int or prune["every"] != DENSE_INTERVAL
            or type(prune.get("until_offset")) is not int or prune["until_offset"] != DENSE_LAST_CUT
            or prune.get("enable_stage2_live") is not True or prune.get("calibrated_allocation") is not True
            or prune.get("live_stage2_cut_fraction") != (.22 if extended else .18) or prune.get("max_layer_cut_fraction") != .12
            or not extended and (type(maximum) is not int or not 0 < maximum <= DENSE_STAGE2_MAX_COUNT)
            or type(offsets) is not list or not offsets or tuple(offsets) != (FINAL_OFFSETS if extended else DENSE_STAGE2_OFFSETS[:len(offsets)])
            or any(type(offset) is not int for offset in offsets)
            or any(type(defrost.get(name)) is not int for name in ("every", "offset", "protect_ticks"))
            or (defrost.get("every"), defrost.get("offset"), defrost.get("protect_ticks")) != DENSE_CADENCE
            or defrost.get("ratio") not in (.30, .25) or not valid_dense_targets(targets, target)):
        return None
    return {"targets": targets.copy() if targets else [target] * DENSE_CUTS, "ratio": defrost["ratio"],
            "stage2_live_offsets": offsets.copy(), "stage2_max_count": maximum,
            **({"live_msfa_cut_fraction": .05, "live_stage2_cut_fraction": .22} if extended else {})}


def expired_collector_receipt(recipe, meta):
    if not isinstance(recipe, dict):
        return None
    prune, defrost, train, collector, init = (recipe.get(group) for group in ("prune", "defrost", "train", "collector", "init"))
    if not all(isinstance(group, dict) for group in (prune, defrost, train, collector, init)):
        return None
    single = prune.get("bounded_single_opening")
    if single is not None and type(single) is not bool:
        return None
    stage3_scope = prune.get("layer_prefix") == "blocks.3."
    scheduled_cut = prune.get("until_offset")
    stage3_pair = stage3_scope and scheduled_cut == CUT_INTERVAL
    excludes = prune.get("exclude_groups")
    stage3_wide = (stage3_scope and scheduled_cut in PROTECTED_WIDE_CUT_OFFSETS and defrost.get("protect_ticks") == 8
                    and isinstance(excludes, list) and all(group in excludes for group in ("stem", "classifier")))
    interval = prune.get("every")
    dense = interval == DENSE_INTERVAL
    if dense and (single or not stage3_scope or not isinstance(excludes, list)
                  or not all(group in excludes for group in ("stem", "classifier"))
                  or dense_schedule(prune, defrost) is None):
        return None
    last_cut = 0 if single else 3 * CUT_INTERVAL
    if not single and (stage3_pair or stage3_wide or dense):
        last_cut = scheduled_cut
    last_return = last_cut + RETURN_OFFSET
    if (train.get("retire_expired_collector") is not True or collector.get("enabled") is not True
            or prune.get("enabled") is not True
            or prune.get("bounded_method") != "curvature" or not prune.get("bounded_pack")
            or prune.get("fresh_window") is not True or type(prune.get("until_offset")) is not int
            or prune["until_offset"] != last_cut or type(interval) is not int or interval not in (CUT_INTERVAL, DENSE_INTERVAL)
            or defrost.get("every") != interval
            or defrost.get("enabled") is not True or defrost.get("repair_recent") is not True
            or defrost.get("offset") != RETURN_OFFSET or defrost.get("until_offset") != last_return
            or not single and (prune.get("loaded_calibration") or prune.get("compensated_attenuation")
                               or defrost.get("recent_postmask_gradients"))):
        return None
    source = init.get("ckpt")
    if not isinstance(source, str):
        return None
    prefix, _, suffix = Path(source).name.partition("_")
    start = suffix.partition("_")[0]
    if prefix != "step" or not start.isdecimal():
        return None
    start = int(start)
    cut, returned = start + last_cut, start + last_return
    digest = prune.get("bounded_digest")
    tracker, postmask = meta.get("tracker"), meta.get(RECENT_POSTMASK, {})
    if (type(meta.get("step")) is not int or meta["step"] <= returned or meta.get("removed_since_defrost") != 0
            or train.get("collect_until_step") != returned or not isinstance(digest, str) or not digest
            or not isinstance(tracker, dict) or tracker.get("bounded_initial") != {"sha256": digest, "method": "curvature"}
            or not isinstance(postmask, dict) or postmask.get("pending_cut_step") is not None
            or ATTENUATION_COMPONENT in meta):
        return None
    receipt = {"version": 1, "cut_step": cut, "return_step": returned, "opening_sha256": digest}
    if not single:
        receipt.update(version=2, cut_steps=list(range(start, cut + 1, interval)))
    if dense:
        schedule = dense_schedule(prune, defrost)
        if tracker.get("dense_schedule") != schedule:
            return None
        receipt["dense_schedule"] = schedule
    return receipt


def verify_expired_collector(path, recipe, meta):
    if EXPIRED_COLLECTOR not in meta:
        return False
    expected = expired_collector_receipt(recipe, meta)
    receipt = meta[EXPIRED_COLLECTOR]
    if (expected is None or receipt != expected or any(type(receipt[key]) is not int for key in ("version", "cut_step", "return_step"))
            or (path / "collector.pt").exists()
            or not all((path / name).is_file() for name in ("pruner.pt", "defroster.pt"))):
        raise ValueError(f"Invalid expired gradient collector receipt: {path}")
    return True


def saved_collector_path(path):
    """Find retained gradient tensors for a diagnostic that needs the original window."""
    payload = path / "collector.pt"
    meta = path / "meta.json"
    if not payload.is_file() and meta.is_file() and EXPIRED_COLLECTOR in json.loads(meta.read_bytes()):
        raise ValueError(f"The gradient window ended after the final return and was omitted from {path}")
    return payload
