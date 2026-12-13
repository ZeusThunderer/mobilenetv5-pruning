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
    last_cut = 0 if single else 3 * CUT_INTERVAL
    if not single and (stage3_pair or stage3_wide):
        last_cut = scheduled_cut
    last_return = last_cut + RETURN_OFFSET
    if (train.get("retire_expired_collector") is not True or collector.get("enabled") is not True
            or prune.get("enabled") is not True
            or prune.get("bounded_method") != "curvature" or not prune.get("bounded_pack")
            or prune.get("fresh_window") is not True or type(prune.get("until_offset")) is not int
            or prune["until_offset"] != last_cut or prune.get("every") != CUT_INTERVAL or defrost.get("every") != CUT_INTERVAL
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
        receipt.update(version=2, cut_steps=list(range(start, cut + 1, CUT_INTERVAL)))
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
