"""Checkpoint layout and the receipt for an expired single-opening gradient window."""

import json
from pathlib import Path

ATTENUATION_COMPONENT = "compensated_attenuation"
RECENT_POSTMASK = "recent_postmask_gradients"
EXPIRED_COLLECTOR = "expired_single_opening_collector"


def expired_collector_receipt(recipe, meta):
    if not isinstance(recipe, dict):
        return None
    prune, defrost, train, collector, init = (recipe.get(group) for group in ("prune", "defrost", "train", "collector", "init"))
    if not all(isinstance(group, dict) for group in (prune, defrost, train, collector, init)):
        return None
    if (train.get("retire_expired_collector") is not True or collector.get("enabled") is not True
            or prune.get("bounded_single_opening") is not True or prune.get("enabled") is not True
            or prune.get("bounded_method") != "curvature" or not prune.get("bounded_pack")
            or prune.get("fresh_window") is not True or type(prune.get("until_offset")) is not int
            or prune["until_offset"] != 0 or prune.get("every") != 132 or defrost.get("every") != 132
            or defrost.get("enabled") is not True or defrost.get("repair_recent") is not True
            or defrost.get("offset") != 69 or defrost.get("until_offset") != 69):
        return None
    source = init.get("ckpt")
    if not isinstance(source, str):
        return None
    prefix, _, suffix = Path(source).name.partition("_")
    start = suffix.partition("_")[0]
    if prefix != "step" or not start.isdecimal():
        return None
    cut = int(start)
    returned = cut + 69
    digest = prune.get("bounded_digest")
    tracker, postmask = meta.get("tracker"), meta.get(RECENT_POSTMASK, {})
    if (type(meta.get("step")) is not int or meta["step"] <= returned or meta.get("removed_since_defrost") != 0
            or train.get("collect_until_step") != returned or not isinstance(digest, str) or not digest
            or not isinstance(tracker, dict) or tracker.get("bounded_initial") != {"sha256": digest, "method": "curvature"}
            or not isinstance(postmask, dict) or postmask.get("pending_cut_step") is not None
            or ATTENUATION_COMPONENT in meta):
        return None
    return {"version": 1, "cut_step": cut, "return_step": returned, "opening_sha256": digest}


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
        raise ValueError(f"The gradient window ended after the single return and was omitted from {path}")
    return payload
