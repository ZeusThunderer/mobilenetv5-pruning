"""Replay a protected opening derived from the measured stage 3 subset."""

import hashlib
import math
from dataclasses import asdict, replace

import torch
from pruning_progressive import (
    OPENING_ONLY_CUTS,
    RECOVERY_INTERVAL,
    STAGE3_PREFIX,
    read,
    recipe_digest,
)
from pruning_progressive_rescue import timely_receipt

DIRECTORY = "stage3_opening"
ARM = "opening"


def source_pack(work, deadline):
    from pruning_progressive_compact_challenger import NEW_STREAM_ATTEMPT

    pack = work / NEW_STREAM_ATTEMPT / f"calibration_{NEW_STREAM_ATTEMPT}" / "calibration.pt"
    manifest = pack.with_suffix(".json")
    if not all(timely_receipt(path, deadline) for path in (pack, manifest)):
        raise ValueError("The stage 3 opening lacks its timely signed source pack")
    return pack, read(manifest)


def stage3_challenger_plan(work, state, original):
    from pruning_progressive_compact_challenger import new_training_stream_plan

    plan, stage, sources = new_training_stream_plan(work, state, original)
    audit_path = work / "protected_opening_layer_audit.json"
    frozen_path = work / "protected_opening_layer_audit_plan.json"
    if not all(timely_receipt(path, plan["deadline"]) for path in (audit_path, frozen_path)):
        raise ValueError("The stage 3 opening lacks its timely training-panel audit")
    audit, frozen = read(audit_path), read(frozen_path)
    subset = audit["variants"]["without_other_stages"]
    target = subset["pos_n"]
    if (audit["plan_sha256"] != recipe_digest(frozen) or frozen["source"] != state["checkpoint"]
            or frozen["deadline"] != plan["deadline"] or frozen["split"] != "train"
            or len(frozen["indices_sha256"]) != 2 or len(set(frozen["indices_sha256"])) != 2
            or type(target) is not int or not stage.target // 2 < target < stage.target
            or target != audit["group_counts"]["stage3_attention"] + audit["group_counts"]["stage3_other"]
            or audit["group_counts"]["other_stages"] != stage.target - target
            or not 0 < subset["pos_sum"] < math.inf or len(subset["panels"]) != 2
            or not all(row["wrong_to_correct"] > row["correct_to_wrong"] and row["near_boundary_mean_margin_delta"] > 0
                       for row in subset["panels"])):
        raise ValueError("The stage 3 subset did not qualify on both training panels")
    _, receipt = source_pack(work, plan["deadline"])
    if receipt["sha256"] != frozen["pack_sha256"] or receipt["source"] != plan["source"] or receipt["target"] != stage.target:
        raise ValueError("The stage 3 audit used a different archived opening")
    stage = replace(stage, cuts=OPENING_ONLY_CUTS, target=target)
    plan.update(stage=asdict(stage), checkpoint_every=stage.end - stage.start,
                early_control_holdout_every=2 * RECOVERY_INTERVAL, stage3_opening_audit_sha256=recipe_digest(audit),
                source_pack_sha256=receipt["sha256"], comparison_inputs=sources)
    return plan, stage, sources


def verify_stage3_calibration(work, plan, calibration, pack_path):
    source, receipt = source_pack(work, plan["deadline"])
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (digest != receipt["sha256"] or digest != calibration["parent_pack_sha256"]
            or digest != plan["source_pack_sha256"]
            or calibration["stage3_opening_audit_sha256"] != plan["stage3_opening_audit_sha256"]):
        raise ValueError("The stage 3 calibration changed its signed source pack")
    original = torch.load(source, mmap=True, weights_only=True, map_location="cpu")
    derived = torch.load(pack_path, mmap=True, weights_only=True, map_location="cpu")
    expected = {name: edit for name, edit in original["edits"].items() if name.startswith(STAGE3_PREFIX)}
    edits = derived["edits"]
    metadata = ("source", "budget", "risk_cap", "pruning_config", "exclude_groups", "training_screen", "layer_costs")
    if (edits.keys() != expected.keys() or original["layout"].keys() != derived["layout"].keys()
            or any(original[key] != derived[key] or derived[key] != calibration[key] for key in metadata)
            or derived["stats"] != calibration["initial_cut"] or derived["target"] != plan["stage"]["target"]
            or any(edits[name].keys() != edit.keys() or not all(torch.equal(value, edits[name][key]) for key, value in edit.items())
                   or not torch.equal(original["layout"][name], derived["layout"][name]) for name, edit in expected.items())):
        raise ValueError("The stage 3 calibration changed archived coordinates, scores or survivor reconstruction")
    measurement = read(work / "protected_opening_layer_audit.json")["variants"]["without_other_stages"]
    if (sum(edit["index"].numel() for edit in edits.values()) != measurement["pos_n"]
            or not math.isclose(derived["stats"]["pos_sum"], measurement["pos_sum"], rel_tol=1e-12)):
        raise ValueError("The stage 3 calibration changed the measured signed dose")


def stage3_cut_layers_match(cuts):
    return all(name.startswith(STAGE3_PREFIX) for row in cuts for name in row["layer_removed"])
