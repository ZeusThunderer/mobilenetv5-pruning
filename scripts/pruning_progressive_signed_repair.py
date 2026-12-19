"""Replay a signed repair with a measured continuous no-cut control."""

import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import torch
from fast_pruning import verify_control_anchor
from pruning_campaign import complete_metric_lines, validate_training_inputs
from pruning_pilot import complete_checkpoint, holdout, same_checkpoint_masks
from pruning_profile_study import matched_window
from pruning_progressive import (
    STAGE3_PRUNING_CONFIG,
    physical_nonzeros,
    read,
    recipe_digest,
    record,
    verify_dose,
)
from pruning_progressive_rescue import timely_receipt
from pruning_progressive_stage3 import stage3_challenger_plan

from sparsify.pruning.saved_mask_repair import (
    digest_file,
    load_plan,
    verify_repaired_checkpoint_mask,
)
from sparsify.train.recovery import (
    COMPLETE_STEP,
    RECOVERY_DECISION,
    RECOVERY_INTERVAL,
    RecoveryGate,
    recovery_window_passes,
)
from sparsify.train.state import lr_lambda

DIRECTORY = "wider_stage3_signed_repair_control"
REASON = "progressive_signed_repair_pair"
REPAIR = "wider_stage3_signed_repair"
OPENING = "wider_stage3_cut"
REFERENCE = "wider_training_crops"
RESUME_COMPONENTS = ("halt.pt", "meta.json", "model.pt", "optimizer.pt", "recovery_average.pt", "scheduler.pt")


def passed_signed_repair(work, deadline):
    path = work / DIRECTORY / "result.json"
    return timely_receipt(path, deadline) and read(path).get("passed") is True


def verify_matched_schedules(candidate, control, start, end):
    """Match the actual update multiplier across the in-place averaging boundary."""
    ignored = {"schedule", "min_lr_ratio", "recovery_start_step", "recovery_decay_steps"}
    candidate_opt, control_opt = (cfg["optim"] for cfg in (candidate, control))
    candidate_lr, control_lr = (lr_lambda(SimpleNamespace(**opt)) for opt in (candidate_opt, control_opt))
    if (any(candidate[key] != control[key] for key in ("seed", "data", "aug", "model"))
            or {k: v for k, v in control_opt.items() if k not in ignored}
            != {k: v for k, v in candidate_opt.items() if k not in ignored}
            or candidate_opt["schedule"] != "constant"
            or control_opt["schedule"] != "linear_tail_recovery" or control_opt["min_lr_ratio"] != 1
            or any(candidate_lr(step) != control_lr(step) for step in range(start, end + 1))):
        raise ValueError("The signed repair and continuous control use different optimizer or data settings")
    moving, fixed = (cfg["train"] for cfg in (candidate, control))
    if (moving.get("fixed_recovery_average_start") != start
            or fixed.get("fixed_recovery_average_start") != start - 2 * RECOVERY_INTERVAL
            or fixed.get("staged_endpoint") != start + RECOVERY_INTERVAL
            or any(cfg.get("recovery_average_new_fraction") not in (None, .5)
                   or cfg.get("recovery_weight_average_every") != RECOVERY_INTERVAL
                   or cfg.get("eval_every") != RECOVERY_INTERVAL or cfg.get("grad_accum_steps", 1) != 1
                   for cfg in (moving, fixed))):
        raise ValueError("The signed repair and control use different averaging or update cadences")


def verify_control_resume(directory, state, reference, control_plan, control_run, start):
    prior = Path(reference["checkpoint"])
    archive = directory / "resume_start"
    stopped = control_plan["control_resume_step"]
    retained = read(directory / "resume_start_identity.json")
    files = {name: archive / name for name in RESUME_COMPONENTS}
    if any(not path.is_file() or path.is_symlink() for path in files.values()):
        raise ValueError("The retained no-cut checkpoint is incomplete")
    identities = {name: [info.st_ino, info.st_size, info.st_mtime_ns]
                  for name, info in ((name, path.stat()) for name, path in files.items())}
    if retained != {"source": str(prior), "step": stopped, "components": identities}:
        raise ValueError("The retained no-cut checkpoint changed after its verified hard link")
    if (Path(control_plan["control_resume"]) != prior or prior.parents[1] != control_run
            or Path(control_plan["parent"]) != Path(state["checkpoint"])
            or control_plan["average_anchor_step"] != start or not start < stopped < start + RECOVERY_INTERVAL
            or read(archive / "meta.json")["step"] != stopped
            or not same_checkpoint_masks(Path(state["checkpoint"]), archive)):
        raise ValueError("The retained off-grid control changed its anchor or accepted mask")
    average = torch.load(archive / "recovery_average.pt", map_location="cpu", mmap=True, weights_only=True)
    events = [row for _, row in complete_metric_lines((control_run / "metrics.jsonl").read_bytes())]
    if (average.get("step") != stopped or average.get("anchor_step") != start
            or average.get("interval") != RECOVERY_INTERVAL or average.get("new_fraction", .5) != .5
            or not average.get("anchors")
            or sum(row["step"] == start and row["kind"] == "recovery_weight_average" for row in events) != 1):
        raise ValueError("The continuous control lacks the in-place average at the matched boundary")
    return archive


def verified_signed_repair(root, work, state, original, *, create=False):
    from pruning_bounded import observed_full_recovery

    deadline = original["deadline"]
    if not passed_signed_repair(work, deadline):
        raise ValueError("The saved signed repair has no passing paired control")
    plan, stage, sources = stage3_challenger_plan(work, state, original)
    directory = work / DIRECTORY
    repair_work, opening_work, reference_work = (work / name for name in (REPAIR, OPENING, REFERENCE))
    documents = (repair_work / "plan.json", repair_work / "result.json", opening_work / "plan.json",
                 opening_work / "result.json", reference_work / "plan.json", reference_work / "result.json",
                 directory / "plan.json", directory / "result.json", repair_work / "repair.pt")
    if not all(timely_receipt(path, deadline) for path in documents):
        raise ValueError("The signed repair lacks its timely preparation, calibration or paired evidence")
    identity = directory / "resume_start_identity.json"
    if not timely_receipt(identity, deadline):
        raise ValueError("The signed repair lacks its retained no-cut checkpoint receipt")
    repair_plan, repair_result, opening_plan, opening_result, reference_plan, reference, control_plan, report = map(
        read, documents[:-1],
    )
    crop = repair_plan["crop_scale"]
    stage = replace(stage, target=opening_plan["target"])
    plan.update(stage=asdict(stage), stage3_only=True, pruning_config=str(STAGE3_PRUNING_CONFIG),
                continuous_compact_recovery=False, training_crop_scale=crop)
    if (any(item["parent"] != state["checkpoint"] or item["deadline"] != deadline
            for item in (repair_plan, opening_plan, reference_plan, control_plan))
            or opening_plan["stage"] != asdict(stage) or opening_plan["crop_scale"] != crop
            or reference_plan["new_crop_scale"] != crop or control_plan["crop_scale"] != crop
            or opening_result["plan_sha256"] != recipe_digest(opening_plan)
            or repair_plan["rejection_sha256"] != recipe_digest(opening_result)
            or repair_result["plan_sha256"] != recipe_digest(repair_plan)
            or control_plan["repair_result_sha256"] != recipe_digest(repair_result)
            or control_plan["wider_control_sha256"] != recipe_digest(reference)
            or reference["plan_sha256"] != recipe_digest(reference_plan)
            or report["plan_sha256"] != recipe_digest(control_plan)):
        raise ValueError("The signed repair differs from its accepted parent, crop or measured control")

    raw = Path(repair_plan["candidate"])
    start = int(raw.name.removeprefix("step_"))
    end = start + repair_plan["steps"]
    window = tuple(range(start + RECOVERY_INTERVAL, end + 1, RECOVERY_INTERVAL))
    cut, control = (Path(report[side]) for side in ("candidate", "control"))
    if (start != stage.window[1] or window != tuple(control_plan["window"])
            or len(window) != 3 or opening_result["checkpoint"] != str(raw) or opening_result["candidate_absolute_pass"]
            or repair_result["checkpoint"] != str(cut) or repair_result["passed_absolute"] is not True
            or any(tip != complete_checkpoint(tip.parents[1], end) for tip in (cut, control))):
        raise ValueError("The signed repair uses a different original cut or final recovery boundary")
    pack = opening_work / "calibration.pt"
    manifest_path = pack.with_suffix(".json")
    if not all(timely_receipt(path, deadline) for path in (pack, manifest_path)):
        raise ValueError("The signed repair lacks its original calibration pack")
    pack_digest = digest_file(pack)
    manifest = read(manifest_path)
    raw_run = raw.parents[1]
    raw_config = read(raw_run / "config.json")
    cuts = [row for _, row in complete_metric_lines((raw_run / "metrics.jsonl").read_bytes()) if row["kind"] == "prune"]
    if (manifest["sha256"] != pack_digest or opening_result["calibration_sha256"] != pack_digest
            or manifest["source"] != state["checkpoint"] or manifest["target"] != stage.target
            or raw_config["prune"]["bounded_digest"] != pack_digest or raw_config["prune"]["bounded_pack"] != str(pack)
            or len(cuts) != 1 or cuts[0].get("first_mask_sha256") != pack_digest):
        raise ValueError("The repaired opening does not match its signed calibration pack")
    candidate_run, control_run = cut.parents[1], control.parents[1]
    candidate_config, control_config = (read(run / "config.json") for run in (candidate_run, control_run))
    if (recipe_digest(control_config) != control_plan["control_config_sha256"]
            or recipe_digest(control_config) != reference_plan["config_sha256"]
            or control_config["init"]["ckpt"] != state["checkpoint"] or control_config["aug"]["scale"] != crop):
        raise ValueError("The continued no-cut reference changed its registered inputs")
    verify_matched_schedules(candidate_config, control_config, start, end)
    archive = verify_control_resume(directory, state, reference, control_plan, control_run, start)

    artifact = repair_work / "repair.pt"
    digest = digest_file(artifact)
    repair = load_plan(artifact, digest)
    net_halted, net_before = verify_dose(plan, state, stage, raw, endpoint=start)
    remaining = state["live_weights"] - physical_nonzeros(cut, plan["total"])
    if (net_before != net_halted or net_before != stage.nominal_net or repair["net_before"] != net_before
            or repair["step"] != start or repair["parent"]["path"] != state["checkpoint"]
            or repair["candidate"]["path"] != str(raw) or repair["images"] != repair_plan["train_images"]
            or repair["returned"] != repair_result["returned"] or not 0 < repair["returned"] <= repair_plan["max_returns"]
            or any(not name.startswith("blocks.3.") for name in repair["picks"])
            or remaining != net_before - repair["returned"] or remaining != repair_result["physical_removed"]
            or remaining != report["physical_removed"] or not verify_repaired_checkpoint_mask(raw, cut, artifact)):
        raise ValueError("The signed repair changed the verified return coordinates or physical dose")
    validate_training_inputs(candidate_run, {
        "init.ckpt": str(raw), "init.saved_mask_repair": str(artifact), "init.saved_mask_repair_sha256": digest,
        "prune.enabled": False, "defrost.enabled": False, "collector.enabled": False, "train.steps": end - start,
    })
    if (verify_control_anchor(root, state, control) != end
            or not observed_full_recovery(candidate_run, start, window, deterministic_holdout=True)
            or not observed_full_recovery(control_run, start - 2 * RECOVERY_INTERVAL, window, deterministic_holdout=True)):
        raise ValueError("The signed repair and control lack deterministic matching holdouts")
    candidate_metrics, control_metrics = (holdout(run) for run in (candidate_run, control_run))
    candidate_rows, control_rows = ([metrics[step] for step in window] for metrics in (candidate_metrics, control_metrics))
    gate = RecoveryGate(**candidate_config["train"]["recovery"])
    tracker = read(cut / "meta.json")["tracker"]
    paired, gaps = matched_window(candidate_metrics, control_metrics, end)
    if (not recovery_window_passes(candidate_metrics, end, plan["max_loss"], plan["min_top1"])
            or tracker.get(COMPLETE_STEP) != end
            or tracker.get(RECOVERY_DECISION) != gate.decision(candidate_metrics, start, end, RECOVERY_INTERVAL)
            or candidate_rows != repair_result["strict_holdout"] or control_rows != report["control_holdout"]
            or [control_metrics[step] for step in (start - RECOVERY_INTERVAL, start)] != reference["window"]
            or not paired or gaps != report["paired"] or report["resume_start"] != str(archive)
            or not all(0 < row["t"] < deadline for row in (*candidate_rows, *control_rows))
            or type(report["occupied_seconds"]) not in (int, float)
            or not 0 < report["occupied_seconds"] < math.inf):
        raise ValueError("The signed repair did not reproduce its full absolute and paired quality gates")

    plan.update(signed_repair_pair_sha256=recipe_digest(report), signed_repair_net=remaining,
                signed_repair_control_identity_sha256=recipe_digest(read(identity)))
    decision = {"plan_sha256": recipe_digest(plan), "stage": asdict(stage), "mask_net": remaining, "net": remaining,
                "paired": gaps, "passed": True, "recovery_end": end,
                "candidate": {"checkpoint": str(cut), "run": candidate_run.name, "window": candidate_rows, "passed": True},
                "control": {"checkpoint": str(control), "run": control_run.name, "window": control_rows,
                            "passed": recovery_window_passes(control_metrics, end, plan["max_loss"], plan["min_top1"])}}
    witness = directory / "acceptance.json"
    proof = {"plan_sha256": recipe_digest(plan), "decision_sha256": recipe_digest(decision),
             "result_sha256": recipe_digest(report), "repair_sha256": digest}
    if create and not witness.is_file() and time.time() < deadline:
        record(witness, proof)
    if not timely_receipt(witness, deadline) or read(witness) != proof:
        raise ValueError("The signed repair is missing its timely replay witness")
    return plan, stage, {**decision, "reanchor_sha256": recipe_digest(proof),
                         "comparison_inputs": [*sources, str(raw)]}
