"""Recover a verified fixed mask from matching points on both trajectories."""

import math
import mmap
import os
import tempfile
from pathlib import Path

import torch
from fast_pruning import acceptable, compression, record, terminal_recovery
from pruning_bounded import (
    control_schedule,
    holdout,
    matched_window,
    observed_full_recovery,
    same_checkpoint_masks,
    verified_control_end,
)
from pruning_deadline import read
from pruning_pilot import complete_checkpoint, saved_training_files

from sparsify.oscache import drop_page_cache
from sparsify.train.recovery import RECOVERY_INTERVAL

RESULT = "recovered_average/midpoint_comparison.json"


def checkpoint_midpoint(earlier, later, run):
    earlier, later = Path(earlier).resolve(), Path(later).resolve()
    steps = [int(checkpoint.name.removeprefix("step_")) for checkpoint in (earlier, later)]
    if (steps[0] >= steps[1] or any(complete_checkpoint(cp.parents[1], step).resolve() != cp
                                   for cp, step in zip((earlier, later), steps, strict=True))):
        raise ValueError("The midpoint needs complete checkpoints in training order")
    if not same_checkpoint_masks(earlier, later):
        raise ValueError("Midpoint checkpoints have different pruning masks")
    receipt = {"earlier": str(earlier), "later": str(later), "step": steps[1], "later_fraction": .5}
    if run.is_dir():
        if read(run / "midpoint.json") != receipt:
            raise ValueError("The saved midpoint has different source checkpoints")
        return complete_checkpoint(run, steps[1]).resolve()
    files, _ = saved_training_files(later)
    model = later / "model.pt"
    with tempfile.TemporaryDirectory(dir=run.parent) as tmp:
        stage = Path(tmp) / "midpoint"
        output = stage / "ckpt" / later.name
        output.mkdir(parents=True)
        for component in files:
            if component != model:
                os.link(component, output / component.name)
        os.link(later.parents[1] / "config.json", stage / "config.json")
        # A private mapped average writes a new model while the optimizer and mask remain linked.
        with torch.serialization.set_default_mmap_options(mmap.MAP_PRIVATE):
            before, after = (torch.load(path, map_location="cpu", mmap=True, weights_only=True)
                             for path in (earlier / "model.pt", model))
        if before.keys() != after.keys():
            raise ValueError("Midpoint model components differ")
        for name, old in before.items():
            new = after[name]
            if (old.shape, old.dtype) != (new.shape, new.dtype):
                raise ValueError(f"Midpoint tensor differs from the original shape or type: {name}")
            if new.is_floating_point():
                torch.lerp(old, new, .5, out=new)
        torch.save(after, output / "model.pt")
        drop_page_cache(output / "model.pt", sync=True)
        record(stage / "midpoint.json", receipt)
        stage.rename(run)
    return complete_checkpoint(run, steps[1]).resolve()


def midpoint_ready(work, state, deadline):
    path = work / RESULT
    if not path.is_file():
        return False
    result = read(path)
    return result["passed"] is True and result["source"] == state["checkpoint"] and result["deadline"] == deadline


def registered_midpoint_decision(work, state):
    """Rebuild the accepted candidate from the original cut and both measured midpoints."""
    from pruning_sustained import (
        TAIL_PLAN,
        recipe_digest,
        registered_cut_receipt,
        registered_tail_request,
    )

    plan = read(work / "sustained_plan.json")
    journal = read(work / "sustained_arms.json")
    settings = read(work / "bounded_settings.json")
    result = read(work / RESULT)
    probe = read(work / "recovered_average_probe.json")
    reference = read(work / "recovered_average/reference_result.json")
    original = read(work / TAIL_PLAN)
    entry, = (row for row in journal["arms"] if row["label"] == original["label"])
    receipt, floor = registered_cut_receipt(work, state, plan, entry["recipe"])
    if (not midpoint_ready(work, state, plan["deadline"]) or plan["parent"] != state["checkpoint"]
            or journal["plan_sha256"] != recipe_digest(plan)
            or plan["registration_sha256"] != recipe_digest(plan["registration"])
            or registered_tail_request(work, state, plan, entry) != original
            or probe["early"] != receipt["checkpoint"] or result["probe_sha256"] != recipe_digest(probe)
            or result["reference_sha256"] != recipe_digest(reference)):
        raise ValueError("The recovered midpoint differs from its registered cut or matching reference")

    start, end, step = (result[key] for key in ("start", "end", "step"))
    every = RECOVERY_INTERVAL
    candidate, control = (Path(result[key]) for key in ("candidate", "control"))
    candidate_run, control_run = candidate.parents[1], control.parents[1]
    if (reference["end"] != start or end != start + 4 * every or not start + 2 * every <= step <= end
            or reference["source"] != state["checkpoint"] or reference["coefficient"] != .5
            or verified_control_end(reference["controls"], state, control_schedule(settings, state["step"])[0]) != start
            or complete_checkpoint(candidate_run, step).resolve() != candidate
            or complete_checkpoint(control_run, end).resolve() != control):
        raise ValueError("The recovered midpoint has different checkpoint boundaries")
    paired, window = matched_window(holdout(candidate_run), holdout(control_run), step)
    outcome = terminal_recovery(candidate_run, step)
    loss, top1 = settings["max_loss"], settings["min_top1"]
    if ((result["max_loss"], result["min_top1"]) != (loss, top1) or not acceptable(candidate_run, step, loss, top1)
            or outcome != result["outcome"] or outcome["status"] != "passed"
            or (paired, window) != (True, result["window"]) or result["paired"] is not True):
        raise ValueError("The recovered midpoint failed its measured absolute or paired quality window")

    sides = ((candidate, Path(result["candidate_midpoint"]), probe["early"], probe["later"], step),
             (control, Path(result["control_midpoint"]), reference["controls"][0]["checkpoint"],
              reference["controls"][-1]["checkpoint"], end))
    for checkpoint, midpoint, early, later, endpoint in sides:
        run = checkpoint.parents[1]
        expected = {"earlier": early, "later": later, "step": start, "later_fraction": .5}
        recorded_steps = range(start + every, endpoint + 1, every)
        if (read(midpoint.parents[1] / "midpoint.json") != expected
                or read(run / "config.json")["init"]["ckpt"] != str(midpoint)
                or not observed_full_recovery(run, start, recorded_steps)
                or not same_checkpoint_masks(Path(early), midpoint) or not same_checkpoint_masks(midpoint, checkpoint)):
            raise ValueError("The recovered midpoint changed its saved mask or matched averaging schedule")

    live = result["live"]
    ratio = compression(candidate_run, step)
    net = state["live_weights"] - live
    if (result["compression"] != ratio or round(settings["prunable_weights"] / ratio) != live or net < floor
            or not math.isfinite(result["seconds"]) or not 0 < result["candidate_seconds"] <= result["seconds"]):
        raise ValueError("The recovered midpoint lost its registered removal dose or time accounting")
    seconds = receipt["seconds"] + result["candidate_seconds"]
    costs = read(work / f"{entry['label']}_cost.json")
    recovery = {**receipt["recovery"], "step": step, "steps": outcome["offset"], "status": "passed", "censored": False,
                "checkpoint": str(candidate), "run": candidate_run.name, "outcome": outcome}
    arm = {**receipt, "checkpoint": str(candidate), "run": candidate_run.name, "step": step, "net": net,
           "reason": "extension_accepted", "recovery": recovery, "seconds": seconds, "rate": net * 3600 / seconds,
           "calibration_seconds": costs["calibration_seconds"], "gradient_cap": settings.get("bounded_grad_clip"),
           "loaded_calibration": False, "budget_carry": receipt["bounded_cut"].get("budget_carry", False),
           "recovery_weight_average_every": every, "moving_recovery_average_offset": 2250}
    shared = costs["control_seconds"] + reference["seconds"] + result["seconds"] - result["candidate_seconds"]
    decision = {**plan, "paired": True, "winner": arm["target"], "winner_recipe": entry["recipe"], "arms": journal["arms"],
                "comparison_completed": True, "comparison_qualified": True, "qualification": "recovered_midpoint_passed",
                "incomplete_trials": 0, "pilot_anchor": state["cycle"] + 1, "qualified_windows": 0, "last_window_cycle": None,
                "common_control_seconds": shared, "cut_run": receipt["run"], "recovered_midpoint_sha256": recipe_digest(result),
                "averaging": {"start": start, "end": end, "interval": every, "timing": "late"}}
    return arm, decision, {"controls": [{"checkpoint": str(control), "end": end}], "window": window}
