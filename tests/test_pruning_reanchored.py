import hashlib
import importlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def comparison(tmp_path, monkeypatch, request):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    recovery = importlib.import_module("pruning_reanchored")
    sustained = importlib.import_module("pruning_sustained")
    record, digest = recovery.record, sustained.recipe_digest
    root = tmp_path
    work = root / "cycle_395"
    longer = getattr(request, "param", False)
    trial = root / ("c395_longer_gradient_comparison" if longer else "c395_reanchored_comparison")
    work.mkdir()
    trial.mkdir()
    deadline = time.time() + 7200
    target, cadence, interval, return_offset = (8, 8, 132, 69) if longer else (4, 15, 64, 33)
    returned = round(.3 * target)
    total, before, net = 1000, 800, (target - returned) * cadence
    start, boundary, end = 5000, 7250, 8000
    outcome = {"status": "passed", "offset": 3000, "censored": False}

    def checkpoint(name, step, live, tracker=None):
        path = root / name / "ckpt" / f"step_{step:08d}"
        path.mkdir(parents=True)
        for component in ("model", "optimizer", "collector", "scheduler"):
            (path / f"{component}.pt").touch()
        torch.save({"masks": [torch.arange(total) >= live]}, path / "halt.pt")
        record(path / "meta.json", {"step": step, "tracker": {"recovery_decision": tracker}})
        return str(path)

    parent = checkpoint("parent", 1000, before)
    anchor = checkpoint("anchor", start, before)
    label = f"reanchored_{target}_{'long_window' if longer else 'signed_floor'}_curvature"
    run = f"fast_c395_deadline_{label}"
    moving = checkpoint(run, end, before - net, outcome)
    control = checkpoint("control", end, before)
    dose = {"target": target, "budget": .05, "risk_cap": .001}
    registration = {"version": 2, "deadline": deadline, "start_cycle": 394, "source": parent,
                    "incumbent": {"target": 3, "restore_fraction": .5, "return_step_divisor": 1},
                    "challenger": {"target": 5, "restore_fraction": .5, "return_step_divisor": 1}}
    policy = {"active": "curvature", "bounded": False, "dose": {**dose, "target": 3}}
    state = {"cycle": 394, "step": 1000, "checkpoint": parent, "initial": parent, "live_weights": before,
             "compression": total / before, "accepted_at": time.time() - 1800, "deadline_policy": policy}
    record(root / "accepted.json", state)
    settings = {"sustained_window": registration, "max_loss": .690, "min_top1": .835, "prunable_weights": total,
                "recovery_profile": "low", "extension_lr": 7.5e-6, "mode": "moving",
                "run_until": datetime.fromtimestamp(deadline, UTC).isoformat()}
    record(root / "settings.json", settings)
    record(work / "bounded_settings.json", settings)
    record(root / "status.json", {"state": "quality_stop", "deadline": deadline, "reason": sustained.AVERAGED_QUALITY_STOP})
    record(work / "bounded_plan.json", {"cycle": 395, "source": parent, "deadline": deadline, "wall_start": state["accepted_at"]})
    record(work / "bounded_clock.json", {"occupied_seconds": 1000.})
    previous = {"registration": registration, "registration_sha256": digest(registration), "deadline": deadline,
                "recipes": [{"target": 3, "restore_fraction": .5, "return_step_divisor": 1}]}
    plan = {"cycle": 395, "accepted": parent, "anchor": anchor, "anchor_step": start, "deadline": deadline,
            "cut_cadence": cadence, "defrost_ratio": .3, "min_top1": .835, "max_loss": .690, "minimum_net": net,
            "averaging_start": boundary, "first_possible_end": end, "ceiling": start + 3750, "dose": dose,
            "lr": 7.5e-6, "recovery_profile": "low", "maximum_occupied_seconds": 4450,
            "opening_and_live_options": {"method": "curvature"}}
    planner = "longer_window_plan" if longer else "comparison_plan"
    monkeypatch.setattr(recovery, planner, lambda *_: (plan, previous, settings))
    record(trial / "plan.json", plan)
    record(trial / "clock.json", {"plan_sha256": digest(plan), "start_occupied": 1400.})
    pruning = {"enabled": True, "noise_floor": 1e-8, "exclude_groups": ["stem"]}
    original_config = Path(parent).parents[1] / "config.json"
    record(original_config, {"prune": pruning})
    record(trial / "signed_calibration_inputs.json", {"plan_sha256": digest(plan), "signed_floor": 1e-8,
                                                      "pruning_config": str(original_config), "exclude_groups": ["stem"]})
    pack = trial / "signed_calibration/calibration.pt"
    pack.parent.mkdir()
    pack.write_bytes(b"first mask")
    sha = hashlib.sha256(pack.read_bytes()).hexdigest()
    opening = {"pack": str(pack), "sha256": sha, "risk_cap": dose["risk_cap"], "method": "curvature"}
    record(pack.with_suffix(".json"), {"source": anchor, **dose, "sha256": sha, "block": True, "curvature": True,
                                      "pruning_config": str(original_config), "initial_cut": {"noise_floor": 1e-8}})
    fixed = {"seed": 0, "device": "cuda:0", "model": {}, "aug": {}, "data": {"eval_splits": ["holdout"]},
             "optim": {"lr": 7.5e-6, "schedule": "constant"}, "init": {"ckpt": anchor}}
    common = {"eval_every": 250, "recovery_weight_average_every": 250}
    moving_cfg = {**fixed, "prune": {**pruning, "bounded_pack": str(pack), "bounded_digest": sha},
                  "defrost": {"enabled": True, "ratio": .3},
                  "train": {**common, "moving_recovery_average_start": boundary, "bounded_minimum_net": net,
                            "steps": 3750, "recovery": {"min_steps": 3000, "max_loss": .69, "min_top1": .835}}}
    control_cfg = {**fixed, "prune": {"enabled": False}, "defrost": {"enabled": False}, "collector": {"enabled": False},
                   "train": {**common, "fixed_recovery_average_start": boundary, "steps": end - start}}
    cuts = [{"step": start + i * interval, "method": "curvature", "pos_n": target, "pos_sum": .001,
             "pos_rms_ceiling": .001, "neg_n": 0, "noise_floor": 1e-8} for i in range(cadence)]
    returns = [{"step": row["step"] + return_offset, "restored": returned} for row in cuts]
    arm = {"run": run, "source": anchor, "target": target, "mode": "curvature", "checkpoint": moving, "step": end,
           "budget_per_cut": .05, "defrost_ratio": .3, "negative_ratio": 0.,
           "bounded_cut": opening, "net": net, "seconds": 1600., "reason": "recovered",
           "recovery": {"attempt": 0, "checkpoint": moving, "status": "passed", "outcome": outcome,
                        "recipe": {"min_top1": .835, "max_loss": .690}},
           "cuts": cuts, "defrosts": returns}
    if not longer:
        arm["cut_cadence"] = cadence
    (trial / label).mkdir()
    record(trial / label / "arm.json", arm)
    cut_rows = [{**row, "kind": "prune"} for row in cuts]
    cut_rows[0]["first_mask_sha256"] = sha
    steps = range(boundary + 250, end + 1, 250)
    averages = [{"step": step, "kind": "recovery_weight_average"} for step in steps]
    moving_holdouts = {step: {"step": step, "kind": "holdout", "loss": .634, "top1": .836} for step in steps}
    control_holdouts = {step: {**row, "loss": .630, "top1": .837} for step, row in moving_holdouts.items()}
    sparsity = {"step": end, "kind": "sparsity", "compression": total / (before - net)}
    for cp, cfg, rows in ((moving, moving_cfg, [*cut_rows, *({**row, "kind": "defrost"} for row in returns),
                                                *averages, *moving_holdouts.values(), sparsity]),
                          (control, control_cfg, [*averages, *control_holdouts.values()])):
        directory = Path(cp).parents[1]
        record(directory / "config.json", cfg)
        (directory / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in sorted(rows, key=lambda row: row["step"])))
    passed, window = recovery.matched_window(moving_holdouts, control_holdouts, end)
    pair = {"source": anchor, "checkpoint": moving, "averaging_start": boundary, "control": control,
            "control_prefix": anchor, "control_coverage_end": end, "passed": passed, "window": window,
            **recovery.control_schedule(settings, start)[0]}
    record(trial / f"{run}_pair.json", pair)
    result = {"plan_sha256": digest(plan), "dose_passed": True, "paired_passed": True, "arm": arm,
              "occupied_seconds": 3200., "finished_at": time.time() - 1}
    record(trial / "result.json", result)
    compute = SimpleNamespace(deadline=deadline, occupied_seconds=5000., checkpoint=lambda: 7200.)
    return recovery, root, work, trial, state, result, pair, compute


@pytest.mark.parametrize("comparison", [False, True], indirect=True)
def test_passing_reanchored_pair_can_publish_and_resume_once(comparison, monkeypatch):
    recovery, root, work, _, state, result, _, compute = comparison
    campaign = importlib.import_module("fast_pruning")
    longer = "long_window" in result["arm"]["run"]
    receipt = recovery.stage_reanchored_acceptance(root, compute, longer_windows=longer)
    assert receipt["checkpoint"] == result["arm"]["checkpoint"]
    assert receipt["previous_checkpoint"] == state["checkpoint"]
    assert receipt["net_removed"] == result["arm"]["net"] and receipt["cycle_compute_seconds"] == 4000
    new_policy = receipt["deadline_policy"]
    assert new_policy["dose"]["target"] == result["arm"]["target"]
    assert not longer or new_policy["cut_cadence"] == 8
    assert campaign.pending_dynamic_acceptance(work, state) == receipt
    assert campaign.pending_dynamic_acceptance(work, state, cutoff=receipt["accepted_at"] - 1) is None
    assert recovery.stage_reanchored_acceptance(root, compute, longer_windows=longer) == receipt
    assert json.loads((root / "accepted.json").read_text()) == state

    week = importlib.import_module("pruning_week")
    sustained = importlib.import_module("pruning_sustained")
    qualification = root / "qualification.json"
    recovery.record(qualification, {"passed": True, "checkpoint": state["initial"]})
    recovery.record(root / "compute.json", {"occupied_seconds": 5000.})
    monkeypatch.setattr(sys, "argv", ["pruning_week.py", "--resume-only", "--mode", "moving", "--out", str(root),
                                      "--comparison", str(qualification)])

    def resume(source, destination, cycles, *, compute, attempt_seconds):
        week.record(root / "status.json", {"state": "running"})
        campaign.campaign(source, destination, 395, compute=compute)
        return 0

    monkeypatch.setattr(week, "run_campaign", resume)
    for _ in range(2):
        assert week.main() == 0
        assert recovery.read(root / "accepted.json") == receipt
    registration = recovery.read(root / "settings.json")["sustained_window"]
    next_cycle = sustained.registered_plan(root, receipt, registration, 1000, time.time(), compute.deadline)
    assert next_cycle["recipes"] == [{**registration["incumbent"], "target": result["arm"]["target"]}]
    assert next_cycle["calendar_anchor"] == receipt["cycle"] and next_cycle["qualified_windows"] == 0


def test_restart_rejects_replaced_reanchored_evidence(comparison):
    recovery, root, work, trial, state, result, _, compute = comparison
    campaign = importlib.import_module("fast_pruning")
    recovery.stage_reanchored_acceptance(root, compute)
    result["occupied_seconds"] += 1
    recovery.record(trial / "result.json", result)
    with pytest.raises(ValueError, match="reanchored comparison evidence has changed"):
        campaign.pending_dynamic_acceptance(work, state)


@pytest.mark.parametrize("comparison", [True], indirect=True)
def test_restart_rejects_reusing_the_old_cadence_with_a_larger_cut(comparison):
    recovery, root, work, _, state, _, _, compute = comparison
    campaign = importlib.import_module("fast_pruning")
    receipt = recovery.stage_reanchored_acceptance(root, compute, longer_windows=True)
    receipt["deadline_policy"]["cut_cadence"] = 15
    recovery.record(work / "accepted.json", receipt)
    with pytest.raises(campaign.InvalidPendingAcceptance, match="changed the verified reanchored recipe"):
        campaign.pending_dynamic_acceptance(work, state)


@pytest.mark.parametrize("corruption", ["rejected", "cutoff", "missed_gate", "control_mask", "candidate_mask", "different_lr", "pack"])
def test_stage_requires_the_passing_unchanged_comparison(comparison, corruption):
    recovery, root, work, trial, _, result, pair, compute = comparison
    control = Path(pair["control"])
    if corruption == "rejected":
        recovery.record(trial / "result.json", {**result, "paired_passed": False})
    elif corruption == "cutoff":
        recovery.record(trial / "result.json", {**result, "finished_at": compute.deadline})
    elif corruption == "missed_gate":
        metrics = control.parents[1] / "metrics.jsonl"
        metrics.write_text(metrics.read_text().replace('"loss": 0.63', '"loss": 0.60'))
    elif corruption in ("control_mask", "candidate_mask"):
        checkpoint, count = (control, 799) if corruption == "control_mask" else (Path(result["arm"]["checkpoint"]), 754)
        torch.save({"masks": [torch.arange(1000) >= count]}, checkpoint / "halt.pt")
    elif corruption == "different_lr":
        path = control.parents[1] / "config.json"
        config = json.loads(path.read_text())
        recovery.record(path, {**config, "optim": {**config["optim"], "lr": 1.5e-5}})
    else:
        Path(result["arm"]["bounded_cut"]["pack"]).write_bytes(b"changed mask")
    with pytest.raises(ValueError):
        recovery.stage_reanchored_acceptance(root, compute)
    assert not (work / "accepted.json").exists()
