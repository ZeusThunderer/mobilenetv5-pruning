import hashlib
import importlib
import json
import sys
import time
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    sustained = importlib.import_module("pruning_sustained")
    record, digest = sustained.record, sustained.recipe_digest
    root = tmp_path / "production"
    work = root / "cycle_393"
    trial = tmp_path / "comparison"
    work.mkdir(parents=True)
    trial.mkdir()
    start, boundary, step, end = 1000, 3250, 4000, 5000
    deadline = time.time() + 7200
    total, before, net = 1000, 800, 45
    outcome = {"status": "passed", "offset": 1000, "censored": False}

    def checkpoint(run, at, nonzero, tracker=None):
        path = run / "ckpt" / f"step_{at:08d}"
        path.mkdir(parents=True)
        for component in ("model", "optimizer", "collector", "scheduler"):
            (path / f"{component}.pt").touch()
        torch.save({"masks": [torch.arange(total) >= nonzero]}, path / "halt.pt")
        record(path / "meta.json", {"step": at, "tracker": {"recovery_decision": tracker}})
        return str(path)

    parent = checkpoint(root / "parent", start, before)
    policy = {"bounded": True, "active": "curvature", "dose": {"target": 4, "budget": .05},
              "recovery_profile": "early"}
    state = {"cycle": 392, "checkpoint": parent, "step": start, "live_weights": before, "initial": parent,
             "compression": total / before, "accepted_at": time.time() - 3000, "deadline_policy": policy}
    record(root / "accepted.json", state)
    rollback = root / "bounded_pruning/rollback"
    rollback.mkdir(parents=True)
    record(rollback / "accepted.json", state)
    registration = {"version": 2, "deadline": deadline}
    gates = {"max_loss": .690, "min_top1": .835}
    settings = {"prunable_weights": total, **gates, "sustained_window": registration,
                "mode": "moving", "bounded_pruning": True, "run_until": datetime.fromtimestamp(deadline, UTC).isoformat()}
    record(root / "settings.json", settings)
    record(root / "status.json", {"state": "quality_stop", "reason": sustained.AVERAGED_QUALITY_STOP, "deadline": deadline})
    record(work / "bounded_settings.json", settings)
    record(work / "bounded_plan.json", {"cycle": 393, "source": parent, "deadline": deadline, "wall_start": state["accepted_at"]})
    record(work / "bounded_clock.json", {"occupied_seconds": 1000.})
    recipe = {"target": 4, "restore_fraction": .5, "return_step_divisor": 1}
    reserve = {**recipe, "target": 5}
    plan = {"source": "registration-parent", "parent": parent, "phase": "pilot", "deadline": deadline,
            "registration": registration, "registration_sha256": digest(registration), "recipes": [recipe],
            "reserve": reserve, "identity": {"method": "curvature", "cut_cadence": 15, "defrost_ratio": .3,
                                              "averaging": {"start": boundary, "end": end, "interval": 250, "timing": "late"}}}
    record(work / "sustained_average_plan.json", plan)
    labels = [sustained.registered_arm_label(plan, row) for row in (recipe, reserve)]
    journal = {"plan_sha256": digest(plan), "arms": [
        {"recipe": row, "label": label, "target": row["target"], "passed": False, "reason": "holdout", "candidate": None}
        for row, label in zip((recipe, reserve), labels, strict=True)]}
    record(work / "sustained_average_arms.json", journal)
    original_reference = checkpoint(root / "original_reference", end, before)
    record(work / "sustained_average_precontrol_result.json", {
        "source": parent, "start": start, "end": end, "deadline": deadline, "controls": [{"checkpoint": original_reference}],
    })
    original_arm = work / f"bounded_{labels[0]}_curvature"
    original_arm.mkdir()
    pack = original_arm / "opening.pt"
    pack.write_bytes(b"first mask")
    record(pack.with_suffix(".json"), {"sha256": "selection", "source": parent, "target": 4})
    original_name = f"fast_c393_deadline_{original_arm.name}"
    record(original_arm / "arm.json", {
        "source": parent, "run": original_name, "target": 4, "checkpoint": None, "budget_per_cut": .05,
        "cut_cadence": 15, "bounded_cut": {"pack": str(pack), "sha256": "selection"},
        "recovery": {"attempt": 0, "recipe": {**gates, "paired_holdout": [{"step": step}]}}
    })
    config = {"device": "cuda:0", "run": original_name, "init": {"ckpt": parent}, "data": {"eval_splits": ["holdout"]},
              "optim": {"lr": 1.5e-5, "schedule": "step_recovery", "recovery_lr": 7.5e-6,
                        "recovery_switch_step": start + 1250},
              "prune": {"bounded_pack": str(pack), "bounded_digest": "selection"},
              "train": {"bounded_minimum_net": net, "recovery": {**gates, "paired_holdout": [{"step": step}]}}}
    (root / original_name).mkdir()
    record(root / original_name / "config.json", config)
    reference_config = {**config, "run": "original_reference", "prune": {"enabled": False},
                        "train": {"fixed_recovery_average_start": boundary}}
    record(root / "original_reference/config.json", reference_config)
    candidate_name, control_name = "fast_c393_diagnostic_low_lr", "fast_c393_diagnostic_low_lr_control"
    candidate, control = checkpoint(trial / candidate_name, step, before - net, outcome), checkpoint(trial / control_name, step, before)
    optim = {"lr": 7.5e-6, "schedule": "constant"}
    candidate_config = deepcopy(config)
    candidate_config.update(run=candidate_name, optim=optim)
    del candidate_config["train"]["recovery"]["paired_holdout"]
    control_config = {**reference_config, "run": control_name, "optim": optim,
                      "train": {**reference_config["train"], "steps": step - start, "ckpt_every": step - start}}
    record(trial / candidate_name / "config.json", candidate_config)
    record(trial / control_name / "config.json", control_config)
    frozen = {"source": parent, "start": start, "end": end, "deadline": deadline, "first_lr": 7.5e-6,
              "first_pack_sha256": "selection", "first_pack_file_sha256": hashlib.sha256(pack.read_bytes()).hexdigest(),
              "failed_plan_sha256": digest(plan), "failed_arms_sha256": digest(journal),
              "candidate_config_sha256": digest(candidate_config), "reference_original_config_sha256": digest(reference_config),
              "maximum_seconds": 4550}
    record(trial / "plan.json", frozen)
    cuts = [{"kind": "prune", "step": start + 64 * i, "pos_n": 4} for i in range(15)]
    cuts[0]["first_mask_sha256"] = "selection"
    returns = [{"kind": "defrost", "step": row["step"] + 33, "restored": 1} for row in cuts]
    sparsity = {"step": step, "kind": "sparsity", "compression": total / (before - net)}
    common = [{"step": at, "kind": "recovery_weight_average"} for at in range(boundary + 250, step + 1, 250)]
    candidate_rows = [{"step": row["step"], "kind": "holdout", "loss": .634, "top1": .836} for row in common]
    control_rows = [{**row, "loss": .630, "top1": .837} for row in candidate_rows]
    for run, rows in ((candidate_name, [*cuts, *returns, *common, *candidate_rows, sparsity]),
                      (control_name, [*common, *control_rows])):
        (trial / run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in sorted(rows, key=lambda row: row["step"])))
    paired = importlib.import_module("pruning_profile_study").matched_window
    passed, window = paired({row["step"]: row for row in candidate_rows}, {row["step"]: row for row in control_rows}, step)
    result = {"plan_sha256": digest(frozen), "candidate": candidate, "reference": control, "step": step, "outcome": outcome,
              "absolute_passed": True, "candidate_holdout": candidate_rows[-1], "passed": passed, "seconds": 3450,
              "window": window, "net_removed": net}
    record(trial / "result.json", result)
    compute = SimpleNamespace(deadline=deadline, occupied_seconds=5000., checkpoint=lambda: 7200.)
    return root, work, trial, state, result, compute


def test_qualified_low_lr_recovers_the_pending_cursor_once(comparison, monkeypatch):
    root, work, trial, state, result, compute = comparison
    recovery = importlib.import_module("pruning_low_lr_recovery")
    campaign = importlib.import_module("fast_pruning")
    receipt = recovery.stage_low_lr_acceptance(root, trial, compute)
    assert receipt["checkpoint"] == result["candidate"]
    assert receipt["net_removed"] == 45 and receipt["cycle_compute_seconds"] == 4000
    assert receipt["deadline_policy"]["recovery_profile"] == "low"
    assert not receipt["pace"]["last_two_windows_on_pace"]
    assert campaign.pending_dynamic_acceptance(work, state) == receipt
    assert campaign.pending_dynamic_acceptance(work, state, cutoff=receipt["accepted_at"] - 1) is None
    assert recovery.stage_low_lr_acceptance(root, trial, compute) == receipt
    assert json.loads((root / "accepted.json").read_text()) == state

    week = importlib.import_module("pruning_week")
    qualification = root / "qualification.json"
    week.record(qualification, {"passed": True, "checkpoint": state["initial"]})
    week.record(root / "compute.json", {"occupied_seconds": 5000.})
    monkeypatch.setattr(sys, "argv", ["pruning_week.py", "--resume-only", "--mode", "moving", "--out", str(root),
                                      "--comparison", str(qualification)])

    def resume(source, destination, cycles, *, compute, attempt_seconds):
        assert cycles == 1000 and attempt_seconds == 3600
        week.record(root / "status.json", {"state": "running"})
        campaign.campaign(source, destination, 393, compute=compute)
        return 0

    monkeypatch.setattr(week, "run_campaign", resume)
    for _ in range(2):
        assert week.main() == 0
        assert json.loads((root / "accepted.json").read_text()) == receipt


def test_restart_rejects_changes_to_the_staged_low_lr_receipt(comparison):
    root, _, trial, state, result, compute = comparison
    recovery = importlib.import_module("pruning_low_lr_recovery")
    campaign = importlib.import_module("fast_pruning")
    recovery.stage_low_lr_acceptance(root, trial, compute)
    result["seconds"] += 1
    (trial / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="recovery evidence has changed"):
        campaign.campaign(Path(state["initial"]), root, 393, compute=compute)
    assert json.loads((root / "accepted.json").read_text()) == state


@pytest.mark.parametrize("corruption", ["unpaired", "changed_lr", "receipt", "control_mask", "candidate_mask"])
def test_low_lr_candidate_requires_matched_original_evidence(comparison, corruption):
    root, work, trial, _, result, compute = comparison
    recovery = importlib.import_module("pruning_low_lr_recovery")
    control = Path(result["reference"])
    if corruption == "unpaired":
        metrics = control.parents[1] / "metrics.jsonl"
        metrics.write_text(metrics.read_text().replace('"loss": 0.63', '"loss": 0.60'))
    elif corruption == "changed_lr":
        config = control.parents[1] / "config.json"
        data = json.loads(config.read_text())
        data["optim"]["lr"] = 1.5e-5
        config.write_text(json.dumps(data))
    elif corruption == "receipt":
        result["net_removed"] += 1
        (trial / "result.json").write_text(json.dumps(result))
    elif corruption == "control_mask":
        torch.save({"masks": [torch.arange(1000) >= 799]}, control / "halt.pt")
    else:
        candidate = Path(result["candidate"])
        torch.save({"masks": [torch.arange(1000) >= 754]}, candidate / "halt.pt")
    with pytest.raises(ValueError):
        recovery.stage_low_lr_acceptance(root, trial, compute)
    assert not (work / "accepted.json").exists()
