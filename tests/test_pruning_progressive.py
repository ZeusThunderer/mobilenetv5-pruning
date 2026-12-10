"""Exercise the registered pilot's schedule, one retry, and calendar decisions."""

import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sparsify.train.state import lr_lambda


@pytest.fixture
def progressive(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_progressive")


def test_tail_lr_is_constant_until_the_mask_is_fixed_and_reaches_the_floor():
    scale = lr_lambda(SimpleNamespace(schedule="linear_tail_recovery", recovery_start_step=12000,
                                      recovery_decay_steps=1250, min_lr_ratio=1.9 / 7.5))
    assert scale(10000) == scale(11999) == scale(12000) == 1
    assert scale(12625) == pytest.approx((1 + 1.9 / 7.5) / 2)
    assert scale(13250) == scale(13251) == pytest.approx(1.9 / 7.5)


def test_pilot_and_two_series_share_a_single_fixed_mask_tail(progressive):
    pilot = progressive.Stage(start=1062500, cuts=15, target=50688)
    wider = progressive.Stage(start=pilot.end, cuts=30, target=50688)
    assert (pilot.nominal_net, wider.nominal_net) == (532230, 1064460)
    assert pilot.cut_steps[::14] == [1062500, 1064348]
    assert pilot.return_steps[-1] == 1064417 < pilot.fixed == 1064500
    assert pilot.end == 1065750
    assert wider.fixed == wider.start + 4000
    assert wider.end == wider.fixed + 1250
    assert wider.return_steps[-1] < wider.fixed < wider.window[0]
    assert [b - a for a, b in zip(wider.window[:-1], wider.window[1:], strict=True)] == [250, 250]


@pytest.mark.parametrize("control_passed", [True, False])
def test_single_retry_reuses_a_good_control_and_repairs_a_weak_one(progressive, control_passed):
    stage = progressive.Stage(start=10000, cuts=15, target=50688)
    retry = progressive.retry_stage(stage, control_passed)
    if control_passed:
        assert retry.target == 25344
        assert retry.control_key == stage.control_key
    else:
        assert retry.target == stage.target
        assert retry.lr == stage.lr / 2
        assert retry.floor_lr == stage.floor_lr / 2
        assert retry.control_key != stage.control_key
    assert retry.end == stage.end


def test_measured_compensation_can_favor_one_layer(progressive):
    reconstruction = importlib.import_module("pruning_reconstruction")
    row = torch.tensor([[1., 1.]])
    index = torch.tensor([0])
    uncorrelated = torch.eye(2)[None]
    correlated = torch.ones(1, 2, 2)
    plain = reconstruction.compensated_residual(row, index, torch.ones_like(row, dtype=torch.bool), uncorrelated)
    repaired = reconstruction.compensated_residual(row, index, torch.ones_like(row, dtype=torch.bool), correlated)
    assert plain == pytest.approx(1.)
    assert 0 <= repaired < .01


@pytest.mark.parametrize("moving", [False, True])
def test_real_cli_receives_a_matched_progressive_schedule(progressive, tmp_path, monkeypatch, moving):
    campaign = importlib.import_module("pruning_campaign")
    trainer = importlib.import_module("train")
    project = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(campaign, "RUNS", tmp_path)
    monkeypatch.setattr(trainer, "configure_cuda_training", lambda: None)
    stage = progressive.Stage(start=1062500, cuts=15, target=50688)
    cut = {"method": "curvature", "risk_cap": .001, "sha256": "test", "pack": "pack.pt", "budget_carry": True,
           "minimize_signed_spend": True, "signed_spend_margin": .004, "activation_residual": True,
           "live_activation_residual": True, "repair_recent_defrost": True, "calibrated_allocation": True} if moving else None
    options = progressive.training_options(stage, {"max_loss": .69, "min_top1": .835}, cut=cut)

    def check_model(cfg, *args, **kwargs):
        assert cfg.seed == 0 and cfg.data.eval_splits == ["holdout"]
        assert (cfg.optim.schedule, cfg.optim.recovery_start_step) == ("linear_tail_recovery", stage.fixed)
        assert cfg.optim.recovery_decay_steps == 1250 and cfg.train.ckpt_every == 1000
        assert cfg.train.deterministic_recovery_holdout
        assert (cfg.prune.enabled, cfg.defrost.enabled) == (moving, moving)
        if moving:
            assert (cfg.prune.every, cfg.prune.until_offset, cfg.defrost.offset) == (132, 1848, 69)
            assert cfg.train.moving_recovery_average_start == stage.average_from
        else:
            assert cfg.train.fixed_recovery_average_start == stage.average_from
        raise InterruptedError("verified progressive training inputs")

    def launch(script, flag, config, *args):
        assert (script, flag) == ("scripts/train.py", "--config")
        monkeypatch.setattr(sys, "argv", ["train", flag, str(project / config), *map(str, args)])
        trainer.main()

    monkeypatch.setattr(trainer, "build_state", check_model)
    monkeypatch.setattr(campaign, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified progressive training inputs"):
        campaign.ensure_training("pilot", tmp_path / "parent", None, stage.end, stage.end - stage.start,
                                 moving_budget=.05 if moving else None, lr=stage.lr, **options)


@pytest.mark.parametrize("control_passed", [True, False])
def test_exhausted_stage_stops_after_the_single_addressed_retry(progressive, tmp_path, monkeypatch, control_passed):
    stage = progressive.Stage(start=1062500, cuts=15, target=50688)
    monkeypatch.setattr(progressive, "registered_plan", lambda *args: ({}, stage))
    attempts = []

    def rejected(root, work, plan, state, recipe, compute, attempt, *, control_first=False):
        attempts.append((attempt, recipe, control_first))
        return {"passed": False, "control": {"passed": control_passed}}

    monkeypatch.setattr(progressive, "run_attempt", rejected)
    with pytest.raises(progressive.QualityStop, match="exhausted its registered attempts"):
        progressive.run_cycle(tmp_path, tmp_path, {}, {}, None)
    assert attempts == [(0, stage, False), (1, progressive.retry_stage(stage, control_passed), not control_passed)]
    assert not (tmp_path / "accepted.json").exists()


def test_four_stage_windows_use_elapsed_calendar_time(progressive, tmp_path):
    def write(cycle, live, at):
        p = tmp_path / f"cycle_{cycle:03d}" / "accepted.json"
        p.parent.mkdir()
        progressive.record(p, {"live_weights": live, "accepted_at": at})

    write(395, 120_000_000, 1000.)
    write(399, 116_000_000, 25_000.)
    request = {"initial_cycle": 394, "baseline_calendar_rate": 237_336.}
    state = {"cycle": 398, "live_weights": 117_000_000}
    assert progressive.pace_evidence(tmp_path, {**state, "cycle": 397}, request, 1_000_000, 25000., 700_000., 295_889_472) == []
    first = progressive.pace_evidence(tmp_path, state, request, 1_000_000, 25000., 700_000., 295_889_472)
    assert first[0]["calendar_per_hour"] == 600_000 and (first[0]["first"], first[0]["last"]) == (396, 399)
    state = {"cycle": 402, "live_weights": 113_000_000, "deadline_policy": {"progressive": {"windows": first}}}
    both = progressive.pace_evidence(tmp_path, state, request, 1_000_000, 65_000., 700_000., 295_889_472)
    assert both[0] == first[0] and (both[1]["first"], both[1]["last"]) == (400, 403)
    assert both[1]["calendar_per_hour"] == 360_000
    assert progressive.feasible_milestone(both, 112_000_000, 295_889_472, 635_000) == 5


def test_cutoff_recovers_only_a_witnessed_progressive_acceptance(progressive, tmp_path, monkeypatch):
    fast = importlib.import_module("fast_pruning")
    parent = {"initial": "dense", "checkpoint": "C394", "step": 1058500, "cycle": 394, "live_weights": 116783475}
    stage = progressive.Stage(start=1062500, cuts=15, target=50688)
    run = tmp_path / "candidate"
    cp = run / "ckpt" / f"step_{stage.end:08d}"
    cp.mkdir(parents=True)
    progressive.record(cp / "meta.json", {"step": stage.end})
    for name in ("model", "optimizer", "scheduler", "collector", "halt"):
        (cp / f"{name}.pt").touch()
    rows = [{"kind": "holdout", "step": step, "loss": .63, "top1": .836} for step in stage.window]
    compression = 295889472 / (parent["live_weights"] - stage.nominal_net)
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in [
        *rows, {"kind": "sparsity", "step": stage.end, "compression": compression}]) + "\n")
    work = tmp_path / "cycle_395"
    (work / "progressive").mkdir(parents=True)
    progressive.record(work / "sustained_average_plan.json", {"registration": {"version": 2}})
    plan = {"parent": parent["checkpoint"], "deadline": 2000., "registration_sha256": "request"}
    result = {"plan_sha256": progressive.recipe_digest(plan), "stage": asdict(stage), "passed": True,
              "net": stage.nominal_net, "candidate": {"checkpoint": str(cp)}}
    progressive.record(work / "progressive/progressive_plan.json", plan)
    progressive.record(work / "progressive/progressive_attempt_0.json", result)
    proof = {"stage": asdict(stage), "attempt": 0, "registration_sha256": "request",
             "decision_sha256": progressive.recipe_digest(result)}
    accepted = {"initial": "dense", "cycle": 395, "checkpoint": str(cp), "step": stage.end, "compression": compression,
                "previous_checkpoint": parent["checkpoint"], "accepted_at": 1998., "holdout": rows[-1],
                "live_weights": parent["live_weights"] - result["net"], "net_removed": result["net"],
                "deadline_policy": {"progressive": proof},
                "recovery_horizon": {"checkpoint": str(cp), "status": "progressive_verified",
                                     "recipe": {"max_loss": .69, "min_top1": .835}}}
    progressive.record(work / "accepted.json", accepted)
    assert fast.pending_dynamic_acceptance(work, parent, cutoff=2000.) is None
    monkeypatch.setattr(progressive.time, "time", lambda: 1999.)
    assert fast.pending_dynamic_acceptance(work, parent) == accepted
    assert fast.pending_dynamic_acceptance(work, parent, cutoff=2000.) == accepted
    progressive.record(work / "progressive/progressive_attempt_0.json", {**result, "net": 50})
    with pytest.raises(ValueError, match="disagrees with its paired decision"):
        fast.pending_dynamic_acceptance(work, parent, cutoff=2000.)
