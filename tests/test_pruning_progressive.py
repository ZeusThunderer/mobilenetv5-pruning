"""Exercise the registered pilot's schedule, one retry, and calendar decisions."""

import importlib
import json
import sys
import time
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


@pytest.mark.parametrize("cuts", [15, 30])
def test_last_periodic_checkpoint_can_supply_the_terminal_collector(progressive, cuts):
    stage = progressive.Stage(start=1062500, cuts=cuts, target=12672)
    saves = range(stage.start + progressive.CHECKPOINT_EVERY, stage.end, progressive.CHECKPOINT_EVERY)
    assert len(saves) == cuts // 15
    assert stage.return_steps[-1] < saves[-1] < stage.window[0]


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
@pytest.mark.parametrize("cuts, interval", [(15, None), (15, 1750), (15, 2000), (8, 1750), (4, 1250), (1, 1000)])
def test_real_cli_receives_a_matched_progressive_schedule(progressive, tmp_path, monkeypatch, moving, cuts, interval):
    campaign = importlib.import_module("pruning_campaign")
    trainer = importlib.import_module("train")
    project = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(campaign, "RUNS", tmp_path)
    monkeypatch.setattr(trainer, "configure_cuda_training", lambda: None)
    stage = progressive.Stage(start=1062500, cuts=cuts, target=25344 if cuts == 4 else 12672,
                              lr=1.9e-6 if cuts in (1, 4) else 7.5e-6)
    if cuts == 8:
        assert stage.return_steps[-1] == stage.start + 993
        assert stage.fixed == stage.average_from == stage.start + 1000
        assert stage.window == [stage.start + offset for offset in (1250, 1500, 1750)]
        assert stage.nominal_net == 70960
        previous = {"stage": asdict(stage), "attempt": 0, "quality_streak": 2}
        assert progressive.next_stage(previous, stage.end, version=3, grow_dose=True).cuts == 8
    if cuts == 4:
        assert stage.return_steps[-1] == stage.start + 465
        assert stage.fixed == stage.average_from == stage.start + 500 and stage.nominal_net == 70964
        assert stage.window == [stage.start + offset for offset in (750, 1000, 1250)]
        previous = {"stage": asdict(stage), "attempt": 0, "quality_streak": 2}
        assert progressive.next_stage(previous, stage.end, version=3, grow_dose=True).cuts == 4
    cut = {"method": "curvature", "risk_cap": .001, "sha256": "test", "pack": "pack.pt", "budget_carry": True,
           "minimize_signed_spend": True, "signed_spend_margin": .004, "activation_residual": True,
           "live_activation_residual": True, "repair_recent_defrost": True, "calibrated_allocation": True} if moving else None
    if moving and cuts == 1:
        cut.update(layer_prefix=progressive.STAGE3_PREFIX, exclude_groups=list(progressive.PROTECTED_CUT_GROUPS))
    decision_only = interval is not None
    plan = {"max_loss": .69, "min_top1": .835, "decision_holdout_only": decision_only}
    if decision_only:
        plan["checkpoint_every"] = interval
    options = progressive.training_options(stage, plan, cut=cut)

    def check_model(cfg, *args, **kwargs):
        assert cfg.seed == 0 and cfg.data.eval_splits == ["holdout"]
        assert (cfg.optim.schedule, cfg.optim.recovery_start_step) == ("linear_tail_recovery", stage.fixed)
        assert cfg.optim.recovery_decay_steps == (750 if cuts in (1, 4, 8) else 1250)
        assert cfg.train.ckpt_every == (interval if decision_only else 1000)
        assert cfg.train.deterministic_recovery_holdout
        assert getattr(cfg.train, "deterministic_recovery_holdout_start", None) == (stage.window[0] if decision_only else None)
        assert (cfg.prune.enabled, cfg.defrost.enabled) == (moving, moving)
        if moving:
            assert (cfg.prune.every, cfg.prune.until_offset, cfg.defrost.offset) == (132, 132 * (cuts - 1), 69)
            assert cfg.train.moving_recovery_average_start == stage.average_from
            if cuts == 1:
                from sparsify.models.params import pruning_exclusions

                slots = [SimpleNamespace(name=name, group=group) for name, group in (
                    ("blocks.2.0.weight", "pw"), ("blocks.3.0.weight", "pw"), ("classifier.weight", "classifier"),
                )]
                assert cfg.prune.layer_prefix == "blocks.3."
                assert pruning_exclusions(slots, cfg.prune.exclude_groups, cfg.prune.layer_prefix) == (0, 2)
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
        return {"passed": False, "candidate": {"passed": False}, "control": {"passed": control_passed}}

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


@pytest.mark.parametrize(("namespace", "decision_only"), [("progressive", False), ("progressive_v3", True)])
def test_cutoff_recovers_only_a_witnessed_progressive_acceptance(progressive, tmp_path, monkeypatch, namespace, decision_only):
    fast = importlib.import_module("fast_pruning")
    stage = progressive.Stage(start=1062500, cuts=15, target=50688)
    source = tmp_path / "parent/ckpt" / f"step_{stage.start:08d}"
    source.mkdir(parents=True)
    torch.save({"masks": [torch.tensor([True, False])]}, source / "halt.pt")
    parent = {"initial": "dense", "checkpoint": str(source), "step": stage.start, "cycle": 394, "live_weights": 116783475}
    deadline = time.time() + 60.
    cutoff = {"cutoff": deadline}
    rows = [{"kind": "holdout", "step": step, "loss": .63, "top1": .836, "evaluator": "deterministic_eager"}
            for step in stage.window]
    compression = 295889472 / (parent["live_weights"] - stage.nominal_net)

    def save_arm(name, moving):
        run = tmp_path / name
        cp = run / "ckpt" / f"step_{stage.end:08d}"
        cp.mkdir(parents=True)
        progressive.record(cp / "meta.json", {"step": stage.end})
        for component in ("model", "optimizer", "scheduler", "collector"):
            (cp / f"{component}.pt").touch()
        torch.save({"masks": [torch.tensor([True, False])]}, cp / "halt.pt")
        progressive.record(run / "config.json", {
            "init": {"ckpt": str(source)}, "prune": {"enabled": moving}, "defrost": {"enabled": moving},
            "seed": 0, "data": {"eval_splits": ["holdout"]}, "aug": {}, "model": {},
            "optim": {"lr": stage.lr, "schedule": "linear_tail_recovery", "recovery_start_step": stage.fixed,
                      "recovery_decay_steps": stage.end - stage.fixed, "min_lr_ratio": stage.floor_lr / stage.lr},
            "train": {"steps": stage.end - stage.start, "eval_every": 250, "recovery_weight_average_every": 250,
                      "deterministic_recovery_holdout": True,
                      **({"deterministic_recovery_holdout_start": stage.window[0]} if decision_only else {}),
                      "moving_recovery_average_start" if moving else "fixed_recovery_average_start": stage.average_from},
        })
        (run / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in [
            *rows, *({"kind": "recovery_weight_average", "step": step} for step in stage.window),
            {"kind": "sparsity", "step": stage.end, "compression": compression}]) + "\n")
        return {"run": name, "checkpoint": str(cp), "window": rows, "passed": True}

    candidate, control = save_arm("candidate", True), save_arm("control", False)
    work = tmp_path / "cycle_395"
    review = work / namespace
    review.mkdir(parents=True)
    progressive.record(work / "sustained_average_plan.json", {"registration": {"version": 2}})
    plan = {"parent": str(source), "source": str(source), "deadline": deadline, "registration_sha256": "request",
            "stage": asdict(stage), "max_loss": .690, "min_top1": .835}
    if namespace != "progressive":
        plan["work"] = namespace
    if decision_only:
        plan["decision_holdout_only"] = True
    monkeypatch.setattr(progressive, "verify_dose", lambda *args: (stage.nominal_net, stage.nominal_net))
    result = progressive.verify_decision(tmp_path, plan, parent, stage, candidate, control)
    assert result["passed"]
    progressive.record(review / "progressive_plan.json", plan)
    progressive.record(review / "progressive_attempt_0.json", result)
    progressive.record(review / "progressive_candidate_0.json", candidate)
    progressive.record(review / f"progressive_control_{stage.control_key}.json", control)
    proof = {"stage": asdict(stage), "attempt": 0, "registration_sha256": "request",
             "decision_sha256": progressive.recipe_digest(result)}
    if namespace != "progressive":
        proof.update(work=namespace, quality_streak=progressive.quality_streak(plan, parent, result, 0))
    accepted = {"initial": "dense", "cycle": 395, "checkpoint": candidate["checkpoint"], "step": stage.end, "compression": compression,
                "previous_checkpoint": parent["checkpoint"], "accepted_at": time.time(), "holdout": rows[-1],
                "live_weights": parent["live_weights"] - result["net"], "net_removed": result["net"],
                "deadline_policy": {"progressive": proof},
                "recovery_horizon": {"checkpoint": candidate["checkpoint"], "status": "progressive_verified",
                                     "recipe": {"max_loss": .69, "min_top1": .835}}}
    progressive.record(work / "accepted.json", accepted)
    assert fast.pending_dynamic_acceptance(work, parent, **cutoff) is None
    assert fast.pending_dynamic_acceptance(work, parent) == accepted
    assert fast.pending_dynamic_acceptance(work, parent, **cutoff) == accepted
    if decision_only:
        from pruning_campaign import TrainingInputsError

        config_path = tmp_path / "control/config.json"
        config = progressive.read(config_path)
        config["train"]["deterministic_recovery_holdout_start"] += 250
        progressive.record(config_path, config)
        with pytest.raises(TrainingInputsError, match="deterministic_recovery_holdout_start"):
            fast.pending_dynamic_acceptance(work, parent, **cutoff)
        config["train"]["deterministic_recovery_holdout_start"] -= 250
        progressive.record(config_path, config)
    control_log = tmp_path / "control/metrics.jsonl"
    measurements = control_log.read_text()
    control_log.write_text(measurements.replace("deterministic_eager", "compiled"))
    with pytest.raises(ValueError, match="deterministic holdout window"):
        fast.pending_dynamic_acceptance(work, parent, **cutoff)
    control_log.write_text(measurements)
    progressive.record(review / "progressive_attempt_0.json", {**result, "net": 50})
    with pytest.raises(ValueError, match="disagrees with its paired decision"):
        fast.pending_dynamic_acceptance(work, parent, **cutoff)


def test_rename_after_cutoff_cannot_publish_the_witness(progressive, tmp_path):
    deadline = time.time() - 3.
    accepted = {"accepted_at": deadline - 2}
    written = {"receipt_sha256": progressive.recipe_digest(accepted), "at": deadline - 1}
    progressive.record(tmp_path / progressive.COMMIT, written)
    assert not progressive.committed_before(tmp_path, accepted, deadline, cutoff=deadline, filename=progressive.COMMIT,
                                            check_rename_time=True)


@pytest.mark.parametrize("reserve_frozen", [False, True])
def test_rejected_candidate_rotation_is_replayable_at_low_disk(progressive, tmp_path, monkeypatch, reserve_frozen):
    stage = progressive.Stage(start=1062500, cuts=15, target=50688)
    plan = {"cycle": 395}
    work = tmp_path / "cycle_395/progressive"
    work.mkdir(parents=True)
    candidate = tmp_path / "fast_c395_progressive_candidate_0/ckpt/step_01065750"
    candidate.mkdir(parents=True)
    accepted = tmp_path / "accepted/ckpt/step_01058500"
    accepted.mkdir(parents=True)
    result = {"passed": False, "control": {"passed": False}, "candidate": {"checkpoint": str(candidate)},
              "plan_sha256": progressive.recipe_digest(plan)}
    progressive.record(work / "progressive_attempt_0.json", result)
    if reserve_frozen:
        reserve = {**result, "control": progressive.SKIPPED_CONTROL}
        progressive.record(work / "progressive_attempt_1.json", reserve)
        recovery = work / "near_miss"
        recovery.mkdir()
        progressive.record(recovery / "plan.json", {"reserve_sha256": progressive.recipe_digest(reserve)})

    def measure(*args):
        assert candidate.exists(), "Replaying the reserve must not launch the discarded arm"
        return result

    monkeypatch.setattr(progressive, "run_attempt", measure)
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda root: SimpleNamespace(free=12 * 2**30))
    for _ in range(2):
        assert progressive.primary_attempt(tmp_path, work, plan, {"checkpoint": str(accepted)}, stage, None) == result
        assert candidate.exists() is reserve_frozen and accepted.exists()


@pytest.mark.parametrize(("has_headroom", "oversize", "expected_mmap"), [(True, False, False), (False, False, True), (True, True, True)])
def test_saved_nonzeros_checks_the_physical_mask(progressive, tmp_path, monkeypatch, has_headroom, oversize, expected_mmap):
    from sparsify.train import checkpoint

    monkeypatch.setattr(checkpoint, "enough_memory_for_parent_pages", lambda: has_headroom)
    if oversize:
        monkeypatch.setattr(progressive, "BUFFERED_CHECKPOINT_SCAN_BYTES", 1)
    original_load = torch.load
    reads = []

    def observe(path, **kwargs):
        reads.append((path.name, kwargs["mmap"]))
        return original_load(path, **kwargs)

    monkeypatch.setattr(torch, "load", observe)
    weights = {"linear.weight": torch.tensor([[0., .5, 0.]]), "norm.weight": torch.tensor([1.])}
    torch.save(weights, tmp_path / "model.pt")
    torch.save({"masks": [torch.tensor([[True, False, False]])]}, tmp_path / "halt.pt")
    assert progressive.physical_nonzeros(tmp_path, 3) == 1
    assert reads == [("model.pt", expected_mmap), ("halt.pt", expected_mmap)]
    weights["linear.weight"][0, 0] = 1.
    torch.save(weights, tmp_path / "model.pt")
    with pytest.raises(ValueError, match="nonzeros at frozen positions"):
        progressive.physical_nonzeros(tmp_path, 3)


@pytest.mark.parametrize("replace_mask", [False, True])
def test_dose_reuses_the_physically_checked_mask(progressive, tmp_path, monkeypatch, replace_mask):
    deadline = importlib.import_module("pruning_deadline")
    parent = tmp_path / "parent"
    run = tmp_path / "candidate"
    tip = run / "ckpt" / "step_00000250"
    parent.mkdir()
    tip.mkdir(parents=True)
    torch.save({"masks": [torch.tensor([[False, True, False, False]])]}, parent / "halt.pt")
    torch.save({"masks": [torch.tensor([[True, True, False, False]])]}, tip / "halt.pt")
    torch.save({"linear.weight": torch.tensor([[0., 0., .5, .7]])}, tip / "model.pt")
    events = [{"kind": "prune", "step": 0, "pos_n": 2, "neg_n": 0, "noise_floor": 1e-8, "layer_removed": {"linear.weight": 2}},
              {"kind": "defrost", "step": 69, "restored": 1}]
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
    monkeypatch.setattr(deadline, "recent_defrost_matches", lambda *a, **k: True)
    monkeypatch.setattr(deadline, "carried_cuts_fit_budget", lambda *a, **k: True)
    original = torch.load
    reads = []

    def observe(path, **options):
        reads.append(path)
        return original(path, **options)

    def compression(*_):
        if replace_mask:
            path = tip / "halt.pt"
            replacement = tip / "replacement.pt"
            replacement.write_bytes(path.read_bytes())
            replacement.replace(path)
        return 2.

    monkeypatch.setattr(torch, "load", observe)
    monkeypatch.setattr(progressive, "compression", compression)
    stage = SimpleNamespace(start=0, end=250, window=[250], target=2, cut_steps=[0], return_steps=[69])
    if replace_mask:
        with pytest.raises(ValueError, match="candidate mask changed"):
            progressive.verify_dose({"parent": str(parent), "total": 4}, {"live_weights": 3}, stage, tip)
    else:
        assert progressive.verify_dose({"parent": str(parent), "total": 4}, {"live_weights": 3}, stage, tip) == (1, 1)
    assert reads == [tip / "model.pt", tip / "halt.pt", parent / "halt.pt"]
