"""A failed paired gate must stop the campaign before another cut is selected."""

import argparse
import errno
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_checkpoint_load_memory_shortage_waits_but_corruption_surfaces(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    trainer = importlib.import_module("train")
    campaign = importlib.import_module("pruning_campaign")

    def fail_load(*args, **kwargs):
        raise OSError(errno.ENOMEM, "Cannot allocate memory")

    monkeypatch.setattr(trainer.checkpoint, "load", fail_load)
    with pytest.raises(SystemExit) as stopped:
        trainer.load_training_checkpoint(None, tmp_path, branch=True)
    assert stopped.value.code == os.EX_TEMPFAIL

    def fail_child(command, **kwargs):
        raise subprocess.CalledProcessError(stopped.value.code, command)

    monkeypatch.setattr(campaign.subprocess, "run", fail_child)
    with pytest.raises(campaign.ResourceUnavailable, match="checkpoint"):
        campaign.run_script("scripts/train.py")

    def corrupt(*args, **kwargs):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(trainer.checkpoint, "load", corrupt)
    with pytest.raises(OSError, match="Input/output error"):
        trainer.load_training_checkpoint(None, tmp_path)


def test_campaign_stops_before_next_cut_after_failed_gate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    campaign = importlib.import_module("pruning_campaign")
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")
    campaign.RUNS.mkdir()
    monkeypatch.setattr(campaign, "check_resources", lambda _: None)
    cut, control = tmp_path / "source_cut", tmp_path / "source_control"
    for path in (cut, control):
        path.mkdir()
        (path / "meta.json").write_text(json.dumps({"step": 161000}))

    gradients = []
    trained = []

    def gradient(source, work, cycle, per_class):
        gradients.append((source, cycle))
        return work / "fresh.pt"

    def training(name, source, selection, end, steps):
        trained.append((name, source, selection, end, steps))
        return tmp_path / f"{name}.ckpt"

    monkeypatch.setattr(campaign, "ensure_gradient", gradient)
    monkeypatch.setattr(
        campaign, "ensure_selection", lambda *args: tmp_path / "selection.json"
    )
    monkeypatch.setattr(campaign, "ensure_training", training)

    def fail_gate(*_):
        raise RuntimeError("failed gate")

    monkeypatch.setattr(campaign, "check_recovery", fail_gate)
    args = argparse.Namespace(
        cut=cut,
        control=control,
        out=tmp_path / "campaign",
        prefix="test",
        cycles=2,
        steps=2000,
        budget=3e-3,
        max_count=1000000,
        per_class=400,
    )

    with pytest.raises(RuntimeError, match="failed gate"):
        campaign.campaign(args)
    assert gradients == [(cut, 1)]
    assert len(trained) == 2
    assert not (args.out / "cycle_01/passed.json").exists()
    assert not (args.out / "cycle_02").exists()


def test_gradient_coverage_and_source(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    validate = importlib.import_module("pruning_pilot").validate_gradient
    source = tmp_path / "source"
    record = {"ckpt": str(source), "n": 100000}
    validate(source, record, 100000, 100000)
    with pytest.raises(ValueError):
        validate(source, record, 99999, 100000)
    with pytest.raises(ValueError):
        validate(tmp_path / "other", record, 100000, 100000)


@pytest.mark.parametrize("original", [1.0, 2.0])
def test_pilot_reserve_uses_next_eligible_scores(tmp_path, monkeypatch, original):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pilot = importlib.import_module("pruning_pilot")
    diag = importlib.import_module("diag")
    item = SimpleNamespace(name="conv.weight", group="body", param=torch.ones(8))
    monkeypatch.setattr(diag, "load_model", lambda *args, **kwargs: (None, None, [item], None))

    grad = tmp_path / "grad.pt"
    torch.save({"n": 1, "sums": [torch.tensor([2, 3, 4, 5, 6, 7, -1, 1.0])]}, grad)
    grad.with_suffix(".json").write_text(json.dumps({"ckpt": str(tmp_path), "n": 1}))
    torch.save(
        {
            "masks": [torch.tensor([False, True, False, False, False, False, False, False])],
            "protect": [torch.tensor([0, 0, 1, 0, 0, 0, 0, 0], dtype=torch.uint8)],
        },
        tmp_path / "halt.pt",
    )
    cut = tmp_path / "cut.json"
    cut.write_text(json.dumps({
        "info": {"n": 1},
        "weights": [{"name": item.name, "index": 0, "value": original, "wdw": 2.0}],
    }))
    output = tmp_path / "reserve.json"

    def select_reserve():
        pilot.select(
            tmp_path, grad, output, budget=20, max_count=2, floor=1, images=1,
            device="cpu", save_wdw=True, exclude_selection=cut,
        )

    if original != 1.0:
        with pytest.raises(ValueError, match="does not match live checkpoint"):
            select_reserve()
        assert not output.exists()
        return

    select_reserve()
    result = json.loads(output.read_text())
    assert result["info"]["n"] == 2
    assert result["info"]["sum"] == 11
    assert [(row["index"], row["wdw"]) for row in result["weights"]] == [(3, 5), (4, 6)]


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    campaign = importlib.import_module("pruning_campaign")
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")
    campaign.RUNS.mkdir()
    return campaign


def test_gradient_restart_discards_only_staged_partial_output(
    tmp_path, monkeypatch, runner
):
    source, work = tmp_path / "source", tmp_path / "cycle"
    work.mkdir()
    call_count = 0

    def produce(script, command, *args):
        nonlocal call_count
        call_count += 1
        out = args[args.index("--out") + 1] / "grads"
        out.mkdir(parents=True, exist_ok=True)
        (out / "fresh.pt").write_bytes(b"staged gradients")
        if call_count == 1:
            (out / "fresh.json").write_text('{"ckpt":')
            raise InterruptedError("gradient interrupted")
        (out / "fresh.json").write_text(json.dumps({"ckpt": str(source), "n": 100000}))

    monkeypatch.setattr(runner, "run_script", produce)
    with pytest.raises(InterruptedError, match="gradient interrupted"):
        runner.ensure_gradient(source, work, 1, 100)
    assert not (work / "grads").exists()

    gradient = runner.ensure_gradient(source, work, 1, 100)
    assert gradient == work / "grads/fresh.pt"
    assert gradient.read_bytes() == b"staged gradients"
    assert runner.ensure_gradient(source, work, 1, 100) == gradient
    assert call_count == 2


def test_selection_restart_ignores_staged_partial_json(tmp_path, monkeypatch, runner):
    work = tmp_path / "attempt"
    work.mkdir()
    info = {"requested_budget": 0.01, "max_count": 10, "floor": 1e-8, "n": 1}
    row = {"name": "conv.weight", "index": 1, "value": 0.01}
    call_count = 0

    def produce(script, command, source, gradient, output, *args):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            output.write_text('{"info":')
            raise InterruptedError("selection interrupted")
        output.write_text(json.dumps({"info": info, "weights": [row]}))

    monkeypatch.setattr(runner, "run_script", produce)
    args = (tmp_path / "source", tmp_path / "fresh.pt", work, 0.01, 10)
    with pytest.raises(InterruptedError, match="selection interrupted"):
        runner.ensure_selection(*args)
    assert not (work / "selection.json").exists()

    selection = runner.ensure_selection(*args)
    assert selection == work / "selection.json"
    assert json.loads(selection.read_text())["weights"] == [row]
    assert runner.ensure_selection(*args) == selection
    assert call_count == 2


def holdout_training_config(run, source, selection):
    return {
        "run": run.name,
        "device": "cuda:0",
        "init": {"ckpt": str(source), "selection": str(selection), "damage": None},
        "train": {
            "steps": 2000,
            "eval_every": 250,
            "ckpt_every": 2000,
            "keep_last": 1,
            "max_holdout_loss": 0.7,
            "min_holdout_top1": 0.82,
        },
    }


def save_checkpoint(run, step):
    path = run / f"ckpt/step_{step:08d}"
    path.mkdir(parents=True)
    for component in ("model", "optimizer", "collector", "scheduler", "halt"):
        (path / f"{component}.pt").touch()
    (path / "meta.json").write_text(json.dumps({"step": step}))
    return path


def test_training_archives_same_inputs_after_interruption_before_checkpoint(
    tmp_path,
    monkeypatch,
    runner,
):
    root = tmp_path / "campaign"
    run = runner.run_link("cut", root)
    source = tmp_path / "parent"
    selection = tmp_path / "selection.json"
    config = holdout_training_config(run, source, selection)
    metrics = json.dumps({"kind": "init", "step": 170000, "ckpt": str(source)})
    (run / "config.json").write_text(json.dumps(config))
    (run / "metrics.jsonl").write_text(metrics)
    (run / "tb").mkdir()
    (run / "tb/old-events").write_text("archived")
    endpoint = run / "ckpt/step_00172000"

    def train(script, *args):
        assert "--resume" not in args
        assert args[args.index("--init") + 1] == source
        assert f"init.selection={selection}" in args
        assert not (run / "metrics.jsonl").exists()
        save_checkpoint(run, 172000)
        (run / "metrics.jsonl").write_text('{"kind": "holdout", "step": 172000}')

    monkeypatch.setattr(runner, "run_script", train)
    assert runner.ensure_training("cut", source, selection, 172000, 2000) == endpoint
    assert run.is_symlink()
    (archived,) = (root / ".interrupted").iterdir()
    assert (archived / "metrics.jsonl").read_text() == metrics
    assert (archived / "tb/old-events").read_text() == "archived"


@pytest.mark.parametrize("staged", ["truncated", "compatible", "incompatible"])
def test_training_handles_a_sole_staged_config(tmp_path, monkeypatch, runner, staged):
    root = tmp_path / "campaign"
    run = runner.run_link("cut", root)
    source, selection = tmp_path / "parent", tmp_path / "selection.json"
    snapshot = holdout_training_config(run, source, selection)
    if staged == "incompatible":
        snapshot["init"]["ckpt"] = str(tmp_path / "different_parent")
    original = '{"init":' if staged == "truncated" else json.dumps(snapshot)
    (run / "config.tmp").write_text(original)

    def train(script, *arguments):
        assert staged != "incompatible"
        assert "--resume" not in arguments
        (run / "metrics.jsonl").write_text('{"kind": "holdout", "step": 172000}\n')
        save_checkpoint(run, 172000)

    monkeypatch.setattr(runner, "run_script", train)
    args = ("cut", source, selection, 172000, 2000)
    if staged == "incompatible":
        with pytest.raises(RuntimeError, match="Training inputs differ"):
            runner.ensure_training(*args)
        assert (run / "config.tmp").read_text() == original
    else:
        assert runner.ensure_training(*args).is_dir()
        (archived,) = (root / ".interrupted").iterdir()
        assert (archived / "config.tmp").read_text() == original


def test_guarded_gradient_clip_is_frozen_in_training_inputs(tmp_path, monkeypatch, runner):
    root = tmp_path / "campaign"
    run = runner.run_link("cut", root)
    source, selection = tmp_path / "parent", tmp_path / "selection.json"

    def launch(script, *args):
        assert "optim.clip_grad=128" in args
        assert "optim.clip_grad_before_collect=True" in args
        assert "aug.scale=[0.5, 1.0]" in args
        config = holdout_training_config(run, source, selection)
        config["optim"] = {"clip_grad": 128, "clip_grad_before_collect": True}
        config["aug"] = {"scale": [.5, 1.]}
        (run / "config.json").write_text(json.dumps(config))
        (run / "metrics.jsonl").write_text('{"kind": "holdout", "step": 172000}\n')
        save_checkpoint(run, 172000)

    monkeypatch.setattr(runner, "run_script", launch)
    args = ("cut", source, selection, 172000, 2000)
    assert runner.ensure_training(*args, grad_clip=128, training_crop_scale=[.5, 1.]).is_dir()
    assert runner.ensure_training(*args, grad_clip=128, training_crop_scale=[.5, 1.]).is_dir()
    with pytest.raises(RuntimeError, match="optim.clip_grad"):
        runner.ensure_training(*args, grad_clip=64, training_crop_scale=[.5, 1.])
    with pytest.raises(RuntimeError, match="optim.clip_grad_before_collect"):
        runner.ensure_training(*args, training_crop_scale=[.5, 1.])
    with pytest.raises(RuntimeError, match="aug.scale"):
        runner.ensure_training(*args, grad_clip=128, training_crop_scale=[.4, 1.])


def test_split_bounded_training_launches_with_the_exact_staggered_offsets(tmp_path, monkeypatch, runner):
    from sparsify.train.recovery import RecoveryGate

    def launch(script, flag, config, *args):
        assert script == "scripts/train.py" and flag == "--config" and config == "configs/prune_moving.yaml"
        expected = {"prune.every=64", "prune.until_offset=960", "defrost.every=64", "defrost.offset=33",
                    "defrost.until_offset=993", "defrost.protect_ticks=17", "train.collect_until_step=170993",
                    "prune.budget_pos=0.002", "defrost.ratio=0.35", "prune.bounded_method=curvature",
                    "train.label_smoothing_switch={'step': 171000, 'value': 0.0}", "train.bounded_minimum_net=400",
                    "aug.train_img_size=160", "train.full_resolution_after=170500"}
        assert expected <= set(args)
        raise InterruptedError("verified split schedule")

    monkeypatch.setattr(runner, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified split schedule"):
        runner.ensure_training("split", tmp_path / "parent", None, 172000, 2000,
                               gate=RecoveryGate(1750, .69, .835), moving_cadence=16, moving_budget=.002,
                               adaptive_cut_target=40, moving_defrost_ratio=.35,
                               bounded_minimum_net=400,
                               label_smoothing_switch={"step": 171000, "value": 0.},
                               train_img_size=160, full_resolution_after=170500,
                               bounded_cut={"method": "curvature", "risk_cap": .001, "sha256": "test", "pack": "pack.pt"})


@pytest.mark.parametrize("interval, return_offset, rate", [(64, 33, None), (132, 69, 3.75e-6), (132, 69, 1.9e-6)])
def test_abrupt_training_passes_the_live_stage2_quota_to_the_worker(tmp_path, monkeypatch, runner, interval, return_offset, rate):
    from sparsify.train.recovery import RecoveryGate

    root = Path(__file__).resolve().parents[1]
    trainer = importlib.import_module("train")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "configure_cuda_training", lambda: None)
    cut = {"method": "curvature", "risk_cap": .001, "sha256": "test", "pack": "pack.pt", "budget_carry": True,
           "minimize_signed_spend": True, "signed_spend_margin": .004, "activation_residual": True,
           "live_activation_residual": True, "live_stage2_cut_fraction": .18, "repair_recent_defrost": True}

    def model_ready(cfg, *args, **kwargs):
        assert cfg.prune.live_stage2_cut_fraction == .18 and cfg.prune.every == interval
        assert not getattr(cfg.prune, "compensated_attenuation", False)
        assert cfg.defrost.repair_recent and cfg.defrost.offset == return_offset
        if rate is not None:
            assert cfg.optim.lr == rate and cfg.optim.min_lr_ratio == 1.9e-6 / rate
            assert cfg.optim.schedule == "linear_tail_recovery"
        raise InterruptedError("verified direct-cut allocation")

    monkeypatch.setattr(trainer, "build_state", model_ready)

    def launch(script, flag, config, *args):
        assert (script, flag, config) == ("scripts/train.py", "--config", "configs/prune_moving.yaml")
        assert {"prune.live_stage2_cut_fraction=0.18", f"prune.every={interval}", "prune.budget_pos=0.05"} <= set(args)
        assert "prune.compensated_attenuation=True" not in args
        monkeypatch.setattr(sys, "argv", ["train", flag, str(root / config), *map(str, args)])
        trainer.main()

    monkeypatch.setattr(runner, "run_script", launch)
    common = {"gate": RecoveryGate(1750, .69, .835), "moving_budget": .05, "adaptive_cut_target": 40, "bounded_cut": cut}
    options = {"bounded_cadence": (132, 69, 8), "lr": rate, "linear_tail_lr": (172000, 1.9e-6)} if rate is not None else {}
    updates = 3250 if options else 2000
    with pytest.raises(InterruptedError, match="verified direct-cut allocation"):
        runner.ensure_training("stage2", tmp_path / "parent", None, 170000 + updates, updates, moving_cadence=15, **common, **options)
    with pytest.raises(ValueError, match="64- or 132-update"):
        runner.ensure_training("stage2", tmp_path / "parent", None, 172000, 2000, moving_cadence=30, **common)
    with pytest.raises(ValueError, match="recent returns"):
        runner.ensure_training("stage2", tmp_path / "parent", None, 172000, 2000, moving_cadence=15,
                               **{**common, "bounded_cut": {**cut, "repair_recent_defrost": False}})


@pytest.mark.parametrize("cuts, enable_stage2_live, offsets", [
    (1, False, None), (2, False, None), (2, True, None), (2, True, [132]), (4, False, None), (4, True, None),
    (4, True, [132, 264]), (8, False, None), (8, True, None), (8, True, [132, 264]),
    (13, False, None), (13, True, [132, 264]),
])
def test_archived_curvature_registers_collector_expiry_at_final_return(tmp_path, monkeypatch, runner, cuts, enable_stage2_live, offsets):
    from sparsify.train.recovery import RecoveryGate

    trainer = importlib.import_module("train")
    root = Path(__file__).resolve().parents[1]
    last_cut = (cuts - 1) * 132
    last_return = last_cut + 69
    average_offset = (last_return // 250 + 1) * 250
    steps = {8: 1750, 13: 2500}.get(cuts, 1250)
    source = tmp_path / "parent" / "ckpt" / "step_00170000"
    cut = {"method": "curvature", "risk_cap": .001, "sha256": "test", "pack": "pack.pt", "budget_carry": True,
           "minimize_signed_spend": True, "signed_spend_margin": .004, "activation_residual": True,
           "live_activation_residual": True, "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12,
           "repair_recent_defrost": True, "retire_expired_collector": True}
    if cuts in (2, 8, 13) or enable_stage2_live:
        cut["layer_prefix"] = "blocks.3."
    if cuts in (8, 13) or enable_stage2_live:
        cut["exclude_groups"] = ["stem", "classifier"]
    if enable_stage2_live:
        cut.update(enable_stage2_live=True, calibrated_allocation=True)
    if offsets is not None:
        cut["stage2_live_offsets"] = offsets
    early_stage2 = offsets is not None and len(offsets) > 1
    if early_stage2:
        cut["stage2_early_mask_guard"] = True
        cut["live_stage2_max_count"] = 3

    def worker_ready(cfg):
        assert getattr(cfg.prune, "enable_stage2_live", False) is enable_stage2_live
        assert cfg.prune.until_offset == last_cut
        assert getattr(cfg.prune, "stage2_live_offsets", None) == offsets
        assert getattr(cfg.prune, "stage2_early_mask_guard", False) is early_stage2
        assert getattr(cfg.prune, "live_stage2_max_count", None) == (3 if early_stage2 else None)
        raise InterruptedError("verified archived opening")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "build_state", worker_ready)
    monkeypatch.setattr(trainer, "configure_cuda_training", lambda: None)

    def launch(script, flag, config, *args):
        assert (script, flag, config) == ("scripts/train.py", "--config", "configs/prune_moving.yaml")
        path = root / config
        config = trainer.load(path, args[args.index("--set") + 1:])
        assert (getattr(config.prune, "bounded_single_opening", False) is True) == (cuts == 1)
        assert config.prune.bounded_digest == "test"
        if cuts in (2, 8, 13) or enable_stage2_live:
            assert config.prune.layer_prefix == "blocks.3."
        assert getattr(config.prune, "enable_stage2_live", None) is (True if enable_stage2_live else None)
        assert getattr(config.prune, "stage2_live_offsets", None) == offsets
        assert getattr(config.prune, "stage2_early_mask_guard", False) is early_stage2
        assert (config.prune.every, config.prune.until_offset) == (132, last_cut)
        assert (config.prune.live_stage2_cut_fraction, config.prune.max_layer_cut_fraction) == (.18, .12)
        assert (config.defrost.every, config.defrost.offset, config.defrost.until_offset) == (132, 69, last_return)
        assert config.defrost.protect_ticks == 8
        assert config.collector.enabled and config.train.collect_until_step == 170000 + last_return
        assert config.train.retire_expired_collector is True
        assert config.optim.recovery_start_step == 170000 + average_offset
        assert config.train.moving_recovery_average_start == 170000 + average_offset
        assert config.train.recovery_weight_average_every == 250
        if cuts == 8:
            assert (last_cut, last_return, average_offset) == (924, 993, 1000)
        if cuts == 13:
            assert (last_cut, last_return, average_offset) == (1584, 1653, 1750)
        if enable_stage2_live or cuts == 13:
            monkeypatch.setattr(sys, "argv", ["train", flag, str(path), *map(str, args)])
            trainer.main()
        raise InterruptedError("verified archived opening")

    monkeypatch.setattr(runner, "run_script", launch)
    opts = {"gate": RecoveryGate(1000, .69, .835), "moving_cadence": cuts, "moving_budget": .05, "adaptive_cut_target": 40,
            "bounded_cut": cut, "lr": 3.75e-6, "linear_tail_lr": (170000 + average_offset, 1.9e-6),
            "recovery_weight_average_every": 250, "moving_recovery_average_offset": average_offset}
    with pytest.raises(InterruptedError, match="verified archived opening"):
        runner.ensure_training("opening", source, None, 170000 + steps, steps,
                               bounded_cadence=(132, 69, 8), **opts)
    if offsets is not None:
        omitted = {key: value for key, value in cut.items() if key not in ("stage2_live_offsets", "stage2_early_mask_guard")}
        with pytest.raises(runner.TrainingInputsError, match="prune.stage2_live_offsets"):
            runner.ensure_training("opening", source, None, 170000 + steps, steps,
                                   bounded_cadence=(132, 69, 8), **{**opts, "bounded_cut": omitted})
        original = [arg for arg in sys.argv if not arg.startswith(("prune.stage2_live_offsets=", "prune.stage2_early_mask_guard="))]
        monkeypatch.setattr(sys, "argv", [*original[:3], "--resume", "latest", *original[3:]])
        with pytest.raises(ValueError, match="Live Stage 2 offsets changed on resume"):
            trainer.main()
    with pytest.raises(ValueError, match="requires (scoped |explicit protected )?archived curvature|Bounded pruning requires"):
        runner.ensure_training("opening", source, None, 170000 + steps, steps,
                               bounded_cadence=(132, 70, 8), **opts)
    if cuts == 8:
        with pytest.raises(ValueError, match="An expired gradient collector requires"):
            runner.ensure_training("opening", source, None, 170000 + steps, steps, bounded_cadence=(132, 69, 8),
                                   **{**opts, "bounded_cut": {key: value for key, value in cut.items() if key != "layer_prefix"}})
    if cuts == 13:
        with pytest.raises(ValueError, match="requires explicit protected archived curvature"):
            runner.ensure_training("opening", source, None, 170000 + steps, steps, **opts)
        for invalid_cut in ({"layer_prefix": None}, {"exclude_groups": ["stem"]}, {"sha256": None}):
            with pytest.raises(ValueError, match="requires explicit protected archived curvature"):
                runner.ensure_training("opening", source, None, 170000 + steps, steps, bounded_cadence=(132, 69, 8),
                                       **{**opts, "bounded_cut": {**cut, **invalid_cut}})
    if enable_stage2_live:
        for invalid_cut in ({"calibrated_allocation": False}, {"max_layer_cut_fraction": .13},
                            {"live_stage2_cut_fraction": .17}, {"exclude_groups": ["stem"]}, {"enable_stage2_live": 1}):
            with pytest.raises(ValueError, match="Live Stage 2 requires|An expired gradient collector requires|extended Stage 3 schedule requires"):
                runner.ensure_training("opening", source, None, 170000 + steps, steps,
                                       bounded_cadence=(132, 69, 8), **{**opts, "bounded_cut": {**cut, **invalid_cut}})
        with pytest.raises(ValueError, match="Live Stage 2 requires"):
            runner.ensure_training("opening", source, None, 170000 + steps, steps,
                                   bounded_cadence=(132, 69, 8), **{**opts, "moving_cadence": 1})


def test_archived_stage2_offsets_reject_unregistered_cuts_and_disabled_scope():
    from sparsify.train.hooks import validate_stage2_live_offsets

    for offsets in (None, (), [], [264], [132, 132], [132, 396, 264], [132, 265], [132, 528], [132., 264], [132, True]):
        with pytest.raises(ValueError, match="Stage 2 live offsets must start"):
            validate_stage2_live_offsets(offsets, enabled=True, last_cut=396)
    with pytest.raises(ValueError, match="Stage 2 live offsets require live Stage 2"):
        validate_stage2_live_offsets([132, 264], enabled=False, last_cut=396)
    with pytest.raises(ValueError, match="registered cuts"):
        validate_stage2_live_offsets([132, 264], enabled=True, last_cut=132)


@pytest.mark.parametrize("offset", [2500, 2750, 3000])
def test_extended_protected_control_launches_on_the_frozen_schedule(tmp_path, monkeypatch, runner, offset):
    trainer = importlib.import_module("train")
    root = Path(__file__).resolve().parents[1]
    start = 170000
    end = start + 3000
    source = tmp_path / "parent/ckpt/step_00170000"
    source.mkdir(parents=True)
    (source / "meta.json").write_text(json.dumps({"step": start}))
    staged = offset < end - start
    strict = start + offset - 500
    boundary = start + 2000 if offset > 2500 else None

    def worker_ready(cfg):
        assert cfg.train.steps == 3000
        assert cfg.optim.recovery_start_step == cfg.train.fixed_recovery_average_start == start + 1750
        assert cfg.train.deterministic_recovery_holdout_start == strict
        assert getattr(cfg.train, "early_holdout_until_step", None) == boundary
        assert getattr(cfg.train, "staged_endpoint", None) == (start + offset if staged else None)
        assert cfg.train.early_holdout_every == 500 and not cfg.train.eval_at_start
        assert cfg.prune.enabled is cfg.defrost.enabled is cfg.collector.enabled is False
        raise InterruptedError("verified protected control")

    def launch(script, flag, config, *args):
        assert (script, flag, config) == ("scripts/train.py", "--config", "configs/restart_control.yaml")
        assert ("--stop-at-stage" in args) is staged
        monkeypatch.setattr(sys, "argv", ["train", flag, str(root / config), *map(str, args)])
        trainer.main()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "build_state", worker_ready)
    monkeypatch.setattr(trainer, "configure_cuda_training", lambda: None)
    monkeypatch.setattr(runner, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified protected control"):
        runner.ensure_training("control", source, None, end, 3000, lr=1.9e-6,
                               linear_tail_lr=(start + 1750, 1.9e-6), fixed_recovery_average_start=start + 1750,
                               recovery_weight_average_every=250, deterministic_recovery_holdout=True,
                               deterministic_recovery_holdout_start=strict, early_holdout_every=500, early_holdout_until_step=boundary,
                               staged_endpoint=start + offset if staged else None, stop_at_stage=staged,
                               skip_fixed_mask_collection=True, eval_relative=True, eval_at_start=False, max_recovery_loss=.72)


def test_postmask_return_launch_freezes_the_long_ramp_and_resumes_legacy_runs(tmp_path, monkeypatch, runner):
    from sparsify.train.recovery import RecoveryGate

    source = tmp_path / "parent"
    cut = {"method": "curvature", "risk_cap": .001, "sha256": "test", "pack": "pack.pt",
           "compensated_attenuation": True, "compensated_attenuation_long_ramp": True,
           "limit_compensation": True, "project_compensation": True, "localize_compensation": True,
           "repair_recent_defrost": True, "recent_postmask_gradients": True, "recent_compensated_returns": True, "budget_carry": True,
           "carry_ceiling": .075, "minimize_signed_spend": True, "signed_spend_margin": .004,
           "activation_residual": True, "live_activation_residual": True}

    def launch(script, flag, config, *args):
        assert (script, flag, config) == ("scripts/train.py", "--config", "configs/prune_moving.yaml")
        assert {"prune.compensated_attenuation_long_ramp=True", "defrost.recent_postmask_gradients=True",
                "defrost.recent_compensated_returns=True",
                "defrost.offset=57", "defrost.until_offset=1977", "train.collect_until_step=171977",
                "prune.bounded_carry_ceiling=0.075", "prune.budget_pos=0.05"} <= set(args)
        raise InterruptedError("verified post-mask schedule")

    monkeypatch.setattr(runner, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified post-mask schedule"):
        runner.ensure_training("postmask", source, None, 173750, 3750, gate=RecoveryGate(2750, .69, .835),
                               moving_cadence=31, moving_budget=.05, adaptive_cut_target=183400, bounded_cut=cut)

    import pruning_campaign

    config = tmp_path / "config.json"
    config.write_text('{"defrost": {}}')
    pruning_campaign.validate_training_inputs(tmp_path, {"defrost.recent_postmask_gradients": False})
    config.write_text('{"defrost": {"recent_postmask_gradients": false}}')
    pruning_campaign.validate_training_inputs(tmp_path, {"defrost.recent_postmask_gradients": False})
    with pytest.raises(pruning_campaign.TrainingInputsError, match="defrost.recent_postmask_gradients"):
        pruning_campaign.validate_training_inputs(tmp_path, {"defrost.recent_postmask_gradients": True})


@pytest.mark.parametrize(("cadence", "last_cut", "last_return", "average_switch", "temperature", "delay"),
                         [(31, 1920, 1953, 172000, .25, None), (35, 2176, 2209, 172250, None, None),
                          (15, 896, 929, 172500, None, 2500)])
def test_moving_average_launch_preserves_the_full_cut_and_return_schedule(
    tmp_path, monkeypatch, runner, cadence, last_cut, last_return, average_switch, temperature, delay,
):
    from sparsify.train.recovery import RecoveryGate

    cut = {"method": "curvature", "risk_cap": .001, "sha256": "test", "pack": "pack.pt"}
    if temperature is not None:
        cut.update(carry_ceiling=.075, budget_carry=True, activation_residual=True, live_activation_residual=True,
                   minimize_signed_spend=True, signed_spend_margin=.00436584)

    def launch(script, flag, config, *args):
        assert script == "scripts/train.py" and flag == "--config" and config == "configs/prune_moving.yaml"
        assert {
            "train.recovery_weight_average_every=250", "prune.every=64", f"prune.until_offset={last_cut}",
            "defrost.offset=33", f"defrost.until_offset={last_return}",
            f"train.collect_until_step={170000 + last_return}", "defrost.protect_ticks=17",
            "optim.schedule=step_recovery", "optim.recovery_switch_step=171250", "optim.recovery_lr=7.5e-06",
            f"optim.averaged_recovery_switch_step={average_switch}", "optim.averaged_recovery_lr=1e-05",
            "train.averaged_recovery_margin_weight=0.1", "aug.smoothing=0.0",
        } <= set(args)
        temperature_overrides = [arg for arg in args if str(arg).startswith("train.averaged_recovery_rank_temperature=")]
        assert temperature_overrides == ([] if temperature is None else [f"train.averaged_recovery_rank_temperature={temperature}"])
        delayed = [arg for arg in args if str(arg).startswith("train.moving_recovery_average_start=")]
        assert delayed == ([] if delay is None else [f"train.moving_recovery_average_start={average_switch}"])
        if temperature is not None:
            assert "prune.bounded_carry_ceiling=0.075" in args and "prune.budget_pos=0.05" in args
            assert "train.averaged_recovery_rank_from_start=True" in args
        raise InterruptedError("verified moving recovery averaging")

    monkeypatch.setattr(runner, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified moving recovery averaging"):
        runner.ensure_training("split", tmp_path / "parent", None, 173000, 3000,
                               gate=RecoveryGate(2750, .69, .835), moving_cadence=cadence, moving_budget=.002 if temperature is None else .05,
                               adaptive_cut_target=40, moving_defrost_ratio=.30, recovery_weight_average_every=250,
                               lr=1.5e-5, step_lr=(171250, 7.5e-6), averaged_recovery_lr=1e-5,
                               averaged_recovery_margin_weight=.1, averaged_recovery_rank_temperature=temperature,
                               averaged_recovery_rank_from_start=temperature is not None, label_smoothing=0.,
                               bounded_cut=cut, moving_recovery_average_offset=delay)


@pytest.mark.parametrize("service_stop", [False, True])
def test_training_timeout_or_service_stop_leaves_loader_workers_alive(monkeypatch, runner, service_stop):
    calls = []

    class Process:
        pid = 123

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def wait(self, timeout):
            calls.append(("wait", timeout))
            if len(calls) == 1:
                if service_stop:
                    runner.stop_campaign(15, None)
                raise subprocess.TimeoutExpired("trainer", timeout)
            return 0

        def terminate(self):
            calls.append(("terminate trainer", self.pid))

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(runner.os, "killpg", lambda *a: pytest.fail("The checkpoint would lose its loader workers"))
    with pytest.raises(runner.ServiceStop if service_stop else runner.TrialTimeLimit):
        runner.run_script("scripts/train.py", timeout=300)
    grace = runner.CHECKPOINT_GRACE_SECONDS
    assert calls == [("wait", 300 - grace), ("terminate trainer", 123), ("wait", grace)]


def test_observation_error_stops_trainer_before_leaving_the_process_context(monkeypatch, runner, tmp_path):
    calls = []

    class Process:
        pid = 123

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls.append("exited")

        def terminate(self):
            calls.append("terminated")

        def wait(self, timeout):
            calls.append(timeout)
            return 0

    def unreadable(*args, **kwargs):
        raise OSError(errno.EIO, "Unreadable activity log")

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *args, **kwargs: Process())
    monkeypatch.setattr(runner, "WorkerProgress", unreadable)
    context = runner.ACTIVE_ARM.set(SimpleNamespace(path=tmp_path / "activity.json", parent="parent",
                                                    label="control", on_metric=None))
    try:
        with pytest.raises(OSError, match="Unreadable activity log"):
            runner.run_script("scripts/train.py", timeout=300)
    finally:
        runner.ACTIVE_ARM.reset(context)
    assert calls == ["terminated", runner.CHECKPOINT_GRACE_SECONDS, "exited"]


def test_proven_net_shortfall_is_a_terminal_quality_decision(tmp_path, monkeypatch, runner):
    import os
    import subprocess

    from fast_pruning import QualityStop

    def failed(command, **kwargs):
        raise subprocess.CalledProcessError(os.EX_PROTOCOL, command)

    monkeypatch.setattr(runner.subprocess, "run", failed)
    with pytest.raises(QualityStop, match="frozen net minimum"):
        runner.run_script("scripts/train.py")
    metrics = tmp_path / "metrics.jsonl"
    proof = {"kind": "bounded_net_shortfall", "step": 1250, "maximum_net": 390, "minimum_net": 400}
    metrics.write_text(json.dumps(proof) + "\n")
    saved = tmp_path / "ckpt" / "step_00001250"
    saved.mkdir(parents=True)
    (saved.parent / "latest").write_text(saved.name)
    with pytest.raises(QualityStop, match="frozen net minimum"):
        runner.prepare_training(tmp_path, 1000, 3000)
    assert json.loads(metrics.read_text()) == proof


def test_control_checkpoint_without_collector_requires_explicit_fixed_mask_recipe(tmp_path, runner):
    saved = tmp_path / "ckpt" / "step_00003000"
    saved.mkdir(parents=True)
    (saved / "meta.json").write_text(json.dumps({"step": 3000}))
    for component in ("model", "scheduler", "optimizer", "halt"):
        (saved / f"{component}.pt").touch()
    config = tmp_path / "config.json"
    recipe = {group: {"enabled": False} for group in ("collector", "prune", "defrost")}
    with pytest.raises(RuntimeError, match="Incomplete checkpoint"):
        runner.complete_checkpoint(tmp_path, 3000)
    config.write_text(json.dumps(recipe))
    assert runner.complete_checkpoint(tmp_path, 3000) == saved
    recipe["prune"]["enabled"] = True
    config.write_text(json.dumps(recipe))
    with pytest.raises(RuntimeError, match="Incomplete checkpoint"):
        runner.complete_checkpoint(tmp_path, 3000)


@pytest.mark.parametrize(("cadence", "interval", "last_cut", "last_return", "protect"),
                         [(8, 132, 924, 993, 8), (16, 64, 960, 993, 17), (20, 64, 1216, 1249, 21),
                          (34, 40, 1320, 1341, 36)])
def test_carried_budget_training_launch_keeps_same_nominal_budget_and_cadence(
    tmp_path, monkeypatch, runner, cadence, interval, last_cut, last_return, protect,
):
    from sparsify.train.recovery import RecoveryGate

    def launch(script, flag, config, *args):
        assert script == "scripts/train.py" and flag == "--config" and config == "configs/prune_moving.yaml"
        assert {"prune.bounded_budget_carry=True", f"prune.every={interval}", f"prune.until_offset={last_cut}", "prune.budget_pos=0.002",
                "prune.bounded_digest=test", f"defrost.until_offset={last_return}", f"defrost.protect_ticks={protect}"} <= set(args)
        raise InterruptedError("verified signed-budget carry launch")

    monkeypatch.setattr(runner, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified signed-budget carry launch"):
        runner.ensure_training("carry", tmp_path / "parent", None, 172000, 2000,
                               gate=RecoveryGate(1750, .69, .835), moving_cadence=cadence, moving_budget=.002,
                               adaptive_cut_target=40, moving_defrost_ratio=.35,
                               bounded_cut={"method": "curvature", "risk_cap": .001, "sha256": "test",
                                            "pack": "pack.pt", "budget_carry": True})


def test_training_launch_carries_the_exact_saved_control_window(tmp_path, monkeypatch, runner):
    from sparsify.train.config import load
    from sparsify.train.recovery import RecoveryGate

    rows = [{"step": step, "loss": .63, "top1": .839} for step in range(171250, 172251, 250)]
    gate = RecoveryGate(1750, .69, .835, 1000, trend_offset=1250, paired_holdout=rows)

    def launch(script, flag, config, *args):
        configs = Path(__file__).resolve().parents[1] / config
        parsed = load(configs, [str(arg) for arg in args if str(arg).startswith("train.recovery=")])
        assert parsed.train.recovery.paired_holdout == rows
        raise InterruptedError("verified paired recovery launch")

    monkeypatch.setattr(runner, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified paired recovery launch"):
        runner.ensure_training("paired", tmp_path / "parent", None, 172250, 2250, gate=gate, moving_budget=.002)
    gate = RecoveryGate(1750, .69, .835, 1000, trend_offset=1250, paired_holdout=rows[1:])
    with pytest.raises(ValueError, match="every possible"):
        runner.ensure_training("paired", tmp_path / "parent", None, 172250, 2250, gate=gate, moving_budget=.002)


@pytest.mark.parametrize("stage", [173000, 173250, 173500])
def test_staged_candidate_can_extend_its_committed_nonterminal_window(tmp_path, runner, stage):
    from sparsify.train.recovery import RecoveryGate

    start, end = 170000, 174000
    rows = [{"step": step, "loss": .63, "top1": .839} for step in range(172500, end + 1, 250)]
    gate = RecoveryGate(3000, .69, .835, 1000, trend_offset=3000, stop_infeasible=True,
                        paired_holdout=[row for row in rows if row["step"] <= stage])
    run = tmp_path / "cut"
    endpoint = save_checkpoint(run, stage)
    observed = [{"step": step, "loss": .63, "top1": .834 if step == stage - 250 else .838}
                for step in range(stage - 1000, stage + 1, 250)]
    (run / "metrics.jsonl").write_text("".join(json.dumps({**row, "kind": "holdout"}) + "\n" for row in observed))
    (endpoint / "meta.json").write_text(json.dumps({"step": stage, "tracker": {"recovery_holdout": observed}}))

    assert runner.prepare_training(run, start, stage, gate, stop_at_stage=True) == (endpoint, ())
    full_gate = RecoveryGate(3000, .69, .835, 1000, trend_offset=3000, stop_infeasible=True, paired_holdout=rows)
    assert runner.prepare_training(run, start, end, full_gate) == (None, ("--resume", endpoint))

    (endpoint / "meta.json").write_text(json.dumps({"step": stage, "tracker": {"recovery_holdout": observed[:-1]}}))
    with pytest.raises(runner.TrainingInputsError, match="committed holdout"):
        runner.prepare_training(run, start, stage, gate, stop_at_stage=True)


@pytest.mark.parametrize("stage", [173000, 173250, 173500])
def test_resume_validation_only_allows_appending_the_registered_paired_holdouts(tmp_path, runner, stage):
    rows = [{"step": step, "loss": .63, "top1": .839} for step in range(172500, 174001, 250)]
    gate = {"min_steps": 3000, "max_loss": .69, "min_top1": .835, "paired_holdout": rows}
    config = {"train": {"staged_endpoint": stage, "recovery": {**gate, "paired_holdout": [r for r in rows if r["step"] <= stage]}}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    expected = {"train.staged_endpoint": stage, "train.recovery": gate}

    runner.validate_training_inputs(tmp_path, expected, staged_end=174000)
    with pytest.raises(runner.TrainingInputsError):
        runner.validate_training_inputs(tmp_path, expected)
    changed = [{**rows[0], "loss": .64}, *rows[1:]]
    for bad_gate in ({**gate, "paired_holdout": changed}, {**gate, "max_loss": .70},
                     {**gate, "paired_holdout": rows[:-1]},
                     {**gate, "paired_holdout": [*rows, {**rows[-1], "step": 174250}]},
                     {**gate, "paired_holdout": [*rows[:-1], {**rows[-1], "step": 174250}]}):
        with pytest.raises(runner.TrainingInputsError):
            runner.validate_training_inputs(tmp_path, {**expected, "train.recovery": bad_gate}, staged_end=174000)


def test_committed_holdout_coverage_survives_a_partial_tail_metric(tmp_path, runner):
    row = {"kind": "holdout", "step": 173500, "loss": .63, "top1": .839}
    metrics = tmp_path / "metrics.jsonl"
    partial_tail = '{"kind": "train", "step": 17355'
    metrics.write_text(json.dumps(row) + "\n" + partial_tail)

    assert runner.holdout(tmp_path, through_step=173500) == {173500: row}
    with pytest.raises(json.JSONDecodeError):
        runner.holdout(tmp_path)
    with pytest.raises(json.JSONDecodeError):
        runner.holdout(tmp_path, through_step=174000)


def test_split_schedule_preserves_the_earliest_recut_age(runner):
    from sparsify.pruning.halt import HaltWeights

    for cadence in (8, 16):
        period, offset, protected = runner.BOUNDED_SCHEDULE[cadence]
        halted = HaltWeights([torch.zeros(1)])
        halted.masks[0][0] = True
        halted.restore([torch.ones(1, dtype=torch.bool)], protected)
        for _ in range(protected):
            assert not halted.prunable(0).item()
            halted.tick()
        assert halted.prunable(0).item()
        assert (protected + 1) * period - offset == 1119


@pytest.mark.parametrize("override", ["prune.every=132", "defrost.protect_ticks=8", "train.collect_until_step=1000"])
def test_bounded_training_resume_rejects_changed_schedule(tmp_path, monkeypatch, override):
    from sparsify.train.config import load, to_dict

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    entrypoint = importlib.import_module("train")
    monkeypatch.chdir(tmp_path)
    config = root / "configs/prune_moving.yaml"
    original = ["prune.bounded_pack=frozen.pt", "prune.every=64", "defrost.protect_ticks=17", "train.collect_until_step=993"]
    run = tmp_path / "runs/prune_moving"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(to_dict(load(config, original))))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), "--resume", "latest", "--set", *original, override])
    monkeypatch.setattr(entrypoint, "build_state", lambda _: pytest.fail("Changed schedule reached model setup"))
    with pytest.raises(ValueError, match="Bounded training .* schedule changed"):
        entrypoint.main()


def test_training_entrypoint_rejects_changed_reconstruction_ranking_on_resume(tmp_path, monkeypatch):
    from sparsify.train.config import load, to_dict

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    entrypoint = importlib.import_module("train")
    monkeypatch.chdir(tmp_path)
    config = root / "configs/prune_moving.yaml"
    original = ["prune.bounded_pack=frozen.pt", "prune.bounded_method=curvature", "prune.reconstruction_rank_samples=1024",
                "prune.refresh_reconstruction=true", "prune.live_activation_residual=true"]
    run = tmp_path / "runs/prune_moving"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(to_dict(load(config, original))))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), "--resume", "latest", "--set", *original,
                                      "prune.reconstruction_rank_samples=2048"])
    monkeypatch.setattr(entrypoint, "build_state", lambda _: pytest.fail("Changed ranking reached model setup"))
    with pytest.raises(ValueError, match="reconstruction_rank_samples changed on resume"):
        entrypoint.main()


@pytest.mark.parametrize("opt", ["optim.clip_grad=64", "optim.clip_grad_before_collect=false"])
def test_training_entrypoint_rejects_changed_precollection_clip_on_resume(tmp_path, monkeypatch, opt):
    from sparsify.train.config import load, to_dict

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    entrypoint = importlib.import_module("train")
    monkeypatch.chdir(tmp_path)
    config = root / "configs/prune_moving.yaml"
    original = ["optim.clip_grad=128", "optim.clip_grad_before_collect=true"]
    run = tmp_path / "runs/prune_moving"
    run.mkdir(parents=True)
    saved_config = run / "config.json"
    saved_config.write_text(json.dumps(to_dict(load(config, original))))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), "--resume", "latest",
                                      "--set", *original, opt])
    monkeypatch.setattr(entrypoint, "build_state", lambda _: pytest.fail("Changed inputs reached model setup"))
    with pytest.raises(ValueError, match="Gradient collection clipping changed on resume"):
        entrypoint.main()
    assert json.loads(saved_config.read_text())["optim"]["clip_grad"] == 128


@pytest.mark.parametrize("safety,staged", [(False, False), (True, False), (True, True)])
def test_pre_checkpoint_retry_ignores_only_a_truncated_final_metric(tmp_path, runner, safety, staged):
    run = tmp_path / "cut"
    run.mkdir()
    metrics = '{"kind": "holdout", "step": 170000}\n'
    if safety:
        metrics += '{"kind": "safety_stop", "step": 170250}\n'
    metrics += '{"kind": "trai'
    (run / "metrics.jsonl").write_text(metrics)
    if staged:
        (run / "ckpt/.step_00170250.tmp").mkdir(parents=True)

    if safety:
        with pytest.raises(RuntimeError, match="safety stop recorded"):
            runner.prepare_training(run, 170000, 172000)
        assert (run / "metrics.jsonl").read_text() == metrics
    else:
        assert runner.prepare_training(run, 170000, 172000) == (None, ())
        (archived,) = (tmp_path / ".interrupted").iterdir()
        assert (archived / "metrics.jsonl").read_text() == metrics


@pytest.mark.parametrize("adaptive,crash", [(True, True), (True, False), (False, True)])
def test_training_entrypoint_final_save_after_adaptive_step(tmp_path, monkeypatch, adaptive, crash):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    entrypoint = importlib.import_module("train")
    monkeypatch.chdir(tmp_path)
    argv = [
        "train", "--config", str(root / "configs/prune_moving.yaml"), "--set",
        "init.ckpt=null", "data.eval_splits=[]", "train.eval_at_start=false",
    ]
    if adaptive:
        argv.append("train.recovery={min_steps: 1750, max_loss: 0.69, min_top1: 0.835}")
    monkeypatch.setattr(sys, "argv", argv)
    state = SimpleNamespace(step=0, pruner=object(), collector=SimpleNamespace(reset=lambda: None))
    monkeypatch.setattr(entrypoint, "build_state", lambda _: state)
    monkeypatch.setattr(entrypoint.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(entrypoint, "train_loader", lambda *_: (None, None))
    monkeypatch.setattr(entrypoint, "standard_hooks", lambda *_, **__: [])
    monkeypatch.setattr(entrypoint, "checkpoint", SimpleNamespace(
        exists=lambda run, step: (run / f"ckpt/step_{step:08d}").is_dir() or None,
        save=lambda state, run, **_: save_checkpoint(run, state.step),
    ))
    logger = entrypoint.Logger
    monkeypatch.setattr(entrypoint, "Logger", lambda run: logger(run, tensorboard=False))

    def train(state, *_, **__):
        state.step = 2000 if crash else 500
        state.stop = not crash
        if crash:
            raise RuntimeError("failed inside a training step")

    monkeypatch.setattr(entrypoint, "train", train)
    if crash:
        with pytest.raises(RuntimeError, match="failed inside a training step"):
            entrypoint.main()
    else:
        entrypoint.main()
    assert (tmp_path / "runs/prune_moving/ckpt").exists() == (not adaptive or not crash)


@pytest.mark.parametrize("stale_stop", [False, True])
def test_training_resumes_complete_checkpoint_written_before_pointer(
    tmp_path,
    monkeypatch,
    runner,
    stale_stop,
):
    root = tmp_path / "campaign"
    run = runner.run_link("cut", root)
    source, selection = tmp_path / "parent", tmp_path / "selection.json"
    (run / "config.json").write_text(
        json.dumps(holdout_training_config(run, source, selection))
    )
    committed = '{"kind": "holdout", "step": 170250}\n'
    stale = '{"kind": "safety_stop", "step": 170500}\n' if stale_stop else ""
    (run / "metrics.jsonl").write_text(committed + stale)

    checkpoint = save_checkpoint(run, 170250)

    def train(script, *args):
        resume = args[args.index("--resume") + 1]
        assert Path(resume).samefile(checkpoint)
        assert (run / "metrics.jsonl").read_text() == committed
        save_checkpoint(run, 172000)

    monkeypatch.setattr(runner, "run_script", train)
    assert runner.ensure_training("cut", source, selection, 172000, 2000).is_dir()
    archives = list((root / ".interrupted").glob("*.jsonl"))
    if stale_stop:
        (archive,) = archives
        assert archive.read_text() == committed + stale
    else:
        assert not archives


def test_resume_uses_plain_checkpoint_when_evaluation_alias_exists(tmp_path, runner):
    from sparsify.train import checkpoint

    run = tmp_path / "cut"
    numbered = save_checkpoint(run, 170250)
    (run / "metrics.jsonl").write_text('{"kind": "holdout", "step": 170250}\n')
    (run / "ckpt/latest").write_text(numbered.name)
    checkpoint.tag(numbered, "cadence_eval")

    assert runner.prepare_training(run, 170000, 172000) == (
        None,
        ("--resume", "latest"),
    )


@pytest.mark.parametrize("marked,passing", [(False, True), (True, True), (True, False)])
def test_training_distinguishes_early_endpoint_from_interrupted_checkpoint(
    tmp_path, monkeypatch, runner, marked, passing,
):
    run = runner.run_link("cut", tmp_path / "campaign")
    source, selection = tmp_path / "parent", tmp_path / "selection.json"
    config = holdout_training_config(run, source, selection)
    config["train"]["recovery"] = {"min_steps": 1000, "max_loss": 0.69, "min_top1": 0.835}
    (run / "config.json").write_text(json.dumps(config))
    step = 171250
    candidate = save_checkpoint(run, step)
    if marked:
        (candidate / "meta.json").write_text(json.dumps({
            "step": step, "tracker": {"recovery_complete_step": step},
        }))
    (run / "metrics.jsonl").write_text("".join(
        json.dumps({"kind": "holdout", "step": s, "loss": 0.68, "top1": 0.84 if passing else 0.83}) + "\n"
        for s in (170750, 171000, step)
    ))

    def train(script, *args):
        assert not marked
        assert Path(args[args.index("--resume") + 1]).samefile(candidate)
        save_checkpoint(run, 172000)

    monkeypatch.setattr(runner, "run_script", train)
    args = ("cut", source, selection, 172000, 2000)
    options = {"recovery_min_steps": 1000, "recovery_max_loss": 0.69, "recovery_min_top1": 0.835}
    if passing:
        endpoint = runner.ensure_training(*args, **options)
        assert endpoint == run / "ckpt" / f"step_{step if marked else 172000:08d}"
    else:
        with pytest.raises(RuntimeError, match="lacks a passing holdout window"):
            runner.ensure_training(*args, **options)


def test_training_recovers_early_checkpoint_after_exit_interrupts(tmp_path, monkeypatch, runner):
    run = runner.run_link("cut", tmp_path / "campaign")
    source, selection = tmp_path / "parent", tmp_path / "selection.json"
    args = ("cut", source, selection, 172000, 2000)
    options = {"recovery_min_steps": 1750, "recovery_max_loss": 0.69, "recovery_min_top1": 0.835}
    step = 171750

    def train(script, *arguments):
        assert "--resume" not in arguments
        config = holdout_training_config(run, source, selection)
        config["train"]["recovery"] = {"min_steps": 1750, "max_loss": 0.69, "min_top1": 0.835}
        (run / "config.json").write_text(json.dumps(config))
        (run / "metrics.jsonl").write_text("".join(
            json.dumps({"kind": "holdout", "step": s, "loss": 0.68, "top1": 0.84}) + "\n"
            for s in (171250, 171500, step)
        ))
        endpoint = save_checkpoint(run, step)
        (endpoint / "meta.json").write_text(json.dumps({
            "step": step, "tracker": {"recovery_complete_step": step},
        }))
        raise InterruptedError("interrupted after checkpoint rename")

    monkeypatch.setattr(runner, "run_script", train)
    with pytest.raises(InterruptedError, match="after checkpoint rename"):
        runner.ensure_training(*args, **options)
    assert runner.ensure_training(*args, **options) == run / f"ckpt/step_{step:08d}"


@pytest.mark.parametrize("adaptive,checkpoint_every", [(False, 1000), (True, 2000)])
def test_moving_training_checkpoints_midway_only_in_legacy_mode(
    tmp_path, monkeypatch, runner, adaptive, checkpoint_every,
):
    run = runner.run_link("moving", tmp_path / "campaign")
    options = {"moving_budget": 0.0045}
    if adaptive:
        options.update(recovery_min_steps=1750, recovery_max_loss=0.69, recovery_min_top1=0.835)

    def train(script, *arguments):
        assert arguments[arguments.index("--config") + 1] == "configs/prune_moving.yaml"
        assert f"train.ckpt_every={checkpoint_every}" in arguments
        (run / "metrics.jsonl").write_text('{"kind": "holdout", "step": 172000}\n')
        save_checkpoint(run, 172000)

    monkeypatch.setattr(runner, "run_script", train)
    assert runner.ensure_training("moving", tmp_path / "parent", None, 172000, 2000, **options).is_dir()


@pytest.mark.parametrize(
    "failure",
    ["safety_stop", "committed_safety_stop", "different_source", "different_selection"],
)
def test_training_does_not_archive_stopped_or_incompatible_runs(
    tmp_path,
    monkeypatch,
    runner,
    failure,
):
    root = tmp_path / "campaign"
    run = runner.run_link("cut", root)
    source, selection = tmp_path / "parent", tmp_path / "selection.json"
    config = holdout_training_config(run, source, selection)
    stopped = failure.endswith("safety_stop")
    expected = "safety stop recorded" if stopped else "Training inputs"
    if failure == "different_source":
        config["init"]["ckpt"] = str(tmp_path / "different_parent")
    if failure == "different_selection":
        config["init"]["selection"] = str(tmp_path / "different_selection.json")
    (run / "config.json").write_text(json.dumps(config))
    if failure == "committed_safety_stop":
        save_checkpoint(run, 170250)
    (run / "metrics.jsonl").write_text(
        json.dumps(
            {
                "kind": "safety_stop" if stopped else failure,
                "step": 170250,
            }
        )
        + "\n"
    )

    def unexpected_train(*args):
        pytest.fail("Should not relaunch a stopped or incompatible run")

    monkeypatch.setattr(runner, "run_script", unexpected_train)
    with pytest.raises(RuntimeError, match=expected):
        runner.ensure_training("cut", source, selection, 172000, 2000)
    assert (run / "metrics.jsonl").is_file()
    assert not (root / ".interrupted").exists()


def test_live_extension_retry_and_rotation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    live = importlib.import_module("live_pruning")
    root = tmp_path / "campaign"
    monkeypatch.setattr(live, "ROOT", root)
    monkeypatch.setattr(live, "check_resources", lambda _: None)

    def endpoint(run, step):
        path = run / "ckpt" / str(step)
        path.mkdir(parents=True, exist_ok=True)
        (run / "metrics.jsonl").write_text(
            json.dumps({"step": step, "compression": 20})
        )
        return path

    monkeypatch.setattr(live, "FIRST", tmp_path / "first")
    monkeypatch.setattr(live, "CONTROL", tmp_path / "control")
    monkeypatch.setattr(live, "complete_checkpoint", endpoint)
    (tmp_path / "fresh.pt").touch()
    monkeypatch.setattr(live, "ensure_gradient", lambda *args: tmp_path / "fresh.pt")
    monkeypatch.setattr(
        live, "run_script", lambda script, cmd, parent, grad, out, *args: out.touch()
    )
    monkeypatch.setattr(
        live,
        "train",
        lambda name, parent, selection, end, steps: endpoint(root / name, end),
    )
    monkeypatch.setattr(live, "passed", lambda pair, end: "_1_cut" in str(pair[0]))
    live.main()
    state = json.loads((root / "accepted.json").read_text())
    assert all(Path(p).exists() for p in state["pair"])
    assert (tmp_path / "first/ckpt/168000").exists()
    assert not (root / "live01_c001_0_ext_cut/ckpt").exists()
    assert (
        json.loads((root / "live01_c001_1/settings.json").read_text())["budget"]
        == 0.005
    )


def test_live_restart_resumes_retry_with_separate_control(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    live = importlib.import_module("live_pruning")
    root = tmp_path / "campaign"
    root.mkdir()
    monkeypatch.setattr(live, "ROOT", root)
    monkeypatch.setattr(live, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(live, "check_resources", lambda _: None)
    (root / "settings.json").write_text('{"budget": 0.01, "images": 100000}')
    (root / "accepted.json").write_text(
        json.dumps(
            {
                "cycle": 2,
                "step": 170000,
                "pair": [str(tmp_path / "cut"), str(tmp_path / "control")],
            }
        )
    )
    work = root / "live01_c003_1"
    work.mkdir()
    first_attempt = root / "live01_c003_0"
    first_attempt.mkdir()
    (first_attempt / "settings.json").write_text('{"budget": 0.01, "images": 100000}')
    (work / "settings.json").write_text('{"budget": 0.01, "images": 400000}')
    (work / "selection.json").touch()
    (work / "grads").mkdir()
    (work / "grads/fresh.pt").touch()
    monkeypatch.setattr(live, "ensure_gradient", lambda *args: work / "grads/fresh.pt")
    names = []

    def train(name, source, selection, end, steps):
        names.append(name)
        run = root / name
        checkpoint = run / "ckpt" / str(end)
        checkpoint.mkdir(parents=True)
        (run / "metrics.jsonl").write_text(json.dumps({"step": end, "compression": 20}))
        return checkpoint

    monkeypatch.setattr(live, "train", train)
    monkeypatch.setattr(live, "passed", lambda pair, end: True)
    live.main()
    assert names == ["live01_c003_1_cut", "live01_c003_1_control"]
    assert json.loads((root / "accepted.json").read_text())["cycle"] == 3


def test_live_second_retry_reuses_full_gradient(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    live = importlib.import_module("live_pruning")
    root = tmp_path / "campaign"
    root.mkdir()
    monkeypatch.setattr(live, "ROOT", root)
    monkeypatch.setattr(live, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(live, "check_resources", lambda _: None)
    (root / "settings.json").write_text('{"budget": 0.01, "images": 100000}')
    (root / "accepted.json").write_text(
        json.dumps(
            {
                "cycle": 2,
                "step": 170000,
                "pair": [str(tmp_path / "cut"), str(tmp_path / "control")],
            }
        )
    )
    for attempt, images in ((0, 100000), (1, 400000)):
        work = root / f"live01_c003_{attempt}"
        work.mkdir()
        (work / "settings.json").write_text(
            json.dumps({"budget": 0.01, "images": images})
        )
    gradient = root / "live01_c003_1/grads/fresh.pt"
    gradient.parent.mkdir()
    gradient.touch()
    (root / "live01_c003_1/selection.json").touch()
    selections = []
    monkeypatch.setattr(live, "ensure_gradient", lambda *args: gradient)
    monkeypatch.setattr(
        live,
        "run_script",
        lambda script, cmd, source, grad, out, *args: (
            selections.append((str(grad), args)),
            out.touch(),
        ),
    )

    def train(name, source, selection, end, steps):
        run = root / name
        checkpoint = run / "ckpt" / str(end)
        checkpoint.mkdir(parents=True, exist_ok=True)
        (run / "metrics.jsonl").write_text(json.dumps({"step": end, "compression": 20}))
        return checkpoint

    monkeypatch.setattr(live, "train", train)
    monkeypatch.setattr(live, "passed", lambda pair, end: "_2_cut" in str(pair[0]))
    live.main()
    assert len(selections) == 1
    assert selections[0][0] == str(gradient)
    assert (
        json.loads((root / "live01_c003_2/settings.json").read_text())["budget"]
        == 0.005
    )
