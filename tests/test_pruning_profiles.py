import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from sparsify.data.seeding import EpochSampler
from sparsify.train import checkpoint, hooks
from sparsify.train.config import load
from sparsify.train.log import Logger
from sparsify.train.recovery import COMPLETE_STEP, RECOVERY_DECISION, RecoveryGate
from sparsify.train.state import build_state, lr_lambda


def test_lr_switch_is_anchored_to_optimizer_step_and_survives_scheduler_reload():
    options = SimpleNamespace(
        schedule="step_recovery", lr=1.5e-5, recovery_lr=7.5e-6, recovery_switch_step=1250,
    )

    def build():
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(()))], lr=options.lr)
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(options))

    optimizer, scheduler = build()
    for _ in range(1249):
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1.5e-5)
    reloaded, resumed = build()
    reloaded.load_state_dict(optimizer.state_dict())
    resumed.load_state_dict(scheduler.state_dict())
    reloaded.step()
    resumed.step()
    assert resumed.last_epoch == 1250
    assert reloaded.param_groups[0]["lr"] == pytest.approx(7.5e-6)


def test_moving_recovery_recipe_and_fixed_prefix_gate_through_trainer_resume(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    campaign = importlib.import_module("pruning_campaign")
    trainer = importlib.import_module("train")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")

    class Images:
        def __getitem__(self, key):
            return torch.tensor([0.5, 1.0]), key[1] % 2

    class UnusedHoldout:
        def batches(self, *_):
            return ()

    def sample_loader(*_):
        sampler = EpochSampler(8, 0)
        return DataLoader(Images(), batch_size=1, sampler=sampler), sampler

    state = None

    def cpu_state(cfg):
        nonlocal state
        cfg.device, cfg.model.compile = "cpu", False
        model = nn.Sequential()
        model.add_module("classifier", nn.Linear(2, 2))
        state = build_state(cfg, model, num_classes=2)
        state.gpu_train = lambda x, y: (x, y)
        return state

    start = 10
    source_cfg = load(root / "configs/restart_control.yaml")
    source_state = cpu_state(source_cfg)
    source_state.step = source_state.scheduler.last_epoch = start
    with torch.no_grad():
        source_state.model.classifier.weight.copy_(torch.tensor([[0.05, 0.025], [-0.025, -0.05]]))
        source_state.model.classifier.bias.zero_()
    source = checkpoint.save(source_state, tmp_path / "accepted")
    monkeypatch.setattr(trainer, "build_state", cpu_state)
    monkeypatch.setattr(trainer, "train_loader", sample_loader)
    monkeypatch.setattr(trainer, "paths", lambda *_: [tmp_path])
    monkeypatch.setattr(trainer, "MemmapImages", lambda *_args, **_kwargs: UnusedHoldout())
    monkeypatch.setattr(trainer, "Logger", lambda folder: Logger(folder, tensorboard=False))
    monkeypatch.setattr(hooks, "evaluate", lambda *_: {
        "top1": 0.84, "top5": 0.96, "loss": 0.68 if state.step >= start + 1250 else 0.695,
    })

    actual_train = trainer.train
    launches = []

    def launch(script, _, config, *args):
        assert script == "scripts/train.py"
        launches.append(args)
        with monkeypatch.context() as child:
            child.setattr(sys, "argv", ["train", "--config", str(root / config), *map(str, args)])
            if "run=fixed_prefix" in args and "--resume" not in args:
                def interrupted(state, loader, sampler, _end, *args, **kwargs):
                    actual_train(state, loader, sampler, start + 1500, *args, **kwargs)

                child.setattr(trainer, "train", interrupted)
            trainer.main()

    monkeypatch.setattr(campaign, "run_script", launch)
    gate = RecoveryGate(1750, 0.69, 0.835, 1250, trend_offset=2000)
    end = start + 3250
    moving = campaign.ensure_training(
        "moving", source, None, end, 3250, moving_budget=0.0125,
        gate=gate, lr=1.5e-5, step_lr=(start + 1250, 7.5e-6), checkpoint_offset=1250,
    )
    assert len(launches) == 1
    assert moving.name == f"step_{start + 1750:08d}"
    moving_run = campaign.RUNS / "moving"
    metrics = [json.loads(line) for line in (moving_run / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] - start for row in metrics if row["kind"] == "prune"] == [250, 500, 750, 1000]
    assert [row["step"] - start for row in metrics if row["kind"] == "defrost"] == [375, 625, 875, 1125]
    rates = {row["step"]: row["lr"] for row in metrics if row["kind"] == "train"}
    assert rates[1250] == pytest.approx(1.5e-5)
    assert rates[1300] == pytest.approx(7.5e-6)
    prefix_step = start + 1250
    prefix_source = checkpoint.exists(moving_run, prefix_step)
    prefix_optimizer = torch.load(prefix_source / "optimizer.pt", weights_only=True)
    assert prefix_optimizer["param_groups"][0]["lr"] == pytest.approx(7.5e-6)
    saved_collector = torch.load(prefix_source / "collector.pt", weights_only=True)["steps"]
    assert saved_collector > 0
    assert torch.load(moving / "collector.pt", weights_only=True)["steps"] == saved_collector

    moving_holdout = campaign.holdout(moving_run)
    prefix = {"start": start, "holdout": [moving_holdout[step] for step in range(start, prefix_step + 1, 250)]}
    fixed_args = ("fixed_prefix", prefix_source, None, end, end - prefix_step)
    fixed_options = {"gate": gate, "recovery_prefix": prefix, "lr": 1.5e-5, "step_lr": (prefix_step, 7.5e-6)}
    with pytest.raises(RuntimeError, match="Training exited before a recovery checkpoint"):
        campaign.ensure_training(*fixed_args, **fixed_options)
    fixed_run = campaign.RUNS / "fixed_prefix"
    intermediate = checkpoint.exists(fixed_run, start + 1500)
    history = json.loads((intermediate / "meta.json").read_text())["tracker"]["recovery_holdout"]
    assert [row["step"] for row in history] == [start + offset for offset in (500, 750, 1000, 1250, 1500)]

    resumed = campaign.ensure_training(*fixed_args, **fixed_options)
    assert "--resume" in launches[-1]
    assert resumed.name == moving.name
    tracker = json.loads((resumed / "meta.json").read_text())["tracker"]
    assert tracker[COMPLETE_STEP] == start + 1750
    assert tracker[RECOVERY_DECISION] == {"offset": -250, "status": "passed", "censored": False}
    fixed_metrics = [json.loads(line) for line in (fixed_run / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in fixed_metrics if row["kind"] == "holdout"] == [start + 1500, start + 1750]
    assert not any(row["kind"] in {"prune", "defrost"} for row in fixed_metrics)
    prefix_mask, = torch.load(prefix_source / "halt.pt", weights_only=True)["masks"]
    resumed_mask, = torch.load(resumed / "halt.pt", weights_only=True)["masks"]
    assert prefix_mask.any() and torch.equal(prefix_mask, resumed_mask)
    assert campaign.ensure_training(*fixed_args, **fixed_options) == resumed
    assert len(launches) == 3
