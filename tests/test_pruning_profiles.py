import hashlib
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


@pytest.mark.parametrize("mode", ["early", "extend", "resume_tail", "ready_early", "ready_late", "ready_resume"])
@pytest.mark.parametrize("stage", [173000, 173500])
def test_staged_moving_recovery_only_extends_when_the_window_is_open(tmp_path, monkeypatch, mode, stage):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    fast = importlib.import_module("fast_pruning")
    monkeypatch.setattr(fast, "RUNS", tmp_path)
    start, end = 170000, 174000
    run = tmp_path / "cut"
    run.mkdir()
    parent = tmp_path / "parent" / f"step_{start:08d}"
    rows = [{"step": step, "loss": .63, "top1": .839} for step in range(172500, end + 1, 250)]
    initial_rows = [row for row in rows if row["step"] <= stage]
    values = {"max_loss": .69, "min_top1": .835, "recovery_profile": "early", "training_lr": 1.5e-5,
              "extension_lr": 7.5e-6, "cut_cadence": 15, "adaptive_cut_target": 42240, "negative_budget": 0.,
              "bounded_cut": {"method": "curvature"}, "recovery_weight_average_every": 250,
              "moving_recovery_average_offset": 2250, "registered_recovery_stage": stage,
              "recovery_ceiling_updates": 4000, "stop_infeasible_recovery": True, "paired_holdout": initial_rows}
    calls = []

    def complete(step, passed):
        path = run / "ckpt" / f"step_{step:08d}"
        path.mkdir(parents=True, exist_ok=True)
        tracker = {RECOVERY_DECISION: {"status": "passed"}} if passed else {}
        fast.record(path / "meta.json", {"step": step, "tracker": tracker})
        observations = [{"kind": "holdout", "step": s, "loss": .631, "top1": .837} for s in range(step - 500, step + 1, 250)]
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, observations)) + "\n")
        return path

    def training(name, root, source, selection, step, steps, *, training_options, **_):
        assert (name, root, source, selection, step, steps) == ("cut", tmp_path, parent, None, start, 4000)
        gate = training_options["gate"]
        assert gate.min_steps == 3000 and gate.trend_offset + gate.max_steps == 4000
        if mode.startswith("ready_"):
            assert "staged_endpoint" not in training_options and "stop_at_stage" not in training_options
            assert gate.paired_holdout == rows
            calls.append("continuous")
            return complete(start + 3000 if mode == "ready_early" else end, passed=True)
        assert training_options["staged_endpoint"] == stage
        initial = training_options["stop_at_stage"]
        assert gate.paired_holdout == (initial_rows if initial else rows)
        calls.append("initial" if initial else "tail")
        step = start + 3000 if mode == "early" else stage if initial else end
        return complete(step, passed=mode == "early" or not initial)

    def extend_reference(*, existing_only=False):
        if existing_only:
            calls.append("lookup")
            return rows if mode.startswith("ready_") else None
        calls.append("extend")
        return rows

    if mode == "resume_tail":
        complete(stage, passed=False)
        fast.record(run / "config.json", {"train": {"staged_endpoint": stage, "recovery": {"paired_holdout": rows}}})
    if mode == "ready_resume":
        complete(stage - 250, passed=False)
        fast.record(run / "config.json", {"train": {"recovery": {"paired_holdout": rows}}})
    monkeypatch.setattr(fast, "train", training)

    selected, step, output, reason = fast.recover_in_process("cut", tmp_path, parent, start, values, .002,
                                                           {}, extend_reference=extend_reference)
    assert step == (start + 3000 if mode in ("early", "ready_early") else end)
    assert (selected, output, reason) == (run / "ckpt" / f"step_{step:08d}", run, "extension_accepted")
    assert calls == {
        "early": ["lookup", "initial"], "extend": ["lookup", "initial", "extend", "tail"],
        "resume_tail": ["extend", "tail"], "ready_early": ["lookup", "continuous"],
        "ready_late": ["lookup", "continuous"], "ready_resume": ["lookup", "continuous"],
    }[mode]


@pytest.mark.parametrize(
    ("challenger_factor", "challenger_loss", "control_loss", "winner"),
    [(1.30, 0.684, 0.681, True), (1.30, 0.688, 0.681, False),
     (1.15, 0.684, 0.681, False), (1.30, 0.691, 0.690, False)],
)
def test_defrost_study_requires_throughput_and_paired_quality(
    tmp_path, monkeypatch, challenger_factor, challenger_loss, control_loss, winner,
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    study = importlib.import_module("pruning_profile_study")
    monkeypatch.setattr(study, "RUNS", tmp_path)
    start, end = 10_000, 12_000
    parent = tmp_path / "accepted" / f"step_{start:08d}"
    state = {"cycle": 4, "checkpoint": str(parent), "step": start, "compression": 1.1, "budget": 0.002}
    values = {
        "budget": 0.002, "prunable_weights": 100_000, "recovery_profile": "baseline",
        "cut_cadence": 8, "max_loss": 0.69, "min_top1": 0.835,
        "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
    }
    compute = SimpleNamespace(remaining_seconds=20_000)
    compute.checkpoint = lambda: compute.remaining_seconds
    calls = []

    def metrics(name, loss, factor):
        run = tmp_path / name
        run.mkdir()
        rows = [{"step": start, "kind": "init", "t": 0}]
        rows += [
            {"step": step, "kind": "holdout", "loss": loss, "top1": 0.84, "t": 10}
            for step in (end - 500, end - 250, end)
        ]
        rows.append({"step": end, "kind": "sparsity", "compression": factor})
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
        compute.remaining_seconds -= 1_000
        return run

    def recover(name, root, anchor, step, config, budget, horizon, **_):
        assert root == tmp_path and anchor == parent and step == start
        assert config["cut_cadence"] == 8 and budget == values["budget"]
        ratio = config["defrost_ratio"]
        calls.append(ratio)
        loss, factor = (0.685, 1.20) if ratio == 0.5 else (challenger_loss, challenger_factor)
        run = metrics(name, loss, factor)
        chosen = run / "ckpt" / f"step_{end:08d}" if loss <= 0.69 else None
        return chosen, end, run, "base_accepted" if chosen else "integrated_ceiling"

    def control(name, root, anchor, selection, step, steps, **_):
        assert root == tmp_path and anchor == parent and selection is None and step + steps == end
        calls.append("control")
        metrics(name, control_loss, state["compression"])

    monkeypatch.setattr(study, "recover_in_process", recover)
    monkeypatch.setattr(study, "train", control)
    result = study.study(tmp_path, state, values, compute, defrost=True)
    assert bool(result["winner"]) == winner
    assert result["candidates"][0]["defrost_ratio"] == 0.5
    assert calls == ([0.5, 0.35, "control"] if challenger_factor == 1.30 and challenger_loss <= 0.69
                     else [0.5, 0.35])
    assert study.study(tmp_path, state, values, compute, defrost=True) == result
    assert len(calls) == (3 if challenger_factor == 1.30 and challenger_loss <= 0.69 else 2)


@pytest.mark.parametrize("qualified", [False, True])
@pytest.mark.parametrize(("rms_passed", "fill_passed"), [(False, False), (True, False), (True, True)])
def test_campaign_reuses_passed_study_branch_and_carries_only_qualified_recipe(
    tmp_path, monkeypatch, qualified, rms_passed, fill_passed,
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    fast = importlib.import_module("fast_pruning")
    study = importlib.import_module("pruning_profile_study")
    root = tmp_path / "production"
    root.mkdir()
    monkeypatch.setattr(fast, "RUNS", root)
    source = root / "fast_c004_a0" / "ckpt" / "step_00010000"
    source.mkdir(parents=True)
    ratio = 0.35 if qualified else 0.5
    state = {"cycle": 4, "step": 10000, "initial": str(source), "checkpoint": str(source),
             "budget": 0.002, "compression": 1.1}
    fast.record(root / "accepted.json", state)
    fast.record(root / "settings.json", {
        "mode": "moving", "budget": 0.002, "recovery_profile": "baseline", "cut_cadence": 8,
        "defrost_comparison": True, "adam_rms_comparison": True, "adam_rms_backfill_comparison": True,
        "adaptive_recovery": True, "dynamic_recovery": {"max_steps": 1750},
        "training_lr": 1.5e-5, "extension_lr": 7.5e-6, "max_loss": 0.69, "min_top1": 0.835,
        "prunable_weights": 100_000,
    })

    def endpoint(name, start, factor):
        end = start + 2000
        run = root / name
        chosen = run / "ckpt" / f"step_{end:08d}"
        chosen.mkdir(parents=True)
        fast.record(chosen / "meta.json", {
            "step": end, "tracker": {RECOVERY_DECISION: {"status": "passed", "offset": 0, "censored": False}},
        })
        for file in ("model", "optimizer", "scheduler", "collector", "halt"):
            (chosen / f"{file}.pt").touch()
        rows = [{"step": step, "kind": "holdout", "loss": 0.686, "top1": 0.84}
                for step in (end - 500, end - 250, end)]
        rows.append({"step": end, "kind": "sparsity", "compression": factor})
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
        return chosen, end, run

    chosen, end, _ = endpoint(f"fast_defrost_c004_{round(100 * ratio)}", state["step"], 1.2)
    arm = {"checkpoint": str(chosen), "step": end, "defrost_ratio": ratio, "cut_cadence": 8,
           "budget": state["budget"], "profile": "baseline"}
    monkeypatch.setattr(study, "study", lambda _, _state, values, *_args, **_kwargs: {
        "parent": str(source), "candidates": [arm], "winner": arm if qualified else None,
        "recipe": study.defrost_recipe(values),
    })
    launched = []
    backfill_caps = []

    def recover(name, root, parent, step, values, budget, horizon, **_):
        launched.append((name, parent, values.get("defrost_ratio", 0.5), values.get("max_rms_wdw"), budget))
        backfill_caps.append(values.get("rms_backfill_cap"))
        result = endpoint(name, step, (1.3, 1.5, 1.7)[len(launched) - 1])
        if "max_rms_wdw" in values:
            with (result[2] / "metrics.jsonl").open("a") as f:
                for tick in range(8):
                    row = {"kind": "prune", "step": step + (1 + tick) * 132, "pos_sum": budget / 4,
                           "pos_thr": None, "max_rms_wdw": values["max_rms_wdw"]}
                    f.write(json.dumps(row) + "\n")
        return *result, "base_accepted"

    def compare(root, work, parent, values, compute, incumbent, budget, used, ceiling, *, backfill):
        assert incumbent.parents[1].name == ("fast_c007_a0" if backfill else "fast_c006_a0") and used > 0
        if not backfill:
            assert parent["checkpoint"] == str(chosen)
        kind = "adam_rms_backfill" if backfill else "adam_rms"
        (work / f"{kind}_trial").mkdir()
        name = "fast_rms_fill_c007" if backfill else "fast_rms_c006"
        cp, end, _ = endpoint(name, parent["step"], 1.6 if backfill else 1.4)
        decision = {"passed": fill_passed if backfill else rms_passed,
                    "incumbent": str(incumbent), "recipe": study.rms_recipe(values),
                    "candidate": {"step": end, "checkpoint": str(cp), "run": name}, "budget": budget if backfill else 4 * budget,
                    "max_rms_wdw": study.RMS_WDW_CAP, "planned_steps": ceiling}
        if backfill:
            decision["rms_backfill_cap"] = study.RMS_BACKFILL_CAP
        (root / "recovery_profile_study").mkdir(exist_ok=True)
        fast.record(root / "recovery_profile_study" / f"{kind}.json", decision)
        return decision

    monkeypatch.setattr(fast, "recover_in_process", recover)
    monkeypatch.setattr(study, "compare_rms_cut", compare)
    remaining = iter(range(36000, 35000, -1))
    compute = SimpleNamespace(limit_seconds=36000, checkpoint=lambda: next(remaining))
    fast.campaign(source, root, 8, compute=compute)
    comparison = json.loads((root / "cycle_005/accepted.json").read_text())
    assert comparison["reason"] == "defrost_study_accepted"
    assert comparison["checkpoint"] == str(chosen)
    assert launched[0] == ("fast_c006_a0", chosen, ratio, None, 0.002)
    sixth = json.loads((root / "cycle_006/accepted.json").read_text())
    assert (sixth["reason"] == "adam_rms_study_accepted") is rms_passed
    assert launched[1] == ("fast_c007_a0", Path(sixth["checkpoint"]), ratio,
                           study.RMS_WDW_CAP if rms_passed else None, 0.008 if rms_passed else 0.002)
    assert backfill_caps == [None, None, study.RMS_BACKFILL_CAP if fill_passed else None]


def test_fixed_mask_lr_rise_uses_the_absolute_shared_step():
    from sparsify.train.state import lr_lambda

    options = SimpleNamespace(
        schedule="fixed_mask_recovery", lr=7.5e-6, recovery_lr=3e-5, recovery_switch_step=1007750,
    )
    schedule = lr_lambda(options)
    assert schedule(1007749) == 1.
    assert schedule(1007750) == schedule(1008000) == 4.
    options.schedule = "step_recovery"
    with pytest.raises(ValueError, match="lower LR"):
        lr_lambda(options)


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
    source_state.collector.steps = 42
    with torch.no_grad():
        source_state.model.classifier.weight.copy_(torch.tensor([[0.05, 0.025], [-0.025, -0.05]]))
        source_state.model.classifier.bias.zero_()
        for grad in source_state.collector.grads:
            grad.fill_(0.1)
    source = checkpoint.save(source_state, tmp_path / "accepted")
    torch_load = torch.load
    collector_loads = []

    def track_load(path, *args, **kwargs):
        if Path(path).name == "collector.pt":
            collector_loads.append(Path(path).resolve())
        return torch_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", track_load)
    monkeypatch.setattr(trainer, "build_state", cpu_state)
    monkeypatch.setattr(trainer, "train_loader", sample_loader)
    monkeypatch.setattr(trainer, "paths", lambda *_: [tmp_path])
    holdout_drop_cache = []

    def memmap(_root, split, _size, _crop, *, drop_cache):
        assert split == "holdout"
        holdout_drop_cache.append(drop_cache)
        return UnusedHoldout()

    monkeypatch.setattr(trainer, "MemmapImages", memmap)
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
            if "--resume" not in args and ("run=fixed_prefix" in args or "run=adaptive_cut" in args):
                stop = start + (1500 if "run=fixed_prefix" in args else 500)
                def interrupted(state, loader, sampler, _end, *args, **kwargs):
                    actual_train(state, loader, sampler, stop, *args, **kwargs)

                child.setattr(trainer, "train", interrupted)
            trainer.main()

    monkeypatch.setattr(campaign, "run_script", launch)
    gate = RecoveryGate(1750, 0.69, 0.835, 1250, trend_offset=2000)
    end = start + 3250
    moving = campaign.ensure_training(
        "moving", source, None, end, 3250, moving_budget=0.0125,
        gate=gate, lr=1.5e-5, step_lr=(start + 1250, 7.5e-6), checkpoint_offset=1250,
        moving_defrost_ratio=0.35, max_rms_wdw=0.5, rms_backfill_cap=0.8,
    )
    assert len(launches) == 1
    assert holdout_drop_cache == [False]
    assert source / "collector.pt" not in collector_loads
    assert moving.name == f"step_{start + 1750:08d}"
    moving_run = campaign.RUNS / "moving"
    assert json.loads((moving_run / "config.json").read_text())["defrost"]["ratio"] == 0.35
    metrics = [json.loads(line) for line in (moving_run / "metrics.jsonl").read_text().splitlines()]
    cuts = [row for row in metrics if row["kind"] == "prune"]
    assert [row["step"] - start for row in cuts] == [250, 500, 750, 1000]
    assert cuts[0]["collector_steps"] == 250
    assert all(row["max_rms_wdw"] == 0.5 and row["rms_backfill_cap"] == 0.8 for row in cuts)
    with pytest.raises(RuntimeError, match="prune.rms_backfill_cap"):
        campaign.ensure_training("moving", source, None, end, 3250, moving_budget=0.0125, gate=gate,
                                 lr=1.5e-5, step_lr=(start + 1250, 7.5e-6), checkpoint_offset=1250,
                                 moving_defrost_ratio=0.35, max_rms_wdw=0.5)
    with pytest.raises(RuntimeError, match="prune.max_rms_wdw"):
        campaign.ensure_training("moving", source, None, end, 3250, moving_budget=0.0125, gate=gate,
                                 lr=1.5e-5, step_lr=(start + 1250, 7.5e-6), checkpoint_offset=1250,
                                 moving_defrost_ratio=0.35)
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
    collector_loads.clear()

    moving_holdout = campaign.holdout(moving_run)
    prefix = {"start": start, "holdout": [moving_holdout[step] for step in range(start, prefix_step + 1, 250)]}
    fixed_args = ("fixed_prefix", prefix_source, None, end, end - prefix_step)
    fixed_options = {"gate": gate, "recovery_prefix": prefix, "lr": 1.5e-5, "step_lr": (prefix_step, 7.5e-6),
                     "grad_accum_steps": 2}
    with pytest.raises(RuntimeError, match="Training exited before a recovery checkpoint"):
        campaign.ensure_training(*fixed_args, **fixed_options)
    assert prefix_source / "collector.pt" in collector_loads
    fixed_run = campaign.RUNS / "fixed_prefix"
    assert json.loads((fixed_run / "config.json").read_text())["train"]["grad_accum_steps"] == 2
    with pytest.raises(RuntimeError, match="train.grad_accum_steps"):
        campaign.ensure_training(*fixed_args, **{**fixed_options, "grad_accum_steps": 1})
    intermediate = checkpoint.exists(fixed_run, start + 1500)
    history = json.loads((intermediate / "meta.json").read_text())["tracker"]["recovery_holdout"]
    assert [row["step"] for row in history] == [start + offset for offset in (500, 750, 1000, 1250, 1500)]

    resumed = campaign.ensure_training(*fixed_args, **fixed_options)
    assert "--resume" in launches[-1]
    assert intermediate / "collector.pt" in collector_loads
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
    adaptive_args = ("adaptive_cut", source, None, end, 3250)
    adaptive_recipe = {"moving_budget": .006, "gate": gate, "lr": 1.5e-5, "step_lr": (start + 1250, 7.5e-6),
                       "adaptive_cut_target": 2, "moving_negative_budget": .0005, "moving_cadence": 8,
                       "moving_defrost_ratio": .35, "checkpoint_offset": 500}
    with pytest.raises(RuntimeError, match="Training exited before a recovery checkpoint"):
        campaign.ensure_training(*adaptive_args, **adaptive_recipe)
    partial = checkpoint.exists(campaign.RUNS / "adaptive_cut", start + 500)
    adaptive = campaign.ensure_training(*adaptive_args, **adaptive_recipe)
    assert partial / "collector.pt" in collector_loads and "--resume" in launches[-1]
    assert adaptive.is_dir()
    rows = [json.loads(line) for line in (campaign.RUNS / "adaptive_cut/metrics.jsonl").read_text().splitlines()]
    cuts = [row for row in rows if row["kind"] == "prune"]
    assert [r["step"] - start for r in cuts] == list(range(132, 1057, 132))
    assert all(r["collector_steps"] == 132 and r["cut_target"] == 2 and r["budget_neg"] == .0005 for r in cuts)
    with pytest.raises(RuntimeError, match="prune.adaptive_cut_target"):
        campaign.ensure_training(*adaptive_args, **{**adaptive_recipe, "adaptive_cut_target": 3})


def test_frozen_first_cut_and_pending_return_survive_trainer_restarts(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    monkeypatch.chdir(tmp_path)
    campaign = importlib.import_module("pruning_campaign")
    trainer = importlib.import_module("train")
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")

    class Images:
        def __getitem__(self, _):
            return torch.tensor([0.5, 1.0]), 0

    def loader(*_):
        sampler = EpochSampler(8, 0)
        return DataLoader(Images(), batch_size=1, sampler=sampler), sampler

    def cpu_state(cfg):
        cfg.device, cfg.model.compile = "cpu", False
        model = nn.Sequential()
        model.add_module("classifier", nn.Linear(2, 2))
        state = build_state(cfg, model, num_classes=2)
        state.gpu_train = lambda x, y: (x, y)
        return state

    monkeypatch.setattr(trainer, "build_state", cpu_state)
    monkeypatch.setattr(trainer, "train_loader", loader)
    monkeypatch.setattr(trainer, "paths", lambda *_: [tmp_path])
    monkeypatch.setattr(trainer, "Logger", lambda folder: Logger(folder, tensorboard=False))

    start, steps = 10, 36
    parent = cpu_state(load(root / "configs/restart_control.yaml"))
    parent.step = parent.scheduler.last_epoch = start
    with torch.no_grad():
        parent.model.classifier.weight.copy_(torch.tensor([[.05, .025], [-.025, -.05]]))
        parent.model.classifier.bias.zero_()
    source = checkpoint.save(parent, tmp_path / "accepted")
    name = parent.prunables[0].name
    indices = torch.tensor([0, 3])
    selection = tmp_path / "calibration.pt"
    torch.save({
        "source": str(source), "target": 2, "budget": .05, "risk_cap": .01,
        "block": True, "curvature": True, "layout": {name: torch.eye(64)[None]},
        "edits": {name: {"index": indices, "value": parent.prunables[0].param.detach().flatten()[indices],
                         "wdw": torch.full((2,), .0078125)}},
        "stats": {"pos_n": 2, "cut_target": 2, "pos_sum": .015625, "neg_n": 0},
    }, selection)
    digest = hashlib.sha256(selection.read_bytes()).hexdigest()
    options = [
        f"train.steps={steps}", "train.ckpt_every=0", "train.save_on_error=false", "train.eval_at_start=false",
        "train.max_holdout_loss=null", "train.min_holdout_top1=null",
        "data.eval_splits=[]", "prune.every=64", "prune.until_offset=0", "prune.budget_pos=.05",
        "prune.adaptive_cut_target=2", "prune.bounded_risk_cap=.01", "prune.bounded_method=curvature",
        f"prune.bounded_pack={selection}", f"prune.bounded_digest={digest}", "defrost.every=64",
        "defrost.offset=33", "defrost.until_offset=33", "defrost.repair_recent=true",
    ]
    train = trainer.train

    def invoke(run, resume=(), stop_at=None):
        def limit(state, images, sampler, end, *args, **kwargs):
            if stop_at == start:
                raise InterruptedError("after the first cut and before a checkpoint")
            train(state, images, sampler, end if stop_at is None else stop_at, *args, **kwargs)

        with monkeypatch.context() as child:
            child.setattr(trainer, "train", limit)
            child.setattr(sys, "argv", ["train", "--config", str(root / "configs/prune_moving.yaml"),
                                       "--init", str(source), *map(str, resume), "--set", f"run={run}", *options])
            trainer.main()

    invoke("continuous")
    run = campaign.RUNS / "interrupted"
    for _ in range(2):
        with pytest.raises(InterruptedError, match="before a checkpoint"):
            invoke(run.name, stop_at=start)
        assert campaign.prepare_training(run, start, start + steps) == (None, ())
    assert len(list((campaign.RUNS / ".interrupted").iterdir())) == 2

    invoke(run.name, stop_at=start + 1)
    for stop_at in (start + 2, None):
        finished, resume = campaign.prepare_training(run, start, start + steps)
        assert finished is None and resume
        invoke(run.name, resume, stop_at=stop_at)

    events = [json.loads(row) for row in (run / "metrics.jsonl").read_text().splitlines()]
    assert [(row["step"], row["first_mask_sha256"], row["pos_n"]) for row in events if row["kind"] == "prune"] == [
        (start, digest, 2),
    ]
    assert [(row["step"], row["restored"]) for row in events if row["kind"] == "defrost"] == [(start + 33, 1)]
    expected = campaign.complete_checkpoint(campaign.RUNS / "continuous", start + steps)
    resumed = campaign.complete_checkpoint(run, start + steps)
    for file in ("model.pt", "halt.pt"):
        a = torch.load(expected / file, weights_only=True)
        b = torch.load(resumed / file, weights_only=True)
        if file == "halt.pt":
            a, b = dict(enumerate(a["masks"])), dict(enumerate(b["masks"]))
        assert a.keys() == b.keys() and all(torch.equal(a[key], b[key]) for key in a)


@pytest.mark.parametrize(("factor", "loss", "control_loss", "expect_control", "passed"), [
    (1.30, 0.684, 0.682, True, True),
    (1.30, 0.688, 0.681, True, False),
    (1.11, 0.684, 0.682, False, False),
    (1.30, 0.691, 0.682, False, False),
])
@pytest.mark.parametrize("backfill", [False, True])
def test_rms_challenger_reuses_incumbent_and_requires_speed_and_paired_quality(
    tmp_path, monkeypatch, factor, loss, control_loss, expect_control, passed, backfill,
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    study = importlib.import_module("pruning_profile_study")
    fast = importlib.import_module("fast_pruning")
    monkeypatch.setattr(study, "RUNS", tmp_path)
    root = tmp_path
    work = root / "cycle_010"
    work.mkdir()
    start, end = 10_000, 12_000
    def endpoint(name, ratio, ce):
        run = root / name
        cp = run / "ckpt" / f"step_{end:08d}"
        cp.mkdir(parents=True)
        fast.record(cp / "meta.json", {"step": end})
        for part in ("model", "optimizer", "collector", "halt", "scheduler"):
            (cp / f"{part}.pt").touch()
        rows = [{"kind": "holdout", "step": s, "loss": ce, "top1": 0.84}
                for s in range(end - 500, end + 1, 250)]
        rows.append({"kind": "sparsity", "step": end, "compression": ratio})
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return cp, run

    incumbent, _ = endpoint("incumbent", 1.15, 0.686)
    state = {"cycle": 9, "step": start, "compression": 1.1, "checkpoint": str(root / f"step_{start:08d}")}
    values = {"recovery_profile": "baseline", "cut_cadence": 8, "defrost_ratio": 0.35,
              "training_lr": 1.5e-5, "extension_lr": 7.5e-6, "max_loss": 0.69, "min_top1": 0.835,
              "prunable_weights": 100_000}
    if backfill:
        values["max_rms_wdw"] = 5e-7
    compute = SimpleNamespace(remaining_seconds=20_000, limit_seconds=100_000)
    compute.checkpoint = lambda: compute.remaining_seconds
    calls = []
    def challenger(name, root, parent, step, recipe, budget, horizon, **kwargs):
        assert str(parent) == state["checkpoint"] and step == start
        assert recipe["max_rms_wdw"] == 5e-7 and recipe["defrost_ratio"] == 0.35
        assert recipe.get("rms_backfill_cap") == (3e-6 if backfill else None)
        assert budget == pytest.approx(0.003 if backfill else 0.012)
        calls.append("challenger")
        cp, run = endpoint(name, factor, loss)
        compute.remaining_seconds -= 1000
        return cp if loss <= 0.69 else None, end, run, "base_accepted" if loss <= 0.69 else "integrated_ceiling"

    def control(name, root, parent, selection, step, steps, **kwargs):
        assert str(parent) == state["checkpoint"] and selection is None and step + steps == end
        calls.append("control")
        compute.remaining_seconds -= 1000
        return endpoint(name, state["compression"], control_loss)[0]

    monkeypatch.setattr(study, "recover_in_process", challenger)
    monkeypatch.setattr(study, "train", control)
    args = (root, work, state, values, compute, incumbent, 0.003, 1000, 1250)
    result = study.compare_rms_cut(*args, backfill=backfill)
    assert result["passed"] is passed
    assert result["charged_seconds"] == (2000 if expect_control else 1000)
    assert calls == (["challenger", "control"] if expect_control else ["challenger"])
    assert study.compare_rms_cut(*args, backfill=backfill) == result
    assert len(calls) == (2 if expect_control else 1)
