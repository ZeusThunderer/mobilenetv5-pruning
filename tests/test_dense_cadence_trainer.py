"""Trainer and checkpoint boundaries for ten cuts in a 1,750-update qualification window."""

import importlib
import json
import math
import sys
from contextlib import closing
from pathlib import Path

import pytest
import torch

from sparsify.pruning import reconstruction
from sparsify.train import checkpoint
from sparsify.train.checkpoint_format import (
    EXPIRED_COLLECTOR,
    expired_collector_receipt,
)
from sparsify.train.config import to_dict
from sparsify.train.hooks import stage2_mask_shortfall, standard_hooks
from sparsify.train.log import Logger
from sparsify.train.recovery import RecoveryGate

from . import test_train

ROOT = Path(__file__).resolve().parents[1]
START = 170000
stage2_live_opening = test_train.stage2_live_opening


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    runner = importlib.import_module("pruning_campaign")
    trainer = importlib.import_module("train")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(trainer, "configure_cuda_training", lambda: None)
    source = tmp_path / "source" / "ckpt" / "step_00170000"
    source.mkdir(parents=True)
    (source / "meta.json").write_text(json.dumps({"step": START}))
    cut = {"method": "curvature", "risk_cap": .001, "sha256": "test", "pack": "pack.pt", "budget_carry": True,
           "minimize_signed_spend": True, "signed_spend_margin": .004, "activation_residual": True, "live_activation_residual": True,
           "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12, "repair_recent_defrost": True, "retire_expired_collector": True,
           "layer_prefix": "blocks.3.", "exclude_groups": ["stem", "classifier"], "enable_stage2_live": True, "calibrated_allocation": True,
           "live_stage2_max_count": 7721, "stage2_live_offsets": [102, 204]}
    opts = {"gate": RecoveryGate(1750, .69, .835, 2250, stop_infeasible=True, continue_feasible_window=True),
            "moving_cadence": 10, "moving_budget": .05, "adaptive_cut_target": 48263, "moving_defrost_ratio": .30,
            "bounded_cadence": (102, 69, 11), "lr": 1.9e-6, "linear_tail_lr": (START + 1000, 1.9e-6),
            "bounded_minimum_net": 331084, "recovery_weight_average_every": 250, "moving_recovery_average_offset": 1000,
            "deterministic_recovery_holdout": True, "deterministic_recovery_holdout_start": START + 1250}

    def transfer(script, flag, config, *args):
        monkeypatch.setattr(sys, "argv", [script, flag, str(ROOT / config), *map(str, args)])
        trainer.main()

    def ready(cfg):
        raise InterruptedError(cfg)

    monkeypatch.setattr(trainer, "build_state", ready)
    monkeypatch.setattr(runner, "run_script", transfer)

    def run(extra=None, **options):
        with pytest.raises(InterruptedError) as result:
            runner.ensure_training("dense", source, None, START + 2250, 2250,
                                   bounded_cut={**cut, **(extra or {})}, **{**opts, **options})
        return result.value.args[0]

    return run, runner


@pytest.mark.parametrize("slots,ratio", [(1, .30), (2, .30), (3, .25)])
def test_dense_cadence_from_campaign_to_train(launch, slots, ratio):
    run, runner = launch
    offsets = [102, 204, 306][:slots]
    targets = [48263 + i for i in range(10)]
    options = {"stage2_live_offsets": offsets, "stage2_early_mask_guard": slots > 1, "cadence_targets": targets,
               "calibrate_stage2_costs": True, "cadence_repair": True}
    cfg = run(options, moving_defrost_ratio=ratio)
    assert cfg.prune.cadence_targets == targets and cfg.prune.stage2_live_offsets == offsets
    assert cfg.prune.calibrate_stage2_costs is True and cfg.train.cadence_repair is True
    assert (cfg.prune.every, cfg.prune.until_offset, cfg.prune.live_stage2_max_count) == (102, 918, 7721)
    assert (cfg.defrost.every, cfg.defrost.offset, cfg.defrost.protect_ticks, cfg.defrost.ratio) == (102, 69, 11, ratio)
    assert cfg.train.collect_until_step == START + 987 and cfg.defrost.until_offset == 987
    assert cfg.train.moving_recovery_average_start == START + 1000
    assert cfg.train.deterministic_recovery_holdout_start == START + 1250
    assert cfg.train.recovery.min_steps == 1750
    with pytest.raises(runner.TrainingInputsError, match="cadence_targets"):
        run({**options, "cadence_targets": [48263] * 10}, moving_defrost_ratio=ratio)
    with pytest.raises(runner.TrainingInputsError, match="calibrate_stage2_costs"):
        run({**options, "calibrate_stage2_costs": False}, moving_defrost_ratio=ratio)
    with pytest.raises(runner.TrainingInputsError, match="cadence_repair"):
        run({**options, "cadence_repair": False}, moving_defrost_ratio=ratio)


@pytest.mark.parametrize("extra,options", [
    ({"cadence_targets": [48263] * 9}, {}), ({"cadence_targets": [9] * 10}, {}),
    ({"cadence_targets": [48263] * 9 + [True]}, {}), ({"stage2_live_offsets": [102, 306]}, {}),
    ({"stage2_live_offsets": [132, 264]}, {}), ({"live_stage2_max_count": None}, {}), ({"live_stage2_max_count": 7722}, {}),
    ({"cadence_repair": True}, {"deterministic_recovery_holdout_start": START + 1500}),
    ({}, {"moving_defrost_ratio": .20}), ({}, {"bounded_cadence": (102, 69, 8)}),
    ({}, {"bounded_cadence": (132, 69, 11)}), ({}, {"moving_cadence": 8}),
])
def test_dense_cadence_rejects_unregistered_variants(launch, extra, options):
    run, _ = launch
    with pytest.raises(ValueError):
        run(extra, **options)


def test_ten_live_slots_replay_cuts_returns_and_retire_collector(stage2_live_opening, tmp_path, monkeypatch):
    trainer, build, pack = stage2_live_opening
    targets = [1, 6, 7, 8, 9, 6, 7, 8, 9, 10]
    stage3, stage2 = "blocks.3.weight", "blocks.2.linear.weight"
    pack["stage2_layer_costs"] = {name: .5 for name in pack["stage2_live_layout"]}
    pack["stats"]["neg_n"] = 0

    def arm():
        state = build(True)
        p, d, t = state.cfg.prune, state.cfg.defrost, state.cfg.train
        state.cfg.init.ckpt = "source/ckpt/step_00170000"
        vars(p).update(every=102, until_offset=918, live_stage2_cut_fraction=.18, max_layer_cut_fraction=.12,
                       calibrated_allocation=True, calibrate_stage2_costs=True, bounded_pack="pack.pt", bounded_digest="test",
                       stage2_live_offsets=[102, 204, 306], live_stage2_max_count=1, fresh_window=True,
                       adaptive_cut_target=1, cadence_targets=targets.copy(), bounded_risk_cap=.001, budget_neg=0.)
        vars(d).update(every=102, offset=69, until_offset=987, repair_recent=True, ratio=.3, protect_ticks=11)
        vars(t).update(collect_until_step=START + 987, retire_expired_collector=True,
                       bounded_minimum_net=sum(n - round(.3 * n) for n in targets),
                       moving_recovery_average_start=START + 1000)
        state.defroster.protect_ticks, state.defroster.ratio = 11, .3
        state.pruner.budget_neg = 0.
        return state

    def select(state, layout, target, risk_cap, **ranking):
        index = (state.step - START) // 102
        assert target == targets[index]
        live = index <= 3
        assert (stage2 in layout) == live
        if live:
            assert ranking["layer_costs"][stage2] == .5
        edits = {}
        for item in state.prunables:
            if item.name == stage3:
                ids = torch.arange(12 * index, 12 * index + target - int(live))
            elif item.name == stage2 and live:
                ids = torch.tensor([index])
            else:
                continue
            values = item.param.detach().flatten()[ids]
            edits[item.name] = {"index": ids, "value": values, "wdw": torch.full_like(values, .00005)}
        return edits, {"cut_target": target, "pos_n": target, "neg_n": 0, "stage2_count": int(live), "live_stage2_cut_fraction": .18,
                       "stage2_limit": 1, "pos_sum": math.fsum(ed["wdw"].double().sum().item() for ed in edits.values())}

    monkeypatch.setattr(reconstruction, "select_edits", select)
    monkeypatch.setattr(reconstruction, "layer_cut_limit_matches", lambda row, frac, target, edits: row["cut_target"] == target)
    run = tmp_path / "moving"
    run.mkdir()
    state = arm()
    state.step = START
    (run / "config.json").write_text(json.dumps(to_dict(state.cfg)))
    trainer.apply_bounded_opening(state, pack, "test", resume=False)
    trainer.stage_bounded_defrost(state, pack["edits"])
    with closing(Logger(tmp_path / "log", tensorboard=False)) as logger:
        hooks = standard_hooks(state, logger, run, start=START)
        for offset in range(1, 989):
            state.step = START + offset
            for event in hooks:
                if event.due(state.step) and event.name in {"prune", "defrost", "bounded_net"}:
                    if event.name == "prune":
                        state.collector.steps = 102
                    if event.name == "defrost":
                        state.collector.steps = 69
                        for g in state.collector.grads:
                            g.fill_(-.001)
                    event.fn(state)
            if offset % 102 in (0, 68, 69, 101) or offset == 988:
                saved = checkpoint.save(state, run)
                assert (saved / "collector.pt").exists() == (offset <= 987)
                resumed = arm()
                checkpoint.load(resumed, saved)
                trainer.apply_bounded_opening(resumed, pack, "test", resume=True)
                state = resumed
    meta = json.loads((saved / "meta.json").read_text())
    assert meta[EXPIRED_COLLECTOR]["cut_steps"] == [START + i * 102 for i in range(10)]
    assert [row["cut_target"] for row in state.pruner.history] == targets
    assert [row["restored"] for row in state.defroster.history] == [round(.3 * t) for t in targets]
    assert state.halt.n_pruned() == sum(t - round(.3 * t) for t in targets)
    state.cfg.prune.cadence_targets[-1] += 1
    assert expired_collector_receipt(to_dict(state.cfg), meta) is None
    with pytest.raises(ValueError, match="ten-cut"):
        trainer.apply_bounded_opening(state, pack, "test", resume=True)


def test_early_mask_bound_compares_all_earlier_stage2_slots():
    cuts = [{"step": i * 102, "stage2_count": n, "pos_n": 100} for i, n in enumerate((0, 15, 17, 18))]
    returns = [{"step": i * 102 + 69, "recent_cut_step": i * 102, "restored": 30, "stage2_restored": n}
               for i, n in enumerate((0, 6, 6, 6))]
    assert stage2_mask_shortfall(cuts, returns, 0, [102, 204, 306]) == {
        "step": 375, "kind": "stage2_mask_shortfall", "maximum_stage2_mask_net": 32, "minimum_stage2_mask_net": 33,
    }
