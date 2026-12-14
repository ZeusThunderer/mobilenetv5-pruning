"""Final controller training, quota, replay, rollback, and publication boundaries."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from sparsify.pruning.cadence_repair import _near_miss
from sparsify.pruning.curvature_selection import ranked_signed_prefix
from sparsify.pruning.stage2_costs import MSFA_LAYERS
from sparsify.train.checkpoint_format import FINAL_OFFSETS, dense_schedule
from sparsify.train.config import to_dict
from sparsify.train.hooks import stage2_mask_shortfall

from . import test_dense_cadence_trainer

launch = test_dense_cadence_trainer.launch


@pytest.fixture
def final(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_final")


def parent(final):
    return {"cycle": 430, "checkpoint": "root", "step": 170000, "live_weights": 112536713, "initial": "dense",
            "accepted_at": 1, "holdout": {"top1": .835, "loss": .64},
            "deadline_policy": {"progressive": {"final_v1": True, "work": final.WORK, "windows": [],
                                                "stage": {"cuts": 10}}}}


def plan(final):
    return {"cycle": 431, "deadline": final.DEADLINE, "registration_sha256": "test", "length": 4,
            "changed": False, "targets": None, "parent": "root", "clock": {"remaining_seconds": 20000}}


@pytest.mark.parametrize("fallback", [None, 48263, 42895])
def test_final_training_cli(final, launch, monkeypatch, tmp_path, fallback):
    p = final.p
    invoke, runner = launch
    state = parent(final)
    stage = final.cutting_stage(state["step"], fallback=fallback)
    recipe = final.arm_plan(plan(final), state, "primary1", stage, False)
    monkeypatch.setattr(p, "control_source_holdout", lambda *args: state["holdout"])
    cut = {key: recipe.get(key) for key in ("live_stage2_max_count", "stage2_live_offsets", "live_stage2_cut_fraction",
                                            "stage2_early_mask_guard")}
    if not fallback:
        cut.update(live_msfa_cut_fraction=.05, cadence_repair=True, calibrate_stage2_costs=True)
    opts = p.training_options(stage, recipe, cut=cut)
    opts["checkpoint_every"] = p.checkpoint_interval(recipe, stage, "", moving=True)
    cfg = invoke(opts.pop("bounded_cut"), max_recovery_loss=.72, **opts)
    result = tmp_path / "verified"
    result.mkdir()
    (result / "config.json").write_text(json.dumps(to_dict(cfg)))
    name = p.arm_name(tmp_path, recipe, "candidate_0", moving=True)
    inputs = p.arm_inputs(recipe, stage, name, moving=True)
    inputs["init.ckpt"] = cfg.init.ckpt
    runner.validate_training_inputs(result, inputs)
    assert cfg.train.min_holdout_top1 == .812 and cfg.train.recovery.min_top1 == .813
    assert cfg.train.collect_until_step == stage.return_steps[-1]
    if not fallback:
        assert stage.nominal_net == 405410
        assert dense_schedule(vars(cfg.prune), vars(cfg.defrost))["stage2_live_offsets"] == list(FINAL_OFFSETS)
        assert cfg.prune.live_msfa_cut_fraction == .05
        assert dense_schedule({**vars(cfg.prune), "live_stage2_max_count": 7721}, vars(cfg.defrost)) is None
        assert dense_schedule({**vars(cfg.prune), "stage2_live_offsets": [102]}, vars(cfg.defrost)) is None
    else:
        assert cfg.prune.live_stage2_max_count == 7721
        assert not hasattr(cfg.prune, "live_msfa_cut_fraction")


def test_final_two_disjoint_quotas_and_tied_prefix_cost():
    score = torch.full((36,), 1e-5)
    rank = torch.arange(36).float()
    a, b = rank < 9, (rank >= 9) & (rank < 18)
    args = {"minimize_signed_spend": True, "use_carried_slack": True, "layer_quota": ([3] * 12, 2),
            "stage2_quota": (a, 4), "msfa_quota": (b, 1), "budget_window": (2, .001)}
    stats = {}
    selected = ranked_signed_prefix(score, rank, 12, .05, stats=stats, **args)
    assert len(selected) == 12 and a[selected].sum() == 4 and b[selected].sum() == 1
    assert max(torch.bincount(selected // 3)) == 2
    assert stats["pos_min_target_spend"] == pytest.approx(12e-5)
    assert stats["pos_larger_minimum_spend"] == pytest.approx(15e-5)
    for mask in (a, rank == 16):
        with pytest.raises(ValueError, match="disjoint"):
            ranked_signed_prefix(score, rank, 12, .05, stats={}, **{**args, "msfa_quota": (mask, 1)})


def test_mask_net_is_aggregate_and_msfa_is_capped(final):
    stage = final.cutting_stage(0)
    recipe = final.arm_plan(plan(final), parent(final), "primary1", stage, True)
    layers = sorted(MSFA_LAYERS)
    cuts, returns = [], []
    for i, step in enumerate(stage.cut_steps):
        cuts.append({"kind": "prune", "step": step, "stage2_count": 100 if i else 0, "pos_n": 57916,
                     "layer_removed": {layers[0]: 2000, layers[1]: 895} if i else {},
                     "msfa_count": 2895, "msfa_limit": 2895, "collector_steps": 102})
        returns.append({"kind": "defrost", "step": step + 69, "recent_cut_step": step, "restored": 17375,
                        "stage2_restored": 96 if i else 0, "msfa_restored": 895 if i else 0})
    assert stage2_mask_shortfall(cuts, returns, 0, FINAL_OFFSETS) is None
    assert final.verify_extended_ledger(recipe, stage, cuts, returns) == 18000
    returns[-1]["stage2_restored"] += 36
    assert stage2_mask_shortfall(cuts, returns, 0, FINAL_OFFSETS)["minimum_stage2_mask_net"] == 1
    cuts[-1]["layer_removed"][layers[1]] += 1
    with pytest.raises(ValueError, match="MSFA"):
        final.verify_extended_ledger(recipe, stage, cuts, returns)


def test_repair_and_rollout_boundaries(final):
    for score in [.812, .8129]:
        assert _near_miss({"top1": score, "loss": .68}, True)
        assert not _near_miss({"top1": score, "loss": .68})
    for score in [.8119, .813, .834]:
        assert not _near_miss({"top1": score, "loss": .68}, True)
    state = parent(final)
    assert final.schedule(state, 30000)["length"] == 4
    assert final.schedule(state, 3000)["length"] == 1
    state["deadline_policy"]["progressive"]["next_targets"] = [57916] + [67000] * 9
    assert final.schedule(state, 30000)["length"] == 1
    assert not final.launch_authorized(Path("."), state, {}, {"reason": final.OLD_STOP}, final.DEADLINE - 1)


def result(final, recipe):
    stage = final.p.stage_from_record(recipe["stage"])
    defer = recipe["defer_control"]
    window = [{"step": n, "loss": .65, "top1": .827, "evaluator": final.p.DETERMINISTIC_HOLDOUT} for n in stage.window]
    name = final.p.arm_name(None, recipe, "candidate_0", moving=True)
    return {"plan_sha256": final.recipe_digest(recipe), "passed": True, "stage": recipe["stage"],
            "stage2_net": 5, "stage2_mask_net": 5, "stage2_scope_ok": True, "endpoint": stage.end,
            "net": stage.nominal_net, "mask_net": stage.nominal_net,
            "paired": [] if defer else [{"ce_gap": .004, "top1_gap": -.002, "passed": True}] * 3,
            "control": {"deferred": True, "passed": False} if defer else {"checkpoint": "control"},
            "provisional": defer, "candidate": {"passed": True, "endpoint": stage.end, "window": window,
                                                "run": name, "checkpoint": f"{name}/ckpt/step_{stage.end:08d}"}}


@pytest.mark.parametrize("rejections,expected", [
    (set(), ["primary1", "primary2", "primary3", "primary4"]),
    ({"primary4"}, ["reserve"]),
    ({"primary2"}, ["primary1", "reserve"]),
    ({"primary3", "reserve"}, ["light"]),
    ({"primary3", "reserve", "light"}, []),
])
def test_block_resume_rollback_and_recovery(final, tmp_path, monkeypatch, rejections, expected):
    state, block = parent(final), plan(final)
    directory = tmp_path / "cycle_431" / final.WORK
    directory.mkdir(parents=True)
    compute = NS(deadline=final.DEADLINE, remaining_seconds=20000, checkpoint=lambda: 20000)
    monkeypatch.setattr(final, "block_plan", lambda *args: block)
    def source_holdout(recipe, stage):
        if recipe["source"] in ("root", "fixed"):
            return state["holdout"]
        return {"step": stage.start, "loss": .65, "top1": .827, "evaluator": final.p.DETERMINISTIC_HOLDOUT}

    monkeypatch.setattr(final.p, "control_source_holdout", source_holdout)
    monkeypatch.setattr(final.p, "reclaim_superseded_branch_files", lambda *args: None)
    monkeypatch.setattr(final, "committed_before", lambda *args, **kwargs: True)
    monkeypatch.setattr(final, "group_progress", lambda *args: {"stage2": 5, "msfa": 0})
    monkeypatch.setattr(final, "recovery_source", lambda *args: {**state, "step": state["step"] + 750, "checkpoint": "fixed"})
    calls = []

    def attempt(root, work, recipe, source, stage, *args):
        label = recipe["work"].removeprefix("final_v1_")
        calls.append((label, source["checkpoint"]))
        row = result(final, recipe)
        if label in rejections:
            row["passed"] = False
        final.p.record(work / "progressive_attempt_0.json", row)
        return row

    monkeypatch.setattr(final.p, "run_attempt", attempt)
    monkeypatch.setattr(final, "publish", lambda *args: args[-1]["progressive"])

    def run():
        return final.run_block(tmp_path, directory.parent, directory, state, {}, compute)

    if not expected:
        with pytest.raises(final.p.QualityStop):
            run()
        with pytest.raises(final.p.QualityStop):
            run()
        assert len(calls) == 5
        return
    proof = run()
    assert [r["label"] for r in proof["chain"]] == expected
    assert proof["best"]["strict"] == "root" and proof["best"]["two_pp"] == proof["best"]["three_pp"]
    length = len(calls)
    assert run()["chain"] == proof["chain"] and len(calls) == length
    if expected == ["reserve"]:
        assert calls[-1] == ("reserve", "root")
    if expected == ["light"]:
        assert calls[-1] == ("light", "fixed")


def test_deferred_pair_cannot_certify_itself(final):
    state = parent(final)
    arm = final.arm_plan(plan(final), state, "primary1", final.cutting_stage(state["step"]), True)
    row = result(final, arm)
    assert final.verify_success(arm, state, row)["live_weights"] == state["live_weights"] - 405410
    with pytest.raises(ValueError):
        final.verify_success(arm, state, {**row, "provisional": False})
    with pytest.raises(ValueError, match="immediate"):
        final.p.verify_decision(None, {**arm, "defer_control": False}, state, None, {}, row["control"])
