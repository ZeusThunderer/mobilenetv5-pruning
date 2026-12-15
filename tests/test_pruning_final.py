"""Final controller training, quota, replay, rollback, and publication boundaries."""

import hashlib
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
            "parent_sha256": final.recipe_digest(parent(final)),
            "changed": False, "targets": None, "parent": "root", "clock": {"remaining_seconds": 20000}}


@pytest.mark.parametrize("fallback", [None, 48263, 42895, 34316])
def test_final_training_cli(final, launch, monkeypatch, tmp_path, fallback):
    p = final.p
    invoke, runner = launch
    state = parent(final)
    stage = final.cutting_stage(state["step"], fallback=fallback)
    if fallback == 34316:
        stage = p.BudgetStage(state["step"], 8, fallback, final.PILOT_LR, final.PILOT_LR)
        recipe = final.arm_plan({**plan(final), "seed": 1}, state, "fit1_1", stage, False)
    else:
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
    assert cfg.train.bounded_minimum_net == stage.minimum_net and cfg.seed == recipe["training_seed"]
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


@pytest.mark.parametrize("offset", [1750, 2000, 2250])
def test_final_matched_control_cli(final, launch, monkeypatch, tmp_path, offset):
    p = final.p
    _, runner = launch
    state = parent(final)
    state["checkpoint"] = str(tmp_path / "source/ckpt/step_00170000")
    stage = final.cutting_stage(state["step"])
    recipe = final.arm_plan(plan(final), state, "primary1", stage, False)
    monkeypatch.setattr(p, "control_source_holdout", lambda *args: state["holdout"])
    end = stage.start + offset
    limit = p.recovery_ceiling(stage, recipe)
    opts = p.training_options(stage, recipe, cut=None, control_end=end)
    opts["checkpoint_every"] = p.checkpoint_interval(recipe, stage, "", moving=False)
    if end < limit:
        opts.pop("checkpoint_every")
        opts.update(staged_endpoint=end, stop_at_stage=True)
    with pytest.raises(InterruptedError) as raised:
        runner.ensure_training("reference", Path(state["checkpoint"]), None, limit, limit - stage.start,
                               lr=stage.lr, max_recovery_loss=.72, **opts)
    cfg = raised.value.args[0]
    saved = tmp_path / "verified"
    saved.mkdir()
    (saved / "config.json").write_text(json.dumps(to_dict(cfg)))
    inputs = p.arm_inputs(recipe, stage, "reference", moving=False, endpoint=end)
    runner.validate_training_inputs(saved, inputs)
    assert cfg.train.min_holdout_top1 == .812 and cfg.train.deterministic_recovery_holdout_start == end - 500
    assert not cfg.collector.enabled and not cfg.prune.enabled


def test_final_recovery_training_cli(final, launch, tmp_path, monkeypatch):
    _, runner = launch
    state = parent(final)
    state["checkpoint"] = str(tmp_path / "source/ckpt/step_00170000")

    def run(work, block, label, train, name, root, source, selection, start, steps, **kwargs):
        assert steps == 750
        runner.ensure_training(name, source, selection, start + steps, steps, lr=kwargs["lr"],
                               max_recovery_loss=.72, **kwargs["training_options"])

    monkeypatch.setattr(final.p, "timed_phase", lambda *args: None)
    monkeypatch.setattr(final.p, "activity", run)
    with pytest.raises(ValueError, match="Missing fixed-mask recovery receipt"):
        final.recovery_source(tmp_path, plan(final), state, tmp_path, None)
    with pytest.raises(InterruptedError) as raised:
        final.recovery_source(tmp_path, plan(final), state, tmp_path, object())
    cfg = raised.value.args[0]
    assert cfg.train.min_holdout_top1 == .812 and cfg.train.deterministic_recovery_holdout_start == state["step"] + 250
    assert cfg.train.fixed_recovery_average_start == state["step"]
    assert not cfg.collector.enabled and not cfg.prune.enabled


def test_status_counts_only_published_work_and_omits_rolled_back_tip(final, tmp_path):
    bounded = importlib.import_module("pruning_bounded")
    state = {**parent(final), "accepted_at": 3600, "compression": 2.63}
    rollback = tmp_path / "bounded_pruning/rollback"
    rollback.mkdir(parents=True)
    bounded.record(rollback / "accepted.json", state)
    bounded.record(tmp_path / "accepted.json", state)
    bounded.record(tmp_path / "status.json", {"state": "running", "deadline": 14400})
    bounded.record(tmp_path / "settings.json", {"prunable_weights": final.TOTAL, "progressive_pruning": {"version": 5}})
    work = tmp_path / "cycle_431/final_v1"
    work.mkdir(parents=True)
    arm = {"work": "final_v1_primary2", "parent": "first", "live_weights": state["live_weights"] - 405410}
    tip = {"checkpoint": "first", "live_weights": arm["live_weights"], "holdout": {"top1": .828}}
    bounded.record(work / "active.json", arm)
    bounded.record(work / "provisional.json", {"parent": state["checkpoint"], "tip": tip,
                   "chain": [{"net": 405410, "provisional": True}]})
    now = bounded.campaign_status(tmp_path, 7200)
    assert now["provisional"] == {"trajectories": 1, "net_removed": 405410, "holdout": {"top1": .828}}
    assert now["last_hour_net"] == 0 and now["live_weights"] == state["live_weights"]
    frozen = bounded.campaign_status(tmp_path, 14400)
    assert "provisional" not in frozen and "final_arm" not in frozen
    bounded.record(work / "active.json", {**arm, "work": "final_v1_reserve", "parent": state["checkpoint"]})
    assert "provisional" not in bounded.campaign_status(tmp_path, 7200)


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
        final.p.record(work / "progressive_candidate_0.json", row["candidate"])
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


def test_refit_keeps_quality_and_legacy_evidence_separate(final):
    p = final.p
    state = parent(final)
    legacy = final.cutting_stage(state["step"], fallback=final.LIGHT)
    stage = p.BudgetStage(**final.asdict(legacy))
    assert legacy.minimum_net == 235412 and stage.minimum_net == 204184
    assert p.stage_from_record(final.asdict(stage)) == stage
    with pytest.raises(ValueError):
        p.stage_from_record({**final.asdict(stage), "minimum_fill_percent": 30})
    recipe = final.arm_plan({**plan(final), "seed": 1}, state, "fit1_0", stage, False)
    row = result(final, recipe)
    for maximum in (235378, 233917):
        row.update(net=maximum, mask_net=maximum)
        assert final.verify_success(recipe, state, row)["live_weights"] == state["live_weights"] - maximum
    for key in ("net", "mask_net"):
        with pytest.raises(ValueError):
            final.verify_success(recipe, state, {**row, key: stage.minimum_net - 1})
    row["paired"][1]["ce_gap"] = .0051
    with pytest.raises(ValueError):
        final.verify_success(recipe, state, row)


def test_frozen_opening_capacity_rejection_precedes_training_and_survives_rotation(final, tmp_path, monkeypatch):
    p = final.p
    state = parent(final)
    block = {**plan(final), "seed": 3, "eight_cut_target": 27452}
    stage = p.BudgetStage(state["step"], 8, 27452, final.PILOT_LR, final.PILOT_LR)
    directory = tmp_path / "cycle_431" / final.WORK
    work = directory.parent / "final_v1_fit4_0"
    pack = work / "calibration_0/calibration.pt"
    pack.parent.mkdir(parents=True)
    pack.write_bytes(b"frozen")
    cut = {"pack": str(pack), "sha256": hashlib.sha256(pack.read_bytes()).hexdigest()}
    opening = {"pos_target": 27452, "pos_available": 25592, "pos_n": 25331, "neg_n": 0,
               "pos_rms_ceiling": 3.2e-5, "pos_min_target_spend": None, "pos_sum": .04999844,
               "signed_spend_margin": p.SIGNED_MARGIN, "budget_pos": .05}
    p.record(pack.with_suffix(".json"), {"initial_cut": opening})
    monkeypatch.setattr(p, "calibration", lambda *args, **kwargs: cut)
    monkeypatch.setattr(p, "control_source_holdout", lambda *args: state["holdout"])
    monkeypatch.setattr(p, "reclaim_superseded_branch_files", lambda *args: None)
    monkeypatch.setattr(p, "measure_arm", lambda *args, **kwargs: pytest.fail("No trainer should start"))
    directory.mkdir()
    args = (tmp_path, directory, block, state, "fit4_0", stage, False)
    compute = NS(remaining_seconds=20000)
    pack.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        final.arm_result(*args, compute)
    assert not (work / "sealed.json").exists()
    pack.write_bytes(b"frozen")
    recipe, row, receipt = final.arm_result(*args, compute)
    assert not row["passed"] and row["control"] == p.SKIPPED_CONTROL
    assert row["candidate"]["opening_shortfall"]["available"] == 25592
    assert final.smaller_target(stage, row) == 21961
    final.retire_arm(tmp_path, work, recipe, row, keep_candidate=False)
    assert not pack.exists()
    assert final.arm_result(*args, None) == (recipe, row, receipt)
    p.record(pack.with_suffix(".json"), {"initial_cut": {**opening, "pos_available": 25600}})
    with pytest.raises(ValueError, match="archived opening"):
        final.arm_result(*args, None)
    for edit in ({"pos_available": 27452}, {"pos_sum": .05001}, {"pos_min_target_spend": .01},
                 {"neg_n": 1}, {"pos_rms_ceiling": .001}):
        with pytest.raises(ValueError):
            p.opening_pool_shortfall(stage, {"initial_cut": {**opening, **edit}})
    # A full pool with a smaller affordable prefix still has a verifiable minimum.
    assert p.opening_pool_shortfall(stage, {"initial_cut": {**opening, "pos_available": 30000,
                                                           "pos_min_target_spend": .061}}) is None


@pytest.mark.parametrize("failures,expected", [
    ({}, ["fit1_0", "fit2_0", "fit3_0", "fit4_0"]),
    ({"fit4_0": "signed"}, ["fit1_0", "fit2_0", "fit3_0", "fit4_1"]),
    ({"fit2_0": "signed", "fit2_1": "signed", "fit2_2": "signed"}, ["fit1_3"]),
    ({"fit1_0": "absolute", "fit1_1": "absolute"}, ["fit1_2"]),
    ({"fit1_0": "control"}, ["fit1_1"]),
    ({f"fit1_{i}": "signed" for i in range(10)}, ["fit1_10"]),
])
def test_refit_retry_registration_and_replay(final, tmp_path, monkeypatch, failures, expected):
    p = final.p
    state = parent(final)
    directory = tmp_path / "cycle_431" / final.WORK
    directory.mkdir(parents=True)
    original = {**plan(final), "seed": 1, "eight_cut_target": final.LIGHT}
    compute = NS(deadline=final.DEADLINE, remaining_seconds=20000, checkpoint=lambda: 20000)
    monkeypatch.setattr(final, "block_plan", lambda *args: original)
    monkeypatch.setattr(final, "committed_before", lambda *args, **kwargs: True)
    monkeypatch.setattr(final, "publish", lambda *args: args[-1]["progressive"])
    monkeypatch.setattr(p, "reclaim_superseded_branch_files", lambda *args: None)
    monkeypatch.setattr(p, "control_source_holdout", lambda *args: parents[args[0]["source"]]["holdout"])
    parents = {"root": state}
    calls = {}

    def recover(root, block, state, work, compute, *, label, seed):
        path = root / f"fast_c431_final_v1_{label}" / "ckpt" / "step_00170750"
        parents[str(path)] = {**state, "step": state["step"] + 750, "checkpoint": str(path)}
        return final.frozen(work / f"{label}.json", parents[str(path)])

    def run(root, work, recipe, source, stage, *args):
        label = recipe["work"].removeprefix("final_v1_")
        assert label not in calls
        assert final.MIN_TARGET <= stage.target <= final.RESERVE
        calls[label] = recipe
        row = result(final, recipe)
        if reason := failures.get(label):
            row["passed"] = False
            row["candidate"]["passed"] = reason == "control"
            row["control"] = {"passed": False}
            if reason == "signed":
                row["candidate"]["signed_shortfall"] = {"kind": "bounded_net_shortfall",
                                                        "maximum_net": stage.minimum_net - 1}
        else:
            local = final.local_state(source, row)
            parents[local["checkpoint"]] = local
        p.record(work / "progressive_candidate_0.json", row["candidate"])
        p.record(work / "progressive_attempt_0.json", row)
        return row

    monkeypatch.setattr(final, "recovery_source", recover)
    monkeypatch.setattr(p, "run_attempt", run)
    proof = final.run_block(tmp_path, directory.parent, directory, state, {}, compute)
    assert [item["label"] for item in proof["chain"]] == expected
    assert proof["refit"]["seed"] == 1 + len(failures)
    assert not calls[expected[-1]]["defer_control"]
    if "fit4_0" in failures:
        assert calls["fit4_1"]["source"] == calls["fit4_0"]["source"]
        assert calls["fit4_1"]["stage"]["target"] == 34316
    if failures.get("fit1_0") == "control":
        assert calls["fit1_1"]["stage"]["target"] == final.LIGHT
    if failures.get("fit1_0") == "absolute":
        assert proof["recovery"] == parents[calls["fit1_2"]["source"]]
        assert proof["recovery"]["step"] == 170750
    block = final.refit_plan(directory, original, None)
    chain, recipe, row, source, recovery = final.refit_series(directory, state, block, None)
    assert chain == proof["chain"] and recovery == proof["recovery"]
    assert final.schedule({"deadline_policy": {"progressive": proof}}, 30000)["length"] == 4
    terminal = directory.parent / recipe["work"]
    key = p.comparison_control_key(recipe, p.stage_from_record(recipe["stage"]), row["endpoint"])
    p.record(terminal / f"progressive_control_{key}.json", row["control"])
    p.record(tmp_path / "settings.json", {})
    monkeypatch.setattr(p, "verify_decision", lambda *args: {**row, "control": args[-1]})
    tip = final.local_state(source, row)
    pending = {**tip, "cycle": 431, "accepted_at": proof["measured_at"] + 1,
               "deadline_policy": {"progressive": proof}, "reason": "final_v1_paired_block",
               "net_removed": state["live_weights"] - tip["live_weights"],
               "recovery_horizon": {"recipe": {"min_top1": .813, "max_loss": .69}}}
    assert p.verify_pending(directory.parent, state, pending, final.DEADLINE)
    p.record(terminal / "progressive_candidate_0.json", {"passed": False})
    with pytest.raises(ValueError, match="archived"):
        p.verify_pending(directory.parent, state, pending, final.DEADLINE)


def test_deferred_pair_cannot_certify_itself(final):
    state = parent(final)
    arm = final.arm_plan(plan(final), state, "primary1", final.cutting_stage(state["step"]), True)
    row = result(final, arm)
    assert final.verify_success(arm, state, row)["live_weights"] == state["live_weights"] - 405410
    with pytest.raises(ValueError):
        final.verify_success(arm, state, {**row, "provisional": False})
    with pytest.raises(ValueError, match="immediate"):
        final.p.verify_decision(None, {**arm, "defer_control": False}, state, None, {}, row["control"])


def test_quality_limits_do_not_carry_over_from_legacy_final(final):
    stage = final.cutting_stage(10000)
    recipe = final.arm_plan(plan(final), parent(final), "primary1", stage, False)
    gate = final.p.progressive_gate(stage, recipe)
    window = {step: {"top1": .813, "loss": .675} for step in stage.window}
    assert gate.decision(window, stage.start, stage.end, 250)["status"] == "passed"
    window[stage.end]["top1"] = .8129
    assert gate.decision(window, stage.start, stage.end, 250)["status"] != "passed"
    window[stage.end].update(top1=.813, loss=.701)
    assert gate.decision(window, stage.start, stage.end, 250)["status"] != "passed"


def test_measured_budget_promotion_and_block_rate(final, monkeypatch, tmp_path):
    stage = final.cutting_stage(10000)
    block = plan(final)
    state = parent(final)
    recipe = final.arm_plan(block, state, "primary4", stage, False)
    row = result(final, recipe)
    row["paired"] = [{"ce_gap": .002, "top1_gap": -.001, "passed": True}] * 3
    row["candidate"]["checkpoint"] = str(tmp_path / "ckpt" / "step_00011750")
    (tmp_path / "metrics.jsonl").write_text("")
    monkeypatch.setattr(final, "adaptive_targets", lambda *a, **k: [57916] + [92666] * 9)
    chain = [final.point(f"primary{i}", row, {}, 1500 * i) for i in range(1, 5)]
    assert final.next_targets(stage, row, block, chain) == [57916] + [69499] * 9
    row["paired"][1]["ce_gap"] = .00251
    assert final.next_targets(stage, row, block, chain) is None
    live = state["live_weights"] - 4 * stage.nominal_net
    n, anchor, windows = final.pace_windows(state, chain, 9601, live)
    assert n == 4 and len(windows) == 1 and anchor["live_weights"] == live
    assert windows[0]["calendar_per_hour"] == pytest.approx(4 * stage.nominal_net * 3600 / 9600)


def test_sustained_speed_uses_two_whole_windows_after_pilot(final):
    state = parent(final)
    state["accepted_at"] = 36001
    prev = state["deadline_policy"]["progressive"]
    prev.update(trajectories=1, window_anchor={"cycle": 0, "accepted_at": 1, "live_weights": state["live_weights"] + 405410})
    for i, elapsed in enumerate((6400, 10800)):
        live = state["live_weights"] - 4 * 405410
        start = state["accepted_at"]
        chain = [{"net": 405410, "finished_at": start + 1200 * j} for j in range(1, 5)]
        n, anchor, windows = final.pace_windows(state, chain, start + elapsed, live)
        assert n == anchor["cycle"] == 5 + 4 * i and len(windows) == i + 1
        assert (windows[-1]["first"], windows[-1]["last"]) == (n - 3, n)
        assert windows[-1]["calendar_per_hour"] == pytest.approx(4 * 405410 * 3600 / elapsed)
        state.update(live_weights=live, accepted_at=start + elapsed)
        prev.update(trajectories=n, window_anchor=anchor, windows=windows)


def test_tiers_rotate_only_owned_confirmed_runs(final, tmp_path, monkeypatch):
    state = parent(final)
    protected = ("fast_c429_progressive_v3_candidate_1", "fast_c430_final_v1_primary1_candidate_0",
                 "fast_c431_final_v1_primary4_candidate_0")
    discarded = "fast_c430_final_v1_primary1_control_deadbeef00"
    future = "fast_c432_final_v1_primary1_candidate_0"
    for name in (*protected, discarded, future):
        (tmp_path / name / "ckpt" / "step_00170000").mkdir(parents=True)
    (tmp_path / "final_v1").mkdir()
    checkpoints = [str(tmp_path / name / "ckpt" / "step_00170000") for name in protected]
    state["cycle"], state["checkpoint"] = 431, checkpoints[-1]
    state["deadline_policy"]["progressive"]["best"] = dict(zip(final.LIMITS, checkpoints, strict=True))
    final.p.record(tmp_path / "accepted.json", state)
    monkeypatch.setattr(final.p, "promote_prefetched_branch_files", lambda *args: False)
    final.rotate_confirmed(tmp_path, state, None)
    assert all(Path(path).exists() for path in checkpoints)
    assert (tmp_path / future / "ckpt").exists()
    assert not (tmp_path / discarded / "ckpt").exists()


def test_interrupted_terminal_publication_and_tampered_pair(final, tmp_path, monkeypatch):
    state = parent(final)
    block = {**plan(final), "length": 1, "changed": True}
    directory = tmp_path / "cycle_431"
    work = directory / "final_v1"
    work.mkdir(parents=True)
    stage = final.cutting_stage(state["step"])
    recipe = final.arm_plan(block, state, "primary1", stage, False)
    row = result(final, recipe)
    where = directory / recipe["work"]
    where.mkdir()
    groups = {"stage2": 1, "msfa": 2}
    chain = [final.point("primary1", row, groups, 100.)]
    proof = final.proof_for(state, block, chain, row, 101., None)
    pending = {**final.local_state(state, row), "cycle": 431, "accepted_at": 102.,
               "deadline_policy": {"progressive": proof}, "reason": "final_v1_paired_block",
               "net_removed": row["net"], "recovery_horizon": {"recipe": {"min_top1": .813, "max_loss": .69}}}
    key = final.p.comparison_control_key(recipe, stage, row["endpoint"])
    for path, data in ((work / "progressive_plan.json", block), (work / "cycle_clock.json", {}),
                       (tmp_path / "settings.json", {}), (where / "progressive_plan.json", recipe),
                       (where / "progressive_attempt_0.json", row), (where / "progressive_candidate_0.json", row["candidate"]),
                       (where / "sealed.json", chain[0]), (where / f"progressive_control_{key}.json", row["control"])):
        final.p.record(path, data)
    monkeypatch.setattr(final, "block_plan", lambda *args: block)
    monkeypatch.setattr(final, "group_progress", lambda *args: groups)
    monkeypatch.setattr(final.p, "verify_decision", lambda *args: {**row, "control": args[-1]})
    monkeypatch.setattr(final, "committed_before", lambda *args, **kwargs: kwargs["cutoff"] >= 102.)
    assert final.p.verify_pending(directory, state, pending, 105.)
    assert not final.p.verify_pending(directory, state, pending, 101.)
    final.p.record(where / f"progressive_control_{key}.json", {"checkpoint": "forged"})
    with pytest.raises(ValueError, match="recheck"):
        final.p.verify_pending(directory, state, pending, 105.)
