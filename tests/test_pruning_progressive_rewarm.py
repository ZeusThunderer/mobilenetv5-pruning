"""The refreshed mask only becomes a pruning parent after its deterministic qualification."""

import importlib
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def refresh(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    rewarm = importlib.import_module("pruning_progressive_rewarm")
    reanchor = importlib.import_module("pruning_progressive_reanchor")
    progressive = importlib.import_module("pruning_progressive")
    work = tmp_path / "cycle_405/progressive_v3"
    stage = progressive.Stage(start=1097250, cuts=15, target=12672, lr=3.75e-6)
    parent = str(tmp_path / "accepted/ckpt/step_01097250")
    deadline = time.time() + 18000
    state = {"cycle": 404, "checkpoint": parent, "step": stage.start, "live_weights": 115502865}
    original = {"source": parent, "parent": parent, "work": "progressive_v3", "cycle": 405, "deadline": deadline,
                "stage": asdict(stage), "decision_holdout_only": True, "control_source_holdout_sha256": "historical-parent",
                "candidate_first": True, "total": 295889472, "min_top1": .835, "max_loss": .69, "checkpoint_every": 2000,
                "joint_reserve_calibration": True, "incumbent_target": 6336, "registration_sha256": "registered"}
    for role, acc in (("allocation_tail", .8338), ("allocation_low_dropout", .8344)):
        trial = work / role
        trial.mkdir(parents=True)
        progressive.record(trial / "result.json", {"passed": False, "candidate": {"passed": False, "window": [{"top1": acc}]}})
    trial = work / rewarm.DIRECTORY
    trial.mkdir()
    plan = rewarm._refresh_plan(work, state, original)
    tip = tmp_path / "fast_c405_progressive_v3_headroom_rewarm/ckpt/step_01100250"
    window = [{"step": step, "top1": .8372, "loss": .624, "t": time.time(), "evaluator": "deterministic_eager"}
              for step in (1099750, 1100000, 1100250)]
    result = {"plan_sha256": progressive.recipe_digest(plan), "checkpoint": str(tip), "passed": True, "holdouts": window}
    progressive.record(trial / "plan.json", plan)
    monkeypatch.setattr(rewarm, "_measure_refresh", lambda root, cursor, recipe: result)
    monkeypatch.setattr(rewarm, "control_source_holdout", lambda *a: window[-1])
    monkeypatch.setattr(reanchor, "_admit", lambda *a: {"registered": True})
    monkeypatch.setattr(reanchor, "_plan", lambda *a: {"registered": True})
    return SimpleNamespace(rewarm=rewarm, progressive=progressive, reanchor=reanchor, work=work, trial=trial,
                           inputs=(tmp_path, work, state, original), observed=result, deadline=deadline,
                           compute=SimpleNamespace(deadline=deadline, remaining_seconds=18000))


@pytest.mark.parametrize("paired_passed", [False, True])
def test_rewarm_reopens_a_fresh_pair_exactly_once_and_replays_its_receipt(refresh, monkeypatch, paired_passed):
    case = refresh
    rewarm, progressive, reanchor = case.rewarm, case.progressive, case.reanchor
    assert not rewarm.can_rewarm(*case.inputs, case.compute.remaining_seconds)
    progressive.record(case.trial / "result.json", case.observed)
    assert not reanchor.can_reanchor(*case.inputs, time.time() + 1)
    assert reanchor.can_reanchor(*case.inputs, case.deadline)
    launched = []

    def run_pair(root, work, plan, state, stage, compute, attempt):
        launched.append((attempt, stage))
        assert work == case.work and attempt == rewarm.ATTEMPT
        assert plan["source"] == case.observed["checkpoint"] and plan["parent"] == state["checkpoint"]
        assert (stage.start, stage.end, stage.cuts, stage.target, stage.lr) == (1100250, 1103500, 15, 12672, 3.75e-6)
        assert plan["live_stage2_cut_fraction"] == .18 and "joint_reserve_calibration" not in plan
        assert plan["control_source_holdout_sha256"] == progressive.recipe_digest(case.observed["holdouts"][-1])
        assert plan["early_control_holdout_every"] == 500
        decision = {"passed": paired_passed, "net": 133050, "plan_sha256": progressive.recipe_digest(plan)}
        progressive.record(work / rewarm.PAIR, decision)
        raise InterruptedError("after the durable pair")

    def verify_pair(root, work, state, plan, stage, pair, *, attempt):
        assert pair["passed"] and pair["plan_sha256"] == progressive.recipe_digest(plan) and attempt == rewarm.ATTEMPT
        return pair

    monkeypatch.setattr(rewarm, "run_attempt", run_pair)
    monkeypatch.setattr(rewarm, "_paired_result", verify_pair)
    with pytest.raises(InterruptedError, match="durable pair"):
        reanchor.run_reanchor(*case.inputs, case.compute)
    result = reanchor.run_reanchor(*case.inputs, case.compute)
    assert len(launched) == 1
    if paired_passed:
        assert result[2]["net"] == 133050 and reanchor.replay_reanchor(*case.inputs) == result
        plan = progressive.read(case.trial / "pair_plan.json")
        progressive.record(case.trial / "pair_plan.json", {**plan, "live_stage2_cut_fraction": .2})
        with pytest.raises(ValueError, match="evidence changed"):
            reanchor.replay_reanchor(*case.inputs)
    else:
        assert result is None and not reanchor.can_reanchor(*case.inputs, case.deadline)
        assert reanchor.run_reanchor(*case.inputs, case.compute) is None
        assert len(launched) == 1


def test_refresh_receipt_requires_verified_qualifying_measurements(refresh):
    case = refresh
    altered = {**case.observed, "holdouts": [*case.observed["holdouts"][:-1], {"top1": .8352}]}
    case.progressive.record(case.trial / "result.json", altered)
    with pytest.raises(ValueError, match="verified measurements"):
        case.reanchor.can_reanchor(*case.inputs, case.deadline)


@pytest.mark.parametrize("rescue_attempt", [None, "compact", "compact_smooth"])
def test_compact_pair_keeps_accepted_parent_and_reuses_the_verified_opening(refresh, monkeypatch, rescue_attempt):
    case = refresh
    rewarm, progressive = case.rewarm, case.progressive
    rescued = rescue_attempt is not None
    _, work, state, original = case.inputs
    state["holdout"] = {"step": state["step"], "top1": .8358, "loss": .6289}
    plan = rewarm._refresh_plan(work, state, original)
    progressive.record(case.trial / "plan.json", plan)
    observed = {**case.observed, "plan_sha256": progressive.recipe_digest(plan), "passed": False,
                "holdouts": [{**row, "top1": .8344} for row in case.observed["holdouts"]]}
    progressive.record(case.trial / "result.json", observed)
    monkeypatch.setattr(rewarm, "_measure_refresh", lambda *a: observed)
    monkeypatch.setattr(rewarm, "control_source_holdout", lambda *a: state["holdout"])
    assert not case.reanchor.can_reanchor(*case.inputs, case.deadline)

    def verified_opening(receipt_work, registered, stage, *, label):
        assert receipt_work == work and registered == original and label == "calibration_0"
        assert stage.cuts == 8 and stage.target == 12672
        return "unchanged-signed-opening"

    def run_pair(root, workspace, plan, parent, stage, compute, attempt):
        assert plan["source"] == plan["parent"] == state["checkpoint"]
        assert attempt == "compact" and plan["live_stage2_cut_fraction"] == .18 and parent == state
        assert plan["checkpoint_every"] == 1750 and stage.start == state["step"] and stage.nominal_net == 70960
        assert plan["reused_primary_calibration_sha256"] == "unchanged-signed-opening"
        assert plan["control_source_holdout_sha256"] == progressive.recipe_digest(state["holdout"])
        assert plan["compact_sha256"] == progressive.recipe_digest(observed)
        pair = {"passed": not rescued, "net": 0 if rescued else 70960}
        progressive.record(work / "progressive_attempt_compact.json", pair)
        return pair

    monkeypatch.setattr(rewarm, "_reserve_calibration", verified_opening)
    monkeypatch.setattr(rewarm, "run_attempt", run_pair)
    monkeypatch.setattr(rewarm, "_paired_result", lambda root, work, state, plan, stage, pair, *, attempt: pair)
    if rescued:
        if rescue_attempt == "compact_smooth":
            prior = work / rewarm.recovery_directory("compact")
            prior.mkdir()
            window = [{"t": time.time(), "loss": .629, "top1": acc} for acc in (.8361, .8362, .8344)]
            rejection = {"passed": False, "candidate": {"passed": False, "window": window}}
            progressive.record(prior / "result.json", rejection)
            assert rewarm.compact_tail_attempt(work, original) == rescue_attempt
            window[-1]["top1"] = .8339
            progressive.record(prior / "result.json", rejection)
            assert rewarm.compact_tail_attempt(work, original) is None
            window[-1]["top1"] = .8344
            progressive.record(prior / "result.json", rejection)
        tail_work = work / rewarm.recovery_directory(rescue_attempt)
        tail_work.mkdir()
        tail_plan = {"end": 1099250, "attempt": rescue_attempt}
        tail_pair = {"passed": True, "net": 70960,
                     **{role: {"window": [{"t": time.time()}]} for role in ("candidate", "control")}}
        progressive.record(tail_work / "plan.json", tail_plan)
        progressive.record(tail_work / "result.json", tail_pair)

        def replay_tail(root, workspace, prior, plan, stage, rejected, *, attempt):
            assert attempt == rescue_attempt and rejected == {"passed": False, "net": 0} and stage.cuts == 8
            return tail_plan, tail_pair

        monkeypatch.setattr(rewarm, "run_rescue", lambda *a, **k: replay_tail(*a[:-1], **k))
        monkeypatch.setattr(rewarm, "replay_rescue", replay_tail)
    assert case.reanchor.can_reanchor(*case.inputs, case.deadline)
    result = case.reanchor.run_reanchor(*case.inputs, case.compute)
    assert result[2]["net"] == 70960
    reason = "progressive_compact_recovery_pair" if rescued else "progressive_compact_pair"
    assert progressive.reanchor_acceptance_reason(result[0]) == reason
    if rescued:
        assert result[2]["recovery_end"] == tail_plan["end"]
        assert result[0]["compact_tail_sha256"] == progressive.recipe_digest(tail_plan)
    assert case.reanchor.replay_reanchor(*case.inputs) == result
