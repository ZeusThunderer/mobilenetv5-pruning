import importlib
import subprocess
import time
from pathlib import Path

import pytest


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_sustained")


def test_stall_replay_counts_the_whole_calendar_interval(policy):
    before = {"live_weights": 147060631, "accepted_at": 1000}
    after = {"live_weights": 147056619}
    result = policy.window_pace(before, after, 25540.326, 295889472, 25540.326 + 14 * 86400)
    assert result["removed"] == 4012
    assert result["per_hour"] == pytest.approx(588.55, rel=.001)
    assert not result["on_pace"]


def test_pair_selects_only_a_qualified_speedup_from_the_same_parent(policy):
    baseline = {"source": "p", "target": 66000, "net": 693000, "seconds": 1800, "calibration_seconds": 0}
    alternative = {**baseline, "target": 76000, "net": 798000}
    assert policy.choose_arm([baseline, alternative], "p") == alternative
    assert policy.choose_arm([baseline, {**alternative, "seconds": 2070}], "p") == baseline
    assert policy.choose_arm([baseline, {**alternative, "calibration_seconds": 700}], "p", 600) == baseline
    with pytest.raises(ValueError, match="parent"):
        policy.choose_arm([baseline, {**alternative, "source": "other"}], "p")


def test_partial_pilot_and_two_slow_windows(policy, tmp_path):
    option = {"start_cycle": 10, "source": "c10", "started_at": 1000, "incumbent": 66000, "challenger": 76000, "deadline": 360000}
    original = {"cycle": 10, "checkpoint": "c10", "accepted_at": 0, "live_weights": 100000000,
                "deadline_policy": {"dose": {"target": 66000}}}
    assert policy.plan_window(tmp_path, original, option, 200000000, 1100, 360000)["targets"] == [66000, 76000]
    for cycle in range(10, 20):
        state = {**original, "cycle": cycle, "checkpoint": f"c{cycle}", "accepted_at": 1000 + (cycle-10)*1800,
                 "live_weights": original["live_weights"] - (cycle-10)*1000}
        if cycle > 10:
            state["deadline_policy"] = {"dose": {"target": 66000}, "sustained": {
                "source": "c10", "paired": True, "comparison_qualified": True, "last_trial_cycle": 11 if cycle <= 15 else 16,
                "repair_cycle": None if cycle <= 15 else 16}}
        folder = tmp_path / f"cycle_{cycle:03d}"
        folder.mkdir()
        policy.record(folder / "accepted.json", state)
        if cycle in (11, 14):
            assert policy.plan_window(tmp_path, state, option, 200000000, state["accepted_at"], 360000)["phase"] == "pilot"
        if cycle == 15:
            assert policy.plan_window(tmp_path, state, option, 200000000, state["accepted_at"], 360000)["phase"] == "requalify"
        if cycle == 19:
            assert policy.plan_window(tmp_path, state, option, 200000000, state["accepted_at"], 360000)["phase"] == "hold"


def test_unfinished_comparison_cannot_release_the_long_run(policy, tmp_path):
    option = {"start_cycle": 10, "source": "p", "started_at": 1000, "incumbent": 66, "challenger": 76, "deadline": 360000}
    state = {"cycle": 10, "checkpoint": "p", "accepted_at": 900, "live_weights": 10000,
             "deadline_policy": {"dose": {"target": 66}}}
    def evaluate(target, baseline):
        if not baseline:
            return None, "incomplete", 0
        return {"source": "p", "target": 66, "net": 693, "seconds": 50, "run": "regular", "step": 25,
                "calibration_seconds": 5}, "matched holdout", 3
    _, result = policy.run_window(tmp_path, tmp_path, state, option, 20000, 1100, 360000, evaluate)
    assert result["paired"] and not result["comparison_qualified"]
    state = {**state, "cycle": 11, "checkpoint": "next", "deadline_policy": {"dose": {"target": 66}, "sustained": result}}
    assert policy.plan_window(tmp_path, state, option, 20000, 1200, 360000)["targets"] == [66, 76]


@pytest.mark.parametrize("outcome", ["pass", "failure", "signal", "capacity", "cutoff"])
def test_sustained_cycle_keeps_the_qualified_parent_and_resource_semantics(policy, tmp_path, monkeypatch, outcome):
    bounded = importlib.import_module("pruning_bounded")
    meter = importlib.import_module("pruning_compute")
    campaign = importlib.import_module("pruning_campaign")
    now = time.time()
    deadline = now + 7200
    dose = {"budget": .003, "target": 100, "risk_cap": .001}
    previous = {"active": "direct", "dose": dose, "wins": 1, "last_comparison": now, "bounded": True}
    state = {"cycle": 10, "checkpoint": "parent", "step": 1000, "accepted_at": now - 60,
             "live_weights": 100000, "deadline_policy": previous}
    window = {"start_cycle": 10, "source": "parent", "incumbent": 100, "challenger": 120,
              "started_at": now, "deadline": deadline}
    settings = {"mode": "moving", "prunable_weights": 200000, "recovery_profile": "baseline", "sustained_window": window}
    plan = {"dose": dose, "methods": ["direct"], "compare": False, "failures": [], "pace_driven": True, "cut_cadence": 8}
    work = tmp_path / "cycle_011"
    work.mkdir()
    monkeypatch.setattr(bounded, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(bounded, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(bounded, "publish", lambda *args: args[-1])
    monkeypatch.setattr(bounded, "prepare_pack", lambda *args, **kw: {"pack": "fixture", "risk_cap": .001})
    matched = []
    def qualify(root, work, state, recipe, compute, arm, left):
        matched.append((arm["source"], arm["target"]))
        return True
    monkeypatch.setattr(bounded, "qualify", qualify)

    def cut(root, work, state, recipe, compute, label, method, budget, target, **kw):
        if target == 120:
            if outcome in {"failure", "signal"}:
                raise subprocess.CalledProcessError(1 if outcome == "failure" else -15, "trainer")
            if outcome == "capacity":
                raise campaign.ResourceUnavailable("disk")
            if outcome == "cutoff":
                raise meter.DeadlineReached("saved")
        folder = work / label
        folder.mkdir(exist_ok=True)
        bounded.record(folder / "clock.json", bounded.meter_stamp(compute, compute.checkpoint()))
        arm = {"source": state["checkpoint"], "target": target, "run": label, "checkpoint": label, "step": 2000,
               "mode": method, "seconds": 50, "net": 8 * (target - round(.35 * target)),
               "cuts": [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": .001}] * 8}
        bounded.record(folder / "arm.json", arm)
        return arm

    monkeypatch.setattr(bounded, "cut_arm", cut)
    with meter.ComputeBudget(tmp_path / "ledger.json", 7200, deadline=deadline) as compute:
        if outcome in {"signal", "capacity"}:
            expected = campaign.ResourceUnavailable if outcome == "capacity" else subprocess.CalledProcessError
            with pytest.raises(expected):
                bounded.run_cycle(tmp_path, work, state, settings, compute)
            assert not (work / "sustained_result.json").exists()
            return
        accepted = bounded.run_cycle(tmp_path, work, state, settings, compute)
    assert accepted["dose"]["target"] == (120 if outcome == "pass" else 100)
    assert accepted["sustained"]["comparison_qualified"] == (outcome == "pass")
    assert matched == ([("parent", 100), ("parent", 120)] if outcome == "pass" else [("parent", 100)])
