import importlib
import json
import time
from pathlib import Path

import pytest


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_deadline")


def observations(n, net=120, seconds=3600):
    return [{"cycle": i + 1, "wall_start": i * seconds, "accepted_at": (i + 1) * seconds,
             "cycle_compute_seconds": seconds, "live_weights": 10000 - net * (i + 1), "net_removed": net,
             "deadline_policy": {"active": "positive"}} for i in range(n)]


def test_pace_counts_idle_and_requires_two_distinct_passing_windows(policy):
    rows = observations(12)
    assert policy.pace(rows, 20000, 100 * 3600)["sustained"]
    assert not policy.pace(rows[:11], 20000, 100 * 3600)["sustained"]
    rows[-1]["accepted_at"] += 8 * 3600
    review = policy.pace(rows, 20000, 100 * 3600)
    assert not review["sustained"] and not review["three"]["on_pace"]
    assert review["three"]["rate"] == pytest.approx(360 / 11)
    rows[0].pop("deadline_policy")
    assert not policy.pace(rows, 20000, 100 * 3600)["sustained"]


def test_sustained_pace_counts_qualified_block_and_curvature_cycles(policy):
    rows = observations(12)
    for row in rows[:6]:
        row["deadline_policy"] = {"bounded": True, "active": "block"}
    for row in rows[6:]:
        row["deadline_policy"] = {"bounded": True, "active": "curvature"}
    review = policy.pace(rows, 20000, 100 * 3600)
    assert all(window["on_pace"] for window in review["six"])
    assert review["sustained"]


def test_only_full_pool_budget_shortfall_raises_the_signed_budget(policy):
    assert policy.next_budget(.006, [{"pos_limit": "pool"}]) == .006
    assert policy.next_budget(.006, [{"pos_limit": "target"}]) == .006
    assert policy.next_budget(.006, [{"pos_limit": "budget", "pos_available": 20,
                                      "pos_target": 10}]) == .0075
    assert policy.next_budget(.05, [{"pos_limit": "budget", "pos_available": 20,
                                     "pos_target": 10}]) == .05


def test_calibrated_negative_budget_requires_all_three_finite_measurements(policy):
    losses = {1 / 32: .7005, 1 / 16: .702, 1 / 8: .703}
    assert policy.calibrated_ratio(.700, losses) == 1 / 16
    assert policy.calibrated_ratio(.680, losses) == 0
    with pytest.raises(ValueError):
        policy.calibrated_ratio(.7, {1 / 8: float("nan")})


@pytest.mark.parametrize(("paired", "fast", "expected"), [(True, True, "mixed"), (False, True, "positive"),
                                                            (True, False, "positive")])
def test_mixed_challenger_needs_same_parent_speed_and_matched_quality(policy, paired, fast, expected):
    plan = {"cycle": 8, "active": "positive", "target": 100, "positive_budget": .006, "negative_ratio": 0,
            "qualify_positive": False, "qualify_mixed": True, "positive_qualified": True,
            "recent_quality_misses": 0, "legacy_budget": .1, "last_trial": 4, "last_mixed": 0}
    def cut(label, mode, budget, target, ratio=0):
        return {"mode": mode, "checkpoint": label, "rate": 10 if mode == "positive" else 12 if fast else 8,
                "budget_per_cut": budget, "negative_ratio": ratio, "next_budget": budget}
    chosen, state = policy.choose_arms(plan, cut, lambda arm: paired, lambda b, n: 1/16)
    assert chosen["mode"] == expected and state["last_mixed"] == 8 and state["last_trial"] == 8


def test_two_quality_failures_trigger_calibration_and_keep_legacy_if_neither_qualifies(policy):
    calls = []
    plan = {"cycle": 8, "active": "legacy", "target": 100, "positive_budget": .006, "negative_ratio": 0,
            "qualify_positive": True, "qualify_mixed": False, "positive_qualified": False,
            "recent_quality_misses": 0, "legacy_budget": .1, "last_trial": 7, "last_mixed": 0}
    def cut(label, mode, budget, target, ratio=0):
        assert mode == "legacy" or .006 <= budget <= .05
        calls.append((mode, target))
        return {"mode": mode, "checkpoint": label if mode != "positive" else None, "rate": 5,
                "budget_per_cut": budget, "negative_ratio": ratio, "next_budget": budget}
    chosen, state = policy.choose_arms(plan, cut, lambda arm: False, lambda b, n: 1/32)
    assert calls == [("positive", 100), ("positive", 50), ("mixed", 100), ("legacy", 100)]
    assert chosen["mode"] == "legacy" and state["last_mixed"] == 8


def test_qualification_after_falling_back_requires_a_fresh_pair(policy):
    paired = []
    plan = {"cycle": 11, "active": "legacy", "target": 50, "positive_budget": .006, "negative_ratio": 0.,
            "qualify_positive": True, "qualify_mixed": False, "positive_qualified": True,
            "recent_quality_misses": 0, "legacy_budget": .1, "last_trial": 8, "last_mixed": 8}
    def cut(label, mode, budget, target, ratio=0):
        return {"mode": mode, "checkpoint": label, "rate": 6, "next_budget": budget, "negative_ratio": ratio}
    def pair(arm):
        paired.append(arm["checkpoint"])
        return arm["checkpoint"] == "positive_retry"
    chosen, _ = policy.choose_arms(plan, cut, pair, lambda *_: 0)
    assert chosen["checkpoint"] == "positive_retry" and paired == ["positive", "positive_retry"]


def test_mixed_recheck_retires_an_old_negative_dose_if_it_fails_current_calibration(policy):
    modes, comparisons = [], []
    plan = {"cycle": 18, "active": "mixed", "target": 100, "positive_budget": .0075, "negative_ratio": 1/8,
            "qualify_positive": False, "qualify_mixed": True, "positive_qualified": True,
            "recent_quality_misses": 0, "legacy_budget": .1, "last_trial": 12, "last_mixed": 12}
    def cut(label, mode, budget, target, ratio=0):
        modes.append(mode)
        return {"mode": mode, "checkpoint": label, "rate": 10, "next_budget": budget, "negative_ratio": ratio}
    def pair(arm):
        comparisons.append(arm["mode"])
        return True
    chosen, _ = policy.choose_arms(plan, cut, pair, lambda *_: 0.)
    assert chosen["mode"] == "positive" and modes == comparisons == ["positive"]


def test_campaign_qualifies_from_pinned_parent_and_recovers_an_unpublished_acceptance(policy, tmp_path, monkeypatch):
    fast = importlib.import_module("fast_pruning")
    compute = importlib.import_module("pruning_compute")
    settings = {"deadline_adaptive": True, "mode": "moving", "dynamic_recovery": {"max_steps": 1750},
                "recovery_profile": "baseline", "max_loss": .69, "min_top1": .835, "training_lr": 1.5e-5,
                "extension_lr": 7.5e-6, "prunable_weights": 100_000}
    calls = []

    def checkpoint(name, step, compression):
        run = tmp_path / name
        path = run / "ckpt" / f"step_{step:08d}"
        path.mkdir(parents=True)
        for key in ("model", "optimizer", "scheduler", "collector", "halt", "pruner", "defroster"):
            (path / f"{key}.pt").write_bytes(b"ok")
        policy.record(path / "meta.json", {"step": step, "tracker": {
            fast.RECOVERY_DECISION: {"status": "passed", "offset": -250, "censored": False}}})
        rows = [{"kind": "holdout", "step": s, "loss": .681, "top1": .84} for s in range(step-500, step+1, 250)]
        rows.append({"kind": "sparsity", "step": step, "compression": compression})
        (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    parent = checkpoint("fast_c001", 4000, 1.25)
    state = {"initial": str(parent), "checkpoint": str(parent), "step": 4000, "cycle": 1, "budget": .1,
             "compression": 1.25, "cycle_compute_seconds": 1400, "net_removed": 2000, "live_weights": 80000}
    work = tmp_path / "cycle_001"
    work.mkdir()
    policy.record(work / "accepted.json", state)
    policy.record(tmp_path / "accepted.json", state)
    policy.record(tmp_path / "settings.json", settings)

    def recover(name, root, source, anchor, recipe, budget, horizon, **kwargs):
        calls.append(name)
        assert source == parent and recipe["adaptive_cut_target"] > 1 and recipe["negative_budget"] == 0.
        assert "max_rms_wdw" not in recipe and recipe["defrost_ratio"] == .35
        path = checkpoint(name, anchor + 1750, 1.3)
        return path, anchor + 1750, path.parents[1], "base_accepted"

    def control(name, root, source, selection, anchor, steps, **kwargs):
        calls.append(name)
        assert source == parent and selection is None and steps == 1750
        return checkpoint(name, anchor + steps, state["compression"])

    def interrupted_record(path, value):
        if path == tmp_path / "accepted.json":
            raise InterruptedError("restart between the accepted record and the root cursor")
        policy.record(path, value)

    monkeypatch.setattr(policy, "recover_in_process", recover)
    monkeypatch.setattr(policy, "train", control)
    monkeypatch.setattr(fast, "record", interrupted_record)
    meter = compute.ComputeBudget(tmp_path / "meter.json", 3600, deadline=time.time() + 12000)
    with meter:
        with pytest.raises(InterruptedError):
            fast.campaign(parent, tmp_path, 2, compute=meter)
        result = policy.read(tmp_path / "cycle_002/accepted.json")
        assert result["deadline_policy"]["active"] == "positive" and result["net_removed"] == 3077
        assert policy.read(tmp_path / "accepted.json") == state
        monkeypatch.setattr(fast, "record", policy.record)
        fast.campaign(parent, tmp_path, 2, compute=meter)
    assert policy.read(tmp_path / "accepted.json") == result
    assert len(calls) == 2 and "control" in calls[1]
    assert (tmp_path / "deadline_adaptive/rollback/ckpt" / parent.name / "optimizer.pt").read_bytes() == b"ok"
    rollback = policy.read(tmp_path / "deadline_adaptive/rollback/accepted.json")
    assert policy.complete_checkpoint(Path(rollback["checkpoint"]).parents[1], rollback["step"]) == parent
