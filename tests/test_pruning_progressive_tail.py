"""The additional fixed-mask window needs the same training inputs and strict paired limits."""

import importlib
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def tail(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_progressive_tail")


def test_tail_verifies_all_three_pairs_and_exact_model_dose(tail, tmp_path, monkeypatch):
    def arm(name, losses):
        path = tmp_path / name
        path.mkdir()
        (path / "config.json").write_text(json.dumps({key: {} for key in ("seed", "data", "aug", "model", "optim")}))
        return {"checkpoint": str(path / "ckpt" / "step_00000750"), "passed": True,
                "window": [{"step": step, "loss": loss, "top1": .835} for step, loss in zip((250, 500, 750), losses, strict=True)]}

    candidate = arm("candidate", [.632, .632, .632])
    control = arm("control", [.629, .629, .629])
    plan = {"end": 750, "total": 3000, "net": 600}
    state = {"live_weights": 2000}
    monkeypatch.setattr(tail, "physical_nonzeros", lambda path, total: 1400)
    result = tail.pair_result(plan, state, candidate, control)
    assert result["passed"]
    assert "stage2_net" not in result and "stage2_mask_net" not in result
    control["window"][1]["loss"] = .6269
    result = tail.pair_result(plan, state, candidate, control)
    assert result["net"] == 600
    assert [row["passed"] for row in result["paired"]] == [True, False, True]
    assert not result["passed"]
    monkeypatch.setattr(tail, "physical_nonzeros", lambda path, total: 1413)
    control["window"][1]["loss"] = .629
    assert not tail.pair_result(plan, state, candidate, control)["passed"]


@pytest.mark.parametrize(("scope", "attempt", "width_reserve", "expected"), [
    (False, 0, False, {}),
    (True, 0, False, {"stage2_live": True}),
    (True, 1, False, {}),
    (True, 1, True, {"stage2_live": True}),
])
def test_tail_scope_follows_the_original_arm(tail, tmp_path, scope, attempt, width_reserve, expected):
    original = {"cycle": 421, "work": "progressive_v3", "stage2_second_cut": scope}
    if width_reserve:
        original.update(stage3_width_growth=True, incumbent_cuts=4)
    run = f"fast_c421_progressive_v3_candidate_{attempt}"
    candidate = {"checkpoint": str(tmp_path / run / "ckpt" / "step_01132500"), "run": run}
    assert tail.stage2_tail_binding(original, candidate) == expected


def test_scoped_tail_requires_the_moving_checkpoint(tail):
    with pytest.raises(ValueError, match="needs its moving checkpoint"):
        tail.stage2_tail_binding({"stage2_second_cut": True}, {})


@pytest.mark.parametrize(("after_weights", "after_mask", "expected"), [
    ([0., 1., 0., 0.], [True, False, False, True], (1, 1, True)),
    ([0., 1., 1., 0.], [True, False, False, True], (0, 1, False)),
    ([0., 1., 0., 0.], [False, False, False, True], (1, 0, False)),
])
def test_scoped_tail_recounts_physical_and_mask_removals(tail, tmp_path, monkeypatch, after_weights, after_mask, expected):
    progressive = importlib.import_module("pruning_progressive")
    stage2_weight = "blocks.2.0.conv.weight"
    monkeypatch.setattr(progressive, "pruning_slot_inventory", lambda: ((stage2_weight, "conv"),))
    monkeypatch.setattr(tail, "physical_nonzeros", lambda checkpoint, total: 1400)
    parent = tmp_path / "parent/ckpt/step_00001000"
    candidate = tmp_path / "candidate/ckpt/step_00001750"
    control = tmp_path / "control/ckpt/step_00001750"
    for path in (parent, candidate, control):
        path.mkdir(parents=True)
        (path.parents[1] / "config.json").write_text(json.dumps({key: {} for key in ("seed", "data", "aug", "model", "optim")}))
    for path, weights, mask in ((parent, [1., 1., 0., 0.], [False, False, False, True]),
                                (candidate, after_weights, after_mask)):
        torch.save({stage2_weight: torch.tensor(weights)}, path / "model.pt")
        torch.save({"masks": [torch.tensor(mask)]}, path / "halt.pt")

    window = [{"step": step, "loss": .63, "top1": .836} for step in (1250, 1500, 1750)]
    moved = {"checkpoint": str(candidate), "window": window, "passed": True}
    reference = {"checkpoint": str(control), "window": window, "passed": True}
    plan = {"parent": str(parent), "end": 1750, "total": 3000, "net": 600, "stage2_live": True}
    result = tail.pair_result(plan, {"checkpoint": str(parent), "live_weights": 2000}, moved, reference)
    assert (result["stage2_net"], result["stage2_mask_net"], result["passed"]) == expected


def test_v2_resume_preserves_an_inflight_candidate(tail, tmp_path, monkeypatch):
    fast = importlib.import_module("fast_pruning")
    progressive = importlib.import_module("pruning_progressive")
    source = tmp_path / "source/ckpt/step_00001000"
    source.mkdir(parents=True)
    work = tmp_path / "cycle_396/progressive_v2"
    work.mkdir(parents=True)
    (work / "progressive_plan.json").write_text("{}")
    fast.record(tmp_path / "settings.json", {"progressive_pruning": {"version": 2}})
    fast.record(tmp_path / "accepted.json", {"initial": str(source), "checkpoint": str(source), "cycle": 395,
                                              "step": 1000, "compression": 2.54,
                                              "deadline_policy": {"progressive": {"work": "progressive_v2"}}})

    def resume(*args):
        raise InterruptedError("resume the already registered stage")

    def cleanup(*args):
        pytest.fail("A registered v2 arm can already have a checkpoint to resume")

    monkeypatch.setattr(progressive, "cleanup_progressive", cleanup)
    monkeypatch.setattr(progressive, "run_cycle", resume)
    with pytest.raises(InterruptedError, match="already registered stage"):
        fast.campaign(source, tmp_path, 396)
