"""The additional fixed-mask window needs the same training inputs and strict paired limits."""

import importlib
import json
from pathlib import Path

import pytest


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
    assert tail.pair_result(plan, state, candidate, control)["passed"]
    control["window"][1]["loss"] = .6269
    result = tail.pair_result(plan, state, candidate, control)
    assert result["net"] == 600
    assert [row["passed"] for row in result["paired"]] == [True, False, True]
    assert not result["passed"]
    monkeypatch.setattr(tail, "physical_nonzeros", lambda path, total: 1413)
    control["window"][1]["loss"] = .629
    assert not tail.pair_result(plan, state, candidate, control)["passed"]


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
