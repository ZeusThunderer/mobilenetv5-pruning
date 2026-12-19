"""The reserve tail reuses a completed control and leaves handoff to the usual launcher."""

import importlib
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def reserve(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    tail = importlib.import_module("pruning_progressive_tail")
    registration = importlib.import_module("pruning_progressive")
    stage = tail.Stage(start=1062500, cuts=15, target=25344)
    retry = registration.retry_stage(stage, False, candidate_first=True)
    deadline = time.time() + 300
    state = {"cycle": 394, "step": 1058500, "checkpoint": str(tmp_path / "accepted"),
             "live_weights": 116783475, "accepted_at": time.time() - 600}
    cycle = tmp_path / "cycle_395"
    work = cycle / tail.RESERVE_TAIL_DIRECTORY
    work.parent.mkdir(parents=True)
    original = {"cycle": 395, "stage": asdict(stage), "deadline": deadline, "registration_sha256": "v2-digest",
                "clock": {"remaining_seconds": 900, "occupied_seconds": 600},
                "max_loss": .69, "min_top1": .835, "total": 295889472}
    candidate = {"passed": False, "checkpoint": str(tmp_path / "reserve_checkpoint"),
                 "window": [{"step": step, "top1": top1, "loss": .627} for step, top1 in
                            zip(retry.window, (.8356, .8347, .8355), strict=True)]}
    trial = {"passed": False, "stage": asdict(retry), "net": 133050, "mask_net": 133050,
             "candidate": candidate, "control": registration.SKIPPED_CONTROL}
    probe = {"passed": False, "checkpoint": str(tmp_path / "headroom"), "source": str(tmp_path / "original_control"),
             "receipt_sha256": "headroom-digest", "window": [{"top1": .8369}, {"top1": .838}, {"top1": .838}],
             "previous_window": [{"step": step, "top1": .836, "loss": .626} for step in retry.window]}
    tail.record(tmp_path / "accepted.json", state)
    tail.record(tmp_path / "status.json", {"state": "quality_stop", "reason": registration.QUALITY_STOP_V2})
    tail.record(work.parent / "progressive_plan.json", original)
    tail.record(work.parent / "progressive_attempt_1.json", trial)

    def replay(root, plan, parent, recipe, moving, control):
        assert (root, plan, parent, recipe, moving, control) == (tmp_path, original, state, retry, candidate, trial["control"])
        return trial

    monkeypatch.setattr(tail, "verify_headroom_probe", lambda *args: probe)
    monkeypatch.setattr(tail, "verify_decision", replay)
    return SimpleNamespace(tail=tail, root=tmp_path, work=work, cycle=cycle, state=state, stage=retry, deadline=deadline,
                           probe=probe, candidate=candidate, trial=trial)


def test_reserve_preflight_is_read_only_and_requires_the_failed_probe(reserve, monkeypatch, capsys):
    p = reserve
    monkeypatch.setattr(sys, "argv", ["tail", "--root", str(p.root), "--deadline", str(p.deadline), "--reserve-tail", "--check-plan"])
    monkeypatch.setattr(p.tail, "ComputeBudget", lambda *args, **kwargs: pytest.fail("Preflight charged compute"))
    p.tail.main()
    assert p.probe["checkpoint"] in capsys.readouterr().out
    assert not p.work.exists()

    p.probe["passed"] = True
    with pytest.raises(ValueError, match="missed the top-1 headroom threshold"):
        p.tail.main()
    p.probe["passed"] = False
    p.probe["previous_window"][0]["loss"] = .620
    with pytest.raises(ValueError, match="miss only one absolute top-1 check"):
        p.tail.main()


def test_reserve_runs_only_the_candidate_and_reuses_the_headroom_control(reserve, monkeypatch):
    p = reserve
    monkeypatch.setattr(sys, "argv", ["tail", "--root", str(p.root), "--deadline", str(p.deadline), "--reserve-tail"])
    monkeypatch.setattr(p.tail, "ComputeBudget", lambda *args, **kwargs: nullcontext())
    calls = []

    def measure(root, work, plan, compute, role):
        calls.append(role)
        assert p.tail.tail_run(plan, role) == "fast_c395_progressive_v2_reserve_tail_candidate"
        return {"passed": True, "checkpoint": "candidate-endpoint"}

    def reference(tip, plan, role):
        assert tip == Path(p.probe["checkpoint"]) and role == "control"
        return {"passed": False, "checkpoint": str(tip)}

    monkeypatch.setattr(p.tail, "arm", measure)
    monkeypatch.setattr(p.tail, "verify_tail", reference)
    monkeypatch.setattr(p.tail, "pair_result", lambda plan, state, candidate, control: {
        "candidate": candidate, "control": control, "passed": True,
    })
    p.tail.main()
    result = p.tail.read(p.work / "result.json")
    assert calls == ["candidate"]
    assert result["control"]["checkpoint"] == p.probe["checkpoint"]
    assert p.tail.read(p.root / "accepted.json") == p.state
    assert p.tail.read(p.work.parent / "progressive_attempt_1.json") == p.trial


def test_reserve_publish_leaves_the_cursor_pending_and_binds_successor_lineage(reserve, monkeypatch):
    p = reserve
    plan, stage = p.tail.reserve_tail_plan(p.root, p.work, p.state, p.deadline)
    p.work.mkdir()
    p.tail.record(p.work / "plan.json", plan)
    result = {"candidate": {"checkpoint": str(p.root / "tail_endpoint")}, "net": 133050,
              "live_weights": p.state["live_weights"] - 133050, "passed": True}
    monkeypatch.setattr(p.tail, "replay_tail", lambda *args: (plan, stage, result))
    publisher = importlib.import_module("pruning_deadline")

    def publish(root, work, state, settings, compute, clock, rows, observed, picked, policy):
        assert picked["recovery"]["attempt"] == 1 and observed["end"] == 1066500
        assert p.tail.read(clock) == {"remaining_seconds": 900, "occupied_seconds": 600}
        accepted = {"deadline_policy": policy, "checkpoint": picked["checkpoint"], "step": picked["step"],
                    "net_removed": result["net"], "live_weights": result["live_weights"], "accepted_at": time.time()}
        p.tail.record(work / "accepted.json", accepted)
        return accepted

    monkeypatch.setattr(publisher, "publish", publish)
    monkeypatch.setattr(publisher, "recent", lambda *args: [])
    p.tail.publish_tail(p.root, p.work, p.state, SimpleNamespace(deadline=p.deadline))
    assert p.tail.read(p.root / "accepted.json") == p.state
    pending = p.tail.read(p.cycle / "accepted.json")
    assert (p.cycle / p.tail.COMMIT).is_file()
    assert p.tail.verify_pending_tail(p.cycle, p.state, pending, p.deadline)
    proof = pending["deadline_policy"]["progressive"]
    progressive = importlib.import_module("pruning_progressive")
    assert proof["registration_sha256"] == "v2-digest"
    assert progressive.next_stage(proof, pending["step"], version=2).target == 12672
    fast = importlib.import_module("fast_pruning")
    monkeypatch.setattr(fast, "pending_dynamic_acceptance", lambda *args: pending)
    with pytest.raises(ValueError, match="different continuation"):
        p.tail.publish_tail(p.root, p.cycle / p.tail.TAIL_DIRECTORY, p.state, SimpleNamespace(deadline=p.deadline))
    assert p.tail.read(p.root / "accepted.json") == p.state
    proof["stage"]["target"] *= 2
    with pytest.raises(ValueError, match="disagrees with its verified pair"):
        p.tail.verify_pending_tail(p.cycle, p.state, pending, p.deadline)
