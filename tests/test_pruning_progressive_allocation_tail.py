"""Keep the capped near-miss recovery bounded, matched, and resumable."""

import importlib
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest


def evaluation(step, top1, loss=.629):
    return {"step": step, "t": time.time(), "top1": top1, "loss": loss, "evaluator": "deterministic_eager"}


@pytest.fixture
def capped_miss(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    progressive = importlib.import_module("pruning_progressive")
    tail = importlib.import_module("pruning_progressive_allocation_tail")
    stage = progressive.Stage(1097250, 15, 12672, 3.75e-6)
    deadline = time.time() + 18000
    work = tmp_path / "cycle_405/progressive_v3"
    allocation = work / "allocation"
    allocation.mkdir(parents=True)
    parent = str(tmp_path / "parent/ckpt" / f"step_{stage.start:08d}")
    state = {"checkpoint": parent, "step": stage.start, "cycle": 404, "live_weights": 115502865}
    plan = {"source": parent, "parent": parent, "stage": asdict(stage), "deadline": deadline, "total": 295889472,
            "max_loss": .69, "min_top1": .835, "cycle": 405, "work": "progressive_v3", "candidate_first": True,
            "live_stage2_cut_fraction": .18, "rejected_lower_rate_sha256": "bound-failed-dose"}
    name = progressive.arm_name(tmp_path, plan, "candidate_allocation", moving=True)
    source = tmp_path / name / "ckpt" / f"step_{stage.end:08d}"
    source.mkdir(parents=True)
    (source / "recovery_average.pt").touch()
    plan_sha = progressive.recipe_digest(plan)

    def rejected(top1s=(.835, .8355, .8347), final_loss=.628995):
        rows = [evaluation(step, top1, loss) for step, top1, loss in zip(
            stage.window, top1s, (.629123, .628939, final_loss), strict=True,
        )]
        candidate = {"plan_sha256": plan_sha, "stage": asdict(stage), "run": name, "checkpoint": str(source),
                     "window": rows, "passed": False}
        result = {"plan_sha256": plan_sha, "stage": asdict(stage), "candidate": candidate, "control": progressive.SKIPPED_CONTROL,
                  "passed": False, "net": 133050, "mask_net": 133050, "paired": []}
        progressive.record(allocation / "progressive_candidate_allocation.json", candidate)
        progressive.record(allocation / "progressive_attempt_allocation.json", result)
        progressive.record(allocation / "result.json", {"passed": False, "retry_plan_sha256": plan_sha,
                                                        "decision_sha256": progressive.recipe_digest(result)})
        return result

    progressive.record(allocation / "plan.json", plan)
    result = rejected()

    def verify_arm(root, recipe, registered, measured, *, moving):
        assert root == tmp_path and recipe == plan and registered == stage and measured["checkpoint"] == str(source) and moving

    def verify_dose(recipe, cursor, registered, checkpoint):
        assert recipe == plan and registered == stage and cursor == state and checkpoint == source
        return 133050, 133050

    monkeypatch.setattr(tail, "verify_arm", verify_arm)
    monkeypatch.setattr(tail, "verify_dose", verify_dose)
    return SimpleNamespace(tail=tail, progressive=progressive, work=work, allocation=allocation,
                           inputs=(tmp_path, work, state, plan, stage, result), rejected=rejected, stage=stage,
                           compute=SimpleNamespace(deadline=deadline, remaining_seconds=18000))


@pytest.mark.parametrize("top1s, loss", [((.835, .8355, .8339), .63), ((.8347, .8355, .8347), .63), ((.835, .8355, .8347), .691)])
def test_allocation_tail_requires_one_small_accuracy_miss_with_eligible_loss(capped_miss, top1s, loss):
    case = capped_miss
    inputs = (*case.inputs[:-1], case.rejected(top1s, loss))
    assert not case.tail.can_allocation_tail(*inputs, case.compute.remaining_seconds)
    assert case.tail.run_allocation_tail(*inputs, case.compute) is None
    assert not (case.work / case.tail.DIRECTORY).exists()


def test_capped_tail_resumes_at_the_reference_after_a_disk_wait(capped_miss, monkeypatch):
    case, calls, receipts = capped_miss, [], {}
    tail, progressive = case.tail, case.progressive
    trial = case.work / tail.DIRECTORY
    resource_error = importlib.import_module("pruning_campaign").ResourceUnavailable

    def train_arm(root, work, plan, compute, role):
        assert work == trial and plan["lr"] == case.stage.floor_lr
        assert plan["start"] == case.stage.end and plan["end"] == case.stage.end + 750
        assert plan["net"] == 133050 and plan["minimum_net"] == case.stage.minimum_net
        calls.append(role)
        name = tail.tail_run(plan, role)
        assert f"allocation_tail_{role}" in name
        endpoint = root / name / "ckpt" / f"step_{plan['end']:08d}"
        receipt = {"checkpoint": str(endpoint), "passed": True,
                   "window": [evaluation(step, .8358) for step in range(plan["start"] + 250, plan["end"] + 1, 250)]}
        receipts[role] = receipt
        return receipt

    def require_room(root, *, minimum_free):
        calls.append("space")
        assert minimum_free == tail.MIN_FREE_FIXED + tail.FIXED_CHECKPOINT_BYTES
        if calls.count("space") == 1:
            raise resource_error("needs checkpoint room")

    def reference(root, work, state, plan, stage, recovery, compute):
        calls.append("reference")
        assert plan == {key: value for key, value in case.inputs[3].items() if key != "rejected_lower_rate_sha256"}
        assert state == case.inputs[2] and stage == case.stage
        assert recovery["sources"]["control"] == str(tail.reference_checkpoint(root, plan, stage, stage.end))

    def matched(plan, state, candidate, control):
        return {"candidate": candidate, "control": control, "net": 133050, "passed": True,
                "live_weights": state["live_weights"] - 133050, "plan_sha256": progressive.recipe_digest(plan)}

    monkeypatch.setattr(tail, "arm", train_arm)
    monkeypatch.setattr(tail, "complete_checkpoint", lambda run, step: run / "ckpt" / f"step_{step:08d}")
    monkeypatch.setattr(tail, "verify_tail", lambda tip, plan, role: receipts[role])
    monkeypatch.setattr(tail, "check_resources", require_room)
    monkeypatch.setattr(tail, "reference", reference)
    monkeypatch.setattr(tail, "verify_prefix", lambda *a: None)
    monkeypatch.setattr(tail, "pair_result", matched)
    assert tail.can_allocation_tail(*case.inputs, case.compute.remaining_seconds)
    with pytest.raises(resource_error, match="checkpoint room"):
        tail.run_allocation_tail(*case.inputs, case.compute)
    assert calls == ["candidate", "space"]
    assert progressive.read(trial / "candidate.json") == receipts["candidate"]
    result = tail.run_allocation_tail(*case.inputs, case.compute)
    assert result[1]["passed"] and result[1]["net"] == 133050
    assert tail.replay_allocation_tail(*case.inputs) == result
    assert calls == ["candidate", "space", "space", "reference", "control"]
    progressive.record(trial / "control.json", {**receipts["control"], "passed": False})
    with pytest.raises(ValueError, match="saved allocation control continuation"):
        tail.replay_allocation_tail(*case.inputs)


def test_capped_candidate_rejection_is_terminal_and_skips_the_reference(capped_miss, monkeypatch):
    case, calls = capped_miss, []

    def rejected(root, work, plan, compute, role):
        calls.append(role)
        step = plan["start"] + 250
        return {"passed": False, "infeasible_at": step, "window": [evaluation(step, .8320)], "checkpoint": "verified-rejection"}

    monkeypatch.setattr(case.tail, "arm", rejected)
    monkeypatch.setattr(case.tail, "reference", lambda *a: pytest.fail("a rejected candidate cannot open the reference"))
    assert case.tail.run_allocation_tail(*case.inputs, case.compute) is None
    assert case.tail.run_allocation_tail(*case.inputs, case.compute) is None
    assert not case.tail.can_allocation_tail(*case.inputs, case.compute.remaining_seconds)
    assert calls == ["candidate"]


@pytest.mark.parametrize("passes", [False, True])
def test_accuracy_only_stop_registers_one_same_mask_lower_dropout_pair(capped_miss, monkeypatch, passes):
    case = capped_miss
    tail, progressive = case.tail, case.progressive
    calls = []
    receipts = {}

    def train_arm(root, work, plan, compute, role):
        attempt = plan["attempt"]
        calls.append((attempt, role))
        assert plan["start"] == case.stage.end and plan["lr"] == case.stage.floor_lr
        assert plan["sources"]["candidate"] == case.inputs[-1]["candidate"]["checkpoint"]
        assert plan["net"] == 133050
        name = tail.tail_run(plan, role)
        endpoint = plan["end"]
        if attempt == "allocation":
            assert "model_drop_rate" not in plan
            endpoint = plan["start"] + 250
        else:
            outcome = progressive.read(case.work / tail.DIRECTORY / "result.json")
            assert plan["model_drop_rate"] == .1 and plan["rejected_allocation_tail_sha256"] == progressive.recipe_digest(outcome)
            if not passes:
                endpoint = plan["start"] + 250
        accepted = endpoint == plan["end"]
        tip = root / name / "ckpt" / f"step_{endpoint:08d}"
        receipt = {"checkpoint": str(tip), "passed": accepted, "window": [
            evaluation(step, .836 if accepted else .8338) for step in range(plan["start"] + 250, endpoint + 1, 250)
        ]}
        if not accepted:
            receipt["infeasible_at"] = endpoint
        receipts[tip] = receipt
        return receipt

    monkeypatch.setattr(tail, "arm", train_arm)
    monkeypatch.setattr(tail, "complete_checkpoint", lambda run, step: run / "ckpt" / f"step_{step:08d}")
    monkeypatch.setattr(tail, "verify_tail", lambda tip, plan, role: receipts[tip])
    monkeypatch.setattr(tail, "check_resources", lambda *a, **k: None)
    monkeypatch.setattr(tail, "reference", lambda *args: calls.append("reference"))
    monkeypatch.setattr(tail, "verify_prefix", lambda *a: None)
    monkeypatch.setattr(tail, "pair_result", lambda plan, state, candidate, control: {"candidate": candidate, "control": control,
                                                                                 "passed": True, "net": 133050})
    assert tail.can_allocation_tail(*case.inputs, case.compute.remaining_seconds)
    result = tail.run_allocation_tail(*case.inputs, case.compute)
    assert calls[:2] == [("allocation", "candidate"), (tail.LOW_DROPOUT, "candidate")]
    if passes:
        assert result[0]["attempt"] == tail.LOW_DROPOUT and result[1]["passed"]
        assert calls[2:] == ["reference", (tail.LOW_DROPOUT, "control")]
        assert tail.replay_allocation_tail(*case.inputs) == result
    else:
        assert result is None and len(calls) == 2
        assert not tail.can_allocation_tail(*case.inputs, case.compute.remaining_seconds)
        assert tail.run_allocation_tail(*case.inputs, case.compute) is None
        assert len(calls) == 2
