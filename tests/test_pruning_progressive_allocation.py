"""Exercise the candidate-first allocation experiment and its immutable receipts."""

import hashlib
import importlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest


def write_metrics(run, rows):
    run.mkdir(exist_ok=True)
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def holdout_row(step, top1, loss):
    return {"kind": "holdout", "step": step, "top1": top1, "loss": loss, "t": time.time(),
            "evaluator": "deterministic_eager"}


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    progressive, reanchor, allocation = (importlib.import_module(f"pruning_{name}") for name in (
        "progressive", "progressive_reanchor", "progressive_allocation",
    ))
    full = progressive.Stage(1097250, 15, 12672, 3.75e-6)
    small = replace(full, target=6336)
    deadline = time.time() + 18000
    state = {"checkpoint": str(tmp_path / "accepted" / f"step_{full.start:08d}"), "cycle": 404, "step": full.start}
    work = tmp_path / "cycle_405/progressive_v3"
    prior = work / reanchor.ATTEMPT
    prior.mkdir(parents=True)
    original = {"cycle": 405, "work": "progressive_v3", "source": state["checkpoint"], "parent": state["checkpoint"],
                "candidate_first": True, "stop_infeasible": True, "decision_holdout_only": True, "checkpoint_every": 2000,
                "stage": asdict(full), "deadline": deadline, "total": 295889472, "max_loss": .69, "min_top1": .835}
    fallback = {**original, "stage": asdict(small), "reused_reserve_calibration_sha256": "smaller-dose"}

    def rejected(plan, stage, attempt, step):
        name = progressive.arm_name(tmp_path, plan, f"candidate_{attempt}", moving=True)
        sha = progressive.recipe_digest(plan)
        arm = {"run": name, "checkpoint": str(tmp_path / name / "ckpt" / f"step_{step:08d}"), "infeasible_at": step,
               "plan_sha256": sha, "stage": asdict(stage), "passed": False}
        decision = {"stage": asdict(stage), "plan_sha256": sha, "passed": False, "candidate": arm,
                    "control": progressive.SKIPPED_CONTROL, "paired": [], "mask_net": 0, "net": 0}
        progressive.record(work / f"progressive_candidate_{attempt}.json", arm)
        progressive.record(work / f"progressive_attempt_{attempt}.json", decision)
        return tmp_path / name, decision

    large_run, primary = rejected(original, full, 0, full.window[1])
    small_run, lowered = rejected(fallback, small, reanchor.ATTEMPT, small.window[0])
    probe_plan, probe = {"rejections": [progressive.recipe_digest(primary)]}, {"passed": False, "checkpoint": "probe-checkpoint"}
    progressive.record(prior / "probe.json", probe)
    progressive.record(prior / reanchor.FALLBACK_RESULT, {**reanchor._failure(probe_plan, probe),
                                                        "decision_sha256": progressive.recipe_digest(lowered)})

    def observe(*, concentration=.35, small_top1=.8338, full_rejected_top1=.8349, small_loss=.626649):
        rows = []
        for step in full.cut_steps:
            count = 2418 if step == full.start else round(full.target * concentration)
            rows.append({"kind": "prune", "step": step, "pos_n": full.target, "neg_n": 0, "pos_sum": .00488964,
                         "layer_removed": {"blocks.2.0.conv.weight": count, "blocks.3.0.conv.weight": full.target - count}})
        for step, top1, loss in zip(full.window[:2], (.8353, full_rejected_top1), (.6286235, .6287554), strict=True):
            rows.extend(({"kind": "recovery_weight_average", "step": step}, holdout_row(step, top1, loss)))
        write_metrics(large_run, rows)
        write_metrics(small_run, [holdout_row(small.window[0], small_top1, small_loss)])

    observe()
    progressive.record(large_run / "config.json", {"init": {"ckpt": state["checkpoint"]}, "prune": {"enabled": True},
                       "defrost": {"enabled": True}, "optim": {"lr": full.lr, "schedule": "linear_tail_recovery"},
                       "train": {"steps": full.end - full.start, "moving_recovery_average_start": full.average_from,
                                 "deterministic_recovery_holdout": True}})
    calibration = work / "calibration_0"
    calibration.mkdir()
    pack = calibration / "calibration.pt"
    pack.write_bytes(b"the verified 12672-weight opening")
    manifest = {"source": state["checkpoint"], "target": full.target, "training_images": 8000, "training_screen": {"images": 1024},
                "initial_cut": {"pos_n": full.target, "pos_sum": .00488964, "neg_n": 0}, "budget": .05,
                "sha256": hashlib.sha256(pack.read_bytes()).hexdigest()}
    progressive.record(calibration / "calibration.json", manifest)

    def verify_small(root, plan, stage, arm, *, moving):
        assert root == tmp_path and plan == fallback and stage == small and arm == lowered["candidate"] and moving

    monkeypatch.setattr(allocation, "verify_arm", verify_small)
    return SimpleNamespace(progressive=progressive, reanchor=reanchor, allocation=allocation, full=full, small=small, work=work,
                           inputs=(tmp_path, work, state, original, probe_plan, probe, fallback), observe=observe,
                           manifest=manifest, pack=pack, compute=SimpleNamespace(deadline=deadline, remaining_seconds=18000))


@pytest.mark.parametrize("observations", [
    {"concentration": .28}, {"small_top1": .8344}, {"small_top1": .834}, {"small_loss": .629},
    {"full_rejected_top1": .8339}, {"full_rejected_top1": .8352},
])
def test_allocation_requires_concentrated_cuts_and_a_worse_smaller_dose(comparison, observations):
    case = comparison
    case.observe(**observations)
    assert case.allocation.expected_plan(*case.inputs) is None
    assert case.allocation.run_allocation(*case.inputs, case.compute) is None
    assert not (case.work / case.allocation.ATTEMPT).exists()


def test_allocation_requires_budget_for_a_fresh_pair_and_refuses_a_conflicting_control(comparison):
    case = comparison
    allocation, progressive = case.allocation, case.progressive
    case.compute.remaining_seconds = progressive.stage_budget_seconds(case.full)
    assert allocation.run_allocation(*case.inputs, case.compute) is None
    assert not (case.work / allocation.ATTEMPT).exists()
    root = case.inputs[0]
    plan = allocation.expected_plan(*case.inputs)
    name = progressive.arm_name(root, plan, f"control_{case.full.control_key}", moving=False)
    (root / name).mkdir()
    with pytest.raises(ValueError, match="conflicts with an existing run or receipt"):
        allocation.registered_plan(*case.inputs)


def test_allocation_reuses_verified_opening_and_replays_committed_pair_once(comparison, monkeypatch):
    case = comparison
    progressive, allocation, reanchor = case.progressive, case.allocation, case.reanchor
    trial = case.work / allocation.ATTEMPT
    plan = allocation.expected_plan(*case.inputs)
    assert plan["original_stage2_fraction"] == pytest.approx(.35, abs=1 / case.full.target)
    assert plan["live_stage2_cut_fraction"] == .18 and plan["stage"] == asdict(case.full)
    assert plan["reused_primary_calibration_sha256"] == progressive.recipe_digest(case.manifest)
    assert "reused_reserve_calibration_sha256" not in plan
    assert plan["source"] == plan["parent"] == case.inputs[2]["checkpoint"]
    calls = []

    def verify_decision(root, plan, state, stage, candidate, control):
        return {"plan_sha256": progressive.recipe_digest(plan), "stage": asdict(stage), "passed": True,
                "net": stage.nominal_net, "candidate": candidate, "control": control}

    def run_pair(root, work, registered, state, stage, compute, attempt):
        assert work == trial and plan == registered and stage == case.full and attempt == allocation.ATTEMPT
        calls.append(attempt)
        arms = []
        for label, identity, moving in ((f"candidate_{attempt}", asdict(stage), True),
                                        (f"control_{stage.control_key}", stage.control_key, False)):
            run = progressive.arm_name(root, registered, label, moving=moving)
            receipt = {"run": run, "checkpoint": str(root / run / "ckpt" / f"step_{stage.end:08d}"),
                       "window": [holdout_row(step, .8362, .625) for step in stage.window], "passed": True,
                       "stage": identity, "plan_sha256": progressive.recipe_digest(registered)}
            progressive.record(work / f"progressive_{label}.json", receipt)
            arms.append(receipt)
        progressive.record(work / allocation.PAIR, verify_decision(root, registered, state, stage, *arms))
        raise InterruptedError("after the durable paired result")

    monkeypatch.setattr(allocation, "run_attempt", run_pair)
    monkeypatch.setattr(reanchor, "verify_decision", verify_decision)
    with pytest.raises(InterruptedError, match="durable paired result"):
        allocation.run_allocation(*case.inputs, case.compute)
    result = allocation.run_allocation(*case.inputs, case.compute)
    assert result[:2] == (plan, case.full) and result[2]["net"] == 133050
    assert allocation.replay_allocation(*case.inputs) == result
    assert allocation.run_allocation(*case.inputs, case.compute) == result
    assert calls == [allocation.ATTEMPT]
    decision = progressive.read(trial / allocation.PAIR)
    progressive.record(trial / allocation.PAIR, {**decision, "net": 1})
    with pytest.raises(ValueError, match="did not pass the registered comparison"):
        allocation.replay_allocation(*case.inputs)


def test_allocation_does_not_repeat_a_failed_pair_or_accept_changed_calibration(comparison, monkeypatch):
    case = comparison
    allocation, progressive = case.allocation, case.progressive
    trial = case.work / allocation.ATTEMPT
    calls = []

    def reject(root, work, plan, state, stage, compute, attempt):
        calls.append(attempt)
        progressive.record(work / allocation.PAIR, {
            "passed": False, "plan_sha256": progressive.recipe_digest(plan), "stage": asdict(stage),
            "candidate": {"passed": False, "reason": "stage 2 did not fill"}, "control": progressive.SKIPPED_CONTROL,
        })

    monkeypatch.setattr(allocation, "run_attempt", reject)
    assert allocation.run_allocation(*case.inputs, case.compute) is None
    assert progressive.read(trial / allocation.RESULT)["passed"] is False
    assert allocation.run_allocation(*case.inputs, case.compute) is None
    root, work, state, original, probe_plan, _, fallback = case.inputs
    assert not allocation.can_allocate(root, work, state, original, probe_plan, fallback, 18000)
    assert calls == [allocation.ATTEMPT]
    case.pack.write_bytes(b"changed")
    with pytest.raises(ValueError, match="lost its verified evidence"):
        allocation.replay_allocation(*case.inputs)
