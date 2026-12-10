import hashlib
import importlib
import json
import subprocess
import time
from pathlib import Path
from threading import Event

import pytest
import torch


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


def test_replay_c385_c386_does_not_count_completed_rejections_as_incomplete(policy, tmp_path):
    option = {"start_cycle": 384, "source": "c384", "incumbent": 66000, "challenger": 76000,
              "started_at": 1000, "deadline": 360000}
    total = 295889472
    state = {"cycle": 384, "checkpoint": "c384", "accepted_at": 1000, "live_weights": 121939395,
             "deadline_policy": {"dose": {"target": 66000}}}
    for cycle, reserve, net in ((385, 52800, 554400), (386, 66000, 693000)):
        seen = []

        def evaluate(target, baseline, seen=seen, reserve=reserve, state=state, net=net, cycle=cycle):
            seen.append(target)
            if target != reserve:
                return None, "holdout", 0
            return {"source": state["checkpoint"], "target": target, "net": net, "seconds": 1500,
                    "run": f"c{cycle}", "step": cycle * 250, "calibration_seconds": 120}, "matched holdout", 1400

        work = tmp_path / f"cycle_{cycle}"
        work.mkdir()
        arm, result = policy.run_window(tmp_path, work, state, option, total, state["accepted_at"], 360000, evaluate)
        assert seen == [state["deadline_policy"]["dose"]["target"], 76000, reserve]
        assert arm["target"] == reserve and result["incomplete_trials"] == 0
        assert result["comparison_completed"] and not result["comparison_qualified"]
        assert result["qualification"] == "reserve_passed"
        state = {**state, "cycle": cycle, "checkpoint": f"c{cycle}", "accepted_at": state["accepted_at"] + 3400,
                 "live_weights": state["live_weights"] - net,
                 "deadline_policy": {"dose": {"target": reserve}, "sustained": result}}
    assert state["live_weights"] == 120691995
    next_plan = policy.plan_window(tmp_path, state, option, total, state["accepted_at"], 360000)
    assert next_plan["phase"] == "comparison" and next_plan["pace"] is None


def registered_fixture():
    state = {"cycle": 386, "checkpoint": "c386", "step": 1031750, "accepted_at": 900,
             "live_weights": 120691995, "deadline_policy": {"dose": {"target": 66000}}}
    option = {"version": 2, "start_cycle": 386, "source": "c386", "started_at": 1000, "deadline": 360000,
              "incumbent": {"target": 66000}, "challenger": {"target": 66000, "return_step_divisor": 2},
              "reserve": {"target": 52800}}
    return state, option


def recorded_arm(policy, work, state, recipe, label, *, seconds=1500, method="curvature", cadence=15,
                 ratio=.30, schedule=None, budget=.05, live_offset=0):
    directory = work / f"bounded_{label}_{method}"
    directory.mkdir(exist_ok=True)
    step = state["step"] + 1250
    run = f"fast_c{state['cycle']+1:03d}_deadline_{directory.name}"
    target = recipe["target"]
    restored = round(ratio * target)
    net = cadence * (target - restored) - live_offset
    arm = {"source": state["checkpoint"], "target": target, "net": net, "seconds": seconds,
           "run": run, "checkpoint": str(work.parent / run / "ckpt" / f"step_{step:08d}"), "step": step,
           "mode": method, "cut_cadence": cadence, "defrost_ratio": ratio,
           "defrost_restore_fraction": recipe["restore_fraction"],
           "defrost_return_step_divisor": recipe["return_step_divisor"],
           "cuts": [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": .001}] * cadence,
           "defrosts": [{"restored": restored}] * cadence}
    pairs = [{"step": pos, "ce_gap": .635 - .63, "top1_gap": .835 - .84, "passed": True}
             for pos in range(step - 500, step + 1, 250)]
    pair = {"source": arm["source"], "checkpoint": arm["checkpoint"], "passed": True, "window": pairs,
            "first_control_per_step": True,
            "controls": [{"source": arm["source"], "checkpoint": "control", "end": step,
                          "mask_positions_verified": True}]}
    if schedule is not None:
        pair["controls"][0]["control_schedule"] = pair["control_schedule"] = schedule
    policy.record(directory / "arm.json", arm)
    policy.record(work / f"{run}_pair.json", pair)
    return {**arm, "calibration_seconds": 120}


def test_equal_doses_resume_only_the_unfinished_recipe(policy, tmp_path):
    state, option = registered_fixture()
    parent = {"checkpoint_sha256": "a" * 64, "seed": 0, "split": "holdout", "precision": "bf16",
              "control": {"control_schedule": {"profile": "early"}}, "method": "curvature",
              "cut_cadence": 15, "defrost_ratio": .30}
    seen = []

    def evaluate(recipe, label):
        seen.append((recipe["target"], recipe["return_step_divisor"], label))
        if recipe["return_step_divisor"] == 2 and len(seen) == 2:
            raise InterruptedError
        arm = recorded_arm(policy, tmp_path, state, recipe, label, seconds=1500 if len(seen) == 1 else 1200,
                           schedule={"profile": "early"}, live_offset=20)
        return arm, "matched holdout", 1400 if len(seen) == 1 else 0

    def run(identity=parent, now=1100):
        return policy.run_window(tmp_path, tmp_path, state, option, 295889472, now, 360000, evaluate,
                                 identity=identity)

    with pytest.raises(InterruptedError):
        run()
    with pytest.raises(ValueError, match="identity"):
        run({**parent, "checkpoint_sha256": "b" * 64})
    chosen, result = run(now=1150)
    assert [row[:2] for row in seen] == [(66000, 1), (66000, 2), (66000, 2)]
    assert seen[0][2] != seen[1][2] == seen[2][2]
    assert chosen["run"].endswith(seen[1][2] + "_curvature")
    assert result["comparison_qualified"] and result["pilot_anchor"] == 387
    assert result["common_control_seconds"] == 1400
    assert result["winner_recipe"]["return_step_divisor"] == 2
    _, accepted = policy.registered_winner(tmp_path, state, result)
    assert accepted == chosen
    assert run(now=1300) == (chosen, result)
    assert len(seen) == 3
    journal = tmp_path / "sustained_arms.json"
    saved = policy.read_receipt(journal)
    original = saved["arms"][0]["candidate"]
    saved["arms"][0]["candidate"] = saved["arms"][1]["candidate"]
    policy.record(journal, saved)
    with pytest.raises(ValueError, match="registered pruning"):
        run()
    saved["arms"][0]["candidate"] = original
    policy.record(journal, saved)
    pair = tmp_path / f"{chosen['run']}_pair.json"
    proof = policy.read_receipt(pair)
    proof["window"][0]["ce_gap"] = .006
    policy.record(pair, proof)
    with pytest.raises(ValueError, match="registered pruning"):
        run()
    assert len(seen) == 3


def test_early_average_has_its_own_registered_journal_and_pilot_anchor(policy, tmp_path):
    state, option = registered_fixture()
    work = tmp_path / "cycle_387"
    work.mkdir()
    old_plan = {"old": "completed non-averaged comparison"}
    policy.record(work / "sustained_plan.json", old_plan)
    parent = {"control": {}, "method": "curvature", "cut_cadence": 15, "defrost_ratio": .30,
              "averaging": {"start": state["step"] + 1000, "end": state["step"] + 2250, "interval": 250},
              "common_control_seconds": 1200}
    doses = []

    def evaluate(recipe, label):
        doses.append(recipe["target"])
        arm = recorded_arm(policy, work, state, recipe, label)
        raw = work / f"bounded_{label}_curvature/arm.json"
        values = {"recovery_weight_average_every": 250, "moving_recovery_average_offset": 1000,
                  "recovery_ceiling_updates": 2250}
        step = state["step"] + 1750
        checkpoint = str(Path(arm["checkpoint"]).with_name(f"step_{step:08d}"))
        arm.update(values, step=step, checkpoint=checkpoint)
        policy.record(raw, {key: value for key, value in arm.items() if key != "calibration_seconds"})
        pairs = [{"step": at, "ce_gap": .003, "top1_gap": 0., "passed": True}
                 for at in range(step - 500, step + 1, 250)]
        policy.record(work / f"{arm['run']}_pair.json", {"source": state["checkpoint"], "checkpoint": checkpoint,
                      "passed": True, "window": pairs, "averaging_start": parent["averaging"]["start"],
                      "control_coverage_end": parent["averaging"]["end"], "control_prefix": state["checkpoint"],
                      "control": "averaged_reference"})
        return arm, "matched holdout", 0

    chosen, result = policy.run_window(tmp_path, work, state, option, 295889472, 1100, 360000, evaluate,
                                       identity=parent)
    assert doses == [66000]
    assert result["comparison_qualified"] and result["pilot_anchor"] == 387
    assert result["qualification"] == "early_average_passed" and result["common_control_seconds"] == 1200
    assert policy.read_receipt(work / "sustained_plan.json") == old_plan
    assert policy.registered_winner(work, state, result)[1] == chosen
    assert policy.run_window(tmp_path, work, state, option, 295889472, 1120, 360000, evaluate, identity=parent) == (chosen, result)
    assert doses == [66000]


def test_cutoff_accepts_only_the_observed_commit_of_a_registered_receipt(policy, tmp_path, monkeypatch):
    acceptance = {"accepted_at": 95, "checkpoint": "candidate"}
    monkeypatch.setattr(policy.time, "time", lambda: 101)
    assert not policy.committed_before(tmp_path, acceptance, 100)
    assert not (tmp_path / "sustained_acceptance_commit.json").exists()
    monkeypatch.setattr(policy.time, "time", lambda: 96)
    assert not policy.committed_before(tmp_path, acceptance, 100, cutoff=100)
    assert policy.committed_before(tmp_path, acceptance, 100)
    assert not policy.committed_before(tmp_path, acceptance, 100, cutoff=95)
    assert policy.committed_before(tmp_path, acceptance, 100, cutoff=100)
    with pytest.raises(ValueError, match="witness"):
        policy.committed_before(tmp_path, {**acceptance, "checkpoint": "different"}, 100, cutoff=100)


@pytest.mark.parametrize("event", ["missing_policy", "missing_recovery", "unwitnessed", "witnessed", "resumed"])
def test_averaged_acceptance_recovers_at_the_root_cursor_and_cutoff(policy, tmp_path, monkeypatch, event):
    fast = importlib.import_module("fast_pruning")
    bounded = importlib.import_module("pruning_bounded")
    monkeypatch.setattr(fast, "RUNS", tmp_path / "locks")
    monkeypatch.setattr(bounded, "run_cycle", lambda *args: pytest.fail("the saved arm must not run again"))
    clock = [7900]
    monkeypatch.setattr(policy.time, "time", lambda: clock[0])
    total, halted, deadline = 1000, 200, 8000
    state, option = registered_fixture()
    start = state["step"]
    boundary, finish, coverage = start + 500, start + 1250, start + 1750
    outcome = {"status": "passed", "offset": 750, "censored": False}

    def snapshot(checkpoint, step, masked, tracker=None):
        checkpoint.mkdir(parents=True)
        mask = torch.arange(total) < masked
        torch.save({"masks": [mask]}, checkpoint / "halt.pt")
        for component in ("model", "optimizer", "scheduler", "collector"):
            (checkpoint / f"{component}.pt").touch()
        policy.record(checkpoint / "meta.json", {"step": step, "tracker": tracker})

    def metrics(run, score, loss, coverage, *, extra=()):
        observations = {step: {"kind": "holdout", "step": step, "top1": score, "loss": loss}
                        for step in range(boundary + 250, coverage + 1, 250)}
        lines = [row for step, holdout in observations.items()
                 for row in ({"kind": "recovery_weight_average", "step": step}, holdout)]
        (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (*lines, *extra)))
        return observations

    parent = tmp_path / "parent" / "ckpt" / f"step_{start:08d}"
    control = tmp_path / "control" / "ckpt" / f"step_{coverage:08d}"
    snapshot(parent, start, halted)
    snapshot(control, coverage, halted)
    state.update(checkpoint=str(parent), initial=str(parent), live_weights=total-halted,
                 compression=total/(total-halted), holdout={"top1": .84, "loss": .63},
                 deadline_policy={"dose": {"target": 4}})
    option.update(source=str(parent), deadline=deadline, incumbent={"target": 4},
                  challenger={"target": 4, "return_step_divisor": 2}, reserve={"target": 3})
    policy.record(control.parents[1] / "config.json", {"train": {"fixed_recovery_average_start": boundary}})
    metrics(control.parents[1], .84, .63, coverage)
    work = tmp_path / f"cycle_{state['cycle']+1:03d}"
    work.mkdir()
    identity = {"control": {}, "method": "curvature", "cut_cadence": 15, "defrost_ratio": .30,
                "averaging": {"start": boundary, "end": coverage, "interval": 250}, "common_control_seconds": 1200}

    def evaluate(recipe, label):
        arm = recorded_arm(policy, work, state, recipe, label)
        arm.update(recovery_weight_average_every=250, moving_recovery_average_offset=boundary-start,
                   recovery_ceiling_updates=coverage-start)
        directory = work / f"bounded_{label}_curvature"
        policy.record(directory / "arm.json", {key: value for key, value in arm.items() if key != "calibration_seconds"})
        pair_path = work / f"{arm['run']}_pair.json"
        pair = policy.read_receipt(pair_path)
        pair.update(averaging_start=boundary, control_prefix=str(parent), control_coverage_end=coverage, control=str(control))
        policy.record(pair_path, pair)
        return arm, "matched holdout", 0

    chosen, decision = policy.run_window(tmp_path, work, state, option, total, 1100, deadline, evaluate, identity=identity)
    live = state["live_weights"] - chosen["net"]
    ratio = total / live
    candidate = Path(chosen["checkpoint"])
    snapshot(candidate, finish, total-live, {fast.RECOVERY_DECISION: outcome})
    policy.record(candidate.parents[1] / "config.json", {"train": {}})
    observed = metrics(candidate.parents[1], .835, .635, finish,
                       extra=({"kind": "sparsity", "step": finish, "compression": ratio},))
    accepted = {**state, "cycle": state["cycle"] + 1, "step": finish, "checkpoint": str(candidate),
                "previous_checkpoint": str(parent), "accepted_at": 7800, "live_weights": live,
                "net_removed": chosen["net"], "compression": ratio, "holdout": observed[finish],
                "cycle_compute_seconds": 3100.,
                "recovery_horizon": {"status": "passed", "checkpoint": str(candidate), "outcome": outcome,
                                     "recipe": {"min_top1": .835, "max_loss": .690}},
                "deadline_policy": {"sustained": policy.published_sustained_policy(decision)}}
    rejected = {"missing_policy": "missing its registered pruning policy", "missing_recovery": "missing recovery evidence"}
    if event == "missing_policy":
        accepted["deadline_policy"]["sustained"].pop("registration_sha256")
    elif event == "missing_recovery":
        accepted.pop("recovery_horizon")
    settings = {"bounded_pruning": True, "prunable_weights": total}
    rollback = tmp_path / "bounded_pruning" / "rollback"
    rollback.mkdir(parents=True)
    cursor, receipt = tmp_path / "accepted.json", work / "accepted.json"
    receipts = {cursor: state, receipt: accepted, rollback / "accepted.json": state,
                work / "bounded_settings.json": settings, tmp_path / "settings.json": settings,
                tmp_path / "status.json": {"state": "running", "deadline": deadline}}
    for path, data in receipts.items():
        policy.record(path, data)
    witness = work / "sustained_acceptance_commit.json"
    if event == "witnessed":
        assert policy.committed_before(work, accepted, deadline)
    elif event in rejected or event == "resumed":
        expected = 21 if event in rejected else 0
        for _ in range(2):
            assert fast.run_campaign(parent, tmp_path, accepted["cycle"]) == expected

    promoted = event in ("resumed", "witnessed")
    before_witness = witness.read_bytes() if promoted else None
    expected_state = accepted if promoted else state
    for now in (8100, 8300):
        clock[0] = now
        report = bounded.save_cutoff_report(tmp_path, now, deadline)
        frozen = policy.read_receipt(report)
        assert frozen["cycle"] == expected_state["cycle"] and frozen["checkpoint"] == expected_state["checkpoint"]
        assert policy.read_receipt(cursor) == expected_state
        assert frozen["rollout"]["net"] == (chosen["net"] if promoted else 0)
        if event in rejected:
            assert rejected[event] in frozen["pending_acceptance_error"]
    assert policy.read_receipt(receipt) == accepted
    if promoted:
        assert witness.read_bytes() == before_witness
    else:
        assert not witness.exists()


def test_acceptance_checks_physical_dose_with_trainable_zeros(policy, tmp_path, monkeypatch):
    deadline = importlib.import_module("pruning_deadline")
    bounded = importlib.import_module("pruning_bounded")
    parent, candidate = [tmp_path / label / "ckpt" / "step_01000000" for label in ("parent", "candidate")]
    for path, mask in ((parent, [True, False, False, False, False, False]),
                       (candidate, [True, True, True, False, False, False])):
        path.mkdir(parents=True)
        torch.save({"masks": [torch.tensor(mask)]}, path / "halt.pt")
    steps = (999500, 999750, 1000000)
    observed = {step: {"loss": .635, "top1": .835} for step in steps}
    reference = {step: {"loss": .63, "top1": .84} for step in steps}
    passed, window = deadline.matched_window(observed, reference, steps[-1])
    assert passed
    arm = {"checkpoint": str(candidate), "step": steps[-1], "net": 1, "run": "candidate",
           "cuts": [{"pos_n": 3}], "defrosts": [{"restored": 1}]}
    policy.record(tmp_path / "candidate_pair.json", {"controls": [], "window": window})
    monkeypatch.setattr(policy, "registered_winner", lambda *_: ({"deadline": 100}, arm))
    monkeypatch.setattr(deadline, "holdout", lambda _: observed)
    monkeypatch.setattr(bounded, "control_reference", lambda _: reference)
    state = {"checkpoint": str(parent), "live_weights": 4}
    assert deadline.verify_registered_acceptance(tmp_path, state, {}, candidate, steps[-1], 6, 3, 1) == 100
    arm["cuts"][0]["pos_n"] = 2
    with pytest.raises(ValueError, match="physical mask"):
        deadline.verify_registered_acceptance(tmp_path, state, {}, candidate, steps[-1], 6, 3, 1)


@pytest.mark.parametrize("mode", ["prefix", "tail", "ready_early", "ready_late", "deterministic_tail"])
@pytest.mark.parametrize("stage", [173000, 173500])
def test_staged_acceptance_rechecks_the_exact_committed_reference(policy, tmp_path, monkeypatch, mode, stage):
    deadline = importlib.import_module("pruning_deadline")
    start, boundary, end = 170000, 172250, 174000
    ready = mode.startswith("ready_")
    step = end if mode in ("tail", "ready_late", "deterministic_tail") else boundary + 750
    coverage = stage if mode == "prefix" else end
    protocol = {"deterministic_recovery_holdout": True} if mode == "deterministic_tail" else {}
    evaluator = {"evaluator": "deterministic_eager"} if protocol else {}
    parent, control, candidate = [tmp_path / label / "ckpt" / f"step_{at:08d}" for label, at in
                                  (("parent", start), ("control", coverage), ("candidate", step))]
    for path, mask in ((parent, [True, False, False]), (control, [True, False, False]), (candidate, [True, True, False])):
        path.mkdir(parents=True)
        torch.save({"masks": [torch.tensor(mask)]}, path / "halt.pt")
    for component in ("model", "optimizer", "collector", "scheduler"):
        (control / f"{component}.pt").touch()
    policy.record(control / "meta.json", {"step": coverage})
    prefix = [{"step": at, "loss": .63, "top1": .839} for at in range(boundary + 250, stage + 1, 250)]
    rows = prefix + [{"step": at, "loss": .631, "top1": .840} for at in range(stage + 250, coverage + 1, 250)]
    evaluation = [{"step": at, "loss": .634, "top1": .838} for at in range(step - 500, step + 1, 250)]
    config = candidate.parents[1] / "config.json"
    candidate_training = {"recovery": {"paired_holdout": rows}, **({} if ready else {"staged_endpoint": stage}), **protocol}
    policy.record(config, {"train": candidate_training})
    policy.record(control.parents[1] / "config.json", {"train": {"fixed_recovery_average_start": boundary, **protocol}})
    for run, observations in ((control.parents[1], rows), (candidate.parents[1], evaluation)):
        events = [event for row in observations for event in ({"step": row["step"], "kind": "recovery_weight_average"},
                                                              {**row, "kind": "holdout", **evaluator})]
        if mode == "prefix" and run == control.parents[1]:
            events.append({"step": stage + 250, "kind": "safety_stop"})
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n")
    passed, window = deadline.matched_window({r["step"]: r for r in evaluation}, {r["step"]: r for r in rows}, step)
    assert passed
    pair = {"source": str(parent), "averaging_start": boundary, "control_prefix": str(parent),
            "control_coverage_end": coverage, "control": str(control), "checkpoint": str(candidate),
            "passed": True, "window": window}
    policy.record(tmp_path / "candidate_pair.json", pair)
    arm = {"checkpoint": str(candidate), "step": step, "net": 1, "run": "candidate", "paired_holdout": prefix,
           "cuts": [{"pos_n": 1}], "defrosts": []}
    if ready:
        arm["full_reference_at_launch"] = True
    plan = {"deadline": 100, "registration": {}, "identity": {"control": {},
            "averaging": {"start": boundary, "end": end, "staged_endpoint": stage, "interval": 250, **protocol}}}
    monkeypatch.setattr(policy, "registered_winner", lambda *_: (plan, arm))
    state = {"checkpoint": str(parent), "live_weights": 2, "step": start}
    args = (tmp_path, state, {}, candidate, step, 3, 1, 1)
    assert deadline.verify_registered_acceptance(*args) == 100
    if protocol:
        for run in (candidate.parents[1], control.parents[1]):
            metrics = run / "metrics.jsonl"
            original = metrics.read_text()
            metrics.write_text(original.replace('"evaluator": "deterministic_eager"', '"evaluator": "compiled"'))
            with pytest.raises(ValueError, match="original averaged holdouts"):
                deadline.verify_registered_acceptance(*args)
            metrics.write_text(original)

    policy.record(config, {"train": {**candidate_training,
                  "recovery": {"paired_holdout": [{**rows[0], "loss": .632}, *rows[1:]]}}})
    with pytest.raises(ValueError, match="registered reference coverage"):
        deadline.verify_registered_acceptance(*args)

    policy.record(tmp_path / "candidate_pair.json", {**pair, "control_coverage_end": end if mode == "prefix" else stage})
    with pytest.raises(ValueError, match="registered pruning arm"):
        deadline.verify_registered_acceptance(*args)


def test_tail_acceptance_requires_the_same_positions_as_the_completed_cut(policy, tmp_path, monkeypatch):
    deadline = importlib.import_module("pruning_deadline")
    bounded = importlib.import_module("pruning_bounded")
    step = 1000000
    parent, cut, tail = [tmp_path / label / "ckpt" / f"step_{at:08d}"
                         for label, at in (("parent", step - 1250), ("cut", step - 250), ("tail", step))]
    original_mask = [True, True, True, False, False, False]
    for path, mask in ((parent, [True, False, False, False, False, False]), (cut, original_mask), (tail, original_mask)):
        path.mkdir(parents=True)
        torch.save({"masks": [torch.tensor(mask)]}, path / "halt.pt")
    policy.record(tail.parents[1] / "config.json", {"init": {"ckpt": str(cut)}})
    reference = {at: {"loss": .63, "top1": .84} for at in range(step - 750, step + 1, 250)}
    observed = {at: {"loss": .634, "top1": .84} for at in reference}
    observed[step - 750]["loss"] = .636
    for name, at in (("cut", step - 250), ("tail", step)):
        _, window = deadline.matched_window(observed, reference, at)
        policy.record(tmp_path / f"{name}_pair.json", {"controls": [], "window": window})
    arm = {"checkpoint": str(tail), "step": step, "net": 2, "run": "tail",
           "cuts": [{"pos_n": 3}], "defrosts": [{"restored": 1}]}
    monkeypatch.setattr(policy, "registered_winner", lambda *_: ({"deadline": 100}, arm))
    monkeypatch.setattr(deadline, "holdout", lambda _: observed)
    monkeypatch.setattr(bounded, "control_reference", lambda _: reference)
    state = {"checkpoint": str(parent), "live_weights": 5}
    winner = {"tail": {"candidate": arm, "request": {"checkpoint": str(cut), "step": step - 250}}}
    assert deadline.verify_registered_acceptance(tmp_path, state, winner, tail, step, 6, 3, 2) == 100
    torch.save({"masks": [torch.tensor([True, True, False, True, False, False])]}, tail / "halt.pt")
    with pytest.raises(ValueError, match="original mask"):
        deadline.verify_registered_acceptance(tmp_path, state, winner, tail, step, 6, 3, 2)


def test_midpoint_promotion_rechecks_the_reference_mask_and_matched_rows(policy, tmp_path, monkeypatch):
    deadline = importlib.import_module("pruning_deadline")
    bounded = importlib.import_module("pruning_bounded")
    midpoint = importlib.import_module("pruning_recovered_average")
    parent, control, candidate = [tmp_path / label / "ckpt" / "step_01000000"
                                  for label in ("parent", "control", "candidate")]
    for path, mask in ((parent, [True, False, False]), (control, [True, False, False]), (candidate, [True, True, False])):
        path.mkdir(parents=True)
        torch.save({"masks": [torch.tensor(mask)]}, path / "halt.pt")
    step = 1000000
    observed = {at: {"loss": .634, "top1": .84} for at in range(step - 500, step + 1, 250)}
    reference = {at: {"loss": .63, "top1": .84} for at in observed}
    _, window = deadline.matched_window(observed, reference, step)
    decision = {"deadline": 100, "recovered_midpoint_sha256": "proof", "cut_run": "original_cut",
                "averaging": {"timing": "late"}, "identity": {"control": {}}, "arms": []}
    arm = {"checkpoint": str(candidate), "step": step, "net": 1, "cuts": [{"pos_n": 1}], "defrosts": []}
    pair = {"controls": [{"checkpoint": str(control), "end": step}], "window": window}
    monkeypatch.setattr(midpoint, "registered_midpoint_decision", lambda *_: (arm, decision, pair))
    monkeypatch.setattr(deadline, "holdout", lambda _: observed)
    monkeypatch.setattr(bounded, "control_reference", lambda _: reference)
    state = {"checkpoint": str(parent), "live_weights": 2}
    projected = policy.published_sustained_policy(decision)
    assert projected == {key: decision[key] for key in ("recovered_midpoint_sha256", "cut_run", "averaging")}
    assert deadline.verify_registered_acceptance(tmp_path, state, projected, candidate, step, 3, 1, 1) == 100
    with pytest.raises(ValueError, match="registration"):
        altered = {**projected, "cut_run": "different"}
        deadline.verify_registered_acceptance(tmp_path, state, altered, candidate, step, 3, 1, 1)
    reference[step]["loss"] = .626
    with pytest.raises(ValueError, match="matched holdout"):
        deadline.verify_registered_acceptance(tmp_path, state, projected, candidate, step, 3, 1, 1)
    torch.save({"masks": [torch.tensor([False, True, False])]}, control / "halt.pt")
    with pytest.raises(ValueError, match="reference mask"):
        deadline.verify_registered_acceptance(tmp_path, state, projected, candidate, step, 3, 1, 1)


def test_only_the_midpoint_publication_error_retries_from_the_saved_result(policy, tmp_path):
    state, option = registered_fixture()
    work = tmp_path / "cycle_387"
    stage = work / "recovered_average"
    stage.mkdir(parents=True)
    policy.record(work / "sustained_plan.json", {"registration": option})
    result = {"source": state["checkpoint"], "deadline": option["deadline"], "passed": True}
    policy.record(stage / "midpoint_comparison.json", result)
    missing = work / "sustained_result.json"
    stop = {"state": "input_error", "reason": str(FileNotFoundError(2, "No such file or directory", str(missing)))}
    assert policy.continuation_authorized(tmp_path, state, option, stop, 1100, 360000)
    assert not policy.continuation_authorized(tmp_path, state, option, {**stop, "reason": "Different error"}, 1100, 360000)
    policy.record(stage / "midpoint_comparison.json", {**result, "passed": False})
    assert not policy.continuation_authorized(tmp_path, state, option, stop, 1100, 360000)


def test_registered_rejections_are_durable_and_a_reserve_has_its_own_result(policy, tmp_path):
    state, option = registered_fixture()
    seen = []

    def reject(recipe, label):
        seen.append(label)
        return None, "holdout", 0

    def run():
        return policy.run_window(tmp_path, tmp_path, state, option, 295889472, 1100, 360000, reject, identity={})

    for _ in range(3):
        with pytest.raises(policy.QualityStop, match="quality"):
            run()
    assert len(set(seen)) == len(seen) == 3


@pytest.mark.parametrize(("reserve_started", "rolling"), [(False, False), (True, False), (False, True), (True, True)])
def test_matched_tail_reuses_the_cut_and_resumes_around_a_reserve(policy, tmp_path, monkeypatch, reserve_started, rolling):
    state, option = registered_fixture()
    option["challenger"] = {"target": 52800}
    option["reserve"] = {"target": 42240}
    identity = {"control": {}, "method": "curvature", "cut_cadence": 15, "defrost_ratio": .30}
    work = tmp_path / "cycle_387"
    work.mkdir()
    evaluations, tails, rolls = [], [], []

    def reject(recipe, label):
        evaluations.append(recipe["target"])
        if recipe["target"] == 42240:
            return None, "underfill", 0
        if recipe["target"] == 52800 and reserve_started:
            plan = policy.read_receipt(work / "sustained_plan.json")
            reserve_label = policy.registered_arm_label(plan, plan["reserve"])
            policy.record(work / f"{reserve_label}_clock.json", {})
        original = recorded_arm(policy, work, state, recipe, label)
        path = work / f"{original['run']}_pair.json"
        pair = policy.read_receipt(path)
        pair["passed"] = False
        pair["window"][0].update(ce_gap=.00688, passed=False)
        pair["window"][1].update(ce_gap=.00672, passed=False)
        pair["window"][2].update(ce_gap=.00454)
        policy.record(path, pair)
        return None, "holdout", 1193 if recipe["target"] == 66000 else 0

    def evidence(request, entry):
        source = request["checkpoint"]
        run = f"{Path(source).parents[1].name}_tail_{request['end']}"
        arm = policy.read_receipt(work / f"bounded_{entry['label']}_curvature/arm.json")
        end = request.get("minimum_end", request["end"])
        checkpoint = str(tmp_path / run / "ckpt" / f"step_{end:08d}")
        pair = policy.read_receipt(work / f"{arm['run']}_pair.json")
        previous = pair["controls"][-1]
        pair["controls"].append({"source": previous["checkpoint"], "checkpoint": "control2", "end": end,
                                 "mask_positions_verified": True})
        pair.update(checkpoint=checkpoint, passed=True,
                    window=[{"step": step, "ce_gap": .00454, "top1_gap": 0., "passed": True}
                            for step in (end - 500, end - 250, end)])
        policy.record(work / f"{run}_pair.json", pair)
        return {**arm, "run": run, "step": end, "checkpoint": checkpoint, "seconds": 1700,
                "calibration_seconds": 120, "reason": "extension_accepted"}, "matched holdout", 220

    def recover(request, entry):
        tails.append(request)
        assert entry["target"] == 66000
        assert request["end"] - request["step"] == 500
        if rolling:
            return None, policy.TAIL_ABSOLUTE_FAILURE, 150
        if len(tails) == 1:
            raise InterruptedError
        return evidence(request, entry)

    def rolling_request(_work, tail):
        original = tail["request"]
        start = original["end"]
        run = f"{Path(original['checkpoint']).parents[1].name}_tail_{start}"
        return {**original, "step": start, "minimum_end": start + 750, "end": start + 1000,
                "checkpoint": str(tmp_path / run / "ckpt" / f"step_{start:08d}")}

    def recover_rolling(request, entry):
        rolls.append(request)
        assert policy.read_receipt(work / policy.TAIL_RESULT)["reason"] == policy.TAIL_ABSOLUTE_FAILURE
        if len(rolls) == 1:
            raise InterruptedError
        return evidence(request, entry)

    if rolling:
        monkeypatch.setattr(policy, "rolling_tail_request", rolling_request)

    def run():
        return policy.run_window(tmp_path, work, state, option, 295889472, 1100, 360000, reject,
                                 identity=identity, recover=recover, recover_rolling=recover_rolling if rolling else None)

    with pytest.raises(InterruptedError):
        run()
    stop = {"reason": policy.REGISTERED_QUALITY_STOP}
    assert policy.continuation_authorized(tmp_path, state, option, stop, 1101, 360000) is reserve_started
    chosen, result = run()
    assert evaluations == ([66000, 52800, 42240] if reserve_started else [66000, 52800])
    attempts = rolls if rolling else tails
    assert attempts[0] == attempts[1]
    assert chosen["step"] == state["step"] + (2500 if rolling else 1750) and chosen["net"] == 693000
    assert not any(row["passed"] for row in result["arms"])
    assert result["comparison_qualified"]
    assert result["qualification"] == ("rolling_paired_passed" if rolling else "matched_tail_passed")
    assert result["common_control_seconds"] == 1413 + (150 if rolling else 0)
    assert policy.registered_winner(work, state, result)[1] == chosen
    assert not policy.continuation_authorized(tmp_path, state, option, stop, 1101, 360000)
    assert run() == (chosen, result) and len(attempts) == 2
    old_pair = work / f"{Path(tails[0]['checkpoint']).parents[1].name}_pair.json"
    original = policy.read_receipt(old_pair)
    original["window"][0]["ce_gap"] = .008
    policy.record(old_pair, original)
    with pytest.raises(ValueError, match="tail"):
        policy.registered_winner(work, state, result)


def test_matched_tail_excludes_bad_final_match_and_unstable_quality(policy):
    end = 1034000
    window = [{"step": step, "ce_gap": gap, "top1_gap": .0002, "passed": gap <= .005}
              for step, gap in zip(range(end - 500, end + 1, 250), [.00688, .00672, .00454], strict=True)]
    assert policy.matched_tail_end(window, end) == end + 500
    window[1].update(ce_gap=.005, passed=True)
    assert policy.matched_tail_end(window, end) == end + 250
    window[-1].update(ce_gap=.0051, passed=False)
    assert policy.matched_tail_end(window, end) is None
    window[-1].update(ce_gap=.00454, passed=True)
    window[0]["top1_gap"] = -.0051
    assert policy.matched_tail_end(window, end) is None
    window[0].update(top1_gap=0, ce_gap=.00751)
    assert policy.matched_tail_end(window, end) is None


def test_rolling_recovery_ages_out_one_borderline_top1_sample(policy):
    step = 1034500
    observed = {1034000: {"loss": .635744, "top1": .8366}, 1034250: {"loss": .634763, "top1": .8361},
                step: {"loss": .633030, "top1": .8347}}
    assert policy.rolling_tail_bounds(observed, step, .69, .835) == (1035250, 1035500)
    observed[step - 250]["top1"] = .8348
    assert policy.rolling_tail_bounds(observed, step, .69, .835) is None
    observed[step - 250]["top1"] = .8361
    observed[step]["top1"] = .8344
    assert policy.rolling_tail_bounds(observed, step, .69, .835) is None
    observed[step]["top1"] = .8347
    observed[step - 500]["loss"] = .701
    assert policy.rolling_tail_bounds(observed, step, .69, .835) is None


def test_fixed_tail_parent_binds_disabled_components_to_its_config(policy, tmp_path):
    deadline = importlib.import_module("pruning_deadline")
    run = tmp_path / "fixed"
    checkpoint = run / "ckpt" / "step_01000000"
    checkpoint.mkdir(parents=True)
    for name in ("model.pt", "halt.pt", "optimizer.pt", "scheduler.pt"):
        (checkpoint / name).write_bytes(b"valid saved component")
    policy.record(checkpoint / "meta.json", {"step": 1000000})
    config = run / "config.json"
    fixed = {name: {"enabled": False} for name in ("prune", "defrost", "collector")}
    policy.record(config, fixed)
    digest = policy.checkpoint_digest(checkpoint)
    state = {"checkpoint": str(checkpoint), "step": 1000000}
    deadline.pin_rollout(tmp_path, state)
    deadline.pin_rollout(tmp_path, state)
    pinned = tmp_path / "deadline_adaptive/rollback/ckpt" / checkpoint.name
    assert policy.checkpoint_digest(pinned) == digest
    assert (pinned / "model.pt").samefile(checkpoint / "model.pt")
    policy.record(config, {**fixed, "train": {"seed": 1}})
    assert digest != policy.checkpoint_digest(checkpoint)
    policy.record(config, {**fixed, "collector": {"enabled": True}})
    with pytest.raises(ValueError, match="enabled training component"):
        policy.checkpoint_digest(checkpoint)


@pytest.mark.parametrize("headroom", [True, False])
def test_parent_digest_keeps_only_reusable_pages_with_memory_headroom(policy, tmp_path, monkeypatch, headroom):
    from sparsify.train import checkpoint as storage

    parent = tmp_path / "run" / "ckpt" / "step_00001000"
    parent.mkdir(parents=True)
    names = {"model.pt", "halt.pt", "optimizer.pt", "scheduler.pt", "meta.json", "collector.pt", "pruner.pt", "defroster.pt"}
    for name in names:
        (parent / name).write_bytes(name.encode())
    dropped = set()
    monkeypatch.setattr(policy, "drop_page_cache", lambda path: dropped.add(path.name))
    monkeypatch.setattr(storage, "enough_memory_for_parent_pages", lambda: headroom)

    digest = policy.checkpoint_digest(parent)
    assert dropped == names
    dropped.clear()

    assert policy.checkpoint_digest(parent, cache_for_next_branch=True) == digest
    reusable = {"model.pt", "optimizer.pt", "halt.pt"} if headroom else set()
    assert dropped == names - reusable


def digest_fixture(path):
    path.mkdir(parents=True)
    for name in ("model", "halt", "optimizer", "scheduler", "collector", "pruner", "defroster"):
        (path / f"{name}.pt").write_bytes(name.encode())
    (path / "meta.json").write_text('{"step":1000}')
    return path


@pytest.mark.parametrize("replace_component", [False, True])
def test_parent_verification_reuses_only_an_unchanged_complete_hash(policy, tmp_path, monkeypatch, replace_component):
    path = digest_fixture(tmp_path / "run/ckpt/step_00001000")
    full_digest = policy.checkpoint_digest
    original = full_digest(path)
    reads = []

    def digest(*args, **kwargs):
        reads.append("digest_file" in kwargs)
        return full_digest(*args, **kwargs)

    monkeypatch.setattr(policy, "checkpoint_digest", digest)
    with policy.ParentCheckpointVerification(path) as verification:
        verification.observe({"step": 3999}, 4000)
        assert verification.future is None
        verification.observe({"step": 4000}, 4000)
        verification.future.result(timeout=5)
        verification.observe({"step": 4050}, 4000)
        if replace_component:
            replacement = path / "new.pt"
            replacement.write_bytes(b"new selected weights")
            replacement.replace(path / "model.pt")
        chosen = verification.finish()

    assert reads == ([True, False] if replace_component else [True])
    assert chosen == full_digest(path) and (chosen != original) == replace_component


def test_parent_verification_without_late_control_progress_hashes_in_the_controller(policy, tmp_path):
    path = digest_fixture(tmp_path / "run/ckpt/step_00001000")
    with policy.ParentCheckpointVerification(path) as verification:
        verification.observe({"step": 3800}, 4000)
        assert verification.future is None
        assert verification.finish() == policy.checkpoint_digest(path)


def test_parent_verification_stops_its_read_when_the_control_is_interrupted(policy, tmp_path, monkeypatch):
    path = digest_fixture(tmp_path / "run/ckpt/step_00001000")
    started = Event()

    def digest(*args, **kwargs):
        started.set()
        assert verification.cancel.wait(5)
        raise InterruptedError("parent verification cancelled")

    monkeypatch.setattr(policy, "checkpoint_digest", digest)
    with pytest.raises(RuntimeError, match="control interrupted"), policy.ParentCheckpointVerification(path) as verification:
        verification.observe({"step": 4000}, 4000)
        assert started.wait(5)
        raise RuntimeError("control interrupted")
    assert verification.future.done()
    assert isinstance(verification.future.exception(), InterruptedError)


def test_recovered_midpoint_preserves_inputs_and_the_later_optimizer(policy, tmp_path):
    midpoint = importlib.import_module("pruning_recovered_average").checkpoint_midpoint
    snapshots = []
    for label, step, weight, iteration in (("early", 1000, 2., 4), ("late", 2000, 6., 8)):
        run = tmp_path / label
        checkpoint = run / "ckpt" / f"step_{step:08d}"
        checkpoint.mkdir(parents=True)
        torch.save({"weight": torch.tensor([0., weight]), "counter": torch.tensor(iteration)}, checkpoint / "model.pt")
        torch.save({"masks": [torch.tensor([True, False])]}, checkpoint / "halt.pt")
        for component in ("optimizer.pt", "scheduler.pt"):
            (checkpoint / component).write_bytes(bytes([iteration]))
        policy.record(checkpoint / "meta.json", {"step": step})
        policy.record(run / "config.json", {key: {"enabled": False} for key in ("collector", "prune", "defrost")})
        snapshots.append(checkpoint)

    original = [(checkpoint / "model.pt").read_bytes() for checkpoint in snapshots]
    output = midpoint(*snapshots, tmp_path / "midpoint")
    data = torch.load(output / "model.pt", weights_only=True)
    assert data["weight"].tolist() == [0., 4.] and data["counter"].item() == 8
    assert (output / "optimizer.pt").samefile(snapshots[-1] / "optimizer.pt")
    assert [(checkpoint / "model.pt").read_bytes() for checkpoint in snapshots] == original
    assert midpoint(*snapshots, tmp_path / "midpoint") == output
    torch.save({"masks": [torch.tensor([False, True])]}, snapshots[0] / "halt.pt")
    with pytest.raises(ValueError, match="mask"):
        midpoint(*snapshots, tmp_path / "different")


def test_registration_resumes_the_recorded_hold_without_rewriting_history(policy, tmp_path, monkeypatch):
    root = tmp_path
    state, option = registered_fixture()
    old = {"start_cycle": 384, "source": "c384", "incumbent": 66000, "challenger": 76000,
           "started_at": 600, "deadline": 370000}
    old_plan = {"parent": "c386", "registration": old, "phase": "hold", "pace": None, "incomplete_trials": 2}
    settings = {"sustained_window": old, "goal_started_at": 600, "run_until": "legacy", "prunable_weights": 295889472}
    stop = {"state": "quality_stop", "deadline": 370000,
            "reason": "The sustained trial missed its comparison or four-cycle calendar gate"}
    work = root / "cycle_387"
    work.mkdir()
    policy.record(work / "sustained_plan.json", old_plan)
    policy.record(root / "settings.json", settings)
    policy.record(root / "accepted.json", state)
    policy.record(root / "status.json", stop)
    monkeypatch.setattr(policy, "checkpoint_digest", lambda path: "c" * 64)

    def register():
        return policy.register_continuation(root, option["challenger"], option["reserve"], None,
                                            "1970-01-05T04:00:00+00:00", 1100)

    registered = register()
    assert register() == registered
    assert not work.exists()
    backup = root / "sustained_continuation" / "cycle_387" / "sustained_plan.json"
    assert policy.read_receipt(backup) == old_plan
    assert policy.read_receipt(root / "accepted.json") == state
    assert policy.read_receipt(root / "status.json") == stop
    assert registered["started_at"] == old["started_at"]
    assert policy.continuation_authorized(root, state, registered, stop, 1200, 360000)
    assert not policy.continuation_authorized(root, state, registered, {**stop, "reason": "actual loss"}, 1200, 360000)
    changed = {**registered, "challenger": {"target": 76000}}
    assert not policy.continuation_authorized(root, state, changed, stop, 1200, 360000)


def test_a_second_slow_window_keeps_quality_qualified_production_running(policy, tmp_path):
    state, option = registered_fixture()
    option["pace_challenger"] = {"target": 70000}
    status = {"registration_sha256": policy.recipe_digest(option), "winner_recipe": option["incumbent"],
              "comparison_qualified": True, "pilot_anchor": 387}
    for cycle, net, elapsed in ((387, 0, 1500), (391, 3000000, 36000), (392, 3300000, 40000)):
        base = tmp_path / f"cycle_{cycle:03d}"
        base.mkdir()
        policy.record(base / "accepted.json", {**state, "cycle": cycle, "accepted_at": elapsed,
                                              "live_weights": state["live_weights"] - net})
    cursor = {**state, "cycle": 391, "checkpoint": "c391", "accepted_at": 36000, "live_weights": 117691995,
              "deadline_policy": {**state["deadline_policy"], "sustained": status}}
    plan = policy.registered_plan(tmp_path, cursor, option, 295889472, 36000, 360000)
    assert plan["phase"] == "requalify" and plan["recipes"][1]["target"] == 70000
    assert plan["pace"]["on_pace"] is False
    bracket = {k: v for k, v in option.items() if k != "pace_challenger"}
    cursor["deadline_policy"]["sustained"] = {**status, "registration_sha256": policy.recipe_digest(bracket)}
    same_recipe = policy.registered_plan(tmp_path, cursor, bracket, 295889472, 36000, 360000)
    assert same_recipe["pace_trial_dose_bracket"] == [52800, 66000]
    assert same_recipe["recipes"][1] == policy.pruning_recipe({"target": 59400})
    two_changes = {**bracket, "pace_challenger": {"target": 66000, "restore_fraction": .25, "return_step_divisor": 2}}
    cursor["deadline_policy"]["sustained"]["registration_sha256"] = policy.recipe_digest(two_changes)
    assert policy.registered_plan(tmp_path, cursor, two_changes, 295889472, 36000, 360000)["recipes"] == same_recipe["recipes"]
    status = {**status, "pilot_anchor": 392, "repair_rate": plan["repair_rate"]}
    cursor.update(cycle=396, checkpoint="c396", accepted_at=76000, live_weights=114691995)
    cursor["deadline_policy"]["sustained"] = status
    later = policy.registered_plan(tmp_path, cursor, option, 295889472, 76000, 360000)
    assert later["phase"] == "production_below_target"
    assert later["feasible_milestone"] == 3
    assert later["recipes"] == [policy.pruning_recipe(option["incumbent"])]
    status.update({key: later[key] for key in ("phase", "feasible_milestone", "qualified_windows")})
    folder = tmp_path / "cycle_393"
    folder.mkdir()
    policy.record(folder / "accepted.json", {**cursor, "cycle": 393, "accepted_at": 74000,
                                             "live_weights": 116691995})
    cursor.update(cycle=397, accepted_at=76000, live_weights=114691995)
    rebound = policy.registered_plan(tmp_path, cursor, option, 295889472, 76000, 360000)
    assert rebound["pace"]["on_pace"]
    assert rebound["phase"] == "production_below_target"
    assert rebound["feasible_milestone"] == 3 and rebound["qualified_windows"] == 0


def test_qualified_averaging_keeps_one_arm_after_a_paired_reserve(policy, tmp_path):
    state, option = registered_fixture()
    prior = {"source": "c386", "paired": True, "registration_sha256": policy.recipe_digest(option),
             "phase": "pilot", "comparison_completed": False, "qualification": "reserve_passed",
             "comparison_qualified": False, "winner_recipe": policy.pruning_recipe(option["reserve"]),
             "pilot_anchor": None, "averaging": {"timing": "late"}}
    state.update(cycle=388, checkpoint="c388", deadline_policy={"dose": {"target": 52800}, "sustained": prior})
    new = policy.registered_plan(tmp_path, state, option, 295889472, 1200, 360000)
    assert new["phase"] == "pilot" and new["pilot_anchor"] == 388
    assert new["recipes"] == [prior["winner_recipe"]] and new["comparison_qualified"]
    prior.update(phase="comparison", comparison_completed=True)
    new = policy.registered_plan(tmp_path, state, option, 295889472, 1200, 360000)
    assert new["phase"] == "comparison" and len(new["recipes"]) == 2


@pytest.mark.parametrize("cycle,qualification", [(388, "reserve_passed"), (389, "incumbent_passed")])
def test_promoted_reserve_keeps_the_nearest_registered_backup(policy, tmp_path, cycle, qualification):
    state, option = registered_fixture()
    option.update(challenger={"target": 52800}, reserve={"target": 42240})
    winner = policy.pruning_recipe(option["reserve"])
    state.update(cycle=cycle, checkpoint=f"c{cycle}", deadline_policy={"dose": {"target": 42240}, "sustained": {
        "registration_sha256": policy.recipe_digest(option), "winner_recipe": winner,
        "phase": "pilot", "paired": True, "averaging": {"timing": "late"},
        "comparison_completed": False, "comparison_qualified": qualification == "incumbent_passed",
        "qualification": qualification, "pilot_anchor": 388,
    }})

    plan = policy.registered_plan(tmp_path, state, option, 295889472, 1200, 360000)

    assert plan["recipes"] == [winner]
    assert plan["reserve"] == policy.pruning_recipe(option["challenger"])


def legacy_reserve_history(policy, root, interval):
    state, option = registered_fixture()
    option.update(challenger={"target": 52800}, reserve={"target": 42240})
    registration = policy.recipe_digest(option)
    live = state["live_weights"]
    for cycle, target, qualification, anchor in (
        (387, 66000, "recovered_midpoint_passed", 387),
        (388, 42240, "reserve_passed", None),
        (389, 42240, "incumbent_passed", 388),
        (390, 52800, "reserve_passed", None),
        (391, 42240, "reserve_passed", None),
    ):
        if cycle > 387:
            live -= 15 * (target - round(.30 * target))
        state = {**state, "cycle": cycle, "checkpoint": f"c{cycle}", "live_weights": live,
                 "accepted_at": 1500 + (cycle-387) * interval, "deadline_policy": {
                     "dose": {"target": target}, "sustained": {"registration_sha256": registration,
                         "winner_recipe": policy.pruning_recipe({"target": target}), "pilot_anchor": anchor,
                         "phase": "comparison" if cycle == 387 else "pilot", "paired": True,
                         "comparison_completed": cycle == 387, "qualification": qualification,
                         "comparison_qualified": qualification != "reserve_passed", "averaging": {"timing": "late"},
                         "qualified_windows": 0, "last_window_cycle": None},
                 }}
        folder = root / f"cycle_{cycle:03d}"
        folder.mkdir()
        policy.record(folder / "accepted.json", state)
    return state, option


@pytest.mark.parametrize(("interval", "phase"), [(5400, "requalify"), (1000, "pilot")])
def test_legacy_reserves_cannot_hide_a_complete_calendar_window(policy, tmp_path, interval, phase):
    state, option = legacy_reserve_history(policy, tmp_path, interval)

    plan = policy.registered_plan(tmp_path, state, option, 295889472, state["accepted_at"], option["deadline"])

    assert plan["pace"] is not None and plan["pace"]["seconds"] == 4 * interval
    assert plan["calendar_anchor"] == 387 and plan["pilot_anchor"] == 391
    assert plan["pace"]["removed"] == 1884960
    assert plan["phase"] == phase and plan["qualified_windows"] == 0
    if phase == "requalify":
        assert plan["last_window_cycle"] == 391
        assert [recipe["target"] for recipe in plan["recipes"]] == [42240, 47520]


def test_reserve_after_pace_repair_starts_one_new_nonoverlapping_window(policy, tmp_path, monkeypatch):
    state, option = legacy_reserve_history(policy, tmp_path, 5400)
    work = tmp_path / "cycle_392"
    work.mkdir()
    monkeypatch.setattr(policy, "registered_arm_evidence", lambda *args: "verified")
    tried = []

    def evaluate(recipe, label):
        target = recipe["target"]
        tried.append(target)
        if target != 52800:
            return None, "holdout", 0.
        return {"source": state["checkpoint"], "target": target, "net": 554400, "seconds": 1700., "calibration_seconds": 120.,
                "checkpoint": "c392", "step": state["step"] + 3000}, "matched holdout", 0.

    chosen, decision = policy.run_window(tmp_path, work, state, option, 295889472, state["accepted_at"],
                                         option["deadline"], evaluate, identity={"averaging": {"timing": "late"}})
    assert tried == [42240, 47520, 52800]
    assert decision["qualification"] == "reserve_passed" and decision["comparison_completed"]
    assert decision["calendar_anchor"] == 392 and decision["last_window_cycle"] == 391
    accepted = {**state, "cycle": 392, "checkpoint": chosen["checkpoint"], "accepted_at": state["accepted_at"] + 6000,
                "live_weights": state["live_weights"] - chosen["net"], "deadline_policy": {
                    "dose": {"target": chosen["target"]}, "sustained": policy.published_sustained_policy(decision),
                }}
    policy.record(work / "accepted.json", accepted)
    first = policy.registered_plan(tmp_path, accepted, option, 295889472, accepted["accepted_at"], option["deadline"])
    assert first["phase"] == "pilot" and len(first["recipes"]) == 1 and first["pilot_anchor"] == 392

    outcome = {**accepted["deadline_policy"]["sustained"], "comparison_qualified": True, "phase": "pilot",
               "comparison_completed": False, "qualification": "incumbent_passed", "pilot_anchor": 392}
    for cycle, phase in ((395, "pilot"), (396, "production_below_target")):
        cursor = {**accepted, "cycle": cycle, "checkpoint": f"c{cycle}", "accepted_at": accepted["accepted_at"] + (cycle-392)*6000,
                  "live_weights": accepted["live_weights"] - (cycle-392)*554400,
                  "deadline_policy": {**accepted["deadline_policy"], "sustained": outcome}}
        plan = policy.registered_plan(tmp_path, cursor, option, 295889472, cursor["accepted_at"], option["deadline"])
        assert plan["phase"] == phase and len(plan["recipes"]) == 1
        assert plan["repair_rate"] == decision["repair_rate"]


def test_sustained_rate_requires_two_nonoverlapping_windows(policy, tmp_path):
    state, option = registered_fixture()
    status = {"registration_sha256": policy.recipe_digest(option), "winner_recipe": option["incumbent"],
              "comparison_qualified": True, "pilot_anchor": 387}
    for cycle in range(387, 396):
        cursor = {**state, "cycle": cycle, "checkpoint": f"c{cycle}", "accepted_at": 2000 + (cycle-387)*1800,
                  "live_weights": state["live_weights"] - (cycle-387)*800000}
        cursor["deadline_policy"] = {**state["deadline_policy"], "sustained": status}
        folder = tmp_path / f"cycle_{cycle:03d}"
        folder.mkdir()
        policy.record(folder / "accepted.json", cursor)
        decision = policy.registered_plan(tmp_path, cursor, option, 295889472, cursor["accepted_at"], 360000)
        assert decision["qualified_windows"] == (cycle - 387) // policy.WINDOW
        status.update({key: decision[key] for key in ("qualified_windows", "last_window_cycle")})


def test_registered_recipe_can_requalify_on_new_windows_after_a_slow_rollout(policy, tmp_path):
    state, option = registered_fixture()
    incumbent = policy.pruning_recipe(option["incumbent"])
    sustained = {"registration_sha256": policy.recipe_digest(option), "winner_recipe": incumbent,
                 "comparison_qualified": True, "pilot_anchor": 387, "calendar_anchor": 387,
                 "phase": "production_below_target", "last_window_cycle": 391, "qualified_windows": 0,
                 "repair_rate": 500000., "feasible_milestone": 5}
    live = state["live_weights"]
    for cycle in range(387, 404):
        if cycle > 387:
            live -= 2500000 if 391 < cycle <= 399 else 150000
        accepted = {**state, "cycle": cycle, "checkpoint": f"c{cycle}", "accepted_at": 1500 + (cycle-387)*3600,
                    "live_weights": live, "deadline_policy": {**state["deadline_policy"], "sustained": sustained}}
        folder = tmp_path / f"cycle_{cycle:03d}"
        folder.mkdir()
        policy.record(folder / "accepted.json", accepted)
        if cycle < 391:
            continue
        decision = policy.registered_plan(tmp_path, accepted, option, 295889472, accepted["accepted_at"], option["deadline"])
        assert decision["recipes"] == [incumbent] and decision["repair_rate"] == 500000.
        if 395 <= cycle <= 402:
            assert decision["phase"] == "production" and decision["feasible_milestone"] is None
            assert decision["qualified_windows"] == (1 if cycle < 399 else 2)
            assert decision["last_window_cycle"] == (395 if cycle < 399 else 399)
        else:
            assert decision["phase"] == "production_below_target" and decision["qualified_windows"] == 0
        sustained = {**sustained, **{key: decision[key] for key in (
            "phase", "qualified_windows", "last_window_cycle", "feasible_milestone",
        )}}


@pytest.mark.parametrize(("repair_rate", "expected_phase"), [(None, "requalify"), (900000, "production_below_target")])
def test_slow_overlapping_window_does_not_change_the_pruning_recipe(policy, tmp_path, repair_rate, expected_phase):
    state, option = registered_fixture()
    sustained = {"registration_sha256": policy.recipe_digest(option), "winner_recipe": option["incumbent"],
                 "comparison_qualified": True, "pilot_anchor": 387, "repair_rate": repair_rate}
    removed = 0
    for cycle in range(387, 396):
        if cycle > 387:
            removed += 1300000 if cycle <= 391 else 100000
        accepted = {**state, "cycle": cycle, "checkpoint": f"c{cycle}", "accepted_at": 1500 + (cycle-387)*3600,
                    "live_weights": state["live_weights"] - removed,
                    "deadline_policy": {**state["deadline_policy"], "sustained": sustained}}
        folder = tmp_path / f"cycle_{cycle:03d}"
        folder.mkdir()
        policy.record(folder / "accepted.json", accepted)
        if cycle < 391:
            continue
        plan = policy.registered_plan(tmp_path, accepted, option, 295889472, accepted["accepted_at"], 360000)
        if cycle == 391:
            assert plan["pace"]["on_pace"] and plan["qualified_windows"] == 1
            sustained.update(phase="production", qualified_windows=1, last_window_cycle=391)
        elif cycle < 395:
            assert not plan["pace"]["on_pace"]
            assert plan["phase"] == "production" and len(plan["recipes"]) == 1
            assert plan["repair_rate"] == repair_rate and plan["qualified_windows"] == 1
        else:
            assert not plan["pace"]["on_pace"]
            assert plan["phase"] == expected_phase


def test_registered_window_counts_time_through_acceptance_before_next_control(policy, tmp_path):
    state, option = registered_fixture()
    total = 295889472
    anchor = {**state, "cycle": 387, "accepted_at": 1000}
    base = tmp_path / "cycle_387"
    base.mkdir()
    policy.record(base / "accepted.json", anchor)
    active = {**state, "cycle": 391, "checkpoint": "c391", "accepted_at": 15400,
              "live_weights": anchor["live_weights"] - 4480000,
              "deadline_policy": {**state["deadline_policy"], "sustained": {
                  "registration_sha256": policy.recipe_digest(option), "winner_recipe": option["incumbent"],
                  "comparison_qualified": True, "pilot_anchor": 387,
              }}}
    now = active["accepted_at"] + 1800

    decision = policy.registered_plan(tmp_path, active, option, total, now, option["deadline"])

    assert decision["pace"]["seconds"] == 14400
    assert decision["pace"]["per_hour"] == 1120000
    required = (active["live_weights"] - total // 20) * 3600 / (option["deadline"] - now)
    assert decision["pace"]["required"] == pytest.approx(required)
    assert decision["phase"] == "production" and len(decision["recipes"]) == 1


def test_outlier_registration_starts_one_same_dose_arm(policy, tmp_path):
    state, option = registered_fixture()
    option["outlier_recovery"] = {"gradient_cap": 1024, "parent_sha256": "a" * 64}
    plan = policy.registered_plan(tmp_path, state, option, 295889472, 1200, option["deadline"])
    assert plan["recipes"] == [policy.pruning_recipe(option["incumbent"])]
    assert plan["reserve"] is None and plan["outlier_recovery"]


@pytest.fixture
def rejected_outlier_pair(policy, tmp_path):
    state, option = registered_fixture()
    root = tmp_path
    work = root / "cycle_390"
    work.mkdir()
    recipe = policy.pruning_recipe({"target": 42240})
    reserve = policy.pruning_recipe({"target": 52800})
    state.update(cycle=389, step=1042000, checkpoint=str(root / "accepted/ckpt/step_01042000"),
                 deadline_policy={"dose": {"target": 42240, "budget": .05, "risk_cap": .001},
                                  "active": "curvature", "sustained": {"averaging": {"timing": "late"},
                                                                       "registration_sha256": policy.recipe_digest(option)}})
    settings = {"sustained_window": option, "run_until": "1970-01-05T04:00:00+00:00", "prunable_weights": 295889472}
    stop = {"state": "quality_stop", "reason": policy.AVERAGED_QUALITY_STOP, "deadline": option["deadline"], "started": 1100}
    policy.record(root / "settings.json", settings)
    policy.record(root / "status.json", stop)
    policy.record(root / "accepted.json", state)
    plan = {"registration": option, "registration_sha256": policy.recipe_digest(option), "parent": state["checkpoint"],
            "deadline": option["deadline"], "recipes": [recipe], "reserve": reserve,
            "identity": {"method": "curvature", "cut_cadence": 15, "defrost_ratio": .3, "checkpoint_sha256": "a" * 64,
                         "averaging": {"start": 1044250, "end": 1046000, "interval": 250, "timing": "late"},
                         "control": {"control_schedule": {"profile": "early"}}}}
    policy.record(work / "sustained_average_plan.json", plan)
    arms = [{"recipe": candidate, "label": policy.registered_arm_label(plan, candidate), "target": candidate["target"],
             "candidate": None, "passed": False, "reason": "holdout"} for candidate in (recipe, reserve)]
    policy.record(work / "sustained_average_arms.json", {"plan_sha256": policy.recipe_digest(plan), "arms": arms})
    label = arms[0]["label"]
    cut_dir = work / f"bounded_{label}"
    pack = cut_dir / "curvature" / "calibration.pt"
    pack.parent.mkdir(parents=True)
    pack.write_bytes(b"first mask and curvature data")
    digest = hashlib.sha256(b"frozen mask").hexdigest()
    policy.record(pack.with_suffix(".json"), {"sha256": digest, "source": state["checkpoint"], "target": 42240})
    run = root / f"fast_c390_deadline_bounded_{label}_curvature"
    run.mkdir()
    metrics = run / "metrics.jsonl"
    rows = [{"kind": "prune", "step": 1042000, "first_mask_sha256": digest, "method": "curvature"},
            {"kind": "train", "step": 1044600, "grad_norm": 121111096.0}]
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    arm_dir = cut_dir.with_name(f"{cut_dir.name}_curvature")
    arm_dir.mkdir()
    policy.record(arm_dir / "arm.json", {
        "source": state["checkpoint"], "run": run.name, "mode": "curvature", "target": 42240,
        "step": 1045500, "cuts": [{"pos_n": 42240}] * 15, "defrosts": [{"step": 1042929, "restored": 12672}] * 15,
        "bounded_cut": {"pack": str(pack), "sha256": digest, "method": "curvature", "risk_cap": .001},
    })
    reference = root / "reference"
    reference.mkdir()
    (reference / "metrics.jsonl").write_text(json.dumps({"kind": "train", "step": 1043950, "grad_norm": 530.63}) + "\n")
    policy.record(work / "sustained_average_precontrol_result.json", {
        "source": state["checkpoint"], "start": 1042000, "end": 1046000, "deadline": option["deadline"],
        "controls": [{"source": state["checkpoint"], "checkpoint": str(reference / "ckpt" / "step_01046000"),
                      "end": 1046000, "mask_positions_verified": True}],
    })
    return root, work, state, settings, stop, metrics, pack


def test_outlier_continuation_archives_frozen_arms_and_reuses_the_pack(policy, rejected_outlier_pair):
    recovery = importlib.import_module("pruning_outlier_recovery")
    root, work, state, settings, stop, _, pack = rejected_outlier_pair

    option = recovery.register_outlier_recovery(root, now=1200)

    archived = root / recovery.OUTLIER_ARCHIVE / work.name
    assert not work.exists() and archived.is_dir()
    assert policy.read_receipt(root / "status.json") == stop
    assert policy.read_receipt(root / "accepted.json") == state
    active = policy.read_receipt(root / "settings.json")
    assert active["run_until"] == settings["run_until"] and active["bounded_grad_clip"] == 1024
    assert active["sustained_window"] == option and option["started_at"] == settings["sustained_window"]["started_at"]
    assert policy.continuation_authorized(root, state, option, stop, 1200, option["deadline"])
    assert not policy.continuation_authorized(root, state, option, {**stop, "started": 1200}, 1200, option["deadline"])
    assert recovery.register_outlier_recovery(root, now=1200) == option
    frozen = recovery.frozen_outlier_cut(root, state, option)
    assert Path(frozen["pack"]) == archived / pack.relative_to(work)
    Path(frozen["pack"]).write_bytes(b"changed curvature data")
    with pytest.raises(ValueError, match="calibration"):
        recovery.frozen_outlier_cut(root, state, option)
    assert not policy.continuation_authorized(root, state, option, stop, 1200, option["deadline"])


def test_outlier_registration_can_finish_after_the_archive_move(policy, rejected_outlier_pair, monkeypatch):
    recovery = importlib.import_module("pruning_outlier_recovery")
    root, work, state, original, stop, _, _ = rejected_outlier_pair

    def interrupt_settings(path, value):
        if path == root / "settings.json":
            raise OSError("read-only storage during publication")
        policy.record(path, value)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(recovery, "record", interrupt_settings)
        with pytest.raises(OSError, match="publication"):
            recovery.register_outlier_recovery(root, now=1200)
    assert not work.exists()
    assert policy.read_receipt(root / "settings.json") == original

    option = recovery.register_outlier_recovery(root, now=1200)
    assert policy.continuation_authorized(root, state, option, stop, 1200, option["deadline"])


def test_outlier_continuation_waits_for_terminal_evidence(policy, rejected_outlier_pair):
    recovery = importlib.import_module("pruning_outlier_recovery")
    root, work, _, settings, stop, metrics, _ = rejected_outlier_pair
    policy.record(root / "status.json", {**stop, "state": "running"})
    with pytest.raises(ValueError, match="quality stop"):
        recovery.register_outlier_recovery(root, now=1200)
    policy.record(root / "status.json", stop)
    journal_path = work / "sustained_average_arms.json"
    journal = policy.read_receipt(journal_path)
    policy.record(journal_path, {**journal, "arms": journal["arms"][:1]})
    with pytest.raises(ValueError, match="exhausted registered"):
        recovery.register_outlier_recovery(root, now=1200)
    policy.record(journal_path, journal)
    metrics.write_text(metrics.read_text().replace("121111096.0", "25.0"))
    with pytest.raises(ValueError, match="gradient outlier"):
        recovery.register_outlier_recovery(root, now=1200)
    assert work.is_dir() and policy.read_receipt(root / "settings.json") == settings


def test_clipped_arm_starts_the_pilot_only_after_matching_optimizer_caps(policy, tmp_path):
    state, option = registered_fixture()
    state["deadline_policy"]["sustained"] = {"averaging": {"timing": "late"}}
    option["outlier_recovery"] = {"gradient_cap": 1024, "parent_sha256": "a" * 64, "pack_sha256": "b" * 64}
    work = tmp_path / "cycle_387"
    work.mkdir()
    schedule = {"profile": "early", "gradient_cap": 1024}
    parent = {"checkpoint_sha256": "a" * 64, "control": {"control_schedule": schedule}, "method": "curvature",
              "cut_cadence": 15, "defrost_ratio": .30, "common_control_seconds": 1200,
              "averaging": {"start": state["step"] + 1000, "end": state["step"] + 2250, "interval": 250}}
    reference = tmp_path / "clipped_reference"
    reference.mkdir()
    reference_cfg = reference / "config.json"
    observed = []

    def evaluate(recipe, label):
        observed.append(recipe["target"])
        arm = recorded_arm(policy, work, state, recipe, label)
        raw = work / f"bounded_{label}_curvature/arm.json"
        step = state["step"] + 1750
        checkpoint = Path(arm["checkpoint"]).with_name(f"step_{step:08d}")
        arm.update(recovery_weight_average_every=250, moving_recovery_average_offset=1000,
                   recovery_ceiling_updates=2250, step=step, checkpoint=str(checkpoint),
                   bounded_cut={"sha256": "b" * 64})
        policy.record(raw, {key: value for key, value in arm.items() if key != "calibration_seconds"})
        checkpoint.parents[1].mkdir(exist_ok=True)
        policy.record(checkpoint.parents[1] / "config.json", {"optim": {"clip_grad": 1024, "clip_grad_before_collect": False}})
        pairs = [{"step": at, "ce_gap": .003, "top1_gap": 0., "passed": True}
                 for at in range(step - 500, step + 1, 250)]
        policy.record(work / f"{arm['run']}_pair.json", {"source": state["checkpoint"], "checkpoint": str(checkpoint),
                      "passed": True, "window": pairs, "averaging_start": parent["averaging"]["start"],
                      "control_coverage_end": parent["averaging"]["end"], "control_prefix": state["checkpoint"],
                      "control_schedule": schedule, "control": str(reference / "ckpt" / "step_01034000")})
        return arm, "matched holdout", 0

    def run():
        return policy.run_window(tmp_path, work, state, option, 295889472, 1200, 360000, evaluate, identity=parent)

    policy.record(reference_cfg, {"optim": {"clip_grad": 512}})
    with pytest.raises(ValueError, match="cap in both arms"):
        run()
    policy.record(reference_cfg, {"optim": {"clip_grad": 1024, "clip_grad_before_collect": True}})
    with pytest.raises(ValueError, match="post-collection"):
        run()
    policy.record(reference_cfg, {"optim": {"clip_grad": 1024}})
    chosen, result = run()
    assert policy.registered_winner(work, state, result)[1] == chosen
    assert result["comparison_qualified"] and not result["comparison_completed"]
    assert result["qualification"] == "outlier_recovery_passed" and result["pilot_anchor"] == 387
    assert observed == [66000, 66000, 66000]
    assert run() == (chosen, result)
    assert observed == [66000, 66000, 66000]


def test_bounded_cycle_uses_the_capped_control_and_the_original_pack(policy, rejected_outlier_pair, monkeypatch):
    bounded = importlib.import_module("pruning_bounded")
    meter = importlib.import_module("pruning_compute")
    recovery = importlib.import_module("pruning_outlier_recovery")
    root, work, state, _, _, _, pack = rejected_outlier_pair
    option = recovery.register_outlier_recovery(root, now=1200)
    settings = {**policy.read_receipt(root / "settings.json"), "mode": "moving", "recovery_profile": "early",
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    bounded_plan = {"cycle": 390, "dose": state["deadline_policy"]["dose"], "methods": ["curvature"],
                    "compare": False, "failures": [], "cut_cadence": 15, "defrost_ratio": .3}
    work.mkdir()
    monkeypatch.setattr(policy.time, "time", lambda: 1300)
    monkeypatch.setattr(meter, "time", lambda: 1300)
    monkeypatch.setattr(bounded, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(bounded, "cycle_plan", lambda *args: bounded_plan)
    monkeypatch.setattr(policy, "checkpoint_digest", lambda *args, **kwargs: "a" * 64)
    monkeypatch.setattr(bounded, "prepare_pack", lambda *args, **kwargs: pytest.fail("must reuse the first selection"))

    def control(root, work, parent, values, compute, cadence, *, timing, parent_verification):
        assert parent == state and values["bounded_grad_clip"] == 1024 and timing == "late" and cadence == 15
        assert parent_verification.path == Path(state["checkpoint"])
        return values, {"start": 1044250, "end": 1046000, "interval": 250}, 1800

    class ClippedArmReady(RuntimeError):
        pass

    def cut(root, work, parent, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        assert parent == state and target == 42240 and method == "curvature"
        assert recipe["bounded_grad_clip"] == 1024 and recipe["bounded_minimum_net"] == 434650
        assert Path(bounded_cut["pack"]) == root / recovery.OUTLIER_ARCHIVE / work.name / pack.relative_to(work)
        raise ClippedArmReady

    monkeypatch.setattr(bounded, "registered_average_control", control)
    monkeypatch.setattr(bounded, "cut_arm", cut)
    with meter.ComputeBudget(root / "compute.json", 7200, deadline=option["deadline"]) as compute, pytest.raises(ClippedArmReady):
        bounded.run_cycle(root, work, state, settings, compute)


@pytest.mark.parametrize("interrupted", [False, True])
def test_averaged_registered_cycle_calibrates_primary_and_reserve_in_one_pass(policy, tmp_path, monkeypatch, interrupted):
    bounded = importlib.import_module("pruning_bounded")
    meter = importlib.import_module("pruning_compute")
    state, option = registered_fixture()
    option.update(incumbent={"target": 52800}, challenger={"target": 66000}, reserve={"target": 42240})
    dose = {"target": 52800, "budget": .05, "risk_cap": .001}
    adopted = {"registration_sha256": policy.recipe_digest(option), "winner_recipe": option["incumbent"],
               "comparison_qualified": True, "pilot_anchor": 390, "averaging": {"timing": "late"}}
    state.update(cycle=390, step=1045000, checkpoint="c390",
                 deadline_policy={"dose": dose, "active": "curvature", "sustained": adopted})
    work = tmp_path / "cycle_391"
    work.mkdir()
    settings = {"sustained_window": option, "prunable_weights": 295889472, "mode": "moving",
                "recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    plan = {"cycle": 391, "dose": dose, "methods": ["curvature"], "compare": False,
            "failures": [], "cut_cadence": 15, "defrost_ratio": .3}
    monkeypatch.setattr(policy.time, "time", lambda: 1300)
    monkeypatch.setattr(meter, "time", lambda: 1300)
    monkeypatch.setattr(bounded, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(bounded, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "checkpoint_digest", lambda *args, **kwargs: "a" * 64)
    monkeypatch.setattr(bounded, "check_launch", lambda *args: None)
    monkeypatch.setattr(bounded, "registered_average_control", lambda root, work, state, values, *a, **k:
                        (values, {"start": 1047250, "end": 1049000, "interval": 250}, 1800))

    calibrations, cuts = [], []

    def calibrate(script, *args, timeout):
        assert script == "scripts/pruning_reconstruction.py" and timeout > 0
        assert args[args.index("--checkpoint") + 1] == state["checkpoint"]
        outputs = [(args[args.index("--output") + 1], args[args.index("--budget") + 1],
                    args[args.index("--target") + 1], args[args.index("--risk-cap") + 1])]
        if "--also" in args:
            outputs.append(args[args.index("--also") + 1:])
        calibrations.append([target for _, _, target, _ in outputs])
        for path, budget, target, risk in outputs:
            path.write_bytes(str(target).encode())
            bounded.record(path.with_suffix(".json"), {
                "source": state["checkpoint"], "target": target, "budget": budget, "risk_cap": risk,
                "block": True, "curvature": True, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "initial_cut": {"pos_n": target, "pos_sum": budget},
            })

    class ReserveReady(RuntimeError):
        pass

    def cut(root, work, parent, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        cuts.append(target)
        assert parent == state and method == "curvature" and budget == dose["budget"]
        pack = Path(bounded_cut["pack"])
        assert pack.read_text() == str(target)
        assert bounded_cut["sha256"] == hashlib.sha256(pack.read_bytes()).hexdigest()
        if target == 52800:
            if interrupted and len(cuts) == 1:
                raise InterruptedError("after calibration")
            raise policy.QualityStop("fixture holdout rejection")
        assert target == 42240
        raise ReserveReady

    monkeypatch.setattr(bounded, "run_script", calibrate)
    monkeypatch.setattr(bounded, "cut_arm", cut)
    with meter.ComputeBudget(tmp_path / "compute.json", 7200, deadline=option["deadline"]) as compute:
        if interrupted:
            with pytest.raises(InterruptedError, match="after calibration"):
                bounded.run_cycle(tmp_path, work, state, settings, compute)
        with pytest.raises(ReserveReady):
            bounded.run_cycle(tmp_path, work, state, settings, compute)
    assert cuts == ([52800, 52800, 42240] if interrupted else [52800, 42240])
    assert calibrations == [[52800, 42240]]


@pytest.mark.parametrize("interruption", [None, "both packs", "second pack only"])
def test_averaged_comparison_shares_calibration_and_charges_both_recipes(policy, tmp_path, monkeypatch, interruption):
    bounded = importlib.import_module("pruning_bounded")
    meter = importlib.import_module("pruning_compute")
    state, option = registered_fixture()
    option.update(incumbent={"target": 52800}, challenger={"target": 66000}, reserve={"target": 42240})
    dose = {"target": 52800, "budget": .05, "risk_cap": .001}
    state.update(cycle=390, step=1045000, checkpoint="c390", deadline_policy={
        "dose": dose, "active": "curvature", "sustained": {"registration_sha256": policy.recipe_digest(option),
        "winner_recipe": option["incumbent"], "comparison_qualified": False, "averaging": {"timing": "late"}},
    })
    work = tmp_path / "cycle_391"
    work.mkdir()
    settings = {"sustained_window": option, "prunable_weights": 295889472, "mode": "moving",
                "recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    plan = {"cycle": 391, "dose": dose, "methods": ["curvature"], "compare": False,
            "failures": [], "cut_cadence": 15, "defrost_ratio": .3}
    occupied = 0.
    monkeypatch.setattr(policy.time, "time", lambda: 1300)
    monkeypatch.setattr(meter, "time", lambda: 1300)
    monkeypatch.setattr(meter, "monotonic", lambda: occupied)
    monkeypatch.setattr(bounded, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(bounded, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "checkpoint_digest", lambda *args, **kwargs: "a" * 64)
    monkeypatch.setattr(policy, "registered_arm_evidence", lambda *args: "fixture evidence")
    monkeypatch.setattr(bounded, "check_launch", lambda *args: None)
    monkeypatch.setattr(bounded, "qualify", lambda *args, **kwargs: True)
    monkeypatch.setattr(bounded, "publish", lambda *args: args[-2:])
    monkeypatch.setattr(bounded, "registered_average_control", lambda root, work, state, values, *a, **k:
                        (values, {"start": 1047250, "end": 1049000, "interval": 250}, 1800))
    calibrations, cuts = [], []

    def calibrate(script, *args, timeout):
        nonlocal occupied
        assert script == "scripts/pruning_reconstruction.py" and timeout > 0
        assert args[args.index("--checkpoint") + 1] == state["checkpoint"]
        origin = args[args.index("--output") + 1]
        outputs = [(origin, args[args.index("--budget") + 1], args[args.index("--target") + 1],
                    args[args.index("--risk-cap") + 1])]
        if "--also" in args:
            outputs.insert(0, args[args.index("--also") + 1:])
        calibrations.append([target for _, _, target, _ in outputs])
        occupied += 120
        for path, budget, target, risk in outputs:
            if interruption == "second pack only" and len(calibrations) == 1 and path == origin:
                break
            path.write_bytes(str(target).encode())
            receipt = {"source": state["checkpoint"], "target": target, "budget": budget, "risk_cap": risk,
                       "block": True, "curvature": True, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "initial_cut": {"pos_n": target, "pos_sum": budget}}
            if path != origin:
                receipt["shared_calibration_origin"] = str(origin.resolve())
            bounded.record(path.with_suffix(".json"), receipt)
        if interruption and len(calibrations) == 1:
            raise InterruptedError("calibration interrupted")

    def cut(root, work, parent, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        nonlocal occupied
        cuts.append(target)
        assert parent == state and method == "curvature" and budget == dose["budget"]
        pack = Path(bounded_cut["pack"])
        assert pack.read_text() == str(target)
        assert bounded_cut["sha256"] == hashlib.sha256(pack.read_bytes()).hexdigest()
        folder = work / label
        folder.mkdir(exist_ok=True)
        bounded.record(folder / "clock.json", bounded.meter_stamp(compute, compute.checkpoint()))
        seconds = 1800 if target == 52800 else 2560
        occupied += seconds
        return recorded_arm(policy, work, state, policy.pruning_recipe({"target": target}),
                            label.removeprefix("bounded_").removesuffix("_curvature"), seconds=seconds)

    monkeypatch.setattr(bounded, "run_script", calibrate)
    monkeypatch.setattr(bounded, "cut_arm", cut)
    ledger = tmp_path / "compute.json"
    if interruption:
        with (meter.ComputeBudget(ledger, 7200, deadline=option["deadline"]) as compute,
              pytest.raises(InterruptedError, match="calibration interrupted")):
            bounded.run_cycle(tmp_path, work, state, settings, compute)
    expected_calibration = 240 if interruption == "second pack only" else 120
    with meter.ComputeBudget(ledger, 7200, deadline=option["deadline"]) as compute:
        chosen, _ = bounded.run_cycle(tmp_path, work, state, settings, compute)
        assert bounded.run_cycle(tmp_path, work, state, settings, compute)[0] == chosen
        assert compute.occupied_seconds == 1800 + 2560 + expected_calibration
    expect_retry = interruption == "second pack only"
    assert calibrations == ([[66000, 52800], [52800]] if expect_retry else [[66000, 52800]])
    assert cuts == [52800, 66000]
    saved = policy.read_receipt(work / "sustained_average_result.json")
    assert saved["common_control_seconds"] == 1800
    assert [entry["candidate"]["calibration_seconds"] for entry in saved["arms"]] == [expected_calibration] * 2
    assert chosen["target"] == 52800


@pytest.mark.parametrize("outcome", ["pass", "failure", "signal", "capacity", "cutoff"])
@pytest.mark.parametrize("version", [1, 2])
def test_sustained_cycle_keeps_the_qualified_parent_and_resource_semantics(policy, tmp_path, monkeypatch, outcome, version):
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
    if version == 2:
        window.update(version=2, incumbent={"target": 100}, challenger={"target": 100, "return_step_divisor": 2})

        def digest(path, *, cache_for_next_branch):
            assert path == state["checkpoint"] and cache_for_next_branch
            return "c" * 64

        monkeypatch.setattr(policy, "checkpoint_digest", digest)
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
        challenger = (target == 120 or recipe.get("defrost_return_step_divisor") == 2)
        if version == 2:
            assert recipe["bounded_minimum_net"] == 510
        if challenger:
            if outcome in {"failure", "signal"}:
                raise subprocess.CalledProcessError(1 if outcome == "failure" else -15, "trainer")
            if outcome == "capacity":
                raise campaign.ResourceUnavailable("disk")
            if outcome == "cutoff":
                raise meter.DeadlineReached("saved")
        folder = work / label
        folder.mkdir(exist_ok=True)
        bounded.record(folder / "clock.json", bounded.meter_stamp(compute, compute.checkpoint()))
        if version == 2:
            short = label.removeprefix("bounded_").removesuffix(f"_{method}")
            arm = recorded_arm(policy, work, state, {
                "target": target, "restore_fraction": recipe["defrost_restore_fraction"],
                "return_step_divisor": recipe["defrost_return_step_divisor"]},
                short, method=method, cadence=8, ratio=.35, budget=budget, seconds=40 if challenger else 50)
            arm.pop("calibration_seconds")
            return arm
        arm = {"source": state["checkpoint"], "target": target, "run": label, "checkpoint": label, "step": 2000,
               "mode": method, "seconds": 40 if challenger and version == 2 else 50,
               "net": 8 * (target - round(.35 * target)),
               "cuts": [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": .001}] * 8}
        bounded.record(folder / "arm.json", arm)
        return arm

    monkeypatch.setattr(bounded, "cut_arm", cut)
    with meter.ComputeBudget(tmp_path / "ledger.json", 7200, deadline=deadline) as compute:
        if outcome in {"signal", "capacity"} or version == 2 and outcome != "pass":
            expected = {"capacity": campaign.ResourceUnavailable, "cutoff": meter.DeadlineReached}.get(
                outcome, subprocess.CalledProcessError)
            with pytest.raises(expected):
                bounded.run_cycle(tmp_path, work, state, settings, compute)
            assert not (work / "sustained_result.json").exists()
            return
        accepted = bounded.run_cycle(tmp_path, work, state, settings, compute)
        if version == 2:
            replayed = bounded.run_cycle(tmp_path, work, state, settings, compute)
    if version == 2:
        assert accepted["sustained"]["winner_recipe"]["return_step_divisor"] == 2
        assert matched == [("parent", 100), ("parent", 100)]
        assert replayed["wins"] == accepted["wins"] > 0
        assert replayed["comparison_complete"] is True and not replayed["needs_comparison"]
        return
    assert accepted["dose"]["target"] == (120 if outcome == "pass" else 100)
    assert accepted["sustained"]["comparison_qualified"] == (outcome == "pass")
    assert matched == ([("parent", 100), ("parent", 120)] if outcome == "pass" else [("parent", 100)])
