"""The refreshed mask only becomes a pruning parent after its deterministic qualification."""

import hashlib
import importlib
import json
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


@pytest.mark.parametrize(("passed", "full_headroom"), [(False, True), (True, True), (True, False)])
def test_batch_headroom_runs_one_wider_pair_and_replays_its_receipt(refresh, monkeypatch, passed, full_headroom):
    case = refresh
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    root, work, state, original = case.inputs
    original = {**original, "stage": {**original["stage"], "cuts": 4}, "stop_infeasible": True}
    trial = work / batch.DIRECTORY
    trial.mkdir()
    probe = batch.probe_plan(state, original)
    end = probe["end"]
    tip = root / batch.DIRECTORY / "ckpt" / f"step_{end:08d}"
    now = time.time()
    measured_top1 = (.836, .836, .836) if full_headroom else (.8353, .8352, .8355)
    rows = [{"step": step, "top1": top1, "loss": .625, "t": now}
            for step, top1 in zip((end - 500, end - 250, end), measured_top1, strict=True)]
    observed = {"plan_sha256": case.progressive.recipe_digest(probe), "checkpoint": str(tip), "window": rows, "passed": full_headroom}
    case.progressive.record(trial / "plan.json", probe)
    case.progressive.record(trial / "result.json", observed)
    monkeypatch.setattr(batch, "_measure_probe", lambda *_: observed)
    monkeypatch.setattr(batch, "control_source_holdout", lambda *_: rows[-1])
    launches = []

    def run_pair(root, work, plan, state, stage, compute, attempt):
        launches.append(stage)
        assert plan["source"] == str(tip) and plan["parent"] == state["checkpoint"]
        assert stage.start == end and stage.cuts == 8 and stage.target == (25344 if full_headroom else 19008)
        assert stage.lr == stage.floor_lr == 1.9e-6 and stage.nominal_net == (141928 if full_headroom else 106448)
        assert case.progressive.skips_moving_opening_holdout(plan, stage)
        assert plan["candidate_first"] and plan["training_seed"] == 0 and plan["continuous_compact_recovery"]
        assert "joint_reserve_calibration" not in plan and "incumbent_target" not in plan
        assert attempt == batch.ATTEMPT
        calibration = work / f"calibration_{attempt}"
        calibration.mkdir()
        pack = calibration / "calibration.pt"
        pack.write_bytes(b"cut selection")
        digest = hashlib.sha256(pack.read_bytes()).hexdigest()
        case.progressive.record(pack.with_suffix(".json"), {
            "source": str(tip), "target": stage.target, "sha256": digest,
            "training_images": 8000, "training_screen": {"images": 1024},
        })
        run = root / "batch_wider_candidate"
        run.mkdir()
        case.progressive.record(run / "config.json", {"init": {"ckpt": str(tip)}, "prune": {
            "bounded_pack": str(pack), "bounded_digest": digest, "bounded_method": "curvature", "adaptive_cut_target": stage.target,
        }})
        case.progressive.record(work / batch.PAIR, {"passed": passed, "net": stage.nominal_net, "plan": case.progressive.recipe_digest(plan),
                                                   "candidate": {"run": run.name}})
        raise InterruptedError("after the durable batch pair")

    def verify_pair(root, work, state, plan, stage, result, *, attempt):
        assert attempt == batch.ATTEMPT and result["plan"] == case.progressive.recipe_digest(plan)
        return result

    monkeypatch.setattr(case.progressive, "control_source_holdout", lambda *_: rows[-1])
    monkeypatch.setattr(batch, "run_attempt", run_pair)
    monkeypatch.setattr(batch, "_paired_result", verify_pair)
    args = (root, work, state, original)
    assert case.reanchor.can_reanchor(*args, case.deadline)
    with pytest.raises(InterruptedError, match="durable batch pair"):
        case.reanchor.run_reanchor(*args, case.compute)
    measured = batch.run_batch_wide(*args, case.compute)
    assert len(launches) == 1
    if passed:
        assert case.reanchor.replay_reanchor(*args) == measured
        assert case.progressive.reanchor_acceptance_reason(measured[0]) == "progressive_batch_headroom_wide_pair"
        frozen = trial / "pair_plan.json"
        plan = case.progressive.read(frozen)
        case.progressive.record(frozen, {**plan, "training_seed": 9})
        with pytest.raises(ValueError, match="reanchor evidence changed"):
            case.reanchor.replay_reanchor(*args)
        case.progressive.record(frozen, plan)
        (work / f"calibration_{batch.ATTEMPT}/calibration.pt").write_bytes(b"another selection")
        with pytest.raises(ValueError, match="calibration differs"):
            case.reanchor.replay_reanchor(*args)
    else:
        assert measured is None and not batch.can_batch_wide(work, original, case.compute.remaining_seconds)


def test_batch_headroom_rejects_a_passing_receipt_with_unqualified_top1(refresh, monkeypatch):
    case = refresh
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    root, work, state, original = case.inputs
    original = {**original, "stage": {**original["stage"], "cuts": 4}, "stop_infeasible": True}
    trial = work / batch.DIRECTORY
    trial.mkdir()
    probe = batch.probe_plan(state, original)
    end = probe["end"]
    tip = root / batch.DIRECTORY / "ckpt" / f"step_{end:08d}"
    tip.mkdir(parents=True)
    (tip / "recovery_average.pt").touch()
    parent_run = Path(state["checkpoint"]).parents[1]
    parent_run.mkdir()
    case.progressive.record(parent_run / "config.json", {"data": {}, "aug": {}, "model": {}})
    now = time.time()
    window = {step: {"step": step, "top1": acc, "loss": .625, "t": now}
              for step, acc in ((end - 500, .836), (end - 250, .8354), (end, .836))}
    case.progressive.record(trial / "plan.json", probe)
    case.progressive.record(trial / "result.json", {
        "plan_sha256": case.progressive.recipe_digest(probe), "checkpoint": str(tip), "window": list(window.values()), "passed": True,
    })

    def validate(_, inputs):
        assert inputs["train.grad_accum_steps"] == 2 and inputs["data.batch_size"] == 64
        assert inputs["collector.enabled"] is False and inputs["train.deterministic_recovery_holdout_start"] == end - 500

    monkeypatch.setattr(batch, "validate_training_inputs", validate)
    monkeypatch.setattr(batch, "complete_checkpoint", lambda *_: tip)
    monkeypatch.setattr(batch, "verify_control_anchor", lambda *_: end)
    monkeypatch.setattr(batch, "observed_full_recovery", lambda *a, **k: True)
    monkeypatch.setattr(batch, "physical_nonzeros", lambda *_: state["live_weights"])
    monkeypatch.setattr(batch, "holdout", lambda _: window)
    with pytest.raises(ValueError, match="verified measurements"):
        batch.run_batch_wide(root, work, state, original, case.compute)
    window[end - 250]["top1"] = .8349
    case.progressive.record(trial / "result.json", {
        "plan_sha256": case.progressive.recipe_digest(probe), "checkpoint": str(tip), "window": list(window.values()), "passed": False,
    })
    assert not batch.can_batch_wide(work, original, case.compute.remaining_seconds)


def test_batch_headroom_nonzero_receipt_requires_unchanged_model_and_mask(refresh, monkeypatch):
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    root, *_ = refresh.inputs
    tip = root / "warm/ckpt/step_00001750"
    tip.mkdir(parents=True)
    model, mask = tip / "model.pt", tip / "halt.pt"
    model.write_bytes(b"model")
    mask.write_bytes(b"mask")
    scans = []

    def scan(checkpoint, total):
        assert checkpoint == tip and total == 10
        scans.append(1)
        return 10 - len(scans)

    monkeypatch.setattr(batch, "physical_nonzeros", scan)
    assert batch._verified_probe_nonzeros(tip, 10) == batch._verified_probe_nonzeros(tip, 10) == 9
    model.write_bytes(b"changed model")
    assert batch._verified_probe_nonzeros(tip, 10) == batch._verified_probe_nonzeros(tip, 10) == 8
    mask.write_bytes(b"changed mask")
    assert batch._verified_probe_nonzeros(tip, 10) == batch._verified_probe_nonzeros(tip, 10) == 7
    assert len(scans) == 3

    def changing_scan(checkpoint, total):
        mask.write_bytes(b"changed during verification")
        return 8

    monkeypatch.setattr(batch, "physical_nonzeros", changing_scan)
    model.write_bytes(b"another model")
    with pytest.raises(ValueError, match="changed during physical verification"):
        batch._verified_probe_nonzeros(tip, 10)


@pytest.mark.parametrize("last", ["reserve", "accumulated", "capped", "cadence", "cadence_tail"])
def test_batch_headroom_replays_each_successful_followup(refresh, monkeypatch, last):
    case = refresh
    progressive = case.progressive
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    rescue = importlib.import_module("pruning_progressive_rescue")
    root, work, state, original = case.inputs
    original = {**original, "stage": {**original["stage"], "cuts": 4}, "stop_infeasible": True}
    trial = work / batch.DIRECTORY
    trial.mkdir()
    probe = batch.probe_plan(state, original)
    start = probe["end"]
    source = str(root / "warm/ckpt" / f"step_{start:08d}")
    now = time.time()
    opening = {"step": start, "top1": .8364, "loss": .626379, "t": now}
    observed = {"plan_sha256": progressive.recipe_digest(probe), "checkpoint": source, "window": [opening] * 3, "passed": True}
    progressive.record(trial / "plan.json", probe)
    progressive.record(trial / "result.json", observed)
    monkeypatch.setattr(batch, "_measure_probe", lambda *_: observed)
    monkeypatch.setattr(batch, "control_source_holdout", lambda *_: opening)
    _, _, plan, stage = batch._registered(root, work, state, original)
    wide_name = progressive.arm_name(root, original, f"candidate_{batch.ATTEMPT}", moving=True)
    end = stage.end + 500
    tip = root / wide_name / "ckpt" / f"step_{end:08d}"
    candidate = {"run": wide_name, "checkpoint": str(tip), "endpoint": end, "passed": False}
    rejected = {"candidate": candidate, "control": progressive.SKIPPED_CONTROL, "passed": False,
                "stage": asdict(stage), "mask_net": stage.nominal_net, "net": stage.nominal_net}
    holdouts = {step: {"step": step, "top1": score, "loss": .628, "t": now, "evaluator": "deterministic_eager"}
                for step, score in zip(range(end - 500, end + 1, 250), (.8351, .8348, .8352), strict=True)}
    arm_holdouts = {wide_name: holdouts}
    rejections = {wide_name: rejected}
    monkeypatch.setattr(batch, "holdout", lambda run, *, through_step: arm_holdouts[run.name])
    monkeypatch.setattr(batch, "verify_decision", lambda root, plan, state, stage, candidate, control: rejections[candidate["run"]])
    progressive.record(trial / "pair_plan.json", plan)
    progressive.record(work / batch.PAIR, rejected)

    calibration = work / f"calibration_{batch.ATTEMPT}"
    calibration.mkdir()
    pack = calibration / "calibration.pt"
    pack.write_bytes(b"cut selection")
    digest = hashlib.sha256(pack.read_bytes()).hexdigest()
    manifest = {"source": source, "target": stage.target, "sha256": digest, "training_images": 8000,
                "training_screen": {"images": 1024}, "budget": .05,
                "initial_cut": {"pos_n": stage.target, "neg_n": 0, "pos_sum": .0047}}
    progressive.record(pack.with_suffix(".json"), manifest)
    launches = []

    def run_pair(root, work, plan, state, stage, compute, attempt):
        launches.append(attempt)
        assert stage.start == start
        assert stage.target == (12672 if attempt == batch.CADENCE_ATTEMPT else 25344)
        assert plan["wide_rejection_sha256"] == progressive.recipe_digest(rejected)
        selected_pack, selected_digest = pack, digest
        if attempt == batch.RESERVE_ATTEMPT:
            assert stage.cuts == 4 and "grad_accum_steps" not in plan
        elif attempt == batch.ACCUMULATED_ATTEMPT:
            assert stage.cuts == 8 and plan["grad_accum_steps"] == 2
            assert plan["reserve_rejection_sha256"] == progressive.recipe_digest(rejections[reserve_name])
        else:
            assert "grad_accum_steps" not in plan
            if attempt == batch.CADENCE_ATTEMPT:
                assert stage.cuts == 15 and "continuous_compact_recovery" not in plan
                assert plan["capped_rejection_sha256"] == progressive.recipe_digest(rejections[capped_name])
                assert plan["checkpoint_every"] == progressive.CHECKPOINT_EVERY
            else:
                assert attempt == batch.CAPPED_ATTEMPT and stage.cuts == 8
            assert plan["accumulated_rejection_sha256"] == progressive.recipe_digest(rejections[accumulated_name])
            assert plan["max_layer_cut_fraction"] == .12 and "reused_batch_wide_calibration_sha256" not in plan
            assert plan["joint_cadence_target"] == 12672
            selected_pack = work / f"calibration_{attempt}/calibration.pt"
            selected_pack.parent.mkdir()
            selected_pack.write_bytes(f"new layer-capped selection at {stage.target}".encode())
            selected_digest = hashlib.sha256(selected_pack.read_bytes()).hexdigest()
            progressive.record(selected_pack.with_suffix(".json"), {**manifest, "max_layer_cut_fraction": .12,
                                                                    "target": stage.target, "sha256": selected_digest})
        if attempt in (batch.RESERVE_ATTEMPT, batch.ACCUMULATED_ATTEMPT):
            assert plan["reused_batch_wide_calibration_sha256"] == progressive.recipe_digest(manifest)
        run = root / progressive.arm_name(root, original, f"candidate_{attempt}", moving=True)
        run.mkdir()
        progressive.record(run / "config.json", {"init": {"ckpt": source}, "prune": {
            "bounded_pack": str(selected_pack), "bounded_digest": selected_digest, "bounded_method": "curvature",
            "adaptive_cut_target": stage.target, "max_layer_cut_fraction": plan.get("max_layer_cut_fraction"),
        }})
        result = {"passed": True, "candidate": {"run": run.name}, "net": stage.nominal_net}
        if (attempt == batch.RESERVE_ATTEMPT and last != "reserve"
                or attempt == batch.ACCUMULATED_ATTEMPT and last in ("capped", "cadence", "cadence_tail")
                or attempt == batch.CAPPED_ATTEMPT and last in ("cadence", "cadence_tail")
                or attempt == batch.CADENCE_ATTEMPT and last == "cadence_tail"):
            reserve_end = stage.end + 500
            if attempt == batch.CADENCE_ATTEMPT:
                reserve_end = stage.window[0]
            checkpoint = run / "ckpt" / f"step_{reserve_end:08d}"
            result = {"candidate": {"run": run.name, "checkpoint": str(checkpoint), "endpoint": reserve_end, "passed": False},
                      "control": progressive.SKIPPED_CONTROL, "passed": False, "stage": asdict(stage),
                      "net": stage.nominal_net, "mask_net": stage.nominal_net}
            rejections[run.name] = result
            arm_holdouts[run.name] = {
                step: {"step": step, "top1": score, "loss": .628, "t": now, "evaluator": "deterministic_eager"}
                for step, score in zip(range(reserve_end - 500, reserve_end + 1, 250), (.8346, .8348, .8347), strict=True)
            }
            if attempt == batch.CAPPED_ATTEMPT:
                arm_holdouts[run.name][reserve_end]["loss"] = .631327
            if attempt == batch.ACCUMULATED_ATTEMPT:
                (run / "metrics.jsonl").write_text("".join(json.dumps({"kind": "prune", "step": step,
                                                                       "layer_removed": {"tensor": 6000}}) + "\n"
                                                             for step in stage.cut_steps))
        progressive.record(work / f"progressive_attempt_{attempt}.json", result)
        return result

    reserve_name = progressive.arm_name(root, original, f"candidate_{batch.RESERVE_ATTEMPT}", moving=True)
    accumulated_name = progressive.arm_name(root, original, f"candidate_{batch.ACCUMULATED_ATTEMPT}", moving=True)
    capped_name = progressive.arm_name(root, original, f"candidate_{batch.CAPPED_ATTEMPT}", moving=True)

    def fixed_recovery(root, work, state, plan, stage, rejection, compute=None, *, attempt):
        assert last == "cadence_tail" and attempt == batch.CADENCE_ATTEMPT and stage.cuts == 15
        assert rejection == progressive.read(work / batch.CADENCE_PAIR)
        tail_work = work / rescue.recovery_directory(attempt)
        tail = {"end": stage.window[0] + 750}
        result = {"candidate": {"window": [opening]}, "control": {"window": [opening]},
                  "passed": True, "net": stage.nominal_net}
        if compute is not None:
            tail_work.mkdir()
            progressive.record(tail_work / "plan.json", tail)
            progressive.record(tail_work / "result.json", result)
        else:
            assert progressive.read(tail_work / "result.json") == result
        return tail, result

    monkeypatch.setattr(batch, "run_attempt", run_pair)
    monkeypatch.setattr(batch, "_paired_result", lambda *args, **kwargs: args[-1])
    monkeypatch.setattr(rescue, "run_rescue", fixed_recovery)
    monkeypatch.setattr(rescue, "replay", fixed_recovery)
    args = (root, work, state, original)
    assert case.reanchor.can_reanchor(*args, case.deadline)
    measured = case.reanchor.run_reanchor(*args, case.compute)
    expected_attempts = [batch.RESERVE_ATTEMPT, batch.ACCUMULATED_ATTEMPT, batch.CAPPED_ATTEMPT, batch.CADENCE_ATTEMPT]
    expected_attempts = expected_attempts[:["reserve", "accumulated", "capped", "cadence", "cadence_tail"].index(last) + 1]
    assert launches == expected_attempts
    assert measured[2]["net"] == {"reserve": 70964, "accumulated": 141928, "capped": 141928,
                                    "cadence": 133050, "cadence_tail": 133050}[last]
    reason = {"reserve": "progressive_batch_headroom_reserve_pair", "accumulated": "progressive_batch_accumulated_pair",
              "capped": "progressive_layer_capped_pair", "cadence": "progressive_layer_capped_cadence_pair",
              "cadence_tail": "progressive_layer_capped_cadence_recovery_pair"}[last]
    assert progressive.reanchor_acceptance_reason(measured[0]) == reason
    assert case.reanchor.replay_reanchor(*args) == measured
    if last == "cadence":
        cap_final = arm_holdouts[capped_name][max(arm_holdouts[capped_name])]
        cap_final["loss"] = opening["loss"] + .005001
        with pytest.raises(ValueError, match="layer-capped cadence lost its qualifying rejection"):
            case.reanchor.replay_reanchor(*args)
        cap_final["loss"] = .631327
    holdouts[end - 250]["top1"] = .831
    assert not batch.can_batch_wide(work, original, case.compute.remaining_seconds)
    with pytest.raises(ValueError, match="qualifying wider rejection"):
        case.reanchor.replay_reanchor(*args)


def test_rejected_compact_run_records_the_single_matched_control_observation(refresh, monkeypatch):
    case = refresh
    root, work, state, original = case.inputs
    rewarm, progressive = case.rewarm, case.progressive
    stage = progressive.Stage(start=1098500, cuts=8, target=12672, lr=1.9e-6, floor_lr=1.9e-6)
    step = stage.window[0]
    candidate = root / "candidate/ckpt" / f"step_{step:08d}"
    control = rewarm.reference_checkpoint(root, original, stage, step)
    decision = {"passed": False, "candidate": {"passed": False}}
    low = work / rewarm.WARM_LOW
    low.mkdir()
    progressive.record(low / "result.json", decision)
    now = time.time()
    rows = {path.parents[1]: {step: {"step": step, "top1": acc, "loss": ce, "t": now,
                                    "evaluator": rewarm.DETERMINISTIC_HOLDOUT}}
            for path, acc, ce in ((candidate, .8346, .62965), (control, .8358, .6271))}
    monkeypatch.setattr(rewarm, "candidate_source", lambda *a: (candidate, step))
    monkeypatch.setattr(rewarm, "verify_arm", lambda *a, **k: None)
    monkeypatch.setattr(rewarm, "verify_dose", lambda *a, **k: (70960, 70960))
    monkeypatch.setattr(rewarm, "holdout", rows.__getitem__)
    launched = []

    def reference(archive, directory, parent, plan, recipe, registered, compute):
        assert archive == root and parent == state and plan == original and recipe == stage
        assert registered["sources"] == {"candidate": str(candidate), "control": str(control)}
        assert registered["start"] == step and registered["physical_net"] == 70960
        launched.append(directory)

    monkeypatch.setattr(rewarm, "reference", reference)
    for _ in range(2):
        rewarm._probe_warm_low_control(root, work, state, original, stage, decision, case.compute)
    trial = work / rewarm.WARM_LOW_CONTROL
    assert launched == [trial]
    recorded = progressive.read(trial / "result.json")
    assert recorded["top1_gap"] == pytest.approx(-.0012) and recorded["ce_gap"] == pytest.approx(.00255)

    monkeypatch.setattr(rewarm, "verify_prefix", lambda *a: None)
    monkeypatch.setattr(rewarm, "control_source_holdout", lambda *a: rows[control.parents[1]][step])
    new_plan, short = rewarm._short_plan(root, work, state, original, stage, decision)
    assert (short.start, short.cuts, short.target, short.nominal_net) == (step, 4, 25344, 70964)
    assert short.lr == short.floor_lr == stage.lr
    assert new_plan["source"] == str(control) and new_plan["parent"] == state["checkpoint"]
    assert new_plan["control_source_holdout_sha256"] == progressive.recipe_digest(rows[control.parents[1]][step])
    assert new_plan["checkpoint_every"] == 1250 and new_plan["early_control_holdout_every"] == 500


@pytest.mark.parametrize("rescue_attempt", [None, "compact", "compact_smooth", "compact_warm", "compact_warm_low"])
def test_compact_pair_keeps_accepted_parent_and_reuses_the_verified_opening(refresh, monkeypatch, rescue_attempt):
    case = refresh
    rewarm, progressive = case.rewarm, case.progressive
    rescued = rescue_attempt is not None
    low = rescue_attempt == rewarm.WARM_LOW
    warm = rescue_attempt == rewarm.WARM_COMPACT or low
    _, work, state, original = case.inputs
    state["holdout"] = {"step": state["step"], "top1": .8358, "loss": .6289}
    plan = rewarm._refresh_plan(work, state, original)
    progressive.record(case.trial / "plan.json", plan)
    observed = {**case.observed, "plan_sha256": progressive.recipe_digest(plan), "passed": False,
                "holdouts": [{**row, "top1": .8344} for row in case.observed["holdouts"]]}
    progressive.record(case.trial / "result.json", observed)
    monkeypatch.setattr(rewarm, "_measure_refresh", lambda *a: observed)
    starting_holdouts = {state["checkpoint"]: state["holdout"]}
    monkeypatch.setattr(rewarm, "control_source_holdout", lambda plan, stage: starting_holdouts[plan["source"]])
    assert not case.reanchor.can_reanchor(*case.inputs, case.deadline)

    def verified_opening(receipt_work, registered, stage, *, label):
        assert receipt_work == work
        assert stage.cuts == 8 and stage.target == 12672
        if label == "calibration_compact_warm":
            assert low and registered["source"] == probe["checkpoint"] and stage.lr > stage.floor_lr
            return "same-warm-source-opening"
        assert registered == original and label == "calibration_0"
        return "unchanged-signed-opening"

    def run_pair(root, workspace, plan, parent, stage, compute, attempt):
        if attempt == rewarm.WARM_COMPACT:
            assert warm and plan["source"] == probe["checkpoint"] and plan["parent"] == state["checkpoint"]
            assert (stage.start, stage.end, stage.cuts, stage.target) == (1098500, 1100250, 8, 12672)
            assert plan["live_stage2_cut_fraction"] == .18 and plan["rewarm_sha256"] == progressive.recipe_digest(probe)
            assert plan["control_source_holdout_sha256"] == progressive.recipe_digest(probe["window"][-1])
            assert not any(key.startswith("reused_") for key in plan)
            if low:
                return {"passed": False, "net": 0, "candidate": {"passed": False}}
            return {"passed": True, "net": 70960}
        if attempt == rewarm.WARM_LOW:
            assert low and plan["source"] == probe["checkpoint"] and plan["parent"] == state["checkpoint"]
            assert stage.lr == stage.floor_lr == 1.9e-6 and stage.cuts == 8 and stage.target == 12672
            assert plan["stage"] == asdict(stage) and plan["reused_warm_calibration_sha256"] == "same-warm-source-opening"
            return {"passed": True, "net": 70960}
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
        tail_attempt = "compact_smooth" if warm else rescue_attempt
        if tail_attempt == "compact_smooth":
            prior = work / rewarm.recovery_directory("compact")
            prior.mkdir()
            window = [{"t": time.time(), "loss": .629, "top1": acc} for acc in (.8361, .8362, .8344)]
            rejection = {"passed": False, "candidate": {"passed": False, "window": window}}
            progressive.record(prior / "result.json", rejection)
            assert rewarm.compact_tail_attempt(work, original) == tail_attempt
            window[-1]["top1"] = .8339
            progressive.record(prior / "result.json", rejection)
            assert rewarm.compact_tail_attempt(work, original) is None
            window[-1]["top1"] = .8344
            progressive.record(prior / "result.json", rejection)
        tail_work = work / rewarm.recovery_directory(tail_attempt)
        tail_work.mkdir()
        tail_plan = {"end": 1099250, "attempt": tail_attempt, "cycle": 405, "variant": "progressive_near_miss",
                     "work": "progressive_v3"}
        tail_pair = {"passed": True, "net": 70960,
                     **{role: {"window": [{"t": time.time()}]} for role in ("candidate", "control")}}
        if warm:
            tail_pair = {"passed": False, "candidate": {"passed": False, "window": [
                {"t": time.time(), "loss": .629, "top1": acc} for acc in (.8354, .835, .8349)
            ]}}
            probe = {"checkpoint": str(case.inputs[0] / "reanchor_probe/ckpt/step_01098500"), "passed": False,
                     "window": [{"top1": acc, "loss": .6269} for acc in (.8357, .8359, .8359)]}
            starting_holdouts[probe["checkpoint"]] = probe["window"][-1]
            reanchor_work = work / "reanchor"
            reanchor_work.mkdir()
            evidence = {"end": 1098500}
            progressive.record(reanchor_work / "plan.json", evidence)
            progressive.record(reanchor_work / "probe.json", probe)
            monkeypatch.setattr(rewarm, "_plan", lambda *a: evidence)
            monkeypatch.setattr(rewarm, "_verified_probe", lambda *a: probe)
            monkeypatch.setattr(rewarm, "freeze", lambda *a, **k: tail_plan)
            monkeypatch.setattr(rewarm, "verify_tail", lambda *a: tail_pair["candidate"])
            if low:
                trial_checkpoint = case.inputs[0] / "rejected_warm"
                monkeypatch.setattr(rewarm, "candidate_source", lambda root, state, plan, stage, result, attempt:
                                    (trial_checkpoint, stage.window[0]) if attempt == rewarm.WARM_COMPACT else None)
                monkeypatch.setattr(rewarm, "holdout", lambda *a: {1099750: {
                    "evaluator": rewarm.DETERMINISTIC_HOLDOUT, "top1": .8348, "loss": .6305, "t": time.time(),
                }})
                monkeypatch.setattr(rewarm, "verify_arm", lambda *a, **k: None)
                monkeypatch.setattr(rewarm, "verify_dose", lambda *a, **k: (70960, 70960))
        progressive.record(tail_work / "plan.json", tail_plan)
        progressive.record(tail_work / "result.json", tail_pair)

        def replay_tail(root, workspace, prior, plan, stage, rejected, *, attempt):
            assert attempt == tail_attempt and rejected == {"passed": False, "net": 0} and stage.cuts == 8
            return None if warm else (tail_plan, tail_pair)

        monkeypatch.setattr(rewarm, "run_rescue", lambda *a, **k: replay_tail(*a[:-1], **k))
        monkeypatch.setattr(rewarm, "replay_rescue", replay_tail)
    assert case.reanchor.can_reanchor(*case.inputs, case.deadline)
    result = case.reanchor.run_reanchor(*case.inputs, case.compute)
    assert result[2]["net"] == 70960
    reason = "progressive_compact_recovery_pair" if rescued and not warm else "progressive_compact_pair"
    assert progressive.reanchor_acceptance_reason(result[0]) == reason
    if rescued and not warm:
        assert result[2]["recovery_end"] == tail_plan["end"]
        assert result[0]["compact_tail_sha256"] == progressive.recipe_digest(tail_plan)
    if warm:
        assert result[0]["source"] == probe["checkpoint"] and result[1].start == 1098500
        if low:
            assert result[1].lr == result[1].floor_lr
        tail_pair["candidate"]["window"][-1]["top1"] = .8344
        progressive.record(tail_work / "result.json", tail_pair)
        assert case.rewarm._warm_compact_rejection(work, original) is None
        tail_pair["candidate"]["window"][-1]["top1"] = .8349
        progressive.record(tail_work / "result.json", tail_pair)
    assert case.reanchor.replay_reanchor(*case.inputs) == result
