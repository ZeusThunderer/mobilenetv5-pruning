"""A progressive warm source must replay both rejections and the fixed-mask probe."""

import importlib
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def headroom(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    policy = importlib.import_module("pruning_progressive_headroom")
    progressive = importlib.import_module("pruning_progressive")
    deadline = time.time() + 6000
    stage = progressive.Stage(start=2500, cuts=15, target=25344)

    def row(step, top1=.838, loss=.63):
        return {"kind": "holdout", "step": step, "t": time.time() - 120, "top1": top1, "loss": loss,
                "evaluator": "deterministic_eager"}

    def metrics(run, holdouts):
        rows = [*holdouts, *({"kind": "recovery_weight_average", "step": reading["step"]} for reading in holdouts)]
        (run / "metrics.jsonl").write_text("".join(json.dumps(value) + "\n" for value in rows))

    def save(name, step, source, *, recipe=None, moving=False, fixed_start=None):
        run = tmp_path / name
        checkpoint = run / "ckpt" / f"step_{step:08d}"
        checkpoint.mkdir(parents=True)
        config = {"init": {"ckpt": str(source)}, "prune": {"enabled": moving}, "defrost": {"enabled": moving},
                  "collector": {"enabled": moving}, "seed": 0, "data": {"eval_splits": ["holdout"]},
                  "model": {"drop_rate": .2}, "aug": {"train_img_size": 224, "smoothing": 0.},
                  "optim": {"lr": stage.lr, "schedule": "constant"},
                  "train": {"steps": policy.SPAN, "eval_every": 250, "eval_relative": True,
                            "recovery_weight_average_every": 250, "deterministic_recovery_holdout": True,
                            "fixed_recovery_average_start": fixed_start}}
        if recipe is not None:
            config["optim"].update(schedule="linear_tail_recovery", recovery_start_step=recipe.fixed,
                                   recovery_decay_steps=recipe.end - recipe.fixed, min_lr_ratio=recipe.floor_lr / recipe.lr)
            config["train"].update(steps=recipe.end - recipe.start, fixed_recovery_average_start=None if moving else recipe.average_from,
                                   moving_recovery_average_start=recipe.average_from if moving else None)
        progressive.record(run / "config.json", config)
        progressive.record(checkpoint / "meta.json", {"step": step})
        for component in ("model", "optimizer", "scheduler", "recovery_average", *(("collector",) if moving else ())):
            (checkpoint / f"{component}.pt").touch()
        torch.save({"masks": [torch.tensor([True, False])]}, checkpoint / "halt.pt")
        return run, checkpoint

    _, parent = save("accepted", 1000, None)
    _, warm = save("old_warm", stage.start, parent)
    state = {"cycle": 394, "step": 1000, "checkpoint": str(parent)}
    work = tmp_path / "cycle_395/progressive_v2"
    work.mkdir(parents=True)
    registration = {"work": "progressive_v2", "candidate_first": True, "parent": str(parent), "source": str(warm),
                    "cycle": 395, "stage": asdict(stage), "deadline": deadline, "max_loss": .69, "min_top1": .835}
    plan_sha = progressive.recipe_digest(registration)
    progressive.record(work / "progressive_plan.json", registration)
    reference_run, source = save(f"fast_c395_progressive_control_{stage.control_key}", stage.end, warm, recipe=stage)
    previous_window = [row(step, top1=.834 if i == 1 else .836) for i, step in enumerate(stage.window)]
    metrics(reference_run, previous_window)

    rejection_digests, candidates = [], []
    for attempt, recipe in enumerate((stage, progressive.retry_stage(stage, False, candidate_first=True))):
        name = f"fast_c395_progressive_v2_candidate_{attempt}"
        run, tip = save(name, recipe.end, warm, recipe=recipe, moving=True)
        rejected = [row(step, top1=.8349) for step in recipe.window]
        metrics(run, rejected)
        identity = {"plan_sha256": plan_sha, "stage": asdict(recipe)}
        arm = {**identity, "run": name, "checkpoint": str(tip), "window": rejected, "passed": False}
        decision = {**identity, "candidate": arm, "control": progressive.SKIPPED_CONTROL, "paired": [],
                    "passed": False, "mask_net": recipe.nominal_net, "net": recipe.nominal_net}
        progressive.record(work / f"progressive_candidate_{attempt}.json", arm)
        progressive.record(work / f"progressive_attempt_{attempt}.json", decision)
        rejection_digests.append(progressive.recipe_digest(decision))
        candidates.append(tip)

    end = stage.end + policy.SPAN
    run, tip = save("fast_c395_progressive_v2_control_headroom", end, source, fixed_start=stage.end)
    window = [row(step) for step in range(stage.end + 250, end + 1, 250)]
    metrics(run, window)
    probe = work / "headroom"
    probe.mkdir()
    plan = {"progressive_plan_sha256": plan_sha, "parent": str(parent), "source": str(source), "start": stage.end,
            "end": end, "lr": stage.lr, "deadline": deadline, "previous_window": previous_window, "min_top1": .837,
            "max_ce": .631, "rejections": rejection_digests}
    progressive.record(probe / "plan.json", plan)
    receipt = {"plan_sha256": progressive.recipe_digest(plan), "checkpoint": str(tip), "window": window, "passed": True}
    progressive.record(probe / "result.json", receipt)
    return SimpleNamespace(policy=policy, progressive=progressive, root=tmp_path, work=work, probe=probe, deadline=deadline,
                           state=state, plan=plan, tip=tip, receipt=receipt, candidates=candidates, metrics=metrics,
                           save=save, row=row)


@pytest.mark.parametrize("rotated", [None, 0, 1])
def test_headroom_replays_real_mask_and_holdout_records(headroom, rotated):
    proof = headroom
    if rotated is not None:
        candidate = proof.candidates[rotated]
        proof.progressive.record(proof.policy.rejection_rotation(proof.work, rotated), {
            "result_sha256": proof.plan["rejections"][rotated], "checkpoint": str(candidate),
        })
        shutil.rmtree(candidate)
    expected = {"checkpoint": str(proof.tip), "receipt_sha256": proof.progressive.recipe_digest(proof.receipt)}
    assert proof.policy.verify_headroom(proof.root, proof.state, proof.deadline) == expected
    with pytest.raises(ValueError, match="parent and deadline"):
        proof.policy.verify_headroom(proof.root, proof.state, proof.deadline + 1)


def test_alternate_rate_probe_verifies_its_decay_and_exact_fixed_mask(headroom):
    h = headroom
    start = h.state["step"]
    plan = {"parent": h.state["checkpoint"], "start": start, "end": start + 1250,
            "lr": 3.8e-6, "floor_lr": 1.9e-6, "decay_from": start + 500, "average_from": start + 500,
            "min_top1": .835, "max_ce": .631, "deadline": h.deadline}
    run, tip = h.save("alternate_rate", plan["end"], plan["parent"], fixed_start=plan["average_from"])
    config = h.progressive.read(run / "config.json")
    config["optim"].update(schedule="linear_tail_recovery", lr=plan["lr"], min_lr_ratio=.5,
                           recovery_start_step=start + 500, recovery_decay_steps=750)
    config["train"].update(steps=1250, deterministic_recovery_holdout_start=start + 750)
    h.progressive.record(run / "config.json", config)
    window = [h.row(at) for at in range(start + 750, start + 1251, 250)]
    h.metrics(run, window)
    assert h.policy.fixed_mask_probe_result(h.root, h.state, plan, tip) == {
        "plan_sha256": h.progressive.recipe_digest(plan), "checkpoint": str(tip), "window": window, "passed": True,
    }
    config["optim"]["min_lr_ratio"] = 1.
    h.progressive.record(run / "config.json", config)
    error = importlib.import_module("pruning_campaign").TrainingInputsError
    with pytest.raises(error, match="optim.min_lr_ratio"):
        h.policy.fixed_mask_probe_result(h.root, h.state, plan, tip)


def test_direct_probe_reuses_the_accepted_mask_and_caps_the_new_dose(headroom, monkeypatch):
    h = headroom
    original = h.progressive.read(h.work / "progressive_plan.json")
    stage = h.progressive.Stage(**original["stage"])
    _, parent = h.save("direct_accepted", stage.start, h.state["checkpoint"])
    original.update(parent=str(parent), source=str(parent), registration_sha256="active")
    h.progressive.record(h.work / "progressive_plan.json", original)
    for attempt, candidate in enumerate(h.candidates):
        run = candidate.parents[1]
        config = h.progressive.read(run / "config.json")
        config["init"]["ckpt"] = str(parent)
        h.progressive.record(run / "config.json", config)
        path = h.work / f"progressive_attempt_{attempt}.json"
        rejection = h.progressive.read(path)
        rejection["plan_sha256"] = rejection["candidate"]["plan_sha256"] = h.progressive.recipe_digest(original)
        h.progressive.record(path, rejection)
        h.progressive.record(h.work / f"progressive_candidate_{attempt}.json", rejection["candidate"])
    state = {**h.state, "step": stage.start, "checkpoint": str(parent),
             "deadline_policy": {"progressive": {"stage": {"target": 12672}, "registration_sha256": "active"}}}
    h.progressive.record(h.root / "accepted.json", state)
    status = {"state": "quality_stop", "reason": h.progressive.QUALITY_STOP_V2}
    h.progressive.record(h.root / "status.json", status)
    monkeypatch.setattr(h.policy, "timed_phase", lambda *a: lambda: 60)
    launches = []

    def activity(work, plan, label, train, name, root, source, selection, start, steps, *, lr, training_options, before_launch):
        assert work == h.work and source == parent and selection is None and steps == 1250 and lr == stage.floor_lr
        assert plan["candidate_first"] is True and label == name
        assert training_options["deterministic_recovery_holdout_start"] == start + 750
        average = training_options["fixed_recovery_average_start"]
        run, tip = h.save(name, start + steps, parent, fixed_start=average)
        config = h.progressive.read(run / "config.json")
        config["train"].update(steps=steps, deterministic_recovery_holdout_start=start + 750)
        config["optim"]["lr"] = lr
        h.progressive.record(run / "config.json", config)
        h.metrics(run, [h.row(at) for at in range(start + 750, start + 1251, 250)])
        launches.append(tip)
        return tip

    monkeypatch.setattr(h.policy, "activity", activity)
    compute = SimpleNamespace(remaining_seconds=6500, deadline=h.deadline)
    result = h.policy.run_direct_headroom(h.root, state, compute)
    assert result["passed"] and len(launches) == 1
    assert h.policy.run_direct_headroom(h.root, state, compute) == result and len(launches) == 1
    assert h.progressive.read(h.root / "accepted.json") == state
    settings = {"progressive_pruning": {"version": 2}}
    request = h.progressive.headroom_registration(h.root, state, settings, h.deadline)
    assert request["version"] == 3 and request["initial_target"] == 12672 and request["warm_anchor"] == str(launches[0])
    assert h.progressive.verify_headroom_request(h.root, state, request, h.deadline)["receipt_sha256"] == request["headroom_sha256"]
    with pytest.raises(ValueError, match="qualified headroom dose"):
        h.progressive.verify_headroom_request(h.root, state, {**request, "initial_target": 25344}, h.deadline)
    torch.save({"masks": [torch.tensor([False, True])]}, launches[0] / "halt.pt")
    with pytest.raises(ValueError, match="changed the accepted mask"):
        h.policy.verify_headroom(h.root, state, h.deadline)


def test_lower_rate_retry_reuses_verified_warm_input_and_both_rejections(headroom):
    h = headroom
    p = h.progressive
    deadline = h.deadline
    state = {**h.state, "accepted_at": time.time() - 300}
    settings = {"mode": "moving", "prunable_weights": 2, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": {"version": 2, "baseline_calendar_rate": 100}}
    p.record(h.root / "accepted.json", state)
    p.record(h.root / "status.json", {"state": "quality_stop", "reason": p.QUALITY_STOP_V2})
    warm = p.headroom_registration(h.root, state, settings, deadline)
    settings["progressive_pruning"] = warm
    previous = h.work.parent / p.PROGRESSIVE_WORK[3]
    previous.mkdir()
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=6000, checkpoint=lambda: 6000)
    original, primary = p.registered_plan(h.root, previous, state, settings, compute)
    for attempt, stage in enumerate((primary, p.reserve_stage(primary, original, False))):
        name = p.arm_name(h.root, original, f"candidate_{attempt}", moving=True)
        run, tip = h.save(name, stage.end, h.tip, recipe=stage, moving=True)
        config = p.read(run / "config.json")
        config["train"].update(ckpt_every=p.CHECKPOINT_EVERY, deterministic_recovery_holdout_start=stage.window[0])
        p.record(run / "config.json", config)
        window = [h.row(step, top1=.8349) for step in stage.window]
        h.metrics(run, window)
        identity = {"plan_sha256": p.recipe_digest(original), "stage": asdict(stage)}
        receipt = {**identity, "run": name, "checkpoint": str(tip), "window": window, "passed": False}
        p.record(previous / f"progressive_candidate_{attempt}.json", receipt)
        p.record(previous / f"progressive_attempt_{attempt}.json", {**identity, "candidate": receipt,
                 "control": p.SKIPPED_CONTROL, "paired": [], "passed": False})
    stop = {"state": "quality_stop", "reason": p.QUALITY_STOP_V3}
    p.record(h.root / "status.json", stop)
    retry = h.policy.lower_lr_registration(h.root, state, settings, deadline)
    assert retry["warm_anchor"] == warm["warm_anchor"] and retry["initial_target"] == warm["initial_target"]
    assert retry["version"] == 4 and retry["initial_lr"] == primary.lr / 2
    settings["progressive_pruning"] = retry
    assert p.launch_authorized(state, settings, stop, deadline, root=h.root)
    work = h.work.parent / p.PROGRESSIVE_WORK[4]
    work.mkdir()
    plan, stage = p.registered_plan(h.root, work, state, settings, compute)
    assert stage.target == primary.target and stage.floor_lr == primary.floor_lr and stage.window == primary.window
    assert stage.lr == 3.75e-6 and plan["min_top1"] == original["min_top1"] and plan["max_loss"] == original["max_loss"]
    assert plan["source"] == original["source"] and plan["lower_lr_sha256"] == retry["lower_lr_sha256"]
    assert p.arm_name(h.root, plan, "candidate_0", moving=True) != p.arm_name(h.root, original, "candidate_0", moving=True)
    assert p.registered_plan(h.root, work, state, settings, compute) == (plan, stage)
    following = p.next_stage({"stage": asdict(stage), "attempt": 0, "quality_streak": 1}, stage.end,
                             version=4, grow_dose=True)
    assert following.lr == stage.lr and following.floor_lr == stage.floor_lr
    pack = previous / "calibration_0/calibration.pt"
    pack.parent.mkdir()
    p.record(pack.with_suffix(".json"), {"source": str(h.tip), "block": True, "curvature": True, "model_drop_rate": .2,
             "label_smoothing": 0., "train_img_size": 224, "row_cut_fraction": .005, "first_row_cut_fraction_max": .02,
             "emphasize_signed_strength": True, "minimize_signed_spend": True, "signed_spend_margin": p.SIGNED_MARGIN,
             "activation_residual": True, "layer_costs": [], "pruning_config": str(Path("configs/prune_moving.yaml").resolve()),
             "budget": p.SIGNED_BUDGET, "target": stage.target, "risk_cap": p.RISK_CAP, "sha256": "calibrated",
             "initial_cut": {"pos_n": stage.target, "pos_sum": .004}, "training_images": 8000,
             "training_screen": {"images": 1024}})
    pack.touch()
    assert p.calibration(h.root, work, plan, stage, compute, "calibration_0")["pack"] == str(pack)
    settings["progressive_pruning"] = {**retry, "initial_lr": primary.lr}
    with pytest.raises(ValueError, match="lower learning rate differs"):
        p.launch_authorized(state, settings, stop, deadline, root=h.root)
    path = previous / "progressive_attempt_1.json"
    p.record(path, {**p.read(path), "passed": True})
    settings["progressive_pruning"] = retry
    with pytest.raises(ValueError, match="both registered absolute rejections"):
        p.launch_authorized(state, settings, stop, deadline, root=h.root)
    assert p.read(h.root / "accepted.json") == state


def test_headroom_rejects_unwitnessed_or_altered_primary_rotation(headroom):
    proof = headroom
    opening = proof.candidates[0]
    shutil.rmtree(opening)
    with pytest.raises(FileNotFoundError):
        proof.policy.verify_headroom(proof.root, proof.state, proof.deadline)
    rotation = proof.work / "progressive_rejected_rotation.json"
    proof.progressive.record(rotation, {"result_sha256": "unrelated", "checkpoint": str(opening)})
    with pytest.raises(ValueError, match="rotation witness"):
        proof.policy.verify_headroom(proof.root, proof.state, proof.deadline)

    proof.progressive.record(rotation, {"result_sha256": proof.plan["rejections"][0], "checkpoint": str(opening)})
    result = proof.progressive.read(proof.work / "progressive_attempt_0.json")
    result["candidate"]["window"][0]["top1"] = .837
    proof.metrics(opening.parents[1], result["candidate"]["window"])
    with pytest.raises(ValueError, match="measured absolute rejection"):
        proof.policy.verify_headroom(proof.root, proof.state, proof.deadline)


def test_headroom_rejects_a_swapped_reserve_and_a_changed_mask(headroom):
    proof = headroom
    reserve = proof.work / "progressive_attempt_1.json"
    original = proof.progressive.read(reserve)
    proof.progressive.record(reserve, {**original, "stage": proof.progressive.read(proof.work / "progressive_attempt_0.json")["stage"]})
    with pytest.raises(ValueError, match="both registered absolute rejections"):
        proof.policy.verify_headroom(proof.root, proof.state, proof.deadline)
    proof.progressive.record(reserve, original)
    torch.save({"masks": [torch.tensor([False, True])]}, proof.tip / "halt.pt")
    with pytest.raises(ValueError, match="fixed-mask recovery schedule"):
        proof.policy.verify_headroom(proof.root, proof.state, proof.deadline)


def test_headroom_rejects_a_different_fixed_mask_training_recipe(headroom):
    proof = headroom
    path = proof.tip.parents[1] / "config.json"
    config = proof.progressive.read(path)
    config["init"]["saved_mask_repair"] = "repair.json"
    proof.progressive.record(path, config)
    with pytest.raises(ValueError, match="init.saved_mask_repair"):
        proof.policy.verify_headroom(proof.root, proof.state, proof.deadline)


def test_complete_failed_probe_is_available_only_as_comparison_evidence(headroom):
    proof = headroom
    proof.receipt["window"][1]["top1"] = .8369
    proof.receipt["passed"] = False
    proof.metrics(proof.tip.parents[1], proof.receipt["window"])
    proof.progressive.record(proof.probe / "result.json", proof.receipt)
    measured = proof.policy.verify_headroom_probe(proof.root, proof.state, proof.deadline)
    assert measured["passed"] is False and measured["checkpoint"] == str(proof.tip)
    assert measured["receipt_sha256"] == proof.progressive.recipe_digest(proof.receipt)
    with pytest.raises(ValueError, match="qualifying deterministic window"):
        proof.policy.verify_headroom(proof.root, proof.state, proof.deadline)


@pytest.mark.parametrize(("field", "value"), [("top1", .8369), ("loss", .63101), ("evaluator", "compiled")])
def test_headroom_rechecks_the_quality_window_even_if_the_receipt_agrees(headroom, field, value):
    proof = headroom
    proof.receipt["window"][-1][field] = value
    proof.metrics(proof.tip.parents[1], proof.receipt["window"])
    proof.progressive.record(proof.probe / "result.json", proof.receipt)
    with pytest.raises(ValueError, match="deterministic window|fixed-mask recovery schedule"):
        proof.policy.verify_headroom(proof.root, proof.state, proof.deadline)
