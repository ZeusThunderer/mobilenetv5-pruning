import hashlib
import importlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sparsify.models.params import prunable
from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_bounded")


def test_saved_mask_dose_rejects_a_protected_change_even_with_matching_totals(policy, tmp_path):
    source, candidate = tmp_path / "parent", tmp_path / "candidate"
    for path in (source, candidate):
        path.mkdir()
    before = [torch.tensor([False, True]), torch.tensor([False, False])]
    torch.save({"masks": before}, source / "halt.pt")
    (candidate / "halt.pt").touch()
    changed = [torch.tensor([True, True]), before[1]]
    permitted = [before[0], torch.tensor([True, False])]
    assert policy.saved_mask_removals_match(source, candidate, 4, 3, 2, 1, candidate_masks=changed)
    assert not policy.saved_mask_removals_match(source, candidate, 4, 3, 2, 1, candidate_masks=changed, protected_slots=(0,))
    assert policy.saved_mask_removals_match(source, candidate, 4, 3, 2, 1, candidate_masks=permitted, protected_slots=(0,))


def test_retry_halves_the_realized_count_and_signed_spend(policy):
    events = [{"pos_n": n, "pos_sum": s, "pos_rms_ceiling": None} for n, s in [(297038, .00599), (276682, .00598)]]
    dose = policy.smaller_dose(events, {"target": 605889, "budget": .006, "risk_cap": .000025})
    assert dose == {"target": 138341, "budget": .00299, "risk_cap": .000025}


def test_new_calibration_directory_exists_before_the_gpu_child_starts(policy, tmp_path, monkeypatch):
    directory = tmp_path / "cycle_383" / "new_arm"
    source = str(tmp_path / "accepted" / "ckpt" / "step_01021250")
    dose = {"target": 100000, "budget": .05, "risk_cap": .000032}
    monkeypatch.setattr(policy, "check_launch", lambda *_: None)

    def calibrate(*arguments, timeout):
        path = Path(arguments[arguments.index("--output") + 1])
        assert path.parent.is_dir()
        assert timeout == 90
        path.write_bytes(b"verified calibration fixture")
        policy.record(path.with_suffix(".json"), {**dose, "source": source, "sha256": "digest",
                                                 "initial_cut": {"pos_n": 100000, "pos_sum": .013}})

    monkeypatch.setattr(policy, "run_script", calibrate)
    result = policy.prepare_pack(tmp_path, directory, source, dose, None, lambda: 90)
    assert result == {"pack": str(directory / "calibration.pt"), "sha256": "digest", "risk_cap": .000032}


@pytest.mark.parametrize("deterministic", [False, True])
def test_full_averaging_comparison_replays_the_candidate_boundary_from_a_verified_prefix(policy, tmp_path, monkeypatch,
                                                                                         deterministic):
    work = tmp_path / "cycle_383"
    work.mkdir()
    start, boundary, end = 1021250, 1022250, 1023250

    def endpoint(name, step):
        path = tmp_path / name / "ckpt" / f"step_{step:08d}"
        path.mkdir(parents=True)
        policy.record(path / "meta.json", {"step": step})
        for component in ("model", "optimizer", "scheduler", "collector", "halt"):
            (path / f"{component}.pt").touch()
        return path

    def observed(path, loss, coverage):
        evaluator = {"evaluator": "deterministic_eager"} if deterministic else {}
        rows = [row for step in range(boundary + 250, coverage + 1, 250) for row in (
            {"step": step, "kind": "recovery_weight_average"},
            {"step": step, "kind": "holdout", "loss": loss, "top1": .839, **evaluator},
        )]
        (path.parents[1] / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))

    parent = endpoint("parent", start)
    prefix = endpoint("prefix", start + 750)
    candidate = endpoint("candidate", end)
    state = {"checkpoint": str(parent), "step": start, "cycle": 382}
    recipe = {"recovery_profile": "low", "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
              "bounded_train_img_size": 224, "bounded_label_smoothing": 0., "bounded_drop_rate": .2,
              "recovery_weight_average_every": 250, "match_full_weight_averaging": True}
    moving = {"train": {"collect_until_step": start + 929, "recovery_weight_average_every": 250},
              "defrost": {"until_offset": 929}}
    if deterministic:
        recipe["deterministic_recovery_holdout"] = True
        moving["train"]["deterministic_recovery_holdout"] = True
    policy.record(candidate.parents[1] / "config.json", moving)
    observed(candidate, .627, end)
    schedule, suffix = policy.control_schedule(recipe, start)
    policy.record(work / f"bounded_controls{suffix}.json", [{"source": str(parent), "checkpoint": str(prefix),
                                                           "end": start + 750, "mask_positions_verified": True, **schedule}])
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda parent, control: True)
    launches = []

    def train(name, root, source, selection, step, steps, *, lr, before_launch, training_options):
        assert training_options.get("deterministic_recovery_holdout", False) is deterministic
        launches.append((source, step, steps, lr, training_options["fixed_recovery_average_start"]))
        control = endpoint(name, end)
        training = {"fixed_recovery_average_start": boundary, "deterministic_recovery_holdout": deterministic}
        policy.record(control.parents[1] / "config.json", {"train": training})
        observed(control, .621, end)
        return control

    monkeypatch.setattr(policy, "train", train)
    arm = {"run": "candidate", "step": end, "checkpoint": str(candidate), "recovery_weight_average_every": 250}
    assert not policy.qualify(tmp_path, work, state, recipe, None, arm, lambda: 900)
    assert launches == [(prefix, start + 750, 1250, 7.5e-6, boundary)]
    assert not policy.qualify(tmp_path, work, state, recipe, None, arm, lambda: 900, existing_only=True)

    earlier = endpoint("earlier", end - 250)
    policy.record(earlier.parents[1] / "config.json", moving)
    observed(earlier, .623, end - 250)
    shortened = {**arm, "run": "earlier", "step": end - 250, "checkpoint": str(earlier)}
    assert policy.qualify(tmp_path, work, state, recipe, None, shortened, lambda: 900, existing_only=True)
    assert policy.read(work / "earlier_pair.json")["control_coverage_end"] == end
    assert len(launches) == 1
    if deterministic:
        metrics = earlier.parents[1] / "metrics.jsonl"
        verified = metrics.read_text()
        metrics.write_text(verified.replace('"evaluator": "deterministic_eager"', '"evaluator": "compiled"'))
        with pytest.raises(policy.QualityStop, match="three averaged holdouts"):
            policy.qualify(tmp_path, work, state, recipe, None, shortened, lambda: 900, existing_only=True)
        metrics.write_text(verified)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda parent, control: False)
    with pytest.raises(ValueError, match="no longer matches"):
        policy.qualify(tmp_path, work, state, recipe, None, shortened, lambda: 900, existing_only=True)


def test_tiny_acceptance_and_no_new_acceptance_leave_rolling_hour_stalled(policy):
    rows = [{"accepted_at": t, "live_weights": n} for t, n in [(0, 100000), (3500, 99999)]]
    snapshot = policy.hourly_pace(rows, 3601, 200000, 7201)
    assert snapshot["net"] == 1 and snapshot["stalled"]
    assert policy.hourly_pace(rows, 7101, 200000, 10701)["net"] == 0


def test_status_charges_failed_and_idle_tail_through_the_deadline(policy, tmp_path):
    rollback = tmp_path / "bounded_pruning/rollback"; rollback.mkdir(parents=True)
    state = {"cycle": 2, "step": 1750, "accepted_at": 3600, "live_weights": 170000, "compression": 2.,
             "holdout": {"top1": .842, "loss": .68}, "checkpoint": "best"}
    policy.record(rollback / "accepted.json", {**state, "cycle": 1, "accepted_at": 0, "live_weights": 180000})
    policy.record(tmp_path / "accepted.json", state)
    policy.record(tmp_path / "status.json", {"state": "quality_stop", "reason": "exhausted", "deadline": 14400})
    policy.record(tmp_path / "settings.json", {"prunable_weights": 340000})
    at = policy.campaign_status(tmp_path, 7200)
    assert at["rollout"]["calendar_weights_per_hour"] == 5000
    assert at["rollout"]["seconds_since_acceptance"] == 3600 and at["state"] == "quality_stop"
    end = policy.campaign_status(tmp_path, 27000)
    assert end["rollout"]["calendar_weights_per_hour"] == 2500
    assert end["remaining_hours"] == 0 and end["required_per_hour"] is None


@pytest.mark.parametrize("phase", ["headroom", "reserve_tail", "parent_headroom"])
def test_status_checks_the_running_recovery_probe_on_the_accepted_parent(policy, tmp_path, monkeypatch, phase):
    state = {"cycle": 394, "step": 1750, "accepted_at": 3600, "live_weights": 170000, "compression": 2.,
             "holdout": {"top1": .836, "loss": .629}, "checkpoint": "best"}
    rollback = tmp_path / "bounded_pruning/rollback"
    rollback.mkdir(parents=True)
    policy.record(rollback / "accepted.json", state)
    policy.record(tmp_path / "accepted.json", state)
    policy.record(tmp_path / "status.json", {"state": "quality_stop", "deadline": 14400})
    policy.record(tmp_path / "settings.json", {"prunable_weights": 340000, "progressive_pruning": {"version": 2}})
    work = tmp_path / "cycle_395/progressive_v2"
    (work / phase).mkdir(parents=True)
    if phase == "parent_headroom":
        policy.record(work / phase / "plan.json", {"parent": state["checkpoint"]})
    path = (work if phase == "parent_headroom" else work / phase) / "progressive_activity.json"
    worker = {"parent": state["checkpoint"], "state": "running", "pid": 42, "pid_start": "900",
              "arm": "control_headroom", "phase": "control"}
    policy.record(path, worker)
    monkeypatch.setattr(policy, "process_stamp", lambda pid: "900" if pid == 42 else None)
    assert policy.campaign_status(tmp_path, 7200)["active_worker"] == worker
    assert "active_worker" not in policy.campaign_status(tmp_path, 14400)
    policy.record(path, {**worker, "parent": "stale"})
    assert "active_worker" not in policy.campaign_status(tmp_path, 7200)
    policy.record(path, {**worker, "pid_start": "901"})
    assert "active_worker" not in policy.campaign_status(tmp_path, 7200)


@pytest.mark.parametrize("rescheduled", [False, True])
def test_cutoff_report_uses_the_checkpoint_accepted_by_midnight(policy, tmp_path, rescheduled):
    root = tmp_path
    rollback = root / "bounded_pruning/rollback"; rollback.mkdir(parents=True)
    parent = {"cycle": 1, "step": 1750, "accepted_at": 2000, "live_weights": 170000, "compression": 2.,
              "holdout": {"top1": .842, "loss": .68}, "checkpoint": "best-by-cutoff"}
    pinned = {**parent, "cycle": 0, "accepted_at": 1000, "live_weights": 180000}
    policy.record(rollback / "accepted.json", pinned)
    cycle_zero = root / "cycle_000"; cycle_zero.mkdir()
    policy.record(cycle_zero / "accepted.json", pinned)
    cycle = root / "cycle_001"; cycle.mkdir()
    policy.record(cycle / "accepted.json", parent)
    policy.record(root / "accepted.json", {**parent, "cycle": 2, "step": 3500, "accepted_at": 8200,
                                          "checkpoint": "after-cutoff", "live_weights": 160000})
    settings = {"prunable_weights": 340000, "goal_started_at": 1500}
    if rescheduled:
        settings.update(run_until="1970-01-01T05:13:20+03:00", sustained_window={"deadline": 6500})
    policy.record(root / "status.json", {"state": "compute_limit", "deadline": 6500 if rescheduled else 8000})
    policy.record(root / "settings.json", settings)
    with pytest.raises(ValueError, match="cutoff"):
        policy.save_cutoff_report(root, 7999)
    report = root / "bounded_pruning/deadline_report.json"
    assert not report.exists()
    assert policy.save_cutoff_report(root, 8300) == report
    saved = policy.read(report)
    assert saved["cycle"] == 1 and saved["checkpoint"] == parent["checkpoint"]
    assert saved["as_of"] == 8000 and saved["rollout"]["calendar_weights_per_hour"] == pytest.approx(10000 * 3600 / 7000)
    assert saved["rollout"]["seconds_since_acceptance"] == 6000
    assert saved["goal_window"] == {"started_at": 1500, "first_parent_cycle": 0, "net": 10000,
                                    "calendar_seconds": 6500, "calendar_weights_per_hour": pytest.approx(10000 * 3600 / 6500),
                                    "target_live_weights": 17000, "target_achieved": False}
    policy.save_cutoff_report(root, 8500)
    assert policy.read(report) == saved


@pytest.mark.parametrize("corruption", ["wrong_parent", "malformed", "incomplete_checkpoint", "training_config"])
def test_cutoff_keeps_the_accepted_checkpoint_when_a_pending_receipt_is_invalid(policy, tmp_path, corruption, monkeypatch):
    step = 1750
    checkpoint = tmp_path / "accepted" / "ckpt" / f"step_{step:08d}"
    checkpoint.mkdir(parents=True)
    policy.record(checkpoint / "meta.json", {"step": step})
    for component in ("model", "optimizer", "scheduler", "collector", "halt"):
        (checkpoint / f"{component}.pt").write_bytes(b"complete fixture")
    parent = {"cycle": 1, "step": step, "accepted_at": 2000, "live_weights": 170000,
              "compression": 2., "holdout": {"top1": .842, "loss": .68},
              "initial": "initial", "checkpoint": str(checkpoint)}
    rollback = tmp_path / "bounded_pruning/rollback"
    rollback.mkdir(parents=True)
    policy.record(rollback / "accepted.json", {**parent, "cycle": 0, "accepted_at": 1000})
    cursor = tmp_path / "accepted.json"
    policy.record(cursor, parent)
    policy.record(tmp_path / "status.json", {"state": "compute_limit", "deadline": 8000})
    policy.record(tmp_path / "settings.json", {"prunable_weights": 340000})
    pending = tmp_path / "cycle_002/accepted.json"
    pending.parent.mkdir()
    if corruption == "wrong_parent":
        policy.record(pending, {**parent, "cycle": 2, "step": 2000, "accepted_at": 7900,
                               "previous_checkpoint": "different-parent", "recovery_horizon": {}})
        error = "differs from its checkpoint or current parent"
    elif corruption == "malformed":
        pending.write_text('{"accepted_at":')
        error = "Expecting value"
    elif corruption == "training_config":
        policy.record(pending, {**parent, "cycle": 2, "accepted_at": 7900})
        error = "Training inputs differ for the pending comparison"

        def reject_inputs(*args, **kwargs):
            raise policy.TrainingInputsError(error)

        monkeypatch.setattr(policy, "pending_dynamic_acceptance", reject_inputs)
    else:
        candidate = tmp_path / "candidate" / "ckpt" / "step_00002000"
        candidate.mkdir(parents=True)
        policy.record(candidate / "meta.json", {"step": 2000})
        for component in ("model", "scheduler", "collector", "halt"):
            (candidate / f"{component}.pt").write_bytes(b"complete fixture")
        policy.record(pending, {**parent, "cycle": 2, "step": 2000, "accepted_at": 7900,
                               "previous_checkpoint": str(checkpoint), "checkpoint": str(candidate), "recovery_horizon": {}})
        error = f"Incomplete checkpoint: {candidate}"
    original = pending.read_bytes()

    for now in (8100, 8300):
        report = policy.save_cutoff_report(tmp_path, now)
        frozen = policy.read(report)
        assert frozen["cycle"] == 1 and frozen["checkpoint"] == str(checkpoint)
        assert frozen["as_of"] == 8000 and error in frozen["pending_acceptance_error"]
        assert policy.read(cursor) == parent
        assert pending.read_bytes() == original

    report.unlink()
    (checkpoint / "model.pt").unlink()
    with pytest.raises(RuntimeError, match="Incomplete checkpoint"):
        policy.save_cutoff_report(tmp_path, 8500)
    assert not report.exists()


def tiny_state():
    model = nn.Sequential(nn.Linear(4, 2, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[.2, 1., 1., 1.], [.4, .8, 1., 1.]]))
    items = prunable(model)
    params = [x.param for x in items]
    halt = HaltWeights(params)
    collector = GradientsCollector(params, beta=0)
    collector.grads[0].fill_(.01)
    optimizer = torch.optim.AdamW(params)
    optimizer.state[params[0]] = {"step": torch.tensor(100.), "exp_avg_sq": torch.full_like(params[0], .001)}
    return SimpleNamespace(model=model, prunables=items, halt=halt, collector=collector, optimizer=optimizer,
                           pruner=SignedPruner(.02, noise_floor=1e-8), tracker={}, removed_since_defrost=0, step=42)


def test_shared_cut_compensates_correlated_inputs_and_applies_once():
    from sparsify.pruning import reconstruction as rec

    plain, fitted = tiny_state(), tiny_state()
    x = torch.tensor([[1., 2., 0., 0.], [-1., -2., 0., 0.]])
    layout = {"0.weight": rec.channel_pairs(rec.block_gram(x), 4)}
    edits, stats = rec.select_edits(plain, layout, 2, 1.)
    target = plain.model(x).detach()
    for state, method in [(plain, "direct"), (fitted, "compensated")]:
        rec.apply_initial(state, layout, edits, stats, method, "test", resume=False)
        weight = state.halt.params[0].detach().clone()
        rec.apply_initial(state, layout, edits, stats, method, "test", resume=True)
        assert torch.equal(state.halt.params[0], weight)
        assert state.halt.n_pruned() == state.removed_since_defrost == 2
    assert torch.equal(plain.halt.masks[0], fitted.halt.masks[0])
    assert (fitted.model(x) - target).abs().max() < .02 * (plain.model(x) - target).abs().max()
    with pytest.raises(ValueError):
        rec.apply_initial(fitted, layout, edits, stats, "direct", "test", resume=True)


def test_stale_survivor_fails_before_any_weight_is_modified():
    from sparsify.pruning import reconstruction as rec

    state = tiny_state()
    layout = {"0.weight": rec.channel_pairs(rec.block_gram(torch.ones(8, 4)), 4)}
    edits, stats = rec.select_edits(state, layout, 2, 1.)
    edits["0.weight"]["survivor_value"][-1] += 1
    before = state.halt.params[0].detach().clone()
    with pytest.raises(ValueError):
        rec.apply_initial(state, layout, edits, stats, "compensated", "test", resume=False)
    assert torch.equal(before, state.halt.params[0]) and state.halt.n_pruned() == 0


def test_curvature_ranked_block_cut_keeps_signed_and_mask_constraints():
    from sparsify.pruning import reconstruction as rec

    state = tiny_state()
    weights = state.halt.params[0]
    with torch.no_grad():
        weights[1, 0] = 0
    state.halt.masks[0][1, 0] = True
    state.halt.protect[0][0, 0] = 2
    state.collector.grads[0][0, 3] = -.01
    positions = torch.tensor([[1., 2., 1., 0.], [-1., -2., -1., 0.]])
    layout = {"0.weight": rec.block_gram(positions)}
    before = weights.detach().clone()
    edits, stats = rec.select_edits(state, layout, 2, 1., block=True, curvature=True)
    assert 0 < stats["pos_sum"] <= state.pruner.budget_pos and stats["pos_n"] == 2
    assert (edits["0.weight"]["wdw"] > 0).all()
    rec.apply_initial(state, layout, edits, stats, "curvature", "tested", resume=False)
    saved = weights.detach().clone()
    rec.apply_initial(state, layout, edits, stats, "curvature", "tested", resume=True)
    assert torch.equal(weights, saved)
    assert weights[0, 0] == before[0, 0] and weights[1, 0] == 0 and state.halt.n_pruned() == 3


def test_training_panel_preference_ranks_only_inside_the_actual_signed_budget():
    from sparsify.pruning import reconstruction as rec

    state = tiny_state()
    with torch.no_grad():
        state.halt.params[0][1, 0] = .3
    layout = {"0.weight": rec.block_gram(torch.eye(4))}
    stable = torch.zeros_like(state.halt.params[0], dtype=torch.bool)
    stable[1, 0] = True
    options = {"block": True, "curvature": True, "minimize_signed_spend": True,
               "signed_spend_margin": .002, "panel_agreement": {"0.weight": stable}}
    ordinary, before = rec.select_edits(state, layout, 1, 1., **options)
    preferred, after = rec.select_edits(state, layout, 1, 1., **options, prefer_agreeing_panels=True)
    assert ordinary["0.weight"]["index"].tolist() == [0] and preferred["0.weight"]["index"].tolist() == [4]
    assert before["panel_agreement_available"] == after["panel_agreement_available"] == 1
    assert (before["panel_agreement_selected"], after["panel_agreement_selected"]) == (0, 1)
    assert before["budget_pos"] == after["budget_pos"] and 0 < after["pos_sum"] <= after["budget_pos"]
    assert after["pos_sum"] == float(preferred["0.weight"]["wdw"].sum(dtype=torch.float64))


def test_unaffordable_target_keeps_finite_risk_and_protected_donors():
    from sparsify.pruning import reconstruction as rec

    state = tiny_state()
    state.halt.protect[0][0, 1] = 4
    state.pruner.budget_pos = .005
    layout = {"0.weight": rec.channel_pairs(rec.block_gram(torch.ones(8, 4)), 4)}
    edits, stats = rec.select_edits(state, layout, 50, .045)
    assert stats["pos_rms_ceiling"] <= .045
    assert stats["pos_n"] == 1 and stats["pos_sum"] <= .005
    rec.apply_initial(state, layout, edits, stats, "direct", "test", resume=False)
    assert not state.halt.masks[0][0].any()


def test_cycle_spend_frontier_requires_measurements_from_each_cut(policy):
    dose = {"target": 100, "budget": .003, "risk_cap": .001}
    events = [{"pos_n": 95, "pos_sum": .0029, "pos_limit": "budget", "pos_rms_ceiling": .001,
               "pos_min_target_spend": .0032, "pos_min_half_spend": .0013},
              {"pos_n": 100, "pos_sum": .00299, "pos_limit": "target", "pos_rms_ceiling": .001,
               "pos_min_target_spend": .0024, "pos_min_half_spend": .0009}]
    measured = policy.cut_measurements(events, dose, cadence=2)
    assert measured["budget_underfills"] == 1
    assert measured["minimum_cycle_spend"] == pytest.approx(.0056)
    assert measured["maximum_cut_minimum_spend"] == .0032
    assert measured["maximum_half_cut_minimum_spend"] == .0013
    assert measured["budget_prefix_deficit"] == pytest.approx(.0002)
    assert "frozen_first_budget_prefix_deficit" not in measured

    with_frozen_first = policy.cut_measurements(events[::-1], dose, cadence=2)
    assert with_frozen_first["budget_prefix_deficit"] == 0.
    assert with_frozen_first["frozen_first_budget_prefix_deficit"] == pytest.approx(.00019)

    events[-1].pop("pos_min_target_spend")
    events[-1].pop("pos_min_half_spend")
    measured = policy.cut_measurements(events, dose, cadence=2)
    assert "minimum_cycle_spend" not in measured and "maximum_half_cut_minimum_spend" not in measured


def test_promotion_needs_two_wins_and_retires_failed_doses_across_restart(policy, tmp_path):
    now = time.time()
    dose = {"target": 100, "budget": .003, "risk_cap": .001}
    failed = {"target": 125, "budget": .00375, "risk_cap": .00125}
    prev = {"bounded": True, "active": "direct", "wins": 1, "dose": dose, "last_comparison": now, "failures": [],
            "risk_limited": True}
    state = {"cycle": 2, "accepted_at": now - 5, "live_weights": 200000, "checkpoint": "parent", "deadline_policy": prev}
    compute = SimpleNamespace(deadline=now + 7200)
    directory = tmp_path / "c"; directory.mkdir()
    settings = {"prunable_weights": 400000}
    first = policy.cycle_plan(tmp_path, directory, state, settings, compute)
    assert first["methods"] == ["direct"] and first["dose"] == dose and not first["compare"]
    prev["wins"] = 2
    prev["failures"] = [{"method": "direct", "dose": failed, "live": state["live_weights"]}]
    assert policy.cycle_plan(tmp_path, directory, state, settings, compute) == first
    other = tmp_path / "next"; other.mkdir()
    larger = policy.cycle_plan(tmp_path, other, state, settings, compute)
    assert larger["methods"] == ["compensated"] and larger["compare"]
    assert larger["dose"] == failed


def test_promotion_uses_real_cuts_and_recovers_old_receipts(policy, tmp_path):
    source = str(tmp_path / "source")
    endpoint = str(tmp_path / "winner/ckpt/step_00005000")
    now = time.time()
    accepted = {"target": 1000, "budget": .01, "risk_cap": .001}
    failed = {"target": 2000, "budget": .02, "risk_cap": .001}
    old_failure = {"method": "direct", "dose": failed, "live": 201000}
    win = {"bounded": True, "active": "compensated", "wins": 2, "dose": accepted,
           "last_comparison": now, "failures": [old_failure]}
    state = {"cycle": 2, "accepted_at": now - 5, "live_weights": 200000, "net_removed": 1000,
             "previous_checkpoint": source, "checkpoint": endpoint, "deadline_policy": win}
    cycle = tmp_path / "cycle_002"; cycle.mkdir()
    for mode, dose, sizes, budget, cp in [
        ("direct", failed, [75, 120], .0035, "rejected"),
        ("compensated", accepted, [80, 100], .003, endpoint),
    ]:
        arm = cycle / f"bounded_base_{mode}"; arm.mkdir()
        policy.record(arm / "arm.json", {"mode": mode, "run": "winner" if cp == endpoint else "other",
                      "source": source, "target": dose["target"], "budget_per_cut": dose["budget"],
                      "bounded_cut": {"risk_cap": dose["risk_cap"]}, "checkpoint": cp,
                      "cuts": [{"pos_n": n, "pos_sum": budget, "pos_rms_ceiling": .001} for n in sizes]})
    work = tmp_path / "cycle_003"; work.mkdir()
    settings = {"prunable_weights": 400000}
    compute = SimpleNamespace(deadline=now + 7200)
    plan = policy.cycle_plan(tmp_path, work, state, settings, compute)
    assert plan["compare"] and plan["methods"] == ["compensated"]
    assert plan["dose"] == {"target": 125, "budget": pytest.approx(.00375), "risk_cap": .001}
    assert plan["failures"][0]["measured"]["peak_count"] == 120
    assert plan["failures"][0]["dose"] == failed
    nearly_identical = {"target": 130, "budget": .00349995, "risk_cap": .001}
    assert policy.eligible_methods(nearly_identical, plan["failures"]) == ["compensated"]
    assert policy.eligible_methods({"target": 50, "budget": .0015, "risk_cap": .001}, plan["failures"]) == list(policy.METHODS)
    assert policy.cycle_plan(tmp_path, work, state, settings, compute) == plan


@pytest.mark.parametrize("old_receipt", [False, True])
def test_extended_control_keeps_first_holdout_at_the_shared_step(policy, tmp_path, old_receipt):
    def endpoint(name, scores):
        run = tmp_path / name; run.mkdir()
        (run / "metrics.jsonl").write_text("".join(
            json.dumps({"kind": "holdout", "step": step, "loss": ce, "top1": .84}) + "\n" for step, ce in scores))
        return str(run / "ckpt" / f"step_{scores[-1][0]:08d}")

    parent = str(tmp_path / "source")
    first = endpoint("first", [(500, .670), (750, .670), (1000, .670)])
    second = endpoint("extension", [(1000, .6711), (1250, .670)])
    cut = endpoint("candidate", [(500, .674), (750, .674), (1000, .6755)])
    segments = [{"source": parent, "checkpoint": first, "end": 1000}, {"source": first, "checkpoint": second, "end": 1250}]
    policy.record(tmp_path / "bounded_controls.json", segments)
    receipt = tmp_path / "candidate_pair.json"
    if old_receipt:
        policy.record(receipt, {"source": parent, "checkpoint": cut, "controls": segments,
                                "passed": True, "window": [{"step": 1000, "ce_gap": .0044}]})
    arm = {"run": "candidate", "checkpoint": cut, "step": 1000}
    args = (tmp_path, tmp_path, {"checkpoint": parent, "step": 0}, {}, None, arm, None)
    assert not policy.qualify(*args)
    result = policy.read(receipt)
    assert result["window"][-1]["ce_gap"] == pytest.approx(.0055)
    if old_receipt:
        assert result["previous_comparison"]["passed"]
    assert not policy.qualify(*args) and policy.read(receipt) == result


@pytest.mark.parametrize("alarm", [False, True])
def test_campaign_switches_from_partial_legacy_and_publishes_matched_result_once(policy, tmp_path, monkeypatch, alarm):
    fast = importlib.import_module("fast_pruning")
    deadline = importlib.import_module("pruning_deadline")
    meter = importlib.import_module("pruning_compute")
    calls = []

    def endpoint(name, step, ratio, *, method=None):
        run = tmp_path / name
        cp = run / "ckpt" / f"step_{step:08d}"
        cp.mkdir(parents=True)
        for component in ("model", "optimizer", "scheduler", "collector", "pruner", "defroster"):
            (cp / f"{component}.pt").write_bytes(b"ok")
        torch.save({"masks": [torch.tensor([False, True])]}, cp / "halt.pt")
        policy.record(cp / "meta.json", {"step": step, "tracker": {
            fast.RECOVERY_DECISION: {"status": "passed", "offset": -250, "censored": False}}})
        rows = [{"kind": "holdout", "step": s, "loss": .681, "top1": .84} for s in range(step-500, step+1, 250)]
        rows.append({"kind": "sparsity", "step": step, "compression": ratio})
        if method:
            rows.extend({"kind": "prune", "step": 4000 + 132 * j, "method": method, "pos_n": 12, "pos_sum": .002,
                         "first_mask_sha256": "digest" if j == 0 else None, "pos_limit": "target",
                         "pos_rms_ceiling": .00001} for j in range(8))
        (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return cp

    parent = endpoint("fast_c001", 4000, 1.25)
    state = {"initial": str(parent), "checkpoint": str(parent), "step": 4000, "cycle": 1, "budget": .1,
             "compression": 1.25, "cycle_compute_seconds": 1400, "net_removed": 2000, "live_weights": 80000,
             "accepted_at": time.time() - 3800, "wall_start": time.time() - 5200}
    first = tmp_path / "cycle_001"; first.mkdir()
    second = tmp_path / "cycle_002"; second.mkdir()
    policy.record(first / "accepted.json", state)
    policy.record(tmp_path / "accepted.json", state)
    settings = {"mode": "moving", "bounded_pruning": True, "deadline_adaptive": True, "max_loss": .69,
                "min_top1": .835, "dynamic_recovery": {"max_steps": 1750}, "recovery_profile": "baseline",
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6, "prunable_weights": 100000}
    policy.record(tmp_path / "settings.json", settings)
    policy.record(second / "settings.json", {"deadline_adaptive": True})
    policy.record(second / "deadline_plan.json", {"active": "legacy"})
    dose = {"target": 30, "budget": .003, "risk_cap": .000025}
    if alarm:
        state["deadline_policy"] = {"bounded": True, "active": "direct", "wins": 1, "last_comparison": time.time()-7200,
                                    "failures": [], "dose": dose}
        policy.record(first / "accepted.json", state)
        policy.record(tmp_path / "accepted.json", state)
        ticks = iter([False, False, True])
        monkeypatch.setattr(policy, "hour_at", lambda *args: {"stalled": next(ticks, True), "on_pace": False})
    monkeypatch.setattr(policy, "bootstrap", lambda *_: (dose, {"failed_cycle": 1}))
    monkeypatch.setattr(policy, "prepare_pack", lambda *args: {"pack": "shared.pt", "sha256": "digest", "risk_cap": dose["risk_cap"]})

    def recover(name, root, source, anchor, recipe, budget, horizon, **kwargs):
        assert source == parent
        if "regular" in name:
            calls.append("regular")
            assert policy.PACE_INTERRUPT.get()()
            raise InterruptedError("service died after durable alarm and before worker exit")
        method = recipe["bounded_cut"]["method"]
        calls.append(method)
        cp = endpoint(name, anchor + 1750, 1.30 if method == "direct" else 1.40, method=method)
        return cp, anchor + 1750, cp.parents[1], "base_accepted"

    def control(name, root, source, selection, start, steps, **kwargs):
        calls.append("control")
        assert source == parent and selection is None and steps == 1750
        # A trainable zero in the fixed mask becomes nonzero during control training.
        return endpoint(name, start + steps, 1.249)

    def interrupt(path, result):
        if path == tmp_path / "accepted.json":
            raise InterruptedError
        policy.record(path, result)

    monkeypatch.setattr(deadline, "recover_in_process", recover)
    monkeypatch.setattr(policy, "train", control)
    monkeypatch.setattr(fast, "record", interrupt)
    with meter.ComputeBudget(tmp_path / "ledger.json", 3600, deadline=time.time()+18000) as compute:
        if alarm:
            with pytest.raises(InterruptedError, match="durable alarm"):
                fast.campaign(parent, tmp_path, 2, compute=compute)
            assert policy.read(second / "bounded_transition.json")["source"] == str(parent)
            assert policy.read(tmp_path / "accepted.json") == state
        with pytest.raises(InterruptedError):
            fast.campaign(parent, tmp_path, 2, compute=compute)
        saved = policy.read(second / "accepted.json")
        assert saved["deadline_policy"]["bounded"] and saved["deadline_policy"]["comparison_complete"]
        assert saved["deadline_policy"]["measured"]["peak_count"] == 12
        assert saved["calendar_weights_per_hour"] < saved["accepted_weights_per_hour"]
        assert policy.read(tmp_path / "accepted.json") == state
        monkeypatch.setattr(fast, "record", policy.record)
        fast.campaign(parent, tmp_path, 2, compute=compute)
    assert calls == (["regular"] if alarm else []) + ["direct", "control", "compensated"]
    assert policy.read(tmp_path / "accepted.json") == saved
    assert parent.is_dir() and (tmp_path / "bounded_pruning/rollback/ckpt" / parent.name / "optimizer.pt").is_file()
    assert len(list(second.glob("*_pair.json"))) == 2


def test_running_trainer_yields_at_heartbeat_without_new_checkpoint(policy):
    campaign = importlib.import_module("pruning_campaign")
    class Process:
        terminated = False

        def wait(self, timeout):
            if not self.terminated:
                assert timeout == 60
                raise subprocess.TimeoutExpired("trainer", timeout)
            return 0

        def terminate(self):
            self.terminated = True

    process = Process()
    with pytest.raises(policy.PaceInterrupt):
        campaign.wait_training(process, 1200, lambda: True)
    assert process.terminated


def test_risk_ineligible_lower_cost_member_can_still_be_a_survivor():
    from sparsify.pruning import reconstruction as rec

    state = tiny_state()
    w = state.halt.params[0]
    state.optimizer.state[w]["exp_avg_sq"][0, 0] = 100
    state.halt.protect[0][1] = 2
    x = torch.tensor([[1., 2., 0., 0.]])
    layout = {"0.weight": rec.channel_pairs(rec.block_gram(x), 4)}
    edits, stats = rec.select_edits(state, layout, 2, .2)
    assert stats["pos_n"] == 1 and edits["0.weight"]["index"].tolist() == [1]


def test_exhausted_comparison_keeps_a_fresh_window_for_the_qualified_recipe(policy, tmp_path, monkeypatch):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    dose = {"target": 100, "budget": .003, "risk_cap": .001}
    prior = {"bounded": True, "active": "curvature", "wins": 2, "dose": dose, "last_comparison": now, "cut_cadence": 15,
             "defrost_ratio": .3, "budget_carry": True}
    state = {"cycle": 7, "checkpoint": "parent", "live_weights": 100000, "deadline_policy": prior}
    work = tmp_path / "cycle_008"
    work.mkdir()
    settings = {"mode": "moving", "recovery_profile": "early", "prunable_weights": 200000}
    plan = {"dose": dose, "methods": ["curvature"], "compare": True, "failures": [], "cut_cadence": 15, "defrost_ratio": .3}
    policy.record(work / "bounded_clock.json", {"occupied_seconds": 0.})
    monkeypatch.setattr(policy, "pin_rollout", lambda *a: None)
    monkeypatch.setattr(policy, "cycle_plan", lambda *a: plan)
    monkeypatch.setattr(policy, "publish", lambda *a: a[-1])
    launches = []

    def pack(root, directory, source, tier, compute, left, **options):
        assert 0 < left() <= policy.INCUMBENT_RECOVERY_SECONDS
        return {"pack": str(directory), "sha256": "exact", "risk_cap": tier["risk_cap"]}

    def arm(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        launches.append((label, target, budget, settings["defrost_ratio"]))
        assert timeout() > 0 and bounded_cut["budget_carry"]
        cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": .001}] * 15
        return {"run": label, "checkpoint": "accepted", "mode": method, "seconds": 1200., "net": 1050, "cuts": cuts}

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    with meter.ComputeBudget(tmp_path / "meter.json", 20000, initial_charge_seconds=7500, deadline=now+20000) as compute:
        result = policy.run_cycle(tmp_path, work, state, settings, compute)
    assert launches == [("bounded_incumbent_after_comparison_curvature", 100, .003, .3)]
    assert result["dose"] == dose and result["cut_cadence"] == 15 and not result["comparison_complete"]
    saved = policy.read(work / policy.INCUMBENT_RECOVERY_PATH)
    assert saved["source"] == "parent" and saved["clock"]["occupied_seconds"] >= 7500


def test_exhausted_comparison_stop_can_resume_once_for_the_same_qualified_parent(policy, tmp_path):
    week = importlib.import_module("pruning_week")
    work = tmp_path / "cycle_008"
    work.mkdir()
    path = work / "bounded_blocker.json"
    blocker = {"source": "parent", "reason": policy.BOUNDED_COMPARISON_TIMEOUT, "occupied_seconds": 7500.}
    policy.record(path, blocker)
    reason = f"Bounded pruning has no qualified branch: {policy.BOUNDED_COMPARISON_TIMEOUT}. See {path}"
    state = {"cycle": 7, "checkpoint": "parent", "deadline_policy": {"bounded": True, "active": "curvature"}}
    deadline = time.time() + 7200
    assert week.request_post_stop_split(tmp_path, {}, state, reason, deadline)
    assert not week.request_post_stop_split(tmp_path, {}, {**state, "checkpoint": "different"}, reason, deadline)
    assert not week.request_post_stop_split(tmp_path, {}, state, reason, time.time() + 60)
    policy.record(work / policy.INCUMBENT_RECOVERY_PATH, {})
    assert not week.request_post_stop_split(tmp_path, {}, state, reason, deadline)


@pytest.mark.parametrize("passes", [True, False])
def test_failed_promotion_halves_actual_dose_and_restores_qualified_risk(policy, tmp_path, monkeypatch, passes):
    meter = importlib.import_module("pruning_compute")
    previous = {"target": 100, "budget": .003, "risk_cap": .001}
    promoted = {"target": 125, "budget": .00375, "risk_cap": .00125}
    state = {"cycle": 7, "checkpoint": "parent", "live_weights": 100000, "deadline_policy": {
        "bounded": True, "active": "direct", "wins": 2, "dose": previous, "last_comparison": 0}}
    work = tmp_path / "cycle_008"; work.mkdir()
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 200000}
    attempts = []
    now = time.time()
    plan = {"dose": promoted, "methods": ["direct", "compensated"], "compare": True, "failures": []}
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)

    def pack(root, directory, source, dose, compute, left):
        assert 0 < left() <= 7200
        return {"pack": "common.pt", "sha256": "shared", "risk_cap": dose["risk_cap"]}

    def arm(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        attempts.append((method, target, budget, bounded_cut["risk_cap"]))
        return {"run": label, "checkpoint": label, "mode": method, "seconds": .01, "net": 1000,
                "cuts": [{"pos_n": 74 if method == "direct" else 70, "pos_sum": .002}]}

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", lambda *args: passes and "smaller" in args[-2]["run"])
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    with meter.ComputeBudget(tmp_path / "meter.json", 10_000, deadline=now+20_000) as compute:
        if passes:
            result = policy.run_cycle(tmp_path, work, state, settings, compute)
            assert result["comparison_complete"] and result["dose"] == {"target": 35, "budget": .001, "risk_cap": .001}
            assert [r["measured"]["peak_count"] for r in result["failures"]] == [74, 70]
        else:
            with pytest.raises(policy.QualityStop, match="no qualified branch"):
                policy.run_cycle(tmp_path, work, state, settings, compute)
            assert len(policy.read(work / "bounded_blocker.json")["failures"]) == 4
    assert [a[0] for a in attempts] == ["direct", "compensated"] * 2
    assert all(a[1:] == (35, .001, .001) for a in attempts[2:])


@pytest.mark.parametrize("alternative", ["passes", "fails", "retired", "legacy_transition"])
def test_regular_failure_preserves_an_eligible_alternative_at_the_same_dose(policy, tmp_path, monkeypatch, alternative):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    dose = {"target": 100, "budget": .003, "risk_cap": .001}
    live = 100000
    active = "compensated"
    prior_failures = [{"method": "direct", "live": live, "dose": dose}] if alternative == "retired" else []
    state = {"cycle": 7, "checkpoint": "parent", "live_weights": live, "deadline_policy": {
        "bounded": True, "active": active, "wins": 1, "dose": dose, "last_comparison": now}}
    work = tmp_path / "cycle_008"; work.mkdir()
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 200000}
    plan = {"dose": dose, "methods": [active], "compare": False, "failures": prior_failures}
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    monkeypatch.setattr(policy, "charged_since", lambda *args: 100.)
    attempts = []

    def pack(root, directory, source, tier, compute, left):
        return {"pack": directory.name, "sha256": directory.name, "risk_cap": tier["risk_cap"]}

    def arm(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        attempts.append((method, target, budget, bounded_cut["sha256"]))
        n, spend, seconds, checkpoint = target, budget, 10., label
        if "regular" in label:
            n, spend, seconds, checkpoint = 70, .002, 20., None
        elif target == 100:
            n, spend = 54, .0015
        return {"run": label, "checkpoint": checkpoint, "mode": method, "seconds": seconds, "net": n * 4,
                "cuts": [{"pos_n": n, "pos_sum": spend, "pos_rms_ceiling": .001}]}

    def qualify(root, work, state, settings, compute, candidate, left):
        return alternative == "passes" or "smaller" in candidate["run"]

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    record = policy.record

    def interrupt(path, data):
        record(path, data)
        if path.name == "bounded_transition.json":
            raise InterruptedError("reload after the regular branch failure")

    with meter.ComputeBudget(tmp_path / "meter.json", 10_000, deadline=now+20_000) as compute:
        if alternative == "legacy_transition":
            directory = work / "bounded_regular_compensated"
            directory.mkdir()
            record(directory / "arm.json", {"source": "parent", "mode": active, "run": directory.name, "seconds": 20.})
            record(work / "bounded_transition.json", {"source": "parent", "cause": "quality",
                   "dose": {**dose, "target": 35, "budget": .001}, "failures": [],
                   "stamp": policy.meter_stamp(compute, compute.checkpoint())})
        else:
            monkeypatch.setattr(policy, "record", interrupt)
            with pytest.raises(InterruptedError, match="reload"):
                policy.run_cycle(tmp_path, work, state, settings, compute)
            assert policy.read(work / "bounded_transition.json")["stamp"] == policy.read(work / "bounded_clock.json")
            monkeypatch.setattr(policy, "record", record)
        result = policy.run_cycle(tmp_path, work, state, settings, compute)
    original = [(active, 100, .003, "bounded_base")]
    if alternative in ("passes", "fails"):
        original.append(("direct", 100, .003, "bounded_base"))
    if alternative == "legacy_transition":
        original = []
    size, spend = (27, .00075) if alternative == "fails" else (35, .001)
    if alternative == "passes":
        assert result["dose"] == dose and result["active"] == "direct" and attempts == original
        assert result["comparison_rates_including_shared_cost"]["direct"] == pytest.approx(54 * 4 * 3600 / 80)
    else:
        assert result["dose"] == {**dose, "target": size, "budget": spend}
        assert attempts == original + [(m, size, spend, "bounded_smaller") for m in policy.METHODS]
        seconds = 60 if alternative == "fails" else 70
        assert result["comparison_rates_including_shared_cost"]["direct"] == pytest.approx(size * 4 * 3600 / seconds)
    assert result["comparison_complete"]


@pytest.mark.parametrize("interruption", ["calendar", "legacy_calendar", "comparison", "same_deadline"])
def test_regular_arm_preserves_its_saved_mask_after_calendar_pause(policy, tmp_path, monkeypatch, interruption):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    dose = {"target": 100, "budget": .003, "risk_cap": .001}
    parent = str(tmp_path / "accepted" / "ckpt" / "step_00001000")
    state = {"cycle": 7, "checkpoint": parent, "step": 1000, "live_weights": 100000,
             "deadline_policy": {"active": "direct", "last_comparison": now, "dose": dose}}
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 200000}
    work = tmp_path / "cycle_008"
    work.mkdir()
    deadline = now + 175 if interruption in {"calendar", "same_deadline"} else now + 3600
    original_deadline = now - 60 if interruption in {"legacy_calendar", "comparison"} else deadline
    plan = {"source": parent, "deadline": original_deadline, "dose": dose, "methods": ["direct"],
            "compare": False, "failures": [], "pace_driven": True}
    transition = work / "bounded_transition.json"
    legacy = {"source": parent, "cause": "Comparison time allowance exhausted", "dose": dose,
              "failed_cuts": [], "failures": [], "arm_seconds": {},
              "stamp": {"remaining_seconds": 175., "occupied_seconds":
                        1255. if interruption != "comparison" else policy.COMPARE_SECONDS - 50.}}
    if interruption != "calendar":
        policy.record(transition, legacy)
        policy.record(work / "bounded_clock.json", {"remaining_seconds": 1430., "occupied_seconds": 0.})
        run = tmp_path / "fast_c008_deadline_bounded_regular_direct"
        cp = run / "ckpt" / "step_00002750"
        cp.mkdir(parents=True)
        (cp.parent / "latest").write_text(cp.name)
        policy.record(cp / "meta.json", {"step": 2750})
        for component in ("model", "optimizer", "scheduler", "collector", "halt", "pruner", "defroster"):
            (cp / f"{component}.pt").write_bytes(b"complete fixture")
        policy.record(run / "config.json", {"init": {"ckpt": parent}, "prune": {
            "enabled": True, "adaptive_cut_target": dose["target"], "bounded_method": "direct",
            "bounded_risk_cap": dose["risk_cap"], "budget_pos": dose["budget"]}})
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "prepare_pack", lambda *args: {"pack": "fixture", "risk_cap": dose["risk_cap"]})

    def interrupt(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        expected = "regular" if interruption in {"calendar", "legacy_calendar"} else "alarm"
        assert label == f"bounded_{expected}_direct"
        assert (budget, target, bounded_cut["risk_cap"]) == (dose["budget"], dose["target"], dose["risk_cap"])
        if interruption == "calendar":
            assert timeout() >= compute.remaining_seconds
        raise meter.DeadlineReached("checkpoint saved")

    monkeypatch.setattr(policy, "cut_arm", interrupt)
    with (meter.ComputeBudget(tmp_path / "ledger.json", 3600, deadline=deadline) as compute,
          pytest.raises(meter.DeadlineReached, match="checkpoint saved")):
        policy.run_cycle(tmp_path, work, state, settings, compute)
    if interruption in {"calendar", "legacy_calendar"}:
        assert not transition.exists()
    else:
        assert policy.read(transition) == legacy
    if interruption == "legacy_calendar":
        assert policy.read(work / "bounded_calendar_pause.json") == legacy


@pytest.mark.parametrize("swapped", [False, True])
def test_control_checks_saved_mask_positions_and_resumes_only_a_verified_count_stop(policy, tmp_path, monkeypatch, swapped):
    week = importlib.import_module("pruning_week")
    root = tmp_path
    work = root / "cycle_008"
    work.mkdir()
    parent = root / "parent"
    parent.mkdir()
    mask = torch.tensor([True, False, False])
    torch.save({"masks": [mask]}, parent / "halt.pt")
    state = {"cycle": 7, "checkpoint": str(parent), "step": 1000, "compression": 2.}
    policy.record(work / "bounded_plan.json", {"source": str(parent)})
    run = root / "fast_c008_bounded_control_1000_2000"
    endpoint = run / "ckpt/step_00002000"
    endpoint.mkdir(parents=True)
    torch.save({"masks": [mask.roll(1) if swapped else mask]}, endpoint / "halt.pt")
    policy.record(run / "config.json", {"init": {"ckpt": str(parent)}})
    (run / "metrics.jsonl").write_text(json.dumps({"kind": "sparsity", "step": 2000, "compression": 1.9}) + "\n")
    directory = work / "bounded_smaller_direct"
    directory.mkdir()
    arm = {"source": str(parent), "run": "candidate", "checkpoint": str(root / "candidate/ckpt/step_00002000"), "step": 2000}
    policy.record(directory / "arm.json", arm)
    assert week.verified_legacy_control_stop(root, state) is (not swapped)
    assert not week.verified_legacy_control_stop(root, {**state, "checkpoint": str(root / "elsewhere")})
    monkeypatch.setattr(policy, "profile_lr", lambda *args: (.001, None))
    monkeypatch.setattr(policy, "train", lambda *args, **kwargs: endpoint)
    monkeypatch.setattr(policy, "holdout", lambda *args: {})
    monkeypatch.setattr(policy, "matched_window", lambda *args: (True, []))
    if swapped:
        # Equal realized compression can also hide a swap of two mask positions.
        (run / "metrics.jsonl").write_text(json.dumps({"kind": "sparsity", "step": 2000, "compression": 2.}) + "\n")
        with pytest.raises(ValueError, match="pruning-mask positions"):
            policy.qualify(root, work, state, {}, None, arm, None)
    else:
        assert policy.qualify(root, work, state, {}, None, arm, None)
        assert policy.read(work / "bounded_controls.json")[0]["mask_positions_verified"]

@pytest.mark.parametrize("failure", ["quality", "child_exit", "throughput"])
@pytest.mark.parametrize(("incumbent_method", "challenger_method"),
                         [("direct", "block"), ("block", "curvature"), ("curvature", "curvature")])
def test_pace_plan_targets_deadline_and_retains_incumbent_on_failed_promotion(
    policy, tmp_path, monkeypatch, failure, incumbent_method, challenger_method,
):
    meter = importlib.import_module("pruning_compute")
    from subprocess import CalledProcessError
    now = time.time()
    dose = {"target": 35098, "budget": .001082, "risk_cap": .0000256}
    state = {"cycle": 7, "step": 1000, "checkpoint": "parent", "accepted_at": now - 60,
             "live_weights": 141304641, "net_removed": 182512, "deadline_policy": {
                 "bounded": True, "active": incumbent_method, "wins": 2, "dose": dose, "failures": [],
                 "last_comparison": now, "measured": {"peak_count": 35098, "peak_spend": .00108199,
                 "risk_cap": .0000256}}}
    work = tmp_path / "cycle_008"
    work.mkdir()
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 295889472,
                "pace_driven_pruning": True, "pace_challenger_method": challenger_method}
    for path in (work / "settings.json", tmp_path / "settings.json"):
        policy.record(path, settings)
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    monkeypatch.setattr(policy, "charged_since", lambda *args: 100.)
    attempts = []

    def pack(root, directory, source, tier, compute, left, *, block=False, curvature=False, also=None):
        relative = directory.relative_to(work).as_posix()
        promoting = relative.startswith("bounded_base/")
        method = challenger_method if promoting else incumbent_method
        incumbent_path = work / "bounded_incumbent"
        if incumbent_method != "direct":
            incumbent_path /= incumbent_method
        cap = 3000 if promoting else 7200
        assert 0 < left() <= cap
        assert directory == (work / "bounded_base" / challenger_method if promoting else incumbent_path)
        assert block == (method != "direct") and curvature == (method == "curvature")
        assert also == ((incumbent_path, dose) if promoting and incumbent_method == challenger_method else None)
        return {"pack": directory.name, "sha256": directory.name, "risk_cap": tier["risk_cap"]}

    def arm(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        attempts.append((label, method, budget, target))
        promoting = label.startswith("bounded_base_")
        if failure == "child_exit" and promoting:
            raise CalledProcessError(1, ["train"])
        if not promoting and sum(a[0].startswith("bounded_incumbent_") for a in attempts) == 1:
            raise InterruptedError("restart during the incumbent branch")
        net = 1 if failure == "throughput" and promoting else 5 * target
        return {"run": label, "checkpoint": label, "mode": method, "seconds": 50., "net": net,
                "cuts": [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": dose["risk_cap"]}]}

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", lambda *args: failure == "throughput")
    with meter.ComputeBudget(tmp_path / "meter.json", 10_000, deadline=now+48*3600) as compute:
        with pytest.raises(InterruptedError, match="restart"):
            policy.run_cycle(tmp_path, work, state, settings, compute)
        result = policy.run_cycle(tmp_path, work, state, settings, compute)
        plan = policy.read(work / "bounded_plan.json")
    assert plan["dose"]["target"] >= 175_000
    assert attempts[0] == (f"bounded_base_{challenger_method}", challenger_method, plan["dose"]["budget"], plan["dose"]["target"])
    assert attempts[1] == (f"bounded_incumbent_{incumbent_method}", incumbent_method, dose["budget"], dose["target"])
    assert attempts[2:] == [attempts[1]]
    assert (result["active"], result["dose"]) == (incumbent_method, dose)
    assert result["pace_trial_failed_cycle"] == 8
    assert result["failures"][-1]["cycle"] == 8
    assert result["failures"][-1]["method"] == challenger_method
    expected_reason = {"quality": "holdout", "child_exit": "Challenger process exited with status 1", "throughput": "throughput"}
    assert policy.read(work / "bounded_pace_trial.json")["reason"] == expected_reason[failure]


def test_frozen_plan_survives_authorized_deadline_extension(policy, tmp_path):
    now = time.time()
    state = {"checkpoint": "accepted"}
    frozen = {"source": "accepted", "deadline": now + 60}
    policy.record(tmp_path / "bounded_plan.json", frozen)
    extended = SimpleNamespace(deadline=now + 3600)
    assert policy.cycle_plan(tmp_path, tmp_path, state, {}, extended) == frozen
    with pytest.raises(ValueError, match="deadline"):
        policy.cycle_plan(tmp_path, tmp_path, state, {}, SimpleNamespace(deadline=now))


@pytest.mark.parametrize("outcome", ["early_pass", "early_rejected", "early_timeout", "early_retreat", "bad_prefix",
                                     "insufficient_time", "guard_pass", "guard_small_spike", "rescue_partial", "rescue_net_miss"])
def test_late_quality_miss_can_retry_the_same_mask_with_earlier_recovery(policy, tmp_path, monkeypatch, outcome):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    dose = {"target": 200, "budget": .004, "risk_cap": .001}
    incumbent = "curvature" if outcome == "guard_pass" else "block"
    state = {"step": 1000, "cycle": 7, "checkpoint": "parent", "live_weights": 130000, "deadline_policy": {
        "bounded": True, "active": incumbent, "wins": 2, "dose": dose, "last_comparison": now,
        "comparison_complete": False}}
    work = tmp_path / "cycle_008"
    work.mkdir()
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 295889472,
                "max_loss": .690, "min_top1": .835}
    plan = {"dose": dose, "methods": [incumbent], "compare": False, "failures": [], "pace_driven": True,
            "early_profile_recovery": True, "recovery_profile": "baseline", "pace_before": {"required": 2340}}
    if outcome == "guard_pass":
        state["deadline_policy"].update(row_cut_fraction=.005, row_cut_fraction_max=.02, emphasize_signed_strength=True,
                                        minimize_signed_spend=True, limit_compensation=True, project_compensation=True,
                                        localize_compensation=True, repair_recent_defrost=True)
        plan["budget_carry"] = True
    guard = outcome in {"guard_pass", "guard_small_spike"}
    if guard:
        plan["gradient_outlier_recovery"] = True
    history = [{"cycle": i, "accepted_at": now + (i - 7) * 1300, "wall_start": now + (i - 8) * 1300,
                "net_removed": 1040, "cycle_compute_seconds": 1300, "deadline_policy": state["deadline_policy"]}
               for i in (6, 7)]
    elapsed = 3200. if outcome == "insufficient_time" else 1600.
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    monkeypatch.setattr(policy, "charged_since", lambda *args: elapsed)
    monkeypatch.setattr(policy, "recent", lambda *args: history)
    prefix = {state["step"] + offset: {"loss": .680, "top1": .838} for offset in (750, 1000, 1250)}
    if outcome in {"bad_prefix", "rescue_partial", "rescue_net_miss"}:
        prefix[state["step"] + 1000]["top1"] = .830
    monkeypatch.setattr(policy, "holdout", lambda *args, **kwargs: prefix)
    calls = []
    first_cut = {}

    def pack(root, directory, source, tier, compute, left, **options):
        fields = ("row_cut_fraction", "emphasize_signed_strength", "minimize_signed_spend")
        return {"pack": str(directory), "sha256": str(directory), "risk_cap": tier["risk_cap"],
                **{key: options[key] for key in fields if key in options}}

    def arm(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        calls.append((label, settings["recovery_profile"], target, bounded_cut["sha256"]))
        if outcome == "early_timeout" and label == "bounded_rescue_curvature" and len(calls) == 3:
            raise InterruptedError("restart during the next selector")
        regular = label == f"bounded_regular_{incumbent}"
        result = {"run": label, "source": state["checkpoint"], "checkpoint": None if regular else label,
                  "mode": method, "seconds": 1200., "net": 0 if regular else 26 * target // 5, "bounded_cut": bounded_cut,
                  "step": 3750, "reason": "integrated_plateau" if regular else "base_accepted",
                  "cuts": [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": .001} for _ in range(8)]}
        if label == "bounded_rescue_curvature" and outcome in {"rescue_partial", "rescue_net_miss"}:
            result["cuts"][-1]["pos_n"] -= 10
            result["net"] = 983 if outcome == "rescue_net_miss" else 1000
        if label == f"bounded_guard_{incumbent}":
            assert settings["bounded_grad_clip"] == 128.
            assert bounded_cut == first_cut and bounded_cut.get("minimize_signed_spend") is True
        if regular:
            first_cut.update(bounded_cut)
            if guard:
                result.update(step=2000, reason="integrated_safety_stop")
                result["cuts"][-1]["pos_n"] = target - 3
            path = work / label / "arm.json"
            path.parent.mkdir(exist_ok=True)
            policy.record(path, result)
            metrics = root / label / "metrics.jsonl"
            metrics.parent.mkdir(exist_ok=True)
            metrics.write_text(json.dumps({"kind": "prune", "method": method,
                                           "first_mask_sha256": bounded_cut["sha256"]}) + "\n")
            if guard:
                with metrics.open("a") as f:
                    f.write(json.dumps({"kind": "train", "grad_norm": 438557. if outcome == "guard_pass" else 1000.}) + "\n")
        return result

    def qualify(root, work, state, settings, compute, candidate, left):
        nonlocal elapsed
        if candidate["run"] == f"bounded_guard_{incumbent}":
            assert settings["bounded_grad_clip"] == 128. and settings["recovery_profile"] == "baseline"
            return True
        if candidate["run"] == "bounded_retreat_block":
            assert outcome == "early_retreat" and settings["recovery_profile"] == "early"
            return True
        assert settings["recovery_profile"] == ("early" if candidate["run"] == "bounded_early_block" else "baseline")
        if outcome == "early_timeout" and settings["recovery_profile"] == "early":
            raise policy.TrialTimeLimit("early comparison reached its allowance")
        if outcome == "early_retreat" and settings["recovery_profile"] == "early":
            elapsed = 4200.
            path = work / f"{candidate['run']}_pair.json"
            policy.record(path, {"source": state["checkpoint"], "passed": False, "window": [{"step": i} for i in range(3)]})
        return settings["recovery_profile"] != "early" or outcome == "early_pass"

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    with meter.ComputeBudget(tmp_path / "meter.json", 10000, deadline=now+48*3600) as compute:
        if outcome == "early_timeout":
            with pytest.raises(InterruptedError, match="restart during the next"):
                policy.run_cycle(tmp_path, work, state, settings, compute)
        result = policy.run_cycle(tmp_path, work, state, settings, compute)
    initial = (f"bounded_regular_{incumbent}", "baseline", 200, str(work / "bounded_base" / incumbent))
    early = ("bounded_early_block", "early", 200, initial[3])
    alternate = ("bounded_rescue_curvature", "baseline", 200, str(work / "bounded_rescue/curvature"))
    assert calls == [initial] + {
        "early_pass": [early], "early_rejected": [early, alternate],
        "early_timeout": [early, alternate, alternate],
        "early_retreat": [early, ("bounded_retreat_block", "early", 165, str(work / "bounded_retreat/block"))],
        "bad_prefix": [alternate], "insufficient_time": [alternate],
        "guard_pass": [("bounded_guard_curvature", "baseline", 200, initial[3])],
        "guard_small_spike": [alternate],
        "rescue_partial": [alternate],
        "rescue_net_miss": [alternate, ("bounded_smaller_block", "baseline", 100, str(work / "bounded_smaller/block"))],
    }[outcome]
    assert result["recovery_profile"] == ("early" if outcome in {"early_pass", "early_retreat"} else "baseline")
    expected_target = {"early_retreat": 165, "rescue_net_miss": 100}.get(outcome, 200)
    assert result["dose"]["target"] == expected_target and result["comparison_complete"]
    assert all(f["run"] != "bounded_early_block" for f in result["failures"])
    assert result.get("gradient_cap") == (128. if outcome == "guard_pass" else None)
    if outcome == "early_timeout":
        decision = policy.read(work / "bounded_early_recovery.json")
        assert decision["arm_seconds"] == {"bounded_early_block": 1200.}


def test_outlier_screen_uses_comparable_accepted_gradient_norms(policy, tmp_path, monkeypatch):
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    prior = {"dose": dose, "active": "curvature", "bounded": True, "comparison_complete": False}
    rows = []
    for cycle, peak in ((376, 16.57), (377, 39.23), (378, 203.544052), (379, 49.62)):
        run = tmp_path / f"run_{cycle}"
        checkpoint = run / "ckpt" / "step_latest"
        checkpoint.mkdir(parents=True)
        (run / "metrics.jsonl").write_text(json.dumps({"kind": "train", "grad_norm": peak}) + "\n")
        rows.append({"cycle": cycle, "deadline_policy": dict(prior), "checkpoint": str(checkpoint),
                     "cycle_compute_seconds": 1500})
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    assert policy.gradient_outlier_threshold(tmp_path, rows[-1], dose) == pytest.approx(814.176208)
    rows[0]["deadline_policy"]["defrost_ratio"] = .25
    rows[1]["deadline_policy"]["active"] = "block"
    assert policy.gradient_outlier_threshold(tmp_path, rows[-1], dose) == policy.GRADIENT_OUTLIER


def test_earlier_learning_rate_uses_a_distinct_no_cut_control(policy, tmp_path, monkeypatch):
    state = {"cycle": 1, "step": 1000, "checkpoint": str(tmp_path / "parent/ckpt/step_00001000")}
    settings = {"training_lr": 1.5e-5, "extension_lr": 7.5e-6, "recovery_profile": "baseline"}
    early_settings = {**settings, "recovery_profile": "early"}
    calls = []

    def train(name, root, source, selection, start, updates, **options):
        recipe = options["training_options"]
        calls.append((name, recipe["step_lr"], recipe.get("grad_clip")))
        return root / name / "ckpt" / f"step_{start+updates:08d}"

    monkeypatch.setattr(policy, "train", train)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *args: True)
    monkeypatch.setattr(policy, "compression", lambda *args: 2.)
    monkeypatch.setattr(policy, "holdout", lambda *args: {i: {"loss": .680, "top1": .839} for i in (2250, 2500, 2750)})
    baseline = {"run": "baseline", "checkpoint": str(tmp_path / "baseline/ckpt/model"), "step": 2750}
    early = {"run": "early", "checkpoint": str(tmp_path / "early/ckpt/model"), "step": 2750}
    assert policy.qualify(tmp_path, tmp_path, state, settings, None, baseline, None)
    assert policy.qualify(tmp_path, tmp_path, state, early_settings, None, early, None)
    assert policy.qualify(tmp_path, tmp_path, state, early_settings, None, early, None)
    guard = {"run": "guard", "checkpoint": str(tmp_path / "guard/ckpt/model"), "step": 2750}
    assert policy.qualify(tmp_path, tmp_path, state, {**settings, "bounded_grad_clip": 128.}, None, guard, None)
    assert len(calls) == 3 and len({name for name, _, _ in calls}) == 3
    assert [(switch, cap) for _, switch, cap in calls] == [
        ((3000, 7.5e-6), None), ((2250, 7.5e-6), None), ((3000, 7.5e-6), 128.),
    ]
    with pytest.raises(ValueError, match="learning-rate schedule"):
        policy.qualify(tmp_path, tmp_path, state, {**early_settings, "extension_lr": 8e-6}, None, early, None)


def test_saved_full_dose_reference_budget_requires_both_wall_and_forward_pace(policy):
    remaining = 39 * 3600
    inputs = {"net": 1362400, "required": 2.87e6, "reference_seconds": 1500.,
              "occupied_left": 2000., "remaining": remaining}
    allowance = policy.saved_reference_allowance(**inputs)
    assert allowance == pytest.approx(1362400 * 3600 / 2.87e6)
    for changed in ({"reference_seconds": 1800.}, {"occupied_left": 1400.},
                    {"remaining": 900.}, {"net": 0}):
        assert policy.saved_reference_allowance(**(inputs | changed)) is None


def test_saved_dropout_arm_keeps_full_dose_and_checks_readmission_evidence(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    trial = work / "bounded_split_dropout_curvature"
    original = work / "bounded_post_stop_split_curvature"
    trial.mkdir(parents=True)
    original.mkdir()
    now = time.time()
    anchor, old_end, end, net = 2750, 5250, 5750, 1362400
    deadline = now + 39 * 3600
    total, live = 295889472, 127425930
    state = {"cycle": 379, "step": anchor, "checkpoint": "parent", "live_weights": live}
    settings = {"prunable_weights": total, "max_loss": .69, "min_top1": .835, "recovery_profile": "early",
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    policy.record(work / "bounded_settings.json", settings)
    dose = {"budget": .0085, "target": 131000, "risk_cap": .0000256}
    request = {"source": "parent", "cycle": 380, "deadline": deadline, "dose": dose, "cut_cadence": 16,
               "minimum_net": 1335152, "minimum_arm_rate": 2.82e6, "control_end": end, "bounded_drop_rate": .1}
    reason = "Bounded dropout comparison failed: throughput"
    policy.record(work / policy.DROPOUT_TRIAL_PLAN, request)
    policy.record(work / policy.DROPOUT_TRIAL_RESULT, {"source": "parent", "reason": reason})
    policy.record(root / "compute.json", {"occupied_seconds": 5000})
    policy.record(trial / "phase_clock.json", {"wall_start": now - 2160, "occupied_seconds": 2840})
    policy.record(original / "phase_clock.json", {"wall_start": now - 6000})
    common = {"source": "parent", "training_images": 8000, **dose}
    policy.record(trial / "calibration.json", {**common, "sha256": "new pack", "model_drop_rate": .1})
    policy.record(original / "calibration.json", common)
    os.utime(trial / "calibration.json", (now - 1910, now - 1910))
    os.utime(original / "calibration.json", (now - 5870, now - 5870))
    name = f"fast_c380_deadline_{trial.name}"
    cp = root / name / "ckpt" / "step_00005750"
    cuts = [{"step": anchor + i * 64, "pos_n": dose["target"]} for i in range(16)]
    arm = {"source": "parent", "checkpoint": str(cp), "run": name, "mode": "curvature", "cut_cadence": 16,
           "model_drop_rate": .1, "recovery_profile": "early", "step": end, "net": net, "finished_at": now,
           "budget_per_cut": dose["budget"], "target": dose["target"], "cuts": cuts,
           "bounded_cut": {"risk_cap": dose["risk_cap"], "sha256": "new pack", "budget_carry": True}}
    policy.record(trial / "arm.json", arm)
    reference_cp = root / "control" / "ckpt" / "step_00005250"
    reference_cp.mkdir(parents=True)
    policy.record(reference_cp / "meta.json", {"step": old_end})
    initial = {"kind": "init", "step": anchor, "t": now - 1390, "load_seconds": 50}
    (reference_cp.parents[1] / "metrics.jsonl").write_text(json.dumps(initial) + "\n")
    _, suffix = policy.control_schedule(settings, anchor)
    policy.record(work / f"bounded_controls{suffix}.json", [{"checkpoint": str(reference_cp)}])

    def history(ceiling, first_interval, startup_evaluation, base):
        return {step: {"t": base + (first_interval + (i - 1) * 109 if i else 0), "sec": startup_evaluation,
                       "loss": .686, "top1": .838} for i, step in enumerate(range(anchor, ceiling + 1, 250))}

    control = history(old_end, 169, 64., now - 1320)
    os.utime(reference_cp / "meta.json", (control[old_end]["t"] + 55, control[old_end]["t"] + 55))
    incumbent = history(old_end, 184, 64., now - 5800)
    current = history(end, 420, 94., now - 1640)
    monkeypatch.setattr(policy, "holdout", lambda run: current if run.name == name else incumbent)
    monkeypatch.setattr(policy, "verified_control_end", lambda *args: old_end)
    monkeypatch.setattr(policy, "control_reference", lambda segments: control)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *args: cp)
    monkeypatch.setattr(policy, "compression", lambda *args: total / (live - net))
    monkeypatch.setattr(policy, "carried_cuts_fit_budget", lambda *args: True)
    chosen, plan = policy.dropout_reference_evidence(root, work, state, deadline, reason, now=now)
    assert chosen == arm and plan["net"] == net
    assert plan["startup_excess"] == pytest.approx(386)
    assert plan["estimate"] < plan["allowance"] < 1800
    assert plan["arm_seconds"] - plan["startup_excess"] > plan["allowance"]
    weekly = importlib.import_module("pruning_week")
    assert weekly.request_post_stop_split(root, settings, state, reason, deadline)
    current[end]["top1"] = .83
    assert policy.dropout_reference_evidence(root, work, state, deadline, reason, now=now) is None


def test_full_dose_reanchor_requires_a_better_verified_fixed_mask_window(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    trial = work / "bounded_split_dropout_curvature"
    trial.mkdir(parents=True)
    now = time.time()
    deadline = now + 38 * 3600
    state = {"cycle": 379, "step": 2750, "checkpoint": "parent", "compression": 2.322, "deadline_policy": {},
             "holdout": {"loss": .684556, "top1": .8396}}
    settings = {"recovery_profile": "baseline", "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
                "max_loss": .69, "min_top1": .835}
    policy.record(work / "bounded_settings.json", settings)
    dose = {"budget": .0084835303, "target": 131000, "risk_cap": .0000256}
    policy.record(work / policy.POST_STOP_SPLIT_PLAN, {"source": "parent", "deadline": deadline, "cycle": 380,
                  "dose": dose, "cut_cadence": 16, "minimum_net": 1335152, "minimum_arm_rate": 2.82e6, "control_end": 5250})
    policy.record(work / policy.DROPOUT_TRIAL_PLAN, {"source": "parent", "deadline": deadline, "cycle": 380,
                  "dose": dose, "cut_cadence": 16, "bounded_drop_rate": .1})
    reason = "Bounded dropout comparison failed: absolute holdout"
    policy.record(work / policy.DROPOUT_TRIAL_RESULT, {"source": "parent", "reason": reason})
    run = "fast_c380_deadline_bounded_split_dropout_curvature"
    policy.record(trial / "arm.json", {"source": "parent", "mode": "curvature", "run": run, "checkpoint": None, "step": 5750,
                  "model_drop_rate": .1, "reason": "integrated_trend_stop"})
    checkpoint = root / "control" / "ckpt" / "step_00005250"
    _, suffix = policy.control_schedule({**settings, "recovery_profile": "early"}, state["step"])
    policy.record(work / f"bounded_controls{suffix}.json",
                  [{"source": "parent", "checkpoint": str(checkpoint), "end": 5250, "compression": state["compression"]}])
    reference = {4750: {"loss": .683925, "top1": .8366}, 5000: {"loss": .683705, "top1": .8378},
                 5250: {"loss": .682419, "top1": .8393}}
    monkeypatch.setattr(policy, "verified_control_end", lambda *args: 5250)
    monkeypatch.setattr(policy, "verify_control_anchor", lambda root, state, cp: 5250 if cp == checkpoint else None)
    monkeypatch.setattr(policy, "control_reference", lambda segments: reference)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, step: run / "ckpt" / f"step_{step:08d}")
    plan = policy.recovered_anchor_plan(root, work, state, deadline, reason, now=now)
    assert plan["source"] == "parent" and plan["anchor_checkpoint"] == str(checkpoint)
    assert plan["dose"] == dose and plan["control_end"] == 8250 and plan["budget_carry"]
    assert plan["stop_infeasible_recovery"]
    assert plan["control_schedule"]["switch"] == [6500, 7.5e-6]

    def run(root, work, anchor, recipe, compute, frozen, directory, seconds, *, pruning_config):
        assert anchor["checkpoint"] == str(checkpoint) and anchor["step"] == 5250 and anchor["cycle"] == 379
        assert recipe["recovery_ceiling_updates"] == 3000 and recipe["cut_cadence"] == 16 and recipe["stop_infeasible_recovery"]
        assert frozen == plan and seconds == policy.RECOVERED_ANCHOR_SECONDS
        assert pruning_config.name == "config.json"
        return {"checkpoint": "passing cut", "net": 1362400}, 3e6

    def publish(root, work, parent, settings, compute, clock, frozen, arm, rate, *, calibration_source):
        assert parent == state and parent["checkpoint"] == "parent"
        assert calibration_source == str(checkpoint) and arm["checkpoint"] == "passing cut" and rate == 3e6
        return arm

    monkeypatch.setattr(policy, "run_full_split_trial", run)
    monkeypatch.setattr(policy, "publish_post_stop_split", publish)
    compute = SimpleNamespace(deadline=deadline)
    approved = policy.run_recovered_anchor_split(root, work, state, settings, compute, None, plan)
    assert approved["net"] == 1362400
    reference[5000]["loss"] = .685
    assert policy.recovered_anchor_plan(root, work, state, deadline, reason, now=now) is None


def test_full_split_can_keep_a_faster_full_dose_below_deadline_pace(policy, tmp_path, monkeypatch):
    now = time.time()
    state = {"live_weights": 127425930}
    recipe = {"prunable_weights": 295889472}
    request = {"minimum_net": 1375500, "minimum_arm_rate": 2.82e6, "cut_cadence": 15,
               "dose": {"target": 131000, "budget": .0084835303347286}}
    compute = SimpleNamespace(deadline=now + 34 * 3600, checkpoint=lambda: 34 * 3600)
    directory = tmp_path / "branch"
    directory.mkdir()
    policy.record(directory / "phase_clock.json", {"wall_start": now})
    arm = {"checkpoint": "candidate", "net": 1375500, "finished_at": now + 1550,
           "cuts": [{"pos_n": 131000} for _ in range(15)]}
    monkeypatch.setattr(policy, "cut_arm", lambda *a, **k: arm)
    matches = []

    def qualify(*args, existing_only):
        assert existing_only
        matches.append(args[-2])
        return True

    monkeypatch.setattr(policy, "qualify", qualify)
    args = (tmp_path, tmp_path, state, recipe, compute, request, directory, 1800)
    options = {"frozen_pack": {"pack": "signed pack"}, "existing_only": True}
    with pytest.raises(policy.QualityStop, match="throughput"):
        policy.run_full_split_trial(*args, **options)
    assert matches == []
    result, rate = policy.run_full_split_trial(*args, **options, retain_faster_full_dose=True)
    assert result is arm and rate == pytest.approx(1375500 * 3600 / 1550)
    assert matches == [arm]
    arm["net"] += 1
    result, rate = policy.run_full_split_trial(*args, **options, retain_faster_full_dose=True)
    assert result is arm and rate == pytest.approx(1375501 * 3600 / 1550)
    arm["net"] -= 1
    monkeypatch.setattr(policy, "qualify", lambda *a, **k: False)
    with pytest.raises(policy.QualityStop, match="matched holdout"):
        policy.run_full_split_trial(*args, **options, retain_faster_full_dose=True)
    arm["net"] -= 1
    with pytest.raises(policy.QualityStop, match="throughput"):
        policy.run_full_split_trial(*args, **options, retain_faster_full_dose=True)
    request["source"] = "accepted"
    monkeypatch.setattr(policy, "saved_mask_removals_match", lambda *a: True)
    with pytest.raises(policy.QualityStop, match="matched holdout"):
        policy.run_full_split_trial(*args, **options, retain_faster_full_dose=True)
    monkeypatch.setattr(policy, "qualify", qualify)
    result, rate = policy.run_full_split_trial(*args, **options, retain_faster_full_dose=True)
    assert result is arm and rate == pytest.approx((1375500 - 1) * 3600 / 1550)
    arm["net"] += 1
    arm["finished_at"] = now + 1800
    with pytest.raises(policy.QualityStop, match="throughput"):
        policy.run_full_split_trial(*args, **options, retain_faster_full_dose=True)
    arm.update(checkpoint=None, recovery={"outcome": {"paired_holdout_passed": False}})
    with pytest.raises(policy.QualityStop, match="matched holdout"):
        policy.run_full_split_trial(*args, **options, retain_faster_full_dose=True)


def test_row_cap_pace_recheck_requires_complete_same_source_legacy_receipt(policy, tmp_path):
    directory = tmp_path / "bounded_row_capped_split_curvature"
    directory.mkdir()
    state = {"checkpoint": "our parent"}
    receipt = {"source": state["checkpoint"], "reason": policy.ROW_CAPPED_DEADLINE_REJECTION}
    path = tmp_path / policy.ROW_CAPPED_SPLIT_RESULT
    policy.record(path, receipt)
    policy.record(tmp_path / policy.ROW_CAPPED_SPLIT_PLAN, {"source": state["checkpoint"]})
    assert not policy.saved_row_capped_deadline_rejection(tmp_path, state)
    for name in ("arm.json", "calibration.json", "calibration.pt"):
        (directory / name).touch()
    assert policy.saved_row_capped_deadline_rejection(tmp_path, state)
    assert not policy.saved_row_capped_deadline_rejection(tmp_path, {"checkpoint": "another parent"})
    policy.record(path, {**receipt, "minimum_arm_rate": 2.82e6})
    assert not policy.saved_row_capped_deadline_rejection(tmp_path, state)


@pytest.mark.parametrize("target, expected_cap", [(2, .25), (3, .50)])
def test_row_cap_widens_only_to_fill_an_underfunded_cut(policy, target, expected_cap):
    from sparsify.pruning.reconstruction import block_gram
    from sparsify.train.hooks import prune_hook

    state = tiny_state()
    state.cfg = SimpleNamespace(prune=SimpleNamespace(bounded_method="curvature", bounded_risk_cap=1.,
                                adaptive_cut_target=target, row_cut_fraction=.25, row_cut_fraction_max=.75,
                                fresh_window=True))
    state.channel_pairs = {"0.weight": block_gram(torch.ones(8, 4))}
    state.collector.steps = 64
    rows = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: rows.append(stats))
    prune_hook(logger)(state)
    row = rows[0]
    assert row["pos_n"] == state.halt.n_pruned() == target
    assert row["row_cut_fraction"] == expected_cap and row.get("row_cut_base_shortfall") == (1 if target == 3 else None)
    assert row["pos_sum"] <= .02 and row["neg_n"] == 0 and row["collector_steps"] == 64
    first = {"row_cut_fraction": .25}
    policy_cut = {**first, "row_cut_fraction_max": .75}
    assert policy.row_cut_limits_match([first, row], policy_cut)
    if target == 3:
        assert not policy.row_cut_limits_match([row], policy_cut)
        assert not policy.row_cut_limits_match([first, {**row, "row_cut_base_shortfall": 0}], policy_cut)


def test_frozen_calibration_reuses_the_same_gradient_to_fill_an_underfunded_first_row_limit(policy, tmp_path):
    calibration = importlib.import_module("pruning_reconstruction")
    state = tiny_state()
    gram = {"0.weight": calibration.block_gram(torch.ones(8, 4))}
    source = tmp_path / "source/ckpt/step_00001000"
    pack = tmp_path / "calibration.pt"
    calibration.freeze_pack(state, gram, source, pack, .02, 3, 1., block=True, curvature=True,
                            images=8, unobserved=[], row_cut_fraction=.25, first_row_cut_fraction_max=.75)
    receipt = policy.read(pack.with_suffix(".json"))
    assert receipt["row_cut_fraction"] == .25 and receipt["first_row_cut_fraction_max"] == .75
    stats = receipt["initial_cut"]
    assert stats["pos_n"] == 3 and stats["pos_sum"] <= .02
    assert stats["row_cut_fraction"] == .5 and stats["row_cut_base_shortfall"] == 1
    assert policy.row_cut_limits_match([stats], {**receipt, "row_cut_fraction_max": .75})
    assert not policy.row_cut_limits_match([stats], {**receipt, "row_cut_fraction_max": .50})


def test_continuous_ce_trial_is_tied_to_a_proven_full_count_shortfall(policy, tmp_path):
    root = tmp_path
    work = root / "cycle_381"
    pack = work / "bounded_base/curvature"
    pack.mkdir(parents=True)
    state = {"cycle": 380, "step": 1007500, "checkpoint": "accepted",
             "deadline_policy": {"active": "curvature", "activation_residual": True,
                                 "post_stop_split": {"candidate_rate": 3.20e6}}}
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    prior = {"source": "accepted", "cycle": 381, "dose": dose, "methods": ["curvature"], "compare": False,
             "cut_cadence": 15, "defrost_ratio": .30, "budget_carry": True}
    settings = {"bounded_label_smoothing": .1, "recovery_smoothing_switch": {"offset": 1000, "value": 0.},
                "row_cut_fraction": .005, "row_cut_fraction_max": .02, "minimize_signed_spend": True,
                "repair_recent_defrost": True}
    policy.record(work / "bounded_plan.json", prior)
    policy.record(pack / "calibration.json", {"source": "accepted", "sha256": "frozen", **dose,
                                             "activation_residual": True})
    run = root / "fast_c381_deadline_bounded_regular_curvature"
    run.mkdir()
    logs = run / "metrics.jsonl"

    def write_cuts(counts):
        rows = [{"kind": "prune", "step": 1007500 + slot * 64, "pos_n": count, "pos_sum": .00848, "neg_n": 0,
                 "pos_min_target_spend": .011018, "row_cut_fraction": .02} for slot, count in enumerate(counts)]
        rows[0].update(first_mask_sha256="frozen", row_cut_fraction=.005)
        logs.write_text("".join(json.dumps(row) + "\n" for row in rows))

    deadline = time.time() + 10 * 3600
    write_cuts([94907, 131000, 131000, 131000])
    assert policy.continuous_ce_plan(root, work, state, settings, deadline) is None
    write_cuts([94907, 120273, 119767, 130958, 127232, 116741])
    plan = policy.continuous_ce_plan(root, work, state, settings, deadline)
    assert plan["dose"] == dose and plan["minimum_net"] == math.ceil(.98 * 1375500)
    assert plan["maximum_old_net"] < plan["minimum_net"]
    assert dose["budget"] < plan["expanded_budget"] <= 1.3 * dose["budget"]
    assert plan["observed_cuts"] == 6 and plan["first_mask_sha256"] == "frozen"


@pytest.mark.parametrize("crop", [False, True])
def test_continuous_ce_trial_compares_the_expanded_full_cut_at_the_same_objective(policy, tmp_path, monkeypatch, crop):
    root = tmp_path
    work = root / "cycle_381"
    work.mkdir()
    source = str(root / "accepted/ckpt/step_01007500")
    state = {"cycle": 380, "checkpoint": source, "deadline_policy": {}}
    dose = {"target": 131000, "budget": .00848, "risk_cap": .0000256}
    plan = {"dose": dose, "expanded_budget": .011, "cut_cadence": 15, "defrost_ratio": .30,
            "minimum_net": 1347990, "observed_cuts": 6}
    compute = SimpleNamespace(deadline=time.time() + 14400, checkpoint=lambda: 14400, occupied_seconds=0)
    settings = {"row_cut_fraction": .005, "row_cut_fraction_max": .02, "signed_spend_margin": .0043,
                "recovery_smoothing_switch": {"offset": 1000, "value": 0.}}
    expanded = {**dose, "budget": .011}
    if crop:
        plan.update(train_img_size=160, risk_backfill_caps=[1.25 * dose["risk_cap"]])
        expanded = {**dose, "risk_cap": plan["risk_backfill_caps"][-1]}
    monkeypatch.setattr(policy, "training_crop_plan" if crop else "continuous_ce_plan", lambda *a, **k: plan)
    seen = []

    def pack(root, directory, source, tier, compute, time_left, **options):
        assert options["label_smoothing"] == 0.
        assert options["first_row_cut_fraction_max"] == .02 and options["activation_residual"]
        assert options.get("train_img_size") == (160 if crop else None)
        if tier == dose:
            assert options["also"][1] == expanded
        directory.mkdir(exist_ok=True)
        path = directory / "calibration.pt"
        count = dose["target"] if tier == expanded else 110000
        policy.record(path.with_suffix(".json"), {"initial_cut": {"pos_n": count}})
        seen.append(tier)
        return {"pack": str(path), "sha256": "digest", "risk_cap": tier["risk_cap"]}

    def cut(root, work, state, recipe, compute, label, mode, budget, target, **kwargs):
        assert budget == expanded["budget"] and target == dose["target"]
        assert kwargs["bounded_cut"]["risk_cap"] == expanded["risk_cap"]
        assert "risk_backfill_caps" not in kwargs["bounded_cut"]
        assert recipe["bounded_label_smoothing"] == 0. and "recovery_smoothing_switch" not in recipe
        assert recipe.get("bounded_train_img_size") == (160 if crop else None)
        return {"checkpoint": "candidate", "net": 1375500, "finished_at": time.time() + 1000,
                "step": 1009750, "cuts": [{"pos_n": target} for _ in range(15)]}

    def qualify(root, work, state, recipe, compute, arm, time_left):
        assert recipe["bounded_label_smoothing"] == 0. and "recovery_smoothing_switch" not in recipe
        assert recipe.get("bounded_train_img_size") == (160 if crop else None)
        return False

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", cut)
    monkeypatch.setattr(policy, "qualify", qualify)
    with pytest.raises(policy.QualityStop, match="matched holdout"):
        policy.run_continuous_ce_trial(root, work, state, settings, compute, work / "clock.json", plan,
                                       variant="crop" if crop else "continuous")
    assert seen == [dose, expanded]
    assert policy.read(work / (policy.TRAINING_CROP_RESULT if crop else policy.CONTINUOUS_CE_RESULT))["source"] == source


def test_score_pool_recovery_requires_full_count_and_the_original_positive_floor(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_381"
    probe = work / "bounded_score_pool_risk_probe"
    probe.mkdir(parents=True)
    original = work / "bounded_continuous_ce"
    (original / "original_budget").mkdir(parents=True)
    base = work / "bounded_base/curvature"
    base.mkdir(parents=True)
    state = {"checkpoint": "accepted"}
    deadline = time.time() + 36000
    dose = {"target": 100, "budget": .008, "risk_cap": .001}
    prior = {"source": "accepted", "dose": dose, "observed_cuts": 10, "expanded_budget": .0104}
    policy.record(work / policy.CONTINUOUS_CE_PLAN, prior)
    policy.record(work / policy.CONTINUOUS_CE_RESULT, {
        "source": "accepted", "reason":
        "Continuous CE trial failed: neither verified signed budget can fill the first cut at the existing Adam cap",
    })
    policy.record(base / "calibration.json", {"initial_cut": {"noise_floor": 1e-8}})
    policy.record(original / "phase_clock.json", {"wall_start": time.time() - 150})
    policy.record(original / "original_budget/calibration.json", {})
    monkeypatch.setattr(policy, "continuous_ce_plan", lambda *a, **k: prior)
    pack = probe / "tier_02.pt"
    pack.write_bytes(b"frozen")
    digest = hashlib.sha256(b"frozen").hexdigest()
    tier = {"pack": str(pack), "sha256": digest, "noise_floor": 1e-8, "risk_multiplier": 1.25, "risk_cap": .00125,
            "budget": .008, "count": 100, "target": 100, "exact_minimum": .007, "signed_spend": .0075,
            "activation_energy": 100.}
    policy.record(pack.with_suffix(".json"), {"source": "accepted", "target": 100, "budget": .008, "risk_cap": .00125,
                  "sha256": digest, "label_smoothing": 0., "activation_residual": True,
                  "initial_cut": {"noise_floor": 1e-8, "pos_n": 100}})
    policy.record(probe / "complete.json", {"source": "accepted", "deadline": deadline, "count": 2})
    policy.record(probe / "tiers.json", [{**tier, "noise_floor": 1e-9, "risk_multiplier": 1.10, "risk_cap": .0011}, tier])
    plan = policy.score_pool_plan(root, work, state, {}, deadline)
    assert plan["pool_tier"] == tier and plan["dose"] == {**dose, "risk_cap": .00125}
    pack.write_bytes(b"changed")
    assert policy.score_pool_plan(root, work, state, {}, deadline) is None


def test_score_panel_retry_preserves_first_mask_and_requires_a_realized_shortfall(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_381"
    work.mkdir()
    deadline = time.time() + 36000
    dose = {"target": 100, "budget": .008, "risk_cap": .00125}
    prior = {"source": "accepted", "cycle": 381, "dose": dose, "cut_cadence": 15, "defrost_ratio": .3,
             "minimum_net": 1029, "pool_tier": {"noise_floor": 1e-8, "sha256": "original"}}
    policy.record(work / policy.SCORE_POOL_PLAN, prior)
    monkeypatch.setattr(policy, "score_pool_plan", lambda *a: prior)
    monkeypatch.setattr(policy, "carried_cuts_fit_budget", lambda *a, **k: True)
    log = tmp_path / "fast_c381_deadline_bounded_continuous_ce_score_pool" / "metrics.jsonl"
    log.parent.mkdir()
    rows = [{"step": i * 64, "kind": "prune", "budget_pos": .008, "risk_cap": dose["risk_cap"],
             "noise_floor": 1e-8, "pos_n": n, "pos_limit": "target" if i == 0 else "budget",
             "pos_min_target_spend": .009, "row_cut_fraction": .02} for i, n in enumerate((100, 90, 70, 99))]
    rows[0]["first_mask_sha256"] = "original"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    state, settings = {"step": 0}, {"row_cut_fraction_max": .02}
    plan = policy.score_panel_plan(tmp_path, work, state, settings, deadline, observed_cuts=3)
    assert plan["maximum_score_pool_net"] == 1022 and plan["live_panel_floor"] == 1e-9
    assert plan["pool_tier"] == prior["pool_tier"] and plan["dose"] == dose
    assert policy.score_panel_plan(tmp_path, work, state, settings, deadline, observed_cuts=2) is None


@pytest.mark.parametrize(("steps", "seconds", "expected_cadence", "required", "smoothing", "shortfall"),
                         [(1750, 1300., 20, 4_050_000, 0., 0), (1750, 1300., 20, 4_050_000, .1, 0),
                          (3250, 2016., 34, 4_200_000, 0., 0), (3250, 2016., 34, 4_200_000, .1, 0),
                          (3250, 2016., 36, 4_500_000, .1, 0), (3250, 2016., 37, 4_570_000, .1, 0),
                          (3250, 2016., 36, 6_500_000, 0., 17000)])
def test_longer_cadence_uses_a_matched_recovery_at_the_existing_dose(
    policy, tmp_path, monkeypatch, steps, seconds, expected_cadence, required, smoothing, shortfall,
):
    work = tmp_path / "cycle_381"
    work.mkdir()
    run = "fast_c381_deadline_bounded_continuous_ce_score_panels"
    run_dir = tmp_path / run
    run_dir.mkdir()
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": 3.2e-5}
    anchor, end = 1007500, 1007500 + steps
    saved = {"step": end, "checkpoint": "candidate", "previous_checkpoint": "parent", "net_removed": 1375500,
             "live_weights": 124674930, "cycle": 381,
             "deadline_policy": {"active": "curvature", "cut_cadence": 15, "defrost_ratio": .3, "dose": dose,
                                 "budget_carry": True, "comparison_complete": True, "recovery_profile": "early",
                                 "bounded_label_smoothing": smoothing, "activation_residual": True,
                                 "repair_recent_defrost": True,
                                 "measured": {"cuts": 15, "min_count": 131000},
                                 "risk_backfill_caps": [dose["risk_cap"] * multiplier for multiplier in (1.1, 1.25)],
                                 "post_stop_split": {"run": run, "candidate_rate": 3600. * 1375500 / seconds}}}
    if expected_cadence == 37:
        saved["deadline_policy"].pop("risk_backfill_caps")
        saved["deadline_policy"]["post_stop_split"]["calibrated_risk_cap"] = dose["risk_cap"]
    pair = {"source": "parent", "checkpoint": "candidate", "passed": True,
            "control_schedule": {"profile": "early", "label_smoothing": smoothing, "switch": [anchor + 1250, 7.5e-6]},
            "window": [{"step": step, "ce_gap": .002, "top1_gap": -.001, "passed": True}
                       for step in (end - 500, end - 250, end)]}
    if smoothing:
        saved["deadline_policy"]["recovery_smoothing_switch"] = {"offset": 1000, "value": 0.}
        pair["control_schedule"]["label_smoothing_switch"] = {"step": anchor + 1000, "value": 0.}
    (tmp_path / "cycle_380").mkdir()
    before_live = 126050430
    policy.record(tmp_path / "cycle_380/accepted.json", {"checkpoint": "parent", "step": anchor, "live_weights": before_live})
    policy.record(work / f"{run}_pair.json", pair)
    rows = [{"kind": "prune", "step": anchor + i * 64, "pos_n": 131000, "sec": 11.} for i in range(15)]
    remaining = 71000 if shortfall else 0
    if shortfall:
        rows[-1]["pos_n"] -= shortfall
        previous = saved["deadline_policy"]
        previous["bounded_train_img_size"] = pair["control_schedule"]["train_img_size"] = 160
        previous["measured"]["min_count"] = rows[-1]["pos_n"]
        saved["net_removed"] -= shortfall - round(.3 * shortfall)
        previous["post_stop_split"]["candidate_rate"] = 3600. * saved["net_removed"] / seconds
        policy.record(work / f"{run}_pair.json", pair)
    minimum_top1 = .839 if steps == 1750 else .8353
    rows += [{"kind": "holdout", "step": r["step"], "t": 1000 + i * 110, "loss": .628, "top1": minimum_top1}
             for i, r in enumerate(pair["window"])]
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    chosen, trial = policy.longer_matched_cadence(tmp_path, saved, required, remaining_seconds=remaining)
    assert chosen == dose and trial["cut_cadence"] == expected_cadence
    assert trial["minimum_net"] == (98 * expected_cadence * 91700 + 99) // 100
    if shortfall:
        assert trial["minimum_arm_rate"] == pytest.approx(1.15 * previous["post_stop_split"]["candidate_rate"])
        assert policy.longer_matched_cadence(tmp_path, saved, required, remaining_seconds=20000) is None
        physical_net = saved["net_removed"] - 13
        regrown = {**saved, "net_removed": physical_net, "live_weights": before_live - physical_net}
        total = 295889472
        policy.record(tmp_path / "settings.json", {"prunable_weights": total})
        args = (Path("parent"), Path("candidate"), total, before_live, regrown["live_weights"], saved["net_removed"])
        checked = []

        def verify_masks(*values):
            checked.append(values)
            return values == args

        monkeypatch.setattr(policy, "saved_mask_removals_match", verify_masks)
        assert policy.longer_matched_cadence(tmp_path, regrown, required, remaining_seconds=remaining)[0] == dose
        assert checked == [args]
        monkeypatch.setattr(policy, "saved_mask_removals_match", lambda *a: False)
        assert policy.longer_matched_cadence(tmp_path, regrown, required, remaining_seconds=remaining) is None
    else:
        assert trial["minimum_arm_rate"] >= required
    interval, return_offset, _ = policy.BOUNDED_SCHEDULE[expected_cadence]
    final_return = (expected_cadence - 1) * interval + return_offset
    assert trial.get("recovery_smoothing_switch") == ({"offset": final_return + 1, "value": 0.} if smoothing else None)
    below_floor = [{**row, "top1": .8349} if row["kind"] == "holdout" else row for row in rows]
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in below_floor))
    assert policy.longer_matched_cadence(tmp_path, saved, required, remaining_seconds=remaining) is None
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    pair["window"][-1]["ce_gap"] = .0051
    policy.record(work / f"{run}_pair.json", pair)
    assert policy.longer_matched_cadence(tmp_path, saved, required, remaining_seconds=remaining) is None


def test_signed_allocation_uses_original_risk_when_verified_above_the_late_signed_minima(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_381"
    probe = work / "bounded_signed_allocation_probe"
    probe.mkdir(parents=True)
    dose = {"target": 100, "budget": .008, "risk_cap": .00125}
    prior = {"source": "accepted", "cycle": 381, "dose": dose, "score_pool_cuts": 8,
             "minimum_net": 1029, "pool_tier": {"noise_floor": 1e-8, "sha256": "original"}}
    policy.record(work / policy.SCORE_PANEL_PLAN, prior)
    policy.record(work / policy.SCORE_PANEL_RESULT, {"source": "accepted", "reason":
                  "Continuous CE trial failed: Bounded cut cannot reach its frozen net minimum"})
    policy.record(work / "bounded_plan.json", {"dose": {"risk_cap": .001}})
    monkeypatch.setattr(policy, "score_panel_plan", lambda *a, **k: prior)
    log = tmp_path / "fast_c381_deadline_bounded_continuous_ce_score_panels" / "metrics.jsonl"
    log.parent.mkdir()
    rows = [{"step": i * 64, "kind": "prune", "noise_floor": 1e-8, "pos_n": n,
             "panel_backfill_n": 4, "pos_min_target_spend": spend, "row_cut_fraction": .02}
            for i, (n, spend) in enumerate(((100, .008), (90, .016), (80, .020), (75, .023)))]
    rows[0]["first_mask_sha256"] = "original"
    rows.append({"kind": "bounded_net_shortfall", "step": 192, "maximum_net": 1020, "minimum_net": 1029})
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    state, deadline = {"checkpoint": "accepted"}, time.time() + 36000
    pack = probe / "tier_02.pt"
    pack.write_bytes(b"matched")
    digest = hashlib.sha256(b"matched").hexdigest()
    tier = {"pack": str(pack), "count": 100, "target": 100, "signed_spend": .025, "budget": .027,
            "exact_minimum": .022, "noise_floor": 1e-8, "risk_cap": .001, "risk_multiplier": 1.,
            "activation_energy": 7., "sha256": digest}
    policy.record(probe / "complete.json", {"source": "accepted", "deadline": deadline, "count": 2})
    policy.record(probe / "tiers.json", [{**tier, "budget": .024, "signed_spend": .023}, tier])
    policy.record(pack.with_suffix(".json"), {"source": "accepted", "target": 100, "budget": .027, "risk_cap": .001,
                  "sha256": digest, "label_smoothing": 0., "activation_residual": True,
                  "initial_cut": {"noise_floor": 1e-8, "pos_n": 100}})
    settings = {"row_cut_fraction_max": .02}
    plan = policy.signed_allocation_plan(tmp_path, work, state, settings, deadline)
    assert plan["dose"] == {"target": 100, "budget": .027, "risk_cap": .001}
    assert plan["offer_floor"] == pytest.approx(1.12 * .023)
    pack.write_bytes(b"modified")
    assert policy.signed_allocation_plan(tmp_path, work, state, settings, deadline) is None


@pytest.mark.parametrize("paired", [False, True])
def test_accepted_split_carries_verified_first_row_widening_to_the_next_cycle(policy, tmp_path, monkeypatch, paired):
    state = {"cycle": 380, "checkpoint": "parent", "accepted_at": 10., "deadline_policy": {"defrost_ratio": .3}}
    request = {"dose": {"target": 100, "budget": .03, "risk_cap": .001}, "cut_cadence": 15, "control_end": 1750}
    arm = {"run": "cut", "checkpoint": "candidate", "step": 1750,
           "cuts": [{"step": 0, "pos_n": 100, "pos_sum": .023, "pos_rms_ceiling": .001,
                     "row_cut_fraction": .01, "row_cut_base_shortfall": 4}],
           "bounded_cut": {"row_cut_fraction": .005, "row_cut_fraction_max": .02, "first_row_cut_fraction_max": .02}}
    policy.record(tmp_path / "cut_pair.json", {"source": "parent", "checkpoint": "candidate", "passed": paired,
                  "window": [{"step": step, "passed": paired} for step in (1250, 1500, 1750)]})
    monkeypatch.setattr(policy, "recent", lambda *a: [])
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    result = policy.publish_post_stop_split(tmp_path, tmp_path, state, {}, None, None, request, arm, 4e6)
    assert result.get("first_row_limit_qualified", False) is paired
    assert result.get("first_row_limit_qualified_to") == (.01 if paired else None)


def test_carried_cut_verifies_finite_risk_retry_and_the_original_signed_prefix(policy):
    base = .001
    first = {"budget_pos": .03, "pos_n": 100, "pos_sum": .023, "pos_rms_ceiling": .0009, "neg_n": 0, "risk_cap": base}
    live = {"budget_pos": .018, "pos_carry_min_spend": .012, "pos_n": 100, "pos_sum": .015,
            "pos_rms_ceiling": .00105, "neg_n": 0, "risk_cap": .0011, "risk_backfill_base_shortfall": 5}
    limits = (.03, 100, base)
    assert not policy.carried_cuts_fit_budget([first, live], *limits)
    assert policy.carried_cuts_fit_budget([first, live], *limits, risk_backfill_caps=[.0011, .00125])
    assert not policy.carried_cuts_fit_budget([first, {**live, "pos_sum": .019}], *limits, risk_backfill_caps=[.0011])
    assert not policy.carried_cuts_fit_budget([first, {**live, "risk_backfill_base_shortfall": 0}], *limits,
                                            risk_backfill_caps=[.0011])


def test_saved_allocation_rechecks_a_speed_miss_only_with_the_complete_frozen_endpoint(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_381"
    trial = work / "bounded_continuous_ce_allocation_risk"
    trial.mkdir(parents=True)
    dose = {"target": 100, "budget": .03, "risk_cap": .001}
    state = {"checkpoint": "parent", "step": 0, "deadline_policy": {"post_stop_split": {"candidate_rate": 3800.}}}
    plan = {"dose": dose, "cut_cadence": 15, "allocation_cuts": 4, "minimum_net": 1029,
            "pool_tier": {"sha256": "frozen"}, "risk_backfill_caps": [.0011]}
    policy.record(work / policy.ALLOCATION_RISK_PLAN, plan)
    policy.record(work / policy.ALLOCATION_RISK_RESULT, {"source": "parent", "dose": dose, "reason":
                  "Continuous CE trial failed: full-count recovery or throughput"})
    policy.record(trial / "phase_clock.json", {"wall_start": 10.})
    saved = tmp_path / "checkpoint"
    arm = {"checkpoint": str(saved), "step": 2000, "source": "parent", "net": 1040, "run": "cut", "finished_at": 1050.,
           "cuts": [{"pos_n": 100} for _ in range(15)], "bounded_cut": {"sha256": "frozen", "risk_backfill_caps": [.0011]}}
    policy.record(trial / "arm.json", arm)
    monkeypatch.setattr(policy, "allocation_risk_plan", lambda *a, **k: plan)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: saved)
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    settings = {"max_loss": .69, "min_top1": .835}
    recovered = policy.allocation_endpoint_plan(tmp_path, work, state, settings, time.time() + 36000)
    assert recovered["saved_endpoint"] == str(saved) and recovered["saved_candidate_rate"] == 3600.
    policy.record(trial / "arm.json", {**arm, "finished_at": 9.})
    assert policy.allocation_endpoint_plan(tmp_path, work, state, settings, time.time() + 36000) is None


@pytest.mark.parametrize("variant", ["plain", "smoothed", "staged"])
def test_saved_allocation_tail_requires_a_close_reproduced_pair_and_same_parent(policy, tmp_path, monkeypatch, variant):
    smoothed, staged = variant == "smoothed", variant == "staged"
    work = tmp_path / "cycle_381"
    phase = work / {"plain": "bounded_continuous_ce_allocation_risk", "smoothed": "bounded_smoothed_allocation",
                    "staged": "bounded_training_crop_staged"}[variant]
    phase.mkdir(parents=True)
    dose = {"target": 100, "budget": .03, "risk_cap": .001}
    plan = {"dose": dose, "cut_cadence": 15, "allocation_cuts": 4, "minimum_net": 1029}
    schedule = {"profile": "early", "initial_lr": 1.5e-5, "switch": [1250, 7.5e-6], "label_smoothing": float(smoothed) * .1}
    if staged:
        plan.update(recovery_full_resolution_offset=250, train_img_size=160, saved_candidate_rate=2000000.)
        schedule.update(full_resolution_after=250, train_img_size=160)
        policy.record(work / policy.TRAINING_CROP_STAGED_ENDPOINT_PLAN, plan)
        policy.record(work / policy.TRAINING_CROP_STAGED_ENDPOINT_RESULT,
                      {"source": "parent", "dose": dose, "reason": "Staged training crop endpoint failed: matched holdout"})
        monkeypatch.setattr(policy, "training_crop_staged_endpoint_plan", lambda *a: plan)
    elif smoothed:
        plan.update(smoothing=.1, smoothing_switch={"offset": 1000, "value": 0.})
        schedule["label_smoothing_switch"] = {"step": 1000, "value": 0.}
        policy.record(work / policy.SMOOTHED_ALLOCATION_PLAN, plan)
        policy.record(work / policy.SMOOTHED_ALLOCATION_RESULT,
                      {"source": "parent", "dose": dose, "reason": "Smoothed allocation trial failed: matched holdout"})
        monkeypatch.setattr(policy, "smoothed_allocation_plan", lambda *a: plan)
    else:
        policy.record(work / policy.ALLOCATION_RISK_PLAN, plan)
        policy.record(work / policy.ALLOCATION_ENDPOINT_RESULT,
                      {"source": "parent", "dose": dose, "reason": "Continuous CE trial failed: matched holdout"})
        monkeypatch.setattr(policy, "allocation_risk_plan", lambda *a, **k: plan)
    policy.record(phase / "phase_clock.json", {"wall_start": 10.})
    checkpoint = str(tmp_path / "saved")
    arm = {"checkpoint": checkpoint, "step": 3250, "net": 1040, "run": "cut", "finished_at": 1500.,
           "cuts": [{"pos_n": 100} for _ in range(15)]}
    policy.record(phase / "arm.json", arm)
    window = [{"step": step, "ce_gap": gap, "top1_gap": -.001, "passed": gap <= .005}
              for step, gap in zip((2750, 3000, 3250), (.006, .004, .003), strict=True)]
    pair = {"source": "parent", "checkpoint": checkpoint, "passed": False, "control_schedule": schedule,
            "controls": [{"checkpoint": "control"}], "first_control_per_step": True, "window": window}
    policy.record(work / "cut_pair.json", pair)
    monkeypatch.setattr(policy, "verified_control_end", lambda *a: 3250)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: Path(checkpoint))
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    monkeypatch.setattr(policy, "holdout", lambda *a: {})
    monkeypatch.setattr(policy, "control_reference", lambda *a: {})
    monkeypatch.setattr(policy, "matched_window", lambda *a: (False, window))
    monkeypatch.setattr(policy, "full_reference_duration", lambda *a, **k: 480.)
    state = {"checkpoint": "parent", "step": 0, "cycle": 380}
    settings = {"max_loss": .69, "min_top1": .835, "recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    deadline = time.time() + 36000
    options = {"staged": True} if staged else {"smoothed": True} if smoothed else {}
    qual = policy.allocation_tail_plan(tmp_path, work, state, settings, deadline, **options)
    assert (qual["tail_start"], qual["tail_end"], qual["endpoint"]) == (3250, 3500, checkpoint)
    weekly = importlib.import_module("pruning_week")
    policy.record(work / "bounded_settings.json", settings)
    reason = {"plain": "Continuous CE trial failed: matched holdout", "smoothed": "Smoothed allocation trial failed: matched holdout",
              "staged": "Staged training crop endpoint failed: matched holdout"}[variant]
    output = {"plain": policy.ALLOCATION_TAIL_PLAN, "smoothed": policy.SMOOTHED_ALLOCATION_TAIL_PLAN,
              "staged": policy.TRAINING_CROP_STAGED_TAIL_PLAN}[variant]
    assert weekly.request_post_stop_split(tmp_path, settings, state, reason, deadline)
    assert policy.read(work / output) == qual
    if staged:
        window[-1].update(ce_gap=.006, passed=False)
        policy.record(work / "cut_pair.json", pair)
        assert policy.allocation_tail_plan(tmp_path, work, state, settings, deadline, **options)["tail_end"] == 4000
    policy.record(work / "cut_pair.json", {**pair, "control_schedule": {**schedule, "label_smoothing": .2}})
    assert policy.allocation_tail_plan(tmp_path, work, state, settings, deadline, **options) is None
    window[0]["ce_gap"] = .008
    policy.record(work / "cut_pair.json", pair)
    assert policy.allocation_tail_plan(tmp_path, work, state, settings, deadline, **options) is None
    if variant == "plain":
        energy = {"dose": {**dose, "risk_cap": .00125}, "cut_cadence": 15, "defrost_ratio": .3,
                  "pool_tier": {"sha256": "full energy arm"}}
        energy_reason = "Smoothed energy trial failed: matched holdout"
        policy.record(work / policy.SMOOTHED_ENERGY_PLAN, energy)
        policy.record(work / policy.SMOOTHED_ENERGY_RESULT, {"source": "parent", "dose": energy["dose"], "reason": energy_reason})
        monkeypatch.setattr(policy, "smoothed_energy_plan", lambda *a: energy)
        monkeypatch.setattr(policy, "full_reference_duration", lambda *a, **k: 772.)
        for row, gap in zip(window, (.008737, .009591, .006533), strict=True):
            row.update(ce_gap=gap, passed=False)
        policy.record(work / "cut_pair.json", pair)
        assert policy.allocation_tail_plan(tmp_path, work, state, settings, deadline) is None
        assert policy.allocation_tail_plan(tmp_path, work, state, settings, deadline, after_energy=True) is None
        (work / output).unlink()
        reuse = policy.allocation_tail_plan(tmp_path, work, state, settings, deadline, after_energy=True)
        assert (reuse["tail_start"], reuse["tail_end"], reuse["endpoint"]) == (3250, 4000, checkpoint)
        assert reuse["after_energy"] is True
        assert weekly.request_post_stop_split(tmp_path, settings, state, energy_reason, deadline)
        assert policy.read(work / policy.LATE_PLAIN_TAIL_PLAN) == reuse
        absolute_reason = "Smoothed energy trial failed: full-count recovery or throughput"
        policy.record(work / policy.SMOOTHED_ENERGY_RESULT, {"source": "parent", "dose": energy["dose"], "reason": absolute_reason})
        energy_arm = work / "bounded_smoothed_energy/arm.json"
        energy_arm.parent.mkdir()
        cuts = [{"step": i * 64, "pos_n": 100} for i in range(15)]
        returns = [{"step": cut["step"] + 33, "restored": 30, "target": 30, "recent_cut_step": cut["step"],
                    "recent_gradient_steps": 33, "recent_restarted": 30, "recent_signed_benefit": .01} for cut in cuts]
        stopped = {"source": "parent", "run": "fast_c381_deadline_bounded_smoothed_energy", "checkpoint": None,
                   "reason": "integrated_safety_stop", "bounded_cut": {"sha256": "full energy arm"},
                   "cuts": cuts, "defrosts": returns}
        policy.record(energy_arm, stopped)
        assert policy.allocation_tail_plan(tmp_path, work, state, settings, deadline, after_energy=True) == reuse
        assert weekly.request_post_stop_split(tmp_path, settings, state, absolute_reason, deadline)
        policy.record(energy_arm, {**stopped, "checkpoint": "candidate"})
        assert policy.allocation_tail_plan(tmp_path, work, state, settings, deadline, after_energy=True) is None
        policy.record(energy_arm, stopped)
        window[-1]["ce_gap"] = .0071
        policy.record(work / "cut_pair.json", pair)
        assert policy.allocation_tail_plan(tmp_path, work, state, settings, deadline, after_energy=True) is None


def test_smoothed_allocation_is_qualified_against_the_frozen_parent_recipe(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_381"
    probe = work / "bounded_smoothed_allocation_probe"
    probe.mkdir(parents=True)
    deadline = time.time() + 36000
    dose = {"target": 100, "budget": .03, "risk_cap": .001}
    switch = {"offset": 1000, "value": 0.}
    state = {"checkpoint": "parent", "deadline_policy": {"bounded_label_smoothing": .1, "recovery_smoothing_switch": switch}}
    prior = {"dose": dose, "allocation_cuts": 4, "pool_tier": {"noise_floor": 1e-8}, "risk_backfill_caps": [.0011, .00125],
             "cut_cadence": 15, "defrost_ratio": .3, "minimum_net": 1029}
    policy.record(work / policy.ALLOCATION_RISK_PLAN, prior)
    policy.record(work / policy.ALLOCATION_ENDPOINT_RESULT,
                  {"source": "parent", "dose": dose, "reason": "Continuous CE trial failed: matched holdout"})
    monkeypatch.setattr(policy, "allocation_risk_plan", lambda *a, **k: prior)
    monkeypatch.setattr(policy, "allocation_tail_plan", lambda *a, **k: None)
    pack = probe / "tier_01.pt"
    pack.write_bytes(b"matched")
    digest = hashlib.sha256(b"matched").hexdigest()
    tier = {"pack": str(pack), "count": 100, "target": 100, "signed_spend": .025, "budget": .03, "risk_cap": .001,
            "exact_minimum": .022, "noise_floor": 1e-8, "activation_energy": 7., "sha256": digest, "row_cut_fraction": .005}
    policy.record(probe / "complete.json", {"source": "parent", "deadline": deadline, "count": 1})
    policy.record(probe / "tiers.json", [tier])
    receipt = {"source": "parent", "target": 100, "budget": .03, "risk_cap": .001, "sha256": digest,
               "label_smoothing": .1, "activation_residual": True, "initial_cut": {"noise_floor": 1e-8, "pos_n": 100}}
    policy.record(pack.with_suffix(".json"), receipt)
    settings = {"bounded_label_smoothing": .1}
    plan = policy.smoothed_allocation_plan(tmp_path, work, state, settings, deadline)
    assert plan["dose"] == dose and plan["risk_backfill_caps"] == [.0011, .00125]
    assert plan["smoothing"] == .1 and plan["smoothing_switch"] == switch
    alternative = probe / "tier_02.pt"
    alternative.write_bytes(b"lower energy")
    alternative_digest = hashlib.sha256(b"lower energy").hexdigest()
    wider = {**tier, "pack": str(alternative), "risk_cap": .0011, "activation_energy": .3, "sha256": alternative_digest}
    policy.record(probe / "complete.json", {"source": "parent", "deadline": deadline, "count": 2})
    policy.record(probe / "tiers.json", [tier, wider])
    policy.record(alternative.with_suffix(".json"), {**receipt, "risk_cap": .0011, "sha256": alternative_digest})
    plan = policy.smoothed_allocation_plan(tmp_path, work, state, settings, deadline)
    assert plan["dose"]["risk_cap"] == .0011 and plan["risk_backfill_caps"] == [.00125]
    policy.record(alternative.with_suffix(".json"), {**receipt, "risk_cap": .0011, "sha256": alternative_digest,
                                                    "label_smoothing": 0.})
    assert policy.smoothed_allocation_plan(tmp_path, work, state, settings, deadline) is None

    energy = probe / "tier_03.pt"
    energy.write_bytes(b"lower again")
    energy_digest = hashlib.sha256(b"lower again").hexdigest()
    lowest = {**wider, "pack": str(energy), "risk_cap": .00125, "activation_energy": .06, "sha256": energy_digest}
    settings.update(recovery_profile="early", training_lr=1.5e-5, extension_lr=7.5e-6)
    state.update(cycle=380, step=0)
    policy.record(probe / "complete.json", {"source": "parent", "deadline": deadline, "count": 3})
    policy.record(probe / "tiers.json", [tier, wider, lowest])
    for row in (wider, lowest):
        policy.record(Path(row["pack"]).with_suffix(".json"), {**receipt, "risk_cap": row["risk_cap"], "sha256": row["sha256"],
                      "initial_cut": {**receipt["initial_cut"], "activation_energy": row["activation_energy"],
                                      "pos_sum": row["signed_spend"], "row_cut_fraction": row["row_cut_fraction"]}})
    base = policy.smoothed_allocation_plan(tmp_path, work, state, settings, deadline)
    policy.record(work / policy.SMOOTHED_ALLOCATION_PLAN, base)
    assert policy.smoothed_energy_plan(tmp_path, work, state, settings, deadline) is None
    reason = "Smoothed allocation trial failed: matched holdout"
    policy.record(work / policy.SMOOTHED_ALLOCATION_RESULT, {"source": "parent", "dose": base["dose"], "reason": reason})
    phase = work / "bounded_smoothed_allocation"
    phase.mkdir()
    run = "fast_c381_deadline_bounded_smoothed_allocation"
    cuts = [{"step": i * 64, "pos_n": 100} for i in range(15)]
    returns = [{"step": c["step"] + 33, "restored": 30, "target": 30, "recent_cut_step": c["step"],
                "recent_gradient_steps": 33, "recent_restarted": 30, "recent_signed_benefit": .01} for c in cuts]
    arm = {"source": "parent", "run": run, "step": 2250, "checkpoint": "candidate", "net": 1050, "cuts": cuts,
           "defrosts": returns, "bounded_cut": {"sha256": base["pool_tier"]["sha256"]}}
    policy.record(phase / "arm.json", arm)
    recipe = {**settings, "recovery_smoothing_switch": switch}
    schedule, _ = policy.control_schedule(recipe, 0)
    pair = {"source": "parent", "checkpoint": "candidate", "passed": False, **schedule,
            "window": [{"step": s, "passed": False} for s in (1750, 2000, 2250)], "controls": [{"checkpoint": "control"}]}
    policy.record(work / f"{run}_pair.json", pair)
    monkeypatch.setattr(policy, "verified_control_end", lambda *a: 2250)
    retry = policy.smoothed_energy_plan(tmp_path, work, state, settings, deadline)
    assert retry["dose"] == {**dose, "risk_cap": .00125} and retry["risk_backfill_caps"] == []
    assert retry["pool_tier"] == lowest and retry["smoothing_switch"] == switch
    policy.record(work / "bounded_settings.json", settings)
    weekly = importlib.import_module("pruning_week")
    assert weekly.request_post_stop_split(tmp_path, settings, state, reason, deadline)
    assert policy.read(work / policy.SMOOTHED_ENERGY_PLAN) == retry
    policy.record(phase / "arm.json", {**arm, "net": 1028})
    assert policy.smoothed_energy_plan(tmp_path, work, state, settings, deadline) is None


def test_training_crop_trial_requires_same_checkpoint_speed_and_failed_full_dose_pair(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_381"
    profile = work / "bounded_training_crop_profile"
    profile.mkdir(parents=True)
    state, settings = {"checkpoint": "parent"}, {}
    deadline = time.time() + 36000
    dose = {"target": 100, "budget": .03, "risk_cap": .001}
    tail = {"source": "parent", "dose": dose, "cut_cadence": 15, "defrost_ratio": .3, "minimum_net": 1029,
            "risk_backfill_caps": [.0011, .00125], "source_run": "cut", "tail_end": 4000, "after_energy": True}
    policy.record(work / policy.LATE_PLAIN_TAIL_PLAN, tail)
    policy.record(work / policy.LATE_PLAIN_TAIL_RESULT, {"source": "parent", "reason": "Allocation tail failed matched holdout"})
    policy.record(work / "cut_tail_4000_pair.json", {"source": "parent", "passed": False, "first_control_per_step": True,
                  "window": [{"step": i, "passed": False} for i in (3500, 3750, 4000)]})
    monkeypatch.setattr(policy, "allocation_tail_plan", lambda *a, **k: tail)
    measurements = [{"train_size": 224, "images_per_second": 156, "seconds": 150.},
                    {"train_size": 160, "images_per_second": 220, "seconds": 180.}]
    receipt = {"source": "parent", "deadline": deadline, "profiles": measurements, "seconds": 330.}
    policy.record(profile / "complete.json", receipt)
    plan = policy.training_crop_plan(tmp_path, work, state, settings, deadline)
    assert plan["dose"] == dose and plan["train_img_size"] == 160
    assert plan["comparison_img_s"] == [156, 220]
    assert plan["risk_backfill_caps"] == [.0011, .00125] and plan["minimum_net"] == 1029
    measurements[1]["images_per_second"] = 170
    policy.record(profile / "complete.json", receipt)
    assert policy.training_crop_plan(tmp_path, work, state, settings, deadline) is None
    measurements[1]["images_per_second"] = 220
    policy.record(profile / "complete.json", {**receipt, "source": "other"})
    assert policy.training_crop_plan(tmp_path, work, state, settings, deadline) is None


def test_training_crop_compile_retry_reuses_one_untrained_frozen_opening(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_381"
    phase = work / "bounded_training_crop"
    frozen = phase / "original_risk"
    frozen.mkdir(parents=True)
    run = tmp_path / "fast_c381_deadline_bounded_training_crop"
    run.mkdir()
    state = {"cycle": 380, "checkpoint": "parent", "step": 0}
    dose = {"target": 100, "budget": .03, "risk_cap": .001}
    request = {"source": "parent", "dose": dose, "train_img_size": 160, "risk_backfill_caps": [.0011]}
    reason = "Training crop trial failed: Command returned non-zero exit status 1."
    failure = {"source": "parent", "reason": reason, "dose": dose}
    policy.record(work / policy.TRAINING_CROP_PLAN, request)
    policy.record(work / policy.TRAINING_CROP_RESULT, failure)
    policy.record(work / policy.TRAINING_CROP_COMPILE_EVIDENCE, {**failure, "compiler_error": "torch._inductor.exc.InductorError",
                  "frame": "tiling_utils.py", "run": run.name})
    monkeypatch.setattr(policy, "training_crop_plan", lambda *a: request)
    policy.record(run / "config.json", {"init": {"ckpt": "parent"}, "aug": {"train_img_size": 160, "img_size": 224}})
    policy.record(phase / "phase_clock.json", {"wall_start": time.time() - 150})
    pack = frozen / "calibration.pt"
    pack.write_bytes(b"first mask")
    digest = hashlib.sha256(b"first mask").hexdigest()
    initial = {"pos_n": 100}
    policy.record(pack.with_suffix(".json"), {**dose, "source": "parent", "train_img_size": 160, "sha256": digest, "initial_cut": initial})
    policy.record(phase / "selected_budget.json", {"source": "parent", "dose": dose, "pack_sha256": digest, "first_cut": initial})
    cuts = [{"step": 0, "kind": "prune", "pos_n": 100, "first_mask_sha256": digest}]
    log = run / "metrics.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in cuts))
    deadline = time.time() + 36000
    retry = policy.training_crop_retry_plan(tmp_path, work, state, {}, deadline)
    assert retry["pool_tier"]["pack"] == str(pack) and retry["dose"] == dose
    assert retry["calibration_seconds"] == pytest.approx(150, abs=1)
    policy.record(work / "bounded_settings.json", {})
    weekly = importlib.import_module("pruning_week")
    assert weekly.request_post_stop_split(tmp_path, {}, state, reason, deadline)
    assert policy.read(work / policy.TRAINING_CROP_RETRY_PLAN) == retry
    log.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, {"step": 50, "kind": "train"}]))
    assert policy.training_crop_retry_plan(tmp_path, work, state, {}, deadline) is None


def test_training_crop_carry_retry_requires_a_proven_complete_prefix(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_381"
    run = tmp_path / "fast_c381_deadline_bounded_training_crop_static"
    run.mkdir()
    alternate = work / "bounded_training_crop/expanded_risk"
    alternate.mkdir(parents=True)
    state = {"cycle": 380, "checkpoint": "parent", "step": 0}
    dose = {"target": 100, "budget": .03, "risk_cap": .001}
    prior = {"source": "parent", "dose": dose, "cut_cadence": 15, "defrost_ratio": .3, "minimum_net": 1029,
             "train_img_size": 160, "risk_backfill_caps": [.0011, .00125], "pool_tier": {"pack": "opening"},
             "calibration_seconds": 150.}
    policy.record(work / policy.TRAINING_CROP_RETRY_PLAN, prior)
    reason = "Static training crop trial failed: Bounded cut cannot reach its frozen net minimum"
    policy.record(work / policy.TRAINING_CROP_RETRY_RESULT, {"source": "parent", "reason": reason, "dose": dose})
    monkeypatch.setattr(policy, "training_crop_retry_plan", lambda *a: prior)
    policy.record(run / "config.json", {"init": {"ckpt": "parent"}, "aug": {"train_img_size": 160},
                  "prune": {"bounded_pack": "opening", "bounded_digest": "original"}})
    initial = {"pos_n": 100, "pos_sum": .014, "pos_min_target_spend": .01, "row_cut_fraction": .005}
    policy.record(alternate / "calibration.json", {**dose, "source": "parent", "risk_cap": .00125, "train_img_size": 160,
                  "label_smoothing": 0., "initial_cut": initial})
    cuts = [{"kind": "prune", "step": i * 64, "pos_n": n, "pos_sum": .029, "pos_min_target_spend": minimum,
             "budget_pos": .03, "risk_cap": .00125} for i, (n, minimum) in enumerate(((100, .024), (81, .039), (86, .043)))]
    cuts[0].update(risk_cap=dose["risk_cap"], first_mask_sha256="original")
    log = run / "metrics.jsonl"
    stop = {"kind": "bounded_net_shortfall", "step": 128, "maximum_net": 1027, "minimum_net": 1029}
    log.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, stop]))
    deadline = time.time() + 36000
    plan = policy.training_crop_carry_plan(tmp_path, work, state, {"signed_spend_margin": .004}, deadline)
    assert plan["dose"] == {**dose, "budget": .04, "risk_cap": .00125}
    assert plan["risk_backfill_caps"] == [] and plan["minimum_net"] == 1029
    assert "pool_tier" not in plan and "calibration_seconds" not in plan
    cuts[-1]["pos_min_target_spend"] = .055
    log.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, stop]))
    assert policy.training_crop_carry_plan(tmp_path, work, state, {"signed_spend_margin": .004}, deadline) is None


def test_training_crop_can_use_the_full_signed_ceiling_when_the_replay_fits_the_net_floor(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_381"
    run = tmp_path / "fast_c381_deadline_bounded_training_crop_carry"
    run.mkdir()
    work.mkdir()
    state = {"cycle": 380, "checkpoint": "parent", "step": 0}
    dose = {"target": 100, "budget": .04, "risk_cap": .00125}
    prior = {"source": "parent", "dose": dose, "cut_cadence": 15, "defrost_ratio": .3, "minimum_net": 1029,
             "train_img_size": 160, "risk_backfill_caps": []}
    policy.record(work / policy.TRAINING_CROP_CARRY_PLAN, prior)
    reason = "Training crop carry trial failed: Bounded cut cannot reach its frozen net minimum"
    policy.record(work / policy.TRAINING_CROP_CARRY_RESULT, {"source": "parent", "reason": reason, "dose": dose})
    monkeypatch.setattr(policy, "training_crop_carry_plan", lambda *a: prior)
    policy.record(run / "config.json", {"init": {"ckpt": "parent"}, "aug": {"train_img_size": 160},
                  "prune": {"bounded_digest": "current", "budget_pos": .04, "bounded_risk_cap": .00125}})
    cuts = [{"kind": "prune", "step": 64 * i, "pos_n": n, "pos_min_target_spend": low, "risk_cap": .00125,
             "budget_pos": .04} for i, (n, low) in enumerate(((100, .014), (82, .045), (85, .055), (88, .049)))]
    cuts[0]["first_mask_sha256"] = "current"
    stop = {"kind": "bounded_net_shortfall", "step": 192, "maximum_net": 1018, "minimum_net": 1029}
    log = run / "metrics.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, stop]))
    deadline = time.time() + 36000
    plan = policy.training_crop_ceiling_plan(tmp_path, work, state, {}, deadline)
    assert plan["dose"] == {**dose, "budget": .05}
    assert plan["observed_prefix_net_bound"] == 1039
    cuts[-1]["pos_min_target_spend"] = .051
    log.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, stop]))
    assert policy.training_crop_ceiling_plan(tmp_path, work, state, {}, deadline) is None


def test_early_signed_shortfalls_retime_the_larger_schedule_at_full_resolution(policy, tmp_path):
    root = tmp_path
    work = root / "cycle_382"
    run = root / "fast_c382_deadline_bounded_pace_longer_cadence_curvature"
    work.mkdir()
    run.mkdir()
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    anchor, parent = 1010750, "accepted"
    state = {"cycle": 381, "step": anchor, "checkpoint": parent,
             "deadline_policy": {"dose": dose, "comparison_complete": True, "repair_recent_defrost": True,
                                 "bounded_train_img_size": 160, "defrost_ratio": .30}}
    trial = {"minimum_net": 3235176, "minimum_arm_rate": 2.2e6, "same_dose_cadence": True}
    policy.record(work / "bounded_plan.json", {"source": parent, "dose": dose, "pace_trial": trial, "cut_cadence": 36,
                                              "pace_before": {"required": 5.0e6}})
    policy.record(work / "bounded_pace_trial.json", {"source": parent, "dose": dose, "cut_cadence": 36, "passed": False,
                                                     "reason": "Bounded cut cannot reach its frozen net minimum"})
    policy.record(run / "config.json", {"init": {"ckpt": parent}, "aug": {"train_img_size": 160, "img_size": 224},
                                      "prune": {"budget_pos": .05, "bounded_digest": "opening"},
                                      "train": {"full_resolution_after": anchor + 250}})
    observed = [(131000, .028), (96619, .098), (94973, .101), (102242, .085)]
    cuts = [{"kind": "prune", "step": anchor + i * 40, "pos_n": n, "risk_cap": dose["risk_cap"], "budget_pos": .05,
             "pos_min_target_spend": minimum} for i, (n, minimum) in enumerate(observed)]
    cuts[0]["first_mask_sha256"] = "opening"
    bad = {"kind": "bounded_net_shortfall", "step": anchor + 120, "maximum_net": 3231783, "minimum_net": 3235176}
    metrics = run / "metrics.jsonl"
    metrics.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, bad]))
    settings = {"pruning_calibration_config": "moving config"}
    deadline = time.time() + 36000
    retimed = policy.long_window_plan(root, work, state, settings, deadline)
    assert retimed["dose"] == dose and retimed["cut_cadence"] == 35
    assert retimed["minimum_net"] == 3145310 and retimed["minimum_arm_rate"] == 3.75e6
    assert retimed["train_img_size"] == 224 and policy.BOUNDED_SCHEDULE[35][:2] == (64, 33)
    bad["maximum_net"] += 1
    metrics.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, bad]))
    assert policy.long_window_plan(root, work, state, settings, deadline) is None


def test_long_window_saves_completed_mask_when_qualification_runs_out_of_time(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_382"
    phase = work / "bounded_long_window"
    phase.mkdir(parents=True)
    state = {"cycle": 381, "checkpoint": "accepted"}
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    original = {"dose": dose, "minimum_net": 3145310, "cut_cadence": 35, "minimum_arm_rate": 3.8e6}
    name = "fast_c382_deadline_bounded_long_window"
    checkpoint = root / name / "ckpt" / "step_01014000"
    arm = {"source": "accepted", "run": name, "checkpoint": str(checkpoint), "step": 1014000, "net": 3209500,
           "finished_at": 3200, "cuts": [{"pos_n": dose["target"]}] * 35}
    policy.record(work / policy.LONG_WINDOW_PLAN, original)
    policy.record(phase / "arm.json", arm)
    policy.record(phase / "phase_clock.json", {"wall_start": 1000})
    result = {"source": "accepted", "dose": dose, "reason": "Longer gradient-window trial failed: Comparison time allowance exhausted"}
    policy.record(work / policy.LONG_WINDOW_RESULT, result)
    monkeypatch.setattr(policy, "long_window_plan", lambda *a: original)
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: checkpoint)
    settings = {"max_loss": .69, "min_top1": .835}
    deadline = time.time() + 36000
    saved = policy.long_window_endpoint_plan(root, work, state, settings, deadline)
    assert saved["saved_endpoint"] == str(checkpoint) and saved["saved_candidate_rate"] == pytest.approx(3209500 * 3600 / 2200)
    policy.record(work / policy.LONG_WINDOW_RESULT, {**result, "reason": "Longer gradient-window trial failed: matched holdout"})
    assert policy.long_window_endpoint_plan(root, work, state, settings, deadline) is None


def test_long_window_reuses_all_cuts_after_a_close_absolute_miss(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_382"
    phase = work / "bounded_long_window"
    phase.mkdir(parents=True)
    state = {"cycle": 381, "checkpoint": "accepted", "step": 1010750, "live_weights": 124674930}
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    original = {"dose": dose, "minimum_net": 3145310, "cut_cadence": 35, "minimum_arm_rate": 3.8e6, "defrost_ratio": .30}
    run = "fast_c382_deadline_bounded_long_window"
    step = state["step"] + 3250
    checkpoint = root / run / "ckpt" / f"step_{step:08d}"
    checkpoint.mkdir(parents=True)
    meta = checkpoint / "meta.json"
    meta.touch()
    arm = {"source": "accepted", "run": run, "checkpoint": None, "step": step, "reason": "integrated_plateau",
           "cuts": [{"pos_n": 131000}] * 35, "defrosts": [{"restored": 39300}] * 35}
    policy.record(work / policy.LONG_WINDOW_PLAN, original)
    policy.record(phase / "arm.json", arm)
    policy.record(phase / "phase_clock.json", {"wall_start": meta.stat().st_mtime - 2200})
    policy.record(work / policy.LONG_WINDOW_RESULT, {"source": "accepted", "dose": dose,
                  "reason": "Longer gradient-window trial failed: full-count recovery or throughput"})
    monkeypatch.setattr(policy, "long_window_plan", lambda *a: original)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: checkpoint)
    total = 295889472
    monkeypatch.setattr(policy, "compression", lambda *a: total / (state["live_weights"] - 3209500))
    metrics = {point: {"top1": rate, "loss": .637}
               for point, rate in ((step - 500, .834), (step - 250, .8338), (step, .8345))}
    monkeypatch.setattr(policy, "holdout", lambda *a: metrics)
    settings = {"max_loss": .69, "min_top1": .835, "prunable_weights": total}
    deadline = time.time() + 36000
    plan = policy.long_window_recovery_plan(root, work, state, settings, deadline)
    assert plan["endpoint"] == str(checkpoint) and plan["tail_end"] == step + 750
    assert plan["candidate_seconds"] == pytest.approx(2200.)
    arm["defrosts"].pop()
    policy.record(phase / "arm.json", arm)
    assert policy.long_window_recovery_plan(root, work, state, settings, deadline) is None


def test_long_window_average_charges_saved_recovery_and_requires_its_mask(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_382"
    phase = work / "bounded_long_window"
    phase.mkdir(parents=True)
    cut_run = "fast_c382_deadline_bounded_long_window"
    step = 1014500
    endpoint = root / f"{cut_run}_tail_{step}" / "ckpt" / f"step_{step:08d}"
    endpoint.mkdir(parents=True)
    meta = endpoint / "meta.json"
    meta.touch()
    state = {"checkpoint": "accepted", "live_weights": 124674930,
             "deadline_policy": {"post_stop_split": {"candidate_rate": 2.0e6}}}
    original = {"endpoint": "saved_cut", "tail_end": step, "cut_run": cut_run, "candidate_seconds": 2134.,
                "minimum_net": 3145310, "minimum_arm_rate": 3.8e6}
    policy.record(work / policy.LONG_WINDOW_RECOVERY_PLAN, original)
    policy.record(work / policy.LONG_WINDOW_RECOVERY_RESULT,
                  {"source": "accepted", "reason": policy.TRAINING_CROP_STAGED_TAIL_MISS})
    policy.record(phase / "recovery_clock.json", {"wall_start": meta.stat().st_mtime - 530})
    total = 295889472
    settings = {"max_loss": .69, "min_top1": .835, "prunable_weights": total}
    deadline = time.time() + 36000
    monkeypatch.setattr(policy, "long_window_recovery_plan", lambda *a: original)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: endpoint)
    monkeypatch.setattr(policy, "compression", lambda *a: total / (state["live_weights"] - 3209500))
    monkeypatch.setattr(policy, "holdout", lambda *a: {step: {"top1": .8325, "loss": .637}})
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda before, after: (before, after) == (Path("saved_cut"), endpoint))
    plan = policy.long_window_average_plan(root, work, state, settings, deadline)
    assert plan["endpoint"] == str(endpoint) and plan["tail_start"] == step and plan["tail_end"] == step + 750
    assert plan["candidate_seconds"] == pytest.approx(2664.) and plan["minimum_arm_rate"] == pytest.approx(3.61e6)
    assert plan["recovery_weight_average_every"] == 250 and plan["minimum_net"] == original["minimum_net"]
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: False)
    assert policy.long_window_average_plan(root, work, state, settings, deadline) is None


def test_saved_average_can_finish_quality_comparison_without_relaunching(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_382"
    work.mkdir()
    request = {"cut_run": "long_window", "tail_end": 1015250}
    run = root / "long_window_averaged_tail_1015250"
    endpoint = run / "ckpt/step_01015250"
    endpoint.mkdir(parents=True)
    (endpoint / "meta.json").touch()
    state = {"checkpoint": "accepted"}
    settings = {"max_loss": .69, "min_top1": .835}
    result = work / policy.LONG_WINDOW_AVERAGE_RESULT
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: endpoint)
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    policy.record(result, {"source": "different_parent", "reason": policy.LONG_WINDOW_RATE_OR_PAIR_MISS})
    assert not policy.saved_long_window_average(root, work, state, settings, request)
    policy.record(result, {"source": "accepted", "reason": policy.LONG_WINDOW_RATE_OR_PAIR_MISS})
    assert policy.saved_long_window_average(root, work, state, settings, request)
    pair = work / f"{run.name}_pair.json"
    policy.record(pair, {"passed": False})
    assert not policy.saved_long_window_average(root, work, state, settings, request)
    policy.record(pair, {"passed": True})
    assert policy.saved_long_window_average(root, work, state, settings, request)


def test_averaged_window_keeps_cut_dose_and_verified_opening_after_larger_quality_miss(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_382"
    phase = work / "bounded_long_window"
    phase.mkdir(parents=True)
    pack = phase / "calibration.pt"
    pack.touch()
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    cut = {"pack": str(pack), "risk_cap": dose["risk_cap"], "sha256": "calibrated"}
    policy.record(phase / "arm.json", {"bounded_cut": cut})
    failure = work / policy.LONG_WINDOW_AVERAGE_RESULT
    policy.record(failure, {"source": "accepted", "reason": policy.TRAINING_CROP_STAGED_TAIL_MISS})
    wider = {"cut_run": "long_window", "tail_end": 1015250, "cut_cadence": 35, "endpoint": "fixed_mask",
             "train_img_size": 224, "defrost_ratio": .3, "dose": dose, "minimum_arm_rate": 3.6e6}
    state = {"checkpoint": "accepted", "deadline_policy": {"post_stop_split": {"candidate_rate": 2.0e6}}}
    settings = {"max_loss": .69, "min_top1": .835}
    monkeypatch.setattr(policy, "long_window_average_plan", lambda *a: wider)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: root / "averaged_endpoint")
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda before, after: before == Path("fixed_mask"))
    monkeypatch.setattr(policy, "acceptable", lambda *a: False)
    plan = policy.averaged_window_plan(root, work, state, settings, 99999)
    assert plan["dose"] == dose and plan["pool_tier"] == cut and plan["defrost_ratio"] == .3
    assert plan["cut_cadence"] == 31 and plan["minimum_net"] == 2785846 and plan["in_process_averaging"]
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    assert policy.averaged_window_plan(root, work, state, settings, 99999) is None


def test_averaged_window_tail_only_replaces_the_failing_holdouts(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_382"
    phase = work / "bounded_averaged_window"
    phase.mkdir(parents=True)
    step = 1013750
    run = root / "fast_c382_deadline_bounded_averaged_window"
    checkpoint = run / f"ckpt/step_{step:08d}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "meta.json").touch()
    points = [step - 500, step - 250, step]
    (run / "metrics.jsonl").write_text("".join(json.dumps({"kind": "recovery_weight_average", "step": point}) + "\n"
                                                 for point in points))
    original = {"dose": {"target": 131000}}
    policy.record(work / policy.AVERAGED_WINDOW_PLAN, original)
    arm = {"step": step, "checkpoint": None, "reason": "integrated_plateau"}
    policy.record(phase / "arm.json", arm)
    failure = {"source": "accepted", "dose": original["dose"]}
    result = work / policy.AVERAGED_WINDOW_RESULT
    policy.record(result, {**failure, "reason": "Averaged 64-update-window trial failed: full-count recovery or throughput"})
    state, settings = {"cycle": 381, "checkpoint": "accepted"}, {"max_loss": .69, "min_top1": .835}
    metrics = {point: {"top1": top1, "loss": .632} for point, top1 in zip(points, [.8342, .8351, .836], strict=True)}
    monkeypatch.setattr(policy, "averaged_window_plan", lambda *a: original)
    monkeypatch.setattr(policy, "verified_window_checkpoint", lambda *a: (checkpoint, 1900.))
    monkeypatch.setattr(policy, "holdout", lambda *a: metrics)
    monkeypatch.setattr(policy, "acceptable", lambda run, at, loss, top1: policy.recovery_window_passes(metrics, at, loss, top1))
    tail = policy.averaged_window_tail_plan(root, work, state, settings, 99999)
    assert tail["tail_start"] == step and tail["tail_end"] == step + 250 and tail["candidate_seconds"] == 1900.
    assert tail["endpoint"] == str(checkpoint) and tail["recovery_weight_average_every"] == 250 and tail["fixed_tail_lr"] == 1e-5
    for point, top1 in zip(points, [.8344, .8345, .8343], strict=True):
        metrics[point]["top1"] = top1
    assert policy.averaged_window_tail_plan(root, work, state, settings, 99999)["tail_end"] == step + 750
    metrics[points[0]]["top1"] = .8319
    assert policy.averaged_window_tail_plan(root, work, state, settings, 99999) is None
    for point in points:
        metrics[point]["top1"] = .8353
    policy.record(phase / "arm.json", {**arm, "checkpoint": str(checkpoint)})
    policy.record(result, {**failure, "reason": "Averaged 64-update-window trial failed: matched holdout"})
    window = [{"step": point, "ce_gap": .004, "top1_gap": 0., "passed": True} for point in points]
    window[1].update(ce_gap=.0056, passed=False)
    pair = {"source": "accepted", "checkpoint": str(checkpoint), "passed": False, "window": window}
    policy.record(work / f"{run.name}_pair.json", pair)
    tail = policy.averaged_window_tail_plan(root, work, state, settings, 99999)
    assert tail["tail_end"] == step + 500
    window[1]["ce_gap"] = .0066
    policy.record(work / f"{run.name}_pair.json", pair)
    assert policy.averaged_window_tail_plan(root, work, state, settings, 99999) is None


@pytest.mark.parametrize("rolling", [False, True])
def test_averaged_saved_tail_uses_candidate_lr_and_keeps_reference_schedule(policy, tmp_path, monkeypatch, rolling):
    state = {"step": 1010750, "live_weights": 124674930}
    start, end = 1013750, 1014500
    checkpoint = tmp_path / "saved" / f"ckpt/step_{start:08d}"
    endpoint = tmp_path / "finished" / f"ckpt/step_{end:08d}"
    recipe = {"recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
              "min_top1": .835, "max_loss": .69, "prunable_weights": 295889472,
              "recovery_weight_average_every": 250, "fixed_tail_lr": 1e-5, "skip_fixed_mask_collection": True}

    def train(name, root, source, selection, step, steps, *, lr, training_options, **kwargs):
        assert (source, selection, step, steps, lr) == (checkpoint, None, start, 1000 if rolling else 750, 1e-5)
        assert training_options["step_lr"] is None and training_options["recovery_weight_average_every"] == 250
        assert training_options["skip_fixed_mask_collection"] is True
        assert training_options["gate"].stop_infeasible == rolling
        return endpoint

    monkeypatch.setattr(policy, "train", train)
    monkeypatch.setattr(policy, "holdout", lambda *a: {})
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: endpoint)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda before, after: (before, after) == (checkpoint, endpoint))
    monkeypatch.setattr(policy, "compression", lambda *a: 295889472 / 121832230)
    monkeypatch.setattr(policy, "terminal_recovery", lambda *a: {"status": "passed", "offset": 1000})
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    trial = {"checkpoint": str(checkpoint), "step": start, "run": "original", "recovery": {}}
    if rolling:
        trial["minimum_end"] = end
    arm = policy.continue_saved_split(tmp_path, state, recipe, None, trial, end + 250 if rolling else end, 2785846, lambda: 1000.)
    assert arm["net"] == 2842700 and arm["step"] == end
    schedule, _ = policy.control_schedule(recipe, state["step"])
    assert schedule["control_schedule"]["switch"][1] == 7.5e-6


def test_averaged_tail_allows_one_rolling_window_for_materially_improved_checkpoint(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_382"
    phase = work / "bounded_averaged_window"
    phase.mkdir(parents=True)
    start, step = 1013750, 1014500
    run = root / f"first_tail_{step}"
    checkpoint = run / f"ckpt/step_{step:08d}"
    checkpoint.mkdir(parents=True)
    meta = checkpoint / "meta.json"
    meta.touch()
    original = {"cut_run": "first", "tail_start": start, "tail_end": step, "endpoint": str(root / "original/ckpt/start"),
                "candidate_seconds": 1897., "minimum_net": 2785846, "minimum_arm_rate": 3.2e6}
    policy.record(work / policy.AVERAGED_WINDOW_TAIL_PLAN, original)
    policy.record(work / policy.AVERAGED_WINDOW_TAIL_RESULT, {"source": "accepted", "reason": policy.TRAINING_CROP_STAGED_TAIL_MISS})
    policy.record(phase / "averaging_clock.json", {"wall_start": meta.stat().st_mtime - 550})
    metrics = {step - 500: {"top1": .8354, "loss": .6275}, step - 250: {"top1": .8347, "loss": .6271},
               step: {"top1": .8364, "loss": .62517}}
    state = {"checkpoint": "accepted", "live_weights": 124674930}
    settings = {"min_top1": .835, "prunable_weights": 295889472}
    monkeypatch.setattr(policy, "averaged_window_tail_plan", lambda *a: original)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: checkpoint)
    monkeypatch.setattr(policy, "holdout", lambda path: metrics if path == run else {start: {"loss": .63065}})
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: True)
    monkeypatch.setattr(policy, "compression", lambda *a: 295889472 / 121832230)
    plan = policy.averaged_window_settle_plan(root, work, state, settings, 99999)
    assert plan["minimum_end"] == step + 500 and plan["tail_end"] == step + 1000 and plan["candidate_seconds"] == pytest.approx(2447.)
    metrics[step]["loss"] = .629
    assert policy.averaged_window_settle_plan(root, work, state, settings, 99999) is None


def test_staged_crop_reuses_a_verified_opening_after_the_ceiling_arm_stops(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_381"
    phase = work / "bounded_training_crop_ceiling"
    phase.mkdir(parents=True)
    run = root / "fast_c381_deadline_bounded_training_crop_ceiling"
    run.mkdir()
    anchor, source = 1007500, "parent"
    state = {"cycle": 380, "checkpoint": source, "step": anchor}
    dose = {"target": 131000, "budget": .05, "risk_cap": .00125}
    prior = {"source": source, "dose": dose, "cut_cadence": 15, "train_img_size": 160}
    monkeypatch.setattr(policy, "training_crop_ceiling_plan", lambda *a: prior)
    policy.record(work / policy.TRAINING_CROP_CEILING_PLAN, prior)
    reason = "Training crop ceiling trial failed: full-count recovery or throughput"
    policy.record(work / policy.TRAINING_CROP_CEILING_RESULT, {"source": source, "reason": reason, "dose": dose})
    first, digest = {"pos_n": dose["target"]}, "verified"
    pack = phase / "calibration.pt"
    pack.touch()
    policy.record(pack.with_suffix(".json"), {**dose, "source": source, "train_img_size": 160, "label_smoothing": 0.,
                                              "initial_cut": first, "sha256": digest})
    policy.record(phase / "selected_budget.json", {"source": source, "dose": dose, "first_cut": first, "pack_sha256": digest})
    policy.record(phase / "phase_clock.json", {"occupied_seconds": 1000})
    policy.record(phase / "clock.json", {"occupied_seconds": 1121})
    policy.record(run / "config.json", {"init": {"ckpt": source}, "aug": {"img_size": 224, "train_img_size": 160},
                                       "prune": {"bounded_digest": digest}, "train": {}})
    cuts = [{"kind": "prune", "step": step, "pos_n": dose["target"]} for step in range(anchor, anchor + 500, 64)]
    cuts[0]["first_mask_sha256"] = digest
    holdouts = [{"kind": "holdout", "step": anchor + step} for step in (250, 500)]
    log = run / "metrics.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, *holdouts]))
    deadline = time.time() + 36000
    plan = policy.training_crop_staged_plan(root, work, state, {}, deadline)
    assert plan["recovery_full_resolution_offset"] == 500
    assert plan["pool_tier"] == {"pack": str(pack)} and plan["calibration_seconds"] == 121
    assert plan["dose"] == dose and plan["train_img_size"] == 160
    cuts[-1]["pos_n"] -= 725
    log.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, *holdouts]))
    assert policy.training_crop_staged_plan(root, work, state, {}, deadline) == plan
    cuts[-1]["pos_n"] -= 11000
    log.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, *holdouts]))
    assert policy.training_crop_staged_plan(root, work, state, {}, deadline)["recovery_full_resolution_offset"] == 250
    cuts[2]["pos_n"] -= 7000
    log.write_text("".join(json.dumps(row) + "\n" for row in [*cuts, *holdouts]))
    assert policy.training_crop_staged_plan(root, work, state, {}, deadline) is None


def test_staged_crop_can_pair_a_complete_slow_endpoint_without_recutting(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_381"
    phase = work / "bounded_training_crop_staged"
    phase.mkdir(parents=True)
    run = "fast_c381_deadline_bounded_training_crop_staged"
    end = 1010000
    checkpoint = root / run / "ckpt" / f"step_{end:08d}"
    state = {"cycle": 380, "checkpoint": "parent", "step": 1007500,
             "deadline_policy": {"post_stop_split": {"candidate_rate": 3.2e6}}}
    dose = {"budget": .05, "risk_cap": .00125, "target": 131000}
    staged = {"source": "parent", "dose": dose, "minimum_net": 1347990, "cut_cadence": 15,
              "calibration_seconds": 130, "recovery_full_resolution_offset": 250}
    reason = "Staged training crop trial failed: full-count recovery or throughput"
    policy.record(work / policy.TRAINING_CROP_STAGED_PLAN, staged)
    policy.record(work / policy.TRAINING_CROP_STAGED_RESULT, {"source": "parent", "reason": reason, "dose": dose})
    policy.record(phase / "phase_clock.json", {"wall_start": 1000})
    arm = {"source": "parent", "run": run, "checkpoint": str(checkpoint), "step": end, "net": 1375500,
           "finished_at": 2500, "recovery_full_resolution_offset": 250,
           "cuts": [{"pos_n": dose["target"]}] * staged["cut_cadence"]}
    policy.record(phase / "arm.json", arm)
    monkeypatch.setattr(policy, "training_crop_staged_plan", lambda *a: staged)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: checkpoint)
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    settings = {"max_loss": .69, "min_top1": .835}
    deadline = time.time() + 36000
    saved = policy.training_crop_staged_endpoint_plan(root, work, state, settings, deadline)
    assert saved["saved_endpoint"] == str(checkpoint)
    assert saved["saved_candidate_rate"] == pytest.approx(1375500 * 3600 / 1630)
    policy.record(phase / "arm.json", {**arm, "net": staged["minimum_net"] - 1})
    assert policy.training_crop_staged_endpoint_plan(root, work, state, settings, deadline) is None


def test_staged_crop_average_requires_the_exact_saved_fixed_mask_and_a_close_absolute_miss(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_381"
    phase = work / "bounded_training_crop_average_source"
    step = 1010250
    average = phase / "ckpt" / f"step_{step:08d}"
    later_run = root / f"candidate_tail_{step}"
    later = later_run / "ckpt" / f"step_{step:08d}"
    for path in (later, average):
        path.mkdir(parents=True)
        (path / "model.pt").touch()
    (later / "halt.pt").touch()
    os.link(later / "halt.pt", average / "halt.pt")
    meta = later / "meta.json"
    meta.touch()
    state = {"checkpoint": "parent", "live_weights": 126050430}
    prior = {"endpoint": "previous candidate", "source_run": "candidate", "tail_end": step,
             "candidate_seconds": 1600., "staged_crop": True}
    policy.record(work / policy.TRAINING_CROP_STAGED_TAIL_PLAN, prior)
    policy.record(work / policy.TRAINING_CROP_STAGED_TAIL_RESULT,
                  {"source": "parent", "reason": policy.TRAINING_CROP_STAGED_TAIL_MISS})
    (work / "bounded_training_crop_staged").mkdir()
    policy.record(work / "bounded_training_crop_staged/arm.json", {"net": 1375500})
    policy.record(work / "bounded_training_crop_staged_tail_clock.json", {"wall_start": meta.stat().st_mtime - 250.})
    policy.record(phase / "average.json", {"accepted_parent": "parent", "earlier": "previous candidate",
                                          "later": str(later), "checkpoint": str(average), "step": step,
                                          "live_weights": 124674930, "weights": [.5, .5], "setup_seconds": 20.})
    monkeypatch.setattr(policy, "allocation_tail_plan", lambda *a, **k: prior)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, s: run / "ckpt" / f"step_{s:08d}")
    metric = {"top1": .8349, "loss": .6242}
    monkeypatch.setattr(policy, "holdout", lambda *a: {step: metric})
    settings = {"max_loss": .69, "min_top1": .835}
    deadline = time.time() + 36000
    plan = policy.training_crop_average_plan(root, work, state, settings, deadline)
    assert (plan["average"], plan["average_start"], plan["average_end"]) == (str(average), step, step + 500)
    assert plan["candidate_seconds"] == pytest.approx(1870.)
    metric["top1"] = .831
    assert policy.training_crop_average_plan(root, work, state, settings, deadline) is None


def test_precise_recovery_check_keeps_both_quality_limits_and_earlier_pairs(policy):
    pair = {"passed": False, "window": [
        {"step": 250, "ce_gap": .0045, "top1_gap": -.001, "passed": True},
        {"step": 500, "ce_gap": .0032, "top1_gap": -.002, "passed": True},
        {"step": 750, "ce_gap": .005013, "top1_gap": -.001, "passed": False},
    ]}
    duplicate = [.617717, .617744]
    audit = {"precision": "deterministic_fp32", "duplicate_control_ce": duplicate, "original_gap": .005013,
             "passed": True, "candidate": {"n": 10000, "loss": .6228, "top1": .8363},
             "control": {"n": 10000, "loss": .6182, "top1": .8388}}
    window = policy.numeric_recovery_window(pair, audit, duplicate, .69, .835)
    assert window[:2] == pair["window"][:2]
    assert window[-1] == {"step": 750, "ce_gap": pytest.approx(.0046), "top1_gap": pytest.approx(-.0025), "passed": True}
    audit["candidate"]["loss"] = .6234
    assert policy.numeric_recovery_window(pair, audit, duplicate, .69, .835) is None
    audit["candidate"].update(loss=.6228, top1=.8349)
    assert policy.numeric_recovery_window(pair, audit, duplicate, .69, .835) is None
    audit["candidate"]["top1"] = .8363
    pair["window"][-1]["ce_gap"] = audit["original_gap"] = .00504
    assert policy.numeric_recovery_window(pair, audit, duplicate, .69, .835) is None


def test_row_affine_recovery_uses_the_complete_full_dose_and_the_matching_control(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    phase = work / "bounded_row_capped_split_curvature"
    phase.mkdir(parents=True)
    parent, anchor = str(root / "parent/ckpt/step_01002750"), str(root / "anchor/ckpt/step_01005250")
    run = "fast_c380_deadline_bounded_row_capped_split_curvature"
    cut = str(root / run / "ckpt/step_01007500")
    reference = str(root / "control/ckpt/step_01007750")
    now = time.time()
    deadline = now + 33 * 3600
    state = {"checkpoint": parent, "cycle": 379, "live_weights": 127425930}
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": 2.5607192583265714e-5}
    request = {"source": parent, "cycle": 380, "deadline": deadline, "dose": dose, "cut_cadence": 15,
               "anchor_checkpoint": anchor, "anchor_step": 1005250, "control_end": 1007500,
               "minimum_net": 1375500, "row_cut_fraction": .005, "reference_checkpoint": reference,
               "recovery_smoothing_switch": {"offset": 1000, "value": 0.}, "bounded_label_smoothing": .1,
               "failed_head": "Early classifier-only recovery failed: matched holdout", "defrost_ratio": .3}
    policy.record(work / policy.ROW_CAPPED_SPLIT_PLAN, request)
    reason = "Row-capped split failed: absolute holdout"
    policy.record(work / policy.ROW_CAPPED_SPLIT_RESULT, {"source": parent, "reason": reason})
    policy.record(work / "bounded_settings.json", {"extension_lr": 7.5e-6, "prunable_weights": 295889472,
                                                  "max_loss": .69, "min_top1": .835})
    arm = {"source": anchor, "run": run, "step": 1007500, "checkpoint": None, "reason": "integrated_trend_stop",
           "budget_per_cut": dose["budget"], "target": dose["target"], "defrost_ratio": .3,
           "bounded_cut": {"sha256": "fresh", "row_cut_fraction": .005, "risk_cap": dose["risk_cap"], "budget_carry": True},
           "cuts": [{"step": 1005250 + i * 64, "pos_n": 131000, "row_cut_fraction": .005} for i in range(15)]}
    policy.record(phase / "arm.json", arm)
    policy.record(phase / "calibration.json", {"source": anchor, "sha256": "fresh", "row_cut_fraction": .005})
    monkeypatch.setattr(policy, "row_capped_split_plan", lambda *a, **k: request)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, step: run / "ckpt" / f"step_{step:08d}")
    monkeypatch.setattr(policy, "compression", lambda *a: 295889472 / (127425930 - 1375500))
    monkeypatch.setattr(policy, "carried_cuts_fit_budget", lambda *a, **k: True)
    monkeypatch.setattr(policy, "verified_control_end", lambda *a: 1007750)
    monkeypatch.setattr(policy, "control_schedule", lambda *a: ({}, ""))
    policy.record(work / "bounded_controls.json", [{"end": 1007750, "checkpoint": reference}])
    scores = {step: {"loss": .625, "top1": .834} for step in (1007000, 1007250, 1007500)}
    monkeypatch.setattr(policy, "holdout", lambda *a: scores)
    plan = policy.row_affine_recovery_plan(root, work, state, deadline, reason, now=now)
    assert plan["candidate"] == cut and plan["control"] == reference
    assert (plan["start"], plan["control_start"], plan["end"], plan["minimum_net"]) == (1007500, 1007750, 1008500, 1375500)
    assert (plan["smoothing"], plan["bridge_lr"], plan["learning_rate"]) == (0., 7.5e-6, 3e-5)
    arm["cuts"][-1]["pos_n"] -= 1
    policy.record(phase / "arm.json", arm)
    assert policy.row_affine_recovery_plan(root, work, state, deadline, reason, now=now) is None


def test_full_model_recovery_keeps_the_verified_mask_and_joins_the_control_clock(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    phase = work / "bounded_row_maximum_panel_split_curvature"
    phase.mkdir(parents=True)
    state = {"cycle": 379, "checkpoint": "accepted"}
    reason = "Maximum training panel agreement failed: matched holdout"
    run = root / "fast_c380_deadline_bounded_row_maximum_panel_split_curvature"
    control = root / "control/ckpt/step_01007750"
    base = {"cycle": 380, "anchor_checkpoint": "anchor", "anchor_step": 1005250, "control_end": 1007500,
            "reference_checkpoint": str(control), "minimum_net": 1375500, "failed_training_panel": "panel screen",
            "bounded_label_smoothing": .1, "recovery_smoothing_switch": {"offset": 1000, "value": 0.}}
    policy.record(work / policy.ROW_MAXIMUM_PANEL_PLAN, base)
    policy.record(work / policy.ROW_MAXIMUM_PANEL_RESULT, {"source": "accepted", "reason": reason})
    policy.record(work / "bounded_settings.json", {"extension_lr": 7.5e-6})
    policy.record(work / "bounded_controls.json", [{"end": 1007750, "checkpoint": str(control)}])
    policy.record(phase / "arm.json", {"step": 1007000})
    monkeypatch.setattr(policy, "row_maximum_panel_plan", lambda *a, **k: base)
    monkeypatch.setattr(policy, "verified_row_split_net", lambda *a, **k: True)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, step: run / "ckpt" / f"step_{step:08d}")
    monkeypatch.setattr(policy, "control_schedule", lambda *a: ({}, ""))
    monkeypatch.setattr(policy, "verified_control_end", lambda *a: 1007750)
    reference = {s: {"loss": .620, "top1": .836} for s in (1006500, 1006750, 1007000)}
    candidate = {s: {"loss": .627, "top1": .835} for s in reference}
    monkeypatch.setattr(policy, "holdout", lambda folder: candidate if folder == run else reference)
    deadline = time.time() + 3600
    plan = policy.row_full_recovery_plan(root, work, state, deadline, reason)
    assert plan["candidate"] == str(run / "ckpt/step_01007000")
    assert (plan["control"], plan["start"], plan["control_start"], plan["end"]) == (
        str(control), 1007000, 1007750, 1008500,
    )
    assert (plan["learning_rate"], plan["bridge_lr"], plan["minimum_net"]) == (3e-5, 7.5e-6, 1375500)
    candidate[1007000]["loss"] = .66
    assert policy.row_full_recovery_plan(root, work, state, deadline, reason) is None


def test_full_cut_evidence_prevents_a_single_underfill_from_halving_the_split_dose(policy):
    dose = {"target": 131000, "budget": .00848, "risk_cap": .0000256}
    full = {"pos_n": 131000, "pos_sum": .006, "pos_rms_ceiling": .000025}
    short = {"pos_n": 4, "pos_sum": .0000004, "pos_rms_ceiling": .000025}
    strong = policy.smaller_dose([full] * 14 + [short], dose, cadence=15, keep_well_supported=True)
    assert strong == {**dose, "target": 111350}
    weak = policy.smaller_dose([full] * 5 + [short] * 10, dose, cadence=15, keep_well_supported=True)
    assert weak == {"target": 2, "budget": .0000002, "risk_cap": dose["risk_cap"]}
    assert policy.smaller_dose([full] * 14 + [short], dose)["target"] == 2


def test_complete_arm_uses_aggregate_signed_capacity_for_a_retreat(policy):
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    counts = [131000, 104136, 127482, 124385, 130906, *([131000] * 10)]
    cuts = [{"pos_n": count, "pos_sum": .03, "pos_rms_ceiling": .000031} for count in counts]
    assert policy.smaller_dose(cuts, dose, cadence=15, keep_well_supported=True) == {**dose, "target": 111350}
    assert policy.smaller_dose(cuts + [cuts[-1]], dose, cadence=15, keep_well_supported=True)["target"] == 111350
    assert policy.smaller_dose(cuts[:-1], dose, cadence=15, keep_well_supported=True)["target"] == 52068
    cuts[1]["pos_sum"] = .051
    assert policy.smaller_dose(cuts, dose, cadence=15, keep_well_supported=True)["target"] == 52068


def test_larger_cut_projection_keeps_the_opening_and_proves_partial_windows(policy):
    dose = {"target": 100, "budget": .05, "risk_cap": .000032}
    opening = {"pos_n": 100, "pos_sum": .034, "pos_min_target_spend": .03}
    first = {**opening, "pos_larger_target": 120, "pos_larger_minimum_spend": .06, "signed_spend_margin": .005,
             "pos_wider_target": 140, "pos_wider_minimum_spend": .081}
    second = {**first, "pos_larger_minimum_spend": .043, "pos_wider_minimum_spend": .067}
    measured = policy.cut_measurements([opening, first, second], dose, cadence=3)
    assert measured["larger_count_floors"] == [100, 110, 120]
    assert measured["observed_wider_target"] == 140 and measured["wider_minimum_cut_spends"] == [.081, .067]
    wrong_risk = {**first, "risk_cap": .000034}
    assert "larger_count_floors" not in policy.cut_measurements([opening, wrong_risk, second], dose, cadence=3)


def test_minimum_spend_replay_requires_feasibility_at_each_signed_prefix(policy):
    dose = {"target": 100, "budget": .01}
    cuts = [{"pos_n": 100, "pos_sum": .01},
            {"pos_n": 100, "pos_sum": .008, "pos_min_target_spend": .004},
            {"pos_n": 98, "pos_sum": .012, "pos_min_target_spend": .0125, "pos_limit": "budget"},
            {"pos_n": 100, "pos_sum": .01, "pos_min_target_spend": .01}]
    assert policy.full_count_minimum_spend_replay(cuts, dose, 4, 1.5) == pytest.approx(.0365)
    cuts[2]["pos_min_target_spend"] = .0161
    assert policy.full_count_minimum_spend_replay(cuts, dose, 4, 1.5) is None
    assert policy.full_count_minimum_spend_replay(cuts, dose, 4, 2.) is None


def test_full_model_lr_failure_retries_the_proven_lower_rate_on_the_same_mask(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    work.mkdir()
    state = {"cycle": 379, "checkpoint": "accepted"}
    reason = "Row-capped full-model recovery failed: absolute recovery or net count"
    candidate = str(root / "cut/ckpt/step_01007500")
    control = str(root / "control/ckpt/step_01007750")
    start, end = 1007750, 1008500
    high = {"source": "accepted", "failed_match": "matched holdout", "candidate": candidate, "control": control,
            "start": 1007500, "control_start": start, "end": end, "learning_rate": 3e-5, "bridge_lr": 7.5e-6,
            "parent_cut_step": 1007500, "minimum_net": 1375500}
    policy.record(work / policy.ROW_FULL_RECOVERY_PLAN, {**high, "admitted_at": 1})
    policy.record(work / policy.ROW_FULL_RECOVERY_RESULT, {"source": "accepted", "reason": reason})
    policy.record(work / "bounded_settings.json", {"min_top1": .835})
    monkeypatch.setattr(policy, "row_full_recovery_plan", lambda *a, **k: high)
    high_run = root / "cut_row_full_recovery_1008500"
    high_run.mkdir()
    (high_run / "metrics.jsonl").write_text(json.dumps({"kind": "train", "step": start + 50, "lr": 3e-5}) + "\n")
    reference = {start: {"loss": .61636, "top1": .84}}
    scores = {start: {"loss": .62129, "top1": .838}, start + 250: {"loss": .65014, "top1": .83}}
    monkeypatch.setattr(policy, "holdout", lambda folder, **kwargs: scores if folder == high_run else reference)
    plan = policy.row_low_recovery_plan(root, work, state, time.time() + 3600, reason)
    assert (plan["learning_rate"], plan["bridge_lr"]) == (7.5e-6, 7.5e-6)
    assert (plan["candidate"], plan["control"], plan["start"], plan["control_start"], plan["end"]) == (
        candidate, control, 1007500, start, end,
    )
    scores[start]["loss"] = .622
    assert policy.row_low_recovery_plan(root, work, state, time.time() + 3600, reason) is None


def test_frozen_panel_comparator_keeps_dose_and_signed_ceiling_after_recovery_fails(policy, tmp_path, monkeypatch):
    work = tmp_path
    phase = work / "bounded_row_maximum_panel_split_curvature"
    phase.mkdir()
    state = {"cycle": 379, "checkpoint": "accepted"}
    reason = "Row-capped lower-LR recovery failed: absolute recovery or net count"
    base = {"dose": {"target": 100, "budget": .01, "risk_cap": .001}, "anchor_checkpoint": "anchor",
            "signed_spend_margin": .001, "prefer_agreeing_panels": True, "maximize_agreeing_panels": True}
    low = {"source": "accepted", "failed_match": "higher LR", "minimum_net": 1050}
    policy.record(work / policy.ROW_MAXIMUM_PANEL_PLAN, base)
    policy.record(work / policy.ROW_LOW_RECOVERY_PLAN, {**low, "admitted_at": 1})
    policy.record(work / policy.ROW_LOW_RECOVERY_RESULT, {"source": "accepted", "reason": reason})
    monkeypatch.setattr(policy, "row_low_recovery_plan", lambda *a, **k: low)
    monkeypatch.setattr(policy, "measured_pack_setup_seconds", lambda *a: 120.)
    identity = {"source": "anchor", "target": 100, "budget": .01, "risk_cap": .001, "signed_spend_margin": .001}
    first = {"pos_n": 100, "pos_sum": .006, "budget_pos": .0065}
    policy.record(phase / "calibration.json", {**identity, "sha256": "candidate",
                  "prefer_agreeing_panels": True, "maximize_agreeing_panels": True, "initial_cut": first})
    comparator = phase / "calibration_panel_baseline.pt"
    comparator.touch()
    policy.record(comparator.with_suffix(".json"), {**identity, "sha256": "matched", "initial_cut": first})
    plan = policy.row_panel_baseline_plan(tmp_path, work, state, time.time() + 3600, reason)
    assert plan["frozen_panel_baseline"] == str(comparator) and plan["panel_baseline_sha256"] == "matched"
    assert plan["dose"] == base["dose"] and plan["signed_spend_margin"] == base["signed_spend_margin"]
    assert not plan["prefer_agreeing_panels"] and not plan["maximize_agreeing_panels"]
    policy.record(comparator.with_suffix(".json"), {**identity, "sha256": "matched",
                  "initial_cut": {**first, "budget_pos": .0075}})
    assert policy.row_panel_baseline_plan(tmp_path, work, state, time.time() + 3600, reason) is None


def test_strength_preflight_requires_a_distinct_selection_from_equivalent_fresh_packs(policy, tmp_path):
    original, candidate = tmp_path / "ordinary.pt", tmp_path / "strength.pt"
    base = {"source": "parent", "target": 2, "budget": .008, "block": True, "curvature": True,
            "stats": {"pos_n": 2, "pos_sum": .007}, "edits": {"layer": {"index": torch.tensor([2, 4])}}}
    torch.save(base, original)
    strong = {**base, "emphasize_signed_strength": True, "edits": {"layer": {"index": torch.tensor([2, 6])}}}
    torch.save(strong, candidate)
    policy.compare_strength_packs(tmp_path, candidate, original, 2)
    assert policy.read(tmp_path / "ranking_comparison.json")["overlap"] == 1
    torch.save({**strong, "edits": base["edits"]}, candidate)
    with pytest.raises(policy.QualityStop, match="same weights"):
        policy.compare_strength_packs(tmp_path, candidate, original, 2)
    torch.save({**strong, "source": "different parent"}, candidate)
    with pytest.raises(policy.QualityStop, match="equivalent full-dose"):
        policy.compare_strength_packs(tmp_path, candidate, original, 2)


def test_training_panel_preflight_requires_a_real_improvement_at_the_same_dose(policy, tmp_path):
    base = {"source": "anchor", "target": 100, "curvature": True, "signed_spend_margin": .001,
            "training_images": 8000, "initial_cut": {"pos_n": 100, "panel_agreement_available": 500,
                                                     "panel_agreement_selected": 60, "pos_sum": .004}}
    baseline, candidate = tmp_path / "baseline.pt", tmp_path / "panel.pt"
    baseline.touch()
    policy.record(baseline.with_suffix(".json"), base)
    panel = {**base, "prefer_agreeing_panels": True,
             "initial_cut": {**base["initial_cut"], "panel_agreement_selected": 62}}
    policy.record(candidate.with_suffix(".json"), panel)
    policy.compare_training_panels(tmp_path, candidate, baseline, 100)
    assert policy.read(tmp_path / "panel_agreement.json")["candidate_agreement"] == 62
    panel["initial_cut"]["panel_agreement_selected"] = 60
    policy.record(candidate.with_suffix(".json"), panel)
    with pytest.raises(policy.QualityStop, match="one percentage point"):
        policy.compare_training_panels(tmp_path, candidate, baseline, 100)


def test_activation_preflight_requires_a_full_dose_and_measured_energy_savings(policy, tmp_path):
    baseline, candidate = tmp_path / "baseline.pt", tmp_path / "activation.pt"
    baseline.write_bytes(b"baseline")
    candidate.write_bytes(b"activation")
    common = {"source": "anchor", "training_images": 8000, "target": 100, "budget": .01}
    initial = {"budget_pos": .0075, "pos_sum": .006, "pos_n": 100, "activation_energy": 100.}
    policy.record(baseline.with_suffix(".json"), {**common, "sha256": hashlib.sha256(b"baseline").hexdigest(),
                  "initial_cut": initial})
    activation = {**common, "sha256": hashlib.sha256(b"activation").hexdigest(), "activation_residual": True,
                  "initial_cut": {**initial, "activation_energy": 84.9}}
    policy.record(candidate.with_suffix(".json"), activation)
    policy.compare_activation_energy(tmp_path, candidate, baseline, 100)
    assert policy.read(tmp_path / "activation_energy.json")["candidate"] == 84.9
    baseline.write_bytes(b"changed")
    with pytest.raises(policy.QualityStop, match="checksum changed"):
        policy.compare_activation_energy(tmp_path, candidate, baseline, 100)
    baseline.write_bytes(b"baseline")
    activation["initial_cut"]["activation_energy"] = 85.1
    policy.record(candidate.with_suffix(".json"), activation)
    with pytest.raises(policy.QualityStop, match="15 percent"):
        policy.compare_activation_energy(tmp_path, candidate, baseline, 100)
    activation["initial_cut"]["pos_n"] = 99
    policy.record(candidate.with_suffix(".json"), activation)
    with pytest.raises(policy.QualityStop, match="full-dose calibrations"):
        policy.compare_activation_energy(tmp_path, candidate, baseline, 100)


def test_live_activation_spend_replay_preserves_the_original_offer_and_full_cut(policy):
    nominal = .0084835303347286
    first = .00742108156834842
    later_minimum = .0044027359319
    cuts = [{"pos_sum": first}, {"pos_min_target_spend": later_minimum}]
    replayed = policy.live_activation_spend_replay(cuts, nominal, max_multiplier=2.)
    assert replayed == pytest.approx(first + 1.02 * later_minimum)
    cuts.append({"pos_min_target_spend": .02, "pos_carry_multiplier": 2.})
    assert policy.live_activation_spend_replay(cuts, nominal, max_multiplier=2.) is None


def test_maximum_panel_retry_uses_the_minimum_path_headroom_only_on_the_first_cut(policy, tmp_path, monkeypatch):
    reason = policy.ROW_PANEL_SCREEN_FAILURE
    state = {"checkpoint": "accepted"}
    base = {"anchor_checkpoint": "anchor", "failed_spend_margin": "shortfall", "dose": {"target": 100, "budget": .01},
            "cut_cadence": 2, "signed_spend_margin": .001, "prefer_agreeing_panels": True}
    policy.record(tmp_path / policy.ROW_TRAINING_PANEL_PLAN, base)
    policy.record(tmp_path / policy.ROW_TRAINING_PANEL_RESULT, {"source": "accepted", "reason": reason})
    phase = tmp_path / "bounded_row_training_panel_split_curvature"
    phase.mkdir()
    stats = {"pos_n": 100, "panel_agreement_selected": 60}
    receipt = {"source": "anchor", "target": 100, "signed_spend_margin": .001, "initial_cut": stats}
    for name in ("calibration", "calibration_panel_baseline"):
        (phase / f"{name}.pt").touch()
    policy.record(phase / "calibration_panel_baseline.json", receipt)
    policy.record(phase / "calibration.json", {**receipt, "prefer_agreeing_panels": True})
    policy.record(phase / "panel_agreement.json", {"target": 100, "candidate_agreement": 60, "baseline_agreement": 60})
    minimum = tmp_path / "bounded_row_minimum_spend_split_curvature"
    minimum.mkdir()
    policy.record(minimum / "arm.json", {"cuts": [{"pos_sum": .003}, {"pos_sum": .007}]})
    monkeypatch.setattr(policy, "row_training_panel_plan", lambda *a, **k: base)
    plan = policy.row_maximum_panel_plan(tmp_path, tmp_path, state, 100., reason)
    assert plan["maximize_agreeing_panels"] and plan["first_cut_only_spend_margin"]
    assert plan["signed_spend_margin"] == pytest.approx(.0056, abs=1e-8) and plan["soft_panel_gain"] == 0


def test_limited_compensation_retry_preserves_the_full_dose_and_reference(policy, tmp_path, monkeypatch):
    state = {"checkpoint": "accepted"}
    previous_stop = "Strength-ranked row-capped split failed: matched holdout"
    reason = "Fresh-activation reconstruction failed: matched holdout"
    base = {"failed_strength": previous_stop, "frozen_row_pack": "pack", "deadline": 100., "minimum_net": 1375500,
            "dose": {"target": 131000, "budget": .0084835303347286}, "reference_checkpoint": "paired control"}
    policy.record(tmp_path / policy.ROW_REFRESH_SPLIT_PLAN, base)
    policy.record(tmp_path / policy.ROW_REFRESH_SPLIT_RESULT, {"source": "accepted", "reason": reason})
    monkeypatch.setattr(policy, "row_refresh_split_plan", lambda *a, **k: base)
    monkeypatch.setattr(policy, "verified_row_split_net", lambda *a, **k: False)
    assert policy.row_compensation_split_plan(tmp_path, tmp_path, state, 100., reason) is None
    monkeypatch.setattr(policy, "verified_row_split_net", lambda *a, **k: True)
    limited = policy.row_compensation_split_plan(tmp_path, tmp_path, state, 100., reason)
    assert limited == {
        **base, "limit_compensation": True, "failed_refresh": reason,
    }
    limited_stop = "Signed-limited reconstruction failed: matched holdout"
    policy.record(tmp_path / policy.ROW_COMPENSATION_SPLIT_PLAN, limited)
    policy.record(tmp_path / policy.ROW_COMPENSATION_SPLIT_RESULT, {"source": "accepted", "reason": limited_stop})
    projected = policy.row_projected_split_plan(tmp_path, tmp_path, state, 100., limited_stop)
    assert projected == {
        **limited, "project_compensation": True, "failed_compensation": limited_stop,
    }
    projected_stop = "Projected reconstruction failed: matched holdout"
    policy.record(tmp_path / policy.ROW_PROJECTED_SPLIT_PLAN, projected)
    policy.record(tmp_path / policy.ROW_PROJECTED_SPLIT_RESULT, {"source": "accepted", "reason": projected_stop})
    assert policy.row_recent_defrost_plan(tmp_path, tmp_path, state, 100., "Projected reconstruction failed: throughput") is None
    repaired = policy.row_recent_defrost_plan(tmp_path, tmp_path, state, 100., projected_stop)
    assert repaired == {
        **projected, "repair_recent_defrost": True, "failed_projection": projected_stop,
    }
    repair_stop = "Recent-victim defrost failed: matched holdout"
    policy.record(tmp_path / policy.ROW_RECENT_DEFROST_PLAN, repaired)
    policy.record(tmp_path / policy.ROW_RECENT_DEFROST_RESULT, {"source": "accepted", "reason": repair_stop})
    phase = tmp_path / "bounded_row_recent_defrost_split_curvature"
    phase.mkdir()
    policy.record(phase / "arm.json", {"defrosts": [{"recent_restarted": 0}]})
    assert policy.row_local_compensation_plan(tmp_path, tmp_path, state, 100., repair_stop) is None
    policy.record(phase / "arm.json", {"defrosts": [{"recent_restarted": 39300}]})
    assert policy.row_local_compensation_plan(tmp_path, tmp_path, state, 100., repair_stop) == {
        **repaired, "localize_compensation": True, "failed_recent_defrost": repair_stop,
    }


def test_recent_return_receipt_proves_one_fresh_window_and_the_exact_return_count(policy):
    deadline = importlib.import_module("pruning_deadline")
    cuts = [{"step": 100, "pos_n": 10}, {"step": 164, "pos_n": 10}]
    valid = {"step": 133, "restored": 3, "target": 3, "recent_cut_step": 100, "recent_gradient_steps": 33,
             "recent_restarted": 2, "recent_signed_benefit": .001}
    assert deadline.recent_defrost_matches([valid], cuts, .3, 33)
    for fields in ({"recent_cut_step": 99}, {"recent_gradient_steps": 31}, {"restored": 2}, {"recent_restarted": 4},
                   {"recent_signed_benefit": float("nan")}, {"recent_signed_benefit": 0.0}):
        assert not deadline.recent_defrost_matches([{**valid, **fields}], cuts, .3, 33)


def test_postmask_return_receipt_excludes_updates_before_physical_zero(policy):
    deadline = importlib.import_module("pruning_deadline")
    cuts = [{"step": 100, "pos_n": 10}, {"step": 164, "applied_step": 212, "pos_n": 10}]
    base = {"restored": 3, "target": 3, "recent_gradient_steps": 57,
            "recent_restarted": 3, "recent_signed_benefit": .01}
    opening = {**base, "step": 157, "recent_cut_step": 100, "recent_postmask_gradient_steps": 57}
    live = {**base, "step": 221, "recent_cut_step": 164, "recent_postmask_gradient_steps": 9}
    assert deadline.recent_defrost_matches([opening, live], cuts, .3, 57, postmask=True)
    assert not deadline.recent_defrost_matches([opening, {**live, "recent_postmask_gradient_steps": 57}],
                                              cuts, .3, 57, postmask=True)
    assert not deadline.recent_defrost_matches([opening, live], cuts, .3, 57)


def test_compensated_return_receipt_binds_the_reconstruction_to_signed_benefit(policy):
    deadline = importlib.import_module("pruning_deadline")
    cuts = [{"step": 100, "pos_n": 10}, {"step": 164, "applied_step": 212, "pos_n": 10}]
    base = {"restored": 3, "target": 3, "recent_gradient_steps": 57,
            "recent_restarted": 3, "recent_signed_benefit": .01}
    opening = {**base, "step": 157, "recent_cut_step": 100, "recent_postmask_gradient_steps": 57,
               "recent_compensated_returns": 0, "recent_compensation_cost": 0., "recent_compensation_benefit": 0.}
    live = {**base, "step": 221, "recent_cut_step": 164, "recent_postmask_gradient_steps": 9,
            "recent_compensated_returns": 2, "recent_compensation_cost": .002, "recent_compensation_benefit": .004}
    assert deadline.recent_defrost_matches([opening, live], cuts, .3, 57, postmask=True, compensated_returns=True)
    for fields in ({"recent_compensated_returns": 4}, {"recent_compensation_cost": .0021},
                   {"recent_compensation_benefit": .02}, {"recent_compensation_cost": float("inf")}):
        assert not deadline.recent_defrost_matches([opening, {**live, **fields}], cuts, .3, 57,
                                                  postmask=True, compensated_returns=True)


def test_minimum_spend_retry_requires_feasibility_at_each_original_signed_prefix(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_380"
    run = tmp_path / "fast_c380_deadline_bounded_row_recent_defrost_split_curvature"
    pack = work / "pack"
    run.mkdir()
    pack.mkdir(parents=True)
    reason = policy.ROW_RECENT_DEFROST_NET_FAILURE
    state = {"checkpoint": "accepted"}
    base = {"cycle": 380, "anchor_step": 100, "anchor_checkpoint": "anchor", "cut_cadence": 15, "minimum_net": 105,
            "dose": {"target": 10, "risk_cap": .001, "budget": .01}, "carry_multiplier": 2., "defrost_ratio": .3,
            "failed_projection": "quality", "frozen_row_pack": str(pack), "row_calibration_seconds": 100.}
    policy.record(work / policy.ROW_RECENT_DEFROST_PLAN, base)
    policy.record(work / policy.ROW_RECENT_DEFROST_RESULT, {"source": "accepted", "reason": reason})
    policy.record(pack / "calibration.json", {"source": "anchor", "sha256": "digest"})
    policy.record(run / "config.json", {"init": {"ckpt": "anchor"}, "prune": {"bounded_digest": "digest"},
                                        "defrost": {"repair_recent": True}})
    monkeypatch.setattr(policy, "row_recent_defrost_plan", lambda *a, **k: base)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: None)
    monkeypatch.setattr(policy, "row_cut_limits_match", lambda *a: True)
    monkeypatch.setattr(policy, "carried_cuts_fit_budget", lambda *a, **k: True)
    events = []
    for i, cheapest in enumerate([.002, *[.01] * 13, .015]):
        step = 100 + i * 64
        events.extend([{"kind": "prune", "step": step, "pos_n": 9 if i == 14 else 10, "pos_limit": "budget",
                        "pos_sum": .010, "pos_min_target_spend": cheapest, "collector_steps": 64, "first_mask_sha256": "digest"},
                       {"kind": "defrost", "step": step + 33, "restored": 3, "target": 3, "recent_cut_step": step,
                        "recent_gradient_steps": 33, "recent_restarted": 3, "recent_signed_benefit": .002}])
    events.append({"kind": "bounded_net_shortfall", "step": 100 + 14 * 64 + 33, "maximum_net": 104, "minimum_net": 105})

    def write_metrics():
        (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))

    write_metrics()
    req = policy.row_minimum_spend_plan(tmp_path, work, state, 100., reason)
    assert req["dose"] == base["dose"] and req["minimum_net"] == 105 and req["recorded_net_shortfall"] == 1
    assert req["minimize_signed_spend"] and req["localize_compensation"] and "frozen_row_pack" not in req
    assert req["recorded_cheapest_total"] == pytest.approx(.147)
    assert req["recorded_frozen_first_total"] == pytest.approx(.155)
    events[2]["pos_min_target_spend"] = .019
    events[-3]["pos_min_target_spend"] = .006
    write_metrics()
    assert policy.row_minimum_spend_plan(tmp_path, work, state, 100., reason) is None


def test_spend_margin_is_funded_by_saved_prefix_credit_after_a_narrow_paired_miss(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_380"
    phase = work / "bounded_row_minimum_spend_split_curvature"
    phase.mkdir(parents=True)
    state = {"checkpoint": "accepted"}
    reason = "Minimum signed spend failed: matched holdout"
    base = {"failed_recent_defrost": "net guard", "reference_checkpoint": str(tmp_path / "control/ckpt/step_1800"),
            "dose": {"target": 10, "budget": .01}, "carry_multiplier": 2.}
    policy.record(work / policy.ROW_MINIMUM_SPEND_PLAN, base)
    policy.record(work / policy.ROW_MINIMUM_SPEND_RESULT, {"source": "accepted", "reason": reason})
    cuts = [{"pos_sum": cost, "pos_min_target_spend": cost} for cost in (.005, .009)]
    policy.record(phase / "arm.json", {"run": "minimum", "step": 1800, "cuts": cuts})
    monkeypatch.setattr(policy, "row_minimum_spend_plan", lambda *a, **k: base)
    monkeypatch.setattr(policy, "verified_row_split_net", lambda *a, **k: True)
    candidate, reference = {"loss": .6276, "top1": .8351}, {"loss": .62, "top1": .8361}
    monkeypatch.setattr(policy, "holdout", lambda path, **k: {1800: candidate if path.name == "minimum" else reference})
    plan = policy.row_spend_margin_plan(tmp_path, work, state, 100., reason)
    assert plan["signed_spend_margin"] == pytest.approx(.0024, abs=1e-8)
    assert plan["recorded_minimum_spend"] == pytest.approx(.014)
    candidate["top1"] = .834
    assert policy.row_spend_margin_plan(tmp_path, work, state, 100., reason) is None


def test_spend_margin_receipt_verifies_the_first_cap_and_full_signed_prefix(policy):
    margin = .001
    row = {"pos_n": 10, "pos_sum": .0049, "pos_rms_ceiling": .0001, "neg_n": 0, "signed_spend_margin": margin}
    first = {**row, "budget_pos": .005, "pos_min_target_spend": .004}
    second = {**row, "budget_pos": .010, "pos_carry_min_spend": .009, "pos_sum": .0097}
    assert policy.carried_cuts_fit_budget([first, second], .01, 10, .0002, signed_spend_margin=margin)
    assert not policy.carried_cuts_fit_budget([first, second], .01, 10, .0002)
    cheapest_later = {**second, "budget_pos": .00918, "pos_sum": .009, "signed_spend_margin": 0.}
    assert policy.carried_cuts_fit_budget([first, cheapest_later], .01, 10, .0002,
                                          signed_spend_margin=margin, first_cut_only_spend_margin=True)
    assert not policy.carried_cuts_fit_budget([first, second], .01, 10, .0002,
                                              signed_spend_margin=margin, first_cut_only_spend_margin=True)
    first["budget_pos"] = .006
    assert not policy.carried_cuts_fit_budget([first, second], .01, 10, .0002, signed_spend_margin=margin)


def test_training_panel_retry_reserves_spend_after_the_first_cut_after_a_replayed_shortfall(policy, tmp_path, monkeypatch):
    reason = policy.ROW_SPEND_MARGIN_NET_FAILURE
    state = {"checkpoint": "accepted"}
    base = {"cycle": 380, "failed_minimum_spend": "matched", "dose": {"budget": .01}, "carry_multiplier": 2.,
            "signed_spend_margin": .001, "minimum_net": 100, "recorded_minimum_spend": .017}
    policy.record(tmp_path / policy.ROW_SPEND_MARGIN_PLAN, base)
    policy.record(tmp_path / policy.ROW_SPEND_MARGIN_RESULT, {"source": "accepted", "reason": reason})
    monkeypatch.setattr(policy, "row_spend_margin_plan", lambda *a, **k: base)
    minima = [{"pos_min_target_spend": .008}, {"pos_min_target_spend": .013}]
    monkeypatch.setattr(policy, "completed_recent_budget_shortfall", lambda *a: (minima, 97))
    plan = policy.row_training_panel_plan(tmp_path, tmp_path, state, 100., reason)
    assert plan["prefer_agreeing_panels"] and plan["first_cut_only_spend_margin"]
    assert plan["spend_margin_net_shortfall"] == 3 and plan["spend_margin_replay_cost"] == pytest.approx(.021)


def test_full_dose_retry_distinguishes_trainable_zeros_from_missing_cuts(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_380"
    phase = work / "bounded_row_compensation_split_curvature"
    run = tmp_path / f"fast_c380_deadline_{phase.name}"
    parent, candidate = tmp_path / "accepted", run / "ckpt" / "step_00001800"
    for path in (parent, candidate, phase):
        path.mkdir(parents=True)
    torch.save({"masks": [torch.arange(100) < 20]}, parent / "halt.pt")
    torch.save({"masks": [torch.arange(100) < 32]}, candidate / "halt.pt")
    state = {"checkpoint": str(parent), "live_weights": 76}
    plan = {"cycle": 380, "anchor_checkpoint": "anchor", "anchor_step": 50, "control_end": 1800,
            "cut_cadence": 2, "dose": {"target": 8, "budget": .008, "risk_cap": .01}, "minimum_net": 12}
    policy.record(work / "bounded_settings.json", {"prunable_weights": 100})
    policy.record(phase / "calibration.json", {"sha256": "digest", "emphasize_signed_strength": True})
    policy.record(phase / "arm.json", {"source": "anchor", "run": run.name, "target": 8, "budget_per_cut": .008,
                                       "step": 1800, "checkpoint": None, "cuts": [],
                                       "bounded_cut": {"sha256": "digest", "emphasize_signed_strength": True}})
    monkeypatch.setattr(policy, "row_cut_limits_match", lambda *a: True)
    monkeypatch.setattr(policy, "retains_cut_dose", lambda *a: True)
    monkeypatch.setattr(policy, "carried_cuts_fit_budget", lambda *a, **k: True)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: candidate)
    monkeypatch.setattr(policy, "compression", lambda *a: 100 / 65)
    assert policy.verified_row_split_net(tmp_path, work, state, plan, phase, phase)

    torch.save({"masks": [torch.arange(100) < 31]}, candidate / "halt.pt")
    assert not policy.verified_row_split_net(tmp_path, work, state, plan, phase, phase)

    torch.save({"masks": [torch.arange(100) < 32]}, candidate / "halt.pt")
    monkeypatch.setattr(policy, "compression", lambda *a: 100 / 69)
    assert not policy.verified_row_split_net(tmp_path, work, state, plan, phase, phase)


def test_wrong_anchor_calibration_can_retry_only_before_any_training_or_cut(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    directory = work / "bounded_split_recovered_anchor_curvature"
    directory.mkdir(parents=True)
    parent = root / "original" / "ckpt" / "step_01002750"
    parent.parent.mkdir(parents=True)
    anchor = str(root / "fixed_mask" / "ckpt" / "step_01005250")
    recipe = {"noise_floor": 1e-8, "exclude_groups": ["stem"]}
    policy.record(parent.parents[1] / "config.json", {"prune": recipe})
    state = {"cycle": 379, "checkpoint": str(parent)}
    deadline = time.time() + 38 * 3600
    request = {"anchor_checkpoint": anchor, "failed_dropout": "quality", "cycle": 380}
    policy.record(work / policy.RECOVERED_ANCHOR_PLAN, request)
    reason = "Recovered-anchor split failed: invalid frozen selection"
    policy.record(work / policy.RECOVERED_ANCHOR_RESULT, {"source": str(parent), "anchor": anchor, "reason": reason})
    policy.record(directory / "calibration.json", {"source": anchor, "sha256": "bad digest", "initial_cut": {"noise_floor": 0.}})
    run = root / f"fast_c380_deadline_{directory.name}"
    run.mkdir()
    policy.record(run / "config.json", {"init": {"ckpt": anchor}, "prune": {**recipe, "bounded_digest": "bad digest"}})
    metrics = run / "metrics.jsonl"
    metrics.write_text('{"step":1005250,"kind":"init"}\n')
    monkeypatch.setattr(policy, "recovered_anchor_plan", lambda *args, **kwargs: request)
    repair = policy.recovered_anchor_repair(root, work, state, deadline, reason)
    assert repair["rejected_digest"] == "bad digest" and repair["noise_floor"] == 1e-8
    assert repair["pruning_config"] == str(parent.parents[1] / "config.json")
    metrics.write_text('{"step":1005250,"kind":"prune"}\n')
    assert policy.recovered_anchor_repair(root, work, state, deadline, reason) is None


def test_saved_recovered_anchor_uses_forward_budget_and_the_exact_anchor_for_quality(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    original = work / "bounded_split_recovered_anchor_curvature"
    corrected = work / "bounded_split_recovered_anchor_corrected_curvature"
    original.mkdir(parents=True)
    corrected.mkdir()
    now = time.time()
    deadline = now + 38 * 3600
    parent, anchor = str(root / "original/ckpt/step_01002750"), str(root / "reference/ckpt/step_01005250")
    state = {"checkpoint": parent, "step": 1002750, "cycle": 379, "live_weights": 127425930, "deadline_policy": {}}
    settings = {"prunable_weights": 295889472}
    request = {"anchor_checkpoint": anchor, "anchor_step": 1005250, "control_end": 1008250,
               "cut_cadence": 16, "minimum_arm_rate": 2.82e6, "failed_dropout": "quality"}
    reason = "Recovered-anchor split failed: throughput"
    policy.record(work / policy.RECOVERED_ANCHOR_PLAN, request)
    policy.record(work / policy.RECOVERED_ANCHOR_REPAIR, {"source": parent})
    policy.record(work / policy.RECOVERED_ANCHOR_REPAIR_RESULT, {"source": parent, "anchor": anchor, "reason": reason})
    policy.record(work / "bounded_settings.json", settings)
    policy.record(original / "phase_clock.json", {"wall_start": now - 1850, "occupied_seconds": 100})
    policy.record(corrected / "phase_clock.json", {"wall_start": now - 1720, "occupied_seconds": 230})
    policy.record(root / "compute.json", {"occupied_seconds": 1950})
    arm = {"checkpoint": "passing cut", "step": 1008250, "net": 1362400, "finished_at": now}
    monkeypatch.setattr(policy, "recovered_anchor_plan", lambda *args, **kwargs: request)

    def endpoint(root, trial, directory, request, recipe, *, pruning_config):
        assert trial["checkpoint"] == anchor and trial["step"] == 1005250 and directory == corrected
        assert pruning_config == str(Path(parent).parents[1] / "config.json")
        return arm, {}

    monkeypatch.setattr(policy, "verified_full_split_endpoint", endpoint)
    monkeypatch.setattr(policy, "full_reference_duration", lambda work, state, recipe, updates: 1550 if updates == 3000 else None)
    endpoint_arm, plan = policy.recovered_anchor_reference_evidence(root, work, state, deadline, reason, now=now)
    assert endpoint_arm == arm and plan["source"] == parent and plan["anchor"] == anchor
    assert 1550 < plan["allowance"] < 1750

    def match(root, work, reference, recipe, compute, arm, saved, *, path, phase, seconds):
        assert reference["checkpoint"] == anchor and reference["step"] == 1005250
        assert phase["occupied_seconds"] == 100 and path.name == policy.RECOVERED_ANCHOR_REFERENCE_PLAN
        assert seconds == policy.RECOVERED_ANCHOR_SECONDS and saved["allowance"] > 1550
        return 2.8e6

    monkeypatch.setattr(policy, "match_saved_full_split", match)
    monkeypatch.setattr(policy, "publish_post_stop_split", lambda *args, **kwargs: (args[2], kwargs))
    accepted_from, publication = policy.run_recovered_anchor_split(
        root, work, state, settings, SimpleNamespace(deadline=deadline), None, request,
    )
    assert accepted_from == state and publication == {"calibration_source": anchor, "saved_reference": True}
    policy.record(root / "compute.json", {"occupied_seconds": 2200})
    _, extended = policy.recovered_anchor_reference_evidence(root, work, state, deadline, reason, now=now)
    assert 1550 <= extended["allowance"] <= 1620
    assert extended["phase_limit"] == policy.RECOVERED_ANCHOR_SECONDS + policy.CHECKPOINT_GRACE_SECONDS
    policy.record(root / "compute.json", {"occupied_seconds": 2400})
    assert policy.recovered_anchor_reference_evidence(root, work, state, deadline, reason, now=now) is None


def test_plain_training_ce_uses_an_independent_no_cut_control(policy):
    settings = {"recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    old, legacy_suffix = policy.control_schedule(settings, 1005250)
    trial, trial_suffix = policy.control_schedule({**settings, "bounded_label_smoothing": 0.}, 1005250)
    assert old["control_schedule"]["switch"] == trial["control_schedule"]["switch"]
    assert "label_smoothing" not in old["control_schedule"]
    assert trial["control_schedule"]["label_smoothing"] == 0.
    assert trial_suffix != legacy_suffix


def test_training_crop_uses_an_independent_no_cut_control(policy, tmp_path, monkeypatch):
    settings = {"recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    state = {"cycle": 1, "step": 0, "checkpoint": "parent"}
    candidate = {"run": "crop", "checkpoint": str(tmp_path / "crop/ckpt/step_00001750"), "step": 1750}
    calls = []

    def train(name, root, source, selection, start, updates, **options):
        calls.append(options["training_options"]["train_img_size"])
        return root / name / "ckpt" / f"step_{start+updates:08d}"

    monkeypatch.setattr(policy, "train", train)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: True)
    monkeypatch.setattr(policy, "compression", lambda *a: 2.)
    monkeypatch.setattr(policy, "holdout", lambda *a: {i: {"loss": .680, "top1": .839} for i in (1250, 1500, 1750)})
    recipe = {**settings, "bounded_train_img_size": 160}
    old, legacy_suffix = policy.control_schedule(settings, 0)
    alternate, trial_suffix = policy.control_schedule(recipe, 0)
    assert "train_img_size" not in old["control_schedule"]
    assert alternate["control_schedule"]["train_img_size"] == 160 and trial_suffix != legacy_suffix
    assert policy.qualify(tmp_path, tmp_path, state, recipe, None, candidate, None)
    assert calls == [160]
    with pytest.raises(ValueError, match="learning-rate schedule"):
        policy.qualify(tmp_path, tmp_path, state, settings, None, candidate, None)


def test_staged_resolution_is_part_of_the_matched_control_identity(policy, tmp_path, monkeypatch):
    settings = {"recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
                "bounded_train_img_size": 160}
    state = {"cycle": 381, "step": 1007500, "checkpoint": "parent"}
    end = 1009750
    arm = {"run": "staged", "checkpoint": str(tmp_path / "staged/ckpt" / f"step_{end:08d}"), "step": end}
    recipe = {**settings, "recovery_full_resolution_offset": 930}
    calls = []

    def train(name, root, source, selection, start, updates, **options):
        calls.append(options["training_options"]["full_resolution_after"])
        return root / name / "ckpt" / f"step_{start+updates:08d}"

    monkeypatch.setattr(policy, "train", train)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: True)
    monkeypatch.setattr(policy, "compression", lambda *a: 2.)
    monkeypatch.setattr(policy, "holdout", lambda *a: {i: {"loss": .680, "top1": .839}
                                                       for i in (end - 500, end - 250, end)})
    _, smaller_suffix = policy.control_schedule(settings, state["step"])
    schedule, staged_suffix = policy.control_schedule(recipe, state["step"])
    assert schedule["control_schedule"]["full_resolution_after"] == 1008430
    assert smaller_suffix != staged_suffix
    assert policy.qualify(tmp_path, tmp_path, state, recipe, None, arm, None)
    assert calls == [1008430]
    with pytest.raises(ValueError, match="learning-rate schedule"):
        policy.qualify(tmp_path, tmp_path, state, settings, None, arm, None)


def test_plain_ce_trial_keeps_the_same_dose_and_anchor_after_verified_quality_failure(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    directory = work / "bounded_split_recovered_anchor_corrected_curvature"
    directory.mkdir(parents=True)
    now = time.time()
    deadline = now + 38 * 3600
    state = {"checkpoint": str(root / "parent/ckpt/step_01002750"), "step": 1002750, "cycle": 379,
             "live_weights": 127425930, "deadline_policy": {}}
    anchor = str(root / "fixed/ckpt/step_01005250")
    settings = {"training_lr": 1.5e-5, "extension_lr": 7.5e-6, "prunable_weights": 295889472}
    dose = {"budget": .0084835303, "target": 131000, "risk_cap": .0000256}
    request = {"anchor_checkpoint": anchor, "anchor_step": 1005250, "cycle": 380, "failed_dropout": "quality",
               "dose": dose, "cut_cadence": 16, "control_end": 1008250, "budget_carry": True, "minimum_arm_rate": 2.82e6}
    reason = "Recovered-anchor split failed: absolute holdout"
    policy.record(work / policy.RECOVERED_ANCHOR_PLAN, request)
    policy.record(work / policy.RECOVERED_ANCHOR_REPAIR, {"source": state["checkpoint"]})
    policy.record(work / policy.RECOVERED_ANCHOR_REPAIR_RESULT, {"source": state["checkpoint"], "reason": reason})
    policy.record(work / "bounded_settings.json", settings)
    arm = {"source": anchor, "mode": "curvature", "run": f"fast_c380_deadline_{directory.name}", "cut_cadence": 16,
           "target": dose["target"], "budget_per_cut": dose["budget"], "step": 1008250, "checkpoint": None, "cuts": [True]}
    policy.record(directory / "arm.json", arm)
    monkeypatch.setattr(policy, "recovered_anchor_plan", lambda *args, **kwargs: request)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, step: run / "ckpt" / f"step_{step:08d}")
    plan = policy.plain_ce_trial_plan(root, work, state, deadline, reason, now=now)
    assert plan["dose"] == dose and plan["anchor_checkpoint"] == anchor
    assert plan["bounded_label_smoothing"] == 0. and plan["control_schedule"]["label_smoothing"] == 0.
    monkeypatch.setattr(policy, "run_full_split_trial", lambda *args, **kwargs: ("candidate", 3.2e6))
    monkeypatch.setattr(policy, "publish_post_stop_split", lambda *args, **kwargs: (args[2], args[3], kwargs))
    published_parent, recipe, metadata = policy.run_plain_ce_trial(
        root, work, state, settings, SimpleNamespace(deadline=deadline), None, plan,
    )
    assert published_parent == state and metadata == {"calibration_source": anchor}
    assert recipe["bounded_label_smoothing"] == 0. and recipe["recovery_ceiling_updates"] == 3000
    policy.record(directory / "arm.json", {**arm, "budget_per_cut": dose["budget"] / 2})
    assert policy.plain_ce_trial_plan(root, work, state, deadline, reason, now=now) is None
    policy.record(directory / "arm.json", arm)

    plain_dir = work / "bounded_split_plain_ce_curvature"
    plain_dir.mkdir()
    policy.record(work / policy.PLAIN_CE_TRIAL_PLAN, plan)
    stop = "Plain-CE split failed: throughput"
    policy.record(work / policy.PLAIN_CE_TRIAL_RESULT, {"source": state["checkpoint"], "anchor": anchor, "reason": stop})
    policy.record(plain_dir / "phase_clock.json", {"wall_start": now - 1750, "occupied_seconds": 200})
    policy.record(root / "compute.json", {"occupied_seconds": 1950})
    saved = {"checkpoint": "passing cut", "step": 1008250, "net": 1362400, "finished_at": now}
    monkeypatch.setattr(policy, "verified_full_split_endpoint", lambda *args, **kwargs: (saved, {}))
    monkeypatch.setattr(policy, "full_reference_duration", lambda work, state, recipe, updates: 1550 if updates == 3000 else None)
    _, remaining = policy.plain_ce_reference_evidence(root, work, state, deadline, stop, now=now)
    assert 1550 < remaining["allowance"] < 1750

    def match(root, work, reference, recipe, compute, arm, saved, *, path, phase, seconds):
        assert reference["checkpoint"] == anchor and recipe["bounded_label_smoothing"] == 0.
        assert path.name == policy.PLAIN_CE_REFERENCE_PLAN and phase["occupied_seconds"] == 200
        return 2.8e6

    monkeypatch.setattr(policy, "match_saved_full_split", match)
    monkeypatch.setattr(policy, "run_full_split_trial", lambda *args, **kwargs: pytest.fail("The cut is already saved"))
    published_parent, recipe, metadata = policy.run_plain_ce_trial(
        root, work, state, settings, SimpleNamespace(deadline=deadline), None, plan,
    )
    assert published_parent == state and metadata == {"calibration_source": anchor, "saved_reference": True}
    assert policy.plain_ce_reference_evidence(root, work, state, deadline, "Plain-CE split failed: absolute holdout", now=now) is None


def test_paired_tail_ages_out_only_failed_pairs_from_an_already_saved_cut(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    directory = work / "bounded_split_recovered_anchor_corrected_curvature"
    directory.mkdir(parents=True)
    now = time.time()
    deadline = now + 38 * 3600
    state = {"checkpoint": str(root / "parent/ckpt/step_01002750"), "step": 1002750, "cycle": 379,
             "live_weights": 127425930, "deadline_policy": {}}
    anchor = str(root / "fixed/ckpt/step_01005250")
    recipe = {"recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
              "prunable_weights": 295889472}
    request = {"anchor_checkpoint": anchor, "anchor_step": 1005250, "failed_dropout": "quality",
               "minimum_arm_rate": 2.82e6, "minimum_net": 1335152}
    reason = "Recovered-anchor split failed: matched holdout"
    policy.record(work / policy.RECOVERED_ANCHOR_PLAN, request)
    policy.record(work / policy.RECOVERED_ANCHOR_REPAIR, {"source": state["checkpoint"]})
    policy.record(work / policy.RECOVERED_ANCHOR_REPAIR_RESULT, {"source": state["checkpoint"], "reason": reason})
    policy.record(work / "bounded_settings.json", recipe)
    policy.record(directory / "phase_clock.json", {"wall_start": now - 1670})
    arm = {"checkpoint": "candidate", "step": 1008000, "net": 1362400, "finished_at": now, "run": "qualifying_cut"}
    policy.record(directory / "arm.json", arm)
    steps = (1007500, 1007750, 1008000)
    history = {s: {"loss": loss, "top1": .836} for s, loss in zip(steps, (.693, .687, .690), strict=True)}
    control = {s: {"loss": loss, "top1": .838} for s, loss in zip(steps, (.685, .685, .687), strict=True)}
    schedule, _ = policy.control_schedule(recipe, request["anchor_step"])
    controls = [{"source": anchor}]
    pair_path = work / f"{arm['run']}_pair.json"

    def save_pair():
        passed, window = policy.matched_window(history, control, arm["step"])
        policy.record(pair_path, {"source": anchor, "checkpoint": arm["checkpoint"], "controls": controls,
                                  "first_control_per_step": True, **schedule, "window": window, "passed": passed})

    save_pair()
    monkeypatch.setattr(policy, "recovered_anchor_plan", lambda *args, **kwargs: request)
    monkeypatch.setattr(policy, "verified_full_split_endpoint", lambda *args, **kwargs: (arm, history))
    monkeypatch.setattr(policy, "verified_control_end", lambda *args: arm["step"])
    monkeypatch.setattr(policy, "control_reference", lambda _: control)
    monkeypatch.setattr(policy, "full_reference_duration", lambda *args, **kwargs: 380)
    plan = policy.paired_tail_checkpoint_plan(root, work, state, deadline, reason, now=now)
    assert plan["checkpoint"] == arm["checkpoint"] and plan["end"] == 1008250
    control[steps[1]]["loss"] = .680
    save_pair()
    assert policy.paired_tail_checkpoint_plan(root, work, state, deadline, reason, now=now)["end"] == 1008500
    control[steps[2]]["loss"] = .680
    save_pair()
    assert policy.paired_tail_checkpoint_plan(root, work, state, deadline, reason, now=now) is None
    control[steps[1]]["loss"], control[steps[2]]["loss"] = .685, .687
    save_pair()
    compute = SimpleNamespace(deadline=deadline, checkpoint=lambda: deadline - now)
    monkeypatch.setattr(policy, "meter_stamp", lambda *args: {"occupied_seconds": 0.})
    monkeypatch.setattr(policy, "charged_since", lambda *args: 500.)

    def continue_cut(root, state, recipe, compute, trial, end, minimum_net, time_left):
        assert state["checkpoint"] == anchor and trial == arm and end == plan["end"]
        assert minimum_net == request["minimum_net"] and time_left() == 750
        return {**arm, "checkpoint": "continued cut", "step": end}

    monkeypatch.setattr(policy, "continue_saved_split", continue_cut)
    monkeypatch.setattr(policy, "qualify", lambda *args: args[2]["checkpoint"] == anchor)
    monkeypatch.setattr(policy, "publish_post_stop_split", lambda *args, **kwargs: (args[2], kwargs))
    parent, publication = policy.run_paired_tail_trial(root, work, state, recipe, compute, None, plan)
    assert parent == state and publication == {"calibration_source": anchor, "saved_reference": True, "extension_from": 1008000}


def test_switched_recovery_applies_plain_ce_to_both_saved_masks(policy, tmp_path, monkeypatch):
    now = time.time()
    parent, control = tmp_path / "control", tmp_path / "continued_control"
    arm = {"checkpoint": str(tmp_path / "cut/ckpt/start"), "net": 1362400, "run": "cut"}
    directory = tmp_path / "recovered"
    directory.mkdir()
    policy.record(directory / "arm.json", arm)
    request = {"cycle": 380, "anchor_step": 1005250, "minimum_net": 1335152, "anchor_checkpoint": "anchor"}
    policy.record(tmp_path / policy.RECOVERED_ANCHOR_PLAN, request)
    plan = {"source": "accepted", "anchor_checkpoint": "anchor", "failed_match": "failed match", "plain_ce": False,
            "arm_directory": str(directory), "start": 1008000, "end": 1008750, "allowance": 1550,
            "arm_seconds": 1662, "checkpoint": arm["checkpoint"], "switch_to_plain": True,
            "reference_checkpoint": str(parent)}
    settings = {"training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    continued_cut = tmp_path / "continued_cut/ckpt/end"
    monkeypatch.setattr(policy, "paired_tail_checkpoint_plan", lambda *a, **k: plan if k["switch_to_plain"] else None)
    monkeypatch.setattr(policy, "meter_stamp", lambda *args: {"occupied_seconds": 0.})
    monkeypatch.setattr(policy, "charged_since", lambda *args: 900.)

    def continue_cut(root, state, recipe, compute, trial, end, minimum, time_left):
        assert recipe["bounded_label_smoothing"] == 0. and trial == arm
        assert end == 1008750 and minimum == 1335152
        return {**arm, "checkpoint": str(continued_cut), "step": end}

    def train_control(name, root, source, selection, start, updates, **options):
        assert name == "fast_c380_bounded_switched_ce_control_1008000_1008750"
        assert (source, selection, start, updates) == (parent, None, 1008000, 750)
        assert options["training_options"]["label_smoothing"] == 0.
        assert options["training_options"]["step_lr"] == (1006500, 7.5e-6)
        return control

    monkeypatch.setattr(policy, "continue_saved_split", continue_cut)
    monkeypatch.setattr(policy, "train", train_control)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda a, b: (a, b) == (parent, control))
    monkeypatch.setattr(policy, "holdout", lambda path: {s: {"loss": .634, "top1": .839} for s in (1008250, 1008500, 1008750)})
    monkeypatch.setattr(policy, "publish_post_stop_split", lambda *args, **kwargs: args[3])
    state = {"checkpoint": "accepted"}
    compute = SimpleNamespace(deadline=now + 18000, checkpoint=lambda: 18000)
    production = policy.run_paired_tail_trial(tmp_path, tmp_path, state, settings, compute, None, plan)
    assert production["post_stop_recovery_smoothing"] == 0. and "bounded_label_smoothing" not in production
    result = policy.read(tmp_path / "cut_switched_pair.json")
    assert result["passed"] and [row["step"] for row in result["window"]] == [1008250, 1008500, 1008750]


@pytest.mark.parametrize("control_losses, last_failed", [
    ((.623, .626, .626), 0), ((.626, .623, .626), 1), ((.626, .626, .623), 2),
    ((.622, .6221, .626), 1), ((.622, .6221, .6235), 2),
    ((.62163, .62194, .62218), 2), ((.622, .6221, .6222), None), ((.622, .6219, .6235), None),
])
def test_ce_split_continuation_reuses_the_same_schedule_and_two_saved_masks(
    policy, tmp_path, monkeypatch, control_losses, last_failed,
):
    week = importlib.import_module("pruning_week")
    work = tmp_path / "cycle_380"
    directory = work / "bounded_split_early_ce_curvature"
    directory.mkdir(parents=True)
    anchor, cutoff, now = "anchor", 1007750, time.time()
    deadline = now + 37 * 3600
    state = {"cycle": 379, "checkpoint": str(tmp_path / "parent/ckpt/start"), "live_weights": 127425930}
    switch = {"offset": 1000, "value": 0.}
    request = {"anchor_checkpoint": anchor, "anchor_step": 1005250, "minimum_arm_rate": 2.82e6, "minimum_net": 1335152,
               "dose": {"target": 131000}, "cut_cadence": 16, "bounded_label_smoothing": .1,
               "recovery_smoothing_switch": switch, "frozen_pack_directory": str(work / "original_pack")}
    settings = {"recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
                "prunable_weights": 295889472}
    recipe = {**settings, "bounded_label_smoothing": .1, "recovery_smoothing_switch": switch}
    schedule, suffix = policy.control_schedule(recipe, request["anchor_step"])
    reason = "Earlier CE switch failed: matched holdout"
    policy.record(work / policy.EARLY_CE_SPLIT_PLAN, request)
    policy.record(work / policy.EARLY_CE_SPLIT_RESULT, {"source": state["checkpoint"], "reason": reason})
    policy.record(work / "bounded_settings.json", settings)
    policy.record(directory / "phase_clock.json", {"wall_start": now - 1430})
    pack = Path(request["frozen_pack_directory"])
    pack.mkdir()
    policy.record(pack / "calibration.json", {"source": anchor, "sha256": "first-mask"})
    policy.record(pack / "phase_clock.json", {"occupied_seconds": 1000.})
    policy.record(pack / "clock.json", {"occupied_seconds": 1138.})
    arm = {"checkpoint": "candidate", "step": cutoff, "net": 1362400, "finished_at": now,
           "run": "early-cut", "cuts": [{"pos_n": 131000}] * 16, "bounded_cut": {"sha256": "first-mask"}}
    policy.record(directory / "arm.json", arm)
    steps = list(range(cutoff - 500, cutoff + 1, 250))
    history = {s: {"loss": .629, "top1": .836} for s in steps}
    control = {step: {"loss": loss, "top1": .838} for step, loss in zip(steps, control_losses, strict=True)}
    segments = [{"source": anchor, "end": cutoff, "checkpoint": "original control"}]
    policy.record(work / f"bounded_controls{suffix}.json", segments)

    def write_pair():
        passed, window = policy.matched_window(history, control, cutoff)
        policy.record(work / "early-cut_pair.json", {"source": anchor, "checkpoint": arm["checkpoint"],
                      "controls": segments, "first_control_per_step": True, **schedule, "window": window, "passed": passed})

    write_pair()
    monkeypatch.setattr(policy, "early_ce_split_plan", lambda *a, **k: request if k["allow_completed"] else None)

    def endpoint(root, source, directory, request, effective, **options):
        assert effective == recipe
        assert options["frozen_calibration"] == Path(request["frozen_pack_directory"])
        return arm, history

    monkeypatch.setattr(policy, "verified_full_split_endpoint", endpoint)
    monkeypatch.setattr(policy, "verified_control_end", lambda chain, source, matched:
                        chain[-1].get("end", cutoff) if matched == schedule else None)
    continued_control = dict(control)
    monkeypatch.setattr(policy, "control_reference", lambda chain: continued_control if len(chain) > 1 else control)
    monkeypatch.setattr(policy, "full_reference_duration", lambda *a, **k: 500.)
    plan = policy.paired_tail_checkpoint_plan(tmp_path, work, state, deadline, reason, now=now)
    if last_failed is None:
        assert plan is None
        return
    assert plan["ce_split_plan"] == policy.EARLY_CE_SPLIT_PLAN
    assert plan["end"] == cutoff + 250 * (1 + last_failed) and plan["allowance"] == 1550
    assert week.request_post_stop_split(tmp_path, {}, state, reason, deadline)
    assert policy.read(work / policy.CE_SPLIT_TAIL_PLAN) == plan
    compute = SimpleNamespace(deadline=deadline, checkpoint=lambda: deadline - now)
    monkeypatch.setattr(policy, "meter_stamp", lambda *args: {"occupied_seconds": 0.})
    monkeypatch.setattr(policy, "charged_since", lambda *args: 600.)
    new_steps = range(cutoff + 250, plan["end"] + 1, 250)
    continued_cut = {**history, **{step: {"loss": .629, "top1": .836} for step in new_steps}}
    continued_control.update({step: {"loss": .626, "top1": .838} for step in new_steps})
    monkeypatch.setattr(policy, "holdout", lambda path: continued_cut)

    def resume(root, state, recipe, compute, trial, end, minimum, time_left):
        assert state["checkpoint"] == anchor and trial == arm
        assert recipe["recovery_smoothing_switch"] == switch and recipe["bounded_label_smoothing"] == .1
        assert time_left() == 950 and end == plan["end"]
        return {**arm, "checkpoint": str(tmp_path / "continued_cut/ckpt/end"), "step": end, "run": "continued_cut"}

    def qualify(root, work, source, effective, compute, arm, left):
        assert effective == recipe
        passed, window = policy.matched_window(continued_cut, continued_control, arm["step"])
        policy.record(work / "continued_cut_pair.json", {"checkpoint": arm["checkpoint"], "source": anchor,
                      "controls": [*segments, {"end": arm["step"]}], "first_control_per_step": True, "window": window})
        return passed

    monkeypatch.setattr(policy, "continue_saved_split", resume)
    monkeypatch.setattr(policy, "qualify", qualify)
    monkeypatch.setattr(policy, "publish_post_stop_split", lambda *a, **k: (a[2], a[3], k))
    saved_parent, timing, accepted = policy.run_paired_tail_trial(tmp_path, work, state, settings, compute, None, plan)
    assert saved_parent == state and accepted == {"calibration_source": anchor, "saved_reference": True, "extension_from": cutoff}
    assert timing["post_stop_routine_candidate_seconds"] == 1568
    control[steps[last_failed]]["loss"] = .62
    write_pair()
    assert policy.paired_tail_checkpoint_plan(tmp_path, work, state, deadline, reason, now=now) is None


def test_trimmed_ce_split_keeps_more_net_weights_removed_and_reuses_the_saved_control(policy, tmp_path, monkeypatch):
    now = time.time()
    deadline = now + 36 * 3600
    anchor, base_run = 1005250, "fast_c380_full"
    state = {"checkpoint": str(tmp_path / "parent/ckpt/start"), "cycle": 379, "live_weights": 127425930}
    directory = tmp_path / "bounded_split_early_ce_curvature"
    directory.mkdir()
    frozen_pack = tmp_path / "frozen"
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    plan = {"cut_cadence": 16, "dose": dose, "anchor_step": anchor, "minimum_net": 1335152,
            "frozen_pack_directory": str(frozen_pack)}
    reason = "Earlier CE switch failed: matched holdout"
    tail = {"source": state["checkpoint"], "failed_match": reason, "checkpoint": "candidate",
            "net": 1362400, "run": base_run, "start": anchor + 2500, "end": anchor + 3250,
            "arm_directory": str(directory), "reference_checkpoint": "no-cut"}
    policy.record(tmp_path / policy.CE_SPLIT_TAIL_PLAN, {**tail, "admitted_at": now - 1100})
    policy.record(tmp_path / policy.CE_SPLIT_TAIL_RESULT, {"source": state["checkpoint"], "checkpoint": "candidate",
                  "reason": "Saved split continuation failed the absolute holdout gate"})
    policy.record(tmp_path / policy.EARLY_CE_SPLIT_PLAN, plan)
    policy.record(tmp_path / "bounded_settings.json", {"prunable_weights": 295889472})
    policy.record(directory / "arm.json", {"cuts": [{"pos_sum": .006}] * 15 + [{"pos_sum": .01188}],
                  "finished_at": now - 1430, "bounded_cut": {"sha256": "exact"}, "source": "anchor checkpoint"})
    policy.record(directory / "phase_clock.json", {"wall_start": now - 2860})
    monkeypatch.setattr(policy, "paired_tail_checkpoint_plan", lambda *a, **k: tail if k.get("allow_completed") else None)
    monkeypatch.setattr(policy, "holdout", lambda path: {anchor + 2250: {"t": now - 1587}, anchor + 2500: {"t": now - 1478}})
    monkeypatch.setattr(policy, "measured_pack_setup_seconds", lambda *a: 138.)
    new = policy.trimmed_ce_split_plan(tmp_path, tmp_path, state, deadline, reason, now=now)
    assert new["cut_cadence"] == 15 and new["dose"] == dose and new["defrost_ratio"] == .30
    assert new["minimum_net"] == 1375500 and new["control_end"] == anchor + 2250
    assert new["reference_checkpoint"] == "no-cut" and new["calibration_seconds"] == 138.
    assert policy.trimmed_ce_split_plan(tmp_path, tmp_path, state, now + 33 * 3600, reason, now=now) is None
    assert policy.trimmed_ce_split_plan(tmp_path, tmp_path, state, deadline, "different stop", now=now) is None


def test_trimmed_stabilization_keeps_the_mask_after_a_single_absolute_top1_miss(policy, tmp_path, monkeypatch):
    now = time.time()
    deadline = now + 35 * 3600
    anchor, cutoff, control_end = 1005250, 1007500, 1007750
    state = {"cycle": 379, "checkpoint": "accepted", "live_weights": 127425930}
    directory = tmp_path / "bounded_split_trimmed_ce_curvature"
    directory.mkdir()
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    base = {"source": "accepted", "cycle": 380, "anchor_checkpoint": "anchor", "anchor_step": anchor,
            "cut_cadence": 15, "dose": dose, "minimum_net": 1375500, "minimum_arm_rate": 2.8e6,
            "control_end": cutoff, "defrost_ratio": .3, "reference_checkpoint": "no-cut",
            "bounded_label_smoothing": .1, "recovery_smoothing_switch": {"offset": 1000, "value": 0.}}
    settings = {"prunable_weights": 295889472, "max_loss": .70, "min_top1": .835,
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    recipe = {**settings, "recovery_profile": "early", "bounded_label_smoothing": .1,
              "recovery_smoothing_switch": base["recovery_smoothing_switch"]}
    schedule, suffix = policy.control_schedule(recipe, anchor)
    base.update(schedule)
    reason = "Trimmed split failed: absolute holdout"
    arm = {"run": "fast_c380_deadline_bounded_split_trimmed_ce_curvature", "source": "anchor", "step": cutoff,
           "checkpoint": None, "cuts": [{"pos_n": 131000}] * 15, "cut_cadence": 15, "defrost_ratio": .3}
    policy.record(directory / "arm.json", arm)
    policy.record(directory / "phase_clock.json", {"wall_start": now - 1350})
    policy.record(tmp_path / policy.TRIMMED_CE_SPLIT_PLAN, base)
    policy.record(tmp_path / policy.TRIMMED_CE_SPLIT_RESULT, {"source": "accepted", "reason": reason})
    policy.record(tmp_path / "bounded_settings.json", settings)
    policy.record(tmp_path / f"bounded_controls{suffix}.json", [{"checkpoint": "no-cut", "end": control_end}])
    monkeypatch.setattr(policy, "trimmed_ce_split_plan", lambda *a, **k: base if k.get("allow_completed") else None)
    checkpoint = tmp_path / arm["run"] / f"step_{cutoff}"
    checkpoint.mkdir(parents=True)
    (checkpoint / "meta.json").touch()
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, step: checkpoint)
    monkeypatch.setattr(policy, "terminal_recovery", lambda *a: {"status": "trend_stop", "top1_fails": True, "loss_fails": False})
    monkeypatch.setattr(policy, "verified_control_end", lambda segments, source, options: control_end)
    monkeypatch.setattr(policy, "full_reference_duration", lambda *a, **k: 530.)
    monkeypatch.setattr(policy, "compression", lambda *a: 295889472 / 126050430)
    history = {s: {"loss": .624, "top1": top1} for s, top1 in zip((1007000, 1007250, cutoff), (.8351, .8353, .8339), strict=True)}
    monkeypatch.setattr(policy, "holdout", lambda *a: history)
    monkeypatch.setattr(policy, "control_reference", lambda *a: {s: {"loss": .620, "top1": .837} for s in history})
    plan = policy.trimmed_stabilization_plan(tmp_path, tmp_path, state, deadline, reason, now=now)
    assert plan["control_start"] == control_end and plan["end"] == control_end + 750
    assert plan["start"] == cutoff and plan["smoothing"] == .02 and plan["minimum_net"] == 1375500
    history[1007250]["top1"] = .8349
    assert policy.trimmed_stabilization_plan(tmp_path, tmp_path, state, deadline, reason, now=now) is None


@pytest.mark.parametrize("first_gap, first_top1, last_gap, expected", [
    (.005365915, -.0025, .003, True), (.0058, -.0025, .003, False),
    (.00537, -.0051, .003, False), (.00537, -.0025, .0054, False),
    (.005365915, -.0025, .005096535, True),
])
def test_refresh_requires_narrow_loss_misses(policy, first_gap, first_top1, last_gap, expected):
    window = [{"ce_gap": first_gap, "top1_gap": first_top1, "passed": False},
              {"ce_gap": .00346607, "top1_gap": -.0011, "passed": True},
              {"ce_gap": last_gap, "top1_gap": -.0018, "passed": last_gap <= .005}]
    assert policy.refreshable_trimmed_window(window) is expected


def test_earlier_ce_split_keeps_first_mask_and_moves_only_the_recovery_switch(policy, tmp_path, monkeypatch):
    deadline = time.time() + 38 * 3600
    anchor = str(tmp_path / "anchor/ckpt/start")
    first_cut = str(tmp_path / "cut/ckpt/start")
    state = {"checkpoint": str(tmp_path / "accepted/ckpt/start"), "deadline_policy": {}}
    for source in (anchor, first_cut):
        run = Path(source).parents[1]
        run.mkdir()
        policy.record(run / "config.json", {"aug": {"smoothing": .1}})
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    (pack_dir / "calibration.pt").write_bytes(b"first mask")
    late = {"switch_to_plain": True, "checkpoint": first_cut, "failed_match": "late", "run": "cut",
            "start": 1008000, "end": 1008750, "arm_directory": str(pack_dir)}
    policy.record(tmp_path / policy.SWITCHED_CE_TAIL, late)
    policy.record(tmp_path / policy.SWITCHED_CE_TAIL_RESULT, {"source": state["checkpoint"], "checkpoint": first_cut,
                  "reason": "Comparison time allowance exhausted"})
    original = {"cycle": 380, "anchor_checkpoint": anchor, "anchor_step": 1005250, "cut_cadence": 16,
                "control_end": 1008250, "dose": {"target": 131000, "budget": .0084, "risk_cap": .000025}}
    policy.record(tmp_path / policy.RECOVERED_ANCHOR_PLAN, original)
    settings = {"max_loss": .69, "min_top1": .835, "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    policy.record(tmp_path / "bounded_settings.json", settings)
    cuts = {step: {"loss": .625, "top1": .836} for step in (1008250, 1008500, 1008750)}
    refs = {step: {"loss": loss, "top1": .838} for step, loss in zip(cuts, (.622, .622, .619), strict=True)}
    monkeypatch.setattr(policy, "paired_tail_checkpoint_plan", lambda *a, **k: late if k["allow_completed"] else None)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *args: Path(first_cut))
    monkeypatch.setattr(policy, "holdout", lambda path: cuts if path.name.startswith("cut_") else refs)
    plan = policy.early_ce_split_plan(tmp_path, tmp_path, state, deadline)
    assert plan["dose"] == original["dose"] and plan["frozen_pack_directory"] == str(pack_dir)
    assert plan["bounded_label_smoothing"] == .1 and plan["recovery_smoothing_switch"] == {"offset": 1000, "value": 0.}
    assert plan["control_schedule"]["label_smoothing_switch"] == {"step": 1006250, "value": 0.}
    refs[1008750]["loss"] = .614
    assert policy.early_ce_split_plan(tmp_path, tmp_path, state, deadline) is None
    refs[1008750]["loss"] = .619

    def first_pack(root, directory, source, dose, *args, **kwargs):
        assert (directory, source, dose) == (pack_dir, anchor, original["dose"])
        return {"pack": str(pack_dir / "calibration.pt"), "sha256": "first-mask"}

    def split(root, work, state, recipe, compute, request, directory, seconds, **options):
        assert state["checkpoint"] == anchor and seconds == policy.EARLY_CE_SPLIT_SECONDS
        assert options["frozen_pack"]["sha256"] == "first-mask"
        assert recipe["bounded_label_smoothing"] == .1 and recipe["defrost_ratio"] == .35
        assert recipe["recovery_smoothing_switch"] == {"offset": 1000, "value": 0.}
        return {"checkpoint": "candidate"}, 3.2e6

    monkeypatch.setattr(policy, "prepare_pack", first_pack)
    monkeypatch.setattr(policy, "run_full_split_trial", split)
    monkeypatch.setattr(policy, "publish_post_stop_split", lambda *args, **kwargs: args[-2:])
    assert policy.run_early_ce_split(tmp_path, tmp_path, state, settings, SimpleNamespace(deadline=deadline), None, plan) == (
        {"checkpoint": "candidate"}, 3.2e6,
    )


def test_weekly_launcher_authorizes_only_the_verified_early_ce_plan(policy, tmp_path, monkeypatch):
    week = importlib.import_module("pruning_week")
    work = tmp_path / "cycle_380"
    work.mkdir()
    reason = "Recovered-anchor split failed: matched holdout"
    state = {"cycle": 379, "checkpoint": "source"}
    planned = {"source": "source", "cycle": 380, "recovery_smoothing_switch": {"offset": 1000, "value": 0.}}
    policy.record(work / policy.SWITCHED_CE_TAIL, {"failed_match": reason})
    monkeypatch.setattr(policy, "early_ce_split_plan", lambda *args: planned)
    assert week.request_post_stop_split(tmp_path, {}, state, reason, time.time() + 38 * 3600)
    path = work / policy.EARLY_CE_SPLIT_PLAN
    assert policy.read(path) == planned
    assert week.request_post_stop_split(tmp_path, {}, state, reason, time.time() + 38 * 3600)
    policy.record(path, {**planned, "source": "foreign"})
    assert not week.request_post_stop_split(tmp_path, {}, state, reason, time.time() + 38 * 3600)


def test_intermediate_ce_trial_preserves_all_cuts_after_plain_ce_top1_miss(policy, tmp_path, monkeypatch):
    week = importlib.import_module("pruning_week")
    work = tmp_path / "cycle_380"
    arm_dir = work / "bounded_split_early_ce_curvature"
    pack_dir = work / "frozen_pack"
    arm_dir.mkdir(parents=True)
    pack_dir.mkdir()
    deadline = time.time() + 37 * 3600
    anchor, cycle, step = "cut parent", 380, 1005250
    state = {"checkpoint": "accepted", "cycle": 379, "live_weights": 127425930}
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    settings = {"max_loss": .69, "min_top1": .835, "prunable_weights": 295889472,
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    early = {"cycle": cycle, "anchor_checkpoint": anchor, "anchor_step": step, "control_end": step+3000,
             "cut_cadence": 16, "dose": dose, "minimum_net": 1335152, "bounded_label_smoothing": .1,
             "recovery_smoothing_switch": {"offset": 1000, "value": 0.}, "frozen_pack_directory": str(pack_dir)}
    reason = "Earlier CE switch failed: absolute holdout"
    policy.record(work / policy.EARLY_CE_SPLIT_RESULT, {"source": state["checkpoint"], "reason": reason})
    policy.record(work / policy.EARLY_CE_SPLIT_PLAN, early)
    policy.record(work / "bounded_settings.json", settings)
    policy.record(pack_dir / "calibration.json", {"sha256": "original-mask"})
    run = "fast_c380_deadline_bounded_split_early_ce_curvature"
    end = step + 2500
    arm = {"source": anchor, "run": run, "mode": "curvature", "step": end, "target": dose["target"],
           "budget_per_cut": dose["budget"], "cut_cadence": 16, "checkpoint": None,
           "bounded_cut": {"sha256": "original-mask"}, "recovery_smoothing_switch": early["recovery_smoothing_switch"],
           "cuts": [{"step": step + 64 * offset, "pos_n": dose["target"]} for offset in range(16)]}
    policy.record(arm_dir / "arm.json", arm)
    history = {s: {"loss": .634, "top1": .834} for s in (end-500, end-250, end)}
    saved = tmp_path / run / "ckpt" / "step_01007750"
    monkeypatch.setattr(policy, "early_ce_split_plan", lambda *a, **k: early if k["allow_completed"] else None)
    monkeypatch.setattr(policy, "carried_cuts_fit_budget", lambda *args: True)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *args: saved)
    monkeypatch.setattr(policy, "compression", lambda *args: 295889472 / 126063530)
    monkeypatch.setattr(policy, "holdout", lambda *args: history)
    plan = policy.intermediate_ce_split_plan(tmp_path, work, state, deadline)
    assert plan["dose"] == dose and plan["failed_plain_checkpoint"] == str(saved)
    assert plan["recovery_smoothing_switch"] == {"offset": 1000, "value": .05}
    assert plan["control_schedule"]["label_smoothing_switch"] == {"step": step+1000, "value": .05}
    assert week.request_post_stop_split(tmp_path, {}, state, reason, deadline)
    assert policy.read(work / policy.INTERMEDIATE_CE_SPLIT_PLAN) == plan
    history[end]["top1"] = .831
    assert policy.intermediate_ce_split_plan(tmp_path, work, state, deadline) is None
    history[end].update(top1=.834, loss=.68)
    assert policy.intermediate_ce_split_plan(tmp_path, work, state, deadline) is None


def test_plain_ce_switch_is_eligible_only_after_the_full_plain_cut_cannot_deliver(policy, tmp_path):
    start = 1005250
    target, cadence = 131000, 16
    dose = {"target": target}
    request = {"anchor_step": start, "cut_cadence": cadence, "dose": dose, "minimum_net": 1335152}
    init = {"step": start, "kind": "init", "ckpt": "anchor"}
    counts = [131000] * 3 + [114626, 103415, 79159, 77812, 68884, 80012, 69526, 68000, 64000]
    cuts = [{"step": start + 64 * i, "kind": "prune", "pos_n": count, "neg_n": 0, "pos_target": target}
            for i, count in enumerate(counts)]
    returns = [{"step": start + 64 * i + 33, "kind": "defrost", "restored": round(.35 * count)}
               for i, count in enumerate(counts)]
    samples = [{"kind": "holdout", "step": start+offset, "loss": .631, "top1": .836} for offset in (250, 500)]
    smoothed = {row["step"]: {"loss": .699, "top1": .834} for row in samples}
    path = tmp_path / "metrics.jsonl"

    def evidence(n):
        path.write_text("".join(json.dumps(row) + "\n" for row in [init, *cuts[:n], *returns[:n], *samples]))
        return policy.plain_ce_cut_shortfall(path, request, "anchor", smoothed)

    assert evidence(9) is None
    qualified = evidence(12)
    assert qualified["maximum_net"] == sum(counts) - sum(r["restored"] for r in returns) + 4 * target
    assert qualified["cuts"] == 12
    init["ckpt"] = "foreign"
    assert evidence(12) is None
    init["ckpt"] = "anchor"
    samples[1]["top1"] = .825
    assert evidence(12) is None


def test_reduced_dropout_uses_its_own_control_identity(policy):
    settings = {"recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    old, legacy_suffix = policy.control_schedule(settings, 1002750)
    trial, trial_suffix = policy.control_schedule({**settings, "bounded_drop_rate": .1}, 1002750)
    assert old["control_schedule"]["switch"] == trial["control_schedule"]["switch"]
    assert "model_drop_rate" not in old["control_schedule"]
    assert trial["control_schedule"]["model_drop_rate"] == .1
    assert trial_suffix != legacy_suffix


def test_reduced_dropout_trial_preserves_dose_and_requires_a_new_match(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    work.mkdir()
    now = time.time()
    deadline = now + 39 * 3600
    state = {"cycle": 379, "step": 2750, "checkpoint": "parent", "live_weights": 127425930, "deadline_policy": {}}
    settings = {"prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    dose = {"target": 131000, "budget": .0084835303, "risk_cap": .0000256}
    request = {"source": "parent", "cycle": 380, "deadline": deadline, "dose": dose, "cut_cadence": 16,
               "minimum_net": 1335152, "minimum_arm_rate": 2.82e6, "control_end": 5250}
    cut_path = root / "original_cut" / "ckpt" / "step_00005250"
    extension = {"source": "parent", "checkpoint": str(cut_path), "start": 5250, "end": 5750}
    policy.record(work / policy.POST_STOP_SPLIT_PLAN, request)
    policy.record(work / policy.SPLIT_EXTENSION_PLAN, extension)
    policy.record(work / "bounded_settings.json", settings)
    monkeypatch.setattr(policy, "split_extension_plan", lambda *args, **kwargs: extension)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, step: run / "ckpt" / f"step_{step:08d}")
    monkeypatch.setattr(policy, "acceptable", lambda *args: False)
    reason = "Saved split continuation failed the absolute holdout gate"
    assert policy.split_dropout_plan(root, work, state, deadline, "unrelated stop") is None
    plan = policy.split_dropout_plan(root, work, state, deadline, reason)
    assert plan["dose"] == dose and plan["minimum_net"] == request["minimum_net"]
    assert plan["control_end"] == 5750 and plan["bounded_drop_rate"] == .1 and plan["budget_carry"]
    compute = SimpleNamespace(deadline=deadline, checkpoint=lambda: deadline - now, occupied_seconds=10)

    def pack(root, directory, source, requested, compute, time_left, **options):
        assert requested == dose and options == {"block": True, "curvature": True, "model_drop_rate": .1}
        return {"sha256": "new pack"}

    def cut(root, work, state, recipe, compute, label, mode, budget, target, *, bounded_cut, timeout):
        assert recipe["bounded_drop_rate"] == .1 and recipe["recovery_ceiling_updates"] == 3000
        assert (mode, budget, target) == ("curvature", dose["budget"], dose["target"])
        assert bounded_cut["budget_carry"] is True
        return {"finished_at": now + 1300, "checkpoint": "candidate", "net": 1362400, "cuts": [{"pos_n": 131000}] * 16}

    def qualify(root, work, state, recipe, compute, arm, time_left):
        assert recipe["bounded_drop_rate"] == .1 and arm["checkpoint"] == "candidate"
        return False

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", cut)
    monkeypatch.setattr(policy, "qualify", qualify)
    monkeypatch.setattr(policy, "publish_post_stop_split", lambda *args: pytest.fail("unmatched endpoint must not publish"))
    with pytest.raises(policy.QualityStop, match="matched holdout"):
        policy.run_split_dropout(root, work, state, settings, compute, None, plan)
    assert policy.split_dropout_plan(root, work, state, deadline, reason) is None


def test_terminal_split_requires_exact_completed_control_and_is_consumed_on_failure(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_380"
    work.mkdir()
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    state = {"cycle": 379, "step": 1002750, "checkpoint": "parent", "live_weights": 127425930,
             "deadline_policy": {"active": "curvature", "dose": dose}}
    settings = {"pace_driven_pruning": True, "prunable_weights": 295889472,
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6, "max_loss": .69, "min_top1": .835}
    now = time.time()
    deadline = now + 40 * 3600
    original = {"source": "parent", "cycle": 380, "pace_trial": {"recovery_profile": "early"}}
    blocker = work / "bounded_blocker.json"
    policy.record(blocker, {"source": "parent", "reason": "Comparison limit"})
    stop = f"Bounded pruning has no qualified branch: Comparison limit. See {blocker}"
    policy.record(work / "bounded_plan.json", original)
    policy.record(work / "bounded_settings.json", settings)
    early = {"run": "early", "step": 1005250, "checkpoint": "earlier"}
    monkeypatch.setattr(policy, "saved_early_endpoint", lambda *args: early)
    monkeypatch.setattr(policy, "recent", lambda *args: [])
    monkeypatch.setattr(policy, "routine_cycles", lambda *args: [])
    split = {**dose, "target": 131000, "budget": dose["budget"] / 2}
    monkeypatch.setattr(policy, "expanded_split_proposal", lambda *args, **kwargs: (
        split, {"minimum_net": 1335152, "minimum_arm_rate": 2.8e6, "cut_cadence": 16},
    ))
    control_run = tmp_path / "control"
    control_path = control_run / "ckpt" / "step_01005250"
    control_path.mkdir(parents=True)
    (control_path / "meta.json").write_text('{"step":1005250}')
    for name in ("model", "optimizer", "scheduler", "collector", "halt"):
        (control_path / f"{name}.pt").write_bytes(b"complete fixture")
    schedule, suffix = policy.control_schedule({**settings, "recovery_profile": "early"}, state["step"])
    controls = [{"source": "parent", "checkpoint": str(control_path), "end": 1005250,
                 "mask_positions_verified": True, **schedule}]
    policy.record(work / f"bounded_controls{suffix}.json", controls)
    steps = (1004750, 1005000, 1005250)
    matched = [{"step": step, "ce_gap": gap, "top1_gap": -.001, "passed": gap <= .005}
               for step, gap in zip(steps, (.00513, .00688, .00214), strict=True)]
    receipt = {"source": "parent", "checkpoint": "earlier", "passed": False, "window": matched,
               "controls": controls, **schedule}
    policy.record(work / "early_pair.json", receipt)
    monkeypatch.setattr(policy, "holdout", lambda *args: {
        step: {"loss": .685, "top1": .84, "t": now + 110 * i} for i, step in enumerate(steps)
    })
    request = policy.post_stop_split_plan(tmp_path, work, state, settings, deadline, stop, now=now)
    assert request["dose"] == split and request["control_end"] == 1005250
    assert request["source"] == state["checkpoint"] and request["deadline"] == deadline
    assert policy.post_stop_split_plan(tmp_path, work, state, settings, deadline, "unrelated stop", now=now) is None
    monkeypatch.setattr(policy, "completed_block_comparison", lambda *args: ("completed block failed", 14))
    policy.record(work / "bounded_clock.json", {"occupied_seconds": 1000})
    policy.record(tmp_path / "compute.json", {"occupied_seconds": 7200})
    earlier = policy.post_stop_split_plan(tmp_path, work, state, settings, deadline, None, now=now, before_reduction=True)
    assert earlier["before_reduction"] and earlier["original_stop"] == "completed block failed"
    assert earlier["original_allowance_left"] == 1000
    assert earlier["minimum_fallback_seconds"] == 1540
    policy.record(tmp_path / "compute.json", {"occupied_seconds": 5000})
    assert policy.post_stop_split_plan(tmp_path, work, state, settings, deadline, None, now=now, before_reduction=True) is None
    policy.record(tmp_path / "compute.json", {"occupied_seconds": 7200})
    monkeypatch.setattr(policy, "completed_block_comparison", lambda *args: ("completed block awaiting matching", 13))
    waiting = policy.post_stop_split_plan(tmp_path, work, state, settings, deadline, None, now=now, before_reduction=True)
    assert waiting["original_stop"] == "completed block awaiting matching" and waiting["minimum_fallback_seconds"] == 1430
    policy.record(tmp_path / "compute.json", {"occupied_seconds": 6700})
    assert policy.post_stop_split_plan(tmp_path, work, state, settings, deadline, None, now=now, before_reduction=True) is None
    policy.record(tmp_path / "compute.json", {"occupied_seconds": 7200})
    policy.record(work / "bounded_controls.json", [{}])
    assert policy.post_stop_split_plan(tmp_path, work, state, settings, deadline, None, now=now, before_reduction=True) is None
    matched[1]["ce_gap"] = .008
    policy.record(work / "early_pair.json", receipt)
    assert policy.post_stop_split_plan(tmp_path, work, state, settings, deadline, stop, now=now) is None
    matched[1]["ce_gap"] = .00688
    policy.record(work / "early_pair.json", receipt)
    policy.record(work / "bounded_post_stop_split_result.json", {"passed": False})
    assert policy.post_stop_split_plan(tmp_path, work, state, settings, deadline, stop, now=now) is None


def test_paired_qualification_with_saved_control_never_extends_it(policy, tmp_path, monkeypatch):
    state = {"cycle": 379, "step": 1002750, "checkpoint": str(tmp_path / "parent")}
    settings = {"training_lr": 1.5e-5, "extension_lr": 7.5e-6, "recovery_profile": "early"}
    schedule, suffix = policy.control_schedule(settings, state["step"])
    end = 1005250
    control_checkpoint = str(tmp_path / "control/ckpt/step_01005250")
    segment = {"source": state["checkpoint"], "checkpoint": control_checkpoint, "end": end, "mask_positions_verified": True,
               **schedule}
    policy.record(tmp_path / f"bounded_controls{suffix}.json", [segment])
    monkeypatch.setattr(policy, "train", lambda *args, **kwargs: pytest.fail("must reuse the same control"))
    monkeypatch.setattr(policy, "holdout", lambda *args: {
        step: {"loss": .685, "top1": .84} for step in (end - 500, end - 250, end)
    })
    arm = {"run": "candidate", "checkpoint": str(tmp_path / "candidate/ckpt/model"), "step": end}
    assert policy.qualify(tmp_path, tmp_path, state, settings, None, arm, None, existing_only=True)
    assert not policy.qualify(tmp_path, tmp_path, state, settings, None,
                              {**arm, "run": "too_late", "step": end + 250}, None, existing_only=True)


@pytest.mark.parametrize("paired", [False, True])
def test_terminal_split_dispatch_keeps_original_cycle_clock_and_does_not_repeat_rejection(
    policy, tmp_path, monkeypatch, paired,
):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    deadline = now + 40 * 3600
    state = {"cycle": 379, "step": 1002750, "checkpoint": "parent", "accepted_at": now - 7200,
             "deadline_policy": {"active": "curvature"}}
    settings = {"mode": "moving", "recovery_profile": "baseline", "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    work = tmp_path / "cycle_380"
    work.mkdir()
    clock = work / "bounded_clock.json"
    original_clock = {"occupied_seconds": 1234.5}
    policy.record(clock, original_clock)
    blocker = work / "bounded_blocker.json"
    policy.record(blocker, {"source": "parent", "reason": "Comparison limit"})
    schedule, _ = policy.control_schedule({**settings, "recovery_profile": "early"}, state["step"])
    dose = {"target": 131000, "budget": .0084835303, "risk_cap": .0000256}
    plan = {"source": "parent", "cycle": 380, "deadline": deadline, "dose": dose, "control_end": 1005250,
            "original_stop": f"Bounded pruning has no qualified branch: Comparison limit. See {blocker}",
            "cut_cadence": 16, "minimum_net": 1335152, "minimum_arm_rate": 2.8e6, **schedule}
    policy.record(work / policy.POST_STOP_SPLIT_PLAN, plan)
    calls = []

    def pack(root, directory, source, tier, compute, left, **options):
        assert tier == dose and source == state["checkpoint"] and options == {"block": True, "curvature": True}
        path = directory / "calibration.pt"
        policy.record(path.with_suffix(".json"), {"initial_cut": {"pos_n": dose["target"]}})
        return {"pack": str(path), "sha256": "exact", "risk_cap": tier["risk_cap"]}

    def arm(root, work, state, recipe, compute, label, mode, budget, target, *, bounded_cut, timeout):
        calls.append(label)
        assert recipe["recovery_ceiling_updates"] == 2500 and recipe["recovery_profile"] == "early"
        assert (budget, target, mode) == (dose["budget"], dose["target"], "curvature")
        cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": dose["risk_cap"]} for _ in range(16)]
        return {"checkpoint": "winner", "cut_cadence": 16, "cuts": cuts, "finished_at": now + 1500,
                "net": 1362400, "run": label, "step": 1005250}

    def qualify(*args, existing_only=False):
        assert existing_only
        return paired

    def publish(root, work, state, settings, compute, used_clock, rows, plan, arm, accepted_policy):
        assert used_clock == clock and policy.read(clock) == original_clock
        assert plan["wall_start"] == state["accepted_at"] and accepted_policy["cut_cadence"] == 16
        assert accepted_policy["recovery_profile"] == "early"
        return accepted_policy

    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    monkeypatch.setattr(policy, "recent", lambda *args: [])
    monkeypatch.setattr(policy, "publish", publish)
    with meter.ComputeBudget(tmp_path / "ledger.json", 10000, deadline=deadline) as compute:
        if paired:
            accepted = policy.run_cycle(tmp_path, work, state, settings, compute)
            assert accepted["dose"] == dose and accepted["post_stop_split"]["candidate_rate"] > 3e6
        else:
            for _ in range(2):
                with pytest.raises(policy.QualityStop, match="Terminal split failed|terminal split failed"):
                    policy.run_cycle(tmp_path, work, state, settings, compute)
            assert policy.read(work / policy.POST_STOP_SPLIT_RESULT)["passed"] is False
    assert calls == ["bounded_post_stop_split_curvature"]


@pytest.mark.parametrize(("cadence", "minimum"), [(16, 1750), (20, 2000)])
def test_control_coverage_caps_the_real_training_recipe_without_relaxing_quality(policy, tmp_path, monkeypatch, cadence, minimum):
    fast = importlib.import_module("fast_pruning")
    start = 1002750
    parent = tmp_path / f"step_{start:08d}"
    settings = {"max_loss": .69, "min_top1": .835, "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
                "recovery_profile": "early", "cut_cadence": cadence, "recovery_ceiling_updates": 2500,
                "bounded_cut": {"method": "curvature"}, "bounded_budget_per_cut": .03}

    def train(name, root, source, selection, step, steps, **kwargs):
        gate = kwargs["training_options"]["gate"]
        assert gate.min_steps == minimum
        assert kwargs["moving_budget"] == .03
        assert steps == 2500 and kwargs["training_options"]["step_lr"] == (start + 1250, 7.5e-6)
        history = {start + offset: {"loss": .701, "top1": .84} for offset in range(1500, 2501, 250)}
        assert gate.decision(history, start, start + 2250, 250) is None
        assert gate.decision(history, start, start + 2500, 250)["status"] == "plateau"
        passing = {key: {"loss": .685, "top1": .84} for key in history}
        assert gate.decision(passing, start, start + 2500, 250)["status"] == "passed"
        return tmp_path / f"step_{step+steps:08d}"

    monkeypatch.setattr(fast, "train", train)
    monkeypatch.setattr(fast, "terminal_recovery", lambda *args: {"status": "plateau", "offset": 1000, "censored": False})
    horizon = {"step": start, "recipe": {"recovery_profile": "early", "recovery_ceiling_updates": 2500}, "planned_steps": 1250}
    winner, step, run, reason = fast.recover_in_process("test", tmp_path, parent, start, settings, .034, horizon)
    assert winner is None and step == start + 2500 and reason == "integrated_plateau"
    assert fast.recovery_summary(horizon, run, step, reason)["outcome"]["offset"] == 500


@pytest.mark.parametrize(("delay", "ceiling"), [(1000, 1750), (3000, 4000)])
def test_saved_average_control_bounds_all_confirmation_steps(policy, tmp_path, monkeypatch, delay, ceiling):
    fast = importlib.import_module("fast_pruning")
    start = 1021250
    steps = [start + offset for offset in range(delay + 250, ceiling + 1, 250)]
    reference = [{"step": step, "loss": .617, "top1": .839} for step in steps]
    settings = {"max_loss": .69, "min_top1": .835, "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
                "recovery_profile": "low", "cut_cadence": 15, "recovery_ceiling_updates": ceiling,
                "bounded_cut": {"method": "curvature"}, "bounded_budget_per_cut": .05,
                "adaptive_cut_target": 100000, "negative_budget": 0., "moving_recovery_average_offset": delay,
                "recovery_weight_average_every": 250, "paired_holdout": reference, "stop_infeasible_recovery": True}

    def train(name, root, source, selection, step, count, **kwargs):
        options = kwargs["training_options"]
        gate = options["gate"]
        assert count == ceiling and options["moving_recovery_average_offset"] == delay
        assert gate.min_steps == delay + 750 and gate.max_loss == .69 and gate.min_top1 == .835
        history = {s: {"loss": .620, "top1": .837} for s in steps}
        history[steps[0]]["loss"] = .624
        if len(steps) == 3:
            assert gate.decision(history, start, steps[0], 250)["status"] == "trend_stop"
            history[steps[0]]["loss"] = .620
        else:
            assert gate.decision(history, start, steps[-2], 250)["status"] == "continue"
        assert gate.decision(history, start, steps[-1], 250)["status"] == "passed"
        return root / f"step_{step+count:08d}"

    monkeypatch.setattr(fast, "train", train)
    monkeypatch.setattr(fast, "terminal_recovery", lambda *args: {"status": "passed"})
    monkeypatch.setattr(fast, "acceptable", lambda *args: True)
    parent, horizon = tmp_path / f"step_{start:08d}", {"planned_steps": 1250}
    assert fast.recover_in_process("test", tmp_path, parent, start, settings, .05, horizon)[1] == start + ceiling
    with pytest.raises(ValueError, match="Fixed-control coverage"):
        fast.recover_in_process("test", tmp_path, parent, start, {**settings, "paired_holdout": None}, .05, horizon)


def test_pending_acceptance_replays_the_reported_offset_from_the_training_anchor(policy, tmp_path, monkeypatch):
    fast = importlib.import_module("fast_pruning")
    anchor, end = 1021250, 1023000
    source = tmp_path / "anchor" / "ckpt" / f"step_{anchor:08d}"
    previous = tmp_path / "previous" / "ckpt" / "step_01012750"
    run = tmp_path / "candidate"
    candidate = run / "ckpt" / f"step_{end:08d}"
    candidate.mkdir(parents=True)
    terminal = {"status": "passed", "offset": 1000, "censored": False}
    score = {"step": end, "kind": "holdout", "loss": .625, "top1": .839}
    monkeypatch.setattr(fast, "complete_checkpoint", lambda path, step: candidate)
    monkeypatch.setattr(fast, "holdout", lambda path: {end: score})
    monkeypatch.setattr(fast, "compression", lambda path, step: 2.4)
    monkeypatch.setattr(fast, "acceptable", lambda *args: True)
    monkeypatch.setattr(fast, "terminal_recovery", lambda path, step: terminal)
    recipe = {"max_loss": .69, "min_top1": .835, "recovery_profile": "low", "recovery_ceiling_updates": 1750}
    horizon = fast.recovery_summary({"source": str(source), "step": anchor, "recipe": recipe}, run, end, "base_accepted")
    assert horizon["outcome"]["offset"] == -250
    work = tmp_path / "cycle_383"
    work.mkdir()
    state = {"initial": "initial", "cycle": 382, "step": 1012750, "checkpoint": str(previous)}
    pending = {"initial": "initial", "cycle": 383, "step": end, "previous_checkpoint": str(previous),
               "checkpoint": str(candidate), "holdout": score, "compression": 2.4, "recovery_horizon": horizon}
    policy.record(work / "accepted.json", pending)
    assert fast.pending_dynamic_acceptance(work, state) == pending

    horizon["outcome"]["offset"] += 250
    policy.record(work / "accepted.json", pending)
    with pytest.raises(RuntimeError, match="Pending acceptance differs"):
        fast.pending_dynamic_acceptance(work, state)


def test_saved_split_count_miss_requires_actual_pace_and_all_three_quality_checks(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    label = "bounded_post_stop_split_curvature"
    directory = work / label
    directory.mkdir(parents=True)
    run = root / f"fast_c380_deadline_{label}"
    endpoint = run / "ckpt" / "step_01005250"
    endpoint.mkdir(parents=True)
    (endpoint / "meta.json").write_text('{"step":1005250}')
    for key in ("model", "optimizer", "scheduler", "collector", "halt"):
        (endpoint / f"{key}.pt").write_bytes(b"complete fixture")
    now = time.time()
    deadline = now + 39 * 3600
    state = {"cycle": 379, "step": 1002750, "checkpoint": "parent", "live_weights": 127425930, "net_removed": 1120970}
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    policy.record(work / "bounded_settings.json", settings)
    schedule, suffix = policy.control_schedule({**settings, "recovery_profile": "early"}, state["step"])
    dose = {"target": 131000, "budget": .0084835303, "risk_cap": .0000256}
    request = {"source": "parent", "cycle": 380, "deadline": deadline, "dose": dose,
               "minimum_net": 1335152, "minimum_arm_rate": 2.82e6, "cut_cadence": 16, "control_end": 1005250, **schedule}
    policy.record(work / policy.POST_STOP_SPLIT_PLAN, request)
    reason = "Bounded terminal split failed: throughput"
    policy.record(work / policy.POST_STOP_SPLIT_RESULT, {"source": "parent", "run": run.name, "reason": reason, "passed": False})
    policy.record(directory / "phase_clock.json", {"wall_start": now - 1599})
    cap = {"method": "curvature", "risk_cap": dose["risk_cap"], "sha256": "exact"}
    policy.record(directory / "calibration.json", {"sha256": "exact"})
    cuts = [{"step": state["step"] + i * 64, "pos_n": dose["target"] - bool(i), "pos_sum": dose["budget"]}
            for i in range(16)]
    arm = {"source": "parent", "run": run.name, "checkpoint": str(endpoint), "bounded_cut": cap, "step": 1005250,
           "net": 1332983, "finished_at": now, "mode": "curvature", "cuts": cuts, "budget_per_cut": dose["budget"],
           "target": dose["target"], "cut_cadence": 16, "recovery_profile": "early"}
    policy.record(directory / "arm.json", arm)
    policy.record(work / f"bounded_controls{suffix}.json", [{"source": "parent"}])
    monkeypatch.setattr(policy, "verified_control_end", lambda *args: 1005250)
    monkeypatch.setattr(policy, "compression", lambda *args: settings["prunable_weights"] / (state["live_weights"] - arm["net"]))
    steps = (1004750, 1005000, 1005250)
    stats = {step: {"loss": .685, "top1": .839} for step in steps}
    controls = {step: {"loss": .683, "top1": .84} for step in steps}
    monkeypatch.setattr(policy, "holdout", lambda *args: stats)
    monkeypatch.setattr(policy, "control_reference", lambda *args: controls)
    result = policy.saved_split_count_miss(root, work, state, deadline, reason, now=now)
    assert result[:2] == (arm, pytest.approx(3e6, rel=.05))
    assert len(result[2]) == 3 and all(row["passed"] for row in result[2])
    blocker = work / "bounded_blocker.json"
    policy.record(blocker, {"source": "parent", "reason": "Comparison limit"})
    request["original_stop"] = f"Bounded pruning has no qualified branch: Comparison limit. See {blocker}"
    state.update(deadline_policy={"active": "curvature"}, accepted_at=now - 8000)
    cycle_clock = work / "bounded_clock.json"
    monkeypatch.setattr(policy, "prepare_pack", lambda *args, **kwargs: pytest.fail("must reuse the saved endpoint"))
    monkeypatch.setattr(policy, "qualify", lambda *args, existing_only=False: existing_only)

    def publish(root, work, state, settings, compute, clock, rows, plan, chosen, accepted_policy):
        assert clock == cycle_clock and plan["wall_start"] == state["accepted_at"] and chosen == arm
        return accepted_policy

    monkeypatch.setattr(policy, "publish", publish)
    published = policy.run_post_stop_split(root, work, state, settings, SimpleNamespace(deadline=deadline), cycle_clock, request)
    assert published["post_stop_split"]["accepted_after_count_miss"]
    assert policy.read(work / policy.POST_STOP_SPLIT_RESULT)["passed"] is False
    controls[steps[0]]["loss"] = .679
    assert policy.saved_split_count_miss(root, work, state, deadline, reason, now=now) is None
    controls[steps[0]]["loss"] = .683
    stats[steps[0]]["top1"] = .834
    assert policy.saved_split_count_miss(root, work, state, deadline, reason, now=now) is None
    stats[steps[0]]["top1"] = .839
    policy.record(directory / "phase_clock.json", {"wall_start": now - 1900})
    assert policy.saved_split_count_miss(root, work, state, deadline, reason, now=now) is None


def test_split_extension_requires_a_close_final_pair_and_keeps_the_full_cut(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_380"
    directory = work / "bounded_post_stop_split_curvature"
    directory.mkdir(parents=True)
    state = {"cycle": 379, "step": 2750, "checkpoint": "parent", "live_weights": 127425930, "net_removed": 1120970}
    settings = {"prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    policy.record(work / "bounded_settings.json", settings)
    schedule, suffix = policy.control_schedule({**settings, "recovery_profile": "early"}, state["step"])
    now = time.time()
    deadline = now + 39 * 3600
    dose = {"target": 131000, "budget": .0084835303, "risk_cap": .0000256}
    request = {"source": "parent", "cycle": 380, "deadline": deadline, "dose": dose,
               "minimum_net": 1335152, "minimum_arm_rate": 2.82e6, "cut_cadence": 16, "control_end": 5250, **schedule}
    policy.record(work / policy.POST_STOP_SPLIT_PLAN, request)
    reason = "Bounded terminal split failed: quality"
    name = "fast_c380_deadline_bounded_post_stop_split_curvature"
    policy.record(work / policy.POST_STOP_SPLIT_RESULT, {"source": "parent", "run": name, "reason": reason, "passed": False})
    policy.record(directory / "phase_clock.json", {"wall_start": now - 1599})
    policy.record(directory / "calibration.json", {"sha256": "exact"})
    cuts = [{"step": 2750 + i * 64, "pos_n": dose["target"] - bool(i), "pos_sum": dose["budget"]}
            for i in range(16)]
    arm = {"source": "parent", "run": name, "checkpoint": None, "step": 5250, "reason": "integrated_trend_stop",
           "finished_at": now, "mode": "curvature", "cuts": cuts, "budget_per_cut": dose["budget"],
           "target": dose["target"], "cut_cadence": 16, "recovery_profile": "early",
           "bounded_cut": {"method": "curvature", "risk_cap": dose["risk_cap"], "sha256": "exact"},
           "recovery": {"attempt": 0}}
    policy.record(directory / "arm.json", arm)
    policy.record(work / f"bounded_controls{suffix}.json", [{"end": 5250}])
    monkeypatch.setattr(policy, "verified_control_end", lambda *args: 5250)
    checkpoint = root / name / "ckpt" / "step_00005250"
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *args: checkpoint)
    net = 1332983
    monkeypatch.setattr(policy, "compression", lambda *args: settings["prunable_weights"] / (state["live_weights"] - net))
    stats = {step: {"step": step, "loss": .686, "top1": .836} for step in range(2750, 5251, 250)}
    stats[5000]["loss"] = .695
    reference = {step: {"loss": .683, "top1": .839} for step in stats}
    monkeypatch.setattr(policy, "holdout", lambda *args: stats)
    monkeypatch.setattr(policy, "control_reference", lambda *args: reference)

    plan = policy.split_extension_plan(root, work, state, deadline, reason, now=now)
    assert plan["checkpoint"] == str(checkpoint)
    assert plan["end"] == 5750 and plan["net"] == net
    stats[5250]["loss"] = .689
    assert policy.split_extension_plan(root, work, state, deadline, reason, now=now) is None
    stats[5250]["loss"] = .686
    net = 1300000
    assert policy.split_extension_plan(root, work, state, deadline, reason, now=now) is None
    net = 1332983
    endpoint = root / f"{name}_tail_5750" / "ckpt" / "step_00005750"
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, step: endpoint if step == 5750 else checkpoint)
    outcome = {"status": "passed", "offset": 1000}
    monkeypatch.setattr(policy, "terminal_recovery", lambda *args: outcome)
    monkeypatch.setattr(policy, "acceptable", lambda *args: True)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda before, after: (before, after) == (checkpoint, endpoint))
    compute = SimpleNamespace(deadline=deadline, checkpoint=lambda: deadline - now, occupied_seconds=10)

    def train(name, root, source, selection, start, steps, **kwargs):
        assert name == endpoint.parents[1].name
        assert (source, selection, start, steps, kwargs["lr"]) == (checkpoint, None, 5250, 500, 1.5e-5)
        assert kwargs["training_options"]["step_lr"] == (4000, 7.5e-6)
        assert kwargs["training_options"]["recovery_prefix"]["holdout"] == list(stats.values())
        assert kwargs["training_options"]["gate"].min_steps == 3000
        return endpoint

    monkeypatch.setattr(policy, "train", train)
    monkeypatch.setattr(policy, "qualify", lambda *args: False)
    with pytest.raises(policy.QualityStop, match="matched holdout gate"):
        policy.extend_post_stop_split(root, work, state, settings, compute, None, request, plan)
    monkeypatch.setattr(policy, "qualify", lambda *args: True)
    monkeypatch.setattr(policy, "publish_post_stop_split", lambda *args, **kwargs: (args[-2], kwargs))
    chosen, publication = policy.extend_post_stop_split(root, work, state, settings, compute, None, request, plan)
    assert (chosen["checkpoint"], chosen["net"], chosen["recovery"]["outcome"]) == (str(endpoint), net, outcome)
    assert publication == {"extension_from": 5250}


def test_qualified_recovery_profile_is_frozen_for_later_routine_cycles(policy, tmp_path, monkeypatch):
    now = time.time()
    dose = {"target": 219884, "budget": .016967, "risk_cap": .0000256}
    state = {"cycle": 7, "checkpoint": "parent", "live_weights": 134000000, "accepted_at": now,
             "deadline_policy": {"bounded": True, "active": "block", "dose": dose, "recovery_profile": "early",
                                 "last_comparison": now, "wins": 1, "failures": [], "recovery_profile_changed_cycle": 7}}
    monkeypatch.setattr(policy, "hour_at", lambda *args: {"on_pace": False, "stalled": False, "required": 2.67e6})
    settings = {"pace_driven_pruning": True, "recovery_profile": "baseline", "prunable_weights": 295889472}
    frozen = policy.cycle_plan(tmp_path, tmp_path, state, settings, SimpleNamespace(deadline=now+3600))
    assert frozen["recovery_profile"] == "early" and frozen["dose"] == dose
    assert frozen["methods"] == ["block"] and not frozen["compare"]


@pytest.mark.parametrize("promoted", [False, True])
@pytest.mark.parametrize("rescue_result", ["passed", "quality", "underfill", "child_exit"])
def test_pace_recovery_tries_another_selector_at_the_qualified_dose_first(
    policy, tmp_path, monkeypatch, promoted, rescue_result,
):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    dose = {"target": 200, "budget": .004, "risk_cap": .001}
    bigger = {"target": 250, "budget": .006, "risk_cap": .001}
    state = {"cycle": 7, "checkpoint": "parent", "live_weights": 130000, "deadline_policy": {
        "bounded": True, "active": "block", "wins": 2, "dose": dose, "last_comparison": now}}
    work = tmp_path / "cycle_008"
    work.mkdir()
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 295889472}
    plan = {"dose": bigger if promoted else dose, "methods": ["block"], "compare": promoted,
            "failures": [], "pace_driven": True, "pace_trial": (
                {"incumbent": {"dose": dose, "method": "block"}} if promoted else None)}
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    monkeypatch.setattr(policy, "charged_since", lambda *args: 100.)
    calls = []
    arms = {}

    def pack(root, directory, source, tier, compute, left, **options):
        assert source == state["checkpoint"]
        return {"pack": str(directory), "sha256": directory.name, "risk_cap": tier["risk_cap"]}

    def arm(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        if label in arms:
            return arms[label]
        calls.append((label, target, budget))
        if "rescue" in label and rescue_result == "child_exit":
            raise subprocess.CalledProcessError(1, ["train"])
        if "smaller" in label and rescue_result == "child_exit" and sum(call[0] == label for call in calls) == 1:
            raise InterruptedError("restart after saved rescue rejection")
        count = 60 if "rescue" in label and rescue_result == "underfill" else target
        checkpoint = label if "rescue" in label or "smaller" in label else None
        arms[label] = {"run": label, "checkpoint": checkpoint, "mode": method, "seconds": 50., "net": 5 * count,
                       "cuts": [{"pos_n": count, "pos_sum": budget * count / target, "pos_rms_ceiling": .001} for _ in range(8)]}
        return arms[label]

    def qualify(root, work, state, settings, compute, candidate, left):
        return rescue_result == "passed" if candidate["mode"] == "curvature" else "smaller" in candidate["run"]

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    with meter.ComputeBudget(tmp_path / "meter.json", 10_000, deadline=now+48*3600) as compute:
        if rescue_result == "child_exit":
            with pytest.raises(InterruptedError, match="restart after saved"):
                policy.run_cycle(tmp_path, work, state, settings, compute)
        result = policy.run_cycle(tmp_path, work, state, settings, compute)
    prefix = ([("bounded_base_block", 250, .006), ("bounded_incumbent_block", 200, .004)] if promoted
              else [("bounded_regular_block", 200, .004)])
    assert calls[:len(prefix)+1] == [*prefix, ("bounded_rescue_curvature", 200, .004)]
    if rescue_result == "passed":
        assert (result["active"], result["dose"]) == ("curvature", dose)
        assert len(calls) == len(prefix)+1
    else:
        assert calls[len(prefix)+1:] == [("bounded_smaller_block", 100, .002)] * (1 + (rescue_result == "child_exit"))
    if rescue_result == "child_exit":
        saved = policy.read(work / "bounded_rescue_rejection.json")
        assert saved == {"source": "parent", "dose": dose, "method": "curvature",
                         "reason": "Same-dose rescue process exited with status 1"}
    assert result["comparison_complete"]


@pytest.mark.parametrize("outcome", ["accept", "rejected", "underfill", "low_net", "timeout", "no_time",
                                     "control_incomplete", "previously_rejected", "restart"])
def test_pace_recovery_tries_rate_sized_retreat_before_half_dose(policy, tmp_path, monkeypatch, outcome):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    dose = {"target": 200, "budget": .004, "risk_cap": .001}
    deadline_policy = {"bounded": True, "active": "block", "wins": 2, "dose": dose,
                       "last_comparison": now, "comparison_complete": False}
    history = [{"cycle": i, "accepted_at": now + (i - 7) * 1300, "wall_start": now + (i - 8) * 1300,
                "net_removed": 1040, "cycle_compute_seconds": 1300, "deadline_policy": deadline_policy}
               for i in (6, 7)]
    state = {**history[-1], "checkpoint": "parent", "live_weights": 130000}
    work = tmp_path / "cycle_008"
    work.mkdir()
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 295889472}
    plan = {"dose": dose, "methods": ["block"], "compare": False, "failures": [],
            "pace_driven": True, "pace_before": {"required": 2340}}
    if outcome == "previously_rejected":
        plan["failures"] = [{"method": "block", "dose": {"target": 150, "budget": .003, "risk_cap": .001}}]
    elapsed = 5000 if outcome == "no_time" else 4200
    monkeypatch.setattr(policy, "recent", lambda *args: history)
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    monkeypatch.setattr(policy, "charged_since", lambda *args: elapsed)
    launches, cached = [], {}

    def pack(root, directory, source, tier, compute, left, **options):
        return {"pack": str(directory), "sha256": directory.name, "risk_cap": tier["risk_cap"]}

    def arm(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        if label not in cached:
            launches.append((label, target, budget))
            retreating = label == "bounded_retreat_block"
            if retreating and outcome == "restart" and len(launches) == 3:
                raise InterruptedError("restart during the rate-sized retry")
            if outcome == "timeout" and label == "bounded_smaller_block" and len(launches) == 4:
                raise InterruptedError("restart after retreat timed out")
            assert 0 < timeout() < 7200
            cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": .001} for _ in range(8)]
            if retreating and outcome == "underfill":
                cuts[-1]["pos_n"] -= 1
            net = 800 if retreating and outcome == "low_net" else 26 * target // 5
            cached[label] = {"run": label, "checkpoint": label if "regular" not in label else None,
                             "mode": method, "seconds": 1000., "net": net, "cuts": cuts}
        return cached[label]

    def qualify(root, work, state, settings, compute, candidate, left):
        run = candidate["run"]
        if run == "bounded_rescue_curvature":
            window = [{"step": i, "passed": False} for i in (0, 250, 500)]
            policy.record(work / f"{run}_pair.json", {"source": "parent", "checkpoint": run, "passed": False,
                                                     "window": [] if outcome == "control_incomplete" else window})
            return False
        if run == "bounded_retreat_block":
            assert outcome not in {"underfill", "low_net"}
            if outcome == "timeout":
                raise policy.TrialTimeLimit("paired comparison exceeded the reserved allowance")
        return run == "bounded_smaller_block" or outcome != "rejected"

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    with meter.ComputeBudget(tmp_path / "meter.json", 10_000, deadline=now+48*3600) as compute:
        if outcome == "restart":
            with pytest.raises(InterruptedError, match="rate-sized"):
                policy.run_cycle(tmp_path, work, state, settings, compute)
            elapsed = 4600  # Insufficient time to open a new retry. Resume the frozen one.
        if outcome == "timeout":
            with pytest.raises(InterruptedError, match="timed out"):
                policy.run_cycle(tmp_path, work, state, settings, compute)
        result = policy.run_cycle(tmp_path, work, state, settings, compute)
    full_dose = [("bounded_regular_block", 200, .004), ("bounded_rescue_curvature", 200, .004)]
    retreat = ("bounded_retreat_block", 165, .0033)
    smaller = ("bounded_smaller_block", 100, .002)
    assert launches == full_dose + {
        "accept": [retreat], "rejected": [retreat, smaller], "no_time": [smaller],
        "control_incomplete": [smaller], "previously_rejected": [smaller], "restart": [retreat, retreat],
        "underfill": [retreat, smaller], "low_net": [retreat, smaller], "timeout": [retreat, smaller, smaller],
    }[outcome]
    assert result["dose"]["target"] == launches[-1][1]
    assert result["comparison_complete"]
    if outcome == "timeout":
        receipt = policy.read(work / "bounded_retreat.json")
        assert "reserved allowance" in receipt["rejection"]
        assert receipt["arm_seconds"] == {"bounded_retreat_block": 1000.}
    if outcome in {"low_net", "timeout"}:
        assert all(f["dose"]["target"] != 165 for f in result["failures"])


@pytest.mark.parametrize("curvature", [False, True])
def test_block_calibration_prepares_two_frozen_doses_in_one_launch(policy, tmp_path, monkeypatch, curvature):
    proposed = {"target": 274855, "budget": .023712, "risk_cap": .0000256}
    incumbent = {"target": 219884, "budget": .016967, "risk_cap": .0000256}
    primary = tmp_path / "candidate"
    fallback = tmp_path / "incumbent"
    primary.mkdir()
    labels = []

    def calibrate(*args, timeout):
        labels.append(args[0])
        assert timeout == 1200
        assert ("--curvature" in args) == curvature
        flag = args.index("--also")
        for directory, dose in ((primary, proposed), (fallback, incumbent)):
            path = directory / "calibration.pt"
            if directory == fallback:
                assert args[flag+1:] == (path, dose["budget"], dose["target"], dose["risk_cap"])
            path.write_bytes(b"frozen selection")
            policy.record(path.with_suffix(".json"), {**dose, "source": "parent", "block": True, "curvature": curvature,
                                                     "sha256": directory.name,
                                                     "initial_cut": {"pos_n": dose["target"], "pos_sum": dose["budget"]}})

    monkeypatch.setattr(policy, "check_launch", lambda *args: None)
    monkeypatch.setattr(policy, "run_script", calibrate)
    challenger = policy.prepare_pack(tmp_path, primary, "parent", proposed, None, lambda: 1200, block=True,
                                     curvature=curvature, also=(fallback, incumbent))
    reserve = policy.prepare_pack(tmp_path, fallback, "parent", incumbent, None, lambda: 1200, block=True,
                                  curvature=curvature)
    with pytest.raises(ValueError, match="different|do not match"):
        policy.prepare_pack(tmp_path, fallback, "parent", incumbent, None, lambda: 1200,
                            block=True, curvature=not curvature)
    assert labels == ["scripts/pruning_reconstruction.py"]
    assert challenger["sha256"] == "candidate" and reserve["sha256"] == "incumbent"


@pytest.mark.parametrize("curvature", [False, True])
def test_same_calibration_state_freezes_independent_signed_doses(policy, tmp_path, curvature):
    calibration = importlib.import_module("pruning_reconstruction")
    state = tiny_state()
    before = state.halt.params[0].detach().clone()
    layout = {"0.weight": calibration.block_gram(torch.ones(8, 4))}
    for label, budget, target in (("incumbent", .003, 1), ("candidate", .02, 2)):
        output = tmp_path / f"{label}.pt"
        calibration.freeze_pack(state, layout, tmp_path / "parent", output, budget, target, 1.,
                                block=True, curvature=curvature, images=8000, unobserved=[])
        pack = torch.load(output, weights_only=True)
        receipt = policy.read(output.with_suffix(".json"))
        assert pack["stats"] == receipt["initial_cut"]
        assert pack.get("curvature", False) == receipt.get("curvature", False) == curvature
        assert pack["stats"]["pos_n"] == target and 0 < pack["stats"]["pos_sum"] <= budget
        assert pack["budget"] == budget and pack["target"] == target
    assert torch.equal(state.halt.params[0], before) and state.halt.n_pruned() == 0


@pytest.mark.parametrize("allocation", [False, True])
def test_joint_calibration_records_the_origin_without_changing_the_selection(policy, tmp_path, monkeypatch, allocation):
    calibration = importlib.import_module("pruning_reconstruction")
    state = tiny_state()
    original = state.model[0].weight.detach().clone()
    state.device = torch.device("cpu")
    state.cfg = SimpleNamespace(device="cpu", aug=SimpleNamespace(smoothing=0.),
                                data=SimpleNamespace(root=tmp_path, batch_size=8))
    state.gpu_train = lambda x, y: (x, y)
    state.fwd = state.model
    images = torch.ones(8, 4), torch.zeros(8, dtype=torch.long)
    monkeypatch.setattr(calibration, "autotune_headroom", lambda *a: None)
    monkeypatch.setattr(calibration, "PackedImageNet", lambda *a: SimpleNamespace(labels=images[1]))
    monkeypatch.setattr(calibration, "aug_cfg", lambda *a: None)
    monkeypatch.setattr(calibration.grads, "shuffled_subset", lambda *a: list(range(9024 if allocation else 8)))
    panels = []
    collections = []
    scores = []

    def loader(root, indices, *args, **kwargs):
        panels.append(tuple(indices))
        if kwargs.get("augment") is False:
            return [(torch.ones(len(indices), 4), torch.zeros(len(indices), dtype=torch.long))]
        return [images]

    def collect(model, forward, parameters, loader, loss, *, dropout_seed):
        x, y = next(iter(loader))
        forward(x)
        for weight in parameters:
            weight.grad = torch.full_like(weight, .01 * len(y))
        collections.append(dropout_seed)
        return len(panels[-1])

    def evaluate(model, batches, **kwargs):
        x, y = next(iter(batches))
        scores.append(torch.equal(model[0].weight, original))
        logits = model(x)
        kwargs["score_observer"](logits, y, logits.topk(min(5, logits.shape[1]), dim=1).indices)
        return {"loss": float(torch.nn.functional.cross_entropy(logits, y))}

    monkeypatch.setattr(calibration.grads, "list_loader", loader)
    monkeypatch.setattr(calibration.grads, "grad_sums", collect)
    monkeypatch.setattr(calibration, "evaluate", evaluate)
    parent, first, second = (tmp_path / name for name in ("parent", "first.pt", "second.pt"))
    options = {"block": True, "curvature": True, "calibrated_allocation": allocation,
               "activation_residual": allocation, "minimize_signed_spend": allocation,
               "signed_spend_margin": .001 if allocation else 0.}
    calibration.collect_and_freeze(state, parent, first, .003, 1, 1., also=(second, .02, 2, 1.), **options)
    assert collections == [42]
    if allocation:
        assert panels == [tuple(range(8000)), tuple(range(8000, 9024))]
        assert scores == [True, False, False, False, False]
    receipt = policy.read(second.with_suffix(".json"))
    assert receipt["shared_calibration_origin"] == str(first.resolve())
    for shared, budget, target in ((first, .003, 1), (second, .02, 2)):
        standalone = shared.with_stem(f"standalone_{shared.stem}")
        calibration.collect_and_freeze(state, parent, standalone, budget, target, 1., **options)
        assert "shared_calibration_origin" not in policy.read(standalone.with_suffix(".json"))
        a, b = [torch.load(path, weights_only=True) for path in (shared, standalone)]
        assert a["stats"] == b["stats"] and a["stats"]["pos_n"] == target
        if allocation:
            assert a["training_screen"] == b["training_screen"] and a["training_screen"]["images"] == 1024
            screen = a["training_screen"]
            assert set(screen["ordinary_decision_changes"]) == set(screen["calibrated_decision_changes"])
            assert a["layer_costs"] == b["layer_costs"]
        assert torch.equal(a["layout"]["0.weight"], b["layout"]["0.weight"])
        for key, value in a["edits"]["0.weight"].items():
            assert torch.equal(value, b["edits"]["0.weight"][key])
        assert torch.equal(original, state.model[0].weight) and state.halt.n_pruned() == 0


@pytest.mark.parametrize("joint", [False, True])
def test_stage2_live_layout_reuses_calibration_without_changing_the_stage3_opening(policy, tmp_path, monkeypatch, joint):
    from sparsify.models.params import pruning_exclusions
    from sparsify.train.config import load

    calibration = importlib.import_module("pruning_reconstruction")
    trainer = importlib.import_module("train")
    pruning_config = tmp_path / "stage3.yaml"
    pruning_config.write_text("prune: {layer_prefix: blocks.3., exclude_groups: [stem, classifier], noise_floor: 1.0e-8}\n")
    pruning = load(pruning_config).prune
    state = tiny_state()
    stage3 = state.model[0]
    stage2 = nn.Sequential(nn.Conv2d(4, 4, 1, bias=False), nn.Conv2d(4, 4, 1, groups=2, bias=False))
    state.model = nn.Sequential()
    state.model.add_module("blocks", nn.Sequential(nn.Identity(), nn.Identity(), stage2, nn.Sequential(nn.Flatten(), stage3)))
    with torch.no_grad():
        stage2[0].weight.fill_(.25)
        stage2[1].weight.fill_(.5)
    state.prunables = prunable(state.model)
    params = [item.param for item in state.prunables]
    state.halt = HaltWeights(params)
    state.collector = GradientsCollector(params, beta=0)
    state.pruner.exclude = pruning_exclusions(state.prunables, pruning.exclude_groups, pruning.layer_prefix)
    state.device, state.fwd = torch.device("cpu"), state.model
    state.gpu_train = lambda x, y: (x, y)
    state.cfg = SimpleNamespace(device="cpu", aug=SimpleNamespace(smoothing=0.), prune=pruning,
                                data=SimpleNamespace(root=tmp_path, batch_size=4))
    x = torch.arange(16, dtype=torch.float32).reshape(4, 4, 1, 1) / 16
    panels = []
    passes = []
    monkeypatch.setattr(calibration, "autotune_headroom", lambda *a: None)
    monkeypatch.setattr(calibration, "PackedImageNet", lambda *a: SimpleNamespace(labels=[]))
    monkeypatch.setattr(calibration, "aug_cfg", lambda *a: None)
    monkeypatch.setattr(calibration.grads, "shuffled_subset", lambda *a: list(range(9024)))

    def loader(root, indices, *args, augment=True):
        panels.append((len(indices), indices[0], indices[-1]))
        if not augment:
            panel = (x * 255).round().to(torch.uint8).repeat(256, 1, 1, 1)
            return [(panel, torch.zeros(1024, dtype=torch.long))]
        return [(x * factor, torch.zeros(4, dtype=torch.long)) for factor in range(1, 10)]

    def collect(model, forward, parameters, batches, loss, *, dropout_seed):
        passes.append(dropout_seed)
        for images, _ in batches:
            forward(images)
        for weight in parameters:
            weight.grad = torch.full_like(weight, .01 * 8000)
        return 8000

    monkeypatch.setattr(calibration.grads, "list_loader", loader)
    monkeypatch.setattr(calibration.grads, "grad_sums", collect)
    source = tmp_path / "accepted" / "ckpt" / "step_00000042"
    source.parents[1].mkdir()
    policy.record(source.parents[1] / "config.json", {"model": {}, "prune": {}, "collector": {}, "aug": {}})
    monkeypatch.setattr(calibration, "build_state", lambda cfg: state)
    monkeypatch.setattr(trainer, "load_training_checkpoint", lambda *a, **k: None)
    options = {"block": True, "curvature": True, "calibrated_allocation": True, "activation_residual": True,
               "minimize_signed_spend": True, "signed_spend_margin": .001, "pruning_config": pruning_config}
    dose = {"target": 2, "budget": .02, "risk_cap": 1.}
    reserve = tmp_path / "reserve"
    reserve_dose = {**dose, "target": 1}
    joint_options = {"also": (reserve, reserve_dose)} if joint else {}
    ordinary = tmp_path / "ordinary.pt"
    calibration.collect_and_freeze(state, source, ordinary, **dose, **options)
    if joint:
        independent_reserve = tmp_path / "ordinary_reserve.pt"
        calibration.collect_and_freeze(state, source, independent_reserve, **reserve_dose, **options)

    def calibrate(*arguments, timeout):
        assert "--collect-stage2-live" in arguments
        assert ("--also" in arguments) is joint
        monkeypatch.setattr(sys, "argv", list(map(str, arguments)))
        calibration.main()

    monkeypatch.setattr(policy, "check_launch", lambda *a: None)
    monkeypatch.setattr(policy, "run_script", calibrate)
    args = (tmp_path, tmp_path / "paired", str(source), dose, None, lambda: 90)
    cut = policy.prepare_pack(*args, **options, **joint_options, collect_stage2_live=True)
    assert policy.prepare_pack(*args, **options, **joint_options, collect_stage2_live=True) == cut
    assert panels == [(8000, 0, 7999), (1024, 8000, 9023)] * (2 + joint) and passes == [42] * (2 + joint)
    path = Path(cut["pack"])
    with path.open("rb") as f:
        assert cut["sha256"] == hashlib.file_digest(f, "sha256").hexdigest()
    stage2_pack = torch.load(path, weights_only=True)
    baseline = torch.load(ordinary, weights_only=True)
    assert stage2_pack["stage2_live_layout_layers"] == cut["stage2_live_layout_layers"] == 1
    assert stage2_pack["stage2_live_layout"].keys() == {"blocks.2.0.weight"}
    gram = stage2_pack["stage2_live_layout"]["blocks.2.0.weight"]
    assert gram.dtype == torch.float32 and torch.equal(
        gram, calibration.block_gram(x.flatten(1)) * sum(i * i for i in range(1, 9)))
    assert cut["stage2_live_layout_sha256"] == stage2_pack["stage2_live_layout_sha256"] == (
        calibration.stage2_live_layout_digest(stage2_pack["stage2_live_layout"]))
    opening = "blocks.3.1.weight"
    assert stage2_pack["layout"].keys() == stage2_pack["edits"].keys() == stage2_pack["layer_costs"].keys() == {opening}
    for field in ("layer_costs", "training_screen", "stats"):
        assert stage2_pack[field] == baseline[field]
    assert torch.equal(stage2_pack["layout"][opening], baseline["layout"][opening])
    for field, value in stage2_pack["edits"][opening].items():
        assert torch.equal(value, baseline["edits"][opening][field])
    with pytest.raises(ValueError, match="do not match"):
        policy.prepare_pack(*args, **options)
    with pytest.raises(ValueError, match="do not match"):
        policy.prepare_pack(tmp_path, tmp_path, str(source), dose, None, lambda: 90,
                            filename=ordinary.name, **options, collect_stage2_live=True)
    with pytest.raises(ValueError, match="distinct outputs and targets"):
        policy.prepare_pack(*args, **options, collect_stage2_live=True, also=(tmp_path / "other", dose))
    receipt = path.with_suffix(".json")
    if joint:
        reserve_args = (tmp_path, reserve, str(source), reserve_dose, None, lambda: 90)
        reserve_cut = policy.prepare_pack(*reserve_args, **options, collect_stage2_live=True)
        reserve_path = Path(reserve_cut["pack"])
        with reserve_path.open("rb") as f:
            assert reserve_cut["sha256"] == hashlib.file_digest(f, "sha256").hexdigest() != cut["sha256"]
        reserve_pack = torch.load(reserve_path, weights_only=True)
        reserve_baseline = torch.load(independent_reserve, weights_only=True)
        assert reserve_pack["target"] == reserve_pack["stats"]["pos_n"] == 1 and stage2_pack["stats"]["pos_n"] == 2
        assert reserve_pack["training_screen"] == reserve_baseline["training_screen"]
        assert reserve_pack["layer_costs"] == reserve_baseline["layer_costs"]
        assert torch.equal(reserve_pack["edits"][opening]["index"], reserve_baseline["edits"][opening]["index"])
        assert torch.equal(reserve_pack["stage2_live_layout"]["blocks.2.0.weight"], gram)
        assert reserve_cut["stage2_live_layout_sha256"] == cut["stage2_live_layout_sha256"]
        reserve_receipt = reserve_path.with_suffix(".json")
        reserve_manifest = policy.read(reserve_receipt)
        assert reserve_manifest["shared_calibration_origin"] == str(path)
        policy.record(reserve_receipt, {**reserve_manifest, "stage2_live_layout_sha256": "0" * 64})
        with pytest.raises(ValueError, match="different layouts or training panels"):
            policy.prepare_pack(*args, **options, **joint_options, collect_stage2_live=True)
        policy.record(reserve_receipt, reserve_manifest)
        primary_manifest = policy.read(receipt)
        policy.record(receipt, {**primary_manifest, "initial_cut": {"pos_n": 0, "pos_sum": 0.}})
        with pytest.raises(policy.QualityStop, match="No eligible signed victim"):
            policy.prepare_pack(*args, **options, **joint_options, collect_stage2_live=True)
        assert policy.prepare_pack(*reserve_args, **options, collect_stage2_live=True) == reserve_cut
        receipt.unlink()
        with pytest.raises(policy.QualityStop, match="saved the reserve before the primary"):
            policy.prepare_pack(*args, **options, **joint_options, collect_stage2_live=True)
        assert policy.prepare_pack(*reserve_args, **options, collect_stage2_live=True) == reserve_cut
        with pytest.raises(ValueError, match="do not match"):
            policy.prepare_pack(*reserve_args, **options)
        assert passes == [42, 42, 42]
        policy.record(receipt, primary_manifest)
    policy.record(receipt, {**policy.read(receipt), "stage2_live_layout_layers": True})
    with pytest.raises(ValueError, match="invalid Stage 2 live layout count"):
        policy.prepare_pack(*args, **options, collect_stage2_live=True)


def test_fresh_calibration_unfreezes_an_accepted_classifier_recovery(policy, tmp_path, monkeypatch):
    calibration = importlib.import_module("pruning_reconstruction")
    trainer = importlib.import_module("train")
    cfg = SimpleNamespace(model=SimpleNamespace(), prune=SimpleNamespace(enabled=False),
                          collector=SimpleNamespace(enabled=False), train=SimpleNamespace(head_only=True, head_only_after=250))
    monkeypatch.setattr(calibration, "load", lambda path: cfg)
    monkeypatch.setattr(calibration, "build_state", lambda config: SimpleNamespace(cfg=config))
    monkeypatch.setattr(trainer, "load_training_checkpoint", lambda *a, **k: None)

    def collect(state, *args, **kwargs):
        assert state.cfg.prune.enabled and state.cfg.collector.enabled
        assert state.cfg.train.head_only is False and state.cfg.train.head_only_after is None
        return 0., 0.

    monkeypatch.setattr(calibration, "collect_and_freeze", collect)
    calibration.prepare(tmp_path / "fixed/ckpt/step_00000250", tmp_path / "pack.pt", .01, 1, 1., block=True, curvature=True)


@pytest.mark.parametrize("recovery", ["moving", "fixed_backbone"])
def test_fresh_calibration_loads_an_accepted_averaged_parent(policy, tmp_path, monkeypatch, recovery):
    from sparsify.train.loop import configure_training

    calibration = importlib.import_module("pruning_reconstruction")
    trainer = importlib.import_module("train")
    settings = {"moving_recovery_average_start": 1037750} if recovery == "moving" else {
        "fixed_recovery_average_start": 1037750, "averaged_fixed_backbone_blocks": [[3, 0]],
    }
    cfg = SimpleNamespace(model=SimpleNamespace(), prune=SimpleNamespace(enabled=False),
                          collector=SimpleNamespace(enabled=False), optim=SimpleNamespace(),
                          train=SimpleNamespace(recovery_weight_average_every=250, **settings))
    monkeypatch.setattr(calibration, "load", lambda path: cfg)

    def build(config):
        state = tiny_state()
        state.cfg, state.device = config, torch.device("cpu")
        state.defroster = object() if recovery == "moving" else None
        return configure_training(state)

    def collect(state, *args, **kwargs):
        assert state.recovery_average is None
        assert state.cfg.prune.enabled and state.cfg.collector.enabled
        return 0., 0.

    monkeypatch.setattr(calibration, "build_state", build)
    monkeypatch.setattr(trainer, "load_training_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(calibration, "collect_and_freeze", collect)
    calibration.prepare(tmp_path / "parent/ckpt/step_01038500", tmp_path / "pack.pt", .01, 1, 1., block=True, curvature=True)


def test_calibration_only_loads_adam_fields_needed_for_exact_signed_selection(policy, tmp_path):
    from sparsify.train import checkpoint

    parent = tiny_state()
    parent.device = torch.device("cpu")
    moment = parent.optimizer.state[parent.halt.params[0]]
    moment["exp_avg"] = torch.full_like(parent.halt.params[0], .005)
    saved = checkpoint.save(parent, tmp_path)
    full, calibration = tiny_state(), tiny_state()
    full.device = calibration.device = parent.device
    with pytest.raises(ValueError, match="calibration"):
        checkpoint.load(calibration, saved, adam_second_moments_only=True)
    checkpoint.load(full, saved, branch=True, fresh_gradients=True)
    checkpoint.load(calibration, saved, branch=True, fresh_gradients=True, adam_second_moments_only=True)
    restored = calibration.optimizer.state[calibration.halt.params[0]]
    assert set(restored) == {"step", "exp_avg_sq"}
    for key, value in restored.items():
        assert torch.equal(value, moment[key])
    assert calibration.step == full.step == parent.step
    rec = importlib.import_module("sparsify.pruning.reconstruction")
    layout = {"0.weight": rec.block_gram(torch.ones(8, 4))}
    for state in (full, calibration):
        state.collector.grads[0].copy_(parent.collector.grads[0])
    full_edits, full_stats = rec.select_edits(full, layout, 2, 1., block=True)
    trimmed_edits, trimmed_stats = rec.select_edits(calibration, layout, 2, 1., block=True)
    assert trimmed_stats == full_stats
    for key, value in full_edits["0.weight"].items():
        assert torch.equal(value, trimmed_edits["0.weight"][key])


@pytest.mark.parametrize("has_headroom", [True, False])
def test_parent_page_reuse_keeps_durability_and_expires_on_full_load(tmp_path, monkeypatch, has_headroom):
    from sparsify.train import checkpoint

    state = tiny_state()
    state.device = torch.device("cpu")
    evicted, synced = set(), set()
    fsync = checkpoint.os.fsync

    def track_sync(fd):
        synced.add(Path(checkpoint.os.readlink(f"/proc/self/fd/{fd}")).stem)
        fsync(fd)

    def track_evict(path, sync=False):
        evicted.add(path.stem)
        if sync:
            with path.open("rb") as file:
                track_sync(file.fileno())

    monkeypatch.setattr(checkpoint, "enough_memory_for_parent_pages", lambda: has_headroom)
    monkeypatch.setattr(checkpoint.os, "fsync", track_sync)
    monkeypatch.setattr(checkpoint, "drop_page_cache", track_evict)
    saved = checkpoint.save(state, tmp_path, cache_for_next_branch=True)
    names = {path.stem for path in saved.glob("*.pt")}
    reused = {"model", "optimizer", "halt"} if has_headroom else set()
    assert synced == names
    assert evicted == names - reused

    for partial in (True, False):
        evicted.clear()
        branch = tiny_state()
        branch.device = state.device
        checkpoint.load(branch, saved, branch=True, fresh_gradients=True, adam_second_moments_only=partial)
        assert evicted == names - {"collector"} - (reused if partial else set())
        assert torch.equal(branch.halt.params[0], state.halt.params[0])


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("row_cap", [None, .005])
def test_loaded_calibration_restores_the_fresh_training_state(policy, tmp_path, monkeypatch, fails, row_cap):
    import random

    import numpy as np

    calibration = importlib.import_module("pruning_reconstruction")
    state = tiny_state()
    state.device = torch.device("cpu")
    state.collector.reset()
    state.model.register_buffer("running", torch.tensor([2.]))
    before = state.halt.params[0].detach().clone()
    inputs = torch.ones(8, 4)
    layout = {"0.weight": calibration.block_gram(inputs)}
    collector = state.collector.grads[0]
    risk = state.pruner.budget_pos, state.pruner.budget_neg, state.pruner.max_count
    py, numpy, torch_rng = random.getstate(), np.random.get_state(), torch.random.get_rng_state()

    def collect(loaded, parent, output, budget, target, risk_cap, **options):
        assert loaded is state and parent == tmp_path / "parent"
        assert options["row_cut_fraction"] == row_cap and options["label_smoothing"] == (.1 if row_cap else None)
        assert state.collector.steps == 0 and not torch.any(collector)
        state.model.running.add_(1)
        state.model(inputs).sum().backward()
        collector.copy_(state.halt.params[0].grad).mul_(.001)
        random.random()
        np.random.rand()
        torch.rand(3)
        calibration.freeze_pack(state, layout, parent, output, budget, target, risk_cap, images=8, unobserved=[], **options)
        if fails:
            raise RuntimeError("calibration interrupted")

    monkeypatch.setattr(calibration, "collect_and_freeze", collect)
    output = tmp_path / "pack.pt"
    args = (state, tmp_path / "parent", output, .02, 1, 1.)
    options = {"block": True, "curvature": bool(row_cap), "row_cut_fraction": row_cap,
               "label_smoothing": .1 if row_cap else None}
    if fails:
        with pytest.raises(RuntimeError, match="interrupted"):
            calibration.prepare_loaded(*args, **options)
    else:
        calibration.prepare_loaded(*args, **options)
    assert torch.equal(state.halt.params[0], before) and state.halt.n_pruned() == 0
    assert state.model.running.item() == 2.
    assert state.halt.params[0].grad is None and not torch.any(collector)
    assert state.collector.steps == 0 and risk == (state.pruner.budget_pos, state.pruner.budget_neg, state.pruner.max_count)
    assert random.getstate() == py and torch.equal(torch.random.get_rng_state(), torch_rng)
    after_numpy = np.random.get_state()
    assert after_numpy[0] == numpy[0] and np.array_equal(after_numpy[1], numpy[1]) and after_numpy[2:] == numpy[2:]
    receipt = policy.read(output.with_suffix(".json"))
    assert receipt["initial_cut"]["pos_n"] == 1
    assert 0 < receipt["initial_cut"]["pos_sum"] <= .02


@pytest.mark.parametrize("outcome", ["accepted", "too_slow", "underfill", "paired_miss", "restart", "invalid_start",
                                     "too_late", "no_slack"])
def test_loaded_calibration_is_timed_and_paired_before_keeping_its_checkpoint(policy, tmp_path, monkeypatch, outcome):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    dose = {"target": 219884, "budget": .016967, "risk_cap": .0000256}
    prior = {"bounded": True, "active": "curvature", "wins": 3, "dose": dose, "last_comparison": now,
             "failures": [], "comparison_complete": False}
    history = [{"cycle": i, "accepted_at": now + (i - 7) * 1250, "wall_start": now + (i - 8) * 1250,
                "net_removed": 1143400, "cycle_compute_seconds": 1250, "deadline_policy": prior} for i in (6, 7)]
    live = 32_000_000 if outcome == "too_late" else 135_000_000
    state = {**history[-1], "checkpoint": "parent", "live_weights": live}
    work = tmp_path / "cycle_008"
    work.mkdir()
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 295889472,
                "pace_driven_pruning": True, "pace_loaded_calibration_trial": 8}
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "pace_challenger", lambda *args, **kwargs: None)
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    monkeypatch.setattr(policy, "recent", lambda *args: history)
    launches, preparations, comparisons = [], [], []

    def pack(root, directory, source, tier, compute, left, **options):
        preparations.append(str(directory))
        return {"pack": str(directory), "sha256": directory.name, "risk_cap": tier["risk_cap"]}

    def arm(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        launches.append(label)
        is_trial = label == "bounded_loaded_trial_curvature"
        if is_trial:
            assert bounded_cut == {"pack": str(work / "bounded_loaded_trial/curvature/calibration.pt"),
                                   "risk_cap": dose["risk_cap"], "loaded_calibration": True, "method": "curvature"}
            assert 0 < timeout() <= 3000
            if outcome == "restart":
                raise subprocess.CalledProcessError(1, ["train.py"])
            if outcome == "invalid_start":
                raise policy.TrainingInputsError("Interrupted pilot has the wrong saved calibration inputs")
        elif outcome == "restart" and launches.count(label) == 1:
            raise InterruptedError("restart in the incumbent")
        cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": dose["risk_cap"]} for _ in range(8)]
        if is_trial and outcome == "underfill":
            cuts[-1]["pos_n"] -= 1
        return {"run": label, "checkpoint": label, "mode": method, "net": 1143400, "cuts": cuts,
                "seconds": 1370. if is_trial and outcome == "too_slow" else 1170.}

    def qualify(root, work, state, settings, compute, candidate, left):
        comparisons.append(candidate["run"])
        return outcome != "paired_miss"

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    hours = 36.8 if outcome == "no_slack" else 43
    with meter.ComputeBudget(tmp_path / "meter.json", 10000, deadline=now+hours*3600) as compute:
        if outcome == "restart":
            with pytest.raises(InterruptedError, match="restart in the incumbent"):
                policy.run_cycle(tmp_path, work, state, settings, compute)
        result = policy.run_cycle(tmp_path, work, state, settings, compute)
        frozen = policy.cycle_plan(tmp_path, work, state, {**settings, "pace_loaded_calibration_trial": None}, compute)
    pilot, ordinary = "bounded_loaded_trial_curvature", "bounded_regular_curvature"
    assert launches == {
        "accepted": [pilot], "too_slow": [pilot, ordinary], "underfill": [pilot, ordinary],
        "paired_miss": [pilot, ordinary], "restart": [pilot, ordinary, ordinary], "too_late": [ordinary],
        "no_slack": [ordinary], "invalid_start": [pilot, ordinary],
    }[outcome]
    assert comparisons == ([pilot] if outcome in {"accepted", "paired_miss"} else [])
    trial_eligible = outcome not in {"too_late", "no_slack"}
    assert bool(frozen.get("loaded_trial")) == trial_eligible
    assert result.get("loaded_trial_cycle") == (8 if trial_eligible else None)
    assert bool(result.get("loaded_calibration_qualified")) == (outcome == "accepted")
    assert result["dose"] == dose and result["active"] == "curvature"
    assert not result["failures"] and bool(preparations) == (outcome != "accepted")


def test_loaded_calibration_request_survives_tight_pace_and_is_used_once(policy, tmp_path, monkeypatch):
    now = time.time()
    dose = {"target": 219884, "budget": .016967, "risk_cap": .0000256}
    prior = {"bounded": True, "active": "curvature", "wins": 3, "dose": dose, "last_comparison": now,
             "failures": [], "comparison_complete": False}
    history = []
    for cycle, seconds in enumerate((1250, 1519, 1250, 1250, 2500, 1250, 1250), 6):
        state = {"cycle": cycle, "wall_start": now, "accepted_at": now + seconds,
                 "net_removed": 1143400, "cycle_compute_seconds": seconds, "deadline_policy": dict(prior),
                 "checkpoint": f"checkpoint_{cycle}", "live_weights": 130_000_000}
        if cycle >= 10:
            state["deadline_policy"]["loaded_trial_cycle"] = 10
        history.append(state)
        now += seconds

    def recent(_root, cycle, count):
        return [row for row in history if row["cycle"] <= cycle][-count:]

    monkeypatch.setattr(policy, "recent", recent)
    monkeypatch.setattr(policy, "hour_at", lambda *args: {"on_pace": True, "stalled": False, "required": 2.696e6})
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 295889472,
                "pace_driven_pruning": True, "pace_loaded_calibration_trial": 8}
    compute = SimpleNamespace(deadline=now + 42 * 3600)
    for parent_cycle, expected in ((7, None), (8, None), (9, [8, 9]), (12, None)):
        state = history[parent_cycle - 6]
        directory = tmp_path / f"cycle_{parent_cycle + 1:03d}"
        directory.mkdir()
        plan = policy.cycle_plan(tmp_path, directory, state, settings, compute)
        assert plan["dose"] == dose and plan["methods"] == ["curvature"] and not plan["compare"]
        assert plan.get("loaded_trial", {}).get("reference_cycles") == expected
        assert plan == policy.cycle_plan(tmp_path, directory, state, {}, compute)


def test_one_restore_can_qualify_when_measured_duplicate_restores_explain_the_pace_gap(policy, tmp_path, monkeypatch):
    dose = {"target": 131000, "budget": .00848, "risk_cap": .0000256}
    recipe = {"bounded": True, "active": "curvature", "comparison_complete": False, "dose": dose}
    rows = []
    for cycle in (378, 379):
        run = tmp_path / f"regular_{cycle}"
        run.mkdir()
        parent = str(tmp_path / f"checkpoint_{cycle-1}")
        (run / "metrics.jsonl").write_text(json.dumps({"kind": "init", "step": cycle * 250,
                                                      "ckpt": parent, "load_seconds": 72.,
                                                      "fresh_gradient_window": True}) + "\n")
        rows.append({"cycle": cycle, "checkpoint": str(run / "ckpt/final"), "previous_checkpoint": parent,
                     "accepted_at": cycle * 1300., "wall_start": (cycle - 1) * 1300., "cycle_compute_seconds": 1300.,
                     "net_removed": 1375500, "deadline_policy": recipe})
    state = {**rows[-1], "live_weights": 127425930}
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    settings = {"prunable_weights": 295889472}
    trial = policy.loaded_calibration_trial(tmp_path, state, settings, {"required": 3.85e6})
    assert trial["minimum_arm_rate"] == pytest.approx(3.885258e6, rel=1e-6)
    assert trial["reference_cycles"] == [378, 379]
    assert policy.loaded_calibration_trial(tmp_path, state, settings, {"required": 4.1e6}) is None
    (tmp_path / "regular_378/metrics.jsonl").unlink()
    assert policy.loaded_calibration_trial(tmp_path, state, settings, {"required": 3.85e6}) is None


@pytest.mark.parametrize("cadence", [15, 35])
def test_one_restore_can_qualify_as_part_of_a_supported_defrost_transition(policy, tmp_path, monkeypatch, cadence):
    dose = {"target": 131000, "budget": .00848, "risk_cap": .0000256}
    recipe = {"bounded": True, "active": "curvature", "comparison_complete": False, "dose": dose,
              "cut_cadence": cadence, "defrost_ratio": .30, "budget_carry": True, "activation_residual": True}
    net = 91700 * cadence
    required = 3.94e6 * cadence / 15
    rows = [{"cycle": cycle, "accepted_at": cycle * 1500., "wall_start": (cycle - 1) * 1500.,
             "cycle_compute_seconds": 1500., "net_removed": net, "deadline_policy": recipe}
            for cycle in (381, 382)]
    state = {**rows[-1], "live_weights": 123299430}
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    monkeypatch.setattr(policy, "routine_restore_seconds", lambda row: 72.)
    settings = {"prunable_weights": 295889472, "activation_residual": True}
    trial = policy.loaded_calibration_trial(tmp_path, state, settings, {"required": required})
    assert trial["reference_cycles"] == [381, 382] and trial["activation_residual"]
    assert trial["following_defrost_ratio"] == .15
    assert trial["minimum_arm_rate"] == pytest.approx((net * 3600 / 1500) * 1.02)
    assert policy.loaded_calibration_trial(tmp_path, state, settings, {"required": 4.3e6 * cadence / 15}) is None
    recipe.update(lower_defrost_failed_live=state["live_weights"], lower_defrost_failed_ratio=.25)
    assert policy.loaded_calibration_trial(tmp_path, state, settings, {"required": required}) is None


@pytest.mark.parametrize("fallback", [False, True])
def test_qualified_one_restore_keeps_accelerating_routine_cycles(policy, tmp_path, monkeypatch, fallback):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    dose = {"target": 219884, "budget": .016967, "risk_cap": .0000256}
    qualification = {"minimum_net": 1143400, "minimum_arm_rate": 3.2e6, "reference_cycles": [6, 7],
                     "run": "fast_c008_deadline_bounded_loaded_trial_curvature", "seconds": 1250., "net": 1143400}
    previous = {"bounded": True, "active": "curvature", "wins": 4, "dose": dose, "last_comparison": now,
                "failures": [], "comparison_complete": True, "loaded_trial_cycle": 8,
                "loaded_calibration_qualified": qualification}
    state = {"cycle": 8, "accepted_at": now, "checkpoint": "parent", "live_weights": 125000000,
             "deadline_policy": previous}
    settings = {"mode": "moving", "recovery_profile": "baseline", "prunable_weights": 295889472,
                "pace_driven_pruning": True, "pace_loaded_calibration_trial": 8}
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "pace_challenger", lambda *args, **kwargs: None)
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    monkeypatch.setattr(policy, "recent", lambda *args: [])
    monkeypatch.setattr(policy, "prepare_pack", lambda *args, **kwargs: {"pack": "standalone", "risk_cap": dose["risk_cap"]})
    launches = []

    def arm(root, work, state, settings, compute, label, method, budget, target, *, bounded_cut, timeout):
        loaded = bounded_cut.get("loaded_calibration", False)
        launches.append(loaded)
        assert state["checkpoint"] == "parent" and target == dose["target"] and budget == dose["budget"]
        if loaded and fallback:
            raise policy.TrainingInputsError("Checkpoint is incompatible with one-restore calibration")
        cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": dose["risk_cap"]} for _ in range(8)]
        return {"run": label, "checkpoint": label, "mode": method, "net": 1143400, "cuts": cuts, "seconds": 1150.}

    def unexpected_pair(*args, **kwargs):
        pytest.fail("Routine cycle should reuse qualified calibration")

    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", unexpected_pair)
    with meter.ComputeBudget(tmp_path / "meter.json", 10000, deadline=now+43*3600) as compute:
        result = policy.run_cycle(tmp_path, tmp_path, state, settings, compute)
        following = {**state, "cycle": 9, "deadline_policy": result, "checkpoint": "next"}
        next_work = tmp_path / "cycle_010"
        next_work.mkdir()
        next_plan = policy.cycle_plan(tmp_path, next_work, following, settings, compute)
    assert launches == ([True, False] if fallback else [True])
    assert result.get("loaded_calibration_qualified") == next_plan.get("loaded_calibration") == (None if fallback else qualification)
    assert result["dose"] == dose and result["loaded_trial_cycle"] == 8 and not result["comparison_complete"]


@pytest.mark.parametrize(("row_cap", "activation_residual"), [(None, False), (.005, False), (.005, True)])
@pytest.mark.parametrize("override_pruning", [False, True])
def test_loaded_calibration_keeps_the_receipt_digest_across_resume(
    policy, tmp_path, monkeypatch, row_cap, override_pruning, activation_residual,
):
    calibration = importlib.import_module("pruning_reconstruction")
    trainer = importlib.import_module("train")
    deadline = importlib.import_module("pruning_deadline")
    from sparsify.train.config import load

    source = tmp_path / "source/ckpt/step_00001000"
    source.mkdir(parents=True)
    config = source.parents[1] / "config.json"
    policy.record(config, {"data": {"root": str(tmp_path), "batch_size": 4}, "optim": {"betas": [.9, .999]},
                           "aug": {"mixup": 0, "cutmix": 0, "re_prob": 0, "smoothing": .1, "scale": [.5, 1.]},
                           "model": {"drop_rate": 0., "drop_path_rate": 0., "grad_checkpointing": False, "compile": False},
                           "prune": {"bounded_method": "curvature" if row_cap else "block", "bounded_risk_cap": 1.,
                                     "budget_pos": .02, "row_cut_fraction": row_cap, "noise_floor": 0. if override_pruning else 1e-8,
                                     "adaptive_cut_target": 1, "exclude_groups": [] if override_pruning else ["stem"]}})
    state = tiny_state()
    state.cfg = load(config)
    if activation_residual:
        state.cfg.prune.activation_residual = True
        state.cfg.prune.minimize_signed_spend = True
        state.cfg.prune.signed_spend_margin = .001
    pruning_config = tmp_path / "pruning.json" if override_pruning else None
    if pruning_config is not None:
        policy.record(pruning_config, {"prune": {"noise_floor": 1e-8, "exclude_groups": ["stem"]}})
        state.cfg.prune.loaded_pruning_config = str(pruning_config)
        state.cfg.prune.noise_floor, state.cfg.prune.exclude_groups = 1e-8, ["stem"]
        settings = {"pruning_calibration_config": str(pruning_config), "bounded_label_smoothing": .1}
        assert policy.loaded_calibration_uses_same_training_inputs({"checkpoint": str(source)}, settings)
        assert not policy.loaded_calibration_uses_same_training_inputs({"checkpoint": str(source)}, {**settings, "bounded_label_smoothing": 0.})
    path = tmp_path / "calibration.pt"
    prepared = []

    def prepare(loaded, parent, output, budget, target, risk_cap, **options):
        prepared.append(parent)
        assert options.get("row_cut_fraction") == row_cap
        assert options.get("pruning_config") == pruning_config
        assert options.get("activation_residual", False) == activation_residual
        if row_cap:
            assert options["label_smoothing"] == .1
        layout = {"0.weight": calibration.block_gram(torch.ones(8, 4))}
        calibration.freeze_pack(loaded, layout, parent, output, budget, target, risk_cap,
                                images=8, unobserved=[], **options)
        return 10., 1.

    monkeypatch.setattr(calibration, "prepare_loaded", prepare)
    with pytest.raises(FileNotFoundError):
        trainer.loaded_calibration_digest(state, source, path, resume=True)
    digest = trainer.loaded_calibration_digest(state, source, path, resume=False)
    assert trainer.loaded_calibration_digest(state, source, path, resume=True) == digest
    assert prepared == [source]
    cut = {"pack": str(path), "risk_cap": 1., "method": state.cfg.prune.bounded_method, "loaded_calibration": True}
    if activation_residual:
        cut.update(activation_residual=True, minimize_signed_spend=True, signed_spend_margin=.001)
    if pruning_config is not None:
        cut["pruning_config"] = str(pruning_config)
        with pytest.raises(ValueError, match="different|do not match"):
            deadline.resolved_bounded_cut({**cut, "pruning_config": str(config)}, str(source), .02, 1)
    if row_cap:
        cut["row_cut_fraction"] = row_cap
        with pytest.raises(ValueError, match="different|do not match"):
            deadline.resolved_bounded_cut({**cut, "row_cut_fraction": .01}, str(source), .02, 1)
    assert deadline.resolved_bounded_cut(cut, str(source), .02, 1) == {**cut, "sha256": digest}
    if activation_residual:
        with pytest.raises(ValueError, match="different|do not match"):
            deadline.resolved_bounded_cut({**cut, "activation_residual": False}, str(source), .02, 1)
    with pytest.raises(ValueError, match="different|do not match"):
        deadline.resolved_bounded_cut(cut, str(source), .01, 1)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    state.device = "cpu"
    pack = trainer.verified_bounded_pack(state, source, path, digest)
    assert pack["target"] == 1 and pack["training_crop_scale"] == [.5, 1.]
    state.cfg.aug.scale = [.08, 1.]
    with pytest.raises(ValueError, match="different training crop area"):
        trainer.verified_bounded_pack(state, source, path, digest)
    state.cfg.aug.scale = [.5, 1.]
    if pruning_config is not None:
        state.cfg.prune.exclude_groups = ["stem", "classifier"]
        with pytest.raises(ValueError, match="different excluded pruning groups"):
            trainer.verified_bounded_pack(state, source, path, digest)
        state.cfg.prune.exclude_groups = ["stem"]
    state.cfg.aug.train_img_size = 160
    with pytest.raises(ValueError, match="different training image size"):
        trainer.verified_bounded_pack(state, source, path, digest)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum changed"):
        trainer.verified_bounded_pack(state, source, path, digest)


@pytest.mark.parametrize("code", ["EX_DATAERR", "EX_UNAVAILABLE"])
def test_fused_calibration_child_exit_keeps_the_campaign_failure_class(policy, monkeypatch, code):
    campaign = importlib.import_module("pruning_campaign")

    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(getattr(os, code), ["train.py"])

    monkeypatch.setattr(campaign.subprocess, "run", failed)
    kind = ValueError if code == "EX_DATAERR" else policy.QualityStop
    with pytest.raises(kind):
        campaign.run_script("scripts/train.py")


def test_failed_loaded_arm_can_only_record_cuts_from_its_resolved_digest(policy, tmp_path, monkeypatch):
    deadline = importlib.import_module("pruning_deadline")
    source = tmp_path / "parent"
    work = tmp_path / "cycle_002"
    run = tmp_path / "training"
    work.mkdir()
    run.mkdir()
    path = tmp_path / "calibration.pt"
    path.write_bytes(b"first cut")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dose = {"target": 1, "budget": .02, "risk_cap": 1.}
    policy.record(path.with_suffix(".json"), {**dose, "source": str(source), "block": True, "sha256": digest})
    cut = {"pack": str(path), "risk_cap": 1., "method": "block", "loaded_calibration": True}
    state = {"cycle": 1, "step": 0, "checkpoint": str(source)}
    compute = SimpleNamespace(checkpoint=lambda: 100.)
    monkeypatch.setattr(deadline, "meter_stamp", lambda *args: {})
    monkeypatch.setattr(deadline, "charged_since", lambda *args: 1.)
    monkeypatch.setattr(deadline, "recovery_horizon", lambda *args: {})
    monkeypatch.setattr(deadline, "recovery_summary", lambda *args: {})
    monkeypatch.setattr(deadline, "recover_in_process", lambda *args, **kwargs: (None, 250, run, "failed"))
    row = {"kind": "prune", "step": 0, "pos_n": 1, "pos_sum": .01, "pos_rms_ceiling": .1, "method": "block"}
    args = (tmp_path, work, state, {}, compute, "bounded_regular_block", "block", .02, 1)
    path_metrics = run / "metrics.jsonl"
    path_metrics.write_text(json.dumps({**row, "first_mask_sha256": "0" * 64}) + "\n")
    with pytest.raises(ValueError, match="cuts differ from the frozen calibration"):
        deadline.cut_arm(*args, bounded_cut=cut)
    path_metrics.write_text(json.dumps({**row, "first_mask_sha256": digest}) + "\n")
    failed = deadline.cut_arm(*args, bounded_cut=cut)
    assert failed["checkpoint"] is None and failed["bounded_cut"]["sha256"] == digest
    assert deadline.cut_arm(*args, bounded_cut=cut) == failed


@pytest.mark.parametrize("fault", [None, "cut_step", "collection", "return_step", "signed_budget", "risk", "failed_prefix", "stage_charge"])
@pytest.mark.parametrize(("cadence", "ratio"), [(16, .35), (8, .25), (16, .25)])
def test_cut_arm_requires_the_complete_frozen_cadence(policy, tmp_path, monkeypatch, fault, cadence, ratio):
    deadline = importlib.import_module("pruning_deadline")
    staged = fault == "stage_charge"
    state = {"cycle": 1, "step": 1500, "checkpoint": str(tmp_path / "parent"), "live_weights": 100000}
    compute = SimpleNamespace(checkpoint=lambda: 100.)
    run = tmp_path / "training"
    run.mkdir()
    endpoint = run / "checkpoint"
    endpoint.mkdir()
    meta = endpoint / "meta.json"
    meta.write_text('{}')
    os.utime(meta, (1234567890, 1234567890))
    cut = {"pack": str(tmp_path / "pack.pt"), "sha256": "test", "risk_cap": .001, "method": "curvature"}
    interval, offset, _ = policy.BOUNDED_SCHEDULE[cadence]
    lower_defrost = ratio < .35
    returned = round(40 * ratio)
    events = []
    for i in range(cadence):
        step = 1500 + i * interval
        row = {"kind": "prune", "step": step, "pos_n": 40, "pos_sum": .001, "pos_rms_ceiling": .0009,
               "method": "curvature", "neg_n": 0}
        row.update({"collector_steps": interval} if i else {"first_mask_sha256": "test"})
        events.extend((row, {"kind": "defrost", "step": step + offset, "restored": returned, "target": returned}))
    if fault == "cut_step":
        events[2]["step"] += 1
    elif fault == "collection":
        events[2]["collector_steps"] += 1
    elif fault == "return_step":
        key = "target" if lower_defrost else "step"
        events[3][key] += 1
    elif fault == "signed_budget":
        events[2]["pos_sum"] = .0021
    elif fault == "risk":
        events[2]["pos_rms_ceiling"] = None
    elif fault == "failed_prefix":
        events = [row for row in events if row["step"] <= state["step"] + 250]
        events[2]["pos_sum"] = 0
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))

    def recover(name, root, source, step, recipe, budget, horizon, **kwargs):
        assert recipe["cut_cadence"] == cadence and recipe["defrost_ratio"] == ratio
        assert budget == .002 * cadence / 4
        if fault == "failed_prefix":
            return None, step + 250, run, "integrated_safety_stop"
        if staged:
            assert kwargs["extend_reference"]() == [{"step": step + 4000}]
            return endpoint, step + 4000, run, "extension_accepted"
        return endpoint, step + 1750, run, "base_accepted"

    settings = {"cut_cadence": cadence, "defrost_ratio": ratio, "prunable_weights": 200000, "max_loss": .69, "min_top1": .835}
    extra = {"bounded_cut": cut}
    if staged:
        settings["registered_recovery_stage"] = state["step"] + 3500

        def append_reference(owner):
            assert owner == "cut_trial"
            return [{"step": state["step"] + 4000}], .25

        extra["extend_reference"] = append_reference
    monkeypatch.setattr(deadline, "meter_stamp", lambda *args: {})
    monkeypatch.setattr(deadline, "charged_since", lambda *args: 1.)
    monkeypatch.setattr(deadline, "recovery_horizon", lambda *args: {})
    monkeypatch.setattr(deadline, "recovery_summary", lambda *args: {})
    monkeypatch.setattr(deadline, "recover_in_process", recover)
    monkeypatch.setattr(deadline, "compression", lambda *args: 2.01)
    monkeypatch.setattr(deadline, "acceptable", lambda *args: True)
    args = (tmp_path, tmp_path, state, settings, compute, "cut_trial", "curvature", .002, 40)
    if fault and not staged:
        with pytest.raises(ValueError, match="frozen lower defrost" if lower_defrost else "frozen split cadence"):
            deadline.cut_arm(*args, **extra)
        return
    receipt = deadline.cut_arm(*args, **extra)
    assert receipt["checkpoint"] and len(receipt["cuts"]) == cadence
    assert receipt.get("cut_cadence", 8) == cadence and receipt.get("defrost_ratio", .35) == ratio
    assert receipt["finished_at"] == 1234567890
    assert receipt["seconds"] == (.75 if staged else 1.)
    if staged:
        assert receipt["reference_tail_seconds"] == .25
    assert deadline.cut_arm(*args, **extra) == receipt
    (tmp_path / "cut_trial/arm.json").unlink()
    assert deadline.cut_arm(*args, **extra) == receipt
    changed = {"defrost_ratio": .35} if lower_defrost else {"cut_cadence": 8}
    with pytest.raises(ValueError, match="arm differs"):
        deadline.cut_arm(*args[:3], {**settings, **changed}, *args[4:], **extra)


@pytest.mark.parametrize(("seconds_per_cycle", "needs_challenger"), [(1350, False), (1750, True)])
@pytest.mark.parametrize("method", ["block", "curvature"])
def test_pace_does_not_interrupt_qualified_recipe_when_complete_cycles_meet_rate(
    policy, tmp_path, monkeypatch, seconds_per_cycle, needs_challenger, method,
):
    dose = {"target": 219884, "budget": .016967, "risk_cap": .0000256}
    previous = {"bounded": True, "active": "block", "dose": dose, "comparison_complete": False}
    rows = [{"cycle": cycle, "accepted_at": cycle * seconds_per_cycle,
             "wall_start": (cycle - 1) * seconds_per_cycle, "net_removed": 1143400,
             "cycle_compute_seconds": seconds_per_cycle, "deadline_policy": previous}
            for cycle in (370, 371)]
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    # Only two indivisible acceptances fell inside the wall-clock hour.
    pace = {"on_pace": False, "required": 2_690_000, "net": 2_286_800}
    proposal = policy.pace_challenger(tmp_path, rows[-1], pace, [], method)
    assert (proposal is not None) == needs_challenger


def test_repeated_signed_budget_underfill_switches_to_a_same_total_dose_trial(policy, tmp_path, monkeypatch):
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    previous = {"bounded": True, "active": "curvature", "dose": dose, "comparison_complete": False,
                "last_comparison": 0., "failures": [], "measured": {"budget_underfills": 2}}
    rows = [{"cycle": i, "wall_start": i * 1400, "accepted_at": (i + 1) * 1400,
             "net_removed": 1_000_000, "cycle_compute_seconds": 1400, "deadline_policy": dict(previous),
             "checkpoint": f"checkpoint_{i}", "live_weights": 60_000_000} for i in (400, 401)]
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    pace = {"on_pace": True, "required": 2_700_000, "stalled": False}
    monkeypatch.setattr(policy, "hour_at", lambda *args: pace)
    settings = {"prunable_weights": 295889472, "pace_driven_pruning": True}
    plan = policy.cycle_plan(tmp_path, tmp_path, rows[-1], settings, SimpleNamespace(deadline=time.time() + 15 * 3600))
    assert plan["compare"] and plan["cut_cadence"] == 16
    assert plan["dose"] == {**dose, "target": dose["target"] // 2, "budget": dose["budget"] / 2}
    assert plan["pace_trial"]["incumbent"] == {"method": "curvature", "dose": dose, "cut_cadence": 8}
    assert plan["pace_trial"]["minimum_arm_rate"] == 2_700_000
    assert plan["pace_trial"]["minimum_net"] >= 1130000

    rows[-1]["deadline_policy"]["split_cadence_failed_live"] = rows[-1]["live_weights"]
    assert policy.pace_challenger(tmp_path, rows[-1], pace, [], "curvature") is None


def test_recorded_signed_frontier_supports_more_16_cut_removals_at_same_cycle_budget(policy, tmp_path, monkeypatch):
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .000025607192583265714}
    previous = {"bounded": True, "active": "curvature", "dose": dose, "comparison_complete": False,
                "last_comparison": 0., "failures": [], "used_saved_early": "earlier_endpoint"}
    rows = [{"cycle": i, "wall_start": 0, "accepted_at": seconds, "net_removed": net,
             "cycle_compute_seconds": seconds, "deadline_policy": dict(previous)} for i, seconds, net in
            ((377, 1519, 1143400), (378, 1837, 1141925), (379, 1512, 1120970))]
    state = {"cycle": 380, "checkpoint": "earlier_checkpoint", "previous_checkpoint": "parent",
             "deadline_policy": dict(previous), "live_weights": 126000000}
    work = tmp_path / "cycle_380/bounded_incumbent_curvature"
    work.mkdir(parents=True)
    run = tmp_path / "incumbent"
    run.mkdir()
    policy.record(work / "arm.json", {"source": "parent", "mode": "curvature", "target": dose["target"],
                  "budget_per_cut": dose["budget"], "bounded_cut": {"risk_cap": dose["risk_cap"]}, "run": run.name})
    events = []
    for i, (half, full) in enumerate(((None, None), (.00337, .01609), (.00361, .02182), (.00378, .02094),
                                    (.00394, .02141), (.00331, .01522), (.004527, .02397), (.00355, .01655))):
        short = full is not None and full > dose["budget"]
        events.append({"kind": "prune", "step": 13350 + i * 132, "method": "curvature", "pos_target": dose["target"],
                       "budget_pos": dose["budget"], "risk_cap": dose["risk_cap"], "pos_limit": "budget" if short else "target",
                       "pos_n": 190000 if short else dose["target"], "pos_min_half_spend": half, "pos_min_target_spend": full})
    metrics = run / "metrics.jsonl"
    metrics.write_text("".join(json.dumps(row) + "\n" for row in events))
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    pace = {"on_pace": False, "required": 2.77e6}
    failure = {"method": "curvature", "cycle": 380}
    candidate, trial = policy.pace_challenger(tmp_path, state, pace, [failure], "curvature")
    assert 130000 <= candidate["target"] <= 132000 and candidate["risk_cap"] == dose["risk_cap"]
    assert candidate["budget"] * trial["cut_cadence"] == dose["budget"] * 8
    assert trial["expanded_split"] and trial["minimum_net"] > 1280000
    assert trial["minimum_arm_rate"] == 2.77e6 and trial["reference_cycles"] == [377, 378, 379]

    assert policy.pace_challenger(tmp_path, state, {**pace, "required": 3.2e6}, [failure], "curvature") is None
    events[2]["risk_cap"] *= 1.1
    metrics.write_text("".join(json.dumps(row) + "\n" for row in events))
    assert policy.pace_challenger(tmp_path, state, pace, [failure], "curvature") is None


def test_signed_budget_carry_needs_complete_affordable_snapshots(policy):
    nominal = .0169670606694572
    dose = {"target": 219884, "budget": nominal, "risk_cap": .0000256}
    policy_state = {"dose": dose, "active": "curvature", "measured": {
        "budget_underfills": 4, "frozen_first_spend": nominal,
        "minimum_cut_spends": [.013, .010, .010, .010, .01976, .018, .022, .020],
    }}
    rows = [{"cycle": i, "accepted_at": (i + 1) * 1450, "wall_start": i * 1450,
             "net_removed": 1080000, "deadline_policy": policy_state, "live_weights": 125000000}
            for i in (380, 381)]
    trial_dose, proposal = policy.budget_carry_proposal(rows, rows[-1], 2.7e6)
    assert trial_dose == dose and proposal["reference_cycles"] == [380, 381] and proposal["budget_carry"]
    assert proposal["minimum_net"] > 1137000
    assert policy.budget_carry_proposal(rows, rows[-1], 3.2e6) is None
    policy_state["measured"]["minimum_cut_spends"][1] = .02  # The first full cut spent its whole allocation.
    assert policy.budget_carry_proposal(rows, rows[-1], 2.7e6) is None


def test_signed_budget_carry_replays_all_sixteen_short_windows(policy, tmp_path, monkeypatch):
    nominal = .0084835303347286
    dose = {"target": 131000, "budget": nominal, "risk_cap": .0000256}
    costs = [.00307, .00570, .00690, .00642, .00678, .00905, .00885, .01002]
    recipe = {"dose": dose, "active": "curvature", "cut_cadence": 16, "bounded": True, "comparison_complete": False, "measured": {
        "budget_underfills": 6, "frozen_first_spend": .008483286, "minimum_cut_spends": costs + costs,
    }}
    rows = [{"cycle": i, "accepted_at": (i + 1) * 1600, "wall_start": i * 1600,
             "net_removed": 1310000, "deadline_policy": recipe, "live_weights": 125000000, "cycle_compute_seconds": 1600}
            for i in (381, 382)]
    proposed_dose, proposal = policy.budget_carry_proposal(rows, rows[-1], 2.8e6)
    assert proposed_dose == dose and proposal["minimum_net"] == 1355588 and proposal["budget_carry"]
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    pace = {"on_pace": False, "required": 3e6}
    _, timed_proposal = policy.pace_challenger(tmp_path, rows[-1], pace, [], "curvature")
    assert timed_proposal["budget_carry"] and timed_proposal["minimum_arm_rate"] == 3e6
    recipe["measured"]["minimum_cut_spends"].pop()
    assert policy.budget_carry_proposal(rows, rows[-1], 2.8e6) is None


def test_lower_defrost_uses_realized_rates_and_keeps_the_qualified_gross_dose(policy):
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    prior = {"dose": dose, "active": "curvature"}
    rows = [{"cycle": i, "wall_start": 0, "accepted_at": seconds, "net_removed": net,
             "deadline_policy": dict(prior)} for i, seconds, net in
            ((377, 1519, 1143400), (378, 1837, 1141925), (379, 1512, 1120970))]
    state = {"cycle": 380, "deadline_policy": dict(prior), "live_weights": 126000000}
    trial_dose, proposal = policy.lower_defrost_proposal(rows, state, 2.73e6)
    assert trial_dose == dose and proposal["reference_cycles"] == [377, 378, 379]
    assert proposal["defrost_ratio"] == .25 and proposal["minimum_net"] > 1250000
    assert proposal["minimum_arm_rate"] > 2.73e6
    assert policy.lower_defrost_proposal(rows, state, 3.2e6) is None
    fallback = {**state, "net_removed": 1086458}
    assert 1220000 < policy.lower_defrost_proposal(rows, fallback, 2.73e6)[1]["minimum_net"] < 1240000
    assert policy.lower_defrost_proposal(rows, {**fallback, "net_removed": 1000000}, 2.73e6) is None
    assert policy.lower_defrost_proposal(rows, {**state, "cycle": 381}, 2.73e6) is None
    state["deadline_policy"]["lower_defrost_failed_live"] = state["live_weights"]
    assert policy.lower_defrost_proposal(rows, state, 2.73e6) is None


def test_stable_lower_defrost_can_try_fifteen_percent_without_changing_the_gross_dose(policy):
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    recipe = {"dose": dose, "active": "curvature", "cut_cadence": 16, "budget_carry": True, "defrost_ratio": .25}
    rows = [{"cycle": i, "wall_start": start, "accepted_at": start + 1890, "net_removed": 1572000,
             "deadline_policy": dict(recipe)} for i, start in enumerate(range(0, 5670, 1890), 382)]
    state = {**rows[-1], "live_weights": 122000000}
    trial_dose, proposal = policy.lower_defrost_proposal(rows, state, 3.1e6)
    assert trial_dose == dose and proposal["reference_cycles"] == [382, 383, 384]
    assert proposal["defrost_ratio"] == .15 and proposal["minimum_net"] == 1745968
    assert proposal["minimum_arm_rate"] == 3.1e6
    assert policy.lower_defrost_proposal(rows, state, 3.5e6) is None
    state["deadline_policy"].update(lower_defrost_failed_live=state["live_weights"], lower_defrost_failed_ratio=.15)
    assert policy.lower_defrost_proposal(rows, state, 3.1e6) is None


def test_stable_fifteen_cut_schedule_can_try_twenty_five_percent_returns(policy):
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    recipe = {"dose": dose, "active": "curvature", "cut_cadence": 15, "budget_carry": True, "defrost_ratio": .30}
    rows = [{"cycle": i, "wall_start": start, "accepted_at": start + 1600, "net_removed": 1375500,
             "deadline_policy": dict(recipe)} for i, start in enumerate(range(0, 4800, 1600), 382)]
    state = {**rows[-1], "live_weights": 122000000}
    proposal = policy.lower_defrost_proposal(rows, state, 3.15e6)
    assert proposal is not None
    alternative, trial = proposal
    assert alternative == dose and trial["defrost_ratio"] == .25 and trial["minimum_net"] == 1444275
    assert trial["comparison_seconds"] == 3600 and trial["minimum_arm_rate"] > 3.15e6


def test_stable_fifteen_cut_schedule_can_qualify_twenty_five_percent_in_stages(policy):
    dose = {"target": 131000, "budget": .00848, "risk_cap": .0000256}
    recipe = {"dose": dose, "active": "curvature", "cut_cadence": 15, "budget_carry": True, "defrost_ratio": .30}
    rows = [{"cycle": i, "wall_start": start, "accepted_at": start + 1450, "net_removed": 1375500,
             "deadline_policy": dict(recipe)} for i, start in enumerate(range(0, 4350, 1450), 382)]
    state = {**rows[-1], "live_weights": 122000000}
    _, trial = policy.lower_defrost_proposal(rows, state, 3.8e6)
    assert trial["reference_cycles"] == [382, 383, 384]
    assert trial["defrost_ratio"] == .25 and trial["following_defrost_ratio"] == .15
    assert trial["minimum_arm_rate"] == pytest.approx(1.02 * 1375500 * 3600 / 1450)
    state["deadline_policy"].update(lower_defrost_failed_live=state["live_weights"], lower_defrost_failed_ratio=.15)
    assert policy.lower_defrost_proposal(rows, state, 3.8e6) is None


def test_stable_compact_cadence_can_qualify_fewer_returns_without_fewer_cuts(policy):
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    recipe = {"dose": dose, "active": "curvature", "cut_cadence": 36, "budget_carry": True, "defrost_ratio": .30}
    net, rate = 3301200, 4_400_000
    seconds = 3600 * net / rate
    rows = [{"cycle": cycle, "wall_start": 0., "accepted_at": seconds, "net_removed": net,
             "deadline_policy": dict(recipe)} for cycle in (383, 384, 385)]
    state = {**rows[-1], "deadline_policy": dict(recipe), "live_weights": 112000000}
    alternative, trial = policy.lower_defrost_proposal(rows, state, 5_030_000)
    assert alternative == dose and trial["reference_cycles"] == [383, 384, 385]
    assert (trial["defrost_ratio"], trial["following_defrost_ratio"]) == (.25, .15)
    assert trial["minimum_arm_rate"] == pytest.approx(1.02 * 5_030_000 * .75 / .85)
    rows[0]["deadline_policy"]["cut_cadence"] = 30
    assert policy.lower_defrost_proposal(rows, state, 5_030_000) is None


@pytest.mark.parametrize(("cadence", "offset", "extra"), [
    (15, -250, -250), (15, 750, 750), (36, 250, 0), (35, 1000, 0), (35, 1250, 250), (35, 1750, 750),
])
def test_pace_recovery_delay_excludes_the_required_post_cut_holdout_window(policy, cadence, offset, extra):
    row = {"deadline_policy": {"cut_cadence": cadence},
           "recovery_horizon": {"outcome": {"offset": offset, "status": "passed"}}}
    assert policy.accepted_extension_steps(row) == extra


def test_fully_matched_split_can_try_lower_defrost_on_the_next_parent(policy, tmp_path, monkeypatch):
    now = time.time()
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    prior = {"bounded": True, "active": "curvature", "dose": dose, "last_comparison": now, "wins": 1,
             "comparison_complete": True, "failures": [], "cut_cadence": 16, "budget_carry": True,
             "cut_cadence_changed_cycle": 380, "budget_carry_changed_cycle": 380, "recovery_profile": "early",
             "post_stop_split": {"candidate_rate": 2.951e6}, "measured": {"cuts": 16, "min_count": 131000}}
    state = {"cycle": 380, "checkpoint": "parent", "accepted_at": now, "net_removed": 1362400,
             "live_weights": 126063530, "deadline_policy": prior}
    pace = {"on_pace": False, "stalled": False, "required": 2.98e6}
    monkeypatch.setattr(policy, "recent", lambda *args: [])
    monkeypatch.setattr(policy, "hour_at", lambda *args: pace)
    settings = {"prunable_weights": 295889472, "pace_driven_pruning": True, "recovery_profile": "early"}
    compute = SimpleNamespace(deadline=now + 37 * 3600)
    plan = policy.cycle_plan(tmp_path, tmp_path, state, settings, compute)
    trial = plan["pace_trial"]
    assert plan["dose"] == dose and plan["cut_cadence"] == 16 and plan["budget_carry"]
    assert plan["compare"] and trial["reference_cycles"] == [380]
    assert trial["defrost_ratio"] == .25 and trial["comparison_seconds"] == 3600
    assert trial["minimum_net"] == math.ceil(.98 * 1572000) and trial["minimum_arm_rate"] >= pace["required"]
    assert trial["incumbent"] == {"dose": dose, "method": "curvature", "cut_cadence": 16,
                                  "budget_carry": True, "defrost_ratio": .35}
    # Publishing the previous candidate reduces the required rate slightly. Its
    # standalone rate still needs headroom to absorb ordinary cycle overhead.
    _, after_publication = policy.pace_challenger(tmp_path, state, {**pace, "required": 2.946e6}, [], "curvature")
    assert after_publication["defrost_ratio"] == .25 and after_publication["minimum_arm_rate"] == trial["minimum_arm_rate"]
    for changed in ({"comparison_complete": False}, {"measured": {"cuts": 16, "min_count": 130999}},
                    {"post_stop_split": {"candidate_rate": 2.1e6}}, {"lower_defrost_failed_live": 126050000}):
        altered = {**state, "deadline_policy": {**prior, **changed}}
        assert policy.pace_challenger(tmp_path, altered, pace, [], "curvature") is None
    assert policy.pace_challenger(tmp_path, state, {**pace, "required": 2.8e6}, [], "curvature") is None
    switched = {**state, "previous_checkpoint": "old", "step": 1008750, "deadline_policy": {
        **prior, "post_stop_split": {"candidate_rate": 2.15e6, "recovery_label_smoothing": 0., "extension_from": 1008000},
    }}
    directory = tmp_path / "cycle_380"
    directory.mkdir()
    assert policy.pace_challenger(tmp_path, switched, pace, [], "curvature") is None
    receipt = {"source": "old", "start": 1008000, "end": 1008750, "net": 1362400,
               "switch_to_plain": True, "arm_seconds": 1661.79}
    policy.record(directory / policy.SWITCHED_CE_TAIL, receipt)
    _, proposed = policy.pace_challenger(tmp_path, switched, pace, [], "curvature")
    assert proposed["defrost_ratio"] == .25 and proposed["recovery_smoothing_switch"] == {"offset": 1000, "value": 0.}
    recovery = {"recovery_smoothing_switch": proposed["recovery_smoothing_switch"], "recovery_profile": "early",
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6}
    schedule, suffix = policy.control_schedule(recovery, switched["step"])
    assert schedule["control_schedule"]["label_smoothing_switch"] == {"step": 1009750, "value": 0.} and suffix
    policy.record(directory / policy.SWITCHED_CE_TAIL, {**receipt, "end": 1008500})
    assert policy.pace_challenger(tmp_path, switched, pace, [], "curvature") is None


def test_full_row_limited_cycle_can_qualify_fewer_returns_immediately(policy):
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    split = {"candidate_rate": 3.34e6, "saved_reference": True}
    prior = {"dose": dose, "cut_cadence": 15, "budget_carry": True, "defrost_ratio": .3,
             "comparison_complete": True, "row_cut_fraction": .005, "row_cut_fraction_max": .02,
             "post_stop_split": split, "measured": {"cuts": 15, "min_count": 131000}}
    state = {"cycle": 380, "net_removed": 1375500, "live_weights": 126050430, "deadline_policy": prior}
    chosen, trial = policy.matched_split_lower_defrost(state, 3.35e6)
    assert chosen == dose and trial["reference_cycles"] == [380] and trial["defrost_ratio"] == .25
    assert trial["minimum_net"] == math.ceil(.98 * 1473750) and trial["minimum_arm_rate"] == pytest.approx(3.4068e6)
    _, bridge = policy.matched_split_lower_defrost(state, 3.8e6)
    assert bridge["defrost_ratio"] == .25 and bridge["following_defrost_ratio"] == .15
    assert bridge["minimum_arm_rate"] == pytest.approx(3.42e6)
    assert policy.matched_split_lower_defrost(state, 4.2e6) is None
    assert policy.matched_split_lower_defrost({**state, "net_removed": 1375499}, 3.35e6) is None
    for changed in ({"saved_reference": False}, {"recovery_affine": True}, {"candidate_rate": 2.7e6}):
        altered = {**state, "deadline_policy": {**prior, "post_stop_split": {**split, **changed}}}
        assert policy.matched_split_lower_defrost(altered, 3.35e6) is None


def test_qualified_averaged_window_can_test_lower_returns_in_next_cycle(policy):
    dose, cadence = {"target": 131000, "budget": .05, "risk_cap": .000032}, 31
    net = cadence * 91700
    split = {"candidate_rate": 5.5e6, "saved_reference": True, "routine_candidate_seconds": 3600 * net / 5.0e6}
    prior = {"dose": dose, "cut_cadence": cadence, "budget_carry": True, "defrost_ratio": .3,
             "comparison_complete": True, "recovery_weight_average_every": 250,
             "post_stop_split": split, "measured": {"cuts": cadence, "min_count": 131000}}
    state = {"cycle": 382, "net_removed": net, "live_weights": 121832230, "deadline_policy": prior}
    chosen, trial = policy.matched_split_lower_defrost(state, 5.5e6)
    assert chosen == dose and trial["reference_cycles"] == [382]
    assert trial["defrost_ratio"] == .25 and trial["following_defrost_ratio"] == .15
    assert trial["minimum_net"] == math.ceil(.98 * cadence * 98250) and trial["minimum_arm_rate"] == pytest.approx(5.1e6)
    split.pop("routine_candidate_seconds")
    assert policy.matched_split_lower_defrost(state, 5.5e6) is None
    calibration = 3600 * net / 5.0e6 - 3600 * net / 5.5e6
    _, restored = policy.matched_split_lower_defrost(state, 5.5e6, calibration_seconds=calibration)
    assert restored == trial


def test_paired_margin_acceptance_uses_measured_startup_for_next_return_trial(policy, tmp_path):
    root = tmp_path
    work = root / "cycle_383"
    label = "bounded_pace_margin_recovery_curvature"
    arm_dir = work / label
    arm_dir.mkdir(parents=True)
    run = "fast_c383_deadline_" + label
    step, net = 1015750, 2842700
    checkpoint = str(root / run / f"ckpt/step_{step:08d}")
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    prior = {"active": "curvature", "cut_cadence": 31, "budget_carry": True, "defrost_ratio": .3,
             "comparison_complete": True, "dose": dose, "recovery_weight_average_every": 250,
             "averaged_recovery_margin_weight": .10, "measured": {"cuts": 31, "min_count": 131000}}
    state = {"cycle": 383, "checkpoint": checkpoint, "previous_checkpoint": "parent", "net_removed": net,
             "step": step, "live_weights": 120000000, "deadline_policy": prior}
    policy.record(work / policy.MARGIN_STARTUP_PLAN, {"plan": {"wall_start": 700., "comparison_wall_start": 1000.}})
    policy.record(arm_dir / "arm.json", {"source": "parent", "checkpoint": checkpoint, "net": net,
                                       "averaged_recovery_margin_weight": .10, "finished_at": 1000. + net * 3600 / 5.0e6})
    pair = {"source": "parent", "checkpoint": checkpoint, "passed": True,
            "window": [{"step": point, "passed": True} for point in (step - 500, step - 250, step)]}
    path = work / f"{run}_pair.json"
    policy.record(path, pair)
    reference = policy.margin_comparison_reference(root, state)
    assert reference["candidate_rate"] == pytest.approx(5.0e6)
    _, trial = policy.pace_challenger(root, state, {"on_pace": False, "required": 5.5e6}, [], "curvature")
    assert trial["defrost_ratio"] == .25 and trial["following_defrost_ratio"] == .15
    pair["window"][-1]["passed"] = False
    policy.record(path, pair)
    assert policy.margin_comparison_reference(root, state) is None


def test_qualified_fixed_recovery_offers_same_dose_integrated_lr_comparison(policy, tmp_path, monkeypatch):
    now = time.time()
    dose, cadence = {"target": 131000, "budget": .05, "risk_cap": .000032}, 31
    split = {"candidate_rate": 4.1e6, "saved_reference": True, "fixed_tail_lr": 1e-5,
             "cut_run": "fast_c382_deadline_bounded_averaged_window"}
    prior = {"bounded": True, "active": "curvature", "last_comparison": now, "dose": dose, "failures": [],
             "cut_cadence": cadence, "budget_carry": True, "defrost_ratio": .3, "recovery_profile": "early",
             "comparison_complete": True, "recovery_weight_average_every": 250,
             "post_stop_split": split, "measured": {"cuts": cadence, "min_count": 131000}}
    state = {"cycle": 382, "checkpoint": "accepted", "accepted_at": now, "net_removed": 2842700,
             "live_weights": 121832230, "deadline_policy": prior}
    settings = {"training_lr": 1.5e-5, "extension_lr": 7.5e-6, "recovery_profile": "early",
                "pace_driven_pruning": True, "prunable_weights": 295889472}
    monkeypatch.setattr(policy, "hour_at", lambda *a: {"on_pace": False, "stalled": False, "required": 5.5e6})
    plan = policy.cycle_plan(tmp_path, tmp_path, state, settings, SimpleNamespace(deadline=now + 72000))
    trial = plan["pace_trial"]
    assert plan["compare"] and plan["methods"] == ["curvature"] and plan["dose"] == dose
    assert plan["cut_cadence"] == cadence and plan["defrost_ratio"] == .3
    assert trial["averaged_recovery_lr"] == 1e-5 and trial["minimum_net"] == 2785846
    assert trial["minimum_arm_rate"] == pytest.approx(4.182e6)
    assert policy.integrated_average_recovery_proposal({**state, "net_removed": 1375500}, settings) is None
    assert policy.integrated_average_recovery_proposal({**state, "deadline_policy": {**prior, "comparison_complete": False}}, settings) is None


def test_margin_trial_uses_prior_wide_recovery_evidence_on_the_new_accepted_parent(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_382"
    work.mkdir()
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    prior = {"active": "curvature", "recovery_profile": "early", "cut_cadence": 15, "defrost_ratio": .3,
             "budget_carry": True, "dose": dose}
    state = {"cycle": 382, "checkpoint": "new_accepted", "previous_checkpoint": "earlier_accepted", "deadline_policy": prior}
    stem = "fast_c382_deadline_bounded_averaged_window_tail_1014500"
    step = 1015000
    run = root / f"{stem}_tail_1015500"
    (run / "ckpt").mkdir(parents=True)
    (run / "ckpt/latest").write_text(f"step_{step:08d}")
    plan = {"source": "earlier_accepted", "dose": dose, "defrost_ratio": .3, "cut_cadence": 31, "fixed_tail_lr": 1e-5,
            "settle_run": stem, "minimum_end": step, "tail_end": 1015500, "train_img_size": 224,
            "minimum_net": 2785846, "minimum_arm_rate": 3.2e6}
    policy.record(work / policy.AVERAGED_WINDOW_SETTLE_PLAN, plan)
    policy.record(work / policy.AVERAGED_WINDOW_SETTLE_RESULT,
                  {"source": "earlier_accepted", "reason": policy.TRAINING_CROP_STAGED_TAIL_MISS})
    metrics = {at: {"top1": top1, "loss": .625} for at, top1 in ((step - 500, .8364), (step - 250, .8351), (step, .8345))}
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: run / f"ckpt/step_{step:08d}")
    monkeypatch.setattr(policy, "holdout", lambda *a: metrics)
    settings = {"max_loss": .69, "min_top1": .835, "extension_lr": 7.5e-6, "training_lr": 1.5e-5}
    proposed, trial = policy.margin_recovery_proposal(root, state, settings, 5.5e6)
    assert proposed == dose and trial["cut_cadence"] == 31 and trial["same_dose_cadence"]
    assert trial["minimum_net"] == 2785846 and trial["minimum_arm_rate"] == 4.4e6
    assert trial["averaged_recovery_margin_weight"] == .10 and trial["bounded_train_img_size"] == 224
    assert policy.margin_recovery_proposal(root, {**state, "previous_checkpoint": "different"}, settings, 5.5e6) is None
    (run / "ckpt/latest").unlink()
    (run / "metrics.jsonl").write_text(json.dumps({"kind": "recovery_decision", "step": step, "status": "trend_stop"}) + "\n")
    assert policy.margin_recovery_proposal(root, state, settings, 5.5e6) == (proposed, trial)
    metrics[step]["top1"] = .8339
    assert policy.margin_recovery_proposal(root, state, settings, 5.5e6) is None


def test_same_parent_margin_trial_waits_until_narrow_fallback_cannot_fill(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_382"
    work.mkdir()
    dose = {"target": 100, "budget": .05, "risk_cap": .000032}
    state = {"cycle": 381, "step": 1010750, "checkpoint": "prior", "live_weights": 124674930, "deadline_policy": {"dose": dose}}
    incumbent = {"source": "prior", "method": "curvature", "dose": dose, "cut_cadence": 15, "defrost_ratio": .3,
                 "clock": {"remaining_seconds": 70000}}
    policy.record(work / policy.INCUMBENT_RECOVERY_PATH, incumbent)
    pack = {"pack": "verified", "sha256": "exact", "risk_cap": .000032}
    policy.record(work / policy.AVERAGED_WINDOW_SETTLE_PLAN, {"pool_tier": pack, "train_img_size": 224})
    run = root / "fast_c382_deadline_bounded_incumbent_after_comparison_curvature"
    run.mkdir()
    policy.record(run / "config.json", {"init": {"ckpt": "prior"}, "prune": {"adaptive_cut_target": 100},
                                         "defrost": {"ratio": .3, "repair_recent": True}})
    metrics = run / "metrics.jsonl"
    cuts = [{"kind": "prune", "step": state["step"] + i * 64, "pos_n": n, "risk_cap": .000032}
            for i, n in enumerate((100, 95, 85, 80))]

    def write(rows):
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))

    proposal = {"cut_cadence": 31, "minimum_net": 2100, "averaged_recovery_lr": 1e-5, "averaged_recovery_margin_weight": .10}
    monkeypatch.setattr(policy, "margin_recovery_proposal", lambda *a: (dose, proposal))
    settings, deadline = {"prunable_weights": 295889472}, time.time() + 70000
    write(cuts[:3])
    assert policy.margin_window_plan(root, work, state, settings, deadline) is None
    write(cuts)
    plan = policy.margin_window_plan(root, work, state, settings, deadline)
    assert plan["fallback_maximum_net"] == 1022 and plan["fallback_minimum_net"] == 1029
    assert plan["pool_tier"] == pack and plan["train_img_size"] == 224 and plan["minimum_net"] == 2100
    assert policy.margin_window_plan(root, work, state, settings, deadline) == plan


def test_full_margin_plateau_offers_one_rank_recovery_comparison(policy, tmp_path, monkeypatch):
    label = "bounded_pace_margin_recovery_curvature"
    work = tmp_path / "cycle_383"
    (work / label).mkdir(parents=True)
    dose, cadence = {"target": 131000, "budget": .05, "risk_cap": .000032}, 31
    prior = {"active": "curvature", "recovery_profile": "early", "cut_cadence": 15, "budget_carry": True,
             "defrost_ratio": .3, "dose": dose}
    state = {"cycle": 383, "checkpoint": "accepted", "previous_checkpoint": "parent", "deadline_policy": prior}
    trial = {"cut_cadence": cadence, "same_dose_cadence": True, "gross_fraction": .98,
             "bounded_train_img_size": 224, "averaged_recovery_lr": 1e-5, "minimum_net": 2785846,
             "minimum_arm_rate": 4.55e6, "comparison_seconds": 4700}
    overlay = work / policy.MARGIN_STARTUP_PLAN
    plan = {"source": "parent", "dose": dose, "pace_trial": trial}
    policy.record(overlay, {"plan": plan})
    policy.record(work / "bounded_pace_trial.json", {"source": "parent", "reason": "holdout",
                                                    "averaged_recovery_margin_weight": .10})
    arm = {"source": "parent", "checkpoint": None, "run": f"fast_c383_deadline_{label}", "reason": "integrated_plateau",
           "cut_cadence": cadence, "defrost_ratio": .3, "train_img_size": 224, "averaged_recovery_margin_weight": .10,
           "cuts": [{"pos_n": 131000}] * cadence, "defrosts": [{"restored": 39300}] * cadence, "step": 1015750,
           "recovery": {"outcome": {"loss_fails": False, "top1_fails": True}}}
    policy.record(work / label / "arm.json", arm)
    metrics = {step: {"top1": top1, "loss": .634} for step, top1 in [(1015250, .8359), (1015500, .8339), (1015750, .8324)]}
    monkeypatch.setattr(policy, "holdout", lambda *a: metrics)
    settings = {"max_loss": .69, "min_top1": .835}
    proposed, rank_trial = policy.margin_recovery_proposal(tmp_path, state, settings, 6e6)
    assert proposed == dose and rank_trial["cut_cadence"] == cadence and rank_trial["minimum_net"] == trial["minimum_net"]
    assert rank_trial["averaged_recovery_rank_temperature"] == .25 and rank_trial["averaged_recovery_margin_weight"] == .15
    assert rank_trial["minimum_arm_rate"] == 4.8e6
    settings["min_top1"] = .837
    assert policy.margin_recovery_proposal(tmp_path, state, settings, 6e6) is None
    settings["min_top1"] = .835
    replay, replay_result = work / policy.MARGIN_WINDOW_PLAN, work / policy.MARGIN_WINDOW_RESULT
    policy.record(replay, rank_trial)
    policy.record(replay_result, {"reason": "matched holdout"})
    assert policy.margin_recovery_proposal(tmp_path, state, settings, 6e6) is None
    replay.unlink()
    replay_result.unlink()
    trial["averaged_recovery_rank_temperature"] = .25
    policy.record(overlay, {"plan": plan})
    assert policy.margin_recovery_proposal(tmp_path, state, settings, 6e6) is None


def test_rank_recovery_reuses_full_resolution_opening_after_the_incumbent_plateaus(policy, tmp_path, monkeypatch):
    week = importlib.import_module("pruning_week")
    work = tmp_path / "cycle_383"
    pack = work / "bounded_margin/curvature/calibration.pt"
    pack.parent.mkdir(parents=True)
    pack.touch()
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    state = {"cycle": 382, "checkpoint": "parent", "live_weights": 123325395, "deadline_policy": {"dose": dose}}
    settings = {"prunable_weights": 295889472, "row_cut_fraction": .005, "row_cut_fraction_max": .02, "signed_spend_margin": .004}
    now = time.time()
    trial = {"comparison_seconds": 4700, "averaged_recovery_rank_temperature": .25}

    def propose(root, work, reference, settings, required):
        assert reference["previous_checkpoint"] == state["checkpoint"] and reference["cycle"] == 383
        assert 6e6 < required < 6.1e6
        return dose, trial

    monkeypatch.setattr(policy, "rank_recovery_proposal", propose)
    overlay = work / policy.MARGIN_STARTUP_PLAN
    overlay.touch()
    os.utime(overlay, (now - 1200, now - 1200))
    metadata = {**dose, "source": "parent", "train_img_size": 224, "label_smoothing": 0., "block": True, "curvature": True,
                "row_cut_fraction": .005, "first_row_cut_fraction_max": .02, "minimize_signed_spend": True,
                "signed_spend_margin": .004, "activation_residual": True,
                "initial_cut": {"pos_n": 131000, "pos_sum": .023}, "sha256": "digest"}
    sidecar = pack.with_suffix(".json")
    policy.record(sidecar, metadata)
    os.utime(sidecar, (now - 1080, now - 1080))
    former = work / "bounded_pace_margin_recovery_curvature/arm.json"
    former.parent.mkdir()
    policy.record(former, {"bounded_cut": {"pack": str(pack), "sha256": "digest"}})
    fallback = work / "bounded_incumbent_curvature/arm.json"
    fallback.parent.mkdir()
    deadline = now + 65000
    assert policy.margin_window_plan(tmp_path, work, state, settings, deadline) is None
    arm = {"source": "parent", "run": "fast_c383_deadline_bounded_incumbent_curvature", "checkpoint": None,
           "cut_cadence": 15, "defrost_ratio": .3, "target": 131000, "reason": "integrated_plateau", "finished_at": now}
    policy.record(fallback, arm)
    planned = policy.margin_window_plan(tmp_path, work, state, settings, deadline)
    assert planned == {
        **trial, "source": "parent", "dose": dose, "defrost_ratio": .3, "train_img_size": 224,
        "risk_backfill_caps": [], "in_process_averaging": True, "calibration_seconds": pytest.approx(120.),
        "pool_tier": {"pack": str(pack), "sha256": "digest", "risk_cap": dose["risk_cap"]},
    }
    policy.record(work / policy.MARGIN_WINDOW_PLAN, planned)
    policy.record(work / "bounded_settings.json", settings)
    phase = work / "bounded_margin_window"
    phase.mkdir()
    policy.record(phase / "phase_clock.json", {"wall_start": now})
    stop = {"reason": "Frozen reconstruction inputs do not match this branch"}
    assert week.verified_rank_pack_stop(tmp_path, state, stop, deadline)
    assert not week.verified_rank_pack_stop(tmp_path, state, {"reason": "Training failed"}, deadline)
    (phase / "rank_clock.json").touch()
    assert not week.verified_rank_pack_stop(tmp_path, state, stop, deadline)
    (phase / "rank_clock.json").unlink()
    policy.record(sidecar, {**metadata, "source": "another parent"})
    assert policy.margin_window_plan(tmp_path, work, state, settings, deadline) is None
    assert not week.verified_rank_pack_stop(tmp_path, state, stop, deadline)


def test_full_rank_recovery_shortfall_offers_rank_training_during_the_cuts(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    run = "fast_c383_deadline_bounded_margin_window"
    arm_path = work / "bounded_margin_window/arm.json"
    arm_path.parent.mkdir(parents=True)
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    prior = {"active": "curvature", "recovery_profile": "early", "cut_cadence": 15, "budget_carry": True, "dose": dose}
    state = {"cycle": 383, "checkpoint": "accepted", "previous_checkpoint": "parent", "live_weights": 123325395, "deadline_policy": prior}
    pack = work / "frozen.pt"
    pack.touch()
    tier = {"pack": str(pack), "sha256": "digest", "risk_cap": dose["risk_cap"]}
    trial = {"source": "parent", "dose": dose, "cut_cadence": 31, "same_dose_cadence": True, "gross_fraction": .98,
             "bounded_train_img_size": 224, "averaged_recovery_lr": 1e-5, "minimum_net": 2785846, "comparison_seconds": 4700,
             "averaged_recovery_margin_weight": .15, "averaged_recovery_rank_temperature": .25, "minimum_arm_rate": 4847144.,
             "pool_tier": tier, "calibration_seconds": 137.46}
    policy.record(work / policy.MARGIN_WINDOW_PLAN, trial)
    policy.record(work / policy.MARGIN_WINDOW_RESULT, {"source": "parent", "reason": "full-count recovery or throughput"})
    now = time.time()
    arm = {"source": "parent", "run": run, "checkpoint": None, "reason": "integrated_trend_stop", "cut_cadence": 31,
           "defrost_ratio": .3, "step": 1015750, "cuts": [{"pos_n": 131000}] * 31, "defrosts": [{"restored": 39300}] * 31,
           "recovery": {"outcome": {"top1_fails": True, "loss_fails": False}}, "finished_at": now,
           "bounded_cut": {"sha256": "digest"}}
    policy.record(arm_path, arm)
    history = {s: {"top1": t, "loss": .641} for s, t in zip((1015250, 1015500, 1015750), (.8312, .8313, .8325), strict=True)}
    monkeypatch.setattr(policy, "holdout", lambda *a: history)
    settings = {"min_top1": .835, "max_loss": .69, "prunable_weights": 295889472}
    selected, planned = policy.margin_recovery_proposal(tmp_path, state, settings, 6.2e6)
    assert selected == dose and planned["averaged_recovery_rank_from_start"] is True
    assert planned["defrost_ratio"] == .3 and planned["minimum_arm_rate"] == 4.96e6

    same = {**state, "cycle": 382, "checkpoint": "parent"}
    deadline = now + 65000
    assert policy.moving_rank_window_plan(tmp_path, work, same, settings, deadline) is None
    policy.record(work / policy.INCUMBENT_RECOVERY_PATH, {"source": "parent"})
    assert policy.moving_rank_window_plan(tmp_path, work, same, settings, deadline) is None
    narrow = work / "bounded_incumbent_curvature/arm.json"
    narrow.parent.mkdir()
    policy.record(narrow, {"source": "parent", "run": "fast_c383_deadline_bounded_incumbent_curvature", "checkpoint": None})
    assert policy.moving_rank_window_plan(tmp_path, work, same, settings, deadline)["averaged_recovery_rank_from_start"]
    fallback = work / "bounded_defrost_baseline_curvature/arm.json"
    fallback.parent.mkdir()
    policy.record(fallback, {"source": "parent", "run": "fast_c383_deadline_bounded_defrost_baseline_curvature", "checkpoint": None})
    reused = policy.moving_rank_window_plan(tmp_path, work, same, settings, deadline)
    assert reused["averaged_recovery_rank_from_start"] and reused["pool_tier"] == tier and reused["calibration_seconds"] == 137.46
    fallback_run = "fast_c383_deadline_bounded_defrost_baseline_curvature"
    policy.record(fallback, {"source": "parent", "run": fallback_run, "checkpoint": "absolute_only"})
    assert policy.moving_rank_window_plan(tmp_path, work, same, settings, deadline) is None
    pair = work / f"{fallback_run}_pair.json"
    policy.record(work / "bounded_blocker.json", {"source": "parent"})
    policy.record(pair, {"source": "parent", "checkpoint": "absolute_only", "passed": True})
    assert policy.moving_rank_window_plan(tmp_path, work, same, settings, deadline) is None
    policy.record(pair, {"source": "parent", "checkpoint": "absolute_only", "passed": False})
    assert policy.moving_rank_window_plan(tmp_path, work, same, settings, deadline) == reused
    policy.record(work / policy.MOVING_RANK_WINDOW_RESULT, {"source": "parent", "reason": "quality"})
    assert policy.moving_rank_window_plan(tmp_path, work, same, settings, deadline) is None


def test_timed_out_defrost_resumes_the_original_mask_only_once(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    pack = work / "bounded_base/curvature/calibration.pt"
    pack.parent.mkdir(parents=True)
    pack.touch()
    run = tmp_path / "fast_c383_deadline_bounded_defrost_baseline_curvature"
    parent, start, step, cadence = "accepted", 1012750, 1014461, 15
    dose = {"target": 100, "budget": .05, "risk_cap": .000032}
    settings = {"min_top1": .835, "max_loss": .69}
    state = {"cycle": 382, "step": start, "checkpoint": parent,
             "deadline_policy": {"active": "curvature", "dose": dose, "cut_cadence": cadence,
                                 "budget_carry": True, "defrost_ratio": .30}}
    now = time.time()
    deadline = now + 65000
    policy.record(work / "bounded_blocker.json", {"source": parent, "reason": "Comparison time allowance exhausted"})
    phase = work / "bounded_defrost_baseline_curvature"
    phase.mkdir()
    policy.record(phase / "recovery_plan.json",
                  {"source": parent, "step": start, "planned_steps": 1250,
                   "recipe": {**settings, "cut_cadence": cadence, "adaptive_cut_target": dose["target"],
                              "defrost_ratio": .35, "recovery_profile": "early"}})
    policy.record(pack.with_suffix(".json"), {"source": parent, "sha256": "digest"})
    defrost = {"ratio": .35, "every": 64, "offset": 33, "until_offset": 929, "repair_recent": True}
    config = {"run": run.name, "init": {"ckpt": parent}, "defrost": defrost,
              "train": {"steps": 3750, "recovery": {"min_steps": 1750, **settings}},
              "prune": {"bounded_method": "curvature", "bounded_budget_carry": True, "budget_pos": .05,
                        "every": 64, "until_offset": 896, "adaptive_cut_target": 100, "bounded_risk_cap": .000032,
                        "bounded_pack": str(pack), "bounded_digest": "digest"}}
    run.mkdir()
    policy.record(run / "config.json", config)
    checkpoint = run / f"ckpt/step_{step:08d}"
    checkpoint.mkdir(parents=True)
    policy.record(checkpoint / "meta.json",
                  {"step": step, "tracker": {"bounded_initial": {"sha256": "digest", "method": "curvature"}}})
    for name in ("model", "optimizer", "scheduler", "halt", "collector", "pruner", "defroster"):
        (checkpoint / f"{name}.pt").touch()
    events = []
    for index in range(cadence):
        cut = start + 64 * index
        events.extend([{"kind": "prune", "step": cut, "pos_n": 100, "method": "curvature"},
                       {"kind": "defrost", "step": cut + 33, "restored": 35, "target": 35,
                        "recent_cut_step": cut, "recent_gradient_steps": 33,
                        "recent_restarted": 35, "recent_signed_benefit": .05}])
    near = {"kind": "holdout", "step": 1014250, "top1": .8346, "loss": .6343}
    metrics = run / "metrics.jsonl"

    def metric_rows(rows):
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))

    metric_rows([*events, near])
    monkeypatch.setattr(policy, "carried_cuts_fit_budget", lambda *a, **k: True)
    assert policy.partial_defrost_resume_plan(tmp_path, work, state, settings, deadline, now=now) is None
    policy.record(work / policy.MOVING_RANK_WINDOW_RESULT,
                  {"source": parent, "dose": dose, "reason": "Rank training during wide cuts failed: full-count recovery or throughput"})
    metric_rows([*events[:-1], near])
    assert policy.partial_defrost_resume_plan(tmp_path, work, state, settings, deadline, now=now) is None
    metric_rows([*events, {**near, "top1": .8339}])
    assert policy.partial_defrost_resume_plan(tmp_path, work, state, settings, deadline, now=now) is None
    metric_rows([*events, near])
    saved = policy.partial_defrost_resume_plan(tmp_path, work, state, settings, deadline, now=now)
    assert (saved["step"], saved["net"], saved["checkpoint"]) == (step, 975, str(checkpoint))
    assert policy.partial_defrost_resume_plan(tmp_path, work, state, settings, now + 300, now=now) is None
    policy.record(work / "bounded_settings.json", settings)
    recovery = importlib.import_module("pruning_week")
    blocker = work / "bounded_blocker.json"
    reason = f"Bounded pruning has no qualified branch: Comparison time allowance exhausted. See {blocker}"
    assert recovery.request_post_stop_split(tmp_path, {}, state, reason, deadline)
    assert not recovery.request_post_stop_split(tmp_path, {}, state, "unrelated stop", deadline)
    policy.record(work / policy.PARTIAL_DEFROST_RESUME_PLAN, {**saved, "clock": {"occupied_seconds": 500.}})
    later = run / "ckpt/step_01015000"
    checkpoint.rename(later)
    meta = policy.read(later / "meta.json")
    policy.record(later / "meta.json", {**meta, "step": 1015000, "tracker": {**meta["tracker"], "recovery_decision": {"status": "passed"}}})
    assert policy.partial_defrost_resume_plan(tmp_path, work, state, settings, deadline, now=now) == saved
    policy.record(work / policy.PARTIAL_DEFROST_RESUME_RESULT, {"source": parent, "reason": "holdout"})
    assert policy.partial_defrost_resume_plan(tmp_path, work, state, settings, deadline, now=now) is None


def test_partial_defrost_publishes_only_after_its_original_paired_control(policy, tmp_path, monkeypatch):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    work = tmp_path / "cycle_383"
    work.mkdir()
    dose = {"target": 100, "budget": .05, "risk_cap": .000032}
    state = {"cycle": 382, "step": 1012750, "checkpoint": "parent", "live_weights": 100000,
             "deadline_policy": {"active": "curvature", "dose": dose, "wins": 2, "last_comparison": now,
                                 "cut_cadence": 15, "budget_carry": True, "defrost_ratio": .30}}
    settings = {"mode": "moving", "recovery_profile": "early", "prunable_weights": 200000}
    plan = {"dose": dose, "methods": ["curvature"], "compare": False, "failures": [], "cut_cadence": 15,
            "defrost_ratio": .30, "budget_carry": True}
    resume = {"source": "parent", "run": "saved", "dose": dose, "net": 975}
    policy.record(work / "bounded_clock.json", {"occupied_seconds": 0.})
    policy.record(work / policy.MOVING_RANK_WINDOW_RESULT, {"source": "parent", "dose": dose})
    policy.record(work / "bounded_transition.json", {"source": "parent", "dose": dose})
    monkeypatch.setattr(policy, "partial_defrost_resume_plan", lambda *a: resume)
    monkeypatch.setattr(policy, "pin_rollout", lambda *a: None)
    monkeypatch.setattr(policy, "cycle_plan", lambda *a: plan)
    monkeypatch.setattr(policy, "publish", lambda *a: a[-1])
    launches, pairs = [], []

    def pack(root, directory, source, tier, compute, left, **options):
        assert directory == work / "bounded_base/curvature"
        assert 0 < left() <= policy.PARTIAL_DEFROST_RESUME_SECONDS
        return {"pack": str(directory), "sha256": "exact", "risk_cap": tier["risk_cap"]}

    def arm(root, work, state, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        launches.append(label)
        assert state["checkpoint"] == "parent" and state["step"] == 1012750
        assert recipe["defrost_ratio"] == .35 and bounded_cut["budget_carry"]
        cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": .000032}] * 15
        return {"run": label, "checkpoint": "accepted", "mode": method, "seconds": 1500., "net": 974, "cuts": cuts}

    def qualify(root, work, state, recipe, compute, arm, left):
        pairs.append(left())
        if len(pairs) == 1:
            raise policy.TrialTimeLimit("Control committed while time expired")
        return True

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, initial_charge_seconds=9000, deadline=now+20000) as compute:
        result = policy.run_cycle(tmp_path, work, state, settings, compute)
    assert launches == ["bounded_defrost_baseline_curvature"] * 2 and len(pairs) == 2
    assert pairs[1] <= pairs[0]
    assert result["comparison_complete"] and result["dose"] == dose and result["lower_defrost_failed_ratio"] == .30
    assert policy.read(work / policy.PARTIAL_DEFROST_RESUME_PLAN)["clock"]["occupied_seconds"] >= 9000
    assert not (work / policy.PARTIAL_DEFROST_RESUME_RESULT).is_file()


@pytest.mark.parametrize("absolute_pass", [True, False])
def test_fixed_feature_recovery_pairs_the_identical_tail_only_after_absolute_pass(policy, tmp_path, monkeypatch, absolute_pass):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    work = tmp_path / "cycle_383"
    phase = work / "bounded_pace_margin_recovery_curvature"
    phase.mkdir(parents=True)
    policy.record(phase / "arm.json", {"source": "parent", "step": 4000})
    state = {"cycle": 382, "step": 1000, "checkpoint": "parent", "accepted_at": now - 1900.,
             "deadline_policy": {"cut_cadence": 15}}
    settings = {"training_lr": 1.5e-5, "extension_lr": 7.5e-6, "recovery_full_resolution_offset": 250}
    request = {"last_blocks": 2, "learning_rate": 1e-5, "cut_run": "wide", "endpoint": "wide_endpoint",
               "step": 4000, "end": 4750, "minimum_net": 2700000, "minimum_rate": 4.5e6, "already_spent": 1900.,
               "time_for_candidate": 300., "average_start": 3000, "margin_weight": .1, "prefix_lr_switch": 2250,
               "dose": {"target": 131000, "budget": .05, "risk_cap": .000032}, "cut_cadence": 31}
    candidate = tmp_path / "fixed/ckpt/step_00004750"
    candidate.mkdir(parents=True)
    rows = {step: {"step": step, "top1": .836, "loss": .637} for step in (4250, 4500, 4750)}
    policy.record(candidate / "meta.json", {"step": 4750})
    launches = []

    def continuation(root, source, recipe, compute, trial, end, net, left):
        assert trial["checkpoint"] == "wide_endpoint" and trial["step"] == 4000
        assert recipe["bounded_train_img_size"] == 224 and "recovery_full_resolution_offset" not in recipe
        assert recipe["fixed_tail_blocks"] == 2 and recipe["fixed_tail_lr"] == 1e-5
        assert end == 4750 and net == 2700000 and 0 < left() <= 300 + policy.CHECKPOINT_GRACE_SECONDS
        if not absolute_pass:
            raise policy.QualityStop("Saved split continuation failed the absolute holdout gate")
        cuts = [{"pos_n": 131000, "pos_sum": .03, "pos_rms_ceiling": .000028}] * 31
        return {"run": candidate.parents[1].name, "net": 2800000, "checkpoint": str(candidate), "cuts": cuts}

    def train(name, root, source, selection, start, steps, *, lr, before_launch, training_options):
        assert selection is None and training_options["skip_fixed_mask_collection"]
        launches.append((str(source), start, steps, lr, training_options.get("fixed_tail_blocks")))
        if start == 1000:
            assert training_options["fixed_recovery_average_start"] == 3000
            assert training_options["averaged_recovery_margin_weight"] == .1
            assert training_options["averaged_recovery_lr"] == 1e-5
            assert training_options["recovery_weight_average_every"] == 250
        else:
            assert "fixed_recovery_average_start" not in training_options
        return tmp_path / name / "ckpt" / f"step_{start + steps:08d}"

    monkeypatch.setattr(policy, "continue_saved_split", continuation)
    monkeypatch.setattr(policy, "train", train)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: True)
    monkeypatch.setattr(policy, "holdout", lambda *a: rows)
    monkeypatch.setattr(policy, "publish", lambda *a: (a[-2], a[-1]))
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, deadline=now+20000) as compute:
        result = policy.run_fixed_feature_tail(tmp_path, work, state, settings, compute, None, request)
    if not absolute_pass:
        assert not launches and result is None and (work / policy.FIXED_FEATURE_TAIL_RESULT).is_file()
        return
    assert launches == [("parent", 1000, 3000, 1.5e-5, None),
                        (str(tmp_path / "fast_c383_control_fixed_features_prefix_4000/ckpt/step_00004000"), 4000, 750, 1e-5, 2)]
    pair = policy.read(work / "fixed_pair.json")
    assert pair["passed"] and pair["last_blocks"] == 2 and len(pair["window"]) == 3
    assert result[0]["checkpoint"] == str(candidate)
    assert result[1]["cut_cadence"] == 15 and result[1]["fixed_feature_recovery"]["cut_cadence"] == 31


@pytest.mark.parametrize("final_check", [False, True])
def test_saved_wide_rank_pairs_an_absolute_pass_or_one_more_check(policy, tmp_path, monkeypatch, final_check):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    work = tmp_path / "cycle_383"
    phase = work / "bounded_moving_rank_window"
    phase.mkdir(parents=True)
    run = tmp_path / "fast_c383_deadline_bounded_moving_rank_window"
    run.mkdir()
    checkpoint = run / "ckpt/step_01016500"
    checkpoint.mkdir(parents=True)
    policy.record(checkpoint / "meta.json", {"step": 1016500})
    os.utime(checkpoint / "meta.json", (now, now))
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    original = {"source": "parent", "dose": dose, "cut_cadence": 31, "defrost_ratio": .3, "minimum_net": 2785846,
                "minimum_arm_rate": 5e6, "comparison_seconds": 4700., "calibration_seconds": 137.,
                "pool_tier": {"sha256": "frozen"}, "averaged_recovery_rank_from_start": True,
                "averaged_recovery_margin_weight": .15, "averaged_recovery_rank_temperature": .25}
    policy.record(work / policy.MOVING_RANK_WINDOW_PLAN, original)
    policy.record(work / policy.MOVING_RANK_WINDOW_RESULT,
                  {"source": "parent", "dose": dose, "reason": "Rank training during wide cuts failed: full-count recovery or throughput"})
    policy.record(phase / "rank_clock.json", {"wall_start": now - 2250.})
    net, live = 2842700, 123325395
    arm = {"source": "parent", "run": run.name, "checkpoint": str(checkpoint), "step": 1016500, "net": net,
           "finished_at": now, "bounded_cut": {"sha256": "frozen"},
           "cuts": [{"pos_n": 131000, "pos_sum": .03, "pos_rms_ceiling": .000028}] * 31, "defrosts": [{"restored": 39300}] * 31}
    if final_check:
        arm.update(checkpoint=None, net=0, reason="integrated_ceiling", recovery={"checkpoint": str(checkpoint)})
        torch.save({"step": 1016500, "anchor_step": 1016500, "anchors": None, "interval": 250},
                   checkpoint / "recovery_average.pt")
    policy.record(phase / "arm.json", arm)
    policy.record(run / "config.json",
                  {"train": {"averaged_recovery_rank_from_start": True, "averaged_recovery_margin_weight": .15,
                             "averaged_recovery_rank_temperature": .25, "recovery_weight_average_every": 250},
                   "aug": {"train_img_size": 224, "smoothing": 0.},
                   "optim": {"averaged_recovery_switch_step": 1014750, "averaged_recovery_lr": 1e-5,
                             "lr": 1.5e-5, "recovery_switch_step": 1014000, "recovery_lr": 7.5e-6}})
    total = 295889472
    settings = {"max_loss": .69, "min_top1": .835, "prunable_weights": total}
    state = {"cycle": 382, "step": 1012750, "checkpoint": "parent", "accepted_at": now - 9000., "live_weights": live,
             "deadline_policy": {"cut_cadence": 15, "dose": dose}}
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: checkpoint)
    monkeypatch.setattr(policy, "compression", lambda *a: total / (live - net))
    monkeypatch.setattr(policy, "acceptable", lambda *a: False)
    window = {step: {"step": step, "top1": .836, "loss": .637} for step in (1016000, 1016250, 1016500)}
    monkeypatch.setattr(policy, "holdout", lambda *a: window)
    assert policy.saved_moving_rank_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    if final_check:
        window[1016000]["top1"] = .8348
    request = policy.saved_moving_rank_plan(tmp_path, work, state, settings, now + 20000, now=now)
    assert math.isclose(request["allowance"], 2313.) and request["averaging_start"] == 1014750
    end = 1016500 + 250 * final_check
    assert request["end"] == end
    rows = {step: {"step": step, "top1": .836, "loss": .637} for step in range(end - 500, end + 1, 250)}
    monkeypatch.setattr(policy, "holdout", lambda *a: rows)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: True)
    monkeypatch.setattr(policy, "publish", lambda *a: a[-1])

    def control(name, root, source, selection, start, steps, *, lr, before_launch, training_options):
        assert (source, selection, start, steps, lr) == (Path("parent"), None, 1012750, end - 1012750, 1.5e-5)
        assert training_options["fixed_recovery_average_start"] == 1014750
        assert training_options["averaged_recovery_rank_from_start"] and training_options["averaged_recovery_rank_temperature"] == .25
        return root / name / "ckpt" / f"step_{end:08d}"

    def continue_once(root, state, recipe, compute, trial, stop, minimum_net, time_left):
        assert final_check and stop == end and trial["checkpoint"] == str(checkpoint)
        assert recipe["fixed_recovery_average_start"] == 1016500 and recipe["fixed_tail_lr"] == 1e-5
        assert recipe["averaged_recovery_rank_from_start"] and recipe["averaged_recovery_rank_temperature"] == .25
        assert time_left() <= 450.
        return {**trial, "step": end, "net": net}

    monkeypatch.setattr(policy, "train", control)
    monkeypatch.setattr(policy, "continue_saved_split", continue_once)
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, deadline=now+20000) as compute:
        result = policy.qualify_saved_moving_rank(tmp_path, work, state, settings, compute, None, request)
    assert result["cut_cadence"] == 15 and result["saved_moving_rank"]["cut_cadence"] == 31
    pair = policy.read(work / f"{run.name}_saved_pair.json")
    assert pair["passed"] and pair["rate_missed"] and len(pair["window"]) == 3


def test_historical_curvature_reuses_observed_early_recovery_and_requires_a_pair(policy, tmp_path, monkeypatch):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    work = tmp_path / "cycle_383"
    work.mkdir()
    dose = {"target": 200000, "budget": .017, "risk_cap": .000025}
    settings = {"training_lr": 1.5e-5, "extension_lr": 7.5e-6, "max_loss": .69,
                "min_top1": .835, "dynamic_recovery": {"max_steps": 1750}, "prunable_weights": 295889472,
                "row_cut_fraction": .005, "recovery_full_resolution_offset": 250}
    state = {"cycle": 382, "step": 1012750, "checkpoint": "parent", "live_weights": 123325395, "accepted_at": now - 9000.}
    rows = []
    for cycle in (375, 378, 379):
        run = tmp_path / f"prior_{cycle}"
        run.mkdir()
        row = {"cycle": cycle, "checkpoint": str(run / "ckpt/step_01000000"), "live_weights": 127400000,
               "net_removed": 1040000, "wall_start": now - 1500., "accepted_at": now,
               "deadline_policy": {"active": "curvature", "dose": dose, "comparison_complete": cycle == 375}}
        policy.record(run / "config.json",
                      {"prune": {"bounded_method": "curvature", "budget_pos": .017, "bounded_risk_cap": .000025,
                                 "every": 132, "budget_neg": 0., "exclude_groups": ["stem"]},
                       "aug": {"img_size": 224, "smoothing": .1}, "model": {"drop_rate": .2}, "defrost": {"ratio": .35},
                       "optim": {"lr": 1.5e-5, "recovery_lr": 7.5e-6}})
        rows.append(row)
    monkeypatch.setattr(policy, "recent", lambda *a: rows)
    assert policy.historical_curvature_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
    policy.record(work / policy.PARTIAL_DEFROST_RESUME_RESULT, {"source": "parent", "reason": "holdout"})
    assert policy.historical_curvature_plan(tmp_path, work, state, settings, now + 20000, now=now)["recovery_profile"] == "baseline"
    followup = tmp_path / "cycle_380"
    early, failed = (followup / f"bounded_{label}_curvature" for label in ("pace_early", "incumbent"))
    early.mkdir(parents=True)
    failed.mkdir()
    arm = {"source": rows[-1]["checkpoint"], "target": 200000, "budget_per_cut": .017, "bounded_cut": {"risk_cap": .000025},
           "run": "fast_c380_deadline_bounded_pace_early_curvature", "recovery_profile": "early", "checkpoint": "absolute",
           "step": 1002500, "net": 1040000, "cuts": [{"pos_n": 200000, "pos_sum": .017, "pos_rms_ceiling": .00002}] * 8}
    policy.record(early / "arm.json", arm)
    policy.record(failed / "arm.json", {**arm, "checkpoint": None, "reason": "integrated_safety_stop"})
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    request = policy.historical_curvature_plan(tmp_path, work, state, settings, now + 20000, now=now)
    assert request["recovery_profile"] == "early" and request["reference_cycles"] == [378, 379]
    pack = work / "fresh.pt"
    policy.record(pack.with_suffix(".json"), {"initial_cut": {"pos_n": 185000}})
    calls = []

    def prepare(root, work, source, tier, compute, left, **options):
        assert source == "parent" and tier == dose and options["label_smoothing"] == .1 and left() > 0
        assert options["train_img_size"] == 224
        calls.append("calibration")
        return {"pack": str(pack)}

    def train(root, work, state, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        assert recipe["cut_cadence"] == 8 and recipe["recovery_profile"] == "early"
        assert (recipe["bounded_label_smoothing"], recipe["bounded_drop_rate"], recipe["bounded_train_img_size"]) == (.1, .2, 224)
        assert not {"row_cut_fraction", "recovery_full_resolution_offset", "budget_carry"} & recipe.keys()
        calls.append("candidate")
        return arm

    def qualify(*a):
        calls.append("control")
        return False

    monkeypatch.setattr(policy, "prepare_pack", prepare)
    monkeypatch.setattr(policy, "cut_arm", train)
    monkeypatch.setattr(policy, "qualify", qualify)
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, deadline=now+20000) as compute:
        assert policy.run_historical_curvature(tmp_path, work, state, settings, compute, None, request) is None
    assert calls == ["calibration", "candidate", "control"]
    assert policy.historical_curvature_plan(tmp_path, work, state, settings, now + 20000, now=now) is None


@pytest.mark.parametrize("full", [False, True])
def test_integrated_feature_comparison_matches_the_training_switch_and_scope(policy, tmp_path, monkeypatch, full):
    work = tmp_path / "cycle_383"
    work.mkdir()
    run = tmp_path / "staged"
    run.mkdir()
    state = {"cycle": 382, "step": 1012750, "checkpoint": "parent"}
    arm = {"step": 1015750, "run": run.name, "checkpoint": "late_model"}
    blocks = None if full else 2
    settings = {"averaged_fixed_tail_blocks": blocks}
    cfg = {"train": {"averaged_fixed_tail_blocks": blocks, "recovery_weight_average_every": 250, "collect_until_step": 1014703},
           "aug": {"train_img_size": 224, "smoothing": 0.}, "model": {"drop_rate": .2},
           "optim": {"averaged_recovery_switch_step": 1014750, "averaged_recovery_lr": 1e-5,
                     "lr": 1.5e-5, "recovery_switch_step": 1014000, "recovery_lr": 7.5e-6}}
    policy.record(run / "config.json", cfg)
    event = {"kind": "fixed_feature_recovery", "step": 1014750, "configured_step": 1014750, "last_blocks": 2}
    metrics = run / "metrics.jsonl"
    metrics.write_text(json.dumps({**event, "step": 1014751}) + "\n")
    assert not policy.qualify(tmp_path, work, state, settings, None, arm, None, existing_only=True)
    with pytest.raises(policy.QualityStop, match="verified recovery phase"):
        policy.qualify(tmp_path, work, state, settings, None, arm, None)
    rows = {step: {"step": step, "top1": .836, "loss": .637} for step in (1015250, 1015500, 1015750)}
    events = ([] if full else [event]) + [{"kind": "recovery_weight_average", "step": step} for step in rows]
    metrics.write_text("".join(json.dumps(row) + "\n" for row in events))

    def control(name, root, source, selection, start, steps, *, lr, before_launch, training_options):
        assert (source, selection, start, steps) == (Path("parent"), None, 1012750, 3000)
        assert training_options["fixed_recovery_average_start"] == 1014750
        assert training_options["step_lr"] == (1014000, 7.5e-6) and training_options["averaged_recovery_lr"] == 1e-5
        assert training_options["averaged_fixed_tail_blocks"] == blocks and training_options["skip_fixed_mask_collection"]
        checkpoint = root / name / "ckpt/step_01015750"
        checkpoint.mkdir(parents=True)
        policy.record(checkpoint.parents[1] / "config.json", {"train": {"fixed_recovery_average_start": 1014750}})
        (checkpoint.parents[1] / "metrics.jsonl").write_text(metrics.read_text())
        return checkpoint

    monkeypatch.setattr(policy, "train", control)
    monkeypatch.setattr(policy, "holdout", lambda *a: rows)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: True)
    assert policy.qualify(tmp_path, work, state, settings, None, arm, None)
    receipt = policy.read(work / "staged_pair.json")
    assert receipt["feature_schedule"]["average_start"] == 1014750 and len(receipt["window"]) == 3
    with pytest.raises(ValueError, match="another checkpoint"):
        policy.qualify(tmp_path, work, state, settings, None, {**arm, "checkpoint": "changed"}, None, existing_only=True)


def test_integrated_comparison_reuses_a_longer_control_with_matching_inputs(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    work.mkdir()
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    start, average, end, coverage = 1016750, 1018750, 1019750, 1020500
    parent = tmp_path / "parent/ckpt/step_01016750"
    state = {"cycle": 382, "step": start, "checkpoint": str(parent)}
    arm = {"step": end, "run": candidate.name, "checkpoint": "wide-candidate"}
    training = {"precision": "bf16", "recovery_weight_average_every": 250, "collect_until_step": average - 23}
    config = {"seed": 0, "device": "cuda:0", "data": {"root": "data/imagenet"},
              "init": {"ckpt": str(parent)}, "model": {"drop_rate": .2},
              "aug": {"train_img_size": 224, "smoothing": 0.}, "train": training,
              "optim": {"lr": 1.5e-5, "recovery_switch_step": start + 1250, "recovery_lr": 7.5e-6,
                        "averaged_recovery_switch_step": average, "averaged_recovery_lr": 1e-5}}
    policy.record(candidate / "config.json", config)
    steps = list(range(end - 500, end + 1, 250))
    metrics = "".join(json.dumps({"kind": "recovery_weight_average", "step": step}) + "\n" for step in steps)
    (candidate / "metrics.jsonl").write_text(metrics)
    schedule = policy.integrated_feature_schedule(config, start, end, None)
    reference = tmp_path / policy.integrated_feature_control_name(state, schedule, coverage)
    endpoint = reference / f"ckpt/step_{coverage:08d}"
    endpoint.mkdir(parents=True)
    control_train = {"precision": "bf16", "fixed_recovery_average_start": average,
                     "recovery_weight_average_every": 250, "eval_relative": True}
    control_config = {**config, "train": control_train, "collector": {"enabled": False},
                      "prune": {"enabled": False}, "defrost": {"enabled": False}}
    policy.record(reference / "config.json", control_config)
    (reference / "metrics.jsonl").write_text(metrics)
    rows = {step: {"step": step, "top1": .839, "loss": .625} for step in steps}
    monkeypatch.setattr(policy, "holdout", lambda path: rows)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda path, step: endpoint if (path, step) == (reference, coverage) else None)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda before, after: (before, after) == (parent, endpoint))
    monkeypatch.setattr(policy, "train_integrated_feature_control", lambda *a: pytest.fail("retrained a verified shared control"))
    settings = {"averaged_fixed_tail_blocks": None}
    assert policy.qualify_integrated_features(tmp_path, work, state, settings, None, arm, None)
    receipt = policy.read(work / "candidate_pair.json")
    assert receipt["control"] == str(endpoint) and receipt["control_coverage_end"] == coverage
    assert policy.qualify_integrated_features(tmp_path, work, state, settings, None, arm, None, existing_only=True)
    policy.record(reference / "config.json", {**control_config, "data": {"root": "different"}})
    with pytest.raises(ValueError, match="no longer matches"):
        policy.qualify_integrated_features(tmp_path, work, state, settings, None, arm, None, existing_only=True)


def test_qualified_wide_feature_mask_takes_priority_from_its_accepted_endpoint(policy, tmp_path):
    prior, work = tmp_path / "cycle_383", tmp_path / "cycle_384"
    prior.mkdir()
    work.mkdir()
    step = 1016750
    name = f"fast_c383_deadline_{policy.INTEGRATED_FEATURE_PHASE}_tail_{step}"
    state = {"cycle": 383, "checkpoint": "accepted-wide", "step": step, "previous_checkpoint": "parent",
             "live_weights": 120685745, "deadline_policy": {"integrated_feature_extension": {"run": name}}}
    settings = {"prunable_weights": 295889472}
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    prior_plan = {"source": "parent", "dose": dose, "cut_cadence": 31, "defrost_ratio": .35, "last_blocks": 2,
                  "reference_train_images_per_second": 472., "averaged_recovery_lr": 1e-5,
                  "curvature": {"live_activation_residual": True, "signed_spend_margin": .00436584}}
    policy.record(prior / policy.INTEGRATED_FEATURE_PLAN, prior_plan)
    window = [{"step": earlier, "passed": True} for earlier in range(step - 500, step + 1, 250)]
    wrong = {"source": "parent", "checkpoint": "other", "passed": True, "window": window}
    receipt = prior / f"{name}_pair.json"
    now = time.time()
    def plan(at):
        return policy.integrated_feature_plan(tmp_path, work, state, settings, now + 54000, now=at, qualified_only=True)

    policy.record(receipt, wrong)
    assert plan(now) is None
    assert policy.integrated_feature_capacity_plan(tmp_path, work, state, settings, now + 54000, now=now) is None
    policy.record(receipt, {**wrong, "checkpoint": state["checkpoint"]})
    request = plan(now)
    assert request["late_feature_final_check"] is True and request["source"] == state["checkpoint"]
    assert request["minimum_net"] == 2586857 and request["dose"] == dose and request["frozen_pack"] is None
    assert policy.integrated_feature_capacity_plan(tmp_path, work, state, settings, now + 54000, now=now) is None
    state["deadline_policy"]["measured"] = {"observed_wider_target": 183400, "min_count": 131000,
                                                   "minimum_cut_spends": [.02] * 31, "wider_minimum_cut_spends": [.04] * 30}
    capacity = policy.integrated_feature_capacity_plan(tmp_path, work, state, settings, now + 54000, now=now)
    assert capacity["dose"] == {**dose, "target": 183400} and capacity["opening_floor"] == 131000
    assert capacity["minimum_net"] == math.ceil(.96 * (85150 + 30 * 119210))
    assert "carry_ceiling" not in capacity and capacity["defrost_ratio"] == .35
    state["deadline_policy"]["measured"].update(observed_larger_target=157200, larger_count_floors=[131000] + [155000] * 30)
    failure = prior / policy.INTEGRATED_FEATURE_CAPACITY_RESULT
    policy.record(prior / policy.INTEGRATED_FEATURE_CAPACITY_PLAN, {**capacity, "source": "parent"})
    policy.record(failure, {"source": "other"})
    assert policy.integrated_feature_capacity_plan(tmp_path, work, state, settings, now + 54000, now=now) == capacity
    policy.record(failure, {"source": "parent"})
    smaller = policy.integrated_feature_capacity_plan(tmp_path, work, state, settings, now + 54000, now=now)
    assert smaller["dose"] == {**dose, "target": 157200} and smaller["opening_floor"] == capacity["opening_floor"]
    policy.record(work / policy.INTEGRATED_FEATURE_PLAN, request)
    assert plan(now + 100) == request
    assert policy.integrated_feature_capacity_plan(tmp_path, work, state, settings, now + 54000, now=now) is None


def test_integrated_final_check_extends_only_a_bounded_late_feature_launch(policy, tmp_path, monkeypatch):
    fast = importlib.import_module("fast_pruning")
    start = 1016750
    parent = tmp_path / f"step_{start:08d}"
    settings = {"max_loss": .69, "min_top1": .835, "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
                "recovery_profile": "early", "cut_cadence": 31, "bounded_cut": {"method": "curvature"},
                "bounded_budget_per_cut": .05, "adaptive_cut_target": 131000, "negative_budget": .0175,
                "averaged_fixed_tail_blocks": 2, "recovery_weight_average_every": 250}
    horizon = {"recipe": {"grace_policy": "late_feature_top1_v1"}, "planned_steps": 1250}

    def train(name, root, source, selection, step, steps, *, lr, moving_budget, before_launch, training_options):
        assert steps == 4000 and moving_budget == .05
        gate = training_options["gate"]
        assert gate.grace_max_steps == 2000 and gate.min_top1 == .835 and gate.max_loss == .69
        return tmp_path / f"step_{step + steps:08d}"

    monkeypatch.setattr(fast, "train", train)
    monkeypatch.setattr(fast, "terminal_recovery", lambda *a: {"status": "ceiling"})
    assert fast.recover_in_process("test", tmp_path, parent, start, settings, .3875, horizon)[1] == start + 4000
    with pytest.raises(ValueError, match="requires an integrated bounded cut"):
        fast.recover_in_process("test", tmp_path, parent, start, {**settings, "averaged_fixed_tail_blocks": None}, .3875, horizon)


def test_continuous_recovery_has_one_lr_switch_and_keeps_weight_averaging(policy, tmp_path, monkeypatch):
    fast = importlib.import_module("fast_pruning")
    start = 1016750
    parent = tmp_path / f"step_{start:08d}"
    settings = {"max_loss": .69, "min_top1": .835, "training_lr": 2.5e-5, "extension_lr": 1.5e-5,
                "recovery_profile": "baseline", "cut_cadence": 31, "bounded_cut": {"method": "curvature"},
                "bounded_budget_per_cut": .05, "adaptive_cut_target": 183400, "negative_budget": 0.,
                "averaged_fixed_tail_blocks": None, "recovery_weight_average_every": 250, "averaged_recovery_lr": 1.5e-5,
                "continuous_stage_balanced_recovery": True}
    horizon = {"recipe": {"grace_policy": "averaged_top1_v1"}, "planned_steps": 1250}

    def train(name, root, source, selection, step, steps, *, lr, moving_budget, before_launch, training_options):
        assert lr == 2.5e-5 and training_options["step_lr"] == (start + 2000, 1.5e-5)
        assert "averaged_recovery_lr" not in training_options
        assert training_options["recovery_weight_average_every"] == 250 and training_options["averaged_fixed_tail_blocks"] is None
        return tmp_path / f"step_{step + steps:08d}"

    monkeypatch.setattr(fast, "train", train)
    monkeypatch.setattr(fast, "terminal_recovery", lambda *a: {"status": "ceiling"})
    fast.recover_in_process("test", tmp_path, parent, start, settings, .3875, horizon)


def test_unused_continuous_recovery_can_retry_only_before_training(policy, tmp_path):
    week = importlib.import_module("pruning_week")
    work = tmp_path / "cycle_383"
    phase = work / policy.CONTINUOUS_STAGE_BALANCED_PHASE
    phase.mkdir(parents=True)
    run = tmp_path / f"fast_c383_deadline_{policy.CONTINUOUS_STAGE_BALANCED_PHASE}"
    run.mkdir()
    state = {"cycle": 382, "checkpoint": "accepted"}
    plan = {"source": "accepted", "anchor_checkpoint": "recovered", "anchor_step": 1016750,
            "continuous_stage_balanced_recovery": True, "averaged_recovery_lr": 1.5e-5}
    recovery = {"source": "recovered", "step": 1016750, "recipe": {"recovery_profile": "baseline",
                "averaged_fixed_tail_blocks": None, "extension_lr": 1.5e-5, "averaged_recovery_lr": 1.5e-5,
                "training_lr": 2.5e-5}}
    policy.record(work / policy.CONTINUOUS_STAGE_BALANCED_PLAN, plan)
    policy.record(phase / "recovery_plan.json", recovery)
    stop = {"reason": "Averaged recovery LR requires bounded moving-mask averaging and a scheduled lower LR"}
    deadline = time.time() + 2000
    assert week.verified_unused_continuous_recovery_stop(tmp_path, state, stop, deadline)
    assert not week.verified_unused_continuous_recovery_stop(tmp_path, {**state, "checkpoint": "other"}, stop, deadline)
    (run / "metrics.jsonl").touch()
    assert not week.verified_unused_continuous_recovery_stop(tmp_path, state, stop, deadline)


def test_repeated_wide_doses_can_grow_without_losing_the_last_qualified_fallback(policy, tmp_path, monkeypatch):
    now = time.time()
    prior, work = tmp_path / "cycle_384", tmp_path / "cycle_386"
    prior.mkdir()
    work.mkdir()
    dose = {"target": 157200, "budget": .05, "risk_cap": .000032}
    measured = {"observed_wider_target": 220080, "min_count": 157200,
                "minimum_cut_spends": [.02] * 31, "wider_minimum_cut_spends": [.04] * 30}
    qualified = {"dose": dose, "incumbent_dose": {**dose, "target": 131000}, "cut_cadence": 31, "defrost_ratio": .35,
                 "last_blocks": 2, "averaged_recovery_lr": 1e-5, "reference_train_images_per_second": 500.,
                 "curvature": {"live_activation_residual": True, "signed_spend_margin": .00436584}}
    prev_state = {"cycle": 384, "checkpoint": "earlier", "net_removed": 3120000, "deadline_policy": {"measured": measured}}
    state = {"cycle": 385, "checkpoint": "current", "previous_checkpoint": prev_state["checkpoint"],
             "net_removed": 3140000, "live_weights": 117000000, "deadline_policy": {"measured": measured}}
    settings = {"prunable_weights": 295889472}
    policy.record(prior / "accepted.json", prev_state)

    def histories(root, accepted):
        return {**qualified, "defrost_ratio": .30} if accepted is not state else qualified

    monkeypatch.setattr(policy, "qualified_integrated_feature_history", histories)
    unproved = policy.integrated_feature_capacity_plan(tmp_path, work, state, settings, now + 50000, now=now)
    assert unproved["dose"] == dose and unproved["opening_floor"] == 131000
    monkeypatch.setattr(policy, "qualified_integrated_feature_history", lambda *a: qualified)
    stronger = policy.integrated_feature_capacity_plan(tmp_path, work, state, settings, now + 50000, now=now)
    assert stronger["dose"] == {**dose, "target": 220080} and stronger["opening_floor"] == dose["target"]
    assert stronger["minimum_net"] > 1.10 * state["net_removed"]
    policy.record(work / policy.INTEGRATED_FEATURE_CAPACITY_PLAN, stronger)
    fallback = policy.integrated_feature_plan(tmp_path, work, state, settings, now + 50000, now=now, qualified_only=True)
    assert fallback["retained_qualified_dose"] and fallback["dose"] == dose
    assert fallback["minimum_net"] == math.ceil(.96 * state["net_removed"])


def test_qualified_postmask_return_keeps_its_proven_dose_and_net_floor(policy, tmp_path, monkeypatch):
    now = time.time()
    work = tmp_path / "cycle_384"
    work.mkdir()
    dose = {"target": 183400, "budget": .05, "risk_cap": .000032}
    qualified = {"dose": dose, "incumbent_dose": {**dose, "target": 131000}, "cut_cadence": 31, "defrost_ratio": .35,
                 "last_blocks": None, "averaged_recovery_lr": 1e-5, "reference_train_images_per_second": 500.,
                 "minimum_net": 3528258, "curvature": {"live_activation_residual": True},
                 "compensated_attenuation": True, "compensated_attenuation_long_ramp": True,
                 "recent_postmask_gradients": True}
    state = {"cycle": 383, "checkpoint": "current", "net_removed": 3550000, "live_weights": 117000000, "deadline_policy": {}}
    settings = {"prunable_weights": 295889472}
    monkeypatch.setattr(policy, "qualified_integrated_feature_history", lambda *a: qualified)
    assert policy.integrated_feature_capacity_plan(tmp_path, work, state, settings, now + 50000, now=now) is None
    fallback = policy.integrated_feature_plan(tmp_path, work, state, settings, now + 50000, now=now, qualified_only=True)
    assert fallback["retained_qualified_dose"] and fallback["dose"] == dose
    assert fallback["minimum_net"] == qualified["minimum_net"] and fallback["recent_postmask_gradients"] is True


@pytest.mark.parametrize("capacity", [False, True])
def test_integrated_feature_winner_keeps_its_tested_return_ratio(policy, tmp_path, monkeypatch, capacity):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    work = tmp_path / "cycle_383"
    work.mkdir()
    state = {"cycle": 382, "step": 1012750, "checkpoint": "parent", "accepted_at": now - 9000.,
             "deadline_policy": {"cut_cadence": 15, "defrost_ratio": .30}}
    dose = {"target": 183400 if capacity else 131000, "budget": .05, "risk_cap": .000032}
    curvature = {"row_cut_fraction": .005, "row_cut_fraction_max": .02, "carry_multiplier": 2.,
                 "refresh_reconstruction": True, "limit_compensation": True, "project_compensation": True,
                 "repair_recent_defrost": True, "localize_compensation": True, "live_activation_residual": True,
                 "signed_spend_margin": .004}
    request = {"source": "parent", "dose": dose, "cut_cadence": 31, "defrost_ratio": .35, "last_blocks": 2,
               "minimum_net": 2586857, "minimum_rate": 5e6, "averaged_recovery_lr": 1e-5,
               "curvature": curvature, "frozen_pack": None, "calibration_seconds": 0.}
    settings = {"recovery_full_resolution_offset": 250, "averaged_recovery_margin_weight": .15}
    if capacity:
        request.update(opening_floor=131000, minimum_net=3400000, late_feature_final_check=True,
                       incumbent_dose={**dose, "target": 131000})
    opening = tmp_path / "calibration.json"
    policy.record(opening, {"initial_cut": {"pos_n": 131000}})

    def prepare(*args, **options):
        if capacity:
            assert options["also"] == (work / policy.INTEGRATED_FEATURE_PHASE, request["incumbent_dose"])
        else:
            assert "also" not in options
        return {"sha256": "fresh", "risk_cap": dose["risk_cap"], "pack": str(opening.with_suffix(".pt"))}

    monkeypatch.setattr(policy, "prepare_pack", prepare)

    def candidate(root, work, state, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        assert recipe["defrost_ratio"] == .35 and recipe["cut_cadence"] == 31
        assert recipe["averaged_fixed_tail_blocks"] == 2 and recipe["recovery_weight_average_every"] == 250
        assert "averaged_recovery_margin_weight" not in recipe and "recovery_full_resolution_offset" not in recipe
        assert bounded_cut["budget_carry"]
        assert recipe.get("late_feature_final_check", False) == capacity and budget == .05
        counts = [131000] + ([176000] * 30 if capacity else [131000] * 30)
        cuts = [{"pos_n": count, "pos_sum": .03, "pos_rms_ceiling": .000028} for count in counts]
        return {"run": label, "checkpoint": "wide", "step": 1015750,
                "net": sum(count - round(.35 * count) for count in counts),
                "finished_at": time.time() + 1700., "cuts": cuts}

    monkeypatch.setattr(policy, "cut_arm", candidate)
    monkeypatch.setattr(policy, "qualify", lambda *a: True)
    monkeypatch.setattr(policy, "publish_post_stop_split", lambda *a, **k: (a[-3], a[-2]))
    monkeypatch.setattr(policy, "publish_saved_wide", lambda *a: (a[-2], a[-3]))
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, deadline=now+20000) as compute:
        comparison, chosen = policy.run_integrated_feature_comparison(tmp_path, work, state, settings, compute, None, request)
    if capacity:
        assert comparison == "integrated_feature_capacity" and chosen["net"] == 3517150
    else:
        assert comparison["in_process_averaging"] and chosen["defrost_ratio"] == .35


def test_saved_integrated_mask_uses_one_more_check_and_matches_the_original_control(policy, tmp_path, monkeypatch):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    work = tmp_path / "cycle_383"
    phase = work / policy.INTEGRATED_FEATURE_PHASE
    phase.mkdir(parents=True)
    run = tmp_path / f"fast_c383_deadline_{phase.name}"
    checkpoint = run / "ckpt/step_01016500"
    checkpoint.mkdir(parents=True)
    policy.record(checkpoint / "meta.json", {"step": 1016500})
    os.utime(checkpoint / "meta.json", (now, now))
    torch.save({"step": 1016500, "anchor_step": 1016500, "anchors": None, "interval": 250}, checkpoint / "recovery_average.pt")
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    live, net, total = 123325395, 2639650, 295889472
    state = {"cycle": 382, "step": 1012750, "checkpoint": "parent", "live_weights": live, "accepted_at": now - 9000.,
             "deadline_policy": {"cut_cadence": 15, "defrost_ratio": .30}}
    settings = {"prunable_weights": total, "min_top1": .835, "max_loss": .69, "bounded_train_img_size": 160}
    policy.record(work / policy.INTEGRATED_FEATURE_PLAN,
                  {"source": "parent", "cut_cadence": 31, "dose": dose, "defrost_ratio": .35, "minimum_net": 2586857,
                   "last_blocks": 2, "wall_start": now - 1900., "calibration_seconds": 137.})
    policy.record(work / policy.INTEGRATED_FEATURE_RESULT,
                  {"source": "parent", "reason": "Integrated feature recovery missed its removal or absolute holdout gate"})
    policy.record(phase / "arm.json",
                  {"source": "parent", "step": 1016500, "run": run.name, "checkpoint": None, "reason": "integrated_ceiling",
                   "cuts": [{"pos_n": 131000, "pos_sum": .03, "pos_rms_ceiling": .000029}] * 31,
                   "defrosts": [{"restored": 45850}] * 31, "recovery": {"checkpoint": str(checkpoint)}})
    policy.record(run / "config.json",
                  {"optim": {"averaged_recovery_switch_step": 1014750, "averaged_recovery_lr": 1e-5,
                             "lr": 1.5e-5, "recovery_switch_step": 1014000, "recovery_lr": 7.5e-6},
                   "model": {"drop_rate": .2}})
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: checkpoint)
    monkeypatch.setattr(policy, "compression", lambda *a: total / (live - net))
    rows = {step: {"step": step, "top1": top1, "loss": .637}
            for step, top1 in ((1016000, .8342), (1016250, .8356), (1016500, .8348))}
    monkeypatch.setattr(policy, "holdout", lambda *a: rows)
    monkeypatch.setattr(policy, "observed_feature_recovery", lambda *a: True)
    assert policy.integrated_feature_extension_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
    rows[1016500]["top1"] = .8358
    request = policy.integrated_feature_extension_plan(tmp_path, work, state, settings, now + 20000, now=now)
    assert request["end"] == 1016750 and math.isclose(request["allowance"], 2463.)
    candidate = tmp_path / "tail/ckpt/step_01016750"
    candidate.mkdir(parents=True)
    policy.record(candidate / "meta.json", {"step": 1016750})
    rows[1016750] = {"step": 1016750, "top1": .8359, "loss": .637}
    launches = []

    def continuation(root, source, recipe, compute, trial, end, minimum, left):
        assert trial["checkpoint"] == str(checkpoint) and end == 1016750 and minimum == 2586857
        assert recipe["averaged_fixed_tail_blocks"] == 2 and recipe["fixed_recovery_average_start"] == 1016500
        assert recipe["bounded_train_img_size"] == 224 and recipe["fixed_tail_lr"] == 1e-5 and left() <= 480.
        launches.append("one more check")
        return {**trial, "checkpoint": str(candidate), "net": net, "run": "tail"}

    def control(name, root, source, selection, start, steps, *, lr, before_launch, training_options):
        assert (source, selection, start, steps) == (Path("parent"), None, 1012750, 4000)
        assert training_options["fixed_recovery_average_start"] == 1014750
        assert training_options["averaged_fixed_tail_blocks"] == 2 and training_options["averaged_recovery_lr"] == 1e-5
        launches.append("control")
        return root / name / "ckpt/step_01016750"

    monkeypatch.setattr(policy, "continue_saved_split", continuation)
    monkeypatch.setattr(policy, "train", control)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: True)
    monkeypatch.setattr(policy, "publish", lambda *a: a[-1])
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, deadline=now+20000) as compute:
        result = policy.run_integrated_feature_extension(tmp_path, work, state, settings, compute, None, request)
    assert launches == ["one more check", "control"]
    assert result["cut_cadence"] == 15 and policy.read(work / "tail_pair.json")["passed"]


@pytest.mark.parametrize("passed", [False, True])
@pytest.mark.parametrize("targeted", [False, True])
def test_wider_tail_preserves_the_saved_pair_and_requires_a_new_match(policy, tmp_path, monkeypatch, passed, targeted):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    work = tmp_path / "cycle_383"
    phase = work / policy.INTEGRATED_FEATURE_PHASE
    phase.mkdir(parents=True)
    step = 1016750
    state = {"cycle": 382, "checkpoint": "accepted", "step": 1012750}
    settings = {"max_loss": .69, "min_top1": .835}
    original = f"fast_c383_deadline_{phase.name}"
    candidate, control = [tmp_path / name / f"ckpt/step_{step:08d}" for name in (
        f"{original}_tail_{step}", f"fast_c383_control_feature_extension_{step}",
    )]
    for checkpoint in (candidate, control):
        checkpoint.mkdir(parents=True)
        policy.record(checkpoint / "meta.json", {"step": step})
    trial = {"source": "accepted", "end": step, "run": original, "learning_rate": 1e-5, "drop_rate": .2, "grad_clip": None,
             "dose": {"target": 131000}, "cut_cadence": 31, "minimum_net": 2586857,
             "wall_start": now - 1200, "candidate_seconds": 1982.}
    policy.record(work / policy.INTEGRATED_FEATURE_EXTENSION, trial)
    policy.record(work / policy.INTEGRATED_FEATURE_EXTENSION_RESULT,
                  {"source": "accepted", "reason": "Saved feature recovery missed matched holdout"})
    pair = {"source": "accepted", "checkpoint": str(candidate), "control": str(control), "passed": False,
            "window": [{"step": point, "ce_gap": .014, "top1_gap": -.004} for point in (step - 500, step - 250, step)]}
    receipt = work / f"{candidate.parents[1].name}_pair.json"
    policy.record(receipt, {**pair, "source": "bad"})
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, at: run / f"ckpt/step_{at:08d}")
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    assert policy.wider_feature_tail_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
    policy.record(receipt, pair)
    request = policy.wider_feature_tail_plan(tmp_path, work, state, settings, now + 20000, now=now)
    assert request["candidate"] == str(candidate) and request["control"] == str(control)
    scope = {"averaged_fixed_tail_blocks": 8}
    if targeted:
        policy.record(work / policy.WIDER_FEATURE_TAIL_PLAN, request)
        policy.record(work / policy.WIDER_FEATURE_TAIL_RESULT,
                      {"source": "accepted", "reason": "Saved split continuation failed the absolute holdout gate"})
        assert policy.targeted_feature_tail_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
        policy.record(work / policy.ATTENUATED_FEATURE_RESULT,
                      {"source": "accepted", "reason": "Integrated feature recovery missed its removal or absolute holdout gate"})
        request = policy.targeted_feature_tail_plan(tmp_path, work, state, settings, now + 20000, now=now)
        scope = {"averaged_fixed_backbone_blocks": [[2, 17], [3, 4]]}
    policy.record(phase / "arm.json", {"recovery": {}})
    end = request["end"]
    final = tmp_path / "candidate_wider" / f"ckpt/step_{end:08d}"
    final.mkdir(parents=True)
    policy.record(final / "meta.json", {"step": end})

    def continue_trial(root, state, recipe, compute, trial, until, minimum, left):
        assert trial["checkpoint"] == str(candidate) and until - step == 750 and minimum == 2586857
        assert recipe["fixed_recovery_average_start"] == step and all(recipe.get(k) == v for k, v in scope.items())
        assert trial["run"].endswith("_selected_backbone") is targeted
        return {"checkpoint": str(final), "run": "candidate_wider", "net": 2639650}

    def train_control(name, root, source, selection, start, steps, *, lr, before_launch, training_options):
        assert (source, selection, start, steps, lr) == (control, None, step, 750, 1e-5)
        assert training_options["fixed_recovery_average_start"] == step
        assert all(training_options.get(k) == v for k, v in scope.items())
        assert ("_selected_backbone_" in name) is targeted
        return root / name / f"ckpt/step_{end:08d}"

    monkeypatch.setattr(policy, "continue_saved_split", continue_trial)
    monkeypatch.setattr(policy, "train", train_control)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: True)
    def observed(run, at, blocks, steps, *, backbone_blocks=None):
        return at == step and (backbone_blocks == scope["averaged_fixed_backbone_blocks"] if targeted else blocks == 8)

    monkeypatch.setattr(policy, "observed_feature_recovery", observed)
    monkeypatch.setattr(policy, "holdout", lambda *a: {})
    monkeypatch.setattr(policy, "matched_window", lambda *a: (passed, []))

    def publish(*args):
        label = "targeted_feature_tail" if targeted else "wider_feature_tail"
        assert passed and args[-3]["checkpoint"] == str(final) and args[-2] == label
        return "published"

    monkeypatch.setattr(policy, "publish_saved_wide", publish)
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, deadline=now+20000) as compute:
        result = policy.run_wider_feature_tail(tmp_path, work, state, settings, compute, None, request)
    assert result == ("published" if passed else None)
    if not passed:
        planner = policy.targeted_feature_tail_plan if targeted else policy.wider_feature_tail_plan
        assert planner(tmp_path, work, state, settings, now + 20000, now=now) is None


@pytest.mark.parametrize("paired", [False, True])
def test_signed_repair_runs_exact_saved_branches_and_checks_net_and_pair(policy, tmp_path, monkeypatch, paired):
    meter = importlib.import_module("pruning_compute")
    repair = importlib.import_module("sparsify.pruning.saved_mask_repair")
    work = tmp_path / "cycle_383"
    phase = work / policy.INTEGRATED_FEATURE_PHASE
    phase.mkdir(parents=True)
    now = time.time()
    start, end = 1016750, 1017500
    candidate, control = [tmp_path / name / f"ckpt/step_{start:08d}" for name in ("candidate", "control")]
    total, parent_live, returned = 295889472, 123325395, 395947
    state = {"cycle": 382, "checkpoint": "accepted", "step": 1012750, "live_weights": parent_live}
    settings = {"max_loss": .69, "min_top1": .835, "prunable_weights": total}
    previous = {"source": "accepted", "candidate": str(candidate), "control": str(control), "step": start, "end": end,
                "learning_rate": 1e-5, "drop_rate": .2, "grad_clip": None, "dose": {"target": 131000}, "cut_cadence": 31,
                "minimum_net": 2586857, "candidate_seconds": 2195.}
    policy.record(work / policy.WIDER_FEATURE_TAIL_PLAN, previous)
    policy.record(work / policy.WIDER_FEATURE_TAIL_RESULT, {"source": "accepted", "reason": "absolute holdout"})
    artifact = work / "signed_mask_repair.pt"
    payload = {"candidate": {"path": str(candidate)}, "parent": {"path": "different"}, "step": start,
               "net_before": 2639650, "returned": returned, "gradient": {"elapsed_seconds": 117.}}
    torch.save(payload, artifact)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, at: run / f"ckpt/step_{at:08d}")
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    assert policy.signed_mask_repair_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
    torch.save({**payload, "parent": {"path": "accepted"}}, artifact)
    request = policy.signed_mask_repair_plan(tmp_path, work, state, settings, now + 20000, now=now)
    assert request["minimum_net"] == math.ceil(.998 * (2639650 - returned))
    assert request["candidate_seconds"] == 2312. and request["last_blocks"] == 2
    policy.record(phase / "arm.json", {"recovery": {}})
    trained = []

    def train(name, root, source, selection, step, steps, *, lr, before_launch, training_options):
        assert selection is None and (step, steps, lr) == (start, 750, 1e-5)
        assert training_options["fixed_recovery_average_start"] == start and training_options["averaged_fixed_tail_blocks"] == 2
        trained.append(source)
        checkpoint = root / name / f"ckpt/step_{end:08d}"
        checkpoint.mkdir(parents=True)
        policy.record(checkpoint / "meta.json", {"step": end})
        if source == candidate:
            assert training_options["saved_mask_repair"] == (str(artifact), request["sha256"])
            assert training_options["gate"].min_steps == 750
            row = {"kind": "saved_mask_repair", "step": start, "sha256": request["sha256"], "returned": returned}
            (checkpoint.parents[1] / "metrics.jsonl").write_text(json.dumps(row) + "\n")
        else:
            assert "saved_mask_repair" not in training_options
        return checkpoint

    monkeypatch.setattr(policy, "train", train)
    monkeypatch.setattr(repair, "verify_repaired_checkpoint_mask", lambda *a: a[0] == candidate and a[2] == artifact)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: a[0] == control)
    monkeypatch.setattr(policy, "observed_feature_recovery", lambda *a: True)
    monkeypatch.setattr(policy, "compression", lambda *a: total / (parent_live - 2639650 + returned))
    monkeypatch.setattr(policy, "holdout", lambda *a: {})
    monkeypatch.setattr(policy, "matched_window", lambda *a: (paired, []))
    monkeypatch.setattr(policy, "publish_saved_wide", lambda *a: a[-3]["net"] if paired else pytest.fail("failed control published"))
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, deadline=now+20000) as compute:
        result = policy.run_signed_mask_repair(tmp_path, work, state, settings, compute, None, request)
    assert trained == [candidate, control]
    assert result == (2639650 - returned if paired else None)


@pytest.mark.parametrize("variant", ["reanchored", "stage_balanced", "continuous", "long_ramp", "postmask", "compensated_return"])
def test_reanchored_feature_uses_better_same_mask_control_and_retains_cursor_lineage(
        policy, tmp_path, monkeypatch, variant):
    meter = importlib.import_module("pruning_compute")
    stage_balanced = variant != "reanchored"
    continuous = variant == "continuous"
    long_ramp = variant in {"long_ramp", "postmask", "compensated_return"}
    postmask = variant in {"postmask", "compensated_return"}
    compensated_returns = variant == "compensated_return"
    work = tmp_path / "cycle_383"
    phase = work / policy.INTEGRATED_FEATURE_PHASE
    phase.mkdir(parents=True)
    now = time.time()
    parent, step = "accepted", 1016750
    run = tmp_path / f"fast_c383_control_feature_extension_{step}"
    anchor = run / f"ckpt/step_{step:08d}"
    anchor.mkdir(parents=True)
    state = {"cycle": 382, "checkpoint": parent, "step": 1012750, "holdout": {"loss": .627}}
    cfg = {"aug": {"train_img_size": 224, "smoothing": 0.}, "model": {"drop_rate": .2},
           "data": {"batch_size": 64}, "prune": {"enabled": False}, "defrost": {"enabled": False}}
    policy.record(run / "config.json", cfg)
    settings = {"max_loss": .69, "min_top1": .835}
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    curvature = {"row_cut_fraction": .005, "row_cut_fraction_max": .02, "carry_multiplier": 2.,
                 "refresh_reconstruction": True, "limit_compensation": True, "project_compensation": True,
                 "repair_recent_defrost": True, "localize_compensation": True, "live_activation_residual": True,
                 "emphasize_signed_strength": True, "signed_spend_margin": .004}
    policy.record(work / policy.INTEGRATED_FEATURE_PLAN,
                  {"source": parent, "dose": dose, "cut_cadence": 31, "defrost_ratio": .35, "last_blocks": 2,
                   "minimum_net": 2586857, "averaged_recovery_lr": 1e-5, "reference_train_images_per_second": 500.,
                   "curvature": curvature})
    policy.record(work / policy.INTEGRATED_FEATURE_EXTENSION, {"end": step})
    policy.record(work / policy.SCALED_MASK_REPAIR_RESULT, {"source": parent})
    cut = {"pos_n": 131000, "pos_sum": .023, "pos_rms_ceiling": .00003, "pos_min_target_spend": .02,
           "pos_larger_target": 157200, "pos_larger_minimum_spend": .04, "signed_spend_margin": .004}
    policy.record(phase / "arm.json", {"source": parent, "cuts": [cut] * 31})
    monkeypatch.setattr(policy, "complete_checkpoint", lambda run, at: run / f"ckpt/step_{at:08d}")
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    monkeypatch.setattr(policy, "holdout", lambda *a: {step: {"loss": .618}})
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: False)
    assert policy.reanchored_feature_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: a == (Path(parent), anchor))
    request = policy.reanchored_feature_plan(tmp_path, work, state, settings, now + 20000, now=now)
    assert request["anchor_checkpoint"] == str(anchor) and request["dose"] == {**dose, "target": 157200}
    assert request["anchor_opening_floor"] == 131000 and request["minimum_net"] > 3e6
    target_phase = policy.REANCHORED_FEATURE_PHASE
    count = 157200
    if stage_balanced:
        target_phase = policy.STAGE_BALANCED_FEATURE_PHASE
        count = 183400
        request = {**request, "dose": {**dose, "target": count}, "anchor_opening_floor": 157200,
                   "live_stage2_cut_fraction": .18, "compensated_attenuation": True}
    if continuous:
        target_phase = policy.CONTINUOUS_STAGE_BALANCED_PHASE
        request = {**request, "continuous_stage_balanced_recovery": True, "last_blocks": None, "averaged_recovery_lr": 1.5e-5}
    elif long_ramp:
        target_phase = policy.LONG_RAMP_STAGE_BALANCED_PHASE
        request = {**request, "compensated_attenuation_long_ramp": True, "last_blocks": None}
    if postmask:
        target_phase = policy.POSTMASK_RETURN_PHASE
        request = {**request, "recent_postmask_gradients": True}
    if compensated_returns:
        target_phase = policy.COMPENSATED_RETURN_PHASE
        request = {**request, "recent_compensated_returns": True}

    def candidate(root, work, state, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        assert state["checkpoint"] == str(anchor) and state["step"] == step and label == target_phase and target == count
        assert bounded_cut["loaded_calibration"] and bounded_cut["opening_floor"] == request["anchor_opening_floor"]
        calibration = policy.STAGE_BALANCED_FEATURE_PHASE if continuous or long_ramp else target_phase
        assert Path(bounded_cut["pack"]) == work / calibration / "calibration.pt"
        assert bounded_cut.get("live_stage2_cut_fraction") == (.18 if stage_balanced else None)
        assert bounded_cut.get("compensated_attenuation_long_ramp") == (True if long_ramp else None)
        assert bounded_cut.get("recent_postmask_gradients") == (True if postmask else None)
        assert bounded_cut.get("recent_compensated_returns") == (True if compensated_returns else None)
        assert (recipe["bounded_train_img_size"], recipe["bounded_label_smoothing"], recipe["bounded_drop_rate"]) == (224, 0., .2)
        if continuous:
            assert (recipe["recovery_profile"], recipe["training_lr"], recipe["extension_lr"], recipe["averaged_fixed_tail_blocks"]) == (
                "baseline", 2.5e-5, 1.5e-5, None)
            assert "late_feature_final_check" not in recipe
        return {"checkpoint": "candidate", "run": label, "step": step + 3500, "net": 3100000,
                "cuts": [{"pos_n": request["anchor_opening_floor"]}] + [{"pos_n": count}] * 30, "finished_at": now + 1800}

    def qualify(root, work, source, recipe, compute, arm, left):
        assert source["checkpoint"] == str(anchor) and source["step"] == step
        return True

    monkeypatch.setattr(policy, "cut_arm", candidate)
    monkeypatch.setattr(policy, "qualify", qualify)
    monkeypatch.setattr(policy, "publish_saved_wide", lambda *args: (args[2], args[-3]["net"]))
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, deadline=now+20000) as compute:
        result = policy.run_integrated_feature_comparison(tmp_path, work, state, settings, compute, None, request)
    assert result == (state, 3100000)


@pytest.mark.parametrize("long_ramp", [False, True])
def test_attenuation_checks_physical_mask_timing_before_normalizing_the_signed_slot(policy, long_ramp):
    deadline = importlib.import_module("pruning_deadline")
    digest, start = "a" * 64, 1064
    opening = {"kind": "prune", "step": 1000, "pos_n": 4, "pos_sum": .015}
    reservation = {"kind": "prune_staged", "step": start, "selection_step": start, "attenuation_digest": digest,
                   "planned_count": 4, "planned_signed_spend": .012}
    offsets = (0, 16, 32, 48) if long_ramp else (0, 8, 16, 24)
    fractions = [{"kind": "prune_attenuation", "step": start + offset, "selection_step": start, "attenuation_digest": digest,
                  "fraction": (index + 1) / 4} for index, offset in enumerate(offsets)]
    physical = {"kind": "prune", "step": start + offsets[-1], "selection_step": start, "applied_step": start + offsets[-1],
                "attenuation_digest": digest, "pos_n": 4, "pos_sum": .012}
    cuts = [opening, physical]
    assert deadline.verified_attenuated_cuts([opening, reservation, *fractions, physical], cuts, 1000, long_ramp=long_ramp) == [
        opening, {**physical, "step": start},
    ]
    with pytest.raises(ValueError, match="lacks its complete checked physical ramp"):
        deadline.verified_attenuated_cuts([opening, reservation, *fractions[:-1], physical], cuts, 1000, long_ramp=long_ramp)


def test_live_panel_screen_requires_two_verified_equal_count_improvements(policy, tmp_path):
    deadline = importlib.import_module("pruning_deadline")
    campaign = importlib.import_module("pruning_campaign")
    anchor = 1000
    cuts = [{"step": anchor}] + [{"step": step, "pos_n": 100, "live_panel_consensus": True,
                                 "panel_half_updates": 32, "panel_agreement_selected": 71,
                                 "panel_agreement_available": 800} for step in (1064, 1128)]
    rows = [{"kind": "panel_consensus_screen", "step": step, "baseline_count": 100, "consensus_count": 100,
             "baseline_agreeing": 70, "consensus_agreeing": 71, "passed": True} for step in (1064, 1128)]
    assert deadline.verified_live_panel_consensus(rows, cuts, anchor, complete=True) == rows
    with pytest.raises(ValueError, match="two measured windows"):
        deadline.verified_live_panel_consensus(rows[:1], cuts, anchor, complete=True)
    forged = [{**rows[0], "consensus_agreeing": 70}, rows[1]]
    with pytest.raises(ValueError, match="wrong outcome"):
        deadline.verified_live_panel_consensus(forged, cuts, anchor, complete=True)
    mismatched_cut = [cuts[0], {**cuts[1], "panel_agreement_selected": 72}, cuts[2]]
    with pytest.raises(ValueError, match="differs from the staged selection"):
        deadline.verified_live_panel_consensus(rows, mismatched_cut, anchor, complete=True)
    failed = {**rows[0], "consensus_agreeing": 70, "passed": False, "reason": "insufficient_gain"}
    (tmp_path / "metrics.jsonl").write_text(json.dumps(failed) + "\n")
    with pytest.raises(policy.QualityStop, match="Live training-panel consensus stopped"):
        campaign.prepare_training(tmp_path, anchor, 2500)


def test_live_panel_trial_uses_only_complete_near_quality_staged_evidence(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    phase = work / policy.ATTENUATED_FEATURE_PHASE
    phase.mkdir(parents=True)
    now = time.time()
    end = 1019750
    state = {"cycle": 382, "checkpoint": "accepted"}
    settings = {"min_top1": .835, "max_loss": .69}
    original = {"source": "accepted", "anchor_checkpoint": "recovered", "anchor_opening_floor": 131000,
                "dose": {"target": 157200}, "cut_cadence": 31, "compensated_attenuation": True}
    miss = {"source": "accepted", "reason": "Integrated feature recovery missed its removal or absolute holdout gate"}
    arm = {"source": "recovered", "run": "staged", "step": end, "checkpoint": None,
           "cuts": [{"pos_n": 157200}] * 31, "defrosts": [{}] * 31}
    policy.record(work / policy.ATTENUATED_FEATURE_PLAN, original | {"wall_start": now, "clock": {}})
    policy.record(work / policy.ATTENUATED_FEATURE_RESULT, miss)
    policy.record(phase / "arm.json", arm)
    (work / policy.REANCHORED_FEATURE_PHASE).mkdir()
    (work / policy.REANCHORED_FEATURE_PHASE / "calibration.pt").touch()
    prior = {step: {"top1": .834, "loss": .631} for step in (end - 500, end - 250, end)}
    monkeypatch.setattr(policy, "holdout", lambda *a: prior)
    assert policy.live_consensus_feature_plan(tmp_path, work, state, settings, now + 20000, now=now) == (
        original | {"live_panel_consensus": True})
    prior[end - 250]["top1"] = .8319
    assert policy.live_consensus_feature_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
    prior[end - 250]["top1"] = .834
    policy.record(phase / "arm.json", {**arm, "defrosts": arm["defrosts"][:-1]})
    assert policy.live_consensus_feature_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
    miss["reason"] = "Integrated feature recovery missed matched holdout"
    policy.record(work / policy.ATTENUATED_FEATURE_RESULT, miss)
    policy.record(phase / "arm.json", {**arm, "checkpoint": "candidate"})
    assert policy.live_consensus_feature_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
    pair = {"source": "recovered", "checkpoint": "candidate", "passed": False,
            "window": [{"step": step, "ce_gap": .012} for step in (end - 500, end - 250, end)]}
    policy.record(work / "staged_pair.json", pair)
    monkeypatch.setattr(policy, "acceptable", lambda run, at, loss, top1: (run, at, loss, top1) == (
        tmp_path / "staged", end, .69, .835))
    assert policy.live_consensus_feature_plan(tmp_path, work, state, settings, now + 20000, now=now) == (
        original | {"live_panel_consensus": True})


def test_energy_bounded_panel_trial_requires_measured_selection_regression(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    now = time.time()
    state = {"cycle": 382, "checkpoint": "accepted"}
    staged = {"source": "accepted", "anchor_checkpoint": "recovered", "dose": {"target": 157200},
              "compensated_attenuation": True}
    live = {**staged, "live_panel_consensus": True}
    evidence = {"source": "accepted", "reason": "Integrated feature recovery missed its removal or absolute holdout gate"}
    (work / policy.LIVE_CONSENSUS_FEATURE_PHASE).mkdir(parents=True)
    (work / policy.ATTENUATED_FEATURE_PHASE).mkdir()
    policy.record(work / policy.LIVE_CONSENSUS_FEATURE_PLAN, {**live, "clock": {}})
    policy.record(work / policy.LIVE_CONSENSUS_FEATURE_RESULT, evidence)
    policy.record(work / policy.TARGETED_FEATURE_TAIL_RESULT, {"source": "accepted", "reason": "absolute holdout"})
    arm = {"source": "recovered", "checkpoint": None, "reason": "integrated_safety_stop"}
    opening = {"step": 1016750, "pos_n": 157200}
    cuts = [{"step": opening["step"] + 64 * slot, "pos_n": 157200, "pos_minimum_energy_penalty": 100.,
             "pos_selection_energy_penalty": 90.} for slot in (1, 2, 3)]
    policy.record(work / policy.LIVE_CONSENSUS_FEATURE_PHASE / "arm.json", {**arm, "cuts": [opening, *cuts]})
    baseline = [{**cut, "pos_selection_energy_penalty": 1.} for cut in cuts]
    policy.record(work / policy.ATTENUATED_FEATURE_PHASE / "arm.json", {"cuts": [opening, *baseline]})
    monkeypatch.setattr(policy, "near_quality_reanchored_dose",
                        lambda *a: (staged, evidence, policy.read(work / policy.ATTENUATED_FEATURE_PHASE / "arm.json")))
    request = policy.energy_bounded_consensus_feature_plan(tmp_path, work, state, {}, now + 20000, now=now)
    assert request == {**live, "live_panel_consensus_energy_cap": 1.10}
    policy.record(work / policy.ATTENUATED_FEATURE_PHASE / "arm.json", {"cuts": [opening, *cuts]})
    assert policy.energy_bounded_consensus_feature_plan(tmp_path, work, state, {}, now + 20000, now=now) is None


def test_live_panel_receipts_audit_the_same_pool_energy_bound(policy):
    deadline = importlib.import_module("pruning_deadline")
    opening = {"step": 1000}
    values = {"live_panel_consensus_energy_cap": 1.10, "baseline_activation_penalty": 100.,
              "pos_selection_energy_penalty": 109., "pos_minimum_energy_penalty": 500.}
    rows = [{"kind": "panel_consensus_screen", "step": step, "baseline_count": 100, "consensus_count": 100,
             "baseline_agreeing": 70, "consensus_agreeing": 71, "passed": True, **values} for step in (1064, 1128)]
    cuts = [opening] + [{"step": step, "pos_n": 100, "live_panel_consensus": True, "panel_half_updates": 32,
                         "panel_agreement_selected": 71, "panel_agreement_available": 800, **values} for step in (1064, 1128)]
    assert deadline.verified_live_panel_consensus(rows, cuts, 1000, complete=True, energy_cap=1.10) == rows
    cuts[-1]["pos_selection_energy_penalty"] = 111.
    rows[-1]["pos_selection_energy_penalty"] = 111.
    with pytest.raises(ValueError, match="same-pool activation energy"):
        deadline.verified_live_panel_consensus(rows, cuts, 1000, complete=True, energy_cap=1.10)


def test_stage_balanced_feature_uses_measured_capacity_and_fresh_opening(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    work.mkdir()
    state = {"cycle": 382, "checkpoint": "accepted"}
    now = time.time()
    dose = {"target": 157200, "budget": .05, "risk_cap": .000032}
    staged = {"source": "accepted", "anchor_checkpoint": "recovered", "anchor_step": 1016750, "dose": dose,
              "cut_cadence": 31, "defrost_ratio": .35, "compensated_attenuation": True, "frozen_pack": None,
              "curvature": {"signed_spend_margin": .004}}
    miss = {"source": "accepted", "reason": "Integrated feature recovery missed its removal or absolute holdout gate"}
    cuts = [{"pos_n": 157200, "pos_target": 157200, "pos_larger_target": 188640,
             "pos_min_target_spend": .025, "pos_larger_minimum_spend": .037} for _ in range(31)]
    monkeypatch.setattr(policy, "near_quality_reanchored_dose", lambda *a: (staged, miss, {"cuts": cuts}))
    assert policy.stage_balanced_feature_plan(tmp_path, work, state, {}, now + 20000, now=now) is None
    policy.record(work / policy.ENERGY_BOUNDED_CONSENSUS_RESULT, miss)
    plan = policy.stage_balanced_feature_plan(tmp_path, work, state, {}, now + 20000, now=now)
    assert plan["dose"] == {**dose, "target": 183400} and plan["frozen_pack"] is None
    assert plan["anchor_opening_floor"] == 157200 and plan["live_stage2_cut_fraction"] == .18
    assert plan["minimum_net"] > 3.5e6
    for row in cuts[2:]:
        row["pos_larger_minimum_spend"] = .055
    assert policy.stage_balanced_feature_plan(tmp_path, work, state, {}, now + 20000, now=now) is None


def test_stage_balanced_continuous_recovery_keeps_the_verified_cut_dose(policy, tmp_path):
    work = tmp_path / "cycle_383"
    work.mkdir()
    state = {"cycle": 382, "checkpoint": "accepted"}
    now = time.time()
    original = {"source": "accepted", "anchor_checkpoint": "recovered", "dose": {"target": 183400},
                "minimum_net": 3528258, "live_stage2_cut_fraction": .18, "last_blocks": 2, "clock": {},
                "late_feature_final_check": True, "averaged_recovery_lr": 1e-5, "compensated_attenuation": True}
    policy.record(work / policy.STAGE_BALANCED_FEATURE_PLAN, original)
    assert policy.continuous_stage_balanced_recovery_plan(tmp_path, work, state, {}, now + 20000, now=now) is None
    policy.record(work / policy.STAGE_BALANCED_FULL_TAIL_RESULT,
                  {"source": "accepted", "reason": "Saved split continuation failed the absolute holdout gate"})
    plan = policy.continuous_stage_balanced_recovery_plan(tmp_path, work, state, {}, now + 20000, now=now)
    assert plan["dose"] == original["dose"] and plan["minimum_net"] == original["minimum_net"]
    assert plan["last_blocks"] is None and plan["averaged_recovery_lr"] == 1.5e-5
    assert plan["continuous_stage_balanced_recovery"] is True and "late_feature_final_check" not in plan


def test_continuous_recovery_regression_requires_equal_physical_dose_and_two_holdouts(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    work.mkdir()
    state = {"cycle": 382, "checkpoint": "accepted"}
    plan = {"source": "accepted", "anchor_checkpoint": "recovered", "anchor_step": 1000, "dose": {"target": 183400},
            "live_stage2_cut_fraction": .18, "cut_cadence": 31, "defrost_ratio": .35}
    policy.record(work / policy.CONTINUOUS_STAGE_BALANCED_PLAN, plan | {"continuous_stage_balanced_recovery": True})
    policy.record(work / policy.STAGE_BALANCED_FEATURE_PLAN, plan)
    for phase in (policy.CONTINUOUS_STAGE_BALANCED_PHASE, policy.STAGE_BALANCED_FEATURE_PHASE):
        candidate = phase == policy.CONTINUOUS_STAGE_BALANCED_PHASE
        run = tmp_path / f"fast_c383_deadline_{phase}"
        run.mkdir()
        rows = [{"kind": "prune", "step": 1000, "pos_n": 183400},
                {"kind": "defrost", "step": 1033, "restored": 64190}]
        rows.extend({"kind": "holdout", "step": step, "top1": .828 if candidate else .834,
                     "loss": .664 if candidate else .64} for step in (1250, 1500))
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    assert policy.continuous_stage_balanced_regression(tmp_path, work, state, require_checkpoint=False)["step"] == 1500
    assert policy.continuous_stage_balanced_regression(tmp_path, work, state) is None
    run = tmp_path / f"fast_c383_deadline_{policy.CONTINUOUS_STAGE_BALANCED_PHASE}"
    saved = run / "ckpt/step_00001503"
    saved.mkdir(parents=True)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: saved)
    assert policy.continuous_stage_balanced_regression(tmp_path, work, state)["checkpoint"] == str(saved)
    policy.record(work / policy.STAGE_BALANCED_FEATURE_PLAN, plan | {"compensated_attenuation": True, "last_blocks": 2,
                                                                    "minimum_net": 3528258, "late_feature_final_check": True})
    longer = policy.long_ramp_stage_balanced_plan(tmp_path, work, state, {}, time.time() + 20000)
    assert longer["compensated_attenuation_long_ramp"] is True and longer["last_blocks"] is None
    assert longer["dose"] == plan["dose"] and longer["minimum_net"] == 3528258 and "late_feature_final_check" not in longer
    ref = tmp_path / f"fast_c383_deadline_{policy.STAGE_BALANCED_FEATURE_PHASE}/metrics.jsonl"
    ref.write_text(ref.read_text().replace('"restored": 64190', '"restored": 64189'))
    assert policy.continuous_stage_balanced_regression(tmp_path, work, state) is None


def test_postmask_return_plan_keeps_a_failed_full_dose_and_recovery_schedule(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    arm_path = work / policy.LONG_RAMP_STAGE_BALANCED_PHASE / "arm.json"
    arm_path.parent.mkdir(parents=True)
    now = time.time()
    state = {"cycle": 382, "checkpoint": "accepted"}
    recipe = {"source": "accepted", "anchor_checkpoint": "recovered", "anchor_step": 1000,
              "dose": {"target": 183400}, "cut_cadence": 31, "defrost_ratio": .35, "minimum_net": 3528258,
              "compensated_attenuation": True, "compensated_attenuation_long_ramp": True,
              "live_stage2_cut_fraction": .18, "last_blocks": None, "averaged_recovery_lr": 1e-5}
    policy.record(work / policy.LONG_RAMP_STAGE_BALANCED_PLAN, {**recipe, "clock": {}, "wall_start": now})
    assert policy.postmask_return_plan(tmp_path, work, state, now + 20000, now=now) is None
    policy.record(work / policy.LONG_RAMP_STAGE_BALANCED_RESULT,
                  {"source": "accepted", "reason": "Integrated feature recovery missed its removal or absolute holdout gate"})
    run = tmp_path / f"fast_c383_deadline_{policy.LONG_RAMP_STAGE_BALANCED_PHASE}"
    saved = run / "ckpt/step_00004000"
    cuts = [{"step": 1000 + 64 * offset, "pos_n": 183400} for offset in range(31)]
    returns = [{"step": row["step"] + 57, "recent_cut_step": row["step"], "target": 64190,
                "restored": 64190, "recent_gradient_steps": 57, "recent_restarted": 64190,
                "recent_signed_benefit": .1} for row in cuts]
    arm = {"source": "recovered", "run": run.name, "step": 4000, "checkpoint": None, "reason": "integrated_trend_stop",
           "recovery": {"checkpoint": str(saved)}, "cuts": cuts, "defrosts": returns[:-1]}
    policy.record(arm_path, arm)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: saved)
    assert policy.postmask_return_plan(tmp_path, work, state, now + 20000, now=now) is None
    policy.record(arm_path, {**arm, "defrosts": returns})
    assert policy.postmask_return_plan(tmp_path, work, state, now + 20000, now=now) == {
        **recipe, "recent_postmask_gradients": True}
    policy.record(work / policy.LONG_RAMP_STAGE_BALANCED_RESULT,
                  {"source": "accepted", "reason": "Bounded cut cannot reach its frozen net minimum"})
    proof = {"carry_ceiling": .075, "count_replay": {"replayed_net_gain": 56494}}
    monkeypatch.setattr(policy, "postmask_shortfall_credit", lambda path, original: proof if path == run else None)
    assert policy.postmask_return_plan(tmp_path, work, state, now + 20000, now=now) == {
        **recipe, **proof, "recent_postmask_gradients": True}
    policy.record(work / policy.POSTMASK_RETURN_RESULT, {"source": "accepted", "reason": "quality"})
    assert policy.postmask_return_plan(tmp_path, work, state, now + 20000, now=now) is None


def test_postmask_budget_replay_only_uses_previous_windows_unspent_allowance(policy):
    cuts = [{"pos_sum": .025, "pos_n": 100},
            {"pos_min_target_spend": .060, "budget_pos": .05, "pos_n": 82},
            {"pos_min_target_spend": .080, "budget_pos": .05, "pos_n": 75}]
    options = {"nominal": .05, "margin": .004, "multiplier": 2.}
    assert policy.carried_postmask_count_gain(cuts, 100, .35, **options) == 12
    no_credit = [{**cuts[0], "pos_sum": .05}, *cuts[1:]]
    assert policy.carried_postmask_count_gain(no_credit, 100, .35, **options) == 0
    missing_cost = [*cuts[:-1], {"budget_pos": .05, "pos_n": 75}]
    assert policy.carried_postmask_count_gain(missing_cost, 100, .35, **options) == 0


def test_compensated_return_plan_uses_a_complete_wide_mask_and_mostly_singleton_returns(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    phase = work / policy.POSTMASK_RETURN_PHASE
    phase.mkdir(parents=True)
    run = tmp_path / f"fast_c383_deadline_{phase.name}"
    checkpoint = run / "ckpt/step_00004750"
    checkpoint.mkdir(parents=True)
    policy.record(checkpoint / "meta.json", {"recent_postmask_gradients": {"pending_cut_step": None}})
    state = {"cycle": 382, "checkpoint": "accepted", "live_weights": 123325395}
    source = {"source": "accepted", "anchor_checkpoint": "recovered", "recent_postmask_gradients": True,
              "carry_ceiling": .075, "cut_cadence": 31, "defrost_ratio": .35, "dose": {"target": 183400},
              "minimum_net": 3528258, "clock": {}, "wall_start": time.time()}
    policy.record(work / policy.POSTMASK_RETURN_PLAN, source)
    policy.record(work / policy.POSTMASK_RETURN_RESULT,
                  {"source": "accepted", "reason": "Integrated feature recovery missed its removal or absolute holdout gate"})
    cuts = [{"step": 1000, "pos_n": 183400}] + [
        {"step": step, "applied_step": step + 48, "pos_n": 183400, "compensation_local_blocks": 181000}
        for step in range(1064, 2984, 64)]
    returns = [{"step": row["step"] + 57, "restored": 64190, "target": 64190, "recent_cut_step": row["step"],
                "recent_gradient_steps": 57, "recent_postmask_gradient_steps": 9 if i else 57,
                "recent_restarted": 64190, "recent_signed_benefit": .2} for i, row in enumerate(cuts)]
    arm = {"source": "recovered", "run": run.name, "step": 4750, "checkpoint": None, "reason": "integrated_ceiling",
           "cuts": cuts, "defrosts": returns, "recovery": {"checkpoint": str(checkpoint)}}
    policy.record(phase / "arm.json", arm)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: checkpoint)
    monkeypatch.setattr(policy, "holdout", lambda *a: {step: {"top1": .8349, "loss": .636} for step in (4250, 4500, 4750)})
    total = 295889472
    monkeypatch.setattr(policy, "compression", lambda *a: total / 119716126)
    now = time.time()
    settings = {"min_top1": .835, "max_loss": .69, "prunable_weights": total}
    plan = policy.compensated_return_plan(tmp_path, work, state, settings, now + 20000, now=now)
    assert plan["recent_compensated_returns"] is True and plan["recent_postmask_gradients"] is True
    assert plan["dose"] == source["dose"] and plan["minimum_net"] == source["minimum_net"] and plan["carry_ceiling"] == .075
    assert plan["singleton_return_evidence"]["returned_lower_bound"] == 30 * (64190 - 4800)
    for row in cuts[1:]:
        row["compensation_local_blocks"] = 120000
    policy.record(phase / "arm.json", arm)
    assert policy.compensated_return_plan(tmp_path, work, state, settings, now + 20000, now=now) is None


def test_stage_balanced_screen_binds_stage2_quota_to_physical_receipts(policy):
    deadline = importlib.import_module("pruning_deadline")
    cuts = [{"step": 1000}] + [{"step": step, "pos_n": 100, "live_stage2_cut_fraction": .18,
                                "stage2_count": 18, "stage2_limit": 18} for step in (1064, 1128)]
    events = [{"kind": "stage2_allocation_screen", "step": step, "target_count": 100, "selected_count": 100,
               "stage2_count": 18, "stage2_limit": 18, "passed": True} for step in (1064, 1128)]
    assert deadline.verified_stage2_allocation(events, cuts, 1000, 100, .18, complete=True) == events
    cuts[-1]["stage2_count"] = 19
    with pytest.raises(ValueError, match="stage 2 cut allocation exceeds"):
        deadline.verified_stage2_allocation(events, cuts, 1000, 100, .18, complete=True)


def test_progressive_stage2_allocation_replays_132_step_screens_and_layer_counts(policy):
    deadline = importlib.import_module("pruning_deadline")
    steps = (1132, 1264)
    cuts = [{"step": 1000}] + [{"step": step, "pos_n": 100, "live_stage2_cut_fraction": .18, "stage2_count": 18,
                                "stage2_limit": 18, "layer_removed": {"blocks.2.0.conv.weight": 18, "blocks.3.0.conv.weight": 82}}
                               for step in steps]
    events = [{"kind": "stage2_allocation_screen", "step": step, "target_count": 100, "selected_count": 100,
               "stage2_count": 18, "stage2_limit": 18, "passed": True} for step in steps]
    assert deadline.verified_stage2_allocation(events, cuts, 1000, 100, .18, complete=True, interval=132) == events
    cuts[-1]["layer_removed"] = {"blocks.2.0.conv.weight": 19, "blocks.3.0.conv.weight": 81}
    with pytest.raises(ValueError, match="disagrees with the recorded layer counts"):
        deadline.verified_stage2_allocation(events, cuts, 1000, 100, .18, complete=True, interval=132)


def test_stage_balanced_saved_tail_requires_exact_full_mask_and_near_quality(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    phase = work / policy.STAGE_BALANCED_FEATURE_PHASE
    phase.mkdir(parents=True)
    now = time.time()
    state = {"cycle": 382, "checkpoint": "accepted"}
    settings = {"min_top1": .835, "max_loss": .69, "prunable_weights": 295889472}
    step = 1019750
    first = 1016750
    name = f"fast_c383_deadline_{policy.STAGE_BALANCED_FEATURE_PHASE}"
    run = tmp_path / name
    checkpoint = run / f"ckpt/step_{step:08d}"
    checkpoint.mkdir(parents=True)
    plan = {"source": "accepted", "anchor_checkpoint": "recovered", "anchor_step": first, "minimum_net": 3528258,
            "dose": {"target": 183400}, "cut_cadence": 31, "defrost_ratio": .35, "averaged_recovery_lr": 1e-5}
    policy.record(work / policy.STAGE_BALANCED_FEATURE_PLAN, plan)
    miss = {"source": "accepted", "reason": "Integrated feature recovery missed its removal or absolute holdout gate"}
    policy.record(work / policy.STAGE_BALANCED_FEATURE_RESULT, miss)
    cuts = [{"pos_n": 183400}] * 31
    returns = [{"restored": 64190}] * 31
    arm = {"source": "recovered", "run": name, "step": step, "cuts": cuts, "defrosts": returns, "seconds": 2000.,
           "checkpoint": None, "reason": "integrated_trend_stop", "stage2_allocation_screens": [{"passed": True}] * 2}
    policy.record(phase / "arm.json", arm)
    policy.record(run / "config.json", {"model": {"drop_rate": .2}, "optim": {"clip_grad": 128.}})
    holdout = {s: {"top1": .833, "loss": .643} for s in (step - 500, step - 250, step)}
    monkeypatch.setattr(policy, "holdout", lambda path: holdout)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda path, at: path / f"ckpt/step_{at:08d}")
    repair = importlib.import_module("pruning_saved_mask_repair")
    selected = [[3, 0], [3, 4], [3, 5], [3, 8]]

    def stage3(parent, candidate, expected):
        assert parent == Path("accepted") and candidate == checkpoint and expected == 3695510
        return selected

    monkeypatch.setattr(repair, "stage3_damage_blocks", stage3, raising=False)
    request = policy.stage_balanced_saved_tail_plan(tmp_path, work, state, settings, now + 20000, now=now)
    assert request["backbone_blocks"] == selected and request["end"] == step + 750
    assert request["candidate"] == str(checkpoint) and request["minimum_net"] == 3528258
    holdout[step]["loss"] = .659
    assert policy.stage_balanced_saved_tail_plan(tmp_path, work, state, settings, now + 20000, now=now) is None


@pytest.mark.parametrize("full", [False, True])
def test_saved_stage_tail_pairs_the_original_prefix_and_the_same_new_scope(policy, tmp_path, monkeypatch, full):
    meter = importlib.import_module("pruning_compute")
    work = tmp_path / "cycle_383"
    phase = work / policy.STAGE_BALANCED_FEATURE_PHASE
    phase.mkdir(parents=True)
    now, anchor_step, step = time.time(), 1016750, 1019750
    end = step + 750
    candidate, final, control = [tmp_path / tag / f"ckpt/step_{at:08d}" for tag, at in (
        ("candidate", step), ("targeted", end), ("control_prefix", step))]
    candidate.mkdir(parents=True)
    final.mkdir(parents=True)
    policy.record(final / "meta.json", {"step": end})
    policy.record(candidate.parents[1] / "config.json", {"name": "original"})
    policy.record(phase / "arm.json", {"recovery": {}})
    state, settings = {"cycle": 382, "checkpoint": "accepted", "step": 1012750}, {}
    scope = [[3, 0], [3, 4], [3, 5], [3, 8]]
    prefix_step = step
    intermediate_control = tmp_path / "control_named" / f"ckpt/step_{end:08d}"
    request = {"source": "accepted", "candidate": str(candidate), "step": step, "end": end, "stage_balanced": True,
               "anchor_checkpoint": "recovered", "anchor_step": anchor_step, "prefix_blocks": 2, "backbone_blocks": scope,
               "drop_rate": .2, "grad_clip": None, "learning_rate": 1e-5, "dose": {"target": 183400},
               "minimum_net": 3528258, "cut_cadence": 31, "candidate_seconds": 1800.}
    if full:
        candidate_source = work / policy.STAGE_BALANCED_SAVED_TAIL_PLAN
        policy.record(candidate_source, {**request, "clock": {}, "wall_start": now})
        assert policy.stage_balanced_full_tail_plan(tmp_path, work, state, settings, now + 20000, now=now) is None
        policy.record(work / policy.STAGE_BALANCED_SAVED_TAIL_RESULT,
                      {"source": "accepted", "reason": "Saved split continuation failed the absolute holdout gate"})
        candidate = tmp_path / f"candidate_selected_backbone_tail_{end}" / f"ckpt/step_{end:08d}"
        candidate.mkdir(parents=True)
        policy.record(candidate / "meta.json", {"step": end})
        monkeypatch.setattr(policy, "complete_checkpoint", lambda run, at: run / f"ckpt/step_{at:08d}")
        request = policy.stage_balanced_full_tail_plan(tmp_path, work, state, settings, now + 20000, now=now)
        step, end = end, end + 750
        final = tmp_path / "full_candidate" / f"ckpt/step_{end:08d}"
        final.mkdir(parents=True)
        policy.record(final / "meta.json", {"step": end})
        assert "backbone_blocks" not in request and request["minimum_end"] == end and request["end"] == step + 1000
    launched = []

    def candidate_tail(root, parent, recipe, compute, trial, until, minimum, left):
        assert (parent["checkpoint"], parent["step"], trial["checkpoint"], until, minimum) == (
            "recovered", anchor_step, str(candidate), request["end"], 3528258)
        assert recipe.get("averaged_fixed_backbone_blocks") == (None if full else scope)
        if full:
            assert trial["minimum_end"] == end
        launched.append("candidate tail")
        return {"checkpoint": str(final), "run": "targeted", "net": 3550941, "step": end}

    def original_schedule(config, source_step, boundary, blocks):
        assert (config, source_step, boundary, blocks) == ({"name": "original"}, anchor_step, prefix_step, 2)
        return {"prefix": True}

    def control_prefix(root, parent, schedule, compute, boundary, left):
        assert (parent["checkpoint"], parent["step"], schedule, boundary) == (
            "recovered", anchor_step, {"prefix": True}, prefix_step)
        launched.append("control prefix")
        return control

    def control_tail(name, root, source, selection, start, steps, *, lr, before_launch, training_options):
        if full and training_options.get("averaged_fixed_backbone_blocks") is not None:
            assert (source, selection, start, steps, lr) == (control, None, prefix_step, 750, 1e-5)
            assert training_options["averaged_fixed_backbone_blocks"] == scope
            launched.append("control intermediate")
            return intermediate_control
        expected = intermediate_control if full else control
        assert (source, selection, start, steps, lr) == (expected, None, step, 750, request["learning_rate"])
        assert training_options.get("averaged_fixed_backbone_blocks") == (None if full else scope)
        launched.append("control tail")
        return root / name / f"ckpt/step_{end:08d}"

    monkeypatch.setattr(policy, "continue_saved_split", candidate_tail)
    monkeypatch.setattr(policy, "integrated_feature_schedule", original_schedule)
    monkeypatch.setattr(policy, "train_integrated_feature_control", control_prefix)
    monkeypatch.setattr(policy, "train", control_tail)
    monkeypatch.setattr(policy, "same_checkpoint_masks", lambda *a: True)
    monkeypatch.setattr(policy, "observed_feature_recovery", lambda *a, **k: k["backbone_blocks"] == scope)
    monkeypatch.setattr(policy, "observed_full_recovery", lambda run, at, steps: full and at == step, raising=False)
    monkeypatch.setattr(policy, "holdout", lambda *a: {})
    monkeypatch.setattr(policy, "matched_window", lambda *a: (True, []))
    monkeypatch.setattr(policy, "publish_saved_wide", lambda *a: (a[2]["checkpoint"], a[-2], a[-3]["net"]))
    with meter.ComputeBudget(tmp_path / "meter.json", 25000, deadline=now+20000) as compute:
        result = policy.run_wider_feature_tail(tmp_path, work, state, settings, compute, None, request)
    assert launched == ["candidate tail", "control prefix", *(["control intermediate"] if full else []), "control tail"]
    assert result == ("accepted", "stage_balanced_full_tail" if full else "stage_balanced_saved_tail", 3550941)


def test_margin_uses_unused_frozen_routine_without_replacing_its_plan(policy, tmp_path, monkeypatch):
    root = tmp_path
    work = root / "cycle_383"
    work.mkdir()
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    old = {"cycle": 383, "dose": dose, "methods": ["curvature"], "pace_driven": True, "compare": False,
           "cut_cadence": 15, "defrost_ratio": .3, "budget_carry": True, "pace_before": {"required": 5.7e6}}
    proposal = {"cut_cadence": 31, "comparison_seconds": 4700, "averaged_recovery_margin_weight": .1}
    monkeypatch.setattr(policy, "margin_recovery_proposal", lambda *a: (dose, proposal))
    now = time.time()
    compute = SimpleNamespace(deadline=now + 72000)
    monkeypatch.setattr(policy.time, "time", lambda: now)
    (work / "bounded_plan.json").write_text(json.dumps(old))
    active = policy.margin_startup_plan(root, work, {}, {}, old, compute)
    assert active["compare"] and active["cut_cadence"] == 31 and active["pace_trial"]["incumbent"]["cut_cadence"] == 15
    assert policy.read(work / "bounded_plan.json") == old
    assert policy.margin_startup_plan(root, work, {}, {}, old, compute) == active
    with pytest.raises(ValueError, match="different startup plan"):
        policy.margin_startup_plan(root, work, {}, {}, {**old, "cut_cadence": 16}, compute)
    (work / policy.MARGIN_STARTUP_PLAN).unlink()
    run = root / "fast_c383_deadline_bounded_regular_curvature"
    run.mkdir()
    metrics = run / "metrics.jsonl"
    opening = {"kind": "prune", "step": 1012750}
    metrics.write_text(json.dumps(opening) + "\n")
    state = {"step": opening["step"]}
    assert policy.margin_startup_plan(root, work, state, {}, old, compute) == active
    (work / policy.MARGIN_STARTUP_PLAN).unlink()
    with metrics.open("a") as handle:
        handle.write(json.dumps({"kind": "train", "step": opening["step"] + 50}) + "\n")
    assert policy.margin_startup_plan(root, work, state, {}, old, compute) == old


def test_unused_routine_can_start_qualified_margin_return_comparison(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_384"
    work.mkdir()
    dose = {"target": 131000, "budget": .05, "risk_cap": .000032}
    old = {"cycle": 384, "dose": dose, "methods": ["curvature"], "pace_driven": True, "compare": False,
           "cut_cadence": 31, "defrost_ratio": .3, "budget_carry": True, "pace_before": {"required": 5.7e6}}
    prior = {"dose": dose, "averaged_recovery_margin_weight": .1}
    state = {"cycle": 383, "deadline_policy": prior}
    reference = {"candidate_rate": 5.4e6, "saved_reference": True}
    trial = {"defrost_ratio": .25, "comparison_seconds": 3600, "minimum_net": 2984835}
    monkeypatch.setattr(policy, "margin_recovery_proposal", lambda *a: None)
    monkeypatch.setattr(policy, "margin_comparison_reference", lambda *a: reference)

    def lower_returns(source, rate):
        assert source["deadline_policy"]["post_stop_split"] == reference and rate == 5.7e6
        return dose, trial

    monkeypatch.setattr(policy, "matched_split_lower_defrost", lower_returns)
    active = policy.margin_startup_plan(tmp_path, work, state, {}, old, SimpleNamespace(deadline=time.time() + 72000))
    assert active["compare"] and active["cut_cadence"] == 31 and active["defrost_ratio"] == .25
    assert active["pace_trial"] == {**trial, "incumbent": {"dose": dose, "method": "curvature", "cut_cadence": 31,
                                                          "defrost_ratio": .30, "budget_carry": True}}


def test_saved_margin_trial_qualifies_absolute_endpoint_using_its_own_clock(policy, tmp_path, monkeypatch):
    work = tmp_path / "cycle_383"
    label = "bounded_pace_margin_recovery_curvature"
    (work / label).mkdir(parents=True)
    run = tmp_path / f"fast_c383_deadline_{label}"
    checkpoint = run / "ckpt/step_01015500"
    dose, cadence, net = {"target": 131000, "budget": .05}, 31, 2842700
    trial = {"cut_cadence": cadence, "gross_fraction": .98, "minimum_net": 2785846, "minimum_arm_rate": 4.55e6,
             "bounded_train_img_size": 224, "averaged_recovery_lr": 1e-5, "averaged_recovery_margin_weight": .1}
    plan = {"source": "parent", "cycle": 383, "dose": dose, "defrost_ratio": .3, "wall_start": 700., "pace_trial": trial}
    overlay = work / policy.MARGIN_STARTUP_PLAN
    policy.record(overlay, {"plan": plan})
    os.utime(overlay, (1000., 1000.))
    rejection = work / "bounded_pace_trial.json"
    policy.record(rejection, {"source": "parent", "reason": "throughput"})
    cuts, returns = [{"pos_n": 131000}] * cadence, [{"restored": 39300}] * cadence
    arm = {"source": "parent", "run": run.name, "mode": "curvature", "budget_per_cut": .05, "target": 131000,
           "cut_cadence": cadence, "defrost_ratio": .3, "recovery_profile": "early", "train_img_size": 224,
           "label_smoothing": 0., "recovery_weight_average_every": 250, "averaged_recovery_lr": 1e-5,
           "averaged_recovery_margin_weight": .1, "checkpoint": str(checkpoint), "net": net, "step": 1015500,
           "finished_at": 3200., "cuts": cuts, "defrosts": returns}
    policy.record(work / label / "arm.json", arm)
    state, settings = {"checkpoint": "parent", "live_weights": 123325395}, {"max_loss": .69, "min_top1": .835,
                                                                          "prunable_weights": 295889472}
    compute = SimpleNamespace(checkpoint=lambda: 50000.)
    monkeypatch.setattr(policy, "complete_checkpoint", lambda *a: checkpoint)
    monkeypatch.setattr(policy, "compression", lambda *a: settings["prunable_weights"] / (state["live_weights"] - net))
    monkeypatch.setattr(policy, "acceptable", lambda *a: True)
    checked = []

    def qualify(root, work, source, recipe, compute, candidate, left):
        assert candidate == arm and source == state and left() > 0
        assert recipe["bounded_train_img_size"] == 224 and recipe["averaged_recovery_margin_weight"] == .1
        assert recipe["post_stop_routine_candidate_seconds"] == 2200.
        checked.append(candidate)
        return True

    def publish(root, work, source, recipe, compute, clock, request, candidate, rate, *, saved_reference):
        assert saved_reference and clock == work / "bounded_clock.json"
        assert request["control_end"] == 1015500 and request["in_process_averaging"]
        assert 3600 * net / (3200. - plan["wall_start"]) < trial["minimum_arm_rate"]
        assert rate == pytest.approx(3600 * net / 2200.)
        return candidate

    monkeypatch.setattr(policy, "qualify", qualify)
    monkeypatch.setattr(policy, "publish_post_stop_split", publish)
    clock = work / "bounded_clock.json"
    policy.record(rejection, {"source": "parent", "reason": "holdout"})
    assert policy.saved_margin_trial(tmp_path, work, state, settings, compute, clock) is None
    assert not checked
    policy.record(rejection, {"source": "parent", "reason": "throughput"})
    assert policy.saved_margin_trial(tmp_path, work, state, settings, compute, clock) == arm
    assert checked == [arm]


def test_frozen_first_mask_rate_uses_measured_calibration_for_the_next_cycle(policy, tmp_path):
    target, net = 131000, 1362400
    dose = {"target": target, "budget": .0084835303347286, "risk_cap": .0000256}
    run = "fast_c380_deadline_bounded_split_early_ce_curvature"
    work = tmp_path / "cycle_380"
    arm = work / "bounded_split_early_ce_curvature"
    pack = work / "original_calibration"
    arm.mkdir(parents=True)
    pack.mkdir()
    accepted = {"cycle": 380, "step": 1007750, "checkpoint": "new accepted", "previous_checkpoint": "old accepted",
                "net_removed": net, "live_weights": 126063530, "deadline_policy": {
                    "active": "curvature", "dose": dose, "cut_cadence": 16, "cut_cadence_changed_cycle": 380,
                    "budget_carry": True, "comparison_complete": True, "measured": {"cuts": 16, "min_count": target},
                    "post_stop_split": {"run": run, "calibration_source": "anchor", "candidate_rate": 3425993.5},
                }}
    pace = {"required": 3.08e6, "on_pace": False}
    assert policy.pace_challenger(tmp_path, accepted, pace, [], "curvature") is None
    policy.record(work / policy.EARLY_CE_SPLIT_PLAN, {"source": "old accepted", "dose": dose,
                  "frozen_pack_directory": str(pack)})
    policy.record(arm / "arm.json", {"checkpoint": "new accepted", "step": accepted["step"], "net": net,
                  "source": "anchor", "run": run, "bounded_cut": {"pack": str(pack / "calibration.pt"), "sha256": "first-mask"}})
    policy.record(pack / "calibration.json", {"source": "anchor", "sha256": "first-mask"})
    policy.record(pack / "phase_clock.json", {"occupied_seconds": 1000.})
    policy.record(pack / "clock.json", {"occupied_seconds": 1138.334})
    assert policy.reused_pack_calibration_seconds(tmp_path, accepted) == pytest.approx(138.334)
    chosen, trial = policy.pace_challenger(tmp_path, accepted, pace, [], "curvature")
    assert chosen == dose and trial["defrost_ratio"] == .25 and trial["minimum_net"] == 1540560
    routine_rate = net * 3600 / (net * 3600 / 3425993.5 + 138.334)
    assert trial["minimum_arm_rate"] == pytest.approx(routine_rate * 1.02)
    policy.record(pack / "calibration.json", {"source": "anchor", "sha256": "different-mask"})
    assert policy.pace_challenger(tmp_path, accepted, pace, [], "curvature") is None


def test_fixed_mask_acceptance_uses_preceding_cut_rules_and_initial_label_objective(policy, tmp_path):
    fixed, moving = tmp_path / "fixed", tmp_path / "moving"
    fixed.mkdir()
    moving.mkdir()
    source = moving / "ckpt/step_01008000"
    checkpoint = fixed / "ckpt/step_01008750"
    receipt = {"init": {"ckpt": str(source)}, "prune": {"enabled": False, "noise_floor": 0., "exclude_groups": []},
               "defrost": {"enabled": False}, "aug": {"smoothing": 0.}}
    policy.record(fixed / "config.json", receipt)
    policy.record(moving / "config.json", {"prune": {"enabled": True, "noise_floor": 1e-8, "exclude_groups": ["stem"]},
                  "defrost": {"enabled": True}, "aug": {"smoothing": .1}})
    state = {"checkpoint": str(checkpoint), "deadline_policy": {"post_stop_split": {"extension_from": 1008000}}}
    settings = {"recovery_smoothing_switch": {"offset": 1000, "value": 0.}}
    effective = policy.cutting_settings_from_fixed_recovery(state, settings)
    assert effective == {**settings, "pruning_calibration_config": str(moving / "config.json"), "bounded_label_smoothing": .1}
    assert policy.cutting_settings_from_fixed_recovery({"checkpoint": str(source)}, settings) == settings
    receipt["init"]["ckpt"] = str(moving / "ckpt/step_01007750")
    policy.record(fixed / "config.json", receipt)
    with pytest.raises(ValueError, match="preceding moving recipe"):
        policy.cutting_settings_from_fixed_recovery(state, settings)


@pytest.mark.parametrize("policy_name", ["post_stop_split", "sustained"])
def test_averaged_acceptance_calibrates_with_the_verified_moving_score_floor(policy, tmp_path, policy_name):
    source = "/campaign/accepted"
    moving = tmp_path / "fast_c381_deadline_bounded_staged"
    fixed = tmp_path / "fast_c381_deadline_bounded_staged_average_1010750"
    for path in (moving, fixed):
        path.mkdir()
    policy.record(fixed / "config.json", {"init": {"ckpt": "derived average"}, "prune": {"enabled": False, "noise_floor": 0.},
                                         "defrost": {"enabled": False}, "aug": {"smoothing": 0., "train_img_size": 160}})
    cutting = {"init": {"ckpt": source}, "prune": {"enabled": True, "noise_floor": 1e-8, "exclude_groups": ["stem"]},
               "defrost": {"enabled": True}, "aug": {"smoothing": 0., "train_img_size": 160}}
    policy.record(moving / "config.json", cutting)
    state = {"cycle": 381, "previous_checkpoint": source, "checkpoint": str(fixed / "ckpt/step_01010750"),
             "deadline_policy": {policy_name: {"cut_run": moving.name}}}
    settings = {"bounded_train_img_size": 160, "bounded_label_smoothing": 0.}
    assert policy.cutting_settings_from_fixed_recovery(state, settings) == {
        **settings, "pruning_calibration_config": str(moving / "config.json"),
    }
    cutting["init"]["ckpt"] = "/campaign/unrelated"
    policy.record(moving / "config.json", cutting)
    with pytest.raises(ValueError, match="preceding moving recipe"):
        policy.cutting_settings_from_fixed_recovery(state, settings)


def test_late_averaged_reference_can_age_out_its_first_candidate_window(policy):
    state = {"step": 1035500}
    assert policy.averaged_reference_bounds(state, 15, "late") == (1037750, 1038500, 1039500)
    assert policy.averaged_reference_bounds(state, 15, None) == (1036500, 1037250, 1037750)


@pytest.mark.parametrize("interruption", ["checkpoint", "control_receipt"])
@pytest.mark.parametrize("mode", ["full", "staged", "adaptive", "tail_safety", "late", "deterministic"])
def test_completed_average_control_is_used_after_two_restarts(policy, tmp_path, monkeypatch, interruption, mode):
    from sparsify.train.config import load, to_dict

    campaign = importlib.import_module("pruning_campaign")
    root = tmp_path / "campaign"
    work = root / "cycle_391"
    work.mkdir(parents=True)
    run_links = tmp_path / "trainer"
    run_links.mkdir()
    monkeypatch.setattr(campaign, "RUNS", run_links)
    monkeypatch.setattr(policy, "check_launch", lambda *_: None)
    start = 1045000
    source = root / "parent/ckpt" / f"step_{start:08d}"
    source.mkdir(parents=True)
    masks = {"masks": [torch.tensor([True, False])]}
    torch.save(masks, source / "halt.pt")
    state = {"cycle": 390, "step": start, "checkpoint": str(source)}
    settings = {"recovery_profile": "early", "training_lr": 1.5e-5, "extension_lr": 7.5e-6,
                "bounded_train_img_size": 224, "bounded_label_smoothing": 0., "bounded_drop_rate": .2}
    deterministic = mode == "deterministic"
    protocol = {"deterministic_recovery_holdout": True} if deterministic else {}
    settings.update(protocol)
    boundary, first, end = policy.averaged_reference_bounds(state, 15, "late")
    staged = mode not in ("full", "late")
    coverage = end - (1000 if mode == "adaptive" else 500) if staged else end
    if mode == "adaptive":
        consecutive_routine_history(policy, root, state)
    if mode == "late":
        consecutive_routine_history(policy, root, state, offsets=(3750,))
    compute = SimpleNamespace(deadline=10000., occupied_seconds=200., checkpoint=lambda: 8000.)
    launches = []
    verified_steps = []
    verification = SimpleNamespace(observe=lambda metric, minimum_step: verified_steps.append((metric["step"], minimum_step)))

    def finish_trainer(script, *args, timeout):
        assert script == "scripts/train.py" and timeout > 0
        active = campaign.ACTIVE_ARM.get()
        tail = "--resume" in args
        assert active.parent == str(source)
        if tail:
            assert active.label == "sustained_average_control_tail" and "--stop-at-stage" not in args
            assert Path(args[args.index("--resume") + 1]).resolve() == launches[0].resolve()
        else:
            assert active.label == "sustained_average_control" and ("--stop-at-stage" in args) == staged
            active.on_metric({"kind": "train", "step": coverage - 750})
        config = to_dict(load(args[args.index("--config") + 1], [*args[args.index("--set") + 1:],
                                                               f"init.ckpt={source}"]))
        endpoint = end if tail else coverage
        run = root / config["run"]
        assert config["train"]["steps"] == end - start
        assert config["train"].get("deterministic_recovery_holdout", False) is deterministic
        checkpoint = run / "ckpt" / f"step_{endpoint:08d}"
        checkpoint.mkdir(parents=True)
        policy.record(run / "config.json", config)
        policy.record(checkpoint / "meta.json", {"step": endpoint})
        for component in ("model", "optimizer", "scheduler"):
            (checkpoint / f"{component}.pt").write_bytes(b"complete fixture")
        torch.save(masks, checkpoint / "halt.pt")
        evaluator = {"evaluator": "deterministic_eager"} if deterministic else {}
        rows = [row for step in range((coverage if tail else boundary) + 250, endpoint + 1, 250) for row in (
            {"step": step, "kind": "recovery_weight_average"},
            {"step": step, "kind": "holdout", "loss": .626, "top1": .836, **evaluator},
        )]
        rows.append({"step": endpoint, "kind": "sparsity", "compression": 2.})
        if tail and mode == "tail_safety":
            rows.append({"step": endpoint, "kind": "safety_stop"})
        with (run / "metrics.jsonl").open("a") as metrics:
            metrics.write("".join(json.dumps(row) + "\n" for row in rows))
        launches.append(checkpoint)
        compute.occupied_seconds += 230. if tail else 600.
        if tail or interruption == "checkpoint":
            raise InterruptedError("after control checkpoint")

    monkeypatch.setattr(campaign, "run_script", finish_trainer)
    record = policy.record

    def stop_after_receipt(path, value):
        if path.name.startswith("bounded_averaged_controls"):
            raise InterruptedError("after control receipt")
        record(path, value)

    with monkeypatch.context() as interrupted:
        if interruption == "control_receipt":
            interrupted.setattr(policy, "record", stop_after_receipt)
        with pytest.raises(InterruptedError, match="after control"):
            policy.registered_average_control(root, work, state, settings, compute, 15, timing="late",
                                              parent_verification=verification, stage_reference=mode != "full")

    for _ in range(2):
        result, averaging, seconds = policy.registered_average_control(root, work, state, settings, compute, 15, timing="late",
                                                                       parent_verification=verification)
        assert averaging == {"start": boundary, "end": end, "interval": 250, "timing": "late",
                             **({"staged_endpoint": coverage} if staged else {}), **protocol}
        assert [row["step"] for row in result["paired_holdout"]] == list(range(first - 500, coverage + 1, 250))
        assert seconds == 600. and len(launches) == 1
        assert policy.read(work / "sustained_average_precontrol_result.json")["controls"][0]["checkpoint"] == str(launches[0])
        compute.occupied_seconds += 20.
    assert verified_steps == [(coverage - 750, coverage - 1000)]

    if deterministic:
        path = launches[0].parents[1] / "metrics.jsonl"
        verified = path.read_text()
        path.write_text(verified.replace('"evaluator": "deterministic_eager"', '"evaluator": "compiled"'))
        with pytest.raises(ValueError, match="scheduled averaged holdouts"):
            policy.registered_average_control(root, work, state, settings, compute, 15, timing="late")
        path.write_text(verified)

    if staged:
        assert policy.extend_registered_reference(root, work, state, result, compute, "second", existing_only=True) is None
        assert not (work / "sustained_average_control_tail_clock.json").exists()
        with pytest.raises(InterruptedError, match="after control checkpoint"):
            policy.extend_registered_reference(root, work, state, result, compute, "first")
        if mode == "tail_safety":
            for owner in ("first", "second"):
                with pytest.raises(policy.QualityStop, match="reference tail crossed its safety limits"):
                    policy.extend_registered_reference(root, work, state, result, compute, owner)
            assert policy.extend_registered_reference(root, work, state, result, compute, "second", existing_only=True) is None
            assert policy.registered_average_control(root, work, state, settings, compute, 15, timing="late") == (
                result, averaging, 600.,
            )
            assert len(launches) == 2
            return
        for owner, expected_seconds in (("first", 230.), ("second", 0.), ("first", 230.)):
            rows, seconds = policy.extend_registered_reference(root, work, state, result, compute, owner)
            assert seconds == expected_seconds
            assert rows == result["paired_holdout"] + [
                {"step": step, "loss": .626, "top1": .836} for step in range(coverage + 250, end + 1, 250)]
        assert policy.extend_registered_reference(root, work, state, result, compute, "first", existing_only=True) is None
        assert policy.extend_registered_reference(root, work, state, result, compute, "second", existing_only=True) == (rows, 0.)
        assert len(launches) == 2 and launches[0].parents[1] == launches[1].parents[1]
        assert launches[0].is_dir() and launches[1].is_dir()


def consecutive_routine_history(policy, root, state, *, offsets=(3000, 3000, 3000, 3000), latest_review=True):
    span = len(offsets)
    latest = state["cycle"]
    starts = [state["step"] - sum(offsets)]
    for offset in offsets:
        starts.append(starts[-1] + offset)
    rows = []
    for i, step in enumerate(starts):
        cycle = latest - span + i
        sustained = {"registration_sha256": "proof", "winner_recipe": {"target": 42240},
                     "phase": "pilot", "paired": True, "comparison_qualified": True,
                     "comparison_completed": False, "qualification": "incumbent_passed",
                     "calendar_anchor": latest - span, "last_window_cycle": latest if latest_review else None}
        if i:
            sustained["averaging"] = {"timing": "late", "start": starts[i-1] + 2250, "end": starts[i-1] + 4000, "interval": 250}
        path = root / f"cycle_{cycle:03d}"
        path.mkdir(exist_ok=True)
        row = {"checkpoint": f"checkpoint_{cycle}" if cycle < latest else state["checkpoint"],
               "step": step, "cycle": cycle, "cycle_compute_seconds": 3600,
               "accepted_at": cycle * 3600, "net_removed": 443520, "live_weights": 295889472 - cycle * 443520,
               "previous_checkpoint": f"checkpoint_{cycle-1}",
               "deadline_policy": {"active": "curvature", "cut_cadence": 15, "defrost_ratio": .3,
                                   "dose": {"target": 42240}, "recovery_profile": "early", "sustained": sustained}}
        rows.append(row)
        policy.record(path / "accepted.json", row)
    state.update(rows[-1])
    return rows


@pytest.mark.parametrize(("offsets", "latest_review", "change", "stage"), [
    ((3000, 3000, 3000, 3000), True, None, 3000),
    ((3000, 3250, 3000, 3000), True, None, 3250),
    ((3500, 3000, 3000, 3000), True, None, None),
    ((3000, 3000, 3000, 3000), False, None, None),
    ((3000, 3000, 3000, 3000), True, "reserve", None),
    ((3000, 3000, 3000, 3000), True, "ratio", None),
    ((3000, 3000, 3000, 3000), True, "gap", None),
    ((3750,), True, None, 4000),
    ((3750, 3000, 3500), True, None, 4000),
    ((3750, 3000, 3000, 3000), True, None, None),
    ((3750, 3000, 3750, 3000), True, None, 4000),
    ((3750, 3000), True, "reserve", None),
])
def test_reference_schedule_uses_comparable_routine_endpoints(policy, tmp_path, offsets, latest_review, change, stage):
    choice = importlib.import_module("pruning_sustained").routine_reference_coverage_updates
    state = {"cycle": 392, "step": 1051250, "checkpoint": "current"}
    rows = consecutive_routine_history(policy, tmp_path, state, offsets=offsets, latest_review=latest_review)
    if change == "reserve":
        rows[1]["deadline_policy"]["sustained"]["qualification"] = "reserve_passed"
    elif change == "ratio":
        rows[1]["deadline_policy"]["defrost_ratio"] = .25
    elif change == "gap":
        rows.pop(1)
    assert choice(rows, state, average_from=2250, first=3000, end=4000) == stage


def test_sixteen_cut_low_dropout_can_qualify_fewer_returns_at_the_same_dose(policy, tmp_path, monkeypatch):
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    recipe = {"bounded": True, "active": "curvature", "dose": dose, "comparison_complete": False,
              "cut_cadence": 16, "budget_carry": True, "bounded_drop_rate": .1, "recovery_profile": "early",
              "last_comparison": 0., "failures": []}
    now = time.time()
    rows = [{"cycle": i, "wall_start": now + (i - 384) * 1750, "accepted_at": now + (i - 383) * 1750,
             "net_removed": 1362400, "live_weights": 121000000, "cycle_compute_seconds": 1750,
             "checkpoint": "parent", "deadline_policy": dict(recipe)} for i in (381, 382, 383)]
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    pace = {"on_pace": False, "stalled": False, "required": 2.95e6}
    monkeypatch.setattr(policy, "hour_at", lambda *args: pace)
    settings = {"prunable_weights": 295889472, "pace_driven_pruning": True, "recovery_profile": "early"}
    compute = SimpleNamespace(deadline=now + 39 * 3600)
    plan = policy.cycle_plan(tmp_path, tmp_path, rows[-1], settings, compute)
    assert plan["dose"] == dose and plan["cut_cadence"] == 16 and plan["budget_carry"] is True
    proposal = plan["pace_trial"]
    assert proposal["defrost_ratio"] == .25 and proposal["minimum_net"] == 1540560
    assert proposal["incumbent"] == {"method": "curvature", "dose": dose, "cut_cadence": 16,
                                      "budget_carry": True, "defrost_ratio": .35}
    rows[0]["deadline_policy"]["bounded_drop_rate"] = .2
    assert len(policy.routine_cycles(rows, rows[-1])) == 2
    challenger = policy.pace_challenger(tmp_path, rows[-1], pace, [], "curvature")
    assert challenger is None or "defrost_ratio" not in challenger[1]


@pytest.mark.parametrize("restored", [True, False])
def test_smaller_recovery_keeps_one_bounded_retry_of_the_previous_qualified_dose(policy, tmp_path, monkeypatch, restored):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    high = {"target": 131000, "budget": .0084835303, "risk_cap": .0000256}
    small = {**high, "target": 65500, "budget": high["budget"] / 2}
    recipe = {"active": "curvature", "bounded": True, "cut_cadence": 16, "budget_carry": True,
              "wins": 2, "comparison_complete": False, "failures": [], "last_comparison": now,
              "recovery_profile": "early"}
    original = {"deadline_policy": {**recipe, "dose": high}}
    reduced = {**recipe, "dose": small}
    arm = {"seconds": 1450}
    retry = policy.qualified_dose_retry(original, reduced, arm, {"pace_driven": True})
    assert retry == {"dose": high, "method": "curvature", "fallback_seconds": 1450}
    assert policy.qualified_dose_retry(original, {**reduced, "recovery_profile": "baseline"}, arm, {"pace_driven": True}) is None
    state = {"cycle": 381, "accepted_at": now, "checkpoint": "parent", "live_weights": 125000000,
             "net_removed": 680000, "deadline_policy": {**reduced, "dose_retry": retry}}
    settings = {"mode": "moving", "prunable_weights": 295889472, "pace_driven_pruning": True, "recovery_profile": "early"}
    monkeypatch.setattr(policy, "hour_at", lambda *args: {"on_pace": False, "stalled": False, "required": 2.95e6})
    monkeypatch.setattr(policy, "pace_challenger", lambda *args, **kwargs: pytest.fail("the prior dose gets first use of the reserve"))
    monkeypatch.setattr(policy, "recent", lambda *args: [])
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    monkeypatch.setattr(policy, "prepare_pack", lambda root, directory, source, dose, *args, **kwargs: {
        "pack": str(directory / "calibration.pt"), "sha256": "test", "risk_cap": dose["risk_cap"],
    })
    calls = []

    def run(root, work, state, recipe, compute, label, mode, budget, target, *, bounded_cut, timeout):
        assert recipe["cut_cadence"] == 16 and bounded_cut["budget_carry"]
        calls.append((label, target))
        high_trial = "dose_retry" in label
        if high_trial:
            assert 0 < timeout() <= policy.EARLY_TRIAL_SECONDS
        else:
            assert timeout() > policy.EARLY_TRIAL_SECONDS
        return {"run": label, "checkpoint": "passing" if restored or not high_trial else None, "mode": mode,
                "net": 1362400 if high_trial else 680000, "seconds": 1500, "finished_at": now,
                "cuts": [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": high["risk_cap"]}] * 16}

    monkeypatch.setattr(policy, "cut_arm", run)
    with meter.ComputeBudget(tmp_path / "ledger.json", 10000, deadline=now+38*3600) as compute:
        final = policy.run_cycle(tmp_path, tmp_path, state, settings, compute)
    assert calls == ([("bounded_dose_retry_curvature", high["target"])] if restored else [
        ("bounded_dose_retry_curvature", high["target"]), ("bounded_regular_curvature", small["target"]),
    ])
    assert final["dose"] == (high if restored else small) and "dose_retry" not in final
    assert (tmp_path / "bounded_dose_retry_result.json").exists() is not restored


def test_carried_cut_receipt_rejects_spending_unearned_budget(policy):
    deadline = importlib.import_module("pruning_deadline")
    limits = (.02, 3, .0000256)
    cuts = [{"budget_pos": budget, "pos_sum": spent, "pos_n": 3, "neg_n": 0, "pos_rms_ceiling": .00002,
             "pos_carry_min_spend": minimum}
            for budget, spent, minimum in ((.02, .02, None), (.012, .012, .010), (.02754, .027, .027))]
    assert deadline.carried_cuts_fit_budget(cuts, *limits)
    cuts[2].update(budget_pos=.027, pos_sum=.027)
    assert not deadline.carried_cuts_fit_budget(cuts, *limits)
    cuts[2].update(budget_pos=.029, pos_sum=.028)
    assert not deadline.carried_cuts_fit_budget(cuts, *limits)


@pytest.mark.parametrize("outcome", [True, False, "shortfall"])
@pytest.mark.parametrize("variant", ["budget_carry", "defrost_ratio", "switched_defrost"])
def test_same_dose_comparison_keeps_the_frozen_fallback(policy, tmp_path, monkeypatch, outcome, variant):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    accepted = outcome is True
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    previous = {"active": "curvature", "dose": dose, "bounded": True, "wins": 4,
                "last_comparison": now, "comparison_complete": False, "failures": []}
    state = {"cycle": 382, "checkpoint": "parent", "live_weights": 125000000, "deadline_policy": previous}
    settings = {"mode": "moving", "recovery_profile": "baseline", "pace_driven_pruning": True}
    field = "defrost_ratio" if variant == "switched_defrost" else variant
    settings_change = {field: True if variant == "budget_carry" else .25}
    switch = {"offset": 1000, "value": 0.} if variant == "switched_defrost" else None
    if switch is not None:
        settings_change["recovery_smoothing_switch"] = switch
    trial = {**settings_change, "minimum_net": 1137000, "minimum_arm_rate": 2.7e6,
             "reference_cycles": [381, 382], "incumbent": {"method": "curvature", "dose": dose}}
    plan = {"cycle": 383, "source": "parent", "wall_start": now - 1200, "methods": ["curvature"],
            "dose": dose, "compare": True, "failures": [], **settings_change, "pace_trial": trial,
            "pace_driven": True}
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "recent", lambda *args: [])
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    preparations, calls, comparisons = [], [], []

    def pack(root, directory, source, tier, compute, left, **options):
        assert source == "parent" and tier == dose and options.get("also") is None
        path = directory / "calibration.pt"
        preparations.append(path)
        policy.record(path.with_suffix(".json"), {"initial_cut": {"pos_n": dose["target"]}})
        return {"pack": str(path), "sha256": "shared", "risk_cap": dose["risk_cap"]}

    def arm(root, work, state, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        candidate = bounded_cut.get("budget_carry", False) or recipe.get("defrost_ratio") == .25
        calls.append(candidate)
        assert recipe.get("recovery_smoothing_switch") == (switch if candidate else None)
        assert recipe.get("bounded_minimum_net") == (trial["minimum_net"] if candidate else None)
        assert recipe["recovery_profile"] == "baseline" and recipe["cut_cadence"] == 8 and method == "curvature"
        assert budget == dose["budget"] and target == dose["target"] and dose["risk_cap"] == bounded_cut["risk_cap"]
        assert Path(bounded_cut["pack"]) == preparations[0] and bounded_cut["sha256"] == "shared"
        assert (("pace_budget_carry" if variant == "budget_carry" else "pace_lower_defrost") in label) == candidate
        if candidate and outcome == "shortfall":
            raise policy.QualityStop("Bounded cut cannot reach its frozen net minimum")
        cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": bounded_cut["risk_cap"]} for _ in range(8)]
        return {"run": label, "mode": method, "net": 1143400, "seconds": 1000., "cuts": cuts,
                "checkpoint": "winner", "finished_at": now}

    def qualify(root, work, state, recipe, compute, candidate, left):
        comparisons.append(candidate["run"])
        return accepted

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    with meter.ComputeBudget(tmp_path / "ledger.json", 10000, deadline=now+48*3600) as compute:
        result = policy.run_cycle(tmp_path, tmp_path, state, settings, compute)
    assert len(set(preparations)) == 1 and len(comparisons) == (0 if outcome == "shortfall" else 1)
    assert calls == ([True] if accepted else [True, False]) and result["dose"] == dose
    assert (result.get(field) == settings_change[field]) == accepted
    assert result.get("recovery_smoothing_switch") == (switch if accepted else None)
    if accepted:
        assert result[f"{field}_changed_cycle"] == 383
    else:
        failure_key = "budget_carry_failed_live" if variant == "budget_carry" else "lower_defrost_failed_live"
        assert result[failure_key] == state["live_weights"] and not result["failures"]
        if outcome == "shortfall":
            rejection = policy.read(tmp_path / "bounded_pace_trial.json")
            assert rejection["reason"] == "Bounded cut cannot reach its frozen net minimum"


@pytest.mark.parametrize("pace_driven, cadence, starting, fallback, net_shortfall", [
    (True, 8, .25, .35, False), (False, 8, .25, .35, False), (True, 8, .15, .25, False), (True, 15, .25, .30, False),
    (True, 15, .15, .30, False), (True, 15, .30, .35, False), (True, 15, .30, .35, True),
])
def test_qualified_lower_defrost_quality_failure_retries_original_returns_at_same_dose(
    policy, tmp_path, monkeypatch, pace_driven, cadence, starting, fallback, net_shortfall,
):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    previous = {"active": "curvature", "dose": dose, "bounded": True, "wins": 4, "defrost_ratio": starting, "cut_cadence": cadence,
                "last_comparison": now, "comparison_complete": False, "failures": []}
    if net_shortfall:
        previous["minimize_signed_spend"] = True
    state = {"cycle": 382, "checkpoint": "parent", "live_weights": 125000000, "deadline_policy": previous}
    settings = {"mode": "moving", "recovery_profile": "baseline", "pace_driven_pruning": pace_driven}
    plan = {"cycle": 383, "source": "parent", "wall_start": now - 1200, "methods": ["curvature"],
            "dose": dose, "compare": False, "failures": [], "defrost_ratio": starting, "cut_cadence": cadence,
            "pace_driven": pace_driven}
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "recent", lambda *args: [])
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    monkeypatch.setattr(policy, "prepare_pack", lambda *args, **kwargs: {
        "sha256": "shared", "pack": "parent-pack", "risk_cap": dose["risk_cap"],
        **({"minimize_signed_spend": True} if kwargs.get("minimize_signed_spend") else {}),
    })
    paired, calls, labels = [], [], []

    def arm(root, work, state, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        ratio = recipe["defrost_ratio"]
        calls.append((ratio, budget, target, bounded_cut["sha256"]))
        labels.append(label)
        cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": bounded_cut["risk_cap"]} for _ in range(cadence)]
        net = 4 if net_shortfall and ratio == starting else cadence * (target - round(ratio * target))
        return {"run": label, "mode": method, "net": net, "seconds": 1000., "cuts": cuts, "bounded_cut": bounded_cut,
                "checkpoint": "winner" if ratio == fallback or net_shortfall else None, "finished_at": now}

    def qualify(root, work, state, recipe, compute, candidate, left):
        paired.append(recipe["defrost_ratio"])
        return True

    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    with meter.ComputeBudget(tmp_path / "ledger.json", 10000, deadline=now+48*3600) as compute:
        result = policy.run_cycle(tmp_path, tmp_path, state, settings, compute)
    attempted = (starting, .25, fallback) if starting == .15 and fallback == .30 else (starting, fallback)
    assert calls == [(ratio, dose["budget"], dose["target"], "shared") for ratio in attempted]
    assert len(set(labels)) == len(attempted)
    assert paired == [fallback] and result["dose"] == dose and result.get("defrost_ratio", .35) == fallback
    assert result["lower_defrost_failed_live"] == state["live_weights"]
    assert result.get("lower_defrost_failed_ratio", .25) == attempted[-2]
    assert result.get("minimize_signed_spend", False) == net_shortfall


def test_slow_late_recovery_does_not_trigger_a_larger_positive_cut(policy, tmp_path, monkeypatch):
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    prior = {"bounded": True, "active": "curvature", "dose": dose, "comparison_complete": False}
    rows = [{"cycle": i, "accepted_at": i * 1750, "wall_start": (i - 1) * 1750, "net_removed": 1141925,
             "cycle_compute_seconds": 1750, "deadline_policy": prior} for i in (377, 378)]
    rows[-1]["recovery_horizon"] = {"outcome": {"offset": 1250, "status": "passed"}}
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    assert policy.pace_challenger(tmp_path, rows[-1], {"on_pace": False, "required": 2.7e6}, [], "curvature") is None


def test_minimum_spend_promotion_uses_complete_wall_intervals_and_respects_recent_rejection(policy, tmp_path, monkeypatch):
    dose = {"target": 131000, "budget": .0084835303347286, "risk_cap": .0000256}
    prior = {"bounded": True, "active": "curvature", "dose": dose, "comparison_complete": False, "cut_cadence": 15,
             "budget_carry": True, "defrost_ratio": .3, "recovery_profile": "early", "minimize_signed_spend": True}
    rows = [{"cycle": i, "accepted_at": (i - 380) * 1650, "wall_start": (i - 381) * 1650, "net_removed": 1375500,
             "cycle_compute_seconds": 1300, "deadline_policy": dict(prior)} for i in (381, 382)]
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    reported = {"on_pace": True, "required": 3.66e6}
    proposed, trial = policy.pace_challenger(tmp_path, rows[-1], reported, [], "curvature")
    assert proposed["target"] == math.ceil(3.66e6 * 1950 / (3600 * 15 * .7))
    assert trial["minimum_arm_rate"] == 3.66e6

    rows[-1]["deadline_policy"]["pace_trial_failed_cycle"] = 380
    assert policy.pace_challenger(tmp_path, rows[-1], {**reported, "on_pace": False}, [], "curvature") is None
    del rows[-1]["deadline_policy"]["pace_trial_failed_cycle"]
    rows.pop(0)
    assert policy.pace_challenger(tmp_path, rows[-1], {**reported, "on_pace": False}, [], "curvature") is None


def test_pace_growth_prefers_a_larger_count_measured_at_the_same_risk(policy, tmp_path, monkeypatch):
    cadence, target = 31, 131000
    dose = {"target": target, "budget": .05, "risk_cap": .000032}
    cut = {"pos_n": target, "pos_sum": .023, "pos_min_target_spend": .020}
    probe = {**cut, "pos_larger_target": 157200, "pos_larger_minimum_spend": .040}
    measured = policy.cut_measurements([cut, *([probe] * 30)], dose, cadence=cadence)
    assert measured["observed_larger_target"] == 157200 and measured["maximum_larger_cut_minimum_spend"] == .040
    prior = {"bounded": True, "active": "curvature", "dose": dose, "comparison_complete": False, "cut_cadence": cadence,
             "budget_carry": True, "defrost_ratio": .25, "recovery_profile": "early", "minimize_signed_spend": True,
             "signed_spend_margin": .004, "measured": measured}
    rows = [{"cycle": i, "accepted_at": (i - 380) * 2300, "wall_start": (i - 381) * 2300, "net_removed": 3045750,
             "cycle_compute_seconds": 2300, "deadline_policy": dict(prior)} for i in (381, 382)]
    monkeypatch.setattr(policy, "recent", lambda *a: rows)
    pace = {"on_pace": False, "required": 4.9e6}
    proposed, trial = policy.pace_challenger(tmp_path, rows[-1], pace, [], "curvature")
    assert proposed == {**dose, "target": 157200}
    assert trial["observed_capacity_growth"] and trial["reference_cycles"] == [381, 382]
    assert trial["minimum_net"] == math.ceil(.98 * cadence * 117900)
    rows[0]["deadline_policy"]["measured"] = {**measured, "maximum_larger_cut_minimum_spend": .045}
    proposed, trial = policy.pace_challenger(tmp_path, rows[-1], pace, [], "curvature")
    assert proposed["target"] == 163750 and "observed_capacity_growth" not in trial


@pytest.mark.parametrize("carry_ceiling", [None, .075])
def test_aggregate_opening_survives_qualification_and_the_following_routine_cycle(policy, tmp_path, monkeypatch, carry_ceiling):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    cadence, ratio, floor = 31, .3, 2450
    old = {"target": 100, "budget": .05, "risk_cap": .000032}
    new = {**old, "target": 120}
    prior = {"dose": old, "active": "curvature", "cut_cadence": cadence, "defrost_ratio": ratio,
             "budget_carry": True, "last_comparison": 0, "wins": 2}
    state = {"cycle": 7, "checkpoint": "parent", "live_weights": 100000, "deadline_policy": prior}
    settings = {"mode": "moving", "recovery_profile": "early", "prunable_weights": 200000, "minimize_signed_spend": True,
                "live_activation_residual": True}
    trial = {"aggregate_opening_floor": 100, "minimum_net": floor, "minimum_arm_rate": 5000., "incumbent": {
        "dose": old, "method": "curvature", "cut_cadence": cadence, "defrost_ratio": ratio, "budget_carry": True,
    }}
    if carry_ceiling is not None:
        trial["carry_ceiling"] = carry_ceiling
    plan = {"cycle": 8, "wall_start": now - 1400, "dose": new, "methods": ["curvature"], "pace_driven": True,
            "failures": [], "compare": True, "pace_trial": trial, "cut_cadence": cadence, "defrost_ratio": ratio,
            "budget_carry": True}
    monkeypatch.setattr(policy, "pin_rollout", lambda *a: None)
    monkeypatch.setattr(policy, "cycle_plan", lambda *a: plan)
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    pack = tmp_path / "calibration.pt"
    policy.record(pack.with_suffix(".json"), {"initial_cut": {"pos_n": 100}})
    monkeypatch.setattr(policy, "prepare_pack", lambda *a, **k: {"pack": str(pack), "minimize_signed_spend": True})
    counts = [100] + [115] * 30
    returns = [{"restored": round(ratio * count)} for count in counts]
    calls = []
    failing = False

    def arm(root, work, state, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        calls.append((label, recipe.get("bounded_minimum_net")))
        if failing:
            assert bounded_cut.get("carry_ceiling") == (carry_ceiling if method == "curvature" and budget == .05 else None)
            if label == "bounded_smaller_curvature":
                assert target == 5 and budget == .004
                return {"run": label, "mode": method, "checkpoint": label, "seconds": 1400., "finished_at": now,
                        "net": 93, "cuts": [{"pos_n": 5, "pos_sum": .004}] * cadence, "bounded_cut": bounded_cut}
            return {"run": label, "mode": method, "checkpoint": None, "seconds": 1400., "finished_at": now,
                    "net": 0, "cuts": [{"pos_n": 10, "pos_sum": .008}] * cadence, "bounded_cut": bounded_cut}
        assert target == 120 and budget == .05 and bounded_cut.get("carry_ceiling") == carry_ceiling
        return {"run": label, "mode": method, "checkpoint": label, "seconds": 1400., "finished_at": now,
                "net": 2500, "cuts": [{"pos_n": count, "pos_sum": .023} for count in counts], "defrosts": returns,
                "bounded_cut": bounded_cut}

    compared = []
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", lambda *a: compared.append(a[-2]["run"]) or True)
    with meter.ComputeBudget(tmp_path / "meter.json", 10000, deadline=now+20000) as compute:
        first = tmp_path / "cycle_008"
        first.mkdir()
        policy_after = policy.run_cycle(tmp_path, first, state, settings, compute)
        assert policy_after["comparison_complete"] and policy_after["aggregate_net_floor"] == floor
        plan = {**plan, "cycle": 9, "compare": False, "pace_trial": None}
        second = tmp_path / "cycle_009"
        second.mkdir()
        result = policy.run_cycle(tmp_path, second, {**state, "cycle": 8, "checkpoint": "accepted", "deadline_policy": policy_after}, settings, compute)
        assert result["aggregate_net_floor"] == floor and result["dose"] == new
        assert result.get("carry_ceiling") == carry_ceiling
        assert calls == [("bounded_pace_aggregate_capacity_curvature", floor), ("bounded_regular_curvature", None)]
        assert compared == ["bounded_pace_aggregate_capacity_curvature"]
        if carry_ceiling is not None:
            failing = True
            plan = {**plan, "cycle": 10}
            third = tmp_path / "cycle_010"
            third.mkdir()
            reduced = policy.run_cycle(tmp_path, third, {**state, "cycle": 9, "checkpoint": "routine", "net_removed": 2500,
                                                          "deadline_policy": result}, settings, compute)
            assert reduced["dose"]["budget"] == .004 and "carry_ceiling" not in reduced
            assert compared[-1] == "bounded_smaller_curvature"


def test_aggregate_growth_prices_the_saved_prefixes_and_the_new_comparison(policy):
    prior = {"dose": {"target": 131000, "budget": .05, "risk_cap": .000032}, "cut_cadence": 31,
             "defrost_ratio": .3, "budget_carry": True}
    measurements = {"observed_larger_target": 157200, "larger_count_floors": [131000] + [153000] * 30}
    rows = [{"cycle": i, "accepted_at": i * 1800, "wall_start": (i - 1) * 1800, "net_removed": 2842700,
             "deadline_policy": {"measured": measurements}} for i in (381, 382)]
    pace = {"required": 6e6, "remaining_seconds": 65000}
    dose, trial = policy.aggregate_larger_dose(rows, prior, pace, None)
    assert dose == {**prior["dose"], "target": 157200}
    assert trial["reference_cycles"] == [381, 382] and trial["aggregate_opening_floor"] == 131000
    assert trial["minimum_net"] == math.ceil(.98 * (91700 + 30 * 107100))
    assert trial["minimum_arm_rate"] == pytest.approx(6e6 * 65000 / 63200)
    assert policy.aggregate_larger_dose(rows, prior, {**pace, "remaining_seconds": 20000}, None) is None
    assert policy.aggregate_larger_dose(rows[:1], prior, pace, None) is None
    assert policy.aggregate_larger_dose(rows, prior, pace, 157200) is None


def test_wide_aggregate_replays_carry_across_the_whole_cycle(policy):
    prior = {"live_activation_residual": True, "signed_spend_margin": .004}
    trace = {"observed_wider_target": 140, "min_count": 100, "minimum_cut_spends": [.02, .04, .044],
             "wider_minimum_cut_spends": [.060, .070]}
    # Reserve the original nominal opening. Slot two can spend .05 and
    # hence cannot give slot three a budget above the original .05 either.
    assert policy.carried_wider_count_floors(trace, prior, 100, 140, 3) == [100, 120, 109]
    trace["wider_minimum_cut_spends"][0] = .033
    assert policy.carried_wider_count_floors(trace, prior, 100, 140, 3) == []


def test_wide_aggregate_trial_requires_more_capacity_than_the_original_live_limit(policy):
    prior = {"live_activation_residual": True, "budget_carry": True, "signed_spend_margin": .004,
             "dose": {"target": 131000, "budget": .05, "risk_cap": .000032}, "cut_cadence": 31, "defrost_ratio": .3}
    trace = {"observed_wider_target": 183400, "min_count": 131000, "minimum_cut_spends": [.025] + [.03] * 30,
             "wider_minimum_cut_spends": [.04] * 20 + [.069] * 10}
    rows = [{"cycle": i, "accepted_at": i * 1800, "wall_start": (i - 1) * 1800, "net_removed": 2842700,
             "deadline_policy": {"measured": trace}} for i in (381, 382)]
    pace = {"required": 6e6, "remaining_seconds": 65000}
    dose, trial = policy.aggregate_larger_dose(rows, prior, pace, None, wider=True)
    assert dose == {**prior["dose"], "target": 183400}
    assert trial["carry_ceiling"] == .075 and trial["aggregate_opening_floor"] == 131000
    assert trial["minimum_net"] > 3250000 and trial["minimum_arm_rate"] > pace["required"]
    trace["wider_minimum_cut_spends"] = [.04] * 30
    assert policy.aggregate_larger_dose(rows, prior, pace, None, wider=True) is None


def test_wide_arm_receipt_rebuilds_each_window_from_actual_signed_spend(policy):
    signed = {"pos_n": 3, "neg_n": 0, "pos_rms_ceiling": .001, "signed_spend_margin": .004}
    cuts = [{**signed, "budget_pos": .024, "pos_sum": .02, "pos_min_target_spend": .02},
            {**signed, "budget_pos": .075, "pos_sum": .071, "pos_carry_min_spend": .071, "pos_carry_ceiling": .075},
            {**signed, "budget_pos": .059, "pos_sum": .058, "pos_carry_min_spend": .058, "pos_carry_ceiling": .075}]
    assert policy.carried_cuts_fit_budget(cuts, .05, 3, .001, signed_spend_margin=.004, carry_ceiling=.075)
    assert not policy.carried_cuts_fit_budget(cuts, .05, 3, .001, signed_spend_margin=.004)
    cuts[-1]["pos_sum"] = .06
    assert not policy.carried_cuts_fit_budget(cuts, .05, 3, .001, signed_spend_margin=.004, carry_ceiling=.075)


@pytest.mark.parametrize("latest_seconds", [1750, 1400])
def test_repeated_recovery_delay_requests_earlier_lr_at_the_qualified_dose(policy, tmp_path, monkeypatch, latest_seconds):
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    previous = {"bounded": True, "active": "curvature", "dose": dose, "comparison_complete": False,
                "last_comparison": 0., "failures": [], "recovery_profile": "baseline"}
    now = time.time()
    rows = [{"cycle": i, "wall_start": now + (i - 379) * 1750, "accepted_at": now + (i - 378) * 1750,
             "net_removed": 1141925, "cycle_compute_seconds": 1750, "deadline_policy": dict(previous),
             "checkpoint": f"checkpoint_{i}", "live_weights": 125_000_000,
             "recovery_horizon": {"outcome": {"offset": steps, "status": "passed"}}}
            for i, steps in ((378, 1250), (379, 250))]
    rows[-1]["accepted_at"] = now + latest_seconds
    pace = {"on_pace": True, "required": 2_700_000, "stalled": False}
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    monkeypatch.setattr(policy, "hour_at", lambda *args: pace)
    settings = {"prunable_weights": 295889472, "pace_driven_pruning": True,
                "recovery_profile": "baseline", "pace_early_profile_recovery": True}
    plan = policy.cycle_plan(tmp_path, tmp_path, rows[-1], settings, SimpleNamespace(deadline=now + 42 * 3600))
    trial = plan["pace_trial"]
    assert plan["compare"] and plan["dose"] == dose and plan["recovery_profile"] == "baseline"
    assert trial["recovery_profile"] == "early" and trial["reference_cycles"] == [378, 379]
    assert trial["minimum_arm_rate"] == pytest.approx(max(2_700_000, 1.02 * 1141925 * 3600 / latest_seconds))
    assert trial["minimum_net"] >= 1130000
    assert trial["incumbent"] == {"method": "curvature", "dose": dose}


def test_after_a_late_cycle_an_on_pace_routine_pass_holds_its_dose(policy, tmp_path, monkeypatch):
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    previous = {"bounded": True, "active": "curvature", "dose": dose, "comparison_complete": False}
    rows = [{"cycle": i, "wall_start": start, "accepted_at": start + seconds, "net_removed": 1120970,
             "cycle_compute_seconds": seconds, "deadline_policy": previous,
             "recovery_horizon": {"outcome": {"offset": extension, "status": "passed"}}}
            for i, start, seconds, extension in ((378, 0, 1837, 1250), (379, 1837, 1299, 0))]
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    assert policy.pace_challenger(tmp_path, rows[-1], {"on_pace": False, "required": 2.7e6}, [], "curvature") is None


@pytest.mark.parametrize("outcome", ["accepted", "small_underfill", "too_slow", "low_net", "paired_miss", "restart",
                                     "failed_baseline", "saved_endpoint", "saved_endpoint_misses_pair"])
def test_earlier_lr_pace_trial_reuses_the_incumbents_dose_and_frozen_pack(policy, tmp_path, monkeypatch, outcome):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    parent = str(tmp_path / "parent")
    dose = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    state = {"cycle": 379, "step": 0, "checkpoint": parent, "live_weights": 125_000_000,
             "deadline_policy": {"active": "curvature", "dose": dose, "bounded": True, "wins": 4,
                                 "last_comparison": now, "comparison_complete": False, "failures": []}}
    settings = {"mode": "moving", "recovery_profile": "baseline", "pace_driven_pruning": True,
                "max_loss": .69, "min_top1": .835}
    has_saved_endpoint = outcome.startswith("saved_endpoint")
    rescue_method = outcome in {"failed_baseline", "saved_endpoint_misses_pair"}
    trial = {"recovery_profile": "early", "minimum_net": 1130000, "minimum_arm_rate": 2.7e6,
             "reference_cycles": [378, 379], "incumbent": {"method": "curvature", "dose": dose}}
    plan = {"cycle": 380, "source": parent, "wall_start": now - (1700 if outcome == "too_slow" else 1200),
            "methods": ["curvature"], "dose": dose, "compare": True, "failures": [], "recovery_profile": "baseline",
            "pace_trial": trial, "pace_driven": True, "early_profile_recovery": True}
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "recent", lambda *args: [])
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    calls, matched, preparations = [], [], []

    def pack(root, directory, source, tier, compute, left, **options):
        assert source == parent and tier == dose and options.get("also") is None
        path = directory / "calibration.pt"
        preparations.append(path)
        policy.record(path.with_suffix(".json"), {"initial_cut": {"pos_n": dose["target"]}})
        return {"pack": str(path), "sha256": "test", "risk_cap": dose["risk_cap"]}

    def arm(root, work, state, recipe, compute, label, method, budget, target, *, bounded_cut, timeout):
        profile = recipe["recovery_profile"]
        calls.append(profile)
        assert recipe["cut_cadence"] == 8 and (method == "curvature" or rescue_method and method == "block")
        assert [budget, target, bounded_cut["risk_cap"]] == [dose["budget"], dose["target"], dose["risk_cap"]]
        assert (method != "curvature" or Path(bounded_cut["pack"]) == preparations[0]) and bounded_cut["sha256"] == "test"
        if outcome == "restart" and profile == "baseline" and calls.count("baseline") == 1:
            raise InterruptedError("restart during the baseline")
        cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": bounded_cut["risk_cap"]} for _ in range(8)]
        net = 1143400
        if profile == "early" and outcome in {"small_underfill", "low_net"}:
            cuts[-1]["pos_n"] -= 2269 if outcome == "small_underfill" else 100000
            net = 1141925 if outcome == "small_underfill" else 1078400
        result = {"run": label, "mode": method, "net": net, "seconds": 1000., "cuts": cuts,
                  "checkpoint": "winner", "finished_at": now}
        if has_saved_endpoint and profile == "early":
            for i, cut in enumerate(cuts):
                cut["step"] = 132 * i
            endpoint = root / label / "ckpt" / "step_00002500"
            endpoint.mkdir(parents=True)
            for name in ("model", "optimizer", "scheduler", "collector", "halt", "pruner", "defroster"):
                (endpoint / f"{name}.pt").write_bytes(b"complete fixture")
            (endpoint / "meta.json").write_text('{"step": 2500}')
            result.update(source=parent, budget_per_cut=budget, target=target, recovery_profile="early",
                          checkpoint=str(endpoint), net=1102679, step=2500, bounded_cut=bounded_cut)
            receipt = work / f"{label}/arm.json"
            receipt.parent.mkdir(exist_ok=True)
            policy.record(receipt, result)
        if (has_saved_endpoint or rescue_method) and profile == "baseline" and method == "curvature":
            result.update(source=parent, reason="integrated_plateau", checkpoint=None, step=3250,
                          budget_per_cut=budget, target=target, bounded_cut=bounded_cut)
            directory = root / label
            directory.mkdir()
            events = [{"kind": "prune", "step": 0, "first_mask_sha256": "test", "method": method}]
            events += [{"kind": "holdout", "step": step, "loss": .68, "top1": .84} for step in (750, 1000, 1250)]
            (directory / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
            receipt = work / f"{label}/arm.json"
            receipt.parent.mkdir(exist_ok=True)
            policy.record(receipt, result)
        return result

    def qualify(root, work, state, recipe, compute, candidate, left):
        matched.append(recipe["recovery_profile"])
        return outcome in {"accepted", "small_underfill", "saved_endpoint"} or candidate["mode"] == "block"

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    if has_saved_endpoint:
        monkeypatch.setattr(policy, "acceptable", lambda *args: True)
    with meter.ComputeBudget(tmp_path / "ledger.json", 10000, deadline=now+48*3600) as compute:
        if outcome == "restart":
            with pytest.raises(InterruptedError, match="restart during the baseline"):
                policy.run_cycle(tmp_path, tmp_path, state, settings, compute)
        result = policy.run_cycle(tmp_path, tmp_path, state, settings, compute)
    assert result["dose"] == dose and len(set(preparations)) == (2 if rescue_method else 1)
    matching = {"accepted", "small_underfill", "paired_miss", "restart", "failed_baseline"}
    assert matched == (["early"] if outcome in matching or has_saved_endpoint else []) + (["baseline"] if rescue_method else [])
    if outcome in {"accepted", "small_underfill"}:
        assert calls == ["early"] and result["recovery_profile"] == "early"
        assert result["recovery_profile_changed_cycle"] == 380 and "early_profile_failed" not in result
    else:
        assert calls == ["early", "baseline"] + (["baseline"] if outcome == "restart" or rescue_method else [])
        assert result["recovery_profile"] == "baseline"
        assert bool(result["failures"]) == (rescue_method or outcome == "saved_endpoint")
        assert result["early_profile_failed"] == {"method": "curvature", "cadence": 8, "live_weights": state["live_weights"]}
        assert ("used_saved_early" in result) == (outcome == "saved_endpoint")


@pytest.mark.parametrize("outcome", ["accepted", "resumed_arm", "underfill", "first_cut", "paired_miss", "slow", "restart",
                                     "expanded_partial", "expanded_net_miss"])
def test_split_trial_publishes_only_the_qualified_cadence_or_restores_eight(policy, tmp_path, monkeypatch, outcome):
    meter = importlib.import_module("pruning_compute")
    now = time.time()
    source = str(tmp_path / "parent")
    original = {"target": 219884, "budget": .0169670606694572, "risk_cap": .0000256}
    expanded = outcome.startswith("expanded")
    split = {**original, "target": 131000 if expanded else 109942, "budget": original["budget"] / 2}
    incumbent = {"method": "curvature", "dose": original, "cut_cadence": 8}
    state = {"cycle": 7, "checkpoint": source, "live_weights": 60_000_000,
             "deadline_policy": {"active": "curvature", "dose": original, "bounded": True, "wins": 3,
                                 "last_comparison": now, "comparison_complete": False, "failures": []}}
    settings = {"mode": "moving", "recovery_profile": "baseline", "pace_driven_pruning": True}
    trial = {"cut_cadence": 16, "minimum_net": 1330000 if expanded else 1130000, "minimum_arm_rate": 2.7e6,
             "incumbent": incumbent}
    if expanded:
        trial["expanded_split"] = True
    wall_elapsed = {"resumed_arm": 2200, "slow": 1600}.get(outcome, 1100)
    plan = {"cycle": 8, "source": source, "wall_start": now - wall_elapsed,
            "methods": ["curvature"], "dose": split, "compare": True, "failures": [], "cut_cadence": 16,
            "pace_trial": trial, "pace_driven": True}
    plan_next = policy.cycle_plan
    monkeypatch.setattr(policy, "cycle_plan", lambda *args: plan)
    monkeypatch.setattr(policy, "pin_rollout", lambda *args: None)
    monkeypatch.setattr(policy, "recent", lambda *args: [])
    monkeypatch.setattr(policy, "publish", lambda *args: args[-1])
    calls, matched = [], []

    def pack(root, directory, source, tier, compute, left, **options):
        path = directory / "calibration.pt"
        if tier == split:
            assert options["also"][1] == original
            count = tier["target"] - (outcome == "first_cut")
            policy.record(path.with_suffix(".json"), {"initial_cut": {"pos_n": count}})
        return {"pack": str(path), "sha256": "test", "risk_cap": tier["risk_cap"]}

    def arm(root, work, state, recipe, compute, label, mode, budget, target, *, bounded_cut, timeout):
        cadence = recipe["cut_cadence"]
        calls.append(cadence)
        assert (budget, target) == ((split["budget"], split["target"]) if cadence == 16
                                    else (original["budget"], original["target"]))
        if outcome == "restart" and cadence == 8 and calls.count(8) == 1:
            raise InterruptedError("restart during restored incumbent")
        cuts = [{"pos_n": target, "pos_sum": budget, "pos_rms_ceiling": bounded_cut["risk_cap"]} for _ in range(cadence)]
        if cadence == 16 and (outcome == "underfill" or expanded):
            cuts[-1]["pos_n"] -= 1
        finish = now - 1100 if outcome == "resumed_arm" else now
        net = 1360000 if outcome == "expanded_partial" else 1143392
        return {"run": label, "mode": mode, "net": net, "seconds": 1000., "cuts": cuts,
                "checkpoint": "winner", "finished_at": finish}

    def qualify(*args):
        matched.append(args[-2]["run"])
        return outcome in {"accepted", "resumed_arm", "expanded_partial"}

    monkeypatch.setattr(policy, "prepare_pack", pack)
    monkeypatch.setattr(policy, "cut_arm", arm)
    monkeypatch.setattr(policy, "qualify", qualify)
    with meter.ComputeBudget(tmp_path / "ledger.json", 10000, deadline=now+48*3600) as compute:
        if outcome == "restart":
            with pytest.raises(InterruptedError, match="restored incumbent"):
                policy.run_cycle(tmp_path, tmp_path, state, settings, compute)
        result = policy.run_cycle(tmp_path, tmp_path, state, settings, compute)
    if outcome in {"accepted", "resumed_arm", "expanded_partial"}:
        assert calls == [16] and matched and result["comparison_complete"]
        assert result["cut_cadence"] == 16 and result["dose"] == split and result["cut_cadence_changed_cycle"] == 8
        monkeypatch.setattr(policy, "hour_at", lambda *args: {"on_pace": False, "stalled": False, "required": 2.7e6})
        directory = tmp_path / "cycle_009"
        directory.mkdir()
        winner = {**state, "cycle": 8, "accepted_at": now, "checkpoint": "winner", "deadline_policy": result}
        next_plan = plan_next(tmp_path, directory, winner, {"prunable_weights": 295889472, **settings},
                              SimpleNamespace(deadline=now + 48 * 3600))
        assert next_plan["cut_cadence"] == 16 and next_plan["dose"] == split and next_plan["pace_trial"] is None
    else:
        assert calls == {"first_cut": [8], "restart": [16, 8, 8]}.get(outcome, [16, 8])
        assert bool(matched) == (outcome in {"paired_miss", "restart"})
        assert "cut_cadence" not in result and result["dose"] == original
        assert result["split_cadence_failed_live"] == state["live_weights"] and not result["failures"]


@pytest.mark.parametrize("cycle", [375, 376, 377])
def test_pace_observes_two_routine_cycles_after_same_dose_selector_rescue(policy, tmp_path, monkeypatch, cycle):
    dose = {"target": 219884, "budget": .016967, "risk_cap": .0000256}
    rows = []
    for i in range(373, cycle + 1):
        seconds = 1750
        rows.append({"cycle": i, "accepted_at": i * seconds, "wall_start": (i - 1) * seconds, "net_removed": 1143400,
                     "cycle_compute_seconds": seconds, "deadline_policy": {
                         "bounded": True, "active": "block" if i < 375 else "curvature", "dose": dose,
                         "comparison_complete": i == 375}})
    monkeypatch.setattr(policy, "recent", lambda *args: rows)
    pace = {"on_pace": False, "required": 2.7e6, "net": 1143400}
    proposal = policy.pace_challenger(tmp_path, rows[-1], pace, [], "curvature")
    assert (proposal is not None) == (cycle == 377)
