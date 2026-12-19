"""Exercise candidate-first scheduling, v2 evidence, and disk requirements."""

import errno
import hashlib
import importlib
import json
import math
import os
import signal
import subprocess
import time
from dataclasses import asdict, replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def progressive(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_progressive")


@pytest.mark.parametrize(("cuts", "recovered", "stage2_live"), [(1, False, False), (1, True, False),
                                                               (2, False, False), (2, False, True),
                                                               (4, False, False), (4, False, True),
                                                               (8, False, True)])
def test_committed_stage3_pair_can_admit_a_wider_trial(progressive, tmp_path, monkeypatch, cuts, recovered, stage2_live):
    stage3 = importlib.import_module("pruning_progressive_stage3")
    matched = importlib.import_module("pruning_profile_study").matched_window
    now = time.time()
    prior = progressive.Stage(start=1125250, cuts=cuts, target=30639, lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    policy = {"stage3_only": True, "pruning_config": str(progressive.STAGE3_PRUNING_CONFIG),
              "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS), "training_crop_scale": [.5, 1.]}
    proof = {**policy, "work": "progressive_v3", "registration_sha256": progressive.recipe_digest(request),
             "stage": asdict(prior), "attempt": 0, "quality_streak": 0, "training_seed": 1,
             "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12, "four_cut_tail": True}
    parent = str(tmp_path / "previous/ckpt/step_01125250")
    original = {**policy, "work": proof["work"], "cycle": 417, "deadline": now + 10000,
                "parent": parent, "source": parent, "stage": asdict(prior), "candidate_first": True,
                "registration_sha256": proof["registration_sha256"], "training_seed": 1,
                "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12, "four_cut_tail": True,
                "continuous_compact_recovery": True, "min_top1": .835, "max_loss": .69, "total": 295889472}
    if stage2_live:
        original["stage2_second_cut"] = proof["stage2_second_cut"] = True
    if cuts == 8:
        original["stage2_live_offsets"] = proof["stage2_live_offsets"] = [132, 264]
    cycle = tmp_path / "cycle_417"
    history = cycle / proof["work"]
    rescue_path = history / "near_miss_primary"
    rescue_path.mkdir(parents=True)
    progressive.record(history / "progressive_plan.json", original)
    end = prior.end + 750 if recovered else prior.end
    candidate, control = (str(tmp_path / role / "ckpt" / f"step_{end:08d}") for role in ("candidate", "control"))
    net = prior.nominal_net

    def rows(top1, loss):
        return [{"kind": "holdout", "step": step, "t": now - 60, "top1": accuracy, "loss": loss,
                 "evaluator": "deterministic_eager"} for step, accuracy in zip(progressive.holdout_window(end), top1, strict=True)]

    accuracies = {1: (.8356, .8358, .8354), 8: (.8364, .8357, .8362)}.get(cuts, (.8361, .8353, .835))
    left, right = rows(accuracies, .62845), rows((.8365, .8359, .8355), .6285)
    passed, gaps = matched({row["step"]: row for row in left}, {row["step"]: row for row in right}, end)
    assert passed
    result = {"plan_sha256": progressive.recipe_digest(original), "stage": asdict(prior), "net": net, "mask_net": net,
              "passed": True, "endpoint": end, "paired": gaps,
              "candidate": {"checkpoint": candidate, "passed": True, "window": left},
              "control": {"checkpoint": control, "passed": True, "window": right}}
    if stage2_live:
        result.update(stage2_net=2600, stage2_mask_net=2600, stage2_scope_ok=True)
    decision_path = history / "progressive_attempt_0.json"
    if recovered:
        rejected = str(tmp_path / "rejected/ckpt" / f"step_{prior.end:08d}")
        opening = {"passed": False, "plan_sha256": result["plan_sha256"], "stage": asdict(prior),
                   "candidate": {"checkpoint": rejected, "passed": False}}
        progressive.record(decision_path, opening)
        measure = {"attempt": 0, "parent": parent, "primary_sha256": progressive.recipe_digest(opening),
                   "sources": {"candidate": rejected}, "start": prior.end, "end": prior.end + 1000,
                   "first_check_top1_slack": .001, "lr": prior.lr, "mask_net": net, "training_seed": 1,
                   "training_crop_scale": [.5, 1.]}
        proof["rescue_sha256"] = result["plan_sha256"] = progressive.recipe_digest(measure)
        progressive.record(rescue_path / "plan.json", measure)
        decision_path = rescue_path / "result.json"
    progressive.record(decision_path, result)
    proof.update(decision_sha256=progressive.recipe_digest(result), control_checkpoint=control)
    state = {"cycle": 417, "accepted_at": now - 5, "step": end, "checkpoint": candidate, "previous_checkpoint": parent,
             "holdout": left[-1], "live_weights": 114722645, "net_removed": net,
             "cycle_compute_seconds": 1500.,
             "reason": "progressive_fixed_mask_tail" if recovered else "progressive_paired_holdout",
             "deadline_policy": {"progressive": proof}}
    progressive.record(cycle / "accepted.json", state)
    assert progressive.committed_before(cycle, state, original["deadline"], filename=progressive.COMMIT)
    quality = (.835, .69, 295889472)
    witness = stage3.accepted_width_pair(tmp_path, state, original["deadline"], quality=quality, prior_cuts=cuts)
    assert witness == progressive.recipe_digest((state, result))

    work = tmp_path / "cycle_418/progressive_v3"
    work.mkdir(parents=True)
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: state["holdout"])
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _root: SimpleNamespace(free=2 * progressive.WIDENED_MIN_FREE))
    settings = {"mode": "moving", "min_top1": quality[0], "max_loss": quality[1], "prunable_weights": quality[2],
                "progressive_pruning": request, "progressive_stage3_four_cut": cuts == 2,
                "progressive_stage3_eight_cut": cuts == 4, "progressive_stage3_thirteen_cut": cuts == 8,
                "progressive_stage2_second_cut": stage2_live}
    compute = SimpleNamespace(deadline=original["deadline"], remaining_seconds=10000, checkpoint=lambda: 10000)
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    reserve = progressive.reserve_stage(stage, plan, False)
    assert plan["stage3_paired_predecessor_sha256"] == witness
    assert "compact_width_growth" not in plan
    assert "bind_control_schedule" not in plan
    width = 13 if cuts == 8 else 2 * cuts
    assert stage.cuts == width and reserve.cuts == cuts and stage.target == reserve.target == prior.target
    if cuts == 8:
        assert stage.fixed - stage.start == 1750
        assert stage.end - stage.start == 2500
        assert stage.nominal_net == 278811
        assert plan["early_control_holdout_every"] == 500 and plan["control_strict_window_only"] is True
        assert progressive.stage2_offsets(plan, 0) == progressive.stage2_offsets(plan, 1) == (132, 264)
        with pytest.raises(ValueError, match="match the preceding cut schedule"):
            progressive.reserve_stage(stage, {**plan, "incumbent_cuts": 6}, False)
        assert progressive.stage3_width_challenger(state, max_width=13) is None
        faster_dose = replace(reserve, target=42895)
        other_work = tmp_path / "dose_preflight"
        other_work.mkdir()
        with monkeypatch.context() as prefer_dose:
            prefer_dose.setattr(stage3, "stage3_dose_probe", lambda *_a, **_kw: (faster_dose, reserve, "signed-dose"))
            alternative, dose = progressive.registered_plan(
                tmp_path, other_work, state, {**settings, "progressive_stage3_observed_dose": True}, compute,
            )
        assert dose == faster_dose and "stage3_width_growth" not in alternative
        assert progressive.reserve_stage(dose, alternative, False) == reserve
    for arm in (0, 1):
        name = f"fast_c418_{plan['work']}_candidate_{arm}"
        assert progressive.stage2_second_cut_arm(plan, name) is stage2_live
        assert progressive.stage2_second_cut_result(plan, state, arm) is (True if stage2_live else None)
    if cuts >= 2:
        assert stage.fixed != reserve.fixed and stage.window != reserve.window
        assert progressive.comparison_control_key(plan, stage, stage.end) != progressive.comparison_control_key(plan, reserve, stage.end)
    else:
        assert stage.fixed == reserve.fixed and stage.window == reserve.window
    for key in ("progressive_stage3_four_cut", "progressive_stage3_eight_cut", "progressive_stage3_thirteen_cut"):
        settings[key] = False
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    if cuts >= 2:
        compact_dose = importlib.import_module("pruning_progressive_compact_dose")
        candidate_name = progressive.arm_name(tmp_path, plan, "candidate_0", moving=True)
        control_key = progressive.comparison_control_key(plan, stage, stage.end)
        control_name = progressive.arm_name(tmp_path, plan, f"control_{control_key}", moving=False)
        estimates = [{**row, "step": step} for row, step in zip(left, stage.window, strict=True)]
        arms = [{"run": name, "checkpoint": str(tmp_path / name / "ckpt" / f"step_{stage.end:08d}"),
                 "passed": True, "window": estimates, "endpoint": stage.end} for name in (candidate_name, control_name)]
        for label, arm in zip(("candidate_0", f"control_{control_key}"), arms, strict=True):
            progressive.record(work / f"progressive_{label}.json", arm)
        monkeypatch.setattr(progressive, "verify_arm",
                            lambda *_a, **_kw: ({row["step"]: row for row in estimates}, None))
        monkeypatch.setattr(progressive, "verify_dose", lambda *_a: (stage.nominal_net, stage.nominal_net))
        monkeypatch.setattr(progressive, "stage2_checkpoint_counts", lambda path: (5000, 0) if str(path) == candidate else (2400, 2600))
        if cuts == 8:
            metrics = tmp_path / candidate_name / "metrics.jsonl"
            metrics.parent.mkdir()
            first_stage2 = {"kind": "prune", "step": stage.start + 132, "stage2_count": 1500}
            metrics.write_text(json.dumps(first_stage2) + "\n")
        decision = progressive.verify_decision(tmp_path, plan, state, stage, *arms)
        progressive.record(work / "progressive_attempt_0.json", decision)
        assert decision["passed"]
        accepted = {**proof, "stage": asdict(stage), "decision_sha256": progressive.recipe_digest(decision),
                    "quality_streak": 0, "control_checkpoint": arms[1]["checkpoint"]}
        pending = {"deadline_policy": {"progressive": accepted}, "checkpoint": arms[0]["checkpoint"],
                   "step": stage.end, "net_removed": decision["net"], "live_weights": state["live_weights"] - decision["net"]}
        with monkeypatch.context() as replay:
            replay.setattr(progressive, "committed_before", lambda directory, *_a, **_kw: directory == work.parent)
            assert progressive.verify_pending(work.parent, state, pending, compute.deadline)
        monkeypatch.setattr(compact_dose, "committed_compact_pair", lambda *_a, **_kw: (stage, plan))
        wider_proof = {**proof, "stage": asdict(stage)}
        wider_state = {**state, "cycle": 418, "step": stage.end + 250, "checkpoint": str(tmp_path / "wider"),
                       "previous_checkpoint": state["checkpoint"], "cycle_compute_seconds": 3200.,
                       "live_weights": state["live_weights"] - stage.nominal_net, "net_removed": stage.nominal_net,
                       "deadline_policy": {"progressive": wider_proof}}
        assert stage3.slower_width_reserve(tmp_path, {**wider_state, "cycle_compute_seconds": 2000.},
                                           compute.deadline, quality=quality) is None
        narrower_work = tmp_path / "cycle_419/progressive_v3"
        narrower_work.mkdir(parents=True)
        narrowed_plan, narrowed_stage = progressive.registered_plan(tmp_path, narrower_work, wider_state, settings, compute)
        assert narrowed_stage == replace(prior, start=wider_state["step"])
        assert narrowed_plan["parent"] == wider_state["checkpoint"]
        assert narrowed_plan.get("stage2_second_cut", False) is stage2_live
        assert progressive.cut_ceiling(narrowed_plan, wider_state, 0) == width
        assert progressive.registered_plan(tmp_path, narrower_work, wider_state, settings, compute) == (narrowed_plan, narrowed_stage)
        if stage2_live:
            reserve_proof = {**proof, "attempt": 1, "stage": asdict(reserve)}
            reserve_state = {**wider_state, "step": reserve.end, "net_removed": reserve.nominal_net,
                             "deadline_policy": {"progressive": reserve_proof}}
            assert progressive.stage2_second_cut_stage(reserve_state) == replace(reserve, start=reserve.end)
            assert progressive.stage2_second_cut_stage(
                {**reserve_state, "reason": "progressive_fixed_mask_tail"}
            ) == replace(reserve, start=reserve.end)
    progressive.record(decision_path, {**result, "plan_sha256": "unwitnessed"})
    assert stage3.accepted_width_pair(tmp_path, state, original["deadline"], quality=quality, prior_cuts=cuts) is None
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, work, state, settings, compute)


@pytest.mark.parametrize(("width", "allocation_screen"), [(4, False), (4, True), (8, False), (13, False)])
def test_early_wider_rejection_caps_width_only_with_verified_signed_evidence(progressive, tmp_path, width, allocation_screen):
    stage = progressive.Stage(start=1129000, cuts=width, target=30639, lr=1.9e-6)
    incumbent = 8 if width == 13 else width // 2
    plan = {"cycle": 420, "work": "progressive_v3", "stage3_width_growth": True, "incumbent_cuts": incumbent,
            "live_stage2_cut_fraction": .18, "stage": asdict(stage)}
    name = progressive.arm_name(tmp_path, plan, "candidate_0", moving=True)
    metrics = tmp_path / name / "metrics.jsonl"
    metrics.parent.mkdir()
    rows = [{"kind": "prune", "step": step, "pos_n": stage.target, "neg_n": 0} for step in stage.cut_steps[:incumbent]]
    if allocation_screen:
        quota = math.floor(stage.target * .18)
        rows[1].update(live_stage2_cut_fraction=.18, stage2_limit=quota, stage2_count=0)
        rows.append({"kind": "stage2_allocation_screen", "step": stage.cut_steps[1], "target_count": stage.target,
                     "selected_count": stage.target, "stage2_count": 0, "stage2_limit": quota, "passed": True})
        stop = {**rows[-1], "step": stage.cut_steps[2], "selected_count": stage.target - 1, "passed": False}
    else:
        rows.append({**rows[1], "step": stage.cut_steps[incumbent], "pos_n": 20000})
        maximum = (width - 1) * (stage.target - round(.3 * stage.target)) + 14000
        stop = {"kind": "bounded_net_shortfall", "step": stage.cut_steps[incumbent], "maximum_net": maximum,
                "minimum_net": stage.minimum_net}
    metrics.write_text("".join(json.dumps(row) + "\n" for row in (*rows, stop)))
    assert progressive.signed_width_shortfall(tmp_path, plan, stage, name) == stop
    timed_out = {"run": name, "passed": False}
    rejected = {**timed_out, "signed_shortfall": stop}
    assert progressive.verify_arm(tmp_path, plan, stage, rejected, moving=True) == ({}, None)
    assert progressive.cut_ceiling(plan, {}, 1, {"candidate": timed_out}) is None
    assert progressive.cut_ceiling(plan, {}, 1, {"candidate": rejected}) == width
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="signed selection evidence"):
        progressive.verify_arm(tmp_path, plan, stage, rejected, moving=True)


def test_early_stage2_scope_rejections_certify_both_arms(tmp_path, progressive):
    stage = progressive.Stage(start=1129000, cuts=4, target=30639, lr=1.9e-6)
    plan = {"cycle": 422, "work": "progressive_v3", "stage2_second_cut": True, "stage2_live_offsets": [132, 264],
            "stage2_reserve_offsets": [132], "live_stage2_cut_fraction": .18}
    quota = math.floor(stage.target * .18)
    first, second, third, _ = stage.cut_steps
    opening = {"kind": "prune", "step": first, "pos_n": stage.target, "neg_n": 0}
    screen = {"kind": "stage2_allocation_screen", "step": second, "target_count": stage.target,
              "selected_count": stage.target, "stage2_count": 1, "stage2_limit": quota, "passed": True}
    second_cut = {**opening, "step": second, "stage2_count": 1, "stage2_limit": quota, "live_stage2_cut_fraction": .18}
    missing_stage2 = {**screen, "step": third, "stage2_count": 0, "passed": False}
    partial_target = {**screen, "selected_count": stage.target - 1, "passed": False}
    logs = [(opening, screen, second_cut, missing_stage2), (opening, partial_target)]
    for arm, rows in enumerate(logs):
        run = progressive.arm_name(tmp_path, plan, f"candidate_{arm}", moving=True)
        path = tmp_path / run / "metrics.jsonl"
        path.parent.mkdir()
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        assert progressive.signed_width_shortfall(tmp_path, plan, stage, run) == rows[-1]
        assert progressive.measured_rejection({"candidate": {"signed_shortfall": rows[-1]}})
        legacy = {key: value for key, value in plan.items() if not key.endswith("_offsets")}
        assert progressive.signed_width_shortfall(tmp_path, legacy, stage, run) is None


def test_sixty_percent_dose_records_a_measured_opening_shortfall(progressive, tmp_path):
    stage = progressive.Stage(start=1129000, cuts=8, target=49023, lr=1.9e-6)
    plan = {"cycle": 422, "work": "progressive_v3", "stage3_dose_predecessor_sha256": "dose",
            "stage3_sixty_percent_dose": True, "incumbent_target": 30639, "stage": asdict(stage)}
    name = progressive.arm_name(tmp_path, plan, "candidate_0", moving=True)
    metrics = tmp_path / name / "metrics.jsonl"
    metrics.parent.mkdir()
    cut = {"kind": "prune", "step": stage.start, "pos_n": 25000, "neg_n": 0}
    stop = {"kind": "bounded_net_shortfall", "step": stage.start, "minimum_net": stage.minimum_net,
            "maximum_net": 7 * (stage.target - round(.3 * stage.target)) + 17500}
    metrics.write_text("".join(json.dumps(row) + "\n" for row in (cut, stop)))
    assert progressive.signed_width_shortfall(tmp_path, plan, stage, name) == stop
    assert progressive.dose_ceiling(plan, {}, 1, {"candidate": {"signed_shortfall": stop}}) == stage.target
    assert progressive.signed_width_shortfall(tmp_path, {**plan, "stage3_sixty_percent_dose": False}, stage, name) is None
    metrics.write_text("".join(json.dumps(row) + "\n" for row in (cut, {**stop, "maximum_net": stop["maximum_net"] - 1})))
    assert progressive.signed_width_shortfall(tmp_path, plan, stage, name) is None


@pytest.mark.parametrize("maximum", [None, 14])
def test_stage2_mask_shortfall_replays_only_for_verified_expanded_arms(progressive, tmp_path, maximum):
    from fast_pruning import QualityStop
    from pruning_campaign import prepare_training

    stage = progressive.Stage(start=1129000, cuts=8, target=100, lr=1.9e-6)
    plan = {"cycle": 422, "work": "progressive_v3", "stage2_second_cut": True, "stage2_live_offsets": [132, 264],
            "stage2_reserve_offsets": [132], "stage2_early_mask_guard": True, "live_stage2_cut_fraction": .18}
    limit = 18 if maximum is None else maximum
    if maximum is not None:
        plan["live_stage2_max_count"] = maximum
    name = progressive.arm_name(tmp_path, plan, "candidate_0", moving=True)
    run = tmp_path / name
    run.mkdir()
    rows = []
    for index, step in enumerate(stage.cut_steps[:3]):
        cut = {"kind": "prune", "step": step, "pos_n": 100, "neg_n": 0}
        if index:
            cut.update(stage2_count=14, stage2_limit=limit, live_stage2_cut_fraction=.18)
            rows.append({"kind": "stage2_allocation_screen", "step": step, "target_count": 100,
                         "selected_count": 100, "stage2_count": 14, "stage2_limit": limit, "passed": True})
        rows.extend((cut, {"kind": "defrost", "step": step + 69, "restored": 30, "stage2_restored": (0, 8, 7)[index],
                           "target": 30, "recent_cut_step": step, "recent_gradient_steps": 69, "recent_restarted": 30,
                           "recent_signed_benefit": 1.}))
    stop = {"kind": "stage2_mask_shortfall", "step": stage.start + 333,
            "maximum_stage2_mask_net": 13, "minimum_stage2_mask_net": 15, "t": time.time()}
    metrics = run / "metrics.jsonl"
    metrics.write_text("".join(json.dumps(row) + "\n" for row in (*rows, stop)))
    with pytest.raises(QualityStop, match="Stage 2 mask"):
        prepare_training(run, stage.start, stage.end)
    assert progressive.signed_width_shortfall(tmp_path, plan, stage, name) == stop
    assert progressive.verify_arm(tmp_path, plan, stage, {"passed": False, "run": name, "signed_shortfall": stop},
                                  moving=True) == ({}, None)
    assert progressive.signed_width_shortfall(tmp_path, {**plan, "stage2_early_mask_guard": False}, stage, name) is None
    rows[-1]["stage2_restored"] = 5
    metrics.write_text("".join(json.dumps(row) + "\n" for row in (*rows, stop)))
    assert progressive.signed_width_shortfall(tmp_path, plan, stage, name) is None


@pytest.mark.parametrize(("cuts", "accuracy", "ce_peak", "ceiling", "target", "small", "fixed_stage2"), [
    (8, .8354, .001, None, 36767, False, False), (8, .8361, .001, None, 42895, False, False),
    (8, .8361, .0034, None, 36767, False, False), (8, .8361, .001, 36767, 33703, False, False),
    (8, .8361, .001, 33703, 32171, False, False), (8, .8356, .00268567, None, 33703, True, False),
    (13, .8356, .00268567, None, 33703, True, False), (8, .837, .001, None, 49023, False, False),
    (8, .8354, .004223, None, 36767, False, True),
])
def test_observed_dose_probe_keeps_scope_and_reuses_the_control(
    tmp_path, progressive, monkeypatch, cuts, accuracy, ce_peak, ceiling, target, small, fixed_stage2,
):
    stage3 = importlib.import_module("pruning_progressive_stage3")
    compact = importlib.import_module("pruning_progressive_compact_dose")
    prior = progressive.Stage(start=1129000, cuts=cuts, target=30639, lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    registration = progressive.recipe_digest(request)
    policy = {"stage3_only": True, "pruning_config": str(progressive.STAGE3_PRUNING_CONFIG),
              "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS), "training_crop_scale": [.5, 1.]}
    proof = {**policy, "registration_sha256": registration, "stage2_second_cut": True, "four_cut_tail": True,
             "stage": asdict(prior), "work": "progressive_v3", "attempt": 0, "quality_streak": 0, "training_seed": 1,
             "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12}
    if ceiling is not None:
        proof["dose_ceiling"] = ceiling
    quality = (.835, .69, 295889472)
    deadline = time.time() + 20000
    parent = tmp_path / "accepted/ckpt" / f"step_{prior.end:08d}"
    parent.mkdir(parents=True)
    rows = [{"kind": "prune", "step": step, "pos_n": prior.target, "neg_n": 0, "risk_cap": progressive.RISK_CAP,
             "pos_min_target_spend": .001, "pos_selection_cap": .005, "pos_larger_target": 36767,
             "pos_larger_minimum_spend": .0014, "pos_wider_target": 42895, "pos_wider_minimum_spend": .0018}
            for step in prior.cut_steps]
    metrics = parent.parents[1] / "metrics.jsonl"
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    accuracy_window = (.8368, accuracy, .8364) if small else (accuracy,) * 3
    window = [{"step": step, "top1": top1, "loss": .631, "evaluator": "deterministic_eager"}
              for step, top1 in zip(prior.window, accuracy_window, strict=True)]
    state = {"cycle": 421, "step": prior.end, "checkpoint": str(parent), "holdout": window[-1], "live_weights": 114500000,
             "accepted_at": time.time() - 10,
             "net_removed": prior.nominal_net, "cycle_compute_seconds": 2000, "reason": "progressive_paired_holdout",
             "deadline_policy": {"progressive": proof}}
    original = {"min_top1": quality[0], "max_loss": quality[1], "total": quality[2]}
    limit = math.floor(.18 * prior.target)
    if fixed_stage2:
        proof["stage2_live_offsets"] = [132, 264]
        original.update(live_stage2_cut_fraction=.18, stage2_live_offsets=[132, 264])
        for row in rows[1:]:
            row["stage2_limit"] = limit
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    sixty_percent = target == 49023
    if sixty_percent:
        original.update(incumbent_target=25000, stage3_dose_predecessor_sha256="prior-dose")
        for row in rows[1:]:
            row.update(pos_sixty_percent_target=target, pos_sixty_percent_minimum_spend=.0035)
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    history = tmp_path / "cycle_421" / proof["work"]
    history.mkdir(parents=True)
    progressive.record(history.parent / "accepted.json", state)
    gaps = ((.00086811, -.0003), (ce_peak, -.0009), (.00246672, .0002)) if small else (
        (ce_peak, 0.), (.0015, 0.), (.001, 0.),
    )
    if fixed_stage2:
        gaps = ((.002997, -.0019), (ce_peak, -.0003), (.003827, -.0007))
    paired = [{"ce_gap": ce, "top1_gap": top1} for ce, top1 in gaps]
    decision_file = history / "progressive_attempt_0.json"
    previous_decision = {"candidate": {"window": window}, "paired": paired,
                         "stage2_scope_ok": True, "stage2_mask_net": 2700, "stage2_net": 2700}
    progressive.record(decision_file, previous_decision)
    monkeypatch.setattr(compact, "committed_compact_pair", lambda *_a, **_kw: (prior, original))
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: state["holdout"])
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * progressive.WIDENED_MIN_FREE))
    bracket = ceiling is not None or small
    options = {**original, "prunable_weights": quality[2], "mode": "moving", "progressive_pruning": request,
               "progressive_stage2_second_cut": True, "progressive_stage3_observed_dose": True,
               "progressive_stage3_bracket_dose": bracket, "progressive_stage3_sixty_percent_dose": sixty_percent,
               "progressive_stage3_fixed_stage2_dose": fixed_stage2}
    if fixed_stage2:
        assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality) is None
        rows[-1]["stage2_limit"] = limit + 1
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
        assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality, fixed_stage2=True) is None
        rows[-1]["stage2_limit"] = limit
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if sixty_percent:
        monkeypatch.setattr(stage3, "stage2_scope_probe", lambda *_a, **_kw: (
            replace(prior, start=state["step"]), "same-dose-scope", True,
        ))
        options["progressive_stage2_expand_scope"] = True
        assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality)[0].target == 42895
        rows[-1]["pos_sixty_percent_minimum_spend"] = .0045
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
        assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality, sixty_percent=True)[0].target == 42895
        rows[-1]["pos_sixty_percent_minimum_spend"] = .0035
        metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if bracket:
        assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality) is None
    if small:
        for index, key, value in ((1, "ce_gap", .0031), (2, "ce_gap", .0026), (1, "top1_gap", -.0016)):
            invalid = [dict(row) for row in paired]
            invalid[index][key] = value
            progressive.record(decision_file, {**previous_decision, "paired": invalid})
            assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality, bracket=True) is None
        progressive.record(decision_file, previous_decision)
    if ceiling is not None:
        narrow = {**state, "deadline_policy": {"progressive": {
            **proof, "dose_ceiling": prior.target + math.ceil(prior.target / 20) + 1,
        }}}
        assert stage3.stage3_dose_probe(tmp_path, narrow, deadline, quality=quality, bracket=True) is None
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=20000, checkpoint=lambda: 20000)
    work = tmp_path / "cycle_422" / proof["work"]
    work.mkdir(parents=True)
    plan, stage = progressive.registered_plan(tmp_path, work, state, options, compute)
    reserve = progressive.reserve_stage(stage, plan, False)
    assert stage.target == target and stage.cuts == reserve.cuts == prior.cuts and reserve.target == prior.target
    assert plan["joint_reserve_calibration"] and "shared_reserve_calibration" not in plan
    assert plan.get("stage3_dose_bracket", False) is bracket
    assert plan.get("stage3_sixty_percent_dose", False) is sixty_percent
    assert plan.get("stage3_fixed_stage2_dose", False) is fixed_stage2
    if fixed_stage2:
        assert plan["live_stage2_max_count"] == limit
        assert progressive.stage2_max_count(plan, 0) == limit and progressive.stage2_max_count(plan, 1) is None
    if ceiling is not None:
        assert target < ceiling
    assert progressive.comparison_control_key(plan, stage, stage.end) == progressive.comparison_control_key(plan, reserve, reserve.end)
    for arm in (0, 1):
        assert progressive.stage2_second_cut_arm(plan, f"fast_c422_{proof['work']}_candidate_{arm}")
        assert progressive.stage2_second_cut_result(plan, state, arm)
    disabled = {**options, "progressive_stage3_observed_dose": False, "progressive_stage3_bracket_dose": False,
                "progressive_stage3_sixty_percent_dose": False, "progressive_stage3_fixed_stage2_dose": False}
    assert progressive.registered_plan(tmp_path, work, state, disabled, compute) == (plan, stage)

    control_key = progressive.comparison_control_key(plan, stage, stage.end)
    window = {step: {**row, "step": step} for step, row in zip(stage.window, window, strict=True)}
    receipts = []
    for label in ("candidate_0", f"control_{control_key}"):
        run = progressive.arm_name(tmp_path, plan, label, moving=label == "candidate_0")
        receipt = {"run": run, "checkpoint": str(tmp_path / run / "ckpt" / f"step_{stage.end:08d}"),
                   "passed": True, "window": list(window.values()), "endpoint": stage.end}
        progressive.record(work / f"progressive_{label}.json", receipt)
        receipts.append(receipt)
        if fixed_stage2 and label == "candidate_0":
            run_path = tmp_path / run
            run_path.mkdir()
            cut = {"kind": "prune", "step": stage.start + 132, "stage2_count": 2200, "stage2_limit": limit}
            (run_path / "metrics.jsonl").write_text(json.dumps(cut) + "\n")
    monkeypatch.setattr(progressive, "verify_arm", lambda *_a, **_kw: (window, None))
    monkeypatch.setattr(progressive, "verify_dose", lambda *_a: (stage.nominal_net, stage.nominal_net))
    monkeypatch.setattr(progressive, "stage2_checkpoint_counts", lambda path: (5000, 0) if path == parent else (2300, 2700))
    decision = progressive.verify_decision(tmp_path, plan, state, stage, *receipts)
    progressive.record(work / "progressive_attempt_0.json", decision)
    accepted = {**proof, "stage": asdict(stage), "decision_sha256": progressive.recipe_digest(decision),
                "quality_streak": progressive.quality_streak(plan, state, decision, 0),
                "control_checkpoint": receipts[1]["checkpoint"]}
    if fixed_stage2:
        accepted["live_stage2_max_count"] = limit
    pending = {"deadline_policy": {"progressive": accepted}, "checkpoint": receipts[0]["checkpoint"], "step": stage.end,
               "net_removed": decision["net"], "live_weights": state["live_weights"] - decision["net"]}
    monkeypatch.setattr(progressive, "committed_before", lambda directory, *_a, **_kw: directory == work.parent)
    if fixed_stage2:
        accepted["live_stage2_max_count"] += 1
        with pytest.raises(ValueError, match="different live Stage 2 scope"):
            progressive.verify_pending(work.parent, state, pending, compute.deadline)
        accepted["live_stage2_max_count"] = limit
    assert progressive.verify_pending(work.parent, state, pending, compute.deadline)
    if fixed_stage2:
        cut["stage2_limit"] += 1
        (run_path / "metrics.jsonl").write_text(json.dumps(cut) + "\n")
        with pytest.raises(ValueError, match="differs from the frozen absolute quota"):
            progressive.stage2_retention(plan, stage, receipts[0])

    def verify_pair(_root, accepted, _deadline, **_kwargs):
        return (prior, original) if accepted["cycle"] == 421 else (stage, plan)

    monkeypatch.setattr(compact, "committed_compact_pair", verify_pair)
    wider_state = {**state, "cycle": 422, "step": stage.end + 250, "previous_checkpoint": state["checkpoint"],
                   "checkpoint": str(tmp_path / "wider"), "live_weights": state["live_weights"] - stage.nominal_net,
                   "net_removed": stage.nominal_net, "cycle_compute_seconds": 3400 if sixty_percent else 3000,
                   "deadline_policy": {"progressive": {**proof, "stage": asdict(stage)}}}
    if fixed_stage2:
        wider_state["deadline_policy"]["progressive"]["live_stage2_max_count"] = limit
    slower, digest = stage3.slower_dose_reserve(tmp_path, wider_state, deadline, quality=quality)
    assert slower == replace(prior, start=wider_state["step"])
    followup_work = tmp_path / "cycle_423" / proof["work"]
    followup_work.mkdir(parents=True)
    followup, rolled_back = progressive.registered_plan(tmp_path, followup_work, wider_state, options, compute)
    assert rolled_back == slower and followup["parent"] == wider_state["checkpoint"]
    assert followup["slower_stage3_dose_sha256"] == digest
    assert progressive.dose_ceiling(followup, wider_state, 0) == target
    if fixed_stage2:
        assert followup["live_stage2_max_count"] == limit
    assert stage3.slower_dose_reserve(tmp_path, {**wider_state, "cycle_compute_seconds": 2000}, deadline, quality=quality) is None

    rows[-1]["pos_larger_minimum_spend"] = rows[-1]["pos_wider_minimum_spend"] = .006
    if sixty_percent:
        del rows[-1]["pos_sixty_percent_minimum_spend"]
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality, bracket=bracket) is None
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, work, state, options, compute)


def test_unmeasured_width_failure_cools_down_without_a_quality_ceiling(progressive):
    stage = progressive.Stage(start=1129000, cuts=4, target=30639, lr=1.9e-6)
    plan = {"stage3_width_growth": True, "defer_unmeasured_width_retry": True,
            "incumbent_cuts": 4, "stage": asdict(replace(stage, cuts=8))}
    state = {"cycle": 420, "step": stage.end}
    timeout = {"candidate": {"passed": False}}
    measured = {"candidate": {"passed": False, "checkpoint": "candidate"}}
    assert progressive.next_width_review(plan, state, 1, timeout) == 424
    assert progressive.next_width_review(plan, state, 1, measured) is None
    assert progressive.cut_ceiling(plan, state, 1, timeout) is None
    assert progressive.cut_ceiling(plan, state, 1, measured) == 8
    proof = {"stage3_only": True, "attempt": 0, "stage": asdict(stage), "max_layer_cut_fraction": .12,
             "stage3_width_review_after": 424}
    state.update(cycle=421, deadline_policy={"progressive": proof})
    assert progressive.stage3_width_challenger(state, measured_pair=True, max_width=8) is None
    assert progressive.next_width_review({}, state, 0, None) == 424
    state["cycle"] = 423
    assert progressive.stage3_width_challenger(state, measured_pair=True, max_width=8) is None
    assert progressive.next_width_review({}, state, 0, None) is None
    state["cycle"] = 424
    assert progressive.stage3_width_challenger(state, measured_pair=True, max_width=8).cuts == 8


@pytest.mark.parametrize(("width", "joint_dose", "fallback_width", "retention_failure"), [
    (4, False, 2, False), (2, False, 1, False), (8, True, 4, False), (8, True, 4, True),
])
def test_protected_fallback_reuses_the_incumbent_opening_and_replays(
        progressive, tmp_path, monkeypatch, width, joint_dose, fallback_width, retention_failure):
    fallback = importlib.import_module("pruning_progressive_protected_fallback")
    bounded = importlib.import_module("pruning_bounded")
    namespace = "progressive_v3"
    work = tmp_path / "cycle_421" / namespace
    work.mkdir(parents=True)
    parent = tmp_path / "accepted/ckpt/step_01130500"
    parent.mkdir(parents=True)
    crop = [.5, 1.]
    progressive.record(parent.parents[1] / "config.json", {"aug": {"scale": crop}})
    primary = progressive.Stage(start=1130500, cuts=width, target=42895 if joint_dose else 30639, lr=1.9e-6)
    seed = 1
    state = {"cycle": 420, "step": primary.start, "checkpoint": str(parent), "live_weights": 114500000}
    deadline = time.time() + 10000
    request = {"version": 3, "initial_cycle": 398, "candidate_first": True}
    original = {"cycle": 421, "deadline": deadline, "work": namespace, "stage": asdict(primary),
                "parent": str(parent), "source": str(parent), "registration_sha256": progressive.recipe_digest(request),
                "total": 295889472, "min_top1": .835, "max_loss": .69, "stage3_only": True, "training_crop_scale": crop,
                "pruning_config": str(progressive.STAGE3_PRUNING_CONFIG), "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS),
                "training_seed": seed, "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12,
                "candidate_first": True, "continuous_compact_recovery": True, "control_strict_window_only": True,
                "decision_holdout_only": True, "stop_infeasible": True, "continue_feasible_window": True,
                "control_source_holdout_sha256": "source", "early_control_holdout_every": 500, "stage2_second_cut": True}
    if joint_dose:
        original.update(incumbent_target=30639, joint_reserve_calibration=True, stage3_dose_predecessor_sha256="measured")
    else:
        original["shared_reserve_calibration"] = True
    if retention_failure:
        original["stage2_control_precheck"] = True
    progressive.record(work / "progressive_plan.json", original)
    incumbent = progressive.reserve_stage(primary, original, False)
    decisions = []
    for attempt, stage in enumerate((primary, incumbent)):
        name = progressive.arm_name(tmp_path, original, f"candidate_{attempt}", moving=True)
        candidate = {"run": name, "passed": retention_failure,
                     "checkpoint": str(tmp_path / name / "ckpt" / f"step_{stage.end:08d}")}
        skipped_control = progressive.SKIPPED_STAGE2_CONTROL if retention_failure else progressive.SKIPPED_CONTROL
        decision = {"plan_sha256": progressive.recipe_digest(original), "stage": asdict(stage), "candidate": candidate,
                    "control": skipped_control, "passed": False, "endpoint": stage.end}
        progressive.record(work / f"progressive_candidate_{attempt}.json", candidate)
        progressive.record(work / f"progressive_attempt_{attempt}.json", decision)
        decisions.append(decision)
    label = "calibration_1" if joint_dose else "calibration_0"
    archive = work / label / "calibration.pt"
    archive.parent.mkdir()
    archive.touch()
    manifest = {"source": str(parent), "target": incumbent.target, "budget": progressive.SIGNED_BUDGET,
                "risk_cap": progressive.RISK_CAP, "layer_prefix": "blocks.3.", "training_crop_scale": crop,
                "pruning_config": original["pruning_config"], "exclude_groups": original["exclude_groups"],
                "training_images": 8000, "training_screen": {"images": 1024}, "sha256": "signed-pack",
                "stage2_live_layout_layers": 102, "initial_cut": {"pos_n": incumbent.target, "neg_n": 0, "pos_sum": .006}}
    progressive.record(archive.with_suffix(".json"), manifest)
    incumbent_run = tmp_path / decisions[1]["candidate"]["run"]
    incumbent_run.mkdir()
    incumbent_config = {"prune": {"bounded_pack": str(archive), "bounded_digest": manifest["sha256"]}}
    progressive.record(incumbent_run / "config.json", incumbent_config)
    (incumbent_run / "metrics.jsonl").write_text(json.dumps({"kind": "prune", "first_mask_sha256": manifest["sha256"]}) + "\n")

    derived, stage, *_ = fallback.protected_fallback_plan(work, state, original)
    assert stage == replace(incumbent, cuts=fallback_width)
    assert derived["fallback_calibration"] == label and derived["fallback_calibration_has_stage2"] is True
    assert "stage2_second_cut" not in derived
    assert "stage2_control_precheck" not in derived
    assert progressive.comparison_control_key(derived, stage, stage.end) != progressive.comparison_control_key(
        original, incumbent, stage.end,
    )
    assert fallback.can_reopen_protected_fallback(work, state, original, deadline, enabled=True)
    assert not fallback.can_reopen_protected_fallback(work, state, original, deadline, enabled=False)
    stop = {"state": "quality_stop", "reason": progressive.QUALITY_STOP_V3}
    settings = {"progressive_pruning": request, "progressive_protected_width_fallback": True}
    for module, name in (("pruning_progressive_rescue", "can_reopen"),
                         ("pruning_progressive_rescue", "can_reopen_late_reserve"),
                         ("pruning_progressive_ce", "can_reopen_reserve"),
                         ("pruning_progressive_rescue_batch", "can_reopen_batch"),
                         ("pruning_progressive_rescue_ema", "can_reopen_ema")):
        monkeypatch.setattr(importlib.import_module(module), name, lambda *_a, **_kw: False)
    assert progressive.launch_authorized(state, settings, stop, deadline, root=tmp_path)
    assert not progressive.launch_authorized(
        state, {**settings, "progressive_protected_width_fallback": False}, stop, deadline, root=tmp_path
    )
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=10000, checkpoint=lambda: 10000)

    def prepare(_root, directory, source, dose, _compute, _remaining, **options):
        assert directory == archive.parent and source == str(parent) and dose["target"] == incumbent.target
        assert options["collect_stage2_live"] is True and options["also"] is None
        return {"pack": str(archive), "sha256": manifest["sha256"], "layer_prefix": manifest["layer_prefix"],
                "exclude_groups": manifest["exclude_groups"]}

    monkeypatch.setattr(bounded, "prepare_pack", prepare)
    calibrated = progressive.calibration(tmp_path, work, derived, stage, compute, f"calibration_{fallback.ATTEMPT}")
    assert calibrated["pack"] == str(archive) and "enable_stage2_live" not in calibrated

    def reject_primary(_root, _work, plan, _state, stage, result):
        assert plan == original and stage == primary and result == decisions[0]

    monkeypatch.setattr(fallback, "verify_incumbent_rejection", reject_primary)
    monkeypatch.setattr(fallback, "verify_decision", lambda *_a: decisions[1])
    name = progressive.arm_name(tmp_path, derived, f"candidate_{fallback.ATTEMPT}", moving=True)
    checkpoint = tmp_path / name / "ckpt" / f"step_{stage.end:08d}"
    checkpoint.mkdir(parents=True)
    progressive.record(checkpoint.parents[1] / "config.json",
                       {"prune": {"bounded_pack": str(archive), "bounded_digest": manifest["sha256"]}})
    (checkpoint.parents[1] / "metrics.jsonl").write_text(json.dumps({"kind": "prune", "first_mask_sha256": manifest["sha256"]}) + "\n")
    control = tmp_path / "verified-control/ckpt" / f"step_{stage.end:08d}"
    decision = {"passed": True, "net": stage.nominal_net, "candidate": {"checkpoint": str(checkpoint)},
                "control": {"checkpoint": str(control)}, "endpoint": stage.end}

    def run(_root, directory, plan, _state, recipe, _compute, attempt):
        assert directory == work and plan == derived and recipe == stage and attempt == fallback.ATTEMPT
        progressive.record(work / f"progressive_attempt_{attempt}.json", decision)
        return decision

    monkeypatch.setattr(fallback, "run_attempt", run)
    monkeypatch.setattr(fallback, "_paired_result", lambda _r, _w, _s, _p, _stage, evidence, **_kw: evidence)
    launched = fallback.run_protected_fallback(tmp_path, work, state, original, compute, enabled=True)
    assert launched[:2] == (derived, stage) and launched[2]["net"] == stage.nominal_net
    assert fallback.can_reopen_protected_fallback(work, state, original, deadline, enabled=False)
    assert fallback.run_protected_fallback(tmp_path, work, state, original, compute, enabled=False) == launched
    proof = {**progressive.protected_pruning_policy(derived), "work": namespace, "stage": asdict(stage),
             "attempt": 0, "quality_streak": 0, "stage2_second_cut": False, "training_seed": seed,
             "control_checkpoint": str(control), "registration_sha256": original["registration_sha256"],
             "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12,
             "reanchor_sha256": launched[2]["reanchor_sha256"], "decision_sha256": progressive.recipe_digest(launched[2]),
             "protected_width_fallback_sha256": derived["protected_width_fallback_sha256"],
             "stage3_width_review_after": fallback.protected_width_review(state)}
    pending = {"deadline_policy": {"progressive": proof}, "reason": fallback.REASON, "checkpoint": str(checkpoint),
               "previous_checkpoint": state["checkpoint"], "step": stage.end, "net_removed": stage.nominal_net,
               "live_weights": state["live_weights"] - stage.nominal_net}
    monkeypatch.setattr(progressive, "committed_before", lambda directory, *_a, **_kw: directory == work.parent)
    assert progressive.verify_pending(work.parent, state, pending, deadline)
    proof["stage2_second_cut"] = True
    with pytest.raises(ValueError, match="reanchored pair"):
        progressive.verify_pending(work.parent, state, pending, deadline)
    progressive.record(incumbent_run / "config.json", {"prune": {**incumbent_config["prune"], "bounded_digest": "replaced"}})
    assert fallback.protected_fallback_plan(work, state, original) is None
    progressive.record(incumbent_run / "config.json", incumbent_config)
    progressive.record(work / "progressive_attempt_1.json", {**decisions[1], "passed": True})
    assert fallback.protected_fallback_plan(work, state, original) is None
    with pytest.raises(ValueError, match="two measured rejections"):
        fallback.replay_protected_fallback(tmp_path, work, state, original)
    progressive.record(work / "progressive_attempt_1.json", {**decisions[1], "candidate": {"passed": False, "reason": "timeout"}})
    assert fallback.protected_fallback_plan(work, state, original) is None


def test_second_cut_scope_trial_uses_one_opening_pack_and_same_dose_reserve(progressive, tmp_path, monkeypatch):
    bounded = importlib.import_module("pruning_bounded")
    prior = progressive.Stage(start=1127000, cuts=2, target=30639, lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    proof = {"stage3_only": True, "pruning_config": str(progressive.STAGE3_PRUNING_CONFIG),
             "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS), "training_crop_scale": [.5, 1.],
             "stage": asdict(prior), "attempt": 0, "quality_streak": 0, "training_seed": 1,
             "max_layer_cut_fraction": .12, "live_stage2_cut_fraction": .18, "four_cut_tail": True,
             "work": "progressive_v3", "registration_sha256": progressive.recipe_digest(request)}
    parent = tmp_path / "accepted/ckpt" / f"step_{prior.end:08d}"
    parent.mkdir(parents=True)
    row = {"step": prior.end, "top1": .836, "loss": .63, "evaluator": "deterministic_eager"}
    progressive.record(parent.parents[1] / "config.json", {"aug": {"scale": [.5, 1.]}})
    state = {"cycle": 418, "step": prior.end, "accepted_at": time.time() - 10, "checkpoint": str(parent),
             "live_weights": 114679751, "net_removed": prior.nominal_net, "holdout": row,
             "reason": "progressive_paired_holdout", "deadline_policy": {"progressive": proof}}
    settings = {"mode": "moving", "min_top1": .835, "max_loss": .69, "prunable_weights": 295889472,
                "progressive_pruning": request}
    work = tmp_path / "cycle_419/progressive_v3"
    work.mkdir(parents=True)
    compute = SimpleNamespace(deadline=time.time() + 10000, remaining_seconds=10000, checkpoint=lambda: 10000)
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: row)
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _root: SimpleNamespace(free=2 * progressive.WIDENED_MIN_FREE))
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert "stage2_second_cut" not in plan
    (work / "progressive_plan.json").unlink()
    settings["progressive_stage2_second_cut"] = settings["progressive_stage3_four_cut"] = True
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert plan["stage2_second_cut"] is True and plan["shared_reserve_calibration"] is True
    assert "joint_reserve_calibration" not in plan
    assert stage == replace(prior, start=prior.end) == progressive.reserve_stage(stage, plan, False)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    assert progressive.stage2_second_cut_result(plan, state, 0) is True
    assert progressive.stage2_second_cut_result(plan, state, 1) is False
    assert progressive.stage2_second_cut_stage({**state, "deadline_policy": {"progressive": {**proof, "stage2_second_cut": False}}}) is None

    pack = work / "calibration_0/calibration.pt"
    pack.parent.mkdir()
    progressive.record(pack.with_suffix(".json"), {"training_images": 8000, "training_screen": {"images": 1024},
                                                   "training_crop_scale": [.5, 1.]})
    observed = []

    def prepare(_root, directory, source, dose, _compute, _remaining, **options):
        observed.append((directory, source, dose["target"]))
        assert options["collect_stage2_live"] is True and options["also"] is None
        return {"pack": str(pack), "exclude_groups": proof["exclude_groups"], "layer_prefix": "blocks.3."}

    monkeypatch.setattr(bounded, "prepare_pack", prepare)
    monkeypatch.setattr(progressive, "activity", lambda _work, _plan, _label, fn, *a, **k: fn(*a, **k))
    primary = progressive.calibration(tmp_path, work, plan, stage, compute, "calibration_0")
    reserve = progressive.calibration(tmp_path, work, plan, stage, compute, "calibration_1")
    assert observed == [(pack.parent, str(parent), prior.target)] * 2
    assert primary == {**reserve, "enable_stage2_live": True}
    for attempt in (0, 1):
        run = progressive.arm_name(tmp_path, plan, f"candidate_{attempt}", moving=True)
        assert progressive.arm_inputs(plan, stage, run, moving=True)["prune.enable_stage2_live"] is (attempt == 0)


@pytest.mark.parametrize("before,after,passed", [((100, 30), (96, 34), True), ((100, 30), (100, 34), False),
                                                 ((100, 30), (96, 30), False), (None, None, False)])
def test_second_cut_scope_requires_physical_and_mask_removals_in_stage2(progressive, tmp_path, monkeypatch, before, after, passed):
    stage = progressive.Stage(start=1128000, cuts=2, target=30639, lr=1.9e-6)
    plan = {"cycle": 419, "work": "progressive_v3", "parent": str(tmp_path / "parent"), "stage2_second_cut": True,
            "continuous_compact_recovery": True}
    name = progressive.arm_name(tmp_path, plan, "candidate_0", moving=True)
    candidate = {"checkpoint": str(tmp_path / name / "ckpt" / f"step_{stage.end:08d}"), "run": name, "passed": True}
    metrics = {at: {"step": at, "loss": .63, "top1": .836} for at in stage.window}
    monkeypatch.setattr(progressive, "verify_arm", lambda *a, **k: (metrics, None))

    def dose(*_args):
        if before is None:
            raise progressive.Stage2MaskScopeError("The candidate changed a protected mask")
        return stage.nominal_net, stage.nominal_net

    monkeypatch.setattr(progressive, "verify_dose", dose)
    monkeypatch.setattr(progressive, "stage2_checkpoint_counts", lambda path: before if path.name == "parent" else after)
    result = progressive.verify_decision(tmp_path, plan, {}, stage, candidate, {"passed": True})
    assert result["passed"] is passed
    assert result["stage2_scope_ok"] is (before is not None)
    if before is not None:
        assert (result["stage2_net"], result["stage2_mask_net"]) == (before[0] - after[0], after[1] - before[1])


@pytest.mark.parametrize(("stage3", "wider_crop", "widen"),
                         [(False, False, False), (True, False, False), (True, True, False), (True, True, True)])
def test_protected_continuation_keeps_its_schedule_and_scope(progressive, tmp_path, monkeypatch, stage3, wider_crop, widen):
    prior = progressive.Stage(start=1122000, cuts=1 if stage3 else 4, target=18022 if stage3 else 28512, lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    policy = {"pruning_config": str(progressive.PROTECTED_PRUNING_CONFIG),
              "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS)}
    proof = {**policy, "work": "progressive_v3", "registration_sha256": progressive.recipe_digest(request),
             "stage": asdict(prior), "attempt": 0, "quality_streak": 2, "training_seed": 0,
             "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12, "four_cut_tail": True}
    if stage3:
        proof["stage3_only"] = True
        policy.update(stage3_only=True, pruning_config=str(progressive.STAGE3_PRUNING_CONFIG))
    if wider_crop:
        proof["training_crop_scale"] = policy["training_crop_scale"] = [.5, 1.]
    parent = tmp_path / "accepted/ckpt/step_01123750"
    state = {"cycle": 415, "step": 1123750, "accepted_at": time.time() - 10, "checkpoint": str(parent),
             "live_weights": 114765539, "deadline_policy": {"progressive": proof}}
    if widen:
        state["reason"] = "progressive_paired_holdout"
        monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _root: SimpleNamespace(free=2 * progressive.WIDENED_MIN_FREE))
    row = {"step": state["step"], "t": state["accepted_at"] - 30, "top1": .836, "loss": .631,
           "evaluator": "deterministic_eager"}
    state["holdout"] = row
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: row)
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=time.time() + 10000, remaining_seconds=10000, checkpoint=lambda: 10000)
    work = tmp_path / "cycle_416/progressive_v3"
    work.mkdir(parents=True)

    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert stage.cuts == (2 if widen else prior.cuts) and stage.start == state["step"]
    reserve = progressive.reserve_stage(stage, plan, False)
    assert reserve.cuts == prior.cuts
    if widen:
        assert stage.target == reserve.target == prior.target
        assert stage.cut_steps == [stage.start, stage.start + 132] and stage.return_steps == [stage.start + 69, stage.start + 201]
        assert stage.fixed == reserve.fixed and stage.window == reserve.window
        assert plan["shared_reserve_calibration"] is True and "joint_reserve_calibration" not in plan
        assert progressive.comparison_control_key(plan, stage, stage.end) == progressive.comparison_control_key(plan, reserve, reserve.end)
    assert progressive.protected_pruning_policy(plan) == policy
    assert plan["retire_expired_collector"] is True
    assert plan["control_strict_window_only"] is True
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    if wider_crop:
        ordinary = {key: value for key, value in plan.items() if key != "training_crop_scale"}
        assert progressive.comparison_control_key(plan, stage, stage.end) != progressive.comparison_control_key(
            ordinary, stage, stage.end,
        )
        assert progressive.training_options(stage, plan, cut=None)["training_crop_scale"] == [.5, 1.]
        for moving in (False, True):
            assert progressive.arm_inputs(plan, stage, "arm", moving=moving)["aug.scale"] == [.5, 1.]
    if stage3:
        assert progressive.arm_inputs(plan, stage, "candidate", moving=True)["prune.layer_prefix"] == "blocks.3."

        def verify_arm(_root, _plan, _stage, receipt, *, moving):
            return {row["step"]: row for row in receipt["window"]}, dict.fromkeys(("seed", "data", "aug", "model", "optim"))

        def measure(_root, _work, _plan, recipe, _compute, label, **_kwargs):
            rows = [{**row, "step": step} for step in recipe.window]
            return {"passed": True, "window": rows, "endpoint": recipe.end,
                    "checkpoint": str(tmp_path / label / "ckpt" / f"step_{recipe.end:08d}")}

        monkeypatch.setattr(progressive, "calibration", lambda *_a, **_kw: {"pack": "signed.pt"})
        monkeypatch.setattr(progressive, "measure_arm", measure)
        monkeypatch.setattr(progressive, "verify_arm", verify_arm)
        monkeypatch.setattr(progressive, "verify_control_anchor", lambda *_: stage.end)
        monkeypatch.setattr(progressive, "verify_dose", lambda *_: (stage.nominal_net, stage.nominal_net))
        monkeypatch.setattr(progressive, "committed_before", lambda *_a, **_kw: True)
        result = progressive.run_attempt(tmp_path, work, plan, state, stage, compute, 0)
        accepted = {**policy, "work": plan["work"], "stage": asdict(stage), "attempt": 0, "four_cut_tail": True,
                    "training_seed": plan["training_seed"], "max_layer_cut_fraction": plan["max_layer_cut_fraction"],
                    "live_stage2_cut_fraction": plan["live_stage2_cut_fraction"],
                    "registration_sha256": plan["registration_sha256"],
                    "quality_streak": progressive.quality_streak(plan, state, result, 0),
                    "decision_sha256": progressive.recipe_digest(result)}
        pending = {"deadline_policy": {"progressive": accepted}, "checkpoint": result["candidate"]["checkpoint"],
                   "step": stage.end, "net_removed": result["net"], "live_weights": state["live_weights"] - result["net"]}
        assert progressive.verify_pending(work.parent, state, pending, compute.deadline)
        if widen:
            assert accepted["quality_streak"] == 0
            monkeypatch.setitem(proof, "quality_streak", 1)
            with pytest.raises(ValueError, match="qualified predecessor"):
                progressive.verify_pending(work.parent, state, pending, compute.deadline)
            monkeypatch.setitem(proof, "quality_streak", 2)
            monkeypatch.setitem(proof, "cut_ceiling", 2)
            assert progressive.stage3_width_challenger(state) is None
            monkeypatch.delitem(proof, "cut_ceiling")
        accepted.pop("stage3_only")
        with pytest.raises(ValueError, match="pruning exclusions|different protected cut schedule"):
            progressive.verify_pending(work.parent, state, pending, compute.deadline)
    legacy = {key: value for key, value in plan.items() if key not in ("retire_expired_collector", "control_strict_window_only")}
    progressive.record(work / "progressive_plan.json", legacy)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (legacy, stage)
    progressive.record(work / "progressive_plan.json", {**plan, "exclude_groups": ["stem"]})
    with pytest.raises(ValueError, match="registered progressive stage changed|pruning exclusions"):
        progressive.registered_plan(tmp_path, work, state, settings, compute)


def test_protected_cleanup_keeps_the_latest_rollback_and_paired_control(progressive, tmp_path):
    previous, current, matched, rejected, reserve, old_control = (
        tmp_path / run / "ckpt" / "step_01125000" for run in (
            "fast_c415_progressive_v3_candidate_0", "fast_c416_progressive_v3_candidate_0",
            "fast_c416_progressive_v3_control_abcd", "fast_c416_progressive_v3_near_miss_protected_low_lr_candidate",
            "fast_c416_progressive_v3_candidate_1", "fast_c415_progressive_v3_control_efgh",
        )
    )
    for path in (previous, current, matched, rejected, reserve, old_control):
        path.mkdir(parents=True)
    policy = {"work": "progressive_v3", "pruning_config": str(progressive.PROTECTED_PRUNING_CONFIG),
              "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS), "control_checkpoint": str(matched),
              "comparison_inputs": [str(reserve), str(rejected)]}
    accepted = {"cycle": 416, "checkpoint": str(current), "previous_checkpoint": str(previous),
                "deadline_policy": {"progressive": policy}}
    progressive.cleanup_progressive(tmp_path, accepted, None)
    assert previous.is_dir() and current.is_dir() and matched.is_dir() and reserve.is_dir() and rejected.is_dir()
    assert not old_control.parent.exists()


def test_signed_repair_control_matches_the_effective_schedule(progressive):
    signed = importlib.import_module("pruning_progressive_signed_repair")
    start = 1_124_500
    train = {"fixed_recovery_average_start": start, "deterministic_recovery_holdout": True,
             "recovery_weight_average_every": 250, "eval_every": 250}
    optim = {"lr": 1.9e-6, "warmup_steps": 500, "schedule": "constant", "min_lr_ratio": .01}
    candidate = {"seed": 1, "data": {}, "aug": {"scale": [.5, 1.]}, "model": {}, "optim": optim, "train": train}
    control = {**candidate,
               "optim": {**optim, "schedule": "linear_tail_recovery", "min_lr_ratio": 1.,
                         "recovery_start_step": start - 500, "recovery_decay_steps": 1250},
               "train": {**train, "fixed_recovery_average_start": start - 500, "staged_endpoint": start + 250}}
    signed.verify_matched_schedules(candidate, control, start, start + 750)
    for different in ({**control, "seed": 0}, {**control, "optim": {**control["optim"], "min_lr_ratio": .99}}):
        with pytest.raises(ValueError, match="different optimizer or data settings"):
            signed.verify_matched_schedules(candidate, different, start, start + 750)
    control["train"]["fixed_recovery_average_start"] -= 250
    with pytest.raises(ValueError, match="different averaging or update cadences"):
        signed.verify_matched_schedules(candidate, control, start, start + 750)


def test_signed_repair_continuation_uses_the_retained_net(progressive):
    prior = progressive.Stage(start=1123750, cuts=1, target=36044)
    proof = {"stage": asdict(prior), "stage3_only": True, "signed_repair_net": 21447}
    stage = progressive.next_stage(proof, 1125250, version=3, grow_dose=True)
    assert stage.start == 1125250 and stage.cuts == prior.cuts
    assert stage.nominal_net == 21447 and stage.target < prior.target
    with pytest.raises(ValueError, match="lacks its verified effective dose"):
        progressive.next_stage({**proof, "signed_repair_net": prior.nominal_net}, 1125250, version=3)
    with pytest.raises(ValueError, match="requires its recorded paired recovery"):
        progressive.verify_pending(Path("cycle_416"), {}, {"deadline_policy": {"progressive": proof}}, None)


def test_repeated_frozen_mask_comparison_rechecks_an_edited_file(progressive, tmp_path, monkeypatch):
    import torch

    pilot = importlib.import_module("pruning_pilot")
    parent, control = tmp_path / "parent", tmp_path / "control"
    mask = torch.tensor([True, False])
    for path in (parent, control):
        path.mkdir()
        torch.save({"masks": [mask]}, path / "halt.pt")
    read = pilot.checkpoint_masks
    reads = []

    def count_reads(path):
        reads.append(path)
        return read(path)

    monkeypatch.setattr(pilot, "checkpoint_masks", count_reads)
    assert pilot.same_checkpoint_masks(parent, control)
    assert pilot.same_checkpoint_masks(parent, control)
    assert reads == [parent, control]
    changed = control / "halt.pt"
    saved = changed.stat()
    torch.save({"masks": [~mask]}, changed)
    os.utime(changed, ns=(saved.st_atime_ns, saved.st_mtime_ns))
    assert (changed.stat().st_ino, changed.stat().st_size, changed.stat().st_mtime_ns) == (
        saved.st_ino, saved.st_size, saved.st_mtime_ns)
    assert not pilot.same_checkpoint_masks(parent, control)
    assert reads == [parent, control, parent, control]


def test_rejected_dose_cache_reopens_changed_checkpoint_inputs(progressive, tmp_path):
    worker = importlib.import_module("pruning_progressive_dose")
    parent = tmp_path / "accepted"
    tip = tmp_path / "rejected" / "ckpt" / "step_01099750"
    plan = {"parent": str(parent), "total": 295889472}
    state = {"live_weights": 115502865}
    stage = progressive.Stage(start=1098500, cuts=8, target=12672)
    endpoint = stage.window[0]
    paths = worker.dose_files(tip, parent)
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"before")
    calls = []

    def verify(*args, endpoint):
        assert args == (plan, state, stage, tip) and endpoint == stage.window[0]
        calls.append(endpoint)
        return (70960, 70960) if len(calls) == 1 else (70960, 70958)

    def verify_saved():
        return worker.verify_rejected_dose(verify, plan, state, stage, tip, endpoint=endpoint)

    assert verify_saved() == verify_saved() == (70960, 70960)
    assert calls == [endpoint]
    metrics = paths[-1]
    previous = metrics.stat()
    metrics.write_bytes(b"edited")
    os.utime(metrics, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    assert verify_saved() == (70960, 70958)
    assert calls == [endpoint, endpoint]


def test_terminal_absolute_rejection_reuses_its_verified_physical_dose(progressive, tmp_path, monkeypatch):
    worker = importlib.import_module("pruning_progressive_dose")
    stage = progressive.Stage(start=1101500, cuts=4, target=25344, lr=1.9e-6, floor_lr=1.9e-6)
    parent = tmp_path / "accepted"
    tip = tmp_path / "candidate" / "ckpt" / f"step_{stage.end:08d}"
    files = worker.dose_files(tip, parent)
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"complete")
    plan = {"work": "progressive_v3", "parent": str(parent), "candidate_first": True, "total": 295889472}
    state = {"live_weights": 115431901}
    moved = {"passed": False, "checkpoint": str(tip)}
    scans = []

    def scan(plan, state, recipe, path, *, endpoint):
        assert recipe == stage and path == tip and endpoint == stage.end
        scans.append(endpoint)
        return stage.nominal_net, stage.nominal_net

    monkeypatch.setattr(progressive, "verify_arm", lambda *a, **k: ({}, None))
    monkeypatch.setattr(progressive, "verify_dose", scan)
    original = progressive.verify_decision(tmp_path, plan, state, stage, moved, progressive.SKIPPED_CONTROL)
    assert not original["passed"] and original["net"] == stage.nominal_net
    assert progressive.verify_decision(tmp_path, plan, state, stage, moved, progressive.SKIPPED_CONTROL) == original
    assert scans == [stage.end]
    files[0].write_bytes(b"changed")
    assert progressive.verify_decision(tmp_path, plan, state, stage, moved, progressive.SKIPPED_CONTROL) == original
    assert scans == [stage.end, stage.end]


def test_absolute_rejections_use_only_two_moving_arms_across_restarts(progressive, tmp_path, monkeypatch):
    stage = progressive.Stage(start=1062500, cuts=15, target=25344)
    plan = {"candidate_first": True, "work": "progressive_v2"}
    settings = {"progressive_pruning": {"version": 2}}
    monkeypatch.setattr(progressive, "registered_plan", lambda *args: (plan, stage))
    calls = []

    def measure(root, work, plan, recipe, compute, label, *, cut=None):
        calls.append((label, recipe, cut))
        return {"passed": False, "reason": "Reached the absolute ceiling"}

    monkeypatch.setattr(progressive, "calibration", lambda *args: {"pack": "signed.pt"})
    monkeypatch.setattr(progressive, "measure_arm", measure)
    for _ in range(2):
        with pytest.raises(progressive.QualityStop, match="v2 exhausted"):
            progressive.run_cycle(tmp_path, tmp_path, {}, settings, None)

    reserve = progressive.retry_stage(stage, False, candidate_first=True)
    assert reserve.target == 12672 and reserve.control_key == stage.control_key
    assert calls == [("candidate_0", stage, {"pack": "signed.pt"}), ("candidate_1", reserve, {"pack": "signed.pt"})]
    work = tmp_path / "progressive_v2"
    assert not list(work.glob("progressive_control_*.json"))
    assert progressive.read(work / "progressive_attempt_0.json")["control"] == progressive.SKIPPED_CONTROL
    assert progressive.read(work / "progressive_attempt_1.json")["stage"] == asdict(reserve)
    assert not (tmp_path / "accepted.json").exists()


def test_failed_pair_with_weak_control_retries_smaller_without_switching_lr(progressive, tmp_path, monkeypatch):
    stage = progressive.Stage(start=1062500, cuts=15, target=25344)
    plan = {"candidate_first": True, "work": "progressive_v2"}
    monkeypatch.setattr(progressive, "registered_plan", lambda *args: (plan, stage))
    attempts = []

    def rejected(root, work, plan, state, recipe, compute, attempt, *, control_first=False):
        attempts.append((attempt, recipe, control_first))
        return {"passed": False, "candidate": {"passed": True}, "control": {"passed": False}}

    monkeypatch.setattr(progressive, "run_attempt", rejected)
    with pytest.raises(progressive.QualityStop, match="v2 exhausted"):
        progressive.run_cycle(tmp_path, tmp_path, {}, {"progressive_pruning": {"version": 2}}, None)
    assert attempts == [(0, stage, False), (1, progressive.Stage(start=stage.start, cuts=15, target=12672), False)]


@pytest.fixture
def warm_reserve_history(progressive, tmp_path):
    deadline = time.time() + 6000
    previous = progressive.Stage(start=1073000, cuts=15, target=12672)
    parent = str(tmp_path / "accepted_c398")
    a = {"cycle": 398, "checkpoint": parent, "step": previous.end, "accepted_at": time.time() - 1500,
         "deadline_policy": {"progressive": {"stage": asdict(previous)}}}
    earlier = tmp_path / "cycle_398"
    earlier.mkdir()
    progressive.record(earlier / "accepted.json", a)
    progressive.record(earlier / progressive.COMMIT, {"at": a["accepted_at"] + 1, "receipt_sha256": progressive.recipe_digest(a)})
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398, "initial_checkpoint": parent}
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    primary = progressive.Stage(start=1077500, cuts=15, target=12672)
    origin = {"work": "progressive_v3", "cycle": 399, "headroom_sha256": "warm", "parent": parent,
              "source": str(tmp_path / "warm"), "registration_sha256": progressive.recipe_digest(request),
              "candidate_first": True, "deadline": deadline, "stage": asdict(primary), "min_top1": .835, "max_loss": .69}
    work = tmp_path / "cycle_399/progressive_v3"
    recovery = {"start": primary.window[0], "end": primary.window[0] + 750}
    (work / "near_miss").mkdir(parents=True)
    progressive.record(work / "progressive_plan.json", origin)
    progressive.record(work / "near_miss/plan.json", recovery)
    run = progressive.arm_name(tmp_path, origin, "candidate_0", moving=True)
    candidate = {"run": run, "passed": False, "infeasible_at": primary.window[0],
                 "plan_sha256": progressive.recipe_digest(origin), "stage": asdict(primary)}
    progressive.record(work / "progressive_candidate_0.json", candidate)
    progressive.record(work / "progressive_attempt_0.json", {"plan_sha256": progressive.recipe_digest(origin),
                       "stage": asdict(primary), "passed": False, "candidate": candidate, "control": progressive.SKIPPED_CONTROL})
    (tmp_path / run).mkdir()
    (tmp_path / run / "metrics.jsonl").write_text(json.dumps({"step": primary.window[0], "kind": "holdout",
                                                             "top1": .8346, "loss": .6285, "evaluator": "deterministic_eager"}) + "\n")
    accepted_reserve = progressive.reserve_stage(primary, origin, False)
    state = {"cycle": 399, "checkpoint": str(tmp_path / "accepted_c399"), "previous_checkpoint": parent,
             "reason": "progressive_fixed_mask_tail", "step": recovery["end"], "accepted_at": time.time() - 10,
             "deadline_policy": {"progressive": {"stage": asdict(accepted_reserve), "attempt": 1, "work": "progressive_v3",
              "rescue_sha256": progressive.recipe_digest(recovery), "registration_sha256": progressive.recipe_digest(request),
              "dose_ceiling": 14256}}}
    progressive.record(work.parent / "accepted.json", state)
    progressive.record(work.parent / progressive.COMMIT, {"at": state["accepted_at"] + 1,
                       "receipt_sha256": progressive.recipe_digest(state)})
    return state, settings, SimpleNamespace(deadline=deadline, remaining_seconds=6000, checkpoint=lambda: 6000)


def test_warm_reserve_acceptance_can_retry_the_proven_dose_at_a_lower_rate(progressive, tmp_path, warm_reserve_history):
    state, settings, compute = warm_reserve_history
    after = tmp_path / "cycle_400/progressive_v3"
    after.mkdir(parents=True)
    assert progressive.lower_rate_dose_retrial(
        tmp_path, {**state, "reason": "progressive_paired_holdout"}, compute.deadline,
    ) is None
    plan, stage = progressive.registered_plan(tmp_path, after, state, settings, compute)
    assert (stage.start, stage.cuts, stage.target, stage.lr, stage.floor_lr) == (state["step"], 15, 12672, 3.75e-6, 1.9e-6)
    retry = progressive.reserve_stage(stage, plan, False)
    assert retry == progressive.Stage(start=state["step"], cuts=15, target=6336)
    assert retry.control_key != stage.control_key and plan["joint_reserve_calibration"] is True
    assert plan["source"] == state["checkpoint"] and progressive.registered_plan(tmp_path, after, state, settings, compute) == (plan, stage)
    tampered = {**plan, "incumbent_lr": 6e-6}
    progressive.record(after / "progressive_plan.json", tampered)
    with pytest.raises(ValueError, match="learning rate"):
        progressive.verify_pending(after.parent, state, {"deadline_policy": {"progressive": {"work": "progressive_v3"}}}, None)


@pytest.mark.parametrize("growth_streak", [0, 1])
def test_recovered_historical_reserve_persists_without_forcing_an_extra_repeat(
    progressive, tmp_path, monkeypatch, warm_reserve_history, growth_streak,
):
    anchor, settings, compute = warm_reserve_history
    primary, recovered = progressive.lower_rate_dose_retrial(tmp_path, anchor, compute.deadline)
    registration = progressive.recipe_digest(settings["progressive_pruning"])

    def accept(cycle, previous, stage, *, plan=None, streak=0):
        work = tmp_path / f"cycle_{cycle}"
        work.mkdir(exist_ok=True)
        checkpoint = str(tmp_path / f"accepted_c{cycle}")
        proof = {"stage": asdict(stage), "attempt": 0, "work": "progressive_v3", "registration_sha256": registration,
                 "quality_streak": streak, "dose_ceiling": 14256}
        receipt = {"cycle": cycle, "checkpoint": checkpoint, "previous_checkpoint": previous["checkpoint"],
                   "step": stage.end, "accepted_at": previous["accepted_at"] + 2, "reason": "progressive_paired_holdout",
                   "net_removed": stage.nominal_net, "deadline_policy": {"progressive": proof}}
        if plan is not None:
            decision = {"plan_sha256": progressive.recipe_digest(plan), "stage": asdict(stage), "passed": True,
                        "candidate": {"checkpoint": checkpoint}, "net": stage.nominal_net}
            proof["decision_sha256"] = progressive.recipe_digest(decision)
            progressive.record(work / "progressive_v3/progressive_attempt_0.json", decision)
        progressive.record(work / "accepted.json", receipt)
        progressive.record(work / progressive.COMMIT, {"at": receipt["accepted_at"] + 1,
                           "receipt_sha256": progressive.recipe_digest(receipt)})
        return receipt

    c400 = accept(400, anchor, primary)
    c401 = accept(401, c400, replace(primary, start=c400["step"]))
    legacy = tmp_path / "already_frozen"
    legacy.mkdir()
    lookup = progressive.historical_dose_reserve
    with monkeypatch.context() as changes:
        changes.setattr(progressive, "historical_dose_reserve", lambda *args, **kwargs: lookup(*args))
        frozen, _ = progressive.registered_plan(tmp_path, legacy, c401, settings, compute)
    assert "incumbent_from_cycle" not in frozen and "incumbent_lr" not in frozen
    assert progressive.registered_plan(tmp_path, legacy, c401, settings, compute)[0] == frozen

    work = tmp_path / "cycle_402/progressive_v3"
    work.mkdir(parents=True)
    plan, stage = progressive.registered_plan(tmp_path, work, c401, settings, compute)
    assert plan["incumbent_from_cycle"] == 399 and plan["incumbent_lr"] == recovered.lr
    reserve = progressive.reserve_stage(stage, plan, False)
    assert reserve == replace(recovered, start=stage.start) and reserve.control_key != stage.control_key
    assert plan["joint_reserve_calibration"] is True
    assert progressive.registered_plan(tmp_path, work, c401, settings, compute) == (plan, stage)
    read_receipt = progressive.read

    def temporarily_unavailable(path):
        if path == tmp_path / "cycle_399/progressive_v3/near_miss/plan.json":
            raise OSError(errno.ENODATA, "Windows checkpoint drive is temporarily unavailable")
        return read_receipt(path)

    with monkeypatch.context() as changes:
        changes.setattr(progressive, "read", temporarily_unavailable)
        with pytest.raises(OSError) as exc:
            progressive.registered_plan(tmp_path, work, c401, settings, compute)
        assert exc.value.errno == errno.ENODATA
    minimal = {"deadline_policy": {"progressive": {"work": "progressive_v3", "attempt": 2}}}
    with pytest.raises(ValueError, match="unregistered attempt"):
        progressive.verify_pending(work.parent, c401, minimal, None)
    progressive.record(work / "progressive_plan.json", {**plan, "incumbent_from_cycle": 400})
    with pytest.raises(ValueError, match="carried dose"):
        progressive.verify_pending(work.parent, c401, minimal, None)
    progressive.record(work / "progressive_plan.json", plan)

    c402 = accept(402, c401, stage, plan=plan, streak=growth_streak)
    following = tmp_path / "cycle_403/progressive_v3"
    following.mkdir(parents=True)
    next_plan, next_stage = progressive.registered_plan(tmp_path, following, c402, settings, compute)
    assert "previous_comparison_sha256" not in next_plan
    if growth_streak:
        assert next_stage.target == 13464 and next_plan["incumbent_target"] == stage.target
        assert "incumbent_lr" not in next_plan and "incumbent_from_cycle" not in next_plan
    else:
        assert next_stage == replace(stage, start=c402["step"])
        assert next_plan["incumbent_from_cycle"] == 399 and next_plan["incumbent_lr"] == recovered.lr


@pytest.mark.parametrize("lower_rate_trial", [False, True])
def test_direct_acceptance_follows_through_on_its_qualified_dose(progressive, tmp_path, lower_rate_trial):
    deadline = time.time() + 10000
    cycle = 400 if lower_rate_trial else 397
    version = 3 if lower_rate_trial else 2
    namespace = progressive.PROGRESSIVE_WORK[version]
    request = {"version": version, "candidate_first": True, "initial_cycle": 395}
    registration = progressive.recipe_digest(request)
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    prior = progressive.Stage(start=1070000, cuts=15, target=6336 if lower_rate_trial else 12672)
    opening = progressive.Stage(start=prior.end, cuts=15, target=12672 if lower_rate_trial else 14256,
                                lr=3.75e-6 if lower_rate_trial else 7.5e-6)
    parent, winner = str(tmp_path / "parent"), str(tmp_path / "winner")
    previous = {"cycle": cycle - 1, "checkpoint": parent, "step": prior.end, "accepted_at": time.time() - 6000,
                "deadline_policy": {"progressive": {"stage": asdict(prior), "registration_sha256": registration}}}
    origin = {"work": namespace, "cycle": cycle, "parent": parent, "source": parent, "registration_sha256": registration,
              "candidate_first": True, "deadline": deadline, "stage": asdict(opening), "incumbent_target": prior.target}
    if lower_rate_trial:
        origin["incumbent_lr"] = prior.lr
    decision = {"plan_sha256": progressive.recipe_digest(origin), "stage": asdict(opening), "passed": True,
                "candidate": {"checkpoint": winner}, "net": opening.nominal_net}
    state = {"cycle": cycle, "checkpoint": winner, "previous_checkpoint": parent, "step": opening.end,
             "accepted_at": time.time() - 1200, "reason": "progressive_paired_holdout", "net_removed": opening.nominal_net,
             "deadline_policy": {"progressive": {"stage": asdict(opening), "attempt": 0, "work": namespace,
              "registration_sha256": registration, "decision_sha256": progressive.recipe_digest(decision),
              "quality_streak": int(lower_rate_trial)}}}
    for row in (previous, state):
        workspace = tmp_path / f"cycle_{row['cycle']:03d}"
        workspace.mkdir()
        progressive.record(workspace / "accepted.json", row)
        progressive.record(workspace / progressive.COMMIT, {"at": row["accepted_at"] + 1,
                           "receipt_sha256": progressive.recipe_digest(row)})
    work = tmp_path / f"cycle_{cycle:03d}" / namespace
    work.mkdir()
    progressive.record(work / "progressive_plan.json", origin)
    progressive.record(work / "progressive_attempt_0.json", decision)
    followup = tmp_path / f"cycle_{cycle + 1:03d}" / namespace
    followup.mkdir(parents=True)
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=10000, checkpoint=lambda: 10000)
    plan, stage = progressive.registered_plan(tmp_path, followup, state, settings, compute)
    assert (stage.start, stage.cuts, stage.target, stage.lr) == (state["step"], 15, 12672, opening.lr)
    assert plan["source"] == winner and plan["previous_comparison_sha256"] == progressive.recipe_digest(state)
    if lower_rate_trial:
        retry = progressive.reserve_stage(stage, plan, False)
        assert retry.target == prior.target and retry.lr == prior.lr and retry.control_key != stage.control_key
        assert plan["joint_reserve_calibration"] is True
    else:
        assert "incumbent_target" not in plan
    assert progressive.registered_plan(tmp_path, followup, state, settings, compute) == (plan, stage)
    progressive.record(followup / "progressive_plan.json", {**plan, "previous_comparison_sha256": "unwitnessed"})
    with pytest.raises(ValueError, match="witnessed comparison"):
        progressive.verify_pending(followup.parent, state, {"deadline_policy": {"progressive": {"work": namespace}}}, None)


@pytest.mark.parametrize("cuts,offset,rejected,seed,accumulation,feasible_window", [
    (4, 0, False, None, None, False), (4, 250, False, None, None, False), (4, 500, False, None, None, False),
    (4, 0, True, None, None, False), (4, 500, True, None, None, False), (8, 250, False, None, None, False),
    (4, 250, False, 1, None, False), (4, 250, False, None, 2, False),
    (8, 500, False, 0, None, True), (8, 250, True, 0, None, True),
])
def test_continuous_compact_matches_oneshot_control_at_saved_endpoint(
    progressive, tmp_path, monkeypatch, cuts, offset, rejected, seed, accumulation, feasible_window,
):
    campaign = importlib.import_module("pruning_campaign")
    fast = importlib.import_module("fast_pruning")
    config_io = importlib.import_module("sparsify.train.config")
    recover = importlib.import_module("sparsify.train.recovery")
    stage = progressive.Stage(start=1103250, cuts=cuts, target=12672, lr=1.9e-6, floor_lr=1.9e-6)
    endpoint = stage.end + offset
    limit = stage.end + 500
    cycle = tmp_path / "cycle_407"
    work = cycle / "progressive_v3"
    work.mkdir(parents=True)
    source = str(tmp_path / "accepted")
    plan = {"work": "progressive_v3", "cycle": 407, "parent": source, "source": source,
            "registration_sha256": "continuous", "stage": asdict(stage), "candidate_first": True,
            "continuous_compact_recovery": True, "stop_infeasible": True, "decision_holdout_only": True,
            "checkpoint_every": stage.end - stage.start, "min_top1": .835, "max_loss": .69, "deadline": time.time() + 10000,
            "total": 295889472}
    if feasible_window:
        plan["continue_feasible_window"] = True
    if seed is not None:
        plan["training_seed"] = seed
    if accumulation is not None:
        plan["grad_accum_steps"] = accumulation
    state = {"checkpoint": source, "step": stage.start, "live_weights": 115396421,
             "deadline_policy": {"progressive": {"work": "progressive_v3"}}}
    if cuts == 8:
        prior = replace(stage, cuts=4, start=stage.start - 1250)
        plan.update(compact_width_growth=True, incumbent_cuts=4, shared_reserve_calibration=True)
        state["deadline_policy"]["progressive"].update(stage=asdict(prior), registration_sha256="continuous",
                                                       attempt=0, quality_streak=2)
    launches = []

    def run_script(script, *args, timeout):
        assert script == "scripts/train.py" and timeout == 90
        config = config_io.to_dict(config_io.load(args[1], args[args.index("--set") + 1:]))
        if seed is not None:
            assert config["seed"] == seed
        config["init"]["ckpt"] = str(args[args.index("--init") + 1])
        moving = config["prune"]["enabled"]
        training = config["train"]
        assert training.get("grad_accum_steps") == accumulation
        assert training["steps"] == limit - stage.start and training["ckpt_every"] == limit - stage.start
        assert config["optim"]["recovery_decay_steps"] == limit - stage.fixed
        if moving:
            assert training.get("staged_endpoint") is None and training["recovery"]["min_steps"] == stage.end - stage.start
            assert training["recovery"].get("continue_feasible_window", False) is feasible_window
        else:
            assert training.get("staged_endpoint") == (endpoint if endpoint < limit else None)
            assert ("--stop-at-stage" in args) is (endpoint < limit)
        run = tmp_path / config["run"]
        checkpoint = run / "ckpt" / f"step_{endpoint:08d}"
        checkpoint.mkdir(parents=True)
        progressive.record(run / "config.json", config)
        for component in ("model", "optimizer", "scheduler", "collector", "halt"):
            (checkpoint / f"{component}.pt").touch()
        missed_step = endpoint if rejected else {0: None, 250: stage.window[0], 500: stage.window[1]}[offset]
        rows = {}
        writes = []
        for step in range(stage.start + 250, endpoint + 1, 250):
            top1 = .836 if not moving or step != missed_step else .8335 if rejected else .8347
            row = {"step": step, "kind": "holdout", "top1": top1, "loss": .625, "t": time.time()}
            if step >= stage.window[0]:
                row["evaluator"] = "deterministic_eager"
                writes.append({"step": step, "kind": "recovery_weight_average"})
            rows[step] = row
            writes.append(row)
        (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in writes))
        tracker = {}
        if moving:
            decision = progressive.progressive_gate(stage, plan).decision(rows, stage.start, endpoint, 250)
            assert decision["status"] != "continue" and (decision["status"] == "passed") is (not rejected)
            tracker[recover.RECOVERY_DECISION] = decision
            if not rejected:
                tracker[recover.COMPLETE_STEP] = endpoint
        progressive.record(checkpoint / "meta.json", {"step": endpoint, "tracker": tracker})
        (checkpoint.parent / "latest").write_text(checkpoint.name)
        launches.append(moving)

    monkeypatch.setattr(campaign, "RUNS", tmp_path)
    monkeypatch.setattr(campaign, "run_script", run_script)
    monkeypatch.setattr(fast, "run_link", lambda *a: None)
    monkeypatch.setattr(progressive, "calibration", lambda *a: {"pack": str(tmp_path / "pack.pt"), "sha256": "pack",
                                                               "method": "curvature", "risk_cap": progressive.RISK_CAP})
    monkeypatch.setattr(progressive, "verify_control_anchor", lambda root, state, path: int(path.name.removeprefix("step_")))
    monkeypatch.setattr(progressive, "verify_dose", lambda *a, **k: (stage.nominal_net, stage.nominal_net))
    monkeypatch.setattr(progressive, "timed_phase", lambda *a: lambda: 90)
    monkeypatch.setattr(progressive, "check_resources", lambda *a, **k: None)
    progressive.record(work / "progressive_plan.json", plan)
    result = progressive.run_attempt(tmp_path, work, plan, state, stage, None, 0)
    assert result["endpoint"] == endpoint and result["passed"] is (not rejected)
    assert launches == ([True] if rejected else [True, False])
    assert progressive.run_attempt(tmp_path, work, plan, state, stage, None, 0) == result
    if rejected:
        assert result["candidate"].get("infeasible_at") == (endpoint if endpoint < limit else None)
        assert result["control"] == progressive.SKIPPED_CONTROL
        headroom = importlib.import_module("pruning_progressive_headroom")
        headroom._rotated_rejection(tmp_path / result["candidate"]["run"], plan, stage, result["candidate"])
    else:
        assert result["net"] == stage.nominal_net and result["control"]["endpoint"] == endpoint
        assert [row["step"] for row in result["paired"]] == progressive.holdout_window(endpoint)
        control_key = progressive.control_key_at(stage, endpoint, training_seed=seed, grad_accum_steps=accumulation)
        assert (work / f"progressive_control_{control_key}.json").is_file()
        proof = {"work": "progressive_v3", "stage": asdict(stage), "attempt": 0, "registration_sha256": "continuous",
                 "decision_sha256": progressive.recipe_digest(result), "quality_streak": 2 if cuts == 8 else 1}
        if seed is not None:
            proof["training_seed"] = seed
        if accumulation is not None:
            proof["grad_accum_steps"] = accumulation
        pending = {"step": endpoint, "checkpoint": result["candidate"]["checkpoint"], "net_removed": result["net"],
                   "live_weights": state["live_weights"] - result["net"], "deadline_policy": {"progressive": proof}}
        monkeypatch.setattr(progressive, "committed_before", lambda *a, **k: True)
        assert progressive.verify_pending(cycle, state, pending, cutoff=plan["deadline"])
        if accumulation is not None:
            assert control_key != progressive.control_key_at(stage, endpoint, training_seed=seed)
            proof["grad_accum_steps"] = 1
            with pytest.raises(ValueError, match="different gradient accumulation count"):
                progressive.verify_pending(cycle, state, pending, cutoff=plan["deadline"])
            proof["grad_accum_steps"] = accumulation
        with pytest.raises(ValueError, match="disagrees with its paired decision"):
            progressive.verify_pending(cycle, state, {**pending, "step": endpoint - 250}, cutoff=plan["deadline"])
        if seed is not None:
            assert control_key != progressive.control_key_at(stage, endpoint)
            control_config = tmp_path / result["control"]["run"] / "config.json"
            progressive.record(control_config, {**progressive.read(control_config), "seed": seed + 1})
            with pytest.raises(campaign.TrainingInputsError, match="Training inputs differ for seed"):
                progressive.verify_pending(cycle, state, pending, cutoff=plan["deadline"])


@pytest.mark.parametrize("extension", [None, 0, 250, 500])
def test_compact_half_dose_acceptance_registers_one_witnessed_midpoint(progressive, tmp_path, extension):
    deadline = time.time() + 10000
    stage = progressive.Stage(start=1101500, cuts=4, target=25344, lr=1.9e-6, floor_lr=1.9e-6)
    parent, winner = str(tmp_path / "parent"), str(tmp_path / "winner")
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    registration = progressive.recipe_digest(request)
    original = {"work": "progressive_v3", "cycle": 406, "parent": parent, "source": parent,
                "registration_sha256": registration, "candidate_first": True, "deadline": deadline,
                "stage": asdict(stage), "min_top1": .835, "max_loss": .69, "live_stage2_cut_fraction": .18}
    if extension is not None:
        original["continuous_compact_recovery"] = True
    reserve = progressive.reserve_stage(stage, original, False)
    primary_end = progressive.recovery_ceiling(stage, original)
    reserve_end = reserve.end + (extension or 0)
    primary_window = progressive.holdout_window(primary_end)
    reserve_window = progressive.holdout_window(reserve_end)
    digest = progressive.recipe_digest(original)
    window = [{"step": step, "t": time.time() - 300, "evaluator": "deterministic_eager", "top1": top1, "loss": loss}
              for step, top1, loss in zip(primary_window, (.8351, .8357, .8335), (.6267, .6275, .6269), strict=True)]
    opening = {"passed": False, "control": progressive.SKIPPED_CONTROL, "stage": asdict(stage), "plan_sha256": digest,
               "net": stage.nominal_net, "mask_net": stage.nominal_net,
               "candidate": {"passed": False, "window": window, "checkpoint": str(tmp_path / "rejected")}}
    decision = {"passed": True, "plan_sha256": digest, "stage": asdict(reserve), "net": reserve.nominal_net,
                "candidate": {"checkpoint": winner, "passed": True},
                "paired": [{"step": step, "ce_gap": .001, "passed": True} for step in reserve_window]}
    if extension is not None:
        opening["endpoint"] = opening["candidate"]["endpoint"] = primary_end
        decision["endpoint"] = decision["candidate"]["endpoint"] = reserve_end
        decision["candidate"]["window"] = [{"step": step, "t": time.time() - 200, "evaluator": "deterministic_eager",
                                           "top1": .836, "loss": .626} for step in reserve_window]
        decision["control"] = {"endpoint": reserve_end}
        assert progressive.compact_bracket_digest(original, {**opening, "endpoint": stage.end}, decision) is None
        assert progressive.compact_bracket_digest(original, opening, {**decision, "control": {"endpoint": reserve_end - 250}}) is None
    witness = progressive.compact_bracket_digest(original, opening, decision)
    assert witness
    proof = {"stage": asdict(reserve), "work": "progressive_v3", "attempt": 1, "quality_streak": 0,
             "registration_sha256": registration, "decision_sha256": progressive.recipe_digest(decision),
             "live_stage2_cut_fraction": .18, "compact_bracket_sha256": witness}
    state = {"cycle": 406, "checkpoint": winner, "previous_checkpoint": parent, "step": reserve_end,
             "accepted_at": time.time() - 10, "reason": "progressive_paired_holdout", "net_removed": reserve.nominal_net,
             "deadline_policy": {"progressive": proof}}
    if extension is not None:
        state["holdout"] = decision["candidate"]["window"][-1]
    earlier = tmp_path / "cycle_406"
    work = earlier / "progressive_v3"
    work.mkdir(parents=True)
    progressive.record(earlier / "accepted.json", state)
    progressive.record(earlier / progressive.COMMIT, {"at": state["accepted_at"] + 1,
                       "receipt_sha256": progressive.recipe_digest(state)})
    progressive.record(work / "progressive_plan.json", original)
    progressive.record(work / "progressive_attempt_0.json", opening)
    progressive.record(work / "progressive_attempt_1.json", decision)

    following = tmp_path / "cycle_407/progressive_v3"
    following.mkdir(parents=True)
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=10000, checkpoint=lambda: 10000)
    plan, grown = progressive.registered_plan(tmp_path, following, state, settings, compute)
    assert grown == replace(reserve, start=reserve_end, target=19008)
    assert progressive.reserve_stage(grown, plan, False) == replace(reserve, start=reserve_end)
    assert plan["previous_comparison_sha256"] == progressive.recipe_digest(state) and plan["joint_reserve_calibration"] is True
    assert progressive.registered_plan(tmp_path, following, state, settings, compute) == (plan, grown)
    assert progressive.compact_bracket_digest({**original, "incumbent_target": reserve.target}, opening, decision) is None
    window[2]["top1"] = .8334
    progressive.record(work / "progressive_attempt_0.json", opening)
    assert progressive.accepted_dose_followup(tmp_path, state, deadline) is None
    pending = {"deadline_policy": {"progressive": {"work": "progressive_v3", "live_stage2_cut_fraction": .18}}}
    with pytest.raises(ValueError, match="witnessed comparison"):
        progressive.verify_pending(following.parent, state, pending, None)


def test_capped_half_dose_bracket_replays_a_rotated_moving_miss(progressive, tmp_path):
    now = time.time()
    deadline = now + 10000
    upper = progressive.Stage(start=1108500, cuts=15, target=12672, lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    policy = {"work": "progressive_v3", "registration_sha256": progressive.recipe_digest(request),
              "max_layer_cut_fraction": .12, "live_stage2_cut_fraction": .18, "training_seed": 0}
    parent, winner = str(tmp_path / "parent"), str(tmp_path / "winner")
    prior = {"cycle": 407, "step": upper.start, "accepted_at": now - 60, "checkpoint": parent,
             "live_weights": 115263371, "net_removed": upper.nominal_net,
             "reason": progressive.CAPPED_RECOVERY_ACCEPTANCE, "deadline_policy": {"progressive": {
                 **policy, "stage": asdict(replace(upper, start=1105000)), "cadence_tail_sha256": "a" * 64}}}
    original = {**policy, "cycle": 408, "parent": parent, "source": parent, "candidate_first": True,
                "stage": asdict(upper), "deadline": deadline, "min_top1": .835, "max_loss": .69,
                "total": 295889472, "stop_infeasible": True}
    reserve = progressive.reserve_stage(upper, original, False)
    digest = progressive.recipe_digest(original)
    run = tmp_path / progressive.arm_name(tmp_path, original, "candidate_0", moving=True)
    first = upper.window[0]
    raw_source = run / "ckpt" / f"step_{first:08d}"
    arm = {"passed": False, "infeasible_at": first, "checkpoint": str(raw_source),
           "stage": asdict(upper), "plan_sha256": digest, "run": run.name}
    opening = {"passed": False, "control": progressive.SKIPPED_CONTROL, "candidate": arm,
               "stage": asdict(upper), "plan_sha256": digest, "net": 0, "mask_net": 0, "paired": []}
    window = [{"step": step, "t": now + 300, "evaluator": "deterministic_eager", "top1": .8357, "loss": .63}
              for step in reserve.window]
    decision = {"passed": True, "plan_sha256": digest, "stage": asdict(reserve), "net": reserve.nominal_net,
                "candidate": {"checkpoint": winner, "passed": True, "window": window},
                "paired": [{"step": step, "ce_gap": .001, "top1_gap": 0., "passed": True} for step in reserve.window]}
    state = {"cycle": 408, "checkpoint": winner, "previous_checkpoint": parent, "step": reserve.end,
             "accepted_at": now + 400, "reason": "progressive_paired_holdout", "net_removed": reserve.nominal_net,
             "live_weights": prior["live_weights"] - reserve.nominal_net, "deadline_policy": {"progressive": {
                 **policy, "attempt": 1, "stage": asdict(reserve), "decision_sha256": progressive.recipe_digest(decision)}}}
    cycle = tmp_path / "cycle_408"
    work = cycle / policy["work"]
    recovery = work / "near_miss_primary"
    earlier = tmp_path / "cycle_407"
    for folder in (recovery, earlier, run):
        folder.mkdir(parents=True)
    for folder, row in ((earlier, prior), (cycle, state)):
        progressive.record(folder / "accepted.json", row)
        progressive.record(folder / progressive.COMMIT, {"at": row["accepted_at"] + 1,
                           "receipt_sha256": progressive.recipe_digest(row)})
    for filename, row in (("progressive_plan.json", original), ("progressive_candidate_0.json", arm),
                          ("progressive_attempt_0.json", opening), ("progressive_attempt_1.json", decision),
                          ("progressive_rejected_rotation.json", {"checkpoint": str(raw_source),
                           "result_sha256": progressive.recipe_digest(opening)})):
        progressive.record(work / filename, row)
    rescue = importlib.import_module("pruning_progressive_rescue")
    frozen = rescue.recovery_plan(tmp_path, original, upper, opening, raw_source, first, upper.nominal_net, 0, {})
    progressive.record(recovery / "plan.json", frozen)
    dose = run / f"rejected_dose_{first:08d}.json"
    progressive.record(dose, {"counts": [upper.nominal_net, upper.nominal_net]})
    progressive.record(run / "config.json", {"init": {"ckpt": parent}, "prune": {"enabled": True},
                       "defrost": {"enabled": True}, "optim": {"lr": upper.lr, "schedule": "linear_tail_recovery"},
                       "train": {"steps": upper.end - upper.start, "moving_recovery_average_start": upper.average_from,
                                 "deterministic_recovery_holdout": True}})
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (
        {"step": first, "kind": "recovery_weight_average"}, {"step": first, "kind": "holdout", "t": now + 100,
         "evaluator": "deterministic_eager", "top1": .8342, "loss": .6307})))
    following = tmp_path / "cycle_409/progressive_v3"
    following.mkdir(parents=True)
    settings = {"mode": "moving", "prunable_weights": original["total"], "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=10000, checkpoint=lambda: 10000)
    plan, grown = progressive.registered_plan(tmp_path, following, state, settings, compute)
    assert grown == replace(reserve, start=reserve.end, target=9504)
    assert plan["previous_comparison_sha256"] == progressive.recipe_digest(state) and plan["joint_reserve_calibration"] is True
    assert progressive.reserve_stage(grown, plan, False) == replace(reserve, start=reserve.end)
    assert progressive.registered_plan(tmp_path, following, state, settings, compute) == (plan, grown)
    assert progressive.dose_ceiling(plan, state, 1, {"candidate": {"passed": False}}) is None
    assert progressive.dose_ceiling(plan, state, 1, opening) == grown.target

    progressive.record(dose, {"counts": [upper.nominal_net, upper.nominal_net - 1]})
    assert progressive.accepted_dose_followup(tmp_path, state, deadline) is None
    pending = {"deadline_policy": {"progressive": {"work": policy["work"], "max_layer_cut_fraction": .12,
                                                   "live_stage2_cut_fraction": .18, "training_seed": 0,
                                                   "fixed_recovery_grad_accum_steps": plan["fixed_recovery_grad_accum_steps"]}}}
    with pytest.raises(ValueError, match="witnessed comparison"):
        progressive.verify_pending(following.parent, state, pending, cutoff=deadline)


@pytest.mark.parametrize(("prior_top1", "ceiling", "streak", "target", "cuts"), [
    (.8357, 9504, 0, 7128, 15), (.8354, 9504, 0, 6336, 15), (.8357, 7128, 0, 6732, 15),
    (.8357, 6800, 0, 6336, 15), (.8357, None, 0, 6336, 15), (.8361, 9504, 2, 6336, 30),
])
def test_repeated_capped_pairs_can_grow_without_a_new_large_dose_trial(
        progressive, tmp_path, monkeypatch, prior_top1, ceiling, streak, target, cuts):
    now = time.time()
    deadline = now + 10000
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    policy = {"work": "progressive_v3", "registration_sha256": progressive.recipe_digest(request),
              "max_layer_cut_fraction": .12, "live_stage2_cut_fraction": .18, "training_seed": 0}
    stage = progressive.Stage(start=1108500, cuts=15, target=6336, lr=1.9e-6)
    start = {"checkpoint": str(tmp_path / "c407"), "live_weights": 115263371}

    def commit_pair(cycle, parent, stage, top1, accepted_at, upper, quality_streak):
        path = tmp_path / f"cycle_{cycle:03d}"
        work = path / policy["work"]
        work.mkdir(parents=True)
        plan = {**policy, "cycle": cycle, "parent": parent["checkpoint"], "source": parent["checkpoint"],
                "stage": asdict(replace(stage, target=upper)),
                "deadline": deadline, "candidate_first": True, "min_top1": .835, "max_loss": .69, "total": 295889472}
        attempt = int(upper != stage.target)
        if attempt:
            plan["incumbent_target"] = stage.target
        window = [{"step": step, "t": accepted_at - 10, "evaluator": "deterministic_eager", "top1": top1, "loss": .63}
                  for step in stage.window]
        checkpoint = str(tmp_path / f"c{cycle}")
        result = {"passed": True, "plan_sha256": progressive.recipe_digest(plan), "stage": asdict(stage),
                  "net": stage.nominal_net, "mask_net": stage.nominal_net,
                  "candidate": {"checkpoint": checkpoint, "passed": True, "window": window},
                  "paired": [{"step": step, "ce_gap": .001, "top1_gap": 0., "passed": True} for step in stage.window]}
        pair_proof = {**policy, "attempt": attempt, "stage": asdict(stage), "dose_ceiling": ceiling,
                      "quality_streak": quality_streak,
                      "decision_sha256": progressive.recipe_digest(result)}
        state = {"cycle": cycle, "checkpoint": checkpoint, "previous_checkpoint": parent["checkpoint"], "step": stage.end,
                 "accepted_at": accepted_at, "reason": "progressive_paired_holdout", "net_removed": stage.nominal_net,
                 "holdout": window[-1], "live_weights": parent["live_weights"] - stage.nominal_net,
                 "deadline_policy": {"progressive": pair_proof}}
        progressive.record(work / "progressive_plan.json", plan)
        progressive.record(work / f"progressive_attempt_{attempt}.json", result)
        progressive.record(path / "accepted.json", state)
        progressive.record(path / progressive.COMMIT, {"at": accepted_at + 1, "receipt_sha256": progressive.recipe_digest(state)})
        return state

    prior = commit_pair(408, start, stage, prior_top1, now - 60, stage.target if streak else 12672, max(0, streak - 1))
    stage = replace(stage, start=stage.end)
    state = commit_pair(409, prior, stage, .8361 if streak else .8357, now - 10, stage.target if streak else 9504, streak)
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=10000, checkpoint=lambda: 10000)
    work = tmp_path / "cycle_410/progressive_v3"
    work.mkdir(parents=True)
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda *_: SimpleNamespace(free=100 * progressive.GIB))
    plan, grown = progressive.registered_plan(tmp_path, work, state, settings, compute)
    incumbent = replace(stage, start=stage.end)
    assert grown == replace(incumbent, target=target, cuts=cuts)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, grown)
    if target > incumbent.target:
        assert plan["previous_comparison_sha256"] == progressive.recipe_digest(state)
        assert progressive.reserve_stage(grown, plan, False) == incumbent
        assert progressive.accepted_dose_followup(tmp_path, state, deadline, quality=(.836, .69, 295889472)) is None
        late = tmp_path / "late_registration" / policy["work"]
        late.mkdir(parents=True)
        compute.remaining_seconds = 4500
        late_plan, late_stage = progressive.registered_plan(tmp_path, late, state, settings, compute)
        assert late_stage == incumbent and "previous_comparison_sha256" not in late_plan
        assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, grown)
        (tmp_path / "cycle_408" / progressive.COMMIT).unlink()
        assert progressive.accepted_dose_followup(tmp_path, state, deadline) is None
        pending = {"deadline_policy": {"progressive": policy}}
        with pytest.raises(ValueError, match="witnessed comparison"):
            progressive.verify_pending(work.parent, state, pending, cutoff=deadline)
    else:
        assert "previous_comparison_sha256" not in plan


@pytest.mark.parametrize(("invalid", "streak", "probe"), [
    (None, 0, None), (None, 1, None), ("prior_metrics", 0, None), ("upper_arm", 0, None), ("dose_ceiling", 0, None),
    (None, 0, "slow extension"), (None, 0, "fast extension"), (None, 0, "slow direct"),
])
def test_two_direct_compact_pairs_bracket_one_small_dose_probe(progressive, tmp_path, monkeypatch, invalid, streak, probe):
    compact = importlib.import_module("pruning_progressive_compact_dose")
    rescue = importlib.import_module("pruning_progressive_rescue")
    now = time.time()
    deadline = now + 10000
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    inputs = {"work": "progressive_v3", "registration_sha256": progressive.recipe_digest(request),
              "live_stage2_cut_fraction": .18, "min_top1": .835, "max_loss": .69, "total": 295889472}
    stage = progressive.Stage(start=1115500, cuts=4, target=23760, lr=1.9e-6)
    quality = inputs["min_top1"], inputs["max_loss"], inputs["total"]

    def commit(work, state):
        progressive.record(work / "accepted.json", state)
        progressive.record(work / progressive.COMMIT, {"at": state["accepted_at"] + 1,
                                                       "receipt_sha256": progressive.recipe_digest(state)})

    def pair(cycle, current, previous, endpoint, accepted_at, *, rejected=False, registered=None):
        folder = tmp_path / f"cycle_{cycle:03d}"
        work = folder / "progressive_v3"
        work.mkdir(parents=True, exist_ok=registered is not None)
        parent = previous["checkpoint"]
        plan = {**inputs, "cycle": cycle, "stage": asdict(current), "deadline": deadline, "source": parent,
                "parent": parent, "candidate_first": True}
        if not rejected:
            plan.update(four_cut_tail=True, continuous_compact_recovery=True, max_layer_cut_fraction=.12, training_seed=0)
        if registered is not None:
            plan = registered
        digest = progressive.recipe_digest(plan)

        def arm(label, top1, *, moving):
            name = progressive.arm_name(tmp_path, plan, label, moving=moving)
            run = tmp_path / name
            run.mkdir()
            window = [{"step": step, "kind": "holdout", "t": accepted_at - 10, "top1": top1,
                       "loss": .63, "evaluator": "deterministic_eager"} for step in progressive.holdout_window(endpoint)]
            (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in window))
            receipt = {"plan_sha256": digest, "run": name, "checkpoint": str(run / "ckpt" / f"step_{endpoint:08d}"),
                       "passed": top1 >= plan["min_top1"], "window": window,
                       "stage": asdict(current) if moving else label.removeprefix("control_")}
            if not rejected:
                receipt["endpoint"] = endpoint
            progressive.record(work / f"progressive_{label}.json", receipt)
            return receipt

        candidate = arm("candidate_0", .8335 if rejected else .8352, moving=True)
        reference_top1 = .8349 if streak and cycle == 411 else .8362
        control = progressive.SKIPPED_CONTROL if rejected else arm(
            f"control_{progressive.comparison_control_key(plan, current, endpoint)}", reference_top1, moving=False)
        paired = [] if rejected else [{"step": step, "ce_gap": 0., "top1_gap": .8352 - reference_top1, "passed": True}
                                     for step in progressive.holdout_window(endpoint)]
        result = {"plan_sha256": digest, "stage": asdict(current), "candidate": candidate, "control": control,
                  "paired": paired, "net": current.nominal_net, "mask_net": current.nominal_net, "passed": not rejected}
        if not rejected:
            result["endpoint"] = endpoint
        proof = {**inputs, "attempt": int(rejected), "stage": asdict(current), "quality_streak": streak if cycle == 411 else 0,
                 "four_cut_tail": not rejected, "max_layer_cut_fraction": .12, "decision_sha256": progressive.recipe_digest(result)}
        if "dose_pace_review_after" in plan:
            proof.update(dose_pace_review_after=plan["dose_pace_review_after"], quality_streak=2)
        if invalid == "dose_ceiling" and cycle == 411:
            proof["dose_ceiling"] = 24552
        state = {"cycle": cycle, "checkpoint": candidate["checkpoint"], "previous_checkpoint": parent, "step": endpoint,
                 "accepted_at": accepted_at, "reason": "progressive_fixed_mask_tail" if rejected else "progressive_paired_holdout",
                 "net_removed": current.nominal_net, "holdout": candidate["window"][-1],
                 "wall_start": previous.get("accepted_at", accepted_at - 45),
                 "live_weights": previous["live_weights"] - current.nominal_net, "deadline_policy": {"progressive": proof}}
        progressive.record(work / "progressive_plan.json", plan)
        progressive.record(work / "progressive_attempt_0.json", result)
        commit(folder, state)
        return state, work, candidate

    parent = {"checkpoint": str(tmp_path / "parent"), "live_weights": 115300000}
    prior, _, prior_arm = pair(410, stage, parent, stage.end if probe is not None else stage.end + 250, now - 60)
    stage = replace(stage, start=prior["step"])
    state, _, _ = pair(411, stage, prior, stage.end, now - 15)
    incumbent = replace(stage, start=stage.end)
    settings = {"mode": "moving", "prunable_weights": quality[2], "min_top1": quality[0], "max_loss": quality[1],
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=10000, checkpoint=lambda: 10000)
    frozen, fresh = tmp_path / "frozen", tmp_path / "cycle_412/progressive_v3"
    frozen.mkdir()
    fresh.mkdir(parents=True)
    old, old_stage = progressive.registered_plan(tmp_path, frozen, state, settings, compute)
    assert old_stage == (replace(incumbent, target=26730) if streak else incumbent)
    assert "four_cut_dose_probe" not in old
    upper = replace(stage, start=1101500, target=25344)
    _, old_work, _ = pair(406, upper, parent, upper.end, now - 180, rejected=True)
    if invalid == "prior_metrics":
        log = tmp_path / prior_arm["run"] / "metrics.jsonl"
        log.write_text(log.read_text().replace("0.8352", "0.8342"))
    if invalid == "upper_arm":
        (old_work / "progressive_candidate_0.json").unlink()

    plan, grown = progressive.registered_plan(tmp_path, fresh, state, settings, compute)
    assert progressive.registered_plan(tmp_path, frozen, state, settings, compute) == (old, old_stage)
    if invalid:
        assert grown == incumbent and "four_cut_dose_probe" not in plan
    else:
        assert grown == replace(incumbent, target=24552)
        assert progressive.reserve_stage(grown, plan, True) == incumbent
        assert plan["four_cut_dose_probe"] and plan["joint_reserve_calibration"]
        assert progressive.registered_plan(tmp_path, fresh, state, settings, compute) == (plan, grown)
        assert rescue.candidate_source(fresh, state, plan, grown, {}, 0) is None
        assert progressive.quality_streak(plan, state, {}, 0) == 0
        rejection = {"candidate": {"checkpoint": "measured", "passed": False}}
        assert progressive.dose_ceiling(plan, state, 1, rejection) == grown.target
        if probe is not None:
            end = grown.end if probe == "slow direct" else grown.end + 500
            finished = state["accepted_at"] + (45 if probe == "fast extension" else 70)
            accepted, _, _ = pair(412, grown, state, end, finished, registered=plan)
            next_work = tmp_path / "cycle_413/progressive_v3"
            next_work.mkdir(parents=True)
            fallback_plan, planned = progressive.registered_plan(tmp_path, next_work, accepted, settings, compute)
            assert fallback_plan["parent"] == accepted["checkpoint"]
            assert planned == replace(incumbent if probe == "slow extension" else grown, start=end)
            assert progressive.registered_plan(tmp_path, next_work, accepted, settings, compute) == (fallback_plan, planned)
            if probe == "slow extension":
                assert fallback_plan["slower_dose_probe_sha256"] == progressive.recipe_digest(accepted)
                review_after = accepted["cycle"] + 4
                assert fallback_plan["dose_pace_review_after"] == review_after
                held, held_plan, held_stage = accepted, fallback_plan, planned
                for cycle in range(accepted["cycle"] + 1, review_after + 1):
                    held, _, _ = pair(cycle, held_stage, held, held_stage.end, held["accepted_at"] + 40, registered=held_plan)
                    held_work = tmp_path / f"cycle_{cycle + 1:03d}/progressive_v3"
                    held_work.mkdir(parents=True)
                    held_plan, held_stage = progressive.registered_plan(tmp_path, held_work, held, settings, compute)
                    if cycle < review_after:
                        assert held_stage.target == incumbent.target and held_stage.cuts == incumbent.cuts
                        assert held_plan["dose_pace_review_after"] == review_after
                        assert "slower_dose_probe_sha256" not in held_plan
                        assert progressive.registered_plan(tmp_path, held_work, held, settings, compute) == (held_plan, held_stage)
                assert "dose_pace_review_after" not in held_plan
                legacy_work = tmp_path / "legacy-next"
                legacy_work.mkdir()
                with monkeypatch.context() as legacy:
                    legacy.setattr(compact, "slower_compact_probe_fallback", lambda *a, **k: None)
                    legacy_plan, legacy_stage = progressive.registered_plan(tmp_path, legacy_work, accepted, settings, compute)
                assert legacy_stage == replace(grown, start=end)
                assert progressive.registered_plan(tmp_path, legacy_work, accepted, settings, compute) == (legacy_plan, legacy_stage)
                progressive.record(next_work / "progressive_plan.json", {**fallback_plan, "slower_dose_probe_sha256": "wrong"})
                with pytest.raises(ValueError, match="stage changed"):
                    progressive.registered_plan(tmp_path, next_work, accepted, settings, compute)
                pending = {"deadline_policy": {"progressive": {"work": plan["work"], "four_cut_tail": True}}}
                with pytest.raises(ValueError, match="does not qualify its registered incumbent"):
                    progressive.verify_pending(next_work.parent, accepted, pending, cutoff=deadline)
            else:
                assert "slower_dose_probe_sha256" not in fallback_plan
        (tmp_path / "cycle_410" / progressive.COMMIT).unlink()
        assert compact.repeated_compact_dose_followup(tmp_path, state, deadline, quality=quality) is None
        pending = {"deadline_policy": {"progressive": {"work": plan["work"], "four_cut_tail": True}}}
        with pytest.raises(ValueError, match="four-cut dose probe differs"):
            progressive.verify_pending(fresh.parent, state, pending, cutoff=deadline)


@pytest.mark.parametrize(("ceiling", "remaining", "target"), [(None, 10000, 11088), (10000, 10000, 9999), (None, 4500, 6336)])
def test_accepted_lower_rate_recovery_can_bracket_the_mild_failure(progressive, tmp_path, monkeypatch, ceiling, remaining, target):
    reanchor = importlib.import_module("pruning_progressive_reanchor")
    accepted = progressive.Stage(start=1097250, cuts=15, target=6336, lr=3.75e-6)
    maximum = replace(accepted, target=12672)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    state = {"cycle": 405, "step": accepted.end, "checkpoint": str(tmp_path / "accepted"),
             "reason": "progressive_lower_rate_recovery_pair", "accepted_at": time.time() - 10,
             "deadline_policy": {"progressive": {"work": "progressive_v3", "stage": asdict(accepted), "attempt": 0,
                 "quality_streak": 0, "dose_ceiling": ceiling, "registration_sha256": progressive.recipe_digest(request)}}}
    deadline = time.time() + 10000
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=remaining, checkpoint=lambda: remaining)
    comparisons = []

    def evidence(root, accepted_state, cutoff):
        comparisons.append((root, accepted_state, cutoff))
        return accepted, maximum

    monkeypatch.setattr(reanchor, "accepted_lower_rate_comparison", evidence)
    work = tmp_path / "cycle_406/progressive_v3"
    work.mkdir(parents=True)
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert stage == replace(accepted, start=accepted.end, target=target)
    assert plan["source"] == plan["parent"] == state["checkpoint"]
    if target != accepted.target:
        reserve = progressive.reserve_stage(stage, plan, False)
        assert reserve == replace(accepted, start=accepted.end) and reserve.control_key == stage.control_key
        assert plan["joint_reserve_calibration"] is True and "incumbent_lr" not in plan
        assert plan["previous_comparison_sha256"] == progressive.recipe_digest(state)
        assert comparisons == [(tmp_path, state, deadline)]
    else:
        assert "previous_comparison_sha256" not in plan and "incumbent_target" not in plan
    compute.remaining_seconds = 4500 if remaining == 10000 else 10000
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    if target != accepted.target:
        progressive.record(work / "progressive_plan.json", {**plan, "incumbent_target": accepted.target + 1})
        pending = {"deadline_policy": {"progressive": {"work": "progressive_v3"}}}
        with pytest.raises(ValueError, match="witnessed comparison"):
            progressive.verify_pending(work.parent, state, pending, cutoff=deadline)


@pytest.mark.parametrize("cuts,checkpoint_every", [(4, 1250), (8, 1750), (15, 2000)])
def test_qualified_stage2_allocation_survives_the_next_registration(progressive, tmp_path, monkeypatch, cuts, checkpoint_every):
    stage = progressive.Stage(start=1097250, cuts=cuts, target=12672, lr=3.75e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    state = {"cycle": 405, "step": stage.end, "checkpoint": str(tmp_path / "accepted"),
             "reason": "progressive_stage2_allocation_pair", "accepted_at": time.time() - 10,
             "deadline_policy": {"progressive": {"work": "progressive_v3", "stage": asdict(stage), "attempt": 0,
                 "quality_streak": 0, "live_stage2_cut_fraction": .18, "registration_sha256": progressive.recipe_digest(request)}}}
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=time.time() + 10000, remaining_seconds=10000, checkpoint=lambda: 10000)
    work = tmp_path / "cycle_406/progressive_v3"
    work.mkdir(parents=True)
    monkeypatch.setattr(progressive, "historical_dose_reserve", lambda *a, **k: None)
    plan, next_stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert next_stage == replace(stage, start=stage.end) and plan["live_stage2_cut_fraction"] == .18
    assert plan["checkpoint_every"] == checkpoint_every
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, next_stage)
    progressive.record(work / "progressive_plan.json", {**plan, "live_stage2_cut_fraction": .19})
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, work, state, settings, compute)


@pytest.mark.parametrize("predecessor", ["ordinary", "paired_tail", "inherited"])
def test_registered_stage_carries_only_a_qualified_fixed_mask_batch(progressive, tmp_path, monkeypatch, predecessor):
    stage = progressive.Stage(start=1105000, cuts=15, target=12672, lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    proof = {"work": "progressive_v3", "stage": asdict(stage), "attempt": 0, "quality_streak": 0,
             "max_layer_cut_fraction": .12, "live_stage2_cut_fraction": .18, "training_seed": 0,
             "registration_sha256": progressive.recipe_digest(request)}
    reason = "progressive_layer_capped_cadence_pair"
    if predecessor == "paired_tail":
        proof["cadence_tail_sha256"] = "4" * 64
        reason = "progressive_layer_capped_cadence_recovery_pair"
    if predecessor == "inherited":
        proof["fixed_recovery_grad_accum_steps"] = 2
    state = {"cycle": 407, "step": stage.end + 250, "checkpoint": str(tmp_path / "accepted"),
             "accepted_at": time.time() - 10, "reason": reason, "deadline_policy": {"progressive": proof}}
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=time.time() + 10000, remaining_seconds=10000, checkpoint=lambda: 10000)
    work = tmp_path / "cycle_408/progressive_v3"
    work.mkdir(parents=True)
    monkeypatch.setattr(progressive, "historical_dose_reserve", lambda *a, **k: None)
    plan, next_stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert next_stage == replace(stage, start=state["step"]) and plan["max_layer_cut_fraction"] == .12
    assert plan.get("fixed_recovery_grad_accum_steps") == (None if predecessor == "ordinary" else 2)
    assert "grad_accum_steps" not in progressive.training_options(next_stage, plan, cut={})
    assert "grad_accum_steps" not in progressive.training_options(next_stage, plan, cut=None)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, next_stage)
    legacy = {key: value for key, value in plan.items() if key != "fixed_recovery_grad_accum_steps"}
    progressive.record(work / "progressive_plan.json", legacy)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (legacy, next_stage)


@pytest.mark.parametrize("legacy_parent", ["verified", "missing_witness", "detached", "different_cap"])
def test_fixed_mask_batch_qualification_crosses_a_verified_legacy_cycle(progressive, tmp_path, legacy_parent):
    now = time.time()
    policy = {"work": "progressive_v3", "max_layer_cut_fraction": .12, "registration_sha256": "0" * 64}
    prior = {"cycle": 407, "checkpoint": str(tmp_path / "c407"), "accepted_at": now - 120,
             "reason": progressive.CAPPED_RECOVERY_ACCEPTANCE, "deadline_policy": {"progressive": {
                 **policy, "cadence_tail_sha256": "4" * 64,
                 "max_layer_cut_fraction": .15 if legacy_parent == "different_cap" else .12}}}
    state = {"cycle": 408, "checkpoint": str(tmp_path / "c408"), "accepted_at": now - 60,
             "previous_checkpoint": str(tmp_path / "other") if legacy_parent == "detached" else prior["checkpoint"],
             "reason": "progressive_paired_holdout", "deadline_policy": {"progressive": policy}}
    history = tmp_path / "cycle_407"
    history.mkdir()
    progressive.record(history / "accepted.json", prior)
    if legacy_parent != "missing_witness":
        progressive.record(history / progressive.COMMIT, {"receipt_sha256": progressive.recipe_digest(prior), "at": now - 119})
    assert progressive.accepted_capped_recovery(tmp_path, state, policy, now + 60) is (legacy_parent == "verified")


@pytest.mark.parametrize("cuts", [4, 1])
def test_compact_growth_retires_a_surpassed_ceiling_and_records_a_new_rejection(progressive, tmp_path, cuts):
    prior = progressive.Stage(start=1100000, cuts=cuts, target=25344, lr=1.9e-6, floor_lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    previous = {"work": "progressive_v3", "stage": asdict(prior), "attempt": 0, "quality_streak": 0,
                "live_stage2_cut_fraction": .18, "dose_ceiling": 14256,
                "registration_sha256": progressive.recipe_digest(request)}
    if cuts == 1:
        previous["dose_pace_review_after"] = 409
    state = {"cycle": 406, "step": prior.end, "checkpoint": str(tmp_path / "accepted"),
             "accepted_at": time.time() - 10, "deadline_policy": {"progressive": previous}}
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=time.time() + 10000, remaining_seconds=10000, checkpoint=lambda: 10000)
    frozen, work = tmp_path / "frozen", tmp_path / "cycle_407/progressive_v3"
    frozen.mkdir()
    work.mkdir(parents=True)
    options = {"version": 3, "grow_dose": True, "interpolate_dose": True}
    old_plan, incumbent = progressive.registered_plan(tmp_path, frozen, state, settings, compute)
    assert incumbent.target == prior.target and "incumbent_target" not in old_plan
    previous["quality_streak"] = 1
    assert progressive.registered_plan(tmp_path, frozen, state, settings, compute) == (old_plan, incumbent)
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert stage == replace(incumbent, target=28512)
    assert plan["live_stage2_cut_fraction"] == .18 and plan["joint_reserve_calibration"] is True
    assert "dose_pace_review_after" not in plan
    if cuts == 1:
        assert progressive.registered_pace_review(state, {"dose_pace_review_after": 409}) == 409
    assert progressive.reserve_stage(stage, plan, control_passed=False) == incumbent
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    assert progressive.dose_ceiling(plan, state, 0) is None
    unfinished = {"candidate": {"passed": False}}
    measured = {"candidate": {"passed": False, "checkpoint": "verified-rejection"}}
    assert progressive.dose_ceiling(plan, state, 1, unfinished) is None
    ceiling = progressive.dose_ceiling(plan, state, 1, measured)
    assert ceiling == stage.target
    assert progressive.dose_ceiling(plan, state, 1, measured, legacy=True) == 14256
    assert progressive.next_stage({**previous, "dose_ceiling": ceiling}, stage.end, **options).target == 26928
    assert progressive.next_stage({**previous, "dose_ceiling": incumbent.target}, stage.end, **options).target == incumbent.target


@pytest.mark.parametrize("audited", [False, True])
def test_control_reuses_only_the_frozen_accepted_source_holdout(progressive, tmp_path, monkeypatch, audited):
    stage = progressive.Stage(start=1081000, cuts=15, target=12672)
    run = tmp_path / "accepted"
    source = run / "ckpt" / f"step_{stage.start:08d}"
    source.mkdir(parents=True)
    row = {"top1": .8356, "loss": .6264, "step": stage.start, "t": time.time(), "evaluator": "deterministic_eager"}
    if audited:
        row["forward_path"] = "mnv5_rmsnorm_no_grad_bf16_v1"
    plan = {"cycle": 401, "source": str(source), "parent": str(source), "min_top1": .835, "max_loss": .69,
            "deadline": time.time() + 6000, "decision_holdout_only": True,
            "control_source_holdout_sha256": progressive.recipe_digest(row), "early_control_holdout_every": 500}
    monkeypatch.setattr(progressive, "complete_checkpoint", lambda *a: source)
    monkeypatch.setattr(progressive, "holdout", lambda *a, **k: {stage.start: row})
    control = progressive.training_options(stage, plan, cut=None)
    assert control["eval_at_start"] is False and control["deterministic_recovery_holdout_start"] == stage.window[0]
    assert control["early_holdout_every"] == 500
    assert progressive.arm_inputs(plan, stage, "control", moving=False)["train.eval_at_start"] is False
    assert progressive.arm_inputs(plan, stage, "control", moving=False)["train.early_holdout_every"] == 500
    assert "eval_at_start" not in progressive.training_options(stage, plan, cut={})
    assert "early_holdout_every" not in progressive.training_options(stage, plan, cut={})
    assert "train.eval_at_start" not in progressive.arm_inputs(plan, stage, "candidate", moving=True)
    assert "eval_at_start" not in progressive.training_options(stage, {"decision_holdout_only": True}, cut=None)
    row["top1"] = .837
    with pytest.raises(ValueError, match="accepted initial holdout"):
        progressive.arm_inputs(plan, stage, "control", moving=False)


@pytest.mark.parametrize("mismatch", [None, "pack", "digest", "log"])
def test_audited_opening_replay_requires_its_frozen_pack_identity(progressive, tmp_path, mismatch):
    opening = importlib.import_module("pruning_progressive_opening")
    work = tmp_path / "cycle_414" / "progressive_v3"
    calibration = work / "calibration_0" / "calibration.json"
    calibration.parent.mkdir(parents=True)
    receipt = {"sha256": "a" * 64}
    progressive.record(calibration, receipt)
    plan = {"reused_primary_calibration_sha256": progressive.recipe_digest(receipt)}
    run = tmp_path / "candidate"
    run.mkdir()
    pack_path = calibration.with_suffix(".pt")
    progressive.record(run / "config.json", {"prune": {
        "bounded_pack": str(tmp_path / "other.pt" if mismatch == "pack" else pack_path),
        "bounded_digest": "b" * 64 if mismatch == "digest" else receipt["sha256"],
    }})
    (run / "metrics.jsonl").write_text(json.dumps({
        "kind": "prune", "first_mask_sha256": "b" * 64 if mismatch == "log" else receipt["sha256"],
    }) + "\n")
    candidate = {"checkpoint": str(run / "ckpt" / "step_01122000")}
    if mismatch is None:
        opening.verify_opening_pack(work, plan, candidate)
    else:
        with pytest.raises(ValueError, match="differs from the audited signed calibration"):
            opening.verify_opening_pack(work, plan, candidate)


@pytest.mark.parametrize("higher_parent_ce", [False, True])
def test_new_compact_registrations_inherit_only_a_qualified_four_cut_recovery(progressive, tmp_path, monkeypatch, higher_parent_ce):
    prior = progressive.Stage(start=1113500, cuts=4, target=23760, lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    previous = {"work": "progressive_v3", "stage": asdict(prior), "attempt": 0, "quality_streak": 0,
                "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12, "fixed_recovery_grad_accum_steps": 2,
                "registration_sha256": progressive.recipe_digest(request), "compact_tail_sha256": "matched"}
    row = {"step": prior.end + 750, "t": time.time() - 30, "top1": .8352,
           "loss": .632242026424408 if higher_parent_ce else .6286, "evaluator": "deterministic_eager"}
    state = {"cycle": 409, "step": row["step"], "checkpoint": str(tmp_path / "accepted"), "holdout": row,
             "accepted_at": time.time() - 10, "deadline_policy": {"progressive": previous}}
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=time.time() + 18000, remaining_seconds=18000, checkpoint=lambda: 18000)
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: row)
    old_work, new_work = tmp_path / "old", tmp_path / "cycle_410/progressive_v3"
    old_work.mkdir()
    new_work.mkdir(parents=True)
    frozen, _ = progressive.registered_plan(tmp_path, old_work, state, settings, compute)
    assert "four_cut_tail" not in frozen
    state["reason"] = progressive.FOUR_CUT_RECOVERY_ACCEPTANCE
    plan, stage = progressive.registered_plan(tmp_path, new_work, state, settings, compute)
    assert plan["four_cut_tail"] is True and stage == replace(prior, start=state["step"])
    assert progressive.registered_plan(tmp_path, old_work, state, settings, compute)[0] == frozen
    assert progressive.can_register_four_cut_tail({**plan, "grad_accum_steps": 2}, state) is False
    state["reason"] = "progressive_paired_holdout"
    previous.pop("compact_tail_sha256")
    previous["four_cut_tail"] = True
    assert progressive.registered_plan(tmp_path, new_work, state, settings, compute) == (plan, stage)
    if higher_parent_ce:
        assert progressive.compact_rescue_ce_limit(plan, state) == row["loss"] + .00025
        archived = {key: value for key, value in plan.items() if key != "compact_rescue_max_ce"}
        progressive.record(new_work / "progressive_plan.json", archived)
        assert progressive.registered_plan(tmp_path, new_work, state, settings, compute) == (archived, stage)
        assert progressive.compact_rescue_ce_limit(archived, state) == .631
        progressive.record(new_work / "progressive_plan.json", {**plan, "compact_rescue_max_ce": .635})
        with pytest.raises(ValueError, match="stage changed"):
            progressive.registered_plan(tmp_path, new_work, state, settings, compute)
        pending = {"deadline_policy": {"progressive": {"work": plan["work"], "four_cut_tail": True}}}
        with pytest.raises(ValueError, match="compact rescue CE differs"):
            progressive.verify_pending(new_work.parent, state, pending, cutoff=compute.deadline)
    else:
        assert "compact_rescue_max_ce" not in plan


@pytest.mark.parametrize(("cuts", "constant_lr"), [(4, True), (8, True), (1, True), (1, False)])
def test_compact_repeat_uses_the_registered_opening_holdout_and_spaced_control(
    progressive, tmp_path, monkeypatch, cuts, constant_lr,
):
    prior = progressive.Stage(start=1101500, cuts=cuts, target=25344, lr=1.9e-6 if constant_lr else 3.8e-6, floor_lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    previous = {"work": "progressive_v3", "stage": asdict(prior), "attempt": 0, "quality_streak": 0,
                "live_stage2_cut_fraction": .18, "registration_sha256": progressive.recipe_digest(request)}
    row = {"step": prior.end, "top1": .8366, "loss": .625, "evaluator": "deterministic_eager"}
    state = {"cycle": 406, "step": prior.end, "checkpoint": str(tmp_path / "accepted"), "holdout": row,
             "accepted_at": time.time() - 10, "deadline_policy": {"progressive": previous}}
    settings = {"mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835,
                "progressive_pruning": request}
    compute = SimpleNamespace(deadline=time.time() + 10000, remaining_seconds=10000, checkpoint=lambda: 10000)
    work = tmp_path / "cycle_407/progressive_v3"
    work.mkdir(parents=True)
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: row)
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert stage == replace(prior, start=prior.end)
    assert plan["joint_reserve_calibration"] is True and "incumbent_target" not in plan
    assert plan.get("early_control_holdout_every") == (500 if constant_lr else None)
    assert plan.get("continuous_compact_recovery", False) is constant_lr
    assert plan.get("continue_feasible_window", False) is constant_lr
    assert progressive.reserve_stage(stage, plan, control_passed=False).target == 12672
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    options = progressive.training_options(stage, plan, cut={})
    inputs = progressive.arm_inputs(plan, stage, "candidate_0", moving=True)
    assert options.get("eval_at_start") == (False if constant_lr else None)
    assert inputs.get("train.eval_at_start") == (False if constant_lr else None)
    assert inputs["train.eval_every"] == 250
    assert options["deterministic_recovery_holdout_start"] == stage.window[0]
    assert options["gate"].min_top1 == settings["min_top1"] and options["gate"].max_loss == settings["max_loss"]
    assert options["gate"].continue_feasible_window is constant_lr
    if cuts == 1 and constant_lr:
        rows = {step: {"loss": .63, "top1": top1} for step, top1 in zip(stage.window, [.8349, .8355, .8355], strict=True)}
        assert options["gate"].decision(rows, stage.start, stage.end, 250)["status"] == "continue"
        rows[stage.end + 250] = {"loss": .63, "top1": .8355}
        assert options["gate"].decision(rows, stage.start, stage.end + 250, 250)["status"] == "passed"
    assert "early_holdout_every" not in options
    control = progressive.training_options(stage, plan, cut=None)
    assert control.get("early_holdout_every") == (500 if constant_lr else None)
    assert control["eval_at_start"] is False
    assert control["deterministic_recovery_holdout_start"] == stage.window[0]
    assert "eval_at_start" not in progressive.training_options(replace(stage, target=12672), plan, cut={})
    assert "eval_at_start" not in progressive.training_options(stage, {**plan, "source": "other"}, cut={})
    assert "eval_at_start" not in progressive.training_options(stage, {**plan, "live_stage2_cut_fraction": .2}, cut={})

    legacy = {key: value for key, value in plan.items()
              if key not in {"skip_moving_opening_sha256", "joint_reserve_calibration", "early_control_holdout_every",
                             "continue_feasible_window"}}
    progressive.record(work / "progressive_plan.json", legacy)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (legacy, stage)
    assert "eval_at_start" not in progressive.training_options(stage, legacy, cut={})
    assert "early_holdout_every" not in progressive.training_options(stage, legacy, cut=None)
    progressive.record(work / "progressive_plan.json", {**plan, "skip_moving_opening_sha256": "unwitnessed"})
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, work, state, settings, compute)

    trial = tmp_path / "larger-dose"
    trial.mkdir()
    previous["quality_streak"] = 1
    increased, grown = progressive.registered_plan(tmp_path, trial, state, settings, compute)
    assert grown.target == 28512 and "skip_moving_opening_sha256" not in increased
    assert "eval_at_start" not in progressive.training_options(grown, increased, cut={})


def test_qualified_early_control_schedule_freezes_and_preserves_legacy_replay(progressive, tmp_path, monkeypatch,
                                                                      warm_reserve_history):
    state, settings, compute = warm_reserve_history
    row = {"step": state["step"], "top1": .836, "loss": .626, "t": time.time(), "evaluator": "deterministic_eager"}
    state["holdout"] = row
    work = tmp_path / "cycle_400/progressive_v3"
    work.mkdir(parents=True)
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: row)
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert plan["early_control_holdout_every"] == 500
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    path = work / "progressive_plan.json"
    progressive.record(path, {**plan, "early_control_holdout_every": 1000})
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, work, state, settings, compute)
    legacy = {key: value for key, value in plan.items() if key != "early_control_holdout_every"}
    progressive.record(path, legacy)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (legacy, stage)
    assert "early_holdout_every" not in progressive.training_options(stage, legacy, cut=None)


@pytest.mark.parametrize("fault", [None, "missing early", "extra early", "wrong evaluator", "missing strict"])
def test_early_control_cadence_replays_its_safety_and_decision_holdouts(progressive, tmp_path, monkeypatch, fault):
    stage = progressive.Stage(start=1_097_250, cuts=15, target=12672)
    plan = {"source": str(tmp_path / "parent"), "parent": str(tmp_path / "parent"), "work": "progressive_v3",
            "early_control_holdout_every": 500, "decision_holdout_only": True, "min_top1": .835, "max_loss": .69}
    run = tmp_path / "control"
    tip = run / "ckpt" / f"step_{stage.end:08d}"
    tip.mkdir(parents=True)
    inputs = progressive.arm_inputs(plan, stage, run.name, moving=False)
    config = {}
    for key, value in inputs.items():
        section, field = key.split(".", 1)
        config.setdefault(section, {})[field] = value
    progressive.record(run / "config.json", config)
    early = {step: {"step": step, "top1": .836, "loss": .626}
             for step in range(stage.start+500, stage.window[0], 500)}
    window = {step: {"step": step, "top1": .836, "loss": .625, "evaluator": "deterministic_eager"}
              for step in stage.window}
    metrics = {**early, **window}
    if fault == "missing early":
        metrics.pop(stage.start+500)
    elif fault == "extra early":
        metrics[stage.start+250] = {"step": stage.start+250, "top1": .836, "loss": .626}
    elif fault == "wrong evaluator":
        metrics[stage.start+500]["evaluator"] = "deterministic_eager"
    elif fault == "missing strict":
        metrics.pop(stage.window[0])
    receipt = {"run": run.name, "checkpoint": str(tip), "window": list(window.values()), "passed": True}
    monkeypatch.setattr(progressive, "complete_checkpoint", lambda *a: tip)
    monkeypatch.setattr(progressive, "holdout", lambda *a: metrics)
    monkeypatch.setattr(importlib.import_module("pruning_bounded"), "observed_full_recovery", lambda *a, **k: True)
    if fault is None:
        assert progressive.verify_arm(tmp_path, plan, stage, receipt, moving=False) == (metrics, config)
    else:
        reason = "deterministic holdout window" if fault == "missing strict" else "registered early holdouts"
        with pytest.raises(ValueError, match=reason):
            progressive.verify_arm(tmp_path, plan, stage, receipt, moving=False)


@pytest.mark.parametrize("cuts", [4, 8, 13])
@pytest.mark.parametrize("extension", [0, 250, 500])
def test_extended_control_replays_every_safety_check_and_its_terminal_window(progressive, tmp_path, monkeypatch, cuts, extension):
    stage = progressive.Stage(start=1_123_750, cuts=cuts, target=28512)
    endpoint = stage.end + extension
    plan = {"source": str(tmp_path / "parent"), "parent": str(tmp_path / "parent"), "work": "progressive_v3",
            "early_control_holdout_every": 500, "decision_holdout_only": True, "continuous_compact_recovery": True,
            "control_strict_window_only": True, "min_top1": .835, "max_loss": .69}
    old = {key: value for key, value in plan.items() if key != "control_strict_window_only"}
    key = progressive.comparison_control_key(plan, stage, endpoint)
    assert key != progressive.comparison_control_key(old, stage, endpoint)
    assert key == progressive.comparison_control_key(plan, replace(stage, target=14256), endpoint)
    run = tmp_path / f"control_{key}"
    tip = run / "ckpt" / f"step_{endpoint:08d}"
    tip.mkdir(parents=True)
    monkeypatch.setattr(progressive, "complete_checkpoint", lambda *a: tip)
    monkeypatch.setattr(progressive, "reused_control_holdout", lambda *a: True)
    options = progressive.training_options(stage, plan, cut=None, control_end=endpoint)
    strict = progressive.holdout_window(endpoint)
    assert options["deterministic_recovery_holdout_start"] == strict[0]
    assert options.get("early_holdout_until_step") == (stage.window[0] if extension else None)
    inputs = progressive.arm_inputs(plan, stage, run.name, moving=False, endpoint=endpoint)
    inputs["train.staged_endpoint"] = endpoint if extension < 500 else None
    config = {"train": {"deterministic_recovery_holdout": True}}
    for key, value in inputs.items():
        section, field = key.split(".", 1)
        config.setdefault(section, {})[field] = value
    progressive.record(run / "config.json", config)
    schedule = [*range(stage.start + 500, stage.window[0], 500), *range(stage.window[0], endpoint + 1, 250)]
    rows = {step: {"kind": "holdout", "step": step, "top1": .836, "loss": .627} for step in schedule}
    for step in strict:
        rows[step]["evaluator"] = "deterministic_eager"

    def write_metrics():
        averages = [{"kind": "recovery_weight_average", "step": step} for step in schedule if step > stage.average_from]
        (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [*averages, *rows.values()]))
    write_metrics()
    receipt = {"run": run.name, "checkpoint": str(tip), "endpoint": endpoint,
               "window": [rows[step] for step in strict], "passed": True}
    assert progressive.verify_arm(tmp_path, plan, stage, receipt, moving=False)[1] == config
    config["train"]["recovery_average_new_fraction"] = .25
    progressive.record(run / "config.json", config)
    with pytest.raises(ValueError, match="changed its registered weight averaging fraction"):
        progressive.verify_arm(tmp_path, plan, stage, receipt, moving=False)
    del config["train"]["recovery_average_new_fraction"]
    progressive.record(run / "config.json", config)
    if extension:
        safety = rows[stage.window[0]]
        safety["evaluator"] = "deterministic_eager"
        write_metrics()
        with pytest.raises(ValueError, match="lacks its deterministic holdouts"):
            progressive.verify_arm(tmp_path, plan, stage, receipt, moving=False)
        del safety["evaluator"]
        safety["loss"] = .73
        write_metrics()
        with pytest.raises(ValueError, match="lacks its compiled safety checks"):
            progressive.verify_arm(tmp_path, plan, stage, receipt, moving=False)


@pytest.mark.parametrize(("widened", "paired_miss"), [(False, False), (True, False), (True, True)])
def test_pending_reserve_requires_its_measured_control(progressive, tmp_path, monkeypatch, widened, paired_miss):
    stage = progressive.Stage(start=1062500, cuts=30 if widened else 15, target=25344)
    state = {"checkpoint": str(tmp_path / "accepted"), "live_weights": 116783475}
    plan = {"candidate_first": True, "work": "progressive_v2", "registration_sha256": "v2", "stage": asdict(stage),
            "parent": state["checkpoint"], "deadline": time.time() + 60}
    if widened:
        plan["incumbent_cuts"] = 15
    reserve = progressive.reserve_stage(stage, plan, control_passed=False)
    if widened:
        prior = progressive.Stage(start=stage.start - 3250, cuts=15, target=stage.target)
        state.update(step=stage.start, deadline_policy={"progressive": {"stage": asdict(prior), "registration_sha256": "v2"}})
    work = tmp_path / "progressive_v2"
    work.mkdir()
    progressive.record(work / "progressive_plan.json", plan)
    calls = []

    def measure(root, work, plan, recipe, compute, label, *, cut=None):
        calls.append(label)
        if label == "candidate_0" and not paired_miss:
            if widened:
                failed_step = recipe.window[0]
                return {"passed": False, "checkpoint": str(root / label / f"step_{failed_step:08d}"), "infeasible_at": failed_step}
            return {"passed": False, "reason": "Reached the absolute ceiling"}
        loss = .64 if label == "candidate_0" else .63
        rows = [{"step": step, "loss": loss, "top1": .837} for step in recipe.window]
        return {"passed": True, "window": rows, "checkpoint": str(root / label / f"step_{recipe.end:08d}")}

    def replay(root, plan, stage, receipt, *, moving):
        if "window" not in receipt:
            return {}, None
        return {row["step"]: row for row in receipt["window"]}, {key: {} for key in ("seed", "data", "aug", "model", "optim")}

    monkeypatch.setattr(progressive, "calibration", lambda *args: {"pack": "signed.pt"})
    monkeypatch.setattr(progressive, "measure_arm", measure)
    monkeypatch.setattr(progressive, "verify_arm", replay)
    monkeypatch.setattr(progressive, "verify_control_anchor", lambda _, __, path: int(path.name.removeprefix("step_")))
    monkeypatch.setattr(progressive, "verify_dose", lambda _, __, recipe, ___: (recipe.nominal_net, recipe.nominal_net))
    monkeypatch.setattr(progressive, "committed_before", lambda *args, **kwargs: True)
    first = progressive.run_attempt(tmp_path, work, plan, state, stage, None, 0)
    opening_calls = ["candidate_0", f"control_{stage.control_key}"] if paired_miss else ["candidate_0"]
    assert not first["passed"] and calls == opening_calls
    result = progressive.run_attempt(tmp_path, work, plan, state, reserve, None, 1)
    assert result["passed"] and calls == [*opening_calls, "candidate_1", f"control_{reserve.control_key}"]

    proof = {"work": "progressive_v2", "attempt": 1, "stage": asdict(reserve), "registration_sha256": "v2", "quality_streak": 0,
             "decision_sha256": progressive.recipe_digest(result)}
    if widened:
        proof["cut_ceiling"] = 30
    pending = {"deadline_policy": {"progressive": proof}, "checkpoint": result["candidate"]["checkpoint"], "step": reserve.end,
               "net_removed": result["net"], "live_weights": state["live_weights"] - result["net"]}
    assert progressive.verify_pending(tmp_path, state, pending, None)
    if widened:
        with pytest.raises(ValueError, match="short reserve differs"):
            progressive.verify_pending(tmp_path, {**state, "step": stage.start + 1}, pending, None)
        del proof["cut_ceiling"]
        with pytest.raises(ValueError, match="rejected cut ceiling"):
            progressive.verify_pending(tmp_path, state, pending, None)
        proof["cut_ceiling"] = 30
    if paired_miss:
        path = work / "progressive_rejected_rotation.json"
        witness = {"result_sha256": progressive.recipe_digest(first), "checkpoint": first["candidate"]["checkpoint"]}
        progressive.record(path, witness)
        assert progressive.verify_pending(tmp_path, state, pending, None)
        progressive.record(path, {**witness, "checkpoint": "wrong"})
        with pytest.raises(ValueError, match="rotated primary stage"):
            progressive.verify_pending(tmp_path, state, pending, None)
        path.unlink()

    proof["quality_streak"] = 2
    with pytest.raises(ValueError, match="measured quality headroom"):
        progressive.verify_pending(tmp_path, state, pending, None)
    proof["quality_streak"] = 0

    proof["work"] = "../progressive_v2"
    with pytest.raises(ValueError, match="unregistered work directory"):
        progressive.verify_pending(tmp_path, state, pending, None)
    proof["work"] = "progressive_v2"

    control_path = work / f"progressive_control_{reserve.control_key}.json"
    control = progressive.read(control_path)
    progressive.record(control_path, progressive.SKIPPED_CONTROL)
    with pytest.raises(ValueError, match="skipped only after"):
        progressive.verify_pending(tmp_path, state, pending, None)
    progressive.record(control_path, control)

    opening = progressive.read(work / "progressive_attempt_0.json")
    opening["candidate"]["reason"] = "An altered rejection"
    progressive.record(work / "progressive_attempt_0.json", opening)
    with pytest.raises(ValueError, match="primary stage rejection" if paired_miss else "does not follow a registered rejection"):
        progressive.verify_pending(tmp_path, state, pending, None)


def test_v2_only_reopens_the_original_quality_stop_and_names_its_arms(progressive, tmp_path):
    stage = progressive.Stage(start=1062500, cuts=15, target=25344)
    source = str(tmp_path / f"step_{stage.start:08d}")
    legacy = {"version": 1, "initial_cycle": 394, "initial_checkpoint": source, "warm_anchor": source}
    v2 = {**legacy, "version": 2, "candidate_first": True, "initial_target": 26000}
    state = {"cycle": 394, "checkpoint": source, "step": stage.start, "accepted_at": time.time() - 10}
    stop = {"state": "quality_stop", "reason": progressive.QUALITY_STOP_V1}
    deadline = time.time() + 6000
    settings = {"progressive_pruning": v2, "mode": "moving", "prunable_weights": 295889472, "max_loss": .69, "min_top1": .835}
    assert progressive.launch_authorized(state, settings, stop, deadline)
    assert not progressive.launch_authorized(state, settings, {**stop, "reason": progressive.QUALITY_STOP_V2}, deadline)
    assert not progressive.launch_authorized(state, {"progressive_pruning": legacy}, stop, deadline)
    assert not progressive.launch_authorized({**state, "checkpoint": "another"}, settings, stop, deadline)

    compute = SimpleNamespace(deadline=deadline, remaining_seconds=6000, checkpoint=lambda: 6000)
    plan, registered = progressive.registered_plan(tmp_path, tmp_path, state, settings, compute)
    assert registered.target == 26000 and plan["candidate_first"] is True and plan["work"] == "progressive_v2"
    assert plan["stop_infeasible"] is True
    assert plan["checkpoint_every"] == 2000
    assert plan["decision_holdout_only"] is True
    assert progressive.training_options(registered, plan, cut={"pack": "signed.pt"})["gate"].stop_infeasible
    assert progressive.training_options(registered, plan, cut=None)["checkpoint_every"] == 2000
    assert progressive.registered_plan(tmp_path, tmp_path, state, settings, compute) == (plan, registered)
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, tmp_path, state, {**settings, "progressive_pruning": {**v2, "initial_target": 25344}}, compute)

    for interval in (1250, 1750):
        previous_plan = {**plan, "checkpoint_every": interval}
        progressive.record(tmp_path / "progressive_plan.json", previous_plan)
        assert progressive.registered_plan(tmp_path, tmp_path, state, settings, compute) == (previous_plan, registered)
        assert progressive.training_options(registered, previous_plan, cut=None)["checkpoint_every"] == interval
    progressive.record(tmp_path / "progressive_plan.json", {**plan, "checkpoint_every": 2250})
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, tmp_path, state, settings, compute)

    legacy_plan = {key: value for key, value in plan.items()
                   if key not in {"stop_infeasible", "checkpoint_every", "decision_holdout_only"}}
    progressive.record(tmp_path / "progressive_plan.json", legacy_plan)
    assert progressive.registered_plan(tmp_path, tmp_path, state, settings, compute) == (legacy_plan, registered)
    assert not progressive.training_options(registered, legacy_plan, cut={"pack": "signed.pt"})["gate"].stop_infeasible
    assert progressive.training_options(registered, legacy_plan, cut=None)["checkpoint_every"] == 1000
    assert "deterministic_recovery_holdout_start" not in progressive.training_options(registered, legacy_plan, cut=None)

    label = f"control_{stage.control_key}"
    name = f"fast_c395_progressive_{label}"
    run = tmp_path / name
    run.mkdir()
    config = {"init": {"ckpt": source}, "train": {"ckpt_every": 1000}}
    progressive.record(run / "config.json", config)
    assert progressive.arm_name(tmp_path, plan, label, moving=False) == name
    assert progressive.archival_control(plan, stage, name, moving=False)
    assert progressive.checkpoint_interval(plan, stage, name, moving=False) == 1000
    assert progressive.checkpoint_interval(plan, stage, f"fast_c395_progressive_v2_{label}", moving=False) == 2000
    assert progressive.arm_name(tmp_path, {**plan, "source": "another"}, label, moving=False) == f"fast_c395_progressive_v2_{label}"
    assert progressive.arm_name(tmp_path, plan, "candidate_0", moving=True) == "fast_c395_progressive_v2_candidate_0"
    progressive.record(run / "config.json", {**config, "train": {"ckpt_every": 2000}})
    assert progressive.arm_name(tmp_path, plan, label, moving=False) == f"fast_c395_progressive_v2_{label}"


def test_v2_widens_only_after_consecutive_first_attempts_with_quality_headroom(progressive):
    stage = progressive.Stage(start=1062500, cuts=15, target=25344)
    plan = {"min_top1": .835}
    result = {"candidate": {"window": [{"top1": .837}] * 3}, "paired": [{"ce_gap": .002}] * 3}
    first = progressive.quality_streak(plan, {}, result, 0)
    previous = {"stage": asdict(stage), "attempt": 0, "quality_streak": first}
    assert first == 1
    assert progressive.next_stage(previous, stage.end, version=2).cuts == 15
    state = {"deadline_policy": {"progressive": previous}}
    second = progressive.quality_streak(plan, state, result, 0)
    assert second == 2
    assert progressive.next_stage({**previous, "quality_streak": second}, stage.end, version=2).cuts == 30

    narrow = {**result, "candidate": {"window": [{"top1": .8355}] * 3}}
    assert progressive.quality_streak(plan, state, narrow, 0) == 0
    assert progressive.quality_streak(plan, state, result, 1) == 0
    widened = progressive.next_stage({**previous, "quality_streak": second}, stage.end, version=2)
    retry = progressive.retry_stage(widened, False, candidate_first=True)
    next_after_retry = progressive.next_stage({"stage": asdict(retry), "attempt": 1}, retry.end, version=2)
    assert next_after_retry.cuts == 15 and next_after_retry.target == 12672


def test_headroom_compares_one_larger_dose_and_freezes_the_proven_reserve(progressive, tmp_path):
    prior = progressive.Stage(start=1066500, cuts=15, target=12672)
    source = str(tmp_path / "accepted" / f"step_{prior.end:08d}")
    request = {"version": 2, "candidate_first": True, "initial_cycle": 394}
    previous = {"stage": asdict(prior), "attempt": 0, "quality_streak": 1,
                "registration_sha256": progressive.recipe_digest(request)}
    state = {"cycle": 396, "step": prior.end, "checkpoint": source, "accepted_at": time.time() - 10,
             "deadline_policy": {"progressive": previous}}
    settings = {"progressive_pruning": request, "mode": "moving", "prunable_weights": 295889472,
                "max_loss": .69, "min_top1": .835}
    compute = SimpleNamespace(deadline=time.time() + 7000, remaining_seconds=7000, checkpoint=lambda: 7000)
    work = tmp_path / "new"
    work.mkdir()
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    reserve = progressive.reserve_stage(stage, plan, control_passed=False)
    assert (stage.target, reserve.target, plan["incumbent_target"]) == (14256, 12672, 12672)
    assert plan["joint_reserve_calibration"] is True
    assert (stage.nominal_net, stage.minimum_net) == (149685, 146692)
    assert (stage.start, stage.end, stage.control_key) == (reserve.start, reserve.end, reserve.control_key)
    assert progressive.reserve_stage(stage, plan, control_passed=True) == reserve
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    progressive.record(work / "progressive_plan.json", {**plan, "incumbent_target": 11000})
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, work, state, settings, compute)

    old_work = tmp_path / "old"
    old_work.mkdir()
    old_plan = {key: value for key, value in plan.items() if key not in {"incumbent_target", "joint_reserve_calibration"}}
    old_plan["stage"] = asdict(reserve)
    progressive.record(old_work / "progressive_plan.json", old_plan)
    assert progressive.registered_plan(tmp_path, old_work, state, settings, compute) == (old_plan, reserve)

    ceiling = progressive.dose_ceiling(plan, state, attempt=1)
    settled = {**previous, "dose_ceiling": ceiling}
    next_after_recovery = progressive.next_stage(settled, reserve.end, version=2, grow_dose=True)
    assert ceiling == stage.target and next_after_recovery.target == reserve.target
    assert progressive.dose_ceiling({}, {"deadline_policy": {"progressive": settled}}, attempt=0) == ceiling


def test_dose_growth_can_use_room_below_a_rejected_ceiling(progressive, tmp_path):
    prior = progressive.Stage(start=1073000, cuts=15, target=12672)
    request = {"version": 2, "candidate_first": True, "initial_cycle": 394}
    previous = {"stage": asdict(prior), "attempt": 0, "quality_streak": 1, "dose_ceiling": 14256,
                "registration_sha256": progressive.recipe_digest(request)}
    state = {"cycle": 398, "step": prior.end, "checkpoint": str(tmp_path / "accepted"), "accepted_at": time.time() - 10,
             "deadline_policy": {"progressive": previous}}
    settings = {"progressive_pruning": request, "mode": "moving", "prunable_weights": 295889472,
                "max_loss": .69, "min_top1": .835}
    compute = SimpleNamespace(deadline=time.time() + 7000, remaining_seconds=7000, checkpoint=lambda: 7000)
    work = tmp_path / "cycle_399/progressive_v2"
    work.mkdir(parents=True)
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    reserve = progressive.reserve_stage(stage, plan, control_passed=False)
    assert (plan["interpolated_dose"], stage.target, reserve.target) == (True, 13464, 12672)
    assert plan["joint_reserve_calibration"] is True and stage.control_key == reserve.control_key
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    assert progressive.dose_ceiling(plan, state, 1, {"candidate": {"passed": False}}) == 14256
    measured = {"candidate": {"passed": False, "checkpoint": "verified reject"}}
    assert progressive.dose_ceiling(plan, state, 1, measured) == 13464
    assert progressive.growth_target(reserve.target, 13464, interpolate=True) == reserve.target

    progressive.record(work / "progressive_plan.json", {**plan, "stage": {**plan["stage"], "target": 13465}})
    pending = {"deadline_policy": {"progressive": {"work": "progressive_v2"}}}
    with pytest.raises(ValueError, match="interpolated dose differs from the witnessed ceiling"):
        progressive.verify_pending(work.parent, state, pending, cutoff=compute.deadline)

    legacy = {key: value for key, value in plan.items()
              if key not in {"incumbent_target", "joint_reserve_calibration", "interpolated_dose"}}
    legacy["stage"] = asdict(reserve)
    progressive.record(work / "progressive_plan.json", legacy)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (legacy, reserve)


def test_wider_stage_registers_the_proven_shorter_reserve(progressive, tmp_path, monkeypatch):
    prior = progressive.Stage(start=1069750, cuts=15, target=14256)
    request = {"version": 2, "candidate_first": True, "initial_cycle": 394}
    previous = {"stage": asdict(prior), "attempt": 0, "quality_streak": 2,
                "registration_sha256": progressive.recipe_digest(request)}
    state = {"cycle": 397, "step": prior.end, "checkpoint": str(tmp_path / "accepted"), "accepted_at": time.time() - 10,
             "deadline_policy": {"progressive": previous}}
    settings = {"progressive_pruning": request, "mode": "moving", "prunable_weights": 295889472,
                "max_loss": .69, "min_top1": .835}
    compute = SimpleNamespace(deadline=time.time() + 7000, remaining_seconds=7000, checkpoint=lambda: 7000)
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=24 * 2**30))
    plan, stage = progressive.registered_plan(tmp_path, tmp_path, state, settings, compute)
    assert (stage.cuts, plan["incumbent_cuts"], stage.target) == (30, 15, 14256)
    assert plan["shared_reserve_calibration"] is True
    assert plan["wide_dose_growth"] is True
    for control_passed in (False, True):
        reserve = progressive.reserve_stage(stage, plan, control_passed)
        assert (reserve.start, reserve.cuts, reserve.end - reserve.start, reserve.nominal_net) == (stage.start, 15, 3250, 149685)
        assert reserve.control_key != stage.control_key
    assert progressive.registered_plan(tmp_path, tmp_path, state, settings, compute) == (plan, stage)
    assert progressive.minimum_arm_free(tmp_path, plan, stage, "candidate_0", moving=True) == progressive.WIDENED_MIN_FREE
    assert progressive.minimum_arm_free(tmp_path, plan, reserve, "candidate_1", moving=True) < progressive.WIDENED_MIN_FREE
    assert progressive.cut_ceiling(plan, state, attempt=0) is None
    assert progressive.cut_ceiling(plan, state, attempt=1, opening={"candidate": {"passed": False}}) is None
    rejection = {"candidate": {"passed": False, "checkpoint": "qualified checkpoint"}}
    assert progressive.cut_ceiling(plan, state, attempt=1, opening=rejection) == 30
    accepted_reserve = {**previous, "stage": asdict(reserve), "cut_ceiling": 30}
    assert progressive.next_stage(accepted_reserve, reserve.end, version=2, grow_dose=True).cuts == 15
    assert progressive.cut_ceiling({}, {"deadline_policy": {"progressive": accepted_reserve}}, attempt=0) == 30

    path = tmp_path / "progressive_plan.json"
    progressive.record(path, {**plan, "incumbent_cuts": 12})
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, tmp_path, state, settings, compute)
    legacy = {key: value for key, value in plan.items()
              if key not in {"incumbent_cuts", "shared_reserve_calibration", "wide_dose_growth"}}
    progressive.record(path, legacy)
    assert progressive.registered_plan(tmp_path, tmp_path, state, settings, compute) == (legacy, stage)
    legacy_reserve = progressive.reserve_stage(stage, legacy, control_passed=False)
    assert (legacy_reserve.cuts, legacy_reserve.target) == (30, 7128)

    short_clock = SimpleNamespace(deadline=compute.deadline, remaining_seconds=4800, checkpoint=lambda: 4800)
    low_space = tmp_path / "low_space"
    late = tmp_path / "late"
    low_space.mkdir()
    late.mkdir()
    deferred_late = progressive.registered_plan(tmp_path, late, state, settings, short_clock)
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=16 * 2**30))
    deferred_space = progressive.registered_plan(tmp_path, low_space, state, settings, compute)
    for deferred, saved_stage in (deferred_late, deferred_space):
        assert deferred["width_deferred"] and "incumbent_cuts" not in deferred
        assert saved_stage == reserve
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=24 * 2**30))
    assert progressive.registered_plan(tmp_path, low_space, state, settings, compute) == deferred_space


@pytest.mark.parametrize("version", [3, 4])
def test_compact_width_uses_two_qualified_windows_and_the_same_dose_reserve(progressive, tmp_path, monkeypatch, version):
    prior = progressive.Stage(start=1103250, cuts=4, target=12672, lr=1.9e-6, floor_lr=1.9e-6)
    namespace = progressive.PROGRESSIVE_WORK[version]
    request = {"version": version, "candidate_first": True, "initial_cycle": 398}
    previous = {"stage": asdict(prior), "attempt": 0, "quality_streak": 2, "work": namespace,
                "registration_sha256": progressive.recipe_digest(request)}
    if version == 3:
        previous["training_seed"] = 1
    state = {"cycle": 408, "step": prior.end, "checkpoint": str(tmp_path / "accepted"), "accepted_at": time.time() - 10,
             "deadline_policy": {"progressive": previous}}
    settings = {"progressive_pruning": request, "mode": "moving", "prunable_weights": 295889472,
                "max_loss": .69, "min_top1": .835}
    compute = SimpleNamespace(deadline=time.time() + 7000, remaining_seconds=7000, checkpoint=lambda: 7000)
    work = tmp_path / "cycle_409" / namespace
    work.mkdir(parents=True)
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=24 * 2**30))

    for ineligible in ({**previous, "quality_streak": 1}, {**previous, "attempt": 1}, {**previous, "cut_ceiling": 8}):
        assert progressive.next_stage(ineligible, prior.end, version=version, grow_compact=True).cuts == 4
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert (stage.cuts, stage.target, plan["incumbent_cuts"]) == (8, prior.target, 4)
    assert plan["compact_width_growth"] and plan["continuous_compact_recovery"] and plan["shared_reserve_calibration"]
    assert plan["bind_control_schedule"] is True
    assert "joint_reserve_calibration" not in plan
    assert plan.get("training_seed") == previous.get("training_seed")
    reserve = progressive.reserve_stage(stage, plan, control_passed=False)
    assert reserve == replace(prior, start=stage.start)
    assert stage.control_key != reserve.control_key
    same_endpoint = stage.end
    assert progressive.recovery_ceiling(reserve, plan) == same_endpoint
    primary_key = progressive.comparison_control_key(plan, stage, same_endpoint)
    reserve_key = progressive.comparison_control_key(plan, reserve, same_endpoint)
    assert primary_key != reserve_key
    assert primary_key == progressive.comparison_control_key(plan, replace(stage, target=stage.target // 2), same_endpoint)
    legacy = {key: value for key, value in plan.items() if key != "bind_control_schedule"}
    assert progressive.comparison_control_key(legacy, stage, same_endpoint) == progressive.comparison_control_key(
        legacy, reserve, same_endpoint)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    rejection = {"candidate": {"passed": False, "checkpoint": "verified reject"}}
    assert progressive.cut_ceiling(plan, state, attempt=1, opening=rejection) == 8

    short_plan = {**plan, "stage": asdict(reserve)}
    paired = {"candidate": {"window": [{"top1": top1} for top1 in (.8351, .8355, .8357)]},
              "paired": [{"top1_gap": -.001, "ce_gap": .001}] * 3}
    assert progressive.quality_streak(short_plan, {}, paired, 0) == 1
    assert progressive.quality_streak(short_plan, state, paired, 0) == 2
    assert progressive.quality_streak(short_plan, state, paired, 1) == 0
    assert progressive.quality_streak(short_plan, state, {**paired, "paired": [
        {"top1_gap": -.002, "ce_gap": .001}, *paired["paired"][1:],
    ]}, 0) == 0

    plan_file = work / "progressive_plan.json"
    progressive.record(plan_file, legacy)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (legacy, stage)
    progressive.record(plan_file, {**plan, "incumbent_cuts": 6})
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, work, state, settings, compute)
    proof = {"work": namespace}
    if "training_seed" in previous:
        proof["training_seed"] = previous["training_seed"]
    pending = {"deadline_policy": {"progressive": proof}}
    with pytest.raises(ValueError, match="differs from its registered reserve"):
        progressive.verify_pending(work.parent, state, pending, cutoff=compute.deadline)

    deferred_work = tmp_path / "deferred"
    deferred_work.mkdir()
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=16 * 2**30))
    deferred, short = progressive.registered_plan(tmp_path, deferred_work, state, settings, compute)
    assert short == reserve and deferred["width_deferred"] and deferred["compact_width_growth"]
    assert "incumbent_cuts" not in deferred and deferred["joint_reserve_calibration"] is True
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=24 * 2**30))
    assert progressive.registered_plan(tmp_path, deferred_work, state, settings, compute) == (deferred, short)


def test_wide_dose_can_grow_and_retain_a_verified_same_width_reserve(progressive, tmp_path):
    prior = progressive.Stage(start=1076250, cuts=30, target=7128)
    request = {"version": 2, "candidate_first": True, "initial_cycle": 394}
    registered = progressive.recipe_digest(request)
    previous = {"stage": asdict(prior), "attempt": 0, "quality_streak": 2, "wide_dose_growth": True,
                "registration_sha256": registered}
    state = {"cycle": 402, "step": prior.end, "checkpoint": str(tmp_path / "accepted"), "accepted_at": time.time() - 10,
             "deadline_policy": {"progressive": previous}}
    settings = {"progressive_pruning": request, "mode": "moving", "prunable_weights": 295889472,
                "max_loss": .69, "min_top1": .835}
    compute = SimpleNamespace(deadline=time.time() + 7000, remaining_seconds=7000, checkpoint=lambda: 7000)
    wide_options = {"version": 2, "grow_dose": True, "grow_wide": True}
    single = {**previous, "quality_streak": 1}
    unversioned = {key: value for key, value in previous.items() if key != "wide_dose_growth"}
    for unqualified in (single, unversioned):
        assert progressive.next_stage(unqualified, prior.end, **wide_options).target == 7128

    work = tmp_path / "cycle_403/progressive_v2"
    work.mkdir(parents=True)
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    reserve = progressive.reserve_stage(stage, plan, control_passed=False)
    assert (stage.cuts, stage.target, reserve.cuts, reserve.target) == (30, 8019, 30, 7128)
    assert stage.control_key == reserve.control_key and plan["joint_reserve_calibration"] is True
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
    strong = {"candidate": {"window": [{"top1": .838}] * 3}, "paired": [{"ce_gap": .002}] * 3}
    assert progressive.quality_streak(plan, state, strong, 0) == 1
    matching = {**previous, "quality_streak": 1, "stage": asdict(stage)}
    assert progressive.quality_streak(plan, {"deadline_policy": {"progressive": matching}}, strong, 0) == 2
    assert progressive.retains_wide_reserve(plan, 1)

    assert progressive.dose_ceiling(plan, state, 1, {"candidate": {"passed": False}}) is None
    rejection = {"candidate": {"passed": False, "checkpoint": "verified reject"}}
    ceiling = progressive.dose_ceiling(plan, state, 1, rejection)
    fallback = {**previous, "stage": asdict(reserve), "attempt": 1, "retained_wide_dose": True,
                "quality_streak": 0, "dose_ceiling": ceiling}
    assert ceiling == stage.target
    settled = progressive.next_stage(fallback, reserve.end, **wide_options)
    assert (settled.cuts, settled.target) == (30, 7128)
    qualified = {**fallback, "attempt": 0, "quality_streak": 2, "stage": asdict(settled)}
    assert progressive.next_stage(qualified, settled.end, **wide_options).target == 7128

    progressive.record(work / "progressive_plan.json", {**plan, "incumbent_target": 6500})
    pending = {"deadline_policy": {"progressive": {"work": "progressive_v2"}}}
    with pytest.raises(ValueError, match="wide dose reserve differs"):
        progressive.verify_pending(work.parent, state, pending, cutoff=compute.deadline)


@pytest.mark.parametrize("cuts,lower_width,protected_head", [(30, 15, False), (8, 4, False), (8, 4, True)])
def test_same_dose_reserve_uses_the_frozen_calibration_pack(progressive, tmp_path, monkeypatch, cuts, lower_width, protected_head):
    bounded = importlib.import_module("pruning_bounded")
    stage = progressive.Stage(start=1073000, cuts=cuts, target=14256)
    source = str(tmp_path / "accepted")
    plan = {"work": "progressive_v2" if cuts == 30 else "progressive_v3", "cycle": 398,
            "parent": source, "source": source, "stage": asdict(stage), "candidate_first": True,
            "incumbent_cuts": lower_width, "shared_reserve_calibration": True}
    if cuts == 8:
        plan["compact_width_growth"] = True
    pruning_config = Path("configs/prune_keep_classifier.yaml" if protected_head else "configs/prune_moving.yaml")
    groups = {"exclude_groups": ["stem", "classifier"]} if protected_head else {}
    if protected_head:
        plan.update(pruning_config=str(pruning_config), **groups)
    reserve = progressive.reserve_stage(stage, plan, control_passed=False)
    monkeypatch.setattr(progressive, "timed_phase", lambda *a: lambda: 90)
    monkeypatch.setattr(progressive, "check_resources", lambda *a, **k: None)
    launches = []

    def run_script(script, flag, parent, output_flag, path, *args, **kwargs):
        assert (script, flag, parent, output_flag) == ("scripts/pruning_reconstruction.py", "--checkpoint", source, "--output")
        assert args[args.index("--pruning-config") + 1] == pruning_config.resolve()
        launches.append(path)
        path.touch()
        progressive.record(path.with_suffix(".json"), {
            "source": source, "target": stage.target, "budget": progressive.SIGNED_BUDGET, "risk_cap": progressive.RISK_CAP,
            "block": True, "curvature": True, "model_drop_rate": .2, "label_smoothing": 0., "train_img_size": 224,
            "row_cut_fraction": .005, "first_row_cut_fraction_max": .02, "emphasize_signed_strength": True,
            "minimize_signed_spend": True, "signed_spend_margin": progressive.SIGNED_MARGIN, "activation_residual": True,
            "layer_costs": {}, "training_images": 8000, "training_screen": {"images": 1024},
            "pruning_config": str(pruning_config.resolve()), "sha256": "frozen", **groups,
            "initial_cut": {"pos_n": stage.target, "pos_sum": .004},
        })

    monkeypatch.setattr(bounded, "run_script", run_script)
    first = progressive.calibration(tmp_path, tmp_path, plan, stage, None, "calibration_0")
    assert first.get("exclude_groups") == groups.get("exclude_groups")
    if protected_head:
        assert progressive.arm_inputs(plan, stage, "candidate_0", moving=True)["prune.exclude_groups"] == groups["exclude_groups"]
        campaign = importlib.import_module("pruning_campaign")

        class LaunchObserved(Exception):
            pass

        def verify_launch(script, *args, **kwargs):
            assert script == "scripts/train.py"
            assert "prune.exclude_groups=['stem', 'classifier']" in args
            raise LaunchObserved

        monkeypatch.setattr(campaign, "RUNS", tmp_path)
        monkeypatch.setattr(campaign, "run_script", verify_launch)
        options = progressive.training_options(stage, {**plan, "max_loss": .69, "min_top1": .835}, cut=first)
        with pytest.raises(LaunchObserved):
            campaign.ensure_training("candidate", Path(source), None, stage.end, stage.end - stage.start,
                                     moving_budget=progressive.SIGNED_BUDGET, lr=stage.lr, **options)
    for _ in range(2):
        assert progressive.calibration(tmp_path, tmp_path, plan, reserve, None, "calibration_1") == first
    assert launches == [tmp_path / "calibration_0/calibration.pt"]
    assert not (tmp_path / "calibration_1").exists()
    incompatible = progressive.Stage(start=reserve.start, cuts=15, target=12672)
    with pytest.raises(ValueError, match="registered reserve at the same dose"):
        progressive.calibration(tmp_path, tmp_path, plan, incompatible, None, "calibration_1")


def test_joint_layer_capped_calibration_reuses_the_fifteen_cut_opening(progressive, tmp_path, monkeypatch):
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    bounded = importlib.import_module("pruning_bounded")
    stage = progressive.Stage(start=1105000, cuts=8, target=19008)
    reserve = replace(stage, cuts=15, target=12672)
    source = str(tmp_path / "warm")
    plan = {"work": "progressive_v3", "cycle": 407, "parent": source, "source": source, "stage": asdict(stage),
            "candidate_first": True, "joint_cadence_target": reserve.target, "max_layer_cut_fraction": .12}
    primary = tmp_path / f"calibration_{batch.CAPPED_ATTEMPT}/calibration.pt"
    secondary = tmp_path / f"calibration_{batch.CADENCE_ATTEMPT}/calibration.pt"
    monkeypatch.setattr(progressive, "timed_phase", lambda *a: lambda: 90)
    monkeypatch.setattr(progressive, "check_resources", lambda *a, **k: None)
    launches = []

    def run_script(script, flag, parent, output_flag, path, *args, timeout):
        launches.append(path)
        assert path == primary and parent == source and "--calibrated-allocation" in args
        assert args[args.index("--max-layer-cut-fraction") + 1] == .12
        assert args[args.index("--also") + 1:] == (secondary, progressive.SIGNED_BUDGET, reserve.target, progressive.RISK_CAP)
        for output, target in ((primary, stage.target), (secondary, reserve.target)):
            output.write_bytes(b"frozen capped selection")
            progressive.record(output.with_suffix(".json"), {
                "source": source, "target": target, "budget": progressive.SIGNED_BUDGET, "risk_cap": progressive.RISK_CAP,
                "block": True, "curvature": True, "model_drop_rate": .2, "label_smoothing": 0., "train_img_size": 224,
                "row_cut_fraction": .005, "first_row_cut_fraction_max": .02, "max_layer_cut_fraction": .12,
                "emphasize_signed_strength": True, "minimize_signed_spend": True, "signed_spend_margin": progressive.SIGNED_MARGIN,
                "activation_residual": True, "layer_costs": {}, "training_images": 8000, "training_screen": {"images": 1024},
                "pruning_config": str(Path("configs/prune_moving.yaml").resolve()), "sha256": output.parent.name,
                "initial_cut": {"pos_n": target, "pos_sum": .004},
            })

    monkeypatch.setattr(bounded, "run_script", run_script)
    first = progressive.calibration(tmp_path, tmp_path, plan, stage, None, primary.parent.name)
    reserve_plan = {**plan, "stage": asdict(reserve)}
    second = progressive.calibration(tmp_path, tmp_path, reserve_plan, reserve, None, secondary.parent.name)
    assert (first["pack"], second["pack"]) == (str(primary), str(secondary))
    assert first["sha256"] != second["sha256"] and first["max_layer_cut_fraction"] == second["max_layer_cut_fraction"] == .12
    assert launches == [primary]


@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize("cuts,incumbent_target", [(4, None), (15, 12672)])
def test_joint_progressive_calibration_reuses_the_independently_screened_reserve(
    progressive, tmp_path, monkeypatch, interrupt, cuts, incumbent_target,
):
    bounded = importlib.import_module("pruning_bounded")
    stage = progressive.Stage(start=1073000, cuts=cuts, target=25344 if cuts == 4 else 14256)
    source = str(tmp_path / "accepted")
    plan = {"work": "progressive_v3" if cuts == 4 else "progressive_v2", "cycle": 398,
            "parent": source, "source": source, "stage": asdict(stage),
            "candidate_first": True, "joint_reserve_calibration": True}
    if incumbent_target is not None:
        plan["incumbent_target"] = incumbent_target
    reserve = progressive.reserve_stage(stage, plan, control_passed=False)
    assert reserve.target == 12672
    monkeypatch.setattr(progressive, "timed_phase", lambda *a: lambda: 90)
    monkeypatch.setattr(progressive, "check_resources", lambda *a, **k: None)
    primary = tmp_path / "calibration_0/calibration.pt"
    other = tmp_path / "calibration_1/calibration.pt"
    launches = []

    def save(path, target):
        path.write_bytes(b"frozen selection")
        progressive.record(path.with_suffix(".json"), {
            "source": source, "target": target, "budget": progressive.SIGNED_BUDGET, "risk_cap": progressive.RISK_CAP,
            "block": True, "curvature": True, "model_drop_rate": .2, "label_smoothing": 0., "train_img_size": 224,
            "row_cut_fraction": .005, "first_row_cut_fraction_max": .02, "emphasize_signed_strength": True,
            "minimize_signed_spend": True, "signed_spend_margin": progressive.SIGNED_MARGIN, "activation_residual": True,
            "layer_costs": {}, "training_images": 8000, "training_screen": {"images": 1024},
            "pruning_config": str(Path("configs/prune_moving.yaml").resolve()), "sha256": path.parent.name,
            "initial_cut": {"pos_n": target, "pos_sum": .004},
        })

    def run_script(script, flag, parent, output_flag, path, *args, timeout):
        assert path == primary and parent == source and "--calibrated-allocation" in args
        launches.append(path)
        if len(launches) == 1:
            flag = args.index("--also")
            assert args[flag + 1:] == (other, progressive.SIGNED_BUDGET, reserve.target, progressive.RISK_CAP)
            save(other, reserve.target)
            if interrupt:
                raise progressive.TrialTimeLimit("interrupted after publishing the reserve")
        else:
            assert "--also" not in args
        save(path, stage.target)

    monkeypatch.setattr(bounded, "run_script", run_script)
    if interrupt:
        with pytest.raises(progressive.TrialTimeLimit, match="interrupted"):
            progressive.calibration(tmp_path, tmp_path, plan, stage, None, "calibration_0")
    first = progressive.calibration(tmp_path, tmp_path, plan, stage, None, "calibration_0")
    second = progressive.calibration(tmp_path, tmp_path, plan, reserve, None, "calibration_1")
    assert first["pack"] == str(primary) and second["pack"] == str(other)
    assert first["sha256"] != second["sha256"]
    assert launches == [primary] * (1 + interrupt)

    receipt = progressive.read(other.with_suffix(".json"))
    retry = replace(reserve, lr=stage.lr, floor_lr=stage.floor_lr)
    retry_plan = {**plan, "stage": asdict(retry), "reused_reserve_calibration_sha256": progressive.recipe_digest(receipt)}
    assert progressive.calibration(tmp_path, tmp_path, retry_plan, retry, None, "calibration_reanchor") == second
    assert not (tmp_path / "calibration_reanchor").exists()
    allocation = tmp_path / "allocation"
    allocation.mkdir()
    capped = {**plan, "live_stage2_cut_fraction": .18,
              "reused_primary_calibration_sha256": progressive.recipe_digest(progressive.read(primary.with_suffix(".json")))}
    assert progressive.calibration(tmp_path, allocation, capped, stage, None, "calibration_allocation") == {
        **first, "live_stage2_cut_fraction": .18,
    }
    assert not (allocation / "calibration_allocation").exists()
    compact = replace(stage, cuts=8)
    assert progressive.calibration(tmp_path, tmp_path, capped, compact, None, "calibration_compact") == {
        **first, "live_stage2_cut_fraction": .18,
    }
    assert not (tmp_path / "calibration_compact").exists()
    progressive.record(other.with_suffix(".json"), {**receipt, "sha256": "different"})
    with pytest.raises(ValueError, match="requires the complete registered reserve calibration"):
        progressive.calibration(tmp_path, tmp_path, retry_plan, retry, None, "calibration_reanchor")
    other.with_suffix(".json").unlink()
    with pytest.raises(ValueError, match="requires the complete registered reserve calibration"):
        progressive.calibration(tmp_path, tmp_path, retry_plan, retry, None, "calibration_reanchor")
    assert launches == [primary] * (1 + interrupt)


def test_short_stages_keep_the_recent_witnessed_reserve(progressive, tmp_path):
    request = {"version": 2, "candidate_first": True, "initial_cycle": 394}
    registration = progressive.recipe_digest(request)
    settings = {"progressive_pruning": request, "mode": "moving", "prunable_weights": 295889472,
                "max_loss": .69, "min_top1": .835}
    deadline = time.time() + 7000
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=7000, checkpoint=lambda: 7000)
    step, source = 1066500, str(tmp_path / "initial")
    states = {}
    for cycle, target in ((396, 12672), (397, 14256), (398, 14256)):
        stage = progressive.Stage(start=step, cuts=15, target=target)
        work = tmp_path / f"cycle_{cycle:03d}"
        work.mkdir()
        tip = str(tmp_path / f"candidate_{cycle}" / f"step_{stage.end:08d}")
        proof = {"stage": asdict(stage), "attempt": 0, "quality_streak": 0, "registration_sha256": registration}
        state = {"cycle": cycle, "step": stage.end, "checkpoint": tip, "previous_checkpoint": source,
                 "accepted_at": deadline - 7100 + cycle - 396, "deadline_policy": {"progressive": proof}}
        progressive.record(work / "accepted.json", state)
        assert progressive.committed_before(work, state, deadline, filename=progressive.COMMIT, check_rename_time=True)
        states[cycle] = state
        step, source = stage.end, tip

    for cycle in (397, 398):
        state = states[cycle]
        work = tmp_path / f"carry_{cycle + 1}"
        work.mkdir()
        plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
        assert (stage.cuts, stage.target, plan["incumbent_target"], plan["incumbent_from_cycle"]) == (15, 14256, 12672, 396)
        reserve = progressive.reserve_stage(stage, plan, control_passed=False)
        assert reserve.nominal_net == 133050 and stage.control_key == reserve.control_key
        assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (plan, stage)
        interrupted = {"candidate": {"passed": False, "reason": "Timeout"}}
        rejected = {"candidate": {"passed": False, "checkpoint": "candidate checkpoint"}}
        assert progressive.dose_ceiling(plan, state, attempt=1, opening=interrupted) is None
        assert progressive.dose_ceiling(plan, state, attempt=1, opening=rejected) == 14256

    cycle_work = tmp_path / "cycle_399"
    pending_work = cycle_work / "progressive_v2"
    pending_work.mkdir(parents=True)
    progressive.record(pending_work / "progressive_plan.json", {**plan, "incumbent_from_cycle": 397})
    pending = {"deadline_policy": {"progressive": {"work": "progressive_v2"}}}
    with pytest.raises(ValueError, match="carried dose differs"):
        progressive.verify_pending(cycle_work, state, pending, cutoff=deadline)

    witness = tmp_path / "cycle_396" / progressive.COMMIT
    progressive.record(witness, {**progressive.read(witness), "receipt_sha256": "wrong"})
    with pytest.raises(ValueError, match="changed on resume"):
        progressive.registered_plan(tmp_path, work, state, settings, compute)
    legacy = {key: value for key, value in plan.items()
              if key not in {"incumbent_target", "incumbent_from_cycle", "joint_reserve_calibration"}}
    progressive.record(work / "progressive_plan.json", legacy)
    assert progressive.registered_plan(tmp_path, work, state, settings, compute) == (legacy, stage)
    assert progressive.reserve_stage(stage, legacy, False).target == 7128


@pytest.mark.parametrize("historical", [False, True])
def test_larger_dose_and_incumbent_share_one_exact_reference_across_restarts(progressive, tmp_path, monkeypatch, historical):
    stage = progressive.Stage(start=1069750, cuts=15, target=14256)
    plan = {"candidate_first": True, "incumbent_target": 12672}
    if historical:
        plan["incumbent_from_cycle"] = 396
    reserve = progressive.reserve_stage(stage, plan, control_passed=True)
    calls = []

    def measure(root, work, plan, recipe, compute, label, *, cut=None):
        calls.append((label, recipe.target))
        return {"passed": True, "target": recipe.target}

    def decision(root, plan, state, recipe, candidate, control):
        return {"passed": recipe.target == reserve.target, "candidate": candidate, "control": control}

    monkeypatch.setattr(progressive, "calibration", lambda *a: {"pack": "signed.pt"})
    monkeypatch.setattr(progressive, "measure_arm", measure)
    monkeypatch.setattr(progressive, "verify_decision", decision)
    for _ in range(2):
        first = progressive.run_attempt(tmp_path, tmp_path, plan, {}, stage, None, 0)
        second = progressive.run_attempt(tmp_path, tmp_path, plan, {}, reserve, None, 1)
        assert not first["passed"] and second["passed"]
        assert first["control"] == second["control"]
    assert calls == [("candidate_0", 14256), (f"control_{stage.control_key}", 14256), ("candidate_1", 12672)]


@pytest.mark.parametrize("outcome", ["match", "checkpoint_changed", "low_memory", "paired_rejection"])
def test_candidate_dose_is_verified_during_control_with_serial_fallback(progressive, tmp_path, monkeypatch, outcome):
    worker = importlib.import_module("pruning_progressive_dose")
    stage = progressive.Stage(start=1069750, cuts=15, target=12672)
    parent = tmp_path / "parent/ckpt/step_01069750"
    candidate = tmp_path / "candidate/ckpt" / f"step_{stage.end:08d}"
    for path in (parent / "halt.pt", candidate / "halt.pt", candidate / "model.pt", candidate.parents[1] / "metrics.jsonl"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    plan = {"work": "progressive_v3", "candidate_first": True, "deadline": time.time() + 6000, "parent": str(parent)}
    state = {"live_weights": 60_000_000}
    scanned = []

    def launch(command, **options):
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert json.loads(command[-1])["checkpoint"] == str(candidate)
        scanned.append("overlap")
        return SimpleNamespace(poll=lambda: 0, stdout=StringIO(json.dumps([stage.nominal_net] * 2)))

    read_text = Path.read_text

    def memory(path, *args, **kwargs):
        if path == Path("/proc/meminfo"):
            available = 6 if outcome == "low_memory" else 10
            return f"MemAvailable: {available * 2**20} kB\n"
        return read_text(path, *args, **kwargs)

    def measure(root, work, plan, stage, compute, label, *, cut=None, on_metric=None):
        if cut is not None:
            return {"passed": True, "checkpoint": str(candidate)}
        on_metric({"step": stage.start + 750})
        assert scanned == ([] if outcome == "low_memory" else ["overlap"])
        if outcome == "checkpoint_changed":
            (candidate / "model.pt").write_bytes(b"new image")
        return {"passed": True, "checkpoint": str(tmp_path / "reference")}

    def arm(root, plan, stage, receipt, *, moving):
        top1 = .85 if outcome == "paired_rejection" and not moving else .837
        return {step: {"step": step, "top1": top1, "loss": .63} for step in stage.window}, None

    def serial(*args):
        scanned.append("serial")
        return stage.nominal_net, stage.nominal_net

    monkeypatch.setattr(Path, "read_text", memory)
    monkeypatch.setattr(worker.subprocess, "Popen", launch)
    monkeypatch.setattr(progressive, "calibration", lambda *a: {"pack": "signed.pt"})
    monkeypatch.setattr(progressive, "measure_arm", measure)
    monkeypatch.setattr(progressive, "verify_arm", arm)
    monkeypatch.setattr(progressive, "verify_dose", serial)
    result = progressive.run_attempt(tmp_path, tmp_path, plan, state, stage, None, 0)
    expected = ["serial"] if outcome == "low_memory" else ["overlap"]
    if outcome == "checkpoint_changed":
        expected.append("serial")
    assert scanned == expected
    assert result["net"] == stage.nominal_net
    assert result["passed"] is (outcome != "paired_rejection")


@pytest.mark.parametrize("cuts,checkpoint_every,dose_at,prefetch_at,stop_at", [
    (4, 1250, 300, 550, 1050),
    (4, 1000, 300, 550, 800),
    (8, 1750, 300, 550, 1550),
    (15, 2000, 750, 1050, 1800),
])
def test_prefetch_waits_for_dose_and_ends_before_checkpoint_write(
    progressive, tmp_path, monkeypatch, cuts, checkpoint_every, dose_at, prefetch_at, stop_at,
):
    worker = importlib.import_module("pruning_progressive_dose")
    stage = progressive.Stage(start=1000, cuts=cuts, target=12672)
    candidate = tmp_path / "candidate" / "ckpt" / f"step_{stage.end:08d}"
    cache = tmp_path / "cache"
    dose = SimpleNamespace(returncode=None, stdout=StringIO("[133050, 133050]"))
    dose.poll = lambda: dose.returncode
    launches, stops = [], []

    def wait(*, timeout):
        stops.append(timeout)
        raise subprocess.TimeoutExpired("prefetch", timeout)

    prefetch = SimpleNamespace(poll=lambda: None, send_signal=stops.append, wait=wait, kill=lambda: stops.append("kill"))

    def launch(command, **options):
        assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
        launches.append(command)
        return prefetch if "--stage-branch" in command else dose

    monkeypatch.setattr(worker, "enough_background_memory", lambda: True)
    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(Popen=launch, TimeoutExpired=subprocess.TimeoutExpired,
                                                             PIPE=subprocess.PIPE))
    monkeypatch.setattr(worker.CandidateDoseVerification, "signature", lambda _: ("immutable",))
    plan = {"deadline": time.time() + 3600, "parent": str(tmp_path / "parent"), "checkpoint_every": checkpoint_every}
    with worker.CandidateDoseVerification(plan, {"live_weights": 60_000_000}, stage, candidate, prefetch_cache=cache) as verifier:
        verifier.observe({"step": stage.start + dose_at - 50})
        assert not launches
        verifier.observe({"step": stage.start + dose_at})
        verifier.observe({"step": stage.start + prefetch_at})
        assert len(launches) == 1
        dose.returncode = 0
        verifier.observe({"step": stage.start + prefetch_at + 50})
        verifier.observe({"step": stage.start + prefetch_at + 100})
        assert len(launches) == 2
        assert launches[1][-3:] == ["--stage-branch", str(candidate), str(cache)]
        verifier.observe({"step": stage.start + stop_at - 50})
        assert not stops
        verifier.observe({"step": stage.start + stop_at})
        assert stops == [signal.SIGINT, .25, "kill"]
        assert verifier.verified() == (133050, 133050)
    assert stops == [signal.SIGINT, .25, "kill"]


@pytest.mark.parametrize("outcome", ["base", "extended", "shifted", "missed shift", "infeasible", "last check missed"])
@pytest.mark.parametrize("single_opening", [False, True])
def test_compact_pair_holds_shared_parent_only_for_the_feasible_control(progressive, tmp_path, monkeypatch, outcome, single_opening):
    stage = progressive.Stage(start=1116750, cuts=1 if single_opening else 4, target=23760)
    source = str(tmp_path / "accepted")
    attempt = "opening" if single_opening else 0
    plan = {"work": "progressive_v3", "cycle": 411, "candidate_first": True,
            "continuous_compact_recovery": True, "parent": source, "source": source,
            "max_loss": .69, "min_top1": .835, "deadline": time.time() + 3600}
    if not single_opening:
        plan["four_cut_tail"] = True
    events = []
    receipt = {"source": source, "files": {}}
    observations = {}
    passed = outcome in ("base", "extended", "shifted", "missed shift")
    endpoint = stage.end + {"extended": 500, "shifted": 250, "missed shift": 250}.get(outcome, 0)
    can_warm = outcome != "infeasible"

    class Pages:
        def __init__(self, path, cache, deadline):
            assert (path, deadline) == (Path(source), plan["deadline"])
            self.arm = "candidate" if not events else "control"
            self.closed = False

        def start(self):
            events.append(f"{self.arm}_warm")

        def ready(self):
            events.append(f"{self.arm}_resident")
            return receipt

        def close(self):
            if not self.closed:
                events.append(f"{self.arm}_released")
                self.closed = True

    def holdout(run, *, through_step):
        assert run.name.endswith(f"_candidate_{attempt}")
        return {step: row for step, row in observations.items() if step <= through_step}

    def observed(step, top1, loss=.631):
        observations[step] = {"evaluator": "deterministic_eager", "loss": loss, "top1": top1}

    def measure(root, work, plan, stage, compute, label, *, cut=None, on_metric=None, **options):
        if cut is not None:
            expected = {"resident_branch": receipt}
            if single_opening:
                expected["watch_terminal_from"] = stage.end - 200
            assert options == expected
            assert events == ["candidate_warm", "candidate_resident"]
            on_metric({"kind": "train", "step": stage.end - 100, "t": time.time() - 10})
            assert events[-1] == "candidate_resident"
            on_metric({"kind": "init", "step": stage.start, "t": time.time()})
            assert events[-1] == "candidate_released"
            prefix_loss = .69 if outcome in ("shifted", "missed shift") else .631
            observed(stage.end - 500, .8356, prefix_loss)
            observed(stage.end - 250, .8345 if outcome in ("extended", "infeasible") else .8352, prefix_loss)
            on_metric({"kind": "train", "step": stage.end - 100, "t": time.time()})
            if outcome == "extended":
                assert events[-1] == "candidate_released"
                observed(stage.end, .835)
                on_metric({"kind": "train", "step": stage.end + 150, "t": time.time()})
                assert events[-1] == "candidate_released"
                observed(stage.end + 250, .8352)
                on_metric({"kind": "train", "step": stage.end + 500, "t": time.time()})
            if outcome in ("shifted", "missed shift"):
                assert events[-1] == "control_warm"
                observed(stage.end, .835, .70)
            if outcome == "shifted":
                on_metric({"kind": "train", "step": stage.end + 100, "t": time.time()})
                assert events[-2:] == ["control_released", "control_warm"]
            return {"passed": passed, "endpoint": endpoint}
        if outcome == "missed shift":
            assert options == {"control_end": endpoint} and on_metric is None
            assert events[-2:] == ["control_warm", "control_released"]
            return {"passed": True, "endpoint": endpoint}
        assert options == {"control_end": endpoint, "resident_branch": receipt}
        assert events[-2:] == ["control_warm", "control_resident"]
        on_metric({"kind": "init", "step": stage.start})
        assert events[-1] == "control_released"
        return {"passed": True, "endpoint": endpoint}

    def calibrate(*_, on_metric):
        on_metric({"kind": "calibration_restored", "step": stage.start})
        return {"pack": "signed.pt"}

    monkeypatch.setattr(progressive, "BranchPages", Pages)
    monkeypatch.setattr(progressive, "calibration", calibrate)
    monkeypatch.setattr(progressive, "holdout", holdout)
    monkeypatch.setattr(progressive, "measure_arm", measure)
    monkeypatch.setattr(progressive, "verify_decision", lambda *a, **kw: {"passed": passed})

    assert progressive.run_attempt(tmp_path, tmp_path, plan, {}, stage, None, attempt) == {"passed": passed}
    expected = ["candidate_warm", "candidate_resident", "candidate_released"]
    if outcome == "shifted":
        expected.extend(["control_warm", "control_released"])
    if can_warm:
        expected.append("control_warm")
        if passed and outcome != "missed shift":
            expected.append("control_resident")
        expected.append("control_released")
    assert events == expected


@pytest.mark.parametrize("same_accepted_parent", [True, False])
def test_joint_reserve_reuses_pages_after_primary_rejection_and_reload(progressive, tmp_path, monkeypatch, same_accepted_parent):
    stage = progressive.Stage(start=1116750, cuts=4, target=23760)
    source = str(tmp_path / "accepted")
    plan = {"work": "progressive_v3", "cycle": 411, "four_cut_tail": True, "candidate_first": True,
            "continuous_compact_recovery": True, "joint_reserve_calibration": True, "parent": source, "source": source,
            "max_loss": .69, "min_top1": .835, "deadline": time.time() + 3600}
    state = {"checkpoint": source}
    receipt = {"source": source, "files": {}}
    warmed = []
    run = tmp_path / "fast_c411_progressive_v3_candidate_0"
    run.mkdir()
    metrics = run / "metrics.jsonl"

    class Pages:
        def __init__(self, path, cache, deadline):
            self.closed = False
            assert (path, deadline) == (Path(source), plan["deadline"])

        def start(self):
            warmed.append(self)

        def close(self):
            self.closed = True

        def ready(self):
            return receipt

    def calibration(*_, on_metric=None):
        if on_metric is not None:
            on_metric({"kind": "calibration_restored", "step": stage.start})
        return {"pack": "signed.pt"}

    def measure(root, work, plan, stage, compute, label, *, cut, on_metric=None, **options):
        if label == "candidate_1":
            assert len(warmed) == 2 and all(holder.closed for holder in warmed)
            assert options == ({"resident_branch": receipt} if same_accepted_parent else {})
            assert on_metric is None
            return {"passed": False}
        assert options == {"resident_branch": receipt, "watch_terminal_from": stage.end - 200}
        on_metric({"kind": "prune", "step": stage.start, "t": time.time()})
        assert len(warmed) == 1 and warmed[0].closed
        for status, when in (("trend_stop", time.time() - 10.), ("continue", time.time())):
            metrics.write_text(json.dumps({"kind": "recovery_decision", "step": stage.end, "t": when, "status": status}) + "\n")
            on_metric({"kind": "tracker", "step": stage.end, "t": time.time()})
            assert len(warmed) == 1
        metrics.write_text(json.dumps({"kind": "recovery_decision", "step": stage.end, "t": time.time(),
                                       "status": "trend_stop"}) + '\n{"partial":')
        on_metric({"kind": "tracker", "step": stage.end, "t": time.time()})
        assert len(warmed) == 2 and not warmed[1].closed
        return {"passed": False, "endpoint": stage.end}

    monkeypatch.setattr(progressive, "BranchPages", Pages)
    monkeypatch.setattr(progressive, "resident_branch_hint", lambda path: receipt if path == Path(source) else None)
    monkeypatch.setattr(progressive, "calibration", calibration)
    monkeypatch.setattr(progressive, "measure_arm", measure)
    monkeypatch.setattr(progressive, "verify_decision", lambda *a, **kw: {"passed": False})
    assert progressive.run_attempt(tmp_path, tmp_path, plan, state, stage, None, 0) == {"passed": False}
    reserve_parent = state if same_accepted_parent else {"checkpoint": "another accepted checkpoint"}
    reserve = progressive.reserve_stage(stage, plan, False)
    assert progressive.run_attempt(tmp_path, tmp_path, plan, reserve_parent, reserve, None, 1) == {"passed": False}


def test_parent_page_holder_starts_once(progressive, tmp_path, monkeypatch):
    worker = importlib.import_module("pruning_progressive_dose")
    launches = []
    holder = worker.BranchPages(tmp_path / "source", tmp_path / "cache", time.time() + 3600)
    monkeypatch.setattr(worker, "enough_background_memory", lambda: True)
    monkeypatch.setattr(worker.subprocess, "Popen", lambda command, **options: launches.append((command, options)))
    holder.start()
    holder.start()
    (command, options), = launches
    assert command[-4:-1] == ["--hold-parent", str(holder.source), str(holder.cache)]
    assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""


def test_parent_page_holder_prioritizes_mask_then_optimizer(progressive, tmp_path, monkeypatch, capsys):
    worker = importlib.import_module("pruning_progressive_dose")
    branch_cache = importlib.import_module("sparsify.train.branch_cache")
    source = tmp_path / "source"
    source.mkdir()
    for name in branch_cache.FILES:
        (source / name).write_bytes(b"component")
    identity = branch_cache._identities(source)
    monkeypatch.setattr(branch_cache, "windows_branch_identity", lambda _: identity)
    monkeypatch.setattr(branch_cache, "cached_branch_files", lambda *a, **kw: {})
    monkeypatch.setattr(worker, "select", lambda *_: ([], [], []))
    monkeypatch.setattr(worker, "enough_background_memory", lambda _: True)
    mapped = []
    mmap_file = worker.mmap.mmap

    def observe(fd, *args, **kwargs):
        mapped.append(Path(os.readlink(f"/proc/self/fd/{fd}")).name)
        return mmap_file(fd, *args, **kwargs)

    monkeypatch.setattr(worker.mmap, "mmap", observe)
    assert worker.hold_branch_pages(source, tmp_path / "cache", time.time() + 3600) == 0
    assert mapped == ["halt.pt", "optimizer.pt"]
    assert json.loads(capsys.readouterr().out) == {"source": str(source), "files": identity}


@pytest.mark.parametrize("witness", [False, True])
def test_promotes_only_the_published_checkpoint_after_cutoff_witness(progressive, tmp_path, monkeypatch, witness):
    deadline = time.time() + 3600
    stage = progressive.Stage(start=1000, cuts=15, target=12672)
    parent = str(tmp_path / "parent")
    candidate = str(tmp_path / "candidate")
    plan = {"work": "progressive_v3", "candidate_first": True, "parent": parent, "source": parent,
            "registration_sha256": "test", "deadline": deadline, "total": 295889472,
            "max_loss": .69, "min_top1": .835, "clock": {}}
    state = {"cycle": 403, "live_weights": 60_000_000}
    passed = {"passed": True, "candidate": {"checkpoint": candidate, "window": []}, "net": 133050, "paired": []}
    accepted = {"checkpoint": candidate}
    events = []

    def publish(*args):
        assert args[-2]["checkpoint"] == candidate
        events.append("published")
        return accepted

    def cutoff_witness(work, row, at, **options):
        assert work == tmp_path and row == accepted and at == deadline
        assert options["filename"] == progressive.COMMIT and options["check_rename_time"]
        events.append("witness")
        return witness

    def promote(source, cache):
        assert source == Path(candidate) and cache == progressive.native_branch_cache(tmp_path)
        events.append("promotion")
        return False

    publisher = importlib.import_module("pruning_deadline")
    monkeypatch.setattr(publisher, "publish", publish)
    monkeypatch.setattr(publisher, "recent", lambda *a: [])
    monkeypatch.setattr(progressive, "registered_plan", lambda *a: (plan, stage))
    monkeypatch.setattr(progressive, "primary_attempt", lambda *a: passed)
    monkeypatch.setattr(progressive, "pace_evidence", lambda *a: [])
    monkeypatch.setattr(progressive, "committed_before", cutoff_witness)
    monkeypatch.setattr(progressive, "promote_prefetched_branch_files", promote)
    settings = {"progressive_pruning": {"version": 3}}
    if witness:
        assert progressive.run_cycle(tmp_path, tmp_path, state, settings, None) == accepted
        assert events == ["published", "witness", "promotion"]
    else:
        with pytest.raises(progressive.DeadlineReached, match="missed the cutoff witness"):
            progressive.run_cycle(tmp_path, tmp_path, state, settings, None)
        assert events == ["published", "witness"]


def test_failed_primary_recovery_releases_only_verified_rejections(progressive, tmp_path, monkeypatch):
    rescue = importlib.import_module("pruning_progressive_rescue")
    stage = progressive.Stage(start=1_097_250, cuts=15, target=12672)
    parent = tmp_path / "accepted" / f"step_{stage.start:08d}"
    parent.mkdir(parents=True)
    state = {"cycle": 404, "checkpoint": str(parent)}
    plan = {"work": "progressive_v3", "cycle": 405, "parent": str(parent), "source": str(parent)}
    work = tmp_path / "cycle_405/progressive_v3"
    work.mkdir(parents=True)
    name = progressive.arm_name(tmp_path, plan, "candidate_0", moving=True)
    run = tmp_path / name
    checkpoint = run / "ckpt" / f"step_{stage.window[1]:08d}"
    checkpoint.mkdir(parents=True)
    metrics = run / "metrics.jsonl"
    metrics.write_text("measured rejection\n")
    candidate = {"passed": False, "checkpoint": str(checkpoint)}
    result = {"passed": False, "candidate": candidate, "control": progressive.SKIPPED_CONTROL,
              "plan_sha256": progressive.recipe_digest(plan), "stage": asdict(stage)}
    progressive.record(tmp_path / "accepted.json", state)
    progressive.record(work / "progressive_candidate_0.json", candidate)
    progressive.record(work / "progressive_attempt_0.json", result)
    verified = [False]
    checked = []

    def retire(*args, attempt):
        assert args == (tmp_path, work, state, plan, stage, result) and attempt == 0
        return verified[0]

    def verify(*args):
        checked.append(checkpoint.exists())
        return result

    monkeypatch.setattr(rescue, "retire_failed_rescue_candidate", retire)
    monkeypatch.setattr(progressive, "verify_decision", verify)
    assert not progressive.reclaim_failed_primary_recovery(tmp_path, work, plan, state, stage, result)
    assert checkpoint.is_dir() and not checked
    verified[0] = True
    with monkeypatch.context() as changes:
        changes.setattr(rescue, "keep_failed_primary_recovery", lambda *a: True)
        assert not progressive.reclaim_failed_primary_recovery(tmp_path, work, plan, state, stage, result)
    assert checkpoint.is_dir() and not checked
    assert progressive.reclaim_failed_primary_recovery(tmp_path, work, plan, state, stage, result)
    assert not checkpoint.exists() and metrics.is_file() and parent.is_dir()
    assert progressive.reclaim_failed_primary_recovery(tmp_path, work, plan, state, stage, result)
    assert checked == [True]
    assert progressive.read(work / "progressive_rejected_rotation.json") == {
        "checkpoint": str(checkpoint), "result_sha256": progressive.recipe_digest(result),
    }


def test_new_reserve_recovery_reuses_an_exact_source_holdout_without_changing_frozen_plan(progressive, tmp_path):
    rescue = importlib.import_module("pruning_progressive_rescue")
    stage = progressive.Stage(start=1_097_250, cuts=15, target=6336)
    source = tmp_path / "reserve" / "ckpt" / f"step_{stage.window[0]:08d}"
    plan = {"work": "progressive_v3", "candidate_first": True, "cycle": 405, "parent": "accepted",
            "deadline": time.time() + 6000, "total": 295889472, "max_loss": .69, "min_top1": .835}
    result = {"candidate": {"checkpoint": str(source), "passed": False}}
    args = (tmp_path, plan, stage, result, source, stage.window[0], stage.nominal_net, 1)
    fresh = rescue.recovery_plan(*args, None)
    assert fresh["skip_start_eval"] is True
    assert rescue.recovery_plan(*args, fresh) == fresh
    legacy = {key: value for key, value in fresh.items() if key != "skip_start_eval"}
    assert rescue.recovery_plan(*args, legacy) == legacy


def test_headroom_registration_keeps_the_accepted_parent_and_legacy_checkpoints(progressive, tmp_path, monkeypatch):
    headroom = importlib.import_module("pruning_progressive_headroom")
    source = str(tmp_path / "headroom/ckpt/step_01066500")
    state = {"cycle": 394, "checkpoint": str(tmp_path / "accepted"), "step": 1058500, "accepted_at": 1000}
    old = {"version": 2, "baseline_calendar_rate": 237336}
    settings = {"progressive_pruning": old, "mode": "moving", "prunable_weights": 295889472,
                "max_loss": .69, "min_top1": .835}
    stop = {"state": "quality_stop", "reason": progressive.QUALITY_STOP_V2}
    progressive.record(tmp_path / "status.json", stop)
    evidence = {"checkpoint": source, "receipt_sha256": "a" * 64}
    monkeypatch.setattr(headroom, "verify_headroom", lambda *args: evidence)
    deadline = time.time() + 6000
    request = progressive.headroom_registration(tmp_path, state, settings, deadline)
    assert request["version"] == 3 and request["warm_anchor"] == source
    assert request["initial_checkpoint"] == state["checkpoint"]
    new_settings = {**settings, "progressive_pruning": request}
    assert progressive.launch_authorized(state, new_settings, stop, deadline, root=tmp_path)
    with pytest.raises(ValueError, match="verified headroom checkpoint"):
        progressive.launch_authorized(state, {**settings, "progressive_pruning": {**request, "warm_anchor": "elsewhere"}},
                                      stop, deadline, root=tmp_path)
    cycle = tmp_path / "cycle_395"
    work = cycle / "progressive_v3"
    work.mkdir(parents=True)
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=6000, checkpoint=lambda: 6000)
    plan, stage = progressive.registered_plan(tmp_path, work, state, new_settings, compute)
    assert plan["headroom_sha256"] == evidence["receipt_sha256"] and stage.start == 1066500
    assert progressive.arm_name(tmp_path, plan, "candidate_0", moving=True) == "fast_c395_progressive_v3_candidate_0"
    progressive.record(cycle / "accepted.json", {"existing": True})
    with pytest.raises(ValueError, match="no pending acceptance"):
        progressive.headroom_registration(tmp_path, state, settings, deadline)

    legacy = tmp_path / "fast_c395_progressive_v2_control_headroom/ckpt"
    rejected = tmp_path / "fast_c395_progressive_v3_candidate_0/ckpt"
    new = tmp_path / "fast_c395_progressive_v3_candidate_1/ckpt"
    for path in (legacy, rejected, new):
        path.mkdir(parents=True)
    next_state = {**state, "checkpoint": str(new / "step_01069750"),
                  "deadline_policy": {"progressive": {"work": "progressive_v3"}}}
    progressive.cleanup_progressive(tmp_path, next_state, None)
    assert legacy.exists() and new.exists() and not rejected.exists()


def test_cleanup_retires_only_witnessed_superseded_calibration_packs(progressive, tmp_path):
    deadline = time.time() + 6000
    checkpoint = str(tmp_path / "original")
    states, packs = {}, {}
    for cycle in (399, 400, 401):
        cycle_root = tmp_path / f"cycle_{cycle}"
        work = cycle_root / "progressive_v3"
        for label in ("calibration_0", "calibration_1", "calibration_reanchor"):
            pack = work / label / "calibration.pt"
            pack.parent.mkdir(parents=True)
            pack.write_bytes(b"valid calibration")
            source = str(tmp_path / "warm") if label == "calibration_reanchor" else checkpoint
            manifest = {"sha256": hashlib.sha256(pack.read_bytes()).hexdigest(), "source": source, "training_images": 8000}
            progressive.record(pack.with_suffix(".json"), manifest)
            packs[cycle, label] = pack
        retry = work / "reanchor/retry_plan.json"
        retry.parent.mkdir()
        progressive.record(retry, {"source": str(tmp_path / "warm")})
        progressive.record(work / "progressive_plan.json", {"cycle": cycle, "deadline": deadline, "source": checkpoint})
        if cycle == 401:
            break
        state = {"cycle": cycle, "checkpoint": str(tmp_path / f"accepted_{cycle}"), "previous_checkpoint": checkpoint,
                 "accepted_at": time.time() - 10, "deadline_policy": {"progressive": {"work": "progressive_v3"}}}
        progressive.record(cycle_root / "accepted.json", state)
        states[cycle] = state
        checkpoint = state["checkpoint"]

    cursor = tmp_path / "accepted.json"
    state = states[400]
    progressive.record(cursor, states[399])
    assert progressive.retire_progressive_calibrations(tmp_path, state) == 0
    progressive.record(cursor, state)
    assert progressive.retire_progressive_calibrations(tmp_path, state) == 0
    for cycle, receipt in states.items():
        progressive.record(tmp_path / f"cycle_{cycle}" / progressive.COMMIT,
                           {"at": time.time(), "receipt_sha256": progressive.recipe_digest(receipt)})
    assert progressive.retire_progressive_calibrations(tmp_path, state, Path(states[399]["checkpoint"])) == 0

    good = packs[399, "calibration_0"]
    tampered = packs[399, "calibration_1"]
    tampered.write_bytes(b"invalid calibration")
    reanchor = packs[399, "calibration_reanchor"]
    expected_size = good.stat().st_size + reanchor.stat().st_size
    receipts = {path.with_suffix(".json"): path.with_suffix(".json").read_bytes() for path in packs.values()}
    assert progressive.retire_progressive_calibrations(tmp_path, state) == expected_size
    assert not good.exists() and not reanchor.exists()
    assert all(path.exists() for path in packs.values() if path not in (good, reanchor))
    assert all(path.read_bytes() == contents for path, contents in receipts.items())
    assert progressive.retire_progressive_calibrations(tmp_path, state) == 0


@pytest.mark.parametrize("seed", [None, 7])
def test_v2_reserves_disk_for_a_fresh_pair(progressive, tmp_path, monkeypatch, seed):
    stage = progressive.Stage(start=1062500, cuts=15, target=25344)
    plan = {"work": "progressive_v2", "cycle": 395, "candidate_first": True, "source": str(tmp_path / "accepted")}
    if seed is not None:
        plan.update(training_seed=seed, grad_accum_steps=2)
    moving = progressive.arm_name(tmp_path, plan, "candidate_0", moving=True)
    control_key = progressive.comparison_control_key(plan, stage, stage.end)
    control = progressive.arm_name(tmp_path, plan, f"control_{control_key}", moving=False)
    both_fresh = progressive.MOVING_CHECKPOINT_BYTES + progressive.MIN_FREE_FIXED
    assert progressive.minimum_arm_free(tmp_path, plan, stage, moving, moving=True) == both_fresh
    credit = progressive.GIB
    monkeypatch.setattr(progressive, "checkpoint_credit", lambda run, limit: credit if run.name == moving else 0)
    assert progressive.minimum_arm_free(tmp_path, plan, stage, moving, moving=True) == both_fresh - credit
    tip = tmp_path / control / "ckpt" / f"step_{stage.end:08d}"
    tip.mkdir(parents=True)
    progressive.record(tip / "meta.json", {"step": stage.end})
    for component in ("model", "optimizer", "scheduler", "collector", "halt"):
        (tip / f"{component}.pt").touch()
    assert progressive.minimum_arm_free(tmp_path, plan, stage, moving, moving=True) == progressive.MIN_FREE - credit


def test_v2_replays_an_infeasible_window_without_a_control_or_physical_acceptance(progressive, tmp_path, monkeypatch):
    stage = progressive.Stage(start=1062500, cuts=15, target=25344)
    plan = {"work": "progressive_v2", "cycle": 395, "candidate_first": True, "stop_infeasible": True,
            "source": str(tmp_path / "parent"), "max_loss": .69, "min_top1": .835}
    early = stage.window[0]
    metrics = {early: {"step": early, "top1": .8349, "loss": .631}}
    decision = progressive.progressive_gate(stage, plan).decision(metrics, stage.start, early, progressive.RECOVERY_INTERVAL)
    name = progressive.arm_name(tmp_path, plan, "candidate_0", moving=True)
    run = tmp_path / name
    tip = run / "ckpt" / f"step_{early:08d}"
    tip.mkdir(parents=True)
    meta = {"step": early, "tracker": {progressive.RECOVERY_DECISION: decision}}
    progressive.record(tip / "meta.json", meta)
    for component in ("model", "optimizer", "scheduler", "collector", "halt"):
        (tip / f"{component}.pt").touch()
    monkeypatch.setattr(progressive, "timed_phase", lambda *args: lambda: 100)
    monkeypatch.setattr(progressive, "activity", lambda *args, **kwargs: tip)
    monkeypatch.setattr(progressive, "validate_training_inputs", lambda *args: None)
    monkeypatch.setattr(progressive, "holdout", lambda *args: metrics)
    monkeypatch.setattr(progressive, "verify_dose", lambda *args: pytest.fail("A rejected checkpoint cannot contribute net removals"))
    progress = importlib.import_module("pruning_bounded")
    monkeypatch.setattr(progress, "observed_full_recovery",
                        lambda run, anchor, steps, **kwargs: steps == [early] and kwargs["deterministic_holdout"])
    moved = progressive.measure_arm(tmp_path, tmp_path, plan, stage, None, "candidate_0", cut={"pack": "signed.pt"})
    assert moved["infeasible_at"] == early and not moved["passed"]
    result = progressive.verify_decision(tmp_path, plan, {}, stage, moved, progressive.SKIPPED_CONTROL)
    assert not result["passed"] and result["net"] == 0

    metrics[early]["top1"] = .835
    with pytest.raises(ValueError, match="deterministic holdout evidence"):
        progressive.verify_decision(tmp_path, plan, {}, stage, moved, progressive.SKIPPED_CONTROL)
    with pytest.raises(ValueError, match="unregistered early stop"):
        progressive.verify_decision(tmp_path, {**plan, "stop_infeasible": False}, {}, stage, moved, progressive.SKIPPED_CONTROL)


def test_fixed_control_fits_after_a_moving_checkpoint(progressive, tmp_path, monkeypatch):
    stage = progressive.Stage(start=1062500, cuts=15, target=25344)
    source = str(tmp_path / "parent")
    plan = {"cycle": 395, "source": source, "parent": source, "max_loss": .69, "min_top1": .835}
    available = int((16.459 - 4.965) * 2**30)
    limits = []

    def check(root, *, minimum_free):
        limits.append(minimum_free)
        if minimum_free > available:
            from pruning_campaign import ResourceUnavailable

            raise ResourceUnavailable("Not enough checkpoint space")

    def train(name, root, source, selection, start, steps, *, before_launch, **kwargs):
        before_launch()
        return root / name / "ckpt" / f"step_{start + steps:08d}"

    monkeypatch.setattr(progressive, "timed_phase", lambda *args: lambda: 60)
    monkeypatch.setattr(progressive, "train", train)
    monkeypatch.setattr(progressive, "check_resources", check)
    monkeypatch.setattr(progressive, "holdout", lambda run: {step: {"loss": .63, "top1": .837} for step in stage.window})
    assert progressive.measure_arm(tmp_path, tmp_path, plan, stage, None, "control")["passed"]
    with pytest.raises(RuntimeError, match="Not enough checkpoint space"):
        progressive.measure_arm(tmp_path, tmp_path, plan, stage, None, "candidate", cut={"pack": "signed.pt"})
    assert limits == [progressive.MIN_FREE_FIXED, progressive.MIN_FREE]


@pytest.mark.parametrize("event", ["late_checkpoint", "io_retry", "retry_resume", "exhausted", "safety_stop", "deadline"])
def test_compact_control_recovers_only_a_local_timeout(progressive, tmp_path, monkeypatch, event):
    stage = progressive.Stage(start=1115500, cuts=4, target=23760)
    source = str(tmp_path / "parent")
    plan = {"work": "progressive_v3", "cycle": 410, "source": source, "parent": source,
            "continuous_compact_recovery": True, "max_loss": .69, "min_top1": .835}
    work = tmp_path / "work"
    work.mkdir()
    label = "control_410"
    name = progressive.arm_name(tmp_path, plan, label, moving=False)
    run = tmp_path / name
    endpoint = stage.end
    tip = run / "ckpt" / f"step_{endpoint:08d}"
    stale = tip.parent / f".terminal_{endpoint:08d}-f5o6r7e8"
    stale.mkdir(parents=True)
    (stale / "model.pt").touch()
    unrelated = tip.parent / ".terminal_notes"
    unrelated.mkdir()
    metrics = {step: {"loss": .63, "top1": .837} for step in stage.window}
    compute = SimpleNamespace(checkpoint=lambda: 7200, occupied_seconds=0)
    clock = work / f"{label}_io_retry_clock.json"
    receipt = work / f"progressive_{label}.json"
    launches = []
    if event == "retry_resume":
        progressive.record(clock, {"occupied_seconds": 10})
        compute.occupied_seconds = 110

    def train(name_arg, root, source, selection, start, steps, *, training_options, **kwargs):
        assert (name_arg, root, source, selection, start) == (name, tmp_path, Path(plan["source"]), None, stage.start)
        assert training_options["staged_endpoint"] == endpoint
        assert training_options["stop_at_stage"] is True
        assert not stale.exists() and unrelated.is_dir()
        if tip.is_dir():
            return tip
        launches.append(training_options["timeout"]())
        if event == "deadline":
            raise progressive.DeadlineReached("calendar cutoff")
        if event == "safety_stop":
            (run / "metrics.jsonl").write_text(json.dumps({"kind": "safety_stop", "step": endpoint}) + "\n{")
        if event in ("late_checkpoint", "retry_resume") or (event == "io_retry" and len(launches) == 2):
            tip.mkdir(parents=True)
            progressive.record(tip / "meta.json", {"step": endpoint})
            for component in ("model", "optimizer", "scheduler", "collector", "halt"):
                (tip / f"{component}.pt").touch()
            if event != "late_checkpoint":
                return tip
        if event == "io_retry":
            stale.mkdir()
        raise progressive.TrialTimeLimit("local allowance")

    monkeypatch.setattr(progressive, "train", train)
    monkeypatch.setattr(progressive, "holdout", lambda _: metrics)

    def measure():
        return progressive.arm_receipt(
            receipt, lambda: progressive.measure_arm(tmp_path, work, plan, stage, compute, label, control_end=endpoint),
            plan, stage, False, endpoint=endpoint,
        )

    if event == "deadline":
        with pytest.raises(progressive.DeadlineReached, match="calendar cutoff"):
            measure()
        assert not receipt.exists() and not clock.exists() and len(launches) == 1
    elif event == "exhausted":
        for _ in range(2):
            with pytest.raises(progressive.ResourceUnavailable, match="within its retry allowance"):
                measure()
        assert not receipt.exists() and clock.exists() and len(launches) == 2
    elif event == "safety_stop":
        observed = measure()
        assert observed["passed"] is False and "safety stop recorded" in observed["reason"]
        assert not clock.exists() and len(launches) == 1
    else:
        observed = measure()
        assert observed["passed"] and observed["checkpoint"] == str(tip) and observed["endpoint"] == endpoint
        assert observed["window"] == [metrics[step] for step in stage.window]
        assert clock.exists() == (event in ("io_retry", "retry_resume"))
        assert len(launches) == (2 if event == "io_retry" else 1)
        if event == "retry_resume":
            assert not (work / f"{label}_clock.json").exists()
            assert launches == [pytest.approx(.65 * (endpoint - stage.start) + 360 - 100)]


def test_expanded_stage2_scope_uses_a_same_dose_reserve_and_replays(tmp_path, progressive, monkeypatch):
    stage3 = importlib.import_module("pruning_progressive_stage3")
    compact = importlib.import_module("pruning_progressive_compact_dose")
    prior = progressive.Stage(start=1129000, cuts=8, target=36767, lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    policy = {"stage3_only": True, "pruning_config": str(progressive.STAGE3_PRUNING_CONFIG),
              "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS), "training_crop_scale": [.5, 1.]}
    proof = {**policy, "registration_sha256": progressive.recipe_digest(request), "stage2_second_cut": True,
             "four_cut_tail": True, "stage": asdict(prior), "work": "progressive_v3", "attempt": 0, "quality_streak": 0,
             "training_seed": 1, "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12}
    quality = (.835, .69, 295889472)
    deadline = time.time() + 20000
    parent = tmp_path / "accepted/ckpt" / f"step_{prior.end:08d}"
    window = {step: {"step": step, "top1": .8362, "loss": .631, "evaluator": "deterministic_eager"}
              for step in prior.window}
    state = {"cycle": 421, "step": prior.end, "checkpoint": str(parent), "holdout": window[prior.end], "live_weights": 114500000,
             "accepted_at": time.time() - 10, "net_removed": prior.nominal_net, "cycle_compute_seconds": 2000,
             "reason": "progressive_paired_holdout", "deadline_policy": {"progressive": proof}}
    original = {"min_top1": quality[0], "max_loss": quality[1], "total": quality[2], "stage2_second_cut": True,
                "stage3_dose_predecessor_sha256": "verified"}
    history = tmp_path / "cycle_421" / proof["work"]
    history.mkdir(parents=True)
    progressive.record(history / "progressive_attempt_0.json",
                       {"candidate": {"window": list(window.values())},
                        "paired": [{"ce_gap": .0004, "top1_gap": 0.}] * 3,
                        "stage2_scope_ok": True, "stage2_mask_net": 2700, "stage2_net": 2700})
    monkeypatch.setattr(compact, "committed_compact_pair", lambda *_a, **_kw: (prior, original))
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: state["holdout"])
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * progressive.WIDENED_MIN_FREE))
    monkeypatch.setattr(stage3, "slower_dose_reserve", lambda *_a, **_kw: None)

    def unexpected_dose(*_args, **_kwargs):
        pytest.fail("A qualified scope trial follows the just-accepted increase in dose")

    monkeypatch.setattr(stage3, "stage3_dose_probe", unexpected_dose)
    options = {"min_top1": quality[0], "max_loss": quality[1], "prunable_weights": quality[2],
               "mode": "moving", "progressive_pruning": request, "progressive_stage2_second_cut": True,
               "progressive_stage3_observed_dose": True, "progressive_stage2_expand_scope": True,
               "progressive_stage2_early_mask_guard": True}
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=20000, checkpoint=lambda: 20000)
    work = tmp_path / "cycle_422" / proof["work"]
    work.mkdir(parents=True)
    plan, stage = progressive.registered_plan(tmp_path, work, state, options, compute)
    assert stage == progressive.reserve_stage(stage, plan, False) == replace(prior, start=prior.end)
    assert plan["shared_reserve_calibration"] and plan["stage2_scope_predecessor_sha256"]
    assert plan["stage2_early_mask_guard"] is True
    assert progressive.stage2_offsets(plan, 0) == (132, 264)
    assert progressive.stage2_offsets(plan, 1) == (132,)
    for arm, expected in ((0, [132, 264]), (1, None)):
        run = progressive.arm_name(tmp_path, plan, f"candidate_{arm}", moving=True)
        inputs = progressive.arm_inputs(plan, stage, run, moving=True)
        assert inputs["prune.enable_stage2_live"] is True
        assert inputs["prune.stage2_live_offsets"] == expected
        assert inputs.get("prune.stage2_early_mask_guard", False) is (arm == 0)
        assert progressive.stage2_second_cut_result(plan, state, arm) is True
    disabled = {**options, "progressive_stage2_expand_scope": False, "progressive_stage2_early_mask_guard": False}
    assert progressive.registered_plan(tmp_path, work, state, disabled, compute) == (plan, stage)

    control_key = progressive.comparison_control_key(plan, stage, stage.end)
    window = {step: {**row, "step": step} for step, row in zip(stage.window, window.values(), strict=True)}
    receipts = []
    for label in ("candidate_0", f"control_{control_key}"):
        run = progressive.arm_name(tmp_path, plan, label, moving=label == "candidate_0")
        checkpoint = tmp_path / run / "ckpt" / f"step_{stage.end:08d}"
        checkpoint.mkdir(parents=True)
        receipt = {"run": run, "checkpoint": str(checkpoint), "passed": True, "window": list(window.values()),
                   "endpoint": stage.end}
        progressive.record(work / f"progressive_{label}.json", receipt)
        receipts.append(receipt)
    candidate_path = Path(receipts[0]["checkpoint"])
    metrics_file = candidate_path.parents[1] / "metrics.jsonl"
    metrics_file.write_text(json.dumps({"kind": "prune", "step": stage.start + 132, "stage2_count": 5000}) + "\n")
    monkeypatch.setattr(progressive, "verify_arm", lambda *_a, **_kw: (window, None))
    monkeypatch.setattr(progressive, "verify_dose", lambda *_a: (stage.nominal_net, stage.nominal_net))
    monkeypatch.setattr(progressive, "stage2_checkpoint_counts", lambda path: (9000, 0) if path == parent else (4000, 6000))
    rejected = progressive.verify_decision(tmp_path, plan, state, stage, *receipts)
    assert not rejected["passed"] and not rejected["stage2_scope_ok"]
    monkeypatch.setattr(progressive, "stage2_checkpoint_counts", lambda path: (9000, 0) if path == parent else (3999, 6000))
    decision = progressive.verify_decision(tmp_path, plan, state, stage, *receipts)
    assert decision["passed"] and decision["stage2_scope_ok"]
    progressive.record(work / "progressive_attempt_0.json", decision)
    accepted = {**proof, "stage": asdict(stage), "decision_sha256": progressive.recipe_digest(decision),
                "stage2_live_offsets": [132, 264], "quality_streak": progressive.quality_streak(plan, state, decision, 0),
                "control_checkpoint": receipts[1]["checkpoint"]}
    pending = {"deadline_policy": {"progressive": accepted}, "checkpoint": receipts[0]["checkpoint"], "step": stage.end,
               "net_removed": decision["net"], "live_weights": state["live_weights"] - decision["net"]}
    monkeypatch.setattr(progressive, "committed_before", lambda directory, *_a, **_kw: directory == work.parent)
    assert progressive.verify_pending(work.parent, state, pending, compute.deadline)
    with pytest.raises(ValueError, match="different live Stage 2 scope"):
        progressive.verify_pending(work.parent, state, {**pending, "deadline_policy": {"progressive": {
            **accepted, "stage2_live_offsets": [132],
        }}}, compute.deadline)

    continuation_state = {**state, **pending, "cycle": 422, "holdout": window[stage.end]}
    followup_work = tmp_path / "cycle_423" / proof["work"]
    followup_work.mkdir(parents=True)
    followup, _ = progressive.registered_plan(tmp_path, followup_work, continuation_state,
                                               {**options, "progressive_stage3_observed_dose": False}, compute)
    assert progressive.stage2_offsets(followup, 0) == (132, 264)
    assert progressive.stage2_offsets(followup, 1) == (132,)
    assert "stage2_scope_predecessor_sha256" not in followup


@pytest.mark.parametrize("growth", ["reserve_dose", "reserve_width", "fixed_scope_repeat", "fixed_scope_interpolation"])
def test_committed_stage2_scope_can_qualify_the_next_growth(tmp_path, progressive, monkeypatch, growth):
    stage3 = importlib.import_module("pruning_progressive_stage3")
    compact = importlib.import_module("pruning_progressive_compact_dose")
    matched = importlib.import_module("pruning_profile_study").matched_window
    now = time.time()
    deadline = now + 20000
    quality = (.835, .69, 295889472)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    policy = {"stage3_only": True, "pruning_config": str(progressive.STAGE3_PRUNING_CONFIG),
              "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS), "training_crop_scale": [.5, 1.]}
    common = {**policy, "registration_sha256": progressive.recipe_digest(request), "deadline": deadline,
              "min_top1": quality[0], "max_loss": quality[1], "total": quality[2], "work": "progressive_v3",
              "stage2_second_cut": True, "four_cut_tail": True, "training_seed": 1,
              "candidate_first": True, "continuous_compact_recovery": True,
              "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12}

    def publish(plan, stage, attempt, parent_live, seconds, *, rejected=None, top1=(.837,) * 3, ce_gap=0.):
        cycle = plan["cycle"]
        directory = tmp_path / f"cycle_{cycle}" / plan["work"]
        directory.mkdir(parents=True, exist_ok=True)
        progressive.record(directory / "progressive_plan.json", plan)
        end = stage.end
        key = progressive.comparison_control_key(plan, stage, end)
        window = [{"kind": "holdout", "step": step, "top1": accuracy, "top5": .966, "loss": .628,
                   "t": now - 60, "evaluator": "deterministic_eager"}
                  for step, accuracy in zip(stage.window, top1, strict=True)]
        control_window = [{**row, "top1": max(row["top1"], .837), "loss": row["loss"] - ce_gap} for row in window]
        witnesses = []
        for label in (f"candidate_{attempt}", f"control_{key}"):
            moving = label.startswith("candidate")
            name = progressive.arm_name(tmp_path, plan, label, moving=moving)
            run = tmp_path / name
            run.mkdir(exist_ok=True)
            cuts = [{"kind": "prune", "step": step, "pos_n": stage.target, "neg_n": 0, "risk_cap": progressive.RISK_CAP,
                     "pos_min_target_spend": .001, "pos_selection_cap": .005, "pos_larger_target": (6 * stage.target + 4) // 5,
                     "pos_larger_minimum_spend": .0015, "pos_wider_target": (7 * stage.target + 4) // 5,
                     "pos_wider_minimum_spend": .002} for step in stage.cut_steps] if moving else []
            if moving:
                for row in cuts[1:]:
                    row["stage2_limit"] = plan.get("live_stage2_max_count", math.floor(.18 * stage.target))
                    row["layer_count_limit"] = math.floor(.12 * stage.target)
            observed = window if moving else control_window
            (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (*cuts, *observed)))
            receipt = {"run": name, "checkpoint": str(run / "ckpt" / f"step_{end:08d}"), "window": observed,
                       "passed": True, "endpoint": end}
            progressive.record(directory / f"progressive_{label}.json", receipt)
            witnesses.append(receipt)
        moved, control = witnesses
        passing, gaps = matched({row["step"]: row for row in window},
                                {row["step"]: row for row in control_window}, end)
        assert passing
        result = {"candidate": moved, "control": control, "passed": True, "endpoint": end, "stage": asdict(stage),
                  "plan_sha256": progressive.recipe_digest(plan), "net": stage.nominal_net, "mask_net": stage.nominal_net,
                  "stage2_scope_ok": True, "stage2_net": 3200, "stage2_mask_net": 3200,
                  "paired": gaps}
        progressive.record(directory / f"progressive_attempt_{attempt}.json", result)
        proof = {**policy, "work": plan["work"], "stage": asdict(stage), "attempt": attempt, "stage2_second_cut": True,
                 "four_cut_tail": True, "quality_streak": 0, "registration_sha256": plan["registration_sha256"],
                 "training_seed": 1, "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12,
                 "decision_sha256": progressive.recipe_digest(result), "control_checkpoint": control["checkpoint"]}
        if rejected is not None:
            progressive.record(directory / "progressive_attempt_0.json", rejected)
            proof["scope_reserve_rejection_sha256"] = progressive.recipe_digest(rejected)
        if plan.get("stage2_live_offsets") and attempt == 0:
            proof["stage2_live_offsets"] = plan["stage2_live_offsets"]
        if "live_stage2_max_count" in plan:
            proof["live_stage2_max_count"] = plan["live_stage2_max_count"]
        state = {"cycle": cycle, "step": end, "checkpoint": moved["checkpoint"], "previous_checkpoint": plan["parent"],
                 "reason": "progressive_paired_holdout", "accepted_at": now - 40 + cycle - 424, "holdout": window[-1],
                 "cycle_compute_seconds": seconds, "net_removed": stage.nominal_net,
                 "live_weights": parent_live - stage.nominal_net, "deadline_policy": {"progressive": proof}}
        progressive.record(directory.parent / "accepted.json", state)
        assert progressive.committed_before(directory.parent, state, deadline, filename=progressive.COMMIT)
        return state, directory

    interpolate = growth == "fixed_scope_interpolation"
    stage = progressive.Stage(start=1135500, cuts=8, target=51474 if interpolate else 42895, lr=1.9e-6)
    initial = str(tmp_path / "parent/ckpt" / f"step_{stage.start:08d}")
    plan = {**common, "cycle": 424, "parent": initial, "source": initial, "stage": asdict(stage)}
    if growth == "fixed_scope_repeat" or interpolate:
        plan["stage2_live_offsets"] = [132, 264]
        if interpolate:
            plan["live_stage2_max_count"] = 7721
        earlier, _ = publish(plan, stage, 0, 115_000_000, 2200, top1=(.8353, .8356, .8354), ce_gap=.0042)
        stage = replace(stage, start=stage.end)
        plan = {**plan, "cycle": 425, "parent": earlier["checkpoint"], "source": earlier["checkpoint"], "stage": asdict(stage)}
        floor = .8353 if interpolate else .8351
        state, _ = publish(plan, stage, 0, earlier["live_weights"], 2200, top1=(floor, .8356, .8356), ce_gap=.0042)
        assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality) is None

        ledger = Path((state if interpolate else earlier)["checkpoint"]).parents[1] / "metrics.jsonl"
        original = ledger.read_text()
        rows = [json.loads(line) for line in original.splitlines()]
        if interpolate:
            limiting = rows[5]
            limiting.update(pos_min_target_spend=.0037800817766875383, pos_larger_minimum_spend=.005362047753356691,
                            pos_selection_cap=.008145921776687538)
            ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
            assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality, fixed_stage2=True) is None
            limiting["layer_count_limit"] += 1
            ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
            assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality,
                                            bracket=True, fixed_stage2=True) is None
            limiting["layer_count_limit"] -= 1
            ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
        else:
            rows[1]["pos_larger_minimum_spend"] = .0034
            ledger.write_text("".join(json.dumps(row) + "\n" for row in rows))
            assert stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality, fixed_stage2=True) is None
            ledger.write_text(original)

        next_stage, incumbent, witness = stage3.stage3_dose_probe(tmp_path, state, deadline, quality=quality,
                                                                 bracket=interpolate, fixed_stage2=True)
        assert (next_stage.cuts, next_stage.target, incumbent.target) == ((8, 61331, 51474) if interpolate else (8, 51474, 42895))
        settings = {"mode": "moving", "min_top1": quality[0], "max_loss": quality[1], "prunable_weights": quality[2],
                    "progressive_pruning": request, "progressive_stage2_second_cut": True,
                    "progressive_stage3_observed_dose": True, "progressive_stage3_fixed_stage2_dose": True,
                    "progressive_stage3_bracket_dose": interpolate}
        compute = SimpleNamespace(deadline=deadline, remaining_seconds=20000, checkpoint=lambda: 20000)
        monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * progressive.WIDENED_MIN_FREE))
        next_work = tmp_path / "cycle_426" / plan["work"]
        next_work.mkdir(parents=True)
        frozen, promoted = progressive.registered_plan(tmp_path, next_work, state, settings, compute)
        assert promoted == next_stage and frozen["stage3_dose_predecessor_sha256"] == witness
        assert frozen["live_stage2_max_count"] == 7721
        assert progressive.reserve_stage(promoted, frozen, False) == incumbent
        disabled = {**settings, "progressive_stage3_fixed_stage2_dose": False}
        assert progressive.registered_plan(tmp_path, next_work, state, disabled, compute) == (frozen, promoted)
        return

    dose_growth = growth == "reserve_dose"
    ordinary, _ = publish(plan, stage, 0, 115_000_000, 2000)
    stage, scope_witness, _ = stage3.stage2_scope_probe(tmp_path, ordinary, deadline, quality=quality)
    scope = {**common, "cycle": 425, "parent": ordinary["checkpoint"], "source": ordinary["checkpoint"],
             "stage": asdict(stage), "stage2_scope_predecessor_sha256": scope_witness, "shared_reserve_calibration": True,
             "stage2_live_offsets": [132, 264], "stage2_reserve_offsets": [132]}
    rejected = {"stage": asdict(stage), "plan_sha256": progressive.recipe_digest(scope), "passed": False,
                "candidate": {"passed": False, "checkpoint": str(tmp_path / "deleted")}, "control": progressive.SKIPPED_CONTROL}
    state, work = publish(scope, stage, 1, ordinary["live_weights"], 5000, rejected=rejected)
    with pytest.raises(FileNotFoundError):
        Path(rejected["candidate"]["checkpoint"]).stat()
    assert compact.committed_compact_pair(tmp_path, state, deadline, expected_cuts=8) is None
    assert compact.committed_compact_pair(tmp_path, state, deadline, expected_cuts=8, allow_scope_reserve=True) == (stage, scope)
    assert stage3.stage2_scope_probe(tmp_path, state, deadline, quality=quality) is None
    progressive.record(work / "progressive_attempt_0.json", {**rejected, "changed": True})
    assert compact.committed_compact_pair(tmp_path, state, deadline, expected_cuts=8, allow_scope_reserve=True) is None
    progressive.record(work / "progressive_attempt_0.json", rejected)

    settings = {"mode": "moving", "min_top1": quality[0], "max_loss": quality[1], "prunable_weights": quality[2],
                "progressive_pruning": request, "progressive_stage3_thirteen_cut": True, "progressive_stage2_second_cut": True,
                "progressive_stage3_observed_dose": dose_growth, "progressive_stage3_use_scope_reserve": True}
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=20000, checkpoint=lambda: 20000)
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * progressive.WIDENED_MIN_FREE))
    next_work = tmp_path / "cycle_426" / scope["work"]
    next_work.mkdir(parents=True)
    plan, promoted = progressive.registered_plan(tmp_path, next_work, state, settings, compute)
    assert plan["use_stage2_scope_reserve"] is True
    assert (promoted.cuts, promoted.target) == ((8, 60053) if dose_growth else (13, 42895))
    assert progressive.stage2_offsets(plan) == progressive.stage2_offsets(plan, 1) == (132,)
    assert progressive.registered_plan(tmp_path, next_work, state, {**settings, "progressive_stage3_use_scope_reserve": False},
                                       compute) == (plan, promoted)

    outcome, _ = publish(plan, promoted, 0, state["live_weights"], 3500)
    slower = stage3.slower_dose_reserve if dose_growth else stage3.slower_width_reserve
    assert slower(tmp_path, outcome, deadline, quality=quality)[0] == replace(stage, start=outcome["step"])


@pytest.mark.parametrize(("expanded", "primary_counts", "reference_started", "skipped"), [
    (False, (994, 0), False, True),
    (True, (994, 5), False, True),
    (True, (995, 6), False, True),
    (True, (994, 6), False, False),
    (True, (994, 5), True, False),
])
def test_stage2_retention_can_skip_a_new_control_and_replay_the_reserve(
    tmp_path, progressive, monkeypatch, expanded, primary_counts, reference_started, skipped,
):
    prior = progressive.Stage(start=1129000, cuts=8, target=30639, lr=1.9e-6)
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398}
    policy = {"stage3_only": True, "pruning_config": str(progressive.STAGE3_PRUNING_CONFIG),
              "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS), "training_crop_scale": [.5, 1.]}
    proof = {**policy, "registration_sha256": progressive.recipe_digest(request), "stage2_second_cut": True,
             "four_cut_tail": True, "stage": asdict(prior), "work": "progressive_v3", "attempt": 0, "quality_streak": 0,
             "training_seed": 1, "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12}
    deadline = time.time() + 20000
    parent = tmp_path / "accepted/ckpt" / f"step_{prior.end:08d}"
    parent.mkdir(parents=True)
    for name in ("model.pt", "halt.pt"):
        (parent / name).touch()
    state = {"cycle": 421, "step": prior.end, "checkpoint": str(parent), "live_weights": 114500000,
             "accepted_at": time.time() - 10, "net_removed": prior.nominal_net, "cycle_compute_seconds": 2000,
             "reason": "progressive_paired_holdout", "deadline_policy": {"progressive": proof},
             "holdout": {"step": prior.end, "top1": .8365, "loss": .631}}
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: state["holdout"])
    monkeypatch.setattr(progressive.shutil, "disk_usage", lambda _: SimpleNamespace(free=2 * progressive.WIDENED_MIN_FREE))
    settings = {"min_top1": .835, "max_loss": .69, "prunable_weights": 295889472,
                "mode": "moving", "progressive_pruning": request, "progressive_stage2_second_cut": True,
                "progressive_stage2_control_precheck": True, "progressive_stage2_expand_scope": expanded}
    if expanded:
        stage3 = importlib.import_module("pruning_progressive_stage3")
        monkeypatch.setattr(stage3, "stage2_scope_probe", lambda *_a, **_kw: (
            replace(prior, start=prior.end), "scope-witness", False,
        ))
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=20000, checkpoint=lambda: 20000)
    work = tmp_path / "cycle_422" / proof["work"]
    work.mkdir(parents=True)
    plan, stage = progressive.registered_plan(tmp_path, work, state, settings, compute)
    assert plan["stage2_control_precheck"] is True
    assert progressive.registered_plan(tmp_path, work, state, {**settings, "progressive_stage2_control_precheck": False},
                                       compute) == (plan, stage)
    reserve = progressive.reserve_stage(stage, plan, False)
    control_key = progressive.comparison_control_key(plan, stage, stage.end)
    if reference_started:
        (work / f"control_{control_key}_clock.json").write_text("{}")
    launches = []
    scans = []

    def measure(root, _work, plan, recipe, _compute, label, *, cut=None, **_kwargs):
        run = progressive.arm_name(root, plan, label, moving=cut is not None)
        checkpoint = root / run / "ckpt" / f"step_{recipe.end:08d}"
        checkpoint.mkdir(parents=True)
        for name in ("model.pt", "halt.pt"):
            (checkpoint / name).touch()
        cut_row = {"kind": "prune", "step": recipe.start + 132, "stage2_count": 5}
        (checkpoint.parents[1] / "metrics.jsonl").write_text(json.dumps(cut_row) + "\n")
        launches.append(label)
        return {"passed": True, "run": run, "checkpoint": str(checkpoint), "endpoint": recipe.end,
                "window": [{"step": step, "top1": .8365, "loss": .631} for step in recipe.window]}

    def counts(checkpoint, *, keep_cached=False):
        assert not keep_cached or checkpoint == parent
        scans.append(checkpoint)
        if checkpoint == parent:
            return 1000, 0
        if checkpoint.parents[1].name.endswith("candidate_0"):
            return primary_counts
        return 994, 6

    monkeypatch.setattr(progressive, "measure_arm", measure)
    monkeypatch.setattr(progressive, "calibration", lambda *_a, **_kw: {"pack": "signed.pt"})
    monkeypatch.setattr(progressive, "verify_arm", lambda _r, _p, _s, receipt, **_kw: (
        {row["step"]: row for row in receipt.get("window", [])}, None,
    ))
    monkeypatch.setattr(progressive, "verify_dose", lambda *_a, **_kw: (stage.nominal_net, stage.nominal_net))
    monkeypatch.setattr(progressive, "stage2_checkpoint_counts", counts)
    first = progressive.run_attempt(tmp_path, work, plan, state, stage, compute, 0)
    assert (first["control"] == progressive.SKIPPED_STAGE2_CONTROL) is skipped
    assert launches == (["candidate_0"] if skipped else ["candidate_0", f"control_{control_key}"])
    assert scans == [parent, Path(first["candidate"]["checkpoint"])]
    assert first["passed"] is (not skipped and not reference_started)
    if not skipped:
        if first["passed"]:
            snapshot = progressive.checked_stage2_retention(plan, stage, first["candidate"])
            (parent / "model.pt").write_bytes(b"changed")
            with pytest.raises(ValueError, match="changed during Stage 2 retention verification"):
                progressive.checked_stage2_retention(plan, stage, first["candidate"], snapshot)
        return

    assert first["candidate"]["passed"] and first["stage2_scope_ok"] is False
    assert progressive.measured_rejection(first)
    assert not (work / f"progressive_control_{control_key}.json").exists()
    assert progressive.run_attempt(tmp_path, work, plan, state, stage, compute, 0) == first
    progressive.verify_incumbent_rejection(tmp_path, work, plan, state, stage, first)
    retry = progressive.run_attempt(tmp_path, work, plan, state, reserve, compute, 1)
    assert retry["passed"]
    assert launches == ["candidate_0", "candidate_1", f"control_{control_key}"]
    accepted = {**proof, "attempt": 1, "stage": asdict(reserve), "stage2_second_cut": expanded,
                "decision_sha256": progressive.recipe_digest(retry), "quality_streak": 0,
                "control_checkpoint": retry["control"]["checkpoint"]}
    accepted.pop("stage2_live_offsets", None)
    pending = {"deadline_policy": {"progressive": accepted}, "checkpoint": retry["candidate"]["checkpoint"],
               "step": reserve.end, "net_removed": retry["net"], "live_weights": state["live_weights"] - retry["net"]}
    monkeypatch.setattr(progressive, "committed_before", lambda directory, *_a, **_kw: directory == work.parent)
    assert progressive.verify_pending(work.parent, state, pending, cutoff=deadline)
    if expanded:
        pending["reason"] = "progressive_paired_holdout"
        accepted["scope_reserve_rejection_sha256"] = "changed"
        with pytest.raises(ValueError, match="lost its measured primary rejection"):
            progressive.verify_pending(work.parent, state, pending, cutoff=deadline)
        accepted["scope_reserve_rejection_sha256"] = progressive.recipe_digest(first)
        assert progressive.verify_pending(work.parent, state, pending, cutoff=deadline)
    rotated = work / "progressive_rejected_rotation.json"
    progressive.record(rotated, {"result_sha256": progressive.recipe_digest(first), "checkpoint": first["candidate"]["checkpoint"]})
    Path(first["candidate"]["checkpoint"], "model.pt").unlink()
    assert progressive.verify_pending(work.parent, state, pending, cutoff=deadline)
