import importlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from sparsify.train.recovery import COMPLETE_STEP, RECOVERY_DECISION


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return tuple(importlib.import_module(name) for name in (
        "pruning_progressive", "pruning_progressive_rescue", "pruning_progressive_tail",
    ))


def checkpoint(run, step, record, *, tracker=None):
    path = run / "ckpt" / f"step_{step:08d}"
    path.mkdir(parents=True)
    record(path / "meta.json", {"step": step, "tracker": tracker or {}})
    for name in ("model", "optimizer", "scheduler", "collector", "halt", "recovery_average"):
        (path / f"{name}.pt").touch()
    return path


def test_scoped_near_miss_controls_use_one_frozen_trajectory(modules, tmp_path, monkeypatch):
    progressive, rescue, tail = modules
    stage = progressive.Stage(start=1125250, cuts=1, target=30639, lr=1.9e-6)
    parent = checkpoint(tmp_path / "accepted", stage.start, progressive.record)
    cut = checkpoint(tmp_path / "moving", stage.end, progressive.record)
    original = {"work": "progressive_v3", "cycle": 417, "parent": str(parent), "source": str(parent),
                "max_loss": .69, "min_top1": .835, "total": 295889472, "deadline": time.time() + 10000,
                "four_cut_tail": True, "stage3_only": True, "continuous_compact_recovery": True,
                "control_strict_window_only": True, "early_control_holdout_every": 500,
                "training_seed": 1, "training_crop_scale": [.5, 1.], "control_source_holdout_sha256": "accepted"}
    args = (tmp_path, original, stage, {}, cut, stage.end, stage.nominal_net, 0)
    plan = rescue.recovery_plan(*args, None, mask_net=stage.nominal_net)
    assert plan["direct_control"] == {"start": stage.start, "average_from": stage.average_from,
                                      "strict_from": stage.window[0], "early_until": stage.window[0]}
    assert plan["sources"]["control"] == str(parent)
    legacy = rescue.recovery_plan(*args, {}, mask_net=stage.nominal_net)
    assert "direct_control" not in legacy and legacy["sources"]["control"] != str(parent)
    assert rescue.recovery_plan(*args, legacy, mask_net=stage.nominal_net) == legacy
    assert rescue.recovery_plan(*args, plan, mask_net=stage.nominal_net) == plan
    assert (rescue.minimum_recovery_free(tmp_path, original, stage, stage.end, attempt=0, registered=legacy)
            == rescue.minimum_recovery_free(tmp_path, original, stage, stage.end, attempt=0) + rescue.FIXED_CHECKPOINT_BYTES)

    config = {"seed": 1, "data": {}, "aug": {"scale": [.5, 1.]}, "model": {},
              "optim": {"schedule": "linear_tail_recovery", "min_lr_ratio": 1., "lr": stage.lr, "warmup_steps": 500},
              "train": {"moving_recovery_average_start": stage.average_from, "grad_accum_steps": 1}}
    progressive.record(cut.parents[1] / "config.json", config)
    end = stage.end + 750
    tip = checkpoint(tmp_path / tail.tail_run(plan, "control"), end, progressive.record)
    fixed = {**config, "optim": {**config["optim"], "schedule": "constant"}}
    progressive.record(tip.parents[1] / "config.json", fixed)
    monkeypatch.setattr(rescue, "reused_control_holdout", lambda *a: True)
    monkeypatch.setattr(rescue, "verify_control_anchor", lambda *a: end)
    monkeypatch.setattr(rescue, "reference", lambda *a: pytest.fail("launched a separate no-cut prefix"))
    monkeypatch.setattr(tail, "run_compact_control", lambda _run, _work, _compute, _role, _end, _seconds, launch: launch(None))

    def verify_source(plan, path):
        assert (plan["start"], path) == (stage.start, parent)

    monkeypatch.setattr(tail, "verify_start_holdout", verify_source)

    def launch(_work, _plan, _label, _train, _run, _root, source, _selection, start, steps, *, lr, training_options,
               before_launch, **_kwargs):
        assert (source, start, steps, lr) == (parent, stage.start, end - stage.start, stage.lr)
        assert training_options["fixed_recovery_average_start"] == stage.average_from
        assert training_options["deterministic_recovery_holdout_start"] == stage.window[0]
        assert training_options["early_holdout_every"] == 500
        return tip

    def verified(path, measured, role):
        assert (path, measured["end"], role) == (tip, end, "control")
        return {"checkpoint": str(path)}

    monkeypatch.setattr(tail, "activity", launch)
    monkeypatch.setattr(tail, "verify_tail", verified)
    monkeypatch.setattr(rescue, "verify_tail", verified)
    work = tmp_path / "cycle_417/progressive_v3/near_miss_primary"
    state = {"checkpoint": str(parent), "step": stage.start}
    live = rescue.matched_rescue_control(tmp_path, work, state, original, stage, plan, end, object())
    assert rescue.matched_rescue_control(tmp_path, work, state, original, stage, plan, end, None) == live
    fixed["optim"]["lr"] /= 2
    progressive.record(tip.parents[1] / "config.json", fixed)
    with pytest.raises(ValueError, match="original optimizer"):
        rescue.matched_rescue_control(tmp_path, work, state, original, stage, plan, end, None)


@pytest.mark.parametrize("failure", ["terminal loss", "terminal safety stop", "prefix cadence", None])
def test_direct_rescue_replays_every_safety_check(modules, tmp_path, monkeypatch, failure):
    progressive, _, tail = modules
    start = 1125250
    stage = progressive.Stage(start=start, cuts=1, target=30639, lr=1.9e-6)
    end = stage.end + 750
    parent = checkpoint(tmp_path / "accepted", start, progressive.record)
    tip = checkpoint(tmp_path / "control", end, progressive.record)
    run = tip.parents[1]
    deadline = time.time() + 1000
    plan = {"start": stage.end, "end": end, "lr": stage.lr, "deadline": deadline, "sources": {"control": str(parent)},
            "max_loss": .69, "min_top1": .835, "variant": tail.NEAR_MISS_TAIL_VARIANT, "skip_start_eval": True,
            "direct_control": {"start": start, "average_from": stage.average_from,
                               "strict_from": stage.window[0], "early_until": stage.window[0]}}
    rows = [{"kind": "holdout", "step": step, "t": deadline - 100, "loss": .63, "top1": .836,
             "evaluator": "deterministic_eager"} for step in range(stage.window[0], end + 1, 250)]
    if failure == "terminal loss":
        rows[-1]["loss"] = .73
    elif failure == "terminal safety stop":
        rows.append({"kind": "safety_stop", "step": end})
    elif failure == "prefix cadence":
        rows.pop(0)
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(tail, "validate_training_inputs", lambda *a: None)
    monkeypatch.setattr(tail, "verify_start_holdout", lambda *a: None)
    monkeypatch.setattr(tail, "same_checkpoint_masks", lambda *a: True)
    monkeypatch.setattr(tail, "observed_full_recovery", lambda *a, **k: True)
    if failure == "terminal safety stop":
        with pytest.raises(RuntimeError, match="safety stop recorded"):
            tail.verify_tail(tip, plan, "control")
    elif failure is not None:
        with pytest.raises(ValueError, match="registered safety checks"):
            tail.verify_tail(tip, plan, "control")
    else:
        assert tail.verify_tail(tip, plan, "control")["window"] == rows[-3:]


def registered_reserve(root, progressive, index, *, top1=.8348, attempt=1, spaced_control=False, separate_reserve=False,
                       after_headroom=False):
    compact = attempt in ("compact", "compact_four")
    cadence = attempt == progressive.LAYER_CAPPED_CADENCE
    namespace = "progressive_v3" if attempt == 0 or compact or separate_reserve or cadence else "progressive_v2"
    work = root / "cycle_396" / namespace
    work.mkdir(parents=True)
    primary = progressive.Stage(start=1066500, cuts={"compact": 8, "compact_four": 4}.get(attempt, 15), target=25344)
    if after_headroom:
        primary = progressive.Stage(start=primary.start, cuts=15, target=9504, lr=1.9e-6)
    source = checkpoint(root / "accepted", primary.start, progressive.record)
    state = {"cycle": 395, "step": primary.start, "checkpoint": str(source), "live_weights": 116650425}
    original = {"cycle": 396, "work": namespace, "source": str(source), "parent": str(source),
                "max_loss": .69, "min_top1": .835, "total": 295889472, "stage": asdict(primary),
                "deadline": time.time() + 10000, "registration_sha256": "test", "candidate_first": True,
                "checkpoint_every": 1250, "stop_infeasible": True, "decision_holdout_only": True}
    if separate_reserve:
        original.update(incumbent_target=primary.target // 2, incumbent_lr=2 * primary.lr)
    stage = primary if attempt == 0 or compact or cadence else progressive.reserve_stage(primary, original, False)
    step = stage.window[index]
    if spaced_control:
        row = {"step": primary.start, "kind": "holdout", "top1": .836, "loss": .63,
               "t": time.time(), "evaluator": "deterministic_eager"}
        (source.parents[1] / "metrics.jsonl").write_text(json.dumps(row) + "\n")
        original.update(checkpoint_every=min(2000, stage.end - stage.start), early_control_holdout_every=500,
                        control_source_holdout_sha256=progressive.recipe_digest(row))
    if cadence:
        original.update(batch_headroom=True, capped_rejection_sha256="verified", max_layer_cut_fraction=.12, training_seed=0)
    if after_headroom:
        original.update(max_layer_cut_fraction=.12, fixed_recovery_grad_accum_steps=2, training_seed=0)
    name = progressive.arm_name(root, original, f"candidate_{attempt}", moving=True)
    run = root / name
    rows = {s: {"step": s, "kind": "holdout", "top1": top1 if s == step else .836,
                "loss": .63, "evaluator": "deterministic_eager"} for s in stage.window[:index + 1]}
    tracker = None if index == 2 else {RECOVERY_DECISION: progressive.progressive_gate(stage, original).decision(
        rows, stage.start, step, progressive.RECOVERY_INTERVAL,
    )}
    moving = checkpoint(run, step, progressive.record, tracker=tracker)
    inputs = progressive.arm_inputs(original, stage, run.name, moving=True)
    inputs.update({"train.ckpt_every": original["checkpoint_every"], "train.deterministic_recovery_holdout": True})
    config = {}
    for key, value in inputs.items():
        group, _, field = key.partition(".")
        if field:
            config.setdefault(group, {})[field] = value
        else:
            config[group] = value
    progressive.record(run / "config.json", config)
    with (run / "metrics.jsonl").open("w") as stream:
        for s, row in rows.items():
            for event in (row, {"step": s, "kind": "recovery_weight_average"}):
                stream.write(json.dumps(event) + "\n")
    identity = {"plan_sha256": progressive.recipe_digest(original), "stage": asdict(stage)}
    candidate = {**identity, "run": name, "checkpoint": str(moving), "passed": False}
    if index == 2:
        candidate["window"] = list(rows.values())
    else:
        candidate["infeasible_at"] = step
    net = stage.nominal_net if index == 2 else 0
    result = {**identity, "candidate": candidate, "control": progressive.SKIPPED_CONTROL,
              "passed": False, "mask_net": net, "net": net}
    progressive.record(work / "progressive_plan.json", original)
    progressive.record(work / f"progressive_candidate_{attempt}.json", candidate)
    progressive.record(work / f"progressive_attempt_{attempt}.json", result)
    return work, state, original, stage, result


def test_primary_rescue_credits_only_its_complete_reference_prefix(modules, tmp_path, monkeypatch):
    progressive, rescue, _ = modules
    work, state, original, stage, result = registered_reserve(tmp_path, progressive, 0, attempt=0)
    progressive.record(work / "progressive_attempt_1.json", {"passed": False})
    free = rescue.MIN_FREE_FIXED + rescue.FIXED_CHECKPOINT_BYTES
    monkeypatch.setattr(rescue.shutil, "disk_usage", lambda _: SimpleNamespace(free=free))
    step = result["candidate"]["infeasible_at"]
    deadline = original["deadline"]
    prefix = rescue.reference_checkpoint(tmp_path, original, stage, step)
    assert not rescue.can_reopen(work, state, deadline, attempt=0)

    assert checkpoint(prefix.parents[1], step, progressive.record) == prefix
    assert rescue.can_reopen(work, state, deadline, attempt=0)
    (prefix / "recovery_average.pt").unlink()
    assert not rescue.can_reopen(work, state, deadline, attempt=0)


def test_capped_cadence_recovery_refuses_a_large_accuracy_miss(modules, tmp_path):
    progressive, rescue, _ = modules
    attempt = progressive.LAYER_CAPPED_CADENCE
    work, state, original, stage, result = registered_reserve(tmp_path, progressive, 0, attempt=attempt,
                                                             spaced_control=True, top1=.8338)
    assert rescue.candidate_source(work, state, original, stage, result, attempt) is None


def test_after_headroom_retry_preserves_the_original_dose_and_checks_both_failed_probes(modules, tmp_path, monkeypatch):
    progressive, rescue, tail = modules
    reanchor = importlib.import_module("pruning_progressive_reanchor")
    work, state, original, stage, result = registered_reserve(tmp_path, progressive, 0, attempt=0,
                                                             after_headroom=True, top1=.8334)
    assert rescue.candidate_source(work, state, original, stage, result, 0) is None
    probe_plan, baseline = {"deadline": original["deadline"]}, {"passed": False, "checkpoint": "verified-constant"}
    alternate = {"passed": False, "checkpoint": "verified-alternate"}
    alternate_work = work / reanchor.ALTERNATE_RATE
    alternate_work.mkdir()
    monkeypatch.setattr(reanchor, "_alternate_probe", lambda *a, **k: alternate)
    monkeypatch.setattr(reanchor, "_verified_probe", lambda *a: baseline)
    monkeypatch.setattr(reanchor.shutil, "disk_usage", lambda *_: SimpleNamespace(free=0))
    monkeypatch.setattr(rescue, "verify_rejected_dose", lambda *a, **k: (stage.nominal_net, stage.nominal_net))
    witness = progressive.recipe_digest((probe_plan, baseline, alternate))
    recovery_work = work / rescue.recovery_directory(rescue.AFTER_HEADROOM)
    assert reanchor._recover_after_headroom(tmp_path, work, state, original, probe_plan, baseline) is None
    progressive.record(alternate_work / "result.json", alternate)
    assert not reanchor._after_headroom_ready(tmp_path, work, state, original, probe_plan)
    with pytest.raises(ValueError, match="requires its exhausted headroom evidence"):
        rescue.freeze(tmp_path, recovery_work, state, original, stage, result, attempt=rescue.AFTER_HEADROOM)
    frozen = rescue.freeze(tmp_path, recovery_work, state, original, stage, result,
                           attempt=rescue.AFTER_HEADROOM, headroom_witness=witness)
    assert reanchor._after_headroom_ready(tmp_path, work, state, original, probe_plan)
    assert frozen["grad_accum_steps"] == 2 and frozen["net"] == stage.nominal_net
    assert frozen["min_top1"] == original["min_top1"] and frozen["first_check_top1_slack"] == .001
    assert frozen["sources"]["candidate"] == result["candidate"]["checkpoint"]
    assert tail.tail_run(frozen, "candidate").endswith("_near_miss_after_headroom_candidate")
    end = frozen["start"] + 750
    candidate = {"passed": True, "checkpoint": str(tmp_path / "recovered/ckpt" / f"step_{end:08d}"),
                 "window": [{"step": step} for step in progressive.holdout_window(end)]}
    passed = {"passed": True, "candidate": candidate, "net": stage.nominal_net}

    def replay(*args, **options):
        assert args == (tmp_path, work, state, original, stage, result)
        assert options == {"attempt": rescue.AFTER_HEADROOM, "headroom_witness": witness}
        return frozen, passed

    monkeypatch.setattr(reanchor, "replay_rescue", replay)
    retry, replayed_stage, success = reanchor._recover_after_headroom(tmp_path, work, state, original, probe_plan, baseline)
    assert replayed_stage == stage and success["recovery_end"] == end and success["net"] == stage.nominal_net
    assert progressive.reanchor_acceptance_reason(retry) == "progressive_after_headroom_recovery_pair"

    fixed_step = frozen["start"] + 250
    failed = {"passed": False, "infeasible_at": fixed_step,
              "checkpoint": str(tmp_path / tail.tail_run(frozen, "candidate") / "ckpt" / f"step_{fixed_step:08d}"),
              "window": [{"step": fixed_step, "t": time.time(), "top1": .8333, "loss": .6307}]}
    measured = {"passed": False, "candidate": failed}
    retry_stage = progressive.Stage(start=frozen["start"], cuts=15, target=stage.target // 2, lr=stage.floor_lr)
    probe_plan["retry_stage"] = asdict(retry_stage)
    progressive.record(recovery_work / "result.json", measured)
    assert not reanchor._after_headroom_ready(tmp_path, work, state, original, probe_plan)
    new_witness = progressive.recipe_digest((probe_plan, baseline, alternate))
    progressive.record(recovery_work / "plan.json", {**frozen, "headroom_witness": new_witness})
    monkeypatch.setattr(reanchor, "verify_tail", lambda *_: failed)
    assert reanchor._incumbent_probe_trial(tmp_path, work, state, original, probe_plan, baseline)[0] == retry_stage
    progressive.record(recovery_work / "result.json", {**measured, "candidate": {**failed, "infeasible_at": fixed_step + 250}})
    with pytest.raises(ValueError, match="verified pre-cutoff fixed-mask recovery miss"):
        reanchor._incumbent_probe_trial(tmp_path, work, state, original, probe_plan, baseline)
    alternate["passed"] = True
    assert reanchor._recover_after_headroom(tmp_path, work, state, original, probe_plan, baseline) is None
    assert reanchor._incumbent_probe_trial(tmp_path, work, state, original, probe_plan, baseline) is None


def test_regular_near_miss_uses_the_accepted_fixed_mask_recovery_settings(modules, tmp_path):
    progressive, rescue, _ = modules
    _, _, original, stage, result = registered_reserve(tmp_path, progressive, 0, attempt=0, spaced_control=True)
    original.update(training_seed=7, fixed_recovery_grad_accum_steps=2)
    source = Path(result["candidate"]["checkpoint"])
    step = result["candidate"]["infeasible_at"]
    frozen = rescue.recovery_plan(tmp_path, original, stage, result, source, step, stage.nominal_net, 0, None)
    assert (frozen["grad_accum_steps"], frozen["training_seed"], frozen["lr"]) == (2, 7, stage.floor_lr)
    assert frozen["spaced_prefix_holdouts"] is True
    assert progressive.comparison_control_key(original, stage, stage.end) in frozen["sources"]["control"]


def test_unstarted_recovery_can_reuse_a_committed_parent_after_legacy_stage_registration(modules, tmp_path):
    progressive, rescue, _ = modules
    _, parent, original, stage, result = registered_reserve(tmp_path, progressive, 0, attempt=0, spaced_control=True)
    original.update(training_seed=7, max_layer_cut_fraction=.12)
    parent.update(accepted_at=time.time() - 10, reason=progressive.CAPPED_RECOVERY_ACCEPTANCE,
                  deadline_policy={"progressive": {"work": original["work"], "max_layer_cut_fraction": .12,
                                                 "registration_sha256": original["registration_sha256"], "cadence_tail_sha256": "a" * 64}})
    history = tmp_path / f"cycle_{parent['cycle']:03d}"
    history.mkdir()
    progressive.record(history / "accepted.json", parent)
    source = Path(result["candidate"]["checkpoint"])
    step = result["candidate"]["infeasible_at"]
    args = (tmp_path, original, stage, result, source, step, stage.nominal_net, 0)
    legacy = rescue.recovery_plan(*args, None, accepted_parent=parent)
    assert "grad_accum_steps" not in legacy
    progressive.record(history / progressive.COMMIT, {"receipt_sha256": progressive.recipe_digest(parent), "at": time.time()})
    frozen = rescue.recovery_plan(*args, None, accepted_parent=parent)
    assert (frozen["grad_accum_steps"], frozen["training_seed"], frozen["lr"]) == (2, 7, stage.floor_lr)
    assert frozen["accepted_recovery_parent_sha256"] == progressive.recipe_digest(parent)
    assert frozen["sources"] == legacy["sources"] and frozen["spaced_prefix_holdouts"] is True
    assert frozen["end"] == step + 1000 and frozen["first_check_top1_slack"] == .001
    assert rescue.recovery_plan(*args, frozen, accepted_parent=parent) == frozen
    assert rescue.recovery_plan(*args, legacy, accepted_parent=parent) == legacy


@pytest.mark.parametrize("condition", ["headroom", "low_disk", "started_rotation", "large_miss"])
def test_close_primary_recovery_is_retained_only_with_space_for_reserve(modules, tmp_path, monkeypatch, condition):
    progressive, rescue, _ = modules
    work, parent, original, stage, outcome = registered_reserve(tmp_path, progressive, 0, attempt=0)
    original.update(max_layer_cut_fraction=.12, fixed_recovery_grad_accum_steps=2)
    source = Path(outcome["candidate"]["checkpoint"])
    step = outcome["candidate"]["infeasible_at"]
    plan = rescue.recovery_plan(tmp_path, original, stage, outcome, source, step, stage.nominal_net, 0, None)
    recovery = work / rescue.PRIMARY_DIRECTORY
    recovery.mkdir()
    progressive.record(recovery / "plan.json", plan)
    tip = checkpoint(tmp_path / rescue.tail_run(plan, "candidate"), step + 500, progressive.record)
    result = {"candidate": {"checkpoint": str(tip), "infeasible_at": step + 500, "passed": False,
                            "window": [{"step": step + 250, "top1": .8354, "loss": .63},
                                       {"step": step + 500, "top1": .8339 if condition == "large_miss" else .8344,
                                        "loss": .6297}]}, "passed": False}
    progressive.record(recovery / "result.json", result)
    if condition == "started_rotation":
        (recovery / "rejected_candidate_rotation.json").touch()
    free = rescue.WIDENED_MIN_FREE - (condition == "low_disk")
    monkeypatch.setattr(rescue.shutil, "disk_usage", lambda _: SimpleNamespace(free=free))
    retired = []
    monkeypatch.setattr(rescue, "retire_failed_rescue_candidate", lambda *a, **k: retired.append(k["attempt"]))
    assert rescue.keep_failed_primary_recovery(tmp_path, work, original) is (condition == "headroom")
    rescue.retire_failed_recovery(tmp_path, work, parent, original, stage, outcome, 0)
    assert retired == ([] if condition == "headroom" else [0])


@pytest.mark.parametrize("index", [0, 1, 2])
def test_near_miss_freezes_the_verified_reserve_at_its_actual_step(modules, tmp_path, monkeypatch, index):
    progressive, rescue, _ = modules
    work, state, original, stage, result = registered_reserve(tmp_path, progressive, index)

    def dose(plan, accepted, recipe, path, *, endpoint):
        assert (plan, accepted, recipe, endpoint) == (original, state, stage, stage.window[index])
        assert path.name == f"step_{endpoint:08d}"
        return stage.nominal_net, stage.nominal_net

    monkeypatch.setattr(rescue, "verify_dose", dose)
    plan = rescue.freeze(tmp_path, work / rescue.DIRECTORY, state, original, stage, result)
    assert plan["start"] == stage.window[index] and plan["end"] == stage.window[index] + 750
    assert plan["net"] == stage.nominal_net and plan["lr"] == stage.lr
    assert plan["sources"]["candidate"] == result["candidate"]["checkpoint"]
    assert rescue.freeze(tmp_path, work / rescue.DIRECTORY, state, original, stage, result) == plan


@pytest.mark.parametrize(("attempt", "offset", "top1", "loss", "relative_ce", "expected", "single_opening"), [
    (0, 0, .8348, .628, False, True, False),
    (1, 250, .8345, .628, False, True, False),
    (1, 500, .8348, .628, False, True, False),
    (0, 0, .8344, .628, False, False, False),
    (1, 500, .8347, .6324541997909546, False, False, False),
    (1, 500, .8347, .6324541997909546, True, True, False),
    (1, 500, .8347, .63251, True, False, False),
    (1, 500, .8344, .6324541997909546, True, False, False),
    (1, 500, .8347, .6324541997909546, "late", True, False),
    (0, 500, .8348, .628, False, True, True),
    (1, 500, .8344, .628, False, False, True),
    (1, 0, .8346, .6302, "single_tail", True, True),
    (1, 0, .8344, .6302, "single_tail", False, True),
])
def test_short_recovery_binds_the_actual_rejected_endpoint(
    modules, tmp_path, monkeypatch, attempt, offset, top1, loss, relative_ce, expected, single_opening,
):
    progressive, rescue, _ = modules
    work = tmp_path / "cycle_410/progressive_v3"
    work.mkdir(parents=True)
    primary = progressive.Stage(start=1115500, cuts=1 if single_opening else 8 if attempt else 4, target=23760, lr=1.9e-6)
    parent = checkpoint(tmp_path / "accepted", primary.start, progressive.record)
    previous = {"work": "progressive_v3", "registration_sha256": "registered", "four_cut_tail": True}
    state = {"cycle": 409, "step": primary.start, "checkpoint": str(parent), "live_weights": 115130318,
             "deadline_policy": {"progressive": previous}}
    original = {"work": "progressive_v3", "cycle": 410, "stage": asdict(primary), "source": str(parent), "parent": str(parent),
                "deadline": time.time() + 18000, "registration_sha256": "registered", "candidate_first": True,
                "min_top1": .835, "max_loss": .69, "total": 295889472, "checkpoint_every": 1250,
                "continuous_compact_recovery": True, "stop_infeasible": True, "continue_feasible_window": True,
                "decision_holdout_only": True, "four_cut_tail": True, "fixed_recovery_grad_accum_steps": 2,
                "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12, "training_seed": 0}
    if attempt and not single_opening:
        original.update(incumbent_cuts=4, compact_width_growth=True, bind_control_schedule=True)
    if relative_ce:
        prior = {"step": primary.start, "t": time.time() - 180, "kind": "holdout", "evaluator": "deterministic_eager",
                 "top1": .8356, "loss": .632242026424408}
        state.update(holdout=prior, accepted_at=time.time() - 120)
        (parent.parents[1] / "metrics.jsonl").write_text(json.dumps(prior) + "\n")
        original["control_source_holdout_sha256"] = progressive.recipe_digest(prior)
        ceiling = progressive.compact_rescue_parent_ce(original, state)
        assert ceiling == prior["loss"] + .00025
        if relative_ce is True or relative_ce == "single_tail":
            original["compact_rescue_max_ce"] = ceiling
    stage = progressive.reserve_stage(primary, original, False) if attempt else primary
    endpoint = stage.end + offset
    run = tmp_path / progressive.arm_name(tmp_path, original, f"candidate_{attempt}", moving=True)
    rows = {step: {"step": step, "t": time.time(), "kind": "holdout", "loss": loss, "evaluator": "deterministic_eager",
                   "top1": .8348 if step < endpoint - 500 else .836 if step < endpoint else top1}
            for step in range(stage.window[0], endpoint + 1, 250)}
    if relative_ce == "single_tail":
        rows[stage.window[0]].update(top1=.8347, loss=.63065)
        rows[stage.window[1]].update(top1=.8353, loss=.63066)
    if relative_ce:
        rows[endpoint]["forward_path"] = "mnv5_rmsnorm_no_grad_bf16_v1"
    gate = progressive.progressive_gate(stage, original)
    decision = gate.decision(rows, stage.start, endpoint, 250)
    tip = checkpoint(run, endpoint, progressive.record, tracker={RECOVERY_DECISION: decision})
    inputs = progressive.arm_inputs(original, stage, run.name, moving=True)
    inputs.update({"train.ckpt_every": progressive.recovery_ceiling(stage, original) - stage.start,
                   "train.deterministic_recovery_holdout": True})
    config = {}
    for key, value in inputs.items():
        group, _, field = key.partition(".")
        if field:
            config.setdefault(group, {})[field] = value
        else:
            config[group] = value
    progressive.record(run / "config.json", config)
    events = [event for row in rows.values() for event in ({"step": row["step"], "kind": "recovery_weight_average"}, row)]
    (run / "metrics.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    identity = {"plan_sha256": progressive.recipe_digest(original), "stage": asdict(stage)}
    candidate = {**identity, "run": run.name, "checkpoint": str(tip), "endpoint": endpoint, "passed": False}
    if offset < 500:
        candidate["infeasible_at"] = endpoint
    else:
        candidate["window"] = [rows[step] for step in progressive.holdout_window(endpoint)]
    physical_net = stage.nominal_net - 1 if not attempt else stage.nominal_net
    monkeypatch.setattr(progressive, "verify_dose", lambda *_a, **_kw: (stage.nominal_net, physical_net))
    monkeypatch.setattr(rescue, "verify_dose", progressive.verify_dose)
    monkeypatch.setattr(rescue.shutil, "disk_usage", lambda _: SimpleNamespace(free=24 * 2**30))
    result = progressive.verify_decision(tmp_path, original, state, stage, candidate, progressive.SKIPPED_CONTROL)
    assert result["net"] == (physical_net if offset == 500 else 0)
    progressive.record(work / "progressive_plan.json", original)
    progressive.record(work / f"progressive_candidate_{attempt}.json", candidate)
    progressive.record(work / f"progressive_attempt_{attempt}.json", result)

    if relative_ce == "single_tail":
        special = rescue.SINGLE_OPENING_RESERVE
        directory = work / rescue.recovery_directory(special)
        assert rescue.candidate_source(work, state, original, stage, result, 1) is None
        assert not rescue.can_reopen(work, state, original["deadline"])
        plan = rescue.freeze(tmp_path, directory, state, original, stage, result, attempt=special, headroom_witness="verified probe miss")
        assert (plan is not None) is expected
        if plan is not None:
            assert plan["reserve_sha256"] == progressive.recipe_digest(result)
            assert plan["headroom_witness"] == "verified probe miss"
            assert plan["start"] == endpoint and plan["end"] == endpoint + 1000 and plan["net"] == physical_net
            assert rescue.tail_run(plan, "candidate").endswith("near_miss_single_opening_reserve_candidate")
            assert not (work / rescue.DIRECTORY).exists()
            with pytest.raises(ValueError, match="registered near-miss recovery changed"):
                rescue.freeze(tmp_path, directory, state, original, stage, result, attempt=special, headroom_witness="changed probe")
        return

    if relative_ce == "late":
        reanchor = importlib.import_module("pruning_progressive_reanchor")
        directory = work / rescue.recovery_directory(rescue.LATE_RESERVE)
        assert not rescue.can_reopen(work, state, original["deadline"], attempt=attempt)
        assert not rescue.can_reopen_late_reserve(tmp_path, work, state, original, original["deadline"])
        assert rescue.freeze(tmp_path, directory, state, original, stage, result, attempt=rescue.LATE_RESERVE) is None
        monkeypatch.setattr(reanchor, "rejected_reanchor_witness", lambda *_: "verified failed reanchor")
        assert rescue.can_reopen_late_reserve(tmp_path, work, state, original, original["deadline"])
        plan = rescue.freeze(tmp_path, directory, state, original, stage, result, attempt=rescue.LATE_RESERVE)
        assert plan["reserve_sha256"] == progressive.recipe_digest(result)
        assert plan["net"] == physical_net and plan["start"] == endpoint and plan["end"] == endpoint + 1000
        assert "near_miss_late_reserve_candidate" in rescue.tail_run(plan, "candidate")
        assert not (work / rescue.DIRECTORY).exists() and progressive.read(work / "progressive_plan.json") == original
        assert rescue.freeze(tmp_path, directory, state, original, stage, result, attempt=rescue.LATE_RESERVE) == plan
        progressive.record(directory / "result.json", {"passed": False})
        assert not rescue.can_reopen_late_reserve(tmp_path, work, state, original, original["deadline"])
        monkeypatch.setattr(reanchor, "rejected_reanchor_witness", lambda *_: "different reanchor outcome")
        with pytest.raises(ValueError, match="registered near-miss recovery changed"):
            rescue.freeze(tmp_path, directory, state, original, stage, result, attempt=rescue.LATE_RESERVE)
        return

    assert rescue.can_reopen(work, state, original["deadline"], attempt=attempt) is expected
    if not attempt and expected:
        rotations = []
        with monkeypatch.context() as tight_space:
            tight_space.setattr(rescue.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
            tight_space.setattr(progressive, "run_attempt", lambda *_a, **_kw: result)
            tight_space.setattr(progressive, "rotate_rejected_primary", lambda *_: rotations.append(True))
            assert progressive.primary_attempt(tmp_path, work, original, state, stage, None) == result
            assert not rotations
    directory = work / rescue.recovery_directory(attempt)
    plan = rescue.freeze(tmp_path, directory, state, original, stage, result, attempt=attempt)
    assert (plan is not None) is expected
    if plan is not None:
        assert plan["start"] == endpoint and plan["end"] == endpoint + 1000 and plan["grad_accum_steps"] == 1
        assert plan["net"] == physical_net and plan["mask_net"] == stage.nominal_net and plan["minimum_net"] == stage.minimum_net
        key = progressive.comparison_control_key(original, stage, endpoint)
        assert Path(plan["sources"]["control"]).parents[1].name.endswith(f"control_{key}")
        assert rescue.freeze(tmp_path, directory, state, original, stage, result, attempt=attempt) == plan
        assert rescue.candidate_source(work, state, {**original, "four_cut_tail": False}, stage, result, attempt) is None
        if not attempt:
            progressive.record(tmp_path / "accepted.json", state)
            end = endpoint + 750
            prefix = Path(plan["sources"]["control"])
            assert checkpoint(prefix.parents[1], endpoint, progressive.record) == prefix
            tips = {role: checkpoint(tmp_path / rescue.tail_run(plan, role), end, progressive.record)
                    for role in ("candidate", "control")}
            arms = {role: {"checkpoint": str(cp), "passed": True, "window": [{"step": end}]} for role, cp in tips.items()}
            pair = {**arms, "passed": False, "paired": [], "plan_sha256": progressive.recipe_digest(plan),
                    "live_weights": state["live_weights"] - physical_net, "net": physical_net}
            progressive.record(directory / "result.json", pair)
            monkeypatch.setattr(rescue, "continuous_reference", lambda *_: None)
            monkeypatch.setattr(rescue, "verify_tail", lambda path, _plan, role: arms[role])
            monkeypatch.setattr(rescue, "pair_result", lambda *_: pair)
            rescue.retire_failed_recovery(tmp_path, work, state, original, stage, result, attempt)
            assert (directory / "rejected_pair_rotation.json").is_file()
            assert prefix.is_dir() and tip.is_dir() and parent.is_dir()
            assert not any(cp.exists() for cp in tips.values())


@pytest.mark.parametrize("candidate_passed", [False, True])
@pytest.mark.parametrize("batch128", [False, True])
def test_saved_reserve_recovery_runs_candidate_before_the_matched_control(
    modules, tmp_path, monkeypatch, candidate_passed, batch128,
):
    progressive, _, _ = modules
    ema = importlib.import_module("pruning_progressive_rescue_ema")
    runner = importlib.import_module("pruning_progressive_rescue_batch") if batch128 else ema
    work = tmp_path / "cycle_414" / "progressive_v3"
    work.mkdir(parents=True)
    deadline = time.time() + 18000
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=18000)
    stage = progressive.Stage(start=1121000, cuts=4, target=11880, lr=1.9e-6)
    original = {"deadline": deadline}
    start, end = (1122750, 1124250) if batch128 else (1123250, 1124000)
    plan = {"attempt": runner.ATTEMPT, "deadline": deadline, "start": start, "end": end}
    plans = ({}, plan) if batch128 else ({}, {}, plan)
    monkeypatch.setattr(runner, "_plan" if batch128 else "_plans", lambda *a: plans)
    monkeypatch.setattr(runner, "_enough_for_pair", lambda *a: True)
    events = []

    def arm(root, directory, plan, budget, role):
        events.append(role)
        passed = candidate_passed or role == "control"
        return {"passed": passed,
                "window": [{"step": step, "t": time.time(), "top1": .836 if passed else .834, "loss": .63,
                            "evaluator": "deterministic_eager"}
                           for step in range(plan["start"] + 250, plan["end"] + 1, 250)]}

    monkeypatch.setattr(ema, "arm", arm)
    monkeypatch.setattr(runner, "continuous_reference" if batch128 else "_matched_prefix", lambda *a: events.append("prefix"))
    monkeypatch.setattr(runner, "pair_result", lambda _plan, _state, candidate, control: {
        "candidate": candidate, "control": control, "passed": True,
    })
    run = runner.run_batch if batch128 else runner.run_ema
    result = run(tmp_path, work, {}, original, stage, {}, compute)
    assert (result is not None) is candidate_passed
    assert events == (["candidate", "prefix", "control"] if candidate_passed else ["candidate"])
    terminal = progressive.read(work / runner.DIRECTORY / "result.json")
    assert terminal["passed"] is candidate_passed
    if not candidate_passed:
        assert run(tmp_path, work, {}, original, stage, {}, compute) is None
        assert events == ["candidate"]


@pytest.mark.parametrize("candidate_passed", [False, True])
@pytest.mark.parametrize("attempt", [0, 1, "compact", "compact_four"])
def test_near_miss_uses_the_control_only_after_absolute_pass_and_replays_its_receipt(
    modules, tmp_path, monkeypatch, candidate_passed, attempt,
):
    progressive, rescue, tail = modules
    compact = attempt in ("compact", "compact_four")
    work, state, original, stage, result = registered_reserve(tmp_path, progressive, 1, attempt=attempt)
    compute = SimpleNamespace(deadline=original["deadline"])
    monkeypatch.setattr(rescue.shutil, "disk_usage", lambda _: SimpleNamespace(free=24 * 2**30))
    space = []
    monkeypatch.setattr(rescue, "check_resources", lambda root, *, minimum_free: space.append(minimum_free))
    monkeypatch.setattr(rescue, "verify_dose", lambda *a, **k: (stage.nominal_net, stage.nominal_net))
    monkeypatch.setattr(tail, "physical_nonzeros", lambda *a: state["live_weights"] - stage.nominal_net)
    events = []
    results = {}

    def arm(root, work_dir, plan, budget, role):
        assert plan["lr"] == (stage.floor_lr if attempt == 0 or compact else stage.lr)
        assert ("near_miss_primary" in rescue.tail_run(plan, role)) == (attempt == 0)
        assert ("near_miss_compact" in rescue.tail_run(plan, role)) == compact
        events.append(role)
        cp = checkpoint(root / rescue.tail_run(plan, role), plan["end"], progressive.record)
        progressive.record(cp.parents[1] / "config.json", {k: {} for k in ("seed", "data", "aug", "model", "optim")})
        results[role] = {"checkpoint": str(cp), "passed": candidate_passed or role == "control",
                         "window": [{"step": s, "loss": .63, "top1": .836 if candidate_passed else .834}
                                    for s in range(plan["start"] + 250, plan["end"] + 1, 250)]}
        return results[role]

    monkeypatch.setattr(rescue, "arm", arm)
    monkeypatch.setattr(rescue, "reference", lambda *a: events.append("prefix"))
    monkeypatch.setattr(rescue, "verify_prefix", lambda *a: None)
    monkeypatch.setattr(rescue, "verify_tail", lambda path, plan, role: results[role])
    if attempt == 0:
        assert not rescue.can_reopen(work, state, original["deadline"], attempt=0)
        progressive.record(work / "progressive_attempt_1.json", {"passed": False})
    if not compact:
        assert rescue.can_reopen(work, state, original["deadline"], attempt=attempt)
    accepted = rescue.run_rescue(tmp_path, work, state, original, stage, result, compute, attempt=attempt)
    assert bool(accepted) == candidate_passed
    assert events == (["candidate", "prefix", "control"] if candidate_passed else ["candidate"])
    if not compact:
        assert not rescue.can_reopen(work, state, original["deadline"], attempt=attempt)
    assert rescue.run_rescue(tmp_path, work, state, original, stage, result, compute, attempt=attempt) == accepted
    assert events == (["candidate", "prefix", "control"] if candidate_passed else ["candidate"])
    if compact:
        assert space == ([rescue.MIN_FREE_FIXED, rescue.MIN_FREE_FIXED + rescue.FIXED_CHECKPOINT_BYTES]
                         if candidate_passed else [rescue.MIN_FREE_FIXED])
        if candidate_passed:
            plan, decision = accepted
            assert plan["skip_start_eval"] and plan["stop_infeasible"] and decision["net"] == stage.nominal_net
        return
    if not candidate_passed:
        return

    plan, decision = accepted
    assert plan.get("skip_start_eval", False) is (attempt == 0)
    assert plan.get("stop_infeasible", False) is (attempt == 0)
    if attempt == 1:
        primary = {"passed": False, "reason": "primary cut missed quality"}
        progressive.record(work / "progressive_candidate_0.json", primary)
        progressive.record(work / "progressive_attempt_0.json", {
            "passed": False, "plan_sha256": progressive.recipe_digest(original), "stage": original["stage"],
            "candidate": primary, "control": progressive.SKIPPED_CONTROL,
        })
    proof = {"work": original["work"], "attempt": attempt, "stage": asdict(stage), "quality_streak": 0,
             "registration_sha256": original["registration_sha256"], "decision_sha256": progressive.recipe_digest(decision),
             "rescue_sha256": progressive.recipe_digest(plan)}
    pending = {"deadline_policy": {"progressive": proof}, "checkpoint": decision["candidate"]["checkpoint"],
               "step": plan["end"], "net_removed": decision["net"], "live_weights": decision["live_weights"]}
    monkeypatch.setattr(progressive, "committed_before", lambda *args, **kwargs: True)
    assert progressive.verify_pending(work.parent, state, pending, cutoff=original["deadline"])
    proof["rescue_sha256"] = "wrong"
    with pytest.raises(ValueError, match="changed the verified fixed-mask pair"):
        progressive.verify_pending(work.parent, state, pending, cutoff=original["deadline"])


@pytest.mark.parametrize("interrupt", [False, True])
def test_failed_primary_rescue_retires_only_its_verified_candidate_tip(modules, tmp_path, monkeypatch, interrupt):
    progressive, rescue, tail = modules
    work, state, original, stage, result = registered_reserve(tmp_path, progressive, 1, attempt=0)
    progressive.record(tmp_path / "accepted.json", state)
    monkeypatch.setattr(rescue, "verify_dose", lambda *a, **k: (stage.nominal_net, stage.nominal_net))
    recovery = work / rescue.PRIMARY_DIRECTORY
    plan = rescue.freeze(tmp_path, recovery, state, original, stage, result, attempt=0)
    start = plan["start"]
    source = Path(plan["sources"]["candidate"])
    control = Path(plan["sources"]["control"])
    assert checkpoint(control.parents[1], start, progressive.record) == control
    rows = {start + 250 * i: {"step": start + 250 * i, "kind": "holdout", "top1": top1, "loss": .63,
                             "evaluator": "deterministic_eager"} for i, top1 in enumerate((.8354, .8348), 1)}
    step = max(rows)
    gate = tail.near_miss_candidate_gate(plan, "candidate")
    run = tmp_path / tail.tail_run(plan, "candidate")
    tip = checkpoint(run, step, progressive.record,
                     tracker={RECOVERY_DECISION: gate.decision(rows, start, step, 250)})
    config = {"init": {"ckpt": str(source)}, "prune": {"enabled": False}, "defrost": {"enabled": False},
              "collector": {"enabled": False}, "optim": {"lr": plan["lr"], "schedule": "constant"},
              "data": {"eval_splits": ["holdout"]}, "model": {"drop_rate": .2},
              "aug": {"train_img_size": 224, "smoothing": 0.},
              "train": {"steps": 750, "eval_every": 250, "eval_relative": True, "eval_at_start": False,
                        "fixed_recovery_average_start": start, "recovery_weight_average_every": 250,
                        "deterministic_recovery_holdout": True,
                        "recovery": {"min_steps": 750, "max_steps": 750, "max_loss": .69, "min_top1": .835,
                                     "stop_infeasible": True}}}
    progressive.record(run / "config.json", config)
    events = [event for at, row in rows.items() for event in ({"step": at, "kind": "recovery_weight_average"}, row)]
    metrics = run / "metrics.jsonl"
    metrics.write_text("".join(json.dumps(event) + "\n" for event in events))
    monkeypatch.setattr(tail, "same_checkpoint_masks", lambda parent, saved: (parent, saved) == (source, tip))
    failed = tail.verify_tail(tip, plan, "candidate")
    outcome = {"candidate": failed, "passed": False}
    monkeypatch.setattr(rescue, "arm", lambda *a, **k: failed)
    compute = SimpleNamespace(deadline=original["deadline"])
    witness = recovery / "rejected_candidate_rotation.json"
    if interrupt:
        def stop_before_unlink(path):
            assert path == tip and witness.is_file()
            raise OSError("interrupted after verification")

        with monkeypatch.context() as changes:
            changes.setattr(rescue.shutil, "rmtree", stop_before_unlink)
            with pytest.raises(OSError, match="after verification"):
                rescue.run_rescue(tmp_path, work, state, original, stage, result, compute, attempt=0)
        assert tip.is_dir()
        monkeypatch.setattr(rescue, "verify_tail", lambda *a: pytest.fail("repeated first-unlink verification"))

    assert rescue.run_rescue(tmp_path, work, state, original, stage, result, compute, attempt=0) is None
    assert not tip.exists() and source.is_dir() and control.is_dir() and Path(state["checkpoint"]).is_dir()
    assert metrics.read_text() == "".join(json.dumps(event) + "\n" for event in events)
    assert progressive.read(recovery / "plan.json") == plan and progressive.read(recovery / "result.json") == outcome
    assert progressive.read(witness) == {"checkpoint": str(tip), "plan_sha256": progressive.recipe_digest(plan),
                                         "result_sha256": progressive.recipe_digest(outcome)}
    assert rescue.retire_failed_rescue_candidate(tmp_path, work, state, original, stage, result, attempt=0)


@pytest.mark.parametrize("mode", ["interrupted", "wrong_pair", "shared_prefix", "full_reference", "passed"])
def test_terminal_reserve_pair_retires_only_its_private_verified_checkpoints(modules, tmp_path, monkeypatch, mode):
    progressive, rescue, tail = modules
    index = 2 if mode == "full_reference" else 0
    work, state, original, stage, result = registered_reserve(tmp_path, progressive, index,
                                                             separate_reserve=mode != "shared_prefix")
    progressive.record(tmp_path / "accepted.json", state)
    primary = progressive.Stage(**original["stage"])
    primary_run = tmp_path / progressive.arm_name(tmp_path, original, "candidate_0", moving=True)
    primary_tip = checkpoint(primary_run, primary.window[0], progressive.record)
    progressive.record(work / "progressive_attempt_0.json",
                       {"candidate": {"checkpoint": str(primary_tip), "infeasible_at": primary.window[0]}})
    monkeypatch.setattr(rescue, "verify_dose", lambda *a, **k: (stage.nominal_net, stage.nominal_net))
    recovery = work / rescue.DIRECTORY
    plan = rescue.freeze(tmp_path, recovery, state, original, stage, result)
    start = plan["start"]
    sources = {role: Path(path) for role, path in plan["sources"].items()}
    prefix_run = sources["control"].parents[1]
    assert checkpoint(prefix_run, start, progressive.record) == sources["control"]

    def write_rows(run, rows):
        metrics = run / "metrics.jsonl"
        events = [event for row in rows for event in ({"step": row["step"], "kind": "recovery_weight_average"}, row)]
        metrics.write_text("".join(json.dumps(event) + "\n" for event in events))
        return metrics

    def row(step, top1):
        return {"step": step, "kind": "holdout", "top1": top1, "loss": .63, "evaluator": "deterministic_eager"}

    moving_config = progressive.read(sources["candidate"].parents[1] / "config.json")
    moving_config.update({"seed": 1, "model": {"drop_rate": .2}, "aug": {"train_img_size": 224, "smoothing": 0.}})
    progressive.record(sources["candidate"].parents[1] / "config.json", moving_config)
    prefix_config = {key: moving_config[key] for key in ("seed", "model", "aug")}
    for key, value in progressive.arm_inputs(original, stage, prefix_run.name, moving=False).items():
        section, field = key.split(".")
        prefix_config.setdefault(section, {})[field] = value
    prefix_config.update(collector={"enabled": False})
    prefix_config["train"].update(deterministic_recovery_holdout=True, staged_endpoint=start if start < stage.end else None)
    progressive.record(prefix_run / "config.json", prefix_config)
    logs = [write_rows(prefix_run, [row(step, .836) for step in stage.window if step <= start])]
    tips = {}
    for role, top1 in (("candidate", .836), ("control", .836 if mode == "passed" else .845)):
        run = tmp_path / tail.tail_run(plan, role)
        gate = tail.near_miss_candidate_gate(plan, role)
        rows = [row(step, top1) for step in range(start + 250, plan["end"] + 1, 250)]
        tracker = {RECOVERY_DECISION: gate.decision({item["step"]: item for item in rows}, start, plan["end"], 250),
                   COMPLETE_STEP: plan["end"]} if gate else None
        tips[role] = checkpoint(run, plan["end"], progressive.record, tracker=tracker)
        config = {"seed": moving_config["seed"], "model": moving_config["model"], "aug": moving_config["aug"],
                  "init": {"ckpt": str(sources[role])}, "prune": {"enabled": False}, "defrost": {"enabled": False},
                  "collector": {"enabled": False}, "optim": {"lr": plan["lr"], "schedule": "constant"},
                  "data": {"eval_splits": ["holdout"]},
                  "train": {"steps": 750, "eval_every": 250, "eval_relative": True, "fixed_recovery_average_start": start,
                            "recovery_weight_average_every": 250, "deterministic_recovery_holdout": True}}
        if plan.get("skip_start_eval"):
            config["train"]["eval_at_start"] = False
        if gate:
            config["train"]["recovery"] = {key: getattr(gate, key) for key in
                                           ("min_steps", "max_steps", "max_loss", "min_top1", "stop_infeasible")}
        progressive.record(run / "config.json", config)
        logs.append(write_rows(run, rows))
    monkeypatch.setattr(rescue, "verify_control_anchor", lambda root, accepted, tip: start if tip == sources["control"] else None)
    monkeypatch.setattr(tail, "same_checkpoint_masks", lambda parent, saved: (parent, saved) in
                        {(sources[role], tips[role]) for role in tips})
    monkeypatch.setattr(tail, "physical_nonzeros", lambda *a: state["live_weights"] - stage.nominal_net)
    legs = {role: tail.verify_tail(tip, plan, role) for role, tip in tips.items()}
    outcome = tail.pair_result(plan, state, legs["candidate"], legs["control"])
    assert outcome["passed"] is (mode == "passed")
    read_logs = [path.read_bytes() for path in logs]
    witness = recovery / "rejected_pair_rotation.json"
    compute = SimpleNamespace(deadline=original["deadline"])

    def attempt():
        return rescue.run_rescue(tmp_path, work, state, original, stage, result, compute)

    if mode == "wrong_pair":
        outcome["paired"][0]["top1_gap"] = 0.
        progressive.record(recovery / "result.json", outcome)
        with pytest.raises(ValueError, match="verified fixed-mask pair"):
            attempt()
        assert not witness.exists() and all(tip.is_dir() for tip in (*tips.values(), *sources.values()))
        return

    monkeypatch.setattr(rescue, "arm", lambda *args: legs[args[-1]])
    if mode == "interrupted":
        remove = rescue.shutil.rmtree

        def partial_unlink(path):
            assert witness.is_file()
            if path == tips["control"]:
                raise OSError("interrupted after the first checkpoint")
            remove(path)

        with monkeypatch.context() as changes:
            changes.setattr(rescue.shutil, "rmtree", partial_unlink)
            with pytest.raises(OSError, match="after the first checkpoint"):
                attempt()
        assert not tips["candidate"].exists() and tips["control"].is_dir() and sources["control"].is_dir()
        proof = progressive.read(witness)
        progressive.record(witness, {**proof, "result_sha256": "wrong"})
        with pytest.raises(ValueError, match="rotation witness"):
            attempt()
        assert tips["control"].is_dir() and sources["control"].is_dir()
        progressive.record(witness, proof)
        monkeypatch.setattr(rescue, "verify_prefix", lambda *a: pytest.fail("repeated first-unlink verification"))
        monkeypatch.setattr(rescue, "verify_tail", lambda *a: pytest.fail("repeated first-unlink verification"))

    accepted = attempt()
    assert bool(accepted) is (mode == "passed")
    assert sources["candidate"].is_dir() and primary_tip.is_dir() and Path(state["checkpoint"]).is_dir()
    assert [path.read_bytes() for path in logs] == read_logs
    assert progressive.read(recovery / "plan.json") == plan and progressive.read(recovery / "result.json") == outcome
    if mode == "passed":
        assert not witness.exists() and all(tip.is_dir() for tip in (*tips.values(), sources["control"]))
        return
    assert not any(tip.exists() for tip in tips.values())
    assert sources["control"].is_dir() is (mode in ("shared_prefix", "full_reference"))
    assert rescue.retire_failed_rescue_pair(tmp_path, work, state, original, stage, result)


def test_a_large_miss_cannot_reopen_the_controller(modules, tmp_path):
    progressive, rescue, _ = modules
    work, state, original, stage, result = registered_reserve(tmp_path, progressive, 0, top1=.8339)
    assert not rescue.can_reopen(work, state, original["deadline"])
    assert rescue.freeze(tmp_path, work / rescue.DIRECTORY, state, original, stage, result) is None
    assert not (work / rescue.DIRECTORY).exists()


def test_queued_controller_stops_at_a_moving_rejection_before_the_retry(modules, tmp_path, monkeypatch):
    progressive, rescue, _ = modules
    work, state, original, stage, opening = registered_reserve(tmp_path, progressive, 0, attempt=0)
    progressive.record(tmp_path / "accepted.json", state)
    monkeypatch.setattr(progressive, "registered_plan", lambda *a: (original, stage))
    monkeypatch.setenv("SPARSIFY_CONTROLLER_GENERATION", "active")
    monkeypatch.setattr(rescue, "run_rescue", lambda *a, **k: pytest.fail("started recovery before the reload"))
    monkeypatch.setattr(progressive, "run_attempt", lambda *a, **k: pytest.fail("started the reserve before the reload"))

    def finish_primary(*args):
        (tmp_path / "controller-reload").write_text("queued\n")
        return opening

    monkeypatch.setattr(progressive, "primary_attempt", finish_primary)
    with pytest.raises(progressive.ControllerReload, match="cycle 396"):
        progressive.run_cycle(tmp_path, work.parent, state, {"progressive_pruning": {"version": 3}}, None)
    assert progressive.read(tmp_path / "accepted.json") == state
    assert progressive.read(work / "progressive_attempt_0.json") == opening
    assert Path(opening["candidate"]["checkpoint"]).is_dir()


def test_queued_controller_yields_after_saving_failed_recovery_before_rotation(modules, tmp_path, monkeypatch):
    progressive, rescue, _ = modules
    work, state, original, stage, opening = registered_reserve(tmp_path, progressive, 0, attempt=0)
    saved = work / rescue.PRIMARY_DIRECTORY / "plan.json"
    saved.parent.mkdir()
    progressive.record(saved, {})
    monkeypatch.setenv("SPARSIFY_CONTROLLER_GENERATION", "active")
    monkeypatch.setattr(rescue, "freeze", lambda *a, **k: {"end": stage.end})
    retired = []
    monkeypatch.setattr(rescue, "retire_failed_recovery", lambda *a: retired.append(a[-1]))
    tip = Path(opening["candidate"]["checkpoint"])
    failed = {"checkpoint": str(tip), "passed": False}

    def finish_candidate(*args):
        (tmp_path / "controller-reload").write_text("queued\n")
        return failed

    monkeypatch.setattr(rescue, "arm", finish_candidate)
    with pytest.raises(progressive.ControllerReload, match="cycle 396"):
        rescue.run_rescue(tmp_path, work, state, original, stage, opening, None, attempt=0)
    assert progressive.read(saved.parent / "result.json") == {"candidate": failed, "passed": False}
    assert tip.is_dir() and not retired
    monkeypatch.setenv("SPARSIFY_CONTROLLER_GENERATION", "queued")
    monkeypatch.setattr(rescue, "arm", lambda *a: pytest.fail("repeated the completed recovery"))
    assert rescue.run_rescue(tmp_path, work, state, original, stage, opening, None, attempt=0) is None
    assert retired == [0]


@pytest.mark.parametrize("reserve_started", [False, True])
def test_primary_tail_gets_one_opportunity_without_interrupting_a_registered_reserve(modules, tmp_path, monkeypatch, reserve_started):
    progressive, rescue, _ = modules
    work, state, original, stage, opening = registered_reserve(tmp_path, progressive, 0, attempt=0)
    if reserve_started:
        (work / "calibration_1_clock.json").touch()
    settings = {"progressive_pruning": {"version": 3}}
    reserve = progressive.reserve_stage(stage, original, False)
    events = []

    def run_attempt(root, directory, plan, parent, recipe, compute, attempt, *, control_first=False):
        assert attempt == 1 and recipe == reserve
        events.append("reserve")
        return {"passed": False, "candidate": {"passed": False}, "control": progressive.SKIPPED_CONTROL}

    def run_rescue(root, directory, parent, plan, recipe, result, compute, *, attempt=1):
        assert attempt == 0 and recipe == stage and result == opening
        events.append("primary tail")

    monkeypatch.setattr(progressive, "registered_plan", lambda *a: (original, stage))
    monkeypatch.setattr(progressive, "primary_attempt", lambda *a: opening)
    monkeypatch.setattr(progressive, "run_attempt", run_attempt)
    monkeypatch.setattr(rescue, "run_rescue", run_rescue)
    with pytest.raises(progressive.QualityStop, match="headroom recovery exhausted"):
        progressive.run_cycle(tmp_path, work.parent, state, settings, None)
    assert events == (["reserve", "primary tail"] if reserve_started else ["primary tail", "reserve"])


@pytest.mark.parametrize(("skip", "fraction", "role"), [(False, None, "candidate"), (True, None, "candidate"),
                                                        (True, .25, "candidate"), (True, .25, "control")])
@pytest.mark.parametrize("cadence", [False, True, "batch128", "clip"])
def test_tail_cli_uses_its_verified_start_and_keeps_three_new_measurements(
    modules, tmp_path, monkeypatch, skip, fraction, role, cadence,
):
    progressive, _, tail = modules
    campaign = importlib.import_module("pruning_campaign")
    trainer = importlib.import_module("train")
    project = Path(__file__).resolve().parents[1]
    start = 1079000
    batch_recovery = cadence == "batch128"
    larger_batch = cadence is True or batch_recovery
    clipped = cadence == "clip"
    steps = 1500 if batch_recovery else 750
    source = checkpoint(tmp_path / "source", start, progressive.record)
    plan = {"variant": tail.NEAR_MISS_TAIL_VARIANT, "attempt": 0, "work": "progressive_v3", "cycle": 399,
            "parent": str(source), "sources": {role: str(source)}, "start": start, "end": start + steps,
            "lr": 1.9e-6, "max_loss": .69, "min_top1": .835}
    work = tmp_path / "work/near_miss_primary"
    work.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(tail, "check_resources", lambda *a, **k: None)
    def timed_phase(_work, _compute, _role, seconds):
        assert seconds == (2100 if batch_recovery else 1100)
        return lambda: 60

    monkeypatch.setattr(tail, "timed_phase", timed_phase)
    monkeypatch.setattr(trainer, "configure_cuda_training", lambda: None)
    if fraction is not None:
        plan.update(attempt="compact_smooth", recovery_average_new_fraction=fraction)
    if cadence is True:
        plan.update(attempt=progressive.LAYER_CAPPED_CADENCE, grad_accum_steps=2, training_seed=7)
    if batch_recovery:
        plan.update(attempt=tail.LATE_RESERVE_BATCH128, grad_accum_steps=2, training_seed=7)
    if clipped:
        plan.update(attempt=tail.CLIPPED_SINGLE_OPENING_RESERVE, gradient_clip=128.)
    if skip:
        plan["skip_start_eval"] = True
        if not batch_recovery:
            plan["stop_infeasible"] = True
        metrics = source.parents[1] / "metrics.jsonl"
        row = {"step": start, "kind": "holdout", "top1": .8346, "loss": .6285}
        metrics.write_text(json.dumps(row) + "\n")
        with pytest.raises(ValueError, match="finite deterministic holdout"):
            tail.arm(tmp_path, work, plan, None, role)
        metrics.write_text(json.dumps({**row, "evaluator": "deterministic_eager"}) + "\n")

    def check_model(cfg, *args, **kwargs):
        assert cfg.train.eval_at_start is (not skip)
        assert cfg.train.steps == steps and cfg.train.eval_every == 250
        assert cfg.train.fixed_recovery_average_start == start and cfg.train.deterministic_recovery_holdout
        assert getattr(cfg.train, "recovery_average_new_fraction", None) == fraction
        assert getattr(cfg.train, "grad_accum_steps", 1) == (2 if larger_batch else 1)
        if larger_batch:
            assert cfg.seed == 7
        assert cfg.optim.clip_grad == (128. if clipped else None)
        assert getattr(cfg.optim, "clip_grad_before_collect", False) is clipped
        assert cfg.optim.lr == 1.9e-6 and cfg.train.min_holdout_top1 == .82 and cfg.train.max_holdout_loss == .72
        if skip and role == "candidate" and not batch_recovery:
            assert cfg.train.recovery.max_steps == 750 and cfg.train.recovery.stop_infeasible
        else:
            assert getattr(cfg.train, "recovery", None) is None
        raise InterruptedError("verified fixed-mask primary continuation")

    def launch(script, flag, config, *args, **kwargs):
        assert (script, flag) == ("scripts/train.py", "--config")
        monkeypatch.setattr(sys, "argv", ["train", flag, str(project / config), *map(str, args)])
        trainer.main()

    monkeypatch.setattr(trainer, "build_state", check_model)
    monkeypatch.setattr(campaign, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified fixed-mask primary continuation"):
        tail.arm(tmp_path, work, plan, None, role)


@pytest.mark.parametrize(("top1", "terminal", "rolling"), [
    ((.8346,), "trend_stop", False), ((.8354, .8349), "trend_stop", False),
    ((.8354, .8351, .8349), "ceiling", False), ((.8354, .8351, .835), "passed", False),
    ((.8339,), "trend_stop", True), ((.8344, .8349), "trend_stop", True),
    ((.8354, .8351, .835), "passed", True),
    ((.8344, .8354, .8351, .835), "passed", True), ((.8344, .8354, .8351, .8349), "ceiling", True),
])
def test_short_near_miss_replays_only_the_deterministic_candidate_decision(modules, tmp_path, monkeypatch, top1, terminal, rolling):
    progressive, _, tail = modules
    campaign = importlib.import_module("pruning_campaign")
    start = 1080250
    source = checkpoint(tmp_path / "source", start, progressive.record)
    plan = {"variant": tail.NEAR_MISS_TAIL_VARIANT, "work": "progressive_v3", "cycle": 399,
            "sources": {"candidate": str(source)}, "start": start, "end": start + 750,
            "lr": 1.9e-6, "max_loss": .69, "min_top1": .835, "stop_infeasible": True}
    if rolling:
        plan.update(first_check_top1_slack=.001, end=start + 1000)
    gate = tail.near_miss_candidate_gate(plan, "candidate")
    assert tail.near_miss_candidate_gate(plan, "control") is None
    rows = {start + 250 * i: {"step": start + 250 * i, "kind": "holdout", "top1": value, "loss": .63,
                             "evaluator": "deterministic_eager"} for i, value in enumerate(top1, 1)}
    step = max(rows)
    for at in rows:
        if at < step:
            assert gate.decision(rows, start, at, 250) is None
    decision = gate.decision(rows, start, step, 250)
    assert decision["status"] == terminal
    tracker = {RECOVERY_DECISION: decision}
    if terminal == "passed":
        tracker[COMPLETE_STEP] = step
    run = tmp_path / tail.tail_run(plan, "candidate")
    tip = checkpoint(run, step, progressive.record, tracker=tracker)
    config = {"init": {"ckpt": str(source)}, "prune": {"enabled": False}, "defrost": {"enabled": False},
              "collector": {"enabled": False}, "optim": {"lr": 1.9e-6, "schedule": "constant"},
              "data": {"eval_splits": ["holdout"]}, "model": {"drop_rate": .2},
              "aug": {"train_img_size": 224, "smoothing": 0.},
              "train": {"steps": gate.max_steps, "eval_every": 250, "eval_relative": True, "fixed_recovery_average_start": start,
                        "recovery_weight_average_every": 250, "deterministic_recovery_holdout": True,
                        "recovery": {"min_steps": 750, "max_steps": gate.max_steps, "max_loss": .69, "min_top1": .835,
                                     "stop_infeasible": True}}}
    if rolling:
        config["train"]["recovery"]["first_check_top1_slack"] = gate.first_check_top1_slack
    progressive.record(run / "config.json", config)
    with (run / "metrics.jsonl").open("w") as stream:
        for at, row in rows.items():
            for event in ({"step": at, "kind": "recovery_weight_average"}, row):
                stream.write(json.dumps(event) + "\n")
    monkeypatch.setattr(tail, "same_checkpoint_masks", lambda parent, saved: (parent, saved) == (source, tip))
    assert campaign.prepare_training(run, start, plan["end"], gate) == (tip, ())
    result = tail.verify_tail(tip, plan, "candidate")
    assert result["passed"] is (terminal == "passed") and result["window"] == list(rows.values())
    assert result.get("infeasible_at") == (step if terminal == "trend_stop" else None)
    if result["passed"]:
        assert tail.paired_tail_endpoint(plan, result) == step
    progressive.record(tip / "meta.json", {"step": step, "tracker": {RECOVERY_DECISION: {**decision, "offset": 0}}})
    with pytest.raises(ValueError, match="saved deterministic decision"):
        tail.verify_tail(tip, plan, "candidate")


@pytest.mark.parametrize("endpoint", [750, 1000])
def test_qualified_recovery_matches_the_control_to_the_saved_candidate_endpoint(modules, tmp_path, monkeypatch, endpoint):
    progressive, rescue, tail = modules
    work, state, original, stage, rejection = registered_reserve(tmp_path, progressive, 0, attempt=0)
    start = stage.window[0]
    plan = {"variant": tail.NEAR_MISS_TAIL_VARIANT, "work": "progressive_v3", "cycle": 396,
            "parent": state["checkpoint"], "start": start, "end": start + 1000,
            "first_check_top1_slack": .001, "net": stage.nominal_net, "total": original["total"],
            "sources": {"candidate": rejection["candidate"]["checkpoint"], "control": str(tmp_path / "control_prefix")}}
    saved = work / rescue.PRIMARY_DIRECTORY / "plan.json"
    saved.parent.mkdir()
    progressive.record(saved, plan)
    monkeypatch.setattr(rescue, "freeze", lambda *a, **k: plan)
    monkeypatch.setattr(rescue, "reference", lambda *a: None)
    monkeypatch.setattr(rescue, "verify_prefix", lambda *a: None)
    monkeypatch.setattr(tail, "physical_nonzeros", lambda *a: state["live_weights"] - stage.nominal_net)
    results = {}

    def run_arm(root, work_dir, leg, compute, role):
        assert leg["end"] == (plan["end"] if role == "candidate" else start + endpoint)
        tip = checkpoint(root / tail.tail_run(leg, role), start + endpoint, progressive.record)
        progressive.record(tip.parents[1] / "config.json", {k: {} for k in ("seed", "data", "aug", "model", "optim")})
        rows = [{"step": at, "loss": .63, "top1": .836} for at in range(start + 250, start + endpoint + 1, 250)]
        if endpoint == 1000 and role == "candidate":
            rows[0]["top1"] = .8344
        results[role] = {"checkpoint": str(tip), "window": rows, "passed": True}
        return results[role]

    def verify(tip, leg, role):
        assert leg["end"] == (plan["end"] if role == "candidate" else start + endpoint)
        assert str(tip) == results[role]["checkpoint"]
        return results[role]

    monkeypatch.setattr(rescue, "arm", run_arm)
    monkeypatch.setattr(rescue, "verify_tail", verify)
    compute = SimpleNamespace(deadline=original["deadline"])
    frozen, decision = rescue.run_rescue(tmp_path, work, state, original, stage, rejection, compute, attempt=0)
    assert frozen == plan and decision["passed"]
    assert [row["step"] for row in decision["paired"]] == list(range(start + endpoint - 500, start + endpoint + 1, 250))
    assert rescue.replay(tmp_path, work, state, original, stage, rejection, attempt=0) == (frozen, decision)


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("attempt,spaced", [(1, False), (0, True), ("compact_four", True), ("batch_layer_capped_cadence", True)])
def test_reference_cli_keeps_the_original_decay_at_every_rescue_boundary(modules, tmp_path, monkeypatch, index, attempt, spaced):
    progressive, rescue, _ = modules
    campaign = importlib.import_module("pruning_campaign")
    trainer = importlib.import_module("train")
    project = Path(__file__).resolve().parents[1]
    work, state, original, stage, result = registered_reserve(tmp_path, progressive, index, attempt=attempt,
                                                             spaced_control=spaced)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(trainer, "configure_cuda_training", lambda: None)
    monkeypatch.setattr(rescue, "verify_dose", lambda *args, **kwargs: (stage.nominal_net, stage.nominal_net))
    monkeypatch.setattr(rescue, "check_resources", lambda *args, **kwargs: None)
    monkeypatch.setattr(rescue, "timed_phase", lambda *args: lambda: 60)
    rescue_work = work / rescue.recovery_directory(attempt)
    plan = rescue.freeze(tmp_path, rescue_work, state, original, stage, result, attempt=attempt)
    if attempt == progressive.LAYER_CAPPED_CADENCE:
        legacy = {key: value for key, value in plan.items() if key != "spaced_prefix_holdouts"}
        progressive.record(rescue_work / "plan.json", legacy)
        assert rescue.freeze(tmp_path, rescue_work, state, original, stage, result, attempt=attempt) == legacy
        progressive.record(rescue_work / "plan.json", plan)

    def check_model(cfg, *args, **kwargs):
        assert (cfg.optim.schedule, cfg.optim.recovery_start_step) == ("linear_tail_recovery", stage.fixed)
        assert cfg.optim.recovery_decay_steps == stage.end - stage.fixed
        assert cfg.train.steps == stage.end - stage.start
        assert getattr(cfg.train, "staged_endpoint", None) == (plan["start"] if index < 2 else None)
        assert not cfg.prune.enabled and not cfg.defrost.enabled and not cfg.collector.enabled
        assert cfg.train.deterministic_recovery_holdout_start == stage.window[0]
        spaced_prefix = attempt == progressive.LAYER_CAPPED_CADENCE
        assert getattr(cfg.train, "early_holdout_every", None) == (500 if spaced and (index == 2 or spaced_prefix) else None)
        raise InterruptedError("verified exact no-cut schedule")

    def launch(script, flag, config, *args, **kwargs):
        assert (script, flag) == ("scripts/train.py", "--config")
        assert ("--stop-at-stage" in args) is (index < 2)
        activity = campaign.ACTIVE_ARM.get()
        assert activity.parent == original["parent"] and activity.label == "near_miss_control_prefix"
        assert activity.native_branch_cache.parent == tmp_path / "runs/.progressive-branch-cache"
        monkeypatch.setattr(sys, "argv", ["train", flag, str(project / config), *map(str, args)])
        trainer.main()

    monkeypatch.setattr(trainer, "build_state", check_model)
    monkeypatch.setattr(campaign, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified exact no-cut schedule"):
        rescue.reference(tmp_path, rescue_work, state, original, stage, plan, None)
