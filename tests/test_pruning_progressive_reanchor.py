"""Exercise the ordinary controller's one-pair recovery and pending-acceptance replay."""

import hashlib
import importlib
import json
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return tuple(importlib.import_module(name) for name in (
        "pruning_progressive", "pruning_progressive_reanchor", "pruning_deadline",
    ))


@pytest.mark.parametrize("attempt", ["compact_challenger", "keep_classifier_reserve", "new_training_stream", "protected_warm_pair"])
def test_compact_challenger_admission_requires_a_verified_pair_and_unchanged_pack(modules, tmp_path, monkeypatch, attempt):
    progressive, reanchor, _ = modules
    challenger = importlib.import_module("pruning_progressive_compact_challenger")
    root = tmp_path.resolve()
    work = root / "cycle_415" / "progressive_v3"
    reserve = attempt == challenger.PROTECTED_ATTEMPT
    warmed = attempt == challenger.WARM_ATTEMPT
    new_stream = warmed or attempt == challenger.NEW_STREAM_ATTEMPT
    protected = reserve or new_stream
    directory = work / attempt
    directory.mkdir(parents=True)
    state = {"cycle": 414, "step": 1_122_000, "checkpoint": str(root / "parent" / "step_01122000"),
             "live_weights": 114765539}
    stage = progressive.Stage(state["step"], 1, 23760, lr=1.9e-6)
    deadline = time.time() + 18000
    initial = {"step": state["step"], "top1": .8356, "loss": .631}
    original = {"cycle": 415, "work": "progressive_v3", "parent": state["checkpoint"], "source": state["checkpoint"],
                "deadline": deadline, "registration_sha256": "registered", "total": 295889472,
                "max_loss": .69, "min_top1": .835, "training_seed": 0, "candidate_first": True,
                "live_stage2_cut_fraction": .18, "max_layer_cut_fraction": .12, "four_cut_tail": True,
                "stop_infeasible": True, "decision_holdout_only": True, "continue_feasible_window": True,
                "continuous_compact_recovery": True, "stage": asdict(stage),
                "control_source_holdout_sha256": progressive.recipe_digest(initial)}
    monkeypatch.setattr(challenger, "control_source_holdout", lambda *_: initial)
    monkeypatch.setattr(reanchor, "_admit", lambda *_: original)
    for number in (0, 1):
        progressive.record(work / f"progressive_attempt_{number}.json", {
            "plan_sha256": progressive.recipe_digest(original), "passed": False,
            "candidate": {"checkpoint": f"rejected-{number}", "passed": False}})
    plan, retry = challenger.challenger_plan(work, state, original)
    assert retry == progressive.Stage(state["step"], 4, 33264, lr=stage.lr)
    assert retry.nominal_net == 93140
    policy = {}
    if protected:
        policy = {"pruning_config": str(challenger.PROTECTED_PRUNING_CONFIG),
                  "exclude_groups": list(challenger.PROTECTED_CUT_GROUPS)}
    if reserve:
        old = work / challenger.ATTEMPT
        old.mkdir()
        progressive.record(old / "plan.json", plan)
        larger = work / "keep_classifier"
        larger.mkdir()
        large_plan = {**plan, **policy}
        progressive.record(larger / "plan.json", large_plan)
        large_run = root / progressive.arm_name(root, large_plan, "candidate_keep_classifier", moving=True)
        progressive.record(larger / "result.json", {
            "plan_sha256": progressive.recipe_digest(large_plan), "passed": False, "qualified_exact_dose": False,
            "candidate": {"passed": False, "checkpoint": str(large_run / "ckpt" / f"step_{retry.end:08d}")},
            "verification": challenger.protected_dose_evidence(retry, retry.nominal_net),
        })
        monkeypatch.setattr(challenger, "holdout", lambda run: {
            step: {"evaluator": "deterministic_eager", "top1": .834 if run == large_run else .832}
            for step in retry.window
        })
        plan, retry = challenger.protected_reserve_plan(root, work, state, original)
        assert retry.target == 28512 and retry.nominal_net == 79832
    if new_stream:
        tail = importlib.import_module("pruning_progressive_tail")
        original.update(policy, stage=asdict(progressive.Stage(stage.start, 4, 28512, lr=stage.lr)),
                        early_control_holdout_every=500)
        previous = work / "near_miss_protected_low_lr"
        previous.mkdir()
        source, tip = (str(root / name / "ckpt" / "step_01123250") for name in ("reserve", "low_lr"))
        start = state["step"] + 1250
        failed = {"checkpoint": tip, "passed": False, "infeasible_at": start + 250}
        failed_plan = {key: original[key] for key in ("cycle", "work", "parent", "deadline",
                                                      "min_top1", "max_loss", "training_seed")}
        failed_plan.update(variant=tail.NEAR_MISS_TAIL_VARIANT, attempt="protected_low_lr", lr=stage.lr / 2,
                           start=start, sources={"candidate": source})
        progressive.record(previous / "plan.json", failed_plan)
        progressive.record(previous / "result.json", {"candidate": failed, "passed": False})
        monkeypatch.setattr(tail, "verify_tail", lambda path, recipe, role: failed
                            if (path, recipe, role) == (Path(tip), failed_plan, "candidate") else None)
        plan, retry, inputs = challenger.new_training_stream_plan(work, state, original)
        assert inputs == [source, tip]
        assert retry.target == 23760 and retry.nominal_net == 66528 and plan["training_seed"] == 1
    if warmed:
        batch = importlib.import_module("pruning_progressive_batch_headroom")
        prior = work / challenger.NEW_STREAM_ATTEMPT
        prior.mkdir()
        rejected = {"passed": False, "candidate": {"passed": False, "checkpoint": str(root / "failed_stream")},
                    "control": progressive.SKIPPED_CONTROL}
        terminal = {**rejected, "occupied_seconds": 1000.}
        progressive.record(prior / "plan.json", plan)
        progressive.record(prior / "result.json", terminal)
        monkeypatch.setattr(challenger, "verify_decision", lambda *_: rejected)
        probe = {**batch.probe_plan(state, original), "name": f"fast_c415_progressive_v3_{challenger.HEADROOM}",
                 "prior_recovery_sha256": progressive.recipe_digest(terminal)}
        bridge = root / probe["name"] / "ckpt" / f"step_{probe['end']:08d}"
        bridge.mkdir(parents=True)
        for component in challenger.WARM_COMPONENTS:
            (bridge / component).write_bytes(b"checkpoint")
        row = {"step": probe["end"], "top1": .8362, "loss": .629}
        measurement = {"checkpoint": str(bridge), "passed": True, "window": [row]}
        headroom = work / challenger.HEADROOM
        headroom.mkdir()
        progressive.record(headroom / "plan.json", probe)
        progressive.record(headroom / "result.json", {**measurement, "qualified_for_pair": True, "occupied_seconds": 1525.})
        monkeypatch.setattr(batch, "_measure_probe", lambda *_: measurement)
        plan, retry, actual_inputs = challenger.warmed_challenger_plan(root, work, state, original)
        inputs.extend((rejected["candidate"]["checkpoint"], str(bridge)))
        assert actual_inputs == inputs
        assert (plan["source"], plan["parent"], retry.start, retry.target, plan["training_seed"]) == (
            str(bridge), state["checkpoint"], probe["end"], 23760, 1)
        assert plan["control_source_holdout_sha256"] == progressive.recipe_digest(row)
        request = {"version": 3}
        settings = {"progressive_pruning": request}
        stop = {"state": "quality_stop", "reason": progressive.QUALITY_STOP_V3}
        progressive.record(work / "progressive_plan.json", {
            **original, "registration_sha256": progressive.recipe_digest(request),
        })
        assert progressive.launch_authorized(state, settings, stop, deadline, root=root)
    progressive.record(directory / "plan.json", plan)
    result_path = directory / challenger.RESULT
    progressive.record(result_path, {"passed": False})
    assert not challenger.passed_challenger(work, deadline, attempt=attempt)
    pack = directory / f"calibration_{attempt}" / "calibration.pt"
    pack.parent.mkdir()
    pack.write_bytes(b"verified calibration")
    digest = hashlib.sha256(pack.read_bytes()).hexdigest()
    progressive.record(pack.with_suffix(".json"),
                       {"sha256": digest, "source": plan["source"], "target": retry.target, **policy})
    run = root / f"fast_c415_progressive_v3_candidate_{attempt}"
    run.mkdir()
    prune = {"bounded_pack": str(pack), "bounded_digest": digest}
    if protected:
        prune["exclude_groups"] = policy["exclude_groups"]
        rows = [{"kind": "prune", "pos_n": retry.target, "step": step} for step in retry.cut_steps]
        (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    progressive.record(run / "config.json", {"prune": prune, "train": {"eval_at_start": True}})
    end = retry.end
    control_key = progressive.comparison_control_key(plan, retry, end)
    candidate = {"checkpoint": str(run / "ckpt" / f"step_{end:08d}"), "endpoint": end, "passed": True}
    decision = {"passed": True, "candidate": candidate, "net": retry.nominal_net, "endpoint": end}
    if new_stream:
        progressive.record(result_path, {**decision, "occupied_seconds": 1300.})
        assert not challenger.passed_challenger(work, deadline, attempt=attempt)
        decision["control"] = {"checkpoint": str(root / "matched_control"), "passed": True}
    audit = {}
    if protected:
        decision["stage"] = asdict(retry)
        decision["net"] = retry.nominal_net - 13
        decision["mask_net"] = retry.nominal_net
        if reserve:
            audit = {"qualified_exact_dose": False, "verification": challenger.protected_dose_evidence(retry, decision["net"])}
    progressive.record(directory / f"progressive_candidate_{attempt}.json", candidate)
    progressive.record(directory / f"progressive_attempt_{attempt}.json", decision)
    progressive.record(result_path, {**decision, "occupied_seconds": 1300., **audit})
    if protected:
        with pytest.raises(ValueError, match="matched control"):
            challenger.verified_challenger(root, work, state, original, create=True, attempt=attempt)
    progressive.record(directory / f"progressive_control_{control_key}.json", {"passed": True})

    def verified_pair(seen_root, seen_work, parent, seen_plan, seen_stage, seen_result, **kwargs):
        assert (seen_root, seen_work, parent, seen_plan, seen_stage, seen_result, kwargs) == (
            root, directory, state, plan, retry, decision, {"attempt": attempt})
        return decision

    monkeypatch.setattr(reanchor, "_paired_result", verified_pair)
    if protected:
        accepted = challenger.verified_challenger(root, work, state, original, create=True, attempt=attempt)
        replay = partial(challenger.verified_challenger, root, work, state, original, attempt=attempt)
    else:
        assert reanchor.can_reanchor(root, work, state, original, deadline)
        accepted = reanchor.run_reanchor(root, work, state, original, SimpleNamespace(deadline=deadline))
        replay = partial(reanchor.replay_reanchor, root, work, state, original)
    assert accepted[:2] == (plan, retry) and accepted[2]["net"] == decision["net"]
    assert replay() == accepted
    if new_stream:
        assert accepted[2]["comparison_inputs"] == inputs
        reason = "progressive_protected_warm_pair" if warmed else "progressive_protected_training_stream_pair"
        assert progressive.reanchor_acceptance_reason(plan) == reason
        assert challenger.passed_challenger(work, deadline, attempt=attempt)
        pending = {"reason": reason, "previous_checkpoint": state["checkpoint"], "checkpoint": candidate["checkpoint"],
                   "step": end, "net_removed": decision["net"], "live_weights": state["live_weights"] - decision["net"]}
        proof = {**policy, "comparison_inputs": inputs, "control_checkpoint": decision["control"]["checkpoint"],
                 "attempt": 0, "quality_streak": 0, "training_seed": plan["training_seed"],
                 "registration_sha256": original["registration_sha256"], "stage": asdict(retry),
                 "live_stage2_cut_fraction": plan["live_stage2_cut_fraction"],
                 "max_layer_cut_fraction": plan["max_layer_cut_fraction"],
                 "reanchor_sha256": accepted[2]["reanchor_sha256"], "decision_sha256": progressive.recipe_digest(accepted[2])}
        if warmed:
            proof["rewarm_sha256"] = plan["rewarm_sha256"]
        monkeypatch.setattr(progressive, "committed_before", lambda *args, **kwargs: True)
        assert progressive.verify_reanchored_pending(work.parent, work, state, pending, original, proof, deadline)
        with pytest.raises(ValueError, match="disagrees with its reanchored pair"):
            progressive.verify_reanchored_pending(work.parent, work, state, pending, original,
                                                  {**proof, "comparison_inputs": [tip]}, deadline)
        request = {"version": 3}
        stop = {"state": "quality_stop", "reason": progressive.QUALITY_STOP_V3}
        progressive.record(work / "progressive_plan.json", {
            **original, "registration_sha256": progressive.recipe_digest(request),
        })
        assert progressive.launch_authorized(state, {"progressive_pruning": request}, stop, deadline, root=root)
        progressive.record(previous / "result.json", {"candidate": {**failed, "infeasible_at": start + 500}, "passed": False})
        with pytest.raises(ValueError, match="early fixed-mask stop"):
            replay()
        progressive.record(previous / "result.json", {"candidate": failed, "passed": False})
    if reserve:
        assert challenger.passed_challenger(work, deadline, attempt=attempt)
        progressive.record(result_path, {**decision, **audit, "occupied_seconds": 1300., "qualified_exact_dose": True})
        assert not challenger.passed_challenger(work, deadline, attempt=attempt)
        with pytest.raises(ValueError, match="signed and physical dose"):
            replay()
        assert not challenger.protected_dose_verified({**decision, **audit, "mask_net": retry.nominal_net - 1}, retry)
        too_small = retry.minimum_net - 1
        assert not challenger.protected_dose_verified({
            **decision, **audit, "net": too_small, "verification": challenger.protected_dose_evidence(retry, too_small),
        }, retry)
        progressive.record(result_path, {**decision, **audit, "occupied_seconds": 1300.})
    pack.write_bytes(b"changed calibration")
    with pytest.raises(ValueError, match="changed its signed opening"):
        replay()
    if warmed:
        (bridge / "optimizer.pt").write_bytes(b"replacement")
        with pytest.raises(ValueError, match="differs from its registered inputs"):
            replay()
        underdose = {**decision, "mask_net": retry.nominal_net - 1}
        progressive.record(directory / f"progressive_attempt_{attempt}.json", underdose)
        progressive.record(result_path, {**underdose, "occupied_seconds": 1300.})
        assert not progressive.launch_authorized(state, settings, stop, deadline, root=root)
        assert challenger.run_warmed_challenger(root, work, state, original, None) is None
        monkeypatch.setattr(progressive, "registered_plan", lambda *_: (original, stage))
        monkeypatch.setattr(progressive, "reclaim_superseded_branch_files", lambda *_: False)
        monkeypatch.setattr(progressive, "primary_attempt", lambda *_: pytest.fail("The rejected warm pair reopened the incumbent"))
        with pytest.raises(progressive.QualityStop, match="exhausted its registered attempts"):
            progressive.run_cycle(root, work.parent, state, settings, None)


def test_stage3_adoption_replays_the_archived_subset_and_actual_opening(modules, tmp_path, monkeypatch):
    import torch

    progressive, reanchor, _ = modules
    challenger = importlib.import_module("pruning_progressive_compact_challenger")
    root = tmp_path.resolve()
    work = root / "cycle_416/progressive_v3"
    directory = work / challenger.STAGE3_ATTEMPT
    directory.mkdir(parents=True)
    state = {"cycle": 415, "step": 1123750, "checkpoint": str(root / "accepted"), "live_weights": 114765539}
    old_stage = progressive.Stage(state["step"], 4, 6, lr=1.9e-6)
    deadline = time.time() + 18000
    request = {"version": 3}
    policy = {"pruning_config": str(progressive.PROTECTED_PRUNING_CONFIG),
              "exclude_groups": list(progressive.PROTECTED_CUT_GROUPS)}
    original = {**policy, "source": state["checkpoint"], "parent": state["checkpoint"], "deadline": deadline,
                "training_seed": 1, "work": "progressive_v3", "cycle": 416, "min_top1": .835, "max_loss": .69,
                "continuous_compact_recovery": True, "stage": asdict(old_stage),
                "registration_sha256": progressive.recipe_digest(request)}
    references = [str(root / name) for name in ("reserve", "low_lr")]
    monkeypatch.setattr(challenger, "new_training_stream_plan", lambda *_: (original.copy(), old_stage, references))
    progressive.record(work / "progressive_plan.json", original)
    new_stream = challenger.NEW_STREAM_ATTEMPT
    archive = work / new_stream / f"calibration_{new_stream}" / "calibration.pt"
    archive.parent.mkdir(parents=True)
    names = ("blocks.3.0.weight", "blocks.3.1.weight", "blocks.2.0.weight")
    metadata = {**policy, "source": state["checkpoint"], "budget": .05, "risk_cap": .000032,
                "training_screen": {"images": 1024}, "layer_costs": dict.fromkeys(names, 1.)}
    edit = {"index": torch.arange(2), "value": torch.ones(2), "wdw": torch.full((2,), .0001)}
    source = {**metadata, "target": 6, "edits": dict.fromkeys(names, edit), "layout": dict.fromkeys(names, torch.eye(2))}
    torch.save(source, archive)
    parent_digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    progressive.record(archive.with_suffix(".json"), {**metadata, "target": 6, "sha256": parent_digest})
    audit_plan = {"source": state["checkpoint"], "deadline": deadline, "split": "train", "indices_sha256": ["left", "right"],
                  "pack_sha256": parent_digest}
    effect = {"wrong_to_correct": 2, "correct_to_wrong": 1, "near_boundary_mean_margin_delta": .01}
    dose = 4 * float(edit["wdw"][0])
    audit = {"plan_sha256": progressive.recipe_digest(audit_plan),
             "group_counts": {"stage3_attention": 2, "stage3_other": 2, "other_stages": 2},
             "variants": {"without_other_stages": {"pos_n": 4, "pos_sum": dose, "panels": [effect, effect]}}}
    progressive.record(work / "protected_opening_layer_audit_plan.json", audit_plan)
    progressive.record(work / "protected_opening_layer_audit.json", audit)
    plan, stage, sources = challenger.stage3_challenger_plan(work, state, original)
    assert stage.cuts == 1 and stage.target == 4 and sources == references
    progressive.record(directory / "plan.json", plan)
    pack = directory / "calibration_opening/calibration.pt"
    pack.parent.mkdir()
    payload = {**source, "target": 4, "edits": {name: edit for name in names[:2]}, "stats": {"pos_sum": dose}}
    run = root / "candidate_opening"
    run.mkdir()

    def save_pack():
        torch.save(payload, pack)
        digest = hashlib.sha256(pack.read_bytes()).hexdigest()
        progressive.record(pack.with_suffix(".json"), {**metadata, "target": 4, "sha256": digest,
                           "parent_pack_sha256": parent_digest, "stage3_opening_audit_sha256": plan["stage3_opening_audit_sha256"],
                           "initial_cut": payload["stats"]})
        progressive.record(run / "config.json", {"train": {"eval_at_start": True}, "prune": {
            "exclude_groups": policy["exclude_groups"], "bounded_pack": str(pack), "bounded_digest": digest}})
        record = {"kind": "prune", "step": stage.start, "pos_n": 4, "first_mask_sha256": digest,
                  "layer_removed": dict.fromkeys(names[:2], 2)}
        (run / "metrics.jsonl").write_text(json.dumps(record) + "\n")

    save_pack()
    end = stage.end
    candidate = {"checkpoint": str(run / "ckpt" / f"step_{end:08d}"), "endpoint": end}
    control = {"checkpoint": str(root / "control" / "ckpt" / f"step_{end:08d}")}
    decision = {"candidate": candidate, "control": control, "stage": asdict(stage), "endpoint": end,
                "mask_net": stage.nominal_net, "net": stage.nominal_net, "passed": True}
    progressive.record(directory / "progressive_candidate_opening.json", candidate)
    progressive.record(directory / "progressive_attempt_opening.json", decision)
    progressive.record(directory / f"progressive_control_{progressive.comparison_control_key(plan, stage, end)}.json", control)
    progressive.record(directory / "comparison_clock.json", {"occupied_seconds": 200.})
    compute = SimpleNamespace(occupied_seconds=880., checkpoint=lambda: 9000.)
    stop = {"state": "quality_stop", "reason": progressive.QUALITY_STOP_V3}
    assert challenger.stage3_pair_resumable(work, deadline)
    assert progressive.launch_authorized(state, {"progressive_pruning": request}, stop, deadline, root=root)

    def measured_pair(_root, _work, _state, _plan, _stage, observed, *, attempt):
        assert attempt == "opening" and observed == decision
        return observed

    monkeypatch.setattr(reanchor, "_paired_result", measured_pair)
    resumed = []

    def resume_pair(seen_root, seen_directory, seen_plan, seen_state, seen_stage, meter, label):
        assert (seen_root, seen_directory, seen_plan, seen_state, seen_stage, meter, label) == (
            root, directory, plan, state, stage, compute, "opening")
        resumed.append(label)
        return decision

    monkeypatch.setattr(challenger, "run_attempt", resume_pair)
    accept = partial(challenger.verified_challenger, root, work, state, original, attempt=challenger.STAGE3_ATTEMPT)
    observed = challenger.resume_stage3_challenger(root, work, state, original, compute)
    assert resumed == ["opening"] and not challenger.stage3_pair_resumable(work, deadline)
    assert observed == accept() and observed[2]["comparison_inputs"] == references
    reason = "progressive_stage3_opening_pair"
    assert progressive.reanchor_acceptance_reason(plan) == reason
    proof = {**policy, "stage3_only": True, "control_checkpoint": control["checkpoint"], "comparison_inputs": references,
             "stage": asdict(stage), "attempt": 0, "quality_streak": 0, "training_seed": plan["training_seed"],
             "registration_sha256": plan["registration_sha256"], "reanchor_sha256": observed[2]["reanchor_sha256"],
             "decision_sha256": progressive.recipe_digest(observed[2])}
    pending = {"reason": reason, "previous_checkpoint": state["checkpoint"], "checkpoint": candidate["checkpoint"],
               "step": end, "net_removed": decision["net"], "live_weights": state["live_weights"] - decision["net"]}
    monkeypatch.setattr(progressive, "committed_before", lambda *_a, **_kw: True)
    assert progressive.verify_reanchored_pending(work.parent, work, state, pending, original, proof, deadline)
    proof.pop("stage3_only")
    with pytest.raises(ValueError, match="disagrees with its reanchored pair"):
        progressive.verify_reanchored_pending(work.parent, work, state, pending, original, proof, deadline)
    payload["edits"][names[0]] = {**edit, "value": torch.zeros(2)}
    save_pack()
    with pytest.raises(ValueError, match="changed archived coordinates"):
        accept()


@pytest.mark.parametrize("probe_outcome", ["miss", "pass", "rebound", "compact", "insufficient_time", "early_stop"])
def test_batch128_incumbent_runs_one_same_size_batch64_pair_and_replays(modules, tmp_path, monkeypatch, probe_outcome):
    progressive, _, _ = modules
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    stage = progressive.Stage(start=1113000, cuts=4 if probe_outcome == "early_stop" else 15, target=6336, lr=1.9e-6)
    state = {"checkpoint": str(tmp_path / "accepted"), "step": 1111750, "live_weights": 115196846}
    deadline = time.time() + 18000
    original = {"parent": state["checkpoint"], "cycle": 409, "work": "progressive_v3", "deadline": deadline,
                "total": 295889472, "max_loss": .69, "min_top1": .835, "candidate_first": True, "training_seed": 0,
                "fixed_recovery_grad_accum_steps": 2, "checkpoint_every": 2000, "decision_holdout_only": True,
                "max_layer_cut_fraction": .12, "live_stage2_cut_fraction": .18}
    compute = SimpleNamespace(remaining_seconds=18000)
    started = []
    observed = {}
    probe_passes = probe_outcome in {"pass", "insufficient_time"}
    compact = probe_outcome == "compact"
    monkeypatch.setattr(batch, "timed_phase", lambda *a: lambda: 2000)
    monkeypatch.setattr(batch, "check_resources", lambda *_a, **_kw: None)

    def train_probe(work, probe, label, train, name, root, source, selection, start, updates, *, lr, training_options,
                    before_launch, on_metric, watch_terminal_from):
        assert work == root == tmp_path and train is batch.train and label == name
        assert source == Path(state["checkpoint"]) and selection is None
        assert probe["prior_recovery_sha256"] == "verified-miss" and (start, updates, lr) == (state["step"], 1750, 3.8e-6)
        assert training_options["grad_accum_steps"] == 2 and training_options["linear_tail_lr"] == (start + 500, 1.9e-6)
        assert training_options["deterministic_recovery_holdout_start"] == start + 1250
        assert watch_terminal_from == start + 1200
        before_launch()
        started.append("probe")
        losses = (.629, .629, .629)
        if compact:
            accuracy, losses = (.8345, .836, .8355), (.62817, .62684, .62670)
        elif probe_outcome == "rebound":
            accuracy = (.8353, .8356, .8364)
        elif probe_outcome == "early_stop":
            accuracy = (.8349, .836, .836)
        else:
            accuracy = ((.836 if probe_passes else .8354),) * 3
        observed.update(plan_sha256=progressive.recipe_digest(probe), passed=probe_passes,
                        checkpoint=str(root / name / "ckpt" / f"step_{start + updates:08d}"),
                        window=[{"step": start + step, "top1": top1, "loss": loss}
                                for step, top1, loss in zip((1250, 1500, 1750), accuracy, losses, strict=True)])
        run = root / name
        run.mkdir()
        with (run / "metrics.jsonl").open("w") as stream:
            for row in observed["window"][:2]:
                stream.write(json.dumps({**row, "kind": "holdout", "evaluator": batch.DETERMINISTIC_HOLDOUT,
                                         "t": time.time()}) + "\n")
                stream.flush()
                on_metric(row)
        if probe_outcome == "insufficient_time":
            compute.remaining_seconds = progressive.stage_budget_seconds(stage)

    def compare(root, work, plan, parent, retry, meter, attempt):
        cuts, target = (8, 11880) if compact else (stage.cuts, stage.target)
        assert retry == progressive.Stage(1113500, cuts, target, lr=stage.lr)
        if compact:
            assert batch._incumbent_pair_seconds(retry) < progressive.stage_budget_seconds(stage)
        assert parent == state and meter == compute and attempt == batch.INCUMBENT
        assert root == work == tmp_path and plan["source"] == observed["checkpoint"]
        assert "grad_accum_steps" not in plan and plan["fixed_recovery_grad_accum_steps"] == 2
        assert plan.get("incumbent_rebound", False) is (probe_outcome == "rebound")
        assert plan.get("incumbent_compact", False) is compact
        assert plan.get("continuous_compact_recovery", False) is compact
        assert (plan["max_loss"], plan["min_top1"], plan["max_layer_cut_fraction"], plan["live_stage2_cut_fraction"]) == (
            .69, .835, .12, .18)
        assert plan["control_source_holdout_sha256"] == progressive.recipe_digest(observed["window"][-1])
        started.append("pair")
        progressive.record(work / batch.INCUMBENT_PAIR,
                           {"passed": True, "net": retry.nominal_net, "candidate": {"run": "bound-mock"}})

    monkeypatch.setattr(batch, "activity", train_probe)
    monkeypatch.setattr(batch, "_measure_probe", lambda *_: observed)
    monkeypatch.setattr(batch, "control_source_holdout", lambda *_: observed["window"][-1])
    monkeypatch.setattr(batch, "run_attempt", compare)
    monkeypatch.setattr(batch, "_paired_result", lambda *_a, **_kw: _a[-1])
    monkeypatch.setattr(batch, "_verify_calibration", lambda *_: None)
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *_: observed["window"][-1])
    assert not batch.incumbent_probe_ready(tmp_path, stage, 0)
    assert batch.incumbent_probe_ready(tmp_path, stage, compute.remaining_seconds)
    args = (tmp_path, tmp_path, state, original, stage, "verified-miss")
    result = batch.run_incumbent_probe(*args, compute)
    if probe_outcome in {"pass", "rebound", "compact"}:
        assert result == batch.run_incumbent_probe(*args)
        assert started == ["probe", "pair"] and result[2]["net"] == (66528 if compact else stage.nominal_net)
        reason = "progressive_batch128_compact_incumbent_pair" if compact else "progressive_batch128_incumbent_pair"
        assert progressive.reanchor_acceptance_reason(result[0]) == reason
        assert progressive.skips_moving_opening_holdout(result[0], result[1])
    else:
        assert result is None and started == ["probe"]
        assert not batch.incumbent_probe_ready(tmp_path, stage, compute.remaining_seconds)
    if probe_outcome == "early_stop":
        terminal = progressive.read(tmp_path / batch.INCUMBENT / "probe.json")
        assert terminal["passed"] is False and "window cannot qualify" in terminal["reason"]
        assert [row["top1"] for row in terminal["window"]] == [.8349]
        assert batch.run_incumbent_probe(*args, compute) is None and started == ["probe"]


@pytest.mark.parametrize(("top1", "ce"), [
    ((.8352, .8356, .8364), (.629, .629, .629)),
    ((.8353, .8354, .8364), (.629, .629, .629)),
    ((.8353, .8356, .8359), (.629, .629, .629)),
    ((.8353, .8356, .8364), (.629, .6311, .629)),
    ((.8353, .8356, .8364), (.629, .629, .6291)),
])
def test_batch128_incumbent_rebound_requires_two_passing_tail_checks_and_flat_ce(modules, top1, ce):
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    probe = batch.probe_plan({"step": 0, "checkpoint": "incumbent"}, {"deadline": time.time() + 18000})
    observed = {"passed": False, "window": [{"top1": acc, "loss": loss} for acc, loss in zip(top1, ce, strict=True)]}
    assert not batch._incumbent_probe_rebounds(probe, observed)


@pytest.mark.parametrize(("top1", "ce"), [
    ((.8344, .8360, .8355), (.629, .627, .626)),
    ((.8345, .8360, .8354), (.629, .627, .626)),
    ((.8345, .8359, .8355), (.629, .627, .626)),
    ((.8345, .8360, .8355), (.629, .6281, .626)),
    ((.8345, .8360, .8355), (.629, .626, .627)),
])
def test_batch128_compact_incumbent_requires_two_strict_checks_with_lower_loss(modules, top1, ce):
    progressive, _, _ = modules
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    stage = progressive.Stage(start=1113000, cuts=15, target=6336, lr=1.9e-6)
    probe = batch.probe_plan({"step": 0, "checkpoint": "incumbent"}, {"deadline": time.time() + 18000})
    observed = {"passed": False, "window": [{"top1": acc, "loss": loss} for acc, loss in zip(top1, ce, strict=True)]}
    assert batch._incumbent_pair_stage(stage, probe, observed) is None


def test_batch128_four_cut_replays_warm_source_and_terminal_same_mask_miss(modules, tmp_path, monkeypatch):
    progressive, _, _ = modules
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    work = tmp_path / "cycle_409/progressive_v3"
    incumbent = work / batch.INCUMBENT
    tail_dir = work / batch.INCUMBENT_TAIL
    incumbent.mkdir(parents=True)
    tail_dir.mkdir()
    stage = progressive.Stage(start=1113500, cuts=8, target=11880, lr=1.9e-6)
    deadline = time.time() + 18000
    state = {"checkpoint": str(tmp_path / "accepted"), "step": 1111750, "live_weights": 115196846}
    probe, observed = {"end": stage.start}, {"checkpoint": str(tmp_path / "warm")}
    retry = {"work": "progressive_v3", "cycle": 409, "parent": state["checkpoint"], "source": observed["checkpoint"],
             "deadline": deadline, "stage": asdict(stage), "control_source_holdout_sha256": "strict-opening",
             "incumbent_batch128": True, "incumbent_compact": True, "continuous_compact_recovery": True,
             "max_layer_cut_fraction": .12, "live_stage2_cut_fraction": .18, "min_top1": .835, "max_loss": .69}
    rejection = {"candidate": {"run": "original"}, "passed": False}
    tail = {"deadline": deadline, "sources": {"candidate": "eight-cut"}}
    candidate_path = tail_dir / "candidate.json"
    failed = {"passed": False, "checkpoint": "eight-cut-restored", "window": [{"top1": .8353}, {"top1": .8346}]}
    progressive.record(incumbent / "retry_plan.json", retry)
    progressive.record(work / batch.INCUMBENT_PAIR, rejection)
    progressive.record(tail_dir / "plan.json", tail)
    progressive.record(candidate_path, failed)
    compute = SimpleNamespace(remaining_seconds=18000)
    launches = []

    def check_tail(root, plan, role, candidate, receipt):
        assert (root, plan, role, candidate, receipt) == (tmp_path, tail, "candidate", failed, candidate_path)

    def compare(root, work_dir, plan, parent, selected, meter, attempt):
        assert (root, work_dir, parent, meter, attempt) == (tmp_path, work, state, compute, batch.INCUMBENT_FOUR)
        assert batch.incumbent_probe_ready(work, stage, 600)
        assert (selected.start, selected.cuts, selected.target, selected.nominal_net) == (stage.start, 4, 23760, 66528)
        assert plan["source"] == observed["checkpoint"] and plan["incumbent_four_rejection_sha256"] == progressive.recipe_digest((tail, failed))
        assert plan["bind_control_schedule"] and plan["continue_feasible_window"]
        assert tuple(plan[key] for key in ("max_layer_cut_fraction", "live_stage2_cut_fraction", "min_top1", "max_loss")) == (.12, .18, .835, .69)
        assert progressive.comparison_control_key(plan, selected, stage.end) != progressive.comparison_control_key(retry, stage, stage.end)
        result = {"passed": True, "net": selected.nominal_net, "candidate": {"run": "four-cut"}}
        launches.append(attempt)
        progressive.record(work / batch.INCUMBENT_FOUR_PAIR, result)
        return result

    monkeypatch.setattr(batch, "_incumbent_tail_plan", lambda *_: (tail, "control"))
    monkeypatch.setattr(batch, "_verify_incumbent_tail_arm", check_tail)
    monkeypatch.setattr(batch, "_verify_calibration", lambda *_: None)
    monkeypatch.setattr(batch, "run_attempt", compare)
    monkeypatch.setattr(batch, "_paired_result", lambda *_a, **_kw: _a[-1])
    assert batch.incumbent_probe_ready(work, stage, compute.remaining_seconds)
    assert not batch.incumbent_probe_ready(work, stage, 600)
    args = (tmp_path, work, state, probe, observed, retry, stage, rejection)
    result = batch._run_incumbent_four(*args, compute)
    assert result == batch._run_incumbent_four(*args, None)
    assert launches == [batch.INCUMBENT_FOUR] and progressive.read(incumbent / "retry_plan.json") == retry
    assert progressive.reanchor_acceptance_reason(result[0]) == "progressive_batch128_four_cut_incumbent_pair"
    frozen = incumbent / "four_plan.json"
    progressive.record(frozen, {**progressive.read(frozen), "min_top1": .834})
    with pytest.raises(ValueError, match="reanchor evidence changed"):
        batch._run_incumbent_four(*args, None)


@pytest.mark.parametrize("candidate_passed", [False, True])
@pytest.mark.parametrize("four", [False, True])
def test_batch128_compact_tail_runs_only_a_passing_candidates_matched_control(modules, tmp_path, monkeypatch, candidate_passed, four):
    progressive, _, _ = modules
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    rescue = importlib.import_module("pruning_progressive_rescue")
    work = tmp_path / "cycle_409/progressive_v3"
    attempt = batch.INCUMBENT_FOUR if four else batch.INCUMBENT
    tail_dir = work / (batch.INCUMBENT_FOUR_TAIL if four else batch.INCUMBENT_TAIL)
    tail_dir.mkdir(parents=True)
    stage = progressive.Stage(start=1113500, cuts=4 if four else 8, target=23760 if four else 11880, lr=1.9e-6)
    start, end = stage.end + 250, stage.end + 1000
    rows = {step: {"step": step, "t": time.time(), "top1": .836, "loss": .63}
            for step in (start - 500, start - 250, start, start + 250, start + 500, end)}
    state = {"live_weights": 115196846}
    reference = tmp_path / "control_prefix" / "ckpt" / f"step_{start:08d}"
    masked = tmp_path / "moving" / "ckpt" / f"step_{start:08d}"
    plan = {"variant": batch.NEAR_MISS_TAIL_VARIANT, "attempt": tail_dir.name, "work": "progressive_v3", "cycle": 409,
            "start": start, "end": start + 1000, "first_check_top1_slack": .001, "deadline": time.time() + 18000,
            "sources": {"candidate": str(masked), "control": str(reference)}}
    progressive.record(tail_dir / "plan.json", plan)
    config = {"seed": 0, "data": {}, "aug": {}, "model": {}, "optim": {}, "train": {}, "collector": {"enabled": False}}
    masked.parents[1].mkdir()
    progressive.record(masked.parents[1] / "config.json", config)
    candidate = {"checkpoint": str(tmp_path / "tail_candidate" / "ckpt" / f"step_{end:08d}"), "passed": candidate_passed,
                 "window": [rows[step] for step in (start + 250, start + 500, end)]}
    control = {**candidate, "checkpoint": str(tmp_path / "tail_control" / "ckpt" / f"step_{end:08d}")}
    progressive.record(tail_dir / "candidate.json", candidate)
    launches = []

    def prefix(root, directory, retry, selected, compute, label, *, control_end):
        assert (root, directory, selected, label, control_end) == (tmp_path, work, stage, "control_frozen", start)
        launches.append("prefix")
        return {"checkpoint": str(reference), "passed": False}

    def fit(root, directory, tail, compute, role):
        assert (root, directory, tail, role) == (tmp_path, tail_dir, {**plan, "end": end}, "control")
        launches.append(role)
        return control

    def pair(tail, parent, moving, fixed):
        assert (tail, parent, moving, fixed) == (plan, state, candidate, control)
        return {"passed": True, "net": 66528, "candidate": candidate, "control": control}

    monkeypatch.setattr(batch, "_incumbent_tail_plan", lambda *_: (plan, "control_frozen"))
    monkeypatch.setattr(batch, "_verify_incumbent_tail_arm", lambda *_: None)
    monkeypatch.setattr(rescue, "check_resources", lambda *_a, **_kw: None)
    monkeypatch.setattr(rescue, "comparison_control_key", lambda *_: "frozen")
    monkeypatch.setattr(rescue, "measure_arm", prefix)
    monkeypatch.setattr(rescue, "verify_control_anchor", lambda *_: start)
    monkeypatch.setattr(rescue, "verify_arm", lambda *_a, **_kw: (rows, config))
    monkeypatch.setattr(batch, "arm", fit)
    monkeypatch.setattr(batch, "pair_result", pair)
    args = (tmp_path, work, state, {}, stage, {})
    result = batch._incumbent_tail_pair(*args, SimpleNamespace(), attempt)
    assert result == batch._incumbent_tail_pair(*args, None, attempt)
    if candidate_passed:
        assert result[1]["recovery_end"] == end and launches == ["prefix", "control"]
    else:
        assert result is None and not launches


@pytest.mark.parametrize(("scores", "eligible"), [
    ((.8361, .8356, .8348), True),
    ((.8348, .8361, .8356), False),
    ((.8361, .8349, .8348), False),
    ((.8361, .8356, .8344), False),
])
def test_four_cut_fixed_tail_requires_two_passing_checks_and_a_close_last_miss(modules, tmp_path, monkeypatch, scores, eligible):
    progressive, _, _ = modules
    batch = importlib.import_module("pruning_progressive_batch_headroom")
    stage = progressive.Stage(start=1113500, cuts=4, target=23760, lr=1.9e-6)
    retry = {"cycle": 409, "work": "progressive_v3", "incumbent_compact": True, "continuous_compact_recovery": True,
             "fixed_recovery_grad_accum_steps": 2, "max_layer_cut_fraction": .12, "deadline": time.time() + 18000,
             "min_top1": .835}
    run = tmp_path / progressive.arm_name(tmp_path, retry, f"candidate_{batch.INCUMBENT_FOUR}", moving=True)
    checkpoint = run / "ckpt" / f"step_{stage.end:08d}"
    decision = {"passed": False, "control": progressive.SKIPPED_CONTROL,
                "candidate": {"run": run.name, "checkpoint": str(checkpoint), "endpoint": stage.end, "passed": False}}
    rows = {step: {"step": step, "t": time.time(), "top1": top1, "loss": .628, "evaluator": "deterministic_eager"}
            for step, top1 in zip(stage.window, scores, strict=True)}
    monkeypatch.setattr(batch, "holdout", lambda path: rows if path == run else {})
    source = batch._incumbent_tail_source(tmp_path, retry, stage, decision, batch.INCUMBENT_FOUR)
    assert (source is not None) is eligible
    if source is not None:
        assert source == (checkpoint, stage.end, list(rows.values()))


@pytest.mark.parametrize("recovery", [
    "reanchor", "space_pending", "lower_rate", "allocation", "allocation_tail", "rewarm", "compact", "compact_tail", "four_tail",
    "incumbent_four_tail",
])
def test_exhausted_ordinary_pair_publishes_one_reanchored_pair_and_replays_its_proof(
    modules, tmp_path, monkeypatch, recovery,
):
    progressive, reanchor, publisher = modules
    lower_rate_fallback = recovery == "lower_rate"
    allocation = recovery in {"allocation", "allocation_tail"}
    incumbent_four = recovery == "incumbent_four_tail"
    four_tail = recovery == "four_tail" or incumbent_four
    compact_tail = recovery == "compact_tail" or four_tail
    compact = recovery == "compact" or compact_tail
    stage = progressive.Stage(start=1081000, cuts=15, target=12672, lr=3.75e-6)
    deadline = time.time() + 18000
    request = {"version": 3, "candidate_first": True, "initial_cycle": 398, "baseline_calendar_rate": 100000}
    registration = progressive.recipe_digest(request)
    state = {"cycle": 399, "step": stage.start, "checkpoint": str(tmp_path / "accepted"), "live_weights": 116168115,
             "accepted_at": time.time() - 15000, "deadline_policy": {"progressive": {"registration_sha256": registration,
             "work": "progressive_v3", "cut_ceiling": 30, "dose_ceiling": 14256}}}
    cycle = tmp_path / "cycle_400"
    cycle.mkdir()
    work = cycle / "progressive_v3"
    original = {"cycle": 400, "work": "progressive_v3", "registration_sha256": registration, "candidate_first": True,
                "source": state["checkpoint"], "parent": state["checkpoint"], "stage": asdict(stage), "deadline": deadline,
                "total": 295889472, "max_loss": .69, "min_top1": .835, "wall_start": state["accepted_at"],
                "clock": {"occupied_seconds": 1234}}
    retry = progressive.Stage(start=stage.start + 1250, cuts=15, target=6336)
    if lower_rate_fallback:
        retry = progressive.Stage(start=stage.start, cuts=15, target=6336, lr=stage.lr)
    retry_plan = {**original, "source": str(tmp_path / "same-mask-probe"), "stage": asdict(retry)}
    if lower_rate_fallback:
        retry_plan.update(source=state["checkpoint"], failed_reanchor_sha256="verified-failed-warm-up")
    if allocation:
        retry = stage
        retry_plan.update(source=state["checkpoint"], stage=asdict(stage), live_stage2_cut_fraction=.18,
                          rejected_lower_rate_sha256="verified-rejected-lower-dose")
    if recovery == "rewarm":
        retry = progressive.Stage(start=stage.start + 3000, cuts=stage.cuts, target=stage.target, lr=stage.lr)
        retry_plan.update(source=str(tmp_path / "verified-warm-parent"), stage=asdict(retry),
                          live_stage2_cut_fraction=.18, rewarm_sha256="verified-warm-parent")
    if compact:
        retry = progressive.Stage(start=stage.start, cuts=8, target=stage.target, lr=stage.lr)
        retry_plan.update(source=state["checkpoint"], stage=asdict(retry), live_stage2_cut_fraction=.18,
                          compact_sha256="verified-refresh-rejection")
    if four_tail:
        retry = progressive.Stage(start=stage.start + 2500, cuts=4, target=25344, lr=1.9e-6, floor_lr=1.9e-6)
        retry_plan.update(source=str(tmp_path / "verified-warm-parent"), stage=asdict(retry), rewarm_sha256="verified-warm-parent")
    if incumbent_four:
        retry_plan.update(incumbent_batch128=True, incumbent_compact=True, incumbent_four_rejection_sha256="verified-incumbent-miss")
    recovery_result = {"passed": True, "candidate": {"checkpoint": str(tmp_path / "winner")},
                       "net": retry.nominal_net, "reanchor_sha256": "verified-reanchor-chain"}
    if recovery == "allocation_tail":
        retry_plan["allocation_tail_sha256"] = "verified-allocation-tail"
        recovery_result["recovery_end"] = retry.end + 750
    if compact_tail:
        retry_plan["compact_tail_sha256"] = "verified-compact-tail"
        moving_end = retry.end if incumbent_four else retry.window[1 if four_tail else 0]
        recovery_result["recovery_end"] = moving_end + 750
    failed = {"passed": False, "candidate": {"passed": False, "checkpoint": "verified-rejection"},
              "control": progressive.SKIPPED_CONTROL}
    settings = {"progressive_pruning": request}
    calls = []

    monkeypatch.setattr(progressive, "registered_plan", lambda *a: (original, stage))
    monkeypatch.setattr(progressive, "primary_attempt", lambda *a: failed)
    monkeypatch.setattr(progressive, "run_attempt", lambda *a, **k: calls.append("reserve") or failed)
    rescue = importlib.import_module("pruning_progressive_rescue")
    monkeypatch.setattr(rescue, "run_rescue", lambda *a, attempt=1: calls.append(f"tail-{attempt}"))
    required = 17 * 2**30
    monkeypatch.setattr(rescue, "pending_rescue_space", lambda *a, **k: required if recovery == "space_pending" else None)
    monkeypatch.setattr(reanchor, "run_reanchor", lambda *a: calls.append("reanchor") or (retry_plan, retry, recovery_result))
    monkeypatch.setattr(progressive, "pace_evidence", lambda *a: [])
    monkeypatch.setattr(publisher, "recent", lambda *a: [])

    def publish(root, workspace, prior, values, compute, clock, rows, plan, picked, policy):
        assert plan == original and progressive.read(clock) == original["clock"]
        return {"cycle": 400, "previous_checkpoint": state["checkpoint"], "step": picked["step"],
                "checkpoint": picked["checkpoint"], "reason": picked["reason"], "deadline_policy": policy,
                "net_removed": retry.nominal_net, "live_weights": state["live_weights"] - retry.nominal_net,
                "accepted_at": time.time() - 1}

    monkeypatch.setattr(publisher, "publish", publish)
    if recovery == "space_pending":
        resource_unavailable = importlib.import_module("pruning_campaign").ResourceUnavailable

        def wait_for_space(root, *, minimum_free):
            assert root == tmp_path and minimum_free == required
            raise resource_unavailable("Waiting for the measured recovery's checkpoint space")

        monkeypatch.setattr(progressive, "check_resources", wait_for_space)
        with pytest.raises(resource_unavailable, match="checkpoint space"):
            progressive.run_cycle(tmp_path, cycle, state, settings, SimpleNamespace(deadline=deadline))
        assert calls == ["tail-0", "reserve", "tail-1"]
        return
    pending = progressive.run_cycle(tmp_path, cycle, state, settings, SimpleNamespace(deadline=deadline))
    assert calls == ["tail-0", "reserve", "tail-1", "reanchor"]
    reason = "progressive_lower_rate_recovery_pair" if lower_rate_fallback else "progressive_reanchored_pair"
    if allocation:
        reason = "progressive_stage2_allocation_pair"
    if recovery == "allocation_tail":
        reason = "progressive_stage2_allocation_recovery_pair"
    if recovery == "rewarm":
        reason = "progressive_rewarm_pair"
    if compact:
        reason = "progressive_compact_recovery_pair" if compact_tail else "progressive_compact_pair"
    if incumbent_four:
        reason = "progressive_batch128_four_cut_incumbent_recovery_pair"
    assert pending["step"] == recovery_result.get("recovery_end", retry.end) and pending["reason"] == reason
    proof = pending["deadline_policy"]["progressive"]
    assert proof["cut_ceiling"] == 30 and proof["dose_ceiling"] == 14256 and proof["quality_streak"] == 0
    assert proof["reanchor_sha256"] == recovery_result["reanchor_sha256"]
    assert proof.get("live_stage2_cut_fraction") == (.18 if allocation or compact or recovery == "rewarm" else None)
    progressive.record(work / "progressive_plan.json", original)
    monkeypatch.setattr(reanchor, "replay_reanchor", lambda *a: (retry_plan, retry, recovery_result))
    assert progressive.verify_pending(cycle, state, pending, cutoff=deadline)
    if four_tail:
        assert pending["step"] == retry.start + (2000 if incumbent_four else 1750)
        assert proof["rewarm_sha256"] == retry_plan["rewarm_sha256"]
        successor = progressive.next_stage(proof, pending["step"], version=3, grow_dose=True)
        assert successor == progressive.Stage(start=pending["step"], cuts=4, target=25344, lr=1.9e-6, floor_lr=1.9e-6)
        assert not progressive.verify_pending(cycle, state, pending, cutoff=pending["accepted_at"] - .1)
    with pytest.raises(ValueError, match="reanchored pair"):
        progressive.verify_pending(cycle, state, {**pending, "checkpoint": str(tmp_path / "unverified")}, cutoff=deadline)
    if lower_rate_fallback:
        with pytest.raises(ValueError, match="reanchored pair"):
            progressive.verify_pending(cycle, state, {**pending, "reason": "progressive_reanchored_pair"}, cutoff=deadline)
    if recovery == "allocation_tail":
        assert proof["allocation_tail_sha256"] == retry_plan["allocation_tail_sha256"]
        with pytest.raises(ValueError, match="reanchored pair"):
            progressive.verify_pending(cycle, state, {**pending, "step": retry.end}, cutoff=deadline)
        proof["allocation_tail_sha256"] = "changed"
        with pytest.raises(ValueError, match="reanchored pair"):
            progressive.verify_pending(cycle, state, pending, cutoff=deadline)
        proof["allocation_tail_sha256"] = retry_plan["allocation_tail_sha256"]
    if allocation:
        proof["live_stage2_cut_fraction"] = .19
        with pytest.raises(ValueError, match="reanchored pair"):
            progressive.verify_pending(cycle, state, pending, cutoff=deadline)
    if recovery == "rewarm":
        assert proof["rewarm_sha256"] == retry_plan["rewarm_sha256"]
        proof["rewarm_sha256"] = "changed"
        with pytest.raises(ValueError, match="reanchored pair"):
            progressive.verify_pending(cycle, state, pending, cutoff=deadline)
    if compact_tail:
        assert proof["compact_tail_sha256"] == retry_plan["compact_tail_sha256"]
        with pytest.raises(ValueError, match="reanchored pair"):
            progressive.verify_pending(cycle, state, {**pending, "step": retry.end}, cutoff=deadline)
        proof["compact_tail_sha256"] = "changed"
        with pytest.raises(ValueError, match="reanchored pair"):
            progressive.verify_pending(cycle, state, pending, cutoff=deadline)
        proof["compact_tail_sha256"] = retry_plan["compact_tail_sha256"]
    if compact:
        assert proof["compact_sha256"] == retry_plan["compact_sha256"]
        proof["compact_sha256"] = "changed"
        with pytest.raises(ValueError, match="reanchored pair"):
            progressive.verify_pending(cycle, state, pending, cutoff=deadline)


def test_restart_reopens_only_the_registered_exhausted_pair(modules, tmp_path, monkeypatch):
    progressive, reanchor, _ = modules
    request = {"version": 3, "initial_cycle": 398, "initial_checkpoint": "previous"}
    settings = {"progressive_pruning": request}
    deadline = time.time() + 18000
    state = {"cycle": 399, "checkpoint": "accepted"}
    work = tmp_path / "cycle_400/progressive_v3"
    work.mkdir(parents=True)
    original = {"registration_sha256": progressive.recipe_digest(request)}
    progressive.record(work / "progressive_plan.json", original)
    calls = []
    monkeypatch.setattr(reanchor, "can_reanchor", lambda *a: calls.append(a) or True)
    stop = {"state": "quality_stop", "reason": progressive.QUALITY_STOP_V3}
    assert progressive.launch_authorized(state, settings, stop, deadline, root=tmp_path)
    assert calls == [(tmp_path, work, state, original, deadline)]
    progressive.record(work / "progressive_plan.json", {"registration_sha256": "different"})
    assert not progressive.launch_authorized(state, settings, stop, deadline, root=tmp_path)
    assert len(calls) == 1


@pytest.mark.parametrize("cuts, retry_cuts, lr", [(4, 4, 1.9e-6), (8, 8, 1.9e-6), (8, 8, 3.75e-6),
                                                 (15, 15, 3.75e-6), (30, 15, 3.75e-6)])
def test_headroom_recovery_cannot_widen_a_failed_short_stage(modules, tmp_path, monkeypatch, cuts, retry_cuts, lr):
    progressive, reanchor, _ = modules
    deadline = time.time() + 18000
    prior = progressive.Stage(start=1094000, cuts=min(cuts, 15), target=12672, lr=lr, floor_lr=1.9e-6)
    state = {"cycle": 405, "step": prior.end, "checkpoint": str(tmp_path / "accepted"),
             "deadline_policy": {"progressive": {"work": "progressive_v3", "registration_sha256": "registered",
                                                "stage": asdict(prior)}}}
    stage = progressive.Stage(start=state["step"], cuts=cuts, target=12672, lr=prior.lr, floor_lr=prior.floor_lr)
    original = {"cycle": 406, "work": "progressive_v3", "registration_sha256": "registered", "candidate_first": True,
                "source": state["checkpoint"], "parent": state["checkpoint"], "stage": asdict(stage), "deadline": deadline,
                "min_top1": .835, "max_loss": .69}
    accepted = tmp_path / "cycle_405"
    work = tmp_path / "cycle_406/progressive_v3"
    accepted.mkdir()
    work.mkdir(parents=True)
    progressive.record(accepted / "accepted.json", state)
    progressive.record(work / "progressive_plan.json", original)
    monkeypatch.setattr(reanchor, "committed_before", lambda *a, **k: True)
    monkeypatch.setattr(reanchor, "_rejections", lambda *a: ["primary-rejected", "reserve-rejected"])
    monkeypatch.setattr(reanchor, "_near_miss_failures", lambda *a: {})
    planned = reanchor._plan(tmp_path, work, state, original, deadline)
    retry = progressive.Stage(**planned["retry_stage"])
    assert retry.start == stage.start + reanchor.DIRECT_UPDATES
    assert (retry.cuts, retry.target, retry.lr) == (retry_cuts, 6336, prior.lr)
    assert planned["max_ce"] == reanchor.MAX_CE
    if lr == prior.floor_lr:
        assert planned["compact_absolute_probe"] is True and planned["min_top1"] == original["min_top1"]
        pair = reanchor._retry_plan(original, planned, {"checkpoint": "probe"})
        assert progressive.progressive_gate(retry, pair).min_top1 == original["min_top1"]
        frozen = work / reanchor.ATTEMPT / "plan.json"
        frozen.parent.mkdir()
        progressive.record(frozen, planned)
        assert reanchor._plan(tmp_path, work, state, original, deadline) == planned
        legacy = {key: value for key, value in planned.items() if key != "compact_absolute_probe"}
        legacy["min_top1"] = reanchor.MIN_TOP1
        progressive.record(frozen, legacy)
        assert reanchor._plan(tmp_path, work, state, original, deadline) == legacy
    else:
        assert planned["min_top1"] == reanchor.MIN_TOP1 and "compact_absolute_probe" not in planned


def test_single_opening_headroom_binds_parent_quality_and_replays_both_recovery_schedules(modules, tmp_path, monkeypatch):
    progressive, reanchor, _ = modules
    now = time.time()
    prior = progressive.Stage(start=1121000, cuts=1, target=23760, lr=1.9e-6)
    holder = tmp_path / "accepted" / "ckpt" / f"step_{prior.end:08d}"
    row = {"step": prior.end, "top1": .8356, "loss": .6318386227607727, "t": now - 60, "evaluator": "deterministic_eager"}
    state = {"cycle": 414, "step": prior.end, "checkpoint": str(holder), "holdout": row, "accepted_at": now - 40,
             "deadline_policy": {"progressive": {"work": "progressive_v3", "registration_sha256": "registered",
                                                "stage": asdict(prior)}}}
    opening = progressive.Stage(start=prior.end, cuts=1, target=23760, lr=1.9e-6)
    deadline = now + 18000
    original = {"cycle": 415, "work": "progressive_v3", "registration_sha256": "registered", "candidate_first": True,
                "source": str(holder), "parent": str(holder), "stage": asdict(opening), "deadline": deadline,
                "total": 295889472, "min_top1": .835, "max_loss": .69, "stop_infeasible": True, "decision_holdout_only": True,
                "continue_feasible_window": True, "four_cut_tail": True, "control_source_holdout_sha256": progressive.recipe_digest(row),
                "compact_rescue_max_ce": row["loss"] + .00025}
    accepted = tmp_path / "cycle_414"
    work = tmp_path / "cycle_415" / "progressive_v3"
    frozen = work / reanchor.ATTEMPT / "plan.json"
    accepted.mkdir()
    frozen.parent.mkdir(parents=True)
    progressive.record(accepted / "accepted.json", state)
    progressive.record(work / "progressive_plan.json", original)
    monkeypatch.setattr(reanchor, "committed_before", lambda *a, **k: True)
    monkeypatch.setattr(reanchor, "_rejections", lambda *a: ["primary-rejected", "reserve-rejected"])
    monkeypatch.setattr(reanchor, "_near_miss_failures", lambda *a: {})
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: row)

    planned = reanchor._plan(tmp_path, work, state, original, deadline)
    assert planned["single_opening_probe"] is planned["compact_absolute_probe"] is True
    assert planned["min_top1"] == .835 and planned["max_ce"] == original["compact_rescue_max_ce"]
    assert progressive.Stage(**planned["retry_stage"]) == progressive.Stage(prior.end + 1250, 1, 11880, lr=1.9e-6)
    probe = {"passed": True, "checkpoint": str(tmp_path / "warmed")}
    retry_path = frozen.with_name("retry_plan.json")
    retry = reanchor._retry_plan(original, planned, probe, frozen=retry_path)
    stage = progressive.Stage(**retry["stage"])
    gate = progressive.progressive_gate(stage, retry)
    assert retry["parent"] == str(holder) and retry["source"] == probe["checkpoint"]
    assert (gate.min_steps, gate.max_steps, gate.min_top1, gate.max_loss, gate.continue_feasible_window) == (1000, 1500, .835, .69, True)
    progressive.record(frozen, planned)
    progressive.record(retry_path, retry)
    assert reanchor._plan(tmp_path, work, state, original, deadline) == planned
    assert reanchor._retry_plan(original, planned, probe, frozen=retry_path) == retry
    rejected = {**probe, "passed": False, "plan_sha256": progressive.recipe_digest(planned),
                "window": [{"top1": .8344, "loss": .631}] * 3}
    assert reanchor._alternate_plan(planned, rejected) is None
    monkeypatch.setattr(progressive, "control_source_holdout", lambda *a: {**row, "loss": .633})
    with pytest.raises(ValueError, match="lost its accepted initial holdout"):
        reanchor._plan(tmp_path, work, state, original, deadline)

    legacy = {key: value for key, value in planned.items() if key not in ("single_opening_probe", "compact_absolute_probe")}
    legacy.update(min_top1=reanchor.MIN_TOP1, max_ce=reanchor.MAX_CE)
    progressive.record(frozen, legacy)
    assert reanchor._plan(tmp_path, work, state, original, deadline) == legacy
    legacy_retry = reanchor._retry_plan(original, legacy, probe, frozen=retry_path)
    assert "continuous_compact_recovery" not in legacy_retry and "continue_feasible_window" not in legacy_retry


@pytest.mark.parametrize("clipped", [False, True])
def test_terminal_single_opening_probe_reopens_one_saved_reserve_and_replays_it(modules, tmp_path, monkeypatch, clipped):
    progressive, reanchor, _ = modules
    work = tmp_path / "cycle_415" / "progressive_v3"
    directory = work / reanchor.ATTEMPT
    directory.mkdir(parents=True)
    deadline = time.time() + 18000
    stage = progressive.Stage(start=1122000, cuts=1, target=23760, lr=1.9e-6)
    parent = str(tmp_path / "accepted")
    state = {"checkpoint": parent, "step": stage.start, "cycle": 414, "holdout": {"loss": .6318}}
    original = {"stage": asdict(stage), "cycle": 415, "parent": parent, "source": parent, "deadline": deadline,
                "work": "progressive_v3", "registration_sha256": "registered", "candidate_first": True}
    plan = {"single_opening_probe": True, "compact_absolute_probe": True, "min_top1": .835, "max_ce": .6321,
            "deadline": deadline}
    warm = tmp_path / "warm"
    probe = {"passed": False, "checkpoint": str(warm / "ckpt" / "step_01123250"), "plan_sha256": progressive.recipe_digest(plan),
             "window": [{"top1": value, "loss": .63} for value in (.8349, .8348, .8353)]}
    rejected = {"passed": False, "candidate": {"checkpoint": str(tmp_path / "reserve")}}
    terminal = reanchor._failure(plan, probe)
    for path, data in ((directory / "plan.json", plan), (directory / "probe.json", probe),
                       (directory / "result.json", terminal), (work / "progressive_attempt_1.json", rejected)):
        progressive.record(path, data)

    reserve = progressive.reserve_stage(stage, original, False)
    witness = progressive.recipe_digest(terminal)
    compute = SimpleNamespace(deadline=deadline, remaining_seconds=18000)
    generation = importlib.import_module("pruning_progressive_batch_headroom")
    monkeypatch.setattr(generation, "can_batch_wide", lambda *a: False)
    monkeypatch.setattr(generation, "run_batch_wide", lambda *a: None)
    monkeypatch.setattr(importlib.import_module("pruning_progressive_rewarm"), "followup_attempt", lambda *a: None)
    monkeypatch.setattr(reanchor, "_admit", lambda *a: plan)
    monkeypatch.setattr(reanchor, "_plan", lambda *a: plan)
    monkeypatch.setattr(reanchor, "_verified_probe", lambda *a: probe)
    monkeypatch.setattr(reanchor, "_minimum_seconds", lambda *a: 0)
    monkeypatch.setattr(reanchor.shutil, "disk_usage", lambda *_: SimpleNamespace(free=24 * 2**30))
    monkeypatch.setattr(reanchor, "minimum_recovery_free", lambda *a: 12 * 2**30)

    def candidate_source(folder, accepted, registered, recipe, decision, attempt):
        assert (folder, accepted, registered, recipe, decision, attempt) == (work, state, original, reserve, rejected,
                                                                            reanchor.SINGLE_OPENING_RESERVE)
        return Path(rejected["candidate"]["checkpoint"]), reserve.end

    monkeypatch.setattr(reanchor, "candidate_source", candidate_source)
    tail_attempt = reanchor.SINGLE_OPENING_RESERVE
    plain = work / reanchor.recovery_directory(tail_attempt)
    plain.mkdir()
    if clipped:
        prior = {"variant": reanchor.NEAR_MISS_TAIL_VARIANT, "attempt": tail_attempt, "cycle": 415, "work": "progressive_v3",
                 "start": reserve.end, "sources": {"candidate": rejected["candidate"]["checkpoint"]}}
        past_run = tmp_path / reanchor.tail_run(prior, "candidate")
        checkpoint = past_run / "ckpt" / f"step_{reserve.end + 500:08d}"
        candidate = {"passed": False, "checkpoint": str(checkpoint), "window": [
            {"step": reserve.end + offset, "top1": value, "loss": .6306, "t": time.time()}
            for offset, value in ((250, .8343), (500, .8344))]}
        failed = {"passed": False, "candidate": candidate}
        progressive.record(plain / "plan.json", prior)
        progressive.record(plain / "result.json", failed)
        configs = {"seed": 0, "device": "cuda", "train": {}, "data": {"batch_size": 64}, "aug": {},
                   "model": {"compile": True}, "optim": {"clip_grad": None}}
        update = reserve.end + 50
        warm.mkdir()
        past_run.mkdir()
        for folder, norm in ((warm, 31.), (past_run, 1095.)):
            progressive.record(folder / "config.json", configs)
            row = {"kind": "train", "step": update, "t": time.time(), "grad_norm": norm}
            (folder / "metrics.jsonl").write_text(json.dumps(row) + "\n")
        monkeypatch.setattr(reanchor, "verify_tail", lambda path, recorded, role: candidate)
        monkeypatch.setattr(reanchor, "freeze_rescue", lambda *a, **k: prior)
        source = Path(rejected["candidate"]["checkpoint"])
        source.mkdir()
        names = ("model.pt", "optimizer.pt", "halt.pt")
        for name in names:
            (source / name).touch()
        identities = dict(zip(names, map(list, reanchor.file_identities(source / name for name in names)), strict=True))
        evidence = {"step": update, "checkpoint": rejected["candidate"]["checkpoint"],
                    "global_pre_update_norm": 190., "config_sha256": progressive.recipe_digest(configs),
                    "source_files": identities, "replay_initialized_at": time.time() + 1,
                    "replay_execution": {"seed": 0, "device": "cuda", "batch_size": 64, "grad_accum_steps": 1,
                                         "precision": "bf16", "compile": True}}
        witness_path = work / reanchor.SINGLE_OPENING_GRADIENT_PROBE
        assert not reanchor.can_reanchor(tmp_path, work, state, original, deadline)
        progressive.record(witness_path, {**evidence, "global_pre_update_norm": 100.})
        assert not reanchor.can_reanchor(tmp_path, work, state, original, deadline)
        progressive.record(witness_path, {**evidence, "source_files": {}})
        assert not reanchor.can_reanchor(tmp_path, work, state, original, deadline)
        progressive.record(witness_path, evidence)
        witness = progressive.recipe_digest((witness, prior, failed, evidence, 1095., 31.))
        tail_attempt = reanchor.CLIPPED_SINGLE_OPENING_RESERVE
    tail = work / reanchor.recovery_directory(tail_attempt)
    tail.mkdir(exist_ok=True)
    assert reanchor.can_reanchor(tmp_path, work, state, original, deadline)
    recovery = {"start": reserve.end, "end": reserve.end + 750}
    data = {"candidate": {"checkpoint": "verified-winner"}, "net": reserve.nominal_net, "passed": True}
    calls = []

    def attempt(root, folder, accepted, registered, recipe, decision, *meter, **options):
        assert (root, folder, accepted, registered, recipe, decision) == (tmp_path, work, state, original, reserve, rejected)
        assert options == {"attempt": tail_attempt, "headroom_witness": witness}
        calls.append(meter)
        if meter:
            progressive.record(tail / "result.json", data)
        return recovery, data

    monkeypatch.setattr(reanchor, "run_rescue", attempt)
    monkeypatch.setattr(reanchor, "replay_rescue", attempt)
    result = reanchor.run_reanchor(tmp_path, work, state, original, compute)
    assert result[1] == reserve and result[2]["net"] == reserve.nominal_net
    assert result[2]["recovery_end"] == reserve.end + 750
    assert progressive.reanchor_acceptance_reason(result[0]) == "progressive_after_headroom_recovery_pair"
    assert reanchor.replay_reanchor(tmp_path, work, state, original) == result
    assert calls == [(compute,), ()]
    progressive.record(directory / "result.json", {**terminal, "probe_sha256": "changed"})
    with pytest.raises(ValueError, match="original terminal warm-up rejection"):
        reanchor.replay_reanchor(tmp_path, work, state, original)
    progressive.record(directory / "result.json", terminal)
    progressive.record(tail / "result.json", {"passed": False})
    assert not reanchor.can_reanchor(tmp_path, work, state, original, deadline)


def test_rejected_reanchor_witness_requires_timely_bound_rejection(modules, tmp_path, monkeypatch):
    progressive, reanchor, _ = modules
    now = time.time()
    deadline = now + 18000
    prior = progressive.Stage(start=1120000, cuts=4, target=23760, lr=1.9e-6)
    parent = str(tmp_path / "accepted")
    state = {"cycle": 413, "step": prior.end, "checkpoint": parent, "deadline_policy": {"progressive": {
        "work": "progressive_v3", "registration_sha256": "registered", "stage": asdict(prior),
    }}}
    opening = progressive.Stage(start=state["step"], cuts=4, target=23760, lr=1.9e-6)
    original = {"cycle": 414, "work": "progressive_v3", "registration_sha256": "registered", "candidate_first": True,
                "source": parent, "parent": parent, "stage": asdict(opening), "deadline": deadline,
                "min_top1": .835, "max_loss": .69, "stop_infeasible": True, "decision_holdout_only": True}
    accepted = tmp_path / "cycle_413"
    work = tmp_path / "cycle_414/progressive_v3"
    directory = work / reanchor.ATTEMPT
    accepted.mkdir()
    directory.mkdir(parents=True)
    progressive.record(accepted / "accepted.json", state)
    progressive.record(work / "progressive_plan.json", original)
    monkeypatch.setattr(reanchor, "committed_before", lambda *a, **k: True)
    monkeypatch.setattr(reanchor, "_rejections", lambda *a: ["primary-rejected", "reserve-rejected"])
    monkeypatch.setattr(reanchor, "_near_miss_failures", lambda *a: {})

    plan = reanchor._plan(tmp_path, work, state, original, deadline)
    probe = {"passed": True, "checkpoint": str(tmp_path / "probe")}
    monkeypatch.setattr(reanchor, "_measure_probe", lambda *a: probe)
    retry_path = directory / "retry_plan.json"
    retry = reanchor._retry_plan(original, plan, probe, frozen=retry_path)
    for path, receipt in ((directory / "plan.json", plan), (directory / "probe.json", probe), (retry_path, retry)):
        progressive.record(path, receipt)

    stage = progressive.Stage(**retry["stage"])
    name = progressive.arm_name(tmp_path, retry, "candidate_reanchor", moving=True)
    run = tmp_path / name
    checkpoint = run / "ckpt" / f"step_{stage.end:08d}"
    checkpoint.mkdir(parents=True)
    for component in ("model", "optimizer", "scheduler", "collector", "halt"):
        (checkpoint / f"{component}.pt").touch()
    config = {}
    for key, value in progressive.arm_inputs(retry, stage, name, moving=True).items():
        section, field = key.split(".", 1)
        config.setdefault(section, {})[field] = value
    config["train"]["deterministic_recovery_holdout"] = True
    progressive.record(run / "config.json", config)

    observations = {step: {"kind": "holdout", "step": step, "t": now, "evaluator": "deterministic_eager",
                           "loss": .63, "top1": .834 if step == stage.end else .836} for step in stage.window}
    metrics_path = run / "metrics.jsonl"

    def write_metrics():
        rows = [*observations.values(), *({"kind": "recovery_weight_average", "step": step} for step in observations)]
        metrics_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    write_metrics()
    gate = progressive.progressive_gate(stage, retry).decision(observations, stage.start, stage.end, 250)
    assert gate["status"] == "trend_stop"
    progressive.record(checkpoint / "meta.json", {"step": stage.end, "tracker": {progressive.RECOVERY_DECISION: gate}})
    candidate = {"run": name, "checkpoint": str(checkpoint), "endpoint": stage.end, "infeasible_at": stage.end,
                 "passed": False, "plan_sha256": progressive.recipe_digest(retry), "stage": asdict(stage)}
    control = progressive.SKIPPED_CONTROL
    decision = progressive.verify_decision(tmp_path, retry, state, stage, candidate, control)
    progressive.record(work / reanchor.CANDIDATE_RECEIPT, candidate)
    progressive.record(work / reanchor.PAIR_RECEIPT, decision)
    args = (tmp_path, work, state, original)
    assert reanchor.rejected_reanchor_witness(*args) is None

    terminal = {**reanchor._failure(plan, probe), "decision_sha256": progressive.recipe_digest(decision)}
    result_path = directory / "result.json"
    progressive.record(result_path, terminal)
    assert reanchor.rejected_reanchor_witness(*args) == progressive.recipe_digest(terminal)

    observations[stage.end]["t"] = deadline
    write_metrics()
    assert reanchor.rejected_reanchor_witness(*args) is None
    observations[stage.end]["t"] = now
    write_metrics()

    progressive.record(result_path, {**terminal, "decision_sha256": "changed"})
    with pytest.raises(ValueError, match="reanchor evidence changed"):
        reanchor.rejected_reanchor_witness(*args)


@pytest.mark.parametrize("mode", ["failed", "ordinary", "continuous", "narrow_miss", "alternate_rate", "alternate_near",
                                  "alternate_two_early", "scheduled_alternate", "ordinary_alternate", "ordinary_recovering"])
def test_completed_reanchor_replays_the_same_pair_without_new_compute(modules, tmp_path, monkeypatch, mode):
    progressive, reanchor, _ = modules
    probe_passed = mode in ("ordinary", "continuous")
    ordinary_recovering = mode == "ordinary_recovering"
    ordinary_alternate = mode in ("ordinary_alternate", "ordinary_recovering")
    scheduled_alternate = mode == "scheduled_alternate" or ordinary_alternate
    continuous = mode not in ("failed", "ordinary") and not ordinary_alternate
    narrow_miss = mode == "narrow_miss"
    alternate_near = mode == "alternate_near"
    alternate_two_early = mode == "alternate_two_early"
    alternate_rate = mode in ("alternate_rate", "alternate_near", "alternate_two_early") or scheduled_alternate
    work = tmp_path / "cycle_400/progressive_v3"
    work.mkdir(parents=True)
    deadline = time.time() + 18000
    prior = {"checkpoint": str(tmp_path / "accepted"), "step": 1081000, "cycle": 399, "live_weights": 115396421}
    retry = (progressive.Stage(start=prior["step"] + 1250, cuts=4, target=6336, lr=1.9e-6, floor_lr=1.9e-6)
             if continuous else progressive.Stage(start=prior["step"] + 1250, cuts=15, target=6336))
    if ordinary_alternate:
        retry = progressive.Stage(start=retry.start, cuts=retry.cuts, target=retry.target, lr=1.9e-6)
    original = {"cycle": 400, "work": "progressive_v3", "parent": prior["checkpoint"], "source": prior["checkpoint"],
                "registration_sha256": "registered", "deadline": deadline, "total": 295889472,
                "min_top1": .835, "max_loss": .69, "candidate_first": True, "checkpoint_every": 2000}
    plan = {"cycle": 400, "work": "progressive_v3", "stage": asdict(retry), "retry_stage": asdict(retry),
            "end": retry.start, "deadline": deadline}
    probe = {"passed": probe_passed, "checkpoint": str(tmp_path / "same-mask-probe")}
    endpoint = retry.end + (250 if continuous else 0)
    if continuous:
        original.update(stop_infeasible=True, decision_holdout_only=True)
        plan.update(compact_absolute_probe=True, min_top1=.835, max_ce=.631)
        if not narrow_miss:
            archived = work / "archived_retry.json"
            legacy = reanchor._retry_plan(original, plan, probe)
            progressive.record(archived, legacy)
            assert reanchor._retry_plan(original, plan, probe, frozen=archived) == legacy
    if narrow_miss or alternate_rate:
        top1s = (.8335, .8336, .8348) if alternate_rate else (.8335, .8352, .8357)
        probe["window"] = [{"top1": top1, "loss": .624} for top1 in top1s]
        if alternate_rate:
            plan.update(lr=1.9e-6, average_from=prior["step"] + 500)
            if ordinary_alternate:
                plan.update(min_top1=.837, max_ce=.631)
                strict_top1s = (.8350, .8343, .8365) if ordinary_recovering else (.8356, .8361, .8364)
                probe["window"] = [{"step": step, "top1": top1, "loss": .629, "t": time.time(),
                                    "evaluator": "deterministic_eager"} for step, top1 in
                                   zip(progressive.holdout_window(plan["end"]), strict_top1s, strict=True)]
            probe["plan_sha256"] = progressive.recipe_digest(plan)
        directory = work / reanchor.ATTEMPT
        directory.mkdir()
        progressive.record(directory / "plan.json", plan)
        progressive.record(directory / "probe.json", probe)
        progressive.record(directory / "result.json", reanchor._failure(plan, probe))
        for index, top1 in ((0, .8329), (1, .8339 if ordinary_recovering else .8349), (2, .8352)):
            window = [dict(row) for row in probe["window"]]
            window[index]["top1"] = top1
            assert not reanchor._compact_probe_retry(plan, {**probe, "window": window})
            if ordinary_alternate:
                assert reanchor._alternate_plan(plan, {**probe, "window": window}) is None
        if ordinary_recovering:
            window = [dict(row) for row in probe["window"]]
            window[-1]["loss"] = .630
            assert reanchor._alternate_plan(plan, {**probe, "window": window}) is None
    selected = probe
    if alternate_rate:
        alt_dir = work / reanchor.ALTERNATE_RATE
        name = f"fast_c400_progressive_v3_{reanchor.ALTERNATE_RATE}"
        alt_plan = {**plan, "lr": 3.8e-6, "floor_lr": 1.9e-6, "decay_from": prior["step"] + 500,
                    "reference_probe_sha256": progressive.recipe_digest(probe), "name": name}
        tip = tmp_path / name / "ckpt" / f"step_{plan['end']:08d}"
        top1s = (.8348 if alternate_near or alternate_two_early else .8351, .8349 if alternate_two_early else .8362, .8364)
        if ordinary_alternate:
            top1s = (.8370, .8372, .8371)
        selected = {"plan_sha256": progressive.recipe_digest(alt_plan), "checkpoint": str(tip),
                    "passed": not (alternate_near or alternate_two_early),
                    "window": [{"top1": top1, "loss": .624} for top1 in top1s]}
        if alternate_two_early:
            low_terminal = [*selected["window"][:2], {"top1": .8354, "loss": .624}]
            assert not reanchor._alternate_qualifies_as_source(plan, probe, {**selected, "window": low_terminal})
        if ordinary_alternate:
            assert not reanchor._alternate_qualifies_as_source(plan, probe, {**selected, "passed": False})
            assert reanchor._pending_alternate(tmp_path, work, plan, probe, 100) is None
            fallback = directory / reanchor.FALLBACK_PLAN
            progressive.record(fallback, {})
            assert reanchor._pending_alternate(tmp_path, work, plan, probe, 18000) is None
            fallback.unlink()
        if not scheduled_alternate:
            alt_dir.mkdir()
            progressive.record(alt_dir / "plan.json", alt_plan)
            progressive.record(alt_dir / "result.json", selected)
    progressive.record(work / "progressive_plan.json", original)
    monkeypatch.setattr(reanchor, "_admit", lambda *a: plan)
    monkeypatch.setattr(reanchor, "_plan", lambda *a: plan)
    def measure_probe(root, state, registered):
        assert (root, state) == (tmp_path, prior)
        if alternate_rate and registered == alt_plan:
            return selected
        assert registered == plan
        return probe

    monkeypatch.setattr(reanchor, "_measure_probe", measure_probe)
    attempts = []

    def run_probe(root, workspace, state, expected, compute):
        if scheduled_alternate:
            assert expected == alt_plan and progressive.read(alt_dir / "plan.json") == alt_plan
            attempts.append("alternate")
            progressive.record(alt_dir / "result.json", selected)
            return selected
        attempts.append("probe")
        progressive.record(workspace / reanchor.ATTEMPT / "probe.json", probe)
        return probe

    def run_pair(root, workspace, plan, state, stage, compute, attempt):
        assert stage == retry and attempt == reanchor.ATTEMPT and plan["source"] == selected["checkpoint"]
        assert bool(plan.get("continuous_compact_recovery")) is continuous
        assert bool(plan.get("compact_probe_retry")) is (narrow_miss or alternate_near)
        attempts.append("pair")
        sha = progressive.recipe_digest(plan)
        control_key = progressive.control_key_at(stage, endpoint)
        control = f"control_{control_key}"
        evidence = {}
        for role, name, identity in (("candidate", f"candidate_{attempt}", asdict(stage)), ("control", control, control_key)):
            run = progressive.arm_name(root, plan, name, moving=role == "candidate")
            evidence[role] = {"passed": True, "plan_sha256": sha, "stage": identity, "run": run,
                              "checkpoint": str(root / run / "ckpt" / f"step_{endpoint:08d}"),
                              "window": [{"step": step, "t": time.time()} for step in progressive.holdout_window(endpoint)]}
            if continuous:
                evidence[role]["endpoint"] = endpoint
            progressive.record(workspace / f"progressive_{name}.json", evidence[role])
        progressive.record(workspace / reanchor.PAIR_RECEIPT, {"passed": True, "net": retry.nominal_net,
                                                               **evidence, **endpoint_field})

    endpoint_field = {"endpoint": endpoint} if continuous else {}
    monkeypatch.setattr(reanchor, "_run_probe", run_probe)
    monkeypatch.setattr(reanchor, "run_attempt", run_pair)
    monkeypatch.setattr(reanchor, "verify_decision", lambda root, plan, state, stage, candidate, control: {
        "passed": True, "net": stage.nominal_net, "candidate": candidate, "control": control, **endpoint_field,
    })
    if narrow_miss or alternate_rate:
        assert reanchor.can_reanchor(tmp_path, work, prior, original, deadline)
    completed = reanchor.run_reanchor(tmp_path, work, prior, original, SimpleNamespace(deadline=deadline, remaining_seconds=18000))
    if mode == "failed":
        assert completed is None
        assert reanchor.run_reanchor(tmp_path, work, prior, original, SimpleNamespace(deadline=deadline, remaining_seconds=18000)) is None
        assert attempts == ["probe"]
        return
    assert completed[1] == retry and completed[2]["net"] == retry.nominal_net
    assert reanchor.run_reanchor(tmp_path, work, prior, original, SimpleNamespace(deadline=deadline, remaining_seconds=1)) == completed
    if scheduled_alternate:
        assert attempts == ["alternate", "pair"]
    else:
        assert attempts == (["pair"] if narrow_miss or alternate_rate else ["probe", "pair"])
    if narrow_miss or alternate_rate:
        assert progressive.read(directory / "result.json") == reanchor._failure(plan, probe)
        outcome = reanchor.ALTERNATE_RATE_RESULT if alternate_rate else reanchor.COMPACT_PROBE_RESULT
        assert progressive.read(directory / outcome)["passed"] is True
    if continuous or ordinary_alternate:
        result = completed[2]
        proof = {"work": "progressive_v3", "stage": asdict(retry), "attempt": 0, "quality_streak": 0,
                 "registration_sha256": original["registration_sha256"], "reanchor_sha256": result["reanchor_sha256"],
                 "decision_sha256": progressive.recipe_digest(result)}
        pending = {"reason": "progressive_reanchored_pair", "previous_checkpoint": prior["checkpoint"],
                   "checkpoint": result["candidate"]["checkpoint"], "step": endpoint, "net_removed": result["net"],
                   "live_weights": prior["live_weights"] - result["net"], "deadline_policy": {"progressive": proof}}
        monkeypatch.setattr(progressive, "committed_before", lambda *a, **k: True)
        assert progressive.verify_pending(work.parent, prior, pending, cutoff=deadline)
        if continuous:
            with pytest.raises(ValueError, match="disagrees with its reanchored pair"):
                progressive.verify_pending(work.parent, prior, {**pending, "step": retry.end}, cutoff=deadline)
        if alternate_rate:
            progressive.record(alt_dir / "result.json", {**selected, "checkpoint": "changed"})
            with pytest.raises(ValueError, match="differs from its verified holdouts and mask"):
                progressive.verify_pending(work.parent, prior, pending, cutoff=deadline)
    progressive.record(work / reanchor.ATTEMPT / "probe.json", {**probe, "checkpoint": "changed"})
    with pytest.raises(ValueError, match="reanchor evidence changed"):
        reanchor.replay_reanchor(tmp_path, work, prior, original)


@pytest.mark.parametrize("seeded", [False, True])
def test_continuous_retrial_publishes_only_the_verified_pair_and_pack(modules, tmp_path, monkeypatch, seeded):
    progressive, reanchor, _ = modules
    work = tmp_path / "cycle_407/progressive_v3"
    probe_dir = work / reanchor.ATTEMPT
    probe_dir.mkdir(parents=True)
    alternate_dir = work / reanchor.ALTERNATE_RATE
    alternate_dir.mkdir()
    deadline = time.time() + 18000
    stage = progressive.Stage(start=1103250, cuts=4, target=12672, lr=1.9e-6, floor_lr=1.9e-6)
    parent = str(tmp_path / "accepted" / "ckpt" / "step_01103250")
    state = {"checkpoint": parent, "step": stage.start, "cycle": 406, "live_weights": 115396421}
    original = {"cycle": 407, "work": "progressive_v3", "parent": parent, "source": parent, "stage": asdict(stage),
                "registration_sha256": "registered", "deadline": deadline, "total": 295889472, "candidate_first": True,
                "decision_holdout_only": True, "stop_infeasible": True, "checkpoint_every": 1250,
                "min_top1": .835, "max_loss": .69, "joint_reserve_calibration": True, "live_stage2_cut_fraction": .18}
    probe_plan = {"compact_absolute_probe": True, "min_top1": .835, "max_ce": .631, "lr": 1.9e-6,
                  "average_from": stage.average_from, "retry_stage": asdict(stage), "deadline": deadline}
    fixed_run = tmp_path / "fixed_probe"
    fixed_run.mkdir()
    common = {"seed": 7, "data": {"eval_splits": ["holdout"]}, "aug": {}, "model": {}}
    progressive.record(fixed_run / "config.json", common)
    baseline = {"checkpoint": str(fixed_run / "ckpt" / f"step_{stage.end:08d}"), "passed": False,
                "window": [{"step": step, "top1": top1, "loss": .623} for step, top1 in zip(stage.window, (.8335, .8336, .8348), strict=True)]}
    alternate = {"checkpoint": "alternate", "passed": False,
                 "window": [{"top1": top1, "loss": .624} for top1 in (.8348, .8349, .8347)]}
    progressive.record(alternate_dir / "result.json", alternate)
    progressive.record(work / "progressive_plan.json", original)
    progressive.record(probe_dir / "plan.json", probe_plan)
    progressive.record(probe_dir / "probe.json", baseline)
    progressive.record(probe_dir / "result.json", reanchor._failure(probe_plan, baseline))
    first_run = tmp_path / progressive.arm_name(tmp_path, original, "candidate_0", moving=True)
    first_run.mkdir()
    progressive.record(first_run / "config.json", {**common, "init": {"ckpt": parent},
                                                    "optim": {"lr": stage.lr, "min_lr_ratio": 1.},
                                                    "train": {"moving_recovery_average_start": stage.average_from}})
    step = stage.window[0]
    first = {"kind": "holdout", "step": step, "top1": .8346, "loss": .625, "evaluator": "deterministic_eager", "t": time.time()}
    (first_run / "metrics.jsonl").write_text(json.dumps(first) + "\n")
    arm = {"run": first_run.name, "passed": False, "infeasible_at": step, "checkpoint": str(first_run / "ckpt" / f"step_{step:08d}")}
    opening = {"candidate": arm, "passed": False, "stage": asdict(stage), "control": progressive.SKIPPED_CONTROL,
               "plan_sha256": progressive.recipe_digest(original)}
    progressive.record(work / "progressive_candidate_0.json", arm)
    progressive.record(work / "progressive_attempt_0.json", opening)
    progressive.record(work / "progressive_rejected_rotation.json", {"checkpoint": arm["checkpoint"],
                                                                      "result_sha256": progressive.recipe_digest(opening)})
    monkeypatch.setattr(reanchor, "_admit", lambda *a: probe_plan)
    monkeypatch.setattr(reanchor, "_plan", lambda *a: probe_plan)
    monkeypatch.setattr(reanchor, "_measure_probe", lambda *a: baseline)
    monkeypatch.setattr(reanchor, "_alternate_probe", lambda *a, require_qualified=True: None if require_qualified else alternate)
    monkeypatch.setattr(reanchor, "_reserve_calibration", lambda *a, **k: "verified-pack-manifest")
    plan = reanchor._direct_retrial_plan(tmp_path, work, state, original, probe_plan, baseline)
    assert plan["continuous_compact_recovery"] and "joint_reserve_calibration" not in plan
    assert plan[reanchor.DIRECT_RETRIAL]["reused_calibration_sha256"] == "verified-pack-manifest"
    endpoint = stage.end + 250
    calibration = work / "calibration_0"
    calibration.mkdir()
    progressive.record(calibration / "calibration.json", {"sha256": "pack-file"})
    config = {"prune": {"bounded_pack": str(calibration / "calibration.pt"), "bounded_digest": "pack-file",
                        "bounded_method": "curvature", "adaptive_cut_target": stage.target}}
    prior_plan = plan
    name = reanchor.DIRECT_RETRIAL
    if seeded:
        prior_dir = work / reanchor.DIRECT_RETRIAL
        prior_dir.mkdir()
        prior_run = tmp_path / progressive.arm_name(tmp_path, plan, "candidate_continuous_retrial", moving=True)
        prior_run.mkdir()
        progressive.record(prior_run / "config.json", {**config, "seed": 0})
        observations = [{"kind": "holdout", "step": step, "top1": top1, "loss": .625,
                         "evaluator": "deterministic_eager", "t": time.time()}
                        for step, top1 in zip(stage.window, (.8341, .8340, .8338), strict=True)]
        (prior_run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in observations))
        rejected = {"plan_sha256": progressive.recipe_digest(plan), "stage": asdict(stage), "passed": False,
                    "run": prior_run.name, "endpoint": stage.end, "infeasible_at": stage.end,
                    "checkpoint": str(prior_run / "ckpt" / f"step_{stage.end:08d}")}
        failed = {"candidate": rejected, "control": progressive.SKIPPED_CONTROL, "net": 0, "passed": False}
        for label, receipt in (("plan", plan), ("candidate", rejected), ("result", failed)):
            progressive.record(prior_dir / f"{label}.json", receipt)
        plan = {**plan, "training_seed": 1, reanchor.SEED_RETRIAL: progressive.recipe_digest(failed)}
        name = reanchor.SEED_RETRIAL
    key = progressive.control_key_at(stage, endpoint, training_seed=plan.get("training_seed"))
    candidate_name = progressive.arm_name(tmp_path, plan, f"candidate_{name}", moving=True)
    control_name = progressive.arm_name(tmp_path, plan, f"control_{key}", moving=False)
    (tmp_path / candidate_name).mkdir()
    progressive.record(tmp_path / candidate_name / "config.json", config)
    identity = {"plan_sha256": progressive.recipe_digest(plan), "endpoint": endpoint, "passed": True}
    window = [{"step": step, "t": time.time()} for step in progressive.holdout_window(endpoint)]
    candidate = {**identity, "run": candidate_name, "stage": asdict(stage),
                 "checkpoint": str(tmp_path / candidate_name / "ckpt" / f"step_{endpoint:08d}"), "window": window}
    control = {**identity, "run": control_name, "stage": key, "window": window}
    decision = {**identity, "candidate": candidate, "control": control, "net": stage.nominal_net}
    directory = work / name
    directory.mkdir()
    for name, value in (("plan", plan), ("candidate", candidate), ("control", control), ("result", decision)):
        progressive.record(directory / f"{name}.json", value)

    def verify_pair(root, actual, parent_state, recipe, moved, reference):
        if seeded and actual == prior_plan:
            assert (root, parent_state, recipe, moved, reference) == (tmp_path, state, stage, rejected, progressive.SKIPPED_CONTROL)
            return failed
        assert (root, actual, parent_state, recipe, moved, reference) == (tmp_path, plan, state, stage, candidate, control)
        return decision

    monkeypatch.setattr(reanchor, "verify_decision", verify_pair)
    assert reanchor.can_reanchor(tmp_path, work, state, original, deadline)
    completed = reanchor.run_reanchor(tmp_path, work, state, original, SimpleNamespace(deadline=deadline, remaining_seconds=18000))
    result = completed[2]
    proof = {"work": "progressive_v3", "stage": asdict(stage), "attempt": 0, "quality_streak": 0,
             "registration_sha256": original["registration_sha256"], "reanchor_sha256": result["reanchor_sha256"],
             "decision_sha256": progressive.recipe_digest(result), "live_stage2_cut_fraction": .18}
    if seeded:
        proof["training_seed"] = 1
    pending = {"reason": "progressive_seed_retrial_pair" if seeded else "progressive_continuous_retrial_pair",
               "previous_checkpoint": parent,
               "checkpoint": candidate["checkpoint"], "step": endpoint, "net_removed": stage.nominal_net,
               "live_weights": state["live_weights"] - stage.nominal_net, "deadline_policy": {"progressive": proof}}
    monkeypatch.setattr(progressive, "committed_before", lambda *a, **k: True)
    assert progressive.verify_pending(work.parent, state, pending, cutoff=deadline)
    late_control = {**control, "window": [*window[:2], {**window[-1], "t": deadline}]}
    progressive.record(directory / "control.json", late_control)
    with pytest.raises(ValueError, match="lacks three timely holdouts"):
        progressive.verify_pending(work.parent, state, pending, cutoff=deadline)
    progressive.record(directory / "control.json", control)
    config["prune"]["bounded_digest"] = "different-pack"
    progressive.record(tmp_path / candidate_name / "config.json", config)
    with pytest.raises(RuntimeError, match="prune.bounded_digest"):
        progressive.verify_pending(work.parent, state, pending, cutoff=deadline)


@pytest.fixture
def failed_probe(modules, tmp_path, monkeypatch):
    progressive, reanchor, _ = modules
    work = tmp_path / "cycle_405/progressive_v3"
    directory = work / reanchor.ATTEMPT
    directory.mkdir(parents=True)
    previous = progressive.Stage(start=1094000, cuts=15, target=12672, lr=3.75e-6)
    source = str(tmp_path / "accepted" / f"step_{previous.end:08d}")
    holdout = {"top1": .8358, "loss": .6289}
    stage = progressive.Stage(previous.end, 15, 12672, lr=3.75e-6)
    warm = progressive.Stage(stage.start + 1250, 15, 6336, lr=3.75e-6)
    retry = progressive.Stage(stage.start, 15, 6336, lr=3.75e-6)
    deadline = time.time() + 18000
    state = {"checkpoint": source, "step": previous.end, "cycle": 404, "holdout": holdout,
             "deadline_policy": {"progressive": {"stage": asdict(previous)}}}
    original = {"cycle": 405, "work": "progressive_v3", "parent": source, "source": source, "stage": asdict(stage),
                "registration_sha256": "registered", "deadline": deadline, "total": 295889472, "min_top1": .835,
                "max_loss": .69, "candidate_first": True, "checkpoint_every": 2000, "incumbent_target": 6336,
                "incumbent_lr": 7.5e-6, "decision_holdout_only": True, "stop_infeasible": True,
                "control_source_holdout_sha256": progressive.recipe_digest(holdout)}
    near_miss_failures = {}
    for name in (reanchor.PRIMARY_TAIL, reanchor.RESERVE_TAIL):
        tail = work / name
        tail.mkdir()
        start = stage.window[0]
        plan = {"start": start, "end": start + 750, "min_top1": .835, "max_loss": .69}
        row = {"step": start + 250, "evaluator": "deterministic_eager", "top1": .8349, "loss": .63, "t": time.time()}
        outcome = {"passed": False, "candidate": {"passed": False, "checkpoint": "rejected",
                                                   "infeasible_at": row["step"], "window": [row]}}
        progressive.record(tail / "plan.json", plan)
        progressive.record(tail / "result.json", outcome)
        near_miss_failures[name] = {"plan_sha256": progressive.recipe_digest(plan), "result_sha256": progressive.recipe_digest(outcome)}
    probe_plan = {"cycle": 405, "work": "progressive_v3", "retry_stage": asdict(warm), "end": warm.start,
                  "deadline": deadline, "near_miss_failures": near_miss_failures}
    probe = {"passed": False, "checkpoint": str(tmp_path / "warmer"), "window": [{"top1": .8357}]}
    progressive.record(directory / "plan.json", probe_plan)
    progressive.record(directory / "probe.json", probe)
    manifest_path = work / "calibration_1/calibration.json"
    manifest_path.parent.mkdir()
    pack = manifest_path.with_suffix(".pt")
    pack.write_bytes(b"the verified reserve calibration")
    manifest = {"source": source, "target": 6336, "training_images": 8000, "training_screen": {"images": 1024},
                "initial_cut": {"pos_n": 6336, "pos_sum": .00453, "neg_n": 0}, "budget": .05,
                "sha256": hashlib.sha256(pack.read_bytes()).hexdigest()}
    progressive.record(manifest_path, manifest)
    monkeypatch.setattr(reanchor, "_admit", lambda *a: probe_plan)
    monkeypatch.setattr(reanchor, "_plan", lambda *a: probe_plan)
    monkeypatch.setattr(reanchor, "_measure_probe", lambda *a: probe)
    monkeypatch.setattr(reanchor, "control_source_holdout", lambda *a: holdout)
    return SimpleNamespace(root=tmp_path, work=work, directory=directory, state=state, original=original,
                           retry=retry, manifest=manifest, pack=pack, compute=SimpleNamespace(deadline=deadline, remaining_seconds=18000))


@pytest.mark.parametrize("passed", [False, True])
def test_failed_measured_probe_launches_only_the_same_parent_lower_rate_pair(modules, failed_probe, monkeypatch, passed):
    progressive, reanchor, _ = modules
    case = failed_probe
    args = case.root, case.work, case.state, case.original
    attempts = []

    def run_pair(root, work, plan, state, stage, compute, attempt):
        assert stage == case.retry and stage.control_key == progressive.Stage(**case.original["stage"]).control_key
        assert plan["source"] == plan["parent"] == case.state["checkpoint"]
        assert (plan["min_top1"], plan["max_loss"], plan["deadline"]) == (.835, .69, compute.deadline)
        assert plan["reused_reserve_calibration_sha256"] == progressive.recipe_digest(case.manifest)
        assert plan["control_source_holdout_sha256"] == progressive.recipe_digest(state["holdout"])
        assert plan["early_control_holdout_every"] == 500
        assert attempt == reanchor.ATTEMPT
        attempts.append(attempt)
        if len(attempts) == 1:
            raise InterruptedError("resume the frozen fallback")
        evidence = {}
        for role, name, identity in (("candidate", f"candidate_{attempt}", asdict(stage)),
                                     ("control", f"control_{stage.control_key}", stage.control_key)):
            run = progressive.arm_name(root, plan, name, moving=role == "candidate")
            evidence[role] = {"passed": True, "plan_sha256": progressive.recipe_digest(plan), "stage": identity, "run": run,
                              "checkpoint": str(root / run / "ckpt" / f"step_{stage.end:08d}"),
                              "window": [{"step": step, "t": time.time()} for step in stage.window]}
            progressive.record(work / f"progressive_{name}.json", evidence[role])
        progressive.record(work / reanchor.PAIR_RECEIPT, {"plan_sha256": progressive.recipe_digest(plan),
                                                         "passed": passed, "net": stage.nominal_net if passed else 0, **evidence})

    monkeypatch.setattr(reanchor, "run_attempt", run_pair)
    monkeypatch.setattr(reanchor, "verify_decision", lambda root, plan, state, stage, candidate, control: {
        "plan_sha256": progressive.recipe_digest(plan), "passed": True, "net": stage.nominal_net,
        "candidate": candidate, "control": control,
    })
    assert reanchor.can_reanchor(*args, case.compute.deadline)
    with pytest.raises(InterruptedError, match="frozen fallback"):
        reanchor.run_reanchor(*args, case.compute)
    assert reanchor.can_reanchor(*args, case.compute.deadline)
    result = reanchor.run_reanchor(*args, case.compute)
    assert progressive.read(case.directory / "result.json")["passed"] is False
    assert progressive.read(case.directory / reanchor.FALLBACK_RESULT)["passed"] is passed
    assert reanchor.run_reanchor(*args, case.compute) == result
    assert attempts == [reanchor.ATTEMPT] * 2
    if passed:
        assert reanchor.replay_reanchor(*args) == result
        case.pack.write_bytes(b"changed")
        with pytest.raises(ValueError, match="lost its verified inputs"):
            reanchor.replay_reanchor(*args)
    else:
        assert result is None and not reanchor.can_reanchor(*args, case.compute.deadline)


def test_failed_probe_cannot_reuse_a_control_receipt_from_another_plan(modules, failed_probe):
    progressive, reanchor, _ = modules
    case = failed_probe
    progressive.record(case.work / f"progressive_control_{case.retry.control_key}.json", {"plan_sha256": "different"})
    with pytest.raises(ValueError, match="conflicts with an existing candidate or control"):
        reanchor.can_reanchor(case.root, case.work, case.state, case.original, case.compute.deadline)


@pytest.mark.parametrize("primary_top1, eligible", [(.8349, True), (.8339, False)])
def test_accepted_lower_rate_comparison_replays_without_retired_checkpoints_and_pack(modules, failed_probe, primary_top1, eligible):
    progressive, reanchor, _ = modules
    case = failed_probe
    work, directory = case.work, case.directory
    deadline = case.compute.deadline
    root, original, retry_stage = case.root, case.original, case.retry
    prior = {**case.state, "accepted_at": time.time() - 50, "live_weights": 115502865}
    prior["deadline_policy"]["progressive"].update(work="progressive_v3", registration_sha256=original["registration_sha256"])
    primary = progressive.Stage(**original["stage"])
    primary_name = progressive.arm_name(root, original, "candidate_0", moving=True)
    run = root / primary_name
    run.mkdir()
    progressive.record(run / "config.json", {"init": {"ckpt": prior["checkpoint"]}, "prune": {"enabled": True},
                                               "defrost": {"enabled": True}, "optim": {"lr": primary.lr, "schedule": "linear_tail_recovery"},
                                               "train": {"steps": primary.end - primary.start, "deterministic_recovery_holdout": True,
                                                         "moving_recovery_average_start": primary.average_from}})
    first, end, _ = primary.window
    rows = []
    for step, top1 in ((first, .8353), (end, primary_top1)):
        rows.extend(({"step": step, "kind": "recovery_weight_average"}, {"step": step, "kind": "holdout", "t": time.time(),
                      "top1": top1, "loss": .629, "evaluator": "deterministic_eager"}))
    (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    primary_arm = {"run": primary_name, "checkpoint": str(run / "ckpt" / f"step_{end:08d}"), "infeasible_at": end, "passed": False}
    rejection = {"plan_sha256": progressive.recipe_digest(original), "stage": original["stage"], "passed": False,
                 "candidate": primary_arm, "control": progressive.SKIPPED_CONTROL}
    progressive.record(work / "progressive_plan.json", original)
    progressive.record(work / "progressive_candidate_0.json", primary_arm)
    progressive.record(work / "progressive_attempt_0.json", rejection)
    plan = progressive.read(directory / "plan.json")
    plan.update(accepted_sha256=progressive.recipe_digest(prior), progressive_plan_sha256=progressive.recipe_digest(original),
                rejections=[progressive.recipe_digest(rejection)])
    probe = progressive.read(directory / "probe.json")
    probe["plan_sha256"] = progressive.recipe_digest(plan)
    progressive.record(directory / "plan.json", plan)
    progressive.record(directory / "probe.json", probe)
    progressive.record(directory / "result.json", reanchor._failure(plan, probe))
    retry = reanchor._fallback_plan(work, prior, original, plan, probe)
    progressive.record(directory / reanchor.FALLBACK_PLAN, retry)
    case.pack.unlink()

    measurements = [{"step": step, "top1": .836, "loss": .63, "evaluator": "deterministic_eager", "t": time.time()}
                    for step in retry_stage.window]
    pair_sha = progressive.recipe_digest(retry)
    arms = []
    for label, identity, moving in (("candidate_reanchor", asdict(retry_stage), True),
                                    (f"control_{retry_stage.control_key}", retry_stage.control_key, False)):
        name = progressive.arm_name(root, retry, label, moving=moving)
        arms.append({"plan_sha256": pair_sha, "stage": identity, "run": name, "passed": True, "window": measurements,
                     "checkpoint": str(root / name / "ckpt" / f"step_{retry_stage.end:08d}")})
    candidate, control = arms
    net = retry_stage.nominal_net
    decision = {"plan_sha256": pair_sha, "stage": asdict(retry_stage), "passed": True,
                "candidate": candidate, "control": control, "mask_net": net, "net": net,
                "paired": [{"step": step, "ce_gap": 0., "top1_gap": 0., "passed": True} for step in retry_stage.window]}
    progressive.record(work / reanchor.CANDIDATE_RECEIPT, candidate)
    progressive.record(work / f"progressive_control_{retry_stage.control_key}.json", control)
    progressive.record(work / reanchor.PAIR_RECEIPT, decision)
    _, _, measured = reanchor._success(directory / reanchor.FALLBACK_RESULT, plan, probe, retry, decision, create=True)
    accepted = {"reason": "progressive_lower_rate_recovery_pair", "cycle": 405, "step": retry_stage.end,
                "checkpoint": candidate["checkpoint"], "previous_checkpoint": prior["checkpoint"],
                "accepted_at": time.time(), "net_removed": net, "live_weights": prior["live_weights"] - net,
                "holdout": measurements[-1],
                "deadline_policy": {"progressive": {"work": "progressive_v3", "attempt": 0, "stage": asdict(retry_stage),
                                                    "registration_sha256": original["registration_sha256"],
                                                    "decision_sha256": progressive.recipe_digest(measured),
                                                    "reanchor_sha256": measured["reanchor_sha256"]}}}
    prior_cycle = root / "cycle_404"
    prior_cycle.mkdir()
    for cycle, row in ((prior_cycle, prior), (work.parent, accepted)):
        progressive.record(cycle / "accepted.json", row)
        assert progressive.committed_before(cycle, row, deadline, filename=progressive.COMMIT)
    assert not list(root.rglob("*.pt"))
    expected = (retry_stage, primary) if eligible else None
    assert reanchor.accepted_lower_rate_comparison(root, accepted, deadline) == expected
    progressive.record(work / reanchor.PAIR_RECEIPT, {**decision, "net": net - 1})
    with pytest.raises(ValueError, match="reanchor evidence changed"):
        reanchor.accepted_lower_rate_comparison(root, accepted, deadline)
