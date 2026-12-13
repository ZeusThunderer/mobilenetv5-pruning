"""Controller registration, eligibility, cost and recovery evidence for the protected cadence."""
import importlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sparsify.train.config import to_dict

from . import test_dense_cadence_trainer

launch = test_dense_cadence_trainer.launch


@pytest.fixture
def cadence(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_dense_cadence")


@pytest.fixture
def campaign(cadence, tmp_path):
    c = cadence
    end = time.time() + 400000
    settings = {c.PROFILE: True, "mode": "moving", "min_top1": .835, "max_loss": .69,
                "prunable_weights": 295889472, "progressive_pruning": {"version": 3, "candidate_first": True}}
    p = c.p
    p.record(tmp_path / "settings.json", settings)
    anchor = None
    for cycle in range(420, 429):
        directory = tmp_path / f"cycle_{cycle}"
        archive = directory / "progressive_v3"
        archive.mkdir(parents=True)
        target = 51474 if cycle > 426 else 42895
        stage = p.Stage(170000 - (429 - cycle) * 1750, 8, target, 1.9e-6, 1.9e-6)
        checkpoint = str(tmp_path / f"run{cycle}" / "ckpt" / f"step_{stage.end:08d}")
        row = {"passed": True, "candidate": {"checkpoint": checkpoint}, "net": stage.nominal_net, "stage2_scope_ok": True}
        p.record(archive / "progressive_attempt_0.json", row)
        proof = {"stage": asdict(stage), "work": "progressive_v3", "registration_sha256": c.recipe_digest(settings["progressive_pruning"]),
                 "attempt": 0, "decision_sha256": c.recipe_digest(row), "stage2_second_cut": True, "stage2_live_offsets": [132, 264],
                 "live_stage2_max_count": 7721, "training_crop_scale": [.5, 1.], "training_seed": 1, "stage3_only": True}
        anchor = {"cycle": cycle, "accepted_at": time.time() - (429 - cycle) * 2300,
                  "holdout": {"loss": .631, "top1": .837, "step": stage.end}, "checkpoint": checkpoint,
                  "net_removed": stage.nominal_net, "live_weights": 112824969 + (428 - cycle) * 288256,
                  "step": stage.end, "calendar_weights_per_hour": 442702., "deadline_policy": {"progressive": proof}}
        if cycle == 428:
            anchor["holdout"].update(kind="holdout", t=anchor["accepted_at"], evaluator="deterministic_eager")
        p.record(directory / "accepted.json", anchor)
        assert c.committed_before(directory, anchor, end, filename=p.COMMIT)
    tip = Path(anchor["checkpoint"])
    tip.mkdir(parents=True)
    p.record(tip / "meta.json", {"step": anchor["step"]})
    for name in ("model", "optimizer", "scheduler", "collector", "halt"):
        (tip / f"{name}.pt").touch()
    (tip.parents[1] / "metrics.jsonl").write_text(json.dumps(anchor["holdout"]) + "\n")
    work = tmp_path / "cycle_429" / "progressive_v3"
    work.mkdir(parents=True)
    clock = SimpleNamespace(deadline=end, occupied_seconds=100, remaining_seconds=400000, checkpoint=lambda: 400000)
    return tmp_path, work, anchor, settings, clock


def test_registration_resume_and_matched_control(cadence, campaign):
    c, p = cadence, cadence.p
    work = campaign[1]
    plan = c.register(*campaign)
    assert c.register(*campaign) == plan
    primary = p.stage_from_record(plan["stage"])
    reserve = p.reserve_stage(primary, plan, False)
    assert primary.nominal_net == 337840 and primary.minimum_net == 331084
    assert reserve.nominal_net == 288256
    assert primary.return_steps[-1] == primary.start + 987
    assert primary.fixed == reserve.fixed and primary.end == reserve.end == primary.start + 1750
    assert p.comparison_control_key(plan, primary, primary.end) == p.comparison_control_key(plan, reserve, reserve.end)
    assert p.comparison_control_key(plan, primary, primary.end + 250) != p.comparison_control_key(plan, reserve, reserve.end)
    assert p.stage2_offsets(plan, 1) == (132, 264)
    plan["stage"]["target"] += 1
    p.record(work / "progressive_plan.json", plan)
    with pytest.raises(ValueError, match="changed"):
        c.register(*campaign)


def test_ten_cut_and_reserve_cli_replay(cadence, campaign, launch, monkeypatch):
    c, p = cadence, cadence.p
    invoke, runner = launch
    root = campaign[0]
    plan = c.register(*campaign)
    for i, key in enumerate(("primary", "reserve")):
        stage = p.stage_from_record(plan["cadence_policy"][key]["stage"])
        cut = {"enable_stage2_live": True, "stage2_live_offsets": list(p.stage2_offsets(plan, i)),
               "stage2_early_mask_guard": True}
        if i == 0:
            cut.update(cadence_repair=True, calibrate_stage2_costs=True)
        options = p.training_options(stage, plan, cut=cut)
        options["checkpoint_every"] = p.checkpoint_interval(plan, stage, "", moving=True)
        bounded = options.pop("bounded_cut")
        monkeypatch.setattr(runner, "RUNS", root / f"arm{i}")
        cfg = invoke(bounded, **options)
        name = p.arm_name(root, plan, f"candidate_{i}", moving=True)
        inputs = p.arm_inputs(plan, stage, name, moving=True)
        inputs["init.ckpt"] = cfg.init.ckpt
        run = root / name
        run.mkdir()
        (run / "config.json").write_text(json.dumps(to_dict(cfg)))
        runner.validate_training_inputs(run, inputs)
        assert cfg.train.collect_until_step == stage.return_steps[-1]


def test_adaptive_signed_targets_and_tamper(cadence):
    p = cadence.p
    stage = p.TenCutStage(0, 10, 50000)
    rows = [{"step": step, "pos_n": 50000, "neg_n": 0, "collector_steps": 102, "pos_selection_cap": .01,
             "pos_min_target_spend": .004, "pos_larger_target": 60000,
             "pos_larger_minimum_spend": .006 if i % 2 else .009,
             "pos_wider_target": 70000, "pos_wider_minimum_spend": .014} for i, step in enumerate(stage.cut_steps)]
    targets = cadence.adaptive_targets(stage, rows)
    assert targets[0] == 50000 and targets[1] > targets[2] >= 54999
    grown = replace(stage, counts=targets)
    assert grown.nominal_net == sum(x - round(.3 * x) for x in targets)
    assert p.stage_from_record(asdict(grown)) == grown
    rows[3]["collector_steps"] -= 1
    assert cadence.adaptive_targets(stage, rows) is None
    with pytest.raises(ValueError):
        cadence.adaptive_targets(stage, rows[1:])


def test_calendar_window_charges_all_failed_time(cadence):
    c = cadence
    base = {"cycle": 413, "accepted_at": 0, "live_weights": 114861990}
    slow = {"cycle": 417, "accepted_at": 43358.375, "live_weights": 114722645}
    fast = {"cycle": 428, "accepted_at": 9226.711, "live_weights": 112824969}
    prior = {"cycle": 424, "accepted_at": 0, "live_weights": 113881913}
    a, b = [c.calendar_window(x, y, 500000, 295889472, 300000) for x, y in ((base, slow), (prior, fast))]
    assert round(a["calendar_per_hour"]) == 11570 and not a["faster_than_baseline"]
    assert round(b["calendar_per_hour"]) == 412389 and b["faster_than_baseline"]
    assert not all(w["faster_than_baseline"] for w in [a, b])


@pytest.mark.parametrize("passed,attempts", [([True], 1), ([False, True], 2), ([False, False], 2)])
def test_run_cycle_cannot_launch_rescue_tree(cadence, campaign, monkeypatch, passed, attempts):
    c, p = cadence, cadence.p
    root, work, state, settings, clock = campaign
    calls = []

    def attempt(root, work, plan, state, stage, compute, index):
        calls.append(index)
        return {"stage": asdict(stage), "passed": passed[index], "net": stage.nominal_net,
                "endpoint": stage.end, "candidate": {"checkpoint": "candidate", "window": [{"loss": .63}]},
                "control": {"checkpoint": "control"}}

    monkeypatch.setattr(p, "run_attempt", attempt)
    monkeypatch.setattr(c, "recent", lambda *a: [])
    monkeypatch.setattr(c, "publish", lambda *a: {**a[-1], "checkpoint": str(root / "candidate"), "accepted_at": time.time()})
    if any(passed):
        proof = p.run_cycle(root, work.parent, state, settings, clock)["progressive"]
        assert proof["attempt"] == passed.index(True)
        assert not proof["sustained_speedup"]
        if proof["attempt"]:
            assert proof["cadence_policy"]["backoff"] == 2
    else:
        with pytest.raises(p.QualityStop, match="primary and reserve"):
            p.run_cycle(root, work.parent, state, settings, clock)
    assert calls == list(range(attempts))



def test_real_fractional_fallback_and_repair_identity(cadence, campaign):
    c = cadence
    root, _, state, *_ = campaign
    ref = c.accepted(root, 426)
    ref["deadline_policy"]["progressive"].pop("live_stage2_max_count")
    c.p.record(root / "cycle_426/accepted.json", ref)
    plan = c.register(*campaign)
    assert c.fallback(root, state["step"])["stage"]["target"] == 42895
    primary = plan["cadence_policy"]["primary"]
    assert c.identity(primary) == c.identity({**primary, "repair": False})
    progress = c.outcome(root, state, plan, [{"passed": False}, {"passed": True}], 1)
    assert progress["pilot_failures"] == 1 and progress["backup"]["stage"]["target"] == 42895


@pytest.mark.parametrize("gain,winner", [(1.049, 1), (1.051, 0)])
def test_comparison_reuses_only_exact_control_and_charges_both(cadence, campaign, gain, winner):
    c = cadence
    work = campaign[1]
    plan = c.register(*campaign)
    for name, value in (("candidate_0_clock", 200), ("control_key_clock", 600), ("cadence_finish_0", 1100),
                        ("candidate_1_clock", 1100), ("cadence_finish_1", 1500)):
        c.p.record(work / f"{name}.json", {"occupied_seconds": value})
    row = {"passed": True, "net": 100000, "control": {"stage": "key"}, "endpoint": 1750}
    decisions = [{**row, "net": round(row["net"] * gain)}, row]
    assert c.choose(work, plan, decisions) == winner
    assert c.phase_cost(work, plan, 1, row, {"occupied_seconds": 1500}) == 1000
    decisions[0]["endpoint"] += 250
    assert c.choose(work, plan, decisions) == 1


@pytest.mark.parametrize("seconds,expected", [(2300, "scope"), (3300, "rollback")])
def test_two_full_windows_and_study_budget(cadence, campaign, seconds, expected):
    c = cadence
    root, _, state, _, clock = campaign
    plan = c.register(*campaign)
    for i in range(429, 438):
        stage = c.p.stage_from_record(plan["stage"])
        row = {"passed": True, "stage": asdict(stage), "net": stage.nominal_net, "endpoint": stage.end,
               "candidate": {"window": [{"loss": .631, "top1": .838}] * 3, "checkpoint": str(root / f"arm{i}")},
               "paired": [{"ce_gap": .002, "top1_gap": -.001}] * 3, "control": {"checkpoint": "control"}}
        now = state["accepted_at"] + seconds
        proof = c.proof_for(root, state, plan, [row], 0, now)
        assert proof["sustained_speedup"] is (i == 437 and expected == "scope")
        state = {**state, "deadline_policy": {"progressive": proof}, "cycle": i, "step": stage.end,
                 "live_weights": state["live_weights"] - row["net"], "net_removed": row["net"],
                 "checkpoint": row["candidate"]["checkpoint"], "accepted_at": now}
        work = root / f"cycle_{i}" / "progressive_v3"
        work.mkdir(parents=True, exist_ok=True)
        c.p.record(work / "progressive_attempt_0.json", row)
        c.p.record(work.parent / "accepted.json", state)
        policy = c.next_policy(root, state, plan["clock"], clock.deadline)
        assert policy["purpose"] == ("repeat" if i < 437 else expected)
        plan.update(cadence_policy=policy, cycle=i + 1, stage=policy["primary"]["stage"])
    if expected == "scope":
        assert policy["primary"]["offsets"] == [102] and policy["reserve"]["offsets"] == [102, 204]
        progress = c.outcome(root, state, plan, [row, row], 1)
        assert progress["study_reserved"] == c.STUDY_RESERVE <= progress["study_budget"]
        assert progress["winner"] == policy["reserve"]
        assert progress["studies"] == ["scope"]
    else:
        assert policy["primary"]["stage"]["cuts"] == 8
        assert policy["reserve"]["stage"]["target"] == 42895


def test_restart_pending_replays_the_frozen_pair_and_detects_a_changed_result(cadence, campaign, monkeypatch):
    c, p = cadence, cadence.p
    root, work, state, _, _ = campaign
    plan = c.register(*campaign)
    stage = p.stage_from_record(plan["stage"])
    key = p.comparison_control_key(plan, stage, stage.end)
    checkpoint = str(root / "candidate" / "ckpt" / f"step_{stage.end:08d}")
    window = [{"step": step, "loss": .631, "top1": .836} for step in stage.window]
    candidate = {"passed": True, "checkpoint": checkpoint, "window": window, "endpoint": stage.end,
                 "stage": plan["stage"], "run": p.arm_name(root, plan, "candidate_0", moving=True)}
    control = {**candidate, "stage": key, "run": "control", "checkpoint": str(root / "control")}
    p.record(work / "progressive_candidate_0.json", candidate)
    p.record(work / f"progressive_control_{key}.json", control)
    monkeypatch.setattr(p, "verify_arm", lambda *a, **k: ({r["step"]: r for r in window}, None))
    monkeypatch.setattr(p, "verify_dose", lambda *a, **k: (stage.nominal_net, stage.nominal_net))
    monkeypatch.setattr(p, "stage2_retention", lambda *a, **k: p.Stage2Retention(9800, 9800, 7722))
    row = p.verify_decision(root, plan, state, stage, candidate, control)
    assert row["passed"] and len(row["paired"]) == 3
    p.record(work / "progressive_attempt_0.json", row)
    proof = c.proof_for(root, state, plan, [row], 0, time.time())
    pending = {"deadline_policy": {"progressive": proof}, "accepted_at": time.time(),
               "step": stage.end, "attempt": 0, "checkpoint": checkpoint, "holdout": window[-1],
               "net_removed": row["net"], "live_weights": state["live_weights"] - row["net"]}
    p.record(work.parent / "accepted.json", pending)
    assert p.verify_pending(work.parent, state, pending, None)
    assert p.verify_pending(work.parent, state, pending, time.time())
    assert not p.verify_pending(work.parent, state, pending, state["accepted_at"])
    p.record(work / "progressive_attempt_0.json", {**row, "net": row["net"] + 1})
    with pytest.raises(ValueError, match="verified cut and control"):
        p.verify_pending(work.parent, state, pending, None)


def test_failed_screen_before_second_live_offset_is_terminal_evidence(cadence, campaign):
    c, p = cadence, cadence.p
    root, _, _, _, _ = campaign
    plan = c.register(*campaign)
    stage = p.stage_from_record(plan["stage"])
    run = p.arm_name(root, plan, "candidate_0", moving=True)
    (root / run).mkdir()
    first = {"kind": "prune", "step": stage.start, "neg_n": 0, "pos_n": stage.target}
    stop = {"kind": "stage2_allocation_screen", "step": stage.start + 102, "passed": False, "stage2_count": 5000,
            "stage2_limit": 7721, "selected_count": stage.target - 1, "target_count": stage.target}
    path = root / run / "metrics.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in (first, stop)))
    assert p.signed_width_shortfall(root, plan, stage, run) == stop
    with path.open("a") as log:
        log.write(json.dumps(stop) + "\n")
    assert p.signed_width_shortfall(root, plan, stage, run) is None


def test_control_reuses_a_qualified_endpoint_between_mean_and_raw_limits(cadence, campaign):
    c = cadence
    _, _, state, *_ = campaign
    plan = c.register(*campaign)
    stage = c.p.stage_from_record(plan["stage"])
    path = Path(state["checkpoint"]).parents[1] / "metrics.jsonl"
    row = {**state["holdout"], "loss": .691}
    path.write_text(json.dumps(row) + "\n")
    plan["control_source_holdout_sha256"] = c.recipe_digest(row)
    assert c.p.training_options(stage, plan, cut=None)["eval_at_start"] is False
    path.write_text(json.dumps({**row, "loss": .701}) + "\n")
    with pytest.raises(ValueError, match="initial holdout"):
        c.p.training_options(stage, plan, cut=None)


def test_ten_cut_physical_mask_and_late_return_must_agree(cadence, campaign, monkeypatch):
    p = cadence.p
    deadline = importlib.import_module("pruning_deadline")
    root, _, state, *_ = campaign
    plan = cadence.register(*campaign)
    stage = p.TenCutStage(state["step"], 10, 10, counts=[10] * 9 + [11])
    run = root / p.arm_name(root, plan, "candidate_0", moving=True)
    end = stage.end + 250
    tip = run / "ckpt" / f"step_{end:08d}"
    tip.mkdir(parents=True)
    names = [f"blocks.3.{i}.weight" for i in range(11)] + ["blocks.2.0.weight"]
    monkeypatch.setattr(p, "pruning_slot_inventory", lambda: [(name, "pw") for name in names])
    plan["total"] = len(names) * 10
    stage3 = names[:11]
    rows = []
    for i, step in enumerate(stage.cut_steps):
        target = stage.targets[i]
        live = i in (1, 2)
        layers = (stage3[:9] + [names[-1]]) if live else stage3[:target]
        cut = {"kind": "prune", "step": step, "noise_floor": 1e-8, "pos_n": target, "neg_n": 0,
               "layer_removed": dict.fromkeys(layers, 1), "max_layer_cut_fraction": .12, "layer_count_limit": 1,
               "pos_rms_ceiling": p.RISK_CAP, "signed_spend_margin": p.SIGNED_MARGIN, "pos_sum": .001,
               "pos_min_target_spend": .001, "budget_pos": .001 + p.SIGNED_MARGIN}
        if i:
            offer = deadline.budget_with_carry(p.SIGNED_BUDGET, i + 1, i * .001, .001, multiplier=1.5,
                                               signed_spend_margin=p.SIGNED_MARGIN, ceiling=.05)
            cut.update(live_stage2_cut_fraction=.18, stage2_limit=1, stage2_count=int(live),
                       pos_carry_min_spend=.001, budget_pos=offer)
        if live:
            rows.append({"kind": "stage2_allocation_screen", "step": step, "passed": True, "stage2_limit": 1,
                         "stage2_count": 1, "target_count": target, "selected_count": target})
        rows.extend([cut, {"kind": "defrost", "step": step + 69, "recent_cut_step": step, "recent_gradient_steps": 69,
                           "target": 3, "restored": 3, "recent_restarted": 3, "recent_signed_benefit": .001}])
    repair = {"step": stage.start + 1250, "restored": 1, "recent_cut_step": stage.cut_steps[-1], "gradient_steps": 32,
              "ledger_before": stage.nominal_net, "minimum_net": stage.minimum_net, "protect_ticks": 11, "signed_benefit": .001}
    net = stage.nominal_net - 1
    rows.extend([{"kind": "holdout", "step": repair["step"], "evaluator": "deterministic_eager", "top1": .8348, "loss": .64},
                 {"kind": "cadence_repair", "t": time.time(), **repair},
                 {"kind": "sparsity", "step": end, "compression": plan["total"] / (plan["total"] - net)}])
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    before = [torch.zeros(1, 10, dtype=torch.bool) for _ in names]
    after = [torch.arange(10).view(1, 10) < k for k in [7] * 5 + [6] * 4 + [6, 0, 2]]
    # 65 Stage 3 removals plus two Stage 2 removals still fall short of the ledger.
    torch.save({"masks": before}, Path(plan["parent"]) / "halt.pt")
    p.record(tip / "meta.json", {"tracker": {"cadence_repair": repair}})

    def save():
        torch.save({"masks": after}, tip / "halt.pt")
        torch.save({n: (~m).float() for n, m in zip(names, after, strict=True)}, tip / "model.pt")

    save()
    parent = {"live_weights": plan["total"]}
    with pytest.raises(ValueError, match="sparsity measurement"):
        p.verify_dose(plan, parent, stage, tip)
    for mask in after[5:8]:
        mask[:, 6] = True
    save()
    assert p.verify_dose(plan, parent, stage, tip) == (net, net)
    p.record(tip / "meta.json", {"tracker": {}})
    with pytest.raises(ValueError, match="saved repair"):
        p.verify_dose(plan, parent, stage, tip)
