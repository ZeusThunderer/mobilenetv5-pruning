import importlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sparsify.train.config import to_dict


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return tuple(importlib.import_module(name) for name in (
        "pruning_progressive", "pruning_progressive_ce", "pruning_progressive_tail", "pruning_profile_study",
    ))


def rows(steps, loss):
    return [{"kind": "holdout", "step": step, "loss": value, "top1": .837, "evaluator": "deterministic_eager"}
            for step, value in zip(steps, loss, strict=True)]


@pytest.mark.parametrize(("deltas", "steps"), [
    ((.006, .004, .003), 250), ((.004, .007, .003), 500), ((.006, .007, .003), 500),
    ((.008, .004, .003), 0), ((.006, .004, .006), 0), ((.004, .004, .003), 0),
])
def test_ce_extension_only_replaces_a_small_failed_prefix(modules, deltas, steps):
    progressive, ce, _, study = modules
    stage = progressive.Stage(start=1066500, cuts=15, target=12672)
    left = rows(stage.window, [.62 + gap for gap in deltas])
    right = rows(stage.window, [.62] * 3)
    passed, paired = study.matched_window({r["step"]: r for r in left}, {r["step"]: r for r in right}, stage.end)
    result = {"passed": passed, "candidate": {"passed": True}, "control": {"checkpoint": "verified"},
              "paired": paired, "net": stage.nominal_net, "mask_net": stage.nominal_net}
    assert ce.extension_steps(result, stage) == steps
    if steps:
        paired[0]["top1_gap"] = -.006
        assert ce.extension_steps(result, stage) == 0


def save_checkpoint(run, step, record):
    path = run / "ckpt" / f"step_{step:08d}"
    path.mkdir(parents=True)
    record(path / "meta.json", {"step": step})
    for name in ("model", "optimizer", "scheduler", "collector", "recovery_average"):
        (path / f"{name}.pt").touch()
    torch.save({"masks": [torch.zeros(1, dtype=torch.bool)]}, path / "halt.pt")
    return path


@pytest.mark.parametrize("updates", [250, 500])
@pytest.mark.parametrize("attempt", [0, 1])
@pytest.mark.parametrize("reject", [False, True])
def test_paired_ce_reuses_masks_and_replays_or_rotates_terminal_outputs(modules, tmp_path, monkeypatch, updates, attempt, reject):
    progressive, ce, tail, study = modules
    opening = progressive.Stage(start=1066500, cuts=15, target=25344 if attempt else 12672)
    state = {"cycle": 395, "checkpoint": str(tmp_path / "accepted"), "live_weights": 116650425}
    work = tmp_path / "cycle_396/progressive_v2"
    work.mkdir(parents=True)
    plan = {"work": "progressive_v2", "parent": state["checkpoint"], "cycle": 396, "deadline": time.time() + 3600,
            "max_loss": .69, "min_top1": .835, "total": 295889472, "candidate_first": True, "stage": asdict(opening),
            "registration_sha256": "test"}
    settings_from_pair = {"training_seed": 7, "grad_accum_steps": 2} if updates == 500 else {}
    plan.update(settings_from_pair)
    stage = progressive.reserve_stage(opening, plan, True) if attempt else opening
    control_key = progressive.comparison_control_key(plan, stage, stage.end)
    source_config = {"data": {"eval_splits": ["holdout"]}, "seed": plan.get("training_seed", 0), "model": {"drop_rate": .2},
                     "aug": {"train_img_size": 224, "smoothing": 0.}}
    left = rows(stage.window, [.626, .624 if updates == 250 else .626, .624])
    right = rows(stage.window, [.62] * 3)
    _, paired = study.matched_window({r["step"]: r for r in left}, {r["step"]: r for r in right}, stage.end)
    result = {"passed": False, "paired": paired, "plan_sha256": progressive.recipe_digest(plan), "stage": asdict(stage),
              "mask_net": stage.nominal_net, "net": stage.nominal_net}
    for role, window, name in (("candidate", left, f"candidate_{attempt}"), ("control", right, f"control_{control_key}")):
        run = tmp_path / name
        tip = save_checkpoint(run, stage.end, progressive.record)
        progressive.record(run / "config.json", source_config)
        result[role] = {"checkpoint": str(tip), "window": window, "passed": True}
        progressive.record(work / f"progressive_{name}.json", result[role])
    progressive.record(work / "progressive_plan.json", plan)
    progressive.record(work / f"progressive_attempt_{attempt}.json", result)
    if attempt:
        progressive.record(work / "progressive_attempt_0.json", {**result, "stage": asdict(opening)})
        (work / "paired_ce").mkdir()
        progressive.record(work / "paired_ce/result.json", {"passed": False})
    monkeypatch.setattr(ce, "verify_decision", lambda *a: result)
    available = 12 * 2**30 if attempt else 14 * 2**30
    monkeypatch.setattr(ce.shutil, "disk_usage", lambda *a: SimpleNamespace(free=available))
    monkeypatch.setattr(tail, "physical_nonzeros", lambda *a: state["live_weights"] - stage.nominal_net)
    runs = []

    def train(name, root, source, selection, start, steps, *, lr, training_options, **kwargs):
        role = name.rsplit("_", 1)[-1]
        runs.append(role)
        assert name.endswith(f"_paired_ce{'_reserve' if attempt else ''}_{role}")
        assert (start, steps, lr) == (stage.end, updates, stage.floor_lr)
        prefix = training_options["recovery_prefix"]
        assert prefix == {"start": stage.window[0], "holdout": result[role]["window"]}
        assert training_options["deterministic_recovery_holdout"] and training_options["skip_fixed_mask_collection"]
        assert {key: training_options[key] for key in settings_from_pair} == settings_from_pair
        gate = training_options["gate"]
        assert gate.min_steps == updates + 500 and gate.max_steps is None
        assert str(source) == result[role]["checkpoint"]
        run = root / name
        tip = save_checkpoint(run, start + steps, progressive.record)
        config = {**source_config, "init": {"ckpt": str(source)}, "prune": {"enabled": False}, "defrost": {"enabled": False},
                  "collector": {"enabled": False}, "optim": {"lr": lr, "schedule": "constant"}, "train": {
                      "steps": steps, "eval_every": 250, "eval_relative": True, "eval_at_start": False,
                      "fixed_recovery_average_start": start, "recovery_weight_average_every": 250,
                      "deterministic_recovery_holdout": True, "recovery_prefix": prefix,
                      "recovery": {"min_steps": gate.min_steps, "max_loss": gate.max_loss, "min_top1": gate.min_top1},
                  }}
        if settings_from_pair:
            config["train"]["grad_accum_steps"] = settings_from_pair["grad_accum_steps"]
        progressive.record(run / "config.json", config)
        current = range(start + 250, start + steps + 1, 250)
        candidate_loss = .627 if reject else .624
        events = rows(current, [candidate_loss if role == "candidate" else .62] * len(current))
        events.extend({"kind": "recovery_weight_average", "step": step} for step in current)
        (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
        return tip

    monkeypatch.setattr(tail, "timed_phase", lambda *a: lambda: 60)
    monkeypatch.setattr(tail, "train", train)
    compute = SimpleNamespace(deadline=plan["deadline"])
    settings = {"progressive_pruning": {"version": 2}}
    stop = {"state": "quality_stop", "reason": progressive.QUALITY_STOP_V2}
    if attempt:
        assert not progressive.launch_authorized(state, settings, stop, plan["deadline"], root=tmp_path)
        assert ce.run_extension(tmp_path, work, state, plan, stage, result, compute, attempt=attempt) is None
        assert not runs
        available = 14 * 2**30
        assert progressive.launch_authorized(state, settings, stop, plan["deadline"], root=tmp_path)
    continued = ce.run_extension(tmp_path, work, state, plan, stage, result, compute, attempt=attempt)
    if reject:
        assert continued is None and runs == ["candidate", "control"]
        extension = ce.extension_directory(work, attempt)
        frozen = progressive.read(extension / "plan.json")
        rejected = progressive.read(extension / "result.json")
        assert rejected["passed"] is False and rejected["plan_sha256"] == progressive.recipe_digest(frozen)
        for role in ("candidate", "control"):
            path = tmp_path / tail.tail_run(frozen, role)
            assert not (path / "ckpt").exists() and (path / "metrics.jsonl").is_file() and (path / "config.json").is_file()
            assert Path(result[role]["checkpoint"]).is_dir()
        interrupted = save_checkpoint(tmp_path / tail.tail_run(frozen, "candidate"), frozen["end"], progressive.record)
        progressive.record(extension / "result.json", {**rejected, "plan_sha256": "different"})
        with pytest.raises(ValueError, match="registered comparison"):
            ce.run_extension(tmp_path, work, state, plan, stage, result, compute, attempt=attempt)
        assert interrupted.is_dir()
        progressive.record(extension / "result.json", rejected)
        assert ce.run_extension(tmp_path, work, state, plan, stage, result, compute, attempt=attempt) is None
        assert not interrupted.exists() and runs == ["candidate", "control"]
        return
    accepted_plan, accepted = continued
    end = stage.end + updates
    assert accepted["passed"] and accepted_plan["end"] == end and accepted["net"] == stage.nominal_net
    assert [row["step"] for row in accepted["candidate"]["window"]] == list(range(end - 500, end + 1, 250))
    assert accepted_plan.get("attempt", 0) == attempt
    assert ce.run_extension(tmp_path, work, state, plan, stage, result, compute, attempt=attempt) == (accepted_plan, accepted)
    assert runs == ["candidate", "control"]
    if attempt:
        assert not progressive.launch_authorized(state, settings, stop, plan["deadline"], root=tmp_path)

    proof = {"work": "progressive_v2", "attempt": attempt, "stage": asdict(stage), "quality_streak": 0,
             "registration_sha256": plan["registration_sha256"], "decision_sha256": progressive.recipe_digest(accepted),
             "paired_ce_sha256": progressive.recipe_digest(accepted_plan), **settings_from_pair}
    pending = {"deadline_policy": {"progressive": proof}, "checkpoint": accepted["candidate"]["checkpoint"],
               "step": end, "net_removed": accepted["net"], "live_weights": accepted["live_weights"]}
    monkeypatch.setattr(progressive, "committed_before", lambda *a, **k: True)
    assert progressive.verify_pending(work.parent, state, pending, cutoff=plan["deadline"])
    deadline_module = importlib.import_module("pruning_deadline")
    opening_result = progressive.read(work / "progressive_attempt_0.json")
    monkeypatch.setattr(progressive, "registered_plan", lambda *a: (plan, opening))
    monkeypatch.setattr(progressive, "primary_attempt", lambda *a: opening_result)
    monkeypatch.setattr(progressive, "run_attempt", lambda *a, **kw: result)
    monkeypatch.setattr(progressive, "pace_evidence", lambda *a: [])
    progressive.record(work / "cycle_clock.json", {})

    def publish(*args):
        picked, policy = args[-2:]
        assert picked["step"] == end and picked["checkpoint"] == accepted["candidate"]["checkpoint"]
        assert {k: policy["progressive"][k] for k in proof} == proof
        return pending

    monkeypatch.setattr(deadline_module, "publish", publish)
    assert progressive.run_cycle(tmp_path, work.parent, state, settings, compute) == pending
    assert runs == ["candidate", "control"]
    log = Path(pending["checkpoint"]).parents[1] / "metrics.jsonl"
    with log.open("a") as stream:
        stream.write(json.dumps({**result["candidate"]["window"][-1], "loss": .634}) + "\n")
    with pytest.raises(ValueError, match="changed a retained deterministic holdout"):
        progressive.verify_pending(work.parent, state, pending, cutoff=plan["deadline"])


@pytest.mark.parametrize("updates", [250, 500])
def test_paired_ce_prefix_reaches_the_normal_trainer_cli(modules, tmp_path, monkeypatch, updates):
    progressive, _, tail, _ = modules
    campaign = importlib.import_module("pruning_campaign")
    trainer = importlib.import_module("train")
    project = Path(__file__).resolve().parents[1]
    start = 1069750
    source = save_checkpoint(tmp_path / "source", start, progressive.record)
    prefix = {"start": start - 500, "holdout": rows(range(start - 500, start + 1, 250), [.625, .624, .623])}
    plan = {"variant": tail.PAIRED_CE_VARIANT, "work": "progressive_v2", "cycle": 396, "parent": str(source),
            "sources": {"candidate": str(source)}, "prefix": {"candidate": prefix},
            "start": start, "end": start + updates, "lr": 1.9e-6, "max_loss": .69, "min_top1": .835}
    work = tmp_path / "work/paired_ce"
    work.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(tail, "check_resources", lambda *a, **k: None)
    monkeypatch.setattr(tail, "timed_phase", lambda *a: lambda: 60)
    monkeypatch.setattr(trainer, "configure_cuda_training", lambda: None)

    def check_model(cfg, *args, **kwargs):
        assert to_dict(cfg.train.recovery_prefix) == prefix
        assert cfg.train.steps == updates and cfg.train.recovery.min_steps == updates + 500
        assert cfg.train.fixed_recovery_average_start == start and cfg.train.deterministic_recovery_holdout
        assert not cfg.train.eval_at_start and not cfg.prune.enabled and not cfg.defrost.enabled and not cfg.collector.enabled
        raise InterruptedError("verified consecutive CE continuation")

    def launch(script, flag, config, *args, **kwargs):
        assert (script, flag) == ("scripts/train.py", "--config")
        monkeypatch.setattr(sys, "argv", ["train", flag, str(project / config), *map(str, args)])
        trainer.main()

    monkeypatch.setattr(trainer, "build_state", check_model)
    monkeypatch.setattr(campaign, "run_script", launch)
    with pytest.raises(InterruptedError, match="verified consecutive CE continuation"):
        tail.arm(tmp_path, work, plan, None, "candidate")


@pytest.mark.parametrize("reserve_absolute", [False, True])
def test_controller_uses_the_existing_reserve_if_ce_recovery_fails(modules, tmp_path, monkeypatch, reserve_absolute):
    progressive, ce, _, _ = modules
    stage = progressive.Stage(start=1066500, cuts=15, target=12672)
    plan = {"candidate_first": True, "work": "progressive_v2"}
    first = {"passed": False, "candidate": {"passed": True}, "control": {"passed": True}}
    events = []

    def extend(*args, attempt):
        events.append(("paired CE", attempt))

    def reserve(root, work, configured, state, recipe, compute, attempt, **kwargs):
        events.append((attempt, recipe.target))
        return {"passed": False, "candidate": {"passed": reserve_absolute},
                "control": first["control"] if reserve_absolute else progressive.SKIPPED_CONTROL}

    monkeypatch.setattr(progressive, "registered_plan", lambda *args: (plan, stage))
    monkeypatch.setattr(progressive, "primary_attempt", lambda *args: first)
    monkeypatch.setattr(ce, "run_extension", extend)
    monkeypatch.setattr(progressive, "run_attempt", reserve)
    with pytest.raises(progressive.QualityStop, match="v2 exhausted"):
        progressive.run_cycle(tmp_path, tmp_path, {}, {"progressive_pruning": {"version": 2}}, None)
    expected = [("paired CE", 0), (1, 6336)]
    if reserve_absolute:
        expected.append(("paired CE", 1))
    assert events == expected


def test_disk_pressure_preserves_an_eligible_primary_until_its_ce_tail_decides(modules, tmp_path, monkeypatch):
    progressive, ce, _, study = modules
    stage = progressive.Stage(start=1066500, cuts=15, target=12672)
    cycle = 396
    work = tmp_path / f"cycle_{cycle}/progressive_v3"
    work.mkdir(parents=True)
    plan = {"cycle": cycle, "work": "progressive_v3", "candidate_first": True, "incumbent_target": 6336,
            "incumbent_lr": 2 * stage.lr}
    parent = save_checkpoint(tmp_path / "accepted", stage.start, progressive.record)
    candidate = save_checkpoint(tmp_path / progressive.arm_name(tmp_path, plan, "candidate_0", moving=True),
                                stage.end, progressive.record)
    control = save_checkpoint(tmp_path / "reference", stage.end, progressive.record)
    left = rows(stage.window, [.626, .624, .624])
    right = rows(stage.window, [.62] * 3)
    _, paired = study.matched_window({r["step"]: r for r in left}, {r["step"]: r for r in right}, stage.end)
    result = {"passed": False, "paired": paired, "net": stage.nominal_net, "mask_net": stage.nominal_net,
              "candidate": {"passed": True, "checkpoint": str(candidate)},
              "control": {"passed": True, "checkpoint": str(control)}, "plan_sha256": progressive.recipe_digest(plan)}
    compute = SimpleNamespace(deadline=time.time() + 3600)
    state = {"checkpoint": str(parent)}
    monkeypatch.setattr(ce.shutil, "disk_usage", lambda *a: SimpleNamespace(free=14 * 2**30))
    monkeypatch.setattr(progressive, "minimum_arm_free", lambda *a, **k: 15 * 2**30)
    monkeypatch.setattr(progressive, "run_attempt", lambda *a: result)
    assert progressive.primary_attempt(tmp_path, work, plan, state, stage, compute) == result
    assert candidate.is_dir() and not (work / "progressive_rejected_rotation.json").exists()

    (work / "paired_ce").mkdir()
    progressive.record(work / "paired_ce/result.json", {"passed": False})
    monkeypatch.setattr(progressive, "run_attempt", lambda *a: pytest.fail("The primary rejection is already verified"))
    assert progressive.primary_attempt(tmp_path, work, plan, state, stage, compute, result) == result
    assert not candidate.exists() and parent.is_dir() and control.is_dir()
