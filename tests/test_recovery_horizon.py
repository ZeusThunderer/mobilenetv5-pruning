import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sparsify.train.recovery import COMPLETE_STEP, RECOVERY_DECISION, RecoveryGate


def curve(losses, top1s=None, *, start=170000):
    if top1s is None:
        top1s = [0.84] * len(losses)
    return {
        start + i * 250: {"loss": loss, "top1": top1}
        for i, (loss, top1) in enumerate(zip(losses, top1s, strict=True))
    }


@pytest.mark.parametrize(
    "losses,top1s,offset,maximum,status,censored",
    [
        ([0.69, 0.69, 0.69], None, 500, 1250, "passed", False),
        ([0.71, 0.708, 0.700, 0.693, 0.687], None, 1000, 1250, "continue", False),
        ([0.71, 0.708, 0.700, 0.693, 0.687], None, 1000, 1000, "ceiling", True),
        ([0.709, 0.707, 0.704, 0.699, 0.694, 0.689], None, 1250, 1250, "ceiling", True),
        ([0.696] * 5, None, 1000, 1250, "plateau", False),
        ([0.73, 0.716, 0.710, 0.706, 0.704], None, 1000, 1250, "trend_stop", False),
        ([0.688] * 5, [0.831, 0.832, 0.833, 0.834, 0.835], 1000, 1250, "continue", False),
        ([0.688] * 5, [0.834, 0.834, 0.834, 0.834, 0.834], 1000, 1250, "plateau", False),
        ([0.7, 0.7, 0.701, 0.696, 0.694], None, 1000, 1250, "trend_stop", False),
        ([0.700137, 0.698950, 0.693908, 0.693482, 0.693670], None, 1000, 1250, "continue", False),
    ],
)
def test_dynamic_recovery_uses_the_changed_metric_and_strict_gate(
    losses, top1s, offset, maximum, status, censored,
):
    gate = RecoveryGate(500, 0.69, 0.835, max_steps=maximum)
    decision = gate.decision(curve(losses, top1s), 170000, 170000 + offset, every=250)
    assert decision["status"] == status
    assert decision["censored"] is censored


def test_dynamic_recovery_keeps_pre_lookahead_windows_eligible():
    gate = RecoveryGate(500, 0.69, 0.835, max_steps=1250)
    assert gate.decision(curve([0.7] * 4), 170000, 170750, every=250) is None


def test_fixed_ceiling_saves_a_failed_final_window_without_the_opening_holdout():
    start = 170000
    gate = RecoveryGate(1000, .69, .835, max_steps=1000, stop_infeasible=True)
    history = curve([.628] * 5, [.836, .836, .836, .836, .834], start=start)
    del history[start]

    assert gate.decision(history, start, start + 750, 250) is None
    assert gate.decision(history, start, start + 1000, 250) == {
        "offset": 1000, "status": "ceiling", "censored": True,
    }
    del history[start + 750]
    with pytest.raises(ValueError, match="requires five consecutive holdout evaluations"):
        gate.decision(history, start, start + 1000, 250)


def test_compact_recovery_checks_feasible_windows_after_an_earlier_accuracy_dip():
    start = 170000
    gate = RecoveryGate(1750, .69, .835, max_steps=2250, stop_infeasible=True, continue_feasible_window=True)
    legacy = RecoveryGate(1750, .69, .835, max_steps=2250, stop_infeasible=True)
    margins = [.836] * 5 + [.8362, .8347, .8351, .8352, .8356]
    history = curve([.628] * len(margins), margins, start=start)
    assert gate.decision(history, start, start + 1500, 250) is None
    assert legacy.decision(history, start, start + 1750, 250)["status"] == "trend_stop"
    assert gate.decision(history, start, start + 1750, 250)["status"] == "continue"
    assert gate.decision(history, start, start + 2000, 250)["status"] == "continue"
    assert gate.decision(history, start, start + 2250, 250)["status"] == "passed"

    history[start + 2000]["top1"] = .8349
    assert gate.decision(history, start, start + 2000, 250) == {
        "offset": 2000, "status": "trend_stop", "censored": False, "infeasible_step": start + 2000,
    }
    assert gate.decision(history, start, start + 2250, 250)["status"] == "ceiling"


def test_absolute_pass_keeps_training_until_the_frozen_paired_window_also_passes():
    start = 170000
    current = curve([.68] * 6, start=start)
    reference = [{"step": step, "loss": .67 if step == start + 500 else .678, "top1": .839}
                 for step in range(start + 500, start + 1251, 250)]
    gate = RecoveryGate(1000, .69, .835, max_steps=1250, paired_holdout=reference)
    assert gate.decision(current, start, start + 1000, 250) == {
        "offset": 1000, "status": "continue", "censored": False, "paired_holdout_passed": False,
    }
    assert gate.decision(current, start, start + 1250, 250)["status"] == "passed"
    current[start + 1250] = {"loss": .69, "top1": .84}
    assert gate.decision(current, start, start + 1250, 250) == {
        "offset": 1250, "status": "ceiling", "censored": True, "paired_holdout_passed": False,
    }


def test_paired_failure_stops_when_it_appears_in_every_remaining_window():
    start = 170000
    current = curve([.68] * 6, start=start)
    reference = [{"step": step, "loss": .67 if step in {start + 500, start + 750} else .678, "top1": .839}
                 for step in range(start + 500, start + 1251, 250)]
    gate = RecoveryGate(1000, .69, .835, max_steps=1250, paired_holdout=reference, stop_infeasible=True)
    assert gate.decision(current, start, start + 500, 250) is None
    assert gate.decision(current, start, start + 750, 250) == {
        "offset": 750, "status": "trend_stop", "censored": False,
        "infeasible_step": start + 750, "paired_holdout_passed": False,
    }


@pytest.mark.parametrize(("loss", "top1"), [(.701, .84), (.689, .834)])
def test_fixed_ceiling_stops_only_when_a_bad_sample_cannot_age_out(loss, top1):
    start = 170000
    gate = RecoveryGate(1750, .69, .835, max_steps=1000, trend_offset=2000, stop_infeasible=True)
    history = curve([.688] * 13, start=start)
    history[start + 2250] = {"loss": loss, "top1": top1}
    assert gate.decision(history, start, start + 2250, every=250) is None
    assert gate.decision(history, start, start + 3000, every=250)["status"] == "passed"
    history[start + 2500] = {"loss": loss, "top1": top1}
    assert gate.decision(history, start, start + 2500, every=250) == {
        "offset": 500, "status": "trend_stop", "censored": False, "infeasible_step": start + 2500,
    }


@pytest.mark.parametrize("terminal_steps,terminal_loss,status,stop_infeasible", [
    (1250, 0.68, "passed", False), (1250, 0.696, "trend_stop", False),
    (1000, 0.696, "plateau", False), (750, 0.701, "trend_stop", True),
])
@pytest.mark.parametrize("mixed_evaluators", [False, True])
def test_training_hook_checkpoints_each_terminal_decision_on_its_actual_weight_state(
    tmp_path, monkeypatch, terminal_steps, terminal_loss, status, stop_infeasible, mixed_evaluators,
):
    from sparsify.train import hooks
    from sparsify.train.log import Logger

    start = 170750
    losses = [0.710, 0.708, 0.700, 0.693, 0.687, terminal_loss] if terminal_steps == 1250 else [terminal_loss] * 5
    if stop_infeasible:
        losses = [.699, .695, .691, terminal_loss]
    results = curve(losses, start=start)
    state = SimpleNamespace(
        tracker={"best": None}, fwd=None, model=None, prunables=[], stop=False,
        cfg=SimpleNamespace(train=SimpleNamespace(keep_last=1), prune=SimpleNamespace(
            bounded_pack="signed.pt" if mixed_evaluators else None,
        )), removed_since_defrost=0,
    )
    saved_hints = []
    save = hooks.checkpoint.save

    def observe_save(*args, **kwargs):
        saved_hints.append(kwargs["cache_for_next_branch"])
        return save(*args, **kwargs)

    monkeypatch.setattr(hooks.checkpoint, "save", observe_save)
    monkeypatch.setattr(hooks, "evaluate", lambda *_: {**results[state.step], "top5": 0.96})
    monkeypatch.setattr(hooks, "evaluate_deterministic_holdout", hooks.evaluate)
    monkeypatch.setattr(hooks, "density", lambda _: {"compression": 1.1})
    logger = Logger(tmp_path, tensorboard=False)
    gate = RecoveryGate(500, 0.69, 0.835, max_steps=1250, stop_infeasible=stop_infeasible)
    evaluate = hooks.eval_hook(logger, {"holdout": list}, tmp_path, recovery=gate, start=start, every=250,
                               deterministic_holdout_start=start + terminal_steps - 500 if mixed_evaluators else None)
    try:
        for step in results:
            state.step = step
            evaluate(state, track=step != start)
            assert state.stop == (step == start + terminal_steps)
    finally:
        logger.close()
    endpoint = tmp_path / "ckpt" / f"step_{start + terminal_steps:08d}"
    meta = json.loads((endpoint / "meta.json").read_text())
    assert meta["tracker"][RECOVERY_DECISION]["status"] == status
    if stop_infeasible:
        assert meta["tracker"][RECOVERY_DECISION]["infeasible_step"] == start + terminal_steps
    assert len(list(endpoint.parent.glob("step_*"))) == 1
    assert saved_hints == [mixed_evaluators]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_campaign")


def test_dynamic_training_recovers_the_same_scheduled_trajectory_after_interruption(
    tmp_path, monkeypatch, runner,
):
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    run = tmp_path / "cut_ext"
    source = tmp_path / "parent"
    start = 170750
    first = start + 1000
    end = start + 1250
    gate = RecoveryGate(500, 0.69, 0.835, max_steps=1250)
    options = {
        "lr": 1e-5,
        "recovery_schedule": {"decay_steps": 1000, "min_lr_ratio": 0.5},
        "recovery_min_steps": 500,
        "recovery_max_steps": 1250,
        "recovery_max_loss": 0.69,
        "recovery_min_top1": 0.835,
        "max_recovery_loss": 0.72,
    }
    config = {
        "run": run.name, "device": "cuda:0", "init": {"ckpt": str(source)},
        "prune": {"enabled": False}, "defrost": {"enabled": False},
        "optim": {"lr": 1e-5, "schedule": "linear_recovery", "recovery_start_step": start,
                  "recovery_decay_steps": 1000, "min_lr_ratio": 0.5},
        "train": {"steps": 1250, "eval_every": 250, "ckpt_every": 1250, "keep_last": 1,
                  "max_holdout_loss": 0.72, "min_holdout_top1": 0.82,
                  "recovery": {"min_steps": 500, "max_loss": 0.69, "min_top1": 0.835,
                               "max_steps": 1250}},
    }
    launches = []

    def write_checkpoint(step, results, tracker):
        run.mkdir(exist_ok=True)
        (run / "config.json").write_text(json.dumps(config))
        (run / "metrics.jsonl").write_text("".join(
            json.dumps({"kind": "holdout", "step": s, **row}) + "\n" for s, row in results.items()
        ))
        checkpoint = run / "ckpt" / f"step_{step:08d}"
        checkpoint.mkdir(parents=True)
        for part in ("model", "optimizer", "scheduler", "collector", "halt"):
            (checkpoint / f"{part}.pt").touch()
        (checkpoint / "meta.json").write_text(json.dumps({"step": step, "tracker": tracker}))
        (run / "ckpt" / "latest").write_text(checkpoint.name)

    def launch(script, *args):
        launches.append(args)
        assert f"optim.recovery_start_step={start}" in args
        assert "optim.recovery_decay_steps=1000" in args
        assert "prune.enabled=False" in args and "defrost.enabled=False" in args
        assert "init.damage=null" in args
        if len(launches) == 1:
            assert "--resume" not in args
            results = curve([0.710, 0.708, 0.700, 0.693, 0.687], start=start)
            assert gate.decision(results, start, first, every=250)["status"] == "continue"
            write_checkpoint(first, results, {})
            raise InterruptedError("interruption after continuing from +1000")
        assert args[args.index("--resume") + 1] == "latest"
        results = curve([0.710, 0.708, 0.700, 0.693, 0.687, 0.68], start=start)
        write_checkpoint(end, results, {RECOVERY_DECISION: gate.decision(results, start, end, every=250),
                                       COMPLETE_STEP: end})

    monkeypatch.setattr(runner, "run_script", launch)
    with pytest.raises(InterruptedError, match="after continuing"):
        runner.ensure_training(run.name, source, None, end, 1250, **options)
    endpoint = runner.ensure_training(run.name, source, None, end, 1250, **options)
    assert endpoint.name == f"step_{end:08d}"

    def exhausted():
        raise RuntimeError("cannot reserve any weekly allocation")

    assert runner.ensure_training(run.name, source, None, end, 1250, before_launch=exhausted, **options) == endpoint
    assert len(launches) == 2


def test_duration_tiers_use_previous_acceptances_and_current_retries(tmp_path, runner):
    fast = importlib.import_module("fast_pruning")
    values = {"dynamic_recovery": {"max_steps": 1750}, "max_loss": 0.69, "min_top1": 0.835}
    source = tmp_path / "parent"

    def plan(cycle, attempt, budget):
        work = tmp_path / f"cycle_{cycle:03d}/attempt_{attempt}"
        work.mkdir(parents=True, exist_ok=True)
        return fast.recovery_horizon(tmp_path, work, {"cycle": cycle - 1}, source, 170000, values, attempt, budget)

    def result(cycle, attempt, record, status, steps, accepted):
        work = tmp_path / f"cycle_{cycle:03d}"
        path = work / "accepted.json" if accepted else work / f"attempt_{attempt}/result.json"
        fast.record(path, {
            "budget": record["budget"], "reason": f"extension_{status}",
            "recovery_horizon": {**record, "status": status, "steps": steps, "censored": status == "ceiling"},
        })

    initial = plan(1, 0, 0.005)
    assert initial["planned_steps"] == 1250 and initial["plan_reason"] == "initial_ceiling"
    result(1, 0, initial, "passed", 1250, True)
    retry = plan(2, 0, 0.005)
    assert retry["planned_steps"] == 1250
    result(2, 0, retry, "ceiling", 1250, False)
    raised = plan(2, 1, 0.0025)
    assert raised["planned_steps"] == 1500 and raised["plan_reason"] == "two_late_or_censored_recoveries"
    assert plan(2, 1, 0.0025) == raised
    with pytest.raises(RuntimeError, match="Recovery plan inputs differ"):
        plan(2, 1, 0.003)
    result(2, 1, raised, "passed", 750, True)
    retained = plan(3, 0, 0.0025)
    assert retained["planned_steps"] == 1500 and retained["plan_reason"] == "retained_ceiling"
    result(3, 0, retained, "passed", 750, True)
    reduced = plan(4, 0, 0.0025)
    assert reduced["planned_steps"] == 1250 and reduced["plan_reason"] == "two_early_recoveries"


def test_campaign_resumes_publication_without_training_the_accepted_attempt_again(tmp_path, monkeypatch, runner):
    fast = importlib.import_module("fast_pruning")
    root = tmp_path / "campaign"
    root.mkdir()
    source = tmp_path / "parent"
    source.mkdir()
    (source / "meta.json").write_text('{"step": 170000}')
    fast.record(root / "settings.json", {
        "mode": "moving", "adaptive_recovery": True, "budget": 0.005, "max_loss": 0.69,
        "min_top1": 0.835, "dynamic_recovery": {"max_steps": 1750},
    })
    launched = []
    monkeypatch.setattr(fast, "RUNS", root)
    monkeypatch.setattr(fast, "check_resources", lambda _: None)

    def train(name, out, parent, selection, start, steps, **options):
        launched.append((name, parent, steps))
        assert selection is None
        run = out / name
        terminal = {}
        if name.endswith("_ext"):
            assert steps == options["recovery_max_steps"] == 1250
            offset = 1000
            rows = curve([0.696] * 5, start=start)
            gate = RecoveryGate(500, 0.69, 0.835, max_steps=1250)
            terminal = {RECOVERY_DECISION: gate.decision(rows, start, start + offset, every=250)}
        else:
            passes = name.endswith("_a1")
            offset = 1750 if passes else 2000
            rows = curve([0.68 if passes else 0.696] * 3, start=start + offset - 500)
        end = start + offset
        checkpoint = run / "ckpt" / f"step_{end:08d}"
        checkpoint.mkdir(parents=True)
        for part in ("model", "optimizer", "scheduler", "collector", "halt"):
            (checkpoint / f"{part}.pt").touch()
        (checkpoint / "meta.json").write_text(json.dumps({"step": end, "tracker": terminal}))
        metrics = [{"kind": "holdout", "step": s, **row} for s, row in rows.items()]
        metrics.append({"kind": "sparsity", "step": end, "compression": 1.1})
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, metrics)))
        return checkpoint

    monkeypatch.setattr(fast, "train", train)
    record = fast.record
    cursor = root / "accepted.json"

    def interrupt(path, value):
        if path == cursor:
            raise InterruptedError("before accepted cursor commit")
        record(path, value)

    monkeypatch.setattr(fast, "record", interrupt)
    with pytest.raises(InterruptedError, match="before accepted cursor commit"):
        fast.campaign(source, root, 1)
    assert [name for name, _, _ in launched] == ["fast_c001_a0", "fast_c001_a0_ext", "fast_c001_a1"]
    rejected = json.loads((root / "cycle_001/attempt_0/result.json").read_text())
    assert rejected["reason"] == "extension_plateau"
    assert rejected["recovery_horizon"]["steps"] == 1000
    assert not cursor.exists()

    monkeypatch.setattr(fast, "record", record)
    fast.campaign(source, root, 1)
    accepted = json.loads(cursor.read_text())
    assert accepted["checkpoint"] == str(root / "fast_c001_a1/ckpt/step_00171750")
    assert accepted["recovery_horizon"]["plan_reason"] == "retained_ceiling"
    assert len(launched) == 3


def test_window_trial_config_and_decision_are_validated_on_resume(tmp_path, monkeypatch, runner):
    from sparsify.train.config import load, to_dict

    monkeypatch.setattr(runner, "RUNS", tmp_path)
    run = tmp_path / "window_trial"
    source = tmp_path / "parent"
    start = 170000
    results = curve(
        [0.696885, 0.697018, 0.689528, 0.691251, 0.690709, 0.686516],
        [0.8345, 0.8369, 0.8405, 0.8398, 0.8402, 0.8383],
        start=start,
    )
    first = start + 1000
    end = start + 1250
    options = {
        "recovery_min_steps": 500,
        "recovery_max_loss": 0.69,
        "recovery_min_top1": 0.835,
        "recovery_max_steps": 1250,
    }
    expected_recovery = {"min_steps": 500, "max_loss": 0.69, "min_top1": 0.835, "max_steps": 1250}
    legacy_gate = RecoveryGate(**expected_recovery)
    legacy_terminal = legacy_gate.decision(results, start, first, every=250)
    assert legacy_terminal["status"] == "trend_stop"
    launches = []

    def checkpoint_meta(step):
        return run / "ckpt" / f"step_{step:08d}" / "meta.json"

    def launch(script, *args):
        launches.append(args)
        overrides = list(args[args.index("--set") + 1:]) + [f"init.ckpt={source}"]
        config = to_dict(load(args[args.index("--config") + 1], overrides))
        assert config["train"]["recovery"] == {**expected_recovery, "window_trial": True}
        gate = RecoveryGate(**config["train"]["recovery"])
        if len(launches) == 1:
            assert "--resume" not in args
            step = first
            tracker = {}
        else:
            assert args[args.index("--resume") + 1] == "latest"
            step = end
            tracker = {COMPLETE_STEP: step, RECOVERY_DECISION: gate.decision(results, start, step, every=250)}
        meta = checkpoint_meta(step)
        meta.parent.mkdir(parents=True)
        for part in ("model", "optimizer", "scheduler", "collector", "halt"):
            (meta.parent / f"{part}.pt").touch()
        meta.write_text(json.dumps({"step": step, "tracker": tracker}))
        (run / "ckpt" / "latest").write_text(meta.parent.name)
        (run / "config.json").write_text(json.dumps(config))
        (run / "metrics.jsonl").write_text("".join(
            json.dumps({"kind": "holdout", "step": at, **row}) + "\n"
            for at, row in results.items() if at <= step
        ))
        if step == first:
            raise InterruptedError("during the window trial")

    monkeypatch.setattr(runner, "run_script", launch)
    args = (run.name, source, None, end, 1250)
    with pytest.raises(InterruptedError, match="during the window trial"):
        runner.ensure_training(*args, recovery_window_trial=True, **options)

    with pytest.raises(RuntimeError, match="Training inputs differ for train.recovery"):
        runner.ensure_training(*args, **options)
    saved = checkpoint_meta(first)
    original = saved.read_text()
    saved.write_text(json.dumps({"step": first, "tracker": {RECOVERY_DECISION: legacy_terminal}}))
    with pytest.raises(RuntimeError, match="Dynamic recovery decision differs"):
        runner.ensure_training(*args, recovery_window_trial=True, **options)
    saved.write_text(original)

    endpoint = runner.ensure_training(*args, recovery_window_trial=True, **options)
    assert endpoint == checkpoint_meta(end).parent
    assert runner.ensure_training(*args, recovery_window_trial=True, **options) == endpoint
    assert len(launches) == 2


@pytest.mark.parametrize("dynamic,change_mask", [(False, False), (True, True)])
def test_window_trial_requires_a_dynamic_fixed_mask_extension(tmp_path, monkeypatch, runner, dynamic, change_mask):
    monkeypatch.setattr(runner, "RUNS", tmp_path)
    selection = tmp_path / "selection.json" if change_mask else None
    with pytest.raises(ValueError, match="fixed-mask extension"):
        runner.ensure_training(
            "trial", tmp_path / "parent", selection, 171250, 1250,
            recovery_min_steps=500, recovery_max_loss=0.69, recovery_min_top1=0.835,
            recovery_max_steps=1250 if dynamic else None, recovery_window_trial=True,
        )
