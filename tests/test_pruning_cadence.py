import errno
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pruning_cadence as cadence
import pruning_exchange as matched
import pruning_week as week
from pruning_cadence import (
    CONFIG,
    branch_overrides,
    compare,
    next_experiment,
    reuse_control,
)
from pruning_week import select_endpoint

from sparsify.train import checkpoint
from sparsify.train.config import load, to_dict


def test_unattended_campaign_continues_with_verified_plans_without_repeating_a_stop(tmp_path, monkeypatch):
    source = tmp_path / "initial"
    cursor = {"cycle": 379, "checkpoint": "accepted"}
    week.record(tmp_path / "accepted.json", cursor)
    config = {"bounded_pruning": True, "mode": "moving"}
    compute = week.ComputeBudget(tmp_path / "compute.json", 100, deadline=12345)
    outcomes = iter(("fixed cap underfilled", "paired recovery needed", "paired recovery needed"))
    admissions = []

    def run(start, root, cycles, *, compute, attempt_seconds):
        assert (start, root, cycles, compute.deadline, attempt_seconds) == (source, tmp_path, 1000, 12345, 3600)
        week.record(root / "status.json", {"state": "quality_stop", "reason": next(outcomes)})
        return 20

    def admit(root, settings, accepted, reason, deadline):
        assert (root, settings, accepted, deadline) == (tmp_path, config, cursor, 12345)
        admissions.append(reason)
        return True

    monkeypatch.setattr(week, "run_campaign", run)
    monkeypatch.setattr(week, "request_post_stop_split", admit)
    result = week.run_weekly_campaign(source, tmp_path, compute, mode="moving", recovery_config=config)
    assert result == 20 and admissions == ["fixed cap underfilled", "paired recovery needed"]
    with pytest.raises(StopIteration):
        next(outcomes)


@pytest.mark.parametrize(
    ("losses", "expected"),
    [
        ((0.682, 0.684, 0.687), (True, True)),
        ((0.682, 0.686, 0.687), (True, False)),
        ((0.687, 0.692, 0.693), (False, False)),
    ],
)
def test_cadence_requires_both_holdout_gates(losses, expected):
    steps = (190500, 190750, 191000)
    control = {
        step: {"loss": loss, "top1": 0.839}
        for step, loss in zip(steps, (0.679, 0.680, 0.683), strict=True)
    }
    cut = {
        step: {"loss": loss, "top1": 0.8351}
        for step, loss in zip(steps, losses, strict=True)
    }
    result = compare(cut, control, 191000)
    assert (result["absolute"], result["paired"]) == expected
    assert result["passed"] == all(expected)
    del cut[190750]
    assert compare(cut, control, 191000) == {"complete": False, "passed": False}


def test_matched_runner_requires_the_equal_count_intervention(tmp_path):
    start = 189000
    count = 3_322_557
    holdout = {
        start + offset: {
            "kind": "holdout",
            "step": start + offset,
            "loss": 0.68,
            "top1": 0.84,
        }
        for offset in (1500, 1750, 2000)
    }
    log = tmp_path / "metrics.jsonl"
    log.write_text("".join(json.dumps(row) + "\n" for row in holdout.values()))

    assert not matched.evaluate(
        tmp_path, start, holdout, holdout, count, exchange_expected=False
    )["passed"]
    with log.open("a") as file:
        file.write(
            json.dumps(
                {
                    "kind": "damage",
                    "method": "scheduled_selection",
                    "step": start,
                    "n": count,
                }
            )
            + "\n"
        )
    assert matched.evaluate(
        tmp_path, start, holdout, holdout, count, exchange_expected=False
    )["passed"]
    assert not matched.evaluate(
        tmp_path, start, holdout, holdout, count, exchange_expected=True
    )["passed"]


def test_week_launch_requires_the_observed_gate_and_remaining_time_rate():
    endpoint = {"compression": 1.12, "accepted_weights_per_hour": 2_500_000}
    window = {"passed": True}
    result = {
        "selection_info": {},
        "once": {"recovery": {"2000": window}, "endpoints": {"2000": endpoint}},
    }
    assert select_endpoint(result, 7200) == endpoint
    assert select_endpoint(result, 144 * 3600) is None
    assert select_endpoint(result, 144 * 3600, resume=True) == endpoint
    moving = endpoint | {"passed": True}
    assert select_endpoint(moving, 144 * 3600, mode="moving", resume=True) == moving
    assert select_endpoint(moving, 144 * 3600, mode="moving") is None
    window["passed"] = False
    assert select_endpoint(result, 7200) is None


@pytest.mark.parametrize(
    ("state", "code"),
    [
        ("quality_stop", 20),
        ("compute_limit", 0),
        ("cycle_limit", 0),
        ("input_error", 21),
        ("unexpected", 21),
    ],
)
def test_week_resume_only_honours_durable_stop(tmp_path, monkeypatch, state, code):
    for name in ("accepted", "compute", "settings"):
        (tmp_path / f"{name}.json").write_text("{}")
    (tmp_path / "status.json").write_text(json.dumps({"state": state}))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "week",
            "--resume-only",
            "--out",
            str(tmp_path),
            "--mode",
            "moving",
            "--comparison",
            str(tmp_path / "unused"),
        ],
    )
    assert week.main() == code


def test_week_resume_only_requires_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "week",
            "--resume-only",
            "--out",
            str(tmp_path),
            "--comparison",
            str(tmp_path / "unused"),
        ],
    )
    assert week.main() == 21
    assert not (tmp_path / "compute.json").exists()


def test_week_rejects_ambiguous_calendar_cutoff(tmp_path, monkeypatch):
    (tmp_path / "settings.json").write_text('{"run_until":"2026-12-03T00:00:00"}')
    monkeypatch.setattr(sys, "argv", ["week", "--out", str(tmp_path), "--comparison", str(tmp_path / "unused")])
    assert week.main() == 21
    assert not (tmp_path / "compute.json").exists()


@pytest.mark.parametrize("resume_only", [False, True, "requested_control_extension", "rejected_pair", "legacy_control", "deadline",
                                         "verified_pending_acceptance"])
def test_week_resume_keeps_later_cursor_and_does_not_reapply_initial_rate_gate(
    tmp_path, monkeypatch, resume_only
):
    def endpoint(run, step):
        path = run / "ckpt" / f"step_{step:08d}"
        path.mkdir(parents=True)
        (path / "meta.json").write_text(json.dumps({"step": step}))
        for name in ("model", "optimizer", "scheduler", "collector", "halt"):
            (path / f"{name}.pt").touch()
        return path

    root = tmp_path / "production"
    initial = endpoint(tmp_path / "qualified", 198000)
    latest = endpoint(root / "cycle_run", 210000)
    qualification = tmp_path / "comparison.json"
    qualification.write_text(
        json.dumps(
            {
                "passed": True,
                "checkpoint": str(initial),
                "budget_pos": 0.0045,
                "compression": 1.11,
                "accepted_weights_per_hour": 2.33e6,
            }
        )
    )
    cursor = {
        "initial": str(initial),
        "checkpoint": str(latest),
        "step": 210000,
        "cycle": 6,
    }
    (root / "accepted.json").write_text(json.dumps(cursor))
    (root / "settings.json").write_text('{"mode":"moving"}')
    (root / "compute.json").write_text('{"occupied_seconds": 518400}')
    (root / "status.json").write_text('{"state":"running"}')
    if resume_only == "legacy_control":
        (root / "settings.json").write_text('{"mode":"moving","bounded_pruning":true}')
        (root / "status.json").write_text(json.dumps({"state": "input_error", "reason": "Shared control changed the parent mask"}))
        monkeypatch.setattr(week, "verified_legacy_control_stop", lambda path, state: (path, state) == (root, cursor))
    if resume_only == "deadline":
        (root / "settings.json").write_text('{"mode":"moving","run_until":"2026-12-03T00:00:00+03:00"}')
        (root / "status.json").write_text('{"state":"compute_limit"}')
        monkeypatch.setattr(week.time, "time", lambda: 1795500000)
        monkeypatch.setattr("pruning_compute.time", lambda: 1795500000)
    if resume_only == "requested_control_extension":
        (root / "status.json").write_text(json.dumps({
            "state": "quality_stop", "reason": "Unchanged-mask control failed its density or quality check",
        }))
        work = root / "cycle_007"
        work.mkdir()
        base = endpoint(root / "control", 212000)
        (work / "control.json").write_text(json.dumps({
            "source": str(latest), "checkpoint": str(base), "same_density": True, "passed": False,
        }))
        (work / "control_extension_request.json").write_text(json.dumps({
            "source": str(latest), "control_checkpoint": str(base), "max_steps": 1250,
        }))
    if resume_only == "rejected_pair":
        (root / "status.json").write_text(json.dumps({
            "state": "quality_stop", "reason": "The reanchored cut missed the three paired control checks",
        }))
        (root / "settings.json").write_text(json.dumps({
            "mode": "moving", "adaptive_recovery": True, "dynamic_recovery": {"max_steps": 1250},
            "extension_lr": 7.5e-6, "unattended_quality_recovery": True,
        }))
        work = root / "cycle_007"
        work.mkdir()
        (work / "control.json").write_text(json.dumps({"source": str(latest), "same_density": True}))
        (work / "reanchor.json").write_text(json.dumps({
            "passed": False, "reference": "cut_paired", "cut_run": "cut", "step": 214000,
        }))
    if resume_only == "verified_pending_acceptance":
        (root / "settings.json").write_text('{"mode":"moving","bounded_pruning":true}')
        (root / "status.json").write_text(json.dumps({
            "state": "quality_stop", "reason": "Bounded pruning has no qualified branch",
        }))
        work = root / "cycle_007"
        work.mkdir()
        step = 212750
        candidate = endpoint(root / "pending_run", step)
        holdouts = [{"kind": "holdout", "step": tick, "loss": .62, "top1": .839}
                    for tick in (step - 500, step - 250, step)]
        (candidate.parents[1] / "metrics.jsonl").write_text("\n".join(json.dumps(row) for row in (
            *holdouts, {"kind": "sparsity", "step": step, "compression": 2.4},
        )))
        pending_path = work / "accepted.json"
        pending = {**cursor, "cycle": 7, "checkpoint": str(candidate), "previous_checkpoint": str(latest),
                   "step": step, "compression": 2.4, "holdout": holdouts[-1],
                   "recovery_horizon": {"checkpoint": str(candidate), "status": "paired_fixed_tail",
                                        "recipe": {"max_loss": .69, "min_top1": .835}}}
        pending_path.write_text(json.dumps(pending))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pruning_week.py",
            "--comparison",
            str(qualification),
            "--out",
            str(root),
            "--mode",
            "moving",
            *(["--resume-only"] if resume_only else ["--first-compute-at", "0"]),
        ],
    )

    def launch(source, destination, cycles, *, compute, attempt_seconds):
        assert (source, destination, cycles, attempt_seconds) == (
            initial,
            root,
            1000,
            3600,
        )
        assert compute.path == root / "compute.json"
        if resume_only == "deadline":
            assert compute.deadline == 1796245200
            with compute:
                assert compute.remaining_seconds == 745200
                assert compute.occupied_seconds >= 518400
        assert json.loads((root / "accepted.json").read_text()) == cursor
        return 0

    monkeypatch.setattr(week, "run_campaign", launch)
    if resume_only == "verified_pending_acceptance":
        read_text = Path.read_text
        status_before = (root / "status.json").read_bytes()

        def transient_checkpoint_read(path, *args, **kwargs):
            if path == candidate / "meta.json":
                raise OSError(errno.ENODATA, "Windows checkpoint metadata temporarily unavailable", str(path))
            return read_text(path, *args, **kwargs)

        with monkeypatch.context() as transient:
            transient.setattr(Path, "read_text", transient_checkpoint_read)
            for _ in range(2):
                assert week.main() == os.EX_TEMPFAIL
                assert json.loads((root / "accepted.json").read_text()) == cursor
                assert json.loads(pending_path.read_text()) == pending
                assert (root / "status.json").read_bytes() == status_before
    assert week.main() == 0
    if resume_only == "legacy_control":
        monkeypatch.setattr(week, "verified_legacy_control_stop", lambda *_: False)
        assert week.main() == 21
        monkeypatch.setattr(week, "verified_legacy_control_stop", lambda *_: True)
        (root / "status.json").write_text(json.dumps({"state": "input_error", "reason": "Shared control changed pruning-mask positions"}))
        assert week.main() == 21
    if resume_only == "requested_control_extension":
        request_path = work / "control_extension_request.json"
        valid = request_path.read_text()
        request_path.write_text("{")
        assert week.main() == 20
        request_path.write_text(json.dumps(json.loads(valid) | {"source": str(initial)}))
        assert week.main() == 20
        request_path.write_text(valid)
        (work / "control_extension.json").write_text('{"passed":false}')
        assert week.main() == 20
    if resume_only == "verified_pending_acceptance":
        pending_path.write_text(json.dumps({**pending, "previous_checkpoint": str(initial)}))
        assert week.main() == 21
        pending_path.unlink()
        assert week.main() == 20


def test_next_experiment_uses_comparable_passing_window():
    rate = "accepted_weights_per_hour_including_2488s_gradient"
    result = {
        "control": {"2000": {"passed": False}, "3000": {"passed": False}},
        "staged": {"endpoints": {"2000": {rate: 3e6}, "3000": {rate: 2e6}}},
        "once": {"endpoints": {"3000": {rate: None}}},
    }
    assert next_experiment(result) == "retune_control"
    result["control"]["3000"]["passed"] = True
    assert next_experiment(result) == "repeat_staged_from_accepted_checkpoint"
    result["once"]["endpoints"]["3000"][rate] = 2.1e6
    assert next_experiment(result) == "repeat_once_from_accepted_checkpoint"
    result["staged"]["endpoints"]["3000"][rate] = None
    result["once"]["endpoints"]["3000"][rate] = None
    assert next_experiment(result) == "screen_weight_outliers"


def test_reuse_only_accepts_a_matched_complete_control(tmp_path):
    source = tmp_path / "parent"
    control = tmp_path / "control"
    control.mkdir()
    config = to_dict(
        load(CONFIG, branch_overrides(control.name) + [f"init.ckpt={source}"])
    )
    cfg = control / "config.json"
    cfg.write_text(json.dumps(config))
    rows = [
        {"step": step, "kind": "holdout", "top1": 0.84, "loss": 0.68}
        for step in (190500, 190750, 191000, 191500, 191750, 192000)
    ]
    (control / "metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    for step in (191000, 192000):
        checkpoint = control / "ckpt" / f"step_{step:08d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "meta.json").write_text(json.dumps({"step": step}))
        for name in ("model", "optimizer", "scheduler", "collector", "halt"):
            (checkpoint / f"{name}.pt").touch()

    assert reuse_control(control, source, 189000) == {row["step"]: row for row in rows}
    config["optim"]["lr"] *= 2
    cfg.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="different inputs"):
        reuse_control(control, source, 189000)


def test_resume_keeps_first_evaluation_endpoint_through_final_rotation(
    tmp_path, monkeypatch
):
    source = tmp_path / "parent"
    name = "cadence_once"
    run = tmp_path / name
    ckpts = run / "ckpt"
    ckpts.mkdir(parents=True)
    settings = to_dict(load(CONFIG, branch_overrides(name) + [f"init.ckpt={source}"]))
    (run / "config.json").write_text(json.dumps(settings))
    log = run / "metrics.jsonl"
    log.write_text(json.dumps({"kind": "holdout", "step": 191000}) + "\n")

    def save(step):
        path = ckpts / f"step_{step:08d}"
        path.mkdir()
        (path / "meta.json").write_text(json.dumps({"step": step}))
        for component in ("model", "optimizer", "scheduler", "collector", "halt"):
            (path / f"{component}.pt").touch()
        (ckpts / "latest").write_text(path.name)
        return path

    first = save(191000)
    original_inode = (first / "model.pt").stat().st_ino
    save(191997)

    def train(script, *args):
        assert args[args.index("--resume") + 1] == "latest"
        save(192000)
        checkpoint._rotate(ckpts, keep_last=2)

    monkeypatch.setattr(cadence, "run_link", lambda *_: run)
    monkeypatch.setattr(cadence, "run_script", train)
    monkeypatch.setattr(cadence, "check_resources", lambda *_: None)

    assert cadence.train_branch(tmp_path, name, source, 189000) == "finished"
    assert not first.exists()
    kept = cadence.evaluation_checkpoint(run, 191000)
    assert (kept / "model.pt").stat().st_ino == original_inode
    assert cadence.evaluation_checkpoint(run, 192000).name == "step_00192000"
