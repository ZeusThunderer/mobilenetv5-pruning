"""A stopped reanchor can extend its fixed-mask control only by explicit request."""

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def reanchor_case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    fast = importlib.import_module("fast_pruning")
    root = tmp_path / "campaign"
    work = root / "cycle_050"
    work.mkdir(parents=True)
    source = tmp_path / "step_00309750"
    source.mkdir()
    state = {
        "initial": str(source),
        "checkpoint": str(source),
        "cycle": 49,
        "step": 309750,
        "budget": 0.004,
        "compression": 2.5,
    }
    values = {
        "mode": "moving",
        "budget": 0.004,
        "max_loss": 0.69,
        "min_top1": 0.835,
        "adaptive_recovery": True,
        "dynamic_recovery": {"max_steps": 1500},
        "training_lr": 1.5e-5,
        "extension_lr": 7.5e-6,
    }
    name = "fast_c050_reanchor"
    cursor = root / "accepted.json"
    fast.record(cursor, state)
    fast.record(root / "settings.json", values)
    fast.record(work / "settings.json", values)
    for attempt, budget in enumerate((0.004, 0.002, 0.001)):
        attempt_work = work / f"attempt_{attempt}"
        attempt_work.mkdir()
        fast.record(
            attempt_work / "result.json",
            {"budget": budget, "reason": "base_safety_stop"},
        )
    return fast, root, work, source, name, state, values


def simulate_training(case, monkeypatch, *, failure=None):
    fast, root, _, source, name, _, _ = case
    monkeypatch.setattr(fast, "RUNS", root)
    monkeypatch.setattr(fast, "check_resources", lambda _: None)
    launches = []

    def ensure_training(label, parent, selection, planned_end, steps, **options):
        run = root / label
        start = planned_end - steps
        end, losses, ratio = planned_end, (0.684, 0.684, 0.684), 2.5
        if label == name + "_control":
            assert parent == source and selection is None
            losses = (0.694, 0.695, 0.694)
            if failure == "base_density":
                ratio = 2.50001
            elif failure == "base_safety":
                raise RuntimeError("safety stop recorded")
        elif label == name + "_control_ext":
            assert parent == root / (name + "_control") / "ckpt/step_00311750"
            assert start == 311750 and steps == 1250 and selection is None
            assert options == {
                "lr": 7.5e-6,
                "max_recovery_loss": 0.72,
                "recovery_max_steps": 1250,
                "recovery_min_steps": 500,
                "recovery_max_loss": 0.69,
                "recovery_min_top1": 0.835,
                "before_launch": options["before_launch"],
            }
            end = 312500
            if failure == "extension_density":
                ratio = 2.50001
            elif failure == "extension_window":
                end, losses = 313000, (0.701, 0.681, 0.681)
        else:
            assert parent == root / (name + "_control_ext") / "ckpt/step_00312500"
            assert start == 312500 and selection is None
            if label == name:
                ratio = 2.52
            elif failure == "paired":
                losses = (0.674, 0.674, 0.674)
        checkpoint = run / "ckpt" / f"step_{end:08d}"
        if checkpoint.is_dir():
            if failure == "extension_safety" and label == name + "_control_ext":
                raise RuntimeError("safety stop recorded")
            return checkpoint
        if "before_launch" in options:
            options["before_launch"]()
        launches.append(label)
        checkpoint.mkdir(parents=True)
        fast.record(checkpoint / "meta.json", {"step": end})
        for component in ("model", "optimizer", "scheduler", "collector", "halt"):
            (checkpoint / f"{component}.pt").touch()
        fast.record(
            run / "config.json",
            {
                "init": {"ckpt": str(parent), "selection": None},
                "prune": {"enabled": failure == "base_provenance"},
                "defrost": {"enabled": False},
            },
        )
        rows = [
            {"kind": "holdout", "step": step, "loss": loss, "top1": 0.84}
            for step, loss in zip(range(end - 500, end + 1, 250), losses, strict=True)
        ]
        rows.append({"kind": "sparsity", "step": end, "compression": ratio})
        if failure == "extension_safety" and label == name + "_control_ext":
            rows.append(
                {"kind": "safety_stop", "step": end, "loss": 0.73, "top1": 0.84}
            )
        (run / "metrics.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        if rows[-1]["kind"] == "safety_stop":
            raise RuntimeError("safety stop recorded")
        return checkpoint

    def run_link(label, _):
        run = root / label
        run.mkdir(exist_ok=True)
        return run

    monkeypatch.setattr(fast, "run_link", run_link)
    monkeypatch.setattr(fast, "ensure_training", ensure_training)
    return launches


def request_extension(case, **changes):
    fast, root, work, source, name, _, _ = case
    fast.record(
        work / "control_extension_request.json",
        {
            "source": str(source),
            "control_checkpoint": str(
                root / (name + "_control") / "ckpt/step_00311750"
            ),
            "max_steps": 1250,
            **changes,
        },
    )


def test_passing_control_extension_replays_without_relaunch_and_anchors_paired_cut(
    reanchor_case,
    monkeypatch,
):
    fast, root, work, source, name, state, _ = reanchor_case
    launches = simulate_training(reanchor_case, monkeypatch)
    assert fast.run_campaign(source, root, 50) == 20
    base_failure = json.loads((work / "control.json").read_text())
    assert base_failure["same_density"] and not base_failure["passed"]
    assert json.loads((root / "accepted.json").read_text()) == state

    request_extension(reanchor_case)
    write_record = fast.record

    def interrupt_before_paired_cut(path, value):
        if path == work / "attempt_3/recovery_plan.json":
            raise InterruptedError("after publishing control extension")
        write_record(path, value)

    with monkeypatch.context() as context:
        context.setattr(fast, "record", interrupt_before_paired_cut)
        with pytest.raises(InterruptedError):
            fast.run_campaign(source, root, 50)
    assert launches == [name + "_control", name + "_control_ext"]

    def interrupt_before_cursor(path, value):
        if path == root / "accepted.json":
            raise InterruptedError("before publishing accepted cursor")
        write_record(path, value)

    with monkeypatch.context() as context:
        context.setattr(fast, "record", interrupt_before_cursor)
        with pytest.raises(InterruptedError):
            fast.run_campaign(source, root, 50)
    assert json.loads((root / "accepted.json").read_text()) == state
    assert fast.run_campaign(source, root, 50) == 0
    assert launches == [
        name + "_control",
        name + "_control_ext",
        name,
        name + "_paired",
    ]
    assert json.loads((work / "control.json").read_text()) == base_failure
    extension = json.loads((work / "control_extension.json").read_text())
    assert extension["same_density"] and extension["passed"]
    assert extension["step"] == 312500
    accepted = json.loads((root / "accepted.json").read_text())
    assert accepted["cycle"] == 50 and accepted["step"] == 314500
    assert accepted["compression"] == 2.52 and accepted["attempt"] == 3


@pytest.mark.parametrize("failure", ["base_density", "base_safety", "base_provenance"])
def test_control_extension_rejects_ineligible_base(reanchor_case, monkeypatch, failure):
    fast, root, work, source, name, state, _ = reanchor_case
    launches = simulate_training(reanchor_case, monkeypatch, failure=failure)
    request_extension(reanchor_case)
    assert fast.run_campaign(source, root, 50) == 20
    assert name + "_control_ext" not in launches
    assert not (work / "control_extension.json").exists()
    assert json.loads((root / "accepted.json").read_text()) == state


@pytest.mark.parametrize(
    "changes",
    [
        {"source": "another accepted checkpoint"},
        {"control_checkpoint": "another base control checkpoint"},
        {"max_steps": 1250.0},
        {"max_steps": 1500},
        {"unused": True},
    ],
)
def test_control_extension_requires_exact_request(reanchor_case, monkeypatch, changes):
    fast, root, work, source, name, state, _ = reanchor_case
    launches = simulate_training(reanchor_case, monkeypatch)
    request_extension(reanchor_case, **changes)
    assert fast.run_campaign(source, root, 50) == 20
    assert launches == [name + "_control"]
    assert not (work / "control_extension.json").exists()
    assert json.loads((root / "accepted.json").read_text()) == state


@pytest.mark.parametrize("setting", ["dynamic_recovery", "extension_lr"])
def test_control_extension_requires_recovery_settings(
    reanchor_case, monkeypatch, setting
):
    fast, root, work, source, name, state, values = reanchor_case
    values.pop(setting)
    fast.record(work / "settings.json", values)
    launches = simulate_training(reanchor_case, monkeypatch)
    request_extension(reanchor_case)
    assert fast.run_campaign(source, root, 50) == 20
    assert launches == [name + "_control"]
    assert not (work / "control_extension.json").exists()
    assert json.loads((root / "accepted.json").read_text()) == state


@pytest.mark.parametrize(
    "failure", ["extension_density", "extension_window", "extension_safety", "paired"]
)
def test_control_extension_keeps_cursor_when_reanchor_fails(
    reanchor_case, monkeypatch, failure
):
    fast, root, work, source, name, state, _ = reanchor_case
    launches = simulate_training(reanchor_case, monkeypatch, failure=failure)
    request_extension(reanchor_case)
    assert fast.run_campaign(source, root, 50) == 20
    extension = json.loads((work / "control_extension.json").read_text())
    if failure == "paired":
        assert (
            extension["passed"]
            and not json.loads((work / "reanchor.json").read_text())["passed"]
        )
    else:
        assert launches == [name + "_control", name + "_control_ext"]
        assert not extension["passed"]
    assert json.loads((root / "accepted.json").read_text()) == state
