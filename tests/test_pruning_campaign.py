"""A failed paired gate must stop the campaign before another cut is selected."""

import argparse
import importlib
import json
from pathlib import Path

import pytest


def test_campaign_stops_before_next_cut_after_failed_gate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    campaign = importlib.import_module("pruning_campaign")
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")
    campaign.RUNS.mkdir()
    monkeypatch.setattr(campaign, "check_resources", lambda _: None)
    cut, control = tmp_path / "source_cut", tmp_path / "source_control"
    for path in (cut, control):
        path.mkdir()
        (path / "meta.json").write_text(json.dumps({"step": 161000}))

    gradients = []
    trained = []

    def gradient(source, work, cycle, per_class):
        gradients.append((source, cycle))
        return work / "fresh.pt"

    def training(name, source, selection, end, steps):
        trained.append((name, source, selection, end, steps))
        return tmp_path / f"{name}.ckpt"

    monkeypatch.setattr(campaign, "ensure_gradient", gradient)
    monkeypatch.setattr(
        campaign, "ensure_selection", lambda *args: tmp_path / "selection.json"
    )
    monkeypatch.setattr(campaign, "ensure_training", training)

    def fail_gate(*_):
        raise RuntimeError("failed gate")

    monkeypatch.setattr(campaign, "check_recovery", fail_gate)
    args = argparse.Namespace(
        cut=cut,
        control=control,
        out=tmp_path / "campaign",
        prefix="test",
        cycles=2,
        steps=2000,
        budget=3e-3,
        max_count=1000000,
        per_class=400,
    )

    with pytest.raises(RuntimeError, match="failed gate"):
        campaign.campaign(args)
    assert gradients == [(cut, 1)]
    assert len(trained) == 2
    assert not (args.out / "cycle_01/passed.json").exists()
    assert not (args.out / "cycle_02").exists()


def test_gradient_coverage_and_source(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    validate = importlib.import_module("pruning_pilot").validate_gradient
    source = tmp_path / "source"
    record = {"ckpt": str(source), "n": 100000}
    validate(source, record, 100000, 100000)
    with pytest.raises(ValueError):
        validate(source, record, 99999, 100000)
    with pytest.raises(ValueError):
        validate(tmp_path / "other", record, 100000, 100000)


def test_live_extension_retry_and_rotation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    live = importlib.import_module("live_pruning")
    root = tmp_path / "campaign"
    monkeypatch.setattr(live, "ROOT", root)
    monkeypatch.setattr(live, "check_resources", lambda _: None)

    def endpoint(run, step):
        path = run / "ckpt" / str(step)
        path.mkdir(parents=True, exist_ok=True)
        (run / "metrics.jsonl").write_text(
            json.dumps({"step": step, "compression": 20})
        )
        return path

    monkeypatch.setattr(live, "FIRST", tmp_path / "first")
    monkeypatch.setattr(live, "CONTROL", tmp_path / "control")
    monkeypatch.setattr(live, "complete_checkpoint", endpoint)
    (tmp_path / "fresh.pt").touch()
    monkeypatch.setattr(live, "ensure_gradient", lambda *args: tmp_path / "fresh.pt")
    monkeypatch.setattr(
        live, "run_script", lambda script, cmd, parent, grad, out, *args: out.touch()
    )
    monkeypatch.setattr(
        live,
        "train",
        lambda name, parent, selection, end, steps: endpoint(root / name, end),
    )
    monkeypatch.setattr(live, "passed", lambda pair, end: "_1_cut" in str(pair[0]))
    live.main()
    state = json.loads((root / "accepted.json").read_text())
    assert all(Path(p).exists() for p in state["pair"])
    assert (tmp_path / "first/ckpt/168000").exists()
    assert not (root / "live01_c001_0_ext_cut/ckpt").exists()
    assert (
        json.loads((root / "live01_c001_1/settings.json").read_text())["budget"]
        == 0.005
    )


def test_live_restart_resumes_retry_with_separate_control(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    live = importlib.import_module("live_pruning")
    root = tmp_path / "campaign"
    root.mkdir()
    monkeypatch.setattr(live, "ROOT", root)
    monkeypatch.setattr(live, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(live, "check_resources", lambda _: None)
    (root / "settings.json").write_text('{"budget": 0.01, "images": 100000}')
    (root / "accepted.json").write_text(
        json.dumps(
            {
                "cycle": 2,
                "step": 170000,
                "pair": [str(tmp_path / "cut"), str(tmp_path / "control")],
            }
        )
    )
    work = root / "live01_c003_1"
    work.mkdir()
    first_attempt = root / "live01_c003_0"
    first_attempt.mkdir()
    (first_attempt / "settings.json").write_text('{"budget": 0.01, "images": 100000}')
    (work / "settings.json").write_text('{"budget": 0.01, "images": 400000}')
    (work / "selection.json").touch()
    (work / "grads").mkdir()
    (work / "grads/fresh.pt").touch()
    monkeypatch.setattr(live, "ensure_gradient", lambda *args: work / "grads/fresh.pt")
    names = []

    def train(name, source, selection, end, steps):
        names.append(name)
        run = root / name
        checkpoint = run / "ckpt" / str(end)
        checkpoint.mkdir(parents=True)
        (run / "metrics.jsonl").write_text(json.dumps({"step": end, "compression": 20}))
        return checkpoint

    monkeypatch.setattr(live, "train", train)
    monkeypatch.setattr(live, "passed", lambda pair, end: True)
    live.main()
    assert names == ["live01_c003_1_cut", "live01_c003_1_control"]
    assert json.loads((root / "accepted.json").read_text())["cycle"] == 3


def test_live_second_retry_reuses_full_gradient(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    live = importlib.import_module("live_pruning")
    root = tmp_path / "campaign"
    root.mkdir()
    monkeypatch.setattr(live, "ROOT", root)
    monkeypatch.setattr(live, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(live, "check_resources", lambda _: None)
    (root / "settings.json").write_text('{"budget": 0.01, "images": 100000}')
    (root / "accepted.json").write_text(
        json.dumps(
            {
                "cycle": 2,
                "step": 170000,
                "pair": [str(tmp_path / "cut"), str(tmp_path / "control")],
            }
        )
    )
    for attempt, images in ((0, 100000), (1, 400000)):
        work = root / f"live01_c003_{attempt}"
        work.mkdir()
        (work / "settings.json").write_text(
            json.dumps({"budget": 0.01, "images": images})
        )
    gradient = root / "live01_c003_1/grads/fresh.pt"
    gradient.parent.mkdir()
    gradient.touch()
    (root / "live01_c003_1/selection.json").touch()
    selections = []
    monkeypatch.setattr(live, "ensure_gradient", lambda *args: gradient)
    monkeypatch.setattr(
        live,
        "run_script",
        lambda script, cmd, source, grad, out, *args: (
            selections.append((str(grad), args)),
            out.touch(),
        ),
    )

    def train(name, source, selection, end, steps):
        run = root / name
        checkpoint = run / "ckpt" / str(end)
        checkpoint.mkdir(parents=True, exist_ok=True)
        (run / "metrics.jsonl").write_text(json.dumps({"step": end, "compression": 20}))
        return checkpoint

    monkeypatch.setattr(live, "train", train)
    monkeypatch.setattr(live, "passed", lambda pair, end: "_2_cut" in str(pair[0]))
    live.main()
    assert len(selections) == 1
    assert selections[0][0] == str(gradient)
    assert (
        json.loads((root / "live01_c003_2/settings.json").read_text())["budget"]
        == 0.005
    )
