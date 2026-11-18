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
