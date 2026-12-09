import importlib
from pathlib import Path

import pytest


@pytest.fixture
def publisher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("update_defense_materials")


def test_official_eval_is_frozen_and_reused_on_publisher_retry(publisher, tmp_path, monkeypatch):
    cycle = tmp_path / "c386"
    cycle.mkdir()
    (cycle / "model.pt").write_bytes(b"accepted model")
    cutoff = {"as_of": publisher.DEADLINE, "step": 1031750, "compression": 2.45, "checkpoint": str(cycle)}
    now = [publisher.DEADLINE - 1]
    monkeypatch.setattr(publisher.time, "time", lambda: now[0])
    monkeypatch.setattr(publisher, "measurement", lambda *args: {})
    calls = []

    def run(*cmd):
        data = {"top1": .781, "top5": .92, "loss": .8221, "n": 50000, "step": 1031750,
                "compression": 2.45, "split": "val", "precision": "bf16", "size": 224, "crop_pct": 1.0, "sec": 125.}
        assert "--split" in cmd and cmd[cmd.index("--split") + 1] == "val"
        publisher.record(Path(cmd[cmd.index("--output") + 1]), data)
        calls.append(cmd)

    monkeypatch.setattr(publisher, "run", run)
    with pytest.raises(ValueError, match="cutoff"):
        publisher.evaluate_frozen(tmp_path, cutoff)
    now[0] += 1
    result = publisher.evaluate_frozen(tmp_path, cutoff)
    assert publisher.evaluate_frozen(tmp_path, cutoff) == result
    assert len(calls) == 1
    (cycle / "model.pt").write_bytes(b"different model")
    with pytest.raises(ValueError, match="different checkpoint"):
        publisher.evaluate_frozen(tmp_path, cutoff)


def test_defense_publishes_only_complete_diagnostic_stages(publisher, tmp_path):
    (tmp_path / "event-linearity.csv").write_text("partial")
    gradient = ("gradient-signs.csv", "gradient-cut-overlap.csv")
    for name in gradient:
        (tmp_path / name).write_text("verified")
    publisher.record(tmp_path / "gradient-comparison_complete.json", {"seconds": 900.})
    stages = publisher.completed_diagnostics(tmp_path)
    assert set(stages) == {"gradient-comparison"}
    assert stages["gradient-comparison"]["seconds"] == 900.
    assert set(stages["gradient-comparison"]["files"]) == set(gradient)
    publisher.record(tmp_path / "event-linearity_complete.json", {"seconds": 500.})
    with pytest.raises(ValueError, match="event-linearity"):
        publisher.completed_diagnostics(tmp_path)
