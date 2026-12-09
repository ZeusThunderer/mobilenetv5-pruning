import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_observer_tracks_the_worker_and_grants_checkpoint_writes_time(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    progress = importlib.import_module("pruning_progress")
    clock = [0.]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0] + 100))
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "runs" / "test_attempt"
    partial = run / "ckpt" / ".step_00001000.tmp"
    partial.mkdir(parents=True)
    status = tmp_path / "sustained_activity.json"
    watched = progress.WorkerProgress(status, "parent", "r1", "scripts/train.py", ["run=test_attempt"], 42)
    clock[0] = 1700.
    watched.check()
    (run / "metrics.jsonl").write_text('{"kind":"train","step":1000,"loss":0.8}\n{"unfinished":')
    watched.check()
    assert watched.result["pid"] == 42 and watched.result["last_metric"]["step"] == 1000
    clock[0] += 800.
    (partial / "optimizer.pt").write_bytes(b"partial")
    watched.check()
    assert watched.result["state"] == "running"
    clock[0] += 2501.
    with pytest.raises(progress.WorkerStalled, match="worker 42"):
        watched.check()
    assert watched.result["state"] == "stalled"
