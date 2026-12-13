import errno
import importlib
import json
import time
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


def test_control_metric_callback_receives_the_saved_step_and_only_new_complete_rows(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    progress = importlib.import_module("pruning_progress")
    monkeypatch.chdir(tmp_path)
    run = tmp_path / "runs" / "test_control"
    run.mkdir(parents=True)
    metrics = run / "metrics.jsonl"
    metrics.write_text('{"kind":"train","step":2000}\n')
    steps = []
    watched = progress.WorkerProgress(tmp_path / "activity.json", "parent", "control", "scripts/train.py",
                                     ["run=test_control"], 42, on_metric=lambda row: steps.append(row["step"]))
    with metrics.open("a") as stream:
        stream.write('{"kind":"train",')
    watched.check()
    with metrics.open("a") as stream:
        stream.write('"step":2050}\n')
    watched.check()
    watched.check()
    assert steps == [2000, 2050]


@pytest.mark.parametrize("operation", ["stat", "read", "publish"])
def test_incomplete_windows_sample_is_retried_without_advancing_the_watchdog(tmp_path, monkeypatch, operation):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    progress = importlib.import_module("pruning_progress")
    clock = [0.]
    monkeypatch.setattr(progress, "time", SimpleNamespace(monotonic=lambda: clock[0], time=lambda: clock[0] + 100))
    monkeypatch.chdir(tmp_path)
    run = Path("runs/test_control")
    run.mkdir(parents=True)
    metrics = run / "metrics.jsonl"
    status = tmp_path / "activity.json"
    metrics.write_text('{"kind":"train","step":2000}\n')
    seen = []
    watched = progress.WorkerProgress(status, "parent", "control", "scripts/train.py",
                                     ["run=test_control"], 42, on_metric=lambda row: seen.append(row["step"]))
    previous = status.read_bytes()
    with metrics.open("a") as stream:
        stream.write('{"kind":"train","step":2050}\n')
    name, path = {"stat": ("stat", metrics), "read": ("open", metrics),
                  "publish": ("replace", status.with_suffix(".tmp"))}[operation]
    original = getattr(Path, name)

    def incomplete(candidate, *args, **kwargs):
        if candidate == path:
            raise OSError(errno.ENODATA, "No data available", candidate)
        return original(candidate, *args, **kwargs)

    clock[0] = 60.
    with monkeypatch.context() as changes:
        changes.setattr(Path, name, incomplete)
        watched.check()
    assert watched.last == 0. and seen == [2000] and status.read_bytes() == previous
    clock[0] = 120.
    watched.check()
    assert watched.last == 120. and seen == [2000, 2050]
    clock[0] = 1021.
    with monkeypatch.context() as changes:
        changes.setattr(Path, name, incomplete)
        with pytest.raises(progress.WorkerStalled, match="worker 42"):
            watched.check()
    assert seen == [2000, 2050]


@pytest.mark.parametrize("use_native_cache, use_resident, watch_end, paced", [
    (False, False, False, False), (True, False, False, False), (True, True, False, False),
    (True, True, True, False), (True, True, True, True),
])
def test_control_metric_reaches_the_registered_worker_callback(tmp_path, monkeypatch, use_native_cache, use_resident,
                                                               watch_end, paced):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    campaign = importlib.import_module("pruning_campaign")
    progress = importlib.import_module("pruning_progress")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SPARSIFY_PROGRESSIVE_BRANCH_CACHE", raising=False)
    monkeypatch.delenv("SPARSIFY_RESIDENT_BRANCH_FILES", raising=False)
    cache = tmp_path / "cache" if use_native_cache else None
    expected_cache = str(cache) if cache else None
    resident = {"source": "parent"} if use_resident else None
    expected_resident = json.dumps(resident) if resident else None
    trainer = tmp_path / "scripts" / "train.py"
    trainer.parent.mkdir()
    trainer.write_text(
        'from pathlib import Path\n'
        'import os\n'
        f'assert os.environ.get("SPARSIFY_PROGRESSIVE_BRANCH_CACHE") == {expected_cache!r}\n'
        f'assert os.environ.get("SPARSIFY_RESIDENT_BRANCH_FILES") == {expected_resident!r}\n'
        'run = Path("runs/test_control")\n'
        'run.mkdir(parents=True)\n'
        '(run / "metrics.jsonl").write_text(\'{"kind":"train","step":4000}\\n\')\n'
    )
    steps = []

    def wait(process, _seconds, check, *, interval=None):
        assert (interval is not None) == (watch_end and not paced)
        if interval is not None:
            assert interval() == 60.
        code = process.wait(timeout=5)
        assert not check()
        if interval is not None:
            assert interval() == 15.
        return code

    monkeypatch.setattr(campaign, "wait_training", wait)
    context = progress.ACTIVE_ARM.set(progress.ActiveArm(tmp_path / "status.json", "parent", "control",
                                                        lambda row: steps.append(row["step"]), native_branch_cache=cache,
                                                        resident_branch=resident, watch_terminal_from=4000 if watch_end else None))
    pace = campaign.PACE_INTERRUPT.set(lambda: False) if paced else None
    try:
        campaign.run_script("scripts/train.py", "run=test_control", timeout=180.)
    finally:
        progress.ACTIVE_ARM.reset(context)
        if pace is not None:
            campaign.PACE_INTERRUPT.reset(pace)
    assert steps == [4000]


def test_impossible_quality_window_requests_a_graceful_checkpoint(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    campaign = importlib.import_module("pruning_campaign")
    progress = importlib.import_module("pruning_progress")
    monkeypatch.chdir(tmp_path)
    trainer = Path("scripts/train.py")
    trainer.parent.mkdir()
    trainer.write_text(
        'import signal\n'
        'from pathlib import Path\n'
        'run = Path("runs/headroom")\n'
        'run.mkdir(parents=True)\n'
        'def stop(*args):\n'
        '    (run / "checkpoint").write_text("saved")\n'
        '    raise SystemExit(0)\n'
        'signal.signal(signal.SIGTERM, stop)\n'
        '(run / "metrics.jsonl").write_text(\'{"kind":"holdout","step":1250}\\n\')\n'
        'signal.pause()\n'
    )

    def wait(process, _seconds, check, *, interval=None):
        until = time.monotonic() + 5.
        while not Path("runs/headroom/metrics.jsonl").is_file() and time.monotonic() < until:
            time.sleep(.02)
        check()
        return process.wait(timeout=5.)

    def reject(_row):
        raise campaign.EarlyQualityStop("Window cannot qualify")

    monkeypatch.setattr(campaign, "wait_training", wait)
    status = Path("activity.json")
    context = progress.ACTIVE_ARM.set(progress.ActiveArm(status, "accepted", "probe", on_metric=reject))
    try:
        with pytest.raises(campaign.EarlyQualityStop, match="Window cannot qualify"):
            campaign.run_script("scripts/train.py", "run=headroom", timeout=180.)
    finally:
        progress.ACTIVE_ARM.reset(context)
    assert Path("runs/headroom/checkpoint").read_text() == "saved"
    assert json.loads(status.read_text())["state"] == "finished"


def test_calibration_reports_restore_from_the_live_worker(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    campaign = importlib.import_module("pruning_campaign")
    progress = importlib.import_module("pruning_progress")
    monkeypatch.chdir(tmp_path)
    tool = tmp_path / "scripts" / "pruning_reconstruction.py"
    tool.parent.mkdir()
    tool.write_text(
        'import json, os, sys, time\n'
        'from pathlib import Path\n'
        'assert "--report-restore" in sys.argv\n'
        'output = Path(sys.argv[sys.argv.index("--output") + 1])\n'
        'restore = output.with_suffix(".restore.json")\n'
        'restore.write_text(json.dumps({"kind":"calibration_restored", "step":4000, "t":time.time(),\n'
        '                               "pid":os.getpid(), "parent":"current_parent"}))\n'
    )
    output = tmp_path / "calibration.pt"
    output.with_suffix(progress.CALIBRATION_RESTORE_SUFFIX).write_text(json.dumps(
        {"kind": "calibration_restored", "step": 2000, "t": 1., "pid": 1, "parent": "old_parent"},
    ))
    observed = []

    def wait(process, _seconds, check):
        code = process.wait(timeout=5)
        assert not check()
        assert not check()
        return code

    monkeypatch.setattr(campaign, "wait_training", wait)
    token = progress.ACTIVE_ARM.set(progress.ActiveArm(tmp_path / "status.json", "current_parent", "calibration_0",
                                                      on_metric=observed.append))
    try:
        campaign.run_script("scripts/pruning_reconstruction.py", "--output", output, timeout=180.)
    finally:
        progress.ACTIVE_ARM.reset(token)
    assert [(row["kind"], row["step"]) for row in observed] == [("calibration_restored", 4000)]
