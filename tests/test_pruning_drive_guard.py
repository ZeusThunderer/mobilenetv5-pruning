"""Exercise the drive failure path without making privileged mount calls."""

import errno
import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def guard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("pruning_drive_guard")
    monkeypatch.setattr(module.time, "time", lambda: module.DEADLINE - 600)
    monkeypatch.setattr(module, "command", Mock(side_effect=AssertionError("unexpected mount command")))
    return module


def test_mount_identity_includes_source_and_rejects_stacked_volumes(guard, monkeypatch):
    line = r"140 85 0:75 / /mnt/d rw,noatime - 9p D:\134 rw,aname=drvfs"
    monkeypatch.setattr(Path, "read_text", lambda *_: line)
    assert guard.volume_id(guard.DRIVE) == "140"
    assert guard.volume_id(Path("/mnt/c")) is None
    for bad in (line.replace("D:", "C:"), line.replace("9p", "ext4"), f"{line}\n{line}"):
        monkeypatch.setattr(Path, "read_text", lambda *_, data=bad: data)
        with pytest.raises(RuntimeError):
            guard.volume_id(guard.DRIVE)


def test_guard_distinguishes_io_failure_from_missing_permission(guard, monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "DRIVE", tmp_path)
    monkeypatch.setattr(guard, "volume_id", lambda _: "140")
    assert not guard.recover()
    monkeypatch.setattr(guard.os, "statvfs", Mock(side_effect=OSError(errno.EIO, "I/O error")))
    assert guard.needs_recovery()
    monkeypatch.setattr(guard.os, "statvfs", Mock(side_effect=PermissionError(errno.EACCES, "permission")))
    with pytest.raises(PermissionError):
        guard.recover()
    guard.command.assert_not_called()


@pytest.mark.parametrize("event", ["reconnect", "missing", "foreign", "recovered", "busy", "cutoff", "occupied"])
def test_repair_only_replaces_a_stale_volume_after_verification(guard, monkeypatch, tmp_path, event):
    drive, probe = tmp_path / "d", tmp_path / "probe"
    for path in (drive, probe):
        path.mkdir()
    if event == "occupied":
        (drive / "file").touch()
    monkeypatch.setattr(guard, "DRIVE", drive)
    monkeypatch.setattr(guard.tempfile, "mkdtemp", lambda **kwargs: str(probe))
    ids = {drive: None if event == "missing" else "stale", probe: None}
    calls = []

    def run(*args):
        calls.append(args)
        location = Path(args[-1])
        if args[0].endswith("umount"):
            assert args[1] == "-ci"
            if location == drive and event == "busy":
                raise OSError(errno.EBUSY, "in use")
            ids[location] = None
        elif location == probe:
            ids[probe] = "probe"
        else:
            assert args[1:] == ("--bind", str(probe), str(drive))
            ids[drive] = "new"

    def verify(path):
        if path == probe:
            if event == "foreign":
                raise RuntimeError("Wrong volume")
            if event == "recovered":
                ids[drive] = "another"
            if event == "cutoff":
                monkeypatch.setattr(guard.time, "time", lambda: guard.DEADLINE)

    monkeypatch.setattr(guard, "command", run)
    monkeypatch.setattr(guard, "volume_id", ids.get)
    monkeypatch.setattr(guard, "verify_volume", verify)
    monkeypatch.setattr(guard, "needs_recovery", lambda: ids[drive] in (None, "stale"))
    if event in ("foreign", "busy", "occupied"):
        with pytest.raises((OSError, RuntimeError)):
            guard.recover()
    else:
        assert guard.recover() is (event in ("reconnect", "missing"))
    assert not probe.exists()
    if event in ("foreign", "recovered", "cutoff"):
        assert all(call[-1] != str(drive) for call in calls)
    if event == "occupied":
        assert (drive / "file").exists()
    assert (ids[drive] == "new") == (event in ("reconnect", "missing"))
