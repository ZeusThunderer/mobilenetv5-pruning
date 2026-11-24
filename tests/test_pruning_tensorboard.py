"""Regression tests for the weekly TensorBoard mirror."""

import fcntl
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


def load_mirror():
    script = Path(__file__).resolve().parents[1] / "scripts/pruning_tensorboard.py"
    spec = importlib.util.spec_from_file_location("pruning_tensorboard", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_event(root, relative, content):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_copies_only_active_event_files_and_refreshes_atomically(tmp_path):
    sync_once = load_mirror().sync_once
    source, mirror, lock = [tmp_path / name for name in ("source", "mirror", "lock")]
    relative = "fast_c032_a1_movingweek_ext/tb/events.out.tfevents.1"
    event = write_event(source, relative, b"one")
    write_event(source, "fast_c032_a1_movingweek_ext/metrics.jsonl", b"metrics")
    write_event(source, "interrupted/fast_c031_a0/tb/events.out.tfevents.2", b"archive")
    write_event(source, "cycle_032/tb/events.out.tfevents.3", b"non-run")

    assert not sync_once(source, mirror, lock)
    snapshot = mirror / relative
    assert [path for path in mirror.rglob("*") if path.is_file()] == [snapshot]
    with snapshot.open("rb") as reader:
        event.write_bytes(b"onetwo")
        assert not sync_once(source, mirror, lock)
        assert reader.read() == b"one"
        assert snapshot.read_bytes() == b"onetwo"
    unchanged_inode = snapshot.stat().st_ino
    assert not sync_once(source, mirror, lock)
    assert snapshot.stat().st_ino == unchanged_inode


def test_prunes_archived_events_and_keeps_snapshots_when_source_is_unavailable(
    tmp_path,
):
    sync_once = load_mirror().sync_once
    source, mirror, lock = [tmp_path / name for name in ("source", "mirror", "lock")]
    old = "fast_c032_a1/tb/events.out.tfevents.1"
    new = "fast_c032_a1/tb/events.out.tfevents.2"
    event = write_event(source, old, b"old")
    assert not sync_once(source, mirror, lock)

    event.unlink()
    write_event(source, new, b"new")
    absent_mount = tmp_path / "unmounted"
    assert not sync_once(source, mirror, lock, mount=absent_mount)
    assert (mirror / old).read_bytes() == b"old"
    assert not sync_once(tmp_path / "missing", mirror, lock)
    assert (mirror / old).read_bytes() == b"old"

    assert sync_once(source, mirror, lock)
    assert not (mirror / old).exists()
    assert (mirror / new).read_bytes() == b"new"


def test_snapshot_waits_for_the_archive_rename(tmp_path):
    sync_once = load_mirror().sync_once
    source, mirror, lock = [tmp_path / name for name in ("source", "mirror", "lock")]
    relative = "fast_c032_a1/tb/events.out.tfevents.1"
    write_event(source, relative, b"interrupted")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with lock.open("a") as archive:
            fcntl.flock(archive, fcntl.LOCK_EX)
            refresh = pool.submit(sync_once, source, mirror, lock)
            with pytest.raises(TimeoutError):
                refresh.result(timeout=0.1)
            (source / "fast_c032_a1").rename(source / "interrupted")
        assert not refresh.result(timeout=5)
    assert not (mirror / relative).exists()
