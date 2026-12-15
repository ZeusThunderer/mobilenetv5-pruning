import errno
import fcntl
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from sparsify.train import branch_cache


def test_missing_windows_host_space_disables_optional_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(branch_cache.Path, "is_mount", lambda path: False)
    monkeypatch.setattr(branch_cache.shutil, "disk_usage", lambda path: pytest.fail("unverified host capacity"))
    assert branch_cache._available_space(tmp_path) == 0


@pytest.fixture
def paths(tmp_path, monkeypatch):
    drive, cache = tmp_path / "d", tmp_path / "native"
    monkeypatch.setattr(branch_cache, "_WINDOWS_SOURCE", drive)
    monkeypatch.setattr(branch_cache, "_mount_type", lambda path: "9p" if path.is_relative_to(drive) else "ext4")
    monkeypatch.setattr(branch_cache, "_available_space", lambda _: branch_cache._RESERVE + 100_000)
    return drive, cache


def parent(drive, name="step_00001000"):
    source = drive / name
    source.mkdir(parents=True)
    for component in (*branch_cache.FILES, "scheduler.pt"):
        (source / component).write_bytes(f"{name}/{component}".encode())
    return source


def test_publishes_all_verified_components_and_reuses_canonical_alias(paths, tmp_path, monkeypatch):
    drive, cache = paths
    source = parent(drive)
    root = cache / branch_cache._DIRECTORY
    copy = branch_cache._copy_verified

    def copy_before_publication(*args):
        assert all(entry.name.startswith(".") for entry in root.iterdir())
        return copy(*args)

    monkeypatch.setattr(branch_cache, "_copy_verified", copy_before_publication)
    files = branch_cache.cached_branch_files(source, cache)
    assert set(files) == set(branch_cache.FILES)
    stage = files["model.pt"].parent
    assert all(path.parent == stage for path in files.values())
    assert not (stage / "scheduler.pt").exists()
    receipt = json.loads((stage / branch_cache._MANIFEST).read_text())
    assert receipt["source"] == str(source)
    for name, path in files.items():
        expected = (source / name).read_bytes()
        assert path.read_bytes() == expected
        assert receipt["sha256"][name] == hashlib.sha256(expected).hexdigest()

    alias = tmp_path / "alias"
    alias.symlink_to(source, target_is_directory=True)
    assert branch_cache.cached_branch_files(alias, cache) == files


def test_read_only_lookup_reuses_a_verified_stage_and_skips_a_cold_copy(paths, monkeypatch):
    drive, cache = paths
    source = parent(drive)
    assert branch_cache.cached_branch_files(source, cache, populate=False) == {}
    assert not cache.exists()
    saved = branch_cache.cached_branch_files(source, cache)
    replacement = parent(drive, "step_00002000")
    monkeypatch.setattr(branch_cache, "_copy_verified", lambda *a: pytest.fail("cold copy during a read-only lookup"))
    assert branch_cache.cached_branch_files(replacement, cache, populate=False) == {}
    assert branch_cache.cached_branch_files(source, cache, populate=False) == saved
    assert all(path.is_file() for path in saved.values())


def test_rotates_owned_stages_and_uses_changed_origin(paths):
    drive, cache = paths
    source = parent(drive)
    first = branch_cache.cached_branch_files(source, cache)
    stage = first["model.pt"].parent
    root = stage.parent
    unrelated = root / ("f" * 64)
    unrelated.mkdir()
    (unrelated / "model.pt").write_bytes(b"untouched")
    pending = root / ".copy-crash"
    pending.mkdir()
    orphan = root / ".copy-ab12_cd3"
    orphan.mkdir(mode=0o700)
    outside = cache / "outside"
    outside.mkdir()
    (root / ("a" * 64)).symlink_to(outside, target_is_directory=True)
    (root / ".copy-ab123cd4").symlink_to(outside, target_is_directory=True)
    (source / "model.pt").write_bytes(b"new")

    second = branch_cache.cached_branch_files(source, cache)
    assert second["model.pt"].read_bytes() == b"new"
    assert not stage.exists()
    assert (unrelated / "model.pt").read_bytes() == b"untouched"
    assert pending.is_dir() and outside.is_dir()
    assert not orphan.exists()
    assert (root / ("a" * 64)).is_symlink()
    assert (root / ".copy-ab123cd4").is_symlink()


def test_refuses_a_modified_cache_file_without_overwriting_the_stage(paths):
    drive, cache = paths
    source = parent(drive)
    files = branch_cache.cached_branch_files(source, cache)
    path = files["optimizer.pt"]
    info = path.stat()
    path.chmod(0o600)
    path.write_bytes(b"z" * info.st_size)
    path.chmod(0o400)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert branch_cache.cached_branch_files(source, cache) == {}
    assert path.read_bytes() == b"z" * info.st_size


def test_keeps_a_stage_with_unrecognized_files_during_rotation(paths):
    drive, cache = paths
    before = branch_cache.cached_branch_files(parent(drive), cache)
    extra = before["model.pt"].parent / "notes"
    extra.write_bytes(b"keep")
    assert branch_cache.cached_branch_files(parent(drive, "step_00002000"), cache)
    assert extra.read_bytes() == b"keep"


@pytest.mark.parametrize("failure", ["low-space", "copy-error", "changed-origin"])
def test_keeps_the_verified_parent_when_its_replacement_cannot_publish(paths, monkeypatch, failure):
    drive, cache = paths
    source = parent(drive)
    previous = branch_cache.cached_branch_files(source, cache)
    replacement = parent(drive, "step_00002000")
    orphan = cache / branch_cache._DIRECTORY / ".copy-a1b2c3d4"
    orphan.mkdir(mode=0o700)
    if failure == "low-space":
        monkeypatch.setattr(branch_cache, "_available_space", lambda _: branch_cache._RESERVE)
    elif failure == "copy-error":
        def copy(*_):
            raise OSError(errno.ENOSPC, "replacement could not be written")

        monkeypatch.setattr(branch_cache, "_copy_verified", copy)
    else:
        copy = branch_cache._copy_verified

        def copy_then_change_origin(src, dest, expected):
            result = copy(src, dest, expected)
            if src.name == "halt.pt":
                (replacement / "model.pt").write_bytes(b"new origin")
            return result

        monkeypatch.setattr(branch_cache, "_copy_verified", copy_then_change_origin)

    assert branch_cache.cached_branch_files(replacement, cache) == {}
    assert branch_cache.cached_branch_files(source, cache) == previous
    assert all(value.read_bytes() == (source / key).read_bytes() for key, value in previous.items())
    assert not orphan.exists()


def test_accepted_replacement_reclaims_one_bundle_under_space_pressure(paths, monkeypatch):
    drive, cache = paths
    previous_source = parent(drive)
    previous = branch_cache.cached_branch_files(previous_source, cache)
    previous_stage = previous["model.pt"].parent
    replacement = parent(drive, "step_00002000")
    unknown = previous_stage.parent / ("f" * 64)
    unknown.mkdir(mode=0o700)
    free = branch_cache._RESERVE + 100_000
    monkeypatch.setattr(branch_cache, "_available_space", lambda _: free)

    assert not branch_cache.reclaim_superseded_branch_files(replacement, cache)
    assert previous_stage.is_dir()
    free = branch_cache._RESERVE
    assert not branch_cache.reclaim_superseded_branch_files(previous_source, cache)
    assert previous_stage.is_dir()
    assert branch_cache.reclaim_superseded_branch_files(replacement, cache)
    assert not previous_stage.exists() and unknown.is_dir()
    assert all((previous_source / name).is_file() for name in branch_cache.FILES)

    free = branch_cache._RESERVE + 100_000
    current = branch_cache.cached_branch_files(replacement, cache)
    free = branch_cache._RESERVE
    assert not branch_cache.reclaim_superseded_branch_files(replacement, cache)
    assert branch_cache.cached_branch_files(replacement, cache, populate=False) == current


def test_resident_branch_requires_matching_original_files_and_full_component_pages(paths, monkeypatch):
    drive, _ = paths
    source = parent(drive)
    origin = branch_cache.windows_branch_identity(source)
    receipt = {"source": str(source), "files": origin}
    sizes = [origin[name][2] for name in branch_cache.FILES]
    sizes[1] = 0
    monkeypatch.setattr(branch_cache.subprocess, "check_output", lambda *_a, **_kw: "\n".join(map(str, sizes)))
    assert branch_cache.resident_branch_files(source, receipt) == {branch_cache.FILES[0], branch_cache.FILES[2]}

    (source / "optimizer.pt").write_bytes(b"changed checkpoint")
    assert not branch_cache.resident_branch_files(source, receipt)


def test_sha_reread_rejects_mismatch_and_discards_the_incomplete_stage(paths, monkeypatch):
    drive, cache = paths
    source = parent(drive)
    monkeypatch.setattr(branch_cache.hashlib, "file_digest", lambda *_: hashlib.sha256(b"damaged"))
    assert branch_cache.cached_branch_files(source, cache) == {}
    assert [entry.name for entry in (cache / branch_cache._DIRECTORY).iterdir()] == [".lock"]


def test_origin_change_after_copy_prevents_publication(paths, monkeypatch):
    drive, cache = paths
    source = parent(drive)
    copy = branch_cache._copy_verified

    def copy_then_change_origin(src, dest, expected):
        result = copy(src, dest, expected)
        if src.name == "halt.pt":
            (source / "model.pt").write_bytes(b"new origin")
        return result

    monkeypatch.setattr(branch_cache, "_copy_verified", copy_then_change_origin)
    assert branch_cache.cached_branch_files(source, cache) == {}
    assert [entry.name for entry in (cache / branch_cache._DIRECTORY).iterdir()] == [".lock"]


@pytest.mark.parametrize("reason", ["tmpfs", "low-space", "io-error", "source-link"])
def test_unsuitable_storage_and_copy_errors_fall_back(paths, monkeypatch, reason):
    drive, cache = paths
    source = parent(drive)
    if reason == "tmpfs":
        monkeypatch.setattr(branch_cache, "_mount_type", lambda path: "9p" if path.is_relative_to(drive) else "tmpfs")
    elif reason == "low-space":
        monkeypatch.setattr(branch_cache, "_available_space", lambda _: branch_cache._RESERVE)
    elif reason == "io-error":
        def copy(*_):
            raise OSError(errno.ENOSPC, "native volume filled while copying")

        monkeypatch.setattr(branch_cache, "_copy_verified", copy)
    else:
        component = source / "model.pt"
        component.unlink()
        component.symlink_to(source / "scheduler.pt")
    assert branch_cache.cached_branch_files(source, cache) == {}
    assert (source / "optimizer.pt").read_bytes() == b"step_00001000/optimizer.pt"
    root = cache / branch_cache._DIRECTORY
    if reason == "tmpfs":
        assert not cache.exists()
    else:
        assert [entry.name for entry in root.iterdir()] == [".lock"]


def test_concurrent_requests_publish_the_same_stage_once(paths, monkeypatch):
    drive, cache = paths
    source = parent(drive)
    barrier = Barrier(2)
    calls = []
    copy = branch_cache._copy_verified

    def count_copy(src, *args):
        calls.append(src.name)
        return copy(src, *args)

    def load():
        barrier.wait(timeout=5)
        return branch_cache.cached_branch_files(source, cache)

    monkeypatch.setattr(branch_cache, "_copy_verified", count_copy)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = [executor.submit(load) for _ in range(2)]
        assert first.result(timeout=10) == second.result(timeout=10)
        assert len(first.result()) == 3
    assert calls == list(branch_cache.FILES)


def test_prefetch_preserves_incumbent_and_promotes_without_copy(paths, monkeypatch):
    drive, cache = paths
    incumbent = parent(drive)
    candidate = parent(drive, "step_00002000")
    old = branch_cache.cached_branch_files(incumbent, cache)
    prefetch = branch_cache.prefetch_cache_path(cache)
    staged = branch_cache.cached_branch_files(candidate, prefetch)
    assert branch_cache.cached_branch_files(incumbent, cache) == old
    identities = {name: path.stat().st_ino for name, path in staged.items()}
    sync_directory = branch_cache._sync_directory
    synced = []

    def sync(path):
        synced.append(path)
        sync_directory(path)

    monkeypatch.setattr(branch_cache, "_sync_directory", sync)
    monkeypatch.setattr(branch_cache, "_copy_verified", lambda *_: pytest.fail("Promotion recopied data"))
    assert branch_cache.promote_prefetched_branch_files(candidate, cache)
    loaded = branch_cache.cached_branch_files(candidate, cache)
    assert set(loaded) == set(branch_cache.FILES)
    for name, path in loaded.items():
        assert path.stat().st_ino == identities[name]
        assert path.read_bytes() == (candidate / name).read_bytes()
    assert {cache / branch_cache._DIRECTORY, prefetch / branch_cache._DIRECTORY} <= set(synced)
    assert not old["model.pt"].parent.exists()
    assert not staged["model.pt"].parent.exists()
    assert (incumbent / "model.pt").read_bytes() == b"step_00001000/model.pt"


@pytest.mark.parametrize("locked", ["ordinary", "speculative"])
def test_promotion_falls_back_while_either_cache_is_locked(paths, locked):
    drive, cache = paths
    incumbent = parent(drive)
    candidate = parent(drive, "step_00002000")
    prefetch = branch_cache.prefetch_cache_path(cache)
    old = branch_cache.cached_branch_files(incumbent, cache)
    staged = branch_cache.cached_branch_files(candidate, prefetch)
    held = cache if locked == "ordinary" else prefetch
    with ThreadPoolExecutor(max_workers=1) as executor, (held / branch_cache._DIRECTORY / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pending = executor.submit(branch_cache.promote_prefetched_branch_files, candidate, cache)
        assert pending.result(timeout=3) is False
    assert all(path.is_file() for path in (*old.values(), *staged.values()))
    assert branch_cache.promote_prefetched_branch_files(candidate, cache)


@pytest.mark.parametrize("change", ["wrong-source", "origin", "staged-file", "rename-error"])
def test_invalid_prefetch_preserves_incumbent(paths, monkeypatch, change):
    drive, cache = paths
    incumbent = parent(drive)
    candidate = parent(drive, "step_00002000")
    old = branch_cache.cached_branch_files(incumbent, cache)
    staged = branch_cache.cached_branch_files(candidate, branch_cache.prefetch_cache_path(cache))
    if change == "wrong-source":
        candidate = parent(drive, "step_00003000")
    elif change == "origin":
        (candidate / "model.pt").write_bytes(b"new origin")
    elif change == "staged-file":
        staged["model.pt"].chmod(0o600)
        staged["model.pt"].write_bytes(b"modified cached bytes")
    else:
        def cross_device(*_):
            raise OSError(errno.EXDEV, "different filesystems")

        monkeypatch.setattr(type(candidate), "rename", cross_device)
    assert not branch_cache.promote_prefetched_branch_files(candidate, cache)
    assert branch_cache.cached_branch_files(incumbent, cache) == old
    assert all(path.read_bytes() == (incumbent / name).read_bytes() for name, path in old.items())
    assert (candidate / "optimizer.pt").is_file()


def test_prefetch_rejects_an_alias_of_the_ordinary_cache(paths):
    drive, cache = paths
    source = parent(drive)
    original = branch_cache.cached_branch_files(source, cache)
    branch_cache.prefetch_cache_path(cache).symlink_to(cache, target_is_directory=True)
    with pytest.raises(ValueError, match="canonical sibling"):
        branch_cache.prefetch_cache_path(cache)
    assert not branch_cache.promote_prefetched_branch_files(source, cache)
    assert branch_cache.cached_branch_files(source, cache) == original
