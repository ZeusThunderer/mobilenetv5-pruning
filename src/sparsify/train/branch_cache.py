"""Verified, disposable local copies of immutable Windows branch inputs."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

FILES = ("model.pt", "optimizer.pt", "halt.pt")
_DIRECTORY = "sparsify-branch-cache-v1"
_MANIFEST = "verified.json"
_WINDOWS_SOURCE = Path("/mnt/d")
_WINDOWS_FS = {"9p", "drvfs"}
_RESERVE = 4 * 2**30
_BLOCK = 4 * 2**20


def _mount_type(path: Path) -> str:
    mount_depth, filesystem = -1, ""
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        mount, _, details = line.partition(" - ")
        point = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), mount.split()[4])
        directory = Path(point)
        if path.is_relative_to(directory) and len(directory.parts) >= mount_depth:
            mount_depth, filesystem = len(directory.parts), details.split()[0]
    return filesystem


def _supported_storage(source: Path, cache: Path) -> bool:
    return (source.is_relative_to(_WINDOWS_SOURCE) and _mount_type(source) in _WINDOWS_FS
            and _mount_type(cache) == "ext4")


def _available_space(cache: Path) -> int:
    windows = Path("/mnt/c")
    # The ext4 VHD can advertise hundreds of GiB while its host has only a few.
    # A recovered D: may precede C: after a WSL drive outage.
    if not windows.is_mount() or _mount_type(windows) not in _WINDOWS_FS:
        return 0
    return min(shutil.disk_usage(cache).free, shutil.disk_usage(windows).free)


def _identity(info: os.stat_result) -> list[int]:
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("A branch cache component must be a regular file")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _identities(directory: Path) -> dict[str, list[int]]:
    return {name: _identity((directory / name).lstat()) for name in FILES}


def windows_branch_identity(source: Path) -> dict[str, list[int]]:
    try:
        source = source.resolve(strict=True)
        if source.is_relative_to(_WINDOWS_SOURCE) and _mount_type(source) in _WINDOWS_FS:
            return _identities(source)
    except (OSError, ValueError):
        pass
    return {}


def resident_branch_hint(source: Path) -> dict | None:
    """Offer current file identities. The next reader checks residency itself."""
    try:
        source = source.resolve(strict=True)
    except (OSError, ValueError):
        return None
    origin = windows_branch_identity(source)
    return {"source": str(source), "files": origin} if origin else None


def resident_branch_files(source: Path, receipt: dict) -> frozenset[str]:
    """Use mapped reads only for unchanged components with resident file pages."""
    try:
        source = source.resolve(strict=True)
        origin = windows_branch_identity(source)
        if not origin or receipt != {"source": str(source), "files": origin}:
            return frozenset()
        counts = subprocess.check_output(
            ["fincore", "--bytes", "--noheadings", "--output", "RES", *(source / name for name in FILES)],
            text=True, timeout=5,
        ).split()
        if windows_branch_identity(source) != origin:
            return frozenset()
        return frozenset(name for name, count in zip(FILES, counts, strict=True) if int(count) >= origin[name][2])
    except (OSError, ValueError, subprocess.SubprocessError):
        return frozenset()


def _key(source: str, origin: dict[str, list[int]]) -> str:
    identity = json.dumps([source, origin], sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(identity).hexdigest()


def _read_stage(stage: Path, source: str | None = None, origin: dict[str, list[int]] | None = None) -> bool:
    """Recognize only complete stages published by this cache."""
    try:
        info = stage.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700
                or {path.name for path in stage.iterdir()} != {*FILES, _MANIFEST}):
            return False
        manifest = stage / _MANIFEST
        info = manifest.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 16 * 1024:
            return False
        receipt = json.loads(manifest.read_bytes())
        recorded_source, recorded_origin = receipt["source"], receipt["origin"]
        if source is not None and (recorded_source != source or recorded_origin != origin):
            return False
        digests = receipt["sha256"]
        path = Path(recorded_source)
        return (path.is_relative_to(_WINDOWS_SOURCE) and ".." not in path.parts and set(recorded_origin) == set(FILES)
                and stage.name == _key(recorded_source, recorded_origin)
                and receipt["local"] == _identities(stage) and set(digests) == set(FILES)
                and all(re.fullmatch(r"[a-f0-9]{64}", digests[name]) for name in FILES))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _copy_verified(source: Path, destination: Path, expected: list[int]) -> tuple[str, list[int]]:
    digest = hashlib.sha256()
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as reader, destination.open("xb") as writer:
        if _identity(os.fstat(reader.fileno())) != expected:
            raise ValueError("The branch source changed before copying")
        for block in iter(lambda: reader.read(_BLOCK), b""):
            digest.update(block)
            writer.write(block)
        if _identity(os.fstat(reader.fileno())) != expected:
            raise ValueError("The branch source changed while copying")
        writer.flush()
        os.fchmod(writer.fileno(), 0o400)
        os.fsync(writer.fileno())
        local = _identity(os.fstat(writer.fileno()))
    with destination.open("rb") as reader:
        if (local[2] != expected[2] or _identity(os.fstat(reader.fileno())) != local
                or hashlib.file_digest(reader, "sha256").digest() != digest.digest()
                or _identity(os.fstat(reader.fileno())) != local):
            raise ValueError("The cached component differs from the copied checkpoint")
    return digest.hexdigest(), local


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _retire_stages(root: Path, *, keep: Path | None = None, temporary_only: bool = False) -> bool:
    retired = False
    for entry in root.iterdir():
        if entry == keep:
            continue
        if re.fullmatch(r"\.copy-[a-z0-9_]{8}", entry.name):
            info = entry.lstat()
            if stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o700:
                # The flock guarantees no live publisher owns this staging directory.
                shutil.rmtree(entry)
                retired = True
        elif not temporary_only and re.fullmatch(r"[a-f0-9]{64}", entry.name) and _read_stage(entry):
            shutil.rmtree(entry)
            retired = True
    return retired


@contextmanager
def _locked_cache(root: Path, *, nonblocking: bool = False):
    directory = root.lstat()
    if not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.geteuid() or directory.st_mode & 0o077:
        raise ValueError("The branch cache directory must be private and owned by the current user")
    fd = os.open(root / ".lock", os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "rb") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError("The branch cache lock must be a regular file")
        flags = fcntl.LOCK_EX | fcntl.LOCK_NB if nonblocking else fcntl.LOCK_EX
        fcntl.flock(lock, flags)
        yield


def prefetch_cache_path(cache: Path) -> Path:
    """Use a separate cache root so speculative I/O cannot block a trainer."""
    cache = cache.resolve()
    sibling = cache.with_name(f"{cache.name}.prefetch")
    if sibling.is_symlink():
        raise ValueError("The speculative branch cache must be a canonical sibling")
    return sibling


def reclaim_superseded_branch_files(source: Path, cache: Path) -> bool:
    """Free a prior cache generation when a newly accepted source needs its space."""
    try:
        source, cache = source.resolve(strict=True), cache.resolve()
        root = cache / _DIRECTORY
        if not root.is_dir() or not _supported_storage(source, root):
            return False
        with _locked_cache(root, nonblocking=True):
            origin = _identities(source)
            current = root / _key(str(source), origin)
            needed = sum(info[2] for info in origin.values()) + _RESERVE
            if _available_space(root) >= needed or _read_stage(current, str(source), origin):
                return False
            retired = _retire_stages(root, keep=current)
            if retired:
                _sync_directory(root)
            return retired
    except (OSError, ValueError):
        return False


def promote_prefetched_branch_files(source: Path, cache: Path) -> bool:
    """Publish the exact verified prefetch without waiting for either cache lock."""
    try:
        cache = cache.resolve()
        root = cache / _DIRECTORY
        speculative = prefetch_cache_path(cache) / _DIRECTORY
        if not speculative.is_dir():
            return False
        source = source.resolve(strict=True)
        if not _supported_storage(source, root) or not _supported_storage(source, speculative):
            return False
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        with _locked_cache(root, nonblocking=True), _locked_cache(speculative, nonblocking=True):
            if root.stat().st_dev != speculative.stat().st_dev:
                return False
            origin = _identities(source)
            key = _key(str(source), origin)
            pending, stage = speculative / key, root / key
            if not _read_stage(pending, str(source), origin):
                return False
            if stage.exists() or stage.is_symlink():
                if not _read_stage(stage, str(source), origin):
                    return False
                shutil.rmtree(pending)
            else:
                pending.rename(stage)
            _sync_directory(root)
            _sync_directory(speculative)
            if _identities(source) != origin or not _read_stage(stage, str(source), origin):
                return False
            _retire_stages(root, keep=stage)
            _sync_directory(root)
            return True
    except (OSError, ValueError):
        return False


def cached_branch_files(source: Path, cache: Path, *, populate: bool = True) -> dict[str, Path]:
    """Return all three verified files or let the caller use the checkpoint itself.

    The lock covers validation, publication and rotation. For a one-off
    branch, populate=False reuses existing copies without staging a miss.
    A caller opening a rotated path can retry the original file.
    """
    try:
        source, cache = source.resolve(strict=True), cache.resolve()
        root = cache / _DIRECTORY
        if not _supported_storage(source, root) or not populate and not root.is_dir():
            return {}
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        with _locked_cache(root):
            origin = _identities(source)
            source_device = source.stat().st_dev
            if any(value[0] != source_device or value[2] <= 0 for value in origin.values()):
                return {}
            stage = root / _key(str(source), origin)
            if stage.exists() or stage.is_symlink():
                if not _read_stage(stage, str(source), origin):
                    return {}
            else:
                if not populate:
                    return {}
                _retire_stages(root, temporary_only=True)
                if _available_space(root) < sum(value[2] for value in origin.values()) + _RESERVE:
                    return {}
                with tempfile.TemporaryDirectory(prefix=".copy-", dir=root) as temporary:
                    pending = Path(temporary)
                    digests, local = {}, {}
                    for name in FILES:
                        digests[name], local[name] = _copy_verified(source / name, pending / name, origin[name])
                    if _identities(source) != origin or _identities(pending) != local:
                        return {}
                    receipt = {"source": str(source), "origin": origin, "local": local, "sha256": digests}
                    with (pending / _MANIFEST).open("x") as stream:
                        json.dump(receipt, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    _sync_directory(pending)
                    pending.rename(stage)
                    _sync_directory(root)
                if _identities(source) != origin or not _read_stage(stage, str(source), origin):
                    return {}
                _retire_stages(root, keep=stage)
                _sync_directory(root)
            return {name: stage / name for name in FILES} if _identities(source) == origin else {}
    except (OSError, ValueError):
        return {}
