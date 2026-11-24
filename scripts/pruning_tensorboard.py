"""Serve the weekly campaign's TensorBoard events from a local filesystem mirror."""

import argparse
import fcntl
import logging
import os
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

LOGGER = logging.getLogger(__name__)
EVENT_PREFIX = "events.out.tfevents."


def event_files(root: Path):
    for run in root.iterdir():
        if not run.name.startswith("fast_c") or run.is_symlink() or not run.is_dir():
            continue
        log = run / "tb"
        if log.is_symlink() or not log.is_dir():
            continue
        for event in log.iterdir():
            if (
                event.name.startswith(EVENT_PREFIX)
                and not event.is_symlink()
                and event.is_file()
            ):
                yield event


def copy_event(source: Path, target: Path) -> None:
    original = source.stat()
    fingerprint = original.st_size, original.st_mtime_ns
    try:
        previous = target.stat()
    except FileNotFoundError:
        pass
    else:
        if (previous.st_size, previous.st_mtime_ns) == fingerprint:
            return

    data = source.read_bytes()
    current = source.stat()
    if (
        len(data) != original.st_size
        or (current.st_size, current.st_mtime_ns) != fingerprint
    ):
        return  # The training writer appended during the copy. Retry next refresh.

    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=target.parent, prefix=".snapshot-", delete=False
    ) as out:
        temporary = Path(out.name)
        try:
            out.write(data)
            out.close()
            os.utime(temporary, ns=(original.st_atime_ns, original.st_mtime_ns))
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def sync_once(source: Path, mirror: Path, archive_lock: Path, *, mount=None) -> bool:
    """Refresh available events and report whether obsolete snapshots were removed."""
    if mount is not None and not mount.is_mount():
        return False
    mirror.mkdir(parents=True, exist_ok=True)
    with archive_lock.open("a") as lock:
        # DRVFS can block a rename while any event is open. The trainer takes the
        # exclusive side of this lock around the interrupted-run archive rename.
        fcntl.flock(lock, fcntl.LOCK_SH)
        try:
            original_root = source.stat()
            present = set()
            for event in event_files(source):
                relative = event.relative_to(source)
                present.add(relative)
                copy_event(event, mirror / relative)
            current_root = source.stat()
            if (current_root.st_dev, current_root.st_ino) != (
                original_root.st_dev,
                original_root.st_ino,
            ):
                return False
        except FileNotFoundError:
            return False  # Retain the mirror on an incomplete source scan.
    if mount is not None and not mount.is_mount():
        return False

    obsolete = [
        event
        for event in event_files(mirror)
        if event.relative_to(mirror) not in present
    ]
    for event in obsolete:
        event.unlink()
    for log in {event.parent for event in obsolete}:
        if not any(log.iterdir()):
            log.rmdir()
            if not any(log.parent.iterdir()):
                log.parent.rmdir()
    return bool(obsolete)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--mount", type=Path)
    parser.add_argument("--archive-lock", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--port", type=int, default=6006)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be positive")

    mirror = args.mirror.resolve()
    mirror.mkdir(parents=True, exist_ok=True)
    if mirror.stat().st_dev != Path.cwd().stat().st_dev:
        parser.error("The mirror must be on the repository's local filesystem")

    def refresh():
        try:
            return sync_once(args.source, mirror, args.archive_lock, mount=args.mount)
        except OSError:
            LOGGER.exception("Could not refresh the TensorBoard mirror")
            return False

    command = [
        sys.executable,
        "-m",
        "tensorboard.main",
        "--logdir",
        str(mirror),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--reload_interval",
        str(args.interval),
        "--load_fast=false",
        "--detect_file_replacement=true",
    ]
    refresh()
    while True:
        with subprocess.Popen(command) as viewer:
            try:
                while True:
                    try:
                        code = viewer.wait(timeout=args.interval)
                    except subprocess.TimeoutExpired:
                        if refresh():
                            break  # Forget any archived curves in the viewer's cache.
                    else:
                        LOGGER.error("TensorBoard exited with status %s", code)
                        return 1
            finally:
                viewer.terminate()
                try:
                    viewer.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    viewer.kill()


if __name__ == "__main__":
    raise SystemExit(main())
