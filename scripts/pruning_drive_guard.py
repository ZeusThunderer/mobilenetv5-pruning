"""Operator-started WSL recovery for the D: checkpoint volume until the defense cutoff.

Run with the system Python in isolated mode. This helper never invokes the trainer,
changes the controller cursor, detaches a busy volume or restarts WSL.
"""

import argparse
import errno
import os
import stat
import subprocess
import tempfile
import time
from pathlib import Path

DRIVE = Path("/mnt/d")
CAMPAIGN = Path("efficient-nn-runs/week_moving_production")
DEADLINE = 1797613200
DISCONNECTED = {errno.EIO, errno.ENOTCONN, errno.ESTALE, errno.ENODEV}


def volume_id(path):
    """Only recognize a single Windows D: mount, including a disconnected 9p session."""
    entries = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields = left.split()
        if fields[4] != str(path):
            continue
        filesystem, source = right.split()[:2]
        if (fields[3] != "/" or filesystem not in ("9p", "drvfs")
                or source.upper() not in ("D:", r"D:\134", "D:\\")):
            raise RuntimeError(f"Unexpected filesystem at {path}")
        entries.append(fields[0])
    if len(entries) > 1:
        raise RuntimeError(f"Stacked mounts at {path}")
    return entries[0] if entries else None


def needs_recovery():
    current = volume_id(DRIVE)
    if current is None:
        return True
    try:
        os.statvfs(DRIVE)
        DRIVE.stat()
    except OSError as error:
        if error.errno in DISCONNECTED:
            return True
        raise
    return False


def command(*args):
    subprocess.run(args, check=True, timeout=30, cwd="/", env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"})


def verify_volume(path):
    if volume_id(path) is None:
        raise RuntimeError(f"Missing D: mount at {path}")
    os.statvfs(path)
    for name in ("accepted.json", "settings.json", "compute.json"):
        entry = (path / CAMPAIGN / name).lstat()
        if not stat.S_ISREG(entry.st_mode) or entry.st_size <= 0:
            raise RuntimeError(f"Missing campaign record {name}")


def recover():
    """Verify a new session before touching the old one. Never force or lazy-unmount."""
    original = volume_id(DRIVE)
    if not needs_recovery():
        return False
    probe = Path(tempfile.mkdtemp(prefix="pruning-drive-", dir="/run"))
    try:
        command("/usr/bin/mount", "-t", "drvfs", "-o", "uid=1000,gid=1000", "D:", str(probe))
        verify_volume(probe)
        if time.time() >= DEADLINE or volume_id(DRIVE) != original or not needs_recovery():
            return False
        if original is not None:
            command("/usr/bin/umount", "-ci", str(DRIVE))
        if (volume_id(DRIVE) is not None or not stat.S_ISDIR(DRIVE.lstat().st_mode)
                or DRIVE.resolve(strict=True) != DRIVE or any(DRIVE.iterdir())):
            raise RuntimeError("The D: mount point is not an empty directory")
        command("/usr/bin/mount", "--bind", str(probe), str(DRIVE))
        verify_volume(DRIVE)
        return True
    finally:
        if volume_id(probe) is not None:
            command("/usr/bin/umount", "-ci", str(probe))
        probe.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Stay in the foreground until 18 December, 20:00 MSK")
    parser.add_argument("--status", action="store_true", help="Check the mount without changing anything")
    args = parser.parse_args()
    if args.status:
        print("D: unavailable" if needs_recovery() else "D: available")
        return
    if os.geteuid() != 0:
        raise SystemExit("Reconnecting DrvFS needs operator authorization as root in Debian.")
    if time.time() >= DEADLINE:
        raise SystemExit("The campaign allocation has ended.")
    while time.time() < DEADLINE:
        try:
            if recover():
                print("Verified and reconnected the D: checkpoint drive.", flush=True)
            elif not args.watch:
                print("The mount did not need replacement.", flush=True)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            if not args.watch:
                raise
            print(f"D: recovery deferred. {error}", flush=True)
        if not args.watch:
            return
        time.sleep(min(60, max(0, DEADLINE - time.time())))


if __name__ == "__main__":
    main()
