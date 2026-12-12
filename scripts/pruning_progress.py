"""Observe one metered worker and its actual training or checkpoint progress."""

import errno
import json
import os
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from statistics import median

ACTIVE_ARM = ContextVar("bounded_pruning_active_arm", default=None)
CALIBRATION_RESTORE_SUFFIX = ".restore.json"


@dataclass(frozen=True)
class ActiveArm:
    path: Path
    parent: str
    label: str
    on_metric: Callable[[dict], None] | None = None
    native_branch_cache: Path | None = None
    resident_branch: dict | None = None
    watch_terminal_from: int | None = None


class WorkerStalled(RuntimeError):
    """A live worker stopped writing metrics and checkpoints."""


def process_stamp(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


class WorkerProgress:
    def __init__(self, path, parent, label, script, args, pid, *, on_metric=None):
        self.path = path
        self.on_metric = on_metric
        self.result = {"parent": parent, "arm": label, "pid": pid, "started_at": time.time(),
                       "pid_start": process_stamp(pid), "state": "running",
                       "next_action": "wait for a new metric or checkpoint"}
        self.start = self.last = time.monotonic()
        self.intervals = []
        self.signature = ()
        self.metrics = self.run = self.output = self.restore = None
        if script == "scripts/train.py" and (run := next((a[4:] for a in args if a.startswith("run=")), None)):
            self.run = Path("runs") / run
            self.metrics = self.run / "metrics.jsonl"
            self.result["phase"] = "control" if "_control" in run else "training"
        else:
            if "--output" in args:
                self.output = Path(args[args.index("--output") + 1])
                if "--report-restore" in args:
                    self.restore = self.output.with_suffix(CALIBRATION_RESTORE_SUFFIX)
            self.result["phase"] = "calibration"
        self.record_metric()

    def files(self):
        if self.run is not None:
            watched = [self.metrics, self.run / "ckpt" / "latest"]
            watched += list((self.run / "ckpt").glob(".step_*.tmp/*"))
        elif self.output is not None:
            watched = [self.output, self.output.with_suffix(".partial")]
            if self.restore is not None:
                watched.append(self.restore)
        else:
            watched = []
        values = []
        for path in watched:
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            values.append((str(path), stat.st_size, stat.st_mtime_ns))
        return tuple(sorted(values))

    def last_metric(self):
        if self.restore is not None:
            try:
                row = json.loads(self.restore.read_bytes())
            except (FileNotFoundError, ValueError):
                return None
            if (isinstance(row, dict) and row.get("pid") == self.result["pid"]
                    and row.get("parent") == self.result["parent"] and row.get("kind") == "calibration_restored"
                    and type(row.get("step")) is int and type(row.get("t")) in (int, float)
                    and row["t"] >= self.result["started_at"]):
                return {key: row[key] for key in ("kind", "step", "t")}
            return None
        if self.metrics is None:
            return None
        try:
            with self.metrics.open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
                rows = stream.read().splitlines(keepends=True)
        except FileNotFoundError:
            return None
        for line in reversed(rows):
            if line.endswith(b"\n"):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                return {k: row[k] for k in ("kind", "step", "t", "loss", "top1") if k in row}
        return None

    def save(self, **values):
        result = {**self.result, **values}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(self.path)
        self.result = result

    def record_metric(self, *, changed_only=False, **values):
        previous = self.result.get("last_metric")
        try:
            signature = self.files()
            if changed_only and signature == self.signature:
                return False
            metric = self.last_metric() or previous
            self.save(last_metric=metric, **values)
        except OSError as error:
            if error.errno != errno.ENODATA:
                raise
            # DrvFS can briefly return ENODATA while a live file is changing.
            # Retry at the next observation without moving the progress clock.
            return False
        self.signature = signature
        if self.on_metric is not None and self.result["state"] == "running" and metric is not None and metric != previous:
            self.on_metric(metric)
        return True

    def check(self):
        now = time.monotonic()
        if self.record_metric(changed_only=True, last_progress_at=time.time()):
            self.intervals.append(now - self.last)
            self.last = now
        limit = max(900., 2 * median(self.intervals[-10:])) if self.intervals else 1800.
        if now - self.last > limit:
            self.record_metric(state="stalled", idle_seconds=now-self.last,
                               next_action="stop child and resume from its checkpoint")
            raise WorkerStalled(f"{self.result['phase']} worker {self.result['pid']} stalled for {now-self.last:.0f}s")

    def finished(self, returncode):
        self.record_metric(state="finished", returncode=returncode, finished_at=time.time(),
                           next_action="read the completed branch receipt")
