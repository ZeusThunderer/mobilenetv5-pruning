"""Observe one metered worker and its actual training or checkpoint progress."""

import json
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from statistics import median

ACTIVE_ARM = ContextVar("bounded_pruning_active_arm", default=None)


@dataclass(frozen=True)
class ActiveArm:
    path: Path
    parent: str
    label: str
    on_metric: Callable[[dict], None] | None = None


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
                       "pid_start": process_stamp(pid)}
        self.start = self.last = time.monotonic()
        self.intervals = []
        self.signature = ()
        self.metrics = self.run = self.output = None
        if script == "scripts/train.py" and (run := next((a[4:] for a in args if a.startswith("run=")), None)):
            self.run = Path("runs") / run
            self.metrics = self.run / "metrics.jsonl"
            self.result["phase"] = "control" if "_control" in run else "training"
        else:
            if "--output" in args:
                self.output = Path(args[args.index("--output") + 1])
            self.result["phase"] = "calibration"
        self.signature = self.files()
        self.record_metric(state="running", next_action="wait for a new metric or checkpoint")

    def files(self):
        if self.run is not None:
            watched = [self.metrics, self.run / "ckpt" / "latest"]
            watched += list((self.run / "ckpt").glob(".step_*.tmp/*"))
        elif self.output is not None:
            watched = [self.output, self.output.with_suffix(".partial")]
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
        if self.metrics is not None and self.metrics.is_file():
            with self.metrics.open("rb") as f:
                f.seek(max(0, self.metrics.stat().st_size - 65536))
                rows = f.read().splitlines(keepends=True)
            for line in reversed(rows):
                if line.endswith(b"\n"):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    return {k: row[k] for k in ("kind", "step", "t", "loss", "top1") if k in row}
        return None

    def save(self, **values):
        self.result.update(values)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.result, indent=2))
        tmp.replace(self.path)

    def record_metric(self, **values):
        previous = self.result.get("last_metric")
        metric = self.last_metric()
        self.save(last_metric=metric, **values)
        if self.on_metric is not None and metric is not None and metric != previous:
            self.on_metric(metric)

    def check(self):
        now = time.monotonic()
        signature = self.files()
        if signature != self.signature:
            self.signature = signature
            self.intervals.append(now - self.last)
            self.last = now
            self.record_metric(last_progress_at=time.time())
        limit = max(900., 2 * median(self.intervals[-10:])) if self.intervals else 1800.
        if now - self.last > limit:
            self.save(state="stalled", idle_seconds=now-self.last, next_action="stop child and resume from its checkpoint")
            raise WorkerStalled(f"{self.result['phase']} worker {self.result['pid']} stalled for {now-self.last:.0f}s")

    def finished(self, returncode):
        self.save(state="finished", returncode=returncode, last_metric=self.last_metric(),
                  finished_at=time.time(), next_action="read the completed branch receipt")
