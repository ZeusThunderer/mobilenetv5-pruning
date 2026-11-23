"""Persist occupied compute time across campaign invocations on one GPU."""

import fcntl
import json
import logging
import math
import os
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

LOGGER = logging.getLogger(__name__)


def _seconds(value, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


class ComputeBudget:
    """Charge only time spent inside this context, using a shared ledger path.

    Enter while campaign work occupies the card. Normal exit and Python exceptions
    persist the full charge. Abrupt process death can lose the last heartbeat
    interval (60 seconds by default), plus any scheduling or storage delays.
    Successful explicit checkpoints shorten that interval.
    """

    def __init__(
        self,
        path: Path,
        limit_seconds: float,
        *,
        initial_charge_seconds: float = 0,
        heartbeat_seconds: float = 60,
    ):
        self.path = Path(path).resolve()
        self.limit_seconds = _seconds(limit_seconds, "limit_seconds")
        self._initial = _seconds(initial_charge_seconds, "initial_charge_seconds")
        self._interval = _seconds(heartbeat_seconds, "heartbeat_seconds")
        if self._interval == 0:
            raise ValueError("heartbeat_seconds must be positive")
        self._started = None
        self._stop = Event()
        self._write_lock = Lock()

    def __enter__(self):
        if self._started is not None:
            raise RuntimeError("Compute budget is already active")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_name(f"{self.path.name}.lock")
        lease = lock_path.open("a")
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            lease.close()
            raise
        self._lease = lease
        try:
            try:
                saved = json.loads(self.path.read_text())
            except FileNotFoundError:
                self._prior = self._initial
                self._store(self._prior)
            else:
                self._prior = _seconds(
                    saved.get("occupied_seconds") if isinstance(saved, dict) else None,
                    "occupied_seconds",
                )
            self._started = monotonic()
            self._stop.clear()
            self._thread = Thread(target=self._heartbeat, daemon=True)
            self._thread.start()
        except BaseException:
            self._started = None
            self._lease.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        try:
            self._thread.join()
            self.checkpoint()
        except OSError as error:
            if exc is None:
                raise
            exc.add_note(f"Could not checkpoint compute budget: {error}")
        finally:
            self._started = None
            self._lease.close()

    def _occupied(self) -> float:
        if self._started is None:
            raise RuntimeError("Compute budget is inactive")
        return self._prior + (monotonic() - self._started)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.limit_seconds - self._occupied())

    def checkpoint(self) -> float:
        """Persist current occupied time and return the remaining allowance."""
        with self._write_lock:
            occupied = self._occupied()
            self._store(occupied)
            return max(0.0, self.limit_seconds - occupied)

    def _store(self, occupied: float) -> None:
        staged = self.path.with_name(f".{self.path.name}.tmp")
        with staged.open("w") as file:
            json.dump({"occupied_seconds": occupied}, file)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        staged.replace(self.path)

    def _heartbeat(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.checkpoint()
            except OSError:
                LOGGER.exception("Could not checkpoint compute budget at %s", self.path)
