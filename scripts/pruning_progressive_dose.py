"""Verify and stage a moving endpoint while its matched control trains."""

import json
import mmap
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, redirect_stdout, suppress
from dataclasses import asdict
from pathlib import Path
from select import select


def enough_background_memory(minimum_gib=9):
    lines = Path("/proc/meminfo").read_text().splitlines()
    return next(int(line.split()[1]) for line in lines if line.startswith("MemAvailable:")) >= minimum_gib * 2**20


def background_command(*args):
    return ["nice", "-n", "15", "ionice", "-c", "3", sys.executable, "-u", __file__, *args]


def background_environment():
    return {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


class BranchPages:
    """Keep an immutable branch source warm for its next reader."""

    def __init__(self, source, cache, deadline, *, window=None):
        self.source, self.cache = source, cache
        self.deadline, self.window = deadline, window
        self.process = None
        self.attempted = False

    def observe(self, metric):
        if self.window is not None and metric["kind"] == "train" and self.window[0] <= metric["step"] <= self.window[1]:
            self.start()

    def start(self):
        if self.attempted or self.deadline - time.time() <= 180:
            return
        try:
            if enough_background_memory():
                self.attempted = True
                expires = min(self.deadline, time.time() + 900.)
                command = background_command("--hold-parent", str(self.source), str(self.cache), str(expires))
                self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                env=background_environment(), text=True)
        except (OSError, ValueError, StopIteration):
            pass

    def ready(self):
        process = self.process
        try:
            if process is not None and process.poll() is None and select([process.stdout], [], [], 0)[0]:
                return json.loads(process.stdout.readline())
        except (OSError, ValueError):
            pass
        self.close()
        return None

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        with suppress(OSError):
            process.stdin.close()
        try:
            try:
                process.wait(timeout=.25)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=.25)
        except subprocess.TimeoutExpired:
            self.process = process
        except OSError:
            pass
        with suppress(OSError):
            process.stdout.close()


def hold_branch_pages(source, cache, deadline):
    from sparsify.train.branch_cache import (
        cached_branch_files,
        windows_branch_identity,
    )

    source = source.resolve(strict=True)
    origin = windows_branch_identity(source)
    if not origin or cached_branch_files(source, cache, populate=False):
        return 0
    started = time.monotonic()
    read_until = started + 45.
    with ExitStack() as stack:
        # Give the largest component the most recent page-cache references.
        for name in ("halt.pt", "optimizer.pt"):
            handle = stack.enter_context((source / name).open("rb"))
            info = os.fstat(handle.fileno())
            if [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns] != origin[name]:
                return 0
            mapping = stack.enter_context(mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ))
            block = 64 * 2**20
            for offset in range(0, len(mapping), block):
                # Bound optional reads independently of the lease so they yield to the candidate save.
                if (time.monotonic() >= read_until or time.time() >= deadline or select([sys.stdin], [], [], 0)[0]
                        or not enough_background_memory(7)):
                    return 0
                mapping[offset:offset + block:mmap.PAGESIZE]
        if windows_branch_identity(source) != origin:
            return 0
        print(f"Warmed parent mask and optimizer at {source.name} in {time.monotonic() - started:.1f}s", file=sys.stderr, flush=True)
        print(json.dumps({"source": str(source), "files": origin}), flush=True)
        select([sys.stdin], [], [], max(0., deadline - time.time()))
    return 0


def dose_files(checkpoint, parent):
    return (checkpoint / "model.pt", checkpoint / "halt.pt",
            Path(parent) / "halt.pt", checkpoint.parents[1] / "metrics.jsonl")


def file_identities(files):
    return tuple((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                 for info in (path.stat() for path in files))


def verify_rejected_dose(verify, plan, state, stage, checkpoint, *, endpoint):
    """Reuse an earlier physical scan when reopening a rejected endpoint."""
    from fast_pruning import record
    from pruning_sustained import recipe_digest

    files = dose_files(checkpoint, plan["parent"])
    try:
        identity = file_identities(files)
    except FileNotFoundError:
        return verify(plan, state, stage, checkpoint, endpoint=endpoint)
    receipt = checkpoint.parents[1] / f"rejected_dose_{endpoint:08d}.json"
    key = recipe_digest({"plan": plan, "live_weights": state["live_weights"], "stage": asdict(stage),
                         "checkpoint": str(checkpoint), "endpoint": endpoint, "files": identity})
    try:
        saved = json.loads(receipt.read_bytes()) if receipt.resolve() == receipt else None
    except (OSError, ValueError):
        saved = None
    if isinstance(saved, dict) and saved.get("inputs_sha256") == key:
        counts = saved.get("counts")
        if (isinstance(counts, list) and len(counts) == 2 and all(type(value) is int and value >= 0 for value in counts)
                and file_identities(files) == identity):
            return tuple(counts)
    counts = verify(plan, state, stage, checkpoint, endpoint=endpoint)
    if file_identities(files) != identity:
        raise ValueError("The rejected checkpoint changed during physical dose verification")
    if all(value >= 0 for value in counts) and receipt.resolve() == receipt:
        try:
            record(receipt, {"inputs_sha256": key, "counts": counts})
        except OSError:
            pass
    return counts


class CandidateDoseVerification:
    def __init__(self, plan, state, stage, checkpoint, *, prefetch_cache=None):
        self.deadline = plan["deadline"]
        self.start = stage.start
        duration = stage.end - stage.start
        # A compact control can be saving its terminal checkpoint at +1,250.
        if duration <= 1750:
            self.dose_window = (300, 650)
            self.prefetch_window = (550, 900)
            self.prefetch_stop = min(duration, plan.get("checkpoint_every", duration)) - 200
        else:
            self.dose_window = (750, 1500)
            self.prefetch_window = (1050, 1450)
            self.prefetch_stop = 1800
        self.checkpoint = checkpoint
        self.files = dose_files(checkpoint, plan["parent"])
        self.request = json.dumps({"plan": plan, "live_weights": state["live_weights"], "stage": asdict(stage),
                                   "checkpoint": str(checkpoint)})
        self.attempted = False
        self.process = None
        self.prefetch_cache = prefetch_cache
        self.prefetch_process = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop_prefetch()
        self.stop()

    def signature(self):
        return file_identities(self.files)

    def observe(self, metric):
        step = metric["step"]
        self.observe_dose(step)
        if self.prefetch_cache is not None:
            self.observe_prefetch(step)

    def observe_dose(self, step):
        # Leave process startup and periodic checkpoint writes clear of the disk scan.
        first, last = self.dose_window
        if (self.attempted or not first <= step - self.start < last
                or self.deadline - time.time() <= 180):
            return
        try:
            if not enough_background_memory():
                return
            self.attempted = True
            self.origin = self.signature()
            self.process = subprocess.Popen(background_command(self.request), stdout=subprocess.PIPE,
                                            env=background_environment(), text=True)
        except (OSError, ValueError, StopIteration):
            return

    def observe_prefetch(self, step):
        # Stop well before the checkpoint write and leave the verification read isolated.
        offset = step - self.start
        if offset >= self.prefetch_stop or self.deadline - time.time() <= 180:
            self.stop_prefetch()
            return
        first, last = self.prefetch_window
        if (self.prefetch_process is not None or not first <= offset < last
                or self.process is not None and self.process.poll() is None):
            return
        try:
            if enough_background_memory():
                self.prefetch_process = subprocess.Popen(
                    background_command("--stage-branch", str(self.checkpoint), str(self.prefetch_cache)),
                    env=background_environment(),
                )
        except (OSError, ValueError, StopIteration):
            return

    def stop_prefetch(self):
        process, self.prefetch_process = self.prefetch_process, None
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=.25)
            except subprocess.TimeoutExpired:
                # The speculative lock is separate even if a 9p read remains uninterruptible.
                process.kill()
                process.poll()

    def stop(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.poll()
        self.process.stdout.close()

    def verified(self):
        if self.process is not None and self.process.poll() == 0:
            try:
                result = json.loads(self.process.stdout.read())
                if len(result) == 2 and all(type(value) is int for value in result) and self.signature() == self.origin:
                    print("Reused the candidate dose verification completed during the matched control", flush=True)
                    return tuple(result)
            except (OSError, ValueError, TypeError):
                pass
        self.stop()
        return None


def stage_candidate(checkpoint, cache):
    from sparsify.train.branch_cache import cached_branch_files, prefetch_cache_path

    start = time.monotonic()
    try:
        files = cached_branch_files(checkpoint, prefetch_cache_path(cache))
    except (OSError, ValueError, KeyboardInterrupt):
        return 1
    if not files:
        return 1
    print(f"Prefetched verified branch files for {checkpoint} in {time.monotonic() - start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--stage-branch":
        raise SystemExit(stage_candidate(Path(sys.argv[2]), Path(sys.argv[3])))
    if sys.argv[1] == "--hold-parent":
        raise SystemExit(hold_branch_pages(Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])))
    from pruning_progressive import Stage, verify_dose

    request = json.loads(sys.argv[1])
    with redirect_stdout(sys.stderr):
        result = verify_dose(request["plan"], {"live_weights": request["live_weights"]}, Stage(**request["stage"]),
                             Path(request["checkpoint"]))
    print(json.dumps(result))
