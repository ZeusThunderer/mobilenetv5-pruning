"""Overlap the CPU checkpoint scan with a running matched control."""

import json
import os
import subprocess
import sys
import time
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path


class CandidateDoseVerification:
    def __init__(self, plan, state, stage, checkpoint):
        self.deadline = plan["deadline"]
        self.start = stage.start
        self.files = (checkpoint / "model.pt", checkpoint / "halt.pt",
                      Path(plan["parent"]) / "halt.pt", checkpoint.parents[1] / "metrics.jsonl")
        self.request = json.dumps({"plan": plan, "live_weights": state["live_weights"], "stage": asdict(stage),
                                   "checkpoint": str(checkpoint)})
        self.attempted = False
        self.process = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

    def signature(self):
        return tuple((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                     for info in (path.stat() for path in self.files))

    def observe(self, metric):
        # Leave process startup and periodic checkpoint writes clear of the disk scan.
        if (self.attempted or not self.start + 750 <= metric["step"] < self.start + 1500
                or self.deadline - time.time() <= 180):
            return
        try:
            lines = Path("/proc/meminfo").read_text().splitlines()
            available = next(int(line.split()[1]) for line in lines if line.startswith("MemAvailable:"))
            if available < 9 * 2**20:
                return
            self.attempted = True
            self.origin = self.signature()
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            command = ["nice", "-n", "15", "ionice", "-c", "3", sys.executable, "-u", __file__, self.request]
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, env=env, text=True)
        except (OSError, ValueError, StopIteration):
            return

    def stop(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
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


if __name__ == "__main__":
    from pruning_progressive import Stage, verify_dose

    request = json.loads(sys.argv[1])
    with redirect_stdout(sys.stderr):
        result = verify_dose(request["plan"], {"live_weights": request["live_weights"]}, Stage(**request["stage"]),
                             Path(request["checkpoint"]))
    print(json.dumps(result))
