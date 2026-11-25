"""Wait for warm 5070 Ti training, benchmark the 2070, then conditionally compare recovery LRs."""

import argparse
import json
import math
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from fast_pruning import record
from pruning_2070 import SAMPLE_SECONDS, SLOWDOWN_LIMIT, cancel, primary_baseline

BASELINE_WAIT_SECONDS = 10 * 60


def wait_for_baseline(campaign):
    deadline = time.monotonic() + BASELINE_WAIT_SECONDS
    while True:
        baseline = primary_baseline(None, campaign, now=time.time())
        if baseline:
            return baseline
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(SAMPLE_SECONDS, remaining))


def run_worker(*argv):
    command = [sys.executable, "-u", "scripts/pruning_2070.py", *map(str, argv)]
    with subprocess.Popen(command) as process:
        try:
            return process.wait()
        except KeyboardInterrupt:
            with suppress(ProcessLookupError):
                process.terminate()
            process.wait()
            raise


def run_session(accepted, out, steps):
    accepted, out = accepted.resolve(), out.resolve()
    campaign = accepted.parent
    if out.is_relative_to(campaign):
        raise ValueError("Choose an isolated output directory outside the production campaign")
    out.mkdir(parents=True, exist_ok=False)
    state_path = out / "result.json"
    state = {"status": "waiting_for_primary", "accepted": str(accepted), "advisory_only": True}
    record(state_path, state)
    print("Waiting up to 10 minutes for warm 5070 Ti training", flush=True)

    baseline = wait_for_baseline(campaign)
    if baseline is None:
        record(state_path, state | {"status": "no_warm_primary_baseline"})
        print("No warm 5070 Ti baseline was measured", flush=True)
        return 0

    benchmark = out / "benchmark"
    benchmark_result = benchmark / "result.json"
    state.update(status="benchmarking", warm_baseline=baseline, benchmark=str(benchmark_result))
    record(state_path, state)
    code = run_worker("benchmark", "--accepted", accepted, "--out", benchmark, "--steps", 100)
    if code:
        record(state_path, state | {"status": "benchmark_failed", "worker_exit_code": code})
        return code

    measured = json.loads(benchmark_result.read_text())
    attempts = measured["attempts"]
    last = attempts[-1] if attempts else {}
    overlap = last.get("overlap") or {}
    slowdown = overlap.get("slowdown")
    if (
        measured["status"] != "complete" or last.get("status") != "complete"
        or slowdown is None or not math.isfinite(slowdown) or slowdown > SLOWDOWN_LIMIT
    ):
        record(state_path, state | {"status": "comparison_skipped", "benchmark_status": measured["status"]})
        print(f"LR comparison skipped after benchmark status {measured['status']} and slowdown {slowdown}", flush=True)
        return 0

    comparison = out / "lr_comparison"
    comparison_result = comparison / "result.json"
    state.update(status="comparing", comparison=str(comparison_result))
    record(state_path, state)
    code = run_worker(
        "compare", "--checkpoint", Path(measured["parent"]), "--primary-campaign", campaign, "--out", comparison,
        "--microbatch", last["microbatch"], "--workers", last["workers"], "--steps", steps,
    )
    status = json.loads(comparison_result.read_text())["status"] if comparison_result.is_file() else "comparison_failed"
    record(state_path, state | {"status": status, "worker_exit_code": code})
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accepted", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New session directory outside the production campaign")
    parser.add_argument("--steps", type=int, default=500, help="Optimizer steps per LR arm")
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 250:
        parser.error("LR comparison steps must be a positive multiple of 250")
    signal.signal(signal.SIGTERM, cancel)
    try:
        return run_session(args.accepted, args.out, args.steps)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
