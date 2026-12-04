"""The archived replay counts only the first eligible attempt of a cycle."""

import json
import subprocess
import sys
from pathlib import Path


def test_recovered_attempt_replaces_the_recorded_retry(tmp_path):
    def write_json(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def write_run(name, steps, losses, start_time, *, initial_compression, top1s=None):
        run = tmp_path / name
        run.mkdir()
        metrics = []
        for step, loss, top1 in zip(
            steps, losses, top1s or [0.84] * len(steps), strict=True
        ):
            metrics.append(
                {
                    "step": step,
                    "kind": "holdout",
                    "t": start_time + step,
                    "loss": loss,
                    "top1": top1,
                }
            )
            metrics.append(
                {
                    "step": step,
                    "kind": "sparsity",
                    "compression": initial_compression if step == 10000 else 1.2,
                }
            )
        (run / "metrics.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in metrics)
        )

    cycle = tmp_path / "cycle_001"
    write_json(
        cycle / "settings.json",
        {"mode": "moving", "max_loss": 0.69, "min_top1": 0.835},
    )
    write_json(
        cycle / "attempt_0/result.json",
        {"reason": "holdout_floor", "run": "fast_c001_a0_ext"},
    )
    write_json(
        cycle / "accepted.json",
        {
            "attempt": 1,
            "step": 12000,
            "holdout": {"t": 16000},
            "net_removed": 100,
            "cycle_compute_seconds": 6000,
        },
    )
    base_steps = [10000, 11250, 11500, 11750, 12000]
    write_run(
        "fast_c001_a0",
        base_steps,
        [0.68, 0.68, 0.68, 0.68, 0.72],
        0,
        initial_compression=1.1,
    )
    write_run(
        "fast_c001_a0_ext",
        [12000, 12500, 12750, 13000],
        [0.68] * 4,
        500,
        initial_compression=1.2,
        top1s=[0.84, 0.8349, 0.84, 0.84],
    )
    write_run(
        "fast_c001_a1",
        base_steps,
        [0.68] * 5,
        4000,
        initial_compression=1.1,
    )

    script = Path(__file__).resolve().parents[1] / "scripts/replay_pruning_windows.py"
    result = subprocess.run(
        [sys.executable, str(script), str(tmp_path), "--through-cycle", "1"],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(result.stdout)
    replay = report["replay"]
    assert replay["observed_steps"] == 5000
    assert replay["replayed_steps"] == 1750
    assert replay["steps_saved"] == 3250
    assert replay["estimated_seconds_saved"] == 4250
    assert [(row["cycle"], row["attempt"]) for row in replay["recovered_attempts"]] == [
        (1, 0)
    ]
    assert [
        (row["cycle"], row["attempt"], row["failing_step"])
        for row in report["one_image_only_rejections"]
    ] == [(1, 0, 12500)]
