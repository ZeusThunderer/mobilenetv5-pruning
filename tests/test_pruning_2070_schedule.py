import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pruning_2070_schedule as schedule


@pytest.mark.parametrize(
    ("bench_status", "slowdown", "compare"),
    [
        ("complete", 0.05, True),
        ("complete", 0.051, False),
        ("primary_overlap_unverified", None, False),
        ("diagnostics_only", 0.07, False),
    ],
)
def test_comparison_uses_benchmark_parent_and_batch_only_after_measured_overlap(
    tmp_path, monkeypatch, bench_status, slowdown, compare,
):
    accepted = tmp_path / "production" / "accepted.json"
    out = tmp_path / "session"
    monkeypatch.setattr(schedule, "wait_for_baseline", lambda _: {"img_s": 160})
    commands = []

    def run(*argv):
        commands.append(argv)
        target = Path(argv[argv.index("--out") + 1])
        target.mkdir()
        if argv[0] == "benchmark":
            parent = target / "parent"
            parent.mkdir()
            trial = {"status": "complete", "microbatch": 8, "workers": 1, "img_s": 30,
                     "overlap": {"slowdown": slowdown} if slowdown is not None else None}
            result = {"status": bench_status, "parent": str(parent), "attempts": [trial]}
        else:
            result = {"status": "complete"}
        (target / "result.json").write_text(json.dumps(result))
        return 0

    monkeypatch.setattr(schedule, "run_worker", run)
    assert schedule.run_session(accepted, out, 500) == 0
    assert commands[0] == ("benchmark", "--accepted", accepted, "--out", out / "benchmark", "--steps", 100)
    if compare:
        assert commands[1] == (
            "compare", "--checkpoint", out / "benchmark" / "parent",
            "--primary-campaign", accepted.parent, "--out", out / "lr_comparison",
            "--microbatch", 8, "--workers", 1, "--steps", 500,
        )
    else:
        assert len(commands) == 1


def test_missing_warm_primary_baseline_does_not_launch_the_worker(tmp_path, monkeypatch):
    out = tmp_path / "session"
    monkeypatch.setattr(schedule, "wait_for_baseline", lambda _: None)
    monkeypatch.setattr(schedule, "run_worker", lambda *_: pytest.fail("worker started without warm baseline"))
    assert schedule.run_session(tmp_path / "production" / "accepted.json", out, 500) == 0
    assert json.loads((out / "result.json").read_text())["status"] == "no_warm_primary_baseline"
