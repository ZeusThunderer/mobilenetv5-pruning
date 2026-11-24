import json
from pathlib import Path

from sparsify.train.recovery import RecoveryGate


def observed():
    losses = [0.696885, 0.697018, 0.689528, 0.691251, 0.690709, 0.686516]
    top1s = [0.8345, 0.8369, 0.8405, 0.8398, 0.8402, 0.8383]
    return {
        i * 250: {"loss": ce, "top1": top1}
        for i, (ce, top1) in enumerate(zip(losses, top1s, strict=True))
    }


def test_actual_cadence_trajectory_and_limits():
    baseline = RecoveryGate(500, 0.690, 0.835, 1250)
    trial = RecoveryGate(500, 0.690, 0.835, 1250, window_trial=True)
    rows = observed()
    assert baseline.decision(rows, 0, 1000, 250)["status"] == "trend_stop"
    decision = trial.decision(rows, 0, 1000, 250)
    assert decision["status"] == "continue" and decision["window_trial"]
    assert trial.decision(rows, 0, 1250, 250)["status"] == "passed"
    # At a later offset, the same shape does not earn another diagnostic interval.
    assert trial.decision({s + 250: r for s, r in rows.items()}, 0, 1250, 250)["status"] == "trend_stop"
    rows[1000]["top1"] = 0.834
    assert not trial.decision(rows, 0, 1000, 250).get("window_trial")


def test_single_trial_is_spent_only_on_logged_extra_interval(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import fast_pruning as fast

    root = tmp_path
    source = root / "source"
    state = {"cycle": 0}
    values = {"dynamic_recovery": {"max_steps": 1750, "window_trial": True},
              "max_loss": .69, "min_top1": .835}

    def plan(cycle):
        work = root / f"cycle_{cycle:03d}" / "attempt_0"
        work.mkdir(parents=True)
        return fast.recovery_horizon(root, work, state, source, 0, values, 0, .003)

    current = plan(1)
    assert current["window_trial"] is True
    run = root / "fast_test_ext"
    run.mkdir()
    rows = observed()
    log = [{"kind": "holdout", "step": s, **r} for s, r in rows.items()]
    log_path = run / "metrics.jsonl"
    log_path.write_text("\n".join(json.dumps(row) for row in log) + "\n")
    marker = root / "recovery_window_trial.json"
    fast.record_window_trial(root, current, run)
    assert not marker.exists()
    gate = RecoveryGate(500, .69, .835, 1250, window_trial=True)
    decision = gate.decision(rows, 0, 1000, 250)
    log.append({"kind": "recovery_decision", "step": 1000, **decision})
    log_path.write_text("\n".join(json.dumps(row) for row in log) + "\n")
    fast.record_window_trial(root, current, run)
    assert json.loads(marker.read_text())["passed_after_250"] is True
    fast.record_window_trial(root, current, run)
    state["cycle"] += 1
    assert plan(2)["window_trial"] is False
