import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pruning_cadence import (
    CONFIG,
    branch_overrides,
    compare,
    next_experiment,
    reuse_control,
)

from sparsify.train.config import load, to_dict


@pytest.mark.parametrize(
    ("losses", "expected"),
    [
        ((0.682, 0.684, 0.687), (True, True)),
        ((0.682, 0.686, 0.687), (True, False)),
        ((0.687, 0.692, 0.693), (False, False)),
    ],
)
def test_cadence_requires_both_holdout_gates(losses, expected):
    steps = (190500, 190750, 191000)
    control = {
        step: {"loss": loss, "top1": 0.839}
        for step, loss in zip(steps, (0.679, 0.680, 0.683), strict=True)
    }
    cut = {
        step: {"loss": loss, "top1": 0.8351}
        for step, loss in zip(steps, losses, strict=True)
    }
    result = compare(cut, control, 191000)
    assert (result["absolute"], result["paired"]) == expected
    assert result["passed"] == all(expected)
    del cut[190750]
    assert compare(cut, control, 191000) == {"complete": False, "passed": False}


def test_next_experiment_uses_comparable_passing_window():
    rate = "accepted_weights_per_hour_including_2488s_gradient"
    result = {
        "control": {"2000": {"passed": False}, "3000": {"passed": False}},
        "staged": {"endpoints": {"2000": {rate: 3e6}, "3000": {rate: 2e6}}},
        "once": {"endpoints": {"3000": {rate: None}}},
    }
    assert next_experiment(result) == "retune_control"
    result["control"]["3000"]["passed"] = True
    assert next_experiment(result) == "repeat_staged_from_accepted_checkpoint"
    result["once"]["endpoints"]["3000"][rate] = 2.1e6
    assert next_experiment(result) == "repeat_once_from_accepted_checkpoint"
    result["staged"]["endpoints"]["3000"][rate] = None
    result["once"]["endpoints"]["3000"][rate] = None
    assert next_experiment(result) == "screen_weight_outliers"


def test_reuse_only_accepts_a_matched_complete_control(tmp_path):
    import json

    source = tmp_path / "parent"
    control = tmp_path / "control"
    control.mkdir()
    config = to_dict(
        load(CONFIG, branch_overrides(control.name) + [f"init.ckpt={source}"])
    )
    cfg = control / "config.json"
    cfg.write_text(json.dumps(config))
    rows = [
        {"step": step, "kind": "holdout", "top1": 0.84, "loss": 0.68}
        for step in (190500, 190750, 191000, 191500, 191750, 192000)
    ]
    (control / "metrics.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    for step in (191000, 192000):
        checkpoint = control / "ckpt" / f"step_{step:08d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "meta.json").write_text(json.dumps({"step": step}))
        for name in ("model", "optimizer", "scheduler", "collector", "halt"):
            (checkpoint / f"{name}.pt").touch()

    assert reuse_control(control, source, 189000) == {row["step"]: row for row in rows}
    config["optim"]["lr"] *= 2
    cfg.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="different inputs"):
        reuse_control(control, source, 189000)
