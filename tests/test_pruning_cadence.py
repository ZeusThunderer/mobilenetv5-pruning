import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pruning_cadence import compare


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
