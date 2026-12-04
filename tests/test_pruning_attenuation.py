import json
from types import SimpleNamespace

import pytest
import torch

from sparsify.pruning.attenuation import AttenuatedSelection
from sparsify.pruning.halt import HaltWeights
from sparsify.train import checkpoint

START = 10
INTERVAL = 2
FINISH = 6


def make_state():
    model = torch.nn.Module()
    model.conv = torch.nn.Parameter(
        torch.arange(1.0, 17.0)
        .reshape(2, 2, 2, 2)
        .contiguous(memory_format=torch.channels_last)
    )
    model.linear = torch.nn.Parameter(torch.tensor([21.0, 22.0]))
    params = list(model.parameters())
    return SimpleNamespace(
        model=model,
        halt=HaltWeights(params),
        optimizer=torch.optim.AdamW(params, lr=0.1),
        device=torch.device("cpu"),
        step=START,
        pruner=None,
        defroster=None,
        removed_since_defrost=0,
        prunables=[
            SimpleNamespace(name=name, group="conv", param=p)
            for name, p in model.named_parameters()
        ],
    )


@pytest.fixture
def selection(tmp_path):
    path = tmp_path / "selection.json"
    path.write_text(
        json.dumps(
            {
                "info": {"n": 4, "sum": 4e-6},
                "weights": [
                    {"name": "conv", "index": i, "value": float(i + 1), "wdw": 1e-6}
                    for i in [1, 6, 10]
                ]
                + [{"name": "linear", "index": 1, "value": 22.0, "wdw": 1e-6}],
            }
        )
    )
    return path


def schedule(selection, state):
    return AttenuatedSelection(selection, state, START, INTERVAL, FINISH)


def test_attenuation_follows_linear_ramp_and_masks_row_major_coordinates(selection):
    state = make_state()
    ramp = schedule(selection, state)
    assert ramp.apply_due(state) is None
    expected = state.model.conv.detach().flatten().clone()
    indices = [1, 6, 10]
    original = expected[indices]
    for offset, factor in [(1, None), (2, 2 / 3), (4, 1 / 2), (6, 0)]:
        state.step = START + offset
        event = ramp.apply_due(state)
        if factor is None:
            assert event is None
            continue
        assert event["factor"] == factor
        assert event["n"] == (4 if offset == FINISH else 0)
        expected[indices] = original * (FINISH - offset) / FINISH
        torch.testing.assert_close(state.model.conv.detach().flatten(), expected)
        assert ramp.apply_due(state) is None
    assert state.model.conv.is_contiguous(memory_format=torch.channels_last)
    assert state.halt.masks[0].flatten().nonzero().flatten().tolist() == indices
    assert state.model.linear.tolist() == [21, 0]
    assert state.halt.masks[1].tolist() == [False, True]


def advance(state, ramp, end):
    while state.step < end:
        state.optimizer.zero_grad(set_to_none=True)
        for p in state.halt.params:
            p.grad = torch.full_like(p, (state.step - START + 1) / 10)
        state.optimizer.step()
        state.halt.apply()
        state.step += 1
        ramp.apply_due(state)


@pytest.mark.parametrize("pause_offset", [1, 2, 5, 6, 7])
def test_attenuation_resumes_exactly_with_optimizer_state(
    selection, tmp_path, pause_offset
):
    continuous, interrupted = make_state(), make_state()
    end = START + 8
    advance(continuous, schedule(selection, continuous), end)
    advance(interrupted, schedule(selection, interrupted), START + pause_offset)
    saved = checkpoint.save(interrupted, tmp_path)
    resumed = make_state()
    checkpoint.load(resumed, saved)
    resumed_ramp = schedule(selection, resumed)
    assert resumed_ramp.apply_due(resumed) is None
    advance(resumed, resumed_ramp, end)
    assert resumed.halt.n_pruned() == 4
    for a, b, mask_a, mask_b in zip(
        continuous.halt.params,
        resumed.halt.params,
        continuous.halt.masks,
        resumed.halt.masks,
        strict=True,
    ):
        assert torch.equal(a, b)
        assert torch.equal(mask_a, mask_b)
        assert (b[mask_b] == 0).all()
        for name, value in continuous.optimizer.state[a].items():
            assert torch.equal(value, resumed.optimizer.state[b][name])


def test_attenuation_validates_all_coordinates_before_mutating(selection):
    state = make_state()
    ramp = schedule(selection, state)
    state.halt.protect[1][1] = 1
    state.step += INTERVAL
    before = state.model.conv.detach().clone()
    with pytest.raises(ValueError, match="protected"):
        ramp.apply_due(state)
    assert torch.equal(state.model.conv, before)
    assert state.halt.n_pruned() == 0
    with pytest.raises(ValueError, match="protected"):
        schedule(selection, state)
    state.halt.protect[1][1] = 0
    assert ramp.apply_due(state)["factor"] == 2 / 3


def test_attenuation_checks_source_and_finished_checkpoints(selection):
    state = make_state()
    with torch.no_grad():
        state.model.linear[1] = 19.0
    with pytest.raises(ValueError, match="original weights"):
        schedule(selection, state)
    state.step = START + FINISH
    with pytest.raises(ValueError, match="masked zeros"):
        schedule(selection, state)

    finished = make_state()
    advance(finished, schedule(selection, finished), START + FINISH)
    finished.halt.protect[1][1] = 1
    with pytest.raises(ValueError, match="unprotected masked zeros"):
        schedule(selection, finished)
