import json
from types import SimpleNamespace

import pytest
import torch

from sparsify.pruning.exchange import FixedDensityExchange
from sparsify.pruning.halt import HaltWeights


def save_selection(path, p, indices):
    weights = [
        {
            "name": "conv.weight",
            "index": i,
            "value": float(p.detach().reshape(-1)[i]),
            "wdw": wdw,
        }
        for i, wdw in indices
    ]
    path.write_text(
        json.dumps(
            {
                "info": {"n": len(weights), "sum": sum(w for _, w in indices)},
                "weights": weights,
            }
        )
    )
    return path


def trial_state():
    p = torch.nn.Parameter(
        torch.ones(2, 2, 2, 2).contiguous(memory_format=torch.channels_last)
    )
    return SimpleNamespace(
        prunables=[SimpleNamespace(name="conv.weight", group="conv", param=p)],
        optimizer=torch.optim.AdamW([p], lr=0.1),
        halt=HaltWeights([p]),
        pruner=None,
        defroster=None,
        step=0,
        device="cpu",
    )


def optimizer_step(state, exchange):
    p = state.halt.params[0]
    p.grad = torch.arange(1, 17, dtype=p.dtype).reshape_as(p)
    exchange.collect(state)
    state.optimizer.step()
    state.halt.apply()
    state.step += 1


def resumed(state, intervention, cut, reserve):
    saved = trial_state()
    saved.step = state.step
    saved.halt.params[0].data.copy_(state.halt.params[0])
    saved.halt.load_state_dict(state.halt.state_dict())
    saved.optimizer.load_state_dict(state.optimizer.state_dict())
    exchange = FixedDensityExchange(
        cut, reserve, saved, 0, 2, resume=intervention.state_dict()
    )
    return saved, exchange


def test_exchange_preserves_density_and_resumes_at_both_sides(tmp_path):
    state = trial_state()
    p = state.halt.params[0]
    cut = save_selection(tmp_path / "cut.json", p, [(1, 1e-6), (12, 2e-6)])
    reserve = save_selection(tmp_path / "reserve.json", p, [(4, 4e-6)])
    trial = FixedDensityExchange(cut, reserve, state, 0, 2)
    assert trial.apply_initial(state)["n"] == 2
    optimizer_step(state, trial)
    state, trial = resumed(state, trial, cut, reserve)
    optimizer_step(state, trial)
    assert state.step == 2
    event = trial.apply(state)
    assert event["removed"] == event["restored"] == 1
    assert state.halt.masks[0].flatten().nonzero().flatten().tolist() == [1, 4]
    assert state.halt.protect[0].flatten().nonzero().flatten().tolist() == [12]
    assert state.halt.params[0].flatten()[12] == 0

    state, trial = resumed(state, trial, cut, reserve)
    assert trial.apply(state) is None
    optimizer_step(state, trial)
    assert state.halt.n_pruned() == 2
    assert torch.count_nonzero(state.halt.params[0]) == 14


@pytest.mark.parametrize("reserve_index, protected", [(1, False), (5, True)])
def test_exchange_rejects_overlap_or_protection_before_cut(
    tmp_path, reserve_index, protected
):
    state = trial_state()
    p = state.halt.params[0]
    cut = save_selection(tmp_path / "cut.json", p, [(1, 1e-6)])
    reserve = save_selection(tmp_path / "reserve.json", p, [(reserve_index, 4e-6)])
    if protected:
        state.halt.protect[0][0, 1, 0, 1] = 1
    with pytest.raises(ValueError, match="overlap|protected"):
        FixedDensityExchange(cut, reserve, state, 0, 2)
    assert state.halt.n_pruned() == 0
