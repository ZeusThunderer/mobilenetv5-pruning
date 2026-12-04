from types import SimpleNamespace

import pytest
import torch

from sparsify.pruning import reconstruction
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner


def test_local_projection_keeps_untouched_gram_blocks_bit_identical():
    original = torch.tensor([[1., 1., 1., 1., -0.]])
    gradient = torch.tensor([[.5, 1., 1., 0., 0.]])
    # A two-column Gram width deliberately differs from the selector's default width.
    gram = torch.stack((torch.ones(2, 2), torch.eye(2), torch.diag(torch.tensor([1., 0.]))))
    edits = {"head": {"index": torch.tensor([0]), "value": original[0, :1], "wdw": gradient[0, :1]}}
    dose = {"pos_n": 1, "cut_target": 1, "pos_sum": .5}

    def apply(localize=False):
        parameter = torch.nn.Parameter(original.clone())
        state = SimpleNamespace(
            halt=HaltWeights([parameter]),
            prunables=[SimpleNamespace(name="head", group="head", param=parameter)],
            pruner=SignedPruner(.5), collector=SimpleNamespace(grads=[gradient]),
        )
        options = {"localize_compensation": True} if localize else {}
        stats = dose.copy()
        reconstruction.apply_edits(state, {"head": gram}, edits, stats, "curvature",
                                   limit_compensation=True, project_compensation=True, **options)
        return parameter.detach(), state.halt.masks[0], stats

    global_fit, global_mask, global_stats = apply()
    local_fit, local_mask, stats = apply(localize=True)
    assert global_fit[0, 2] != original[0, 2]
    assert torch.equal(local_fit[0, 2:].view(torch.int32), original[0, 2:].view(torch.int32))
    assert local_fit[0, 0].item() == 0.
    assert local_fit[0, 1].item() == pytest.approx(1.25, abs=1e-6)
    assert torch.equal(local_mask, global_mask)
    assert local_mask.sum().item() == original.count_nonzero().item() - local_fit.count_nonzero().item() == 1
    assert {key: stats[key] for key in dose} == dose
    actual_cost = ((local_fit.double() - original.double()) * gradient)[~local_mask].sum().item()
    assert 0 < actual_cost <= dose["pos_sum"] / 2
    assert stats["compensation_projected_cost"] == actual_cost
    assert stats["compensation_projected_rows"] == 1
    assert stats["compensation_local_blocks"] == stats["compensation_local_survivors"] == 1
    assert "compensation_local_blocks" not in global_stats


def test_local_projection_requires_projection():
    with pytest.raises(ValueError, match="requires.*projection"):
        reconstruction.apply_edits(None, {}, {}, {}, "curvature", limit_compensation=True, localize_compensation=True)


@pytest.mark.parametrize(("index", "original", "score", "error"), [
    ([2], [1.], [.25], "Invalid reconstruction indexes"),
    ([0], [2.], [.25], "Stale, protected or invalid"),
    ([0, 0], [1., 1.], [.25, .25], "Duplicate or uncalibrated"),
    ([0], [1.], [.5], "differs from the current FP32 gradient"),
])
def test_curvature_validates_all_layers_before_applying_the_first_edit(index, original, score, error):
    params = [torch.nn.Parameter(torch.ones(1, 2)) for _ in range(2)]
    prunables = [SimpleNamespace(name=name, group="head", param=param) for name, param in zip(("first", "last"), params)]
    state = SimpleNamespace(halt=HaltWeights(params), prunables=prunables, pruner=SignedPruner(1.),
                            collector=SimpleNamespace(grads=[torch.full_like(param, .25) for param in params]))
    layout = {item.name: torch.eye(2)[None] for item in prunables}
    edits = {"first": {"index": torch.tensor([0]), "value": torch.tensor([1.]), "wdw": torch.tensor([.25])},
             "last": {"index": torch.tensor(index), "value": torch.tensor(original), "wdw": torch.tensor(score)}}
    dose = {"pos_n": 1 + len(index), "cut_target": 3, "pos_sum": .25 + sum(score)}

    with pytest.raises(ValueError, match=error):
        reconstruction.apply_edits(state, layout, edits, dose, "curvature", limit_compensation=True)

    assert all(torch.equal(param, torch.ones_like(param)) for param in params)
    assert not any(mask.any() for mask in state.halt.masks)


def test_projection_counter_excludes_rejected_rounded_weights():
    original = torch.ones(1, 2)
    fitted = torch.tensor([[2., 1.]])
    gradient = torch.tensor([[1., 0.]])

    def unstable_solve(gradient, survivors):
        # A tiny Gram block can produce a finite FP64 direction outside the FP32 range.
        return torch.tensor([[1., 1e100]], dtype=torch.float64)

    metrics = reconstruction._limit_block_compensation(
        original, fitted, torch.ones_like(original, dtype=torch.bool), gradient, torch.tensor([0]),
        torch.ones(1, dtype=torch.float64), solve=unstable_solve,
    )
    assert torch.equal(fitted, torch.tensor([[1.5, 1.]]))
    assert metrics.tolist() == [1, 0, .5, 1., 0]
