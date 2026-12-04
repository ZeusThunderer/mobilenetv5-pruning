import io
from types import SimpleNamespace

import pytest
import torch

from sparsify.pruning import reconstruction
from sparsify.pruning.compensated_attenuation import CompensatedAttenuation
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner


def fixture():
    weight = torch.nn.Parameter(torch.tensor([[1., 1., 4., -0.]]))
    gradient = torch.tensor([[.5, 1., 0., 0.]])
    state = SimpleNamespace(
        step=100, halt=HaltWeights([weight]),
        prunables=[SimpleNamespace(name="head", group="head", param=weight)],
        pruner=SignedPruner(.5), collector=SimpleNamespace(grads=[gradient]),
    )
    layout = {"head": torch.stack((torch.ones(2, 2), torch.eye(2)))}
    edits = {"head": {"index": torch.tensor([0]), "value": torch.tensor([1.]), "wdw": torch.tensor([.5])}}
    stats = {"pos_n": 1, "cut_target": 1, "pos_sum": .5}
    return state, weight, layout, edits, stats


def test_staged_curvature_reaches_abrupt_fit_without_optimizer_updates():
    state, weight, layout, edits, stats = fixture()
    abrupt, abrupt_weight, *_ = fixture()
    reconstruction.apply_edits(abrupt, layout, edits, stats.copy(), "curvature",
                               limit_compensation=True, project_compensation=True, localize_compensation=True)

    ramp = CompensatedAttenuation.stage(state, layout, edits, stats, source="anchor")
    edits["head"]["index"].fill_(2)
    assert weight.tolist() == [[1., 1., 4., -0.]]
    assert not state.halt.masks[0].any()

    for i, step in enumerate((100, 108, 116, 124), 1):
        state.step = step
        event = ramp.apply_due(state)
        assert event["n"] == (1 if i == 4 else 0)
        assert event["sum_wdw"] == (.5 if i == 4 else 0.)
        assert event["selection_step"] == 100
        assert weight[0, 0].item() == pytest.approx(1. - i / 4)
        assert weight[0, 1].item() == pytest.approx(1. + i / 16)
        assert state.halt.masks[0].sum().item() == (1 if i == 4 else 0)
        assert ramp.apply_due(state) is None

    assert torch.equal(weight.detach().view(torch.int32), abrupt_weight.detach().view(torch.int32))
    assert torch.equal(state.halt.masks[0], abrupt.halt.masks[0])


def test_serialized_ramp_matches_uninterrupted_trajectory_with_optimizer_updates():
    state, weight, layout, edits, stats = fixture()
    ramp = CompensatedAttenuation.stage(state, layout, edits, stats, source="anchor")
    ramp.apply_due(state)
    state.step = 105

    blob = io.BytesIO()
    torch.save(ramp.state_dict(), blob)
    blob.seek(0)
    saved = torch.load(blob, weights_only=True)
    resumed, resumed_weight, *_ = fixture()
    resumed.step = state.step
    with torch.no_grad():
        resumed_weight.copy_(weight)
    resumed_ramp = CompensatedAttenuation.restore(resumed, saved, source="anchor", digest=ramp.digest)

    for branch, parameter, phase in ((state, weight, ramp), (resumed, resumed_weight, resumed_ramp)):
        assert phase.apply_due(branch) is None
        optimizer = torch.optim.SGD([parameter], lr=.125)
        for step in (108, 116, 124):
            parameter.grad = torch.tensor([[.5, -.5, 0., 0.]])
            optimizer.step()
            branch.step = step
            phase.apply_due(branch)
    assert torch.equal(weight, resumed_weight)
    assert torch.equal(state.halt.masks[0], resumed.halt.masks[0])
    assert weight[0, 1].item() == pytest.approx(1.25 + 3 * .0625)

    completed = CompensatedAttenuation.restore(resumed, resumed_ramp.state_dict(), source="anchor", digest=ramp.digest)
    assert completed.apply_due(resumed) is None


def test_staged_curvature_reuses_signed_gradient_validation():
    state, weight, layout, edits, stats = fixture()
    edits["head"]["wdw"].fill_(.25)
    stats["pos_sum"] = .25
    with pytest.raises(ValueError, match="current FP32 gradient"):
        CompensatedAttenuation.stage(state, layout, edits, stats, source="anchor")
    assert weight.tolist() == [[1., 1., 4., -0.]]
    assert not state.halt.masks[0].any()


def test_restore_rejects_spliced_receipt_and_apply_rejects_skipped_fraction():
    state, weight, layout, edits, stats = fixture()
    ramp = CompensatedAttenuation.stage(state, layout, edits, stats, source="anchor")
    ramp.apply_due(state)
    saved = ramp.state_dict()
    with pytest.raises(ValueError, match="source"):
        CompensatedAttenuation.restore(state, saved, source="different", digest=ramp.digest)
    with pytest.raises(ValueError, match="digest"):
        CompensatedAttenuation.restore(state, saved, source="anchor", digest="different")
    saved["layers"]["head"]["score"].fill_(.25)
    with pytest.raises(ValueError, match="digest"):
        CompensatedAttenuation.restore(state, saved, source="anchor", digest=ramp.digest)
    assert weight[0, 0].item() == .75

    state.step = 109
    with pytest.raises(ValueError, match="missed"):
        ramp.apply_due(state)
    assert weight[0, 0].item() == .75
    assert not state.halt.masks[0].any()


def test_staged_update_validates_all_touched_coordinates_before_writing():
    state, weight, layout, edits, stats = fixture()
    ramp = CompensatedAttenuation.stage(state, layout, edits, stats, source="anchor")
    state.halt.protect[0][0, 1] = 1
    with pytest.raises(ValueError, match="protected"):
        ramp.apply_due(state)
    assert weight.tolist() == [[1., 1., 4., -0.]]
