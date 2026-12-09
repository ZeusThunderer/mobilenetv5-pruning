import pytest
import torch

from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.defroster import Defroster
from sparsify.pruning.halt import HaltWeights


def _case():
    linear = torch.nn.Parameter(torch.zeros(1, 4))
    conv = torch.nn.Parameter(torch.zeros(1, 2, 1, 1))
    params = [linear, conv]
    halt = HaltWeights(params)
    halt.prune([torch.ones_like(p, dtype=torch.bool) for p in params])
    optimizer = torch.optim.AdamW(params, lr=.1)
    grad = [torch.tensor([[-2., 1., -1., 1.]]), torch.tensor([[[[1.]], [[-2.]]]])]
    for p, g in zip(params, grad, strict=True):
        optimizer.state[p].update(step=torch.tensor(1.), exp_avg=g.clone(), exp_avg_sq=g.square())
        p.grad = g
    collector = GradientsCollector(params, 0)
    collector.collect()
    return halt, collector, optimizer


def test_recent_defrost_restores_most_helpful_victim_within_existing_count():
    halt, collector, optimizer = _case()
    defroster = Defroster(ratio=.25, protect_ticks=3)
    defroster.stage_recent_victims(100, {
        0: (torch.tensor([0, 1]), torch.tensor([1., 2.])),
        1: (torch.tensor([0, 1]), torch.tensor([-4., -2.])),
    })

    stats = defroster(halt, collector, optimizer, 4, step=102, recent_cut_step=100)

    assert stats["recent_restarted"] == stats["restored"] == stats["target"] == 1
    assert stats["recent_signed_benefit"] == 2.
    assert stats["recent_gradient_steps"] == collector.steps == 1
    assert halt.params[0].detach().tolist() == [[0., 0., 0., 0.]]
    assert halt.params[1].flatten().detach().tolist() == [-2., 0.]
    assert halt.masks[1].flatten().tolist() == [False, True]
    assert halt.protect[1].flatten().tolist() == [3, 0]


@pytest.mark.parametrize("old_layout", [False, True])
def test_new_return_damps_actual_adamw_step_and_survives_reload(old_layout):
    halt, collector, optimizer = _case()
    defroster = Defroster(ratio=.25, protect_ticks=3, restore_fraction=.25,
                         return_step_divisor=4)
    defroster.stage_recent_victims(100, {
        0: (torch.tensor([0, 1]), torch.tensor([1., 2.])),
        1: (torch.tensor([0, 1]), torch.tensor([-4., -2.])),
    })
    defroster(halt, collector, optimizer, 4, step=102, recent_cut_step=100)
    p = halt.params[1]
    assert p.flatten()[0].item() == -1.
    before = p.detach().clone()
    initial = defroster.before_optimizer(halt)
    optimizer.step()
    applied = p.detach().clone()
    defroster.scale_optimizer_update(initial)
    torch.testing.assert_close(p.flatten(), before.flatten() + (applied - before).flatten() * torch.tensor([.25, 1.]))
    assert len(defroster.state_dict()["returned_updates"]) == 1

    resumed = Defroster(ratio=.25, protect_ticks=3, restore_fraction=.25,
                       return_step_divisor=4)
    saved = defroster.state_dict()
    if old_layout:
        saved["returned_updates"] = [(105, saved["returned_updates"])]
    resumed.load_state_dict(saved)
    held, = resumed.before_optimizer(halt)
    assert held[2].item() == pytest.approx(.25)
    for multiplier in (1/3, .5):
        halt.tick()
        snapshot, = resumed.before_optimizer(halt)
        assert snapshot[2].item() == pytest.approx(multiplier)
    halt.tick()
    assert not resumed.before_optimizer(halt)


def test_recent_defrost_fills_remaining_adam_gain_and_matches_ordinary_count():
    halt, collector, optimizer = _case()
    original_halt, original_collector, original_optimizer = _case()
    baseline = Defroster(.5)(original_halt, original_collector, original_optimizer, 4, step=102)
    defroster = Defroster(.5)
    defroster.stage_recent_victims(100, {
        0: (torch.tensor([0, 1, 3]), torch.tensor([2., 2., 2.])),
        1: (torch.tensor([0]), torch.tensor([2.])),
    })

    stats = defroster(halt, collector, optimizer, 4, step=102, recent_cut_step=100)

    assert stats["restored"] == baseline["restored"] == 2
    assert stats["recent_restarted"] == 1
    assert stats["recent_signed_benefit"] == 2.
    assert stats["gain_sum"] > 0
    assert halt.n_pruned() == 4
    assert halt.params[0].detach().tolist() == [[1., 0., 0., 0.]]
    assert halt.params[1].flatten().detach().tolist() == [0., 0.]


def test_recent_benefit_prefixes_use_the_same_signed_order_as_the_real_return():
    indices = torch.arange(20)
    values = indices.double() + 1
    pools = [(0, indices, indices, values, values), (1, indices[:0], indices[:0], values[:0], values[:0])]
    restored, count, benefit, prefixes = Defroster._select_recent(pools, 7, 20)
    assert count == 7 and benefit == 119.
    assert restored[0][0].tolist() == list(range(13, 20))
    assert [(row["count"], row["signed_benefit"]) for row in prefixes] == [(3, 57.), (4, 74.), (5, 90.), (6, 105.)]
    assert Defroster._select_recent(pools, 4, 20)[-1] == prefixes[:2]


@pytest.mark.parametrize("stale", ["cut_step", "empty_collector", "already_live", "nonzero_halted", "duplicates", "nonfinite"])
def test_recent_defrost_rejects_stale_or_invalid_selection_before_mutation(stale):
    halt, collector, optimizer = _case()
    defroster = Defroster(.5)
    indexes = torch.tensor([0, 0] if stale == "duplicates" else [0, 1])
    originals = torch.tensor([2., float("inf") if stale == "nonfinite" else 2.])
    if stale == "already_live":
        halt.masks[0][0, 1] = False
    if stale == "nonzero_halted":
        with torch.no_grad():
            halt.params[0][0, 1] = .25
    if stale == "empty_collector":
        collector.reset()
    snapshot = [value.clone() for value in (*halt.params, *halt.masks, *halt.protect)]

    with pytest.raises(ValueError):
        defroster.stage_recent_victims(100, {0: (indexes, originals)})
        expected = 99 if stale == "cut_step" else 100
        defroster(halt, collector, optimizer, 2, step=102, recent_cut_step=expected)

    assert all(torch.equal(value, old) for value, old in zip((*halt.params, *halt.masks, *halt.protect), snapshot, strict=True))
    assert not defroster.history


@pytest.mark.parametrize("removed", [1, 3])
def test_recent_defrost_requires_exact_staged_cut_count(removed):
    halt, collector, optimizer = _case()
    defroster = Defroster(.5)
    defroster.stage_recent_victims(100, {0: (torch.tensor([0, 1]), torch.tensor([2., 2.]))})
    with pytest.raises(ValueError, match="victim count"):
        defroster(halt, collector, optimizer, removed, step=102, recent_cut_step=100)
    assert halt.n_pruned() == 6 and not defroster.history


def test_saved_recent_victims_are_copied_and_consumed_once(tmp_path):
    halt, collector, optimizer = _case()
    defroster = Defroster(1.)
    ids, values = torch.tensor([0]), torch.tensor([2.])
    defroster.stage_recent_victims(100, {0: (ids, values)})
    ids[0] = 3
    values[0] = 9.
    path = tmp_path / "defroster.pt"
    torch.save(defroster.state_dict(), path)
    resumed = Defroster()
    resumed.load_state_dict(torch.load(path, weights_only=True))

    stats = resumed(halt, collector, optimizer, 1, step=102, recent_cut_step=100)

    assert stats["recent_restarted"] == 1 and halt.params[0][0, 0] == 1.
    with pytest.raises(ValueError):
        resumed(halt, collector, optimizer, 2, step=104, recent_cut_step=100)
    with pytest.raises(ValueError):
        resumed.stage_recent_victims(100, {0: (torch.tensor([0]), torch.tensor([2.]))})
    defroster.load_state_dict({"ratio": .5, "protect_ticks": 4, "history": []})
    with pytest.raises(ValueError):
        defroster(halt, collector, optimizer, 2, step=104, recent_cut_step=100)


def test_zero_target_still_consumes_the_named_cut():
    halt, collector, optimizer = _case()
    defroster = Defroster(.5)
    defroster.stage_recent_victims(100, {})
    with pytest.raises(ValueError):
        defroster.stage_recent_victims(101, {})
    stats = defroster(halt, collector, optimizer, 0, step=102, recent_cut_step=100)
    assert stats["restored"] == stats["recent_restarted"] == stats["recent_signed_benefit"] == stats["target"] == 0
    assert stats["recent_gradient_steps"] == 1
    with pytest.raises(ValueError):
        defroster.stage_recent_victims(100, {})
    defroster.stage_recent_victims(103, {})
