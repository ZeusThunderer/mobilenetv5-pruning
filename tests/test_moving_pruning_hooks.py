from types import SimpleNamespace

import pytest
import torch

from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner
from sparsify.train.hooks import prune_hook, standard_hooks


def test_fresh_collector_reset_clears_gradient_moments():
    parameter = torch.nn.Parameter(torch.ones(2))
    collector = GradientsCollector([parameter], 0, collect_sqr=True)
    parameter.grad = torch.tensor([2.0, 3.0])
    collector.collect()

    collector.reset()

    assert collector.steps == 0
    assert torch.equal(collector.grads[0], torch.zeros(2))
    assert torch.equal(collector.grads_sqr[0], torch.zeros(2))
    parameter.grad = torch.tensor([4.0, 1.0])
    collector.collect()
    assert torch.equal(collector.grads[0], parameter.grad)


@pytest.mark.parametrize("fresh", [True, False])
def test_pruner_resets_only_opt_in_nonempty_cuts(fresh):
    parameter = torch.nn.Parameter(torch.tensor([0.10, 0.20]))
    collector = GradientsCollector([parameter], 0)
    parameter.grad = torch.ones(2)
    collector.collect()
    collector.collect()
    events = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: events.append(stats))
    state = SimpleNamespace(
        cfg=SimpleNamespace(prune=SimpleNamespace(fresh_window=fresh)),
        collector=collector,
        pruner=SignedPruner(0),
        halt=HaltWeights([parameter]),
        step=5,
        removed_since_defrost=0,
    )
    tick = prune_hook(logger)

    tick(state)
    assert state.removed_since_defrost == 0
    assert collector.steps == 2
    state.pruner.budget_pos = 0.11
    tick(state)

    assert state.removed_since_defrost == 1
    assert torch.equal(state.halt.masks[0], torch.tensor([True, False]))
    assert collector.steps == (0 if fresh else 2)
    assert [event.get("collector_steps") for event in events] == (
        [2, 2] if fresh else [None, None]
    )


def test_only_bounded_schedules_shift_from_branch_start(tmp_path):
    start = 190_013
    cfg = SimpleNamespace(
        prune=SimpleNamespace(every=250, until_offset=1000),
        defrost=SimpleNamespace(every=250, offset=125, until_offset=1125),
        train=SimpleNamespace(ckpt_every=1000, keep_last=1),
    )
    state = SimpleNamespace(cfg=cfg, pruner=object(), defroster=object())

    hooks = standard_hooks(state, None, tmp_path, start=start)
    resumed = standard_hooks(state, None, tmp_path, start=start)

    def offsets(hooks, name, steps):
        hook = next(h for h in hooks if h.name == name)
        return [step - start for step in steps if hook.due(step)]

    for name, expected in {
        "prune": [250, 500, 750, 1000],
        "defrost": [375, 625, 875, 1125],
        "ckpt": [987],
    }.items():
        assert offsets(hooks, name, range(start, start + 1501)) == expected
        assert (
            offsets(hooks, name, range(start, start + 542))
            + offsets(resumed, name, range(start + 542, start + 1501))
            == expected
        )

    del cfg.prune.until_offset
    del cfg.defrost.until_offset
    hooks = standard_hooks(state, None, tmp_path, start=start)
    assert offsets(hooks, "prune", range(start, start + 500)) == [237, 487]
    assert offsets(hooks, "defrost", range(start, start + 500)) == [112, 362]
