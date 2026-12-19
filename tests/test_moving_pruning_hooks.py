from types import SimpleNamespace

import pytest
import torch

from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner
from sparsify.train.hooks import (
    Stage2MaskShortfall,
    defrost_hook,
    prune_hook,
    standard_hooks,
)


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


@pytest.mark.parametrize("third_returns", [1, 3])
def test_stage2_mask_guard_counts_older_returns_and_leaves_a_feasible_branch_running(third_returns):
    start = 10_000
    halt = HaltWeights([torch.ones(24), torch.ones(24)])
    halt.masks[0][:4] = True
    events = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: events.append({"step": step, "kind": kind, **stats}))

    class Returns:
        def __init__(self):
            self.history = []
            self.selection = iter(([0], [4, 5], list(range(12, 12 + third_returns)), [1]))

        def __call__(self, halt, _collector, _optim, _removed, *, step, recent_cut_step, **_kwargs):
            selected = torch.zeros_like(halt.masks[0])
            selected[next(self.selection)] = True
            count = halt.restore([selected, None], 8)
            stats = {"step": step, "restored": count, "recent_cut_step": recent_cut_step}
            self.history.append(stats)
            return stats

    state = SimpleNamespace(halt=halt, defroster=Returns(), collector=None, optimizer=None, removed_since_defrost=0,
                            prunables=[SimpleNamespace(name=name) for name in ("blocks.2.conv.weight", "blocks.3.conv.weight")],
                            pruner=SimpleNamespace(history=[]))
    run_return = defrost_hook(logger, recent_offset=69, stage2_offsets=(132, 264), start=start)
    for index, (first, last) in enumerate(((0, 0), (4, 12), (12, 17), (0, 0))):
        step = start + 132 * index
        state.step = step + 69
        state.halt.masks[0][first:last] = True
        state.pruner.history.append({"step": step, "pos_n": 20, "stage2_count": last - first})
        if index == (2 if third_returns == 3 else 3):
            with pytest.raises(Stage2MaskShortfall, match="frozen Stage 2"):
                run_return(state)
            break
        run_return(state)
    assert [row["stage2_restored"] for row in events[:-1]] == ([1, 2, 3] if third_returns == 3 else [1, 2, 1, 1])
    assert events[-1] == {"kind": "stage2_mask_shortfall", "step": state.step,
                          "maximum_stage2_mask_net": int(halt.masks[0].sum()) - 4, "minimum_stage2_mask_net": 9}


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


def _bounded_mask_hooks(tmp_path, monkeypatch, *, initial=3, cut=2):
    from sparsify.pruning import reconstruction
    from sparsify.pruning.defroster import Defroster

    start = 107
    parameter = torch.nn.Parameter(torch.ones(1, 20))
    pruner = SignedPruner(20)
    defroster = Defroster(.5)
    cfg = SimpleNamespace(
        prune=SimpleNamespace(every=4, until_offset=8, bounded_method="direct",
                              adaptive_cut_target=4, bounded_risk_cap=.01),
        defrost=SimpleNamespace(every=4, offset=2, until_offset=10),
        train=SimpleNamespace(ckpt_every=0, keep_last=1, bounded_minimum_net=10),
    )
    collector = GradientsCollector([parameter], 0)
    collector.steps = 1
    state = SimpleNamespace(
        cfg=cfg, pruner=pruner, defroster=defroster, step=start, collector=collector,
        halt=HaltWeights([parameter]), optimizer=None, removed_since_defrost=0,
        prunables=[SimpleNamespace(name="linear", param=parameter, group="head")],
        channel_pairs={"linear": ((torch.arange(20) + 10) % 20, torch.zeros(20))},
        tracker={},
    )

    def select_current(*_args, **_kwargs):
        ids = state.halt.prunable(0).flatten()[:10].nonzero().flatten()[:cut]
        scores = torch.ones_like(ids, dtype=torch.float32)
        weights = parameter.detach().flatten()
        edits = {"index": ids, "value": weights[ids], "wdw": scores, "survivor_value": weights[ids + 10]}
        return {"linear": edits}, {"pos_n": len(ids), "neg_n": 0, "pos_sum": float(scores.sum()), "cut_target": 4}

    monkeypatch.setattr(reconstruction, "select_edits", select_current)
    monkeypatch.setattr(defroster, "gain_fns", lambda *_: [lambda: torch.ones_like(parameter)])
    edits, stats = select_current()
    ids = torch.arange(initial)
    edits["linear"].update(index=ids, value=torch.ones(initial), wdw=torch.ones(initial),
                           survivor_value=torch.ones(initial))
    stats.update(pos_n=initial, pos_sum=float(initial))
    reconstruction.apply_initial(state, state.channel_pairs, edits, stats, "direct", "initial", resume=False)
    events = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: events.append((step, kind, stats)))

    def tick(step):
        state.step = step
        for hook in standard_hooks(state, logger, tmp_path, start=start):
            if hook.due(step):
                hook.fn(state)

    return state, events, tick


def test_bounded_net_shortfall_after_actual_return(tmp_path, monkeypatch):
    _, events, tick = _bounded_mask_hooks(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="maximum net 9.*minimum 10") as exc:
        tick(109)
    assert type(exc.value).__name__ == "BoundedNetShortfall"
    assert events[-2][0:2] == (109, "defrost")
    assert events[-1] == (109, "bounded_net_shortfall", {"maximum_net": 9, "minimum_net": 10})


def test_exact_recent_returns_expose_a_proven_net_shortfall_before_later_cuts():
    from sparsify.train.hooks import BoundedNetShortfall, _bounded_net_guard
    from sparsify.train.loop import Hook

    events = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: events.append((step, kind, stats)))
    prune = Hook(4, lambda _: None, 100, "prune", after=100, until=108)
    defrost = Hook(4, lambda _: None, 102, "defrost", after=100, until=110)
    state = SimpleNamespace(step=104, pruner=SimpleNamespace(history=[{"step": 100, "pos_n": 4, "neg_n": 0},
                                                                     {"step": 104, "pos_n": 2, "neg_n": 0}]),
                            defroster=SimpleNamespace(history=[{"step": 102, "restored": 2, "target": 2}]))
    conservative = _bounded_net_guard(logger, range(100, 109, 4), prune, defrost, 4, 6)
    exact = _bounded_net_guard(logger, range(100, 109, 4), prune, defrost, 4, 6, exact_return_ratio=.5)
    conservative(state)
    with pytest.raises(BoundedNetShortfall, match="maximum net 5.*minimum 6"):
        exact(state)
    assert events == [(104, "bounded_net_shortfall", {"maximum_net": 5, "minimum_net": 6})]


def test_bounded_net_shortfall_with_no_defrost(tmp_path, monkeypatch):
    state, events, tick = _bounded_mask_hooks(tmp_path, monkeypatch)
    state.defroster = None
    with pytest.raises(RuntimeError, match="maximum net 9.*minimum 10"):
        tick(111)
    assert [kind for _, kind, _ in events] == ["prune", "bounded_net_shortfall"]


def test_bounded_net_checks_both_mask_changes_on_the_same_step(tmp_path, monkeypatch):
    state, events, tick = _bounded_mask_hooks(tmp_path, monkeypatch)
    state.cfg.defrost.offset = 0
    with pytest.raises(RuntimeError, match="maximum net 7.*minimum 10"):
        tick(111)
    assert [kind for _, kind, _ in events] == ["prune", "defrost", "bounded_net_shortfall"]


def test_bounded_net_reaches_floor_with_remaining_cuts_and_zero_future_returns(tmp_path, monkeypatch):
    state, events, tick = _bounded_mask_hooks(tmp_path, monkeypatch, initial=4, cut=4)
    tick(109)
    tick(111)
    assert state.halt.n_pruned() == 6
    assert [kind for _, kind, _ in events] == ["defrost", "prune"]


def test_bounded_net_uses_actual_absolute_cut_history_on_resume(tmp_path, monkeypatch):
    state, events, tick = _bounded_mask_hooks(tmp_path, monkeypatch, initial=4, cut=3)
    state.pruner.history.insert(0, {"step": 103, "pos_n": 4, "neg_n": 0})
    state.defroster.history.extend([
        {"step": 105, "restored": 4},
        {"step": 107, "restored": 4},
    ])
    state.cfg.train.bounded_minimum_net = 11
    state.defroster.ratio = 0
    tick(109)  # Defroster omits history for no-op returns.
    tick(111)  # 4 actual + 3 actual + 4 possible == the floor.
    state.defroster.ratio = .5
    with pytest.raises(RuntimeError, match="maximum net 9.*minimum 11"):
        tick(113)
    assert events[-1][2] == {"maximum_net": 9, "minimum_net": 11}


@pytest.mark.parametrize("bad_cut", [None, {"step": 107, "pos_n": -1, "neg_n": 0},
                                    {"step": 107, "pos_n": 3, "neg_n": 1}])
def test_bounded_net_ignores_shortfall_with_missing_or_invalid_cut_history(tmp_path, monkeypatch, bad_cut):
    state, events, tick = _bounded_mask_hooks(tmp_path, monkeypatch)
    state.pruner.history[:] = [] if bad_cut is None else [bad_cut]
    tick(109)
    assert [kind for _, kind, _ in events] == ["defrost"]


def test_bounded_net_ignores_shortfall_with_duplicate_return_history(tmp_path, monkeypatch):
    state, events, tick = _bounded_mask_hooks(tmp_path, monkeypatch)
    state.defroster.history.append({"step": 109, "restored": 2})
    tick(109)
    assert [kind for _, kind, _ in events] == ["defrost"]
