from itertools import combinations
from types import SimpleNamespace

import pytest
import torch

from sparsify.pruning import curvature_selection, reconstruction
from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner
from sparsify.train.hooks import prune_hook


def test_selects_lowest_curvature_when_budget_does_not_bind():
    score = torch.tensor([1., 2., 1., 3.])
    curvature = torch.tensor([3., 1., 2., 0.])
    selected = curvature_selection.ranked_signed_prefix(score, curvature, target=2, budget=5.)
    assert set(selected.tolist()) == {1, 3}


def test_minimum_spend_breaks_equal_cost_ties_by_curvature_then_index():
    score = torch.tensor([1., 2**-24, 1., 2., 1.], dtype=torch.float32)
    curvature = torch.tensor([60., 100., 0., 1., 0.])
    stats = {}
    ordinary = curvature_selection.ranked_signed_prefix(score, curvature, 2, 3.)
    cheapest = curvature_selection.ranked_signed_prefix(score, curvature, 2, 3., stats=stats,
                                                         minimize_signed_spend=True)
    assert set(ordinary.tolist()) == {2, 4}
    assert set(cheapest.tolist()) == {1, 2}
    assert score[cheapest].sum().item() == 1.
    assert score[cheapest].sum(dtype=torch.float64).item() == stats["pos_min_target_spend"] == 1. + 2**-24
    assert stats["pos_min_half_spend"] == 2**-24


def test_positive_spend_margin_buys_lower_curvature_within_the_exact_offer():
    score = torch.tensor([1., 2., 4., 6.])
    curvature = torch.tensor([12., 5., 1., 0.])
    stats = {}
    selected = curvature_selection.ranked_signed_prefix(score, curvature, 2, 8., stats=stats,
                                                         minimize_signed_spend=True, signed_spend_margin=3.)
    assert set(selected.tolist()) == {1, 2}
    assert score[selected].sum(dtype=torch.float64).item() == stats["budget_pos"] == 6.
    assert stats["pos_min_target_spend"] == 3.
    assert stats["signed_spend_margin"] == 3.


@pytest.mark.parametrize(("budget_units", "window"), [(4, None), (7, None), (8, None), (8, (2, 11 / 1024))])
def test_maximum_panel_agreement_matches_exhaustive_signed_budget_search(budget_units, window):
    score = torch.tensor([1., 1., 2., 2., 3., 4., 5.]) / 1024
    curvature = torch.tensor([4., 0., 2., 1., 0., 3., 0.])
    agreement = torch.tensor([False, False, True, True, False, True, True])
    target, budget = 3, budget_units / 1024
    stats = {}
    selected = curvature_selection.ranked_signed_prefix(
        score, curvature, target, budget, stats=stats, budget_window=window,
        minimize_signed_spend=True, signed_spend_margin=1., maximize_agreement=agreement,
    )
    expected_budget = budget if window is None else min(1.5 * budget, window[0] * budget - window[1])
    assert stats["budget_pos"] == expected_budget
    feasible = [list(group) for group in combinations(range(len(score)), target)
                if score[list(group)].sum(dtype=torch.float64).item() <= expected_budget]
    optimum = min(feasible, key=lambda group: (-int(agreement[group].sum()),
                                               score[group].sum(dtype=torch.float64).item(),
                                               curvature[group].sum(dtype=torch.float64).item(), group))
    assert selected.tolist() == optimum


def test_agreement_preserves_fp64_spend_and_partial_count():
    score = torch.tensor([1., 2**-24, 2**-25])
    agreement = torch.tensor([True, False, False])
    for budget, expected in ((1., [1, 2]), (2**-24, [2])):
        selected = curvature_selection.ranked_signed_prefix(
            score, torch.zeros_like(score), 2, budget, minimize_signed_spend=True,
            signed_spend_margin=1., maximize_agreement=agreement,
        )
        assert selected.tolist() == expected
        assert score[selected].sum(dtype=torch.float64).item() <= budget


def test_maximum_agreement_requires_an_eligible_boolean_panel_vector_and_margin():
    score = torch.ones(3)
    for panel in (torch.ones(3), torch.ones(2, dtype=torch.bool)):
        with pytest.raises(ValueError, match="agreement"):
            curvature_selection.ranked_signed_prefix(score, score, 1, 1., minimize_signed_spend=True,
                                                     signed_spend_margin=1., maximize_agreement=panel)
    panel = torch.ones(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="agreement"):
        curvature_selection.ranked_signed_prefix(score, score, 1, 1., minimize_signed_spend=True,
                                                 maximize_agreement=panel)
    score[0] = torch.inf
    with pytest.raises(ValueError, match="finite"):
        curvature_selection.ranked_signed_prefix(score, torch.ones_like(score), 1, 1., minimize_signed_spend=True,
                                                 signed_spend_margin=1., maximize_agreement=panel)


@pytest.mark.parametrize(("curvature", "budget", "target", "expected", "baseline", "cheapest"), [
    ([8., 1., 1.08, 10.], .05, 1, 2, 1., 8.),
    ([8., 1., 1.15, 10.], .05, 1, 1, 1., 8.),
    ([1.04, 1., 1.08, 10.], .05, 1, 1, 1., 1.04),
    ([5., 1.01, 1.02, 10.], .01, 2, 2, 5., 5.),
])
def test_energy_capped_consensus_uses_raw_energy_and_keeps_realized_spend_and_count(
    curvature, budget, target, expected, baseline, cheapest,
):
    score = torch.tensor([.01, .012, .014, .03])
    raw = torch.tensor(curvature)
    stats = {}
    chosen = curvature_selection.ranked_signed_prefix(
        score, raw, target, budget, stats=stats, budget_window=(3, 0.),
        minimize_signed_spend=True, signed_spend_margin=.008, use_carried_slack=True,
        maximize_agreement=torch.tensor([False, False, True, True]), agreement_energy_cap=1.10,
    )
    assert chosen.tolist() == [expected]
    assert score[chosen].sum(dtype=torch.float64) <= stats["pos_selection_cap"]
    assert stats["baseline_count"] == 1 and stats["baseline_agreeing"] == 0
    assert stats["baseline_activation_penalty"] == pytest.approx(baseline)
    assert stats["pos_minimum_energy_penalty"] == pytest.approx(cheapest)
    assert stats["pos_selection_energy_penalty"] == pytest.approx(curvature[expected])
    assert stats["pos_selection_energy_penalty"] <= min(
        stats["pos_minimum_energy_penalty"], 1.10 * stats["baseline_activation_penalty"]
    )


@pytest.mark.parametrize(("budget", "expected"), [(.05, [2, 3, 4]), (.0045, [0, 3])])
def test_stage2_quota_restricts_exact_budget_minimum_and_curvature_ranking(budget, expected):
    score = torch.tensor([.001, .001, .003, .005, .006])
    curvature = torch.tensor([7., 1., .1, .2, .3])
    stage2 = torch.tensor([True, True, True, False, False])
    stats = {}
    settings = {"budget_window": (3, 0.), "minimize_signed_spend": True,
                "signed_spend_margin": .005, "use_carried_slack": True}
    chosen = curvature_selection.ranked_signed_prefix(
        score, curvature, 3, budget, stats=stats, stage2_quota=(stage2, 1), **settings,
    )
    assert sorted(chosen.tolist()) == expected
    assert stage2[chosen].sum() == 1
    assert stats["pos_min_target_spend"] == pytest.approx(.012)
    assert score[chosen].sum(dtype=torch.float64) <= stats["pos_selection_cap"]
    unbounded = curvature_selection.ranked_signed_prefix(score, curvature, 3, .05, stats={}, **settings)
    assert stage2[unbounded].sum() > 1


def test_stage2_quota_larger_prefix_probes_keep_the_original_absolute_limit():
    score = torch.tensor([.001, .001, .003, .005, .006, .007, .008])
    mask = torch.tensor([True, True, True, False, False, False, False])
    stats = {}
    curvature_selection.ranked_signed_prefix(
        score, torch.ones_like(score), 3, .05, stats=stats, stage2_quota=(mask, 1),
        budget_window=(3, 0.), minimize_signed_spend=True, signed_spend_margin=.005, use_carried_slack=True,
    )
    assert (stats["pos_larger_target"], stats["pos_wider_target"]) == (4, 5)
    assert stats["pos_larger_minimum_spend"] == pytest.approx(.019)
    assert stats["pos_wider_minimum_spend"] == pytest.approx(.027)
    assert stats["pos_sixty_percent_target"] == 5
    assert stats["pos_sixty_percent_minimum_spend"] == pytest.approx(.027)


def test_curvature_selection_keeps_the_absolute_stage2_quota_when_the_total_dose_rises():
    names = ("blocks.2.linear.weight", "blocks.3.linear.weight")
    params = [torch.nn.Parameter(torch.ones((1, 16))) for _ in names]
    optimizer = torch.optim.Adam(params)
    for parameter in params:
        optimizer.state[parameter].update(step=torch.tensor(1.), exp_avg_sq=torch.full_like(parameter, 1e-8))
    gradients = [torch.full_like(params[0], .0001), torch.full_like(params[1], .0005)]
    state = SimpleNamespace(halt=HaltWeights(params), optimizer=optimizer, pruner=SignedPruner(.05),
                            collector=SimpleNamespace(grads=gradients),
                            prunables=[SimpleNamespace(name=name, group="backbone", param=param)
                                       for name, param in zip(names, params, strict=True)])
    gram = torch.eye(reconstruction.BLOCK).unsqueeze(0)
    options = {"block": True, "curvature": True, "minimize_signed_spend": True, "signed_spend_margin": .001,
               "activation_residual": True, "budget_window": (2, 0.), "live_stage2_cut_fraction": .5}
    layout = dict.fromkeys(names, gram)
    for maximum, expected in ((None, 5), (3, 3)):
        edits, stats = reconstruction.select_edits(state, layout, 10, 1., live_stage2_max_count=maximum, **options)
        assert stats["pos_n"] == 10 and stats["stage2_limit"] == stats["stage2_count"] == expected
        assert edits[names[0]]["index"].numel() == expected


@pytest.mark.parametrize(("budget", "expected"), [(.05, [0, 7, 10]), (.0105, [0, 6])])
def test_tensor_and_stage_quotas_keep_exact_cheapest_signed_prefix(budget, expected):
    scores = torch.tensor([.002, .003, .005, .0025, .004, .006, .007, .009, .010, .012, .013, .014])
    curvature = torch.tensor([1., 9., 10., 4., 1., 1., 5., .1, 6., 4., .1, 5.])
    stage2 = torch.arange(scores.numel()) < 6
    stats = {}
    chosen = curvature_selection.ranked_signed_prefix(
        scores, curvature, 3, budget, stats=stats, stage2_quota=(stage2, 1), layer_quota=((3, 3, 3, 3), 1),
        budget_window=(1, 0.), minimize_signed_spend=True, signed_spend_margin=.0045, use_carried_slack=True,
    )
    assert sorted(chosen.tolist()) == expected
    assert stats["pos_min_target_spend"] == pytest.approx(.021)
    assert torch.bincount(chosen // 3).max() == 1
    assert stage2[chosen].sum() == 1


def test_tensor_quota_cannot_overlap_part_of_a_stage_quota():
    scores = torch.arange(1., 7.)
    with pytest.raises(ValueError, match="whole layers"):
        curvature_selection.ranked_signed_prefix(
            scores, scores, 3, 20., stats={}, budget_window=(1, 0.), minimize_signed_spend=True,
            stage2_quota=(torch.arange(6) < 4, 1), layer_quota=((3, 3), 1), use_carried_slack=True,
        )


@pytest.mark.parametrize(("slot", "spent", "expected"), [(2, .02734375, .00390625), (4, 0., .0234375)])
def test_spend_margin_respects_earned_prefix_and_individual_cap(slot, spent, expected):
    score = torch.tensor([1., 2., 4., 6.]) / 1024
    curvature = torch.tensor([12., 5., 1., 0.])
    stats = {}
    selected = curvature_selection.ranked_signed_prefix(score, curvature, 2, .015625, stats=stats,
                                                         budget_window=(slot, spent), minimize_signed_spend=True,
                                                         signed_spend_margin=.0625)
    assert len(selected) == 2
    assert stats["budget_pos"] == expected
    assert score[selected].sum(dtype=torch.float64).item() <= expected
    assert stats["pos_carry_min_spend"] == 3. / 1024


def test_live_residual_ranking_keeps_count_and_limits_the_offer_to_two_percent_above_minimum():
    score = torch.tensor([1., 1., 1.01, 1.03, 1.06]) / 1024
    energy = torch.tensor([10., 8., 2., 1., 0.])
    stats = {}
    chosen = curvature_selection.ranked_signed_prefix(
        score, energy, 2, 4.5 / 1024, stats=stats, budget_window=(2, 0.),
        minimize_signed_spend=True, use_carried_slack=True,
    )
    assert set(chosen.tolist()) == {2, 3}
    assert stats["pos_selection_cap"] == 2.04 / 1024
    assert stats["budget_pos"] == .60 * 4.5 / 1024
    assert score[chosen].sum(dtype=torch.float64).item() <= stats["pos_selection_cap"]
    clipped = {}
    chosen = curvature_selection.ranked_signed_prefix(
        score, energy, 2, 1.51 / 1024, stats=clipped, budget_window=(2, 1.015 / 1024),
        minimize_signed_spend=True, use_carried_slack=True,
    )
    assert set(chosen.tolist()) == {0, 1}
    assert clipped["pos_selection_cap"] == pytest.approx(2.005 / 1024)


def test_live_residual_ranking_spends_a_verified_margin_inside_the_signed_prefix():
    score = torch.tensor([1., 1., 1.01, 1.03, 1.06]) / 1024
    energy = torch.tensor([10., 8., 2., 1., 0.])
    stats = {}
    chosen = curvature_selection.ranked_signed_prefix(
        score, energy, 2, 4.5 / 1024, stats=stats, budget_window=(2, 0.),
        minimize_signed_spend=True, use_carried_slack=True, signed_spend_margin=.10 / 1024,
    )
    assert set(chosen.tolist()) == {3, 4}
    assert stats["pos_selection_cap"] == stats["budget_pos"] == 2.10 / 1024
    assert score[chosen].sum(dtype=torch.float64).item() <= stats["pos_selection_cap"]
    assert stats["pos_selection_energy_penalty"] == 1. < stats["pos_minimum_energy_penalty"]


@pytest.mark.parametrize("margin", [-1., float("nan"), float("inf"), True, .01])
def test_invalid_spend_margin_is_rejected(margin):
    with pytest.raises(ValueError, match="signed spend margin"):
        curvature_selection.ranked_signed_prefix(torch.ones(1), torch.ones(1), 1, 1., signed_spend_margin=margin)


def test_rank_tradeoff_improves_on_cheapest_prefix_without_undershooting_count():
    score = torch.tensor([1., 2., 4., 6.])
    curvature = torch.tensor([12., 5., 1., 0.])
    selected = curvature_selection.ranked_signed_prefix(score, curvature, target=2, budget=6.)
    assert set(selected.tolist()) == {1, 2}
    assert score[selected].sum(dtype=torch.float64).item() == 6.


def test_joint_budget_can_cover_more_than_equal_per_item_allowance():
    score = torch.tensor([0.5, 1.5, 2.5, 2.625, 10.])
    curvature = torch.tensor([2., 3., 1., 0., 0.])
    selected = curvature_selection.ranked_signed_prefix(score, curvature, target=3, budget=6.)
    assert set(selected.tolist()) == {0, 2, 3}
    assert score[selected].sum(dtype=torch.float64).item() <= 6.


@pytest.mark.parametrize("minimize_signed_spend", [False, True])
def test_unaffordable_target_returns_exact_cheapest_prefix_in_fp64(minimize_signed_spend):
    # The stored FP32 values sum exactly to the rounded budget in FP32, but
    # their FP64 accumulation exceeds it by one unit of the smaller cost.
    score = torch.tensor([1.0, 2**-24], dtype=torch.float32)
    curvature = torch.tensor([0., 50.])
    assert score.sum().item() == 1.
    selected = curvature_selection.ranked_signed_prefix(score, curvature, target=2, budget=1.,
                                                         minimize_signed_spend=minimize_signed_spend)
    assert selected.tolist() == [1]


@pytest.mark.parametrize(("target", "minimum", "half"), [(3, 9., 1.), (7, None, 9.), (10, None, None), (0, 0., 0.)])
def test_signed_affordability_reports_the_full_and_half_frontiers(target, minimum, half):
    scores = torch.tensor([5., 1., 3., 7.])
    curvature = torch.tensor([1., 2., 4., 0.])
    stats = {}
    baseline = curvature_selection.ranked_signed_prefix(scores, curvature, target, 7.)
    selected = curvature_selection.ranked_signed_prefix(scores, curvature, target, 7., stats=stats)
    assert torch.equal(selected, baseline)
    assert stats["pos_min_target_spend"] == minimum
    assert stats["pos_min_half_spend"] == half


def test_live_signed_probe_measures_larger_count_without_cutting_it():
    scores = torch.tensor([.003, .001, .007, .005, .006, .002, .004, .008])
    stats = {}
    selected = curvature_selection.ranked_signed_prefix(scores, scores, 5, .05, stats=stats,
                                                         budget_window=(2, 0.), minimize_signed_spend=True,
                                                         use_carried_slack=True)
    assert set(selected.tolist()) == {0, 1, 3, 5, 6}
    assert stats["pos_larger_target"] == 6
    assert stats["pos_larger_minimum_spend"] == pytest.approx(.021)
    assert stats["pos_wider_target"] == 7
    assert stats["pos_wider_minimum_spend"] == pytest.approx(.028)
    assert stats["pos_sixty_percent_target"] == 8
    assert stats["pos_sixty_percent_minimum_spend"] == pytest.approx(.036)


def test_wider_live_offer_still_spends_only_the_carried_prefix():
    scores = torch.tensor([.021, .023, .024])
    stats = {}
    existing = curvature_selection.ranked_signed_prefix(scores, scores, 3, .05, stats={}, budget_window=(2, .02),
                                                          minimize_signed_spend=True, use_carried_slack=True)
    widened = curvature_selection.ranked_signed_prefix(scores, scores, 3, .05, stats=stats, budget_window=(2, .02),
                                                         minimize_signed_spend=True, use_carried_slack=True, carry_ceiling=.075)
    assert existing.numel() == 2 and widened.numel() == 3 and stats["pos_carry_ceiling"] == .075
    spent = .02 + float(scores[widened].double().sum())
    next_cut = curvature_selection.ranked_signed_prefix(scores, scores, 3, .05, stats=stats, budget_window=(3, spent),
                                                          minimize_signed_spend=True, use_carried_slack=True, carry_ceiling=.075)
    assert next_cut.numel() == 2
    assert spent + float(scores[next_cut].double().sum()) <= 3 * .05
    assert stats["budget_pos"] <= 3 * .05 - spent


def test_signed_budget_carry_preserves_the_charged_prefix_and_improves_later_count():
    curvature = torch.tensor([1., 2., 4., 0.])
    nominal = 0.02
    spent = nominal
    for slot, scores, expected in ((2, [.001, .003, .005, .006], .012),
                                   (3, [.001, .003, .005, .006], .012),
                                   (4, [.007, .008, .01, .012], .0255)):
        stats = {"budget_pos": nominal}
        selected = curvature_selection.ranked_signed_prefix(torch.tensor(scores), curvature, 3, nominal,
                                                             stats=stats, budget_window=(slot, spent))
        assert len(selected) == 3
        assert stats["budget_pos"] == pytest.approx(expected)
        spent += float(torch.tensor(scores)[selected].sum(dtype=torch.float64))
        assert spent <= slot * nominal

    without_credit = {}
    selected = curvature_selection.ranked_signed_prefix(torch.tensor([.007, .008, .01, .012]), curvature, 3, nominal,
                                                         stats=without_credit, budget_window=(4, 3 * nominal))
    assert len(selected) == 2 and without_credit["budget_pos"] == pytest.approx(nominal)


@pytest.mark.parametrize("minimize_signed_spend", [False, True])
def test_late_cut_can_use_saved_credit_with_a_larger_individual_limit(minimize_signed_spend):
    nominal, prior_spend = .0084835303347286, .09942239771673922
    score = torch.tensor([.005, .005, .00503734])
    curvature = torch.ones_like(score)
    current, expanded = {}, {}
    original = curvature_selection.ranked_signed_prefix(score, curvature, 3, nominal, stats=current,
                                                         budget_window=(14, prior_spend),
                                                         minimize_signed_spend=minimize_signed_spend)
    full = curvature_selection.ranked_signed_prefix(score, curvature, 3, nominal, stats=expanded,
                                                     budget_window=(14, prior_spend), carry_multiplier=2.,
                                                     minimize_signed_spend=minimize_signed_spend)
    assert len(original) == 2 and len(full) == 3
    assert current["budget_pos"] == pytest.approx(1.5 * nominal)
    assert prior_spend + expanded["budget_pos"] <= 14 * nominal
    assert float(score[full].sum(dtype=torch.float64)) <= expanded["budget_pos"]


def test_equal_curvature_prefers_cheaper_items_and_then_original_index():
    score = torch.tensor([3., 1., 2., 1.])
    selected = curvature_selection.ranked_signed_prefix(score, torch.zeros_like(score), target=2, budget=6.)
    assert selected.tolist() == [1, 3]


def test_weak_signed_scores_are_penalized_without_changing_their_budget_cost():
    cost = torch.tensor([1e-8, 2e-8, 8e-8, 9e-8])
    rms = torch.tensor([2e-7, 2e-7, 2e-7, 2e-7])
    discount = torch.tensor([.1, .2, .3, .4])
    base = rms.square() * discount
    stronger = reconstruction.curvature_penalty(cost, rms, discount, emphasize_signed_strength=True)
    budget = 1.05e-7
    unweighted = curvature_selection.ranked_signed_prefix(cost, base, 2, budget)
    selected = curvature_selection.ranked_signed_prefix(cost, stronger, 2, budget)
    assert set(unweighted.tolist()) == {0, 1}
    assert 2 in selected.tolist()
    assert float(cost[selected].sum(dtype=torch.float64)) <= budget


@pytest.mark.parametrize("rank_samples", [None, 1024])
def test_activation_residual_ranking_changes_the_full_cut_within_the_same_signed_offer(monkeypatch, rank_samples):
    parameter = torch.nn.Parameter(torch.tensor([[1., 2., 3., 100.]]))
    optimizer = torch.optim.Adam([parameter])
    risk = torch.tensor([[.7, .3, .1, 1.]])
    optimizer.state[parameter]["step"] = torch.tensor(1.)
    optimizer.state[parameter]["exp_avg_sq"] = (.001 * (risk / parameter.detach()).square())
    state = SimpleNamespace(
        halt=HaltWeights([parameter]), optimizer=optimizer, pruner=SignedPruner(.025),
        collector=SimpleNamespace(grads=[.01 / parameter.detach()]),
        prunables=[SimpleNamespace(name="head", group="head", param=parameter)],
    )
    gram = torch.zeros(1, reconstruction.BLOCK, reconstruction.BLOCK)
    gram[0, :4, :4] = torch.eye(4)
    settings = {"block": True, "curvature": True, "minimize_signed_spend": True, "signed_spend_margin": .001}
    old, baseline = reconstruction.select_edits(state, {"head": gram}, 2, 1., **settings)
    new, residual = reconstruction.select_edits(state, {"head": gram}, 2, 1., activation_residual=True, **settings)
    assert old["head"]["index"].tolist() == [1, 2]
    assert new["head"]["index"].tolist() == [0, 1]
    assert residual["pos_n"] == baseline["pos_n"] == 2
    assert residual["budget_pos"] == baseline["budget_pos"]
    assert residual["pos_sum"] <= residual["budget_pos"]

    state.step = 64
    state.cfg = SimpleNamespace(prune=SimpleNamespace(
        bounded_method="curvature", bounded_risk_cap=1., adaptive_cut_target=2, bounded_budget_carry=True,
        every=64, minimize_signed_spend=True, signed_spend_margin=.001, first_cut_only_spend_margin=True,
        live_activation_residual=True,
    ))
    state.collector.steps = 64
    state.channel_pairs = {"head": gram}
    state.removed_since_defrost = 0
    state.pruner.history.append({"step": 0, "pos_sum": .02})
    if rank_samples is not None:
        state.cfg.prune.refresh_reconstruction = True
        state.cfg.prune.reconstruction_rank_samples = rank_samples
        state.model, state.reconstruction_inputs, state.scaler = object(), object(), None
        refreshed = {"head": gram.clone()}
        layouts = []

        def refresh(model, layout, inputs, *, samples, dtype):
            assert model is state.model and layout is state.channel_pairs and inputs is state.reconstruction_inputs
            assert samples == rank_samples and dtype == torch.bfloat16
            return refreshed

        def observe(fn):
            def watched(current_state, layout, *args, **kwargs):
                layouts.append(layout)
                return fn(current_state, layout, *args, **kwargs)
            return watched

        monkeypatch.setattr(reconstruction, "refresh_block_layout", refresh)
        monkeypatch.setattr(reconstruction, "select_edits", observe(reconstruction.select_edits))
        monkeypatch.setattr(reconstruction, "apply_edits", observe(reconstruction.apply_edits))
    updates = []
    prune_hook(SimpleNamespace(log=lambda step, kind, **stats: updates.append(stats)), start=0)(state)
    stats = updates[0]
    assert state.halt.n_pruned() == 2 and state.removed_since_defrost == 2
    assert torch.equal(state.halt.masks[0], torch.tensor([[True, True, False, False]]))
    assert stats["pos_selection_energy_penalty"] <= stats["pos_minimum_energy_penalty"]
    assert stats["pos_sum"] <= stats["pos_selection_cap"] <= stats["budget_pos"]
    if rank_samples is not None:
        assert len(layouts) == 2 and all(layout is refreshed for layout in layouts)
        assert stats["reconstruction_rank_samples"] == rank_samples


def test_current_activations_improve_the_survivor_fit_without_mutating_the_parent():
    model = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False))
    x = torch.linspace(-1., 1., 64).repeat(2, 1).T.contiguous()
    layout = {"0.weight": reconstruction.block_gram(torch.eye(2))}
    head = model[0].weight.detach().clone()
    rng = torch.random.get_rng_state()
    fixed_gram = layout["0.weight"].clone()
    actual = reconstruction.refresh_block_layout(model, layout, x)["0.weight"]
    weights = torch.tensor([[2., 1.]])
    victims, survivors = torch.tensor([[True, False]]), torch.tensor([[False, True]])
    fit = reconstruction.fit_block_survivors
    error = lambda fitted: (x @ (weights - fitted).T).square().mean()
    assert error(fit(weights, victims, survivors, actual)) < .05 * error(fit(weights, victims, survivors, fixed_gram))
    assert torch.equal(model[0].weight, head) and torch.equal(layout["0.weight"], fixed_gram)
    assert torch.equal(torch.random.get_rng_state(), rng) and not model[0]._forward_pre_hooks


def test_denser_current_activations_keep_the_frozen_to_current_weight():
    model = torch.nn.Sequential(torch.nn.Linear(2, 1, bias=False))
    x = torch.linspace(-1., 1., 2048).reshape(1024, 2)
    frozen = reconstruction.block_gram(torch.ones_like(x[:256])) * reconstruction.INITIAL_LAYOUT_BATCHES
    result = reconstruction.refresh_block_layout(model, {"0.weight": frozen}, x, samples=1024)
    expected = frozen + reconstruction.block_gram(x) * (reconstruction.INITIAL_LAYOUT_BATCHES / 4)
    assert torch.equal(result["0.weight"], expected)


def test_curvature_compensation_limit_preserves_victims_and_helpful_fit(monkeypatch):
    from sparsify.pruning import block_reconstruction

    weights = torch.ones(3, 2)
    gradient = torch.tensor([[.5, 2.], [.5, -2.], [.2, 1.]])
    layout = {"head": torch.ones(1, 2, 2)}
    edits = {"head": {"index": torch.tensor([0, 2, 4]), "value": weights[:, 0], "wdw": gradient[:, 0]}}
    victim_benefit = gradient[:, 0].double()
    initial_stats = {"pos_n": 3, "cut_target": 3, "pos_sum": float(victim_benefit.sum())}

    def apply(**kwargs):
        param = torch.nn.Parameter(weights.clone())
        state = SimpleNamespace(
            halt=HaltWeights([param]),
            prunables=[SimpleNamespace(name="head", group="head", param=param)],
            pruner=SignedPruner(2.),
            collector=SimpleNamespace(grads=[gradient]),
        )
        stats = initial_stats.copy()
        reconstruction.apply_edits(state, layout, edits, stats, "curvature", **kwargs)
        fitted = param.detach()
        cost = (fitted[:, 1].double() - weights[:, 1]) * gradient[:, 1]
        return fitted, state.halt.masks[0], stats, cost

    baseline, mask, default_stats, baseline_cost = apply()
    assert baseline_cost[0] > victim_benefit[0]
    assert baseline_cost[2] > victim_benefit[2]
    assert default_stats == initial_stats
    expected = reconstruction.fit_block_survivors(weights, mask, ~mask, layout["head"])
    assert torch.equal(baseline, expected)

    fitted, limited_mask, stats, limit_cost = apply(limit_compensation=True)
    assert torch.equal(limited_mask, mask)
    assert fitted[:, 0].tolist() == [0., 0., 0.]
    assert limit_cost[0] == victim_benefit[0] / 2
    assert fitted[1, 1] == baseline[1, 1]
    assert fitted[2, 1] == weights[2, 1]  # Rounding the scaled fit would exceed the cap.
    assert torch.all(limit_cost <= victim_benefit / 2)
    assert stats == {
        **initial_stats,
        "compensation_limited_rows": 2,
        "compensation_reverted_rows": 1,
        "compensation_projected_cost": float(limit_cost.sum()),
        "compensation_unlimited_cost": float(baseline_cost.sum()),
    }
    calls = []
    normalize = block_reconstruction._normalized_system

    def tracked(*args, **kwargs):
        calls.append(1)
        return normalize(*args, **kwargs)

    monkeypatch.setattr(block_reconstruction, "_normalized_system", tracked)
    inward, inward_mask, projected_stats, inward_cost = apply(limit_compensation=True, project_compensation=True)
    assert len(calls) == 1
    assert torch.equal(inward_mask, mask)
    assert inward[1, 1] == baseline[1, 1]
    assert torch.all(inward_cost <= victim_benefit / 2)
    assert inward_cost[2].item() == pytest.approx(.1, abs=1e-6)
    assert projected_stats["compensation_projected_rows"] == 2
    assert projected_stats["compensation_reverted_rows"] == 0

    def separate_fit_and_solver(weights, victims, survivors, gram):
        return (block_reconstruction.fit_block_survivors(weights, victims, survivors, gram),
                block_reconstruction.block_compensation_solver(weights, gram))

    monkeypatch.setattr(reconstruction, "fit_block_survivors_and_solver", separate_fit_and_solver)
    old_weights, old_mask, old_stats, old_cost = apply(limit_compensation=True, project_compensation=True)
    assert torch.equal(inward, old_weights) and torch.equal(inward_mask, old_mask)
    assert projected_stats == old_stats and torch.equal(inward_cost, old_cost)


def test_curvature_compensation_projection_preserves_the_higher_energy_block():
    weights = torch.ones(1, 4)
    gradient = torch.tensor([[.5, 1., .5, 1.]])
    inputs = torch.tensor([[2., 2., 0., 0.], [0., 0., 1., 1.]], dtype=weights.dtype)
    gram = torch.stack([inputs[:, cols].T @ inputs[:, cols] for cols in (slice(2), slice(2, 4))])
    edits = {"head": {"index": torch.tensor([0, 2]), "value": weights[0, ::2], "wdw": gradient[0, ::2]}}

    def apply(**kwargs):
        parameter = torch.nn.Parameter(weights.clone())
        state = SimpleNamespace(
            halt=HaltWeights([parameter]),
            prunables=[SimpleNamespace(name="head", group="head", param=parameter)],
            pruner=SignedPruner(2.),
            collector=SimpleNamespace(grads=[gradient]),
        )
        stats = {"pos_n": 2, "cut_target": 2, "pos_sum": 1.}
        reconstruction.apply_edits(state, {"head": gram}, edits, stats, "curvature",
                                   limit_compensation=True, **kwargs)
        fitted = parameter.detach()
        activation_error = ((weights - fitted) @ inputs.T).square().sum()
        cost = ((fitted - weights)[0, 1::2] * gradient[0, 1::2]).sum()
        return state.halt.masks[0], stats, activation_error, cost

    scalar_mask, scalar_stats, scalar_error, scalar_cost = apply()
    mask, stats, error, cost = apply(project_compensation=True)

    assert torch.equal(mask, scalar_mask) and mask.tolist() == [[True, False, True, False]]
    assert "compensation_projected_rows" not in scalar_stats
    assert stats["compensation_projected_rows"] == 1
    assert stats["compensation_unlimited_cost"] == scalar_stats["compensation_unlimited_cost"]
    assert stats["compensation_projected_cost"] == cost.item()
    assert scalar_cost.item() == pytest.approx(.5)
    assert cost <= .5 and cost.item() == pytest.approx(.5)
    assert error < .8 * scalar_error


@pytest.mark.parametrize(("limit", "project"), [(False, False), (True, False), (True, True)])
def test_live_curvature_logs_compensation_when_enabled(limit, project):
    parameter = torch.nn.Parameter(torch.ones(1, 2))
    parameter.grad = torch.tensor([[2., .5]])
    collector = GradientsCollector([parameter], 0.)
    collector.collect()
    optimizer = torch.optim.AdamW([parameter])
    optimizer.state[parameter].update(step=torch.tensor(1.), exp_avg_sq=torch.full_like(parameter, .0001))
    cfg = SimpleNamespace(prune=SimpleNamespace(
        bounded_method="curvature", adaptive_cut_target=1, bounded_risk_cap=1., limit_compensation=limit,
        project_compensation=project, fresh_window=True,
    ))
    state = SimpleNamespace(
        cfg=cfg, optimizer=optimizer, collector=collector, halt=HaltWeights([parameter]), pruner=SignedPruner(1.),
        channel_pairs={"head": reconstruction.block_gram(torch.ones(8, 2))},
        prunables=[SimpleNamespace(name="head", group="head", param=parameter)],
        step=13, removed_since_defrost=0,
    )
    events = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: events.append((step, kind, stats)))

    prune_hook(logger, start=9)(state)

    assert state.halt.masks[0].tolist() == [[False, True]]
    assert state.removed_since_defrost == 1 and collector.steps == 0
    step, kind, stats = events[0]
    assert (step, kind) == (13, "prune") and stats["collector_steps"] == 1
    if limit:
        assert parameter[0, 0].item() == 1.125
        assert stats["compensation_projected_cost"] == .25
        assert stats["compensation_unlimited_cost"] > stats["pos_sum"] == .5
        assert state.pruner.history[-1]["compensation_limited_rows"] == 1
        assert stats.get("compensation_projected_rows") == (1 if project else None)
    else:
        assert parameter[0, 0].item() > 1.25
        assert not any(key.startswith("compensation_") for key in stats)


@pytest.mark.parametrize(("scores", "target", "budget"), [([], 5, 3.), ([1.], 0, 3.), ([1.], 1, 0.)])
def test_empty_selection(scores, target, budget):
    score = torch.tensor(scores)
    selected = curvature_selection.ranked_signed_prefix(score, torch.zeros_like(score), target, budget)
    assert selected.shape == (0,)
    assert selected.dtype == torch.long


@pytest.mark.parametrize(("scores", "curvatures"), [([0.], [1.]), ([1.], [-1.]), ([1.], [float("inf")])])
def test_rejects_invalid_candidate_values(scores, curvatures):
    with pytest.raises(ValueError):
        curvature_selection.ranked_signed_prefix(torch.tensor(scores), torch.tensor(curvatures), 1, 2.)


def test_row_cut_limit_uses_live_fan_in_and_keeps_affordable_positive_candidates():
    scores = torch.tensor([[.40, .12, .11, .13, .05], [.02, .10, .09, .11, .01]])
    live = torch.tensor([[True, True, True, True, True], [True, False, True, False, False]])
    eligible = torch.tensor([[True, True, True, True, False], [True, False, True, False, False]])
    actual = reconstruction.cap_row_cuts(scores, live, eligible, .25)
    assert actual.tolist() == [[False, True, True, False, False], [True, False, False, False, False]]


@pytest.mark.parametrize("resume_after", [32, 47])
@pytest.mark.parametrize("target", [1, 2])
def test_live_two_panel_backfill_resumes_and_rejects_a_rounded_false_sign(resume_after, target):
    p = torch.nn.Parameter(torch.tensor([[1., 1., 1., 1., 100.]]))
    collector = GradientsCollector([p], 0.)
    collector.configure_panels([0], 64)
    for _ in range(32):
        p.grad = torch.tensor([[2.e-8, 2.e-9, 1.02e-8, -2.e-9, 0.]])
        collector.collect()
    first_mean = collector.grads[0].clone()
    for step in range(32, 64):
        if step == resume_after:
            resumed = GradientsCollector([p], 0.)
            resumed.load_state_dict(collector.state_dict())
            resumed.configure_panels([0], 64)
            collector = resumed
        p.grad = torch.tensor([[2.e-8, 2.e-9, -5.e-17, 7.e-9, 0.]])
        collector.collect()
    assert (2 * resumed.grads[0].double() - first_mean.double())[0, 2] > 0
    assert not resumed.panel_history["second"][0][0, 2] > 0

    optimizer = torch.optim.AdamW([p])
    optimizer.state[p].update(step=torch.tensor(1.), exp_avg_sq=torch.full_like(p, .0001))
    state = SimpleNamespace(
        cfg=SimpleNamespace(prune=SimpleNamespace(
            bounded_method="curvature", bounded_risk_cap=1., adaptive_cut_target=target, fresh_window=True,
            every=64, live_panel_floor=1.e-9,
        )),
        optimizer=optimizer, collector=resumed, halt=HaltWeights([p]), pruner=SignedPruner(3.e-8, noise_floor=1.e-8),
        channel_pairs={"head": reconstruction.block_gram(torch.eye(5))},
        prunables=[SimpleNamespace(name="head", group="head", param=p)],
        step=64, removed_since_defrost=0,
    )
    events = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: events.append(stats))

    prune_hook(logger)(state)

    assert state.halt.masks[0].tolist() == [[True, target == 2, False, False, False]]
    assert events[0].get("panel_backfill_n") == (1 if target == 2 else None)
    assert events[0].get("panel_half_updates") == (32 if target == 2 else None)
    assert events[0]["pos_sum"] <= 3.e-8
    assert resumed.steps == 0 and not resumed.panel_history


def test_live_risk_backfill_uses_the_first_finite_tier_that_fills_the_cut():
    p = torch.nn.Parameter(torch.tensor([[1., 1., 1., 100.]]))
    p.grad = torch.tensor([[.02, .03, .04, 0.]])
    collector = GradientsCollector([p], 0.)
    collector.collect()
    optimizer = torch.optim.AdamW([p])
    risk = torch.tensor([[.6, 1.05, 1.21, 1.]])
    optimizer.state[p].update(step=torch.tensor(1.), exp_avg_sq=.001 * (risk / p.detach()).square())
    state = SimpleNamespace(
        cfg=SimpleNamespace(prune=SimpleNamespace(
            bounded_method="curvature", bounded_risk_cap=1., bounded_risk_backfill_caps=[1.10, 1.25],
            adaptive_cut_target=2, fresh_window=True,
        )),
        optimizer=optimizer, collector=collector, halt=HaltWeights([p]), pruner=SignedPruner(.1, noise_floor=1e-8),
        channel_pairs={"head": reconstruction.block_gram(torch.eye(4))},
        prunables=[SimpleNamespace(name="head", group="head", param=p)],
        step=64, removed_since_defrost=0,
    )
    rows = []
    prune_hook(SimpleNamespace(log=lambda step, kind, **stats: rows.append(stats)))(state)
    assert state.halt.masks[0].tolist() == [[True, True, False, False]]
    assert rows[0]["risk_cap"] == 1.10 and rows[0]["risk_backfill_base_shortfall"] == 1
    assert rows[0]["pos_sum"] <= .1


@pytest.mark.parametrize(("step", "reason"), [
    (64, None), (128, None), (192, None), (64, "activation_energy"), (192, "activation_energy"),
    (64, "agreement_gain"), (128, "incomplete_panels"),
])
def test_live_consensus_checks_first_two_windows_and_keeps_the_activation_energy_bound(step, reason):
    consensus_weight = 3. if reason == "activation_energy" else 1.
    p = torch.nn.Parameter(torch.tensor([[2., .5, consensus_weight, 100.]]))
    gradient = torch.tensor([[.01, .012, .014, 0.]]) / p.detach()
    collector = GradientsCollector([p], 0.)
    collector.configure_panels([0], 64)
    panels = [torch.tensor([[-.5, -.5, 1., 1.]]), torch.tensor([[2.5, 2.5, 1., 1.]])]
    if reason == "agreement_gain":
        panels = [torch.ones_like(gradient)] * 2
    for update in range(63 if reason == "incomplete_panels" else 64):
        if step == 128 and update == 47:
            resumed = GradientsCollector([p], 0.)
            resumed.load_state_dict(collector.state_dict())
            resumed.configure_panels([0], 64)
            collector = resumed
        p.grad = gradient * panels[update // 32]
        collector.collect()
    optimizer = torch.optim.AdamW([p])
    optimizer.state[p].update(step=torch.tensor(1.), exp_avg_sq=torch.full_like(p, 1.e-8))
    pruner = SignedPruner(.05, noise_floor=1.e-8)
    pruner.history.extend({"step": previous, "pos_sum": .01} for previous in range(0, step, 64))
    state = SimpleNamespace(
        cfg=SimpleNamespace(prune=SimpleNamespace(
            bounded_method="curvature", bounded_risk_cap=1., adaptive_cut_target=1, fresh_window=True,
            every=64, live_panel_consensus=True, bounded_budget_carry=True, minimize_signed_spend=True,
            signed_spend_margin=.008, live_activation_residual=True, row_cut_fraction=.75,
        )),
        tracker={}, stop=False, optimizer=optimizer, collector=collector, halt=HaltWeights([p]), pruner=pruner,
        channel_pairs={"head": reconstruction.block_gram(torch.eye(4))},
        prunables=[SimpleNamespace(name="head", group="head", param=p)],
        step=step, removed_since_defrost=0,
    )
    events = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: events.append({"kind": kind, "step": step, **stats}))

    prune_hook(logger)(state)

    allowed = reason is None
    if step <= 128:
        screen = events.pop(0)
        assert screen["kind"] == "panel_consensus_screen"
        if reason == "incomplete_panels":
            assert (screen["baseline_count"], screen["consensus_count"]) == (0, 0)
        else:
            assert (screen["baseline_count"], screen["consensus_count"]) == (1, 1)
            assert (screen["baseline_agreeing"], screen["consensus_agreeing"]) == (int(reason == "agreement_gain"), 1)
        assert screen["passed"] is allowed
        assert screen.get("reason") == reason
    assert state.stop is not allowed
    assert state.halt.masks[0].tolist() == [[False, False, allowed, False]]
    if allowed:
        assert len(events) == 1
        cut = events[0]
        assert cut["kind"] == "prune"
        assert cut["live_panel_consensus"] is True
        assert (cut["panel_half_updates"], cut["panel_agreement_selected"], cut["panel_agreement_available"]) == (32, 1, 1)
        assert cut["pos_sum"] == pytest.approx(.014)
        assert cut["pos_minimum_energy_penalty"] > cut["pos_selection_energy_penalty"]
        assert state.pruner.history[-1]["step"] == step
    else:
        assert [(row["kind"], row["reason"]) for row in events] == ([("panel_consensus_stop", reason)] if step > 128 else [])
        assert state.pruner.history[-1]["step"] == step - 64
        assert state.tracker["panel_consensus_stop"] == step


@pytest.mark.parametrize(("step", "weight", "nominal", "target", "baseline", "selected"), [
    (64, .51, .05, 1, .25, 2),
    (64, 1., .05, 1, .25, None),
    (192, 1., .05, 1, .25, 1),
    (192, 1., .01, 2, 4., 2),
])
def test_live_energy_capped_consensus_logs_raw_evidence_and_applies_only_passing_cut(
    step, weight, nominal, target, baseline, selected,
):
    p = torch.nn.Parameter(torch.tensor([[2., .5, weight, 100.]]))
    gradient = torch.tensor([[.01, .012, .014, 0.]]) / p.detach()
    collector = GradientsCollector([p], 0.)
    collector.configure_panels([0], 64)
    for window in (torch.tensor([[-.5, -.5, 1., 1.]]), torch.tensor([[2.5, 2.5, 1., 1.]])):
        for _ in range(32):
            p.grad = gradient * window
            collector.collect()
    optimizer = torch.optim.AdamW([p])
    optimizer.state[p].update(step=torch.tensor(1.), exp_avg_sq=torch.full_like(p, 1.e-8))
    pruner = SignedPruner(nominal, noise_floor=1e-8)
    pruner.history.extend({"step": previous, "pos_sum": .005} for previous in range(0, step, 64))
    state = SimpleNamespace(
        cfg=SimpleNamespace(prune=SimpleNamespace(
            bounded_method="curvature", bounded_risk_cap=1., adaptive_cut_target=target, fresh_window=True,
            every=64, live_panel_consensus=True, live_panel_consensus_energy_cap=1.10,
            bounded_budget_carry=True, minimize_signed_spend=True, signed_spend_margin=.008,
            live_activation_residual=True, row_cut_fraction=.75,
        )),
        tracker={}, stop=False, optimizer=optimizer, collector=collector, halt=HaltWeights([p]), pruner=pruner,
        channel_pairs={"head": reconstruction.block_gram(torch.eye(4))},
        prunables=[SimpleNamespace(name="head", group="head", param=p)],
        step=step, removed_since_defrost=0,
    )
    events = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: events.append({"kind": kind, "step": step, **stats}))

    prune_hook(logger)(state)

    expected_kinds = ["panel_consensus_screen"] if step == 64 else []
    if selected is not None:
        expected_kinds.append("prune")
    assert [row["kind"] for row in events] == expected_kinds
    expected_energy = weight**2 if selected == 2 else .25
    for row in events:
        assert row["baseline_activation_penalty"] == pytest.approx(baseline)
        assert row["pos_minimum_energy_penalty"] == pytest.approx(4.)
        assert row["pos_selection_energy_penalty"] == pytest.approx(expected_energy)
        assert row["live_panel_consensus_energy_cap"] == 1.10
    if step == 64:
        assert events[0]["passed"] is (selected is not None)
        assert events[0].get("reason") == ("agreement_gain" if selected is None else None)
    assert state.stop is (selected is None)
    assert state.halt.masks[0].tolist() == [[i == selected for i in range(4)]]
    if selected is not None:
        cut = events[-1]
        assert "baseline_count" not in cut and cut["pos_n"] == 1 and cut["cut_target"] == target
        assert cut["pos_sum"] <= cut["pos_selection_cap"]
