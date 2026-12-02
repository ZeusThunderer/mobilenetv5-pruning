import pytest
import torch

from sparsify.pruning import curvature_selection, reconstruction


def test_selects_lowest_curvature_when_budget_does_not_bind():
    score = torch.tensor([1., 2., 1., 3.])
    curvature = torch.tensor([3., 1., 2., 0.])
    selected = curvature_selection.ranked_signed_prefix(score, curvature, target=2, budget=5.)
    assert set(selected.tolist()) == {1, 3}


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


def test_unaffordable_target_returns_exact_cheapest_prefix_in_fp64():
    # The stored FP32 values sum exactly to the rounded budget in FP32, but
    # their FP64 accumulation exceeds it by one unit of the smaller cost.
    score = torch.tensor([1.0, 2**-24], dtype=torch.float32)
    curvature = torch.tensor([0., 50.])
    assert score.sum().item() == 1.
    selected = curvature_selection.ranked_signed_prefix(score, curvature, target=2, budget=1.)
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


def test_late_cut_can_use_saved_credit_with_a_larger_individual_limit():
    nominal, prior_spend = .0084835303347286, .09942239771673922
    score = torch.tensor([.005, .005, .00503734])
    curvature = torch.ones_like(score)
    current, expanded = {}, {}
    original = curvature_selection.ranked_signed_prefix(score, curvature, 3, nominal, stats=current,
                                                         budget_window=(14, prior_spend))
    full = curvature_selection.ranked_signed_prefix(score, curvature, 3, nominal, stats=expanded,
                                                     budget_window=(14, prior_spend), carry_multiplier=2.)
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
