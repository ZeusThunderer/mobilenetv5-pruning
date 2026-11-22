"""Exact, matched selections for the outlier screen."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_outliers")


def test_magnitude_exclusion_counts_only_live_weights_and_breaks_ties(screen):
    weights = torch.ones(206)
    weights[:6] = torch.tensor([0.0, 0.0, -5.0, 5.0, 5.0, 0.0])
    excluded = screen.largest_live_weights(weights)
    assert excluded.nonzero().flatten().tolist() == [2, 3]
    assert not screen.largest_live_weights(torch.zeros(100)).any()
    assert not screen.largest_live_weights(torch.ones(99)).any()


def test_positive_count_breaks_score_ties_by_tensor_and_flat_index(screen):
    scores = [torch.tensor([0.0, 2.0, 1.0, 2.0]), torch.tensor([2.0, -1.0, 2.0])]
    eligible = [torch.ones(4, dtype=torch.bool), torch.tensor([False, True, True])]
    masks, info = screen.select_positive_count(scores, eligible, 2, floor=0.0)
    assert [mask.nonzero().flatten().tolist() for mask in masks] == [[1, 2], []]
    assert info["sum"] == pytest.approx(3.0)
    with pytest.raises(ValueError, match="only 4"):
        screen.select_positive_count(scores, eligible, 5, floor=0.0)


def test_matched_cohorts_report_equal_counts_exclusions_and_overlap(screen):
    weight = torch.ones(102)
    weight[0] = 0.0
    weight[1] = -10.0
    stem = torch.tensor([1.0, 1.0])
    scores = [torch.full_like(weight, -1.0), torch.tensor([0.1, 0.2])]
    scores[0][:6] = torch.tensor([0.1, 0.5, 1.0, 2.0, 3.0, -1.0])
    items = [
        SimpleNamespace(name="body.weight", param=weight, group="block"),
        SimpleNamespace(name="stem.weight", param=stem, group="stem"),
    ]
    standard, variant, report = screen.cohorts(
        items, [lambda s=s: s for s in scores], count=2, budget=1.6, max_count=100
    )
    assert [m.nonzero().flatten().tolist() for m in standard] == [[1, 2], []]
    assert [m.nonzero().flatten().tolist() for m in variant] == [[2, 3], []]
    assert report["overlap"] == 1
    assert report["tensors"]["body.weight"]["magnitude_excluded"] == 1
    assert report["tensors"]["body.weight"]["standard_selected_excluded"] == 1
    assert report["standard"]["n"] == report["variant"]["n"] == 2


def test_comparison_restores_weights_and_reports_quality_deltas(screen):
    param = torch.tensor([2.0, 3.0])

    def measure():
        total = float(param.sum())
        return {"smoothed_ce": total, "plain_ce": total / 2, "top1": total / 10}

    standard = [torch.tensor([True, False])]
    variant = [torch.tensor([False, True])]
    result = screen.evaluate_arms([param], standard, variant, measure)
    assert result["variant"]["delta_smoothed_ce"] == -3.0
    assert result["variant"]["delta_plain_ce"] == -1.5
    assert result["variant_minus_standard"]["delta_top1_pp"] == pytest.approx(-10)
    assert torch.equal(param, torch.tensor([2.0, 3.0]))


def test_export_keeps_original_values_and_positive_scores(screen, tmp_path):
    weight = torch.tensor([0.0, -2.5, 3.0])
    item = SimpleNamespace(name="body.weight", param=weight)
    path = tmp_path / "variant.json"
    screen.write_selection(
        path,
        [item],
        [torch.tensor([False, True, False])],
        [lambda: torch.tensor([0.0, 2.0, 0.0])],
        {"n": 1, "sum": 2.0},
    )
    assert json.loads(path.read_text()) == {
        "info": {"n": 1, "sum": 2.0},
        "weights": [{"name": "body.weight", "index": 1, "value": -2.5, "wdw": 2.0}],
    }
    with pytest.raises(FileExistsError):
        screen.write_selection(path, [item], [], [], {"n": 1, "sum": 2.0})
