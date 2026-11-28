import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner


def tensors(scores, risks):
    p = nn.Parameter(torch.ones(len(scores)))
    halt = HaltWeights([p])
    grads = GradientsCollector([p], beta=0)
    grads.grads[0].copy_(torch.tensor(scores))
    opt = torch.optim.AdamW([p], betas=(0.9, 0.5))
    opt.state[p] = {"step": torch.tensor(1.), "exp_avg_sq": 0.5 * torch.tensor(risks).float().square()}
    return halt, grads, opt


@pytest.mark.parametrize("streamed", [False, True])
def test_lowest_feasible_rms_then_exact_signed_prefix(monkeypatch, streamed):
    from sparsify.pruning import adaptive

    if streamed:
        monkeypatch.setattr(adaptive, "SHORTLIST_LIMIT", 1)
    halt, grads, opt = tensors([0.40, 0.20, 0.10, 0.08, 0.03, -0.001, 0.04],
                               [0.01, 0.02, 0.03, 0.04, 0.10, 0.001, 0.001])
    halt.protect[0][-1] = 2
    pruner = SignedPruner(.185, noise_floor=.01)
    row = pruner(halt, grads, optimizer=opt, adaptive_cut_target=2)
    assert torch.equal(halt.masks[0], torch.tensor([False, False, True, True, False, False, False]))
    assert row["pos_rms_ceiling"] == pytest.approx(.04)
    assert (row["pos_available"], row["pos_n"], row["pos_limit"]) == (5, 2, "target")
    assert row["pos_sum"] == pytest.approx(.18)


def test_adaptive_mixed_budgets_share_count_and_never_cancel():
    halt, grads, opt = tensors([-.01, -.02, -.03, .01, .02, .03, .04, .05, .06, .07], [1.] * 10)
    row = SignedPruner(.07, .015, noise_floor=.001, max_count=8)(
        halt, grads, optimizer=opt, adaptive_cut_target=12)
    assert row["neg_n"] == 1 and row["neg_sum"] < .015
    assert row["pos_n"] == 3 and row["pos_sum"] < .07
    assert row["pos_limit"] == row["neg_limit"] == "budget"
    assert row["cut_target"] == 8 and int(halt.masks[0].sum()) == 4


def test_depletion_reselects_rms_each_tick_and_excludes_masked_weights():
    halt, grads, opt = tensors([.01] * 22, list(range(1, 23)))
    pruner = SignedPruner(.1, noise_floor=.001)
    for i in range(5):
        row = pruner(halt, grads, optimizer=opt, adaptive_cut_target=4)
        assert (row["pos_n"], row["pos_rms_ceiling"]) == (4, (i + 1) * 4)
    row = pruner(halt, grads, optimizer=opt, adaptive_cut_target=4)
    assert (row["pos_n"], row["pos_limit"]) == (2, "pool")
    assert math.isclose(row["pos_sum"], .02, rel_tol=1e-6)


@pytest.mark.parametrize("shortlist", [1, 100])
def test_risk_search_bracket_respects_the_fp64_budget(monkeypatch, shortlist):
    from sparsify.pruning import adaptive

    monkeypatch.setattr(adaptive, "SHORTLIST_LIMIT", shortlist)
    halt, grads, opt = tensors([.1, .1, .05, .04], [1., 1., 2., 3.])
    row = SignedPruner(.2)(halt, grads, optimizer=opt, adaptive_cut_target=2)
    assert row["pos_rms_ceiling"] == 2. and not halt.masks[0][-1]


def test_negative_fraction_is_bounded_by_realized_gross_count_with_few_positives():
    halt, grads, opt = tensors([-.001] * 10 + [.02] * 3 + [float("nan")], [1.] * 14)
    row = SignedPruner(.09, .01, noise_floor=.0001)(
        halt, grads, optimizer=opt, adaptive_cut_target=12)
    assert (row["pos_n"], row["neg_n"]) == (3, 1)
    assert int(halt.masks[0].sum()) == 4


@pytest.mark.parametrize(("negative_cost", "expected_negatives"), [(.00005, [2, 2, 2]), (.00012, [1, 2, 2])])
def test_sign_probe_matches_each_realized_positive_cohort_and_restores_parent(monkeypatch, tmp_path, negative_cost,
                                                                            expected_negatives):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import pruning_sign_probe as probe

    scores = [.0002] * 9 + [-negative_cost] * 3
    halt, collector, optimizer = tensors(scores, list(range(1, 13)))
    p = halt.params[0]
    model = nn.ParameterList([p])
    cfg = SimpleNamespace(model=SimpleNamespace(), prune=SimpleNamespace(), collector=SimpleNamespace(),
                          data=SimpleNamespace(root=tmp_path, batch_size=64),
                          aug=SimpleNamespace(img_size=224, eval_crop_pct=1., smoothing=.1))
    state = SimpleNamespace(step=8000, halt=halt, collector=collector, pruner=SignedPruner(.006, noise_floor=1e-8),
                            optimizer=optimizer, model=model, fwd=model, gpu_train=lambda x, y: (x, y))
    measured = []
    def dataset(root, split):
        assert split == "train"
        return SimpleNamespace(labels=[0])
    def memmap(root, split, *args, **kwargs):
        assert split == "holdout"
        return SimpleNamespace(batches=lambda *_: [])
    def fresh(*args, **kwargs):
        p.grad = 8000 * torch.tensor(scores)
        return 8000
    def evaluate(_, batches, *, smoothing):
        assert smoothing == .1
        measured.append((p == 0).clone())
        return {"loss": .68 + .001 * int(measured[-1][:9].sum()) + .0001 * int(measured[-1][-3:].sum())}
    monkeypatch.setattr(probe, "build_state", lambda _: state)
    monkeypatch.setattr(probe, "load", lambda _: cfg)
    monkeypatch.setattr(probe, "load_training_checkpoint", lambda *a, **kw: None)
    monkeypatch.setattr(probe, "autotune_headroom", lambda *_: None)
    monkeypatch.setattr(probe, "aug_cfg", lambda _: None)
    monkeypatch.setattr(probe, "PackedImageNet", dataset)
    monkeypatch.setattr(probe, "MemmapImages", memmap)
    monkeypatch.setattr(probe.grads, "shuffled_subset", lambda *_: [0])
    monkeypatch.setattr(probe.grads, "list_loader", lambda *_: [])
    monkeypatch.setattr(probe.grads, "grad_sums", fresh)
    monkeypatch.setattr(probe, "evaluate", evaluate)
    result = probe.measure(tmp_path / "run/ckpt/step_00008000", .006, 8)
    assert list(result["counts"].values()) == expected_negatives
    for ratio, n in zip(probe.RATIOS, expected_negatives, strict=True):
        pair = result["matched_holdouts"][ratio]
        assert pair["positive_count"] == 8 - n and pair["positive_ce"] == pytest.approx(.68 + .001 * (8-n))
        assert pair["mixed_ce"] - pair["positive_ce"] == pytest.approx(.0001 * n)
        assert result["losses"][ratio] - result["baseline"] == pytest.approx(.0001 * n)
    assert len(measured) == len(set(expected_negatives)) + len(probe.RATIOS)
    assert torch.equal(p, torch.ones_like(p))
    assert result["training_images"] == 8000
