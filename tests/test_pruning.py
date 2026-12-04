import math

import pytest
import torch
from torch import nn

from sparsify.models.params import density, param_groups, prunable
from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.defroster import Defroster
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner
from sparsify.pruning.select import select_budget

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def brute(scores, eligible, budget=None, max_count=None, floor=0.0, largest=False):
    flat = torch.cat([s.reshape(-1) for s in scores]).double()
    el = torch.cat([e.reshape(-1) for e in eligible]) & (flat > floor)
    cand = flat[el]
    order = cand.argsort(descending=largest)
    pref = cand[order].cumsum(0)
    ok = torch.ones_like(pref, dtype=torch.bool)
    if budget is not None:
        ok &= pref <= budget
    if max_count is not None:
        ok &= torch.arange(1, len(pref) + 1, device=pref.device) <= max_count
    r = int(ok.sum())
    sel = torch.zeros_like(flat, dtype=torch.bool)
    sel[el.nonzero().squeeze(1)[order[:r]]] = True
    return sel, (float(pref[r - 1]) if r else 0.0)


def _fmt(t, channels_last):
    # model weights are channels_last; a 3×3 conv weight is then non-contiguous (its reshape(-1) is a copy)
    return t.contiguous(memory_format=torch.channels_last) if channels_last and t.dim() == 4 else t


@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("largest", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_select_matches_bruteforce(seed, largest, channels_last):
    g = torch.Generator().manual_seed(seed)
    shapes = [(64, 32, 1, 1), (100,), (7, 9, 3, 3), (1,)]
    scores = [_fmt(torch.exp(torch.randn(s, generator=g) * 4).to(DEV) * torch.sign(torch.randn(s, generator=g)).to(DEV),
                   channels_last) for s in shapes]
    elig = [_fmt((torch.rand(s, generator=g) > 0.2).to(DEV), channels_last) for s in shapes]
    total = sum(float(s[(s > 1e-3) & e].sum()) for s, e in zip(scores, elig))
    for kw in ({"budget": total * 0.01}, {"budget": total * 0.5}, {"max_count": 50},
               {"budget": total * 0.3, "max_count": 200}, {"budget": total * 10}):
        masks, info = select_budget(scores, elig, floor=1e-3, largest=largest, **kw)
        ref, ref_sum = brute(scores, elig, floor=1e-3, largest=largest, **kw)
        got = torch.cat([m.reshape(-1) for m in masks])
        assert torch.equal(got, ref), kw
        assert info["n"] == int(ref.sum())
        assert math.isclose(info["sum"], ref_sum, rel_tol=1e-9, abs_tol=1e-12)


def test_select_empty():
    masks, info = select_budget([torch.zeros(5, device=DEV)], [torch.ones(5, dtype=torch.bool, device=DEV)],
                                budget=1.0)
    assert info["n"] == 0 and not masks[0].any()


def test_adam_rms_screen_preserves_signed_budget_and_protection():
    p = nn.Parameter(torch.ones(8))
    halt = HaltWeights([p])
    halt.protect[0][4] = 1
    collector = GradientsCollector([p], beta=0)
    collector.grads[0].copy_(torch.tensor([0.011, 0.012, 0.013, -0.014, 0.015, 0.016, 0.017, 0.018]))
    opt = torch.optim.AdamW([p], betas=(0.9, 0.5))
    # Bias correction doubles v at step one. The cheapest signed choice exceeds the RMS cap.
    opt.state[p] = {"step": torch.tensor(1.), "exp_avg_sq": torch.tensor([0.03, 0.01, 0.01, 0.01,
                                                                          0.01, 0., float("nan"), 0.01])}
    pruner = SignedPruner(0.026, noise_floor=0.01)
    result = pruner(halt, collector, optimizer=opt, max_rms_wdw=0.2)
    assert halt.masks[0].tolist() == [False, True, True, False, False, False, False, False]
    assert result["pos_sum"] == pytest.approx(0.025)
    assert result["max_rms_wdw"] == 0.2
    with pytest.raises(ValueError, match="Adam"):
        pruner(halt, collector, optimizer=torch.optim.SGD([p], lr=0.1), max_rms_wdw=0.2)


@pytest.mark.parametrize(("budget", "count_cap", "expected", "extra"), [
    (0.11, None, [0, 1, 2], 1), (0.081, 2, [0, 1], 0), (0.045, None, [0], 0),
])
def test_rms_backfill_spends_only_the_leftover_signed_budget(budget, count_cap, expected, extra):
    p = nn.Parameter(torch.ones(7))
    halt = HaltWeights([p])
    halt.protect[0][5] = 1
    collector = GradientsCollector([p], beta=0)
    collector.grads[0].copy_(torch.tensor([0.039, 0.04, 0.02, 0.03, 0.01, 0.011, -0.012]))
    opt = torch.optim.AdamW([p], betas=(0.9, 0.5))
    opt.state[p] = {"step": torch.tensor(1.), "exp_avg_sq": torch.tensor([.01, .01, .04, .04, .2, .04, .04])}
    pruner = SignedPruner(budget, noise_floor=.005, max_count=count_cap)
    result = pruner(halt, collector, optimizer=opt, max_rms_wdw=.2, rms_backfill_cap=.4)
    assert halt.masks[0].nonzero().flatten().tolist() == expected
    assert result["rms_backfill_n"] == extra
    assert result["pos_n"] == len(expected) and result["pos_sum"] <= budget
    assert result["pos_sum"] == pytest.approx(float(collector.grads[0][expected].sum()))


def test_collector_matches_manual_ema():
    p = nn.Parameter(torch.zeros(10, device=DEV))
    col = GradientsCollector([p], beta=0.25)
    ref = torch.zeros(10, device=DEV)
    for t in range(1, 9):
        grad = torch.randn(10, device=DEV)
        p.grad = grad.clone()
        col.collect()
        b = max(1 / t, 0.25)
        ref = (1 - b) * ref + b * grad
    assert torch.allclose(col.grads[0], ref, atol=1e-6)
    assert col.steps == 8


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3)
        self.dw = nn.Conv2d(8, 8, 3, groups=8)
        self.pw = nn.Conv2d(8, 16, 1)
        self.norm = nn.LayerNorm(16)
        self.classifier = nn.Linear(16, 4)

    def forward(self, x):
        x = self.pw(self.dw(self.conv(x))).mean((2, 3))
        return self.classifier(self.norm(x))


def test_prunable_registry():
    m = Tiny()
    items = prunable(m)
    assert [i.name for i in items] == ["conv.weight", "dw.weight", "pw.weight", "classifier.weight"]
    assert [i.group for i in items] == ["conv", "dw", "pw", "classifier"]
    groups = param_groups(m, lr=1e-3, weight_decay=0.1)
    decay = [g for g in groups if g["kind"] == "decay"]
    assert sum(len(g["params"]) for g in decay) == 4 and all(g["weight_decay"] == 0.1 for g in decay)
    assert all(g["weight_decay"] == 0.0 for g in groups if g["kind"] != "decay")
    assert sum(len(g["params"]) for g in groups) == len(list(m.parameters()))
    assert density(items)["compression"] == pytest.approx(1.0)


def test_layer_decay_scales_lr_by_depth():
    m = Tiny()  # depth units in order: conv, dw, pw, norm, classifier
    flat = param_groups(m, lr=1e-3, weight_decay=0.1)
    ld = param_groups(m, lr=1e-3, weight_decay=0.1, layer_decay=0.5)
    assert [g["name"] for g in flat] == [g["name"] for g in ld]  # same layout ⇒ checkpoints interchange
    scale = {g["name"].split("/")[1]: g["lr_scale"] for g in ld}
    assert scale == {"conv": 0.0625, "dw": 0.125, "pw": 0.25, "norm": 0.5, "classifier": 1.0}
    assert all(g["lr"] == pytest.approx(1e-3 * g["lr_scale"]) for g in ld)


def _setup(seed=0):
    torch.manual_seed(seed)
    m = Tiny().to(DEV)
    params = [i.param for i in prunable(m)]
    opt = torch.optim.AdamW(param_groups(m, lr=1e-2, weight_decay=0.5))
    return m, params, opt


def _step(m, opt, col=None, halt=None):
    x = torch.randn(4, 3, 8, 8, device=DEV)
    y = torch.randint(0, 4, (4,), device=DEV)
    opt.zero_grad()
    nn.functional.cross_entropy(m(x), y).backward()
    if col:
        col.collect()
    opt.step()
    if halt:
        halt.apply()


def test_pruned_weights_stay_zero_through_adamw_with_decay():
    m, params, opt = _setup()
    halt = HaltWeights(params)
    sel = [torch.rand_like(p) < 0.5 for p in params]
    halt.prune(sel)
    for _ in range(10):
        _step(m, opt, halt=halt)
    for p, s in zip(params, sel):
        assert (p[s] == 0).all()
        assert (p[~s] != 0).all()


def test_pruner_respects_budget_signs_and_protection():
    m, params, opt = _setup()
    col = GradientsCollector(params, beta=0.1)
    halt = HaltWeights(params)
    for _ in range(3):
        _step(m, opt, col, halt)
    protected = [torch.rand_like(p) < 0.3 for p in params]
    halt.restore(protected, protect_ticks=2)
    before = [p.detach().clone() for p in params]
    wdw = [b * g for b, g in zip(before, col.grads)]
    pos_total = sum(float(w[w > 0].sum()) for w in wdw)
    neg_total = sum(float((-w)[w < 0].sum()) for w in wdw)
    pr = SignedPruner(budget_pos=0.2 * pos_total, budget_neg=0.05 * neg_total)
    st = pr(halt, col)
    assert 0 < st["pos_sum"] <= 0.2 * pos_total and 0 < st["neg_sum"] <= 0.05 * neg_total
    for p, b, w, pt, mk in zip(params, before, wdw, protected, halt.masks):
        assert not (mk & pt).any()                    # protected untouched
        assert (p[mk] == 0).all() and torch.equal(p[~mk], b[~mk])  # only selected weights changed
    removed_pos = sum(float(w[mk & (w > 0)].sum()) for w, mk in zip(wdw, halt.masks))
    assert removed_pos == pytest.approx(st["pos_sum"], rel=1e-5)


def test_protection_countdown():
    _m, params, _opt = _setup()
    halt = HaltWeights(params)
    sel = [torch.ones_like(p, dtype=torch.bool) for p in params]
    halt.restore(sel, protect_ticks=2)
    assert not halt.prunable(0).any()
    halt.tick()
    assert not halt.prunable(0).any()
    halt.tick()
    assert halt.prunable(0).all()
    halt.tick()  # no underflow
    assert int(halt.protect[0].max()) == 0


def test_defroster_restores_ratio_and_protects():
    m, params, opt = _setup()
    col = GradientsCollector(params, beta=0.1)
    halt = HaltWeights(params)
    for _ in range(3):
        _step(m, opt, col, halt)
    n = halt.prune([torch.rand_like(p) < 0.5 for p in params])
    for _ in range(3):
        _step(m, opt, col, halt)
    st = Defroster(ratio=0.5, protect_ticks=3)(halt, col, opt, n_removed=n)
    assert 0 < st["restored"] <= round(0.5 * n)
    assert halt.n_pruned() == n - st["restored"]
    assert int(sum(int((pr == 3).sum()) for pr in halt.protect)) == st["restored"]


def test_dead_pixel_stopgrad_prevents_nan():
    """Zero pixels through a chain of RMSNorms: plain backward overflows to NaN, the stop-grad hook keeps it finite."""
    from timm.layers.norm import RmsNorm2d

    from sparsify.models.mnv5 import stop_grad_on_dead_pixels

    def chain():
        torch.manual_seed(0)
        layers = []
        for _ in range(16):
            layers += [nn.Conv2d(8, 8, 1, bias=False), RmsNorm2d(8, eps=1e-6)]
        return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=False), *layers).to(DEV)

    x = torch.rand(2, 3, 16, 16, device=DEV)
    x[:, :, :8] = 0  # black band
    for hooked in (False, True):
        net = chain()
        if hooked:
            assert stop_grad_on_dead_pixels(net) == 16
        out = net(x)
        out.mean().backward()  # like global pooling: every pixel (incl. dead) receives gradient
        finite = net[0].weight.grad.isfinite().all().item()
        assert finite == hooked


def test_rate_controller_scales_budgets_toward_target():
    from sparsify.pruning.pruner import SignedPruner

    p = SignedPruner(1e-3, 1e-2)
    # alive 1e6 → target 1e5 over 100 ticks, defrost returns half: net 2.28 %/tick → gross ≈ 45.6k wanted
    p.retarget(alive=1_000_000, target_alive=100_000, ticks_left=100, n_last=10_000, defrost_ratio=0.5)
    assert (p.budget_pos, p.budget_neg) == (2e-3, 2e-2)  # behind → ×2 (clipped)
    p.retarget(alive=1_000_000, target_alive=100_000, ticks_left=100, n_last=45_600, defrost_ratio=0.5)
    assert p.budget_pos == pytest.approx(2e-3, rel=0.01) and p.budget_neg / p.budget_pos == pytest.approx(10)
    p.retarget(alive=1_000_000, target_alive=100_000, ticks_left=100, n_last=400_000, defrost_ratio=0.5)
    assert p.budget_pos == pytest.approx(1e-3, rel=0.01)  # far ahead → ×0.5 (clipped)
    p.retarget(alive=90_000, target_alive=100_000, ticks_left=100, n_last=1000, defrost_ratio=0.5)
    assert p.budget_pos == pytest.approx(5e-4, rel=0.01)  # past the target → slow down
    p.retarget(alive=1_000_000, target_alive=100_000, ticks_left=100, n_last=0, defrost_ratio=0.5)
    assert p.budget_pos == pytest.approx(1e-3, rel=0.01)  # nothing removed (all below the floor) → ×2
