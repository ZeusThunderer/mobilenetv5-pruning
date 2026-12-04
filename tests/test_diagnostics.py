"""Step 3 diagnostics on tiny tensors / a tiny CNN (CPU)."""
import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from sparsify.diagnostics import cohorts, grads, perturb


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.c = nn.Conv2d(3, 8, 3)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        return self.fc(torch.relu(self.c(x)).mean((2, 3)))


def test_grad_sums_equal_full_batch_and_snapshot():
    torch.manual_seed(0)
    m = Tiny()
    params = [m.c.weight, m.fc.weight]
    xs, ys = torch.randn(12, 3, 8, 8), torch.randint(0, 4, (12,))
    snaps = {}
    n = grads.grad_sums(m, m, params, [(xs[i:i + 4], ys[i:i + 4]) for i in range(0, 12, 4)],
                        nn.functional.cross_entropy, snapshots=[4, 8],
                        on_snapshot=lambda k, g: snaps.setdefault(k, [t.clone() for t in g]))
    assert n == 12 and sorted(snaps) == [4, 8]
    got = [p.grad.clone() for p in params]
    m.zero_grad()
    nn.functional.cross_entropy(m(xs), ys, reduction="sum").backward()
    for a, b in zip(got, [p.grad for p in params], strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    m.zero_grad()
    nn.functional.cross_entropy(m(xs[:4]), ys[:4], reduction="sum").backward()
    torch.testing.assert_close(snaps[4][0], m.c.weight.grad, rtol=1e-5, atol=1e-6)


def test_dump_roundtrip_mean(tmp_path):
    sums = [torch.arange(6.0).view(2, 3), torch.ones(4)]
    grads.save_dump(tmp_path / "g.pt", 2, sums)
    d = grads.load_dump(tmp_path / "g.pt")
    torch.testing.assert_close(grads.mean_grad(d, 0), sums[0] / 2)
    # repeated calls must not mutate the (memory-mapped) dump: on CPU fp32, .to() returns the same tensor
    torch.testing.assert_close(grads.mean_grad(d, 0), sums[0] / 2)
    torch.testing.assert_close(grads.load_dump(tmp_path / "g.pt")["sums"][0], sums[0])  # file untouched
    assert d["n"] == 2 and not (tmp_path / "g.tmp").exists()


def test_gradient_prefix_metadata_keeps_actual_count(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    diag = importlib.import_module("diag")
    model = Tiny()
    param = model.fc.weight
    monkeypatch.setattr(
        diag, "load_model",
        lambda *a, **kw: (model, model, [SimpleNamespace(param=param)], {"aug": {}}),
    )
    monkeypatch.setattr(diag, "PackedImageNet", lambda *a: SimpleNamespace(labels=[0, 1]))
    monkeypatch.setattr(diag, "autotune_headroom", lambda *a: None)
    monkeypatch.setattr(diag, "GpuBatch", lambda *a, **kw: None)
    monkeypatch.setattr(diag.grads, "list_loader", lambda *a, **kw: [])

    def accumulate(*a, on_snapshot, **kw):
        param.grad = torch.ones_like(param)
        on_snapshot(8, [param.grad])
        return 12

    monkeypatch.setattr(diag.grads, "grad_sums", accumulate)
    diag.cmd_grads(SimpleNamespace(
        ckpt=str(tmp_path / "checkpoint"), out=str(tmp_path / "output"), fp32=True,
        device="cpu", no_compile=True, snapshots=[7], name="fresh", split="train",
        root=str(tmp_path), per_class=1, subset_seed=0, images=None, objective="train",
        aug_seed=0, batch_size=4, workers=0, no_aug=False, smoothing=0.1, dropout_seed=0,
    ))
    out = tmp_path / "output" / "grads"
    for name, actual, requested in (("fresh@7", 8, 7), ("fresh", 12, None)):
        metadata = json.loads((out / f"{name}.json").read_text())
        assert metadata["ckpt"] == str(tmp_path / "checkpoint")
        assert metadata["snapshot_target"] == requested
        assert metadata["n"] == grads.load_dump(out / f"{name}.pt")["n"] == actual
        assert metadata["elapsed_seconds"] >= 0


def test_shuffled_subset_and_list_sampler():
    labels = [c for c in range(5) for _ in range(10)]
    a, b = grads.shuffled_subset(labels, 4, seed=3), grads.shuffled_subset(labels, 4, seed=3)
    assert a == b and len(a) == 20 and sorted(a) != a  # deterministic, balanced, shuffled
    assert sorted(labels[i] for i in a) == sorted(c for c in range(5) for _ in range(4))
    assert list(grads.ListSampler(a[:3], epoch=2)) == [(2, i) for i in a[:3]]


def test_cells_and_table_match_brute_force():
    torch.manual_seed(0)
    wdw = torch.randn(1000) * 10.0 ** torch.randint(-12, -2, (1000,)).float()
    wdw[:5] = 0
    c = cohorts.cells(wdw)
    assert (c[:5] == -1).all()
    for v, cc in zip(wdw[5:].tolist(), c[5:].tolist(), strict=True):
        assert cohorts.cell_name(cc) == (math.floor(math.log10(abs(v))), 1 if v > 0 else -1)
    t = cohorts.CohortTable()
    t.add(c[:500], "pw", x=wdw[:500])
    t.add(c[500:], "dw", x=wdw[500:])
    rows = {(r["decade"], r["sign"]): r for r in t.rows()}
    for (d, s), r in rows.items():
        sel = [v for v in wdw.tolist() if v != 0 and math.floor(math.log10(abs(v))) == d and (v > 0) == (s > 0)]
        assert r["count"] == len(sel)
        assert math.isclose(r["sum_x"], sum(sel), rel_tol=1e-9)
    assert sum(r["count"] for r in t.rows("pw")) + sum(r["count"] for r in t.rows("dw")) == 995


def test_noise_floor():
    rows = [{"decade": d, "sign": s, "agree": a} for d, a in ((-12, 0.5), (-11, 0.55), (-10, 0.7), (-9, 0.9))
            for s in (1, -1)]
    assert cohorts.noise_floor(rows, "agree", 0.6) == 1e-10


def test_stratified_sample_fills_cells_uniquely():
    torch.manual_seed(1)
    ts = [torch.randn(50) * 10.0 ** torch.randint(-8, -3, (50,)).float() for _ in range(3)]
    s = perturb.stratified_sample([lambda t=t: t for t in ts], n_per_cell=3, seed=0)
    keys = {(x["tensor"], x["index"]) for x in s}
    assert len(keys) == len(s)
    for x in s:
        assert int(cohorts.cells(ts[x["tensor"]]).view(-1)[x["index"]]) == x["cell"]
    allc = torch.cat([cohorts.cells(t) for t in ts])
    for c in allc.unique().tolist():
        assert sum(x["cell"] == c for x in s) == min(3, int((allc == c).sum()))


def test_zeroed_restores_bit_exact():
    p = torch.randn(4, 5)
    ref = p.clone()
    m = torch.rand(4, 5) > 0.5
    with perturb.zeroed([p], [m]):
        assert (p[m] == 0).all() and torch.equal(p[~m], ref[~m])
    assert torch.equal(p, ref)
    with perturb.zeroed_one(p, 7):
        assert p.view(-1)[7] == 0
    assert torch.equal(p, ref)


def test_linearity_curve_selects_by_budget_and_restores():
    w = torch.tensor([1.0, 2.0, 3.0, -4.0, 5.0])
    g = torch.tensor([1e-3, 1e-3, 1e-3, 1e-3, 0.0])  # wdw = [1e-3, 2e-3, 3e-3, -4e-3, 0]
    ref = w.clone()
    loss = lambda: float(w.sum())  # stand-in for the holdout loss
    rows = perturb.linearity_curve([w], [lambda: w * g], loss, budgets=[1.5e-3, 3.5e-3, 1.0], sign=1)
    assert [r["n"] for r in rows] == [1, 2, 3]  # smallest positive wdw first; the zero-wdw weight never
    assert math.isclose(rows[1]["predicted"], -3e-3, rel_tol=1e-6)
    assert math.isclose(rows[1]["actual"], -3.0)  # zeroed w=1 and w=2
    assert torch.equal(w, ref)
    neg = perturb.linearity_curve([w], [lambda: w * g], loss, budgets=[1.0], sign=-1)
    assert neg[0]["n"] == 1 and math.isclose(neg[0]["predicted"], 4e-3, rel_tol=1e-6)
    floor = perturb.linearity_curve(
        [w], [lambda: w * g], loss, budgets=[1.0], sign=1, floor=1.5e-3
    )
    assert floor[0]["n"] == 2  # only wdw above the floor
    both = perturb.linearity_curve([w], [lambda: w * g], loss, budgets=[6.5e-3], sign=0)
    assert (
        both[0]["n"] == 3 and both[0]["predicted"] == 0
    )  # |wdw| 1e-3, 2e-3, 3e-3 (Σ 6e-3); -4e-3 would exceed
    both = perturb.linearity_curve([w], [lambda: w * g], loss, budgets=[1.0], sign=0)
    assert both[0]["n"] == 4 and math.isclose(
        both[0]["sum_abs_wdw"], 1e-2, rel_tol=1e-6
    )  # both signs
    assert torch.equal(w, ref)


def test_linearity_curve_excludes_ineligible_weights():
    stem = torch.tensor([1.0])
    body = torch.tensor([2.0])
    wdw = [lambda: stem * 1e-5, lambda: body * 1e-3]
    eligible = [lambda: torch.zeros_like(stem, dtype=torch.bool), lambda: body != 0]
    rows = perturb.linearity_curve(
        [stem, body],
        wdw,
        lambda: float(stem.sum() + body.sum()),
        budgets=[1.0],
        sign=1,
        eligible=eligible,
    )
    assert rows[0]["n"] == 1
    assert rows[0]["actual"] == -2.0
    assert stem.item() == 1.0 and body.item() == 2.0
