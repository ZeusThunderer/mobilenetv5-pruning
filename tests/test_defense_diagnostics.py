import importlib
from pathlib import Path

import pytest
import torch


@pytest.fixture
def diagnostics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("defense_diagnostics")


def test_sign_counts_distinguish_zero_floor_and_reversed(diagnostics):
    reference = torch.tensor([2., -2., 2., 0., 1e-10, 2.])
    other = torch.tensor([-1., -1., 0., -1., -1., 2.])
    assert diagnostics.sign_counts(reference, other, 1e-8) == {
        "weights": 6, "opposite": 2, "sign_changed": 4, "reference_zero": 1,
        "other_zero": 1, "resolved": 3, "resolved_opposite": 1,
    }


def test_empirical_curve_restores_every_coordinate(diagnostics):
    p = torch.nn.Parameter(torch.tensor([2., 3.]))
    p.square().sum().backward()
    dirs = [(p, (torch.tensor([0]),), torch.tensor([-2.]))]
    samples = lambda: torch.stack([p.square().sum(), p.square().sum()])
    rows = diagnostics.direction_curve(dirs, samples)
    assert rows[-1]["predicted"] == -8.0
    assert rows[-1]["actual"] == -4.0
    assert rows[-1]["paired_se"] == 0
    assert rows[-1]["restored_max"] == 0
    torch.testing.assert_close(p, torch.tensor([2., 3.]))


def test_make_panels_accepts_tensor_labels_from_memmap(diagnostics, monkeypatch):
    import numpy as np

    labels = torch.tensor([0, 1])
    encoded = torch.ones(2, 3, 224, 224, dtype=torch.uint8)
    monkeypatch.setattr(diagnostics, "PackedImageNet", lambda root, split: type("Dataset", (), {"labels": labels})())
    monkeypatch.setattr(diagnostics, "MemmapImages", lambda *args: type(
        "Memmap", (), {"labels": labels, "images": np.zeros((2, 224, 224, 3), dtype=np.uint8)})())
    monkeypatch.setattr(diagnostics.grads, "list_loader", lambda *args: [(encoded, labels)])
    panels = diagnostics.make_panels("root", {"aug": {}}, 0)
    x, y = panels["holdout_panel"][0]
    assert x.shape == encoded.shape and y.sort().values.tolist() == [0, 1]


def test_zero_restore_probe_keeps_the_signed_return_cohort(diagnostics):
    from sparsify.pruning.collector import GradientsCollector
    from sparsify.pruning.defroster import Defroster
    from sparsify.pruning.halt import HaltWeights

    ablation = importlib.import_module("defense_return_ablation")
    weights = torch.nn.Parameter(torch.tensor([[0., 0., 4.]]))
    halt = HaltWeights([weights])
    halt.masks[0][0, :2] = True
    previous_masks = [halt.masks[0].clone()]
    optimizer = torch.optim.AdamW([weights], lr=.1)
    weights.grad = torch.tensor([[-2., 1., 3.]])
    collector = GradientsCollector([weights], 0.)
    collector.collect()
    defroster = Defroster(ratio=.5, protect_ticks=3)
    defroster.stage_recent_victims(100, {0: (torch.tensor([0, 1]), torch.tensor([2., 2.]))})
    stats = defroster(halt, collector, optimizer, 2, step=102, recent_cut_step=100)
    assert stats["restored"] == 1 and weights[0, 0].item() == 1.

    ablation.zero_newly_restored(halt, previous_masks)
    assert halt.masks[0].tolist() == [[False, True, False]]
    assert halt.protect[0].tolist() == [[3, 0, 0]]
    assert weights.detach().tolist() == [[0., 0., 4.]]
    optimizer.step()
    halt.apply()
    assert weights[0, 0].item() > 0 and weights[0, 1].item() == 0.
