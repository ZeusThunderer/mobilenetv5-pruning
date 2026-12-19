import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


class ScoreTable(torch.nn.Module):
    def __init__(self, scores):
        super().__init__()
        self.register_buffer("scores", torch.tensor(scores))

    def forward(self, images):
        return self.scores[(images[:, 0, 0, 0] * 255).round().long()]


def test_training_panel_measures_the_evaluators_paired_decision_changes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    reconstruction = importlib.import_module("pruning_reconstruction")
    evaluate = reconstruction.evaluate
    labels = torch.tensor([0, 1, 2, 1])
    images = torch.arange(len(labels), dtype=torch.uint8).reshape(-1, 1, 1, 1)
    batches = list(zip(images.split(2), labels.split(2), strict=True))
    cfg = SimpleNamespace(aug=SimpleNamespace(smoothing=0.))
    state = SimpleNamespace(cfg=cfg, device=torch.device("cpu"),
                            model=ScoreTable([[.25, 0., -1.], [.125, 0., -1.], [0., 0., 1.], [0., 1., 0.]]))
    before = reconstruction.score_training_panel(state, batches)
    assert before.loss == evaluate(state.model, batches)["loss"]
    assert before.correct.tolist() == [True, False, True, True]
    assert before.margin.tolist() == [.25, -.125, 1., 1.]
    assert state.model.training

    state.model = ScoreTable([[-.25, 0., -1.], [0., .125, -1.], [0., 0., 1.], [0., 1., 0.]])
    after = reconstruction.score_training_panel(state, batches)
    assert reconstruction.compare_training_panel(before, after) == {
        "correct_to_wrong": 1, "wrong_to_correct": 1, "mean_margin_delta": -.0625,
        "near_boundary_images": 2, "near_boundary_mean_margin_delta": -.125,
        "baseline_ties": 0, "edited_ties": 0,
    }
    reversed_batches = list(reversed(batches))
    with pytest.raises(ValueError, match="changed its training labels"):
        reconstruction.compare_training_panel(before, reconstruction.score_training_panel(state, reversed_batches))


def test_head_precision_audit_reuses_features_and_resolves_bf16_ties(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    audit = importlib.import_module("pruning_reconstruction_margin")

    class RoundedLinear(torch.nn.Linear):
        def forward(self, features):
            return super().forward(features).bfloat16()

    class TinyClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = RoundedLinear(1, 2)
            self.calls = 0
            with torch.no_grad():
                self.classifier.weight.fill_(1.)
                self.classifier.bias.copy_(torch.tensor([8., 8.001]))

        def forward(self, images):
            self.calls += 1
            return self.classifier(images[:, 0, 0, :])

    state = SimpleNamespace(cfg=SimpleNamespace(aug=SimpleNamespace(smoothing=0.1)),
                            device=torch.device("cpu"), model=TinyClassifier())
    batches = [(torch.tensor([0, 255], dtype=torch.uint8).reshape(2, 1, 1, 1), torch.tensor([1, 0]))]
    scores = audit._score_panel(state, batches, compare_fp32_head=True)
    assert state.model.calls == 1
    assert state.model.training
    assert scores["bf16"].margin.tolist() == [0., 0.]
    assert scores["fp32_head"].margin.tolist() == pytest.approx([0.001, -0.001], abs=1e-6)
    assert scores["fp32_head"].correct.tolist() == [True, False]
    assert scores["fp32_head"].loss == pytest.approx(torch.nn.functional.cross_entropy(
        torch.tensor([[8., 8.001], [9., 9.001]]), batches[0][1], label_smoothing=0.1).item())
