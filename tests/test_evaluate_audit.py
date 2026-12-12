import json

import pytest
import torch
from timm.layers.norm import RmsNorm2d
from torch import nn

from sparsify.models.mnv5 import (
    bypass_dead_pixel_eval_for_audit,
    stop_grad_on_dead_pixels,
)
from sparsify.train import evaluate_audit
from sparsify.train.evaluate import (
    DETERMINISTIC_HOLDOUT,
    evaluate_deterministic_holdout,
)


@pytest.mark.parametrize("outcome", ["exact", "alternate_mismatch", "failed"])
def test_one_shot_audit_preserves_the_authoritative_metrics(tmp_path, monkeypatch, outcome):
    class Model(nn.Sequential):
        def forward(self, x):
            return super().forward(x).to(torch.bfloat16)

    model = Model(nn.Conv2d(3, 8, 1, bias=False), RmsNorm2d(8, eps=1e-6),
                  nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 6)).to(memory_format=torch.channels_last)
    assert stop_grad_on_dead_pixels(model) == 1
    generator = torch.Generator().manual_seed(7)
    images = torch.randint(0, 256, (16, 3, 8, 8), generator=generator, dtype=torch.uint8)
    images[:, :, :2] = 0
    labels = torch.arange(len(images)) % 6

    def batches():
        return iter(zip(images.split(4), labels.split(4), strict=True))

    original = evaluate_deterministic_holdout(model, batches())
    log = tmp_path / "metrics.jsonl"
    log_line = json.dumps({**original, "step": 2000, "kind": "holdout", "evaluator": DETERMINISTIC_HOLDOUT}) + "\n"
    log.write_text(log_line)
    request, report = (tmp_path / name for name in (evaluate_audit.REQUEST, evaluate_audit.REPORT))
    request.write_text(json.dumps({"run": tmp_path.name, "parent": "parent", "step": 1900}))
    monkeypatch.setattr(evaluate_audit, "HOLDOUT_IMAGES", len(images))

    evaluate_audit.run_requested_audit(tmp_path, model, batches, parent="parent", step=2000)
    assert not report.exists()
    request.write_text(json.dumps({"run": tmp_path.name, "parent": "parent", "step": 2000}))
    measure = evaluate_audit.measure

    if outcome != "exact":
        def faulty_alternate(model, batches, *, bypass):
            if bypass and outcome == "failed":
                raise AttributeError("example shadow failure")
            result = measure(model, batches, bypass=bypass)
            return {**result, "logits_sha256": "mismatch"} if bypass else result

        monkeypatch.setattr(evaluate_audit, "measure", faulty_alternate)

    evaluate_audit.run_requested_audit(tmp_path, model, batches, parent="parent", step=2000)
    evidence = json.loads(report.read_bytes())
    assert evidence["status"] == outcome
    if outcome == "failed":
        assert evidence["error"] == "AttributeError: example shadow failure"
    else:
        assert evidence["same_as_terminal"] and evidence["original"]["metrics"] == original
        assert evidence["alternate"]["bypassed"] == 4
    assert log.read_text() == log_line and model.training and len(model._forward_hooks) == 0

    def unexpected_pass():
        raise AssertionError("Audit ran twice")

    evaluate_audit.run_requested_audit(tmp_path, model, unexpected_pass, parent="parent", step=2000)
    assert json.loads(report.read_bytes()) == evidence


def test_eval_audit_bypass_stays_out_of_gradient_and_compiled_paths():
    model = RmsNorm2d(8, eps=1e-6)
    assert stop_grad_on_dead_pixels(model) == 1
    images = torch.randn(2, 8, 8, 8).contiguous(memory_format=torch.channels_last).requires_grad_()
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    with bypass_dead_pixel_eval_for_audit() as counts:
        value = model(images)
        assert value.requires_grad and not counts["bypassed"]
        with torch.no_grad():
            expected = compiled(images)
            assert not counts["bypassed"]
            torch.testing.assert_close(model(images), expected, atol=0, rtol=0)
            assert counts["bypassed"] == 1
