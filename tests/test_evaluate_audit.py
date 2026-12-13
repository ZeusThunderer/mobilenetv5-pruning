import json
from types import SimpleNamespace

import pytest
import torch
from timm.layers.norm import RmsNorm2d
from torch import nn

from sparsify.models.mnv5 import (
    bypass_dead_pixel_eval,
    stop_grad_on_dead_pixels,
)
from sparsify.train import evaluate_audit, hooks
from sparsify.train.evaluate import (
    AUDITED_RMSNORM_DEVICE,
    AUDITED_RMSNORM_PATH,
    DETERMINISTIC_HOLDOUT,
    HOLDOUT_OPT_IN,
    audited_rmsnorm_holdout_enabled,
    evaluate_deterministic_holdout,
    holdout_cuda_runtime,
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
    assert evaluate_deterministic_holdout(model, batches(), rmsnorm_bypass=True) == original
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
    with bypass_dead_pixel_eval() as counts:
        value = model(images)
        assert value.requires_grad and not counts["bypassed"]
        with torch.no_grad():
            expected = compiled(images)
            assert not counts["bypassed"]
            torch.testing.assert_close(model(images), expected, atol=0, rtol=0)
            assert counts["bypassed"] == 1


def test_holdout_opt_in_is_limited_to_the_qualified_campaign_and_runtime(tmp_path, monkeypatch):
    run = tmp_path / "campaign" / "arm"
    run.mkdir(parents=True)
    link = tmp_path / "run"
    link.symlink_to(run, target_is_directory=True)
    aug = SimpleNamespace(img_size=224, eval_crop_pct=1.0)
    data = SimpleNamespace(eval_batch_size=128, eval_splits=["holdout"])
    state = SimpleNamespace(device=torch.device("cuda:0"), precision="bf16", cfg=SimpleNamespace(aug=aug, data=data),
                            model=SimpleNamespace(pretrained_cfg={"architecture": "mobilenetv5_300m"}))
    assert not audited_rmsnorm_holdout_enabled(state, link)
    manifest = run.parent / HOLDOUT_OPT_IN
    manifest.write_text("{")
    assert not audited_rmsnorm_holdout_enabled(state, link)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: AUDITED_RMSNORM_DEVICE)
    runtime = holdout_cuda_runtime(AUDITED_RMSNORM_DEVICE)
    manifest.write_text(json.dumps({"implementation": AUDITED_RMSNORM_PATH, "runtime": {**runtime, "cuda": "other"}}))
    assert not audited_rmsnorm_holdout_enabled(state, link)
    manifest.write_text(json.dumps({"implementation": AUDITED_RMSNORM_PATH, "runtime": runtime}))
    assert audited_rmsnorm_holdout_enabled(state, link)
    assert not audited_rmsnorm_holdout_enabled(state, tmp_path / "different_arm")
    data.eval_splits = ["holdout", "val"]
    assert not audited_rmsnorm_holdout_enabled(state, link)
    data.eval_splits = ["holdout"]
    state.precision = "fp16"
    assert not audited_rmsnorm_holdout_enabled(state, link)
    state.precision = "bf16"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device: "other")
    assert not audited_rmsnorm_holdout_enabled(state, link)


def test_holdout_hook_marks_only_the_qualified_deterministic_forward(monkeypatch):
    model, fwd = object(), object()
    state = SimpleNamespace(step=500, model=model, fwd=fwd, prunables=[])
    metrics = {"top1": .836, "top5": .969, "loss": .63}
    calls, rows = [], []

    def evaluator(model, batches, **options):
        calls.append((model, options))
        return metrics

    def log(step, kind, **row):
        if kind == "holdout":
            rows.append({"step": step, **row})

    monkeypatch.setattr(hooks, "evaluate", evaluator)
    monkeypatch.setattr(hooks, "evaluate_deterministic_holdout", evaluator)
    monkeypatch.setattr(hooks, "density", lambda _: {})
    callback = hooks.eval_hook(SimpleNamespace(log=log), {"holdout": tuple}, deterministic_holdout_start=750,
                               rmsnorm_bypass=True)
    callback(state, track=False)
    state.step = 750
    callback(state, track=False)
    assert calls == [(fwd, {}), (model, {"rmsnorm_bypass": True})]
    for row in rows:
        row.pop("sec")
    assert rows == [{"step": 500, **metrics}, {"step": 750, **metrics, "evaluator": DETERMINISTIC_HOLDOUT,
                                               "forward_path": AUDITED_RMSNORM_PATH}]
