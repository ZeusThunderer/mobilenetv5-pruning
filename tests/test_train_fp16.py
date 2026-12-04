import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from sparsify.data.seeding import EpochSampler
from sparsify.train import checkpoint
from sparsify.train.config import load
from sparsify.train.hooks import eval_hook
from sparsify.train.log import Logger
from sparsify.train.loop import Hook, train
from sparsify.train.state import build_state

BASE = Path(__file__).resolve().parents[1] / "configs/base.yaml"


class Samples(Dataset):
    def __len__(self):
        return 13

    def __getitem__(self, key):
        epoch, index = key
        return torch.tensor([(index + 1) / 16, (epoch + 1) / 8]), index % 2


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(2, 2)
        self.inputs = []
        self.dtypes = []

    def forward(self, x):
        x = x.flatten(1)
        result = self.classifier(x)
        self.inputs.extend(x.tolist())
        self.dtypes.append(result.dtype)
        return result


def make_training(batch, *overrides):
    cfg = load(BASE, ["device=cpu", "model.compile=false", "aug.smoothing=0", *overrides])
    torch.manual_seed(17)
    state = build_state(cfg, model=Classifier(), num_classes=2)
    state.gpu_train = lambda x, y: (x, y)
    sampler = EpochSampler(len(Samples()), cfg.seed, shuffle=False)
    loader = DataLoader(Samples(), sampler=sampler, batch_size=batch, drop_last=True)
    return state, loader, sampler


def test_accumulation_matches_full_batch_and_resumes_across_epoch_tail(tmp_path):
    full = make_training(4)
    train(*full, 6, [])

    micro = make_training(2, "train.grad_accum_steps=2")
    train(*micro, 2, [])
    path = checkpoint.save(micro[0], tmp_path)
    resumed = make_training(2, "train.grad_accum_steps=2")
    checkpoint.load(resumed[0], path)
    train(*resumed, 6, [])

    expected = [[index / 16, epoch / 8] for epoch in (1, 2) for index in range(1, 13)]
    assert micro[0].model.inputs + resumed[0].model.inputs == expected
    assert full[0].model.inputs == expected
    assert resumed[0].collector.steps == full[0].collector.steps == 6
    assert torch.allclose(resumed[0].collector.grads[0], full[0].collector.grads[0], atol=1e-7)
    for actual, wanted in zip(resumed[0].model.parameters(), full[0].model.parameters(), strict=True):
        assert torch.allclose(actual, wanted, atol=1e-7)


@pytest.mark.parametrize("precision", ["bf16", "fp16"])
@pytest.mark.parametrize(("overrides", "collector_scale", "optimizer_scale"), [
    ((), 1., 1.),
    (("optim.clip_grad=2",), 1., .4),
    (("optim.clip_grad=2", "optim.clip_grad_before_collect=false"), 1., .4),
    (("optim.clip_grad=2", "optim.clip_grad_before_collect=true"), .4, .4),
])
def test_gradient_clipping_stage_preserves_raw_preclip_logging(
    tmp_path, precision, overrides, collector_scale, optimizer_scale,
):
    state, loader, sampler = make_training(4, f"train.precision={precision}", *overrides)
    weight, bias = tuple(state.model.classifier.parameters())
    updated = []
    grad = torch.tensor([[3., 4.], [0., 0.]])

    def replace_gradient(_):
        weight.grad.copy_(grad)
        bias.grad.zero_()

    def record_optimizer_gradient(*_):
        updated.append(weight.grad.clone())

    state.optimizer.register_step_pre_hook(record_optimizer_gradient)
    logger = Logger(tmp_path, tensorboard=False)
    try:
        train(state, loader, sampler, 1, [], logger, log_every=1, after_backward=replace_gradient)
    finally:
        logger.close()

    assert state.step == state.collector.steps == 1
    torch.testing.assert_close(state.collector.grads[0], grad * collector_scale)
    torch.testing.assert_close(updated[0], grad * optimizer_scale)
    assert json.loads((tmp_path / "metrics.jsonl").read_text())["grad_norm"] == 5.


def test_nonfinite_clipped_gradient_leaves_collector_and_optimizer_unchanged():
    state, loader, sampler = make_training(4, "optim.clip_grad=2", "optim.clip_grad_before_collect=true")
    weight = state.model.classifier.weight
    initial = weight.detach().clone()
    weight.register_hook(lambda grad: torch.full_like(grad, torch.inf))
    with pytest.raises(RuntimeError, match="non-finite"):
        train(state, loader, sampler, 1, [Hook(1, pytest.fail)])
    assert state.step == state.scheduler.last_epoch == state.collector.steps == 0
    assert not state.optimizer.state
    assert torch.equal(weight, initial)


@pytest.mark.parametrize("cap", ["null", "0", "-1", ".nan", ".inf", "true"])
def test_precollection_clipping_requires_a_positive_finite_cap(cap):
    training = make_training(4, f"optim.clip_grad={cap}", "optim.clip_grad_before_collect=true")
    with pytest.raises(ValueError, match="clip_grad"):
        train(*training, 1, [Hook(1, pytest.fail)])
    assert training[0].step == 0


@pytest.mark.parametrize("clip", [(), ("optim.clip_grad=0.1", "optim.clip_grad_before_collect=true")])
def test_fp16_overflow_replays_same_microbatches_and_only_advances_on_success(tmp_path, clip):
    state, loader, sampler = make_training(2, "train.precision=fp16", "train.grad_accum_steps=2",
                                           "collector.enabled=false", *clip)
    param = state.model.classifier.weight
    state.halt.masks[0][0, 0] = True
    state.halt.apply()

    calls = 0

    def overflow_once(grad):
        nonlocal calls
        calls += 1
        return torch.full_like(grad, torch.inf) if calls == 1 else grad

    fp16_scale = state.scaler.get_scale()
    param.register_hook(overflow_once)
    steps, grads = [], []
    train(state, loader, sampler, 1, [Hook(1, lambda st: steps.append(st.step))],
          after_backward=lambda st: grads.append(param.grad.clone()))
    assert steps == [1]
    assert calls == 4
    assert state.model.inputs[:4] == state.model.inputs[4:]
    assert state.model.dtypes == [torch.float16] * 4
    assert state.scheduler.last_epoch == state.step == 1
    assert state.optimizer.state[param]["step"].item() == 1
    assert len(grads) == 1 and grads[0].isfinite().all() and grads[0].abs().max() < 1
    assert param[0, 0].item() == 0
    assert state.scaler.get_scale() == fp16_scale / 2

    path = checkpoint.save(state, tmp_path)
    restored, restored_loader, restored_sampler = make_training(2, "train.precision=fp16",
                                                                "train.grad_accum_steps=2", "collector.enabled=false", *clip)
    checkpoint.load(restored, path)
    assert restored.scaler.state_dict() == state.scaler.state_dict()
    assert restored.halt.masks[0][0, 0].item()
    train(state, loader, sampler, 2, [])
    train(restored, restored_loader, restored_sampler, 2, [])
    assert torch.equal(restored.model.classifier.weight, param)


def test_holdout_hook_uses_configured_fp16_autocast(tmp_path):
    state, *_ = make_training(4, "train.precision=fp16", "collector.enabled=false")
    images = torch.tensor([[[[12]], [[31]]], [[[24]], [[15]]]], dtype=torch.uint8)
    labels = torch.tensor([0, 1])
    logger = Logger(tmp_path, tensorboard=False)
    hook = eval_hook(logger, {"holdout": lambda: [(images, labels)]})
    hook(state, track=False)
    logger.close()
    assert state.model.dtypes == [torch.float16]
    assert state.model.training


def test_fp16_overflow_retry_limit_preserves_successful_step_and_legacy_branch_load(tmp_path):
    legacy = make_training(4)
    train(*legacy, 1, [])
    path = checkpoint.save(legacy[0], tmp_path)

    state, loader, sampler = make_training(4, "train.precision=fp16", "train.fp16_max_retries=1")
    checkpoint.load(state, path, branch=True)
    initial_scale = state.scaler.get_scale()
    param = state.model.classifier.weight
    param.register_hook(lambda grad: torch.full_like(grad, torch.inf))
    weights = param.detach().clone()
    with pytest.raises(FloatingPointError, match="FP16"):
        train(state, loader, sampler, 2, [Hook(1, pytest.fail)])
    assert state.scheduler.last_epoch == state.step == state.collector.steps == 1
    assert state.optimizer.state[param]["step"].item() == 1
    assert state.scaler.get_scale() == initial_scale / 4
    assert torch.equal(param, weights)


def test_fp16_nonfinite_forward_is_rejected_without_retrying_or_saving(tmp_path):
    state, loader, sampler = make_training(4, "train.precision=fp16", "collector.enabled=false")
    with torch.no_grad():
        state.model.classifier.weight.fill_(1e10)
    with pytest.raises(FloatingPointError, match="forward pass"):
        train(state, loader, sampler, 1, [Hook(1, pytest.fail)])
    assert state.step == state.scheduler.last_epoch == 0
    assert len(state.model.dtypes) == 1
    logger = Logger(tmp_path, tensorboard=False)
    samples = [(torch.full((1, 2, 1, 1), 255, dtype=torch.uint8), torch.tensor([0]))]
    with pytest.raises(FloatingPointError, match="holdout forward pass"):
        eval_hook(logger, {"holdout": lambda: samples})(state, track=False)
    logger.close()
    assert (tmp_path / "metrics.jsonl").read_text() == ""
