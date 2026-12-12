"""MobileNetV5-300M: Gemma 3n encoder weights in the timm classifier (only the 2048→1000 head is new)."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

import timm
import torch
from timm.models._manipulate import checkpoint_seq
from timm.models.mobilenetv5 import MobileNetV5
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

_DEAD_PIXEL_EVAL_AUDIT = ContextVar("dead_pixel_eval_audit", default=None)


@contextmanager
def bypass_dead_pixel_eval_for_audit():
    counts = {"bypassed": 0}
    token = _DEAD_PIXEL_EVAL_AUDIT.set(counts)
    try:
        yield counts
    finally:
        _DEAD_PIXEL_EVAL_AUDIT.reset(token)


def build_model(num_classes: int = 1000, pretrained: bool = True, drop_rate: float = 0.0,
                drop_path_rate: float = 0.0, grad_checkpointing: bool = True) -> torch.nn.Module:
    model = timm.create_model("mobilenetv5_300m", pretrained=False, num_classes=num_classes, drop_rate=drop_rate,
                              drop_path_rate=drop_path_rate)
    if pretrained:
        enc = timm.create_model("mobilenetv5_300m.gemma3n", pretrained=True)
        res = model.load_state_dict(enc.state_dict(), strict=False)
        assert sorted(res.missing_keys) == ["classifier.bias", "classifier.weight"], res.missing_keys
        assert not res.unexpected_keys, res.unexpected_keys
        del enc
    stop_grad_on_dead_pixels(model)
    if grad_checkpointing:
        model.set_grad_checkpointing(True)
    return model


def _pointwise_checkpoint_policy(ctx, op, *args, **kwargs):
    if op == torch.ops.aten.convolution.default:
        groups = args[8]
    elif op == torch.ops.aten.conv2d.default:
        groups = args[6] if len(args) > 6 else kwargs.get("groups", 1)
    else:
        return CheckpointPolicy.PREFER_RECOMPUTE
    if groups == 1 and tuple(args[1].shape[-2:]) == (1, 1):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


_POINTWISE_CHECKPOINT_CONTEXT = partial(create_selective_checkpoint_contexts, _pointwise_checkpoint_policy)


class SelectiveCheckpointForward(torch.nn.Module):
    """Cache dense pointwise convolutions during checkpointing of the selected late stages."""

    def __init__(self, model: MobileNetV5, *, stages: tuple[int, ...] | list[int]):
        super().__init__()
        if (not isinstance(stages, (tuple, list)) or not stages
                or any(type(stage) is not int or stage not in (2, 3) for stage in stages)
                or len(set(stages)) != len(stages)):
            raise ValueError("Selective checkpointing stages must be a nonempty selection of 2 and 3")
        if (not isinstance(model, MobileNetV5) or not model.grad_checkpointing
                or model.msfa is None or len(model.blocks) != 4):
            raise ValueError("Selective checkpointing requires MobileNetV5-300M with gradient checkpointing")
        self.model = model
        self.stages = tuple(stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        model = self.model
        if not model.training or not torch.is_grad_enabled():
            return model(x)
        # Match timm's feature taps, whose indices count the stem as stage zero.
        x = model.conv_stem(x)
        intermediates = [x] if 0 in model.msfa_indices else []
        for stage, blocks in enumerate(model.blocks):
            if stage in self.stages:
                for block in blocks:
                    x = checkpoint(block, x, use_reentrant=False, context_fn=_POINTWISE_CHECKPOINT_CONTEXT)
            else:
                x = checkpoint_seq(blocks, x)
            if stage + 1 in model.msfa_indices:
                intermediates.append(x)
        return model.forward_head(model.msfa(intermediates))


def _dead_pixel_prehook(mod, args):
    x = args[0]
    if (not torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and (counts := _DEAD_PIXEL_EVAL_AUDIT.get()) is not None
            and x.ndim == 4 and x.storage_offset() == 0 and x.is_contiguous(memory_format=torch.channels_last)):
        counts["bypassed"] += 1
        return args
    dead = x.float().square().mean(1, keepdim=True) < 1e-12
    return (torch.where(dead, x.detach(), x), *args[1:])


def stop_grad_on_dead_pixels(model: torch.nn.Module) -> int:
    """Stop the gradient at pixels whose input to an RMSNorm is (numerically) all zeros. Forward is unchanged.

    Why: black image regions are exactly 0 (Gemma preprocessing, mean 0 / std 1) and the stem conv has zero bias,
    so those pixels stay exactly 0 through many blocks. RMSNorm(x) = x/√(mean x² + eps) has derivative 1/√eps =
    1e3 at x = 0, so each norm multiplies their gradient by 1000; after ~13 norms it overflows fp32 to inf and
    inf × 0 (the black input patch) gives NaN weight gradients. Their true weight-gradient contribution is 0 anyway.
    """
    from timm.layers.norm import RmsNorm2d
    n = 0
    for mod in model.modules():
        if isinstance(mod, RmsNorm2d):
            mod.register_forward_pre_hook(_dead_pixel_prehook)
            n += 1
    return n
