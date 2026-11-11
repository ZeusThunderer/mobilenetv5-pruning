"""MobileNetV5-300M: Gemma 3n encoder weights in the timm classifier (only the 2048→1000 head is new)."""
import timm
import torch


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


def _dead_pixel_prehook(mod, args):
    x = args[0]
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
