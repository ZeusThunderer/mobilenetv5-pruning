"""CPU-side transforms (output uint8 CHW tensors) + GPU-side normalize / random erasing / mixup.

Gemma 3n preprocessing: pixels in [0,1] (mean 0, std 1), bicubic. Normalization is just /255 on the GPU.
"""
from dataclasses import dataclass

import torch
from PIL import ImageOps
from timm.data import Mixup, auto_augment, create_transform
from timm.data.random_erasing import RandomErasing
from torchvision.transforms import v2

ERASE_MEAN, ERASE_STD = 0.45, 0.225  # pixel-space distribution of random-erasing noise


def _posterize(img, bits_to_keep, **__):
    # timm's PosterizeIncreasing maps magnitude 10 to 0 bits. With mstd > 0 the sampled magnitude hits the clip at
    # 10 (m6: ~3e-5 per op, m9: 16 %). Pillow >= 11 raises on 0 bits (older Pillow returned a black image), which
    # killed a DataLoader worker at step 6865 of `ft`. Keep at least 1 bit.
    bits_to_keep = max(1, int(bits_to_keep))
    return img if bits_to_keep >= 8 else ImageOps.posterize(img, bits_to_keep)


for _name in ("Posterize", "PosterizeIncreasing", "PosterizeOriginal"):
    auto_augment.NAME_TO_OP[_name] = _posterize  # AugmentOp binds NAME_TO_OP[name] at construction


@dataclass
class AugCfg:
    img_size: int = 224
    scale: tuple[float, float] = (0.08, 1.0)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    hflip: float = 0.5
    auto_augment: str | None = "rand-m6-inc1-mstd1.0"
    interpolation: str = "random"
    re_prob: float = 0.25
    re_mode: str = "pixel"
    mixup: float = 0.2
    cutmix: float = 0.0
    mixup_prob: float = 1.0
    mixup_switch_prob: float = 0.5
    smoothing: float = 0.1
    eval_crop_pct: float = 1.0
    train_img_size: int | None = None

    def __post_init__(self):
        if self.train_img_size is not None and (type(self.train_img_size) is not int or self.train_img_size <= 0):
            raise ValueError("Training image size must be a positive integer")

    @property
    def training_size(self) -> int:
        return self.img_size if self.train_img_size is None else self.train_img_size


def train_transform(cfg: AugCfg):
    return create_transform(cfg.training_size, is_training=True, scale=cfg.scale, ratio=cfg.ratio, hflip=cfg.hflip,
                            auto_augment=cfg.auto_augment, interpolation=cfg.interpolation,
                            mean=(0, 0, 0), std=(1, 1, 1), use_prefetcher=True)


def eval_transform(img_size: int = 224, crop_pct: float = 1.0):
    resize = round(img_size / crop_pct)
    return v2.Compose([v2.PILToTensor(), v2.Resize(resize, interpolation=v2.InterpolationMode.BICUBIC,
                                                  antialias=True), v2.CenterCrop(img_size)])


class GpuBatch:
    """uint8 NCHW batch on GPU → float in [0,1], channels_last; train mode adds random erasing and mixup/cutmix
    (targets become soft, label smoothing included). Randomness comes from the global RNGs, which the train
    loop seeds per step — so the same step always gets the same erasing/mixup."""

    def __init__(self, cfg: AugCfg | None, num_classes: int = 1000, device: str = "cuda"):
        self.device = device
        self.erase = None
        self.mix = None
        if cfg is not None:
            if cfg.re_prob > 0:
                self.erase = RandomErasing(cfg.re_prob, mode=cfg.re_mode, device=device)
            if cfg.mixup > 0 or cfg.cutmix > 0:
                self.mix = Mixup(mixup_alpha=cfg.mixup, cutmix_alpha=cfg.cutmix, prob=cfg.mixup_prob,
                                 switch_prob=cfg.mixup_switch_prob, label_smoothing=cfg.smoothing,
                                 num_classes=num_classes)
        self.smoothing = cfg.smoothing if cfg is not None else 0.0
        self.num_classes = num_classes

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        x = x.to(self.device, non_blocking=True).float().div_(255).contiguous(memory_format=torch.channels_last)
        y = y.to(self.device, non_blocking=True)
        if self.erase is not None:
            # timm's "pixel" erasing fills N(0, 1), meant for standardized inputs. Ours are raw [0, 1] (Gemma
            # mean 0 / std 1), where N(0, 1) patches reach ±5. Erase in ImageNet-standardized space instead, so the
            # noise is N(0.45, 0.225) in pixel space.
            x = self.erase(x.sub_(ERASE_MEAN).div_(ERASE_STD)).mul_(ERASE_STD).add_(ERASE_MEAN)
        if self.mix is not None:
            x, y = self.mix(x, y)  # soft targets incl. smoothing
        return x, y
