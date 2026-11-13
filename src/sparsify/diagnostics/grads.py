"""Gradient sums over fixed image lists (step 3.3): the training objective, bf16 forward, fp32 accumulation.

A dump is `{"n": images, "sums": [Σ ∂loss/∂w per prunable tensor]}` (fp32, the per-image mean is `sums[i] / n`).
Sums rather than means: no extra model-sized buffer on the GPU when saving a snapshot mid-pass.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from ..data.loaders import per_class_subset
from ..data.packed import PackedImageNet
from ..data.seeding import SeededDataset, seed_step
from ..data.transforms import AugCfg, eval_transform, train_transform
from ..oscache import drop_page_cache


class ListSampler(Sampler):
    """Yields `(epoch, index)` keys over a fixed list, in order: same list + same aug seed ⇒ same images."""

    def __init__(self, indices: list[int], epoch: int = 0):
        self.indices, self.epoch = list(indices), epoch

    def __iter__(self):
        return ((self.epoch, i) for i in self.indices)

    def __len__(self) -> int:
        return len(self.indices)


def shuffled_subset(labels, per_class: int, seed: int) -> list[int]:
    """`per_class` images of every class, in a seeded random order (so every prefix is a random subset too)."""
    idx = per_class_subset(labels, per_class, seed)
    perm = np.random.default_rng(seed).permutation(len(idx))
    return [idx[i] for i in perm]


def list_loader(root: str | Path, indices: list[int], cfg: AugCfg, aug_seed: int, batch_size: int = 64,
                workers: int = 10, augment: bool = True, split: str = "train") -> DataLoader:
    tf = train_transform(cfg) if augment else eval_transform(cfg.img_size, cfg.eval_crop_pct)
    ds = SeededDataset(PackedImageNet(root, split, tf), aug_seed)
    return DataLoader(ds, batch_size=batch_size, sampler=ListSampler(indices), num_workers=workers,
                      pin_memory=False, persistent_workers=False, prefetch_factor=4 if workers else None)


def grad_sums(model: torch.nn.Module, fwd, params: list[torch.Tensor], batches, loss_fn, *, dropout_seed: int = 0,
              snapshots=(), on_snapshot=None, train_mode: bool = True, amp: bool = True) -> int:
    """Σ over images of ∂loss/∂p, accumulated in `p.grad` (fp32 master weights ⇒ fp32 sums).

    `batches` yields (input on device, targets); `loss_fn(logits, y)` is a batch mean. Dropout is seeded per batch
    from `dropout_seed`, so two passes over the same list differ only in what the caller changes (aug seed, …).
    `on_snapshot(n, [p.grad])` fires once the image count reaches each value in `snapshots`. Returns n.
    """
    for p in model.parameters():
        p.grad = None
    was = model.training
    model.train(train_mode)
    snaps, n = sorted(snapshots), 0
    try:
        for b, (x, y) in enumerate(batches):
            seed_step(dropout_seed, b)
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp and x.is_cuda):
                logits = fwd(x)
            (loss_fn(logits, y) * len(y)).backward()
            n += len(y)
            while snaps and n >= snaps[0]:
                on_snapshot(n, [p.grad for p in params])
                snaps.pop(0)
    finally:
        model.train(was)
    return n


def save_dump(path: str | Path, n: int, sums: list[torch.Tensor]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"n": n, "sums": [s.detach().float() for s in sums]}, tmp)
    drop_page_cache(tmp, sync=True)
    tmp.rename(path)
    return path


def load_dump(path: str | Path) -> dict:
    """Memory-mapped (pages are read on access); `means(d, i, device)` gives one tensor's mean gradient."""
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def mean_grad(dump: dict, i: int, device: str | torch.device = "cpu") -> torch.Tensor:
    # out of place: on CPU fp32 `.to()` returns the stored tensor itself, and div_ would mutate the dump
    return dump["sums"][i].to(device, torch.float32) / dump["n"]
