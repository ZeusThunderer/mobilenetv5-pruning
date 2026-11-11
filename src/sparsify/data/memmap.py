"""Pre-decoded eval images: uint8 [N, H, W, 3] memmap + labels (written by scripts/predecode.py).

Makes holdout evals GPU-bound (~13 s for 10k at 224), which true-utility / linearity sweeps need.
"""
import mmap
from pathlib import Path

import numpy as np
import torch

from ..oscache import drop_page_cache


def paths(root: str | Path, split: str, size: int, crop_pct: float) -> tuple[Path, Path]:
    stem = Path(root) / f"{split}_{size}_c{round(crop_pct * 100)}"
    return stem.with_suffix(".u8"), stem.with_suffix(".labels.npy")


class MemmapImages:
    """`drop_cache=True` releases the pages after every full pass (`batches`): a training run evaluates every
    ~15 min, and keeping holdout + train10pc resident costs ~2.9 GB of WSL RAM for a ~1 s re-read per split.
    Keep the default (cached) for diagnostics that loop over the split many times in a row."""

    def __init__(self, root: str | Path, split: str, size: int = 224, crop_pct: float = 1.0,
                 drop_cache: bool = False):
        img_path, lab_path = paths(root, split, size, crop_pct)
        self.path, self.drop_cache = img_path, drop_cache
        self.labels = torch.from_numpy(np.load(lab_path).astype(np.int64))
        self.images = np.memmap(img_path, dtype=np.uint8, mode="r", shape=(len(self.labels), size, size, 3))

    def release(self) -> None:
        """Unmap the resident pages from this process and evict them from the page cache (re-read on next use)."""
        mm = getattr(self.images, "_mmap", None)
        if mm is not None:
            mm.madvise(mmap.MADV_DONTNEED)
        drop_page_cache(self.path)

    def __len__(self) -> int:
        return len(self.labels)

    def batches(self, batch_size: int = 256, device: str = "cuda"):
        """Yields (uint8 NCHW on device, labels on device). Sequential reads; no workers needed."""
        try:
            for s in range(0, len(self), batch_size):
                x = torch.from_numpy(np.array(self.images[s:s + batch_size])).to(device, non_blocking=True)  # copy: memmap is read-only
                yield x.permute(0, 3, 1, 2), self.labels[s:s + batch_size].to(device, non_blocking=True)
        finally:
            if self.drop_cache:
                self.release()
