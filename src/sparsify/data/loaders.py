from pathlib import Path

from torch.utils.data import DataLoader, Subset

from .packed import PackedImageNet
from .seeding import EpochSampler, SeededDataset
from .transforms import AugCfg, eval_transform, train_transform


def train_loader(root: str | Path, cfg: AugCfg, batch_size: int, seed: int, workers: int = 10,
                 split: str = "train", augment: bool = True, pin_memory: bool = False,
                 *, persistent_workers: bool = True) -> tuple[DataLoader, EpochSampler]:
    tf = train_transform(cfg) if augment else eval_transform(cfg.training_size, cfg.eval_crop_pct)
    ds = SeededDataset(PackedImageNet(root, split, tf), seed)
    sampler = EpochSampler(len(ds), seed)
    # unpinned by default: WSL's pinned-host budget is small and varies (failed at ~700 MB, and at bs 64 when two
    # runs overlapped); a pageable 9.6 MB batch copy costs a few ms per ~400 ms step
    dl = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=workers, pin_memory=pin_memory,
                    drop_last=True, persistent_workers=persistent_workers and workers > 0,
                    prefetch_factor=4 if workers else None)
    return dl, sampler


def per_class_subset(labels, per_class: int, seed: int) -> list[int]:
    """`per_class` random indices of every class (sorted), reproducible from `seed`."""
    import numpy as np
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    out = [rng.choice(np.flatnonzero(labels == c), per_class, replace=False) for c in np.unique(labels)]
    return sorted(int(i) for i in np.concatenate(out))


def eval_loader(root: str | Path, split: str, img_size: int = 224, crop_pct: float = 1.0, batch_size: int = 256,
                workers: int = 10, indices: list[int] | None = None) -> DataLoader:
    ds = PackedImageNet(root, split, eval_transform(img_size, crop_pct))
    if indices is not None:
        ds = Subset(ds, indices)
    # not pinned: WSL caps total pinned host memory at ~700 MB, and bs 256 × workers × prefetch exceeds it
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=False)
