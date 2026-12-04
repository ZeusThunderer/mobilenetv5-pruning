"""Deterministic augmentation and data order.

* `EpochSampler` yields `(epoch, index)` keys: order = permutation seeded by (seed, epoch); it can start mid-epoch,
  so the data position is a pure function of the global step — nothing to checkpoint.
* `SeededDataset` seeds `random`, `numpy` and `torch` from (seed, epoch, index) before each sample's transform:
  the same key always gives the same augmented image, in any worker.
* `seed_step(seed, step)` seeds all global RNGs in the main process (GPU erasing, mixup, drop_path).
"""
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def _mix(*xs: int) -> int:
    return int(np.random.SeedSequence([int(x) & 0xFFFFFFFF for x in xs]).generate_state(1, np.uint64)[0] >> 1)


def seed_all(s: int) -> None:
    random.seed(s)
    np.random.seed(s & 0xFFFFFFFF)
    torch.manual_seed(s)  # also seeds all CUDA devices


def seed_step(seed: int, step: int) -> None:
    seed_all(_mix(seed, 1, step))


class SeededDataset(Dataset):
    def __init__(self, ds: Dataset, seed: int):
        self.ds, self.seed = ds, seed

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, key):
        epoch, i = key
        seed_all(_mix(self.seed, 0, epoch, i))
        return self.ds[i]


class EpochSampler(Sampler):
    def __init__(self, n: int, seed: int, shuffle: bool = True):
        self.n, self.seed, self.shuffle = n, seed, shuffle
        self.epoch, self.start = 0, 0

    def set_position(self, epoch: int, start: int = 0) -> None:
        self.epoch, self.start = epoch, start

    def order(self, epoch: int) -> torch.Tensor:
        if not self.shuffle:
            return torch.arange(self.n)
        return torch.randperm(self.n, generator=torch.Generator().manual_seed(_mix(self.seed, 2, epoch)))

    def __iter__(self):
        e = self.epoch
        for i in self.order(e)[self.start:].tolist():
            yield e, i

    def __len__(self) -> int:
        return self.n - self.start
