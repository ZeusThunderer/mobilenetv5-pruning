"""Random-access dataset over files written by scripts/pack_imagenet.py."""
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

PAGE = os.sysconf("SC_PAGE_SIZE")


class PackedImageNet(Dataset):
    """`split` in {"train", "holdout", "val"}. Returns (transform(PIL RGB image), label).

    The .bin file is opened lazily per process, so the dataset is safe to use with DataLoader workers.
    """

    def __init__(self, root: str | Path, split: str, transform=None):
        self.root, self.split, self.transform = Path(root), split, transform
        idx = np.load(self.root / f"{split}.npz")
        self.offsets, self.lengths, self.labels = idx["offsets"], idx["lengths"], idx["labels"].astype(np.int64)
        self.classes = [line.split()[0] for line in (self.root / "synsets.txt").read_text().splitlines() if line]
        self._fd = None
        self._pid = None

    def __len__(self) -> int:
        return len(self.offsets)

    def read_bytes(self, i: int) -> bytes:
        if self._fd is None or self._pid != os.getpid():
            self._fd, self._pid = os.open(self.root / f"{self.split}.bin", os.O_RDONLY), os.getpid()
        off, n = int(self.offsets[i]), int(self.lengths[i])
        data = os.pread(self._fd, n, off)
        # Each sample is read once per epoch, so its page cache is useless; without this, reading the 42 GB
        # train.bin fills all spare WSL memory with cache (vmmem grows to the VM limit and fragments RAM).
        # The range is widened to whole pages: DONTNEED keeps partially covered pages, which would leak ~2 pages
        # per sample.
        start = off & ~(PAGE - 1)
        os.posix_fadvise(self._fd, start, -(-(off + n - start) // PAGE) * PAGE, os.POSIX_FADV_DONTNEED)
        return data

    def __getitem__(self, i: int):
        img = Image.open(io.BytesIO(self.read_bytes(i))).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[i])

    def __getstate__(self):  # don't ship an open fd to workers
        d = self.__dict__.copy()
        d["_fd"] = d["_pid"] = None
        return d
