"""Pre-decode an eval split (eval transform) into a uint8 memmap for fast repeated evaluation.

    uv run python scripts/predecode.py --split holdout            # ~1.5 GB, ~1 min
    uv run python scripts/predecode.py --split val                # ~7.5 GB
    uv run python scripts/predecode.py --split train --per-class 10 --seed 1   # → train10pc (train accuracy)
"""
import argparse

import numpy as np
from tqdm import tqdm

from sparsify.data.loaders import eval_loader, per_class_subset
from sparsify.data.memmap import paths
from sparsify.data.packed import PackedImageNet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/imagenet")
    ap.add_argument("--split", default="holdout")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--crop-pct", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per-class", type=int, default=0, help="subset: N images per class (name: <split><N>pc)")
    ap.add_argument("--seed", type=int, default=1, help="subset seed (holdout used seed 0 when packing)")
    a = ap.parse_args()

    idx, name = None, a.split
    if a.per_class:
        idx = per_class_subset(PackedImageNet(a.root, a.split).labels, a.per_class, a.seed)
        name = f"{a.split}{a.per_class}pc"
    dl = eval_loader(a.root, a.split, a.size, a.crop_pct, batch_size=256, workers=a.workers, indices=idx)
    n = len(dl.dataset)
    img_path, lab_path = paths(a.root, name, a.size, a.crop_pct)
    tmp = img_path.with_suffix(".u8.tmp")
    mm = np.memmap(tmp, dtype=np.uint8, mode="w+", shape=(n, a.size, a.size, 3))
    labels = np.empty(n, np.int16)
    i = 0
    for x, y in tqdm(dl, desc=f"{name} {a.size} crop {a.crop_pct}"):
        b = len(y)
        mm[i:i + b] = x.permute(0, 2, 3, 1).numpy()
        labels[i:i + b] = y.numpy()
        i += b
    mm.flush()
    del mm
    np.save(lab_path, labels)
    tmp.rename(img_path)
    print(f"wrote {img_path} ({img_path.stat().st_size / 2**30:.2f} GiB), {lab_path}")


if __name__ == "__main__":
    main()
