"""Gradient sums over fixed image lists (step 3.3): the training objective, bf16 forward, fp32 accumulation.

A dump is `{"n": images, "sums": [Σ ∂loss/∂w per prunable tensor]}` (fp32, the per-image mean is `sums[i] / n`).
Sums rather than means: no extra model-sized buffer on the GPU when saving a snapshot mid-pass.
"""
from pathlib import Path
from time import monotonic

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
              snapshots=(), on_snapshot=None, train_mode: bool = True, amp: bool = True,
              accumulate: bool = False, first_batch: int = 0) -> int:
    """Σ over images of ∂loss/∂p, accumulated in `p.grad` (fp32 master weights ⇒ fp32 sums).

    `batches` yields (input on device, targets); `loss_fn(logits, y)` is a batch mean. Dropout is seeded per batch
    from `dropout_seed`, so two passes over the same list differ only in what the caller changes (aug seed, …).
    `on_snapshot(n, [p.grad])` fires once the image count reaches each value in `snapshots`. Returns n.
    """
    if not accumulate:
        model.zero_grad(set_to_none=True)
    was = model.training
    model.train(train_mode)
    snaps, n = sorted(snapshots), 0
    try:
        for b, (x, y) in enumerate(batches, start=first_batch):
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


def training_prefixes(model, fwd, params, batches_for, loss_fn, stops, batch_size, out, *, seed, amp=True):
    """Collect exact training-image prefixes, resuming from the last complete FP32 sum."""
    if not stops or tuple(stops) != tuple(sorted(set(stops))) or stops[0] <= 0 or batch_size < 1:
        raise ValueError("Expected increasing positive image counts and a positive batch size")
    paths = [out / f"train_{n}.pt" for n in stops]
    ready = [path.is_file() for path in paths]
    done = ready.count(True)
    if ready != [i < done for i in range(len(stops))]:
        raise ValueError("Training gradient snapshots have a gap")

    start = stops[done - 1] if done else 0
    first_batch = sum((end - begin + batch_size - 1) // batch_size
                      for begin, end in zip((0, *stops)[:done], stops[:done], strict=True))
    began = monotonic()
    model.zero_grad(set_to_none=True)
    buffers = [(value, value.detach().clone()) for value in model.buffers()]

    @torch.no_grad()
    def restore_buffers():
        for value, saved_value in buffers:
            value.copy_(saved_value)

    def tracked_batches(begin, end):
        seen = begin
        for i, (x, y) in enumerate(batches_for(begin, end), 1):
            if len(y) != min(batch_size, end - seen) or not len(y):
                raise ValueError("Gradient loader diverged from the fixed batch schedule")
            restore_buffers()
            yield x, y
            seen += len(y)
            if i % 200 == 0:
                print(f"train prefixes: {seen}/{stops[-1]} images, {monotonic()-began:.0f}s since launch",
                      flush=True)

    try:
        if done:
            saved = load_dump(paths[done - 1])
            if (saved["n"] != start or len(saved["sums"]) != len(params)
                    or any(s.shape != p.shape or s.dtype != torch.float32
                           for p, s in zip(params, saved["sums"], strict=True))):
                raise ValueError("Invalid training prefix snapshot")
            if done == len(stops):
                return start
            for p, value in zip(params, saved["sums"], strict=True):
                p.grad = value.to(device=p.device, copy=True, memory_format=torch.preserve_format)
            del saved
            drop_page_cache(paths[done - 1])

        for end, path in zip(stops[done:], paths[done:], strict=True):
            n = grad_sums(model, fwd, params, tracked_batches(start, end), loss_fn,
                          dropout_seed=seed, amp=amp, accumulate=True, first_batch=first_batch)
            if n != end - start:
                raise ValueError(f"Expected {end-start} training images, got {n}")
            sums = [p.grad for p in params]
            if (any(g is None or g.dtype != torch.float32 for g in sums)
                    or not torch.stack(torch._foreach_norm(sums, float("inf"))).isfinite().all()):
                raise FloatingPointError(f"Invalid FP32 gradient sum at {end} images")
            save_dump(path, end, sums)
            print(f"Saved {end}/{stops[-1]} images after {monotonic()-began:.0f}s: {path}", flush=True)
            first_batch += (n + batch_size - 1) // batch_size
            start = end
        return start
    finally:
        model.zero_grad(set_to_none=True)
        restore_buffers()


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
