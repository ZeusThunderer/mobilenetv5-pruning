"""Where does a training step's time go? Phase timings (CUDA-synchronized) + loader-only throughput.

    uv run python scripts/profile_step.py --config configs/prune.yaml --init runs/prune1b/ckpt/step_00432000 \
        [--steps 60] [--set model.selective_checkpoint_stages=[3] ...]

Phases per step: loader wait, H2D + GPU aug, forward, backward, collector EMA, optimizer step, mask re-apply.
Synchronizing after each phase removes CPU/GPU overlap, so the phase sum is a bit above the free-running step time
(also reported). `--loader-only` measures the data pipeline alone (decode + aug in the workers).
"""
import argparse
import time
from pathlib import Path

import torch

from sparsify.data.loaders import train_loader
from sparsify.data.seeding import seed_step
from sparsify.train import checkpoint
from sparsify.train.config import load
from sparsify.train.loop import soft_ce
from sparsify.train.state import aug_cfg, build_state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--loader-only", action="store_true")
    a = ap.parse_args()
    cfg = load(a.config, a.set + [f"init.ckpt={a.init}"])
    cfg.model.pretrained, cfg.model.head = False, None
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    loader, sampler = train_loader(cfg.data.root, aug_cfg(cfg), cfg.data.batch_size, cfg.seed, cfg.data.workers)
    if a.loader_only:
        sampler.set_position(0, 0)
        it, n, t0 = iter(loader), 0, None
        for i in range(a.warmup + a.steps):
            if i == a.warmup:
                t0 = time.time()
            x, _ = next(it)
            n += x.shape[0] if i >= a.warmup else 0
        print(f"loader only ({cfg.data.workers} workers): {n / (time.time() - t0):.0f} img/s")
        return

    state = build_state(cfg)
    checkpoint.load(state, Path(a.init), branch=True)
    state.model.train()
    forward = getattr(state, "training_forward", state.fwd)
    dev = state.device
    steps_per_epoch = len(sampler.order(0)) // cfg.data.batch_size
    epoch, position = divmod(state.step, steps_per_epoch)
    names = ("wait", "h2d_aug", "forward", "backward", "collector", "optimizer", "mask")
    acc = dict.fromkeys(names, 0.0)

    def sync():
        torch.cuda.synchronize(dev)
        return time.perf_counter()

    sampler.set_position(epoch, position * cfg.data.batch_size)
    it = iter(loader)
    warmup_start = sync()
    for i in range(a.warmup + a.steps):
        if i == a.warmup:
            acc = dict.fromkeys(names, 0.0)
            t_all = sync()
        t = sync()
        batch = next(it, None)
        if batch is None:
            epoch += 1
            sampler.set_position(epoch, 0)
            it = iter(loader)
            batch = next(it)
        x, y = batch
        t1 = sync(); acc["wait"] += t1 - t
        seed_step(cfg.seed, state.step + i)
        x, y = state.gpu_train(x, y)
        t2 = sync(); acc["h2d_aug"] += t2 - t1
        state.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            logits = forward(x)
        loss = soft_ce(logits, y, cfg.aug.smoothing)
        t3 = sync(); acc["forward"] += t3 - t2
        loss.backward()
        t4 = sync(); acc["backward"] += t4 - t3
        if state.collector is not None:
            state.collector.collect()
        t5 = sync(); acc["collector"] += t5 - t4
        state.optimizer.step()
        t6 = sync(); acc["optimizer"] += t6 - t5
        state.halt.apply()
        t7 = sync(); acc["mask"] += t7 - t6
    total = sync() - t_all
    n = a.steps
    print(f"{n} steps, bs {cfg.data.batch_size}, grad_ckpt {cfg.model.grad_checkpointing}, "
          f"selective stages {getattr(cfg.model, 'selective_checkpoint_stages', None)}, "
          f"compile {cfg.model.compile}: {n * cfg.data.batch_size / total:.0f} img/s (synchronized)")
    for k in names:
        print(f"  {k:10s} {1e3 * acc[k] / n:7.1f} ms  {100 * acc[k] / total:5.1f} %")
    print(f"  warmup {t_all - warmup_start:.1f} s, peak GPU allocated {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GiB, "
          f"reserved {torch.cuda.max_memory_reserved(dev) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
