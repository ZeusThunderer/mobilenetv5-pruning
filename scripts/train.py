"""Train / prune entry point.

    source scripts/env.sh
    uv run python scripts/train.py --config configs/smoke.yaml [--resume latest|<ckpt dir>] [--set a.b=v ...]
    # branch: new run from another run's checkpoint, same data stream, new hyperparameters
    uv run python scripts/train.py --config configs/finetune.yaml --init runs/ft/ckpt/step_X_baseline \
        --set run=br_wd001 optim.weight_decay=0.01 train.steps=4000
"""
import argparse
import json
import resource
from pathlib import Path

import torch

from sparsify.data.loaders import train_loader
from sparsify.data.memmap import MemmapImages, paths
from sparsify.pruning import damage
from sparsify.train import checkpoint
from sparsify.train.config import load, to_dict
from sparsify.train.evaluate import autotune_headroom
from sparsify.train.hooks import standard_hooks
from sparsify.train.log import Logger
from sparsify.train.loop import train
from sparsify.train.state import aug_cfg, build_state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="latest | checkpoint dir of this run")
    ap.add_argument("--init", default=None, help="checkpoint dir of another run (= --set init.ckpt=...)")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load(a.config, a.set + ([f"init.ckpt={a.init}"] if a.init else []))
    run_dir = Path("runs") / cfg.run
    if not a.resume and (run_dir / "metrics.jsonl").exists():
        raise ValueError(f"Run {run_dir} already exists; use --resume latest or a new run name")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(to_dict(cfg), indent=2))
    if a.resume or cfg.init.ckpt:
        # every weight comes from the checkpoint: skip the Gemma download/load (a second 1.2 GB CPU model copy
        # and 1.1 GB of page cache) and the probe head
        cfg.model.pretrained, cfg.model.head = False, None

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    state = build_state(cfg)
    init = Path(cfg.init.ckpt) if cfg.init.ckpt else None
    start = json.loads((init / "meta.json").read_text())["step"] if init else 0
    logger = Logger(run_dir)
    if a.resume:
        checkpoint.load(state, checkpoint.resolve(run_dir, a.resume))
    elif init:
        checkpoint.load(state, init, branch=True)
        logger.log(state.step, "init", ckpt=str(init))
    if not a.resume and cfg.init.damage:
        st = damage.apply(cfg.init.damage, state.halt)
        print(f"damage: {st}", flush=True)
        logger.log(state.step, "damage", **st)
    if not a.resume and getattr(cfg.init, "selection", None):
        if cfg.init.damage or not init:
            raise ValueError("Audited selection requires init checkpoint and no other damage")
        st = damage.apply_selection(cfg.init.selection, state.halt, state.prunables)
        print(f"selection: {st}", flush=True)
        logger.log(state.step, "damage", **st)
    max_steps = start + cfg.train.steps if cfg.train.steps else cfg.train.max_steps

    loader, sampler = train_loader(cfg.data.root, aug_cfg(cfg), cfg.data.batch_size, cfg.seed, cfg.data.workers)
    evals = {}
    for split in cfg.data.eval_splits:
        if not paths(cfg.data.root, split, cfg.aug.img_size, cfg.aug.eval_crop_pct)[0].exists():
            print(f"warning: no {split} memmap at crop {cfg.aug.eval_crop_pct} (scripts/predecode.py); skipped")
            continue
        mm = MemmapImages(cfg.data.root, split, cfg.aug.img_size, cfg.aug.eval_crop_pct, drop_cache=True)
        evals[split] = lambda mm=mm: mm.batches(cfg.data.eval_batch_size, str(state.device))
    hooks = standard_hooks(state, logger, run_dir, evals)
    try:
        if cfg.train.eval_at_start and evals and not a.resume:
            autotune_headroom(3.0, str(state.device))
            next(h for h in hooks if h.name == "eval").fn(state, track=False)
        train(state, loader, sampler, max_steps, hooks, logger, cfg.train.log_every)
    finally:
        if cfg.train.save_final and state.step > start and checkpoint.exists(run_dir, state.step) is None:
            checkpoint.save(state, run_dir, keep_last=cfg.train.keep_last)
        logger.close()
        me = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
        gpu = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
        print(f"peak host RSS: main {me:.2f} GiB, largest child {kids:.2f} GiB | peak GPU alloc {gpu:.2f} GiB")


if __name__ == "__main__":
    main()
