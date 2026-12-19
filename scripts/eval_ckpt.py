"""Evaluate a checkpoint's model on holdout / train10pc (memmaps) or val (packed loader, original JPEGs).

    uv run python scripts/eval_ckpt.py --ckpt runs/ft/ckpt/step_X_baseline --split holdout train10pc val

Official val is the final test: report it, never tune on it. Results → <ckpt>/eval_<split>_c<crop>.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from sparsify.data.loaders import eval_loader
from sparsify.data.memmap import MemmapImages, paths
from sparsify.models.mnv5 import build_model
from sparsify.models.params import density, prunable
from sparsify.train.evaluate import autotune_headroom, evaluate


def batches(root, split, size, crop, bs, device, workers):
    if paths(root, split, size, crop)[0].exists():
        yield from MemmapImages(root, split, size, crop).batches(bs, device)
        return
    for x, y in eval_loader(root, split, size, crop, batch_size=bs, workers=workers):
        yield x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", nargs="+", default=["holdout"])
    ap.add_argument("--root", default="data/imagenet")
    ap.add_argument("--size", type=int, default=None, help="default: the run's aug.img_size")
    ap.add_argument("--crop-pct", type=float, default=None, help="default: the run's aug.eval_crop_pct")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--output", type=Path, help="Write a single split's result outside the checkpoint directory")
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    a = ap.parse_args()
    if a.output is not None and len(a.split) != 1:
        ap.error("--output requires exactly one split")

    ck = Path(a.ckpt)
    aug = {}
    if a.size is None or a.crop_pct is None:
        aug = json.loads((ck.parents[1] / "config.json").read_text())["aug"]
    size = a.size if a.size is not None else aug["img_size"]
    crop = a.crop_pct if a.crop_pct is not None else aug["eval_crop_pct"]

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_model(pretrained=False, grad_checkpointing=False)
    model.load_state_dict(torch.load(ck / "model.pt", map_location="cpu", weights_only=True, mmap=True))
    model = model.to(a.device).to(memory_format=torch.channels_last).eval()
    sp = density(prunable(model))
    fwd = model if a.no_compile else torch.compile(model)
    if not a.no_compile:
        autotune_headroom(4.0, a.device)
    amp_dtype = torch.float16 if a.precision == "fp16" else torch.bfloat16
    for split in a.split:
        t0 = time.time()
        r = evaluate(fwd, batches(a.root, split, size, crop, a.batch_size, a.device, a.workers),
                     amp=a.precision != "fp32", amp_dtype=amp_dtype)
        if not math.isfinite(r["loss"]):
            raise FloatingPointError(f"Non-finite {split} loss in {a.precision}; no evaluation result saved")
        r.update(split=split, size=size, crop_pct=crop, precision=a.precision,
                 sec=time.time() - t0, compression=sp["compression"],
                 step=json.loads((ck / "meta.json").read_text())["step"])
        suffix = "" if a.precision == "bf16" else f"_{a.precision}"
        out = a.output or ck / f"eval_{split}_c{round(crop * 100)}{suffix}.json"
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(r, indent=2))
        temporary.replace(out)
        print(f"{split}: top1 {r['top1']:.4f} top5 {r['top5']:.4f} loss {r['loss']:.4f} (n={r['n']}, "
              f"{r['sec']:.0f} s, ×{sp['compression']:.2f}) → {out}", flush=True)


if __name__ == "__main__":
    main()
