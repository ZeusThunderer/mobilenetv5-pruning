"""Linear probe on the frozen Gemma 3n encoder (steps 2.1 + 2.2): eval-crop choice and classifier init.

Features = pooled MSFA output (`forward_head(..., pre_logits=True)`, 2048-d), eval transform, bf16 → fp16, cached
in `--out`. The head is trained on standardized features and folded back, so it applies to raw features.

    # 2.1: crop choice on a small subset
    uv run python scripts/linear_probe.py --per-class 50 --crops 0.875 0.95 1.0
    # 2.2: final head at the chosen crop → runs/probe/head.pt
    uv run python scripts/linear_probe.py --per-class 300 --crops 0.95 --save-head
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from sparsify.data.loaders import eval_loader, per_class_subset
from sparsify.data.packed import PackedImageNet
from sparsify.models.mnv5 import build_model
from sparsify.train.evaluate import autotune_headroom

SUBSET_SEED = 2  # train10pc uses seed 1


def extract(model_fwd, root, split, crop, indices, out: Path, device, workers) -> tuple[np.ndarray, np.ndarray]:
    n = len(indices) if indices is not None else None
    f = out / f"feats_{split}_c{round(crop * 100)}_{n or 'all'}.npy"
    lf = f.with_suffix(".labels.npy")
    if f.exists() and lf.exists():
        return np.load(f), np.load(lf)
    dl = eval_loader(root, split, 224, crop, batch_size=256, workers=workers, indices=indices)
    feats, labels = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y in tqdm(dl, desc=f"features {split} crop {crop}"):
            x = x.to(device, non_blocking=True).float().div_(255).contiguous(memory_format=torch.channels_last)
            feats.append(model_fwd(x).half().cpu())
            labels.append(y)
    X, Y = torch.cat(feats).numpy(), torch.cat(labels).numpy().astype(np.int16)
    np.save(f, X)
    np.save(lf, Y)
    return X, Y


def train_head(Xtr, Ytr, Xho, Yho, wd: float, epochs: int, device, bs: int = 4096, lr: float = 1e-3, seed: int = 0):
    """AdamW + cosine on standardized features; returns (weight, bias) folded to raw features + holdout metrics."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    Xtr = torch.from_numpy(Xtr).to(device)
    Ytr = torch.from_numpy(Ytr.astype(np.int64)).to(device)
    mu = Xtr.float().mean(0)
    sd = Xtr.float().std(0).clamp_min(1e-6)
    C = int(Ytr.max()) + 1
    head = torch.nn.Linear(Xtr.shape[1], C).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * ((len(Xtr) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), generator=g).to(device)
        for s in range(0, len(Xtr), bs):
            i = perm[s:s + bs]
            loss = F.cross_entropy(head((Xtr[i].float() - mu) / sd), Ytr[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sch.step()
    with torch.no_grad():
        W = head.weight / sd                      # W (x - mu)/sd + b = (W/sd) x + (b - (W/sd) mu)
        b = head.bias - W @ mu
        res = {}
        Xho = torch.from_numpy(Xho).to(device)
        Yho = torch.from_numpy(Yho.astype(np.int64)).to(device)
        for name, X, Y in (("train", Xtr, Ytr), ("holdout", Xho, Yho)):
            X = X.float()
            logits = X @ W.T + b
            res[name] = {"top1": float((logits.argmax(1) == Y).float().mean()),
                         "loss": float(F.cross_entropy(logits, Y))}
    return W.cpu(), b.cpu(), res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/imagenet")
    ap.add_argument("--out", default="runs/probe")
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--crops", type=float, nargs="+", default=[0.875, 0.95, 1.0])
    ap.add_argument("--wds", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2, 5e-2])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--save-head", action="store_true", help="save the best head (by holdout loss) of the 1st crop")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    need = [c for c in a.crops for split, n in (("train", a.per_class * 1000), ("holdout", None))
            if not (out / f"feats_{split}_c{round(c * 100)}_{n or 'all'}.npy").exists()]
    fwd = None
    if need:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model = build_model(pretrained=True, grad_checkpointing=False).to(a.device)
        model = model.to(memory_format=torch.channels_last).eval()
        fwd = torch.compile(lambda x: model.forward_head(model.forward_features(x), pre_logits=True))
        autotune_headroom(4.0, a.device)
    idx = per_class_subset(PackedImageNet(a.root, "train").labels, a.per_class, SUBSET_SEED)

    results = {}
    for crop in a.crops:
        t0 = time.time()
        Xtr, Ytr = extract(fwd, a.root, "train", crop, idx, out, a.device, a.workers)
        Xho, Yho = extract(fwd, a.root, "holdout", crop, None, out, a.device, a.workers)
        t_feat = time.time() - t0
        best = None
        for wd in a.wds:
            t0 = time.time()
            W, b, r = train_head(Xtr, Ytr, Xho, Yho, wd, a.epochs, a.device)
            r.update(wd=wd, sec=time.time() - t0)
            results[f"c{crop}_wd{wd}"] = r
            print(f"crop {crop} wd {wd:g}: holdout top1 {r['holdout']['top1']:.4f} loss {r['holdout']['loss']:.4f}"
                  f" | train top1 {r['train']['top1']:.4f} ({r['sec']:.0f} s; features {t_feat:.0f} s)", flush=True)
            if best is None or r["holdout"]["loss"] < best[2]["holdout"]["loss"]:
                best = (W, b, r)
        if a.save_head and crop == a.crops[0]:
            torch.save({"weight": best[0], "bias": best[1], "crop_pct": crop, "per_class": a.per_class,
                        "metrics": best[2]}, out / "head.pt")
            print(f"saved {out / 'head.pt'} (wd {best[2]['wd']:g}, holdout top1 {best[2]['holdout']['top1']:.4f})")
    (out / f"results_pc{a.per_class}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
