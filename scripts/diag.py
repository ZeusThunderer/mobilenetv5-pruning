"""Step 3 diagnostics on one checkpoint. Outputs (JSON, dumps, PNG) go to --out (e.g. runs/diag/<tag>).

    # 3.3 gradient dumps (training objective, bf16 fwd, fp32 sums); A0 also snapshots prefixes
    diag.py grads --ckpt C --out D --name A0 --aug-seed 0 --per-class 400 --snapshots 1000 2000 5000 ... 400000
    diag.py grads --ckpt C --out D --name A1 --aug-seed 1 --images 100000
    diag.py grads --ckpt C --out D --name C  --no-aug --images 100000
    diag.py grads --ckpt C --out D --name H  --split holdout          # eval mode, plain CE, holdout memmap
    # 3.3/3.4 cohort tables + noise floor
    diag.py stats --ckpt C --out D --ref A0@400000 --seeds A0@100000 A1 A2 A3 --clean C --holdout H \\
        --prefixes A0@1000 A0@2000 ...
    # 3.2 eval-noise calibration, 3.5 true utility, 3.6 linearity
    diag.py calib --ckpt C --out D --ref A0@400000
    diag.py utility --ckpt C --out D --ref A0@400000 --per-cell 40 [--fp32]
    diag.py linearity --ckpt C --out D --ref A0@400000 [--holdout-ref H] --floor 1e-9 [--fp32]

A dump name `X@n` means the snapshot of pass X at n requested images (file `grads/X@n.pt`, the real count is
inside; plain `X` = its final dump). Use multiples of the batch size (64) to make the counts exact.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from sparsify.data.memmap import MemmapImages
from sparsify.data.packed import PackedImageNet
from sparsify.data.transforms import AugCfg, GpuBatch
from sparsify.diagnostics import cohorts, grads, perturb
from sparsify.models.mnv5 import build_model
from sparsify.models.params import prunable
from sparsify.oscache import drop_page_cache
from sparsify.train.checkpoint_format import saved_collector_path
from sparsify.train.evaluate import autotune_headroom, evaluate
from sparsify.train.loop import soft_ce


# ---------------------------------------------------------------------------------------------------- setup
def run_cfg(ckpt: Path) -> dict:
    return json.loads((ckpt.parents[1] / "config.json").read_text())


def load_model(ckpt: Path, device: str, *, train: bool, compile_: bool = True):
    cfg = run_cfg(ckpt)
    model = build_model(pretrained=False, drop_rate=cfg["model"]["drop_rate"], grad_checkpointing=train)
    f = ckpt / "model.pt"
    model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True, mmap=True))
    drop_page_cache(f)
    model = model.to(device).to(memory_format=torch.channels_last)
    items = prunable(model)
    fwd = torch.compile(model) if compile_ else model
    return model, fwd, items, cfg


def precision(fp32: bool, deterministic: bool = True) -> None:
    """fp32 = no autocast and no TF32 (numerically quiet single-weight Δloss); deterministic cuDNN for both."""
    torch.backends.cuda.matmul.allow_tf32 = not fp32
    torch.backends.cudnn.allow_tf32 = not fp32
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def dump_path(out: Path, name: str) -> Path:
    return out / "grads" / f"{name}.pt"


def wdw_fns(items, dump, device):
    return [lambda i=i: items[i].param.detach().float() * grads.mean_grad(dump, i, device) for i in range(len(items))]


def limited(batches, n: int | None):
    """First `n` images of a batch stream (dry runs); None = all."""
    seen = 0
    for x, y in batches:
        if n is not None and seen >= n:
            break
        if n is not None and seen + len(y) > n:
            x, y = x[: n - seen], y[: n - seen]
        seen += len(y)
        yield x, y


def holdout_loss_fn(fwd, mm: MemmapImages, device: str, amp: bool, bs: int = 128, per_sample: bool = False,
                    n: int | None = None, smoothing: float = 0.0):
    def f():
        r = evaluate(fwd, limited(mm.batches(bs, device), n), amp=amp, per_sample=per_sample, smoothing=smoothing)
        return r if per_sample else r["loss"]
    return f


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1))
    print(f"→ {path}", flush=True)


# ---------------------------------------------------------------------------------------------------- grads
def cmd_grads(a) -> None:
    ck, out = Path(a.ckpt), Path(a.out)
    precision(fp32=a.fp32, deterministic=False)
    model, fwd, items, cfg = load_model(ck, a.device, train=True, compile_=not a.no_compile)  # grad ckpt for any backward
    params = [it.param for it in items]
    autotune_headroom(3.0, a.device)
    t0 = time.time()

    targets = sorted(a.snapshots)  # snapshots fire in order; named by the requested count (n may round up)

    def snap(n, sums, name=None):
        requested = targets.pop(0) if name is None else None
        name = name if name is not None else f"{a.name}@{requested}"
        p = grads.save_dump(dump_path(out, name), n, sums)
        elapsed = time.time() - t0
        print(f"{p.name}: {n} images, {elapsed:.0f} s", flush=True)
        metadata = {k: v for k, v in vars(a).items() if k != "func"}
        metadata.update(name=name, n=n, snapshot_target=requested, elapsed_seconds=elapsed)
        write_json(p.with_suffix(".json"), metadata)

    if a.split == "holdout":  # eval mode, plain CE, eval transform: the holdout side of wdw(train) vs wdw(holdout)
        mm = MemmapImages(a.root, "holdout", cfg["aug"]["img_size"], cfg["aug"]["eval_crop_pct"])
        batches = ((x.float().div_(255).contiguous(memory_format=torch.channels_last), y)
                   for x, y in limited(mm.batches(a.batch_size, a.device), a.images))
        n = grads.grad_sums(model, fwd, params, batches, F.cross_entropy, train_mode=False, amp=not a.fp32)
    else:
        aug = {k: (tuple(v) if k == "scale" else v) for k, v in cfg["aug"].items()}
        acfg = AugCfg(**aug)
        labels = PackedImageNet(a.root, "train").labels
        idx = grads.shuffled_subset(labels, a.per_class, a.subset_seed)[: a.images or None]
        # --objective eval: the holdout objective (eval mode, plain CE, eval transform) on train images
        train_obj = a.objective == "train"
        loader = grads.list_loader(a.root, idx, acfg, a.aug_seed, a.batch_size, a.workers,
                                   augment=train_obj and not a.no_aug)
        gpu = GpuBatch(acfg, device=a.device)  # weak aug: no erasing/mixup, so this is /255 + channels_last
        batches = (gpu(x, y) for x, y in loader)
        smoothing = 0.0 if not train_obj else acfg.smoothing if a.smoothing is None else a.smoothing
        n = grads.grad_sums(model, fwd, params, batches, lambda lg, y: soft_ce(lg, y, smoothing),
                            dropout_seed=a.dropout_seed, snapshots=a.snapshots, on_snapshot=snap,
                            train_mode=train_obj, amp=not a.fp32)
    snap(n, [p.grad for p in params], name=a.name)


# ---------------------------------------------------------------------------------------------------- stats
def cmd_stats(a) -> None:
    ck, out, dev = Path(a.ckpt), Path(a.out), a.device
    _, _, items, _ = load_model(ck, dev, train=False, compile_=False)
    load = {n: grads.load_dump(dump_path(out, n)) for n in [a.ref, *a.seeds, *a.prefixes, a.clean, a.holdout] if n}
    ref = load[a.ref]
    tab = cohorts.CohortTable()
    for i, it in enumerate(items):
        w = it.param.detach().float()
        g = grads.mean_grad(ref, i, dev)
        wdw = w * g
        c = cohorts.cells(wdw)
        v = {"wdw": wdw, "abs_w": w.abs(), "abs_g": g.abs()}
        if a.seeds:
            gs = torch.stack([grads.mean_grad(load[s], i, dev) for s in a.seeds])
            sg = torch.sign(gs)
            pair = [(sg[x] == sg[y]).float() for x in range(len(a.seeds)) for y in range(x + 1, len(a.seeds))]
            v["agree_seeds"] = torch.stack(pair).mean(0)
            v["rel_spread"] = (gs.std(0) / gs.mean(0).abs().clamp_min(1e-30)).clamp_(max=10)
            del gs, sg, pair
        if a.clean:
            v["agree_clean"] = (torch.sign(grads.mean_grad(load[a.clean], i, dev)) == torch.sign(g)).float()
        if a.holdout:
            gh = grads.mean_grad(load[a.holdout], i, dev)
            v["agree_holdout"] = (torch.sign(gh) == torch.sign(g)).float()
            v["wdw_holdout"] = w * gh
        for pre in a.prefixes:
            v[f"agree_{pre}"] = (torch.sign(grads.mean_grad(load[pre], i, dev)) == torch.sign(g)).float()
        tab.add(c, it.group, **v)
        del v, wdw, g, c
    res = {"ref": a.ref, "n_ref": ref["n"], "prefix_n": {p: load[p]["n"] for p in a.prefixes},
           "groups": {g: tab.rows(g) for g in tab.groups()}}
    rows = res["groups"]["all"]
    if a.seeds:
        res["noise_floor_seeds"] = cohorts.noise_floor(rows, "agree_seeds", a.chance)
    for p in a.prefixes:
        res.setdefault("noise_floor_prefix", {})[p] = cohorts.noise_floor(rows, f"agree_{p}", a.chance)
    write_json(out / "stats.json", res)
    for d in load.values():
        del d
    for n in load:
        drop_page_cache(dump_path(out, n))
    plot_stats(res, out)


def plot_stats(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = res["groups"]["all"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for s, color, lab in ((1, "#2a78d6", "wdw > 0"), (-1, "#e34948", "wdw < 0")):
        r = sorted((x for x in rows if x["sign"] == s), key=lambda x: x["decade"])
        d = [x["decade"] + 0.5 for x in r]
        axes[0].plot(d, [x["count"] for x in r], color=color, marker="o", lw=2, label=lab)
        axes[1].plot(d, [abs(x["sum_wdw"]) for x in r], color=color, marker="o", lw=2, label=lab)
    for ax, t in zip(axes, ("weights per |wdw| decade", "Σ|wdw| per decade"), strict=True):
        ax.set_yscale("log")
        ax.set_xlabel("log10 |wdw|")
        ax.set_title(t, loc="left")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    fig.savefig(out / "wdw_hist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    keys = [k for k in ("agree_seeds", "agree_clean", "agree_holdout") if k in rows[0]]
    keys += [f"agree_{p}" for p in res["prefix_n"]]
    if not keys:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, s in zip(axes, (1, -1), strict=True):
        r = sorted((x for x in rows if x["sign"] == s and x["count"] >= 100), key=lambda x: x["decade"])
        for k in keys:
            ax.plot([x["decade"] + 0.5 for x in r], [x[k] for x in r], marker=".", lw=1.5,
                    label=k.removeprefix("agree_") + (f" ({res['prefix_n'][k[6:]]})" if k[6:] in res["prefix_n"] else ""))
        ax.axhline(0.5, color="#8a8984", lw=1, ls="--")
        ax.set_title(f"gradient sign agreement, cohorts with wdw {'>' if s > 0 else '<'} 0", loc="left")
        ax.set_xlabel("log10 |wdw| (reference)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("fraction of weights with the same grad sign")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.savefig(out / "sign_agreement.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- calib
def cmd_calib(a) -> None:
    """3.2: is a single-weight Δloss above the numerical noise? Same eval twice, then 'null' perturbations."""
    ck, out = Path(a.ckpt), Path(a.out)
    res = {}
    for prec in a.precisions:
        fp32 = prec == "fp32"
        precision(fp32)
        model, fwd, items, cfg = load_model(ck, a.device, train=False, compile_=not a.no_compile)
        model.eval()
        mm = MemmapImages(a.root, "holdout", cfg["aug"]["img_size"], cfg["aug"]["eval_crop_pct"])
        f = holdout_loss_fn(fwd, mm, a.device, amp=not fp32, n=a.holdout_n)
        autotune_headroom(3.0, a.device)
        f()  # warm-up / compile
        t0 = time.time()
        base = f()
        sec = time.time() - t0
        again = f()
        dump = grads.load_dump(dump_path(out, a.ref))
        wdw = wdw_fns(items, dump, a.device)
        # tiny-|wdw| weights: their true effect is far below anything measurable
        tiny = [it for it in perturb.stratified_sample(wdw, 4, seed=1)
                if cohorts.cell_name(it["cell"])[0] <= a.null_decade][: a.n_null]
        deltas = []
        for it in tiny:
            with perturb.zeroed_one(items[it["tensor"]].param, it["index"]):
                deltas.append(f() - base)
        res[prec] = {"sec_per_eval": sec, "base": base, "repeat_delta": again - base,
                                           "null_deltas": deltas,
                                           "null_std": float(torch.tensor(deltas).std()) if len(deltas) > 1 else None}
        print(prec, res[prec], flush=True)
        del model, fwd, items, dump
        torch.cuda.empty_cache()
    write_json(out / "calib.json", res)


# ---------------------------------------------------------------------------------------------------- utility
def cmd_utility(a) -> None:
    """3.5: true utility (−Δ holdout loss when zeroed) of a stratified sample, with per-sample Δ kept.
    `--smoothing`: the primary loss is label-smoothed CE (the objective the wdw belongs to); plain CE is kept too."""
    ck, out = Path(a.ckpt), Path(a.out)
    precision(a.fp32)
    model, fwd, items, cfg = load_model(ck, a.device, train=False, compile_=not a.no_compile)
    model.eval()
    mm = MemmapImages(a.root, "holdout", cfg["aug"]["img_size"], cfg["aug"]["eval_crop_pct"])
    f = holdout_loss_fn(fwd, mm, a.device, amp=not a.fp32, per_sample=True, n=a.holdout_n, smoothing=a.smoothing)
    autotune_headroom(3.0, a.device)
    r0 = f()
    base, base_ce = r0["losses"], r0["ce"]
    dump = grads.load_dump(dump_path(out, a.ref))
    hdump = grads.load_dump(dump_path(out, a.holdout_ref)) if a.holdout_ref else None
    sample = perturb.stratified_sample(wdw_fns(items, dump, a.device), a.per_cell, seed=a.seed)
    sample = [s for s in sample if cohorts.cell_name(s["cell"])[0] >= a.min_decade]
    # interleave cells (round-robin, largest decades first) so a partial run is still balanced
    by_cell: dict[int, list] = {}
    for s in sample:
        by_cell.setdefault(s["cell"], []).append(s)
    order = sorted(by_cell, reverse=True)
    sample = [by_cell[c][i] for i in range(max(map(len, by_cell.values()), default=0)) for c in order
              if i < len(by_cell[c])]
    path = out / "utility.jsonl"
    done = {(r["tensor"], r["index"]) for r in map(json.loads, path.open())} if path.exists() else set()
    per_sample = out / "utility_per_sample"
    per_sample.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with path.open("a") as fh:
        for k, it in enumerate(sample):
            if (it["tensor"], it["index"]) in done:
                continue
            p = items[it["tensor"]].param
            w = float(p[perturb.at(p, it["index"])])
            g = float(grads.mean_grad(dump, it["tensor"], "cpu").reshape(-1)[it["index"]])
            with perturb.zeroed_one(p, it["index"]):
                r1 = f()
                d, d_ce = r1["losses"] - base, r1["ce"] - base_ce
            dec, sign = cohorts.cell_name(it["cell"])
            top = d.abs().sort(descending=True).values
            r = {**it, "name": items[it["tensor"]].name, "group": items[it["tensor"]].group, "decade": dec,
                 "sign": sign, "w": w, "grad": g, "wdw": w * g, "dloss": float(d.mean()), "true": -float(d.mean()),
                 "smoothing": a.smoothing, "dloss_ce": float(d_ce.mean()),
                 "top10_share": float(top[:10].sum() / top.sum().clamp_min(1e-30)),
                 "top_images": d.abs().topk(10).indices.tolist()}
            if hdump is not None:
                r["wdw_holdout"] = w * float(grads.mean_grad(hdump, it["tensor"], "cpu").reshape(-1)[it["index"]])
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            torch.save(torch.stack([d, d_ce]).half().cpu(), per_sample / f"{it['tensor']}_{it['index']}.pt")  # [loss, CE]
            if k % 20 == 0:
                print(f"{k}/{len(sample)} {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------------------------------- linearity
def cmd_export_ema(a) -> None:
    """The pruner's own gradient (collector EMA, mean gradient per weight) in the dump format (n = 1)."""
    c = torch.load(saved_collector_path(Path(a.ckpt)), map_location="cpu", mmap=True, weights_only=False)
    path = Path(a.out) / "grads" / "EMA.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"sums": [g.float() for g in c["grads"]], "n": 1}, path)
    drop_page_cache(path)
    print(f"{path}: {len(c['grads'])} tensors, collector steps {c['steps']}, beta {c['beta']}", flush=True)


def cmd_linearity(a) -> None:
    """3.6: Δloss vs Σwdw for the target cohort (smallest |wdw| above the floor) and from zero, both signs."""
    ck, out = Path(a.ckpt), Path(a.out)
    precision(a.fp32)
    model, fwd, items, cfg = load_model(
        ck, a.device, train=False, compile_=not a.no_compile
    )
    model.eval()
    params = [it.param for it in items]
    eligible = [
        lambda it=it: (it.param.detach() != 0) & (it.group != "stem") for it in items
    ]
    mm = MemmapImages(
        a.root, "holdout", cfg["aug"]["img_size"], cfg["aug"]["eval_crop_pct"]
    )
    f = holdout_loss_fn(
        fwd, mm, a.device, amp=not a.fp32, bs=a.batch_size, n=a.holdout_n, smoothing=a.smoothing
    )
    autotune_headroom(3.0, a.device)
    base = f()
    budgets = [10**e for e in torch.arange(a.lo, a.hi + 1e-9, a.step).tolist()]
    res = {"base": base, "smoothing": a.smoothing, "curves": []}
    name = f"linearity{a.tag}"
    for ref in [a.ref, *([a.holdout_ref] if a.holdout_ref else [])]:
        dump = grads.load_dump(dump_path(out, ref))
        wdw = wdw_fns(items, dump, a.device)
        for floor in (a.floor, *(() if a.no_zero_floor else (0.0,))):
            for sign in a.signs:
                t0 = time.time()
                rows = perturb.linearity_curve(
                    params, wdw, f, budgets, sign, floor, base=base, eligible=eligible
                )
                for r in rows:
                    r["ref"] = ref
                res["curves"] += rows
                print(f"{ref} floor {floor:g} sign {sign:+d}: {time.time() - t0:.0f} s", flush=True)
        write_json(out / f"{name}.json", res)
    plot_linearity(res, out, name)


def plot_linearity(res: dict, out: Path, name: str = "linearity") -> None:
    """Top: |Δloss| vs Σ|wdw| removed (dashed = first-order prediction). Bottom: actual / predicted, signed:
    1 = linear, < 0 = the loss moved the wrong way; the band [0.5, 2] is what counts as "still linear"."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
    series = sorted({(r["ref"], r["floor"]) for r in res["curves"] if r["sign"] != 0})  # sign 0: JSON only
    if not series:
        plt.close(fig)
        return
    colors = ("#2a78d6", "#eb6834", "#1baf7a", "#6250d6")
    for col, sign in enumerate((1, -1)):
        ax, axr = axes[0, col], axes[1, col]
        for (ref, floor), color in zip(series, colors, strict=False):
            r = [x for x in res["curves"] if x["sign"] == sign and x["ref"] == ref and x["floor"] == floor]
            if not r:
                continue
            xs = [x["sum_abs_wdw"] for x in r]
            ax.plot(xs, [abs(x["actual"]) for x in r], marker="o", color=color, lw=2, label=f"{ref}, floor {floor:g}")
            ax.plot(xs, [abs(x["predicted"]) for x in r], ls="--", color=color, lw=1)
            ratio = [max(-5.0, min(5.0, x["actual"] / x["predicted"])) if x["predicted"] else float("nan") for x in r]
            axr.plot(xs, ratio, marker="o", color=color, lw=2)
        if ax.lines:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_ylabel(f"|Δ holdout {'smoothed ' if res.get('smoothing') else ''}loss| (dashed: prediction)")
        ax.set_title(f"remove cohorts with wdw {'>' if sign > 0 else '<'} 0", loc="left")
        ax.grid(alpha=0.3, which="both")
        if ax.lines:
            ax.legend(frameon=False, fontsize=8)
        axr.axhspan(0.5, 2, color="#c9c8c2", alpha=0.35, lw=0)
        axr.axhline(1, color="#52514e", lw=1)
        axr.axhline(0, color="#8a8984", lw=1, ls=":")
        axr.set_ylim(-5.2, 5.2)
        axr.set_xlabel("Σ|wdw| removed")
        axr.set_ylabel("actual / predicted Δloss")
        axr.grid(alpha=0.3, which="both")
    fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)

    def common(p):
        p.add_argument("--ckpt", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--root", default="data/imagenet")
        p.add_argument("--device", default="cuda")
        p.add_argument("--no-compile", action="store_true")
        p.add_argument("--holdout-n", type=int, default=None, help="first N holdout images only (dry runs)")

    p = sub.add_parser("grads")
    common(p)
    p.add_argument("--name", required=True)
    p.add_argument("--split", choices=("train", "holdout"), default="train")
    p.add_argument("--per-class", type=int, default=400)
    p.add_argument("--subset-seed", type=int, default=3)
    p.add_argument("--images", type=int, default=None, help="first N of the shuffled subset")
    p.add_argument("--aug-seed", type=int, default=0)
    p.add_argument("--dropout-seed", type=int, default=0)
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--objective", choices=("train", "eval"), default="train",
                   help="train split only. train = train mode, smoothing, aug; eval = eval mode, plain CE, no aug")
    p.add_argument("--smoothing", type=float, default=None, help="override the config's label smoothing (train obj.)")
    p.add_argument("--snapshots", type=int, nargs="*", default=[])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--fp32", action="store_true", help="no bf16 autocast (the 2070 has no bf16)")
    p.set_defaults(func=cmd_grads)

    p = sub.add_parser("stats")
    common(p)
    p.add_argument("--ref", required=True)
    p.add_argument("--seeds", nargs="*", default=[])
    p.add_argument("--clean", default=None)
    p.add_argument("--holdout", default=None)
    p.add_argument("--prefixes", nargs="*", default=[])
    p.add_argument("--chance", type=float, default=0.6)
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("calib")
    common(p)
    p.add_argument("--ref", required=True)
    p.add_argument("--n-null", type=int, default=20)
    p.add_argument("--null-decade", type=int, default=-13, help="null weights have |wdw| below 10^(this+1)")
    p.add_argument("--precisions", nargs="+", default=["bf16", "fp32"], choices=("bf16", "fp32"))
    p.set_defaults(func=cmd_calib)

    p = sub.add_parser("utility")
    common(p)
    p.add_argument("--ref", required=True)
    p.add_argument("--holdout-ref", default=None)
    p.add_argument("--per-cell", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--smoothing", type=float, default=0.0, help="primary loss = label-smoothed CE (0.1 = training)")
    p.add_argument("--min-decade", type=int, default=-99, help="skip cells below this log10|wdw| (unmeasurable)")
    p.set_defaults(func=cmd_utility)

    p = sub.add_parser("plot-linearity")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="", help="linearity<tag>.json")
    p.set_defaults(func=lambda a: plot_linearity(json.loads((Path(a.out) / f"linearity{a.tag}.json").read_text()),
                                                 Path(a.out), f"linearity{a.tag}"))

    p = sub.add_parser("export-ema", help="write the checkpoint's collector EMA as dump grads/EMA.pt (--ref EMA)")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_export_ema)

    p = sub.add_parser("linearity")
    common(p)
    p.add_argument("--ref", required=True)
    p.add_argument("--holdout-ref", default=None)
    p.add_argument("--floor", type=float, required=True)
    p.add_argument("--lo", type=float, default=-6, help="log10 of the smallest Σ|wdw| budget")
    p.add_argument("--hi", type=float, default=-1)
    p.add_argument("--step", type=float, default=0.5)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--smoothing", type=float, default=0.0,
                   help="holdout loss = label-smoothed CE (0.1 = the training objective's loss term)")
    p.add_argument("--batch-size", type=int, default=128, help="holdout evaluation batch size")
    p.add_argument("--no-zero-floor", action="store_true", help="skip the floor-0 comparison curves")
    p.add_argument("--signs", type=int, nargs="+", default=[1, -1], choices=(1, -1, 0),
                   help="0 = both signs by |wdw| (sub-floor cohort; not plotted, see the JSON)")
    p.add_argument("--tag", default="", help="output name suffix: linearity<tag>.json/.png")
    p.set_defaults(func=cmd_linearity)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
