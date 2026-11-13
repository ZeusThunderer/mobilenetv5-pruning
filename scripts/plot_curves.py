"""Training curves stitched across runs, loss on a log y axis (supervisor 2026-11-13: an exponential decay is a
straight line there, and a change of regime shows).

    uv run python scripts/plot_curves.py runs/ft runs/ft_weak runs/ft_long --out runs/ft_long/curves.png [--ru]

Runs are given in path order; a later run replaces an earlier one from its first logged step on (a branch's parent
keeps only the steps before the branch point). Top panel: holdout loss and train10pc loss (same metric: CE, eval
transform, no smoothing) plus the augmented training loss as its excess over the label-smoothing floor. Bottom panel:
top-1 on both splits.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # validated categorical slots 1-3
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"

TEXT = {
    "en": {"ho": "holdout (10k from train)", "tr": "train subset (10k, no aug)",
           "aug": "train batches (aug) − smoothing floor {f:.3f}", "loss": "loss (log scale)", "top1": "top-1, %",
           "step": "step, thousands", "title": "Fine-tuning MobileNetV5-300M on ImageNet"},
    "ru": {"ho": "holdout (10 тыс. из train)", "tr": "train-подвыборка (10 тыс., без аугм.)",
           "aug": "батчи обучения (аугм.) − пол label smoothing {f:.3f}", "loss": "loss (лог. шкала)",
           "top1": "top-1, %", "step": "шаг, тыс.", "title": "Дообучение MobileNetV5-300M на ImageNet"},
}


def smoothing_floor(eps: float, k: int = 1000) -> float:
    """Minimum of label-smoothed CE = entropy of the smoothed target."""
    if eps <= 0:
        return 0.0
    hi, lo = 1 - eps + eps / k, eps / k
    return -(hi * math.log(hi) + (k - 1) * lo * math.log(lo))


def load_run(run: Path) -> dict[str, dict[int, float | dict]]:
    out: dict[str, dict[int, dict]] = {"holdout": {}, "train10pc": {}, "train": {}}
    for line in (run / "metrics.jsonl").open():
        d = json.loads(line)
        if d.get("kind") in out:
            out[d["kind"]][d["step"]] = d
    cfg = json.loads((run / "config.json").read_text())
    return {**out, "floor": smoothing_floor(cfg["aug"]["smoothing"]), "name": run.name}


def stitch(runs: list[dict]) -> tuple[dict, list[tuple[int, str]]]:
    """Per kind: step → record, later runs win from their first step; returns segment starts too."""
    merged = {k: {} for k in ("holdout", "train10pc", "train")}
    starts = []
    for r in runs:
        first = min(min(r[k]) for k in merged if r[k])
        starts.append((first, r["name"]))
        for k, recs in list(merged.items()):
            merged[k] = {s: v for s, v in recs.items() if s < first} | {
                s: {**v, "floor": r["floor"]} for s, v in r[k].items()}
    return merged, starts


def rolling(xs, ys, window: int):
    out_x, out_y, acc = [], [], []
    for x, y in zip(xs, ys, strict=True):
        acc.append(y)
        if len(acc) > window:
            acc.pop(0)
        out_x.append(x)
        out_y.append(sum(acc) / len(acc))
    return out_x, out_y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ru", action="store_true", help="Russian labels (supervisor figures)")
    ap.add_argument("--smooth", type=int, default=40, help="rolling window over train-log records")
    a = ap.parse_args()
    t = TEXT["ru" if a.ru else "en"]
    m, starts = stitch([load_run(r) for r in a.runs])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "figure.facecolor": SURFACE,
                         "axes.facecolor": SURFACE, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "axes.axisbelow": True, "grid.color": GRID, "xtick.color": INK2, "ytick.color": INK2,
                         "legend.frameon": False, "savefig.dpi": 200, "savefig.facecolor": SURFACE,
                         "savefig.bbox": "tight"})
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9.5, 7), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
    k = 1e-3
    for kind, color, label in (("holdout", BLUE, t["ho"]), ("train10pc", ORANGE, t["tr"])):
        s = sorted(m[kind])
        ax.plot([x * k for x in s], [m[kind][x]["loss"] for x in s], color=color, lw=2, marker="o", ms=3,
                label=label)
        ax2.plot([x * k for x in s], [m[kind][x]["top1"] * 100 for x in s], color=color, lw=2, marker="o", ms=3)
    s = sorted(m["train"])
    xs, ys = rolling(s, [m["train"][x]["loss"] - m["train"][x]["floor"] for x in s], a.smooth)
    floor = m["train"][s[-1]]["floor"]
    ax.plot([x * k for x in xs], ys, color=AQUA, lw=1.2, alpha=0.9, label=t["aug"].format(f=floor))
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_ylabel(t["loss"])
    ax.set_title(t["title"], loc="left", fontweight="bold", color=INK)
    ax.legend(loc="upper right", fontsize=9.5)
    for first, name in starts[1:]:
        for axis in (ax, ax2):
            axis.axvline(first * k, color=MUTED, lw=1, ls=":")
        ax.text(first * k + 0.5, ax.get_ylim()[0], name, color=INK2, fontsize=9, va="bottom")
    ax2.set_ylabel(t["top1"])
    ax2.set_xlabel(t["step"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    print(a.out)


if __name__ == "__main__":
    main()
