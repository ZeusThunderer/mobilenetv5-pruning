"""Draw the evidence at the projected size of each slide, using the report data."""

from io import BytesIO

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plots import BASE, BLUE, GRAY, GRID, INK, ORANGE, T, data, fmt


def early(ax):
    first = data("early")
    end = first.iloc[-1]
    signed = data("signed").iloc[1:]
    second = signed.loc[: (signed.live - end.live).abs().idxmin()]
    repeat = second.iloc[-1]
    ax.plot(first.compression, 100 * first.top1, label="Первый прогон", c=ORANGE)
    ax.plot(T / second.live, 100 * second.top1, label="Повторный прогон", c=BLUE)
    ax.set(xlim=(0.99, 1.67), ylim=(77.8, 85.0), xlabel="Сжатие, ×", ylabel="Top-1, %")
    ax.set_xticks(np.arange(1, 1.61, 0.1))
    ax.set_yticks([78, 80, 82, 84])
    x = T / end.live
    ax.vlines(x, 100 * end.top1, 100 * repeat.top1, color=GRAY, lw=1, ls=":")
    for row, color in [(end, ORANGE), (repeat, BLUE)]:
        xy = (T / row.live, 100 * row.top1)
        ax.scatter(*xy, s=30, c=color, zorder=4)
        ax.annotate(
            fmt(round(xy[1], 2)) + "%",
            xy,
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
        )
    diff = 100 * (repeat.top1 - end.top1)
    ax.text(
        x + 0.009,
        50 * (end.top1 + repeat.top1),
        fmt(round(diff, 2)) + " п.п.",
        va="center",
    )
    ax.legend(loc="lower left")


def matched(axes):
    results = pd.read_csv(BASE / "data/matched_train.csv")
    for ax, sign, title in zip(axes, [1, -1], ["w · g > 0", "w · g < 0"], strict=True):
        group = results[results.sign == sign].sort_values("alpha")
        ax.set_title(title, pad=5, fontsize=12)
        ax.axhline(0, c=GRAY, lw=0.8)
        ax.set_xticks(np.arange(len(group)), [f"{a:.0%}" for a in group.alpha])
        for i, (key, label) in enumerate(
            [("matched_prediction", "Прогноз"), ("matched_actual", "Замер")]
        ):
            values = group[key] * 1000
            bars = ax.bar(
                np.arange(2) + 0.18 * (2 * i - 1), values, width=0.33, label=label
            )
            ax.bar_label(
                bars, labels=[fmt(round(v, 2)) for v in values], padding=2, fontsize=10
            )
        ax.set_ylim((-13, 4.5) if sign == 1 else (-1, 23))
        ax.set_xlabel("Доля пути к нулю")
    axes[0].set_ylabel("Изменение CE, ×10⁻³")
    axes[1].legend(loc="upper left")


def fractions(ax, *, overlap):
    if overlap:
        d = data("gradient-cut-overlap")
        d = d[d.images < d.reference_images].sort_values("images")
        values = 100 * d.overlap / d.reference_selected
    else:
        d = data("gradient-signs")
        d = d[(d.cohort == "live") & (d.reference == "1271167")].copy()
        d["other"] = d.other.astype(int)
        d = d.sort_values("other")
        values = 100 * d.sign_changed / d.weights
    bars = ax.bar(np.arange(3), values, width=0.55, color=ORANGE if overlap else BLUE)
    ax.bar_label(bars, labels=[fmt(round(v, 1)) + "%" for v in values], padding=3)
    ax.set_xticks(np.arange(3), ["1/8", "1/4", "1/2"])
    ax.set(xlabel="Доля обучающей выборки", ylim=(0, 52 if overlap else 34))


def rows(ax):
    d = data("connectivity")
    limits = (1, 2, 4, 8, 16)
    removed = [
        100 * d[f"removed_under_{k}"].sum() / d[f"initial_under_{k}"].sum()
        for k in limits
    ]
    removed.append(100 * d.removed.sum() / d.initial_live.sum())
    bars = ax.barh(np.arange(6), removed, height=0.61, color=[BLUE] * 5 + [ORANGE])
    ax.set_yticks(
        np.arange(6), ["1 вход", "До 2", "До 4", "До 8", "До 16", "Все строки"]
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 51)
    ax.grid(False)
    ax.grid(axis="x", color=GRID)
    ax.bar_label(bars, labels=[fmt(round(v, 2)) + "%" for v in removed], padding=4)
    ax.set_xlabel("Удалено связей от цикла 450 до шага 1 319 750, %")


def accuracy(ax):
    signed = data("signed")
    d = data("decisions")
    retained = d[d.gain > 0]
    ax.plot(
        T / signed.live, 100 * signed.top1, color=BLUE, lw=1.3, label="До цикла 450"
    )
    ax.plot(
        T / retained.live,
        100 * retained.top1,
        color=ORANGE,
        lw=1.3,
        label="После цикла 450",
    )
    for r in [signed.iloc[0], signed.iloc[429], signed.iloc[450], retained.iloc[-1]]:
        ax.scatter(T / r.live, 100 * r.top1, s=17, c=INK, zorder=4)
    ax.set(ylabel="Top-1, %", xlabel="Сжатие, ×", xlim=(0.95, 3.1), ylim=(81, 85.1))
    ax.set_yticks([81, 82, 83, 84, 85])
    ax.legend(loc="lower left", ncols=2)


def chart(name, width, height):
    """Render a PNG at twice the screen resolution with type measured in points."""
    with mpl.rc_context(
        {
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.labelpad": 3,
            "legend.fontsize": 10,
            "lines.linewidth": 1.6,
        }
    ):
        fig, axes = plt.subplots(
            1,
            2 if name == "matched" else 1,
            figsize=(width / 72, height / 72),
            layout="constrained",
            dpi=216,
        )
        try:
            for ax in np.atleast_1d(axes):
                ax.tick_params(length=0, pad=3)
                ax.grid(axis="y", color=GRID)
                ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt))
                ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt))
            if name in {"signs", "overlap"}:
                fractions(axes, overlap=name == "overlap")
            else:
                {
                    "early": early,
                    "matched": matched,
                    "rows": rows,
                    "accuracy": accuracy,
                }[name](axes)
            buf = BytesIO()
            fig.savefig(buf, format="png", facecolor="white", dpi=216)
            return buf.getvalue()
        finally:
            plt.close(fig)
