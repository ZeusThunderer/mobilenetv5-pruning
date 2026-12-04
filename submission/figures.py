"""Rebuild the four figures from the aggregate tables included with the report."""
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "figures"
MSK = ZoneInfo("Europe/Moscow")
BLUE = "#195f88"
ORANGE = "#ae491c"
INK = "#26333b"
GREY = "#627078"


def ru(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",")


def chart():
    return plt.subplots(figsize=(8, 5), layout="constrained")


def note(ax, x, y, label, offset, color=INK):
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", color=color, fontsize=11,
                ha="right" if offset[0] < 0 else "left", va="center", fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": 2})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=210)
    plt.close(fig)


def accuracy(points):
    fig, ax = chart()
    dense = points[points.series == "dense"].iloc[0]
    accepted = points[points.series == "accepted"]
    early = points[points.series == "early"]
    ax.plot(early.compression, 100 * early.top1, color=ORANGE, lw=1.5, label="Ранний прогон до 420 тыс. шагов")
    ax.scatter(accepted.compression, 100 * accepted.top1, s=12, color=BLUE, alpha=.62, linewidths=0,
               label="Принятые циклы основного прогона")
    ax.scatter(dense.compression, dense.top1 * 100, marker="D", s=65, color=INK, zorder=5)
    last = accepted.iloc[-1]
    ax.scatter(last.compression, last.top1 * 100, s=80, color=BLUE, edgecolor="white", zorder=5)
    note(ax, dense.compression, dense.top1 * 100, f"Плотная · {ru(dense.top1*100, 2)}%", (4, 17))
    note(ax, last.compression, last.top1 * 100, f"{ru(last.compression, 2)}× · {ru(last.top1*100, 2)}%", (-4, -26), BLUE)
    ax.set(title="Точность по мере сжатия MobileNetV5", xlabel="Сжатие весов свёрток и линейных слоёв, ×",
           ylabel="Top-1 на holdout, %")
    ax.set_ylim(min(early.top1.min(), accepted.top1.min()) * 100 - 1.15,
                max(dense.top1, accepted.top1.max()) * 100 + .85)
    ax.legend(loc="lower right", fontsize=10)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: ru(x)))
    save(fig, "accuracy")


def pace(points):
    rows = points[(points.series == "accepted") & (points.cycle >= 282)].set_index("cycle")
    t = pd.to_datetime(rows.accepted_at, unit="s", utc=True).dt.tz_convert(MSK)
    window = json.loads((DATA / "december_window.json").read_text())
    start, end = [pd.to_datetime(window[key], unit="s", utc=True).tz_convert(MSK) for key in ("start", "end")]
    stop = max(end, t.iloc[-1])
    final = DATA / "defense_window.json"
    if final.exists():
        cutoff = pd.to_datetime(json.loads(final.read_bytes())["end"], unit="s", utc=True).tz_convert(MSK)
        stop = max(stop, cutoff)
    fig, (ax, zoom) = plt.subplots(2, 1, figsize=(8, 6), height_ratios=(1.65, 1), layout="constrained")
    ax.step([*t, stop], [*(rows.live / 1e6), rows.live.iloc[-1] / 1e6], where="post", lw=2.2, color=BLUE)
    ax.axvspan(t[315], t[327], color=ORANGE, alpha=.16)
    ax.axvspan(start, end, color=BLUE, alpha=.08)
    ax.text(.99, .95, "2–4 декабря · за 48 ч убрал 19,37 млн", ha="right", va="top",
            transform=ax.transAxes, fontsize=10, color=BLUE)
    ax.set(title="Сколько весов оставалось после каждого принятого цикла", ylabel="Ненулевые веса, млн")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(tz=MSK, minticks=4, maxticks=7, interval_multiples=False))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m", tz=MSK))
    zoom_rows = rows.loc[315:327]
    hours = (zoom_rows.accepted_at - zoom_rows.accepted_at.iloc[0]) / 3600
    removed = (zoom_rows.live.iloc[0] - zoom_rows.live) / 1000
    zoom.step(hours, removed, where="post", color=ORANGE, lw=2.2)
    note(zoom, hours.iloc[-1], removed.iloc[-1], "4 012 весов за 6 ч 49 мин", (-4, 12), ORANGE)
    zoom.set_title("Увеличенный участок · циклы 316–327", color=ORANGE, fontsize=13)
    zoom.set(xlabel="Часы от начала этого участка", ylabel="Убрано, тыс.", ylim=(-.2, 5.3))
    zoom.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    save(fig, "pace")


def linearity():
    data = pd.read_csv(DATA / "linearity.csv")
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 4.1), layout="constrained")
    for sign, ax in zip((1, -1), axes, strict=True):
        rows = data[data.sign == sign]
        ax.axhline(0, color=GREY, lw=.9)
        ax.plot(rows.sum_abs_wdw, rows.predicted, "--", color=GREY, lw=1.7, label="Прогноз первого порядка")
        ax.plot(rows.sum_abs_wdw, rows.actual, "o-", color=BLUE, lw=2, label="Измерено на holdout")
        ax.set_title("wdw > 0" if sign == 1 else "wdw < 0", fontsize=14)
        ax.set_xticks(rows.sum_abs_wdw, ["0,0125", "0,025", "0,05"])
        ax.set_xlabel("Сумма |wdw|")
    axes[0].set_ylabel("Изменение сглаженной CE")
    axes[0].legend(loc="lower left", fontsize=9)
    fig.suptitle("Один срез на фиксированном чекпоинте 189k", fontsize=16, fontweight="bold")
    save(fig, "linearity")


def recovery():
    data = pd.read_csv(DATA / "single_cut.csv")
    fig, ax = chart()
    for code, label, color in (("single_cut", "Один срез · 3,50 млн весов", BLUE),
                               ("dense_control", "Дообучение без среза", GREY)):
        rows = data[data.series == code]
        ax.plot(rows.step - 151000, rows.loss, "o-", color=color, label=label, markersize=4, lw=1.8)
    ax.axvline(0, color=ORANGE, lw=1, ls=":")
    ax.set(title="Что происходит с loss после одного среза", xlabel="Шаги относительно среза", ylabel="Holdout CE")
    ax.legend(loc="upper right", fontsize=10)
    save(fig, "single-cut")


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 15,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
                         "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e0e5e5", "grid.linewidth": .65,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#a8b2b5",
                         "text.color": INK, "axes.labelcolor": INK, "axes.labelpad": 7,
                         "xtick.color": GREY, "ytick.color": GREY, "legend.frameon": False})
    points = pd.read_csv(DATA / "trajectory.csv")
    accuracy(points)
    pace(points)
    linearity()
    recovery()


if __name__ == "__main__":
    main()
