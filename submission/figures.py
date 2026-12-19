"""Rebuild the figures from the aggregate tables included with the report."""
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
    if not (checkpoint := accepted[accepted.cycle == 386]).empty and last.cycle != 386:
        reference = checkpoint.iloc[0]
        ax.scatter(reference.compression, reference.top1 * 100, s=66, marker="D", color=GREY, edgecolor="white", zorder=5)
        note(ax, reference.compression, reference.top1 * 100, f"C386 · {ru(reference.compression, 2)}×", (-10, 22), GREY)
    ax.set(title="Точность по мере сжатия MobileNetV5", xlabel="Сжатие весов свёрток и линейных слоёв, ×",
           ylabel="Top-1 на holdout, %")
    minimum = min(early.top1.min(), accepted.top1.min()) * 100
    window = DATA / "defense_window.json"
    tiers = json.loads(window.read_bytes()).get("quality_tiers") if window.exists() else None
    if tiers:
        floor = tiers[-1]["floor"] * 100
        minimum = min(minimum, floor)
        ax.axhline(floor, color=GREY, ls="--", lw=1, label=f"Порог после C429 · {ru(floor, 2)}%")
    ax.set_ylim(minimum - 1.15, max(dense.top1, accepted.top1.max()) * 100 + .85)
    ax.legend(loc="lower right", fontsize=9 if tiers else 10)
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


def c393_recovery(data):
    fig, (accuracy_ax, loss_ax) = plt.subplots(2, 1, figsize=(9.4, 4.95), sharex=True, layout="constrained")
    for key, label, color in (("control_early", "Контроль, исходный LR", GREY),
                              ("moving_early", "42 240, исходный LR", ORANGE),
                              ("moving_reserve", "52 800, исходный LR", "#965369"),
                              ("moving_low", "42 240, меньший LR", "#007869"),
                              ("control_low", "Контроль, меньший LR", BLUE)):
        rows = data[data.series == key].sort_values("offset")
        for ax, values in ((accuracy_ax, 100 * rows.top1), (loss_ax, rows.cross_entropy)):
            ax.plot(rows.offset, values, "o-", color=color, label=label, ms=3, lw=1.5)
    loss_ax.legend(ncol=2, loc="upper right", fontsize=10)
    for ax in (accuracy_ax, loss_ax):
        ax.axvspan(2250, data.offset.max(), color=GREY, alpha=.10, label="Усреднение весов")
    accuracy_ax.axhline(83.50, color=INK, ls="--", lw=1, label="Порог 83,50%")
    accuracy_ax.legend(handles=accuracy_ax.get_legend_handles_labels()[0][-2:], loc="lower right", fontsize=9)
    accuracy_ax.set(title="Как C393 восстановил точность", ylabel="Top-1 на holdout, %")
    loss_ax.set(xlabel="Шаги относительно C392", ylabel="Кросс-энтропия")
    fig.align_ylabels((accuracy_ax, loss_ax))
    save(fig, "c393_lr_comparison")


def holdout_repeatability(data):
    protocols = (
        ("Компилированный BF16", "Компиляция\nBF16"),
        ("BF16 без компиляции", "Без компиляции\nBF16"),
        ("BF16 с классификатором FP32", "Без компиляции\nклассификатор FP32"),
        ("Компилированный BF16, все батчи по 128", "Компиляция\nбатчи по 128"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35), sharey=True, layout="constrained")
    for ax, checkpoint, label, color in zip(axes, ("parent", "candidate"), ("C394 · принятый", "C395 · экспериментальный"),
                                            (BLUE, ORANGE), strict=True):
        samples = data[data.checkpoint == checkpoint]
        for index, (protocol, _) in enumerate(protocols):
            scores = samples.loc[samples.protocol == protocol, "correct_of_10000"].to_numpy() / 100
            slots = [index + .10 * (attempt - (len(scores) - 1) / 2) for attempt in range(len(scores))]
            ax.scatter(slots, scores, s=32, color=color)
        ax.axhline(83.50, lw=1.1, dashes=(4, 3), color=INK)
        ax.set_title(label, fontsize=11)
        ax.set_xticks(range(len(protocols)), [label for _, label in protocols], fontsize=8.5)
        ax.set_xlim(-.48, len(protocols) - .52)
    axes[0].set_ylabel("Top-1 на ImageNet holdout, %")
    fig.supxlabel("Точка — повтор на тех же весах и 10 000 изображениях. Пунктир — порог 83,50%.", fontsize=9)
    save(fig, "holdout-repeatability")


def december_results(points):
    final = DATA / "defense_window.json"
    if final.exists():
        window = json.loads(final.read_bytes())
        rows = points[(points.series == "accepted") & (points.cycle >= window["first_cycle"])].copy()
        rows = rows.dropna(subset=["accepted_at"]).sort_values("accepted_at")
        t = pd.to_datetime(rows.accepted_at, unit="s", utc=True).dt.tz_convert(MSK)
        if len(rows) >= 2:
            fig, ax = chart()
            elapsed = rows.accepted_at.diff(4)
            pace = (rows.live.shift(4) - rows.live) * 3600 / elapsed.where(rows.cycle.diff(4).eq(4) & (elapsed > 0))
            remaining = window.get("deadline", window["end"]) - rows.accepted_at
            needed = (rows.live - 14_794_473).clip(lower=0) * 3600 / remaining.where(remaining > 0)
            if pace.notna().any():
                ax.plot(t, pace / 1e6, color=BLUE, lw=2, marker=".", label="Темп за последние 4 цикла")
            ax.plot(t, needed / 1e6, color=ORANGE, lw=1.6, label="Требуемый темп для 20×")
            ylabel = "Млн весов за календарный час"
            if needed.max() > 5e6:
                ax.set_yscale("symlog", linthresh=1., linscale=2.5)
                ylabel += "\nЛогарифмическая шкала выше 1 млн"
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m", tz=MSK))
            ax.set(title="Темп чистых удалений", ylabel=ylabel, xlabel="Дата, МСК")
            ax.legend()
            save(fig, "calendar-rate")

    signs = DATA / "gradient-signs.csv"
    if signs.exists():
        data = pd.read_csv(signs)
        data = data[data.decade == "all"].copy()
        data["reference"] = pd.to_numeric(data.reference, errors="coerce")
        data["images"] = pd.to_numeric(data.other, errors="coerce")
        data = data.dropna(subset=["reference", "images"])
        data = data[data.reference == data.reference.max()].copy()
        grouped = data.groupby(["cohort", "images"])[["resolved", "resolved_opposite"]].sum()
        fig, ax = chart()
        for key, label, color in (("live", "Доступные веса", BLUE), ("opening_victims", "Выбранные для первого среза", ORANGE)):
            if key in grouped.index:
                row = grouped.loc[key].sort_index()
                ax.plot(row.index / 1e3, 100 * row.resolved_opposite / row.resolved, "o-", color=color, label=label)
        ax.set(title="Как стабилизируется знак w·g", xlabel="Тысяч обучающих изображений в оценке",
               ylabel="Противоположный знак к полному проходу, %")
        ax.legend()
        save(fig, "gradient-signs")

    linearity_path = DATA / "event-linearity.csv"
    if linearity_path.exists():
        frames = pd.read_csv(linearity_path)
        frames = frames[(frames.panel == "holdout_panel") & (frames.alpha != 0)]
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
        names = {"deletion": "Только обнуление", "compensated": "Срез с компенсацией",
                 "return": "Возврат весов", "first_adam": "Первый шаг AdamW"}
        for (event, name), ax in zip(names.items(), axes.flat, strict=True):
            rows = frames[frames.event == event]
            if not rows.empty:
                limit = max(rows.predicted.abs().max(), rows.actual.abs().max(), 1e-8)
                ax.plot([-limit, limit], [-limit, limit], "--", color=GREY, lw=1)
                for step, group in rows.groupby("step"):
                    ax.errorbar(group.predicted, group.actual, yerr=1.96 * group.paired_se, fmt="o",
                                ms=4, capsize=2, label=f"{int(step):,}".replace(",", " "))
                ax.legend(fontsize=8, loc="best")
            ax.set_title(name)
        fig.supxlabel("Прогноз изменения CE")
        fig.supylabel("Измеренное изменение CE")
        save(fig, "event-linearity")

    ablation = DATA / "return-ablation.csv"
    if ablation.exists():
        rows = pd.read_csv(ablation)
        rows = rows[rows.panel == "holdout_panel"]
        fig, ax = chart()
        for (fraction, divisor), samples in rows.groupby(["restore_fraction", "step_divisor"]):
            label = f"{ru(fraction, 2)} прежнего веса, делитель {int(divisor)}"
            ax.errorbar(samples.return_step, samples.delta_vs_baseline, yerr=1.96 * samples.paired_se,
                        marker="o", lw=1.1, capsize=3, label=label)
        ax.axhline(0, color=GREY, lw=1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.ticklabel_format(style="plain", axis="x", useOffset=False)
        ax.set(title="Сравнение возвратов после 64 обновлений", ylabel="Разница CE с обычным возвратом", xlabel="Шаг возврата")
        ax.legend(fontsize=9)
        save(fig, "return-ablation")

    lr_comparison = DATA / "c393_lr_comparison.csv"
    if lr_comparison.is_file():
        c393_recovery(pd.read_csv(lr_comparison))
    repeatability = DATA / "holdout-repeatability.csv"
    if repeatability.is_file():
        holdout_repeatability(pd.read_csv(repeatability))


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
    december_results(points)


if __name__ == "__main__":
    main()
