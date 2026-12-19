"""Reproduce the figures for the defense from aggregate tables, without torch or ImageNet."""

import io
import json
from pathlib import Path

import identity as brand
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data/defense"
OUT = BASE / "figures/defense"
T = 295_889_472
INK, BLUE, ORANGE, GRAY = ("#" + color for color in (brand.INK, brand.BLUE, brand.ORANGE, brand.GREY))
TEAL, GRID = "#008074", "#" + brand.HAIRLINE
mpl.rcParams.update(
    {
        "font.family": [brand.SANS, "DejaVu Sans"],
        "font.size": 13.2,
        "axes.labelsize": 13.5,
        "legend.fontsize": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#A0A0AA",
        "axes.axisbelow": True,
        "axes.titleweight": "normal",
        "legend.frameon": False,
        "lines.linewidth": 2.4,
        "axes.labelpad": 8,
        "axes.titlepad": 10,
        "axes.prop_cycle": mpl.cycler(color=[BLUE, ORANGE, TEAL, INK]),
    }
)


def data(name):
    return pd.read_csv(DATA / (name + ".csv"))


def axis(x, y, cols=1):
    _, axes = plt.subplots(1, cols, figsize=(9.6, 4.65), layout="constrained")
    for a in np.atleast_1d(axes):
        a.set(xlabel=x, ylabel=y)
        a.tick_params(length=0, pad=6)
        a.grid(axis="y", color=GRID)
        a.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt))
        a.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(fmt))
    return axes


def fmt(v, _=None):
    return f"{v:.6g}".replace(".", ",").replace("-", "−")


def save(name):
    plt.savefig(OUT / (name + ".png"), dpi=190, facecolor="white")
    plt.close()


def bars(a, names, values, nd=1, colors=None):
    a.grid(False)
    a.grid(axis="x", color=GRID)
    h = a.barh(np.arange(len(names)), values, color=colors or BLUE, height=0.54)
    a.set_yticks(np.arange(len(names)), names)
    a.invert_yaxis()
    a.set_xlim(0, max(values) * 1.21)
    a.bar_label(h, labels=[f"{v:.{nd}f}".replace(".", ",") for v in values], padding=5, size=12.8)


def talk_timeline():
    """Both panels use the same confirmed checkpoints and Moscow calendar, including idle time."""
    cycles = data("signed").iloc[1:].astype({"cycle": int}).set_index("cycle")
    gains = data("decisions").query("gain > 0")
    signed = pd.to_datetime(cycles.time, utc=True)
    gradual = pd.to_datetime(gains.transition, unit="s", utc=True)
    calendar = pd.DatetimeIndex([*signed, *gradual]).tz_convert("Europe/Moscow")
    days = (calendar - calendar[0]) / pd.Timedelta(days=1)
    live = np.r_[cycles.live, gains.live]
    accuracy = 100 * np.r_[cycles.top1, gains.top1]
    fig, axes = plt.subplots(2, 1, figsize=(13.85, 3.80), sharex=True)
    fig.subplots_adjust(left=0.113, right=0.957, top=0.97, bottom=0.13, hspace=0.10)
    markers = np.array([1, 224, 330, 386, 387, 429, 450, len(calendar)]) - 1
    gap = cycles.index.get_loc(386)
    for i, (a, series, color, label, limits, ticks) in enumerate(
        [
            (axes[0], T / live, BLUE, "Сжатие", (0.90, 3.70), [1, 2, 3]),
            (axes[1], accuracy, "#CF4312", "Точность", (80.8, 85.3), [81, 83, 85]),
        ]
    ):
        a.set_xlim(days[0] - 0.1, days[-1] + 0.1)
        a.set_ylim(*limits)
        a.set_yticks(ticks, [str(v) + ("%" if i else "×") for v in ticks])
        a.tick_params(length=0, pad=5, labelsize=13, colors=GRAY)
        a.grid(color=GRID, lw=0.85)
        a.spines["bottom"].set_visible(False)
        a.text(
            -0.049,
            0.50,
            label,
            transform=a.transAxes,
            ha="right",
            va="center",
            color=color,
            size=15,
        )
        # There were no newly accepted cycles from C386 to C387.
        for segment in (slice(None, gap + 1), slice(gap + 1, None)):
            a.plot(
                days[segment], series[segment], color=color, lw=2.2 if not i else 1.65
            )
        a.plot(days[gap : gap + 2], series[gap : gap + 2], "--", c=GRAY, lw=1.15)
        a.scatter(days[markers], series[markers], s=40, color=color, zorder=4)
        for k, (dx, dy) in {
            0: (16, 11) if not i else (17, -23),
            1: (-32, 13) if not i else (-26, -27),
            2: (24, -23) if not i else (24, -36),
            5: (-19, 12) if not i else (-26, -25),
            6: (-33, -24) if not i else (-22, -24),
            7: (0, 11) if not i else (0, 13),
        }.items():
            j = markers[k]
            value = f"{series[j]:.2f}%" if i else f"{series[j]:.2f}×"
            if not i and k == 7:
                value = f"{series[j]:.3f}×"
            if not i and k == 5:
                value = "C429 · " + value
            a.annotate(
                value.replace(".", ","),
                (days[j], series[j]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                color=INK,
                fontsize=14.5,
            )
    axes[0].text(
        (days[gap] + days[gap + 1]) / 2,
        1.92,
        "Нет принятых циклов",
        color=GRAY,
        ha="center",
        va="center",
        size=13.0,
    )
    stalled = cycles.index.get_loc(327)
    axes[0].annotate(
        "4 012 весов за 6 ч 49 мин",
        (days[stalled], T / live[stalled]),
        xytext=(-8, 32),
        textcoords="offset points",
        color=INK,
        fontsize=14,
        arrowprops={"arrowstyle": "-", "color": GRAY},
        ha="center",
    )
    # Four accepted blocks of 500k after the smaller pilot.
    fast = len(cycles) + gains.index.get_loc(gains[gains.gain == 500_000].index[3])
    axes[0].annotate(
        "2 млн за 55 мин",
        (days[fast], T / live[fast]),
        xytext=(-6, -55),
        textcoords="offset points",
        color=INK,
        fontsize=14,
        arrowprops={"arrowstyle": "-", "color": GRAY},
        ha="center",
    )
    axes[1].set_xticks(days[markers], [calendar[j].strftime("%d.%m") for j in markers])
    with io.BytesIO() as stream:
        fig.savefig(stream, format="png", dpi=205, facecolor="white")
        plt.close(fig)
        return stream.getvalue()


def history():
    dense = data("dense")
    signed = data("signed").iloc[1:].astype({"cycle": int})
    decisions = data("decisions")
    retained = decisions[decisions.gain > 0]
    early = data("early")
    a = axis("Сжатие по ненулевым весам, ×", "Top-1 на holdout, %")
    a.plot(T / signed.live, signed.top1 * 100, lw=1.3, marker=".", ms=4, label="Циклы C1–C450")
    a.plot(T / retained.live, retained.top1 * 100, ".-", lw=1.6, label="После C450")
    a.scatter([1], [84.3], c=INK, s=60, zorder=5)
    for name, row, off in [
        ("C429", signed.iloc[428], (-24, 42)),
        ("C450", signed.iloc[449], (-65, -12)),
        ("3,026×", retained.iloc[-1], (-86, 3)),
    ]:
        a.annotate(
            name,
            (T / row.live, row.top1 * 100),
            xytext=off,
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "lw": 0.85, "color": GRAY},
        )
    a.axhline(81.3, color=GRAY, ls="--", lw=1.2, label="Порог 81,30%")
    a.set_ylim(80.95, 84.9)
    a.legend(loc="lower left", bbox_to_anchor=(0, 0.11))
    save("accuracy")
    a = axis("Шаг, тыс.", "Top-1 на holdout, %")
    a.plot(dense.step / 1000, dense.top1 * 100, ".-")
    for step, label in [(50, "Слабее аугментация"), (150, "Старт срезов")]:
        a.axvline(step, c=ORANGE, ls="--", lw=1.5)
        a.text(step - 2, 71, label, ha="right", color="#AE3305")
    save("dense")
    a = axis("Сжатие, ×", "Top-1 на holdout, %")
    # End both curves at the closest available pair, before any subsequent cycles.
    end = early.iloc[-1]
    repeat = signed.loc[(signed.live - end.live).abs().idxmin()]
    d = signed[signed.cycle <= repeat.cycle]
    a.plot(early.compression, 100 * early.top1, label="Первый прогон", c=ORANGE)
    a.plot(T / d.live, 100 * d.top1, label=f"Циклы C1–C{repeat.cycle:.0f}", c=BLUE)
    x = T / end.live
    a.set_xlim(0.99, x + 0.095)
    a.set_ylim(77.8, 84.95)
    a.set_xticks(np.arange(1, 1.61, 0.1))
    a.plot([x, T / repeat.live], 100 * np.array([end.top1, repeat.top1]), ":", color=GRAY, lw=1.2)
    for row, color in [(end, ORANGE), (repeat, BLUE)]:
        point = T / row.live, row.top1 * 100
        a.scatter(*point, s=64, color=color, zorder=5)
        a.annotate(
            f"{point[1]:.2f}%".replace(".", ","),
            point,
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=14,
        )
    delta = 100 * (repeat.top1 - end.top1)
    a.annotate(
        f"{delta:.2f}".replace(".", ",") + " п.п.",
        (x, 50 * (end.top1 + repeat.top1)),
        xytext=(9, 8),
        textcoords="offset points",
        va="center",
        color=GRAY,
        fontsize=13,
    )
    a.legend(loc="lower left")
    save("early")
    a = axis("Номер принятого цикла", "Убрано за цикл, тыс. весов")
    r = signed.assign(gain=-signed.live.diff() / 1000).query("290 <= cycle <= 353")
    a.bar(r.cycle, r.gain, color=[ORANGE if 315 < j <= 327 else BLUE for j in r.cycle])
    a.axvspan(315.5, 327.5, color=ORANGE, alpha=0.12)
    a.text(321.5, a.get_ylim()[1] * 0.77, "4 012\nза 12 циклов", ha="center", color="#AE3305")
    save("stall")
    a = axis("Сжатие, ×", "Потеря top-1 от C400, п.п.")
    anchors = [signed.iloc[i - 1] for i in [400, 429, 450]] + [retained.iloc[-1]]
    xs = [T / r.live for r in anchors]
    ys = [round(100 * (anchors[0].top1 - r.top1), 3) for r in anchors]
    a.plot(xs, ys, "o-", lw=3, ms=8)
    for x, y, label in zip(xs, ys, ["C400", "C429", "C450", "Финал"], strict=True):
        a.annotate(
            f"{label}   {fmt(y)}",
            (x, y),
            xytext={"C400": (3, 15), "C429": (-15, 42), "C450": (-56, 23), "Финал": (-104, 0)}[label],
            textcoords="offset points",
        )
    a.set_ylim(-0.12, 2.4)
    save("cost")


def gradient():
    for src, name, xlabel, xk, pred, obs in [
        ("linearity", "linear", "Сумма |w · g|", "sum_abs_wdw", "predicted", "actual"),
        ("matched_train", "matched", "Доля изменения веса", "alpha", "matched_prediction", "matched_actual"),
    ]:
        df = pd.read_csv(BASE / f"data/{src}.csv")
        axes = axis(xlabel, "", 2)
        for a, sign in zip(axes, [1, -1], strict=True):
            group = df[df.sign == sign]
            a.set_title("w · g > 0" if sign == 1 else "w · g < 0")
            a.axhline(0, color=GRAY, lw=1)
            a.plot(group[xk], group[pred] * 1000, "o--", label="Прогноз")
            a.plot(group[xk], group[obs] * 1000, "o-", label="Замер")
            a.set_xticks(group[xk])
            a.set_xticklabels([fmt(round(v, 4)) for v in group[xk]])
        axes[0].set_ylabel("Изменение CE, ×10⁻³")
        axes[1].legend(loc="upper left")
        save(name)
    a = axis("Шаг, тыс.", "CE на holdout")
    d = pd.read_csv(BASE / "data/single_cut.csv")
    for k, label in [("dense_control", "Без среза"), ("single_cut", "Срез 3,50 млн")]:
        r = d[d.series == k]
        a.plot(r.step / 1000, r.loss, "o-", label=label)
    a.legend()
    save("recovery")
    d = data("gradient-signs").query('reference=="1271167"')
    a = axis("Доля прохода по обучающей выборке", "Сменили знак, %")
    for i, (k, label) in enumerate(
        [("live", "Все активные в анализе"), ("opening_victims", "66 тыс. в первом срезе")]
    ):
        r = d[d.cohort == k]
        x = np.arange(3) + 0.18 * (2 * i - 1)
        h = a.bar(x, r.sign_changed / r.weights * 100, width=0.33, label=label)
        a.bar_label(h, labels=[fmt(round(v, 1)) for v in h.datavalues], padding=4)
    a.set_xticks(range(3), ["1/8", "1/4", "1/2"])
    a.set_ylim(0, 36)
    a.legend(ncols=2, loc="upper center")
    save("signs")
    d = data("gradient-cut-overlap")
    a = axis("Совпадение с полным отбором, %", "")
    bars(
        a,
        ["1/8", "1/4", "1/2", "Полный проход"],
        100 * d.overlap / d.reference_selected,
        1,
        [ORANGE, BLUE, BLUE, TEAL],
    )
    save("overlap")
    d = data("event-linearity")
    for name, kinds, titles, scale in [
        ("perturb", ["deletion", "compensated"], ["Зануление", "С компенсацией"], [1e3, 1e3]),
        ("defrost", ["return", "first_adam"], ["Возврат весов", "Первый шаг AdamW"], [1e3, 1e6]),
    ]:
        axes = axis("Доля изменения", "", 2)
        for a, kind, title, s in zip(axes, kinds, titles, scale, strict=True):
            f = d[(d.panel == "holdout_panel") & (d.event == kind)]
            r = f[f.step == f.step.min()]
            a.set_title(title)
            a.set_ylabel("ΔCE, ×10⁻³" if s == 1e3 else "ΔCE, ×10⁻⁶")
            a.axhline(0, c=GRAY, lw=1)
            a.plot(r.alpha, r.predicted * s, "o--", label="Прогноз")
            a.errorbar(r.alpha, r.actual * s, yerr=1.96 * r.paired_se * s, fmt="o-", capsize=4, label="Замер")
            a.set_xticks([0, 0.25, 0.5, 1])
        axes[0].legend(loc="best")
        save(name)
    d = data("return-moments")
    d = d[(d.restore_fraction == 0.5) & (d.step_divisor == 1) & (d.return_step == d.return_step.min())]
    a = axis("Обновления после возврата", "Средний второй момент, ×10⁻⁷")
    for key, label in [("active", "Активные"), ("returned", "Возвращённые"), ("still_masked", "Под маской")]:
        z = d[d.cohort == key]
        a.plot(z.updates, z.second_moment_mean * 1e7, "o-", label=label)
    a.set_ylim(0, d.second_moment_mean.max() * 1.34e7)
    a.legend(ncols=3, loc="upper center")
    save("moments")
    d = data("return-ablation").query('panel=="holdout_panel"')
    a = axis("Событие разморозки", "ΔCE к обычному возврату, ×10⁻³")
    a.axhline(0, color=GRAY, lw=1.5)
    for i, (f, div, label) in enumerate([(0.5, 2, "Шаг / 2"), (0.5, 4, "Шаг / 4"), (0.25, 1, "¼ веса")]):
        r = d[(d.restore_fraction == f) & (d.step_divisor == div)]
        a.errorbar(
            np.arange(3) + 0.18 * (i - 1),
            r.delta_vs_baseline * 1000,
            yerr=r.paired_se * 1960,
            fmt="o",
            capsize=5,
            label=label,
        )
    a.set_xticks(range(3), ["Первое", "Среднее", "Последнее"])
    a.legend(ncols=3, loc="upper right")
    save("ablation")
    d = data("c393_lr_comparison")
    a = axis("Шаги от C392", "Top-1 на holdout, %")
    for k, label in [
        ("control_low", "Контроль, малый LR"),
        ("moving_low", "Срезы, малый LR"),
        ("moving_early", "Срезы, исходный LR"),
    ]:
        r = d[d.series == k]
        a.plot(r.offset, r.top1 * 100, ".-", label=label)
    a.legend(loc="lower right")
    save("low-lr")
    d = data("holdout-repeatability").query('checkpoint=="parent"')
    a = axis("Верные ответы из 10 000", "")
    for j, label in enumerate(["BF16, компиляция", "BF16, eager", "Голова FP32", "BF16, батч 128"]):
        z = d.iloc[2 * j : 2 * j + 2].correct_of_10000
        a.plot(z, [3 - j] * 2, lw=2, color=GRAY)
        a.scatter(
            z.iloc[0],
            3 - j,
            s=125,
            facecolor="white",
            edgecolor=BLUE,
            linewidth=2,
            label="Повтор 1" if j == 0 else "",
        )
        a.scatter(z.iloc[1], 3 - j, s=33, color=ORANGE, zorder=4, label="Повтор 2" if j == 0 else "")
    a.set_yticks([3, 2, 1, 0], ["BF16, компиляция", "BF16, eager", "Голова FP32", "BF16, батч 128"])
    a.set_ylim(-0.45, 3.8)
    a.legend(ncols=2, loc="upper center")
    save("repeat")


def controls():
    d = data("pairs").query("cycle>=430")
    for col, key, label, factor in [
        ("delta_ce", "pairs", "Средняя разница CE, ×10⁻³", 1000),
        ("delta_top1_pp", "pairs-top", "Средняя разница top-1, п.п.", 1),
    ]:
        a = axis("Цикл", label)
        a.bar(d.cycle, d[col] * factor, color=[ORANGE if (v > 0) == (factor == 1000) else TEAL for v in d[col]])
        a.axhline(0, color=INK, lw=1.2)
        a.axhline(d[col].mean() * factor, color=BLUE, lw=2, ls="--", label="Среднее по 21 паре")
        a.set_xticks(np.arange(430, 451, 2))
        a.legend(loc="best")
        save(key)
    d = data("decisions")
    a = axis("Убрано после пилота, млн весов", "Максимальная CE за три замера")
    x = d.iloc[1:6]
    a.plot((103302216 - x.live) / 1e6, x.max_ce, "o-", ms=9)
    a.axhline(0.72, c=ORANGE, ls="--", label="Предел 0,720")
    a.set_xticks([0, 0.5, 1, 1.5, 2])
    a.set_ylim(0.684, 0.725)
    a.legend(loc="upper left")
    save("four")
    n = json.loads((DATA / "night.json").read_text())
    a = axis("Время, мин", "")
    bars(
        a,
        ["Откат после среза", "Откат без среза", "Срез принят", "Обновление принято"],
        list(n["outcome_minutes"].values()),
        1,
        [ORANGE, "#FFAC87", BLUE, TEAL],
    )
    save("budget")
    r = data("blocks")
    r = r[r["mode"] == "prune"]
    a = axis("Часы с начала наблюдения", "Операции с весами, млн")
    origin = pd.Timestamp(r.start.iloc[0]).timestamp()
    x = (r.epoch_s - origin) / 3600
    a.step(x, np.arange(1, len(x) + 1) * 0.075, where="post", label="Все зануления", c=ORANGE)
    ok = data("blocks")
    a.step((ok.epoch_s - origin) / 3600, ok.removed.cumsum() / 1e6, where="post", label="Зачтено", c=BLUE)
    a.legend()
    save("gross")
    r = data("blocks")
    r = r[r.attempt.notna()].groupby("attempt").tail(1)
    a = axis("Худшая CE", "Минимум top-1, %")
    for k, color, title in [("rollback", ORANGE, "Откат"), ("accept", BLUE, "Принято")]:
        z = r[r.action == k]
        a.scatter(z.ce_max, z.top1_min * 100, c=color, s=41, alpha=0.83, label=title)
    a.axvline(0.72, color=INK, lw=1.2, ls="--")
    a.axhline(81.3, color=INK, lw=1.2, ls="--")
    a.legend(loc="best")
    save("gates")
    a = axis("Часы от первой контрольной ветки", "Убрано от C450, млн")
    a.step(
        (d.transition - d.transition.iloc[0]) / 3600,
        (103452216 - d.confirmed_live) / 1e6,
        where="post",
        label="Зачтено",
    )
    rejected = d[d.action == "rollback"]
    a.scatter(
        (rejected.transition - d.transition.iloc[0]) / 3600,
        (103452216 - rejected.live) / 1e6,
        color=ORANGE,
        marker="x",
        s=30,
        label="Отменено",
    )
    a.legend()
    save("timeline")
    a = axis("Часы от 21:20 17 декабря", "Дополнительные нули, тыс.")
    r = d[d.step >= 1436000]
    x = (r.transition - r.transition.iloc[0]) / 3600
    a.plot(x, (98002216 - r.live) / 1000, ":o", ms=5, c=ORANGE, label="В проверяемой модели")
    a.step(x, (98002216 - r.confirmed_live) / 1000, where="post", label="После решения", c=BLUE)
    a.legend()
    save("last")
    a = axis("Шаг, тыс.", "CE на holdout")
    d = data("holdout")
    r = d[(d.step >= 1503000) & (d.step <= 1516000)]
    for j, title in enumerate(["Принято", "−150 тыс.", "Доводка", "Ещё −75 тыс."]):
        z = r.iloc[3 * j : 3 * j + 3]
        a.plot(z.step / 1000, z.loss, "o-", label=title, ms=6)
    a.axhline(0.72, c=GRAY, ls="--", lw=1.4)
    a.set_ylim(0.7183, 0.7222)
    a.legend(loc="upper center", ncols=2)
    save("failed")
    a = axis("Проверка относительно шага 1 503 500", "Число изображений")
    r = r.tail(3)
    for i, (k, title) in enumerate([("lost", "Потеряно верных"), ("gained", "Добавлено верных")]):
        h = a.bar(np.arange(3) + 0.19 * (2 * i - 1), r[k], width=0.35, label=title, color=[ORANGE, BLUE][i])
        a.bar_label(h, padding=4)
    a.set_ylim(0, 1.3 * max(r.lost.max(), r.gained.max()))
    a.set_xticks(range(3), ["1 515 500", "1 515 750", "1 516 000"])
    a.legend(ncols=2, loc="upper center")
    save("flips")


def topology():
    m = data("masks")
    d = m[m.eligible == 1].groupby("component")[["size", "C429", "C450", "final"]].sum()
    a = axis("Тип проекции", "Доля ненулевых весов, %")
    for i, (key, title) in enumerate([("C429", "C429"), ("C450", "C450"), ("final", "Финал")]):
        a.bar(np.arange(len(d)) + 0.25 * (i - 1), d[key] / d["size"] * 100, width=0.235, label=title)
    a.set_xticks(range(len(d)), [s.upper() if s == "pw" else s.title() for s in d.index])
    a.set_ylim(0, 100)
    a.legend(ncols=3, loc="upper center")
    save("projections")
    d = m[m.eligible == 1].copy()
    d["loss"] = d.final_empty_columns - d.C450_empty_columns
    r = d.nlargest(6, "loss")
    a = axis("Вновь пустые входные столбцы от C450 до финала", "")
    bars(
        a,
        [".".join(n.split(".")[1:3]) + "   " + c.title() for n, c in zip(r.name, r.component, strict=True)],
        r.loss,
        0,
        [ORANGE] * 3 + [BLUE] * 3,
    )
    save("columns")
    r = m[(m.component == "query") & (m.eligible == 1)]
    a = axis("Проекция Query в порядке блоков", "Доля оставшихся весов, %")
    a.bar(np.arange(len(r)), r.final / r["size"] * 100, color=[ORANGE if s == "2" else BLUE for s in r.stage])
    a.set_xticks(np.arange(0, len(r), 4), [".".join(t.split(".")[1:3]) for t in r.name.iloc[::4]])
    save("queries")
    r = data("connectivity")
    a = axis("Доля удалённых весов от C450 до шага 1 319 750, %", "")
    byrow = [100 * r[f"removed_under_{k}"].sum() / r[f"initial_under_{k}"].sum() for k in (1, 2, 4, 8, 16)]
    bars(
        a,
        ["1 вход", "До 2", "До 4", "До 8", "До 16", "Все строки"],
        [*byrow, 100 * r.removed.sum() / r.initial_live.sum()],
        1,
        [GRAY, BLUE, BLUE, BLUE, ORANGE, TEAL],
    )
    save("rows")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    history()
    gradient()
    controls()
    topology()


if __name__ == "__main__":
    main()
