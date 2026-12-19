"""Build the report, slides and editable PowerPoint from the same public tables."""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from figures import BASE, DATA, ru
from figures import main as make_figures


def quality_summary(tiers, block):
    table = ["| Порог | Цикл | Сжатие | Мин. top-1 | В конце |", "| ---: | ---: | ---: | ---: | ---: |"]
    for item in tiers:
        table.append(f"| {ru(item['floor'] * 100, 2)}% | {item['cycle']} | {ru(item['compression'], 3)}× "
                     f"| {ru(item['min_top1'] * 100, 2)}% | {ru(item['top1'] * 100, 2)}% |")
    table = "\n".join(table)
    detail = ("У плотной сети top-1 на holdout составил 84,30%. После цикла 429 я допустил потерю до 3 п.п. "
              "Для каждого порога я сохранил самую сжатую модель, у которой все три последних замера прошли порог. "
              "В таблице привожу худший из трёх замеров и последний. Одна модель может попасть в несколько строк.")
    protocol = ("На каждом этапе я проверял точность и CE по 10 тыс. отложенных изображений. "
                "Дообучение без срезов занимало почти столько же времени, сколько и ветка со срезами. "
                "Поэтому я объединил до четырёх этапов в блок. Для последнего этапа запускал контроль с тех же весов "
                "и на тех же батчах. При смене режима сравнивал сразу. Контроль показывает вклад последнего этапа. "
                "Потерю за весь прогон считаю относительно плотной модели.")

    def gaps(key, factor, places):
        return ", ".join(f"{r[key] * factor:+.{places}f}".replace(".", ",").replace("-", "−")
                         for r in block["terminal_pairs"])

    removed = f"{block['net_removed']:,}".replace(",", " ")
    result = (f"За цикл {block['cycle']} убрал ещё **{removed} весов**. Число этапов в этом цикле — "
              f"{block['trajectories']}. На последнем этапе сделал {block['terminal_cuts']} срезов. "
              f"Разница с контролем на трёх проверках по top-1 составила {gaps('top1_gap', 100, 2)} п.п., "
              f"по CE — {gaps('ce_gap', 1, 5)}.")
    report = (f"\\newpage\n\n# Сколько сжатия даёт запас по точности\n\n{detail}\n\n{table}\n\n{protocol}\n\n{result}"
              "\n\n![](figures/calendar-rate.png){width=76%}\n\n"
              "Для каждой синей точки беру четыре принятых цикла и всё время между их началом и концом, включая простои.")
    slides = (f"## Какой порог top-1 прошла каждая модель\n\n{table}\n\n"
              "Учитывал худший из трёх замеров. Контроль без срезов запускал при смене режима "
              "и в конце блока из 1–4 этапов.")
    return report, slides


def build(date, author):
    make_figures()
    data = pd.read_csv(DATA / "trajectory.csv")
    dense = data[data.series == "dense"].iloc[0]
    last = data[data.series == "accepted"].iloc[-1]
    fields = {"date": date, "author": author, "compression": ru(last.compression, 2),
              "dense": ru(100 * dense.top1, 2), "top1": ru(100 * last.top1, 2),
              "difference": ru(100 * (dense.top1 - last.top1), 2), "zeros": ru(100 * (1 - 1 / last.compression), 2),
              "live": f"{int(last.live):,}".replace(",", " "), "live_millions": ru(last.live / 1e6, 2)}
    fields["closing"] = ("В следующем прогоне сравниваю срез и контроль от одной модели. Смотрю на три замера "
                         "качества подряд и на число принятых весов за календарный час по нескольким циклам.")
    fields.update(validation="", validation_slide="", diagnostic_report="", diagnostic_slides="", quality_report="", quality_slide="")
    window, report, slides = {}, [], []
    final_window = DATA / "defense_window.json"
    if final_window.exists():
        window = json.loads(final_window.read_bytes())
        if int(last.cycle) != window["last_cycle"] or int(last.live) != window["live_weights"]:
            raise ValueError("The reported measurement belongs to a different checkpoint")
        count = f"{window['net_removed']:,}".replace(",", " ")
        if tiers := window.get("quality_tiers"):
            fields["quality_report"], fields["quality_slide"] = quality_summary(tiers, window["final_block"])
        official = window.get("official_validation")
        opening = "К концу прогона" if official else "На дату отчёта"
        ending = (f"В итоговую таблицу вошёл цикл {window['last_cycle']}." if official
                  else f"Последний принятый цикл — {window['last_cycle']}. Прунинг продолжается.")
        fields["closing"] = (f"{opening} принял ещё {count} новых нулей за {ru(window['hours'], 1)} ч. "
                             f"Средний темп за это время — {ru(window['per_hour']/1e6, 3)} млн весов в час. {ending}")
        if sustained := window.get("sustained"):
            if sustained["qualified_windows"] >= 2:
                fields["closing"] += " Темп для цели 20× выдержался в двух непересекающихся окнах по четыре цикла."
            elif sustained["phase"] == "production_below_target" and (milestone := sustained["feasible_milestone"]):
                fields["closing"] += f" После двух медленных окон расчётный ориентир на оставшееся время составил {milestone}×."
        if official:
            top1, top5 = ru(100 * official["top1"], 2), ru(100 * official["top5"], 2)
            fields["validation"] = (f"Последнюю принятую модель отдельно проверил на официальных 50 000 "
                                    f"изображений ImageNet. Top-1 составил **{top1}%**, top-5 — **{top5}%**.")
            fields["validation_slide"] = f"ImageNet validation, 50 000 изображений · **{top1}% top-1**."
    if (DATA / "gradient-signs.csv").is_file():
        sign = pd.read_csv(DATA / "gradient-signs.csv")
        sign = sign[(sign.decade == "all") & (sign.cohort == "opening_victims")].copy()
        sign["reference"] = pd.to_numeric(sign.reference, errors="coerce")
        sign["other"] = pd.to_numeric(sign.other, errors="coerce")
        sign = sign.dropna(subset=["reference", "other"])
        sign = sign[sign.reference == sign.reference.max()]
        prefix = sign[sign.other == sign.other.min()]
        n = f"{int(sign.reference.iloc[0]):,}".replace(",", " ")
        sign_text = (f"На фиксированном C386 сравнил знак градиентного критерия после ⅛, ¼ и ½ прохода "
                     f"с проходом по всем {n} обучающим изображениям.")
        if resolved := prefix.resolved.sum():
            rate = ru(100 * prefix.resolved_opposite.sum() / resolved, 2)
            sign_text += f" Среди весов первого среза с $|wdw|$ выше порога знак после ⅛ разошёлся в **{rate}%** случаев."
        overlap = pd.read_csv(DATA / "gradient-cut-overlap.csv").sort_values("images")
        first = overlap.iloc[0]
        if first.reference_selected:
            rate = ru(100 * first.overlap / first.reference_selected, 1)
            sign_text += f" При тех же ограничениях на срез после ⅛ совпало {rate}% весов из отбора по полному проходу."
        report.extend([sign_text, "![](figures/gradient-signs.png){width=80%}"])
        slides.append(f"## Когда меняется знак\n\n![](figures/gradient-signs.png){{width=64%}}\n\n"
                      f"Сравнил доли прохода с градиентом по всем {n} обучающим изображениям.")
    if (DATA / "event-linearity.csv").is_file():
        events = pd.read_csv(DATA / "event-linearity.csv")
        n = len(events[["step", "event", "panel"]].drop_duplicates())
        holdout = events[(events.panel == "holdout_panel") & (events.alpha == 1)]
        error = ru((holdout.actual - holdout.predicted).abs().median(), 6)
        floor = ru(events.repeat_abs_max.max(), 6)
        event_text = (f"На трёх шагах получил {n} кривых для обнуления, компенсации, возврата весов и первого шага AdamW. "
                      "Интервалы на графике показывают 1,96 парной стандартной ошибки. "
                      f"При полной амплитуде медианная абсолютная ошибка прогноза на holdout составила {error} CE. "
                      f"На повторе без изменения весов максимальное отклонение на одном изображении составило {floor} CE.")
        report.extend([event_text, "![](figures/event-linearity.png){width=80%}"])
        slides.append("## Что происходит сразу после возврата\n\n![](figures/event-linearity.png){width=67%}\n\n"
                      "Сравнил фактическую CE и прогноз для возврата веса и первого шага AdamW.")
    if (DATA / "return-ablation.csv").is_file():
        returns = pd.read_csv(DATA / "return-ablation.csv")
        n = returns.groupby(["return_step", "restore_fraction", "step_divisor"]).ngroups
        if report:
            report.append("\\newpage\n\n## Возврат весов и шаг AdamW")
        if (DATA / "live-gradient-window.csv").is_file():
            live = pd.read_csv(DATA / "live-gradient-window.csv").groupby("step")[["resolved", "resolved_opposite"]].sum()
            disagreement = (100 * live.resolved_opposite / live.resolved).dropna()
            rates = " и ".join(ru(value, 1) + "%" for value in disagreement)
            if rates:
                report.append(f"В середине и конце пересчитал градиент на фиксированных весах по тем же 64 батчам. "
                              f"Знак разошёлся с градиентом дообучаемой модели у {rates} весов выше порога.")
        return_text = (f"Проверил {n} комбинаций шага возврата и режима. Обычный возврат, меньший начальный вес "
                       "и два делителя шага сравнил после одних и тех же 64 обновлений.")
        training = returns[(returns.panel == "train_panel") & ((returns.restore_fraction != .5) | (returns.step_divisor != 1))]
        if not training.empty and (training.delta_vs_baseline.abs() <= 1.96 * training.paired_se).all():
            return_text += " На обучающих панелях все интервалы изменения CE включали ноль."
        report.extend([return_text, "![](figures/return-ablation.png){width=84%}"])
    if (DATA / "c393_lr_comparison.csv").is_file():
        runs = pd.read_csv(DATA / "c393_lr_comparison.csv").set_index("offset")
        steps = [3000, 3250, 3500]
        candidate = runs[runs.series == "moving_low"].loc[steps]
        reference = runs[runs.series == "control_low"].loc[steps]
        original_top1 = ru(100 * runs[runs.series == "moving_early"].loc[3500, "top1"], 2)
        scores = ", ".join(ru(100 * value, 2) + "%" for value in candidate.top1)
        gaps = ", ".join(f"{gap:+.5f}".replace(".", ",") for gap in candidate.cross_entropy - reference.cross_entropy)
        if report:
            report.append("\\newpage")
        report.extend(["## Что изменилось при меньшем LR",
                       ("От C392 повторил 15 срезов с тем же лимитом 42 240 весов за срез. "
                        "Скорость 7,5 × 10⁻⁶ включил с первого шага. "
                        f"К шагу +3 500 исходный режим дал {original_top1}% top-1. "
                        f"Ветка с меньшим LR дала **{scores}** на трёх последних замерах."),
                       (f"Разница CE с контролем на тех же шагах — **{gaps}**. "
                        "В контрольной ветке использовал такой же LR и сохранял исходную маску. "
                        "После возвратов в C393 осталось 443 520 новых нулей."),
                       "![](figures/c393_lr_comparison.png){width=92%}"])
        slides.append("## Как прошёл C393\n\n![](figures/c393_lr_comparison.png){width=80%}\n\n"
                      f"С меньшим LR top-1 на трёх последних замерах составил {scores}. После возвратов убрал 443 520 весов.")
    if (DATA / "holdout-repeatability.csv").is_file():
        repeats = pd.read_csv(DATA / "holdout-repeatability.csv")
        candidate = repeats[repeats.checkpoint == "candidate"]
        compiled = candidate[candidate.protocol == "Компилированный BF16"]
        eager = candidate[candidate.protocol == "BF16 без компиляции"]
        compiled_scores = " и ".join(ru(value / 100, 2) + "%" for value in compiled.correct_of_10000)
        eager_score = ru(eager.correct_of_10000.iloc[0] / 100, 2)
        if report:
            report.append("\\newpage")
        report.extend(["## Почему перепроверил holdout",
                       (f"Дважды оценил один сохранённый C395 на тех же 10 000 изображениях. С компиляцией "
                        f"получил {compiled_scores} top-1. Без компиляции оба раза вышло {eager_score}%, и логиты совпали. "
                        "Для новых зачётных замеров настроил BF16 без компиляции на обеих ветках."),
                       "![](figures/holdout-repeatability.png){width=96%}"])
    if report:
        labels = {"gradient-comparison": "сравнение градиентов", "event-linearity": "проверка линейности",
                  "return-ablation": "сравнение режимов возврата", "low-lr-recovery": "сравнение скоростей в C393",
                  "holdout-repeatability": "повторные замеры holdout"}
        durations = [f"{labels[name]} — {ru(data['seconds'] / 60, 1)} мин" for name, data in
                     window.get("diagnostics", {}).items()]
        if durations:
            report.append("На 5070 Ti " + ", ".join(durations) + ".")
        fields["diagnostic_report"] = "\n\\newpage\n\n# Что проверил после C386\n\n" + "\n\n".join(report)
        fields["diagnostic_slides"] = "\n\n".join(slides)
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        for name in ("report", "slides"):
            source = (BASE / f"{name}.md").read_text()
            source = re.sub(r"\{\{(\w+)\}\}", lambda match: fields[match[1]], source)
            path = work / f"{name}.md"
            path.write_text(source)
            common = ["pandoc", str(path), "--resource-path", str(BASE),
                      "--metadata", "title-meta=Прунинг MobileNetV5 на ImageNet",
                      "--metadata", f"author-meta={author}"]
            options = ["--pdf-engine=lualatex", "-V", "mainfont=DejaVu Serif", "-V", "sansfont=DejaVu Sans",
                       "-V", "monofont=DejaVu Sans Mono"]
            if name == "report":
                options += ["-V", "papersize=a4", "-V", "geometry:margin=22mm", "-V", "fontsize=11pt",
                            "-V", "linestretch=1.09", "--include-in-header", str(BASE / "report-header.tex")]
            else:
                options += ["-t", "beamer", "--slide-level=2", "-V", "aspectratio=169", "-V", "classoption=usepdftitle=false",
                            "--include-in-header", str(BASE / "slides-header.tex")]
                # The PowerPoint writer gives a paragraph after a figure or table its own slide.
                # Native captions keep the explanation editable on the same slide.
                captions = re.sub(r"^!\[\]\(([^)]+)\)(\{[^}]+\})\n\n([^\n]+)", r"![\3](\1)\2", source, flags=re.MULTILINE)
                captions = re.sub(r"^(\|[^\n]+\|)\n\n([^\n]+)", r"\1\n\nTable: \2", captions, flags=re.MULTILINE)
                path.write_text(captions)
                subprocess.run([*common, "--slide-level=2", "-o", str(work / "slides.pptx")], check=True)
                path.write_text(source)
            subprocess.run([*common, *options, "-o", str(work / f"{name}.pdf")], check=True)
        for name in ("report.pdf", "slides.pdf", "slides.pptx"):
            shutil.copyfile(work / name, BASE / name)


if __name__ == "__main__":
    # Copies made by the historical publisher contain only the original templates.
    defense = BASE / "defense"
    if len(sys.argv) == 1 and (defense / "render.py").is_file():
        for entry in ("plots.py", "explorer.py", "render.py"):
            subprocess.run([sys.executable, defense / entry], check=True)
        raise SystemExit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="4 декабря 2026 года")
    parser.add_argument("--author", default="Закиров Тимур")
    args = parser.parse_args()
    build(args.date, args.author)
