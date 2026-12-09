"""Build the report, slides and editable PowerPoint from the same public tables."""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from figures import BASE, DATA, ru
from figures import main as make_figures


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
    fields.update(validation="", validation_slide="", diagnostic_report="", diagnostic_slides="")
    final_window = DATA / "defense_window.json"
    if final_window.exists():
        window = json.loads(final_window.read_bytes())
        if int(last.cycle) != window["last_cycle"] or int(last.live) != window["live_weights"]:
            raise ValueError("The final measurement belongs to a different checkpoint")
        count = f"{window['net_removed']:,}".replace(",", " ")
        fields["closing"] = (f"К концу прогона принял ещё {count} новых нулей за {ru(window['hours'], 1)} ч. "
                             f"Средний темп за это время — {ru(window['per_hour']/1e6, 3)} млн весов в час. "
                             f"В итоговую таблицу вошёл цикл {window['last_cycle']}.")
        if official := window.get("official_validation"):
            top1, top5 = ru(100 * official["top1"], 2), ru(100 * official["top5"], 2)
            fields["validation"] = (f"Последнюю принятую модель отдельно проверил на официальных 50 000 "
                                    f"изображений ImageNet. Top-1 составил **{top1}%**, top-5 — **{top5}%**.")
            fields["validation_slide"] = f"ImageNet validation, 50 000 изображений · **{top1}% top-1**."
    if (DATA / "gradient-signs.csv").is_file() and (DATA / "event-linearity.csv").is_file():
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
            sign_text += (f" Среди весов первого среза и значений выше порога знак после ⅛ разошёлся "
                          f"в **{rate}%** случаев.")
        event_text = ("На трёх шагах сравнил прогноз с изменением CE при обнулении, компенсации и возврате весов. "
                      "Шаг AdamW проверил отдельно, фиксируя обновление уже активных весов.")
        rate = ""
        if (DATA / "return-ablation.csv").is_file():
            rate = "\n\n![](figures/return-ablation.png){width=84%}\n\nСравнил обычный возврат, меньший начальный вес и два делителя шага на одних и тех же 64 обновлениях."
        fields["diagnostic_report"] = (f"\n\\newpage\n\n# Что проверил после C386\n\n{sign_text}\n\n"
                                       f"![](figures/gradient-signs.png){{width=84%}}\n\n{event_text}\n\n"
                                       f"![](figures/event-linearity.png){{width=84%}}{rate}")
        fields["diagnostic_slides"] = (f"## Когда меняется знак\n\n![](figures/gradient-signs.png){{width=64%}}\n\n"
                                      f"Сравнил доли прохода с градиентом по всем {n} обучающим изображениям.\n\n"
                                      "## Что происходит сразу после возврата\n\n"
                                      "![](figures/event-linearity.png){width=67%}\n\n"
                                      "Сравнил фактическую CE и прогноз для возврата веса и первого шага AdamW.")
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
                # The PowerPoint writer puts a paragraph after a picture on a new slide.
                # Native figure captions keep the explanation editable next to its plot.
                captions = re.sub(r"^!\[\]\(([^)]+)\)(\{[^}]+\})\n\n([^\n]+)", r"![\3](\1)\2", source, flags=re.MULTILINE)
                path.write_text(captions)
                subprocess.run([*common, "--slide-level=2", "-o", str(work / "slides.pptx")], check=True)
                path.write_text(source)
            subprocess.run([*common, *options, "-o", str(work / f"{name}.pdf")], check=True)
        for name in ("report.pdf", "slides.pdf", "slides.pptx"):
            shutil.copyfile(work / name, BASE / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="4 декабря 2026 года")
    parser.add_argument("--author", default="Закиров Тимур")
    args = parser.parse_args()
    build(args.date, args.author)
