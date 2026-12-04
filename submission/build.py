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
    final_window = DATA / "defense_window.json"
    if final_window.exists():
        window = json.loads(final_window.read_bytes())
        if int(last.cycle) != window["last_cycle"] or int(last.live) != window["live_weights"]:
            raise ValueError("The final measurement belongs to a different checkpoint")
        count = f"{window['net_removed']:,}".replace(",", " ")
        fields["closing"] = (f"К концу прогона принял ещё {count} новых нулей за {ru(window['hours'], 1)} ч. "
                             f"Средний темп за это время — {ru(window['per_hour']/1e6, 3)} млн весов в час. "
                             f"В итоговую таблицу вошёл цикл {window['last_cycle']}.")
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
                path.write_text(f"**{author} · ИТМО · Эффективные нейросети**\n\n" + source)
            else:
                options += ["-t", "beamer", "--slide-level=2", "-V", "aspectratio=169",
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
    parser.add_argument("--author", default="ZeusThunderer")
    args = parser.parse_args()
    build(args.date, args.author)
