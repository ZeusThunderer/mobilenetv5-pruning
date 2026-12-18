"""Typeset the Russian report and one editable deck from their Markdown sources."""

import argparse
import base64
import html
import io
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from identity import (
    BLUE,
    BRAND,
    GREY,
    HAIRLINE,
    INK,
    MONO_PATH,
    ORANGE,
    PAPER,
    SANS,
    SANS_PATH,
)
from lxml import etree
from PIL import ImageFont
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
URL = "https://github.com/ZeusThunderer/mobilenetv5-pruning"
AUTHOR = "Закиров Тимур"
WHITE = "FFFFFF"


def font_css():
    # Chromium subsets the two local faces when printing. No font files travel with the sources.
    return "".join(
        f"@font-face{{font-family:{family};src:url(data:font/otf;base64,"
        f"{base64.b64encode(path.read_bytes()).decode()})}}"
        for family, path in [("Hub", SANS_PATH), ("HubMono", MONO_PATH)]
    )


def field(page, width, height, x, y, radius):
    page.goto((BRAND / "field.html").as_uri())
    return page.evaluate("args => draw(...args)", [width, height, x, y, radius])


def markup(body, css, title):
    body = body.replace('src="defense/', f'src="{BASE.as_uri()}/defense/')
    body = body.replace('src="figures/', f'src="{BASE.as_uri()}/figures/')
    return (
        f'<!doctype html><html lang="ru"><meta charset="utf-8"><title>{title}</title>'
        f"<style>{font_css()}{css}</style><body>{body}</body></html>"
    )


def export(page, doc, name, size, selector):
    page.set_content(doc, wait_until="load")
    page.emulate_media(media="print")
    page.evaluate("Promise.all(Array.from(document.fonts, face => face.load()))")
    page.evaluate("document.fonts.ready")
    if not page.evaluate("[...document.fonts].every(font => font.status === 'loaded')"):
        raise ValueError(f"{name} font loading failed")
    bad = page.evaluate(
        "Array.from(document.images).filter(i=>!i.naturalWidth).map(i=>i.src)"
    )
    if bad:
        raise ValueError(f"Image load error {bad}")
    if name in ("report", "questions"):
        stats = page.evaluate("""() => [...document.querySelectorAll('main')].map(e=>{
          const area=e.parentElement, limit=area.querySelector('footer').getBoundingClientRect().top-18;
          const frac=()=> (e.getBoundingClientRect().bottom-e.getBoundingClientRect().top)
                     /(limit-e.getBoundingClientRect().top);
          for(let s=16.5;frac()>.997 && s>=14.25;s-=.25)e.style.fontSize=s+'px';
          for(let s=17;frac()<.923 && s<=18.5;s+=.25) {
            const previous=e.style.fontSize;
            e.style.fontSize=s+'px';
            if (frac()>1) { e.style.fontSize=previous; break; }
          }
          if(frac()<.85) e.classList.add('relax');
          if(frac()>1) e.classList.remove('relax');
          return [area.id,Math.ceil(frac()*100),parseFloat(getComputedStyle(e).fontSize)]
        })""")
        print("Page occupancy in %", [x[1] for x in stats])
        if any(x[1] > 100 for x in stats):
            raise ValueError([x for x in stats if x[1] > 100])
    overflow = page.evaluate(
        """sel=>[...document.querySelectorAll(sel)].flatMap((e,i)=>{
       const bounds=e.getBoundingClientRect();
       return [...e.querySelectorAll('table,math,img,span.text,h1,p,td,a')].filter(k=>{
         const b=k.getBoundingClientRect();
         return b.left<bounds.left-1 || b.right>bounds.right+1 || b.bottom>bounds.bottom+1 ||
         (k.matches('.text') && k.scrollWidth>k.clientWidth+1)
       }).map(k=>[i+1,k.textContent.slice(0,40)])
    })""",
        selector,
    )
    if overflow:
        raise ValueError(f"{name} overflow {overflow}")
    print(name, page.locator(selector).count(), "pages")
    path = BASE / f"{name}.pdf"
    page.pdf(
        path=path,
        print_background=True,
        prefer_css_page_size=True,
        tagged=True,
        outline=True,
        width=size[0],
        height=size[1],
        margin={k: "0" for k in ("top", "bottom", "left", "right")},
    )


def report(page, name="report"):
    source = (HERE / f"{name}.md").read_text().replace("](../figures/", "](figures/")
    source = re.sub(r"(?<=\d) (?=\d{3}\b)", "\u202f", source)
    source = re.sub(r"(?<=\d) (?=(?:тыс|млн|п\.п\.|час|шаг|вес|ГБ))", "\u00a0", source)
    fragments = source.strip().split("\n---\n")
    md = '\n\n<div class="divider"></div>\n\n'.join(fragments)
    result = subprocess.run(
        [
            "pandoc",
            "-f",
            "markdown+tex_math_dollars+pipe_tables-smart-implicit_figures",
            "-t",
            "html5",
            "--mathml",
            "--wrap=none",
        ],
        input=md,
        text=True,
        capture_output=True,
        check=True,
    )
    if result.stderr:
        raise ValueError(result.stderr)
    chunks = result.stdout.split('<div class="divider">')
    if len(chunks) != len(fragments):
        raise ValueError("Page count mismatch")
    chunks = [s.removeprefix("\n</div>").strip() for s in chunks]
    chunks = [re.sub(r"^\s*</div>", "", s) for s in chunks]
    sections = []
    chapters = {}
    figure_number = table_number = 0
    is_report = name == "report"
    count = len(chunks) + (2 if is_report else 0)

    def layout(i, part, body):
        return f"""<section id="p{i}"><header>
          <img src="defense/brand/ai-talent-hub.svg" alt="AI Talent Hub">
          <b>{part}</b><span>MobileNetV5-300M / ImageNet</span></header>
          <main>{body}</main><footer>
          <span><img src="defense/brand/itmo.svg" alt="ИТМО">{AUTHOR}</span>
          <strong>{i:02} / {count}</strong></footer></section>"""

    def table(match):
        nonlocal table_number
        table_number += 1
        return f"<caption><span>Таблица {table_number}.</span> {match[1]}</caption>"

    def figure(match):
        nonlocal figure_number
        figure_number += 1
        src, desc = match.groups()
        return (
            f'<figure><img src="{src}" alt="{desc}"><figcaption>'
            f"<span>Рисунок {figure_number}.</span> {desc}</figcaption></figure>"
        )

    for i, chunk in enumerate(chunks, 3 if is_report else 1):
        m = re.search(r"<h1[^>]*>(.*?) / (.*?)</h1>", chunk)
        if not m:
            raise ValueError(chunk[:180])
        part, title = m.groups()
        chapters.setdefault(part, i)
        content = chunk.replace(m[0], f"<h1>{title}</h1>")
        content = re.sub(
            r'<p><img src="([^"]+)" alt="([^"]*)"\s*/?></p>', figure, content
        )
        content = re.sub(r"<caption>(.*?)</caption>", table, content)
        content = re.sub(
            r"<strong>([a-f0-9]{64})</strong>",
            r'<strong class="digest">\1</strong>',
            content,
        )
        sections.append(layout(i, part, content))
    cover = ""
    if is_report:
        if table_number != 12 or figure_number != 30:
            raise ValueError(
                f"Check captions for {table_number} tables and {figure_number} figures"
            )
        toc = "<h1>Содержание</h1><nav>"
        for chapter, page_number in chapters.items():
            kind = "appendix" if chapter.startswith("Приложение") else "chapter"
            toc += f'<a class="{kind}" href="#p{page_number}">{chapter}<span>{page_number}</span></a>'
        toc += (
            "</nav><p>В основном тексте я разбираю путь от первых срезов до выбора модели. "
            "В приложениях собраны дополнительные измерения, расчёт времени и данные "
            "для воспроизведения результатов.</p>"
        )
        sections.insert(0, layout(2, "Оглавление", toc))
        cover = (
            (HERE / "cover.html")
            .read_text()
            .replace("@@FIELD@@", field(page, 752, 548, 596, 397, 240))
        )
    doc = markup(
        cover + "".join(sections),
        (HERE / "report.css").read_text(),
        "Закиров Тимур · Прунинг MobileNetV5 на ImageNet"
        if is_report
        else "Вопросы к защите",
    )
    export(page, doc, name, ("210mm", "297mm"), "section")


def rgb(code):
    return RGBColor.from_string(code)


def theme(prs):
    """Match PowerPoint's color picker and the default fonts to the visible slides."""
    part = prs.slide_master.part.part_related_by(RT.THEME)
    tree = parse_xml(part.blob)
    tree.set("name", "ИТМО · AI Talent Hub")
    palette = tree.find(".//" + qn("a:clrScheme"))
    palette.set("name", "AI Talent Hub")
    for key, color in {
        "dk1": INK,
        "lt1": WHITE,
        "dk2": GREY,
        "lt2": PAPER,
        "accent1": ORANGE,
        "accent2": BLUE,
        "accent3": "008074",
        "accent4": "FFAC87",
        "accent5": "85858F",
        "accent6": HAIRLINE,
        "hlink": BLUE,
        "folHlink": "AE3305",
    }.items():
        element = palette.find(qn("a:" + key))
        element.clear()
        etree.SubElement(element, qn("a:srgbClr"), val=color)
    fonts = tree.find(".//" + qn("a:fontScheme"))
    fonts.set("name", "AI Talent Hub")
    for kind in ("majorFont", "minorFont"):
        fonts.find(qn("a:" + kind)).find(qn("a:latin")).set("typeface", SANS)
    part.blob = etree.tostring(
        tree, encoding="UTF-8", xml_declaration=True, standalone=True
    )


def wrap_lines(font, text, width, tracking):
    """Balance each editable block once so PDF and Office break at the same words."""
    text = " ".join(text.split())
    text = (
        text.replace(" —", "\u00a0—")
        .replace("w · g", "w\u00a0·\u00a0g")
        .replace("ΔL ≈ −w", "ΔL\u00a0≈\u00a0−w")
    )
    text = re.sub(r"(?<=\d) (?=\d{3}\b|тыс|млн|минут|час|п\.п\.|CE\b)", "\u00a0", text)
    words = text.split(" ")
    # Prefer the fewest lines, then shorter ragged edges and no dangling prepositions.
    best = [(0, 0, [])]
    for end in range(1, len(words) + 1):
        choices = []
        for start in range(end - 1, -1, -1):
            line = " ".join(words[start:end]).replace("\u00a0", " ")
            length = font.getlength(line) / 4 + len(line) * tracking
            if length > width:
                break
            count, cost, lines = best[start]
            orphan = re.search(
                r"(?:^| )(?:[а-яё]|на|из|за|до|со|по|при)$", line, re.IGNORECASE
            )
            bad_break = bool(orphan or line.startswith("— "))
            penalty = (width - length) ** 2 + bad_break * width**2
            choices.append((count + 1, cost + penalty, [*lines, line]))
        if not choices:
            raise ValueError(f"Unbreakable text is too wide: {text}")
        best.append(min(choices))
    return best[-1][2]


def text_frame(
    frame, lines, size, height, color, *, bold=False, face=SANS, align="left"
):
    """Use the same explicit line breaks for native PowerPoint text and the PDF."""
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = False
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.auto_size = MSO_AUTO_SIZE.NONE
    for i, line in enumerate(lines):
        p = frame.paragraphs[0] if not i else frame.add_paragraph()
        p.space_after = p.space_before = Pt(0)
        p.line_spacing = Pt(height)
        p.alignment = {
            "center": PP_ALIGN.CENTER,
            "right": PP_ALIGN.RIGHT,
            "left": PP_ALIGN.LEFT,
        }[align]
        run = p.add_run()
        run.text = line
        run.font.name = face
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
        run.font.underline = False
        run._r.get_or_add_rPr().set("lang", "ru-RU")


class Slide:
    def __init__(self, deck, template):
        self.ppt = deck.slides.add_slide(deck.slide_layouts[6])
        # Only the blank ITMO backgrounds are reused. Start each deck with clean
        # slides and notes so the reference talk's content never enters the file.
        bg = BRAND / "itmo" / (template + ".jpg")
        _, rid = self.ppt.part.get_or_add_image_part(str(bg))
        props = self.ppt._element.cSld.get_or_add_bgPr()
        fill = etree.Element(qn("a:blipFill"))
        etree.SubElement(fill, qn("a:blip"), {qn("r:embed"): rid})
        etree.SubElement(etree.SubElement(fill, qn("a:stretch")), qn("a:fillRect"))
        props.replace(props.find(qn("a:noFill")), fill)
        self.dom = [
            f'<section><img class="background" alt="" src="{bg.relative_to(BASE)}">'
        ]

    def label(
        self,
        x,
        y,
        w,
        text,
        size,
        color=INK,
        *,
        bold=False,
        align="left",
        limit=1,
        leading=1.18,
        link=None,
        math=False,
    ):
        font = ImageFont.truetype(str(SANS_PATH), round(size * 4))
        lines = [
            line
            for part in text.split("|")
            for line in wrap_lines(font, part, w * (0.92 if bold else 0.966), 0)
        ]
        if len(lines) > limit:
            raise ValueError(f"{len(lines)} lines in {w}pt: {lines}")
        lh = size * leading
        box = self.ppt.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(lh * len(lines) + 4))
        text_frame(
            box.text_frame,
            lines,
            size,
            lh,
            color,
            bold=bold,
            face="Cambria Math" if math else SANS,
            align=align,
        )
        value = "<br>".join(map(html.escape, lines))
        if link:
            box.click_action.hyperlink.address = link
            value = f'<a href="{link}">{value}</a>'
        family = "DejaVu Sans" if math else "Hub"
        self.dom.append(
            f'<span class="text" style="left:{x}pt;top:{y}pt;width:{w}pt;color:#{color};'
            f"font-family:{family},sans-serif;text-align:{align};font-weight:{700 if bold else 400};"
            f'font-size:{size}pt;line-height:{lh}pt">{value}</span>'
        )
        return y + lh * len(lines)

    def plot(self, y, width, height, name, alt, center=360):
        from slide_charts import chart

        data = chart(name, width, height)
        x = center - width / 2
        obj = self.ppt.shapes.add_picture(
            io.BytesIO(data), Pt(x), Pt(y), Pt(width), Pt(height)
        )
        obj._element.nvPicPr.cNvPr.set("descr", alt)
        self.dom.append(
            f'<img style="left:{x}pt;top:{y}pt;width:{width}pt;height:{height}pt" '
            f'alt="{html.escape(alt)}" src="data:image/png;base64,{base64.b64encode(data).decode()}">'
        )

    def frame(self, title, index):
        self.label(43, 26, 537, title, 27, WHITE, bold=True)
        self.label(685, 380, 28, str(index), 15, WHITE, align="right")

    def points(self, y, text, size=15, gap=4, indent=0):
        """Layout a short list with hanging numbers, matching the undergraduate slides."""
        for line in text.splitlines():
            x = 56 + indent
            number = re.match(r"^(\d+\.) (.*)", line)
            if number:
                self.label(x, y, 22, number[1], size)
                x += 24
                line = number[2]
            right = 618 if y < 115 else 666
            y = self.label(x, y, right - x, line, size, limit=3) + gap
        return y - gap

    def document(self, notes):
        if notes:
            self.ppt.notes_slide.notes_text_frame.text = notes
        return "".join(self.dom) + "</section>"

    def table(self, x, y, widths, data, size, row_h, *, emphasize_last=False):
        rows = [line.split(" | ") for line in data.splitlines()]
        table = self.ppt.shapes.add_table(
            len(rows), len(widths), Pt(x), Pt(y), Pt(sum(widths)), Pt(row_h * len(rows))
        ).table
        table.first_row = table.horz_banding = False
        for col, w in zip(table.columns, widths, strict=True):
            col.width = Pt(w)
        self.dom.append(
            f'<table style="left:{x}pt;top:{y}pt;width:{sum(widths)}pt;font-size:{size}pt">'
        )
        for i, row in enumerate(rows):
            table.rows[i].height = Pt(row_h)
            bold = not i or (emphasize_last and i == len(rows) - 1)
            fill = "F0F1F7" if not i else WHITE
            self.dom.append(
                f'<tr style="height:{row_h}pt;background:#{fill};font-weight:{700 if bold else 400}">'
            )
            for j, (v, w) in enumerate(zip(row, widths, strict=True)):
                cell = table.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(fill)
                align = "right" if j else "left"
                text_frame(
                    cell.text_frame, [v], size, size * 1.16, INK, bold=bold, align=align
                )
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = cell.margin_right = Pt(6)
                cell.margin_top = cell.margin_bottom = 0
                props = cell._tc.get_or_add_tcPr()
                for edge in ("L", "R", "T", "B"):
                    line = etree.Element(qn("a:ln" + edge), w="9525")
                    props.insert(0, line)
                    if edge == "B":
                        etree.SubElement(
                            etree.SubElement(line, qn("a:solidFill")),
                            qn("a:srgbClr"),
                            val=HAIRLINE,
                        )
                    else:
                        etree.SubElement(line, qn("a:noFill"))
                self.dom.append(
                    f'<td style="width:{w}pt;text-align:{align}">{html.escape(v)}</td>'
                )
            self.dom.append("</tr>")
        self.dom.append("</table>")
        return y + len(rows) * row_h


def cover(s, title, body):
    course, author, supervisor, city = body
    s.label(36, 27, 648, course, 13, WHITE, align="center")
    s.label(78, 159, 564, title, 23, WHITE, bold=True, align="center", limit=3)
    s.label(90, 297, 540, author, 14, WHITE, align="center")
    s.label(90, 332, 540, supervisor, 14, WHITE, align="center")
    s.label(180, 378, 360, city, 11, WHITE, align="center")


def example(s, body):
    # The five inputs and four outputs are the same in both drawings.
    frame = s.ppt.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Pt(36), Pt(74), Pt(363), Pt(302)
    )
    frame.adjustments[0] = 24 / 302
    frame.fill.solid()
    frame.fill.fore_color.rgb = rgb(WHITE)
    frame.line.fill.background()
    frame.shadow.inherit = False
    s.dom.append(
        '<div style="left:36pt;top:74pt;width:363pt;height:302pt;background:white;border-radius:24pt"></div>'
    )
    for x, label, count in [(131, "До прунинга", 20), (304, "После прунинга", 5)]:
        s.label(x - 82, 108, 164, label, 15, bold=True, align="center")
        s.label(x - 82, 317, 164, f"{count} весов", 15, align="center")
        inputs = [(x - 54, 153 + 34 * j) for j in range(5)]
        outputs = [(x + 54, 170 + 34 * j) for j in range(4)]
        edges = (
            [(i, j) for i in range(5) for j in range(4)]
            if count == 20
            else [(0, 0), (1, 2), (2, 1), (3, 3), (4, 2)]
        )
        drawing = [
            '<svg viewBox="0 0 720 405" style="position:absolute;width:720pt;height:405pt;left:0;top:0">'
        ]
        for i, j in edges:
            x1, y1 = inputs[i]
            x2, y2 = outputs[j]
            line = s.ppt.shapes.add_connector(
                MSO_CONNECTOR.STRAIGHT, Pt(x1), Pt(y1), Pt(x2), Pt(y2)
            )
            line.line.color.rgb = rgb("707381")
            line.line.width = Pt(1.1)
            line.shadow.inherit = False
            drawing.append(
                f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#707381" stroke-width="1.1"/>'
            )
        for points, color in [(inputs, BLUE), (outputs, ORANGE)]:
            for cx, cy in points:
                dot = s.ppt.shapes.add_shape(
                    MSO_SHAPE.OVAL, Pt(cx - 7), Pt(cy - 7), Pt(14), Pt(14)
                )
                dot.fill.solid()
                dot.fill.fore_color.rgb = rgb(color)
                dot.line.fill.background()
                dot.shadow.inherit = False
                drawing.append(f'<circle cx="{cx}" cy="{cy}" r="7" fill="#{color}"/>')
        s.dom.append("".join(drawing) + "</svg>")
    y = 98
    for section in body[:-1]:
        if section.startswith("**"):
            key, section = section.split("\n")
            y = s.label(439, y, 190, key.strip("*"), 14, bold=True) + 4
        y = s.label(439, y, 235, section, 14, limit=5) + 16
    if y - 16 > 367:
        raise ValueError("Check example body")
    s.label(36, 383, 363, body[-1], 11, WHITE, align="center")


def outline(s, body):
    y = 100
    for block in body:
        heading, details = block.split("\n", 1)
        y = s.label(56, y, 562, heading.strip("*"), 16, bold=True) + 6
        numbered = re.match(r"^\*\*\d\.", heading)
        y = s.points(y, details, size=15.5, gap=4, indent=21 if numbered else 0) + 17
    if y - 17 > 366:
        raise ValueError(f"Check outline {heading}: {y - 17}")


def method(s, body):
    key, introduction, first, explanation, second, interpretation = body
    s.label(56, 99, 560, key.strip("*"), 16, bold=True)
    s.label(56, 127, 607, introduction, 15.5, limit=2)
    s.label(55, 168, 610, first, 19, align="center", math=True)
    s.label(56, 205, 610, explanation, 15.5, limit=2)
    s.label(55, 236, 610, second, 19, align="center", math=True)
    heading, text = interpretation.split("\n")
    s.label(56, 279, 600, heading.strip("*"), 16, bold=True)
    s.label(56, 305, 615, text, 15.5, limit=3)


def illustrated(s, fig, body):
    points, *captions = body
    top = s.points(99, points, size=15, gap=5) + 12
    if fig == "gradients":
        for name, caption, cx in zip(
            ("signs", "overlap"), captions, (202, 518), strict=True
        ):
            s.plot(top, 294, 336 - top, name, caption, cx)
            s.label(cx - 155, 345, 310, caption, 11, align="center", limit=2)
    else:
        s.plot(top, 555, 341 - top, fig, captions[0])
        s.label(42, 349, 636, captions[0], 11, align="center")


def comparison(s, body):
    setup, caption, table, results = body
    s.label(56, 99, 560, setup, 15.5, limit=2)
    s.label(74, 157, 570, caption, 12)
    s.table(74, 177, [278, 128, 164], table, 14.5, 26)
    s.points(304, results, 15, gap=5)


def results(s, body):
    caption, table, fig_caption = body
    s.label(55, 97, 550, caption, 11.5)
    bottom = s.table(
        55, 118, [190, 163, 120, 137], table, 13, 18.75, emphasize_last=True
    )
    s.plot(bottom + 7, 551, 344 - bottom, "accuracy", fig_caption)
    s.label(45, 355, 630, fig_caption, 11, align="center")


def office_properties(prs, page):
    """Replace the stock 4:3 thumbnail and metadata shown by Windows Explorer."""
    meta = prs.core_properties
    meta.author = AUTHOR
    meta.title = "Неструктурный прунинг MobileNetV5-300M на ImageNet"
    meta.subject = "ИТМО · AI Talent Hub · Эффективные модели глубокого обучения"
    meta.comments = meta.last_modified_by = ""
    meta.created = meta.modified = datetime.now(UTC)
    package = prs.part.package
    package.part_related_by(RT.THUMBNAIL).blob = page.locator(
        "section"
    ).first.screenshot(type="jpeg", quality=86)
    extended = package.part_related_by(RT.EXTENDED_PROPERTIES)
    props = parse_xml(extended.blob)
    for tag, value in {
        "Application": "python-pptx",
        "PresentationFormat": "On-screen Show (16:9)",
        "Slides": len(prs.slides),
        "Notes": sum(s.has_notes_slide for s in prs.slides),
    }.items():
        props.find("{*}" + tag).text = str(value)
    # Omit optional statistics and title lists inherited from the empty template.
    for tag in (
        "AppVersion",
        "TotalTime",
        "Words",
        "Paragraphs",
        "HeadingPairs",
        "TitlesOfParts",
    ):
        element = props.find("{*}" + tag)
        if element is not None:
            props.remove(element)
    extended.blob = etree.tostring(
        props, encoding="UTF-8", xml_declaration=True, standalone=True
    )


def slides(page):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Pt(720), Pt(405)
    theme(prs)
    pages = []
    blocks = (HERE / "slides.md").read_text().strip().split("\n---\n")
    for i, block in enumerate(blocks, 1):
        header, title, *body = block.strip().split("\n\n")
        template, kind = header.removeprefix("## ").split(" / ")
        note = ""
        if body[-1].startswith("> "):
            note = "\n".join(
                line.removeprefix("> ") for line in body.pop().splitlines()
            )
        title = title.removeprefix("# ")
        s = Slide(prs, template)
        s.ppt.name = title.replace("|", " ")
        if kind == "cover":
            cover(s, title, body)
        elif kind == "end":
            s.label(35, 110, 650, title, 43, WHITE, bold=True, align="center", limit=2)
            s.label(35, 342, 650, body[0], 14, WHITE, align="center", link=URL)
        else:
            s.frame(title, i)
            layout = {
                "outline": outline,
                "example": example,
                "method": method,
                "comparison": comparison,
                "results": results,
            }.get(kind)
            if layout:
                layout(s, body)
            else:
                illustrated(s, kind, body)
        pages.append(s.document(note))
    css = """@page{size:720pt 405pt;margin:0}body{margin:0}
    section{position:relative;width:720pt;height:405pt;break-after:page}
    .background{inset:0;width:720pt;height:405pt}
    .text,div,img,table{position:absolute;white-space:nowrap}a{color:inherit;text-decoration:none}
    table{table-layout:fixed;border-collapse:collapse;font-family:Hub,sans-serif}
    td{box-sizing:border-box;padding:0 6pt;border-bottom:.75pt solid #e6e6f0;color:#111}"""
    export(
        page,
        markup("".join(pages), css, "Закиров Тимур · MobileNetV5"),
        "slides",
        ("960px", "540px"),
        "section",
    )
    office_properties(prs, page)
    prs.save(BASE / "slides.pptx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["slides", "report", "questions"])
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ.get("CHROMIUM"), args=["--disable-gpu"]
        )
        page = browser.new_page()
        page.set_default_timeout(120000)
        page.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url.startswith("file:")
                else route.abort()
            ),
        )
        page.goto((HERE / "cover.html").as_uri())
        for name in ("report", "questions"):
            if args.only in (None, name):
                report(page, name)
        if args.only in (None, "slides"):
            slides(page)
        browser.close()


if __name__ == "__main__":
    main()
