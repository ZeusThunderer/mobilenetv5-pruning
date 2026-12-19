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
    MONO,
    MONO_PATH,
    ORANGE,
    PAPER,
    SANS,
    SANS_PATH,
)
from lxml import etree
from PIL import Image, ImageFont
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, PP_PLACEHOLDER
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


def logo_images(page):
    # A high-resolution fallback lets PowerPoint viewers without SVG support show both marks.
    result = {}
    for name in ("itmo", "ai-talent-hub"):
        src = (
            "data:image/svg+xml;base64,"
            + base64.b64encode((BRAND / (name + ".svg")).read_bytes()).decode()
        )
        result[name] = page.evaluate(
            """async src => {
            const image = new Image();
            image.src = src;
            await image.decode();
            const canvas = document.createElement('canvas');
            canvas.width = 1200;
            canvas.height = Math.round(canvas.width * image.naturalHeight / image.naturalWidth);
            canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
            return canvas.toDataURL("image/png");
        }""",
            src,
        )
    return result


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


def slide_blocks():
    return (HERE / "slides.md").read_text().strip().split("\n---\n")


def speech(note):
    return "\n".join(line.removeprefix("> ") for line in note.splitlines())


def rehearsal_pages():
    """Print the same words as the PowerPoint notes, two slides per page."""
    starts = (
        "0:00",
        "0:40",
        "1:25",
        "2:20",
        "3:20",
        "4:10",
        "5:10",
        "6:00",
        "7:10",
        "8:05",
        "9:55",
        "10:35",
    )
    pages = []
    for number, (at, block) in enumerate(zip(starts, slide_blocks(), strict=True), 1):
        _, title, *_items, note = block.strip().split("\n\n")
        if number % 2:
            pages.append(f"# Текст выступления / Слайды {number} и {number + 1}")
        title = title.removeprefix("# ").replace("|", " ")
        if number == 1:
            title = "Вступление"
        paragraphs = speech(note).splitlines()
        pages[-1] += f"\n\n## {at} · {title}\n\n" + "\n\n".join(paragraphs)
    return pages


def report(page, name="report"):
    source = (HERE / f"{name}.md").read_text().replace("](../figures/", "](figures/")
    source = re.sub(r"(?<=\d) (?=\d{3}\b)", "\u202f", source)
    source = re.sub(r"(?<=\d) (?=(?:тыс|млн|п\.п\.|час|шаг|вес|ГБ))", "\u00a0", source)
    fragments = source.strip().split("\n---\n")
    if name == "questions":
        fragments[1:1] = rehearsal_pages()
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


class Slide:
    def __init__(self, deck):
        self.ppt = deck.slides.add_slide(deck.slide_layouts[6])
        self.ppt.background.fill.solid()
        self.ppt.background.fill.fore_color.rgb = rgb(WHITE)
        self.dom = ["<section>"]

    def panel(self, x, y, w, h, fill):
        obj = self.ppt.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
        obj.fill.solid()
        obj.fill.fore_color.rgb = rgb(fill)
        obj.line.fill.background()
        obj.shadow.inherit = False
        self.dom.append(
            f'<div style="left:{x}pt;top:{y}pt;width:{w}pt;height:{h}pt;'
            f'background:#{fill}"></div>'
        )

    def label(
        self,
        x,
        y,
        w,
        text,
        size,
        color=INK,
        *,
        mono=False,
        right=False,
        link=None,
        limit=1,
        spacing=0,
        leading=1.16,
    ):
        font = ImageFont.truetype(str(MONO_PATH if mono else SANS_PATH), size * 4)
        lines = [
            line
            for part in text.split("|")
            for line in wrap_lines(font, part, w * 0.972, spacing)
        ]
        if len(lines) > limit:
            raise ValueError(f"Too many lines {lines}")
        lh = size * leading
        box = self.ppt.shapes.add_textbox(Pt(x), Pt(y), Pt(w), Pt(lh * len(lines) + 3))
        tf = box.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.TOP
        tf.auto_size = MSO_AUTO_SIZE.NONE
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = p.space_before = Pt(0)
            p.line_spacing = Pt(lh)
            p.alignment = PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = line
            if link:
                r.hyperlink.address = link
            r.font.name = MONO if mono else SANS
            r.font.size = Pt(size)
            r.font.bold = False
            r.font.color.rgb = rgb(color)
            r.font.underline = False
            props = r._r.get_or_add_rPr()
            props.set("spc", str(round(100 * spacing)))
            props.set("lang", "ru-RU")
        value = "<br>".join(map(html.escape, lines))
        if link:
            value = f'<a href="{link}">{value}</a>'
        family = "HubMono" if mono else "Hub"
        align = "right" if right else "left"
        self.dom.append(
            f'<span class="text" style="left:{x}pt;top:{y}pt;width:{w}pt;color:#{color};'
            f"font-family:{family},HubMono,Arial,sans-serif;text-align:{align};letter-spacing:{spacing}pt;"
            f'font-size:{size}pt;line-height:{lh}pt">{value}</span>'
        )
        return y + lh * len(lines)

    def picture(self, x, y, w, src, alt="", vector=None):
        if isinstance(src, Path):
            file, url = str(src), str(src.relative_to(BASE))
        else:
            file = io.BytesIO(base64.b64decode(src.split(",", 1)[1]))
            url = src if vector is None else str(vector.relative_to(BASE))
        with Image.open(file) as im:
            h = w * im.height / im.width
        obj = self.ppt.shapes.add_picture(file, Pt(x), Pt(y), Pt(w), Pt(h))
        obj._element.nvPicPr.cNvPr.set("descr", alt)
        self.dom.append(
            f'<img style="left:{x}pt;top:{y}pt;width:{w}pt" alt="{html.escape(alt)}" src="{url}">'
        )

    def frame(self, logos, tag, index, total, hero):
        for key, label, x, y, width in [
            ("itmo", "ИТМО", 41, 28, 73 if hero else 60),
            (
                "ai-talent-hub",
                "AI Talent Hub",
                135 if hero else 120,
                23,
                109 if hero else 93,
            ),
        ]:
            self.picture(x, y, width, logos[key], label, BRAND / (key + ".svg"))
        self.label(435, 28, 484, tag, 13, GREY, mono=True, right=True)
        if not hero:
            self.panel(41, 65, 878, 0.8, HAIRLINE)
            self.panel(41, 482, 878, 0.8, HAIRLINE)
        self.label(41, 501, 255, AUTHOR + "   /   2026", 13, GREY)
        self.label(324, 501, 412, URL[8:], 13, GREY, link=URL)
        self.panel(846, 505, 7, 7, ORANGE)
        self.label(
            855, 501, 64, f"{index:02} / {total}", 12, INK, mono=True, right=True
        )

    def end(self, notes):
        speaker_notes(self.ppt, notes)
        return "".join(self.dom) + "</section>"


def opening(s, field_image, title, lead, author, place):
    s.picture(24, 76, 912, field_image)
    first, second = title.split("|")
    s.label(54, 108, 605, first, 42, WHITE, spacing=-1.42)
    s.label(54, 155, 616, second, 40, ORANGE, spacing=-1.4)
    s.label(56, 235, 504, lead, 22, WHITE, limit=3, spacing=-0.23)
    s.label(56, 355, 500, author, 25, WHITE, spacing=-0.4)
    s.label(56, 399, 500, place, 16, HAIRLINE)


def equation(s, lead, expression, closing):
    s.label(42, 149, 866, lead, 22, limit=3, spacing=-0.25)
    s.label(41, 254, 870, expression, 43, BLUE, spacing=-1.2)
    return s.label(42, 351, 856, closing, 21, limit=4, spacing=-0.23)


def table_slide(s, lead, data, closing):
    s.label(42, 137, 874, lead, 19, limit=3, spacing=-0.21)
    rows = data.splitlines()
    y = 214
    for i, row in enumerate(rows):
        cols = row.split(" / ")
        for j, (value, x, w) in enumerate(
            zip(cols, [42, 497, 720], [450, 204, 196], strict=True)
        ):
            s.label(
                x, y, w, value, 16 if not i else 18, GREY if not i else INK, right=j > 0
            )
        s.panel(42, y + 26, 875, 0.9, INK if not i else HAIRLINE)
        y += 33 if len(rows) == 5 else 39
    return s.label(42, y + 13, 868, closing, 19, limit=3, spacing=-0.2)


def text_slide(s, lead, body, closing):
    s.label(42, 138, 875, lead, 19, limit=3, spacing=-0.21)
    y = 213
    for row in body.splitlines():
        key, description = row.split(" / ", 1)
        s.panel(42, y - 10, 875, 0.8, HAIRLINE)
        s.label(42, y, 214, key, 19, BLUE, limit=2, spacing=-0.23)
        s.label(267, y, 652, description, 18, limit=2, spacing=-0.16)
        y += 62
    s.panel(42, y - 10, 875, 0.8, HAIRLINE)
    return s.label(42, y + 7, 868, closing, 19, limit=3, spacing=-0.21)


def fan_in_slide(s, lead, data, closing):
    """Show the fraction of surviving inputs at risk in a single edit."""
    s.label(42, 139, 874, lead, 19, limit=2, spacing=-0.21)
    for i, row in enumerate(data.splitlines()):
        quantity, calculation, maximum = row.split(" / ")
        count = int(quantity.split()[0])
        y = 206 + 82 * i
        s.label(42, y + 3, 150, quantity, 22, spacing=-0.35)
        s.label(205, y + 6, 204, calculation, 18, GREY)
        s.label(418, y + 5, 245, maximum, 19, spacing=-0.25)
        s.label(739, y, 176, f"{100 / count:g}%", 25, ORANGE, right=True)
        s.panel(42, y + 39, 872, 10, BLUE)
        s.panel(42, y + 39, 872 / count, 10, ORANGE)
    return s.label(42, 378, 873, closing, 19, limit=3, spacing=-0.20)


def calendar_slide(s, lead, detail, closing):
    from plots import talk_timeline

    s.label(42, 130, 874, lead, 18, limit=1, spacing=-0.21)
    plot = base64.b64encode(talk_timeline()).decode()
    s.picture(35, 162, 885, "data:image/png;base64," + plot, lead)
    s.label(42, 412, 876, detail, 18, limit=1, spacing=-0.21)
    return s.label(42, 441, 876, closing, 18, limit=1, spacing=-0.21)


def chart_slide(s, fig, title, lead, detail, closing):
    s.label(42, 136, 873, lead, 19, limit=2, spacing=-0.21)
    s.picture(30, 197, 556, BASE / "figures/defense" / (fig + ".png"), title)
    y = s.label(614, 217, 306, detail, 20, limit=6, spacing=-0.25)
    return s.label(614, y + 19, 306, closing, 18, GREY, limit=5, spacing=-0.15)


def compose(s, field_image, fig, title, lead, body, closing):
    if fig == "cover":
        opening(s, field_image, title, lead, body, closing)
        return
    s.label(40, 81, 885, title, 34, spacing=-1.05)
    if fig == "formula":
        bottom = equation(s, lead, body, closing)
    elif fig == "fanin":
        bottom = fan_in_slide(s, lead, body, closing)
    elif fig == "timeline":
        bottom = calendar_slide(s, lead, body, closing)
    elif fig == "table":
        bottom = table_slide(s, lead, body, closing)
    elif fig in ("protocol", "findings"):
        bottom = text_slide(s, lead, body, closing)
    else:
        bottom = chart_slide(s, fig, title, lead, body, closing)
    if bottom > 470:
        raise ValueError(f"{title} ends at {bottom}pt")


def notes_layout(prs):
    """Make the notes master discoverable to Office and fit a 16:9 slide above the text."""
    master = prs.notes_master
    ids = prs._element.find(qn("p:notesMasterIdLst"))
    if ids is None:
        ids = etree.Element(qn("p:notesMasterIdLst"))
        prs._element.find(qn("p:sldMasterIdLst")).addnext(ids)
        rid = prs.part.relate_to(master.part, RT.NOTES_MASTER)
        etree.SubElement(ids, qn("p:notesMasterId"), {qn("r:id"): rid})
    for shape in master.placeholders:
        kind = shape.placeholder_format.type
        if kind == PP_PLACEHOLDER.SLIDE_IMAGE:
            shape.left, shape.top = Pt(36), Pt(35)
            shape.width, shape.height = Pt(468), Pt(263.25)
        elif kind == PP_PLACEHOLDER.BODY:
            shape.left, shape.top = Pt(36), Pt(323)
            shape.width, shape.height = Pt(468), Pt(358)


def speaker_notes(slide, notes):
    """Keep long paragraphs within the printable area of a portrait notes page."""
    sheet = slide.notes_slide
    frame = sheet.notes_text_frame
    frame.text = notes
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    size = 13 if len(notes.split()) > 160 else 15
    for paragraph in frame.paragraphs:
        paragraph.font.size = Pt(size)
        paragraph.space_after = Pt(7)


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
    prs.slide_width, prs.slide_height = Pt(960), Pt(540)
    theme(prs)
    notes_layout(prs)
    field_image = field(page, 912, 398, 791, 219, 224)
    logos = logo_images(page)
    slides = []
    blocks = slide_blocks()
    for i, block in enumerate(blocks, 1):
        header, title, lead, body, closing, note = block.strip().split("\n\n")
        tag, fig = header.removeprefix("## ").split(" / ")
        note = speech(note)
        title = title.removeprefix("# ")
        s = Slide(prs)
        s.frame(logos, tag, i, len(blocks), fig == "cover")
        compose(s, field_image, fig, title, lead, body, closing)
        slides.append(s.end(note))
    css = """@page{size:960pt 540pt;margin:0}body{margin:0}
    section{position:relative;width:960pt;height:540pt;break-after:page}
    .text,div,img{position:absolute;white-space:nowrap}a{color:inherit;text-decoration:none}"""
    export(
        page,
        markup("".join(slides), css, "Закиров Тимур · MobileNetV5"),
        "slides",
        ("1280px", "720px"),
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
        if args.only in (None, "report"):
            report(page)
        if args.only == "questions" or (args.only is None and (HERE / "questions.md").is_file()):
            report(page, "questions")
        if args.only in (None, "slides"):
            slides(page)
        browser.close()


if __name__ == "__main__":
    main()
