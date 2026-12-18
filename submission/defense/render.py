"""Typeset the Russian report and one editable deck from their Markdown sources."""

import argparse
import html
import os
import re
import subprocess
from pathlib import Path

from PIL import Image, ImageFont
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
URL = "https://github.com/ZeusThunderer/mobilenetv5-pruning"
AUTHOR = "Закиров Тимур"
NAVY, BLUE, ORANGE, SLATE, LIGHT, WHITE = "102D40", "11658E", "BE4822", "526A7A", "B7D9E5", "FFFFFF"


def markup(body, css, title):
    return (
        f'<!doctype html><html lang="ru"><meta charset="utf-8"><title>{title}</title>'
        f'<base href="{BASE.as_uri()}/"><style>{css}</style><body>{body}</body></html>'
    )


def export(page, doc, name, size, selector):
    page.set_content(doc, wait_until="load")
    page.emulate_media(media="print")
    page.evaluate("document.fonts.ready")
    bad = page.evaluate("Array.from(document.images).filter(i=>!i.naturalWidth).map(i=>i.src)")
    if bad:
        raise ValueError(f"Image load error {bad}")
    if name in ("report", "questions"):
        stats = page.evaluate("""() => [...document.querySelectorAll('main')].map((e,i)=>{
          const area=e.parentElement, limit=area.querySelector('footer').getBoundingClientRect().top-18;
          const frac=()=> (e.getBoundingClientRect().bottom-e.getBoundingClientRect().top)
                     /(limit-e.getBoundingClientRect().top);
          for(let s=16.5;frac()>.997 && s>=14.25;s-=.25)e.style.fontSize=s+'px';
          for(let s=17;frac()<.923 && s<=18.5;s+=.25)e.style.fontSize=s+'px';
          if(frac()<.85) e.classList.add('relax');
          if(frac()>1) e.classList.remove('relax');
          return [i+2,Math.round(frac()*100),+parseFloat(getComputedStyle(e).fontSize)]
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
    has_cover = int(name == "report")
    for i, chunk in enumerate(chunks, 1 + has_cover):
        m = re.search(r"<h1[^>]*>(.*?) / (.*?)</h1>", chunk)
        if not m:
            raise ValueError(chunk[:180])
        part, title = m.groups()
        content = chunk.replace(m[0], f"<h1>{title}</h1>")
        content = re.sub(
            r'<p><img src="([^"]+)" alt="([^"]*)"\s*/?></p>',
            r'<figure><img src="\1"><figcaption>\2</figcaption></figure>',
            content,
        )
        sections.append(f"""<section id="p{i}"><header><b>{part}</b><span>MobileNetV5-300M / ImageNet</span></header>
         <main>{content}</main><footer><span>{AUTHOR} · ИТМО</span><strong>{i:02} / {len(chunks) + has_cover}</strong></footer></section>""")
    cover = (HERE / "cover.html").read_text() if has_cover else ""
    doc = markup(
        cover + "".join(sections),
        (HERE / "report.css").read_text(),
        "Закиров Тимур · Прунинг MobileNetV5 на ImageNet" if has_cover else "Вопросы к защите",
    )
    export(page, doc, name, ("210mm", "297mm"), "section")


def rgb(code):
    return RGBColor.from_string(code)


class Slide:
    def __init__(self, deck, color):
        self.ppt = deck.slides.add_slide(deck.slide_layouts[6])
        self.ppt.background.fill.solid()
        self.ppt.background.fill.fore_color.rgb = rgb(color)
        self.dom = [f'<section style="background:#{color}">']

    def bar(self, x, y, w, h, fill):
        obj = self.ppt.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
        obj.fill.solid()
        obj.fill.fore_color.rgb = rgb(fill)
        obj.line.fill.background()
        obj.shadow.inherit = False
        self.dom.append(f'<div style="left:{x}pt;top:{y}pt;width:{w}pt;height:{h}pt;background:#{fill}"></div>')

    def label(self, x, y, w, text, size, color=NAVY, bold=False, link=None, limit=9):
        font = ImageFont.truetype("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf", size * 4)
        lines = []
        for part in text.split("|"):
            line = ""
            for word in part.split():
                test = (line + " " + word).strip()
                if font.getlength(test) / 4 > w * 0.963 and line:
                    lines.append(line)
                    line = word
                else:
                    line = test
            lines.append(line)
        if len(lines) > limit:
            raise ValueError(f"Too many lines {lines}")
        lh = size * 1.18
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
            r = p.add_run()
            r.text = line
            if link:
                r.hyperlink.address = link
            r.font.name = "Arial"
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = rgb(color)
            r.font.underline = False
        value = "<br>".join(map(html.escape, lines))
        if link:
            value = f'<a href="{link}">{value}</a>'
        self.dom.append(
            f'<span class="text" style="left:{x}pt;top:{y}pt;width:{w}pt;color:#{color};'
            f'font-size:{size}pt;line-height:{lh}pt;font-weight:{700 if bold else 400}">{value}</span>'
        )
        return y + lh * len(lines)

    def image(self, x, y, w, name):
        path = BASE / "figures/defense" / (name + ".png")
        with Image.open(path) as im:
            h = w * im.height / im.width
        self.ppt.shapes.add_picture(str(path), Pt(x), Pt(y), Pt(w), Pt(h))
        self.dom.append(f'<img style="left:{x}pt;top:{y}pt;width:{w}pt" src="{path.relative_to(BASE)}">')

    def end(self, notes):
        self.ppt.notes_slide.notes_text_frame.text = notes
        return "".join(self.dom) + "</section>"


def slides(page):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Pt(960), Pt(540)
    prs.core_properties.author = AUTHOR
    prs.core_properties.title = "Прунинг MobileNetV5-300M на ImageNet"
    slides = []
    for i, block in enumerate((HERE / "slides.md").read_text().strip().split("\n---\n"), 1):
        header, title, metric, lead, detail, note = block.strip().split("\n\n")
        tag, fig = header.removeprefix("## ").split(" / ")
        note = note.removeprefix("> ")
        title = title.removeprefix("# ")
        dark = fig in ("cover", "end")
        fg, sub = (WHITE, LIGHT) if dark else (NAVY, SLATE)
        s = Slide(prs, NAVY if dark else WHITE)
        s.bar(42, 32, 31, 4, "FA946B" if dark else ORANGE)
        s.label(83, 25, 840, tag.upper(), 13, sub, True, limit=1)
        if dark:
            s.label(42, 76, 879, title, 41, WHITE, True, limit=2)
            s.label(42, 220, 870, metric, 55, "82E4D0", True, limit=1)
            y = s.label(44, 309, 840, lead, 24, WHITE, True, limit=2)
            s.label(44, y + 19, 850, detail, 18, LIGHT, limit=3)
        else:
            s.label(41, 57, 883, title, 29, NAVY, True, limit=2)
            if fig == "text":
                for j, chunk in enumerate([metric, lead, detail]):
                    key, desc = chunk.split(" / ", 1)
                    top = 158 + 108 * j
                    s.label(43, top, 70, f"{j + 1:02}", 30, ORANGE, True)
                    s.label(111, top, 794, key, 21, NAVY, True, limit=1)
                    s.label(111, top + 34, 804, desc, 17, SLATE, limit=2)
            else:
                s.image(35, 158, 602, fig)
                s.bar(655, 145, 1, 310, "C9D9E0")
                y = s.label(676, 161, 256, metric, 29, ORANGE, True, limit=2)
                y = s.label(676, y + 15, 246, lead, 18, NAVY, True, limit=5)
                y = s.label(676, y + 16, 246, detail, 15, SLATE, limit=6)
                if y > 475:
                    raise ValueError((i, y))
        s.bar(42, 487, 876, 1, "365467" if dark else "CDDDE3")
        s.label(42, 501, 335, "Закиров Тимур    /    ИТМО    /    2026", 12, sub, True, limit=1)
        s.label(439, 501, 420, URL[8:], 12, sub, False, URL, limit=1)
        s.label(895, 500, 40, f"{i:02}", 13, fg, True, limit=1)
        slides.append(s.end(note))
    prs.save(BASE / "slides.pptx")
    css = """@page{size:960pt 540pt;margin:0}body{margin:0;font-family:"Liberation Sans",Arial,sans-serif}
    section{position:relative;width:960pt;height:540pt;break-after:page}
    .text,div,img{position:absolute;white-space:nowrap}a{color:inherit;text-decoration:none}"""
    export(
        page,
        markup("".join(slides), css, "Закиров Тимур · MobileNetV5"),
        "slides",
        ("1280px", "720px"),
        "section",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["slides", "report", "questions"])
    args = parser.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ.get("CHROMIUM"), args=["--disable-gpu"])
        page = browser.new_page()
        page.set_default_timeout(120000)
        page.route(
            "**/*", lambda route: route.continue_() if route.request.url.startswith("file:") else route.abort()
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
