"""Public December 18 evidence stays consistent without ImageNet, CUDA or a document renderer."""

import csv
import json
import re
from pathlib import Path
from posixpath import normpath
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

BASE = Path(__file__).resolve().parents[1] / "submission"
DATA = BASE / "data/defense"


def records(name):
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_endpoint_is_accepted_and_not_the_last_or_the_smallest_seen():
    receipt = json.loads((DATA / "endpoint.json").read_text())
    w = receipt["window"]
    assert [r["step"] for r in w] == [1503000, 1503250, 1503500]
    assert all(
        r["n"] == 10_000 and r["live_weights"] == receipt["live_weights"] for r in w
    )
    assert min(r["top1"] for r in w) == receipt["min_top1"] >= 0.813
    assert max(r["loss"] for r in w) < 0.720
    assert receipt["compression"] == receipt["total"] / receipt["live_weights"]
    assert receipt["model_sha256"] in (BASE / "defense/report.md").read_text()
    decisions = records("decisions")
    assert decisions[-1]["step"] == "1521000" and decisions[-1]["mode"] == "refresh"
    assert decisions[-1]["gain"] == "0"
    assert (
        decisions[-2]["action"] == "rollback"
        and int(decisions[-2]["live"]) < receipt["live_weights"]
    )
    assert [r for r in decisions if int(r["gain"])][-1]["step"] == str(receipt["step"])
    before = 103_452_216
    for row in decisions:
        if int(row["gain"]):
            assert row["action"] == "accept"
            assert before - int(row["live"]) == int(row["gain"])
        before -= int(row["gain"])
        assert int(row["confirmed_live"]) == before
    assert before == receipt["live_weights"] == 97_777_216
    assert sum(int(x["gain"]) > 0 for x in decisions) == 36
    assert sum(int(x["removed"]) for x in records("cuts")) == 16_975_000


def test_census_matches_selected_and_intermediate_models():
    rows = records("masks")
    assert len({r["name"] for r in rows}) == len(rows) == 283
    assert sum(int(r["size"]) for r in rows) == 295_889_472
    assert [sum(int(r[k]) for r in rows) for k in ("C429", "C450", "H", "final")] == [
        112_536_713,
        103_452_216,
        99_652_216,
        97_777_216,
    ]
    subset = [r for r in rows if r["eligible"] == "1"]
    assert len(subset) == 218
    for name, count in (("H", 309), ("final", 323)):
        assert (
            sum(
                int(r[name + "_empty_columns"]) - int(r["C450_empty_columns"])
                for r in subset
            )
            == count
        )


def test_target_budget_accounts_for_positions_outside_the_final_selection():
    rows = records("masks")
    fixed = [r for r in rows if r["eligible"] == "0"]
    assert len(fixed) == 65 and all(r["C450"] == r["final"] for r in fixed)
    held = sum(int(r["final"]) for r in fixed)
    eligible = sum(int(r["size"]) for r in rows if r["eligible"] == "1")
    limit = sum(int(r["size"]) for r in rows) // 20
    assert held == 10_553_879 and eligible == 274_251_776
    assert limit - held == 4_240_594
    fraction = f"{100 * (limit - held) / eligible:.2f}%".replace(".", ",")
    report = (BASE / "defense/report.md").read_text().replace(r"\,", "")
    assert f"={limit}-{held}={limit - held}." in report
    deck = (BASE / "defense/slides.md").read_text()
    for n in (held, limit, limit - held):
        assert f"{n / 1e6:.2f} млн".replace(".", ",") in deck
    for name in ("slides", "report"):
        assert fraction in (BASE / f"defense/{name}.md").read_text()


def test_early_comparison_uses_nearest_density_and_distinct_training_durations():
    early = records("early")[-1]
    later = min(
        records("signed"), key=lambda row: abs(int(row["live"]) - int(early["live"]))
    )
    assert (
        early["step"] == "420000"
        and later["cycle"] == "224"
        and later["step"] == "719750"
    )
    assert int(later["live"]) - int(early["live"]) == 59_893
    assert 100 * (float(later["top1"]) - float(early["top1"])) == pytest.approx(5.76)
    for name in ("slides", "report"):
        source = (BASE / f"defense/{name}.md").read_text()
        assert all(value in source for value in ("78,27%", "84,03%", "5,76"))


def test_replay_counts_complete_windows_separately():
    rows = records("blocks")
    trials = {r["attempt"]: r for r in rows if r["attempt"]}
    assert len(trials) == 49
    assert sum(int(r["removed"]) for r in rows) == 825_000
    for cap, complete, partial in ((0.720, 11, 0), (0.721, 11, 11), (0.722, 12, 22)):
        passed = [
            r
            for r in trials.values()
            if float(r["top1_min"]) >= 0.813 and float(r["ce_max"]) <= cap
        ]
        assert sum(int(r["readings"]) == 3 for r in passed) == complete
        assert len(passed) == complete + partial
    pairs = [r for r in records("pairs") if int(r["cycle"]) >= 430]
    assert len(pairs) == 21 and all(float(x["delta_ce"]) > 0 for x in pairs)
    assert sum(float(x["delta_top1_pp"]) < 0 for x in pairs) == 19
    assert sum(float(x["delta_ce"]) for x in pairs) / 21 == pytest.approx(
        0.002058, abs=0.000001
    )


def test_presentation_sources_and_explorer():
    md = (BASE / "defense/report.md").read_text()
    chapters = re.findall(r"^# (.*?) / ", md, re.MULTILINE)
    assert len(chapters) == len(md.split("\n---\n")) == 48
    assert list(dict.fromkeys(chapters))[:10] == [
        "Введение",
        "1. Модель и теоретические основы",
        "2. Методика эксперимента",
        "3. Первые результаты",
        "4. Анализ ошибок исходного подхода",
        "5. Изменения метода",
        "6. Результаты и обсуждение",
        "Заключение",
        "Дальнейшая работа",
        "Литература",
    ]
    assert md.count("\nTable: ") == 12
    figures = re.findall(r"\]\((\.\./figures/defense/[^)]+)\)", md)
    assert len(set(figures)) == len(figures) == 30
    for f in figures:
        assert (BASE / "defense" / f).is_file()
    assert len(list((BASE / "figures/defense").glob("*.png"))) == 30
    page = (BASE / "explorer.html").read_text()
    obj = json.loads(page.split("const data=", 1)[1].split(", T=295889472", 1)[0])
    assert len(obj["signed"]) == 451 and len(obj["hybrid"]) == 36
    assert obj["hybrid"][-1][1] == 97_777_216
    assert len(obj["log"]) == 201 and len(obj["trials"]) == 49
    assert len(obj["layers"]) == 218
    assert not re.search(r"(?:/mnt/|/home/|DATA_TOKEN|<script src)", page)


def test_defense_deck_uses_the_supplied_itmo_layouts_and_program_theme():
    source = BASE / "defense"
    blocks = (source / "slides.md").read_text().strip().split("\n---\n")
    with ZipFile(BASE / "slides.pptx") as ppt:
        assert ppt.testzip() is None
        slides = ElementTree.fromstring(ppt.read("ppt/presentation.xml"))
        assert len(slides.find("{*}sldIdLst")) == len(blocks) == 14
        assert slides.find("{*}sldSz").get("cx") == str(720 * 12700)
        properties = ElementTree.fromstring(ppt.read("docProps/app.xml"))
        assert properties.findtext("{*}Slides") == str(len(blocks))
        assert properties.findtext("{*}Notes") == str(len(blocks) - 2)
        assert "16:9" in properties.findtext("{*}PresentationFormat")
        theme = ElementTree.fromstring(ppt.read("ppt/theme/theme1.xml"))
        colors = theme.find(".//{*}clrScheme")
        assert colors.get("name") == "AI Talent Hub"
        assert colors.find("{*}accent1/{*}srgbClr").get("val") == "FA5416"
        assert colors.find("{*}accent2/{*}srgbClr").get("val") == "003DDC"
        body = theme.find(".//{*}minorFont/{*}latin").get("typeface")
        assert not any(n.endswith(".fntdata") for n in ppt.namelist())
        for i, block in enumerate(blocks, 1):
            xml = ElementTree.fromstring(ppt.read(f"ppt/slides/slide{i}.xml"))
            image = xml.find("./{*}cSld/{*}bg/{*}bgPr/{*}blipFill/{*}blip")
            ref = image.get(
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
            )
            rels = ElementTree.fromstring(
                ppt.read(f"ppt/slides/_rels/slide{i}.xml.rels")
            )
            part = next(r.get("Target") for r in rels if r.get("Id") == ref)
            bg = block.strip().split(" / ")[0].removeprefix("## ")
            assert (
                ppt.read(normpath("ppt/slides/" + part))
                == (source / "brand/itmo" / (bg + ".jpg")).read_bytes()
            )
            faces = {tag.get("typeface") for tag in xml.findall(".//{*}rPr/{*}latin")}
            assert body in faces and faces <= {body, "Cambria Math"}
            if i == 1:
                assert "Закиров Тимур" in "".join(xml.itertext())
            if i == 2:
                assert len(xml.findall(".//{*}cxnSp")) == 20 + 5
            if i in (9, 12):
                assert len(xml.findall(".//{*}tbl")) == 1
            if i == 14:
                assert any(
                    r.get("Target")
                    == "https://github.com/ZeusThunderer/mobilenetv5-pruning"
                    for r in rels
                )


def test_native_slide_text_captions_and_presenter_prompts_follow_the_source():
    blocks = (BASE / "defense/slides.md").read_text().strip().split("\n---\n")
    with ZipFile(BASE / "slides.pptx") as ppt:
        for i, block in enumerate(blocks, 1):
            xml = ElementTree.fromstring(ppt.read(f"ppt/slides/slide{i}.xml"))
            _, title, *items = block.strip().split("\n\n")
            raw = "".join("".join(xml.itertext()).split())
            # Notes may start on slide two. Resolve their relationship instead of
            # assuming that a notes part always has the same number as its slide.
            rels = ElementTree.fromstring(
                ppt.read(f"ppt/slides/_rels/slide{i}.xml.rels")
            )
            parts = [
                r.get("Target") for r in rels if r.get("Type").endswith("/notesSlide")
            ]
            if i in (1, len(blocks)):
                assert not parts and not items[-1].startswith("> ")
            else:
                assert len(parts) == 1 and items[-1].startswith("> ")
                note = items.pop()
                notes = ElementTree.fromstring(
                    ppt.read(normpath("ppt/slides/" + parts[0]))
                )
                actual = "".join(notes.itertext())
                prompts = [line.removeprefix("> ") for line in note.splitlines()]
                assert all(line and line in actual for line in prompts)
                assert len(note.split()) <= 52
                assert not any("".join(line.split()) in raw for line in prompts)
            for label in [title.removeprefix("# "), *items]:
                for part in re.split(r"\||\n", label.replace("**", "")):
                    assert "".join(part.split()) in raw
