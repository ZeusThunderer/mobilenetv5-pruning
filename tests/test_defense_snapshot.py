"""Public December 18 evidence stays consistent without ImageNet, CUDA or a document renderer."""

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean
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
    equation = f"{limit:,} − {held:,} = {limit - held:,}".replace(",", " ")
    assert equation in (BASE / "defense/slides.md").read_text()
    for name in ("slides", "report"):
        assert fraction in (BASE / f"defense/{name}.md").read_text()


def test_early_comparison_uses_nearest_density_and_distinct_training_durations():
    early = records("early")[-1]
    signed = records("signed")
    later = min(signed, key=lambda row: abs(int(row["live"]) - int(early["live"])))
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

    # The talk opens with the two early runs and closes with both comparisons.
    receipt = json.loads((DATA / "endpoint.json").read_text())
    n = receipt["window"][0]["n"]
    counts = [round(float(r["top1"]) * n) for r in (signed[0], early, later)]
    counts.append(round(receipt["min_top1"] * n))
    slides = (BASE / "defense/slides.md").read_text().strip().split("\n---\n")
    intro, end = slides[0].split("\n\n")[-1], slides[-1]
    assert counts == [8430, 7827, 8403, 8157]
    gap = str(counts[2] - counts[1])
    assert gap in intro and gap in end
    assert str(counts[0] - counts[3]) in end


def test_gradient_prefixes_compare_the_same_number_of_positions_to_the_full_pass():
    slide = (BASE / "defense/slides.md").read_text().split("\n---\n")[5]
    *prefixes, full = records("gradient-cut-overlap")
    assert [int(row["images"]) for row in prefixes] == [158895, 317791, 635583]
    assert full["images"] == "1271167"
    for row in prefixes:
        assert row["reference_images"] == full["images"]
        assert row["selected"] == row["reference_selected"] == full["selected"]
        n, common = int(row["selected"]), int(row["overlap"])
        count = f"{common:,}".replace(",", " ")
        fraction = f"{common / n:.1%}".replace(".", ",")
        assert f" / {count} / {fraction}" in slide
    half = prefixes[-1]
    assert int(half["selected"]) - int(half["overlap"]) == 38_929
    assert "38 929" in slide
    for row in (half, full):
        assert f"{float(row['signed_spend']):.5f}".replace(".", ",") in slide


def test_timeline_uses_elapsed_time_and_confirmed_removals():
    signed = records("signed")
    start = datetime.fromisoformat(signed[1]["time"])
    stall = datetime.fromisoformat(signed[327]["time"]) - datetime.fromisoformat(
        signed[315]["time"]
    )
    assert round(stall.total_seconds() / 60) == 6 * 60 + 49
    assert int(signed[315]["live"]) - int(signed[327]["live"]) == 4012
    decisions = records("decisions")
    accepted = [row for row in decisions if int(row["gain"]) > 0]
    assert accepted[0]["mode"] == "pilot"
    assert [int(row["gain"]) for row in accepted[1:5]] == [500_000] * 4
    duration = float(accepted[4]["transition"]) - float(accepted[0]["transition"])
    assert round(duration / 60) == 55
    assert (float(accepted[-1]["transition"]) - start.timestamp()) // 86400 == 24
    slide = (BASE / "defense/slides.md").read_text().split("\n---\n")[9]
    removed = int(signed[429]["live"]) - int(accepted[-1]["live"])
    gap = float(signed[429]["top1"]) - float(accepted[-1]["top1"])
    assert f"{removed / 1e6:.2f} млн".replace(".", ",") in slide
    assert f"{gap * 100:.2f}".replace(".", ",") + " п.п." in slide


def test_fan_in_fractions_have_different_denominators():
    slide = (BASE / "defense/slides.md").read_text().split("\n---\n")[8]
    rows = records("connectivity")
    for before, removed, decimals in [
        ("initial_live", "removed", 2),
        ("initial_under_16", "removed_under_16", 0),
    ]:
        fraction = sum(int(r[removed]) for r in rows) / sum(int(r[before]) for r in rows)
        assert f"{fraction:.{decimals}%}".replace(".", ",") in slide


def test_recovery_gap_uses_only_steps_measured_in_both_runs():
    with (BASE / "data/single_cut.csv").open() as stream:
        losses = {"single_cut": {}, "dense_control": {}}
        for row in csv.DictReader(stream):
            step = int(row["step"])
            if 152_000 <= step <= 158_000:
                losses[row["series"]][step] = float(row["loss"])

    cut, control = losses["single_cut"], losses["dense_control"]
    steps = cut.keys() & control.keys()
    assert steps == {152_000, 154_000, 156_000, 158_000}
    assert all(cut[step] > control[step] for step in steps)
    gap = mean(cut[step] - control[step] for step in steps)
    shown = f"{gap:.3f}".replace(".", ",")
    for name in ("slides", "report"):
        source = (BASE / f"defense/{name}.md").read_text()
        recovery = next(
            block for block in source.split("\n---\n") if "recovery" in block
        )
        assert shown in recovery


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
    with ZipFile(BASE / "slides.pptx") as ppt:
        assert ppt.testzip() is None
        for i in range(1, 13):
            xml = ElementTree.fromstring(ppt.read(f"ppt/slides/slide{i}.xml"))
            assert "Закиров Тимур" in "".join(xml.itertext())
            assert b"github.com/ZeusThunderer/mobilenetv5-pruning" in ppt.read(
                f"ppt/slides/_rels/slide{i}.xml.rels"
            )
            notes = ElementTree.fromstring(
                ppt.read(f"ppt/notesSlides/notesSlide{i}.xml")
            )
            assert len("".join(notes.itertext())) > 75


def test_defense_deck_has_the_program_theme_and_editable_content():
    blocks = (BASE / "defense/slides.md").read_text().strip().split("\n---\n")
    assert len(blocks) == 12
    with ZipFile(BASE / "slides.pptx") as ppt:
        presentation = ElementTree.fromstring(ppt.read("ppt/presentation.xml"))
        assert len(presentation.find("{*}sldIdLst")) == len(blocks)
        # Without this link Office exports a clipped first paragraph and no thumbnail.
        notes_id = presentation.find("{*}notesMasterIdLst/{*}notesMasterId")
        rels = ElementTree.fromstring(ppt.read("ppt/_rels/presentation.xml.rels"))
        notes_rid = notes_id.get(
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        )
        assert any(
            rel.get("Id") == notes_rid and rel.get("Type").endswith("/notesMaster")
            for rel in rels
        )
        properties = ElementTree.fromstring(ppt.read("docProps/app.xml"))
        assert properties.findtext("{*}Slides") == str(len(blocks))
        assert properties.findtext("{*}Notes") == str(len(blocks))
        assert "16:9" in properties.findtext("{*}PresentationFormat")
        assert not any("Приложение" in block for block in blocks)
        assert "Здравствуйте" in blocks[0] or "Добрый день" in blocks[0]
        assert "Спасибо за внимание" in blocks[-1]
        theme = ElementTree.fromstring(ppt.read("ppt/theme/theme1.xml"))
        colors = theme.find(".//{*}clrScheme")
        assert colors.get("name") == "AI Talent Hub"
        assert colors.find("{*}accent1/{*}srgbClr").get("val") == "FA5416"
        assert colors.find("{*}accent2/{*}srgbClr").get("val") == "003DDC"
        body = theme.find(".//{*}minorFont/{*}latin").get("typeface")
        for i, block in enumerate(blocks, 1):
            xml = ElementTree.fromstring(ppt.read(f"ppt/slides/slide{i}.xml"))
            logos = {
                obj.get("descr") for obj in xml.findall(".//{*}pic/{*}nvPicPr/{*}cNvPr")
            }
            assert {"ИТМО", "AI Talent Hub"} <= logos
            faces = {tag.get("typeface") for tag in xml.findall(".//{*}rPr/{*}latin")}
            assert body in faces and len(faces) == 2
            # Every original heading and statement stays editable through the layout change.
            raw = "".join("".join(xml.itertext()).split())
            _, title, *items, note = block.strip().split("\n\n")
            for label in [title.removeprefix("# "), *items]:
                for part in re.split(r"\||\n| / ", label):
                    assert "".join(part.split()) in raw
            notes = ElementTree.fromstring(
                ppt.read(f"ppt/notesSlides/notesSlide{i}.xml")
            )
            paragraphs = ["".join(p.itertext()) for p in notes.findall(".//{*}p")]
            assert paragraphs == [line.removeprefix("> ") for line in note.splitlines()]
            assert len(paragraphs) >= 2 and all(paragraphs)
