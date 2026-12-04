"""Rebuild the public defense files from the last accepted checkpoint at the registered cutoff."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pruning_bounded import accepted_by

ROOT = Path(__file__).resolve().parents[1]
PROJECT_URL = "https://github.com/ZeusThunderer/mobilenetv5-pruning"
REMOTE = PROJECT_URL + ".git"
DEADLINE = datetime.fromisoformat("2026-12-18T18:00:00+03:00").timestamp()
RESULTS = ("data/trajectory.csv", "data/defense_window.json", "figures/accuracy.png", "figures/pace.png",
           "report.pdf", "slides.pdf", "slides.pptx")


def read(path):
    return json.loads(path.read_bytes())


def run(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True)


def measurement(campaign, cutoff):
    state = accepted_by(campaign, read(campaign / "accepted.json"), cutoff["as_of"])
    w = cutoff["goal_window"]
    before = accepted_by(campaign, state, w["started_at"])
    if ((state["cycle"], state["checkpoint"], state["live_weights"], state["holdout"]) !=
            (cutoff["cycle"], cutoff["checkpoint"], cutoff["live_weights"], cutoff["holdout"])
            or before["live_weights"] - state["live_weights"] != w["net"] or before["cycle"] != w["first_parent_cycle"]
            or w["calendar_seconds"] != cutoff["as_of"] - w["started_at"] or w["calendar_seconds"] <= 0):
        raise ValueError("The cutoff receipt and accepted checkpoint history disagree")
    return {"start": w["started_at"], "end": cutoff["as_of"], "first_cycle": before["cycle"], "last_cycle": state["cycle"],
            "live_weights": state["live_weights"], "net_removed": w["net"], "hours": w["calendar_seconds"] / 3600,
            "per_hour": w["net"] * 3600 / w["calendar_seconds"]}


def check_documents(folder, window):
    with (folder / "data/trajectory.csv").open() as stream:
        last = list(csv.DictReader(stream))[-1]
    if (int(last["cycle"]), int(last["live"])) != (window["last_cycle"], window["live_weights"]):
        raise ValueError("Export included a different accepted endpoint")
    documents = {}
    author = re.search(r"(?m)^Author:\s*([^\n]+)", run("pdfinfo", folder / "report.pdf"))[1].strip()
    for name in ("report.pdf", "slides.pdf"):
        pdf = folder / name
        info, body = run("pdfinfo", pdf), run("pdftotext", "-layout", pdf, "-")
        documents[name] = int(re.search(r"(?m)^Pages:\s+(\d+)$", info)[1])
        body = " ".join(body.split())
        link_page = "1" if name == "report.pdf" else str(documents[name])
        first_page = " ".join(run("pdftotext", "-f", "1", "-l", "1", pdf, "-").split())
        if (documents[name] < 1
                or author not in first_page or PROJECT_URL not in run("pdfinfo", "-f", link_page, "-l", link_page, "-url", pdf)
                or any(word not in body for word in ("MobileNetV5", "К концу прогона", f"{100 * float(last['top1']):.2f}".replace(".", ","),
                                                     f"{float(last['compression']):.2f}".replace(".", ",")))
                or "{{" in body):
            raise ValueError(f"Unexpected pages or missing final measurements in {name}")
    with zipfile.ZipFile(folder / "slides.pptx") as deck:
        if deck.testzip() or len([name for name in deck.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)]) != documents["slides.pdf"]:
            raise ValueError("The editable slide deck is incomplete")
        last_slide = f"slide{documents['slides.pdf']}.xml"
        rels = ET.fromstring(deck.read(f"ppt/slides/_rels/{last_slide}.rels"))
        links = {r.get("Id") for r in rels if r.get("Target") == PROJECT_URL and r.get("TargetMode") == "External"}
        slide = ET.fromstring(deck.read(f"ppt/slides/{last_slide}"))
        rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
        cover = " ".join(ET.fromstring(deck.read("ppt/slides/slide1.xml")).itertext())
        if (author not in cover or author not in " ".join(slide.itertext())
                or not any(link.get(rid) in links for link in slide.findall(".//{*}hlinkClick"))):
            raise ValueError("The editable deck lost its cover author or final repository link")


def rebuild(campaign, cutoff, preview):
    window = measurement(campaign, cutoff)
    if preview is None:
        registration = read(campaign / "settings.json")["sustained_window"]
        if time.time() < DEADLINE or cutoff["as_of"] != DEADLINE or registration["deadline"] != DEADLINE or registration["started_at"] != window["start"]:
            raise ValueError("Publication requires the registered December 18 cutoff")
    with tempfile.TemporaryDirectory() as tmp:
        checkout, work = Path(tmp) / "public", Path(tmp) / "submission"
        public = checkout / "submission"
        if preview is None:
            run("git", "clone", "--quiet", "--single-branch", "--branch", "main", REMOTE, checkout)
        else:
            shutil.copytree(ROOT / "runs/public_submission/submission", public)
        previous = public / "data/defense_window.json"
        if preview is None and previous.is_file() and read(previous) == window:
            check_documents(public, window)
            return run("git", "rev-parse", "HEAD", cwd=checkout).strip()
        # Preserve the public student's manuscript; execute the reviewed local builder.
        shutil.copytree(public, work)
        for name in ("build.py", "figures.py"):
            shutil.copyfile(ROOT / "submission" / name, work / name)
        run(sys.executable, ROOT / "submission/export_measurements.py", "--campaign", campaign, "--runs", ROOT / "runs",
            "--diagnostics", campaign.parent, "--through-cycle", str(window["last_cycle"]), "--out", work / "data")
        (work / "data/defense_window.json").write_text(json.dumps(window, indent=2) + "\n")
        stamp = datetime.fromtimestamp(window["end"], ZoneInfo("Europe/Moscow"))
        if stamp.month != 12:
            raise ValueError("Expected the December reporting interval")
        author = re.search(r"(?m)^Author:\s*([^\n]+)", run("pdfinfo", public / "report.pdf"))[1].strip()
        run(sys.executable, work / "build.py", "--date", f"{stamp.day} декабря {stamp.year} года", "--author", author)
        check_documents(work, window)
        if preview is not None:
            preview.mkdir(parents=True, exist_ok=True)
        for name in RESULTS:
            target = (preview if preview is not None else public) / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(work / name, target)
        if preview is not None:
            return str(preview)
        run("git", "add", "--", *(f"submission/{name}" for name in RESULTS), cwd=checkout)
        run("git", "diff", "--cached", "--check", cwd=checkout)
        run("git", "-c", "user.name=ZeusThunderer", "-c", "user.email=71260558+ZeusThunderer@users.noreply.github.com",
            "commit", "-qm", "Update the defense materials with the accepted December 18 measurements", cwd=checkout)
        revision = run("git", "rev-parse", "HEAD", cwd=checkout).strip()
        run("git", "push", "origin", "HEAD:refs/heads/main", cwd=checkout)
        run("git", "fetch", "--quiet", "origin", "main", cwd=checkout)
        if run("git", "rev-parse", "origin/main", cwd=checkout).strip() != revision:
            raise RuntimeError("The published revision changed during verification")
        for name in RESULTS:
            data = subprocess.check_output(["git", "show", f"origin/main:submission/{name}"], cwd=checkout)
            if hashlib.sha256(data).digest() != hashlib.sha256((work / name).read_bytes()).digest():
                raise RuntimeError(f"Published file differs from the verified build: {name}")
        return revision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--cutoff", required=True, type=Path)
    parser.add_argument("--preview", type=Path, help="Build and check locally, without publication")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    print(rebuild(args.campaign, read(args.cutoff), args.preview))
