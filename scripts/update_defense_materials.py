"""Build the defense files from the last accepted checkpoint at the registered cutoff."""
import argparse
import csv
import hashlib
import json
import math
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

from fast_pruning import record
from pruning_bounded import accepted_by
from pruning_sustained import recipe_digest

ROOT = Path(__file__).resolve().parents[1]
PROJECT_URL = "https://github.com/ZeusThunderer/mobilenetv5-pruning"
REMOTE = PROJECT_URL + ".git"
DEADLINE = datetime.fromisoformat("2026-12-18T20:00:00+03:00").timestamp()
RESULTS = ("data/trajectory.csv", "data/defense_window.json", "figures/accuracy.png", "figures/pace.png",
           "report.pdf", "slides.pdf", "slides.pptx")
OFFICIAL = Path("bounded_pruning/official_validation.json")
CHECKPOINT_RELEASE = PROJECT_URL + "/releases/tag/checkpoint-c386-step1031750"
DESKTOP_NAME = "Закиров Тимур - Прунинг MobileNetV5 - 18 декабря.zip"
DOCUMENTS = ("report.pdf", "slides.pdf", "slides.pptx")
FIGURE_INPUTS = ("figures.py", "data/december_window.json", "data/linearity.csv", "data/matched_train.csv", "data/single_cut.csv")
DIAGNOSTIC_STAGES = {"gradient-comparison": ("gradient-signs.csv", "gradient-cut-overlap.csv"),
                     "event-linearity": ("event-linearity.csv", "live-gradient-window.csv"),
                     "return-ablation": ("return-moments.csv", "return-ablation.csv"),
                     "low-lr-recovery": ("c393_lr_comparison.csv",),
                     "holdout-repeatability": ("holdout-repeatability.csv",)}
DIAGNOSTIC_SOURCE_CYCLES = {"low-lr-recovery": 393, "holdout-repeatability": 394}


def read(path):
    return json.loads(path.read_bytes())


def run(*args, cwd=None, env=None):
    return subprocess.check_output(args, cwd=cwd, env=env, text=True)


def final_measurements(campaign, state):
    """Report confirmed checkpoints by three-check minimum and the last local comparison."""
    proof = state.get("deadline_policy", {}).get("progressive", {})
    if not proof.get("final_v1"):
        return {}
    from pruning_final import LIMITS

    if state["cycle"] <= 429 or proof["paired_scope"] != "terminal_trajectory_only":
        raise ValueError("Invalid final campaign evidence")
    best = {}
    for cycle in range(429, state["cycle"] + 1):
        directory = campaign / f"cycle_{cycle:03d}"
        row = read(directory / "accepted.json")
        current = row["deadline_policy"]["progressive"]
        if cycle == 429:
            attempt = directory / "progressive_v3/progressive_attempt_1.json"
        else:
            terminal = current["chain"][-1]
            if "refit" in current:
                count = len(current["chain"])
                valid_label = 1 <= count <= 4 and re.fullmatch(rf"fit{count}_[0-9]+", terminal["label"])
            else:
                valid_label = terminal["label"] in {"primary1", "primary2", "primary3", "primary4", "reserve", "light"}
            if (not current.get("final_v1") or terminal["provisional"]
                    or terminal["decision_sha256"] != current["decision_sha256"]
                    or not valid_label):
                raise ValueError("A provisional trajectory cannot enter the defense report")
            attempt = directory / f"final_v1_{terminal['label']}/progressive_attempt_0.json"
        decision = read(attempt)
        candidate = decision["candidate"]
        window = candidate["window"]
        if (recipe_digest(decision) != current["decision_sha256"] or decision["passed"] is not True
                or decision.get("provisional") or candidate["checkpoint"] != row["checkpoint"]
                or len(decision["paired"]) != 3 or not all(
                    pair["passed"] and pair["ce_gap"] <= .0050000001 and pair["top1_gap"] >= -.0050000001
                    for pair in decision["paired"])
                or len(window) != 3 or window[-1] != row["holdout"] or row["cycle"] != cycle
                or cycle == state["cycle"] and row != state):
            raise ValueError("The reported checkpoint differs from its paired decision")
        minimum = min(observation["top1"] for observation in window)
        if (not LIMITS["three_pp"] <= minimum <= row["holdout"]["top1"]
                or cycle > 429 and minimum != terminal["min_top1"]):
            raise ValueError("Invalid quality tier evidence")
        for key, floor in LIMITS.items():
            if minimum >= floor and (key not in best or row["live_weights"] < best[key]["live_weights"]):
                best[key] = {**row, "min_top1": minimum}
    if best.keys() != LIMITS.keys() or {key: row["checkpoint"] for key, row in best.items()} != proof["best"]:
        raise ValueError("The reported quality tiers differ from the frozen confirmations")
    tiers = [{"floor": floor, "cycle": best[key]["cycle"], "compression": best[key]["compression"],
              "min_top1": best[key]["min_top1"], "top1": best[key]["holdout"]["top1"]} for key, floor in LIMITS.items()]
    block = {"cycle": state["cycle"], "trajectories": len(proof["chain"]), "net_removed": state["net_removed"],
             "terminal_cuts": decision["stage"]["cuts"], "terminal_pairs": decision["paired"]}
    return {"quality_tiers": tiers, "final_block": block}


def measurement(campaign, cutoff):
    state = accepted_by(campaign, read(campaign / "accepted.json"), cutoff["as_of"])
    w = cutoff["goal_window"]
    before = accepted_by(campaign, state, w["started_at"])
    if ((state["cycle"], state["checkpoint"], state["live_weights"], state["holdout"]) !=
            (cutoff["cycle"], cutoff["checkpoint"], cutoff["live_weights"], cutoff["holdout"])
            or before["live_weights"] - state["live_weights"] != w["net"] or before["cycle"] != w["first_parent_cycle"]
            or w["calendar_seconds"] != cutoff["as_of"] - w["started_at"] or w["calendar_seconds"] <= 0):
        raise ValueError("The cutoff receipt and accepted checkpoint history disagree")
    window = {"start": w["started_at"], "end": cutoff["as_of"], "deadline": DEADLINE,
              "first_cycle": before["cycle"], "last_cycle": state["cycle"],
              "live_weights": state["live_weights"], "net_removed": w["net"], "hours": w["calendar_seconds"] / 3600,
              "per_hour": w["net"] * 3600 / w["calendar_seconds"]}
    window.update(final_measurements(campaign, state))
    sustained = state.get("deadline_policy", {}).get("sustained", {})
    if "registration_sha256" in sustained:
        window["sustained"] = {key: sustained[key] for key in ("phase", "qualified_windows", "feasible_milestone")}
    return window


def frozen_model_sha256(cutoff):
    with (Path(cutoff["checkpoint"]) / "model.pt").open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_official(result, cutoff, *, model_sha256=None):
    digest = result.get("model_sha256")
    if (result.get("cutoff") != cutoff["as_of"] or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None or model_sha256 is not None and digest != model_sha256
            or "cycle" in result and result["cycle"] != cutoff["cycle"]):
        raise ValueError("Official validation belongs to a different checkpoint or cutoff")
    if (result["split"] != "val" or result["precision"] != "bf16" or result["n"] != 50000
            or result["step"] != cutoff["step"] or result["compression"] != cutoff["compression"]
            or not 0 <= result["top1"] <= result["top5"] <= 1
            or not math.isfinite(result["loss"]) or result["loss"] <= 0):
        raise ValueError("Invalid official validation measurement")


def earlier_cutoff_evaluation(campaign, cutoff, result):
    cycle = result.get("cycle")
    if type(cycle) is not int or cycle >= cutoff["cycle"] or result.get("cutoff") != cutoff["as_of"]:
        return False
    previous = read(campaign / f"cycle_{cycle:03d}" / "accepted.json")
    current = read(campaign / "accepted.json")
    if (previous["cycle"] != cycle or not 0 < previous["accepted_at"] <= cutoff["as_of"]
            or accepted_by(campaign, current, previous["accepted_at"]) != previous):
        raise ValueError("The earlier official result is outside the cutoff checkpoint history")
    check_official(result, {**previous, "as_of": cutoff["as_of"]}, model_sha256=frozen_model_sha256(previous))
    return True


def evaluate_frozen(campaign, cutoff):
    if cutoff["as_of"] != DEADLINE or time.time() < DEADLINE:
        raise ValueError("The cutoff must pass before official ImageNet evaluation")
    measurement(campaign, cutoff)
    checkpoint = Path(cutoff["checkpoint"])
    digest = frozen_model_sha256(cutoff)
    path = campaign / OFFICIAL
    identity = {"model_sha256": digest, "cutoff": cutoff["as_of"], "cycle": cutoff["cycle"]}
    if path.is_file():
        result = read(path)
        if not earlier_cutoff_evaluation(campaign, cutoff, result):
            check_official(result, cutoff, model_sha256=digest)
            return result
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / "evaluation.json"
        run(sys.executable, ROOT / "scripts/eval_ckpt.py", "--ckpt", checkpoint, "--split", "val", "--device",
            "cuda:0", "--precision", "bf16", "--output", output)
        result = {**read(output), **identity}
        check_official(result, cutoff, model_sha256=digest)
        record(path, result)
    return result


def check_documents(folder, window):
    with (folder / "data/trajectory.csv").open() as stream:
        last = list(csv.DictReader(stream))[-1]
    if (int(last["cycle"]), int(last["live"])) != (window["last_cycle"], window["live_weights"]):
        raise ValueError("Export included a different accepted endpoint")
    documents = {}
    author = re.search(r"(?m)^Author:\s*([^\n]+)", run("pdfinfo", folder / "report.pdf"))[1].strip()
    official = window.get("official_validation")
    tiers = window.get("quality_tiers", [])
    tier_values = {f"{item['floor'] * 100:.2f}".replace(".", ",") for item in tiers}
    closing = ("К концу прогона",) if official else ("На дату отчёта", "Прунинг продолжается.")
    for name in ("report.pdf", "slides.pdf"):
        pdf = folder / name
        info, body = run("pdfinfo", pdf), run("pdftotext", "-layout", pdf, "-")
        documents[name] = int(re.search(r"(?m)^Pages:\s+(\d+)$", info)[1])
        body = " ".join(body.split())
        link_page = "1" if name == "report.pdf" else str(documents[name])
        first_page = " ".join(run("pdftotext", "-f", "1", "-l", "1", pdf, "-").split())
        if (documents[name] < 1
                or author not in first_page or PROJECT_URL not in run("pdfinfo", "-f", link_page, "-l", link_page, "-url", pdf)
                or any(word not in body for word in ("MobileNetV5", *closing, f"{100 * float(last['top1']):.2f}".replace(".", ","),
                                                     f"{float(last['compression']):.2f}".replace(".", ",")))
                or official and f"{100 * official['top1']:.2f}".replace(".", ",") not in body
                or any(value not in body for value in tier_values)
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
        if tiers:
            comparison = ET.fromstring(deck.read(f"ppt/slides/slide{documents['slides.pdf'] - 1}.xml"))
            table = comparison.find(".//{*}tbl")
            if table is None or any(value not in " ".join(table.itertext()) for value in tier_values):
                raise ValueError("The editable deck lost the comparison of quality thresholds")


def make_desktop_archive(folder, cutoff, desktop):
    paths = [folder / name for name in DOCUMENTS]
    paths.extend(folder / name for name in FIGURE_INPUTS if not name.endswith(".csv") and (folder / name).is_file())
    paths.extend(sorted(p for p in (folder / "figures").glob("*.png") if p.is_file()))
    paths.extend(sorted(p for p in (folder / "data").glob("*.csv") if p.is_file()))
    validation = folder / "data/defense_window.json"
    official = None
    if validation.is_file():
        paths.append(validation)
        official = read(validation).get("official_validation")
    cycle = cutoff["cycle"]
    if official is None:
        target = desktop / f"Закиров Тимур - Прунинг MobileNetV5 - C{cycle} черновик.zip"
        opening = f"Сейчас принят C{cycle}. "
        status = "Прунинг ещё идёт. К защите обновлю отчёт и презентацию по последнему принятому результату.\n\n"
    else:
        if cutoff["as_of"] != DEADLINE:
            raise ValueError("The final archive needs the registered December 18 cutoff")
        check_official(official, cutoff)
        target = desktop / DESKTOP_NAME
        opening = f"К защите закончил прогон. В итоговый отчёт вошёл цикл {cycle}. "
        score = f"{100 * official['top1']:.2f}".replace(".", ",")
        status = f"На официальной выборке ImageNet получилось {score}% top-1.\n\n"
    compression = f"{cutoff['compression']:.2f}".replace(".", ",")
    top1 = f"{100 * cutoff['holdout']['top1']:.2f}".replace(".", ",")
    message = (
        f"Влад, добрый день!\n\n{opening}"
        f"Сжатие по числу весов — {compression}×, top-1 на holdout — {top1}%.\n\n"
        f"{status}Отчёт, презентация и графики в архиве. Ссылка на репозиторий\n{PROJECT_URL}\n\n"
        f"Чекпоинт C386, от которого продолжил работу\n{CHECKPOINT_RELEASE}\n\nЗакиров Тимур\n"
    )
    names = {path.relative_to(folder).as_posix() for path in paths} | {"message.txt"}

    def verify_archive(path):
        with zipfile.ZipFile(path) as archive:
            members = archive.namelist()
            if archive.testzip() is not None or len(members) != len(names) or set(members) != names:
                raise ValueError("Invalid Windows submission archive")

    with tempfile.TemporaryDirectory(dir=desktop) as temp:
        stage = Path(temp) / target.name
        with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("message.txt", message)
            for path in paths:
                archive.write(path, path.relative_to(folder))
        verify_archive(stage)
        with stage.open("rb+") as file:
            os.fsync(file.fileno())
        stage.replace(target)
        verify_archive(target)
    return target


def completed_diagnostics(directory, *, through_cycle=None):
    results = {}
    if directory is not None:
        for stage, names in DIAGNOSTIC_STAGES.items():
            if through_cycle is not None and through_cycle < DIAGNOSTIC_SOURCE_CYCLES.get(stage, 0):
                continue
            path = directory / f"{stage}_complete.json"
            if not path.is_file():
                continue
            receipt = read(path)
            seconds = receipt["seconds"]
            if not math.isfinite(seconds) or seconds <= 0 or any(not (directory / name).is_file() for name in names):
                raise ValueError(f"Incomplete diagnostic receipt for {stage}")
            files = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}
            if receipt.get("files", files) != files:
                raise ValueError(f"Diagnostic files differ from their receipt for {stage}")
            results[stage] = {"seconds": seconds, "files": files}
    return results


def verify_anonymous_documents(folder, revision):
    for name in DOCUMENTS:
        url = f"https://raw.githubusercontent.com/ZeusThunderer/mobilenetv5-pruning/{revision}/submission/{name}"
        data = subprocess.check_output(["curl", "-q", "--fail", "--silent", "--show-error",
                                        "--retry", "2", "--max-time", "90", url])
        if data != (folder / name).read_bytes():
            raise RuntimeError(f"Anonymous download differs from the verified build: {name}")


def rebuild(campaign, cutoff, preview, *, diagnostics=None, desktop=None, publish=False):
    if preview is None and not publish and desktop is None:
        raise ValueError("The local final build requires a desktop destination")
    if preview is not None and publish:
        raise ValueError("A preview cannot be published")
    window = measurement(campaign, cutoff)
    if stages := completed_diagnostics(diagnostics, through_cycle=window["last_cycle"]):
        window["diagnostics"] = stages
    if preview is None:
        registration = read(campaign / "settings.json")["sustained_window"]
        if time.time() < DEADLINE or cutoff["as_of"] != DEADLINE or registration["started_at"] != window["start"]:
            raise ValueError("The final build requires the registered December 18 cutoff")
        official = read(campaign / OFFICIAL)
        check_official(official, cutoff, model_sha256=frozen_model_sha256(cutoff))
        window["official_validation"] = official
    with tempfile.TemporaryDirectory() as tmp:
        checkout, work = Path(tmp) / "public", Path(tmp) / "submission"
        public = checkout / "submission"
        template = ROOT / "runs/public_submission/submission"
        if not all((template / name).is_file() for name in ("report.pdf", "report-header.tex", "slides-header.tex")):
            template = ROOT / "submission"
        shutil.copytree(template, work)
        diagnostic_files = []
        for stage, names in DIAGNOSTIC_STAGES.items():
            for name in names:
                target = work / "data" / name
                if stage in stages:
                    shutil.copyfile(diagnostics / name, target)
                    diagnostic_files.append(f"data/{name}")
                else:
                    target.unlink(missing_ok=True)
        for stage, figure in (("low-lr-recovery", "c393_lr_comparison"), ("holdout-repeatability", "holdout-repeatability")):
            if stage not in stages:
                (work / "figures" / f"{figure}.png").unlink(missing_ok=True)
        sources = ("build.py", "figures.py", "report.md", "slides.md")
        for name in sources:
            shutil.copyfile(ROOT / "submission" / name, work / name)
        run(sys.executable, ROOT / "submission/export_measurements.py", "--campaign", campaign, "--runs", ROOT / "runs",
            "--diagnostics", campaign.parent, "--through-cycle", str(window["last_cycle"]), "--out", work / "data")
        (work / "data/defense_window.json").write_text(json.dumps(window, indent=2) + "\n")
        stamp = datetime.fromtimestamp(window["end"], ZoneInfo("Europe/Moscow"))
        if stamp.month != 12:
            raise ValueError("Expected the December reporting interval")
        author = re.search(r"(?m)^Author:\s*([^\n]+)", run("pdfinfo", template / "report.pdf"))[1].strip()
        tex = Path(tmp) / "tex"
        tex.mkdir()
        mpl = Path(tmp) / "matplotlib"
        mpl.mkdir()
        build_env = {**os.environ, "TEXMFCACHE": str(tex), "TEXMFVAR": str(tex), "MPLCONFIGDIR": str(mpl)}
        run(sys.executable, work / "build.py", "--date", f"{stamp.day} декабря {stamp.year} года",
            "--author", author, env=build_env)
        check_documents(work, window)
        if desktop is not None:
            archive = make_desktop_archive(work, cutoff, desktop)
            if preview is None and not publish:
                return str(archive)
        if preview is not None:
            preview.mkdir(parents=True, exist_ok=True)
        else:
            run("git", "clone", "--quiet", "--single-branch", "--branch", "main", REMOTE, checkout)
            previous = public / "data/defense_window.json"
            if previous.is_file() and read(previous) == window:
                check_documents(public, window)
                revision = run("git", "rev-parse", "HEAD", cwd=checkout).strip()
                verify_anonymous_documents(public, revision)
                return revision
        figures = sorted(p.relative_to(work).as_posix() for p in (work / "figures").glob("*.png"))
        outputs = list(dict.fromkeys((*RESULTS, *figures, *diagnostic_files)))
        files = [*outputs, *FIGURE_INPUTS] if preview is not None else [*outputs, *sources]
        for name in files:
            target = (preview if preview is not None else public) / name
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(work / name, target)
        if preview is not None:
            return str(preview)
        run("git", "add", "--", *(f"submission/{name}" for name in files), cwd=checkout)
        run("git", "diff", "--cached", "--check", cwd=checkout)
        run("git", "-c", "user.name=ZeusThunderer", "-c", "user.email=71260558+ZeusThunderer@users.noreply.github.com",
            "commit", "-qm", "Update the defense materials with the accepted December 18 measurements", cwd=checkout)
        revision = run("git", "rev-parse", "HEAD", cwd=checkout).strip()
        run("git", "push", "origin", "HEAD:refs/heads/main", cwd=checkout)
        run("git", "fetch", "--quiet", "origin", "main", cwd=checkout)
        if run("git", "rev-parse", "origin/main", cwd=checkout).strip() != revision:
            raise RuntimeError("The published revision changed during verification")
        for name in files:
            data = subprocess.check_output(["git", "show", f"origin/main:submission/{name}"], cwd=checkout)
            if hashlib.sha256(data).digest() != hashlib.sha256((work / name).read_bytes()).digest():
                raise RuntimeError(f"Published file differs from the verified build: {name}")
        verify_anonymous_documents(work, revision)
        return revision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--cutoff", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", type=Path, help="Build and check an interim snapshot locally")
    mode.add_argument("--evaluate", action="store_true", help="Evaluate only the frozen official validation split")
    mode.add_argument("--local-final", action="store_true", help="Build the verified final ZIP on the desktop")
    mode.add_argument("--publish", action="store_true", help="Publish the verified final files to GitHub")
    parser.add_argument("--diagnostics", type=Path, help="Directory with the verified December diagnostic CSVs")
    parser.add_argument("--desktop", type=Path, help="Write the verified submission ZIP in this directory")
    args = parser.parse_args()
    if args.local_final and args.desktop is None:
        parser.error("--local-final requires --desktop")
    if args.evaluate:
        print(evaluate_frozen(args.campaign, read(args.cutoff)))
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        print(rebuild(args.campaign, read(args.cutoff), args.preview, diagnostics=args.diagnostics, desktop=args.desktop,
                      publish=args.publish))
