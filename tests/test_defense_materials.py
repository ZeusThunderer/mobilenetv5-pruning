import hashlib
import importlib
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest


@pytest.fixture
def publisher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("update_defense_materials")


def test_defense_cutoff_agrees_across_timer_service_worker_and_keepalive(publisher):
    scripts = Path(publisher.__file__).parent
    systemd = scripts / "systemd"
    cutoff = datetime(2026, 12, 19, 9, 30, tzinfo=ZoneInfo("Europe/Moscow"))
    epoch = int(cutoff.timestamp())
    timer = (systemd / "efficient-nn-defense-cutoff.timer").read_text().splitlines()
    service = (systemd / "efficient-nn-defense-cutoff.service").read_text().splitlines()
    keepalive = (scripts / "windows/pruning_keepalive.ps1").read_text().splitlines()

    assert importlib.import_module("lamp_freeze").FREEZE == epoch
    assert f"OnCalendar={cutoff:%Y-%m-%d %H:%M:%S} {cutoff.tzinfo.key}" in timer
    assert "OnStartupSec=2min" in timer and "Persistent=true" in timer
    condition = next(line for line in service if line.startswith("ExecCondition="))
    snapshot = next(line for line in service if "--save-cutoff" in line)
    final = next(line for line in service if "--evaluate" in line)
    assert condition.endswith(f"-ge {epoch}'")
    assert snapshot.endswith(f"--cutoff-at {epoch}'")
    assert final.endswith(f"--cutoff-at {epoch}'")
    assert all(flag not in str(service) for flag in ("--desktop", "--local-final", "--publish"))
    assert f"$defenseCutoff = {epoch}" in keepalive


def test_official_eval_is_frozen_and_reused_on_publisher_retry(publisher, tmp_path, monkeypatch):
    cycle = tmp_path / "c386"
    cycle.mkdir()
    (cycle / "model.pt").write_bytes(b"accepted model")
    cutoff = {"as_of": publisher.DEADLINE, "cycle": 386, "step": 1031750, "compression": 2.45, "checkpoint": str(cycle)}
    now = [publisher.DEADLINE - 1]
    monkeypatch.setattr(publisher.time, "time", lambda: now[0])
    monkeypatch.setattr(publisher, "measurement", lambda *args: {})
    calls = []

    def run(*cmd):
        data = {"top1": .781, "top5": .92, "loss": .8221, "n": 50000, "step": 1031750,
                "compression": 2.45, "split": "val", "precision": "bf16", "size": 224, "crop_pct": 1.0, "sec": 125.}
        assert "--split" in cmd and cmd[cmd.index("--split") + 1] == "val"
        publisher.record(Path(cmd[cmd.index("--output") + 1]), data)
        calls.append(cmd)

    monkeypatch.setattr(publisher, "run", run)
    with pytest.raises(ValueError, match="cutoff"):
        publisher.evaluate_frozen(tmp_path, cutoff)
    now[0] += 1
    with pytest.raises(ValueError, match="cutoff"):
        publisher.evaluate_frozen(tmp_path, {**cutoff, "as_of": publisher.DEADLINE - 5 * 3600})
    result = publisher.evaluate_frozen(tmp_path, cutoff)
    assert publisher.evaluate_frozen(tmp_path, cutoff) == result
    assert len(calls) == 1
    (cycle / "model.pt").write_bytes(b"different model")
    with pytest.raises(ValueError, match="different checkpoint"):
        publisher.evaluate_frozen(tmp_path, cutoff)


def test_official_eval_retries_when_cutoff_recovers_a_newer_accepted_checkpoint(publisher, tmp_path, monkeypatch):
    deadline = publisher.DEADLINE
    parent, child = tmp_path / "c408", tmp_path / "c409"
    for model in (parent, child):
        model.mkdir()
        (model / "model.pt").write_text(model.name)
    older = {"cycle": 408, "step": 1111750, "compression": 2.5685, "checkpoint": str(parent), "accepted_at": deadline - 120}
    newer = {"cycle": 409, "step": 1114750, "compression": 2.5700, "checkpoint": str(child), "accepted_at": deadline - 30}
    cursor = tmp_path / "accepted.json"
    history = tmp_path / "cycle_408"
    history.mkdir()
    publisher.record(history / "accepted.json", older)
    publisher.record(cursor, older)
    monkeypatch.setattr(publisher.time, "time", lambda: deadline + 60)
    monkeypatch.setattr(publisher, "measurement", lambda *_: {})
    calls = []

    def run(*cmd):
        source = cmd[cmd.index("--ckpt") + 1]
        selected = older if source == parent else newer
        calls.append(source)
        publisher.record(Path(cmd[cmd.index("--output") + 1]),
                         {"top1": .78, "top5": .92, "loss": .84, "n": 49999 if len(calls) == 2 else 50000,
                          "step": selected["step"], "compression": selected["compression"], "split": "val", "precision": "bf16"})

    monkeypatch.setattr(publisher, "run", run)
    first = publisher.evaluate_frozen(tmp_path, {**older, "as_of": deadline})
    assert first["cycle"] == 408
    publisher.record(cursor, newer)
    cutoff = {**newer, "as_of": deadline}
    with pytest.raises(ValueError, match="Invalid official validation"):
        publisher.evaluate_frozen(tmp_path, cutoff)
    assert publisher.read(tmp_path / publisher.OFFICIAL) == first
    second = publisher.evaluate_frozen(tmp_path, cutoff)
    assert second["cycle"] == 409 and second["n"] == 50000
    assert publisher.evaluate_frozen(tmp_path, cutoff) == second
    assert calls == [parent, child, child]


def test_defense_publishes_only_complete_diagnostic_stages(publisher, tmp_path):
    (tmp_path / "event-linearity.csv").write_text("partial")
    gradient = ("gradient-signs.csv", "gradient-cut-overlap.csv")
    for name in gradient:
        (tmp_path / name).write_text("verified")
    publisher.record(tmp_path / "gradient-comparison_complete.json", {"seconds": 900.})
    stages = publisher.completed_diagnostics(tmp_path)
    assert set(stages) == {"gradient-comparison"}
    assert stages["gradient-comparison"]["seconds"] == 900.
    assert set(stages["gradient-comparison"]["files"]) == set(gradient)
    publisher.record(tmp_path / "event-linearity_complete.json", {"seconds": 500.})
    with pytest.raises(ValueError, match="event-linearity"):
        publisher.completed_diagnostics(tmp_path)


@pytest.mark.parametrize(("stage", "filename", "cycle"), [
    ("low-lr-recovery", "c393_lr_comparison.csv", 393),
    ("holdout-repeatability", "holdout-repeatability.csv", 394),
])
def test_defense_includes_sealed_checkpoint_diagnostics_from_their_source_cycle(publisher, tmp_path, stage, filename, cycle):
    snapshot = tmp_path / filename
    snapshot.write_text("series,offset,top1,cross_entropy\nmoving_low,3500,0.8369,0.632229\n")
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    publisher.record(tmp_path / f"{stage}_complete.json", {"seconds": 3625.4, "files": {snapshot.name: digest}})

    assert publisher.completed_diagnostics(tmp_path, through_cycle=cycle - 1) == {}
    assert publisher.completed_diagnostics(tmp_path, through_cycle=cycle) == {
        stage: {"seconds": 3625.4, "files": {snapshot.name: digest}},
    }
    snapshot.write_text("a different measurement\n")
    with pytest.raises(ValueError, match=stage):
        publisher.completed_diagnostics(tmp_path, through_cycle=cycle + 1)


@pytest.mark.parametrize("final", [False, True])
def test_desktop_archive_labels_snapshots_and_preserves_a_final_archive(publisher, tmp_path, final):
    folder, desktop = tmp_path / "build", tmp_path / "desktop"
    (folder / "data").mkdir(parents=True)
    desktop.mkdir()
    existing = desktop / publisher.DESKTOP_NAME
    existing.write_bytes(b"previous final archive")
    cutoff = {"cycle": 392, "as_of": publisher.DEADLINE - (0 if final else 3600),
              "step": 1051250, "compression": 2.51456, "holdout": {"top1": .8369}}
    for name in publisher.DOCUMENTS:
        (folder / name).write_bytes(b"verified document")
    for name in publisher.FIGURE_INPUTS:
        (folder / name).write_bytes(b"chart source")
    window = {"last_cycle": 392}
    if final:
        window["official_validation"] = {"split": "val", "precision": "bf16", "n": 50000, "step": cutoff["step"],
                                         "compression": cutoff["compression"], "top1": .8123, "top5": .9601, "loss": .7123,
                                         "cutoff": cutoff["as_of"], "model_sha256": "a" * 64}
    publisher.record(folder / "data/defense_window.json", window)

    path = publisher.make_desktop_archive(folder, cutoff, desktop)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        message = archive.read("message.txt").decode()
        assert set(publisher.DOCUMENTS) <= set(archive.namelist())
        assert all(archive.read(name) == b"chart source" for name in publisher.FIGURE_INPUTS)
    if final:
        assert path == existing
        assert "К защите закончил прогон" in message and "81,23% top-1" in message
    else:
        assert path.name == "Закиров Тимур - Прунинг MobileNetV5 - C392 черновик.zip"
        assert existing.read_bytes() == b"previous final archive"
        assert "Сейчас принят C392" in message and "Прунинг ещё идёт" in message
        assert "К защите закончил прогон" not in message and "официальной выборке" not in message
    assert publisher.PROJECT_URL in message and "Закиров Тимур" in message


@pytest.mark.parametrize("cached_template", [False, True])
@pytest.mark.parametrize("publish", [False, True])
def test_final_desktop_archive_is_ready_with_no_network_access(publisher, tmp_path, monkeypatch, cached_template, publish):
    root = tmp_path / "project"
    source = root / "submission"
    source.mkdir(parents=True)
    template = root / "runs/public_submission/submission" if cached_template else source
    (template / "data").mkdir(parents=True)
    (template / "report.pdf").write_bytes(b"local template")
    for name in ("report-header.tex", "slides-header.tex"):
        (template / name).write_text("local header")
    for name in ("build.py", "figures.py", "report.md", "slides.md"):
        (source / name).write_text("local source")
    campaign, desktop = tmp_path / "campaign", tmp_path / "desktop"
    campaign.mkdir()
    desktop.mkdir()
    checkpoint = campaign / "frozen"
    checkpoint.mkdir()
    (checkpoint / "model.pt").write_bytes(b"frozen model")
    start = publisher.DEADLINE - 10 * 3600
    cutoff = {"cycle": 396, "as_of": publisher.DEADLINE, "step": 1069750,
              "checkpoint": str(checkpoint), "compression": 2.54, "holdout": {"top1": .8375}}
    official = {"split": "val", "precision": "bf16", "n": 50000, "step": cutoff["step"],
                "compression": cutoff["compression"], "top1": .82, "top5": .96, "loss": .71,
                "cutoff": cutoff["as_of"], "model_sha256": hashlib.sha256(b"frozen model").hexdigest()}
    (campaign / publisher.OFFICIAL).parent.mkdir()
    publisher.record(campaign / publisher.OFFICIAL, official)
    publisher.record(campaign / "settings.json", {"sustained_window": {"started_at": start}})
    window = {"start": start, "end": publisher.DEADLINE, "last_cycle": 396}
    archive_path = desktop / publisher.DESKTOP_NAME
    monkeypatch.setattr(publisher, "ROOT", root)
    monkeypatch.setattr(publisher.time, "time", lambda: publisher.DEADLINE + 1)
    monkeypatch.setattr(publisher, "measurement", lambda *a: window.copy())
    monkeypatch.setattr(publisher, "check_documents", lambda *a: None)

    def run(*args, **kwargs):
        if args[0] == "pdfinfo":
            assert args[1] == template / "report.pdf"
            return "Author: Закиров Тимур\n"
        if args[0] == sys.executable:
            work = args[1].parent
            if args[1].name == "build.py":
                for name in publisher.DOCUMENTS:
                    (work / name).write_bytes(b"frozen document")
            return ""
        assert publish and args[:2] == ("git", "clone") and archive_path.is_file()
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(publisher, "run", run)
    with pytest.raises(ValueError, match="requires the registered December 18 cutoff"):
        publisher.rebuild(campaign, {**cutoff, "as_of": publisher.DEADLINE - 1}, preview=None, desktop=desktop,
                          publish=publish)
    assert not archive_path.exists()
    for changed in ({key: value for key, value in official.items() if key != "model_sha256"},
                    {**official, "model_sha256": "a" * 64}, {**official, "cutoff": cutoff["as_of"] - 1}):
        publisher.record(campaign / publisher.OFFICIAL, changed)
        with pytest.raises(ValueError, match="different checkpoint or cutoff"):
            publisher.rebuild(campaign, cutoff, preview=None, desktop=desktop, publish=publish)
        assert not archive_path.exists()
    publisher.record(campaign / publisher.OFFICIAL, official)
    if publish:
        with pytest.raises(subprocess.CalledProcessError):
            publisher.rebuild(campaign, cutoff, preview=None, desktop=desktop, publish=True)
    else:
        assert publisher.rebuild(campaign, cutoff, preview=None, desktop=desktop) == str(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert all(archive.read(name) == b"frozen document" for name in publisher.DOCUMENTS)
        assert "82,00% top-1" in archive.read("message.txt").decode()


@pytest.mark.parametrize("final", [False, True])
def test_defense_calendar_plot_uses_the_registered_deadline(publisher, tmp_path, monkeypatch, final):
    import pandas as pd

    first = publisher.DEADLINE - 210 * 3600
    last = publisher.DEADLINE if final else first + 5 * 3600
    before = {"cycle": 391, "accepted_at": first, "live_weights": 118114035}
    accepted = {"cycle": 392, "accepted_at": last - 1, "live_weights": 117670515,
                "checkpoint": "candidate", "holdout": {"top1": .8369}}
    cutoff = {**accepted, "as_of": last, "goal_window": {"started_at": first, "first_parent_cycle": 391,
              "net": 443520, "calendar_seconds": last - first}}
    folder = tmp_path / "cycle_391"
    folder.mkdir()
    publisher.record(folder / "accepted.json", before)
    publisher.record(tmp_path / "accepted.json", accepted)
    window = publisher.measurement(tmp_path, cutoff)
    assert window["deadline"] == publisher.DEADLINE
    publisher.record(tmp_path / "defense_window.json", window)

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "submission"))
    figures = importlib.import_module("figures")
    monkeypatch.setattr(figures, "DATA", tmp_path)
    saved = {}

    def capture(figure, name):
        axes, = figure.axes
        saved[name] = (axes.lines[-1].get_ydata().tolist(), axes.get_yscale())
        figures.plt.close(figure)

    monkeypatch.setattr(figures, "save", capture)
    points = pd.DataFrame([{**row, "series": "accepted", "live": row["live_weights"]} for row in (before, accepted)])
    figures.december_results(points)
    rates, scale = saved["calendar-rate"]
    assert rates[0] == pytest.approx((118114035 - 14794473) / 210e6)
    assert rates[1] == pytest.approx((117670515 - 14794473) * 3600 / ((publisher.DEADLINE - last + 1) * 1e6))
    assert scale == ("symlog" if final else "linear")


@pytest.mark.parametrize("terminal", ["primary1", "fit1_0", "fit1_12"])
def test_final_quality_tiers_use_minimum_and_exclude_provisional_points(publisher, tmp_path, terminal):
    limits = {"strict": "C429", "two_pp": "C430", "three_pp": "C431"}
    for cycle, minimum in [(429, .835), (430, .824), (431, .815)]:
        path = tmp_path / f"cycle_{cycle}"
        path.mkdir()
        label = "primary1" if cycle < 431 else terminal
        folder = path / ("progressive_v3" if cycle == 429 else f"final_v1_{label}")
        folder.mkdir()
        decision = {"candidate": {"window": [{"top1": x} for x in (minimum, .836, .836)], "checkpoint": f"C{cycle}"},
                    "stage": {"cuts": 10}, "passed": True, "paired": [{"passed": True, "ce_gap": .004, "top1_gap": -.003}] * 3}
        digest = publisher.recipe_digest(decision)
        attempt = folder / f"progressive_attempt_{int(cycle == 429)}.json"
        publisher.record(attempt, decision)
        state = {"cycle": cycle, "checkpoint": f"C{cycle}", "live_weights": 500 - cycle,
                 "compression": 500 / (500 - cycle), "holdout": {"top1": .836}, "net_removed": 1,
                 "deadline_policy": {"progressive": {
                     "final_v1": cycle > 429, "best": limits, "decision_sha256": digest, "paired_scope": "terminal_trajectory_only",
                     "chain": [{"label": label, "min_top1": minimum, "provisional": False, "decision_sha256": digest}]}}}
        if label.startswith("fit"):
            state["deadline_policy"]["progressive"]["refit"] = {"seed": 1}
        publisher.record(path / "accepted.json", state)
    window = publisher.final_measurements(tmp_path, state)
    tiers = window["quality_tiers"]
    assert window["final_block"] == {"cycle": 431, "trajectories": 1, "net_removed": 1,
                                     "terminal_cuts": 10, "terminal_pairs": decision["paired"]}
    assert [r["cycle"] for r in tiers] == [429, 430, 431]
    assert [r["floor"] for r in tiers] == [.835, .823, .813]
    assert [r["min_top1"] for r in tiers] == [.835, .824, .815]
    publisher.record(attempt, {**decision, "paired": []})
    with pytest.raises(ValueError, match="paired decision"):
        publisher.final_measurements(tmp_path, state)
    publisher.record(attempt, decision)
    state["deadline_policy"]["progressive"]["chain"][0]["provisional"] = True
    publisher.record(path / "accepted.json", state)
    with pytest.raises(ValueError, match="provisional"):
        publisher.final_measurements(tmp_path, state)
