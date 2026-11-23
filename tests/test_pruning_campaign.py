"""A failed paired gate must stop the campaign before another cut is selected."""

import argparse
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_campaign_stops_before_next_cut_after_failed_gate(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    campaign = importlib.import_module("pruning_campaign")
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")
    campaign.RUNS.mkdir()
    monkeypatch.setattr(campaign, "check_resources", lambda _: None)
    cut, control = tmp_path / "source_cut", tmp_path / "source_control"
    for path in (cut, control):
        path.mkdir()
        (path / "meta.json").write_text(json.dumps({"step": 161000}))

    gradients = []
    trained = []

    def gradient(source, work, cycle, per_class):
        gradients.append((source, cycle))
        return work / "fresh.pt"

    def training(name, source, selection, end, steps):
        trained.append((name, source, selection, end, steps))
        return tmp_path / f"{name}.ckpt"

    monkeypatch.setattr(campaign, "ensure_gradient", gradient)
    monkeypatch.setattr(
        campaign, "ensure_selection", lambda *args: tmp_path / "selection.json"
    )
    monkeypatch.setattr(campaign, "ensure_training", training)

    def fail_gate(*_):
        raise RuntimeError("failed gate")

    monkeypatch.setattr(campaign, "check_recovery", fail_gate)
    args = argparse.Namespace(
        cut=cut,
        control=control,
        out=tmp_path / "campaign",
        prefix="test",
        cycles=2,
        steps=2000,
        budget=3e-3,
        max_count=1000000,
        per_class=400,
    )

    with pytest.raises(RuntimeError, match="failed gate"):
        campaign.campaign(args)
    assert gradients == [(cut, 1)]
    assert len(trained) == 2
    assert not (args.out / "cycle_01/passed.json").exists()
    assert not (args.out / "cycle_02").exists()


def test_gradient_coverage_and_source(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    validate = importlib.import_module("pruning_pilot").validate_gradient
    source = tmp_path / "source"
    record = {"ckpt": str(source), "n": 100000}
    validate(source, record, 100000, 100000)
    with pytest.raises(ValueError):
        validate(source, record, 99999, 100000)
    with pytest.raises(ValueError):
        validate(tmp_path / "other", record, 100000, 100000)


@pytest.mark.parametrize("original", [1.0, 2.0])
def test_pilot_reserve_uses_next_eligible_scores(tmp_path, monkeypatch, original):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pilot = importlib.import_module("pruning_pilot")
    diag = importlib.import_module("diag")
    item = SimpleNamespace(name="conv.weight", group="body", param=torch.ones(8))
    monkeypatch.setattr(diag, "load_model", lambda *args, **kwargs: (None, None, [item], None))

    grad = tmp_path / "grad.pt"
    torch.save({"n": 1, "sums": [torch.tensor([2, 3, 4, 5, 6, 7, -1, 1.0])]}, grad)
    grad.with_suffix(".json").write_text(json.dumps({"ckpt": str(tmp_path), "n": 1}))
    torch.save(
        {
            "masks": [torch.tensor([False, True, False, False, False, False, False, False])],
            "protect": [torch.tensor([0, 0, 1, 0, 0, 0, 0, 0], dtype=torch.uint8)],
        },
        tmp_path / "halt.pt",
    )
    cut = tmp_path / "cut.json"
    cut.write_text(json.dumps({
        "info": {"n": 1},
        "weights": [{"name": item.name, "index": 0, "value": original, "wdw": 2.0}],
    }))
    output = tmp_path / "reserve.json"

    def select_reserve():
        pilot.select(
            tmp_path, grad, output, budget=20, max_count=2, floor=1, images=1,
            device="cpu", save_wdw=True, exclude_selection=cut,
        )

    if original != 1.0:
        with pytest.raises(ValueError, match="does not match live checkpoint"):
            select_reserve()
        assert not output.exists()
        return

    select_reserve()
    result = json.loads(output.read_text())
    assert result["info"]["n"] == 2
    assert result["info"]["sum"] == 11
    assert [(row["index"], row["wdw"]) for row in result["weights"]] == [(3, 5), (4, 6)]


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    campaign = importlib.import_module("pruning_campaign")
    monkeypatch.setattr(campaign, "RUNS", tmp_path / "runs")
    campaign.RUNS.mkdir()
    return campaign


def test_gradient_restart_discards_only_staged_partial_output(
    tmp_path, monkeypatch, runner
):
    source, work = tmp_path / "source", tmp_path / "cycle"
    work.mkdir()
    call_count = 0

    def produce(script, command, *args):
        nonlocal call_count
        call_count += 1
        out = args[args.index("--out") + 1] / "grads"
        out.mkdir(parents=True, exist_ok=True)
        (out / "fresh.pt").write_bytes(b"staged gradients")
        if call_count == 1:
            (out / "fresh.json").write_text('{"ckpt":')
            raise InterruptedError("gradient interrupted")
        (out / "fresh.json").write_text(json.dumps({"ckpt": str(source), "n": 100000}))

    monkeypatch.setattr(runner, "run_script", produce)
    with pytest.raises(InterruptedError, match="gradient interrupted"):
        runner.ensure_gradient(source, work, 1, 100)
    assert not (work / "grads").exists()

    gradient = runner.ensure_gradient(source, work, 1, 100)
    assert gradient == work / "grads/fresh.pt"
    assert gradient.read_bytes() == b"staged gradients"
    assert runner.ensure_gradient(source, work, 1, 100) == gradient
    assert call_count == 2


def test_selection_restart_ignores_staged_partial_json(tmp_path, monkeypatch, runner):
    work = tmp_path / "attempt"
    work.mkdir()
    info = {"requested_budget": 0.01, "max_count": 10, "floor": 1e-8, "n": 1}
    row = {"name": "conv.weight", "index": 1, "value": 0.01}
    call_count = 0

    def produce(script, command, source, gradient, output, *args):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            output.write_text('{"info":')
            raise InterruptedError("selection interrupted")
        output.write_text(json.dumps({"info": info, "weights": [row]}))

    monkeypatch.setattr(runner, "run_script", produce)
    args = (tmp_path / "source", tmp_path / "fresh.pt", work, 0.01, 10)
    with pytest.raises(InterruptedError, match="selection interrupted"):
        runner.ensure_selection(*args)
    assert not (work / "selection.json").exists()

    selection = runner.ensure_selection(*args)
    assert selection == work / "selection.json"
    assert json.loads(selection.read_text())["weights"] == [row]
    assert runner.ensure_selection(*args) == selection
    assert call_count == 2


def holdout_training_config(run, source, selection):
    return {
        "run": run.name,
        "device": "cuda:0",
        "init": {"ckpt": str(source), "selection": str(selection), "damage": None},
        "train": {
            "steps": 2000,
            "eval_every": 250,
            "ckpt_every": 2000,
            "keep_last": 1,
            "max_holdout_loss": 0.7,
            "min_holdout_top1": 0.82,
        },
    }


def save_checkpoint(run, step):
    path = run / f"ckpt/step_{step:08d}"
    path.mkdir(parents=True)
    for component in ("model", "optimizer", "collector", "scheduler", "halt"):
        (path / f"{component}.pt").touch()
    (path / "meta.json").write_text(json.dumps({"step": step}))
    return path


def test_training_archives_same_inputs_after_interruption_before_checkpoint(
    tmp_path,
    monkeypatch,
    runner,
):
    root = tmp_path / "campaign"
    run = runner.run_link("cut", root)
    source = tmp_path / "parent"
    selection = tmp_path / "selection.json"
    config = holdout_training_config(run, source, selection)
    metrics = json.dumps({"kind": "init", "step": 170000, "ckpt": str(source)})
    (run / "config.json").write_text(json.dumps(config))
    (run / "metrics.jsonl").write_text(metrics)
    (run / "tb").mkdir()
    (run / "tb/old-events").write_text("archived")
    endpoint = run / "ckpt/step_00172000"

    def train(script, *args):
        assert "--resume" not in args
        assert args[args.index("--init") + 1] == source
        assert f"init.selection={selection}" in args
        assert not (run / "metrics.jsonl").exists()
        save_checkpoint(run, 172000)
        (run / "metrics.jsonl").write_text('{"kind": "holdout", "step": 172000}')

    monkeypatch.setattr(runner, "run_script", train)
    assert runner.ensure_training("cut", source, selection, 172000, 2000) == endpoint
    assert run.is_symlink()
    (archived,) = (root / ".interrupted").iterdir()
    assert (archived / "metrics.jsonl").read_text() == metrics
    assert (archived / "tb/old-events").read_text() == "archived"


@pytest.mark.parametrize("stale_stop", [False, True])
def test_training_resumes_complete_checkpoint_written_before_pointer(
    tmp_path,
    monkeypatch,
    runner,
    stale_stop,
):
    root = tmp_path / "campaign"
    run = runner.run_link("cut", root)
    source, selection = tmp_path / "parent", tmp_path / "selection.json"
    (run / "config.json").write_text(
        json.dumps(holdout_training_config(run, source, selection))
    )
    committed = '{"kind": "holdout", "step": 170250}\n'
    stale = '{"kind": "safety_stop", "step": 170500}\n' if stale_stop else ""
    (run / "metrics.jsonl").write_text(committed + stale)

    checkpoint = save_checkpoint(run, 170250)

    def train(script, *args):
        resume = args[args.index("--resume") + 1]
        assert Path(resume).samefile(checkpoint)
        assert (run / "metrics.jsonl").read_text() == committed
        save_checkpoint(run, 172000)

    monkeypatch.setattr(runner, "run_script", train)
    assert runner.ensure_training("cut", source, selection, 172000, 2000).is_dir()
    archives = list((root / ".interrupted").glob("*.jsonl"))
    if stale_stop:
        (archive,) = archives
        assert archive.read_text() == committed + stale
    else:
        assert not archives


def test_resume_uses_plain_checkpoint_when_evaluation_alias_exists(tmp_path, runner):
    from sparsify.train import checkpoint

    run = tmp_path / "cut"
    numbered = save_checkpoint(run, 170250)
    (run / "metrics.jsonl").write_text('{"kind": "holdout", "step": 170250}\n')
    (run / "ckpt/latest").write_text(numbered.name)
    checkpoint.tag(numbered, "cadence_eval")

    assert runner.prepare_training(run, 170000, 172000) == (
        None,
        ("--resume", "latest"),
    )


@pytest.mark.parametrize(
    "failure",
    ["safety_stop", "committed_safety_stop", "different_source", "different_selection"],
)
def test_training_does_not_archive_stopped_or_incompatible_runs(
    tmp_path,
    monkeypatch,
    runner,
    failure,
):
    root = tmp_path / "campaign"
    run = runner.run_link("cut", root)
    source, selection = tmp_path / "parent", tmp_path / "selection.json"
    config = holdout_training_config(run, source, selection)
    stopped = failure.endswith("safety_stop")
    expected = "safety stop recorded" if stopped else "Training inputs"
    if failure == "different_source":
        config["init"]["ckpt"] = str(tmp_path / "different_parent")
    if failure == "different_selection":
        config["init"]["selection"] = str(tmp_path / "different_selection.json")
    (run / "config.json").write_text(json.dumps(config))
    if failure == "committed_safety_stop":
        save_checkpoint(run, 170250)
    (run / "metrics.jsonl").write_text(
        json.dumps(
            {
                "kind": "safety_stop" if stopped else failure,
                "step": 170250,
            }
        )
        + "\n"
    )

    def unexpected_train(*args):
        pytest.fail("Should not relaunch a stopped or incompatible run")

    monkeypatch.setattr(runner, "run_script", unexpected_train)
    with pytest.raises(RuntimeError, match=expected):
        runner.ensure_training("cut", source, selection, 172000, 2000)
    assert (run / "metrics.jsonl").is_file()
    assert not (root / ".interrupted").exists()


def test_live_extension_retry_and_rotation(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    live = importlib.import_module("live_pruning")
    root = tmp_path / "campaign"
    monkeypatch.setattr(live, "ROOT", root)
    monkeypatch.setattr(live, "check_resources", lambda _: None)

    def endpoint(run, step):
        path = run / "ckpt" / str(step)
        path.mkdir(parents=True, exist_ok=True)
        (run / "metrics.jsonl").write_text(
            json.dumps({"step": step, "compression": 20})
        )
        return path

    monkeypatch.setattr(live, "FIRST", tmp_path / "first")
    monkeypatch.setattr(live, "CONTROL", tmp_path / "control")
    monkeypatch.setattr(live, "complete_checkpoint", endpoint)
    (tmp_path / "fresh.pt").touch()
    monkeypatch.setattr(live, "ensure_gradient", lambda *args: tmp_path / "fresh.pt")
    monkeypatch.setattr(
        live, "run_script", lambda script, cmd, parent, grad, out, *args: out.touch()
    )
    monkeypatch.setattr(
        live,
        "train",
        lambda name, parent, selection, end, steps: endpoint(root / name, end),
    )
    monkeypatch.setattr(live, "passed", lambda pair, end: "_1_cut" in str(pair[0]))
    live.main()
    state = json.loads((root / "accepted.json").read_text())
    assert all(Path(p).exists() for p in state["pair"])
    assert (tmp_path / "first/ckpt/168000").exists()
    assert not (root / "live01_c001_0_ext_cut/ckpt").exists()
    assert (
        json.loads((root / "live01_c001_1/settings.json").read_text())["budget"]
        == 0.005
    )


def test_live_restart_resumes_retry_with_separate_control(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    live = importlib.import_module("live_pruning")
    root = tmp_path / "campaign"
    root.mkdir()
    monkeypatch.setattr(live, "ROOT", root)
    monkeypatch.setattr(live, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(live, "check_resources", lambda _: None)
    (root / "settings.json").write_text('{"budget": 0.01, "images": 100000}')
    (root / "accepted.json").write_text(
        json.dumps(
            {
                "cycle": 2,
                "step": 170000,
                "pair": [str(tmp_path / "cut"), str(tmp_path / "control")],
            }
        )
    )
    work = root / "live01_c003_1"
    work.mkdir()
    first_attempt = root / "live01_c003_0"
    first_attempt.mkdir()
    (first_attempt / "settings.json").write_text('{"budget": 0.01, "images": 100000}')
    (work / "settings.json").write_text('{"budget": 0.01, "images": 400000}')
    (work / "selection.json").touch()
    (work / "grads").mkdir()
    (work / "grads/fresh.pt").touch()
    monkeypatch.setattr(live, "ensure_gradient", lambda *args: work / "grads/fresh.pt")
    names = []

    def train(name, source, selection, end, steps):
        names.append(name)
        run = root / name
        checkpoint = run / "ckpt" / str(end)
        checkpoint.mkdir(parents=True)
        (run / "metrics.jsonl").write_text(json.dumps({"step": end, "compression": 20}))
        return checkpoint

    monkeypatch.setattr(live, "train", train)
    monkeypatch.setattr(live, "passed", lambda pair, end: True)
    live.main()
    assert names == ["live01_c003_1_cut", "live01_c003_1_control"]
    assert json.loads((root / "accepted.json").read_text())["cycle"] == 3


def test_live_second_retry_reuses_full_gradient(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    live = importlib.import_module("live_pruning")
    root = tmp_path / "campaign"
    root.mkdir()
    monkeypatch.setattr(live, "ROOT", root)
    monkeypatch.setattr(live, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(live, "check_resources", lambda _: None)
    (root / "settings.json").write_text('{"budget": 0.01, "images": 100000}')
    (root / "accepted.json").write_text(
        json.dumps(
            {
                "cycle": 2,
                "step": 170000,
                "pair": [str(tmp_path / "cut"), str(tmp_path / "control")],
            }
        )
    )
    for attempt, images in ((0, 100000), (1, 400000)):
        work = root / f"live01_c003_{attempt}"
        work.mkdir()
        (work / "settings.json").write_text(
            json.dumps({"budget": 0.01, "images": images})
        )
    gradient = root / "live01_c003_1/grads/fresh.pt"
    gradient.parent.mkdir()
    gradient.touch()
    (root / "live01_c003_1/selection.json").touch()
    selections = []
    monkeypatch.setattr(live, "ensure_gradient", lambda *args: gradient)
    monkeypatch.setattr(
        live,
        "run_script",
        lambda script, cmd, source, grad, out, *args: (
            selections.append((str(grad), args)),
            out.touch(),
        ),
    )

    def train(name, source, selection, end, steps):
        run = root / name
        checkpoint = run / "ckpt" / str(end)
        checkpoint.mkdir(parents=True, exist_ok=True)
        (run / "metrics.jsonl").write_text(json.dumps({"step": end, "compression": 20}))
        return checkpoint

    monkeypatch.setattr(live, "train", train)
    monkeypatch.setattr(live, "passed", lambda pair, end: "_2_cut" in str(pair[0]))
    live.main()
    assert len(selections) == 1
    assert selections[0][0] == str(gradient)
    assert (
        json.loads((root / "live01_c003_2/settings.json").read_text())["budget"]
        == 0.005
    )
