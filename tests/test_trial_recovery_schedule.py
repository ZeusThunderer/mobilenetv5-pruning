import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sparsify.train import checkpoint
from sparsify.train.config import load
from sparsify.train.state import build_state

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "progress", (None, "metrics", "checkpoint", "different_config")
)
def test_recover_only_the_verified_zero_progress_legacy_launch(
    tmp_path, monkeypatch, progress
):
    import yaml

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import pruning_campaign
    from trial_recovery_schedule import recover_legacy_recipe_failure

    monkeypatch.setattr(pruning_campaign, "RUNS", tmp_path)
    run = tmp_path / "candidate"
    run.mkdir()
    recipe = {"optim": {"lr": 1e-5, "eps": 1e-8}}
    config = run / "config.json"
    parsed = yaml.safe_load(json.dumps(recipe))
    if progress == "different_config":
        parsed["optim"]["lr"] = "1e-06"
    config.write_text(json.dumps(parsed))
    if progress == "metrics":
        (run / "metrics.jsonl").write_text('{"kind":"init","step":10000}\n')
    if progress == "checkpoint":
        (run / "ckpt" / "step_00010000").mkdir(parents=True)

    assert recover_legacy_recipe_failure(run, recipe) == (progress is None)
    archive = list(tmp_path.glob(".interrupted/candidate-*/config.json"))
    if progress is None:
        assert len(archive) == 1 and json.loads(archive[0].read_text()) == parsed
        assert not list(run.iterdir())
    else:
        assert not archive and json.loads(config.read_text()) == parsed


def test_recovery_lr_after_branch_and_resume(tmp_path):
    def build(*overrides):
        cfg = load(
            ROOT / "configs/base.yaml",
            ["device=cpu", "model.compile=false", *overrides],
        )
        return build_state(cfg, model=torch.nn.Conv2d(2, 2, 1), num_classes=2)

    parent = build()
    parent.step = parent.scheduler.last_epoch = 267000
    source = checkpoint.save(parent, tmp_path / "parent")
    config = [
        "optim.schedule=linear_recovery",
        "optim.recovery_start_step=267000",
        "optim.recovery_decay_steps=1000",
        "optim.lr=1e-5",
        "optim.min_lr_ratio=0.5",
    ]
    branch = build(*config)
    checkpoint.load(branch, source, branch=True)
    assert branch.optimizer.param_groups[0]["lr"] == pytest.approx(1e-5)
    for _ in range(250):
        branch.optimizer.step()
        branch.scheduler.step()
        branch.step += 1
    assert branch.optimizer.param_groups[0]["lr"] == pytest.approx(8.75e-6)

    resumed = build(*config)
    checkpoint.load(resumed, checkpoint.save(branch, tmp_path / "trial"))
    assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(8.75e-6)
    for offset in range(251, 1251):
        resumed.optimizer.step()
        resumed.scheduler.step()
        if offset in (500, 999, 1000, 1250):
            expected = {500: 7.5e-6, 999: 5.005e-6, 1000: 5e-6, 1250: 5e-6}
            assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(
                expected[offset]
            )


def test_recovery_lr_requires_an_explicit_anchor():
    from sparsify.train.state import lr_lambda

    config = SimpleNamespace(
        schedule="linear_recovery", warmup_steps=0, min_lr_ratio=0.5
    )
    with pytest.raises(ValueError, match="anchor"):
        lr_lambda(config)


def test_records_censored_reference_without_inventing_a_pair(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from trial_recovery_schedule import compare

    def arm(losses):
        return {
            10000 + 250 * i: {"loss": loss, "top1": 0.838, "t": 1234 + 100 * i}
            for i, loss in enumerate(losses)
        }

    reference = arm((0.701, 0.694, 0.694, 0.694, 0.694))
    candidate = arm((0.701, 0.694, 0.694, 0.694, 0.694, 0.680))
    result = compare(candidate, reference, 10000, 1250, safety_stop=False)
    assert result["candidate"]["first_passing_offset"] == 1250
    assert result["reference"]["first_passing_offset"] is None
    assert result["reference"]["observed_through_offset"] == 1000
    assert result["candidate"]["confirmation_after_250"] == "unobserved"
    assert result["reference"]["confirmation_after_250"] == "no_first_pass"
    assert result["checks"]["passed_by_reference_deadline"] is False
    assert result["holdout"][-1]["reference"] is None
    assert result["holdout"][-1]["candidate"]["loss"] == 0.680
    assert result["matched_passed"] is False

    stable = arm((0.689, 0.689, 0.689, 0.689, 0.689, 0.689))
    reversal = arm((0.689, 0.689, 0.689, 0.700, 0.689, 0.689))
    observed = compare(reversal, stable, 10000, 1250, safety_stop=False)
    assert observed["candidate"]["confirmation_after_250"] == "reversed"
    assert observed["reference"]["confirmation_after_250"] == "confirmed"


def test_reference_may_have_loaded_the_preserved_alias(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from trial_recovery_schedule import verify_checkpoint_parent

    parent = tmp_path / "snapshot" / "ckpt" / "step_00010000"
    parent.mkdir(parents=True)
    for component in ("model", "optimizer", "scheduler", "collector", "halt"):
        (parent / f"{component}.pt").write_bytes(b"checkpoint component")
    (parent / "meta.json").write_text(json.dumps({"step": 10000}))
    identities = {}
    for path in parent.iterdir():
        stat = path.stat()
        identities[path.name] = {
            "dev": stat.st_dev,
            "inode": stat.st_ino,
            "bytes": stat.st_size,
        }
    manifest = tmp_path / "parent.json"
    manifest.write_text(
        json.dumps(
            {
                "source": str(tmp_path / "rotated" / "ckpt" / parent.name),
                "snapshot": str(parent),
                "step": 10000,
                "method": "hardlink",
                "files": identities,
            }
        )
    )

    recipe = {"init": {"ckpt": str(parent)}}
    assert verify_checkpoint_parent(parent, recipe, manifest) == (parent, 10000)
    recipe["init"]["ckpt"] = str(tmp_path / "other-parent")
    with pytest.raises(ValueError, match="share the recorded parent"):
        verify_checkpoint_parent(parent, recipe, manifest)


def test_metrics_require_fixed_density_and_the_lr_used_by_the_trajectory(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from trial_recovery_schedule import inspect_run, make_recipe

    source = tmp_path / "parent"
    config = make_recipe(None, source, tmp_path, 10000, "linear", 1250)
    history = [{"kind": "init", "step": 10000, "ckpt": str(source), "t": 1000.0}]
    for offset in range(0, 1251, 50):
        step = 10000 + offset
        if offset:
            lr = 1e-5 - min(offset, 1000) * 5e-9
            history.append(
                {"kind": "train", "step": step, "lr": lr, "t": 1000 + offset}
            )
        if offset % 250 == 0:
            history.extend(
                [
                    {
                        "kind": "holdout",
                        "step": step,
                        "loss": 0.685,
                        "top1": 0.838,
                        "t": 1000 + offset,
                    },
                    {
                        "kind": "sparsity",
                        "step": step,
                        "density/all": 0.8,
                        "compression": 1.25,
                    },
                ]
            )

    def write():
        (tmp_path / "metrics.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in history)
        )

    write()
    rows, density, _, _ = inspect_run(tmp_path, config, source, 10000)
    assert list(rows) == [10000, 10250, 10500, 10750, 11000, 11250]
    assert density["density/all"] == 0.8
    history[-3]["lr"] = 7.5e-6
    write()
    with pytest.raises(ValueError, match="optimizer LR"):
        inspect_run(tmp_path, config, source, 10000)
    history[-3]["lr"] = 5e-6
    history[-1]["density/all"] = 0.81
    write()
    with pytest.raises(ValueError, match="density changed"):
        inspect_run(tmp_path, config, source, 10000)
