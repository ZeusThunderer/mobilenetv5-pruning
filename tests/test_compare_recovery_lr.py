"""A lower recovery LR must improve the full window without delaying recovery."""

import hashlib
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("first_losses", "final_top1", "expected"),
    [
        ((0.680, 0.681), 0.836, True),
        ((0.705, 0.681), 0.836, False),
        ((0.680, 0.681), 0.834, False),
    ],
)
def test_lower_lr_cannot_trade_early_recovery_or_top1_for_ce(
    monkeypatch, first_losses, final_top1, expected
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_recovery_lr import compare_holdout

    def rows(losses, top1s):
        return {
            267000 + offset: {"loss": loss, "top1": top1}
            for offset, loss, top1 in zip(
                range(0, 1001, 250), losses, top1s, strict=True
            )
        }

    reference = rows(
        (0.707, 0.685, 0.686, 0.691, 0.699),
        (0.836, 0.836, 0.839, 0.8355, 0.8345),
    )
    candidate = rows(
        (0.707, *first_losses, 0.680, 0.681),
        (0.836, 0.837, 0.838, 0.836, final_top1),
    )
    result = compare_holdout(reference, candidate, 267000)
    assert result["reference_earliest_passing_offset"] == 750
    assert result["passed"] is expected
    assert result["final_mean_ce_gain"] > 0.01

    stopped = compare_holdout(reference, candidate, 267000, safety_stop=True)
    assert not stopped["passed"]
    assert "safety_stop" in stopped["failed_checks"]


def test_rotated_source_requires_the_preserved_checkpoint_identity(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_recovery_lr import verify_parent

    source = tmp_path / "rotated/ckpt/step_00267000"
    parent = tmp_path / "parent/ckpt/step_00267000"
    parent.mkdir(parents=True)
    for name in ("model", "optimizer", "scheduler", "collector", "halt"):
        (parent / f"{name}.pt").write_bytes(b"fixture")
    (parent / "meta.json").write_text(json.dumps({"step": 267000}))

    def identity(file):
        stat = file.stat()
        return {"dev": stat.st_dev, "inode": stat.st_ino, "bytes": stat.st_size}

    manifest = {
        "method": "hardlink",
        "source": str(source),
        "snapshot": str(parent),
        "step": 267000,
        "files": {file.name: identity(file) for file in parent.iterdir()},
    }
    recipe = {"init": {"ckpt": str(source)}}
    assert verify_parent(parent, recipe, manifest) == (source, 267000)
    manifest["files"]["model.pt"]["dev"] += 1
    with pytest.raises(ValueError, match="digest required"):
        verify_parent(parent, recipe, manifest)
    manifest["sha256"] = {"model.pt": hashlib.sha256(b"fixture").hexdigest()}
    assert verify_parent(parent, recipe, manifest) == (source, 267000)
    (parent / "model.pt").write_bytes(b"tamper!")
    with pytest.raises(ValueError, match="Checkpoint file identity changed"):
        verify_parent(parent, recipe, manifest)
    (parent / "model.pt").write_bytes(b"fixture")
    (parent / "optimizer.pt").write_bytes(b"changed optimizer")
    with pytest.raises(ValueError, match="Checkpoint file identity changed"):
        verify_parent(parent, recipe, manifest)
