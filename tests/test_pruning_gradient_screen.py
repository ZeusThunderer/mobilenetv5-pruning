import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_gradient_screen")


def test_gradient_prefixes_require_the_same_pass_and_actual_batch_counts(
    screen, tmp_path
):
    source = tmp_path / "checkpoint"
    source.mkdir()
    full = tmp_path / "fresh.pt"
    common = {
        "ckpt": str(source),
        "split": "train",
        "objective": "train",
        "no_aug": False,
        "smoothing": 0.1,
        "batch_size": 64,
        "snapshots": [100000, 200000],
        "subset_seed": 28,
        "aug_seed": 18,
        "dropout_seed": 18,
    }
    for name, target, actual, elapsed in (
        ("fresh@100000", 100000, 100032, 600),
        ("fresh@200000", 200000, 200000, 1200),
        ("fresh", None, 400000, 2400),
    ):
        (tmp_path / f"{name}.pt").touch()
        metadata = common | {
            "name": name,
            "n": actual,
            "snapshot_target": target,
            "elapsed_seconds": elapsed,
        }
        (tmp_path / f"{name}.json").write_text(json.dumps(metadata))

    inputs = screen.snapshot_inputs(source, full)
    assert {key: value[1]["n"] for key, value in inputs.items()} == {
        "100k": 100032,
        "200k": 200000,
        "400k": 400000,
    }
    meta_path = full.with_stem("fresh@100000").with_suffix(".json")
    good = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps(good | {"subset_seed": 99}))
    with pytest.raises(ValueError, match="same training pass"):
        screen.snapshot_inputs(source, full)
    meta_path.write_text(json.dumps(good | {"n": 100000}))
    with pytest.raises(ValueError, match="image count"):
        screen.snapshot_inputs(source, full)


def test_screen_compares_equal_counts_and_restores_weights(screen, tmp_path):
    weight = torch.nn.Parameter(torch.arange(1.0, 5.0))
    items = [SimpleNamespace(name="conv.weight", param=weight, group="conv")]
    scores = {
        "400k": torch.tensor([0.01, 0.02, 0.03, 0.04]),
        "100k": torch.tensor([0.21, 0.24, 0.20, 0.30]),
        "200k": torch.tensor([0.10, 0.09, 0.11, 0.08]),
    }
    expected_masks = [[], [0, 1], [0, 2], [1, 3]]
    observed_masks = []

    def measure():
        mask = (weight == 0).nonzero().flatten().tolist()
        observed_masks.append(mask)
        loss = (
            0.67 + {(): 0.0, (0, 1): 0.002, (0, 2): 0.0025, (1, 3): 0.02}[tuple(mask)]
        )
        return {
            "images": 10000,
            "smoothed_ce": loss + 0.9,
            "plain_ce": loss,
            "top1": 0.84,
        }

    export = tmp_path / "candidate.json"
    result = screen.evaluate_prefixes(
        items,
        lambda label: [lambda: scores[label]],
        measure,
        budget=0.031,
        max_count=4,
        export_candidate=export,
    )
    assert observed_masks == expected_masks
    assert result["shortest_comparable"] == "100k"
    assert (
        result["arms"]["100k"]["selection"]["n"]
        == result["arms"]["400k"]["selection"]["n"]
        == 2
    )
    assert not result["arms"]["200k"]["comparable_to_full"]
    assert torch.equal(weight, torch.arange(1.0, 5.0))
    chosen = json.loads(export.read_text())
    assert [row["index"] for row in chosen["weights"]] == [0, 2]
    assert [row["value"] for row in chosen["weights"]] == [1.0, 3.0]
