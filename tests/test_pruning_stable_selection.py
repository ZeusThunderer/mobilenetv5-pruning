import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    stable = importlib.import_module("pruning_stable_selection")
    source = tmp_path / "source"
    source.mkdir()
    item = SimpleNamespace(
        name="conv.weight", group="body", param=torch.tensor([1.0] * 8 + [0.0])
    )
    monkeypatch.setattr(
        stable, "load_model", lambda *args, **kwargs: (None, None, [item], None)
    )
    torch.save(
        {
            "masks": [torch.arange(9) == 5],
            "protect": [(torch.arange(9) == 6).to(torch.uint8)],
        },
        source / "halt.pt",
    )

    first = torch.tensor([1.1, 3, 3, -5, 0.5, 1.1, 1.1, 2, 1.1])
    second = torch.tensor([4.5, 3, 3, 1.5, 0.7, 1.1, 1.1, 2.5, 1.1])
    common = {
        "ckpt": str(source),
        "split": "train",
        "objective": "train",
        "no_aug": False,
        "smoothing": 0.1,
        "batch_size": 64,
        "snapshots": [100_000],
        "images": 200_000,
        "subset_seed": 17,
    }
    for name, target, n, seconds, score_sum in (
        ("fresh@100000", 100_000, 100_032, 600, first * 100_032),
        ("fresh", None, 200_000, 1200, first * 100_032 + second * 99_968),
    ):
        torch.save({"n": n, "sums": [score_sum]}, tmp_path / f"{name}.pt")
        (tmp_path / f"{name}.json").write_text(
            json.dumps(
                common
                | {
                    "name": name,
                    "snapshot_target": target,
                    "n": n,
                    "elapsed_seconds": seconds,
                }
            )
        )
    return stable, source, tmp_path / "fresh.pt", item


def test_stable_selection_ranks_both_halves_and_measures_reversibly(
    inputs, tmp_path, monkeypatch
):
    stable, source, gradient, item = inputs
    observed = []

    def measure():
        observed.append((item.param == 0).nonzero().flatten().tolist())
        return {"smoothed_ce": 1.0, "plain_ce": 0.5, "top1": 0.9, "images": 10000}

    monkeypatch.setattr(stable, "holdout_measure", lambda *args: measure)
    output, holdout = tmp_path / "selection.json", tmp_path / "holdout.json"
    stable.run_selection(
        source, gradient, output, count=2, floor=1, device="cpu", holdout_output=holdout
    )
    selection = json.loads(output.read_text())
    assert [row["index"] for row in selection["weights"]] == [1, 7]
    expected = (2 * 100_032 + 2.5 * 99_968) / 200_000
    assert [row["wdw"] for row in selection["weights"]] == pytest.approx([3, expected])
    assert selection["info"]["sum"] == pytest.approx(3 + expected)
    assert selection["info"]["half_wdw_sums"] == pytest.approx([5, 5.5])
    assert selection["info"]["half_images"] == [100_032, 99_968]
    assert selection["info"]["floor"] == 1
    assert selection["info"]["ranking_sum"] == pytest.approx(5.5)
    assert observed == [[8], [1, 7, 8]]
    assert item.param.tolist() == [1.0] * 8 + [0.0]
    assert json.loads(holdout.read_text())["cut"]["delta_top1_pp"] == 0

    from sparsify.pruning.damage import apply_selection
    from sparsify.pruning.halt import HaltWeights

    halt = HaltWeights([item.param])
    assert apply_selection(output, halt, [item])["n"] == 2
    assert halt.masks[0].nonzero().flatten().tolist() == [1, 7]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"subset_seed": 99}, "same training pass"),
        ({"n": 100_000}, "image count"),
    ],
)
def test_stable_selection_rejects_incompatible_snapshot(
    inputs, tmp_path, change, reason
):
    stable, source, gradient, _ = inputs
    sidecar = tmp_path / "fresh@100000.json"
    sidecar.write_text(json.dumps(json.loads(sidecar.read_text()) | change))
    output = tmp_path / "selection.json"
    with pytest.raises(ValueError, match=reason):
        stable.run_selection(source, gradient, output, count=2, floor=1, device="cpu")
    assert not output.exists()


def test_stable_selection_never_exports_a_smaller_cut(inputs, tmp_path):
    stable, source, gradient, _ = inputs
    output = tmp_path / "selection.json"
    with pytest.raises(ValueError, match="only 4 qualify"):
        stable.run_selection(source, gradient, output, count=5, floor=1, device="cpu")
    assert not output.exists()
