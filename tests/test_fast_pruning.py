"""The fast campaign keeps an accepted checkpoint and halves a failed budget."""

import importlib
import json
from pathlib import Path


def test_fast_campaign_reuses_gradient_and_accepts_smaller_cut(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    fast = importlib.import_module("fast_pruning")
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.setattr(fast, "RUNS", run_root)
    monkeypatch.setattr(fast, "check_resources", lambda _: None)
    source = tmp_path / "source"
    source.mkdir()
    (source / "meta.json").write_text('{"step": 170000}')
    root = tmp_path / "campaign"
    gradient = root / "cycle_001/grads/fresh.pt"

    def fresh(*args):
        gradient.parent.mkdir(parents=True)
        gradient.touch()
        return gradient

    budgets = []

    def select(source, gradient, work, budget, count, *, images):
        assert work.is_dir()
        budgets.append((budget, images))
        path = work / "selection.json"
        path.touch()
        return path

    def train(name, root, source, selection, step, steps):
        run = root / name
        run.mkdir(exist_ok=True)
        link = run_root / name
        if not link.exists():
            link.symlink_to(run)
        endpoint = run / "ckpt" / str(step + steps)
        endpoint.mkdir(parents=True)
        loss = 0.68 if name.startswith("fast_c001_a0") else 0.66
        rows = [
            {"step": s, "kind": "holdout", "loss": loss, "top1": 0.84}
            for s in (step + steps - 500, step + steps - 250, step + steps)
        ]
        rows.append({"step": step + steps, "kind": "sparsity", "compression": 1.1})
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return endpoint

    monkeypatch.setattr(fast, "ensure_gradient", fresh)
    monkeypatch.setattr(fast, "ensure_selection", select)
    monkeypatch.setattr(fast, "train", train)
    fast.campaign(source, root, 1)
    accepted = json.loads((root / "accepted.json").read_text())
    assert accepted["budget"] == 0.0316228 / 2
    assert budgets == [(0.0316228, 400000), (0.0316228 / 2, 400000)]
    assert Path(accepted["checkpoint"]).exists()
    assert not (root / "fast_c001_a0/ckpt").exists()
