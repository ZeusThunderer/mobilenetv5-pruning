import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pruning_2070 as worker
import train as trainer

from sparsify.data.seeding import EpochSampler
from sparsify.train import checkpoint
from sparsify.train.config import load
from sparsify.train.state import build_state


def test_fixed_mask_recipe_clears_parent_pruning_and_uses_effective_batch_64(tmp_path):
    cfg = worker.recipe(
        Path("configs/prune.yaml"), tmp_path / "control", tmp_path / "parent",
        microbatch=8, workers=2, steps=500, lr=7.5e-6, eval_every=250,
    )

    assert cfg["run"] == str(tmp_path / "control")
    assert cfg["device"] == "cuda:0"
    assert cfg["data"]["batch_size"] == 8
    assert cfg["data"]["workers"] == 2
    assert cfg["data"]["eval_splits"] == ["holdout"]
    assert cfg["train"]["grad_accum_steps"] == 8
    assert cfg["train"]["precision"] == "fp16"
    assert cfg["train"]["save_on_error"] is False
    assert cfg["init"] == {"ckpt": str(tmp_path / "parent"), "damage": None, "selection": None}
    assert not cfg["model"]["compile"]
    assert all(not cfg[key]["enabled"] for key in ("collector", "prune", "defrost"))


def test_worker_recipe_trains_and_saves_fixed_mask_through_trainer_cli(tmp_path, monkeypatch):
    class Samples(Dataset):
        def __len__(self):
            return 64

        def __getitem__(self, key):
            _, index = key
            return torch.tensor([0.25, 0.5]), index % 2

    def build(cfg):
        model = nn.Sequential(nn.Linear(2, 2))
        state = build_state(cfg, model=model, num_classes=2)
        state.gpu_train = lambda x, y: (x, y)
        return state

    def loader(root, aug, batch_size, seed, workers):
        samples = Samples()
        sampler = EpochSampler(len(samples), seed)
        return DataLoader(samples, sampler=sampler, batch_size=batch_size, drop_last=True), sampler

    base = Path("configs/restart_control.yaml")
    parent = build(load(base, ["device=cpu", "model.compile=false"]))
    parent.halt.masks[0][0, 0] = True
    parent.halt.apply()
    source = checkpoint.save(parent, tmp_path / "production")
    run = tmp_path / "experiment"
    cfg = worker.recipe(
        base, run, source, microbatch=16, workers=2, steps=1, lr=7.5e-6, eval_every=0,
    )
    cfg["device"] = "cpu"
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(cfg))
    monkeypatch.setattr(trainer, "build_state", build)
    monkeypatch.setattr(trainer, "train_loader", loader)
    monkeypatch.setattr(sys, "argv", ["scripts/train.py", "--config", str(recipe)])

    trainer.main()

    saved = run / "ckpt" / "step_00000001"
    assert worker.checkpoint_step(saved, fp16=True) == 1
    assert not (saved / "collector.pt").exists()
    halt = torch.load(saved / "halt.pt", weights_only=True)
    assert torch.equal(halt["masks"][0], parent.halt.masks[0])
    weights = torch.load(saved / "model.pt", weights_only=True)
    assert weights["0.weight"][0, 0] == 0
    assert next(row["load_seconds"] for row in worker.metric_rows(run / "metrics.jsonl") if row["kind"] == "init") > 0


def test_snapshot_requires_every_component_and_survives_production_rotation(tmp_path):
    source = tmp_path / "production" / "step_00010000"
    source.mkdir(parents=True)
    (source / "meta.json").write_text(json.dumps({"step": 10_000, "removed_since_defrost": 1}))
    for name in ("model", "optimizer", "halt"):
        (source / f"{name}.pt").write_text(name)
    with pytest.raises(RuntimeError, match="scheduler.pt"):
        worker.checkpoint_step(source)

    (source / "scheduler.pt").write_text("scheduler")
    assert worker.checkpoint_step(source) == 10_000
    snapshot = tmp_path / "pinned_parent"
    worker.pin_checkpoint(source, snapshot)
    for file in source.iterdir():
        file.unlink()
    source.rmdir()
    assert worker.checkpoint_step(snapshot) == 10_000
    assert (snapshot / "optimizer.pt").read_text() == "optimizer"


def test_overlap_samples_ignore_warmup_evaluation_and_boundary_intervals():
    rows = [
        {"kind": "train", "step": 10, "t": 100, "img_s": 95},
        {"kind": "train", "step": 20, "t": 104, "img_s": 160},
        {"kind": "holdout", "step": 20, "t": 110},
        {"kind": "train", "step": 30, "t": 114, "img_s": 64},
        {"kind": "train", "step": 40, "t": 118, "img_s": 155},
        {"kind": "train", "step": 50, "t": 122, "img_s": 150},
        {"kind": "train", "step": 60, "t": 126, "img_s": 148},
    ]
    assert worker.steady_rates(rows) == [160, 155, 150, 148]
    assert worker.steady_rates(rows, since=113, until=124) == [155, 150]
    assert worker.steady_rates(rows, checkpoint_every=40) == [160, 155, 148]


def test_benchmark_reduces_microbatch_before_loader_workers():
    attempts = []
    outcomes = iter(["cuda_oom", "primary_slowdown", "primary_slowdown"])

    def run(microbatch, workers):
        attempts.append((microbatch, workers))
        return {"status": next(outcomes)}

    status = worker.benchmark(run)
    assert attempts == [(16, 2), (8, 2), (8, 1)]
    assert status == "diagnostics_only"


def test_benchmark_retries_only_cuda_oom_and_stops_at_smallest_microbatch():
    attempts = []

    def run(microbatch, workers):
        attempts.append((microbatch, workers))
        return {"status": "cuda_oom"}

    assert worker.benchmark(run) == "cuda_oom"
    assert attempts == [(16, 2), (8, 2), (4, 2)]


def test_single_loader_benchmark_retreats_if_primary_stops_reporting(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    path.touch()
    modified = path.stat().st_mtime
    monkeypatch.setattr(worker.time, "time", lambda: modified + worker.PRIMARY_STALL_SECONDS + 1)
    assert worker.primary_stalled({"metrics": str(path)})
    calls = []

    def attempt(batch, loaders):
        calls.append((batch, loaders))
        return {"status": "primary_slowdown"}

    assert worker.benchmark(attempt, workers=1) == "diagnostics_only"
    assert calls == [(16, 1)]


def test_gpu_worker_lock_refuses_a_second_owner(tmp_path):
    path = tmp_path / "worker.lock"
    with worker.worker_lock(path), pytest.raises(RuntimeError, match="already active"), worker.worker_lock(path):
        pytest.fail("a second worker acquired the same lock")

    with worker.worker_lock(path):
        assert path.exists()
