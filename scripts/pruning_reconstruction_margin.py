"""Compare archived signed openings on two independent labelled training panels."""

import argparse
import fcntl
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from pruning_campaign import complete_metric_lines
from pruning_reconstruction import compare_training_panel, score_training_panel
from train import configure_cuda_training, verified_bounded_pack

from sparsify.data.packed import PackedImageNet
from sparsify.diagnostics.grads import list_loader, shuffled_subset
from sparsify.models.mnv5 import build_model
from sparsify.models.params import prunable
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner
from sparsify.pruning.reconstruction import apply_edits, matrix
from sparsify.train.config import load, to_dict
from sparsify.train.evaluate import AUDITED_RMSNORM_DEVICE, DETERMINISTIC_HOLDOUT
from sparsify.train.state import aug_cfg

PANEL_SIZE = 1024
GRADIENT_IMAGES = 8000
LOCK = Path(__file__).resolve().parents[1] / "runs/cadence189_inputs/gpu0.lock"


@dataclass(frozen=True)
class Opening:
    run: Path
    config: SimpleNamespace
    config_sha256: str
    source: Path
    pack: Path
    receipt: dict
    receipt_sha256: str


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _indices_sha(indices):
    return _sha(json.dumps(indices).encode())


def _opening(path):
    run = path.resolve(strict=True)
    config_path = run / "config.json"
    cfg = load(config_path)
    if (cfg.run != run.name or not cfg.prune.enabled or cfg.prune.bounded_method != "curvature"
            or cfg.prune.budget_neg or any(getattr(cfg.init, key, None) is not None for key in (
                "damage", "selection", "saved_mask_repair", "attenuation_steps", "exchange_reserve",
            ))):
        raise ValueError(f"Expected a positive signed curvature opening at {run}")
    source = Path(cfg.init.ckpt).resolve(strict=True)
    pack = Path(cfg.prune.bounded_pack).resolve(strict=True)
    manifest = pack.with_suffix(".json").read_bytes()
    receipt = json.loads(manifest)
    if (receipt["source"] != str(source) or receipt["sha256"] != cfg.prune.bounded_digest
            or receipt["target"] != cfg.prune.adaptive_cut_target):
        raise ValueError(f"Archived pack receipt differs from the opening at {run}")
    return Opening(run, cfg, _sha(config_path.read_bytes()), source, pack, receipt, _sha(manifest))


def _file_identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _verify_opening(arm, step):
    first_cut = arm.receipt["initial_cut"]
    openings = [row for _, row in complete_metric_lines((arm.run / "metrics.jsonl").read_bytes())
                if row["kind"] == "prune" and "first_mask_sha256" in row]
    if (len(openings) != 1 or openings[0]["step"] != step or openings[0]["first_mask_sha256"] != arm.receipt["sha256"]
            or any(openings[0].get(key) != first_cut[key] for key in ("pos_n", "neg_n", "pos_sum"))):
        raise ValueError(f"Archived pack does not match the recorded opening at {arm.run}")


def _panel_indices(arms, step):
    labels = PackedImageNet(arms[0].config.data.root, "train").labels
    original = shuffled_subset(labels, 10, step)
    calibration, screen = original[:GRADIENT_IMAGES], original[GRADIENT_IMAGES:GRADIENT_IMAGES + PANEL_SIZE]
    calibration_sha, screen_sha = _indices_sha(calibration), _indices_sha(screen)
    if (len(calibration) != GRADIENT_IMAGES or len(screen) != PANEL_SIZE
            or len(set(calibration + screen)) != GRADIENT_IMAGES + PANEL_SIZE):
        raise ValueError("The archived training panels cannot be reconstructed")
    for arm in arms:
        receipt = arm.receipt
        panel = receipt["training_screen"]
        if (receipt["training_images"] != GRADIENT_IMAGES or panel["images"] != PANEL_SIZE
                or panel["calibration_indices_sha256"] != calibration_sha or panel["indices_sha256"] != screen_sha):
            raise ValueError(f"Archived training panels differ from the calibration receipt at {arm.run}")
    eligible = np.setdiff1d(np.arange(len(labels)), calibration + screen)
    indices = np.random.default_rng(step).choice(eligible, 2 * PANEL_SIZE, replace=False).tolist()
    return (indices[:PANEL_SIZE], indices[PANEL_SIZE:]), {"gradient_sha256": calibration_sha, "screen_sha256": screen_sha}


def _state(arm, meta):
    cfg = arm.config
    device = torch.device("cuda:0")
    model = build_model(pretrained=False, drop_rate=cfg.model.drop_rate, drop_path_rate=cfg.model.drop_path_rate,
                        grad_checkpointing=cfg.model.grad_checkpointing).to(device, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(arm.source / "model.pt", map_location="cpu", mmap=True, weights_only=True))
    items = prunable(model)
    halt = HaltWeights([item.param for item in items])
    halt.load_state_dict(torch.load(arm.source / "halt.pt", map_location="cpu", mmap=True, weights_only=True))
    tracker = meta.get("tracker") or {}
    if cfg.defrost.enabled and getattr(cfg.defrost, "rebase_on_branch", False):
        halt.rebase_protection(tracker.get("protection_every", 250), cfg.prune.every)
    return SimpleNamespace(cfg=cfg, device=device, model=model, prunables=items, halt=halt)


@torch.no_grad()
def _score_opening(state, arm, panels, baselines):
    started = time.monotonic()
    state.cfg = arm.config
    prune = arm.config.prune
    exclude = tuple(i for i, item in enumerate(state.prunables) if item.group in (prune.exclude_groups or ()))
    state.pruner = SignedPruner(prune.budget_pos, prune.budget_neg, prune.noise_floor, prune.max_count, exclude)
    pack = verified_bounded_pack(state, arm.source, arm.pack, prune.bounded_digest)
    stats = pack["stats"]
    if (pack.get("training_screen") != arm.receipt["training_screen"]
            or any(stats[key] != arm.receipt["initial_cut"][key] for key in ("pos_n", "neg_n", "pos_sum"))):
        raise ValueError(f"Pack data differs from the archived receipt at {arm.run}")
    tensors = {item.name: (matrix(item.param), matrix(mask))
               for item, mask in zip(state.prunables, state.halt.masks, strict=True) if item.name in pack["edits"]}
    saved = {}
    torch.cuda.synchronize(state.device)
    verified_seconds = time.monotonic() - started
    started = time.monotonic()
    try:
        for name, edit in pack["edits"].items():
            weight, mask = tensors[name]
            rows = (edit["index"] // weight.shape[1]).unique()
            saved[name] = (rows, weight[rows], mask[rows])
        apply_edits(state, pack["layout"], pack["edits"], stats, prune.bounded_method)
        torch.cuda.synchronize(state.device)
        apply_seconds = time.monotonic() - started
        measured = []
        for panel, baseline in zip(panels, baselines, strict=True):
            started = time.monotonic()
            score = score_training_panel(state, panel, deterministic=True)
            measured.append({"ce": score.loss, "delta_ce": score.loss - baseline.loss,
                             "correct": int(score.correct.sum()), "mean_margin": float(score.margin.mean()),
                             "seconds": time.monotonic() - started, **compare_training_panel(baseline, score)})
    finally:
        for name, (rows, weights, masks) in saved.items():
            weight, mask = tensors[name]
            weight[rows], mask[rows] = weights, masks
        torch.cuda.synchronize(state.device)
    return {"run": str(arm.run), "config_sha256": arm.config_sha256, "pack": str(arm.pack), "pack_sha256": prune.bounded_digest,
            "receipt_sha256": arm.receipt_sha256, "shared_calibration_origin": arm.receipt.get("shared_calibration_origin"),
            "target": arm.receipt["target"], "positive_removals": stats["pos_n"], "negative_removals": stats["neg_n"],
            "signed_spend": stats["pos_sum"], "risk_cap": arm.receipt["risk_cap"], "verify_seconds": verified_seconds,
            "apply_seconds": apply_seconds, "panels": measured}


def audit(run_paths):
    started = time.monotonic()
    arms = [_opening(path) for path in run_paths]
    anchor = arms[0]
    if len({arm.pack for arm in arms}) != len(arms) or any(
        arm.source != anchor.source or any(to_dict(getattr(arm.config, key)) != to_dict(getattr(anchor.config, key))
                                           for key in ("data", "aug", "model"))
        or arm.config.prune.every != anchor.config.prune.every
        or (arm.config.defrost.enabled, getattr(arm.config.defrost, "rebase_on_branch", False))
        != (anchor.config.defrost.enabled, getattr(anchor.config.defrost, "rebase_on_branch", False))
        for arm in arms
    ):
        raise ValueError("Openings must use distinct packs from the same parent and the same panel and protection recipe")
    source = anchor.source
    source_files = {name: _file_identity(source / name) for name in ("model.pt", "halt.pt", "meta.json")}
    metadata = (source / "meta.json").read_bytes()
    meta = json.loads(metadata)
    step = meta["step"]
    if source.name != f"step_{step:08d}" or meta["removed_since_defrost"]:
        raise ValueError("Expected the exact common checkpoint after its scheduled returns")
    for arm in arms:
        _verify_opening(arm, step)
    indices, original = _panel_indices(arms, step)
    panels = [list(list_loader(anchor.config.data.root, panel, aug_cfg(anchor.config), step,
                              batch_size=anchor.config.data.batch_size, workers=2, augment=False, split="train"))
              for panel in indices]

    before_restore = time.monotonic()
    configure_cuda_training()
    state = _state(anchor, meta)
    torch.cuda.synchronize(state.device)
    restore_seconds = time.monotonic() - before_restore
    baselines, reports = [], []
    for panel_ids, batches in zip(indices, panels, strict=True):
        before_score = time.monotonic()
        score = score_training_panel(state, batches, deterministic=True)
        baselines.append(score)
        reports.append({"images": len(panel_ids), "indices_sha256": _indices_sha(panel_ids), "indices": panel_ids,
                        "baseline_ce": score.loss, "baseline_correct": int(score.correct.sum()),
                        "baseline_mean_margin": float(score.margin.mean()), "baseline_seconds": time.monotonic() - before_score})
    measured = [_score_opening(state, arm, panels, baselines) for arm in arms]
    if source_files != {name: _file_identity(source / name) for name in source_files}:
        raise ValueError("The common source checkpoint changed during the audit")
    return {"source": str(source), "source_step": step, "source_files": source_files, "source_meta_sha256": _sha(metadata),
            "device": torch.cuda.get_device_name(state.device), "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "split": "train", "evaluator": DETERMINISTIC_HOLDOUT,
            "panel_seed": step, "excluded_panel_digests": original,
            "panels": reports, "openings": measured, "restore_seconds": restore_seconds, "seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True, help="Existing candidate run directory; repeat for each pack")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args()
    if len(args.run) < 2:
        parser.error("pass --run at least twice to compare openings")
    output = args.output.resolve()
    with LOCK.open("r") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "CUDA device 0 is reserved by the campaign.\n")
        if output.exists():
            parser.error(f"output already exists: {output}")
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != AUDITED_RMSNORM_DEVICE:
            parser.error(f"expected the campaign's {AUDITED_RMSNORM_DEVICE} at CUDA device 0")
        report = audit(args.run)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as staging:
            path = Path(staging) / "report.json"
            path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            if output.exists():
                parser.error(f"output already exists: {output}")
            path.replace(output)
        print(output)


if __name__ == "__main__":
    main()
