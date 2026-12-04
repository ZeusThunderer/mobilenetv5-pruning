"""Freeze a named restoration from a complete train-only diag.py gradient dump."""

import argparse
import hashlib
import json
import os
import pickle
import tempfile
import time
from dataclasses import replace
from math import prod
from pathlib import Path

import numpy as np
import torch

from sparsify.diagnostics.grads import load_dump
from sparsify.models.mnv5 import build_model
from sparsify.models.params import prunable
from sparsify.pruning.saved_mask_repair import (
    checkpoint_config,
    checkpoint_step,
    digest_file,
    rank_repair,
    read_lineage,
    source_identity,
)


def _newly_halted(name, old_weight, new_weight, old_mask, new_mask):
    old, new, before, after = (tensor.detach().numpy() for tensor in (old_weight, new_weight, old_mask, new_mask))
    added = 0
    # Keep temporary data bounded and use single-threaded array operations on
    # the mapped storages, including channels-last Conv2d tensors.
    rows = max(1, 1_000_000 // max(1, prod(before.shape[1:])))
    for start in range(0, len(before), rows):
        part = slice(start, start + rows)
        if np.any(before[part] & ~after[part]):
            raise ValueError(f"Saved candidate unhalts a parent position in {name}")
        if np.any((old[part] != 0) & before[part]) or np.any((new[part] != 0) & after[part]):
            raise ValueError(f"Saved mask order or zero positions differ from the model in {name}")
        added += np.count_nonzero(after[part] & ~before[part])
    return added


def stage3_damage_blocks(parent: Path, candidate: Path, expected_net: int) -> list[list[int]]:
    """Choose the four last-stage blocks with the most verified new mask positions."""
    if type(expected_net) is not int or expected_net <= 0:
        raise ValueError("Block selection requires a positive expected net mask count")
    try:
        read_lineage(parent, candidate)
        old_weights, new_weights = (torch.load(path / "model.pt", map_location="cpu", mmap=True, weights_only=True)
                                    for path in (parent, candidate))
        before, after = (torch.load(path / "halt.pt", map_location="cpu", mmap=True, weights_only=True)["masks"]
                         for path in (parent, candidate))
    except (OSError, EOFError, KeyError, TypeError, IndexError, AttributeError, RuntimeError, pickle.UnpicklingError) as exc:
        raise ValueError("Cannot verify saved damage checkpoint inputs") from exc
    with torch.device("meta"):
        items = prunable(build_model(pretrained=False, grad_checkpointing=False))
    order = tuple(item.name for item in items)
    names = set(order)
    if (not isinstance(old_weights, dict) or not isinstance(new_weights, dict)
            or tuple(old_weights) != tuple(new_weights)
            or tuple(name for name in old_weights if name in names) != order):
        raise ValueError("Saved model order differs from the canonical prunable order")
    if not isinstance(before, list) or not isinstance(after, list) or len(before) != len(after) or len(after) != len(items):
        raise ValueError("Saved mask order has a different number of prunable tensors")

    total, damage = 0, {}
    for item, old_mask, new_mask in zip(items, before, after, strict=True):
        name = item.name
        old, new = old_weights[name], new_weights[name]
        tensors = (old, new, old_mask, new_mask)
        dtypes = (torch.float32, torch.float32, torch.bool, torch.bool)
        if any(not isinstance(tensor, torch.Tensor) or tensor.shape != item.param.shape or tensor.dtype != dtype
               or tensor.layout != torch.strided or tensor.device.type != "cpu"
               for tensor, dtype in zip(tensors, dtypes, strict=True)):
            raise ValueError(f"Saved mask or weight shape or dtype differs in {name}")
        added = _newly_halted(name, *tensors)
        total += added
        if added and name.startswith("blocks.3."):
            block = int(name.split(".")[2])
            damage[block] = damage.get(block, 0) + added
    if total != expected_net:
        raise ValueError(f"Saved mask adds {total} positions, expected {expected_net}")
    if len(damage) < 4:
        raise ValueError("Saved mask does not show damage in four stage 3 blocks")
    return [[3, block] for block in sorted(damage, key=lambda block: (-damage[block], block))[:4]]


def write_plan(path, plan):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as staged:
        torch.save(plan, staged)
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, path)


def read_gradient(candidate, path, config):
    metadata = path.with_suffix(".json").read_bytes()
    record = json.loads(metadata)
    dump = load_dump(path)
    if (Path(record["ckpt"]).resolve() != candidate.resolve() or record["split"] != "train"
            or record["objective"] != "train" or record["no_aug"] is not False
            or record["snapshot_target"] is not None or record["smoothing"] != 0.
            or record["name"] != path.stem or record["n"] != dump["n"]
            or type(record["per_class"]) is not int or not 1 <= record["per_class"] <= 8
            or record["n"] != 1000 * record["per_class"] or record["images"] not in (None, record["n"])
            or Path(record["root"]).resolve() != Path(config["data"]["root"]).resolve()
            or any(config["aug"][key] for key in ("mixup", "cutmix"))):
        raise ValueError("Saved repair requires a complete augmented hard-label train gradient from this candidate")
    identity = {"metadata_sha256": hashlib.sha256(metadata).hexdigest(), "sha256": digest_file(path),
                "subset_seed": record["subset_seed"], "aug_seed": record["aug_seed"],
                "dropout_seed": record["dropout_seed"], "elapsed_seconds": record["elapsed_seconds"]}
    return dump, identity


def prepare(parent, candidate, gradient, output, max_returns):
    started = time.monotonic()
    if output.exists():
        raise FileExistsError(output)
    lineage = read_lineage(parent, candidate)
    cfg = json.loads(checkpoint_config(candidate).read_text())
    dump, gradient_identity = read_gradient(candidate, gradient, cfg)
    candidate_weights = torch.load(candidate / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    accepted = torch.load(parent / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    before, after = (torch.load(path / "halt.pt", map_location="cpu", mmap=True, weights_only=True)["masks"]
                     for path in (parent, candidate))
    with torch.device("meta"):
        model = build_model(pretrained=False, grad_checkpointing=False)
    items = [replace(item, param=candidate_weights[item.name]) for item in prunable(model)]
    plan = rank_repair(items, after, accepted, before, dump["sums"], images=dump["n"], cap=max_returns)
    plan.update(version=1, split="train", objective="hard_label_ce", step=checkpoint_step(candidate), lineage=lineage,
                gradient=gradient_identity, parent=source_identity(parent), candidate=source_identity(candidate))
    write_plan(output, plan)
    report = {key: value for key, value in plan.items() if key != "picks"}
    print(json.dumps({**report, "path": str(output), "sha256": digest_file(output),
                      "seconds": time.monotonic() - started}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--gradient", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-returns", required=True, type=int)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    prepare(args.parent, args.candidate, args.gradient, args.output, args.max_returns)


if __name__ == "__main__":
    main()
