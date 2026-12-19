"""Small atomic cursor and rotating, lossless snapshots for the LAMP experiment."""
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

from ..pruning.lamp import LampMask, live_count


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def record(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)
    sync_directory(path.parent)


def headroom(volume, additional):
    if shutil.disk_usage(volume).free < additional + 5 * 2**30:
        raise OSError(f"Insufficient checkpoint reserve on {volume}")


def save_tensors(path, data):
    # Reuse blocks in the inactive slot. The published slot is never opened for writing.
    with path.open("r+b" if path.exists() else "wb") as file:
        torch.save(data, file)
        file.truncate()
        file.flush()
        os.fsync(file.fileno())
    sync_directory(path.parent)


@torch.no_grad()
def snapshot(root, cursor, model, average, mask, optimizer):
    """Adam is elementwise. Only live coordinates need moments under a monotone mask."""
    slot = 1 - cursor.get("slot", 1)
    path = root / f"resume-{slot}.pt"
    if live_count(mask.items) != mask.live:
        raise ValueError("Inconsistent physical count at snapshot")
    packed = {}
    ema = dict(average.named_parameters())
    for name, param in model.named_parameters():
        state = optimizer.state[param]
        active = ~mask.zeros[name] if name in mask.zeros else None
        values = (ema[name], state["exp_avg"], state["exp_avg_sq"])
        packed[name] = (state["step"], *(v[active] if active is not None else v for v in values))
    identity = {k: cursor[k] for k in ("experiment", "step", "stage", "offset")}
    save_tensors(path, {"identity": identity, "model": model.state_dict(), "packed": packed,
                        "pending": mask.pending})
    cursor.update(slot=slot, resume_sha256=digest(path))
    record(root / "cursor.json", cursor)


@torch.no_grad()
def restore(root, cursor, model, average, optimizer):
    path = root / f"resume-{cursor['slot']}.pt"
    if digest(path) != cursor["resume_sha256"]:
        raise ValueError("Resume digest mismatch")
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    identity = {k: cursor[k] for k in ("experiment", "step", "stage", "offset")}
    if data["identity"] != identity:
        raise ValueError("Snapshot and training cursor differ")
    model.load_state_dict(data["model"])
    average.load_state_dict(data["model"])
    mask = LampMask(model)
    for name, ids in data["pending"].items():
        if name not in mask.zeros or ids.dtype != torch.long or ids.ndim != 1:
            raise ValueError("Invalid unfinished fade")
        active = mask.zeros[name].view(-1)
        ids = ids.to(active.device, copy=True)
        if not len(ids) or ids.min() < 0 or ids.max() >= len(active) or active[ids].any():
            raise ValueError("Invalid unfinished coordinates")
        mask.pending[name] = ids
    ema = dict(average.named_parameters())
    for name, param in model.named_parameters():
        step, avg, first, second = data["packed"][name]
        state = optimizer.state[param]
        state["step"] = step.to(param.device, copy=True) if optimizer.defaults["fused"] else step.clone()
        state["exp_avg"] = torch.zeros_like(param)
        state["exp_avg_sq"] = torch.zeros_like(param)
        active = ~mask.zeros[name] if name in mask.zeros else None
        for dest, stored in zip((ema[name], state["exp_avg"], state["exp_avg_sq"]), (avg, first, second)):
            if active is None:
                dest.copy_(stored)
            else:
                dest[active] = stored.to(param.device)
    return mask


def export_model(root, model, row, *, slot=None):
    """Commit a model-only checkpoint for the same evaluator used for the signed branch."""
    directory = root / (f"step_{row['step']:08d}" if slot is None else f"slot_{slot}")
    directory.mkdir(exist_ok=True, parents=True)
    model_file = directory / "model.pt"
    pending = directory / "model.partial"
    save_tensors(pending, model.state_dict())
    pending.replace(model_file)
    result = {**row, "checkpoint": str(directory.resolve()), "model_sha256": digest(model_file)}
    record(directory / "meta.json", result)
    return result
