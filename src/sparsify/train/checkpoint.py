"""Full-state checkpoints: one file per component, written to a temp dir and renamed atomically.

Data position and augmentation seeds are derived from the run's batch configuration, seed and step.
torch.save copies CUDA storages to host one at a time, so host RAM peak ≈ the largest single component file
being pickled, not the whole checkpoint.
"""
import json
import os
import shutil
import time
from pathlib import Path

import torch

from ..oscache import drop_page_cache

COMPONENTS = ("model", "optimizer", "scheduler", "collector", "halt", "pruner", "defroster", "exchange", "scaler", "recovery_average")
NEXT_BRANCH_COMPONENTS = frozenset(("model", "optimizer", "halt"))
CHECKPOINT_CACHE_MIN_AVAILABLE_KIB = 6 * 2**20


def _obj(state, name):
    return getattr(state, name, None)


def enough_memory_for_parent_pages() -> bool:
    # One MobileNetV5 parent uses about 3.9 GiB for these three file-backed components.
    try:
        with Path("/proc/meminfo").open() as meminfo:
            available = next((line.split()[1] for line in meminfo if line.startswith("MemAvailable:")), "0")
        return int(available) >= CHECKPOINT_CACHE_MIN_AVAILABLE_KIB
    except (OSError, ValueError, IndexError):
        return False


def save(state, run_dir: Path, tag: str | None = None, keep_last: int = 3, *, cache_for_next_branch=False) -> Path:
    ck = Path(run_dir) / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    name = f"step_{state.step:08d}" + (f"_{tag}" if tag else "")
    tmp, final = ck / f".{name}.tmp", ck / name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    t0 = time.time()
    reusable = NEXT_BRANCH_COMPONENTS if cache_for_next_branch and enough_memory_for_parent_pages() else ()
    for c in COMPONENTS:
        obj = _obj(state, c)
        if obj is not None:
            file = tmp / f"{c}.pt"
            torch.save(obj.state_dict(), file)
            if c in reusable:
                with file.open("rb") as handle:
                    os.fsync(handle.fileno())
            else:
                drop_page_cache(file, sync=True)
    meta = {"step": state.step, "removed_since_defrost": state.removed_since_defrost, "tag": tag,
            "tracker": getattr(state, "tracker", None), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    (ck / "latest").write_text(name)
    _rotate(ck, keep_last)
    print(f"checkpoint {final} ({sum(f.stat().st_size for f in final.iterdir()) / 2**30:.2f} GiB, "
          f"{time.time() - t0:.1f} s)", flush=True)
    return final


def tag(path: Path, tag: str, unique: bool = False) -> Path:
    """Keep checkpoint `path` under a tag (`step_X_<tag>`) via hard links: no copy, survives rotation of `path`.

    `unique=True` deletes other checkpoints with the same tag (e.g. `best`).
    """
    path = Path(path)
    dst = path.parent / f"{path.name.split('_')[0]}_{path.name.split('_')[1]}_{tag}"
    if unique:
        for p in path.parent.glob(f"step_*_{tag}"):
            if p != dst:
                shutil.rmtree(p)
    if not dst.exists():
        tmp = path.parent / f".{dst.name}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        for f in path.iterdir():
            os.link(f, tmp / f.name)
        tmp.rename(dst)
    return dst


def exists(run_dir: Path, step: int) -> Path | None:
    p = Path(run_dir) / "ckpt" / f"step_{step:08d}"
    return p if p.exists() else None


def _rotate(ck: Path, keep_last: int) -> None:
    plain = sorted(p for p in ck.glob("step_*") if p.is_dir() and p.name.count("_") == 1)
    for p in plain[:-keep_last] if keep_last > 0 else []:
        shutil.rmtree(p)


def resolve(run_dir: Path, which: str = "latest") -> Path:
    ck = Path(run_dir) / "ckpt"
    if which == "latest":
        which = (ck / "latest").read_text().strip()
    p = Path(which)
    return p if p.is_absolute() or p.exists() else ck / which


def load(state, path: Path, *, branch: bool = False, fresh_gradients: bool = False,
         adam_second_moments_only: bool = False) -> None:
    """Restore every component + step. `branch=True` (start of a new run from another run's checkpoint) leaves
    the run-local bookkeeping alone: early-stop/best tracker. A branch can begin with an empty gradient window.
    Adam second moments alone are for calibration that never steps the optimizer.
    Always followed by `apply_hparams` (see state.py)."""
    from .state import apply_hparams
    path = Path(path)
    if fresh_gradients and not branch:
        raise ValueError("Only a new branch can start with a fresh gradient window")
    if adam_second_moments_only and not (branch and fresh_gradients):
        raise ValueError("Partial Adam state requires fresh-branch calibration")
    fp16 = _obj(state, "scaler") is not None
    if fp16 and not branch and not (path / "scaler.pt").is_file():
        raise ValueError(f"FP16 resume requires saved scaler state: {path}")
    # Transfer from mapped CPU storages so the smaller FP16 device doesn't hold duplicate component copies.
    device = "cpu" if fp16 else state.device
    # Standalone calibration and its trainer both read this parent. The full training restore
    # releases these pages, and the OS can reclaim them under memory pressure in the meantime.
    reusable = NEXT_BRANCH_COMPONENTS if adam_second_moments_only and enough_memory_for_parent_pages() else ()
    for c in COMPONENTS:
        obj, f = _obj(state, c), path / f"{c}.pt"
        if c == "recovery_average":
            if branch:
                continue
            if obj is not None and not f.is_file():
                raise ValueError("Recovery weight averaging requires its saved state on resume")
        if c == "collector" and obj is not None and fresh_gradients:
            obj.reset()
            continue
        if obj is None or not f.exists():
            continue
        if c == "optimizer" and adam_second_moments_only:
            data = torch.load(f, map_location="cpu", weights_only=True, mmap=True)
            # Keep the original groups and bias-correction step. Adam's first
            # moment is never read by the calibration selector.
            data["state"] = {index: {key: value for key, value in moment.items() if key in ("step", "exp_avg_sq")}
                             for index, moment in data["state"].items()}
            obj.load_state_dict(data)
        else:
            obj.load_state_dict(torch.load(f, map_location=device, weights_only=False, mmap=fp16))
        if c not in reusable:
            drop_page_cache(f)
    meta = json.loads((path / "meta.json").read_text())
    state.step = meta["step"]
    state.removed_since_defrost = meta["removed_since_defrost"]
    if not branch and meta.get("tracker") is not None and hasattr(state, "tracker"):
        state.tracker = meta["tracker"]
    if hasattr(state, "cfg"):
        apply_hparams(state)
    print(f"{'branched' if branch else 'resumed'} from {path} at step {state.step}", flush=True)
