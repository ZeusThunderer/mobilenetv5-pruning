"""Full-state checkpoints: one file per component, written to a temp dir and renamed atomically.

Data position and augmentation seeds are derived from the run's batch configuration, seed and step.
torch.save copies CUDA storages to host one at a time, so host RAM peak ≈ the largest single component file
being pickled, not the whole checkpoint.
"""
import json
import os
import re
import shutil
import stat
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import torch

from ..oscache import drop_page_cache
from ..pruning.compensated_attenuation import (
    OFFSETS,
    CompensatedAttenuation,
    attenuation_enabled,
    attenuation_offsets,
    attenuation_source,
    pending_reservation,
    recent_compensated_returns_enabled,
    recent_postmask_enabled,
)
from ..pruning.halt import HaltWeights
from .checkpoint_format import (
    ATTENUATION_COMPONENT,
    EXPIRED_COLLECTOR,
    RECENT_POSTMASK,
    expired_collector_receipt,
    verify_expired_collector,
)
from .config import to_dict

COMPONENTS = ("model", "optimizer", "scheduler", "collector", "halt", "pruner", "defroster", "exchange", "scaler", "recovery_average")
NEXT_BRANCH_COMPONENTS = frozenset(("model", "optimizer", "halt"))
TERMINAL_PAYLOAD_COMPONENTS = ("model", "optimizer")
CHECKPOINT_CACHE_MIN_AVAILABLE_KIB = 6 * 2**20
ATTENUATION_SOURCE = "compensated_attenuation_source"
ATTENUATION_OFFSETS = "compensated_attenuation_offsets"


def _obj(state, name):
    return getattr(state, name, None)


def _postmask_receipt(state, attenuation, *, compensate_returns=False):
    defroster = _obj(state, "defroster")
    if defroster is None:
        raise ValueError("Post-mask gradients require a recent defroster")
    pending = defroster.pending_recent
    expected_compensation = None
    if pending is not None and (not isinstance(pending, tuple) or len(pending) != 2 or type(pending[0]) is not int
                                or not pending[0] <= state.step < pending[0] + state.cfg.defrost.offset):
        raise ValueError("Invalid pending post-mask return step")
    if attenuation is not None or pending is None:
        if defroster.recent_gradient_prefix is not None:
            raise ValueError("Post-mask gradient prefix requires a pending cut that has finished masking")
    else:
        cut_step = pending[0]
        history = state.pruner.history
        if not history or history[-1].get("step") != cut_step:
            raise ValueError("Post-mask gradient prefix does not match the pruning history")
        row = history[-1]
        prefix_steps = attenuation_offsets(state.cfg)[-1] if "attenuation_digest" in row else 0
        if row.get("applied_step", cut_step) != cut_step + prefix_steps:
            raise ValueError("Post-mask gradient prefix does not match the masking schedule")
        defroster.verify_recent_gradient_prefix(state.collector, cut_step, state.step,
                                                expected_steps=prefix_steps)
        if compensate_returns and prefix_steps:
            expected_compensation = cut_step, row["attenuation_digest"]
    compensation = defroster.recent_compensation
    if expected_compensation is None:
        if compensation is not None:
            raise ValueError("Unexpected recent compensation in checkpoint")
    elif (not isinstance(compensation, tuple) or len(compensation) != 3 or compensation[:2] != expected_compensation
          or not isinstance(compensation[2], dict)):
        raise ValueError("Recent compensation checkpoint does not match the finalized attenuation")
    receipt = {"pending_cut_step": pending[0] if pending is not None else None}
    if compensate_returns:
        receipt["compensated_returns"] = True
    return receipt


def enough_memory_for_parent_pages() -> bool:
    # One MobileNetV5 parent uses about 3.9 GiB for these three file-backed components.
    try:
        with Path("/proc/meminfo").open() as meminfo:
            available = next((line.split()[1] for line in meminfo if line.startswith("MemAvailable:")), "0")
        return int(available) >= CHECKPOINT_CACHE_MIN_AVAILABLE_KIB
    except (OSError, ValueError, IndexError):
        return False


def _finished_collector(state, step):
    """Identify an unchanged collector in bounded recovery."""
    cfg = _obj(state, "cfg")
    training = _obj(cfg, "train")
    until = _obj(training, "collect_until_step")
    collector = _obj(state, "collector")
    moving_average = _obj(training, "moving_recovery_average_start")
    if (collector is not None and type(until) is int and step > until
            and _obj(_obj(cfg, "prune"), "bounded_pack")
            and (_obj(_obj(training, "recovery"), "paired_holdout")
                 or type(moving_average) is int and moving_average > until)):
        return collector, collector.revision, collector.beta, collector.steps
    return None


def _bounded_returns_finished(state, expired):
    defroster = _obj(state, "defroster")
    if not all(_obj(defroster, key) is None for key in ("pending_recent", "recent_gradient_prefix", "recent_compensation")):
        return False
    cuts = expired.get("cut_steps", [expired["cut_step"]])
    offset = expired["return_step"] - expired["cut_step"]
    history = _obj(defroster, "history") or []
    returns = [(row.get("step"), row.get("recent_cut_step"), row.get("recent_gradient_steps")) for row in history[-len(cuts):]]
    if returns != [(step + offset, step, offset) for step in cuts]:
        return False
    if expired["version"] == 2:
        history = _obj(_obj(state, "pruner"), "history") or []
        return [row.get("step") for row in history[-len(cuts):]] == cuts
    return True


def _file_identity(path):
    try:
        info = path.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _link_checkpoint_file(destination, saved):
    # The source has already been flushed. Rotation can unlink either directory independently.
    _, source, identity = saved
    if source.parent.parent.resolve() != destination.parent.parent.resolve() or _file_identity(source) != identity:
        return False
    try:
        os.link(source, destination)
    except FileExistsError:
        raise
    except OSError:
        return False
    if _file_identity(destination) == identity:
        return True
    destination.unlink()
    return False


def _halt_revision(state, finished_collector):
    halt = _obj(state, "halt")
    cfg = _obj(state, "cfg")
    fixed = _obj(_obj(cfg, "prune"), "enabled") is False and _obj(_obj(cfg, "defrost"), "enabled") is False
    if type(halt) is not HaltWeights or not (fixed or finished_collector is not None):
        return None
    tensors = (*halt.masks, *halt.protect)
    if any(tensor.is_inference() for tensor in tensors):
        return None
    # Keep the tensor objects alive and track PyTorch's in-place updates between saves.
    return tuple((tensor, tensor._version) for tensor in tensors)


def _same_halt_revision(current, saved):
    return len(current) == len(saved) and all(
        tensor is previous and version == saved_version
        for (tensor, version), (previous, saved_version) in zip(current, saved, strict=True)
    )


class TerminalPayload:
    """Write immutable terminal tensors while the fixed-mask holdout runs."""

    def __init__(self, state, checkpoint_dir):
        self.step = state.step
        self.directory = tempfile.TemporaryDirectory(prefix=f".terminal_{self.step:08d}-", dir=checkpoint_dir)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="terminal-checkpoint")
        try:
            components = {name: _obj(state, name).state_dict() for name in TERMINAL_PAYLOAD_COMPONENTS}
            stream = ready = None
            if state.device.type == "cuda":
                stream = torch.cuda.Stream(device=state.device)
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(state.device))
            self.result = self.worker.submit(self.write, components, stream, ready)
        except BaseException:
            self.close()
            raise

    def write(self, components, stream, ready):
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if stream is not None:
                stream.wait_event(ready)
            for name, state_dict in components.items():
                file = Path(self.directory.name) / f"{name}.pt"
                torch.save(state_dict, file)
                drop_page_cache(file, sync=True)

    def move_into(self, destination):
        moved = []
        try:
            self.result.result()
            for name in TERMINAL_PAYLOAD_COMPONENTS:
                file = destination / f"{name}.pt"
                os.replace(Path(self.directory.name) / file.name, file)
                moved.append(file)
        except (OSError, RuntimeError, ValueError) as error:
            for file in moved:
                file.unlink()
            print(f"Saving terminal checkpoint synchronously after staging failed: {error}", flush=True)
            return ()
        return TERMINAL_PAYLOAD_COMPONENTS

    def close(self):
        self.worker.shutdown(wait=True)
        self.directory.cleanup()


def start_terminal_payload(state, run_dir):
    if not enough_memory_for_parent_pages():
        return
    try:
        step_dir = Path(run_dir) / "ckpt"
        step_dir.mkdir(parents=True, exist_ok=True)
        clear_stale_terminal_payloads(run_dir)
        state._terminal_payload = TerminalPayload(state, step_dir)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Saving terminal checkpoint synchronously after staging failed: {error}", flush=True)


def clear_stale_terminal_payloads(run_dir):
    """Reclaim temporary output after the previous writer has exited."""
    directory = Path(run_dir) / "ckpt"
    if not directory.is_symlink():
        for path in directory.glob(".terminal_*"):
            if re.fullmatch(r"\.terminal_[0-9]{8,}-[a-z0-9_]{8}", path.name) and not path.is_symlink():
                shutil.rmtree(path, ignore_errors=True)


def discard_terminal_payload(state):
    if (payload := _obj(state, "_terminal_payload")) is not None:
        del state._terminal_payload
        payload.close()


def save(state, run_dir: Path, tag: str | None = None, keep_last: int = 3, *, cache_for_next_branch=False) -> Path:
    attenuation = _obj(state, ATTENUATION_COMPONENT)
    reservation = pending_reservation(getattr(_obj(state, "pruner"), "history", ()))
    source = attenuation_source(state) if attenuation_enabled(state) else None
    offsets = attenuation_offsets(getattr(state, "cfg", None))
    if (attenuation is None) != (reservation is None):
        raise ValueError("Compensated attenuation checkpoint differs from its pending reservation")
    if attenuation is not None:
        if attenuation.receipt["source"] != source:
            raise ValueError("Compensated attenuation checkpoint differs from its pending branch source")
        attenuation.verify_pending(state, reservation, for_checkpoint=True)
    cfg = getattr(state, "cfg", None)
    compensate_returns = recent_compensated_returns_enabled(cfg)
    postmask = (_postmask_receipt(state, attenuation, compensate_returns=compensate_returns)
                if recent_postmask_enabled(cfg) else None)
    ck = Path(run_dir) / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    name = f"step_{state.step:08d}" + (f"_{tag}" if tag else "")
    tmp, final = ck / f".{name}.tmp", ck / name
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    t0 = time.time()
    collector = _finished_collector(state, state.step)
    halt = _halt_revision(state, collector)
    meta = {"step": state.step, "removed_since_defrost": state.removed_since_defrost, "tag": tag,
            "tracker": getattr(state, "tracker", None)}
    if postmask is not None:
        meta[RECENT_POSTMASK] = postmask
    config = Path(run_dir) / "config.json"
    if (collector is not None and attenuation is None and _obj(_obj(cfg, "train"), "retire_expired_collector") is True
            and config.is_file()):
        expired = expired_collector_receipt(to_dict(cfg), meta)
        if (expired is not None and _bounded_returns_finished(state, expired)
                and expired_collector_receipt(json.loads(config.read_bytes()), meta) == expired):
            meta[EXPIRED_COLLECTOR] = expired
    shared_halt = False
    reusable = NEXT_BRANCH_COMPONENTS if cache_for_next_branch and enough_memory_for_parent_pages() else ()
    payload = _obj(state, "_terminal_payload")
    staged = ()
    if payload is not None:
        try:
            if state.step == payload.step:
                staged = payload.move_into(tmp)
        finally:
            discard_terminal_payload(state)
    for c in COMPONENTS:
        if c in staged or c == "collector" and EXPIRED_COLLECTOR in meta:
            continue
        obj = _obj(state, c)
        if obj is not None:
            file = tmp / f"{c}.pt"
            if (c == "collector" and collector is not None and (saved := _obj(state, "_saved_collector")) is not None
                    and collector == saved[0] and _link_checkpoint_file(file, saved)):
                continue
            if (c == "halt" and halt is not None and (saved := _obj(state, "_saved_halt")) is not None
                    and _same_halt_revision(halt, saved[0]) and _link_checkpoint_file(file, saved)):
                shared_halt = True
                continue
            torch.save(obj.state_dict(), file)
            if c in reusable:
                with file.open("rb") as handle:
                    os.fsync(handle.fileno())
            else:
                drop_page_cache(file, sync=True)
    meta["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if source is not None:
        meta[ATTENUATION_SOURCE] = source
        if offsets != OFFSETS:
            meta[ATTENUATION_OFFSETS] = list(offsets)
    if attenuation is not None:
        file = tmp / f"{ATTENUATION_COMPONENT}.pt"
        torch.save(attenuation.state_dict(), file)
        drop_page_cache(file, sync=True)
        meta[ATTENUATION_COMPONENT] = attenuation.receipt
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    (ck / "latest").write_text(name)
    stage = getattr(getattr(cfg, "train", None), "staged_endpoint", None)
    _rotate(ck, keep_last, retain_step=stage)
    source = final / "collector.pt"
    if collector is not None and (identity := _file_identity(source)) is not None:
        state._saved_collector = collector, source, identity
    source = final / "halt.pt"
    if halt is not None and (identity := _file_identity(source)) is not None:
        state._saved_halt = halt, source, identity
    print(f"checkpoint {final} ({sum(f.stat().st_size for f in final.iterdir()) / 2**30:.2f} GiB, "
          f"{time.time() - t0:.1f} s)", flush=True)
    if staged:
        print(f"Staged terminal model and optimizer during holdout at {final}", flush=True)
    if shared_halt:
        print(f"Reused {source.stat().st_size / 2**20:.1f} MiB of unchanged mask state at {final}", flush=True)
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


def _rotate(ck: Path, keep_last: int, *, retain_step: int | None = None) -> None:
    plain = sorted(p for p in ck.glob("step_*") if p.is_dir() and p.name.count("_") == 1)
    retained = f"step_{retain_step:08d}" if retain_step is not None else None
    for p in plain[:-keep_last] if keep_last > 0 else []:
        if p.name != retained:
            shutil.rmtree(p)


def resolve(run_dir: Path, which: str = "latest") -> Path:
    ck = Path(run_dir) / "ckpt"
    if which == "latest":
        which = (ck / "latest").read_text().strip()
    p = Path(which)
    return p if p.is_absolute() or p.exists() else ck / which


def load(state, path: Path, *, branch: bool = False, fresh_gradients: bool = False,
         adam_second_moments_only: bool = False, component_timings: dict | None = None) -> None:
    """Restore every component + step. `branch=True` (start of a new run from another run's checkpoint) leaves
    the run-local bookkeeping alone: early-stop/best tracker. A branch can begin with an empty gradient window.
    Adam second moments alone are for calibration that never steps the optimizer. Optional timings
    measure host time reading and applying the model, optimizer and mask components.
    Always followed by `apply_hparams` (see state.py)."""
    from .state import apply_hparams
    path = Path(path)
    if fresh_gradients and not branch:
        raise ValueError("Only a new branch can start with a fresh gradient window")
    if adam_second_moments_only and not (branch and fresh_gradients):
        raise ValueError("Partial Adam state requires fresh-branch calibration")
    meta = json.loads((path / "meta.json").read_text())
    cfg = getattr(state, "cfg", None)
    has_collector = _obj(state, "collector") is not None
    expired = False
    if EXPIRED_COLLECTOR in meta and (not branch or has_collector):
        config = json.loads((path.parents[1] / "config.json").read_bytes())
        expired = verify_expired_collector(path, config, meta)
        if branch and not fresh_gradients:
            raise ValueError("An expired gradient collector requires fresh gradients on a new branch")
        if not branch and expired_collector_receipt(to_dict(cfg), meta) != meta[EXPIRED_COLLECTOR]:
            raise ValueError("The expired gradient collector schedule changed on resume")
    required = (_obj(_obj(cfg, "prune"), "bounded_single_opening") is True
                or _obj(_obj(cfg, "train"), "retire_expired_collector") is True)
    if not branch and has_collector and required and not expired and not (path / "collector.pt").is_file():
        raise ValueError("A bounded resume requires saved gradients or a verified expired collector receipt")
    postmask = recent_postmask_enabled(cfg)
    compensate_returns = recent_compensated_returns_enabled(cfg)
    saved_postmask = meta.get(RECENT_POSTMASK)
    if RECENT_POSTMASK in meta and (not isinstance(saved_postmask, dict) or "pending_cut_step" not in saved_postmask):
        raise ValueError("Invalid post-mask gradient checkpoint receipt")
    if branch and saved_postmask is not None and saved_postmask["pending_cut_step"] is not None:
        raise ValueError("Cannot branch from a checkpoint with a pending post-mask return")
    if not branch and postmask != (saved_postmask is not None):
        raise ValueError("Post-mask gradient mode changed on resume")
    if not branch and compensate_returns != (saved_postmask or {}).get("compensated_returns", False):
        raise ValueError("Recent compensation mode changed on resume")
    attenuation_file = path / f"{ATTENUATION_COMPONENT}.pt"
    has_marker = ATTENUATION_COMPONENT in meta
    has_payload = attenuation_file.exists()
    if branch and (has_marker or has_payload):
        raise ValueError("Cannot branch from a checkpoint with pending compensated attenuation")
    if has_marker != has_payload or has_marker and not attenuation_enabled(state):
        raise ValueError("Compensated attenuation resume requires the pending marker, payload and enabled mode")
    source = meta.get(ATTENUATION_SOURCE)
    if not branch and source != (attenuation_source(state) if attenuation_enabled(state) else None):
        raise ValueError("Compensated attenuation resume changed its configured source or mode")
    if not branch:
        offsets = attenuation_offsets(getattr(state, "cfg", None))
        if meta.get(ATTENUATION_OFFSETS, list(OFFSETS)) != list(offsets):
            raise ValueError("Compensated attenuation resume changed its ramp schedule")
    if source is not None:
        pruner_file = path / "pruner.pt"
        if not pruner_file.is_file():
            raise ValueError("Compensated attenuation checkpoint requires saved pruning history")
        if branch and _obj(state, "pruner") is None:
            saved_pruner = torch.load(pruner_file, map_location="cpu", weights_only=True)
            if pending_reservation(saved_pruner["history"]) is not None:
                raise ValueError("Cannot branch from a checkpoint with a pending attenuation reservation")
    fp16 = _obj(state, "scaler") is not None
    if fp16 and not branch and not (path / "scaler.pt").is_file():
        raise ValueError(f"FP16 resume requires saved scaler state: {path}")
    # Transfer from mapped CPU storages so the smaller FP16 device doesn't hold duplicate component copies.
    device = "cpu" if fp16 else state.device
    # Calibration and paired pruning arms can each reuse the same immutable
    # parent. Keep its file-backed pages reclaimable under memory pressure.
    training = _obj(cfg, "train")
    recovery = _obj(training, "recovery")
    # Candidate-first recovery measures the paired reference in a later process.
    candidate_first = (_obj(recovery, "stop_infeasible") is True
                       and _obj(training, "deterministic_recovery_holdout") is True
                       and type(_obj(training, "moving_recovery_average_start")) is int)
    paired_parent = (branch and fresh_gradients and _obj(state.device, "type") == "cuda"
                     and _obj(_obj(cfg, "prune"), "bounded_pack") and (_obj(recovery, "paired_holdout") or candidate_first))
    reusable = NEXT_BRANCH_COMPONENTS if (adam_second_moments_only or paired_parent) and enough_memory_for_parent_pages() else ()
    native = {}
    if branch and (directory := os.environ.get("SPARSIFY_PROGRESSIVE_BRANCH_CACHE")):
        from .branch_cache import cached_branch_files

        populate = fresh_gradients or _obj(_obj(cfg, "prune"), "enabled") is not False
        native = cached_branch_files(path, Path(directory), populate=populate)
        if native:
            print(f"Using verified native checkpoint files for {path.name}", flush=True)
    resident = frozenset()
    if branch and not native and (receipt := os.environ.get("SPARSIFY_RESIDENT_BRANCH_FILES")):
        from .branch_cache import resident_branch_files

        try:
            resident = resident_branch_files(path, json.loads(receipt))
        except ValueError:
            pass
        if resident:
            print(f"Using resident mapped checkpoint files for {path.name}: {', '.join(sorted(resident))}", flush=True)
    if hasattr(state, "_saved_collector"):
        del state._saved_collector
    if hasattr(state, "_saved_halt"):
        del state._saved_halt
    for c in COMPONENTS:
        obj, f = _obj(state, c), path / f"{c}.pt"
        if c == "recovery_average":
            if branch:
                continue
            if obj is not None and not f.is_file():
                raise ValueError("Recovery weight averaging requires its saved state on resume")
        if c == "collector" and obj is not None and (fresh_gradients or expired):
            obj.reset()
            continue
        if obj is None or not f.exists():
            continue
        identity = (_file_identity(f) if c == "collector" and not branch
                    and _finished_collector(state, meta["step"]) is not None else None)
        second_moments = c == "optimizer" and adam_second_moments_only
        read_options = {"map_location": "cpu" if second_moments else device, "weights_only": second_moments,
                        "mmap": second_moments or fp16 or f.name in resident}
        load_path = native.get(f.name, f)
        read_started = time.monotonic() if component_timings is not None and c in NEXT_BRANCH_COMPONENTS else None
        try:
            data = torch.load(load_path, **read_options)
        except (FileNotFoundError, RuntimeError) as error:
            if (f.name in resident and isinstance(error, RuntimeError)
                    and str(error).startswith(("mmap can only be used with files saved with", "unable to mmap "))):
                print(f"Using buffered checkpoint reads for {f.name} after a mapping failure", flush=True)
                read_options["mmap"] = False
                data = torch.load(f, **read_options)
            else:
                if load_path == f or isinstance(error, RuntimeError) and load_path.exists():
                    raise
                load_path = f
                data = torch.load(f, **read_options)
        apply_started = time.monotonic() if read_started is not None else None
        if second_moments:
            # Keep the original groups and bias-correction step. Adam's first
            # moment is never read by the calibration selector.
            data["state"] = {index: {key: value for key, value in moment.items() if key in ("step", "exp_avg_sq")}
                             for index, moment in data["state"].items()}
        obj.load_state_dict(data)
        del data
        if apply_started is not None:
            component_timings[c] = {
                "read_seconds": apply_started - read_started,
                "apply_seconds": time.monotonic() - apply_started,
                "mode": "mmap" if read_options["mmap"] else "buffered",
                "source": "native_cache" if load_path != f else "checkpoint",
            }
        if identity is not None and _file_identity(f) == identity:
            state._saved_collector = _finished_collector(state, meta["step"]), f, identity
        if c not in reusable:
            try:
                drop_page_cache(load_path)
            except FileNotFoundError:
                if load_path == f:
                    raise
    state.step = meta["step"]
    state.removed_since_defrost = meta["removed_since_defrost"]
    if not branch and meta.get("tracker") is not None and hasattr(state, "tracker"):
        state.tracker = meta["tracker"]
    if expired and not branch and not _bounded_returns_finished(state, meta[EXPIRED_COLLECTOR]):
        raise ValueError("The expired gradient collector does not match the saved return history")
    reservation = pending_reservation(getattr(_obj(state, "pruner"), "history", ()))
    if branch and reservation is not None:
        raise ValueError("Cannot branch from a checkpoint with a pending attenuation reservation")
    if has_marker != (reservation is not None):
        raise ValueError("Compensated attenuation checkpoint differs from its pending reservation")
    attenuation = None
    if has_marker:
        marker = meta[ATTENUATION_COMPONENT]
        if marker != {"source": source, "selection_step": reservation["step"], "digest": reservation["attenuation_digest"]}:
            raise ValueError("Compensated attenuation checkpoint differs from its pending source or digest")
        saved = torch.load(attenuation_file, map_location="cpu", weights_only=True, mmap=True)
        attenuation = CompensatedAttenuation.restore(state, saved, source=source, digest=marker["digest"])
        attenuation.verify_pending(state, reservation, for_checkpoint=True)
        drop_page_cache(attenuation_file)
    if attenuation is not None or hasattr(state, ATTENUATION_COMPONENT):
        state.compensated_attenuation = attenuation
    if hasattr(state, "cfg"):
        apply_hparams(state)
    if branch and _obj(state, "defroster") is not None:
        state.defroster.clear_returned_updates()
    if postmask and not branch and _postmask_receipt(
        state, attenuation, compensate_returns=compensate_returns,
    ) != saved_postmask:
        raise ValueError("Post-mask gradient checkpoint differs from its pending cut")
    print(f"{'branched' if branch else 'resumed'} from {path} at step {state.step}", flush=True)
