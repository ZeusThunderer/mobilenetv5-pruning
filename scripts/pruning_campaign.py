"""Run guarded, paired positive-cut cycles from two checkpoints at the same step.

Each cycle measures a fresh augmented train gradient, selects a named positive-wdw cut,
trains cut and no-new-cut branches on the same data stream, and requires three paired
holdout evaluations to pass before the next cut. Outputs are append-only and resumable.
"""

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from pruning_compute import ACTIVE_DEADLINE, CHECKPOINT_GRACE_SECONDS, DeadlineReached
from pruning_pilot import GPU, check_recovery, complete_checkpoint, holdout
from pruning_progress import ACTIVE_ARM, WorkerProgress, WorkerStalled

from sparsify.models.params import GROUPS
from sparsify.train.checkpoint_format import (
    CUT_INTERVAL,
    DENSE_CADENCE,
    DENSE_CUTS,
    DENSE_INTERVAL,
    DENSE_STAGE2_MAX_COUNT,
    FINAL_SAFETY_TOP1,
    FINAL_TOP1,
    PROTECTED_WIDE_CUTS,
    RETURN_OFFSET,
    valid_dense_targets,
)
from sparsify.train.config import load
from sparsify.train.recovery import (
    COMPLETE_STEP,
    RECOVERY_DECISION,
    RECOVERY_INTERVAL,
    RecoveryGate,
    paired_recovery_extension,
    require_paired_coverage,
    valid_reference_stage,
)

RUNS = Path("runs")
MIN_FREE = 24 * 2**30
# Count maps to the prune interval, return offset, and protection ticks.
BOUNDED_SCHEDULE = {
    8: (132, 69, 8),
    15: (64, 33, 17),
    16: (64, 33, 17),
    20: (64, 33, 21),
    30: (40, 21, 32),
    31: (64, 33, 17),
    32: (40, 21, 34),
    34: (40, 21, 36),
    35: (64, 33, 17),
    36: (40, 21, 38),
    37: (40, 21, 39),
}


class ResourceUnavailable(RuntimeError):
    """The next training process must wait for GPU memory or checkpoint space."""


class TrainingInputsError(RuntimeError):
    """The saved run config or checkpoint cannot resume the requested training."""


class TrialTimeLimit(RuntimeError):
    """The elapsed allowance for an optional startup comparison was exhausted."""


def check_resources(root: Path, *, minimum_free=MIN_FREE) -> None:
    free = int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                GPU,
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    )
    if free < 12 * 1024:
        raise ResourceUnavailable("RTX 5070 Ti has less than 12 GiB free")
    if shutil.disk_usage(root).free < minimum_free:
        raise ResourceUnavailable(f"Less than {minimum_free / 2**30:g} GiB free at {root}")


PACE_INTERRUPT = ContextVar("pruning_pace_interrupt", default=None)


class PaceInterrupt(RuntimeError):
    """A regular branch yielded its GPU to a persisted pace comparison."""


class EarlyQualityStop(RuntimeError):
    """A completed measurement made the registered quality window impossible."""


class ServiceStop(KeyboardInterrupt):
    """The launcher requested a checkpoint before shutting down."""


def stop_campaign(_signum, _frame):
    raise ServiceStop


def stop_worker(process, grace, *, training):
    try:
        if training:
            # Keep the loader workers alive while the trainer finishes its update.
            process.terminate()
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def wait_training(process, seconds, check_alarm, *, interval=None):
    until = time.monotonic() + seconds
    while True:
        remaining = max(0., until - time.monotonic())
        wait = interval() if interval is not None else 60.
        try:
            return process.wait(timeout=min(wait, remaining))
        except subprocess.TimeoutExpired:
            if remaining <= wait:
                raise
            if check_alarm():
                stop_worker(process, min(90., max(0., until - time.monotonic())), training=True)
                raise PaceInterrupt("Yielded the ordinary training branch to the hourly comparison")


def run_script(path: str, *args: object, timeout: float | None = None) -> None:
    arguments = list(map(str, args))
    training = path == "scripts/train.py"
    activity = ACTIVE_ARM.get()
    if path == "scripts/pruning_reconstruction.py" and getattr(activity, "on_metric", None) is not None:
        arguments.append("--report-restore")
    command = [sys.executable, "-u", path, *arguments]
    native_cache = getattr(activity, "native_branch_cache", None)
    launch = {}
    if native_cache is not None and path in ("scripts/train.py", "scripts/pruning_reconstruction.py"):
        launch["env"] = {**os.environ, "SPARSIFY_PROGRESSIVE_BRANCH_CACHE": str(native_cache)}
    if training and (resident := getattr(activity, "resident_branch", None)) is not None:
        launch.setdefault("env", os.environ.copy())["SPARSIFY_RESIDENT_BRANCH_FILES"] = json.dumps(resident)
    deadline = ACTIVE_DEADLINE.get()
    calendar_limited = False
    if deadline is not None:
        left = deadline - time.time()
        if left <= 0:
            raise DeadlineReached("The campaign deadline has passed")
        if timeout is None or left <= timeout:
            timeout, calendar_limited = left, True
    try:
        if timeout is None and signal.getsignal(signal.SIGTERM) is not stop_campaign:
            subprocess.run(command, check=True, **launch)
        else:
            with subprocess.Popen(command, start_new_session=True, **launch) as process:
                progress = None
                try:
                    grace = CHECKPOINT_GRACE_SECONDS if calendar_limited or training else 20
                    if timeout is not None:
                        grace = min(timeout, grace)
                    progress = (WorkerProgress(activity.path, activity.parent, activity.label, path, arguments, process.pid,
                                               on_metric=activity.on_metric) if activity is not None else None)
                    check_alarm = PACE_INTERRUPT.get() if training else None
                    if (check_alarm or progress) and timeout is not None:
                        def check():
                            if progress is not None:
                                progress.check()
                            return bool(check_alarm and check_alarm())

                        observation = getattr(activity, "watch_terminal_from", None)
                        if progress is None or observation is None or not training or check_alarm is not None:
                            code = wait_training(process, max(0, timeout - grace), check)
                        else:
                            def interval():
                                metric = progress.result.get("last_metric") or {}
                                return 15. if metric.get("step", -1) >= observation else 60.

                            code = wait_training(process, max(0, timeout - grace), check, interval=interval)
                    else:
                        code = process.wait(timeout=max(0, timeout - grace) if timeout is not None else None)
                except subprocess.TimeoutExpired as exc:
                    stop_worker(process, grace, training=training)
                    if calendar_limited:
                        raise DeadlineReached("Stopped the last branch at the campaign deadline") from exc
                    raise TrialTimeLimit("Comparison time allowance exhausted") from exc
                except ServiceStop:
                    stop_worker(process, CHECKPOINT_GRACE_SECONDS if training else 20., training=training)
                    raise
                except EarlyQualityStop:
                    stop_worker(process, grace, training=training)
                    if progress is not None:
                        progress.finished(process.returncode)
                    raise
                except (WorkerStalled, OSError):
                    stop_worker(process, grace, training=training)
                    raise
                if progress is not None:
                    progress.finished(code)
                if code:
                    raise subprocess.CalledProcessError(code, command)
    except subprocess.CalledProcessError as exc:
        if path in ("scripts/train.py", "scripts/pruning_sign_probe.py", "scripts/pruning_reconstruction.py") and exc.returncode == os.EX_TEMPFAIL:
            raise ResourceUnavailable("Insufficient host memory for checkpoint loading") from exc
        if path == "scripts/train.py" and exc.returncode == os.EX_DATAERR:
            raise ValueError("The trainer rejected its frozen calibration inputs") from exc
        if path == "scripts/train.py" and exc.returncode == os.EX_UNAVAILABLE:
            from fast_pruning import QualityStop

            raise QualityStop("No eligible signed victim in the trainer-owned calibration") from exc
        if path == "scripts/train.py" and exc.returncode == os.EX_PROTOCOL:
            from fast_pruning import QualityStop

            raise QualityStop("Bounded cut cannot reach its frozen net minimum") from exc
        raise


def run_link(name: str, root: Path) -> Path:
    """Keep the existing runs layout while storing new checkpoints on the selected disk."""
    target = (root / name).resolve()
    link = RUNS / name
    if link.is_symlink():
        if link.resolve() != target:
            raise RuntimeError(f"{link} points somewhere other than {target}")
        target.mkdir(parents=True, exist_ok=True)
    elif link.exists():
        raise RuntimeError(f"Refusing to reuse existing run {link}")
    else:
        target.mkdir(parents=True, exist_ok=True)
        if any(target.iterdir()):
            raise RuntimeError(f"Refusing to reuse unlinked run {target}")
        link.symlink_to(target)
    return link


def validate_gradient(directory: Path, source: Path, per_class: int) -> None:
    gradient = directory / "fresh.pt"
    if not gradient.is_file() or gradient.stat().st_size == 0:
        raise RuntimeError(f"Incomplete gradient at {directory}")
    meta = json.loads((directory / "fresh.json").read_text())
    if meta["n"] != 1000 * per_class or meta["ckpt"] != str(source):
        raise RuntimeError(f"Gradient metadata differs at {directory}")


def ensure_gradient(source: Path, work: Path, cycle: int, per_class: int) -> Path:
    destination = work / "grads"
    gradient = destination / "fresh.pt"
    record = destination / "fresh.json"
    if gradient.exists() and record.exists():
        validate_gradient(destination, source, per_class)
        return gradient
    if gradient.exists() or record.exists():
        raise RuntimeError(f"Incomplete gradient at {work}")
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError(f"Gradient directory is not empty at {work}")

    staging = work / ".fresh-gradient"
    staged = staging / "grads"
    complete = False
    if (staged / "fresh.pt").is_file() and (staged / "fresh.json").is_file():
        try:
            validate_gradient(staged, source, per_class)
        except json.JSONDecodeError:
            pass  # the metadata write was interrupted after the gradient dump finished
        else:
            complete = True
    if not complete:
        if staging.exists():
            shutil.rmtree(staging)
        run_script(
            "scripts/diag.py",
            "grads",
            "--ckpt",
            source,
            "--out",
            staging,
            "--name",
            "fresh",
            "--device",
            "cuda:0",
            "--per-class",
            per_class,
            "--subset-seed",
            20 + cycle,
            "--aug-seed",
            10 + cycle,
            "--dropout-seed",
            10 + cycle,
            "--smoothing",
            0.1,
            "--workers",
            4,
        )
        validate_gradient(staged, source, per_class)
    if destination.exists():
        destination.rmdir()
    staged.rename(destination)
    staging.rmdir()
    return gradient


def validate_selection(path: Path, budget: float, max_count: int) -> None:
    data = json.loads(path.read_text())
    info = data["info"]
    if (
        info["requested_budget"] != budget
        or info["max_count"] != max_count
        or info["floor"] != 1e-8
    ):
        raise RuntimeError(f"Selection settings differ at {path}")
    weights = data["weights"]
    if not isinstance(weights, list) or not 0 < len(weights) == info["n"] <= max_count:
        raise RuntimeError(f"Incomplete selection at {path}")


def ensure_selection(
    source: Path,
    gradient: Path,
    work: Path,
    budget: float,
    max_count: int,
    images: int = 400000,
) -> Path:
    selection = work / "selection.json"
    if selection.exists():
        validate_selection(selection, budget, max_count)
        return selection
    staged = work / ".selection.json.tmp"
    staged.unlink(missing_ok=True)
    run_script(
        "scripts/pruning_pilot.py",
        "select",
        source,
        gradient,
        staged,
        "--budget",
        budget,
        "--max-count",
        max_count,
        "--images",
        images,
        "--floor",
        1e-8,
    )
    validate_selection(staged, budget, max_count)
    staged.rename(selection)
    return selection


def validate_training_inputs(run: Path, inputs: dict, *, staged_end: int | None = None) -> None:
    path = run / "config.json"
    staged = path.with_suffix(".tmp")
    if not path.exists() and staged.is_file() and not staged.is_symlink() and set(run.iterdir()) == {staged}:
        path = staged
    try:
        config = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        if path == staged:
            return  # Training cannot start before the staged config is renamed.
        raise TrainingInputsError(f"Training inputs are unavailable at {path}") from exc
    except FileNotFoundError as exc:
        raise TrainingInputsError(f"Training inputs are unavailable at {path}") from exc
    for key, expected in inputs.items():
        scope, _, field = key.partition(".")
        default = False if key in {"optim.clip_grad_before_collect", "prune.live_panel_consensus", "prune.bounded_single_opening",
                                   "prune.enable_stage2_live", "prune.calibrate_stage2_costs", "train.cadence_repair",
                                   "defrost.recent_postmask_gradients", "defrost.recent_compensated_returns",
                                   "train.deterministic_recovery_holdout"} else None
        actual = config.get(scope, {}).get(field, default) if field else config.get(scope)
        if key in {"init.ckpt", "init.selection"} and actual and expected:
            actual, expected = Path(actual).resolve(), Path(expected).resolve()
        if key in {"prune.stage2_live_offsets", "prune.cadence_targets"} and field in config.get(scope, {}) and (
                type(actual) is not list or any(type(offset) is not int for offset in actual)):
            raise TrainingInputsError(f"Training inputs differ for {key} at {path}")
        if key in {"prune.calibrate_stage2_costs", "train.cadence_repair"} and type(actual) is not bool:
            raise TrainingInputsError(f"Training inputs differ for {key} at {path}")
        if actual != expected:
            stage = inputs.get("train.staged_endpoint")
            if (staged_end is not None and key == "train.recovery" and stage == config["train"].get("staged_endpoint")
                    and paired_recovery_extension(actual, expected, stage, staged_end)):
                continue
            raise TrainingInputsError(f"Training inputs differ for {key} at {path}")


def interruption_archive(run: Path) -> Path:
    target = run.resolve()
    archives = target.parent / ".interrupted"
    archives.mkdir(exist_ok=True)
    return archives / f"{target.name}-{uuid4().hex}"


def archive_interrupted_run(run: Path) -> None:
    target = run.resolve()
    archive = interruption_archive(run)
    # DrvFS refuses a directory rename while a reader has an event file open.
    # The TensorBoard mirror holds the shared side only during its short copy.
    with (RUNS / ".pruning_archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target.rename(archive)
        target.mkdir()
    print(f"Archived interrupted run {run} at {archive}", flush=True)


def complete_metric_lines(data: bytes):
    lines = data.splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index != len(lines) - 1 or line.endswith(b"\n"):
                raise
            break  # A terminated writer can leave a partial final row.
        yield line, row


def trim_metrics(run: Path, step: int) -> None:
    path = run / "metrics.jsonl"
    original = path.read_bytes()
    retained = [line for line, row in complete_metric_lines(original) if row["step"] <= step]
    if retained and not retained[-1].endswith(b"\n"):
        retained[-1] += b"\n"
    updated = b"".join(retained)
    if updated != original:
        archive = interruption_archive(run).with_suffix(".metrics.jsonl")
        archive.write_bytes(original)
        staged = path.with_name(".metrics.jsonl.tmp")
        staged.write_bytes(updated)
        staged.replace(path)
        print(f"Archived metrics beyond checkpoint {step} at {archive}", flush=True)


def prepare_training(
    run: Path, start: int, end: int, recovery: RecoveryGate | None = None, *,
    recovery_start: int | None = None, stop_at_stage: bool = False,
) -> tuple[Path | None, tuple[str | Path, ...]]:
    """Return a terminal checkpoint or prepare to resume an interrupted run."""
    from sparsify.train.hooks import STAGE2_MASK_SHORTFALL

    metrics = run / "metrics.jsonl"
    if metrics.is_file():
        for _, row in complete_metric_lines(metrics.read_bytes()):
            if row["kind"] == "bounded_net_shortfall":
                reason = f"Bounded cut cannot reach its frozen net minimum at {run}"
            elif row["kind"] == STAGE2_MASK_SHORTFALL:
                reason = f"Stage 2 mask cannot reach its frozen net minimum at {run}, step {row['step']}"
            elif row["kind"] == "panel_consensus_stop" or (
                    row["kind"] == "panel_consensus_screen" and row.get("passed") is False):
                reason = f"Live training-panel consensus stopped at {run}, step {row['step']}"
            elif row["kind"] == "stage2_allocation_screen" and row.get("passed") is False:
                reason = f"Stage 2 cut allocation failed at {run}, step {row['step']}"
            else:
                continue
            from fast_pruning import QualityStop

            raise QualityStop(reason)
    checkpoint_dir = run / "ckpt"
    latest = checkpoint_dir / "latest"
    saved = sorted(
        path for path in checkpoint_dir.glob("step_*") if path.name.count("_") == 1
    )
    if saved:
        step_name = saved[-1].name.removeprefix("step_")
        if not step_name.isdecimal() or not start <= int(step_name) <= end:
            raise TrainingInputsError(f"Unexpected resume checkpoint at {saved[-1]}")
        step = int(step_name)
        try:
            checkpoint = complete_checkpoint(run, step)
        except RuntimeError as exc:
            raise TrainingInputsError(str(exc)) from exc
        trim_metrics(run, step)
        results = holdout(run)  # Safety evidence through the committed checkpoint still applies.
        if stop_at_stage and step == end and step not in results:
            raise TrainingInputsError(f"Staged endpoint lacks a committed holdout at {checkpoint}")
        anchor = start if recovery_start is None else recovery_start
        if recovery is not None and recovery.max_steps is not None:
            meta = json.loads((checkpoint / "meta.json").read_text())
            tracker = meta.get("tracker") or {}
            terminal = tracker.get(RECOVERY_DECISION)
            if terminal is not None:
                expected = recovery.decision(results, anchor, step, every=RECOVERY_INTERVAL)
                if (
                    terminal != expected or terminal["status"] == "continue"
                    or (terminal["status"] == "passed") != (tracker.get(COMPLETE_STEP) == step)
                ):
                    raise TrainingInputsError(f"Dynamic recovery decision differs at {checkpoint}")
                return checkpoint, ()
            if step == end:
                if stop_at_stage:
                    observed = [{"step": s, "loss": results[s]["loss"], "top1": results[s]["top1"]}
                                for s in range(step - 4 * RECOVERY_INTERVAL, step + 1, RECOVERY_INTERVAL) if s in results]
                    decision = recovery.decision(results, anchor, step, every=RECOVERY_INTERVAL)
                    if len(observed) != 5 or tracker.get("recovery_holdout") != observed:
                        raise TrainingInputsError(f"Staged endpoint lacks its committed holdout history at {checkpoint}")
                    if (decision is None or decision["status"] == "continue") and COMPLETE_STEP not in tracker:
                        return checkpoint, ()
                raise TrainingInputsError(f"Dynamic recovery endpoint lacks a decision at {checkpoint}")
        elif step == end:
            return checkpoint, ()
        elif recovery is not None:
            meta = json.loads((checkpoint / "meta.json").read_text())
            if (meta.get("tracker") or {}).get(COMPLETE_STEP) == step:
                if not recovery.passes(results, anchor, step, every=250):
                    raise TrainingInputsError(f"Recovery checkpoint lacks a passing holdout window at {checkpoint}")
                return checkpoint, ()
        # The checkpoint writer renames the complete directory before updating latest.
        resume_from = (
            "latest"
            if latest.is_file() and latest.read_text().strip() == checkpoint.name
            else checkpoint.resolve()
        )
        return None, ("--resume", resume_from)
    if latest.exists():
        raise TrainingInputsError(f"Missing checkpoint referenced by {latest}")
    if run.is_dir() and any(run.iterdir()):
        if metrics.is_file() and any(
            row["kind"] == "safety_stop" for _, row in complete_metric_lines(metrics.read_bytes())
        ):
            raise RuntimeError(f"{run}: safety stop recorded")
        archive_interrupted_run(run)
    return None, ()


def ensure_training(
    name: str,
    source: Path,
    selection: Path | None,
    end: int,
    steps: int,
    *,
    max_recovery_loss: float = 0.70,
    final_v1: bool = False,
    moving_budget: float | None = None,
    attenuation: bool = False,
    lr: float | None = None,
    recovery_min_steps: int | None = None,
    recovery_max_loss: float | None = None,
    recovery_min_top1: float | None = None,
    recovery_max_steps: int | None = None,
    recovery_window_trial: bool = False,
    recovery_schedule: dict | None = None,
    gate: RecoveryGate | None = None,
    recovery_prefix: dict | None = None,
    step_lr: tuple[int, float] | None = None,
    linear_tail_lr: tuple[int, float] | None = None,
    fixed_mask_lr_rise: tuple[int, float] | None = None,
    checkpoint_offset: int | None = None,
    checkpoint_every: int | None = None,
    moving_cadence: int = 4,
    bounded_cadence: tuple[int, int, int] | None = None,
    moving_defrost_ratio: float | None = None,
    defrost_restore_fraction: float = .5,
    defrost_return_step_divisor: int = 1,
    max_rms_wdw: float | None = None,
    rms_backfill_cap: float | None = None,
    adaptive_cut_target: int | None = None,
    bounded_cut: dict | None = None,
    eval_relative: bool = False,
    eval_at_start: bool | None = None,
    training_seed: int | None = None,
    grad_accum_steps: int | None = None,
    moving_negative_budget: float = 0.0,
    grad_clip: float | None = None,
    model_drop_rate: float | None = None,
    label_smoothing: float | None = None,
    label_smoothing_switch: dict | None = None,
    train_img_size: int | None = None,
    training_crop_scale: list[float] | None = None,
    full_resolution_after: int | None = None,
    recovery_weight_average_every: int | None = None,
    fixed_recovery_average_start: int | None = None,
    fixed_recovery_sam_radius: float | None = None,
    recovery_average_new_fraction: float | None = None,
    moving_recovery_average_offset: int | None = None,
    deterministic_recovery_holdout: bool = False,
    deterministic_recovery_holdout_start: int | None = None,
    early_holdout_every: int | None = None,
    early_holdout_until_step: int | None = None,
    averaged_recovery_lr: float | None = None,
    averaged_recovery_margin_weight: float | None = None,
    averaged_recovery_rank_temperature: float | None = None,
    averaged_recovery_rank_from_start: bool = False,
    skip_fixed_mask_collection: bool = False,
    head_only: bool = False,
    head_only_after: tuple[int, float] | None = None,
    recovery_affine: bool = False,
    fixed_tail_blocks: int | None = None,
    averaged_fixed_tail_blocks: int | None = None,
    averaged_fixed_backbone_blocks: list[list[int]] | None = None,
    averaged_fixed_backbone_only: bool = False,
    bounded_minimum_net: int | None = None,
    saved_mask_repair: tuple[str, str] | None = None,
    guard_at_start: bool = False,
    staged_endpoint: int | None = None,
    stop_at_stage: bool = False,
    timeout: Callable[[], float] | None = None,
    before_launch: Callable[[], None] | None = None,
) -> Path:
    """Return a committed endpoint, launching or resuming training if needed."""
    run = RUNS / name
    options = {
        "run": name,
        "device": "cuda:0",
        "init.selection": str(selection) if selection else None,
        "train.steps": steps,
        "train.eval_every": 250,
        "train.ckpt_every": steps,
        "train.keep_last": 1,
        "train.max_holdout_loss": max_recovery_loss,
        "train.min_holdout_top1": 0.82,
    }
    if final_v1:
        if (final_v1 is not True or max_recovery_loss != .72 or not deterministic_recovery_holdout
                or gate is not None and (gate.min_top1, gate.max_loss) != (FINAL_TOP1, .69)):
            raise ValueError("The final controller requires its registered recovery policy")
        options.update({"train.final_v1": True, "train.min_holdout_top1": FINAL_SAFETY_TOP1})
    if eval_relative:
        options["train.eval_relative"] = True
    if eval_at_start is not None:
        if type(eval_at_start) is not bool:
            raise ValueError("Initial holdout evaluation must be a boolean")
        options["train.eval_at_start"] = eval_at_start
    if training_seed is not None:
        if type(training_seed) is not int or not 0 <= training_seed < 2**32:
            raise ValueError("Training seed must be an unsigned 32-bit integer")
        options["seed"] = training_seed
    if grad_accum_steps is not None:
        if type(grad_accum_steps) is not int or grad_accum_steps < 1:
            raise ValueError("Training gradient accumulation must be a positive integer")
        options["train.grad_accum_steps"] = grad_accum_steps
    if guard_at_start:
        options["train.guard_at_start"] = True
    if saved_mask_repair is not None:
        path, digest = saved_mask_repair
        if moving_budget is not None or attenuation or selection is not None or gate is None:
            raise ValueError("A saved mask repair needs a separate recovery branch with a holdout gate")
        options.update({"init.saved_mask_repair": str(Path(path).resolve()), "init.saved_mask_repair_sha256": digest})
    if model_drop_rate is not None:
        if type(model_drop_rate) not in (int, float) or not 0 <= model_drop_rate < 1:
            raise ValueError("Invalid classifier dropout")
        options["model.drop_rate"] = model_drop_rate
    if label_smoothing is not None:
        if type(label_smoothing) not in (int, float) or not 0 <= label_smoothing < 1:
            raise ValueError("Invalid label smoothing")
        options["aug.smoothing"] = label_smoothing
    if train_img_size is not None:
        if type(train_img_size) is not int or train_img_size <= 0:
            raise ValueError("Training image size must be a positive integer")
        options["aug.train_img_size"] = train_img_size
    if training_crop_scale is not None:
        if (not isinstance(training_crop_scale, list) or len(training_crop_scale) != 2
                or any(type(value) not in (int, float) for value in training_crop_scale)
                or not 0 < training_crop_scale[0] <= training_crop_scale[1] <= 1):
            raise ValueError("Training crop areas must be an ordered pair in (0, 1]")
        options["aug.scale"] = training_crop_scale
    if full_resolution_after is not None:
        if type(full_resolution_after) is not int or full_resolution_after <= 0 or train_img_size is None:
            raise ValueError("Full-resolution recovery requires a positive step and an initial training crop")
        options["train.full_resolution_after"] = full_resolution_after
    if recovery_weight_average_every is not None:
        if (type(recovery_weight_average_every) is not int or recovery_weight_average_every != RECOVERY_INTERVAL
                or selection is not None or attenuation
                or moving_budget is not None and (bounded_cut is None or gate is None)):
            raise ValueError("Recovery weight averaging requires the fixed-mask cadence or bounded moving recovery")
        options["train.recovery_weight_average_every"] = recovery_weight_average_every
    if moving_recovery_average_offset is not None and (recovery_weight_average_every is None or bounded_cut is None):
        raise ValueError("A delayed moving average requires bounded cuts and weight averaging")
    if type(deterministic_recovery_holdout) is not bool:
        raise ValueError("deterministic_recovery_holdout must be a boolean")
    if deterministic_recovery_holdout:
        if fixed_recovery_average_start is None and moving_recovery_average_offset is None:
            raise ValueError("Deterministic recovery holdout requires an explicit averaging anchor")
        options["train.deterministic_recovery_holdout"] = True
    if fixed_recovery_average_start is not None:
        if (type(fixed_recovery_average_start) is not int or not end - steps <= fixed_recovery_average_start < end
                or not skip_fixed_mask_collection or moving_budget is not None or recovery_weight_average_every is None
                or (fixed_recovery_average_start - (end - steps)) % recovery_weight_average_every):
            raise ValueError("Explicit weight averaging requires a fixed-mask evaluation anchor")
        options["train.fixed_recovery_average_start"] = fixed_recovery_average_start
        if averaged_recovery_lr is not None:
            options.update({"optim.averaged_recovery_switch_step": fixed_recovery_average_start,
                            "optim.averaged_recovery_lr": averaged_recovery_lr})
    if recovery_average_new_fraction is not None:
        if (fixed_recovery_average_start is None or type(recovery_average_new_fraction) not in (int, float)
                or not 0 < recovery_average_new_fraction <= 1):
            raise ValueError("A custom recovery weight fraction in (0, 1] requires a fixed-mask evaluation anchor")
        options["train.recovery_average_new_fraction"] = recovery_average_new_fraction
    if fixed_recovery_sam_radius is not None:
        if (type(fixed_recovery_sam_radius) not in (int, float) or not 0 < fixed_recovery_sam_radius <= 1
                or fixed_recovery_average_start is None):
            raise ValueError("Fixed-mask SAM recovery requires an averaging anchor and a radius in (0, 1]")
        options["train.fixed_recovery_sam_radius"] = fixed_recovery_sam_radius
    if averaged_recovery_margin_weight is not None:
        if (type(averaged_recovery_margin_weight) not in (int, float) or not 0 < averaged_recovery_margin_weight <= 1
                or (fixed_recovery_average_start is None and (moving_budget is None or bounded_cut is None))
                or recovery_weight_average_every is None
                or label_smoothing != 0 or label_smoothing_switch is not None):
            raise ValueError("Averaged recovery margin requires bounded moving-mask averaging and unsmoothed hard labels, "
                             "with a weight in (0, 1]")
        options["train.averaged_recovery_margin_weight"] = averaged_recovery_margin_weight
    if averaged_recovery_rank_temperature is not None:
        if (averaged_recovery_margin_weight is None or type(averaged_recovery_rank_temperature) not in (int, float)
                or not math.isfinite(averaged_recovery_rank_temperature) or averaged_recovery_rank_temperature <= 0):
            raise ValueError("Averaged recovery rank temperature requires a margin weight and a finite positive temperature")
        options["train.averaged_recovery_rank_temperature"] = averaged_recovery_rank_temperature
    if type(averaged_recovery_rank_from_start) is not bool or averaged_recovery_rank_from_start and averaged_recovery_rank_temperature is None:
        raise ValueError("Rank training from the first update requires the bounded ranking penalty")
    if averaged_recovery_rank_from_start:
        options["train.averaged_recovery_rank_from_start"] = True
    if skip_fixed_mask_collection:
        if moving_budget is not None or selection is not None or attenuation:
            raise ValueError("Only unchanged-mask training may skip gradient collection")
        options["collector.enabled"] = False
    if label_smoothing_switch is not None:
        if not isinstance(label_smoothing_switch, dict) or label_smoothing_switch.keys() != {"step", "value"}:
            raise ValueError("Invalid training label smoothing switch")
        step, value = label_smoothing_switch["step"], label_smoothing_switch["value"]
        if type(step) is not int or step <= 0 or type(value) not in (int, float) or not 0 <= value < 1:
            raise ValueError("Invalid training label smoothing switch")
        options["train.label_smoothing_switch"] = {"step": step, "value": value}
    if type(head_only) is not bool or head_only and (moving_budget is not None or selection is not None or attenuation):
        raise ValueError("Classifier-only recovery requires an unchanged mask")
    if head_only:
        options["train.head_only"] = True
    if type(recovery_affine) is not bool or recovery_affine and not (head_only or head_only_after is not None):
        raise ValueError("Affine recovery requires a fixed-mask classifier phase")
    if recovery_affine:
        options["train.recovery_affine"] = True
    if fixed_tail_blocks is not None:
        if (type(fixed_tail_blocks) is not int or fixed_tail_blocks < 0 or not skip_fixed_mask_collection
                or moving_budget is not None or selection is not None or attenuation or head_only or head_only_after is not None):
            raise ValueError("Fixed tail blocks require a fresh fixed-mask training phase without gradient collection")
        options["train.fixed_tail_blocks"] = fixed_tail_blocks
    if averaged_fixed_tail_blocks is not None:
        if (type(averaged_fixed_tail_blocks) is not int or averaged_fixed_tail_blocks < 0
                or recovery_weight_average_every is None or fixed_tail_blocks is not None
                or head_only or head_only_after is not None
                or (fixed_recovery_average_start is None and (moving_budget is None or bounded_cut is None))):
            raise ValueError("Late feature recovery requires an exclusive fixed-mask averaging anchor")
        options["train.averaged_fixed_tail_blocks"] = averaged_fixed_tail_blocks
    if averaged_fixed_backbone_blocks is not None:
        if (not isinstance(averaged_fixed_backbone_blocks, list)
                or any(not isinstance(pair, list) or len(pair) != 2 or any(type(index) is not int or index < 0 for index in pair)
                       for pair in averaged_fixed_backbone_blocks)
                or fixed_recovery_average_start is None or recovery_weight_average_every is None
                or not skip_fixed_mask_collection or fixed_tail_blocks is not None or averaged_fixed_tail_blocks is not None
                or head_only or head_only_after is not None):
            raise ValueError("Selected backbone recovery requires an exclusive fixed-mask averaging anchor")
        options["train.averaged_fixed_backbone_blocks"] = averaged_fixed_backbone_blocks
    if type(averaged_fixed_backbone_only) is not bool or averaged_fixed_backbone_only and not averaged_fixed_backbone_blocks:
        raise ValueError("Backbone-only recovery requires a nonempty selected block scope")
    if averaged_fixed_backbone_only:
        options["train.averaged_fixed_backbone_only"] = True
    if head_only_after is not None:
        if (head_only or moving_budget is not None or selection is not None or attenuation or lr is None
                or step_lr is not None or recovery_schedule is not None):
            raise ValueError("Delayed classifier recovery requires an unmodified mask and an exclusive LR schedule")
        step, head_lr = head_only_after
        if (type(step) is not int or not end - steps < step < end or type(head_lr) not in (int, float)
                or not math.isfinite(head_lr) or head_lr <= 0):
            raise ValueError("Invalid classifier recovery transition")
        options.update({"train.head_only_after": step, "optim.schedule": "classifier_recovery",
                        "optim.classifier_start_step": step, "optim.classifier_lr": head_lr})
    if bounded_minimum_net is not None:
        if (type(bounded_minimum_net) is not int or bounded_minimum_net <= 0 or bounded_cut is None
                or moving_budget is None or moving_negative_budget):
            raise ValueError("A net floor requires a bounded positive moving cut")
        options["train.bounded_minimum_net"] = bounded_minimum_net
    if grad_clip is not None:
        if type(grad_clip) not in (int, float) or not math.isfinite(grad_clip) or grad_clip <= 0:
            raise ValueError("Training grad_clip must be positive and finite")
        options.update({"optim.clip_grad": grad_clip, "optim.clip_grad_before_collect": True})
    if (recovery_window_trial or recovery_max_steps is not None) and (
        recovery_max_steps != steps or moving_budget is not None or attenuation or selection is not None
    ):
        raise ValueError("Dynamic recovery requires an unmodified fixed-mask extension of the planned length")
    recovery = gate
    if any(value is not None for value in (recovery_min_steps, recovery_max_loss, recovery_min_top1, recovery_max_steps)):
        if gate is not None:
            raise ValueError("Supply one recovery gate")
        recovery = RecoveryGate(
            recovery_min_steps, recovery_max_loss, recovery_min_top1, recovery_max_steps,
            window_trial=recovery_window_trial,
        )
    anchor = end - steps if recovery_prefix is None else recovery_prefix["start"]
    if recovery is not None:
        if recovery.min_steps > end - anchor:
            raise ValueError("Recovery minimum exceeds the training interval")
        options["train.recovery"] = {
            key: value for key, value in asdict(recovery).items()
            if value is not None and (key not in {"window_trial", "trend_offset", "stop_infeasible", "continue_feasible_window"} or value)
        }
    if gate is not None and gate.max_steps is not None and (
        end - anchor != gate.trend_offset + (gate.grace_max_steps or gate.max_steps)
    ):
        raise ValueError("Training endpoint must match recovery ceiling")
    if stop_at_stage or staged_endpoint is not None:
        every = RECOVERY_INTERVAL
        short_control = recovery is None and linear_tail_lr is not None and moving_budget is None
        if (not valid_reference_stage(staged_endpoint, end, allow_one_interval=short_control) or type(stop_at_stage) is not bool
                or not anchor < staged_endpoint or (staged_endpoint - anchor) % every
                or recovery_weight_average_every != every or recovery_prefix is not None
                or (recovery is None and not eval_relative)
                or (recovery is None and (fixed_recovery_average_start is None or not skip_fixed_mask_collection))
                or (recovery is not None and (bounded_cut is None or recovery.paired_holdout is None
                                             or recovery.min_steps > staged_endpoint - anchor))):
            raise ValueError("Staged training requires the original averaged schedule and a bounded holdout tail")
        options.update({"train.staged_endpoint": staged_endpoint, "train.keep_last": 2})
    launch_end = staged_endpoint if stop_at_stage else end
    require_paired_coverage(recovery, anchor, launch_end)
    if recovery_prefix is not None:
        if gate is None or moving_budget is not None or attenuation or selection is not None:
            raise ValueError("Recovery prefix requires an unchanged mask and an explicit gate")
        options.update({"train.recovery_prefix": recovery_prefix, "train.eval_at_start": False})
    if step_lr is not None:
        if lr is None or recovery_schedule is not None:
            raise ValueError("A step recovery schedule requires a base LR and an exclusive schedule")
        options.update({
            "optim.schedule": "step_recovery", "optim.recovery_switch_step": step_lr[0],
            "optim.recovery_lr": step_lr[1],
        })
    if linear_tail_lr is not None:
        switch, floor = linear_tail_lr
        if (selection is not None or attenuation or recovery_schedule is not None or step_lr is not None
                or fixed_mask_lr_rise is not None or head_only or head_only_after is not None
                or type(switch) is not int or not anchor < switch < end
                or type(lr) not in (int, float) or type(floor) not in (int, float) or not 0 < floor <= lr < math.inf):
            raise ValueError("A linear recovery tail requires a fixed-mask boundary and finite nonincreasing learning rates")
        options.update({"optim.schedule": "linear_tail_recovery", "optim.recovery_start_step": switch,
                        "optim.recovery_decay_steps": end - switch, "optim.min_lr_ratio": floor / lr})
    if averaged_recovery_lr is not None and (
        (fixed_recovery_average_start is None and (moving_budget is None or bounded_cut is None))
        or recovery_weight_average_every is None
        or step_lr is None or type(lr) not in (int, float)
        or type(step_lr[1]) not in (int, float) or type(averaged_recovery_lr) not in (int, float)
        or not 0 < step_lr[1] < averaged_recovery_lr <= lr < math.inf
    ):
        raise ValueError("Averaged recovery LR requires bounded moving-mask averaging and a scheduled lower LR")
    if fixed_mask_lr_rise is not None:
        switch, raised_lr = fixed_mask_lr_rise
        if (selection is not None or moving_budget is not None or attenuation or head_only or head_only_after is not None
                or step_lr is not None or recovery_schedule is not None or lr is None
                or type(switch) is not int or not end - steps < switch < end
                or type(raised_lr) not in (int, float) or not 0 < lr < raised_lr < math.inf):
            raise ValueError("An LR rise requires an exclusive fixed-mask full-model recovery schedule")
        options.update({"optim.schedule": "fixed_mask_recovery", "optim.recovery_switch_step": switch,
                        "optim.recovery_lr": raised_lr})
    if checkpoint_offset is not None:
        if not 0 < checkpoint_offset < steps or checkpoint_offset % RECOVERY_INTERVAL:
            raise ValueError("Saved prefix must be a scheduled evaluation before the end")
        options.update({"train.checkpoint_offset": checkpoint_offset, "train.keep_last": 2})
    if recovery_schedule is not None:
        if lr is None or moving_budget is not None or attenuation or selection is not None:
            raise ValueError("Scheduled recovery requires an LR and an unmodified fixed-mask extension")
        options.update({
            "optim.schedule": "linear_recovery",
            "optim.recovery_start_step": end - steps,
            "optim.recovery_decay_steps": recovery_schedule["decay_steps"],
            "optim.min_lr_ratio": recovery_schedule["min_lr_ratio"],
        })
    if recovery_max_steps is not None or recovery_schedule is not None:
        options.update({
            "prune.enabled": False,
            "defrost.enabled": False,
            "init.damage": None,
            "init.selection_offsets": None,
            "init.exchange_reserve": None,
            "init.exchange_offset": None,
            "init.attenuation_steps": None,
            "init.attenuation_interval": None,
        })
    config = "configs/restart_control.yaml"
    if adaptive_cut_target is not None:
        if type(adaptive_cut_target) is not int or adaptive_cut_target < 1 or moving_budget is None or max_rms_wdw is not None:
            raise ValueError("Adaptive RMS selection requires an exclusive moving cut and a positive target")
        if not math.isfinite(moving_negative_budget) or not 0 <= moving_negative_budget <= moving_budget / 8:
            raise ValueError("Adaptive negative budget exceeds one eighth of the positive budget")
        options.update({"prune.adaptive_cut_target": adaptive_cut_target, "prune.budget_neg": moving_negative_budget})
    elif moving_negative_budget:
        raise ValueError("A qualified negative budget requires adaptive RMS selection")
    if max_rms_wdw is not None:
        if moving_budget is None or not math.isfinite(max_rms_wdw) or max_rms_wdw <= 0:
            raise ValueError("The RMS wdw screen requires a moving cut and a finite positive cap")
        options["prune.max_rms_wdw"] = max_rms_wdw
    if rms_backfill_cap is not None:
        if max_rms_wdw is None or not math.isfinite(rms_backfill_cap) or rms_backfill_cap <= max_rms_wdw:
            raise ValueError("The backfill RMS cap must exceed the primary cap")
        options["prune.rms_backfill_cap"] = rms_backfill_cap
    if moving_defrost_ratio is not None:
        if (
            moving_budget is None or type(moving_defrost_ratio) not in (int, float)
            or not math.isfinite(moving_defrost_ratio) or not 0 < moving_defrost_ratio <= 1
        ):
            raise ValueError("Defrost ratio requires a moving cut and must be in (0, 1]")
        options["defrost.ratio"] = moving_defrost_ratio
    if defrost_restore_fraction != .5 or defrost_return_step_divisor != 1:
        if moving_budget is None or bounded_cut is None or not bounded_cut.get("repair_recent_defrost"):
            raise ValueError("A different return policy requires a bounded recent-victim return")
        options.update({"defrost.restore_fraction": defrost_restore_fraction,
                        "defrost.return_step_divisor": defrost_return_step_divisor})
    single_opening = moving_cadence == 1
    stage3_pair = moving_cadence == 2
    dense = moving_cadence == DENSE_CUTS
    explicit_wide = dense or moving_cadence in PROTECTED_WIDE_CUTS and moving_cadence not in BOUNDED_SCHEDULE
    protected_cadence = DENSE_CADENCE if dense else (CUT_INTERVAL, RETURN_OFFSET, 8)
    if single_opening:
        if (type(moving_cadence) is not int or moving_budget is None or bounded_cadence != (132, 69, 8)
                or bounded_cut is None or bounded_cut.get("method") != "curvature"
                or bounded_cut.get("loaded_calibration") or not bounded_cut.get("sha256")
                or bounded_cut.get("repair_recent_defrost") is not True or bounded_cut.get("compensated_attenuation")):
            raise ValueError("A single opening requires archived curvature and one 69-update recent-victim return")
        options["prune.bounded_single_opening"] = True
    if stage3_pair and (type(moving_cadence) is not int or moving_budget is None or bounded_cadence != (132, 69, 8)
                        or bounded_cut is None or bounded_cut.get("method") != "curvature"
                        or bounded_cut.get("layer_prefix") != "blocks.3." or bounded_cut.get("loaded_calibration")
                        or not bounded_cut.get("sha256") or bounded_cut.get("repair_recent_defrost") is not True
                        or bounded_cut.get("compensated_attenuation") or bounded_cut.get("recent_postmask_gradients")):
        raise ValueError("A two-cut stage 3 comparison requires scoped archived curvature and recent-victim returns")
    if explicit_wide and (type(moving_cadence) is not int or moving_budget is None or bounded_cut is None
                          or bounded_cadence != protected_cadence):
        raise ValueError("The extended Stage 3 schedule requires explicit protected archived curvature and recent-victim returns")
    if moving_budget is not None:
        if selection is not None or (steps != 2000 and gate is None) or attenuation:
            raise ValueError(
                "Moving-mask recovery requires a 2000-step unmodified source"
            )
        config = "configs/prune_moving.yaml"
        if recovery is None:
            options["train.ckpt_every"] = 1000
        options["prune.budget_pos"] = moving_budget
        if gate is not None:
            options["train.collect_until_step"] = end - steps + 1125
            options["defrost.rebase_on_branch"] = True
        if moving_cadence == 8:
            options.update({
                "prune.every": 132, "prune.until_offset": 1056, "prune.max_count": 830640,
                "defrost.every": 132, "defrost.offset": 69, "defrost.protect_ticks": 8,
            })
        elif not explicit_wide and moving_cadence not in (1, 2, 4) and (bounded_cut is None or moving_cadence not in BOUNDED_SCHEDULE):
            raise ValueError("Unsupported moving cadence")
    if bounded_cut is not None:
        from sparsify.pruning.reconstruction import BLOCK_METHODS

        short_progressive = moving_cadence in (1, 2, 4) and bounded_cadence == protected_cadence
        if ((moving_cadence not in BOUNDED_SCHEDULE and not (short_progressive or explicit_wide))
                or adaptive_cut_target is None or moving_negative_budget
                or bounded_cut["method"] not in ("direct", "compensated", *BLOCK_METHODS)):
            raise ValueError("Bounded pruning requires a supported schedule of fresh positive cuts")
        interval, return_offset, protect_ticks = bounded_cadence or BOUNDED_SCHEDULE[moving_cadence]
        if interval == DENSE_INTERVAL and not dense:
            raise ValueError("The 102-update interval requires the protected ten-cut schedule")
        if bounded_cadence is not None and (linear_tail_lr is None or any(type(n) is not int for n in bounded_cadence)
                                             or not 0 < return_offset < interval or protect_ticks <= 0):
            raise ValueError("An explicit cut cadence requires a bounded linear recovery tail")
        long_ramp = bounded_cut.get("compensated_attenuation_long_ramp", False)
        if type(long_ramp) is not bool or long_ramp and (interval != 64 or not bounded_cut.get("compensated_attenuation")):
            raise ValueError("The longer compensated ramp requires staged cuts every 64 updates")
        if long_ramp:
            from sparsify.pruning.compensated_attenuation import LONG_RETURN_OFFSET

            return_offset = LONG_RETURN_OFFSET
            options["prune.compensated_attenuation_long_ramp"] = True
        last_cut = interval * (moving_cadence - 1)
        last_return = last_cut + return_offset
        if linear_tail_lr is not None and anchor + last_return >= linear_tail_lr[0]:
            raise ValueError("All cuts and returns must finish before the linear recovery tail")
        if recovery_weight_average_every is not None:
            average_offset = (last_return // recovery_weight_average_every + 1) * recovery_weight_average_every
            if moving_recovery_average_offset is not None:
                if (type(moving_recovery_average_offset) is not int or moving_recovery_average_offset < average_offset
                        or moving_recovery_average_offset % recovery_weight_average_every):
                    raise ValueError("The delayed weight average must align with an evaluation after the final return")
                average_offset = moving_recovery_average_offset
                options["train.moving_recovery_average_start"] = anchor + average_offset
            if steps < average_offset + recovery_weight_average_every:
                raise ValueError("Bounded recovery ends before its first weight interpolation")
            if averaged_recovery_lr is not None:
                average_step = anchor + average_offset
                if type(step_lr[0]) is not int or not anchor <= step_lr[0] < average_step:
                    raise ValueError("The scheduled lower LR must precede the bounded weight-averaging anchor")
                options.update({"optim.averaged_recovery_switch_step": average_step,
                                "optim.averaged_recovery_lr": averaged_recovery_lr})
        local_calibration = bounded_cut.get("loaded_calibration")
        row_cut_fraction = bounded_cut.get("row_cut_fraction")
        row_cut_fraction_max = bounded_cut.get("row_cut_fraction_max")
        if row_cut_fraction is not None:
            if (bounded_cut["method"] != "curvature" or type(row_cut_fraction) not in (int, float)
                    or not 0 < row_cut_fraction <= 1):
                raise ValueError("A row cut limit requires curvature calibration")
            options["prune.row_cut_fraction"] = row_cut_fraction
        if row_cut_fraction_max is not None:
            if (row_cut_fraction is None or type(row_cut_fraction_max) not in (int, float)
                    or not row_cut_fraction < row_cut_fraction_max <= 1):
                raise ValueError("Invalid adaptive curvature row limit")
            options["prune.row_cut_fraction_max"] = row_cut_fraction_max
        first_row_max = bounded_cut.get("first_row_cut_fraction_max")
        if first_row_max is not None:
            if first_row_max != row_cut_fraction_max:
                raise ValueError("Adaptive first cut requires the same verified row limit as the live cuts")
            options["prune.first_row_cut_fraction_max"] = first_row_max
        strength = bounded_cut.get("emphasize_signed_strength", False)
        if type(strength) is not bool or strength and bounded_cut["method"] != "curvature":
            raise ValueError("Signed-strength ranking requires bounded curvature")
        if strength:
            options["prune.emphasize_signed_strength"] = True
        minimum_spend = bounded_cut.get("minimize_signed_spend", False)
        if type(minimum_spend) is not bool or minimum_spend and bounded_cut["method"] != "curvature":
            raise ValueError("Minimum signed spend requires bounded curvature")
        if minimum_spend:
            options["prune.minimize_signed_spend"] = True
        margin = bounded_cut.get("signed_spend_margin", 0.)
        if type(margin) not in (int, float) or not 0 <= margin < math.inf or margin and not minimum_spend:
            raise ValueError("A signed spend margin requires bounded minimum-spend curvature")
        if margin:
            options["prune.signed_spend_margin"] = margin
        first_cut_only = bounded_cut.get("first_cut_only_spend_margin", False)
        if type(first_cut_only) is not bool or first_cut_only and not margin:
            raise ValueError("A first-cut-only margin requires a signed-spend margin")
        if first_cut_only:
            options["prune.first_cut_only_spend_margin"] = True
        prefer_panels = bounded_cut.get("prefer_agreeing_panels", False)
        if type(prefer_panels) is not bool or prefer_panels and not margin:
            raise ValueError("Training gradient panels require signed budget room")
        if prefer_panels:
            options["prune.prefer_agreeing_panels"] = True
        maximize_panels = bounded_cut.get("maximize_agreeing_panels", False)
        if type(maximize_panels) is not bool or maximize_panels and not prefer_panels:
            raise ValueError("Maximum panel agreement requires training gradient panels")
        if maximize_panels:
            options["prune.maximize_agreeing_panels"] = True
        refresh = bounded_cut.get("refresh_reconstruction", False)
        if type(refresh) is not bool or refresh and bounded_cut["method"] != "curvature":
            raise ValueError("Refreshing the reconstruction requires bounded curvature")
        if refresh:
            options["prune.refresh_reconstruction"] = True
        rank_samples = bounded_cut.get("reconstruction_rank_samples")
        if rank_samples is not None:
            from sparsify.pruning.reconstruction import INITIAL_LAYOUT_SAMPLES

            if (type(rank_samples) is not int or rank_samples <= INITIAL_LAYOUT_SAMPLES or not refresh
                    or not bounded_cut.get("live_activation_residual")):
                raise ValueError("Refreshed ranking requires a denser live activation sample and compensation")
            options["prune.reconstruction_rank_samples"] = rank_samples
        limit_compensation = bounded_cut.get("limit_compensation", False)
        if type(limit_compensation) is not bool or limit_compensation and bounded_cut["method"] != "curvature":
            raise ValueError("Limiting compensation requires bounded curvature")
        if limit_compensation:
            options["prune.limit_compensation"] = True
        project_compensation = bounded_cut.get("project_compensation", False)
        if type(project_compensation) is not bool or project_compensation and not limit_compensation:
            raise ValueError("Projecting compensation requires the signed survivor limit")
        if project_compensation:
            options["prune.project_compensation"] = True
        localize_compensation = bounded_cut.get("localize_compensation", False)
        if type(localize_compensation) is not bool or localize_compensation and not project_compensation:
            raise ValueError("Local compensation requires projected reconstruction")
        if localize_compensation:
            options["prune.localize_compensation"] = True
        compensated_attenuation = bounded_cut.get("compensated_attenuation", False)
        if type(compensated_attenuation) is not bool or compensated_attenuation and (
            not localize_compensation or interval != 64 or not bounded_cut.get("repair_recent_defrost")
        ):
            raise ValueError("Compensated attenuation requires a 64-update localized curvature window with recent returns")
        if compensated_attenuation:
            options["prune.compensated_attenuation"] = True
        activation_residual = bounded_cut.get("activation_residual", False)
        if type(activation_residual) is not bool or activation_residual and (
            bounded_cut["method"] != "curvature" or not minimum_spend or not margin or prefer_panels
        ):
            raise ValueError("Activation ranking requires minimum-spend curvature with a signed margin")
        live_activation = bounded_cut.get("live_activation_residual", False)
        if type(live_activation) is not bool or live_activation and (
            bounded_cut["method"] != "curvature" or not minimum_spend
            or not activation_residual or not bounded_cut.get("budget_carry")
        ):
            raise ValueError("Live activation ranking requires the first-cut ranking and minimum-spend budget carry")
        if live_activation:
            options["prune.live_activation_residual"] = True
        risk_caps = bounded_cut.get("risk_backfill_caps")
        if risk_caps is not None:
            from sparsify.pruning.curvature_selection import risk_backfill_valid

            if not (bounded_cut.get("budget_carry") and minimum_spend
                    and risk_backfill_valid(bounded_cut["risk_cap"], risk_caps)):
                raise ValueError("Risk backfill requires finite tiers within a carried signed budget")
            options["prune.bounded_risk_backfill_caps"] = list(risk_caps)
        panel_floor = bounded_cut.get("live_panel_floor")
        if panel_floor is not None:
            if (type(panel_floor) not in (int, float) or not 0 < panel_floor < math.inf or interval != 64
                    or bounded_cut["method"] != "curvature" or not bounded_cut.get("budget_carry")):
                raise ValueError("Live panel backfill requires signed-budget curvature with 64-update windows")
            options["prune.live_panel_floor"] = panel_floor
        consensus = bounded_cut.get("live_panel_consensus", False)
        if type(consensus) is not bool or consensus and (
                not compensated_attenuation or not live_activation or not margin
                or panel_floor is not None or risk_caps is not None):
            raise ValueError("Live training-panel consensus requires staged activation ranking at the original score and risk limits")
        if consensus:
            options["prune.live_panel_consensus"] = True
        consensus_cap = bounded_cut.get("live_panel_consensus_energy_cap")
        if consensus_cap is not None:
            if not consensus or type(consensus_cap) not in (int, float) or not 1 <= consensus_cap < math.inf:
                raise ValueError("An ordinary activation energy cap requires live training-panel consensus")
            options["prune.live_panel_consensus_energy_cap"] = consensus_cap
        repair_recent_defrost = bounded_cut.get("repair_recent_defrost", False)
        if type(repair_recent_defrost) is not bool or repair_recent_defrost and bounded_cut["method"] != "curvature":
            raise ValueError("Recent-victim defrost requires bounded curvature")
        if repair_recent_defrost:
            options["defrost.repair_recent"] = True
        retire_collector = bounded_cut.get("retire_expired_collector", False)
        archived_curvature = (bounded_cut["method"] == "curvature" and not local_calibration and not compensated_attenuation
                              and not bounded_cut.get("recent_postmask_gradients"))
        excluded_groups = bounded_cut.get("exclude_groups")
        protected_stage3 = (bounded_cut.get("layer_prefix") == "blocks.3." and bool(bounded_cut.get("sha256"))
                            and isinstance(excluded_groups, list) and all(group in excluded_groups for group in ("stem", "classifier")))
        four_cut = short_progressive and moving_cadence == 4 and archived_curvature
        protected_wide = (type(moving_cadence) is int and (dense or moving_cadence in PROTECTED_WIDE_CUTS)
                          and (interval, return_offset, protect_ticks) == protected_cadence and archived_curvature and protected_stage3)
        if explicit_wide and (not protected_wide or repair_recent_defrost is not True):
            raise ValueError("The extended Stage 3 schedule requires explicit protected archived curvature and recent-victim returns")
        if type(retire_collector) is not bool or retire_collector and (
            not (single_opening or stage3_pair or four_cut or protected_wide) or not repair_recent_defrost
        ):
            raise ValueError("An expired gradient collector requires archived curvature and a bounded recent-return schedule")
        if retire_collector:
            options["train.retire_expired_collector"] = True
        for key in ("live_stage2_cut_fraction", "max_layer_cut_fraction"):
            fraction = bounded_cut.get(key)
            if fraction is None:
                continue
            if (interval not in (64, DENSE_INTERVAL, CUT_INTERVAL) or not live_activation or consensus or panel_floor is not None or risk_caps is not None
                    or not repair_recent_defrost or type(fraction) not in (int, float) or not 0 < fraction < 1):
                setting = "Stage 2 allocation" if key == "live_stage2_cut_fraction" else "A layer cut limit"
                raise ValueError(f"{setting} requires 64- or 132-update live activation ranking or protected 102-update ranking with recent returns "
                                 "at the original score and risk limits")
            options[f"prune.{key}"] = fraction
        extended = final_v1 and dense
        if extended:
            if bounded_cut.get("live_msfa_cut_fraction") != .05 or bounded_cut.get("calibrate_stage2_costs") is not True:
                raise ValueError("The final ten-cut schedule requires the calibrated MSFA quota")
            options["prune.live_msfa_cut_fraction"] = .05
        elif "live_msfa_cut_fraction" in bounded_cut:
            raise ValueError("MSFA is restricted to the final ten-cut schedule")
        enable_stage2_live = bounded_cut.get("enable_stage2_live", False)
        if type(enable_stage2_live) is not bool or enable_stage2_live and (
                type(moving_cadence) is not int or not (stage3_pair or four_cut or protected_wide) or not protected_stage3
                or bounded_cut.get("calibrated_allocation") is not True
                or bounded_cut.get("live_stage2_cut_fraction") != (.22 if extended else .18) or bounded_cut.get("max_layer_cut_fraction") != .12):
            raise ValueError("Live Stage 2 requires a protected archived 2-, 4-, 8-, 10- or 13-cut Stage 3 schedule and calibrated quotas")
        if enable_stage2_live:
            options["prune.enable_stage2_live"] = True
        stage2_costs = bounded_cut.get("calibrate_stage2_costs", False)
        if type(stage2_costs) is not bool or stage2_costs and not enable_stage2_live:
            raise ValueError("Calibrated Stage 2 costs require live Stage 2")
        if stage2_costs:
            options["prune.calibrate_stage2_costs"] = True
        stage2_maximum = bounded_cut.get("live_stage2_max_count")
        if stage2_maximum is not None:
            if not enable_stage2_live or type(stage2_maximum) is not int or stage2_maximum <= 0:
                raise ValueError("An absolute Stage 2 cut limit requires a positive integer and the live Stage 2 scope")
            options["prune.live_stage2_max_count"] = stage2_maximum
        offsets = None
        if "stage2_live_offsets" in bounded_cut:
            from sparsify.train.hooks import validate_stage2_live_offsets

            offsets = bounded_cut["stage2_live_offsets"]
            validate_stage2_live_offsets(offsets, enabled=enable_stage2_live, last_cut=last_cut, extended=extended)
            options["prune.stage2_live_offsets"] = offsets
        if dense and (not offsets or extended and (stage2_maximum is not None or moving_defrost_ratio != .30)
                      or not extended and (stage2_maximum is None or stage2_maximum > DENSE_STAGE2_MAX_COUNT)
                      or moving_defrost_ratio not in (.30, .25) or gate is None):
            raise ValueError("Ten protected cuts require explicit Stage 2 scope, quota, defrost ratio and recovery gate")
        if "cadence_targets" in bounded_cut:
            targets = bounded_cut["cadence_targets"]
            if not dense or targets is None or not valid_dense_targets(targets, adaptive_cut_target):
                raise ValueError("Invalid signed targets for the protected ten-cut schedule")
            options["prune.cadence_targets"] = targets
        repair = bounded_cut.get("cadence_repair", False)
        if type(repair) is not bool or repair and (
                not dense or not bounded_minimum_net or not deterministic_recovery_holdout
                or (gate.min_top1, gate.max_loss) != (FINAL_TOP1 if final_v1 else .835, .69)
                or deterministic_recovery_holdout_start != anchor + 1250 or not gate.continue_feasible_window):
            raise ValueError("Cadence repair requires a protected ten-cut candidate with a rolling holdout and net floor")
        if repair:
            options["train.cadence_repair"] = True
        early_stage2 = bounded_cut.get("stage2_early_mask_guard", False)
        if type(early_stage2) is not bool or early_stage2 and (offsets is None or len(offsets) < 2):
            raise ValueError("Early Stage 2 mask rejection requires added Stage 2 cuts")
        if early_stage2:
            options["prune.stage2_early_mask_guard"] = True
        postmask = bounded_cut.get("recent_postmask_gradients", False)
        if type(postmask) is not bool or postmask and not (long_ramp and repair_recent_defrost):
            raise ValueError("Post-mask return gradients require recent-victim defrost and the long ramp")
        if postmask:
            options["defrost.recent_postmask_gradients"] = True
        compensated_returns = bounded_cut.get("recent_compensated_returns", False)
        if type(compensated_returns) is not bool or compensated_returns and not postmask:
            raise ValueError("Compensated returns require post-mask gradient ranking")
        if compensated_returns:
            options["defrost.recent_compensated_returns"] = True
        digest = None if local_calibration else bounded_cut["sha256"]
        options.update({"prune.bounded_pack": bounded_cut["pack"], "prune.bounded_digest": digest,
                        "prune.bounded_method": bounded_cut["method"], "prune.bounded_risk_cap": bounded_cut["risk_cap"],
                        "prune.every": interval, "prune.until_offset": last_cut, "prune.max_count": 830640,
                        "defrost.every": interval, "defrost.offset": return_offset, "defrost.protect_ticks": protect_ticks,
                        "defrost.until_offset": last_return, "train.collect_until_step": end - steps + last_return})
        if local_calibration:
            options["prune.loaded_calibration"] = True
            if (opening_floor := bounded_cut.get("opening_floor")) is not None:
                if type(opening_floor) is not int or not 0 < opening_floor <= adaptive_cut_target:
                    raise ValueError("Invalid signed opening floor for loaded-state calibration")
                options["prune.loaded_opening_floor"] = opening_floor
            if activation_residual:
                options["prune.activation_residual"] = True
            if pruning_config := bounded_cut.get("pruning_config"):
                path = Path(pruning_config).resolve()
                pruning = load(path).prune
                options.update({"prune.loaded_pruning_config": str(path), "prune.noise_floor": pruning.noise_floor,
                                "prune.exclude_groups": pruning.exclude_groups})
                if (prefix := getattr(pruning, "layer_prefix", None)) is not None:
                    options["prune.layer_prefix"] = prefix
        if "exclude_groups" in bounded_cut:
            groups = bounded_cut["exclude_groups"]
            if (local_calibration or type(groups) is not list or any(type(group) is not str or group not in GROUPS for group in groups)
                    or len(groups) != len(set(groups))):
                raise ValueError("Frozen calibration requires a valid excluded pruning group list")
            options["prune.exclude_groups"] = groups
        if "layer_prefix" in bounded_cut:
            prefix = bounded_cut["layer_prefix"]
            if local_calibration or type(prefix) is not str or not prefix.endswith("."):
                raise ValueError("Frozen calibration requires a valid pruning layer scope")
            options["prune.layer_prefix"] = prefix
        if bounded_cut.get("budget_carry"):
            if bounded_cut["method"] != "curvature":
                raise ValueError("Signed budget carry requires a bounded curvature branch")
            options["prune.bounded_budget_carry"] = True
        if bounded_cut.get("calibrated_allocation"):
            if not (bounded_cut.get("live_activation_residual") and bounded_cadence and not local_calibration):
                raise ValueError("Calibrated allocation requires a frozen training-panel pack and live activation ranking")
            options["prune.calibrated_allocation"] = True
        if (carry_ceiling := bounded_cut.get("carry_ceiling")) is not None:
            from sparsify.pruning.curvature_selection import wider_carry_ceiling_valid

            if (not wider_carry_ceiling_valid(carry_ceiling, moving_budget, moving_cadence)
                    or not bounded_cut.get("budget_carry") or not bounded_cut.get("live_activation_residual")
                    or bounded_cut["method"] != "curvature" or bounded_cut.get("risk_backfill_caps") or moving_negative_budget):
                raise ValueError("The wider live spend ceiling requires carried curvature with the original risk and nominal budget")
            options["prune.bounded_carry_ceiling"] = carry_ceiling
        carry_multiplier = bounded_cut.get("carry_multiplier")
        if carry_multiplier is not None:
            if (not bounded_cut.get("budget_carry") or row_cut_fraction_max is None
                    or type(carry_multiplier) not in (int, float) or not 1.5 < carry_multiplier <= 2.):
                raise ValueError("Additional carry requires adaptive row limits and a bounded signed budget")
            options["prune.bounded_budget_carry_multiplier"] = carry_multiplier
    if deterministic_recovery_holdout_start is not None:
        average_start = options.get("train.fixed_recovery_average_start", options.get("train.moving_recovery_average_start"))
        if not deterministic_recovery_holdout or average_start is None:
            raise ValueError("An explicit deterministic recovery start requires holdout and weight averaging")
        if (type(deterministic_recovery_holdout_start) is not int
                or not average_start + recovery_weight_average_every <= deterministic_recovery_holdout_start <= end
                or (deterministic_recovery_holdout_start - (end - steps)) % recovery_weight_average_every):
            raise ValueError("Deterministic recovery must start on a scheduled holdout after weight averaging begins")
        options["train.deterministic_recovery_holdout_start"] = deterministic_recovery_holdout_start
    if early_holdout_every is not None:
        if (type(early_holdout_every) is not int or early_holdout_every != 2 * RECOVERY_INTERVAL
                or not eval_relative or eval_at_start is not False or fixed_recovery_average_start is None
                or deterministic_recovery_holdout_start is None or recovery_prefix is not None or gate is not None):
            raise ValueError("Early holdout cadence requires a direct fixed-mask comparison with deterministic decision holdouts")
        options["train.early_holdout_every"] = early_holdout_every
    if early_holdout_until_step is not None:
        if (early_holdout_every is None or type(early_holdout_until_step) is not int
                or not end - steps < early_holdout_until_step < deterministic_recovery_holdout_start):
            raise ValueError("An explicit early holdout boundary requires a later deterministic control window")
        options["train.early_holdout_until_step"] = early_holdout_until_step
    if attenuation:
        if selection is None or steps != 2000:
            raise ValueError(
                "Attenuation requires a selected cohort and 2000-step recovery"
            )
        options.update(
            {
                "init.selection_offsets": [0],
                "init.attenuation_steps": 1000,
                "init.attenuation_interval": 25,
                "train.ckpt_every": 1000,
            }
        )
    if lr is not None:
        options["optim.lr"] = lr
    if checkpoint_every is not None:
        if (type(checkpoint_every) is not int or not 0 < checkpoint_every <= steps
                or checkpoint_offset is not None or staged_endpoint is not None):
            raise ValueError("Periodic checkpoints require a positive interval and one uninterrupted training schedule")
        options["train.ckpt_every"] = checkpoint_every
    if run.is_dir() and any(run.iterdir()):
        validate_training_inputs(
            run,
            {
                "init.ckpt": str(source),
                "init.damage": None,
                "init.selection_offsets": None,
                "init.saved_mask_repair": None,
                "init.saved_mask_repair_sha256": None,
                "train.recovery": None,
                "train.staged_endpoint": None,
                "train.recovery_weight_average_every": None,
                "train.fixed_recovery_average_start": None,
                "train.fixed_recovery_sam_radius": None,
                "train.moving_recovery_average_start": None,
                "train.deterministic_recovery_holdout": False,
                "train.early_holdout_every": None,
                "train.early_holdout_until_step": None,
                "train.deterministic_recovery_holdout_start": None,
                "train.averaged_recovery_margin_weight": None,
                "train.averaged_recovery_rank_temperature": None,
                "train.averaged_recovery_rank_from_start": None,
                "optim.averaged_recovery_switch_step": None,
                "optim.averaged_recovery_lr": None,
                "train.label_smoothing_switch": None,
                "train.head_only": None,
                "train.head_only_after": None,
                "train.recovery_affine": None,
                "train.fixed_tail_blocks": None,
                "train.averaged_fixed_tail_blocks": None,
                "train.averaged_fixed_backbone_blocks": None,
                "train.averaged_fixed_backbone_only": None,
                "train.bounded_minimum_net": None,
                "train.cadence_repair": False,
                "train.final_v1": None,
                "prune.live_msfa_cut_fraction": None,
                "train.retire_expired_collector": None,
                "aug.train_img_size": None,
                "prune.max_rms_wdw": None,
                "prune.rms_backfill_cap": None,
                "prune.adaptive_cut_target": None,
                "prune.bounded_pack": None,
                "prune.bounded_single_opening": False,
                "prune.bounded_digest": None,
                "prune.bounded_method": None,
                "prune.bounded_risk_cap": None,
                "prune.bounded_risk_backfill_caps": None,
                "prune.loaded_calibration": None,
                "prune.loaded_opening_floor": None,
                "prune.loaded_pruning_config": None,
                "prune.layer_prefix": None,
                "prune.bounded_budget_carry": None,
                "prune.bounded_budget_carry_multiplier": None,
                "prune.bounded_carry_ceiling": None,
                "prune.row_cut_fraction": None,
                "prune.row_cut_fraction_max": None,
                "prune.first_row_cut_fraction_max": None,
                "prune.calibrated_allocation": None,
                "prune.emphasize_signed_strength": None,
                "prune.minimize_signed_spend": None,
                "prune.signed_spend_margin": None,
                "prune.first_cut_only_spend_margin": None,
                "prune.prefer_agreeing_panels": None,
                "prune.maximize_agreeing_panels": None,
                "prune.refresh_reconstruction": None,
                "prune.reconstruction_rank_samples": None,
                "prune.limit_compensation": None,
                "prune.project_compensation": None,
                "prune.localize_compensation": None,
                "prune.compensated_attenuation": None,
                "prune.compensated_attenuation_long_ramp": None,
                "prune.activation_residual": None,
                "prune.live_activation_residual": None,
                "prune.live_panel_floor": None,
                "prune.live_panel_consensus": False,
                "prune.live_panel_consensus_energy_cap": None,
                "prune.enable_stage2_live": False,
                "prune.calibrate_stage2_costs": False,
                "prune.cadence_targets": None,
                "prune.stage2_live_offsets": None,
                "prune.stage2_early_mask_guard": None,
                "prune.live_stage2_cut_fraction": None,
                "prune.live_stage2_max_count": None,
                "prune.max_layer_cut_fraction": None,
                "defrost.repair_recent": None,
                "defrost.recent_postmask_gradients": False,
                "defrost.recent_compensated_returns": False,
                "optim.clip_grad_before_collect": False,
                **options,
            },
            **({"staged_end": end} if staged_endpoint is not None and not stop_at_stage else {}),
        )
    kwargs = {"recovery_start": anchor} if recovery_prefix is not None else {}
    if stop_at_stage:
        kwargs["stop_at_stage"] = True
    finished, resume = prepare_training(run, end - steps, launch_end, recovery, **kwargs)
    if finished is not None:
        return finished
    if staged_endpoint is not None and not stop_at_stage and not resume:
        raise TrainingInputsError(f"The staged training tail requires a committed checkpoint at {run}")
    if before_launch is not None:
        before_launch()
    launch_options = {"timeout": timeout()} if timeout is not None else {}
    run_script(
        "scripts/train.py",
        "--config",
        config,
        "--init",
        source,
        *resume,
        *(["--stop-at-stage"] if stop_at_stage else []),
        "--set",
        *(
            f"{key}={value if value is not None else 'null'}"
            for key, value in options.items()
        ),
        **launch_options,
    )
    holdout(run)
    if recovery is not None or stop_at_stage:
        finished, _ = prepare_training(run, end - steps, launch_end, recovery, **kwargs)
        if finished is None:
            raise TrainingInputsError(f"Training exited before a recovery checkpoint or step {launch_end} at {run}")
        return finished
    return complete_checkpoint(run, end)


def campaign(args: argparse.Namespace) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source, control_source = args.cut.resolve(), args.control.resolve()
    step = json.loads((source / "meta.json").read_text())["step"]
    if json.loads((control_source / "meta.json").read_text())["step"] != step:
        raise ValueError("Cut and control checkpoints must be at the same step")
    manifest = {
        "cut": str(source),
        "control": str(control_source),
        "prefix": args.prefix,
        "cycles": args.cycles,
        "steps": args.steps,
        "budget": args.budget,
        "max_count": args.max_count,
        "per_class": args.per_class,
    }
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise RuntimeError("Campaign settings changed; choose a new output directory")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    for cycle in range(1, args.cycles + 1):
        check_resources(root)
        work = root / f"cycle_{cycle:02d}"
        work.mkdir(exist_ok=True)
        cut_name = f"{args.prefix}_cut_{cycle:02d}"
        control_name = f"{args.prefix}_control_{cycle:02d}"
        run_link(cut_name, root)
        run_link(control_name, root)
        print(f"Cycle {cycle}/{args.cycles}: fresh gradient from {source}", flush=True)
        gradient = ensure_gradient(source, work, cycle, args.per_class)
        selection = ensure_selection(
            source, gradient, work, args.budget, args.max_count
        )
        end = step + args.steps
        cut_ckpt = ensure_training(cut_name, source, selection, end, args.steps)
        control_ckpt = ensure_training(
            control_name, control_source, None, end, args.steps
        )
        check_recovery(RUNS / cut_name, RUNS / control_name, end)
        result, reference = (
            holdout(RUNS / cut_name)[end],
            holdout(RUNS / control_name)[end],
        )
        record = {
            "cycle": cycle,
            "step": end,
            "cut": str(cut_ckpt),
            "control": str(control_ckpt),
            "loss_gap": result["loss"] - reference["loss"],
            "top1_gap": result["top1"] - reference["top1"],
        }
        (work / "passed.json").write_text(json.dumps(record, indent=2))
        print(f"Cycle {cycle} passed: {record}", flush=True)
        source, control_source, step = cut_ckpt, control_ckpt, end
    print(f"Campaign completed at {source}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--budget", type=float, default=3e-3)
    parser.add_argument("--max-count", type=int, default=1000000)
    parser.add_argument("--per-class", type=int, default=400)
    args = parser.parse_args()
    if (
        args.cycles < 1
        or args.steps < 500
        or args.steps % 250
        or args.budget <= 0
        or args.max_count < 1
    ):
        parser.error(
            "cycles, steps, budget and max-count must be positive; steps must be a multiple of 250"
        )
    campaign(args)


if __name__ == "__main__":
    main()
