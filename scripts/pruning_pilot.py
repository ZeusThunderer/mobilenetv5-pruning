"""Queue five bounded cut/recovery trials after the large-cut recovery run."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

from sparsify.train.checkpoint_format import EXPIRED_COLLECTOR, verify_expired_collector
from sparsify.train.recovery import paired_holdout_passes

RUNS = Path("runs")
LARGE = RUNS / "restart_cut_large"
CONTROL = RUNS / "restart_control"
WORK = RUNS / "pruning_pilot"
RECOVERY_STEPS = 2000
CYCLES = 5
GPU = "GPU-2517c6d1-5f5f-8406-5f85-b290e239c548"


class IncompleteCheckpoint(RuntimeError):
    """The numbered checkpoint is missing required saved state."""


def holdout(run, allow_past_stop=False, *, through_step=None):
    rows = []
    with (run / "metrics.jsonl").open() as metrics:
        for line in metrics:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # A killed tail worker may leave one partial final write.
                if through_step is None or line.endswith("\n") or not any(
                    row["kind"] == "holdout" and row["step"] == through_step for row in rows
                ):
                    raise
                break
            if through_step is None or row["step"] <= through_step:
                rows.append(row)
    if not allow_past_stop and any(row["kind"] == "safety_stop" for row in rows):
        raise RuntimeError(f"{run}: safety stop recorded")
    config_path = run / "config.json"
    prefix = (
        json.loads(config_path.read_text()).get("train", {}).get("recovery_prefix")
        if config_path.is_file() else None
    )
    history = {row["step"]: row for row in prefix["holdout"]
               if through_step is None or row["step"] <= through_step} if prefix else {}
    history.update((row["step"], row) for row in rows if row["kind"] == "holdout")
    return history


def recovered(result, reference):
    return paired_holdout_passes(result, reference)


def complete_checkpoint(run, step, *, tag=None):
    name = f"step_{step:08d}" + (f"_{tag}" if tag else "")
    path = run / "ckpt" / name
    meta = json.loads((path / "meta.json").read_text())
    config = run / "config.json"
    required = ("model", "optimizer", "scheduler", "collector", "halt")
    if EXPIRED_COLLECTOR in meta:
        try:
            verify_expired_collector(path, json.loads(config.read_bytes()), meta)
        except (FileNotFoundError, ValueError) as error:
            raise IncompleteCheckpoint(f"Incomplete checkpoint: {path}") from error
        required = ("model", "optimizer", "scheduler", "halt")
    elif not (path / "collector.pt").is_file() and config.is_file():
        recipe = json.loads(config.read_text())
        if all(recipe.get(group, {}).get("enabled") is False for group in ("collector", "prune", "defrost")):
            required = ("model", "optimizer", "scheduler", "halt")
    if meta["step"] != step or any(not (path / f"{component}.pt").is_file() for component in required):
        raise IncompleteCheckpoint(f"Incomplete checkpoint: {path}")
    return path


def checkpoint_masks(checkpoint, *, mmap=True):
    import torch

    return torch.load(checkpoint / "halt.pt", map_location="cpu", weights_only=True, mmap=mmap)["masks"]


def _mask_identity(checkpoint):
    info = (checkpoint / "halt.pt").stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=32)
def _compare_saved_masks(parent, control, identities):
    import torch

    before, after = checkpoint_masks(parent), checkpoint_masks(control)
    same = bool(before) and len(before) == len(after) and all(
        a.dtype == b.dtype == torch.bool and torch.equal(a, b) for a, b in zip(before, after, strict=True))
    if identities != (_mask_identity(parent), _mask_identity(control)):
        raise ValueError("A saved mask changed during checkpoint comparison")
    return same


def same_checkpoint_masks(parent, control):
    """Compare frozen positions. Trainable zeros can regrow under a fixed mask."""
    parent, control = Path(parent).absolute(), Path(control).absolute()
    return _compare_saved_masks(parent, control, (_mask_identity(parent), _mask_identity(control)))


def saved_training_files(checkpoint):
    """List the saved training components and a config when it explains omitted state."""
    required = ("model.pt", "halt.pt", "optimizer.pt", "scheduler.pt", "meta.json")
    optional = {"collector.pt": "collector", "pruner.pt": "prune", "defroster.pt": "defrost"}
    missing = [name for name in optional if not (checkpoint / name).is_file()]
    config = None
    if missing:
        config = checkpoint.parents[1] / "config.json"
        settings = json.loads(config.read_bytes())
        expired = False
        if "collector.pt" in missing and settings.get("collector", {}).get("enabled") is not False:
            meta = json.loads((checkpoint / "meta.json").read_bytes())
            expired = verify_expired_collector(checkpoint, settings, meta)
        if any((name != "collector.pt" or not expired) and settings.get(optional[name], {}).get("enabled") is not False
               for name in missing):
            raise ValueError(f"Checkpoint lacks an enabled training component: {checkpoint}")
    return tuple(checkpoint / name for name in (*required, *optional) if name not in missing), config


def require_resources():
    mib = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            GPU,
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    if int(mib.strip()) < 12 * 1024:
        raise RuntimeError("RTX 5070 Ti has less than 12 GiB free")
    space = shutil.disk_usage(RUNS).free
    if shutil.which("powershell.exe"):
        windows_free = subprocess.check_output(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "(Get-Volume C).SizeRemaining",
            ],
            text=True,
            timeout=30,
        )
        space = min(space, int(windows_free.strip()))
    if space < 16 * 2**30:
        raise RuntimeError(
            "Less than 16 GiB of real disk space remains for the next cycle"
        )


def validate_gradient(ckpt, record, actual, expected):
    if Path(record["ckpt"]).resolve() != Path(ckpt).resolve():
        raise ValueError("Gradient checkpoint differs from selection source")
    if actual != expected or record["n"] != expected:
        raise ValueError("Gradient image count differs from requested count")


def reserve_eligibility(ckpt, items, exclusion):
    import torch

    from sparsify.pruning.damage import _read_selection

    _, picks = _read_selection(exclusion, items)
    halt = torch.load(ckpt / "halt.pt", map_location="cpu", mmap=True, weights_only=True)
    eligible = []
    for i, (item, masked, protected) in enumerate(
        zip(items, halt["masks"], halt["protect"], strict=True)
    ):
        param = item.param.detach()
        if masked.shape != param.shape or protected.shape != param.shape:
            raise ValueError(f"Halt state does not match checkpoint: {item.name}")
        candidate = torch.isfinite(param) & (param != 0) & (item.group != "stem")
        candidate &= ~masked.to(param.device) & (protected.to(param.device) == 0)
        candidate = candidate.contiguous()
        if i in picks:
            rows = picks.pop(i)
            indices = torch.tensor([row[0] for row in rows], device=param.device)
            coords = torch.unravel_index(indices, param.shape)
            expected = torch.tensor(
                [row[1] for row in rows], dtype=torch.float64, device=param.device
            )
            if not candidate[coords].all() or not torch.equal(param[coords].double(), expected):
                raise ValueError(f"Selection does not match live checkpoint: {item.name}")
            candidate[coords] = False
        eligible.append(candidate)
    return eligible


def select(
    ckpt, dump_path, output, *, budget=1e-3, max_count=100000, floor=1e-8,
    images=400000, device="cuda:0", save_wdw=False, exclude_selection=None,
):
    from diag import load_model, wdw_fns

    from sparsify.diagnostics.grads import load_dump
    from sparsify.pruning.select import select_budget

    if exclude_selection is not None and output.resolve() == exclude_selection.resolve():
        raise ValueError("Reserve output must differ from the excluded selection")

    _, _, items, _ = load_model(ckpt, device, train=False, compile_=False)
    dump = load_dump(dump_path)
    validate_gradient(ckpt, json.loads(dump_path.with_suffix(".json").read_text()), dump["n"], images)
    if len(items) != len(dump["sums"]):
        raise RuntimeError("Unexpected gradient coverage")
    eligible = [
        lambda it=it: (it.param.detach() != 0) & (it.group != "stem") for it in items
    ]
    if exclude_selection is not None:
        eligible = reserve_eligibility(ckpt, items, exclude_selection)
    scores = wdw_fns(items, dump, device)
    masks, info = select_budget(
        scores, eligible, budget=budget, floor=floor, max_count=max_count
    )
    weights = []
    for item, mask, score in zip(items, masks, scores, strict=True):
        indices = mask.flatten().nonzero().flatten()
        values = item.param.detach().reshape(-1)[indices].tolist()
        start = len(weights)
        weights.extend(
            {"name": item.name, "index": i, "value": v}
            for i, v in zip(indices.tolist(), values, strict=True)
        )
        if save_wdw and indices.numel():
            for row, wdw in zip(
                weights[start:], score().reshape(-1)[indices].tolist(), strict=True
            ):
                row["wdw"] = wdw
    if not weights or len(weights) != info["n"]:
        raise RuntimeError("Empty or inconsistent pilot selection")
    output.write_text(
        json.dumps(
            {
                "info": info
                | {"requested_budget": budget, "floor": floor, "max_count": max_count},
                "weights": weights,
            }
        )
    )
    print(f"Selected {info['n']} weights, sum {info['sum']:.6g}", flush=True)


def run_script(path, *args):
    subprocess.run([sys.executable, "-u", path, *map(str, args)], check=True)


def pilot(after_pid):
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    print(f"Waiting for large-cut process {after_pid} to exit", flush=True)
    while Path(f"/proc/{after_pid}/cmdline").exists():
        try:
            command = Path(f"/proc/{after_pid}/cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            break
        if b"configs/restart_cut_large.yaml" not in command:
            break
        time.sleep(30)

    step = 152000
    ckpt = complete_checkpoint(LARGE, step)
    large, control = holdout(LARGE), holdout(CONTROL)
    for sample in (step - 500, step - 250, step):
        if not recovered(large[sample], control[sample]):
            raise RuntimeError(
                f"Large cut did not meet recovery criteria at step {sample}"
            )
    baseline = large[step]
    print("Large-cut recovery passed. Starting pilot.", flush=True)

    for cycle in range(1, CYCLES + 1):
        require_resources()
        work = WORK / f"cycle_{cycle:02d}"
        work.mkdir(exist_ok=False)
        selection = work / "selection.json"
        run_name = f"pruning_pilot_{cycle:02d}"
        print(f"Cycle {cycle}/{CYCLES}, collecting gradients from {ckpt}", flush=True)
        run_script(
            "scripts/diag.py",
            "grads",
            "--ckpt",
            ckpt,
            "--out",
            work,
            "--name",
            "fresh",
            "--device",
            "cuda:0",
            "--per-class",
            400,
            "--subset-seed",
            3 + cycle,
            "--aug-seed",
            cycle,
            "--dropout-seed",
            cycle,
            "--smoothing",
            0.1,
            "--workers",
            4,
        )
        run_script(__file__, "select", ckpt, work / "grads/fresh.pt", selection)
        run_script(
            "scripts/train.py",
            "--config",
            "configs/restart_control.yaml",
            "--init",
            ckpt,
            "--set",
            f"run={run_name}",
            "device=cuda:0",
            f"init.selection={selection}",
            "train.keep_last=1",
        )
        step += RECOVERY_STEPS
        run = RUNS / run_name
        ckpt = complete_checkpoint(run, step)
        result = holdout(run)[step]
        print(
            f"Cycle {cycle}: holdout loss {result['loss']:.6f}, top-1 {result['top1']:.4%}",
            flush=True,
        )
        if not recovered(result, baseline):
            raise RuntimeError(f"Pilot had not recovered at step {step}")
    print(f"Pilot completed at {ckpt}", flush=True)


def check_recovery(run, control, step, allow_past_stop=False):
    results = holdout(run, allow_past_stop=allow_past_stop)
    reference = holdout(control)
    for sample in (step - 500, step - 250, step):
        if sample not in results or sample not in reference:
            raise RuntimeError(f"Missing paired evaluation at {sample}")
        if not recovered(results[sample], reference[sample]):
            raise RuntimeError(f"{run}: failed paired recovery at {sample}")
    return complete_checkpoint(run, step), complete_checkpoint(control, step)


def continue_pilot():
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    step = 154000
    ckpt, control_ckpt = check_recovery(
        RUNS / "pruning_pilot_01",
        RUNS / "pilot_recovery_control",
        step,
        allow_past_stop=True,
    )
    for cycle in range(2, CYCLES + 1):
        require_resources()
        work = WORK / f"cycle_{cycle:02d}"
        work.mkdir(exist_ok=True)
        selection = work / "selection.json"
        gradient = work / "grads/fresh.pt"
        run_name = f"pruning_pilot_{cycle:02d}"
        control_name = f"pilot_control_{cycle:02d}"
        run, control = RUNS / run_name, RUNS / control_name
        overrides = (
            "train.keep_last=1",
            "train.max_holdout_loss=0.70",
            "train.min_holdout_top1=0.82",
        )
        print(f"Cycle {cycle}: refreshing gradient at {ckpt}", flush=True)
        if not gradient.exists():
            run_script(
                "scripts/diag.py",
                "grads",
                "--ckpt",
                ckpt,
                "--out",
                work,
                "--name",
                "fresh",
                "--device",
                "cuda:0",
                "--per-class",
                400,
                "--subset-seed",
                3 + cycle,
                "--aug-seed",
                cycle,
                "--dropout-seed",
                cycle,
                "--smoothing",
                0.1,
                "--workers",
                4,
            )
        if not selection.exists():
            run_script(__file__, "select", ckpt, gradient, selection)
        for name, directory, initial, chosen in (
            (run_name, run, ckpt, str(selection)),
            (control_name, control, control_ckpt, "null"),
        ):
            expected = directory / "ckpt" / f"step_{step + RECOVERY_STEPS:08d}"
            if expected.exists():
                continue
            resume = (
                ("--resume", "latest") if (directory / "ckpt/latest").exists() else ()
            )
            run_script(
                "scripts/train.py",
                "--config",
                "configs/restart_control.yaml",
                "--init",
                initial,
                *resume,
                "--set",
                f"run={name}",
                "device=cuda:0",
                f"init.selection={chosen}",
                *overrides,
            )
            # Check a safety stop before looking for the expected endpoint.
            holdout(directory)
        step += RECOVERY_STEPS
        ckpt, control_ckpt = check_recovery(run, control, step)
        print(f"Cycle {cycle} passed paired recovery at step {step}", flush=True)
    print(f"Pilot completed at {ckpt}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    queue = commands.add_parser("queue")
    queue.add_argument("--after-pid", type=int, required=True)
    commands.add_parser("continue")
    choose = commands.add_parser("select")
    choose.add_argument("checkpoint", type=Path)
    choose.add_argument("gradient", type=Path)
    choose.add_argument("output", type=Path)
    choose.add_argument("--budget", type=float, default=1e-3)
    choose.add_argument("--max-count", type=int, default=100000)
    choose.add_argument("--images", type=int, default=400000)
    choose.add_argument("--floor", type=float, default=1e-8)
    choose.add_argument("--device", default="cuda:0")
    choose.add_argument("--save-wdw", action="store_true", help="Store scores for cut scheduling")
    choose.add_argument("--exclude-selection", type=Path, help="Exclude an audited cut at the same source")
    args = parser.parse_args()
    if args.command == "queue":
        pilot(args.after_pid)
    elif args.command == "continue":
        continue_pilot()
    else:
        select(
            args.checkpoint,
            args.gradient,
            args.output,
            budget=args.budget,
            max_count=args.max_count,
            floor=args.floor,
            images=args.images,
            device=args.device,
            save_wdw=args.save_wdw,
            exclude_selection=args.exclude_selection,
        )


if __name__ == "__main__":
    main()
