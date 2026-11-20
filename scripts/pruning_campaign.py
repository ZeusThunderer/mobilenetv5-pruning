"""Run guarded, paired positive-cut cycles from two checkpoints at the same step.

Each cycle measures a fresh augmented train gradient, selects a named positive-wdw cut,
trains cut and no-new-cut branches on the same data stream, and requires three paired
holdout evaluations to pass before the next cut. Outputs are append-only and resumable.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from pruning_pilot import GPU, check_recovery, complete_checkpoint, holdout

RUNS = Path("runs")
MIN_FREE = 24 * 2**30


def check_resources(root: Path) -> None:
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
        raise RuntimeError("RTX 5070 Ti has less than 12 GiB free")
    if shutil.disk_usage(root).free < MIN_FREE:
        raise RuntimeError(f"Less than 24 GiB free at {root}")


def run_script(path: str, *args: object) -> None:
    subprocess.run([sys.executable, "-u", path, *map(str, args)], check=True)


def run_link(name: str, root: Path) -> Path:
    """Keep the existing runs layout while storing new checkpoints on the selected disk."""
    target = (root / name).resolve()
    link = RUNS / name
    if link.is_symlink():
        if link.resolve() != target:
            raise RuntimeError(f"{link} points somewhere other than {target}")
    elif link.exists():
        raise RuntimeError(f"Refusing to reuse existing run {link}")
    else:
        target.mkdir(parents=True, exist_ok=False)
        link.symlink_to(target)
    return link


def ensure_gradient(source: Path, work: Path, cycle: int, per_class: int) -> Path:
    gradient = work / "grads/fresh.pt"
    record = work / "grads/fresh.json"
    if gradient.exists() and record.exists():
        meta = json.loads(record.read_text())
        if meta["n"] == 1000 * per_class and meta["ckpt"] == str(source):
            return gradient
        raise RuntimeError(f"Gradient metadata differs at {work}")
    if gradient.exists() or record.exists():
        raise RuntimeError(f"Incomplete gradient at {work}")
    run_script(
        "scripts/diag.py",
        "grads",
        "--ckpt",
        source,
        "--out",
        work,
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
    meta = json.loads(record.read_text())
    if meta["n"] != 1000 * per_class:
        raise RuntimeError(f"Incomplete gradient coverage at {work}")
    return gradient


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
        info = json.loads(selection.read_text())["info"]
        if (
            info["requested_budget"] != budget
            or info["max_count"] != max_count
            or info["floor"] != 1e-8
        ):
            raise RuntimeError(f"Selection settings differ at {selection}")
        return selection
    run_script(
        "scripts/pruning_pilot.py",
        "select",
        source,
        gradient,
        selection,
        "--budget",
        budget,
        "--max-count",
        max_count,
        "--images",
        images,
        "--floor",
        1e-8,
    )
    return selection


def ensure_training(
    name: str,
    source: Path,
    selection: Path | None,
    end: int,
    steps: int,
    *,
    max_recovery_loss: float = 0.70,
) -> Path:
    run = RUNS / name
    expected = run / "ckpt" / f"step_{end:08d}"
    if expected.exists():
        holdout(run)  # a completed checkpoint does not override a recorded safety stop
        return complete_checkpoint(run, end)
    resume = ()
    if (run / "metrics.jsonl").exists():
        holdout(run)
        if not (run / "ckpt/latest").exists():
            raise RuntimeError(f"Partial run without a resumable checkpoint: {run}")
        resume = ("--resume", "latest")
    run_script(
        "scripts/train.py",
        "--config",
        "configs/restart_control.yaml",
        "--init",
        source,
        *resume,
        "--set",
        f"run={name}",
        "device=cuda:0",
        f"init.selection={selection if selection else 'null'}",
        f"train.steps={steps}",
        "train.eval_every=250",
        f"train.ckpt_every={steps}",
        "train.keep_last=1",
        f"train.max_holdout_loss={max_recovery_loss}",
        "train.min_holdout_top1=0.82",
    )
    holdout(run)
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
