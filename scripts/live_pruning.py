"""Continue the November 20 live cut, with a rolling accepted checkpoint pair."""

import json
import os
import shutil
from pathlib import Path

from pruning_campaign import (
    RUNS,
    check_resources,
    ensure_gradient,
    ensure_training,
    run_link,
    run_script,
)
from pruning_pilot import GPU, complete_checkpoint, holdout, recovered

ROOT = Path("/mnt/d/efficient-nn-runs/live01_campaign")
FIRST = RUNS / "live01_166k"
CONTROL = RUNS / "main0316_166k_control_01"
SOURCE = Path("/mnt/d/efficient-nn-runs/manual_164k/cut_0316/ckpt/step_00166000")


def record(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def train(name, source, selection, end, steps):
    run_link(name, ROOT)
    return ensure_training(name, source, selection, end, steps).resolve()


def passed(pair, end):
    cut, control = [holdout(p.parent.parent) for p in pair]
    return all(recovered(cut[s], control[s]) for s in (end - 500, end - 250, end))


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = GPU
    ROOT.mkdir(exist_ok=True)
    settings = ROOT / "settings.json"
    if not settings.exists():
        record(settings, {"budget": 0.01, "images": 100000})
    cursor = ROOT / "accepted.json"
    state = (
        json.loads(cursor.read_text())
        if cursor.exists()
        else {"cycle": 0, "step": 166000, "pair": [str(SOURCE)] * 2}
    )
    for cycle in range(state["cycle"] + 1, 121):
        parent = list(map(Path, state["pair"]))
        start = state["step"]
        check_resources(ROOT)
        first_attempt = next(
            (
                attempt
                for attempt in (2, 1)
                if (ROOT / f"live01_c{cycle:03}_{attempt}/settings.json").exists()
            ),
            0,
        )
        for attempt in range(first_attempt, 3):
            tag = f"live01_c{cycle:03}_{attempt}"
            work = ROOT / tag
            work.mkdir(exist_ok=True)
            config = work / "settings.json"
            if not config.exists():
                opts = json.loads(settings.read_text())
                if cycle == 1:
                    opts = {"images": 400000, "budget": 0.01}
                if attempt:
                    opts = json.loads(
                        (
                            ROOT / f"live01_c{cycle:03}_{attempt - 1}/settings.json"
                        ).read_text()
                    )
                    if attempt == 2 or opts["images"] == 400000:
                        opts["budget"] *= 0.5
                    opts["images"] = 400000
                record(config, opts)
            opts = json.loads(config.read_text())
            end = start + 2000
            if cycle == 1 and attempt == 0:
                pair = [
                    complete_checkpoint(run, end).resolve() for run in (FIRST, CONTROL)
                ]
            else:
                images = opts["images"]
                if (
                    images not in (100000, 400000)
                    or not 0 < opts["budget"] <= 0.0316228
                ):
                    raise ValueError(f"Invalid settings: {opts}")
                grad = (
                    ROOT / f"live01_c{cycle:03}_1/grads/fresh.pt"
                    if attempt == 2
                    else ensure_gradient(parent[0], work, cycle, images // 1000)
                )
                if not grad.is_file():
                    raise RuntimeError(f"Missing retry gradient: {grad}")
                selection = work / "selection.json"
                if not selection.exists():
                    run_script(
                        "scripts/pruning_pilot.py",
                        "select",
                        parent[0],
                        grad,
                        selection.with_suffix(".tmp"),
                        "--images",
                        images,
                        "--budget",
                        opts["budget"],
                        "--max-count",
                        1000000,
                    )
                    selection.with_suffix(".tmp").replace(selection)
                cut = train(tag + "_cut", parent[0], selection, end, 2000)
                control_name = f"live01_c{cycle:03}_control"
                if (
                    attempt
                    and not (RUNS / control_name / "ckpt" / f"step_{end:08d}").exists()
                ):
                    control_name = f"live01_c{cycle:03}_1_control"
                if (
                    attempt == 2
                    and not (RUNS / control_name / "ckpt" / f"step_{end:08d}").exists()
                ):
                    control_name = tag + "_control"
                control = (
                    complete_checkpoint(CONTROL, end).resolve()
                    if cycle == 1
                    else train(control_name, parent[1], None, end, 2000)
                )
                pair = [cut, control]
            if not passed(pair, end):
                end += 1000
                pair = [
                    train(tag + "_ext_" + side, p, None, end, 1000)
                    for side, p in zip(("cut", "control"), pair, strict=True)
                ]
            if passed(pair, end):
                break
        else:
            raise RuntimeError("Recovery and retry failed; last accepted pair retained")
        state = {"cycle": cycle, "step": end, "pair": list(map(str, pair))}
        if attempt:
            previous = json.loads(
                (ROOT / f"live01_c{cycle:03}_0/settings.json").read_text()
            )
            if json.loads(settings.read_text()) == previous:
                record(settings, opts)
        record(work / "passed.json", state)
        record(cursor, state)
        print("Accepted", state, flush=True)
        for ckpts in ROOT.glob("live01_c*/ckpt"):
            if ckpts not in [p.parent for p in pair]:
                shutil.rmtree(ckpts)
        for payload in [
            *ROOT.glob("live01_c*/grads/fresh.pt"),
            *ROOT.glob("live01_c*/selection.json"),
        ]:
            payload.unlink()
        rows = (pair[0].parent.parent / "metrics.jsonl").read_text().splitlines()
        if any(
            r.get("compression", 0) >= 20 and r["step"] == end
            for r in map(json.loads, rows)
        ):
            break


if __name__ == "__main__":
    main()
