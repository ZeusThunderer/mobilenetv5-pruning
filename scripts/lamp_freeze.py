"""Freeze one confirmed result. Preserve the signed history and its independent comparison."""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pruning_bounded import campaign_status
from pruning_lamp import EXPERIMENT, MODELS, ROOT
from update_defense_materials import check_official, frozen_model_sha256, measurement

from sparsify.train.lamp import DEADLINE, FREEZE, MATCH, START_STEP, TOTAL, qualify
from sparsify.train.lamp_checkpoint import digest, read, record

FROZEN = ROOT / "frozen.json"


def verify(row, at):
    directory = Path(row["checkpoint"])
    if (row["experiment"] != EXPERIMENT or not START_STEP < row["step"] == row["holdout"]["step"]
            or directory != MODELS / f"step_{row['step']:08d}" or not 0 < row["accepted_at"] <= at
            or row["compression"] != TOTAL / row["live_weights"] or row["window"][-1] != row["holdout"]
            or read(directory / "meta.json") != {k: v for k, v in row.items() if k != "accepted_at"}):
        raise ValueError("Invalid LAMP checkpoint identity")
    grades = qualify(row["window"], row["live_weights"])
    if (not grades["passed"] or not grades.get("beats_c450", True)
            or any(row[k] != value for k, value in grades.items())
            or digest(directory / "model.pt") != row["model_sha256"]):
        raise ValueError("LAMP weights or holdout changed")


def select(signed, candidate, match):
    result = {"as_of": signed["as_of"], "cycle": signed["cycle"], "signed": signed,
              "candidate": candidate, "match": match, "method": "signed"}
    if match is not None and match["live_weights"] != MATCH:
        raise ValueError("Matched density changed")
    winner = signed
    if candidate is not None and (
        candidate["live_weights"] < signed["live_weights"]
        or candidate["live_weights"] == signed["live_weights"]
        and candidate["holdout"]["top1"] >= signed["holdout"]["top1"]
    ):
        result["method"] = "lamp_kd"
        winner = candidate
    for key in ("checkpoint", "step", "compression", "live_weights", "holdout"):
        result[key] = winner[key]
    return result


def verify_freeze(cutoff):
    signed, candidate, match = (cutoff[k] for k in ("signed", "candidate", "match"))
    if cutoff != select(signed, candidate, match):
        raise ValueError("Frozen endpoint differs from the accepted comparison")
    if candidate:
        verify(candidate, cutoff["as_of"])
    if match and match != candidate:
        verify(match, cutoff["as_of"])


def build(campaign, cursor, at):
    if cursor["experiment"] != EXPERIMENT:
        raise ValueError("Wrong experiment")
    signed = campaign_status(campaign, at, at)
    candidate = cursor["best"].get("81.30")
    match = cursor["best"].get("match")
    cutoff = select(signed, candidate, match)
    verify_freeze(cutoff)
    return cutoff


def freeze(campaign, at):
    if at != FREEZE or time.time() < FREEZE:
        raise ValueError("The registered freeze time has not arrived")
    if FROZEN.exists():
        cutoff = read(FROZEN)
        if cutoff["as_of"] != at:
            raise ValueError("A different freeze already exists")
        verify_freeze(cutoff)
    else:
        cutoff = build(campaign, read(ROOT / "cursor.json"), at)
        record(FROZEN, cutoff)
    return cutoff


def evaluate(campaign, at):
    """Run the final test only on the pinned endpoint. Never rebuild or publish documents."""
    cutoff = freeze(campaign, at)
    measurement(campaign, cutoff["signed"])
    sha = frozen_model_sha256(cutoff)
    path = ROOT / "official_validation.json"
    if path.exists():
        result = read(path)
    else:
        remaining = DEADLINE - time.time()
        if remaining <= 0:
            raise RuntimeError("The GPU allocation has expired")
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            output = Path(temp) / "official.json"
            subprocess.run([sys.executable, "scripts/eval_ckpt.py", "--ckpt", cutoff["checkpoint"],
                            "--split", "val", "--device", "cuda:0", "--precision", "bf16",
                            "--size", "224", "--crop-pct", "1.0", "--output", output],
                           check=True, timeout=remaining)
            result = {**read(output), "method": cutoff["method"], "model_sha256": sha, "cutoff": at}
    if result["method"] != cutoff["method"]:
        raise ValueError("Wrong validation method")
    check_official(result, cutoff, model_sha256=sha)
    if not path.exists():
        record(path, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save-cutoff", type=Path)
    mode.add_argument("--evaluate", type=Path)
    parser.add_argument("--cutoff-at", type=int, required=True)
    args = parser.parse_args()
    if args.evaluate:
        print(evaluate(args.evaluate, args.cutoff_at))
    else:
        result = freeze(args.save_cutoff, args.cutoff_at)
        print(result["method"], result["step"], result["live_weights"])
