"""Freeze one confirmed result. Preserve the signed history and its independent comparison."""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pruning_hybrid as hybrid
from pruning_bounded import campaign_status
from pruning_lamp import EXPERIMENT, MODELS, ROOT
from update_defense_materials import check_official, frozen_model_sha256, measurement

from sparsify.train import ce_recovery, trajectory
from sparsify.train.hybrid import START, Block, assess, continued_grade, pilot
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


def verify_hybrid(row, at):
    """Recompute the top-1 and strict grades from the original three measurements."""
    if row.get("provisional"):
        raise ValueError("A top-1-only checkpoint cannot be frozen")
    directory = Path(row["checkpoint"])
    block = Block(**row["schedule"])
    paired = block.mode == "pilot"
    recovered = row.get("execution") == trajectory.CE_REVISION
    if recovered != ("stages" in row):
        raise ValueError("Invalid hybrid chain revision")
    protected = recovered or row.get("execution") == trajectory.REVISION
    if (row["experiment"] != hybrid.EXPERIMENT
            or directory not in {hybrid.MODELS / f"slot_{i}" for i in range(6)}
            or not START <= row["parent_step"] < row["step"] == row["holdout"]["step"]
            or not 0 < row["accepted_at"] <= at or not 0 < row["live_weights"] < MATCH
            or row["window"][-1] != row["holdout"] or row["compression"] != TOTAL / row["live_weights"]
            or row["parent_live"] - row["live_weights"] != sum(c["requested"] for c in row["cuts"])
            or not row["live_weights"] <= row["parent_live"] <= MATCH
            or any(c["requested"] < hybrid.MIN_CUT or not 0 < c["signed_sum"] <= hybrid.BUDGET
                   for c in row["cuts"])
            or not protected and paired != ("control" in row)
            or paired and (row["parent_step"] != START or row["parent_live"] != MATCH
                           or block != pilot(block.attempt) or block.attempt not in (0, 1)
                           or not 1 <= len(row["cuts"]) <= block.cuts
                           or any(c["requested"] != block.count for c in row["cuts"])
                           or row["control"][-1]["step"] >= row["window"][0]["step"])
            or read(directory / "meta.json") != {k: v for k, v in row.items() if k != "accepted_at"}):
        raise ValueError("Invalid hybrid checkpoint identity")
    if "policy" in row or "policy_sha256" in row or "execution" in row or "execution_sha256" in row:
        if (row.get("policy") != hybrid.POLICY or row.get("policy_sha256") != hybrid.POLICY_SHA
                or paired or len(row["window"]) != 3):
            raise ValueError("Invalid hybrid continuation policy")
        if recovered:
            grade = ce_recovery.validate_receipt(row, hybrid.stage2_cap)
        elif protected:
            grade = trajectory.validate_receipt(row, block)
        else:
            grade = continued_grade(row["window"], row["live_weights"])
        if "execution" in row or "execution_sha256" in row:
            if not protected and (row.get("execution") != hybrid.EXECUTION
                                  or row.get("execution_sha256") != hybrid.EXECUTION_SHA):
                raise ValueError("Invalid hybrid execution revision")
            cap = hybrid.stage2_cap(row["parent_live"])
            if not recovered and any(not 0 <= cut.get("stage2", -1) <= int(cap * cut["requested"])
                                     for cut in row["cuts"]):
                raise ValueError("Invalid Stage 2 count")
            if not protected and block.mode == "recover" and (block.steps != hybrid.RECOVERY_STEPS
                                            or not 0 < row.get("recovery_lr", 0) <= hybrid.RECOVERY_LR_CAP):
                raise ValueError("Invalid hybrid recovery schedule")
    else:
        grade = assess(row["window"], row["live_weights"], row.get("control"))
    if (not grade["passed"] or any(row[k] != value for k, value in grade.items())
            or digest(directory / "model.pt") != row["model_sha256"]):
        raise ValueError("Hybrid weights or holdout changed")


def select(signed, candidate, match, branch=None):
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
    if branch:
        result["hybrid"] = branch
        frontier = branch["frontier"]
        if frontier["live_weights"] < winner["live_weights"]:
            winner = frontier
            result["method"] = "hybrid_strict" if winner["strict"] else "hybrid_top1"
    for key in ("checkpoint", "step", "compression", "live_weights", "holdout"):
        result[key] = winner[key]
    return result


def verify_freeze(cutoff):
    signed, candidate, match = (cutoff[k] for k in ("signed", "candidate", "match"))
    branch = cutoff.get("hybrid")
    if cutoff != select(signed, candidate, match, branch):
        raise ValueError("Frozen endpoint differs from the accepted comparison")
    if candidate:
        verify(candidate, cutoff["as_of"])
    if match and match != candidate:
        verify(match, cutoff["as_of"])
    if branch:
        first, best = branch["pilot"], branch["frontier"]
        if (first["schedule"]["mode"] != "pilot" or first["accepted_at"] > best["accepted_at"]
                or first["live_weights"] < best["live_weights"] or first["step"] > best["step"]
                or first != best and first["step"] > best["parent_step"]):
            raise ValueError("Hybrid endpoint lacks a qualified pilot")
        verify_hybrid(first, cutoff["as_of"])
        if best != first:
            verify_hybrid(best, cutoff["as_of"])


def build(campaign, cursor, at):
    if cursor["experiment"] != EXPERIMENT:
        raise ValueError("Wrong experiment")
    signed = campaign_status(campaign, at, at)
    candidate = cursor["best"].get("81.30")
    match = cursor["best"].get("match")
    branch = None
    path = ROOT.parent / "hybrid_c450/cursor.json"
    if path.exists():
        state = read(path)
        if state["experiment"] != hybrid.EXPERIMENT:
            raise ValueError("Wrong hybrid experiment")
        if state["best"]:
            branch = {key: state["best"][key] for key in ("pilot", "frontier")}
    cutoff = select(signed, candidate, match, branch)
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
