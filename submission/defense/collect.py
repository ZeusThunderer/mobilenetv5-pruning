"""Re-extract the December defense tables from local records. No validation-set access."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
RUN = PROJECT / "runs"
HYBRID = RUN / "hybrid_c450"
AUDIT = RUN / "research_20261217"
OUT = PROJECT / "submission/data/defense"
TOTAL = 295_889_472


def read(path):
    return json.loads(path.read_text())


def stream(path):
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False)


def frozen_experiments():
    src = RUN / "december_defense_20261209/preview_c398/data"
    for name in (
        "gradient-cut-overlap",
        "event-linearity",
        "return-ablation",
        "c393_lr_comparison",
        "holdout-repeatability",
    ):
        (OUT / f"{name}.csv").write_text((src / f"{name}.csv").read_text())
    for name, keys in [
        ("gradient-signs", ["cohort", "reference", "other"]),
        ("live-gradient-window", ["step", "images"]),
    ]:
        df = pd.read_csv(src / f"{name}.csv")
        if "decade" in df:
            df = df[df.decade == "all"]
        counts = ["weights", "opposite", "sign_changed", "resolved", "resolved_opposite"]
        write(name, df.groupby(keys, as_index=False)[counts].sum())
    df = pd.read_csv(src / "return-moments.csv")
    moments = ["second_moment_mean", "abs_first_moment_mean", "abs_update_mean", "abs_weight_mean"]
    for k in moments:
        df[k] *= df.weights
    groups = ["return_step", "restore_fraction", "step_divisor", "updates", "cohort"]
    avg = df.groupby(groups, as_index=False)[["weights", *moments]].sum()
    for k in moments:
        avg[k] /= avg.weights
    write("return-moments", avg)
    for name in ("signed", "pairs", "blocks", "connectivity"):
        frame = pd.read_csv(AUDIT / f"{name}.csv")
        write(name, frame)
    prev = read(AUDIT / "summary.json")
    (OUT / "night.json").write_text(
        json.dumps({k: prev[k] for k in ("cohort", "clock_minutes", "outcome_minutes")}, indent=2) + "\n"
    )
    early = pd.read_csv(OUT.parent / "trajectory.csv").query('series=="early"')
    write("early", early[["step", "compression", "live", "top1", "loss"]])
    alternatives = []
    for step in (1164317, 1170317):
        folder = Path("/mnt/d/efficient-nn-runs/lamp_kd/ckpt") / f"step_{step:08d}"
        result = read(folder / "meta.json")
        for r in result["window"]:
            alternatives.append(
                {
                    "endpoint": step,
                    "live": result["live_weights"],
                    "step": r["step"],
                    "top1": r["top1"],
                    "ce": r["loss"],
                }
            )
    write("lamp", alternatives)
    dense = []
    for name, end in (("ft", 50000), ("ft_weak", 80000), ("ft_long", 160000)):
        for row in stream(RUN / name / "metrics.jsonl"):
            if row["kind"] == "holdout" and row["step"] <= end:
                dense.append(dict(phase=name, **{k: row[k] for k in ("step", "top1", "top5", "loss")}))
    write("dense", pd.DataFrame(dense).drop_duplicates("step", keep="last").sort_values("step"))


def campaign():
    c = read(HYBRID / "cursor.json")
    a = read(HYBRID / "accepted.json")
    if c["best"]["frontier"] != a or a.get("provisional") or not a["passed"]:
        raise ValueError("Unconfirmed endpoint")
    window = a["window"]
    if len(window) != 3 or min(r["top1"] for r in window) < 0.813 or max(r["loss"] for r in window) > 0.72:
        raise ValueError("Incomplete or failed window")
    records, checks, cuts = [], [], []
    last = None
    net = 103_452_216
    for row in stream(HYBRID / "metrics.jsonl"):
        if row["kind"] == "holdout":
            check = {k: row[k] for k in ("step", "t", "live_weights", "top1", "top5", "loss", "stage")}
            check.update(row.get("changes", {}))
            checks.append(check)
        if row["kind"] == "prune":
            cuts.append({k: row[k] for k in ("step", "t", "live_weights", "removed")})
        if row["kind"] == "decision":
            last = row
        if row["kind"] == "transition" and last and row["step"] == last["step"]:
            gain = 0
            if last["action"] == "accept" and last["live_weights"] < net:
                gain = net - last["live_weights"]
                net = last["live_weights"]
            end = checks[-1] if checks and checks[-1]["step"] == last["step"] else {}
            phase_checks = [r for r in checks if last["step"] - last["offset"] < r["step"] <= last["step"]]
            peak = max((r["loss"] for r in phase_checks), default=None)
            records.append(
                {
                    "step": last["step"],
                    "t": last["t"],
                    "transition": row["t"],
                    "mode": last["stage"],
                    "action": last["action"],
                    "live": last["live_weights"],
                    "gain": gain,
                    "confirmed_live": net,
                    "source": last.get("source_step"),
                    "execution": last.get("execution", "pilot_or_initial"),
                    "top1": end.get("top1"),
                    "ce": end.get("loss"),
                    "min_top1": last.get("min_top1"),
                    "max_ce": last.get("max_ce", peak),
                    "mean_ce": last.get("mean_ce"),
                }
            )
            last = None
    if net != a["live_weights"]:
        raise ValueError(f"Ledger ends at {net}, expected {a['live_weights']}")
    write("decisions", records)
    write("holdout", checks)
    write("cuts", cuts)
    snapshot = {
        k: a[k]
        for k in (
            "step",
            "live_weights",
            "model_sha256",
            "compression",
            "window",
            "accepted_at",
            "mean_ce",
            "min_top1",
            "execution",
            "parent_step",
        )
    }
    snapshot["total"] = TOTAL
    snapshot["protected_pair"] = {
        k: [
            {name: r[name] for name in ("step", "top1", "loss")}
            for r in read(HYBRID / "trajectory_pair.json")[k]
        ]
        for k in ("control", "window")
    }
    (OUT / "endpoint.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    print("Confirmed", a["step"], net, "Decisions", len(records), "physical cuts", len(cuts))


def census():
    """Measure the last mask itself. Compare to C450, keeping the historical H columns separate."""
    import numpy as np
    import torch

    torch.set_num_threads(1)
    final = read(HYBRID / "accepted.json")
    table = pd.read_csv(
        AUDIT / "layers.csv",
        usecols=[
            "name",
            "stage",
            "group",
            "eligible",
            "size",
            "component",
            "C429",
            "C450",
            "H",
            "C450_empty_columns",
            "H_empty_columns",
            "C450_empty_rows",
            "H_empty_rows",
        ],
    )
    states = []
    for point in (read(HYBRID / "baseline.json"), final):
        pt = Path(point["checkpoint"]) / "model.pt"
        with pt.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != point["model_sha256"]:
                raise ValueError("Digest mismatch")
        states.append(torch.load(pt, weights_only=True, map_location="cpu", mmap=True))
    measures = []
    for r in table.itertuples():
        x, y = [s[r.name].numpy() for s in states]
        if x.shape != y.shape or x.size != r.size or not np.isfinite(y).all():
            raise ValueError(r.name)
        p, q = (z.reshape(z.shape[0], -1) != 0 for z in (x, y))
        if p.sum() != r.C450 or (q & ~p).any():
            raise ValueError("Unexpected baseline or revived coordinate in " + r.name)
        measures.append(
            {
                "final": int(q.sum()),
                "rows": len(q),
                "columns": q.shape[1],
                "final_empty_rows": int((~q.any(1)).sum()),
                "final_empty_columns": int((~q.any(0)).sum()),
                "final_singletons": int((q.sum(1) == 1).sum()),
            }
        )
    df = pd.concat([table, pd.DataFrame(measures)], axis=1)
    if df["size"].sum() != TOTAL or df.final.sum() != final["live_weights"] or (df.H < df.final).any():
        raise ValueError("Invalid total")
    write("masks", df)
    print(
        "Tensors",
        len(df),
        "live",
        df.final.sum(),
        "new empty columns (eligible)",
        (df.final_empty_columns - df.C450_empty_columns)[df.eligible == 1].sum(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--masks", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    frozen_experiments()
    campaign()
    if args.masks:
        census()
