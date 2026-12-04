"""Export the aggregate measurements used in the public report from the original run logs."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def metrics(run, kind):
    with (run / "metrics.jsonl").open() as source:
        return {row["step"]: row for line in source if (row := json.loads(line))["kind"] == kind}


def table(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(campaign, runs, diagnostics, output, through_cycle=None):
    output.mkdir(exist_ok=True, parents=True)
    state = read(campaign / "accepted.json")
    if through_cycle is not None:
        if not 0 < through_cycle <= state["cycle"]:
            raise ValueError("The requested cycle is outside the accepted series")
        state = read(campaign / f"cycle_{through_cycle:03}/accepted.json")
    total = read(campaign / "settings.json")["prunable_weights"]
    dense = metrics(runs / "ft_long", "holdout")
    start = dense[150000]
    points = [{"series": "dense", "cycle": "", "step": start["step"], "compression": 1.0,
               "live": total, "top1": start["top1"], "loss": start["loss"], "accepted_at": ""}]
    early = metrics(runs / "prune1", "sparsity")
    for step, row in metrics(runs / "prune1", "holdout").items():
        if step in early and step <= 420000:
            ratio = early[step]["compression"]
            points.append({"series": "early", "cycle": "", "step": step, "compression": ratio,
                           "live": round(total / ratio), "top1": row["top1"], "loss": row["loss"], "accepted_at": ""})
    for n in range(1, state["cycle"] + 1):
        row = read(campaign / f"cycle_{n:03}/accepted.json")
        if row["cycle"] != n or abs(total / row["live_weights"] - row["compression"]) > 1e-6:
            raise ValueError(f"Inconsistent accepted record for cycle {n}")
        points.append({"series": "accepted", "cycle": n, "step": row["step"], "compression": row["compression"],
                       "live": row["live_weights"], "top1": row["holdout"]["top1"], "loss": row["holdout"]["loss"],
                       "accepted_at": row.get("accepted_at", "")})
    if (points[-1]["step"], points[-1]["live"]) != (state["step"], state["live_weights"]):
        raise ValueError("The accepted cursor changed during export")
    table(output / "trajectory.csv", points)

    single = metrics(runs / "cut150", "holdout")
    recovery = [{"series": label, "step": step, "loss": row["loss"], "top1": row["top1"]}
                for label, series in (("single_cut", single), ("dense_control", dense))
                for step, row in series.items() if 150000 <= step <= 158000]
    table(output / "single_cut.csv", recovery)
    curves = []
    for sign in ("positive", "negative"):
        source = read(diagnostics / "fast_anchor_189k" / "diag" / f"linearity_{sign}_full.json")
        curves.extend({key: row[key] for key in ("sign", "sum_abs_wdw", "n", "predicted", "actual")}
                      for row in source["curves"])
    table(output / "linearity.csv", curves)
    table(output / "matched_train.csv", read(diagnostics / "week_moving_193k" / "matched_train.json")["cases"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--diagnostics", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--through-cycle", type=int)
    args = parser.parse_args()
    export(args.campaign, args.runs, args.diagnostics, args.out, args.through_cycle)
