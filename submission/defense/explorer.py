"""Generate a self-contained, offline explorer with public aggregate values only."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data/defense"


def rows(name):
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def payload():
    signed = [
        [
            "Плотная" if r["cycle"] == "dense" else "C" + r["cycle"],
            int(r["live"]),
            float(r["top1"]),
            float(r["ce"]),
        ]
        for r in rows("signed")
    ]
    decisions = rows("decisions")
    hybrid = [
        [f"Шаг {int(r['step']):,}".replace(",", " "), int(r["live"]), float(r["top1"]), float(r["ce"])]
        for r in decisions
        if int(r["gain"])
    ]
    log = [
        [
            float(r["transition"]),
            int(r["step"]),
            int(r["live"]),
            int(r["confirmed_live"]),
            r["action"],
            int(r["gain"]),
        ]
        for r in decisions
    ]
    layers = [
        [
            r["name"],
            int(r["size"]),
            int(r["C450"]),
            int(r["final"]),
            int(r["final_empty_columns"]) - int(r["C450_empty_columns"]),
        ]
        for r in rows("masks")
        if r["eligible"] == "1"
    ]
    terminal = {r["attempt"]: r for r in rows("blocks") if r["attempt"]}
    trials = [[float(r["top1_min"]), float(r["ce_max"]), int(r["readings"])] for r in terminal.values()]
    return {"signed": signed, "hybrid": hybrid, "log": log, "layers": layers, "trials": trials}


def main():
    raw = json.dumps(payload(), allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = (HERE / "explorer.template.html").read_text().replace("DATA_TOKEN", raw)
    (HERE.parent / "explorer.html").write_text(html)


if __name__ == "__main__":
    main()
