"""Compare runs from their metrics.jsonl: eval curve per run + train-loss / grad-norm / speed summary.

    uv run python scripts/summarize.py runs/sweep_*          # all evals
    uv run python scripts/summarize.py runs/ft --last 5      # only the last 5 evals
"""
import argparse
import json
import statistics
from pathlib import Path


def read(run: Path) -> list[dict]:
    f = run / "metrics.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--last", type=int, default=0, help="show only the last N evals per run")
    ap.add_argument("--tail", type=int, default=200, help="train records averaged for the summary line")
    a = ap.parse_args()
    for run in map(Path, a.runs):
        recs = read(run)
        if not recs:
            continue
        ev: dict[int, dict] = {}
        for r in recs:
            if r["kind"] in ("holdout", "train10pc", "gap"):
                ev.setdefault(r["step"], {})[r["kind"]] = r
        tr = [r for r in recs if r["kind"] == "train"][-a.tail:]
        print(f"\n== {run.name}")
        print(f"{'step':>7} {'ho_top1':>8} {'ho_loss':>8} {'tr_top1':>8} {'tr_loss':>8} {'gap':>7}")
        rows = sorted(ev.items())[-a.last:] if a.last else sorted(ev.items())
        for step, e in rows:
            h, t, g = e.get("holdout", {}), e.get("train10pc", {}), e.get("gap", {})
            print(f"{step:>7} {h.get('top1', float('nan')):>8.4f} {h.get('loss', float('nan')):>8.4f} "
                  f"{t.get('top1', float('nan')):>8.4f} {t.get('loss', float('nan')):>8.4f} "
                  f"{g.get('top1', float('nan')):>7.4f}")
        if tr:
            def med(k, tr=tr):
                v = [r[k] for r in tr if k in r]
                return statistics.median(v) if v else float("nan")
            print(f"train (last {len(tr)} logs to step {tr[-1]['step']}): loss {statistics.mean(r['loss'] for r in tr):.4f}"
                  f" | grad_norm median {med('grad_norm'):.3f} max {max(r.get('grad_norm', 0) for r in tr):.3f}"
                  f" | img/s {med('img_s'):.0f} | gpu {max(r['gpu_mem_gb'] for r in tr):.1f} GiB")
        for r in recs:
            if r["kind"] in ("damage", "init"):
                print(f"{r['kind']} @ {r['step']}: " + ", ".join(f"{k}={v}" for k, v in r.items()
                                                              if k not in ("step", "kind", "t")))


if __name__ == "__main__":
    main()
