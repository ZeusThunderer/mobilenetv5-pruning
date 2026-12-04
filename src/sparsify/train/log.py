import json
import time
from pathlib import Path


class Logger:
    """TensorBoard scalars + one JSON line per event in metrics.jsonl."""

    def __init__(self, run_dir: Path, tensorboard: bool = True):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.f = open(self.dir / "metrics.jsonl", "a")  # noqa: SIM115 — long-lived, closed in close()
        self.tb = None
        if tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(self.dir / "tb")

    def log(self, step: int, kind: str, **vals) -> None:
        rec = {"step": step, "kind": kind, "t": round(time.time(), 1), **vals}
        self.f.write(json.dumps(rec, default=float) + "\n")
        self.f.flush()
        if self.tb is not None:
            for k, v in vals.items():
                if isinstance(v, int | float) and v is not None:
                    self.tb.add_scalar(f"{kind}/{k}", v, step)

    def close(self) -> None:
        self.f.close()
        if self.tb is not None:
            self.tb.close()
