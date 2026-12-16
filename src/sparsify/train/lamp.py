"""Schedule and measured acceptance rules for the independent C429 experiment."""
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import pairwise

import torch.nn.functional as F

TOTAL = 295_889_472
ANCHOR = 112_536_713
MATCH = 103_452_216
START_STEP = 1_146_250
DEADLINE = int(datetime.fromisoformat("2026-12-19T10:00:00+03:00").timestamp())
FREEZE = DEADLINE - 30 * 60
POLISH_AT = FREEZE - 3 * 3600
BATCH = 64
INTERVAL = 250
MILESTONES = (MATCH, *(int(TOTAL / x) for x in (3, 3.5, 4, 5, 6, 8, 10, 12, 15, 20)))
FLOORS = (.835, .823, .813)


def distillation_loss(student, teacher, labels, alpha=.65, temperature=3.0):
    """Both networks see the very same crop. Keep the two objectives visible in logs."""
    logits = student.float()
    ce = F.cross_entropy(logits, labels)
    target = F.softmax(teacher.detach().float() / temperature, dim=-1)
    kl = F.kl_div(F.log_softmax(logits / temperature, dim=-1), target,
                  reduction="batchmean") * temperature**2
    return (1 - alpha) * ce + alpha * kl, ce.detach(), kl.detach()


@dataclass(frozen=True)
class Stage:
    source: int
    target: int
    ramp: int
    steps: int
    peak: float
    mode: str = "lamp"
    attempt: int = 0

    def __post_init__(self):
        if not (0 < self.target <= self.source <= ANCHOR and self.ramp % INTERVAL == 0
                and self.steps >= self.ramp + 3 * INTERVAL and self.steps % INTERVAL == 0
                and (self.source == self.target) == (self.ramp == 0)
                and self.mode in ("lamp", "retry", "recover", "repair", "polish") and self.peak > 0):
            raise ValueError("Invalid pruning stage")

    def as_dict(self):
        return asdict(self)

    def live_at(self, offset):
        if not 0 <= offset <= self.steps:
            raise ValueError("Invalid training offset")
        if not self.ramp or offset >= self.ramp:
            return self.target
        elapsed = offset // INTERVAL * INTERVAL
        # A retry distributes the damage evenly instead of repeating a failed front-loaded cut.
        fraction = (1 - elapsed / self.ramp) ** (1 if self.mode == "retry" else 3)
        return self.target + round((self.source - self.target) * fraction)

    def lr(self, offset):
        warmup = min(500, self.steps // 5)
        if offset <= warmup:
            return self.peak * (.1 + .9 * offset / warmup)
        progress = (offset - warmup) / (self.steps - warmup)
        return self.peak * (.06 + .94 * (1 + math.cos(math.pi * progress)) / 2)

    def evaluate_at(self, offset):
        return (offset in (INTERVAL, INTERVAL * 2, 1000) and self.ramp > 0
                or self.mode == "repair" and offset in (250, 500)
                or offset % 2000 == 0 or offset == self.ramp
                or offset in (self.steps - 500, self.steps - 250, self.steps))


def next_stage(source, *, retry_target=None, attempt=0, polish=False):
    target = next((t for t in MILESTONES if t < source), source)
    if polish or target == source:
        return Stage(source, source, 0, 4000, 1.5e-6, "polish")
    if retry_target is not None:
        target = retry_target
    # Keep a first comparison short enough for recovery and larger jumps later.
    ramp = 8000 if target == MATCH else max(5000, min(24000, math.ceil((source - target) / 250_000) * 250))
    tail = 4000 if target >= TOTAL // 3 else 6000
    if attempt:
        return Stage(source, target, ramp, ramp + tail, 2.5e-6, "retry", attempt)
    return Stage(source, target, ramp, ramp + tail, 4e-6)


def qualify(window, target):
    """Use three different updates on a fixed mask, never repeated reads of one model."""
    if len(window) != 3 or any(
        b["step"] - a["step"] != INTERVAL for a, b in pairwise(window)
    ) or any(
        r["n"] != 10_000 or r["live_weights"] != target or r["evaluator"] != "deterministic_eager"
        or not 0 <= r["top1"] <= 1 or not 0 < r["loss"] < math.inf for r in window
    ):
        raise ValueError("Invalid fixed-mask holdout window")
    minimum = min(r["top1"] for r in window)
    mean_ce = math.fsum(r["loss"] for r in window) / 3
    passed = minimum >= .813 and mean_ce <= .690 and max(r["loss"] for r in window) <= .700
    result = {"min_top1": minimum, "mean_ce": mean_ce, "passed": passed}
    if target == MATCH:
        # This is a historical matched-density comparison, not a paired no-cut test.
        result.update(strong=minimum >= .833 and mean_ce <= .650,
                      beats_c450=minimum >= .8222 and window[-1]["top1"] >= .8231 and mean_ce <= .685306)
    return result


def rank(row):
    return -row["live_weights"], row["min_top1"], row["holdout"]["top1"], -row["mean_ce"]


def retain(previous, candidate):
    """Keep the most compressed model passing each budget, plus the matched comparison."""
    best = dict(previous)
    for floor in FLOORS:
        if candidate["min_top1"] >= floor:
            name = f"{floor * 100:.2f}"
            if name not in best or rank(candidate) > rank(best[name]):
                best[name] = candidate
    if candidate["live_weights"] == MATCH and ("match" not in best or rank(candidate) > rank(best["match"])):
        best["match"] = candidate
    return best


def unsafe_probe(probe, previous):
    """A catastrophic or repeated severe miss should interrupt a ramp immediately."""
    def weak(row):
        return row["top1"] < .805 or row["loss"] > .745

    return (not math.isfinite(probe["loss"]) or probe["top1"] < .77 or probe["loss"] > .9
            or previous is not None and weak(previous) and weak(probe))


def repair_stage(stage, probe):
    """Keep useful edits while a moderate quality miss is still recoverable."""
    if stage.ramp and probe and (probe["top1"] < .813 or probe["loss"] > .700):
        live = probe["live_weights"]
        return Stage(live, live, 0, 1500, 3.5e-6, "repair", stage.attempt)
    return None


def retry_after_miss(stage, best_live):
    if not stage.attempt:
        return next_stage(best_live, retry_target=stage.target, attempt=1)
    gap = best_live - stage.target
    if gap < 200_000 or stage.attempt >= 6:
        return next_stage(best_live, polish=True)
    return next_stage(best_live, retry_target=best_live - gap // 2, attempt=stage.attempt + 1)


def decision(stage, result, best_live):
    """Bound retries at a failed density. Never put failed weights on the accepted path."""
    if result["passed"] and result.get("beats_c450", True):
        # A successful conservative stage should not reintroduce the failed
        # cubic opening and high teacher coefficient at the next density.
        linear = stage.mode == "repair" or stage.attempt > 0
        return "accept", next_stage(stage.target, attempt=int(linear))
    if stage.mode == "polish":
        return "rollback", next_stage(best_live, polish=True)
    if stage.ramp:
        return "recover", Stage(stage.target, stage.target, 0, 3000, 2.5e-6, "recover", stage.attempt)
    # A failed second allocation narrows the jump. Future progress is measured
    # from that accepted midpoint rather than an ever-shrinking provisional tip.
    return "rollback", retry_after_miss(stage, best_live)
