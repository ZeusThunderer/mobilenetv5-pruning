"""C450 hybrid schedule, paired qualification and independent strict retention."""
from dataclasses import asdict, dataclass
from math import cos, isfinite, pi

from ..pruning.hybrid import MIN_CUT, PERIOD
from .lamp import MATCH, TOTAL, qualify

START = 1_224_750
CE_GUARD = .720
TARGET = TOTAL // 20
PILOT_STEPS = 1000
BASE_SHA = "42c51cde2273e7641581940c8ccf052e4f2e4cd4307fe12c4b0279d67ace03f0"


@dataclass(frozen=True)
class Block:
    mode: str
    steps: int
    count: int = 0
    cuts: int = 0
    attempt: int = 0

    def __post_init__(self):
        if (self.mode not in ("control", "pilot", "prune", "recover", "refresh", "polish")
                or self.steps % 250 or self.steps < self.ramp + 750
                or (self.mode in ("pilot", "prune")) != (self.cuts > 0)
                or self.cuts and self.count < MIN_CUT
                or self.mode in ("pilot", "control") and self.steps != PILOT_STEPS):
            raise ValueError("Invalid hybrid block")

    def as_dict(self):
        return asdict(self)

    @property
    def ramp(self):
        return PERIOD * self.cuts

    def lr(self, offset):
        peak = 1.9e-6 if self.mode != "polish" else 1.25e-6
        if offset <= 100:
            return peak * (.2 + .8 * offset / 100)
        # Match the entire qualification LR trajectory, even on a smaller retry.
        turn = max(250, self.ramp)
        progress = max(0., (offset - turn) / (self.steps - turn))
        return peak * (.08 + .92 * (1 + cos(pi * progress)) / 2)

    def evaluate(self, offset):
        return offset in (self.steps - 500, self.steps - 250, self.steps)


def pilot(attempt=0):
    return Block("pilot", PILOT_STEPS, MIN_CUT, 2 if not attempt else 1, attempt)


def regular(live, *, attempt=0, fast=False):
    """Restart at a normal dose after each success, independent of any previous short prefix."""
    left = live - TARGET
    if left < MIN_CUT:
        return Block("polish", 2000)
    count, cuts = (MIN_CUT, 2) if attempt else ((150_000, 6) if fast else (125_000, 4))
    cuts = min(cuts, max(1, left // count))
    count = min(count, left // cuts)
    if 0 < left - count * cuts < MIN_CUT:
        # Keep the 75k minimum and allow the last block to land at or above 20x.
        count = (left + cuts - 1) // cuts
    return Block("prune", ((cuts * PERIOD + 249) // 250) * 250 + 1000, count, cuts, attempt)


def assess(window, live, control=None):
    """Always report strict CE eligibility separately from the top-1 experiment."""
    strict = qualify(window, live)
    minimum, mean = strict["min_top1"], strict["mean_ce"]
    guard = all(isfinite(row["loss"]) and row["loss"] <= CE_GUARD for row in window)
    result = {"min_top1": minimum, "mean_ce": mean, "strict": strict["passed"], "guard": guard,
                  "passed": minimum >= .813 and guard}
    if control is not None:
        qualify(control, MATCH)
        pairs = []
        for row, ref in zip(window, control, strict=True):
            if (row["train_step"] != ref["train_step"] or row["forward_path"] != ref["forward_path"]
                    or row["micro"] != ref["micro"] or row["eager"] != ref["eager"]):
                raise ValueError("Unmatched control")
            pairs.append({"delta_top1": row["top1"] - ref["top1"], "delta_ce": row["loss"] - ref["loss"]})
        result["pairs"] = pairs
        result["passed"] &= all(p["delta_top1"] >= -.005 - 1e-12 and p["delta_ce"] <= .005 + 1e-12
                                for p in pairs)
    return result


def decide(block, grade, live, parent):
    """One bounded repair or alternate pilot. Keep a passing complete prefix."""
    if block.mode == "control":
        return "control", pilot()
    if block.mode == "polish":
        return ("accept" if grade["passed"] and live < MATCH else "rollback"), block
    if block.mode == "refresh":
        return ("accept" if grade["passed"] and live < MATCH else "rollback"), regular(parent)
    if grade["passed"] and live < parent:
        fast = grade["min_top1"] >= .823 and grade["mean_ce"] <= .687
        return "accept", regular(live, fast=fast)
    if block.mode == "pilot":
        return "retry", pilot(1) if not block.attempt else Block("control", PILOT_STEPS)
    if block.mode == "prune" and live < parent and grade["guard"]:
        return "recover", Block("recover", 1000, attempt=block.attempt)
    if block.attempt:
        return "rollback", Block("refresh", 1000)
    return "rollback", regular(parent, attempt=1)


def retain(best, row):
    out = dict(best)
    if not row["passed"] or row["live_weights"] >= MATCH:
        return out
    keys = ["frontier"]
    if row["strict"]:
        keys.append("strict")
    if row["schedule"]["mode"] == "pilot":
        keys.append("pilot")
    for threshold in (.823, .835):
        if row["min_top1"] >= threshold:
            keys.append(f"{100*threshold:.2f}")

    def rank(r):
        return (-r["live_weights"], r["min_top1"], r["holdout"]["top1"], -r["mean_ce"])

    for key in keys:
        if key not in out or rank(row) > rank(out[key]):
            out[key] = row
    return out
