"""C450 hybrid schedule, paired qualification and independent strict retention."""
from dataclasses import asdict, dataclass
from math import cos, isfinite, pi

from ..pruning.hybrid import MIN_CUT, PERIOD
from .lamp import MATCH, TOTAL, qualify

START = 1_224_750
CE_GUARD = .720
TOP1_FLOOR = .813
TARGET = TOTAL // 20
PILOT_STEPS = 1000
TRAJECTORY_STEPS = 5_000
BASE_SHA = "42c51cde2273e7641581940c8ccf052e4f2e4cd4307fe12c4b0279d67ace03f0"


def ce_only(grade):
    """Only complete, unpaired windows can enter the provisional lane."""
    return (grade.get("observations") == 3 and "pairs" not in grade and not grade.get("reason")
            and not grade["passed"] and grade["min_top1"] >= TOP1_FLOOR
            and CE_GUARD < grade["max_ce"] < float("inf"))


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
                or self.mode == "pilot" and self.steps != PILOT_STEPS
                or self.mode == "control" and self.steps not in (PILOT_STEPS, TRAJECTORY_STEPS)):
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


def assess(window, live, control=None, *, control_live=MATCH):
    """Always report strict CE eligibility separately from the top-1 experiment."""
    strict = qualify(window, live)
    minimum, mean = strict["min_top1"], strict["mean_ce"]
    guard = all(isfinite(row["loss"]) and row["loss"] <= CE_GUARD for row in window)
    result = {"min_top1": minimum, "mean_ce": mean, "strict": strict["passed"], "guard": guard,
                  "passed": minimum >= TOP1_FLOOR and guard}
    if control is not None:
        qualify(control, control_live)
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
    if row.get("policy") == POLICY:
        # A three-reading refresh can improve CE while losing a handful
        # of correct answers. Preserve the top-1 winner for the freeze.
        out.pop("working", None)
        if row["schedule"]["mode"] in ("refresh", "control"):
            front = out["frontier"]
            candidates = [row, best["frontier"]]
            if "working" in best:
                candidates.append(best["working"])

            def worst(r):
                return max(obs["loss"] for obs in r["window"])

            better = [r for r in candidates if r["live_weights"] == front["live_weights"]
                      and r["min_top1"] >= max(.813, front["min_top1"] - .001 - 1e-12)
                      and r["mean_ce"] < front["mean_ce"] and worst(r) < worst(front)
                      and r["holdout"]["loss"] < front["holdout"]["loss"]]
            if better:
                out["working"] = min(better, key=lambda r: (worst(r), r["mean_ce"]))
                # Always leave one of the six slots free for atomic publication.
                if len({r["step"] for r in out.values()}) > 5:
                    out.pop("working")
    return out


# This is a continuation of the paired experiment. The original Block and
# decide() stay readable for the paired opening and pre-upgrade receipts.
POLICY = "compensated_v2"
EXECUTION = "bounded_replay_1"
LEVELS = (1, 2, 3, 4, 6, 8)
REPAIR_CE = .725
REPAIR_TOP1 = .809
RECOVERY_STEPS = 1_000
RECOVERY_LR_CAP = 1.9e-6


@dataclass
class Controller:
    """Persist the earned dose across retries, parent refreshes and worker restarts."""

    level: int = 1
    wins: int = 0
    misses: int = 0
    policy: str = POLICY

    def __post_init__(self):
        if self.policy != POLICY or not 0 <= self.level < len(LEVELS) or min(self.wins, self.misses) < 0:
            raise ValueError("Invalid hybrid controller")

    def as_dict(self):
        return asdict(self)

    def cut(self, live):
        left = live - TARGET
        if left <= 0:
            return Block("polish", 2000)
        cuts = min(LEVELS[self.level], (left + MIN_CUT - 1) // MIN_CUT)
        ramp = ((cuts * PERIOD + 249) // 250) * 250
        return Block("prune", ramp + 750, MIN_CUT, cuts, 1)

    def next(self, block, grade, live, parent):
        if block.mode == "polish":
            return ("accept" if grade["passed"] else "rollback"), block
        if block.mode == "refresh":
            # Never grant a larger dose for a no-cut trajectory.
            self.wins = 0
            return ("accept" if grade["passed"] else "rollback"), self.cut(parent)
        if block.mode not in ("prune", "recover"):
            raise ValueError("Missing pilot qualification")
        if grade["passed"] and live < parent:
            self.misses = 0
            # One recovery or a short prefix cannot establish higher capacity.
            room = (grade["min_top1"] >= .816 and grade["mean_ce"] <= .714
                    and grade["max_ce"] <= .716)
            if self.level == 0:
                room = grade["min_top1"] >= .815 and grade["max_ce"] <= .717
            full = block.mode == "prune" and parent - live == LEVELS[self.level] * MIN_CUT
            self.wins = self.wins + 1 if room and full else 0
            if self.wins >= 2:
                self.level = min(self.level + 1, len(LEVELS) - 1)
                self.wins = 0
            elif not room:
                self.level = min(self.level, 1)
            if block.mode == "recover":
                self.level = max(0, self.level - 1)
            return "accept", self.cut(live)
        self.wins = 0
        if (block.mode == "prune" and not self.misses and live < parent and grade["max_ce"] <= REPAIR_CE
                and grade["min_top1"] >= REPAIR_TOP1):
            return "recover", Block("recover", RECOVERY_STEPS)
        self.level = max(0, self.level - 1)
        self.misses += 1
        # Rotate fresh training data. A failed minimum dose earns recovery
        # time on the actual confirmed parent, never a jump to a large cut.
        if self.misses >= 2:
            self.misses = 0
            return "rollback", Block("refresh", 1500)
        return "rollback", self.cut(parent)


def continued_lr(block, offset, recovery_lr=None):
    """Allow the survivors to move after the mask settles, then cool down for evaluation."""
    if recovery_lr is not None:
        if block.mode != "recover" or not 0 < recovery_lr <= RECOVERY_LR_CAP:
            raise ValueError("Invalid inherited recovery learning rate")
        return recovery_lr * (.08 + .92 * (1 + cos(pi * offset / block.steps)) / 2)
    if block.mode == "polish":
        return block.lr(offset)
    if offset <= block.ramp:
        return block.lr(offset)
    local = offset - block.ramp
    length = block.steps - block.ramp
    peak = 4.5e-6 if not block.ramp else 3.2e-6
    initial = block.lr(block.ramp) if block.ramp else .2 * peak
    if local <= 100:
        return initial + (peak - initial) * local / 100
    return peak * (.08 + .92 * (1 + cos(pi * (local - 100) / (length - 100))) / 2)


def continued_grade(window, live):
    """A single breach invalidates a window. Only a full valid window can pass."""
    if len(window) == 3:
        grade = assess(window, live)
    elif 1 <= len(window) < 3 and any(r["top1"] < .813 or r["loss"] > CE_GUARD for r in window):
        if any(r["n"] != 10_000 or r["live_weights"] != live or r["evaluator"] != "deterministic_eager"
               or not 0 <= r["top1"] <= 1 or not 0 < r["loss"] < float("inf") for r in window):
            raise ValueError("Invalid early reading")
        grade = {"passed": False, "strict": False, "guard": all(r["loss"] <= CE_GUARD for r in window),
                 "min_top1": min(r["top1"] for r in window), "mean_ce": sum(r["loss"] for r in window) / len(window)}
    else:
        raise ValueError("A passing window requires three readings")
    return {**grade, "max_ce": max(r["loss"] for r in window), "observations": len(window)}
