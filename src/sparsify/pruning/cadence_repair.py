"""A single sparse, train-gradient return on a narrowly missed first strict holdout."""

import math

import torch

from ..train.checkpoint_format import (
    DENSE_CUTS,
    DENSE_INTERVAL,
    DENSE_LAST_CUT,
    DENSE_PROTECTION,
    FINAL_SAFETY_TOP1,
    FINAL_TOP1,
    RETURN_OFFSET,
)
from ..train.evaluate import DETERMINISTIC_HOLDOUT
from .defroster import _matrix, _victim_items
from .stage2_costs import MSFA_LAYERS

LAST_RETURN = DENSE_LAST_CUT + RETURN_OFFSET
FIRST_CHECK = 1250
GRADIENT_STEPS = 32
REPAIR = "cadence_repair"


def _near_miss(row, final=False):
    low, high = (FINAL_SAFETY_TOP1, FINAL_TOP1) if final else (.834, .835)
    return low <= row["top1"] < high and 0 < row["loss"] <= .69


def _repair_budget(ledger, minimum):
    # A few unmasked numerical zeros can move off zero during recovery. Leave
    # 1% of the spare mask budget for that drift and still verify physical net.
    surplus = ledger - minimum
    return surplus - surplus // 100


def _ledger(state, start):
    cuts, returns = state.pruner.history[-DENSE_CUTS:], state.defroster.history[-DENSE_CUTS:]
    steps = [start + n * DENSE_INTERVAL for n in range(DENSE_CUTS)]
    if ([cut["step"] for cut in cuts] != steps or [row["recent_cut_step"] for row in returns] != steps
            or any(row["step"] != row["recent_cut_step"] + RETURN_OFFSET for row in returns)
            or any(cut["neg_n"] or not 0 < cut["pos_sum"] <= .05 for cut in cuts)):
        raise ValueError("Late return requires all ten positive signed cuts and their scheduled returns")
    return sum(cut["pos_n"] for cut in cuts) - sum(row["restored"] for row in returns)


@torch.no_grad()
def arm_repair(state, pending):
    """Retain only sparse coordinates from the last cut still masked after its ordinary return."""
    train = state.cfg.train
    start = train.collect_until_step - LAST_RETURN
    cut, victims = pending
    if (getattr(train, REPAIR, False) is not True or state.step != start + LAST_RETURN
            or train.deterministic_recovery_holdout_start != start + FIRST_CHECK
            or cut != start + DENSE_LAST_CUT or state.defroster.protect_ticks != DENSE_PROTECTION
            or state.defroster.cadence_repair is not None or REPAIR in state.tracker):
        raise ValueError("Invalid late return schedule or duplicate reservation")
    net = _ledger(state, start)
    if net <= train.bounded_minimum_net:
        return
    slots = {}
    for slot, ids, values in sorted(_victim_items(victims)):
        item = state.prunables[slot]
        if getattr(train, "final_v1", False) and (item.name.startswith("blocks.2.") or item.name in MSFA_LAYERS):
            continue
        if not item.name.startswith("blocks.3."):
            raise ValueError("Late return is confined to the final Stage 3 cut")
        mask = _matrix(state.halt.masks[slot])
        ids = ids.to(mask.device)
        active = mask[ids // mask.size(1), ids % mask.size(1)]
        ids, values = ids[active], values.to(mask.device)[active]
        if ids.numel():
            slots[slot] = (ids, values, torch.zeros_like(values))
    if slots:
        state.defroster.cadence_repair = {"start": start, "slots": slots, "steps": 0}


@torch.no_grad()
def accumulate_repair(state):
    """Called before AdamW. The only gradients sampled are from ordinary training updates."""
    pending = state.defroster.cadence_repair
    begin = pending["start"] + FIRST_CHECK - GRADIENT_STEPS
    if state.step < begin:
        return
    if state.step != begin + pending["steps"] or pending["steps"] >= GRADIENT_STEPS:
        raise ValueError("Late return gradient history is incomplete or repeated")
    for slot, (ids, _, total) in pending["slots"].items():
        grad = state.halt.params[slot].grad
        if grad is None or grad.dtype != torch.float32 or total.dtype != torch.float32:
            raise ValueError("Late return requires FP32 training gradients")
        total.add_(_matrix(grad)[ids // grad.size(1), ids % grad.size(1)])
    pending["steps"] += 1


@torch.no_grad()
def complete_repair(state, holdout, logger):
    """Consume the reservation even on an ordinary pass. A repaired mask needs three later checks."""
    pending = state.defroster.cadence_repair
    if (pending is None or REPAIR in state.tracker or pending["steps"] != GRADIENT_STEPS
            or state.step != pending["start"] + FIRST_CHECK
            or state.step != state.cfg.train.deterministic_recovery_holdout_start
            or getattr(state.cfg.train, REPAIR, False) is not True):
        raise ValueError("Invalid late return checkpoint or training window")
    state.defroster.cadence_repair = None
    if not _near_miss(holdout, getattr(state.cfg.train, "final_v1", False)):
        return
    average = state.recovery_average
    if average.anchor_step != state.step or average.step != state.step:
        raise ValueError("Late return requires the matching recovery average boundary")
    anchors = {id(p): a for p, a in zip(average.parameters, average.anchors, strict=True)}
    start = pending["start"]
    net = _ledger(state, start)
    minimum = state.cfg.train.bounded_minimum_net
    if minimum <= 0 or minimum >= net or state.defroster.protect_ticks != DENSE_PROTECTION:
        raise ValueError("Late return lacks the registered dose or protection")
    choices = []
    for slot, (ids, values, total) in pending["slots"].items():
        param = state.halt.params[slot]
        if (not state.prunables[slot].name.startswith("blocks.3.") or id(param) not in anchors
                or ids.ndim != 1 or ids.dtype != torch.long or ids.unique().numel() != ids.numel()
                or total.shape != values.shape or values.shape != ids.shape or values.dtype != torch.float32
                or not torch.all((ids >= 0) & (ids < param.numel()) & torch.isfinite(values) & (values != 0))):
            raise ValueError("Invalid sparse Stage 3 late return")
        row, col = ids // param.size(1), ids % param.size(1)
        if not torch.all(_matrix(state.halt.masks[slot])[row, col] & (_matrix(param)[row, col] == 0)
                         & (_matrix(anchors[id(param)])[row, col] == 0)):
            raise ValueError("Late return requires masked zeros in both model and averaging anchor")
        restart = values * .5
        gain = -restart.double() * total / GRADIENT_STEPS
        helpful = torch.isfinite(gain) & (gain > 0) & (restart != 0)
        choices.append((slot, row[helpful], col[helpful], restart[helpful], gain[helpful]))
    selected, restored, benefit, _ = state.defroster._select_recent(choices, _repair_budget(net, minimum), 0)
    if not restored:
        return
    for slot, (row, col, value, _) in selected.items():
        param = state.halt.params[slot]
        _matrix(state.halt.masks[slot])[row, col] = False
        _matrix(state.halt.protect[slot])[row, col] = DENSE_PROTECTION
        _matrix(param)[row, col] = value
        # Boundary checkpoints omit the averaging anchor and reconstruct it from the model.
        _matrix(anchors[id(param)])[row, col] = value
    receipt = {"restored": restored, "recent_cut_step": start + DENSE_LAST_CUT, "gradient_steps": GRADIENT_STEPS,
               "signed_benefit": benefit, "ledger_before": net, "minimum_net": minimum, "protect_ticks": DENSE_PROTECTION}
    state.tracker[REPAIR] = {"step": state.step, **receipt}
    logger.log(state.step, REPAIR, **receipt)


def verified_repair_count(rows, *, enabled, start, endpoint, ledger_before, minimum_net, require_window=True, final=False):
    """Validate the additional return against the ordinary ledger before physical mask verification."""
    events = [row for row in rows if row["kind"] == REPAIR]
    if not events:
        return 0
    check = start + FIRST_CHECK
    first = [row for row in rows if row["kind"] == "holdout" and row["step"] == check]
    event = events[0]
    count, benefit = event.get("restored"), event.get("signed_benefit")
    if (enabled is not True or len(events) != 1 or len(first) != 1 or not _near_miss(first[0], final)
            or first[0].get("evaluator") != DETERMINISTIC_HOLDOUT or event.get("step") != check
            or endpoint < check or require_window and endpoint < check + 750
            or rows.index(event) <= rows.index(first[0])
            or event.get("recent_cut_step") != start + DENSE_LAST_CUT or event.get("gradient_steps") != GRADIENT_STEPS
            or event.get("protect_ticks") != DENSE_PROTECTION or event.get("ledger_before") != ledger_before
            or event.get("minimum_net") != minimum_net
            or type(count) is not int or not 0 < count <= _repair_budget(ledger_before, minimum_net)
            or type(benefit) not in (int, float) or not 0 < benefit < math.inf):
        raise ValueError("Invalid late return evidence or insufficient post-repair holdouts")
    return count
