"""One late Stage 3 return is restricted to training gradients and the verified dose surplus."""

from types import SimpleNamespace as NS

import pytest
import torch

from sparsify.models.params import Prunable
from sparsify.pruning.cadence_repair import (
    accumulate_repair,
    complete_repair,
    verified_repair_count,
)
from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.defroster import Defroster
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner
from sparsify.train import checkpoint, hooks
from sparsify.train.averaging import RecoveryWeightAverage
from sparsify.train.recovery import RecoveryGate

START = 10000
STRICT = START + 1250
MISS = {"top1": .8343, "top5": .95, "loss": .649}


class Log:
    def __init__(self):
        self.rows = []

    def log(self, step, kind, **stats):
        self.rows.append({"step": step, "kind": kind, **stats})


def trial(*, minimum=69, name="blocks.3.8.proj.weight"):
    p = torch.nn.Parameter(torch.zeros(1, 10, 1, 1))
    halt = HaltWeights([p])
    halt.masks[0].fill_(True)
    collector = GradientsCollector([p], 0.)
    collector.steps = 69
    # Slots 0,1,2 are restarted by ordinary defrost, leaving 3...9 available.
    collector.grads[0].view(-1)[:3] = -1.
    cuts = [{"step": START + i * 102, "pos_n": 10, "neg_n": 0, "pos_sum": .01} for i in range(10)]
    returns = [{"step": cut["step"] + 69, "recent_cut_step": cut["step"], "restored": 3} for cut in cuts[:-1]]
    defroster = Defroster(.3, 11, history=returns)
    defroster.stage_recent_victims(cuts[-1]["step"], {0: (torch.arange(10), torch.arange(1., 11.))})
    train = NS(cadence_repair=True, bounded_minimum_net=minimum, collect_until_step=START + 987,
               deterministic_recovery_holdout_start=STRICT)
    average = RecoveryWeightAverage([p], 250, activation_step=START + 1000)
    state = NS(step=START + 987, prunables=[Prunable(name, p, "pw")], halt=halt, defroster=defroster,
               collector=collector, cfg=NS(train=train), pruner=NS(history=cuts), removed_since_defrost=10,
               recovery_average=average, optimizer=None, model=None, tracker={"best": None, "bad": 0})
    hooks.defrost_hook(Log(), recent_offset=69, start=START)(state)
    average.begin(START + 1000)
    for step in range(START + 1001, STRICT - 32 + 1):
        average.update(step)
    p.grad = torch.zeros_like(p)
    # The last eligible coordinate looks harmful on train and must remain masked.
    p.grad.view(-1)[3:9] = -1.
    p.grad.view(-1)[9] = 4.
    return state


def collect(state, start=STRICT - 32, stop=STRICT):
    for state.step in range(start, stop):
        accumulate_repair(state)
        state.recovery_average.update(state.step + 1)
    state.step = stop


def replay(rows, **kwargs):
    options = {"enabled": True, "start": START, "endpoint": START + 2000, "ledger_before": 70, "minimum_net": 69}
    return verified_repair_count(rows, **{**options, **kwargs})


def checkpoint_trial():
    state = trial()
    state.model = torch.nn.Module()
    state.model.register_parameter("weight", state.halt.params[0])
    state.pruner = SignedPruner(.05, history=state.pruner.history)
    state.optimizer = torch.optim.AdamW([{"params": state.halt.params, "name": "decay/block", "kind": "decay"}])
    state.scheduler = torch.optim.lr_scheduler.LambdaLR(state.optimizer, lambda _: 1.)
    state.device = torch.device("cpu")
    state.cfg.prune = NS(enabled=True, budget_pos=.05, budget_neg=0., noise_floor=1e-8, max_count=None)
    state.cfg.defrost = NS(enabled=True, ratio=.30, protect_ticks=11)
    state.cfg.collector = NS(beta=0.)
    state.cfg.optim = NS(lr=1.9e-6, weight_decay=.05, betas=(.9, .98), eps=1e-8, schedule="constant", warmup_steps=0)
    return state


def test_sparse_return_survives_reload_and_requires_three_new_holdouts(tmp_path, monkeypatch):
    live = checkpoint_trial()
    collect(live, stop=STRICT - 16)
    state = checkpoint_trial()
    checkpoint.load(state, checkpoint.save(live, tmp_path))
    state.recovery_average.begin(state.step)
    collect(state, start=STRICT - 16)
    logger = Log()
    monkeypatch.setattr(hooks, "evaluate_deterministic_holdout", lambda *args, **kwargs: MISS.copy())
    gate = RecoveryGate(min_steps=1750, max_steps=2250, max_loss=.69, min_top1=.835,
                        stop_infeasible=True, continue_feasible_window=True)
    evaluate = hooks.eval_hook(logger, {"holdout": list}, run_dir=tmp_path, recovery=gate,
                               start=START, every=250, deterministic_holdout_start=STRICT)
    evaluate(state)
    assert [r["kind"] for r in logger.rows] == ["holdout", "cadence_repair", "sparsity", "tracker"]
    assert replay(logger.rows) == 1
    assert state.halt.n_pruned() == 6
    assert state.halt.protect[0].flatten().tolist() == [11, 11, 11, 0, 0, 0, 0, 0, 11, 0]
    assert state.halt.params[0].flatten().tolist() == [.5, 1., 1.5, 0., 0., 0., 0., 0., 4.5, 0.]
    assert torch.equal(state.recovery_average.anchors[0], state.halt.params[0])
    assert state.tracker["cadence_repair"]["signed_benefit"] == 4.5
    assert "cadence_repair" not in state.defroster.state_dict()
    resumed = checkpoint_trial()
    checkpoint.load(resumed, checkpoint.save(state, tmp_path))
    resumed.recovery_average.begin(resumed.step)
    assert resumed.defroster.cadence_repair is None
    assert resumed.tracker == state.tracker
    assert torch.equal(resumed.recovery_average.anchors[0], state.recovery_average.anchors[0])
    assert torch.equal(resumed.halt.masks[0], state.halt.masks[0])
    assert torch.equal(resumed.halt.protect[0], state.halt.protect[0])
    with pytest.raises(ValueError, match="Invalid late return"):
        complete_repair(state, MISS, logger)
    later = {STRICT: MISS, **{STRICT + i * 250: {"loss": .64, "top1": .836} for i in (1, 2, 3)}}
    assert gate.decision(later, START, START + 1750, 250)["status"] == "continue"
    assert gate.decision(later, START, START + 2000, 250)["status"] == "passed"
    for overrides in ({"enabled": False}, {"endpoint": START + 1750}, {"minimum_net": 70}, {"ledger_before": 69}):
        with pytest.raises(ValueError, match="Invalid late return"):
            replay(logger.rows, **overrides)
    for change in ({"restored": 2}, {"signed_benefit": float("nan")}, {"gradient_steps": 1},
                   {"recent_cut_step": START}, {"protect_ticks": 8}):
        with pytest.raises(ValueError, match="Invalid late return"):
            replay([logger.rows[0], {**logger.rows[1], **change}])
    with pytest.raises(ValueError, match="Invalid late return"):
        replay([*logger.rows, logger.rows[1]])


@pytest.mark.parametrize("top1,ce", [(.835, .65), (.8339, .65), (.8349, .6901), (.8345, float("nan"))])
def test_no_return_outside_narrow_first_miss(top1, ce):
    state = trial()
    collect(state)
    log = Log()
    complete_repair(state, {"top1": top1, "loss": ce}, log)
    assert state.halt.n_pruned() == 7
    assert state.defroster.cadence_repair is None
    assert replay(log.rows) == 0


def test_late_repair_rejects_bad_scope_skips_and_live_victims():
    with pytest.raises(ValueError, match="Stage 3"):
        trial(name="blocks.2.0.proj.weight")
    state = trial()
    with pytest.raises(ValueError, match="incomplete"):
        collect(state, start=STRICT - 31)
    state = trial()
    collect(state)
    state.halt.masks[0].view(-1)[7] = False
    with pytest.raises(ValueError, match="masked zeros"):
        complete_repair(state, MISS, Log())
    assert state.halt.n_pruned() == 6
    assert trial(minimum=70).defroster.cadence_repair is None
    state = trial()
    state.defroster.clear_returned_updates()
    assert state.defroster.cadence_repair is None


def test_repair_never_spends_all_large_budget_or_uses_pre_holdout_trigger():
    rows = [{"kind": "holdout", "step": STRICT, "evaluator": "deterministic_eager", **MISS},
            {"kind": "cadence_repair", "step": STRICT, "recent_cut_step": START + 918, "gradient_steps": 32,
             "ledger_before": 337840, "minimum_net": 331084, "restored": 6689, "protect_ticks": 11,
             "signed_benefit": .001}]
    args = {"ledger_before": 337840, "minimum_net": 331084}
    assert replay(rows, **args) == 6689
    with pytest.raises(ValueError, match="Invalid late return"):
        replay(rows[::-1], **args)
    rows[-1]["restored"] += 1
    with pytest.raises(ValueError, match="Invalid late return"):
        replay(rows, **args)
