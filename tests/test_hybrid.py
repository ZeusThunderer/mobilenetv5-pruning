import copy
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sparsify.pruning import hybrid as edit
from sparsify.pruning.lamp import LampMask, calibrate, live_count
from sparsify.train.hybrid import (
    START,
    TARGET,
    Block,
    assess,
    decide,
    pilot,
    regular,
    retain,
)
from sparsify.train.lamp import FREEZE, MATCH, TOTAL
from sparsify.train.lamp_checkpoint import export_model, read, record


@pytest.fixture
def job(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    worker = importlib.import_module("pruning_hybrid")
    monkeypatch.setattr(worker, "ROOT", tmp_path / "hybrid_c450")
    monkeypatch.setattr(worker, "MODELS", tmp_path / "models")
    monkeypatch.setattr(worker, "SNAPS", tmp_path / "snapshots")
    worker.ROOT.mkdir()
    worker.SNAPS.mkdir()
    record(worker.ROOT / "baseline.json", {"step": START, "live_weights": MATCH})
    return worker


def observations(live, *, top1=.823, loss=.686, offset=0):
    return [{"n": 10000, "step": START + i + offset, "train_step": START + i,
             "evaluator": "deterministic_eager", "live_weights": live, "top1": top1,
             "loss": loss, "micro": 64, "eager": False, "forward_path": "audited"}
            for i in (500, 750, 1000)]


def test_pilot_replays_same_training_window_and_limits_each_pair(job):
    control = Block("control", 1000)
    ref = observations(MATCH)
    live = MATCH - 150_000
    cursor = {"step": START + 1000, "offset": 1000, "control_start": START, "control": ref, "slot": 1}
    for block in (pilot(), pilot(1)):
        job.switch(cursor, block)
        assert cursor["data_start"] == START and cursor["control"] == ref and "slot" not in cursor
        assert all(block.lr(i) == control.lr(i) and block.evaluate(i) == control.evaluate(i)
                   for i in range(1, 1001))
    w = observations(live, top1=.818, loss=.691, offset=1000)
    r = assess(w, live, ref)
    assert r["passed"] and not r["strict"] and len(r["pairs"]) == 3
    for field, value in (("loss", .6911), ("top1", .8179)):
        bad = copy.deepcopy(w)
        bad[1][field] = value
        assert not assess(bad, live, ref)["passed"]
    for field, value in (("train_step", 0), ("micro", 32), ("forward_path", "other"), ("eager", True)):
        bad = copy.deepcopy(w)
        bad[1][field] = value
        with pytest.raises(ValueError, match="Unmatched"):
            assess(bad, live, ref)
    job.switch(cursor, regular(live))
    assert "control" not in cursor and cursor["data_start"] == cursor["step"]


def test_top1_guard_strict_retention_and_fixed_mask_spacing():
    live = MATCH - 150_000
    best = {}
    for i, (loss, top1, passed, strict) in enumerate((
        (.690, .835, True, True), (.695, .823, True, False), (.720, .813, True, False),
        (.720001, .830, False, False), (.684, .8129, False, False),
    )):
        w = observations(live - i, loss=loss, top1=top1)
        grade = assess(w, live - i)
        assert (grade["passed"], grade["strict"]) == (passed, strict)
        best = retain(best, {**grade, "live_weights": live - i, "holdout": w[-1],
                             "schedule": (regular(live) if i else pilot()).as_dict()})
    assert best["frontier"]["live_weights"] == live - 2
    assert best["82.30"]["live_weights"] == live - 1
    assert best["strict"] == best["83.50"] == best["pilot"]
    for field, value in (("step", 0), ("n", 9999), ("live_weights", MATCH), ("loss", float("nan"))):
        bad = observations(live)
        bad[1][field] = value
        with pytest.raises(ValueError):
            assess(bad, live)


def test_dose_reset_after_misses_no_accepted_noop_and_full_recovery():
    fail = {"passed": False, "guard": True}
    good = {"passed": True, "min_top1": .822, "mean_ce": .687, "guard": True}
    normal = regular(MATCH)
    assert decide(pilot(), fail, MATCH - 150000, MATCH) == ("retry", pilot(1))
    assert decide(pilot(1), good, MATCH, MATCH) == ("retry", Block("control", 1000))
    assert decide(pilot(), good, MATCH - 75000, MATCH) == ("accept", normal)
    assert normal.count == 125000 and normal.cuts == 4
    action, recovery = decide(normal, fail, MATCH - 500000, MATCH)
    assert action == "recover" and recovery.mode == "recover" and recovery.cuts == 0
    assert decide(normal, dict(fail, guard=False), MATCH - 500000, MATCH)[0] == "rollback"
    _, retry = decide(recovery, fail, MATCH - 500000, MATCH)
    assert retry == regular(MATCH, attempt=1)
    assert decide(retry, good, MATCH - 75000, MATCH) == ("accept", normal)
    _, refresh = decide(retry, fail, MATCH, MATCH)
    assert refresh.mode == "refresh"
    assert decide(refresh, fail, MATCH, MATCH) == ("rollback", normal)
    action, fast = decide(normal, dict(good, min_top1=.823), MATCH - 500000, MATCH)
    assert action == "accept" and fast.count == 150000 and fast.cuts == 6


@pytest.mark.parametrize("agent", [{}, {"fast": True}, {"attempt": 1}])
def test_scheduled_doses_and_last_uneven_block(agent):
    live = MATCH
    for _ in range(700):
        block = regular(live, **agent)
        if block.mode == "polish":
            break
        assert block.count >= 75000
        assert sum(block.evaluate(i) for i in range(1, block.steps + 1)) == 3
        assert block.steps - block.ramp >= 750
        live -= block.count * block.cuts
    assert live <= TARGET and TARGET - live < 6
    for left in (75000, 90000, 375001, 585000):
        assert regular(TARGET + left, **agent).count >= 75000


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(*(nn.Conv2d(8, 8, 1, bias=False) for _ in range(4)))
        self.msfa = nn.Conv2d(8, 8, 1, bias=False)
        self.classifier = nn.Linear(8, 3)

    def forward(self, x):
        return self.classifier(self.msfa(self.blocks(x)).mean((2, 3)))


def test_temporary_train_ablation_restores_all_parameters_on_success_and_error(monkeypatch):
    net = Tiny().eval()
    x, y = torch.rand(12, 8, 2, 2), torch.arange(12) % 3
    scales = calibrate(net, [(x, y)], gradients=False)
    before = copy.deepcopy(net.state_dict())
    r = edit.group_probe(net, x, y, scales, count=4)
    assert r["count"] == 4 and r["n"] == 12 and all(k in r for k in ("pw", "msfa", "classifier"))
    assert all(torch.equal(value, net.state_dict()[k]) for k, value in before.items())
    old = net.forward

    def abort_after_zero(inputs):
        if any((v == 0).any() for v in net.parameters()):
            raise RuntimeError("interrupted")
        return old(inputs)

    monkeypatch.setattr(net, "forward", abort_after_zero)
    with pytest.raises(RuntimeError, match="interrupted"):
        edit.group_probe(net, x, y, scales, count=4)
    assert all(torch.equal(value, net.state_dict()[k]) for k, value in before.items())


def test_complete_fresh_signed_window_no_partial_edits_and_layer_caps(monkeypatch):
    monkeypatch.setattr(edit, "MIN_CUT", 10)
    net = nn.Module()
    net.blocks = nn.ModuleList([nn.Identity(), nn.Identity()] +
                               [nn.Sequential(*(nn.Conv2d(8, 12, 1, bias=False) for _ in range(12)))
                                for _ in range(2)])
    net.classifier = nn.Linear(8, 3)
    mask = LampMask(net)
    window = edit.SignedWindow(mask)
    assert len(window.items) == 24
    state, scales = {}, {}
    for it in window.items:
        it.param.data.fill_(.25)
        it.param.grad = torch.full_like(it.param, -1e-6)
        it.param.grad[:, :3] *= -1
        state[it.param] = {"step": torch.tensor(75.), "exp_avg_sq": torch.full_like(it.param, 1e-8)}
        scales[it.name] = (torch.ones(8), torch.ones(12))
    optimizer = SimpleNamespace(state=state)
    with pytest.raises(ValueError, match="full fresh"):
        window.select(mask, optimizer, scales, 10)
    for _ in range(edit.GATHER):
        window()
    with pytest.raises(ValueError, match="Unconsumed"):
        window()
    result = window.select(mask, optimizer, scales, 10)
    assert result["groups"] == {"pw": 10} and result["stage2"] <= 2 and 0 < result["signed_sum"] <= .05
    assert len(mask.pending) == 10
    for name, ids in mask.pending.items():
        assert name.startswith(("blocks.2", "blocks.3")) and len(ids) == 1 and int(ids[0]) % 8 in (1, 2)
    old = mask.live
    avg = copy.deepcopy(net)
    for i in range(50, 0, -1):
        mask.fade(i, dict(avg.named_parameters()))
        assert mask.live == old - (10 if i == 1 else 0)
    assert live_count(LampMask(avg).items) == mask.live
    for it in window.items:
        it.param.grad.fill_(-1e-6)
    for _ in range(edit.GATHER):
        window()
    assert window.select(mask, optimizer, scales, 10) == {"pool": 0, "requested": 10}
    assert not mask.pending and mask.live == old - 10


def test_saved_pending_coordinates_and_partial_gather_protection(job):
    block = pilot()
    mask = SimpleNamespace(total=TOTAL, live=MATCH, pending={"x": range(block.count)})
    cursor = {"best": {}, "closed": False, "offset": 75, "cuts": [{"requested": block.count}]}
    job.check_resume(cursor, mask, block)
    with pytest.raises(ValueError, match="Partial"):
        job.check_resume(dict(cursor, offset=74), mask, block)
    with pytest.raises(ValueError, match="disagree"):
        job.check_resume(dict(cursor, cuts=[]), mask, block)
    mask.pending = {}
    mask.live -= block.count
    job.check_resume(dict(cursor, offset=125), mask, block)
    job.check_resume(dict(cursor, offset=200, closed=True), mask, block)
    job.check_resume(dict(cursor, offset=1), mask, Block("recover", 1000))


def test_inactive_slots_and_freeze_replay_hybrid_qualification(job, tmp_path, monkeypatch):
    lf = importlib.import_module("lamp_freeze")
    monkeypatch.setattr(lf, "ROOT", tmp_path / "lamp_kd_v2")
    signed = {"as_of": FREEZE, "cycle": 450, "step": START, "live_weights": MATCH, "checkpoint": "signed",
              "compression": TOTAL / MATCH, "holdout": {"top1": .8231}}
    monkeypatch.setattr(lf, "campaign_status", lambda *args: signed)
    empty = {"experiment": lf.EXPERIMENT, "best": {}}
    assert lf.build(tmp_path, empty, FREEZE)["method"] == "signed"
    ref = observations(MATCH)
    live = MATCH - 150000
    w = observations(live, offset=1000)
    trial = {"experiment": job.EXPERIMENT, "step": START + 2000, "live_weights": live,
             "compression": TOTAL / live, "window": w, "holdout": w[-1], "control": ref,
             "parent_step": START, "parent_live": MATCH,
             "cuts": [{"requested": 75000, "signed_sum": .02}] * 2, "schedule": pilot().as_dict(),
             **assess(w, live, ref)}
    model = Tiny()
    row = export_model(job.MODELS, model, trial, slot=0)
    row["accepted_at"] = FREEZE - 4
    cursor = {"experiment": job.EXPERIMENT, "best": retain({}, row)}
    job.save_cursor(cursor)
    assert lf.build(tmp_path, empty, FREEZE)["method"] == "hybrid_strict"
    assert job.free_slot(cursor["best"]) == 1
    live -= 500000
    w = observations(live, offset=2500, loss=.702)
    second = {**trial, "step": START + 3500, "parent_step": row["step"], "parent_live": row["live_weights"],
              "window": w, "holdout": w[-1], "compression": TOTAL / live, "live_weights": live,
              "cuts": [{"requested": 125000, "signed_sum": .01}] * 4, "schedule": regular(live).as_dict(),
              **assess(w, live)}
    del second["control"], second["pairs"]
    best = export_model(job.MODELS, model, second, slot=1)
    best["accepted_at"] = FREEZE - 2
    cursor["best"] = retain(cursor["best"], best)
    job.save_cursor(cursor)
    assert read(job.ROOT / "strict.json") == row and read(job.ROOT / "accepted.json") == best
    assert job.free_slot(cursor["best"]) == 2
    cutoff = lf.build(tmp_path, empty, FREEZE)
    assert cutoff["method"] == "hybrid_top1" and cutoff["live_weights"] == live
    tampered = copy.deepcopy(cutoff)
    tampered["hybrid"]["pilot"]["control"][0]["top1"] += .01
    with pytest.raises(ValueError, match="identity"):
        lf.verify_freeze(tampered)
    (Path(row["checkpoint"]) / "model.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="weights"):
        lf.verify_freeze(cutoff)


def test_worker_stops_at_selection_and_can_resume_halfway_through_fade(job, monkeypatch):
    net = nn.Sequential(nn.Linear(400, 400, bias=False))
    net[0].weight.data.fill_(.25)
    average = copy.deepcopy(net)
    opt = torch.optim.AdamW(net.parameters(), fused=False)
    mask = LampMask(net)
    monkeypatch.setattr(job, "TOTAL", mask.total)
    record(job.ROOT / "baseline.json", {"step": START, "live_weights": mask.live})
    block = pilot()
    cursor = {"stage": block.as_dict(), "offset": 0, "data_start": START, "step": START + 1000,
              "closed": False, "cuts": [], "best": {}, "window": [], "experiment": job.EXPERIMENT,
              "runtime": {"micro": 64, "eager": False}}
    updates, selected, stop = [], [], []
    monkeypatch.setattr(job, "training_batches", lambda start, workers: iter(range(start, start + 1000)))
    monkeypatch.setattr(job, "activation_scales", lambda *args: {})
    monkeypatch.setattr(job, "headroom", lambda *args: None)
    monkeypatch.setattr(job, "seed_step", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(job, "FREEZE", float("inf"))

    class Window:
        def __init__(self, m):
            self.n = 0

        def __call__(self):
            self.n += 1

        def select(self, m, optimizer, scales, count, conservative):
            assert self.n == edit.GATHER and not selected
            selected.append(count)
            m.pending = {"0.weight": torch.arange(count)}
            return {"requested": count, "signed_sum": .03}

    def update(forward, teacher, model, m, optimizer, batch, lr, alpha, micro, collect):
        assert not alpha and teacher is None and micro == 64
        updates.append(batch)
        if len(updates) in (20, 98, 125):
            stop.append(True)
        if collect:
            collect()
        model[0].weight.grad = torch.zeros_like(model[0].weight)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        m.project()
        return torch.zeros(3)

    monkeypatch.setattr(job, "SignedWindow", Window)
    monkeypatch.setattr(job, "train_update", update)
    for offset in (75, 98, 125):
        assert not job.train_block(cursor, block, net, average, opt, mask, net, None, False, stop)
        stop.clear()
        cursor = read(job.ROOT / "cursor.json")
        assert cursor["offset"] == offset and cursor["step"] == START + 1000 + offset
        net[0].weight.data.zero_()
        average[0].weight.data.zero_()
        opt.state.clear()
        mask = job.restore(job.SNAPS, cursor, net, average, opt)
        job.check_resume(cursor, mask, block)
        assert bool(mask.pending) == (offset < 125)
    assert selected == [75000] and mask.live == 85000 and LampMask(average).live == 85000
    assert updates == list(range(START, START + 125))
