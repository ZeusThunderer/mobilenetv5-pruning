import copy
import importlib
from pathlib import Path

import pytest
import torch

from sparsify.pruning.hybrid import MIN_CUT, ROW_FLOOR, protected_candidates
from sparsify.train import trajectory as t
from sparsify.train.hybrid import START, TARGET, Block, Controller
from sparsify.train.lamp import FREEZE, MATCH
from sparsify.train.lamp_checkpoint import read, record


def test_row_limits_survive_the_second_fade_and_reserve_real_columns():
    mask = torch.ones(8, 193, dtype=torch.bool)
    mask[0, 16:] = False
    mask[1, 60:] = False
    mask[2:, 42] = False
    mask[2, 128:192] = False
    mask[2, 128] = True
    mask[3:, 44] = False
    mask[:2, 44] = False
    weights = torch.arange(mask.numel()).reshape(mask.shape).float() + 1
    energy = weights.float() * mask
    cost = energy.clone()
    cost[:, [44, 128, 192]] = -1
    start = mask.sum(1)
    original_columns = mask.any(0)
    for i in (1, 2):
        change, coverage = protected_candidates(cost, energy, mask, mask, start, i)
        assert not change[0].any()
        assert not change[2, 44] and not change[2, 128] and not change[:, 192].any()
        assert coverage.tolist() == sorted(coverage.tolist(), reverse=True)
        assert coverage[-1] == change.sum()
        mask &= ~change
        assert torch.equal(original_columns, mask.any(0))
        assert torch.all(start - mask.sum(1) <= start * i // 100)
    assert start[1] - mask[1].sum() == 1
    assert start[3] - mask[3].sum() == 3


def test_target_crosses_last_fraction_without_undersized_cuts():
    for left in (1, 32743, 75000, 75001):
        for block in (Controller(level=3).cut(TARGET + left), t.protected_block(TARGET + left, 4)):
            assert block.count == MIN_CUT and left <= block.count * block.cuts < left + MIN_CUT
    assert t.protected_block(TARGET, 2).mode == "polish"


def window(n, shift=0, ce=.717, top1=.816):
    return [{"n": 10000, "step": START + i + shift, "train_step": START + i,
             "evaluator": "deterministic_eager", "live_weights": n, "top1": top1,
             "loss": ce, "micro": 64, "eager": False, "forward_path": "audited"}
            for i in t.RECIPE["checks"]]


def test_real_parent_density_and_paired_limits_are_both_required():
    live = MATCH - 3_950_000
    w = window(live - 150000, t.STEPS)
    ref = window(live)
    assert t.grade(w, live - 150000, live, ref)["passed"]
    for field, value in (("loss", .710), ("top1", .822)):
        control = copy.deepcopy(ref)
        control[2][field] = value
        assert not t.grade(w, live - 150000, live, control)["passed"]
    with pytest.raises(ValueError):
        t.grade(w, live - 150000, MATCH, ref)
    w[0]["loss"] = .7201
    assert not t.grade(w, live - 150000, live, ref)["passed"]


def test_bounded_rotation_and_no_unpaired_repair_of_a_paired_failure():
    state = t.new_state(0, {})
    state.update(reference=["measured"], control_passed=True)
    bad = {"passed": False, "max_ce": .7215, "min_top1": .814}
    ok = {"passed": True, "max_ce": .718, "min_top1": .816}
    action, retry = t.plan(state, t.protected_block(MATCH, 2), bad, MATCH - 150000, MATCH, 4000)
    assert action == "rollback" and retry.cuts == 1 and state["allocation"] == 1
    state.pop("reference")
    action, refresh = t.plan(state, retry, bad, MATCH - MIN_CUT, MATCH, 6100)
    assert action == "rollback" and refresh.mode == "refresh" and state["allocation"] == 2
    action, retry = t.plan(state, refresh, bad, MATCH, MATCH, 8200)
    assert action == "rollback" and retry.mode == "prune"
    action, fixed = t.plan(state, retry, bad, MATCH - MIN_CUT, MATCH, 10400)
    assert action == "recover" and fixed.cuts == 0
    action, upcoming = t.plan(state, fixed, ok, MATCH - MIN_CUT, MATCH, 11500)
    assert action == "accept" and upcoming.cuts == 1 and state["net"] == MIN_CUT
    assert t.plan(state, upcoming, bad, MATCH - MIN_CUT, MATCH, 19000)[1].mode == "refresh"
    assert t.plan(state, upcoming, ok, MATCH - MIN_CUT, MATCH, FREEZE - 1)[1].mode == "polish"


@pytest.fixture
def job(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    worker = importlib.import_module("pruning_hybrid")
    for key in ("ROOT", "MODELS", "SNAPS"):
        path = tmp_path / key
        path.mkdir()
        monkeypatch.setattr(worker, key, path)
    monkeypatch.setattr(worker, "headroom", lambda *args: None)
    monkeypatch.setattr(worker, "FREEZE", float("inf"))
    monkeypatch.setattr(worker, "POLISH_AT", float("inf"))
    monkeypatch.setattr(t, "POLISH_AT", float("inf"))
    return worker


def test_full_pair_replays_source_and_freeze_rechecks_crop_witnesses(job, monkeypatch):
    net = torch.nn.Sequential(torch.nn.Linear(8, 4))
    source = {"step": START, "live_weights": MATCH - 3_950_000,
              "min_top1": .814, "mean_ce": .719, "holdout": {"loss": .719, "top1": .814},
              "window": window(MATCH - 3_950_000, ce=.719), "checkpoint": str(job.MODELS / "slot_0")}
    source = job.export_model(job.MODELS, net, source, slot=0)
    runtime = {"micro": 64, "eager": False}
    cursor = {"experiment": job.EXPERIMENT, "best": {"frontier": source}, "step": START, "offset": 0,
              "stage": Block("refresh", 1500).as_dict(), "cuts": [], "window": [], "runtime": runtime,
              "controller": {}, "policy_sha256": job.POLICY_SHA}
    job.enable_trajectory(cursor, runtime)
    assert cursor["stage"]["mode"] == "control"
    mask = type("Mask", (), {"live": source["live_weights"]})()
    monkeypatch.setattr(job, "live_count", lambda _: mask.live)
    monkeypatch.setattr(job, "start_from_best", lambda *args: mask)
    monkeypatch.setattr(job, "checkpoint", lambda *args: job.save_cursor(cursor))
    batch = (torch.arange(20), torch.arange(5))
    for i in t.WITNESSES:
        job.paired_batch(cursor, batch, i)
    cursor.update(window=window(mask.live), step=START + t.STEPS, offset=t.STEPS)
    job.finish_trajectory(cursor, net, net, mask, None)
    assert job.parent(cursor) == source and cursor["data_start"] == START
    assert cursor["best"]["frontier"]["step"] == START + t.STEPS
    assert cursor["stage"]["cuts"] == 2 and cursor["trajectory"]["reference"]
    with pytest.raises(ValueError, match="crops"):
        job.paired_batch(cursor, batch[::-1], 1)
    for i in t.WITNESSES:
        job.paired_batch(cursor, batch, i)
    mask.live -= 150000
    cuts = [{"ordinal": i, "requested": MIN_CUT, "stage2": 7500, "row_floor": ROW_FLOOR,
             "candidates": {"before_topk": 999999}, "allocation": 0, "signed_sum": .025} for i in (1, 2)]
    cursor.update(window=window(mask.live, t.STEPS), step=START + 2 * t.STEPS, offset=t.STEPS, cuts=cuts)
    job.finish_trajectory(cursor, net, net, mask, None)
    row = read(job.ROOT / "accepted.json")
    assert row["paired"] and row["parent_step"] == START and row["live_weights"] == mask.live
    assert read(job.ROOT / "trajectory_pair.json")["action"] == "accept"
    assert "anchor" not in cursor["trajectory"] and cursor["stage"]["cuts"] == 3
    freezer = importlib.import_module("lamp_freeze")
    freezer.verify_hybrid(row, float("inf"))
    row["batch_digests"]["1"] = "0" * 64
    record(Path(row["checkpoint"]) / "meta.json", {k: v for k, v in row.items() if k != "accepted_at"})
    with pytest.raises(ValueError, match="paired"):
        freezer.verify_hybrid(row, float("inf"))


def test_protected_selector_real_fades_keep_anchors(monkeypatch):
    from sparsify.pruning import hybrid as edit
    from sparsify.pruning.lamp import LampMask

    monkeypatch.setattr(edit, "MIN_CUT", 10)
    net = torch.nn.Module()
    net.blocks = torch.nn.ModuleList([torch.nn.Identity()] * 3 + [
        torch.nn.Sequential(*(torch.nn.Conv2d(129, 8, 1, bias=False) for _ in range(12)))
    ])
    opt = torch.optim.AdamW(net.parameters(), fused=False)
    for p in net.parameters():
        p.data.fill_(.25)
        p.grad = torch.full_like(p, 1e-6)
        opt.state[p] = {"step": torch.tensor(75.), "exp_avg_sq": torch.full_like(p, 1e-8)}
    mask = LampMask(net)
    initial = mask.live
    window = edit.SignedWindow(mask)
    scales = {it.name: (torch.ones(129), torch.ones(8)) for it in window.items}
    for ordinal in (1, 2):
        for _ in range(edit.GATHER):
            window()
        info = window.select(mask, opt, scales, 10, True, .10, ordinal=ordinal, allocation=ordinal)
        assert info["candidates"]["before_topk"] >= 10 and info["ordinal"] == ordinal
        for remaining in range(edit.FADE, 0, -1):
            mask.fade(remaining)
        assert mask.live == initial - 10 * ordinal
        for it in window.items:
            live = it.param.flatten(1).ne(0)
            assert live[:, 128].all() and live.any(0).all() and (live.sum(1) >= 129 - ordinal).all()


def test_protected_control_finishes_even_if_first_observation_fails(job, monkeypatch):
    from sparsify.pruning.lamp import LampMask

    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Identity()] * 3 + [torch.nn.Conv2d(16, 8, 1)])
    average = copy.deepcopy(model)
    mask = LampMask(model)
    block = Block("control", t.STEPS)
    source = {"step": START, "live_weights": mask.live}
    cursor = {"trajectory": t.new_state(0, source), "step": START, "offset": 0, "data_start": START,
              "closed": False, "cuts": [], "window": [], "runtime": {"micro": 64, "eager": False},
              "stage": block.as_dict()}
    checkpoints = []
    measurements = []
    monkeypatch.setattr(job, "TOTAL", mask.total)
    monkeypatch.setattr(job, "event", lambda *args, **kwargs: None)
    monkeypatch.setattr(job, "monitor_panel", lambda *args: .72)
    monkeypatch.setattr(job, "seed_step", lambda *args: None)
    monkeypatch.setattr(job, "checkpoint", lambda c, *args: checkpoints.append(c["offset"]))
    monkeypatch.setattr(job, "training_batches", lambda *args: iter([(torch.ones(3), torch.zeros(1))] * 5000))
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)

    def update(*args, collect):
        if collect:
            for it in collect.items:
                it.param.grad = torch.ones_like(it.param)
            collect()
        return torch.zeros(3)

    def observe(*args):
        measurements.append(cursor["offset"])
        return window(mask.live, ce=.725)[len(measurements) - 1]

    monkeypatch.setattr(job, "holdout", observe)
    monkeypatch.setattr(job, "train_update", update)
    assert job.train_block(cursor, block, model, average, None, mask, None, None, True, [])
    assert measurements == [4500, 4750, 5000] and checkpoints == [2500]
    assert set(cursor["batch_digests"]) == set(map(str, t.WITNESSES))
    assert not t.grade(cursor["window"], mask.live, mask.live)["passed"]



def test_rolling_rate_excludes_rejected_cuts_and_charges_the_control(job):
    cursor = {"trajectory": dict(t.new_state(100, {}), net=225000, last_gain=8500),
              "best": {"frontier": {"live_weights": 99_352_216}}}
    events = [
        '{"kind":"transition","execution":"protected_trajectory_1","t":5000,"net":150000}',
        '{"kind":"prune","execution":"protected_trajectory_1","t":8500,"removed":75000}',
        '{"kind":"transition","execution":"protected_trajectory_1","t":8600,"net":225000}',
        '{"kind":"prune","execution":"protected_trajectory_1","t":12000,"removed":75000}',
        '{"kind":"train","t":',
    ]
    (job.ROOT / "metrics.jsonl").write_text("\n".join(events))
    stats = job.trajectory_progress(cursor, 12700)
    assert stats["window_net"] == 75000 and stats["window_per_hour"] == 37500
    assert stats["seconds_since_gain"] == 4200 and stats["remaining_to_3x"] == 722392
    assert stats["net_per_hour"] == round(225000 / 3.5)
