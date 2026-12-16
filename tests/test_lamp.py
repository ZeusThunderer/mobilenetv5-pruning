import copy
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
import torch
from torch import nn

from sparsify.pruning.lamp import LampMask, live_count
from sparsify.train.lamp import (
    ANCHOR,
    DEADLINE,
    FREEZE,
    INTERVAL,
    MATCH,
    MILESTONES,
    POLISH_AT,
    TOTAL,
    Stage,
    decision,
    distillation_loss,
    next_stage,
    qualify,
    retain,
)
from sparsify.train.lamp_checkpoint import export_model, read, restore, snapshot


def simple():
    m = nn.Sequential(nn.Linear(4, 1), nn.Linear(4, 1))
    with torch.no_grad():
        m[0].weight.copy_(torch.tensor([[0., 1., 2., 3.]]))
        m[1].weight.copy_(torch.tensor([[1., 1., 1., 100.]]))
    return m


def test_lamp_exact_global_rank_replay_and_projection():
    model = simple()
    mask = LampMask(model)
    assert mask.live == 7
    avg = dict(copy.deepcopy(model).named_parameters())
    assert mask.cut(4, avg) == {"conv": 3}
    assert model[0].weight.tolist() == [[0, 1, 2, 3]]
    assert model[1].weight.tolist() == [[0, 0, 0, 100]]
    assert avg["1.weight"].tolist() == [[0, 0, 0, 100]]
    assert mask.cut(4) == {}
    with torch.no_grad():
        model[1].weight.add_(1)
    mask.project()
    assert model[1].weight.tolist() == [[0, 0, 0, 101]]
    assert LampMask(model).cut(4) == {}
    for bad in (1, 5, 0):
        with pytest.raises(ValueError):
            mask.cut(bad)
        assert live_count(mask.items) == 4


def test_lamp_scale_invariance_ties_and_protection():
    model = nn.Module()
    model.conv_stem = nn.Conv2d(3, 3, 3)
    model.dw = nn.Conv2d(3, 3, 3, groups=3)
    model.norm = nn.LayerNorm(4)
    model.register_parameter("gamma", nn.Parameter(torch.ones(4)))
    model.seq = simple()
    with torch.no_grad():
        model.seq[0].weight.fill_(100)
        model.seq[1].weight.fill_(1)
    before = copy.deepcopy(model.state_dict())
    mask = LampMask(model)
    mask.cut(mask.live - 1)
    for name in before:
        if name == "seq.0.weight":
            assert model.seq[0].weight.tolist() == [[0, 100, 100, 100]]
        else:
            assert torch.equal(model.state_dict()[name], before[name])


def test_student_grad_and_kl_in_fp32():
    student = torch.tensor([[2., 0.]], requires_grad=True, dtype=torch.bfloat16)
    teacher = torch.tensor([[1., 3.]], requires_grad=True, dtype=torch.bfloat16)
    loss, ce, kl = distillation_loss(student, teacher, torch.tensor([1]))
    p = (teacher.float() / 3).softmax(-1)
    q = (student.float() / 3).softmax(-1)
    assert kl.item() == pytest.approx((9 * (p * (p.log() - q.log())).sum()).item(), abs=2e-6)
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx(.35 * ce.item() + .65 * kl.item())
    loss.backward()
    assert student.grad is not None and teacher.grad is None


def test_schedule_budget_and_wall_clock():
    assert DEADLINE == datetime(2026, 12, 19, 10, tzinfo=ZoneInfo("Europe/Moscow")).timestamp()
    assert DEADLINE - FREEZE == 1800 and FREEZE - POLISH_AT == 10800
    source = ANCHOR
    for target in MILESTONES:
        s = next_stage(source)
        assert s.target == target
        assert s.live_at(0) == s.live_at(INTERVAL - 1) == source
        assert s.live_at(s.ramp) == s.live_at(s.steps) == target
        assert s.lr(1) < s.lr(500) > s.lr(s.steps) > 0
        assert all(s.live_at(i - 1) >= s.live_at(i) for i in range(1, s.steps + 1))
        assert Stage(**s.as_dict()) == s
        assert [i for i in range(s.steps - 500, s.steps + 1) if s.evaluate_at(i)] == [
            s.steps - 500, s.steps - 250, s.steps]
        source = target
    assert target == TOTAL // 20
    assert next_stage(target).mode == "polish"


def window(n=MATCH):
    return [{"step": i * 250, "n": 10000, "live_weights": n, "evaluator": "deterministic_eager",
                 "top1": .834, "loss": .649} for i in range(3)]


def test_gates_keep_three_distinct_windows_and_recover():
    rows = window()
    result = qualify(rows, MATCH)
    assert result["strong"] and result["beats_c450"]
    stage = next_stage(ANCHOR)
    action, following = decision(stage, result, ANCHOR)
    assert action == "accept" and following.target == TOTAL // 3
    for bad in ({"step": 0}, {"evaluator": "compiled"}, {"live_weights": MATCH - 1},
                {"loss": float("nan")}, {"n": 9999}):
        rows = window()
        rows[1].update(bad)
        with pytest.raises(ValueError):
            qualify(rows, MATCH)
    for bad in ({"top1": .8129}, {"loss": .701}):
        rows = window()
        rows[1].update(bad)
        assert not qualify(rows, MATCH)["passed"]
    assert not qualify([dict(r, loss=.691) for r in window()], MATCH)["passed"]
    weak = qualify([dict(r, top1=.815) for r in window()], MATCH)
    assert weak["passed"] and not weak["beats_c450"]
    action, recovery = decision(stage, weak, ANCHOR)
    assert action == "recover" and recovery.live_at(0) == MATCH
    action, retry = decision(recovery, weak, ANCHOR)
    assert action == "rollback" and retry.mode == "retry"
    _, recovery = decision(retry, weak, ANCHOR)
    action, smaller = decision(recovery, weak, ANCHOR)
    assert action == "rollback" and MATCH < smaller.target < ANCHOR


def test_tiers_and_match_remain_available():
    strong = {"live_weights": MATCH, "min_top1": .835, "mean_ce": .64, "holdout": window()[-1]}
    weak = dict(strong, live_weights=TOTAL // 4, min_top1=.82)
    best = retain(retain({}, strong), weak)
    assert best["83.50"] == best["82.30"] == best["match"] == strong
    assert best["81.30"] == weak


def update(model, optimizer, mask):
    sum(p.sum() for p in model.parameters()).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    mask.project()


@pytest.mark.parametrize("fused", [False, True])
def test_exact_resume_without_resurrection_and_digest(tmp_path, fused):
    model = simple()
    avg = copy.deepcopy(model)
    mask = LampMask(model)
    mask.cut(5, dict(avg.named_parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=fused)
    update(model, optimizer, mask)
    state = {"experiment": "test", "step": 42, "offset": 3, "stage": {"target": 5}}
    snapshot(tmp_path, state, model, avg, mask, optimizer)
    m2, a2 = simple(), simple()
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-4, fused=fused)
    with pytest.raises(ValueError, match="cursor"):
        restore(tmp_path, dict(state, offset=4), m2, a2, o2)
    mask2 = restore(tmp_path, read(tmp_path / "cursor.json"), m2, a2, o2)
    assert mask2.live == 5 and not mask2.cut(5)
    assert all(torch.equal(x, y) for x, y in zip(avg.parameters(), a2.parameters()))
    update(m2, o2, mask2)
    update(model, optimizer, mask)
    assert all(torch.equal(x, y) for x, y in zip(model.parameters(), m2.parameters()))
    snapshot(tmp_path, state, m2, a2, mask2, o2)
    assert state["slot"] == 1
    snapshot(tmp_path, state, m2, a2, mask2, o2)
    assert state["slot"] == 0
    (tmp_path / "resume-0.pt").write_bytes(b"partial")
    with pytest.raises(ValueError, match="digest"):
        restore(tmp_path, state, m2, a2, o2)
    row = export_model(tmp_path, m2, {"step": 42})
    assert read(tmp_path / "step_00000042/meta.json") == row


def test_freeze_is_immutable_and_requires_a_real_qualified_model(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import lamp_freeze as lf

    from sparsify.train.lamp_checkpoint import record

    monkeypatch.setattr(lf, "MODELS", tmp_path / "ckpt")
    monkeypatch.setattr(lf, "ROOT", tmp_path)
    monkeypatch.setattr(lf, "FROZEN", tmp_path / "frozen.json")
    signed = {"as_of": FREEZE, "cycle": 450, "step": 1224750, "live_weights": MATCH, "checkpoint": "signed",
              "compression": TOTAL / MATCH, "holdout": {"top1": .8231}}
    monkeypatch.setattr(lf, "campaign_status", lambda *args: signed)
    monkeypatch.setattr(lf.time, "time", lambda: FREEZE - 1)
    with pytest.raises(ValueError, match="freeze time"):
        lf.freeze(tmp_path, FREEZE)
    assert not lf.FROZEN.exists()
    candidate = window()
    for item in candidate:
        item["step"] += 1_150_000
    row = export_model(lf.MODELS, simple(), {
        "step": candidate[-1]["step"], "window": candidate, "holdout": candidate[-1],
        "live_weights": MATCH, "compression": TOTAL / MATCH, "experiment": lf.EXPERIMENT,
        **qualify(candidate, MATCH),
    })
    row["accepted_at"] = FREEZE - 2
    cursor = {"experiment": lf.EXPERIMENT, "best": {"81.30": row, "match": row}}
    record(tmp_path / "cursor.json", cursor)
    monkeypatch.setattr(lf.time, "time", lambda: FREEZE)
    assert lf.select(signed, None, None)["method"] == "signed"
    choice = lf.freeze(tmp_path, FREEZE)
    assert choice["method"] == "lamp_kd" and choice["checkpoint"] == row["checkpoint"]
    record(tmp_path / "cursor.json", {**cursor, "best": {}})
    assert lf.freeze(tmp_path, FREEZE) == choice
    with pytest.raises(ValueError, match="differs"):
        lf.verify_freeze(dict(choice, step=42))
    calls = []

    def fake_eval(args, check, timeout):
        assert check and timeout == DEADLINE - FREEZE
        assert args[args.index("--split") + 1] == "val" and args[args.index("--ckpt") + 1] == row["checkpoint"]
        record(Path(args[-1]), {"split": "val", "precision": "bf16", "n": 50000, "step": row["step"],
                                "top1": .832, "top5": .96, "loss": .657, "compression": row["compression"]})
        calls.append(args)

    monkeypatch.setattr(lf, "measurement", lambda *args: {})
    monkeypatch.setattr(lf.subprocess, "run", fake_eval)
    assert lf.evaluate(tmp_path, FREEZE)["method"] == "lamp_kd"
    monkeypatch.setattr(lf.time, "time", lambda: DEADLINE + 1)
    assert lf.evaluate(tmp_path, FREEZE)["model_sha256"] == row["model_sha256"]
    assert len(calls) == 1
    (Path(row["checkpoint"]) / "model.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="weights"):
        lf.freeze(tmp_path, FREEZE)


def test_preserve_sparse_output_rows_and_spatial_attention():
    model = nn.Module()
    model.attn = nn.Module()
    model.attn.down_conv = nn.Conv2d(3, 3, 3, groups=3, bias=False)
    model.pw = nn.Linear(4, 3, bias=False)
    with torch.no_grad():
        model.pw.weight.copy_(torch.tensor([[0., .0001, 0., 0.], [1., 2., 3., 4.], [0., 0., 0., 0.]]))
    before = model.attn.down_conv.weight.clone()
    mask = LampMask(model)
    mask.cut(mask.live - 3)
    assert torch.equal(before, model.attn.down_conv.weight)
    assert model.pw.weight.count_nonzero(1).tolist() == [1, 1, 0]
    with pytest.raises(ValueError):
        mask.cut(mask.live - 1)


def test_gradual_fade_survives_resume_and_never_reranks(tmp_path):
    model = simple()
    avg = copy.deepcopy(model)
    mask = LampMask(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    mask.cut(4, gradual=True)
    with pytest.raises(ValueError):
        mask.cut(4)
    update(model, optimizer, mask)
    before = model[1].weight.detach().clone()
    mask.fade(4)
    assert torch.allclose(model[1].weight[:, :3], before[:, :3] * .75)
    assert live_count(mask.items) == 7
    state = {"experiment": "test", "step": 42, "offset": 1, "stage": {"target": 4}}
    snapshot(tmp_path, state, model, avg, mask, optimizer)
    m2, a2 = simple(), simple()
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-4, fused=True)
    restored = restore(tmp_path, state, m2, a2, o2)
    assert torch.equal(restored.pending["1.weight"], mask.pending["1.weight"])
    for remaining in (3, 2, 1):
        for net, ema, opt, active in ((model, avg, optimizer, mask), (m2, a2, o2, restored)):
            update(net, opt, active)
            active.fade(remaining, dict(ema.named_parameters()))
    assert not restored.pending and live_count(restored.items) == restored.live == 4
    assert torch.equal(m2[1].weight, model[1].weight)
    assert torch.equal(a2[1].weight, avg[1].weight)
    assert a2[1].weight[0, :3].count_nonzero() == 0


def test_activation_calibration_and_weighted_selection():
    from sparsify.pruning.lamp import calibrate

    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[.001, .1, 1.], [1., 1., 1.]]))
    x = torch.tensor([[1000., 1., 1.], [1000., 1., 1.]])
    batches = [(x, torch.tensor([1, 0]))]
    stats = calibrate(model, batches, gradients=False)
    assert model.training and not model[0]._forward_hooks and model[0].weight.grad is None
    assert stats["0.weight"][0].tolist() == [1000., 1., 1.]
    assert stats["0.weight"][1].tolist() == [1., 1.]
    with_grad = calibrate(model, batches)
    assert torch.equal(stats["0.weight"][0], with_grad["0.weight"][0])
    assert model[0].weight.grad is None
    mask = LampMask(model)
    mask.cut(5, scales=stats)
    assert model[0].weight[0, 0] != 0 and model[0].weight[0, 1] == 0


def test_ramp_interrupts_the_observed_collapse_before_the_next_selection():
    from sparsify.train.lamp import retry_after_miss, unsafe_probe

    good = {"top1": .8361, "loss": .634}
    weak = {"top1": .802, "loss": .74}
    assert unsafe_probe({"top1": .4874, "loss": 2.62}, good)
    assert not unsafe_probe(weak, good)
    assert unsafe_probe(weak, weak)
    stage = next_stage(ANCHOR)
    retry = retry_after_miss(stage, ANCHOR)
    assert retry.live_at(250) > stage.live_at(250)
    for _ in range(7):
        if retry.mode == "polish":
            break
        retry = retry_after_miss(retry, ANCHOR)
    assert retry.mode == "polish"


def test_status_counts_no_unconfirmed_progress(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import pruning_lamp as job

    from sparsify.train.lamp_checkpoint import record

    monkeypatch.setattr(job, "ROOT", tmp_path)
    signed = {"checkpoint": "c450", "live_weights": MATCH, "compression": TOTAL / MATCH,
              "holdout": {"top1": .8231}}
    record(tmp_path / "baseline.json", {"match": signed})
    record(tmp_path / "status.json", {"pid": 99999999, "kind": "prune", "t": 7200, "live_weights": MATCH})
    cursor = {"step": 42, "started_at": 3600, "best": {}}
    record(tmp_path / "cursor.json", cursor)
    log = tmp_path / "metrics.jsonl"
    log.write_text(json.dumps({"kind": "holdout", "step": 40}) + '\n{"kind": "holdout"')
    status = job.status(7200)
    assert not status["worker_pid_matches"] and status["last_holdout"]["step"] == 40
    assert status["confirmed_per_hour"] == 0 and not status["confirmed_lamp"]
    assert status["best_overall"] == signed
    cursor["best"] = {"81.30": {**signed, "checkpoint": "lamp", "holdout": {"top1": .834}}}
    record(tmp_path / "cursor.json", cursor)
    status = job.status(7200)
    assert status["confirmed_per_hour"] == ANCHOR - MATCH
    assert status["best_overall"]["checkpoint"] == "lamp"


def test_moderate_miss_preserves_the_physical_mask_then_returns_to_the_target():
    from sparsify.train.lamp import repair_stage, unsafe_probe

    stage = next_stage(ANCHOR)
    previous = {"top1": .8216, "loss": .690402, "live_weights": stage.live_at(500)}
    probe = {"top1": .8081, "loss": .77906, "live_weights": stage.live_at(1000)}
    assert repair_stage(stage, previous) is None
    assert not unsafe_probe(probe, previous)
    repair = repair_stage(stage, probe)
    assert repair.mode == "repair"
    assert repair.source == repair.target == stage.live_at(1067) == 109538119
    assert all(repair.live_at(i) == repair.source for i in range(repair.steps + 1))
    assert repair_stage(repair, probe) is None
    assert [i for i in range(1, repair.steps + 1) if repair.evaluate_at(i)] == [250, 500, 1000, 1250, 1500]
    action, following = decision(repair, qualify(window(repair.target), repair.target), ANCHOR)
    assert action == "accept" and following.mode == "retry"
    assert following.source == repair.target and following.target == MATCH
    assert following.live_at(250) == repair.target - round((repair.target - MATCH) / 32)
    for _ in range(5):
        source = following.source
        action, following = decision(following, {"passed": True, "beats_c450": True}, source)
        assert action == "accept" and following.mode == "retry"
        assert following.attempt == 1 and following.peak == 2.5e-6
        assert following.live_at(250) == pytest.approx(
            following.source - (following.source - following.target) * 250 / following.ramp, abs=1
        )
    action, fallback = decision(repair, {"passed": False}, ANCHOR)
    assert action == "rollback" and fallback.source == ANCHOR
