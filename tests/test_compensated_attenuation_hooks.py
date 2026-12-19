import json
from types import SimpleNamespace

import pytest
import torch

from sparsify.pruning import reconstruction
from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.defroster import Defroster
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner
from sparsify.train import checkpoint, hooks

START = 100
SELECT = 164
MASK = 188
RETURN = 197


def make_state(*, enabled=True, long_ramp=False, postmask=False, width=8):
    model = torch.nn.Linear(width, 1, bias=False)
    weight = model.weight
    torch.nn.init.ones_(weight)
    optimizer = torch.optim.AdamW([{"params": [weight], "name": "decay/head", "kind": "decay"}],
                                  lr=.01, betas=(.9, .99))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    prune = SimpleNamespace(
        compensated_attenuation=enabled, every=64, until_offset=128, bounded_method="curvature",
        adaptive_cut_target=2, bounded_risk_cap=.01, limit_compensation=True, project_compensation=True,
        localize_compensation=True, fresh_window=True, bounded_budget_carry=True,
        budget_pos=2., budget_neg=0., noise_floor=0., max_count=None,
    )
    defrost = SimpleNamespace(every=64, offset=33, until_offset=161, repair_recent=True, ratio=.5, protect_ticks=4)
    if long_ramp:
        prune.compensated_attenuation_long_ramp = True
        defrost.offset, defrost.until_offset = 57, 185
    if postmask:
        defrost.recent_postmask_gradients = True
    cfg = SimpleNamespace(
        init=SimpleNamespace(ckpt="/verified/accepted/source"), prune=prune, defrost=defrost,
        train=SimpleNamespace(ckpt_every=0, keep_last=1), collector=SimpleNamespace(beta=0.),
        optim=SimpleNamespace(lr=.01, weight_decay=.01, betas=(.9, .99), eps=1e-8, schedule="constant",
                              warmup_steps=0),
    )
    return SimpleNamespace(
        cfg=cfg, model=model, optimizer=optimizer, scheduler=scheduler, device=torch.device("cpu"),
        step=START, collector=GradientsCollector([weight], 0.), halt=HaltWeights([weight]),
        pruner=SignedPruner(2.), defroster=Defroster(.5), removed_since_defrost=0, tracker={},
        prunables=[SimpleNamespace(name="head", group="head", param=weight)],
        channel_pairs={"head": torch.ones(4, 2, 2)},
    )


def apply_opening(state):
    initial = {"head": {"index": torch.tensor([0]), "value": torch.tensor([1.]), "wdw": torch.tensor([.5])}}
    stats = {"pos_n": 1, "neg_n": 0, "pos_sum": .5, "cut_target": 2}
    reconstruction.apply_initial(state, state.channel_pairs, initial, stats, "curvature", "opening", resume=False)
    hooks.stage_bounded_defrost(state, initial)


def select_fixed_victims(state, _layout, _target, _risk, *, budget_window, **_):
    ids = torch.tensor([2, 4])
    values = state.model.weight.detach()[0, ids]
    scores = values * state.collector.grads[0][0, ids]
    edits = {"head": {"index": ids, "value": values, "wdw": scores}}
    assert budget_window == (2, .5)
    return edits, {"pos_n": 2, "neg_n": 0, "pos_sum": float(scores.sum(dtype=torch.float64)),
                   "cut_target": 2, "budget_pos": 2.}


def run_ticks(state, finish, path, rows, *, gradient_fn=None):
    logger = SimpleNamespace(log=lambda step, kind, **stats: rows.append((step, kind, stats)))
    schedule = hooks.standard_hooks(state, logger, path, start=START)
    for step in range(state.step + 1, finish + 1):
        gradient = 1. if step <= SELECT else -1.
        state.model.weight.grad = torch.full_like(state.model.weight, gradient)
        if gradient_fn is not None:
            gradient_fn(state.model.weight.grad, step)
        state.collector.collect()
        state.optimizer.step()
        state.halt.apply()
        state.scheduler.step()
        state.step = step
        for hook in schedule:
            if hook.due(step):
                hook.fn(state)


def test_runtime_attenuation_resumes_and_preserves_return_order(tmp_path, monkeypatch):
    monkeypatch.setattr(reconstruction, "select_edits", select_fixed_victims)
    live, resumed = make_state(), make_state()
    apply_opening(live)
    assert live.halt.n_pruned() == 1
    assert live.removed_since_defrost == 1
    rows = []
    run_ticks(live, SELECT + 10, tmp_path, rows)
    started = next(row for step, kind, row in rows if step == SELECT and kind == "prune_staged")
    digest = started["attenuation_digest"]
    reservation = live.pruner.history[-1]
    assert reservation["step"] == SELECT
    assert reservation["applied_step"] is None
    assert reservation["attenuation_digest"] == digest
    assert reservation["pos_n"] == 2
    assert reservation["collector_steps"] == SELECT - START
    assert reservation["compensation_projected_rows"] == 1
    assert live.halt.n_pruned() == 1
    assert live.removed_since_defrost == 0
    assert live.collector.steps == 10
    assert live.defroster.pending_recent[0] == SELECT

    saved = checkpoint.save(live, tmp_path / "live")
    meta = json.loads((saved / "meta.json").read_text())
    assert meta["compensated_attenuation"] == {
        "source": live.cfg.init.ckpt, "selection_step": SELECT, "digest": digest,
    }
    assert (saved / "compensated_attenuation.pt").is_file()
    checkpoint.load(resumed, saved)
    with pytest.raises(ValueError, match="branch.*pending"):
        checkpoint.load(make_state(enabled=False), saved, branch=True)

    uninterrupted, resumed_rows = [], []
    run_ticks(live, MASK, tmp_path, uninterrupted)
    run_ticks(resumed, MASK, tmp_path, resumed_rows)
    assert live.halt.n_pruned() == resumed.halt.n_pruned() == 3
    assert live.removed_since_defrost == resumed.removed_since_defrost == 2
    assert torch.equal(live.model.weight, resumed.model.weight)
    assert resumed.pruner.history[-1]["applied_step"] == MASK
    assert resumed.pruner.history[-1]["step"] == SELECT
    for metrics in (uninterrupted, resumed_rows):
        cuts = [(step, row) for step, kind, row in metrics if kind == "prune"]
        assert len(cuts) == 1
        step, row = cuts[0]
        assert step == row["applied_step"] == MASK
        assert row["selection_step"] == SELECT
        assert row["attenuation_digest"] == digest
        assert row["pos_n"] == 2
        assert row["compensation_projected_rows"] == 1

    post_mask = checkpoint.save(resumed, tmp_path / "resumed")
    assert not (post_mask / "compensated_attenuation.pt").exists()
    assert "compensated_attenuation" not in json.loads((post_mask / "meta.json").read_text())
    returned = make_state()
    checkpoint.load(returned, post_mask)
    run_ticks(live, RETURN, tmp_path, uninterrupted)
    run_ticks(returned, RETURN, tmp_path, resumed_rows)
    assert torch.equal(live.model.weight, returned.model.weight)
    assert torch.equal(live.halt.masks[0], returned.halt.masks[0])
    assert returned.removed_since_defrost == 0
    assert returned.defroster.pending_recent is None
    returns = [(step, row) for step, kind, row in resumed_rows if kind == "defrost"]
    assert [(step, row["recent_cut_step"], row["restored"]) for step, row in returns] == [(RETURN, SELECT, 1)]
    assert [step for step, _, _ in rows + resumed_rows] == sorted(step for step, _, _ in rows + resumed_rows)


@pytest.mark.parametrize("resume_offset", [8, 16, 33])
def test_long_ramp_masks_only_at_48_and_returns_at_57_after_resume(tmp_path, monkeypatch, resume_offset):
    monkeypatch.setattr(reconstruction, "select_edits", select_fixed_victims)
    live, resumed = make_state(long_ramp=True), make_state(long_ramp=True)
    apply_opening(live)
    events = []
    run_ticks(live, SELECT + resume_offset, tmp_path, events)
    saved = checkpoint.save(live, tmp_path / "long")
    meta = json.loads((saved / "meta.json").read_text())
    assert meta["compensated_attenuation_offsets"] == [0, 16, 32, 48]
    payload = torch.load(saved / "compensated_attenuation.pt", weights_only=True)
    assert payload["offsets"] == [0, 16, 32, 48]
    checkpoint.load(resumed, saved)
    with pytest.raises(ValueError, match="attenuation.*schedule"):
        checkpoint.load(make_state(), saved)

    continuation = []
    run_ticks(live, SELECT + 47, tmp_path, events)
    run_ticks(resumed, SELECT + 47, tmp_path, continuation)
    assert live.halt.n_pruned() == resumed.halt.n_pruned() == 1
    assert live.removed_since_defrost == resumed.removed_since_defrost == 0
    run_ticks(live, SELECT + 48, tmp_path, events)
    run_ticks(resumed, SELECT + 48, tmp_path, continuation)
    assert live.halt.n_pruned() == resumed.halt.n_pruned() == 3
    assert live.removed_since_defrost == resumed.removed_since_defrost == 2
    run_ticks(live, SELECT + 57, tmp_path, events)
    run_ticks(resumed, SELECT + 57, tmp_path, continuation)
    assert torch.equal(live.model.weight, resumed.model.weight)
    assert torch.equal(live.halt.masks[0], resumed.halt.masks[0])

    pulses = [(step - SELECT, row["fraction"]) for step, kind, row in events if kind == "prune_attenuation"]
    assert pulses == [(0, .25), (16, .5), (32, .75), (48, 1.)]
    (step, cut), = [(step, row) for step, kind, row in events if kind == "prune"]
    assert step == cut["applied_step"] == SELECT + 48
    assert cut["pos_n"] == 2 and cut["pos_sum"] == live.pruner.history[-1]["pos_sum"]
    (step, returned), = [(step, row) for step, kind, row in events if kind == "defrost" and step > SELECT]
    assert (step, returned["restored"], returned["recent_gradient_steps"]) == (SELECT + 57, 1, 57)
    assert live.halt.n_pruned() == resumed.halt.n_pruned() == 2


def test_postmask_return_uses_only_nine_zero_updates_across_checkpoints(tmp_path, monkeypatch):
    def gradient(grad, step):
        if SELECT < step <= SELECT + 48:
            grad[0, 4] = -.1
        elif step > SELECT + 48:
            grad[0, 2], grad[0, 4] = 1., -2.

    monkeypatch.setattr(reconstruction, "select_edits", select_fixed_victims)
    live = make_state(long_ramp=True, postmask=True)
    restarted = make_state(long_ramp=True, postmask=True)
    legacy = make_state(long_ramp=True)
    for state in (live, restarted, legacy):
        apply_opening(state)
    cutoff = SELECT + 57
    expected, actual = [], []
    run_ticks(legacy, cutoff, tmp_path, [], gradient_fn=gradient)
    run_ticks(live, SELECT, tmp_path, expected, gradient_fn=gradient)
    original = live.model.weight[0, 4].item() / .75
    run_ticks(live, cutoff, tmp_path, expected, gradient_fn=gradient)
    for offset in (47, 48, 56, 57):
        run_ticks(restarted, SELECT + offset, tmp_path, actual, gradient_fn=gradient)
        saved = checkpoint.save(restarted, tmp_path / "postmask")
        restored = make_state(long_ramp=True, postmask=True)
        checkpoint.load(restored, saved)
        assert torch.equal(restored.model.weight, restarted.model.weight)
        assert torch.equal(restored.collector.grads[0], restarted.collector.grads[0])
        assert restored.collector.steps == restarted.collector.steps
        restarted = restored

    returned = [(step, row) for step, kind, row in actual if kind == "defrost"]
    assert returned == [(step, row) for step, kind, row in expected if kind == "defrost"]
    assert [(step, row["recent_gradient_steps"], row["recent_postmask_gradient_steps"]) for step, row in returned] == [
        (START + 57, 57, 57), (cutoff, 57, 9),
    ]
    assert restarted.defroster.history[-1]["recent_restarted"] == 1
    assert restarted.defroster.history[-1]["recent_signed_benefit"] == pytest.approx(original, rel=1e-6)
    assert restarted.halt.masks[0][0, [2, 4]].tolist() == [True, False]
    assert legacy.halt.masks[0][0, [2, 4]].tolist() == [False, True]
    assert restarted.halt.protect[0][0, 4] == 4
    assert torch.equal(live.model.weight, restarted.model.weight)
    assert torch.equal(legacy.collector.grads[0], restarted.collector.grads[0])
    assert restarted.collector.steps == 57
    assert restarted.defroster.pending_recent is None


def test_postmask_resume_requires_the_prefix_at_the_final_pulse(tmp_path, monkeypatch):
    monkeypatch.setattr(reconstruction, "select_edits", select_fixed_victims)
    state = make_state(long_ramp=True, postmask=True)
    apply_opening(state)
    run_ticks(state, SELECT + 48, tmp_path, [])
    saved = checkpoint.save(state, tmp_path)
    with pytest.raises(ValueError, match="mode changed on resume"):
        checkpoint.load(make_state(long_ramp=True), saved)
    with pytest.raises(ValueError, match="branch.*pending post-mask"):
        checkpoint.load(make_state(enabled=False), saved, branch=True)

    defroster_path = saved / "defroster.pt"
    payload = torch.load(defroster_path, weights_only=True)
    del payload["recent_gradient_prefix"]
    torch.save(payload, defroster_path)
    with pytest.raises(ValueError, match="prefix does not match"):
        checkpoint.load(make_state(long_ramp=True, postmask=True), saved)


@pytest.mark.parametrize("case", ["allowed", "cost", "protected", "halted", "multiple_victims"])
def test_singleton_return_correction_obeys_bound_and_resumes(tmp_path, monkeypatch, case):
    other_victim = 68 if case == "multiple_victims" else 130
    survivor_gradient = -100. if case == "cost" else 1.

    def setup(compensated):
        state = make_state(long_ramp=True, postmask=True, width=192)
        state.cfg.defrost.recent_compensated_returns = compensated
        layout = torch.eye(64).expand(3, -1, -1).clone()
        layout[1, 2, 3] = layout[1, 3, 2] = .8
        state.channel_pairs = {"head": layout}
        return state

    def select(state, *_args, **_kwargs):
        index = torch.tensor([66, other_victim])
        value = state.model.weight.detach()[0, index]
        wdw = value * state.collector.grads[0][0, index]
        return {"head": {"index": index, "value": value, "wdw": wdw}}, {
            "pos_n": 2, "neg_n": 0, "pos_sum": float(wdw.sum(dtype=torch.float64)), "cut_target": 2, "budget_pos": 2.,
        }

    def gradient(grad, step):
        grad.zero_()
        if step <= SELECT:
            grad[0, [66, other_victim]] = .01
        elif step > SELECT + 48:
            grad[0, 66], grad[0, 67], grad[0, other_victim] = -2., survivor_gradient, 1.
        else:
            grad[0, 67] = .25

    monkeypatch.setattr(reconstruction, "select_edits", select)
    live, baseline = setup(True), setup(False)
    for state in (live, baseline):
        apply_opening(state)
    log = []
    run_ticks(live, SELECT + 47, tmp_path, log, gradient_fn=gradient)
    staged = live.compensated_attenuation.state_dict()["layers"]["head"]
    coord = staged["survivors"] == 67
    expected_delta = float((staged["after"][coord] - staged["before"][coord]).item()) * -.5
    assert expected_delta < 0
    for state in (live, baseline):
        run_ticks(state, SELECT + 48, tmp_path, log, gradient_fn=gradient)
        if case == "protected":
            state.halt.protect[0][0, 67] = 1
        if case == "halted":
            state.halt.masks[0][0, 67] = True
            state.halt.apply()
    restarted = setup(True)
    checkpoint.load(restarted, checkpoint.save(live, tmp_path))
    for state in (live, restarted, baseline):
        run_ticks(state, SELECT + 57, tmp_path, [], gradient_fn=gradient)
    assert torch.equal(live.model.weight, restarted.model.weight)
    assert live.defroster.history == restarted.defroster.history
    assert torch.equal(live.collector.grads[0], baseline.collector.grads[0])
    assert torch.equal(live.halt.masks[0], baseline.halt.masks[0])
    assert torch.equal(live.halt.protect[0], baseline.halt.protect[0])
    assert live.halt.masks[0][0, [66, other_victim]].tolist() == [False, True]
    assert live.defroster.history[-2]["recent_compensated_returns"] == 0
    receipt = live.defroster.history[-1]
    if case == "allowed":
        assert receipt["recent_compensated_returns"] == 1
        assert receipt["recent_compensation_cost"] == pytest.approx(expected_delta, rel=1e-5)
        assert receipt["recent_compensation_benefit"] == receipt["recent_signed_benefit"]
        assert live.model.weight[0, 67].item() == pytest.approx(baseline.model.weight[0, 67].item() + expected_delta)
    else:
        assert receipt["recent_compensated_returns"] == 0
        assert receipt["recent_compensation_cost"] == receipt["recent_compensation_benefit"] == 0.
        assert torch.equal(live.model.weight, baseline.model.weight)


def test_long_and_short_checkpoints_cannot_cross_resume_before_the_first_cut(tmp_path):
    for saved_mode in (False, True):
        state = make_state(long_ramp=saved_mode)
        apply_opening(state)
        saved = checkpoint.save(state, tmp_path / str(saved_mode))
        with pytest.raises(ValueError, match="attenuation.*schedule"):
            checkpoint.load(make_state(long_ramp=not saved_mode), saved)


@pytest.mark.parametrize("changed", ["cadence", "return", "disabled"])
def test_long_ramp_rejects_nonmatching_cadence_or_return(tmp_path, changed):
    state = make_state(long_ramp=True, enabled=changed != "disabled")
    if changed == "cadence":
        state.cfg.prune.every = state.cfg.defrost.every = 128
    elif changed == "return":
        state.cfg.defrost.offset = 33
        state.cfg.defrost.until_offset = 161
    with pytest.raises(ValueError, match="Long compensated attenuation"):
        hooks.standard_hooks(state, None, tmp_path, start=START)


@pytest.mark.parametrize("deleted", ["manifest", "payload", "both"])
def test_resume_requires_pending_metadata_and_payload(tmp_path, monkeypatch, deleted):
    monkeypatch.setattr(reconstruction, "select_edits", select_fixed_victims)
    state = make_state()
    apply_opening(state)
    run_ticks(state, SELECT, tmp_path, [])
    saved = checkpoint.save(state, tmp_path)
    if deleted in ("manifest", "both"):
        path = saved / "meta.json"
        meta = json.loads(path.read_text())
        del meta["compensated_attenuation"]
        path.write_text(json.dumps(meta))
    if deleted in ("payload", "both"):
        (saved / "compensated_attenuation.pt").unlink()
    with pytest.raises(ValueError, match="attenuation.*pending"):
        checkpoint.load(make_state(), saved)
    fixed_mask = make_state(enabled=False)
    fixed_mask.pruner = None
    with pytest.raises(ValueError, match="branch.*pending"):
        checkpoint.load(fixed_mask, saved, branch=True)


def test_resume_verifies_recent_victim_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(reconstruction, "select_edits", select_fixed_victims)
    live = make_state()
    apply_opening(live)
    run_ticks(live, SELECT, tmp_path, [])
    saved = checkpoint.save(live, tmp_path)
    path = saved / "defroster.pt"
    defroster = torch.load(path, weights_only=True)
    defroster["pending_recent"][1][0][1].mul_(.5)
    torch.save(defroster, path)
    with pytest.raises(ValueError, match="pending recent victims"):
        checkpoint.load(make_state(), saved)


def test_attenuation_is_default_off_and_rejects_misaligned_return(tmp_path):
    state = make_state(enabled=False)
    assert all(hook.name != "compensated_attenuation" for hook in hooks.standard_hooks(state, None, tmp_path, start=START))
    state.cfg.prune.compensated_attenuation = True
    state.cfg.defrost.offset = 24
    with pytest.raises(ValueError, match="attenuation.*return"):
        hooks.standard_hooks(state, None, tmp_path, start=START)


def test_resume_keeps_configured_mode_and_source_even_before_first_live_cut(tmp_path):
    live = make_state()
    apply_opening(live)
    saved = checkpoint.save(live, tmp_path)
    for resumed in (make_state(enabled=False), make_state()):
        if resumed.cfg.prune.compensated_attenuation:
            resumed.cfg.init.ckpt = "/different/source"
        with pytest.raises(ValueError, match="resume changed its configured source or mode"):
            checkpoint.load(resumed, saved)


@pytest.mark.parametrize("attenuation, interval", [(True, 64), (False, 64), (False, 132)])
@pytest.mark.parametrize("stage, selection_slot, passes", [(3, 1, True), (2, 2, False)])
def test_live_stage2_quota_screens_exact_count_and_preserves_receipt_on_resume(
    tmp_path, stage, selection_slot, passes, attenuation, interval,
):
    selection_step = START + selection_slot * interval

    def setup():
        state = make_state(enabled=attenuation)
        p = state.model.weight
        name = f"blocks.{stage}.0.pw_proj"
        state.prunables[0].name = name
        state.channel_pairs = {name: reconstruction.block_gram(torch.eye(8))}
        state.cfg.prune.live_stage2_cut_fraction = .5
        state.cfg.prune.live_activation_residual = True
        state.cfg.prune.minimize_signed_spend = True
        state.cfg.prune.budget_pos = state.pruner.budget_pos = .05
        state.cfg.prune.signed_spend_margin = .005
        state.cfg.prune.every = state.cfg.defrost.every = interval
        state.cfg.prune.until_offset = 2 * interval
        state.cfg.defrost.offset = 33 if interval == 64 else 69
        state.cfg.defrost.until_offset = state.cfg.prune.until_offset + state.cfg.defrost.offset
        state.optimizer.state[p].update(step=torch.tensor(1.), exp_avg=torch.zeros_like(p),
                                        exp_avg_sq=torch.full_like(p, 1.e-8))
        return state

    state = setup()
    state.step = selection_step
    state.stop = False
    state.pruner.history.extend({"step": step, "pos_sum": .001} for step in range(START, selection_step, interval))
    for _ in range(interval):
        state.model.weight.grad = torch.tensor([[.001, .002, .003, .004, .005, .006, .007, 0.]])
        state.collector.collect()
    events = []
    logger = SimpleNamespace(log=lambda step, kind, **stats: events.append((step, kind, stats)))
    hooks.prune_hook(logger, start=START, attenuation=attenuation)(state)
    assert events[0] == (selection_step, "stage2_allocation_screen", {
        "target_count": 2, "selected_count": 2 if passes else 1, "stage2_count": 0 if passes else 1,
        "stage2_limit": 1, "passed": passes,
    })
    assert state.stop is not passes
    assert state.halt.n_pruned() == (2 if passes and not attenuation else 0)
    if not passes:
        assert len(events) == 1 and state.pruner.history[-1]["step"] == selection_step - interval
        resumed = setup()
        checkpoint.load(resumed, checkpoint.save(state, tmp_path))
        assert resumed.tracker[hooks.STAGE2_ALLOCATION_STOP] == selection_step
        assert resumed.halt.n_pruned() == 0
        return

    if not attenuation:
        resumed = setup()
        checkpoint.load(resumed, checkpoint.save(state, tmp_path))
        assert resumed.halt.n_pruned() == 2
        step, kind, receipt = events[-1]
        assert (step, kind, receipt["pos_n"], receipt["stage2_count"], receipt["stage2_limit"]) == (selection_step, "prune", 2, 0, 1)
        assert resumed.pruner.history[-1]["live_stage2_cut_fraction"] == .5
        return

    advance = hooks.compensated_attenuation_hook(logger)
    advance(state)
    resumed = setup()
    checkpoint.load(resumed, checkpoint.save(state, tmp_path))
    for offset in (8, 16, 24):
        resumed.step = selection_step + offset
        advance(resumed)
    assert resumed.halt.n_pruned() == 2
    step, kind, receipt = events[-1]
    assert (step, kind) == (selection_step + 24, "prune")
    assert receipt["selection_step"] == selection_step and receipt["pos_n"] == 2
    assert (receipt["live_stage2_cut_fraction"], receipt["stage2_count"], receipt["stage2_limit"]) == (.5, 0, 1)


@pytest.mark.parametrize("negative_count, spend", [(1, .01), (0, 0.), (0, 2.1)])
def test_direct_stage2_quota_rejects_an_invalid_signed_spend_before_masking(monkeypatch, negative_count, spend):
    state = make_state(enabled=False)
    state.cfg.prune.every = 132
    state.cfg.prune.live_stage2_cut_fraction = .5
    state.step = START + 132
    state.pruner.history.append({"step": START, "pos_sum": .001})
    state.model.weight.grad = torch.ones_like(state.model.weight)
    state.collector.collect()
    selection = {"pos_n": 2, "neg_n": negative_count, "pos_sum": spend, "cut_target": 2, "budget_pos": 2.}
    monkeypatch.setattr(reconstruction, "select_edits", lambda *a, **k: ({}, selection))
    events = []
    logger = SimpleNamespace(log=lambda *a, **k: events.append(a))
    with pytest.raises(ValueError, match="verified signed budget"):
        hooks.prune_hook(logger, start=START)(state)
    assert not events and state.halt.n_pruned() == 0


def test_direct_tensor_quota_checks_selected_indices_before_masking(monkeypatch):
    state = make_state(enabled=False)
    state.cfg.prune.max_layer_cut_fraction = .5
    state.step = START + state.cfg.prune.every
    state.pruner.history.append({"step": START, "pos_sum": .001})
    state.model.weight.grad = torch.ones_like(state.model.weight)
    state.collector.collect()
    name = state.prunables[0].name
    stats = {"pos_n": 1, "neg_n": 0, "pos_sum": .01, "cut_target": 2, "budget_pos": .05,
             "max_layer_cut_fraction": .5, "layer_count_limit": 1, "layer_removed": {name: 1}}

    def select(*args, **options):
        assert options["max_layer_cut_fraction"] == .5
        return {name: {"index": torch.tensor([0, 1])}}, stats

    monkeypatch.setattr(reconstruction, "select_edits", select)
    logger = SimpleNamespace(log=lambda *a, **k: pytest.fail("Selection must fail before logging a cut"))
    with pytest.raises(ValueError, match="layer cut limit"):
        hooks.prune_hook(logger, start=START)(state)
    assert state.halt.n_pruned() == 0


def test_empty_cohort_still_consumes_one_scheduled_slot(tmp_path, monkeypatch):
    def empty(*_args, **_kwargs):
        return {}, {"pos_n": 0, "neg_n": 0, "pos_sum": 0., "cut_target": 2, "budget_pos": 2.}

    monkeypatch.setattr(reconstruction, "select_edits", empty)
    live = make_state()
    apply_opening(live)
    rows = []
    run_ticks(live, RETURN, tmp_path, rows)
    cuts = [(step, row["pos_n"], row["compensation_local_survivors"])
            for step, kind, row in rows if kind == "prune"]
    returns = [(step, row["recent_cut_step"], row["restored"]) for step, kind, row in rows
               if kind == "defrost" and step == RETURN]
    assert cuts == [(MASK, 0, 0)]
    assert returns == [(RETURN, SELECT, 0)]
    assert live.halt.n_pruned() == 1
    assert live.defroster.pending_recent is None
