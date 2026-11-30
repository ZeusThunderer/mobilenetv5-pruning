import importlib
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sparsify.models.params import prunable
from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner


@pytest.fixture
def policy(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_bounded")


def test_retry_halves_the_realized_count_and_signed_spend(policy):
    events = [{"pos_n": n, "pos_sum": s} for n, s in [(297038, .00599), (276682, .00598)]]
    dose = policy.smaller_dose(events, {"target": 605889, "budget": .006, "risk_cap": .000025})
    assert dose == {"target": 138341, "budget": .00299, "risk_cap": .000025}


def test_tiny_acceptance_and_no_new_acceptance_leave_rolling_hour_stalled(policy):
    rows = [{"accepted_at": t, "live_weights": n} for t, n in [(0, 100000), (3500, 99999)]]
    snapshot = policy.hourly_pace(rows, 3601, 200000, 7201)
    assert snapshot["net"] == 1 and snapshot["stalled"]
    assert policy.hourly_pace(rows, 7101, 200000, 10701)["net"] == 0


def tiny_state():
    model = nn.Sequential(nn.Linear(4, 2, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[.2, 1., 1., 1.], [.4, .8, 1., 1.]]))
    items = prunable(model)
    params = [x.param for x in items]
    halt = HaltWeights(params)
    collector = GradientsCollector(params, beta=0)
    collector.grads[0].fill_(.01)
    optimizer = torch.optim.AdamW(params)
    optimizer.state[params[0]] = {"step": torch.tensor(100.), "exp_avg_sq": torch.full_like(params[0], .001)}
    return SimpleNamespace(model=model, prunables=items, halt=halt, collector=collector, optimizer=optimizer,
                           pruner=SignedPruner(.02, noise_floor=1e-8), tracker={}, removed_since_defrost=0, step=42)


def test_shared_cut_compensates_correlated_inputs_and_applies_once():
    from sparsify.pruning import reconstruction as rec

    plain, fitted = tiny_state(), tiny_state()
    x = torch.tensor([[1., 2., 0., 0.], [-1., -2., 0., 0.]])
    layout = {"0.weight": rec.channel_pairs(rec.block_gram(x), 4)}
    edits, stats = rec.select_edits(plain, layout, 2, 1.)
    target = plain.model(x).detach()
    for state, method in [(plain, "direct"), (fitted, "compensated")]:
        rec.apply_initial(state, layout, edits, stats, method, "test", resume=False)
        weight = state.halt.params[0].detach().clone()
        rec.apply_initial(state, layout, edits, stats, method, "test", resume=True)
        assert torch.equal(state.halt.params[0], weight)
        assert state.halt.n_pruned() == state.removed_since_defrost == 2
    assert torch.equal(plain.halt.masks[0], fitted.halt.masks[0])
    assert (fitted.model(x) - target).abs().max() < .02 * (plain.model(x) - target).abs().max()
    with pytest.raises(ValueError):
        rec.apply_initial(fitted, layout, edits, stats, "direct", "test", resume=True)


def test_stale_survivor_fails_before_any_weight_is_modified():
    from sparsify.pruning import reconstruction as rec

    state = tiny_state()
    layout = {"0.weight": rec.channel_pairs(rec.block_gram(torch.ones(8, 4)), 4)}
    edits, stats = rec.select_edits(state, layout, 2, 1.)
    edits["0.weight"]["survivor_value"][-1] += 1
    before = state.halt.params[0].detach().clone()
    with pytest.raises(ValueError):
        rec.apply_initial(state, layout, edits, stats, "compensated", "test", resume=False)
    assert torch.equal(before, state.halt.params[0]) and state.halt.n_pruned() == 0


def test_unaffordable_target_keeps_finite_risk_and_protected_donors():
    from sparsify.pruning import reconstruction as rec

    state = tiny_state()
    state.halt.protect[0][0, 1] = 4
    state.pruner.budget_pos = .005
    layout = {"0.weight": rec.channel_pairs(rec.block_gram(torch.ones(8, 4)), 4)}
    edits, stats = rec.select_edits(state, layout, 50, .045)
    assert stats["pos_rms_ceiling"] <= .045
    assert stats["pos_n"] == 1 and stats["pos_sum"] <= .005
    rec.apply_initial(state, layout, edits, stats, "direct", "test", resume=False)
    assert not state.halt.masks[0][0].any()


def test_promotion_needs_two_wins_and_retires_failed_doses_across_restart(policy, tmp_path):
    now = time.time()
    dose = {"target": 100, "budget": .003, "risk_cap": .001}
    failed = {"target": 125, "budget": .00375, "risk_cap": .00125}
    prev = {"bounded": True, "active": "direct", "wins": 1, "dose": dose, "last_comparison": now, "failures": [],
            "risk_limited": True}
    state = {"cycle": 2, "accepted_at": now - 5, "live_weights": 200000, "checkpoint": "parent", "deadline_policy": prev}
    compute = SimpleNamespace(deadline=now + 7200)
    directory = tmp_path / "c"; directory.mkdir()
    settings = {"prunable_weights": 400000}
    first = policy.cycle_plan(tmp_path, directory, state, settings, compute)
    assert first["methods"] == ["direct"] and first["dose"] == dose and not first["compare"]
    prev["wins"] = 2
    prev["failures"] = [{"method": "direct", "dose": failed, "live": state["live_weights"]}]
    assert policy.cycle_plan(tmp_path, directory, state, settings, compute) == first
    other = tmp_path / "next"; other.mkdir()
    larger = policy.cycle_plan(tmp_path, other, state, settings, compute)
    assert larger["methods"] == ["compensated"] and larger["compare"]
    assert larger["dose"] == failed


@pytest.mark.parametrize("alarm", [False, True])
def test_campaign_switches_from_partial_legacy_and_publishes_matched_result_once(policy, tmp_path, monkeypatch, alarm):
    fast = importlib.import_module("fast_pruning")
    deadline = importlib.import_module("pruning_deadline")
    meter = importlib.import_module("pruning_compute")
    calls = []

    def endpoint(name, step, ratio, *, method=None):
        run = tmp_path / name
        cp = run / "ckpt" / f"step_{step:08d}"
        cp.mkdir(parents=True)
        for component in ("model", "optimizer", "scheduler", "collector", "halt", "pruner", "defroster"):
            (cp / f"{component}.pt").write_bytes(b"ok")
        policy.record(cp / "meta.json", {"step": step, "tracker": {
            fast.RECOVERY_DECISION: {"status": "passed", "offset": -250, "censored": False}}})
        rows = [{"kind": "holdout", "step": s, "loss": .681, "top1": .84} for s in range(step-500, step+1, 250)]
        rows.append({"kind": "sparsity", "step": step, "compression": ratio})
        if method:
            rows.extend({"kind": "prune", "step": 4000 + 132 * j, "method": method, "pos_n": 12, "pos_sum": .002,
                         "first_mask_sha256": "digest" if j == 0 else None, "pos_limit": "target",
                         "pos_rms_ceiling": .00001} for j in range(8))
        (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        return cp

    parent = endpoint("fast_c001", 4000, 1.25)
    state = {"initial": str(parent), "checkpoint": str(parent), "step": 4000, "cycle": 1, "budget": .1,
             "compression": 1.25, "cycle_compute_seconds": 1400, "net_removed": 2000, "live_weights": 80000,
             "accepted_at": time.time() - 3800, "wall_start": time.time() - 5200}
    first = tmp_path / "cycle_001"; first.mkdir()
    second = tmp_path / "cycle_002"; second.mkdir()
    policy.record(first / "accepted.json", state)
    policy.record(tmp_path / "accepted.json", state)
    settings = {"mode": "moving", "bounded_pruning": True, "deadline_adaptive": True, "max_loss": .69,
                "min_top1": .835, "dynamic_recovery": {"max_steps": 1750}, "recovery_profile": "baseline",
                "training_lr": 1.5e-5, "extension_lr": 7.5e-6, "prunable_weights": 100000}
    policy.record(tmp_path / "settings.json", settings)
    policy.record(second / "settings.json", {"deadline_adaptive": True})
    policy.record(second / "deadline_plan.json", {"active": "legacy"})
    dose = {"target": 30, "budget": .003, "risk_cap": .000025}
    if alarm:
        state["deadline_policy"] = {"bounded": True, "active": "direct", "wins": 1, "last_comparison": time.time()-7200,
                                    "failures": [], "dose": dose}
        policy.record(first / "accepted.json", state)
        policy.record(tmp_path / "accepted.json", state)
        ticks = iter([False, False, True])
        monkeypatch.setattr(policy, "hour_at", lambda *args: {"stalled": next(ticks, True), "on_pace": False})
    monkeypatch.setattr(policy, "bootstrap", lambda *_: (dose, {"failed_cycle": 1}))
    monkeypatch.setattr(policy, "prepare_pack", lambda *args: {"pack": "shared.pt", "sha256": "digest", "risk_cap": dose["risk_cap"]})

    def recover(name, root, source, anchor, recipe, budget, horizon, **kwargs):
        assert source == parent
        if "regular" in name:
            calls.append("regular")
            assert policy.PACE_INTERRUPT.get()()
            raise InterruptedError("service died after durable alarm and before worker exit")
        method = recipe["bounded_cut"]["method"]
        calls.append(method)
        cp = endpoint(name, anchor + 1750, 1.30 if method == "direct" else 1.40, method=method)
        return cp, anchor + 1750, cp.parents[1], "base_accepted"

    def control(name, root, source, selection, start, steps, **kwargs):
        calls.append("control")
        assert source == parent and selection is None and steps == 1750
        return endpoint(name, start + steps, 1.25)

    def interrupt(path, result):
        if path == tmp_path / "accepted.json":
            raise InterruptedError
        policy.record(path, result)

    monkeypatch.setattr(deadline, "recover_in_process", recover)
    monkeypatch.setattr(policy, "train", control)
    monkeypatch.setattr(fast, "record", interrupt)
    with meter.ComputeBudget(tmp_path / "ledger.json", 3600, deadline=time.time()+18000) as compute:
        if alarm:
            with pytest.raises(InterruptedError, match="durable alarm"):
                fast.campaign(parent, tmp_path, 2, compute=compute)
            assert policy.read(second / "bounded_transition.json")["source"] == str(parent)
            assert policy.read(tmp_path / "accepted.json") == state
        with pytest.raises(InterruptedError):
            fast.campaign(parent, tmp_path, 2, compute=compute)
        saved = policy.read(second / "accepted.json")
        assert saved["deadline_policy"]["bounded"] and saved["deadline_policy"]["comparison_complete"]
        assert saved["calendar_weights_per_hour"] < saved["accepted_weights_per_hour"]
        assert policy.read(tmp_path / "accepted.json") == state
        monkeypatch.setattr(fast, "record", policy.record)
        fast.campaign(parent, tmp_path, 2, compute=compute)
    assert calls == (["regular"] if alarm else []) + ["direct", "control", "compensated"]
    assert policy.read(tmp_path / "accepted.json") == saved
    assert parent.is_dir() and (tmp_path / "bounded_pruning/rollback/ckpt" / parent.name / "optimizer.pt").is_file()
    assert len(list(second.glob("*_pair.json"))) == 2


def test_running_trainer_yields_at_heartbeat_without_new_checkpoint(policy):
    campaign = importlib.import_module("pruning_campaign")
    class Process:
        terminated = False

        def wait(self, timeout):
            if not self.terminated:
                assert timeout == 60
                raise subprocess.TimeoutExpired("trainer", timeout)
            return 0

        def terminate(self):
            self.terminated = True

    process = Process()
    with pytest.raises(policy.PaceInterrupt):
        campaign.wait_training(process, 1200, lambda: True)
    assert process.terminated


def test_risk_ineligible_lower_cost_member_can_still_be_a_survivor():
    from sparsify.pruning import reconstruction as rec

    state = tiny_state()
    w = state.halt.params[0]
    state.optimizer.state[w]["exp_avg_sq"][0, 0] = 100
    state.halt.protect[0][1] = 2
    x = torch.tensor([[1., 2., 0., 0.]])
    layout = {"0.weight": rec.channel_pairs(rec.block_gram(x), 4)}
    edits, stats = rec.select_edits(state, layout, 2, .2)
    assert stats["pos_n"] == 1 and edits["0.weight"]["index"].tolist() == [1]
