import copy
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sparsify.pruning.hybrid import MIN_CUT, ROW_FLOOR, residual_choice
from sparsify.train import ce_recovery as ce
from sparsify.train import trajectory as t
from sparsify.train.holdout_diagnostics import ScoreChanges
from sparsify.train.hybrid import START, Block
from sparsify.train.lamp import FREEZE, MATCH, POLISH_AT
from sparsify.train.lamp_checkpoint import read, record

NOW = POLISH_AT - 100000
LIVE = MATCH - 4_700_000


def observations(start, live, loss=.717, top1=.815, steps=t.STEPS):
    return [{"step": start+i, "train_step": start+i, "n": 10000, "live_weights": live,
             "top1": top1, "loss": loss, "evaluator": "deterministic_eager", "micro": 64,
             "eager": False, "forward_path": "audited"} for i in (steps-500, steps-250, steps)]


def cut(ordinal, allocation=0):
    return {"requested": MIN_CUT, "stage2": 7500, "row_floor": ROW_FLOOR, "allocation": allocation,
            "groups": {"pw": 60000, "attn": 15000}, "signed_sum": .025, "ordinal": ordinal,
            "candidates": {"before_topk": 999999}}


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    worker = importlib.import_module("pruning_hybrid")
    freezer = importlib.import_module("lamp_freeze")
    for key in ("ROOT", "MODELS", "SNAPS"):
        path = tmp_path / key
        path.mkdir()
        monkeypatch.setattr(worker, key, path)
    model = torch.nn.Sequential(torch.nn.Linear(8, 4))
    parent = {"step": START, "live_weights": LIVE, "window": observations(START-5000, LIVE),
              "min_top1": .815, "mean_ce": .717, "holdout": {"loss": .717, "top1": .815}}
    parent = worker.export_model(worker.MODELS, model, parent, slot=0)
    state = t.new_state(NOW, parent)
    state.pop("anchor")
    clock = [NOW]
    mask = SimpleNamespace(live=LIVE, pending={}, total=worker.TOTAL)
    monkeypatch.setattr(worker, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(worker, "headroom", lambda *args: None)
    monkeypatch.setattr(worker, "live_count", lambda _: mask.live)

    def fake_snapshot(root, c, *args):
        c.update(slot=1-c.get("slot", 1), resume_sha256=ce.fingerprint([c["step"], mask.live]))
        record(root / "cursor.json", c)

    def rollback(c, *args):
        mask.live = worker.parent(c)["live_weights"]
        return mask

    monkeypatch.setattr(worker, "snapshot", fake_snapshot)
    monkeypatch.setattr(worker, "start_from_best", rollback)
    cursor = {"trajectory": state, "execution": t.REVISION, "execution_sha256": t.SHA,
              "policy_sha256": worker.POLICY_SHA, "experiment": worker.EXPERIMENT, "step": START,
              "best": {"frontier": parent}, "runtime": {"micro": 64, "eager": False}}
    worker.switch(cursor, t.protected_block(LIVE, 2))
    worker.enable_ce(cursor)

    def finish(loss, top1=.815, elapsed=None):
        c = read(worker.ROOT / "cursor.json")
        worker.validate_ce_cursor(c)
        block = Block(**c["stage"])
        worker.check_resume(c, mask, block)
        clock[0] += elapsed or (1200 if block.mode == "recover" else 2400)
        mask.live -= (block.cuts - len(c["cuts"])) * MIN_CUT
        c["cuts"] = [cut(i+1, c["trajectory"]["allocation"]) for i in range(block.cuts)]
        c.update(step=c["data_start"]+block.steps, offset=block.steps,
                 window=observations(c["data_start"], mask.live, loss, top1, block.steps))
        worker.finish_trajectory(c, model, model, mask, None)
        saved = read(worker.ROOT / "cursor.json")
        worker.validate_ce_cursor(saved)
        return saved

    return SimpleNamespace(worker=worker, freezer=freezer, finish=finish, clock=clock, mask=mask)


def test_one_ce_continuation_resume_exact_credit_and_separate_freeze(run):
    first = run.finish(.722, .8143)
    assert first["stage"]["mode"] == "recover"
    assert first["best"]["frontier"]["live_weights"] == LIVE
    assert first["trajectory"]["net"] == 0
    assert first["top1_only"]["provisional"] and not first["top1_only"]["passed"]
    assert first["top1_only"]["checkpoint"] != first["best"]["frontier"]["checkpoint"]
    with pytest.raises(ValueError):
        run.freezer.verify_hybrid(first["top1_only"], FREEZE)
    corrupt = copy.deepcopy(first)
    corrupt["resume_sha256"] = "0"*64
    with pytest.raises(ValueError):
        run.worker.validate_ce_cursor(corrupt)
    second = run.finish(.7206, .8143)
    assert second["stage"]["cuts"] == 1
    assert len(second["trajectory"]["ce"]["trail"]) == 2
    assert second["trajectory"]["net"] == 0
    result = run.finish(.720, .813)
    row = result["best"]["frontier"]
    assert row["live_weights"] == LIVE - 225000 and result["trajectory"]["net"] == 225000
    assert len(row["cuts"]) == 3 and result["stage"]["cuts"] == 2
    assert row["parent_step"] == START and len(row["stages"]) == 3
    assert not result["trajectory"]["ce"]["trail"]
    run.freezer.verify_hybrid(row, FREEZE)
    for field in ("snapshot_sha256", "source_sha256"):
        bad = copy.deepcopy(row)
        bad["stages"][0][field] = "d"*64
        with pytest.raises(ValueError):
            ce.validate_receipt(bad, run.worker.stage2_cap)
    for field, value in (("loss", .721), ("n", 9999), ("top1", .8129)):
        bad = copy.deepcopy(row)
        bad["stages"][-1]["window"][1][field] = value
        ce.seal(bad["stages"][-1])
        with pytest.raises(ValueError):
            ce.validate_receipt(bad, run.worker.stage2_cap)
    bad = copy.deepcopy(row)
    bad["cuts"].append(bad["cuts"][0])
    with pytest.raises(ValueError):
        ce.validate_receipt(bad, run.worker.stage2_cap)
    bad = copy.deepcopy(result)
    bad["trajectory"]["net"] *= 2
    with pytest.raises(ValueError):
        run.worker.validate_ce_cursor(bad)


def test_failed_exception_never_chains(run):
    run.finish(.722)
    run.finish(.721)
    c = run.finish(.7201)
    assert c["stage"]["mode"] == "refresh"
    assert not c["trajectory"]["ce"]["trail"]
    assert c["trajectory"]["net"] == 0 and c["best"]["frontier"]["live_weights"] == LIVE
    assert run.mask.live == LIVE
    last_gain = c["trajectory"]["last_gain"]
    assert run.finish(.723)["trajectory"]["last_gain"] == last_gain


@pytest.mark.parametrize("first,second,top1,elapsed", [
    (.721, .722, .815, 1200), (.721, .721, .815, 1200),
    (.721, .7208, .8129, 1200), (.722, .721, .815, 2500)])
def test_no_bridge_after_deterioration_accuracy_miss_or_short_budget(run, first, second, top1, elapsed):
    run.finish(first, top1)
    c = run.finish(second, top1, elapsed)
    assert not c["trajectory"]["ce"]["trail"]
    assert "slot" not in c and run.mask.live == LIVE
    assert c["trajectory"]["allocation"] == 1


def test_repair_at_boundaries_earns_full_gain_without_promotion(run):
    c = run.finish(.725, .809)
    assert c["stage"]["mode"] == "recover" and "top1_only" not in c
    result = run.finish(.720, .813)
    assert result["trajectory"]["net"] == 150000 and result["stage"]["cuts"] == 2
    assert result["trajectory"]["ce"]["streak"] == 0
    run.freezer.verify_hybrid(result["best"]["frontier"], FREEZE)


def test_growth_and_rollback_after_failed_increase(run):
    assert run.finish(.717)["stage"]["cuts"] == 2
    assert run.finish(.717)["stage"]["cuts"] == 3
    assert run.finish(.726)["stage"]["cuts"] == 2
    c = run.finish(.721)
    assert c["stage"]["mode"] == "refresh" and c["trajectory"]["allocation"] == 2
    assert c["trajectory"]["net"] == 300000


def test_reserved_slots_and_safe_legacy_midpoint_migration(run):
    worker = run.worker
    c = read(worker.ROOT / "before_ce_recovery.json")
    assert worker.free_slot(c["best"], preserve={"slot_1": 1, "slot_2": 2}) == 3
    c.update(offset=75, step=START + 75)
    worker.enable_ce(c)
    assert "ce" not in c["trajectory"]
    c.update(offset=2500, step=START + 2500, cuts=[cut(1), cut(2)], slot=0, resume_sha256="b"*64)
    worker.enable_ce(c)
    assert c["execution"] == t.CE_REVISION and c["step"] == START + 2500
    run.mask.live -= 2 * MIN_CUT
    worker.check_resume(c, run.mask, Block(**c["stage"]))
    accepted = run.finish(.717)
    assert accepted["trajectory"]["net"] == 150000


def test_empty_windows_stop_repeating_even_after_a_refresh(run):
    assert run.finish(.721, elapsed=t.LIMIT)["stage"]["mode"] == "refresh"
    result = run.finish(.719, elapsed=t.LIMIT)
    assert result["trajectory"]["last_gain"] == NOW
    assert result["trajectory"]["ce"]["disabled_reason"] == "two_empty_intervals"
    assert result["stage"]["mode"] == "prune"


def test_deadline_prevents_new_cut_and_rejects_late_export(run):
    run.clock[0] = POLISH_AT - 3100
    result = run.finish(.717)
    assert result["stage"]["mode"] == "polish"
    row = result["best"]["frontier"]
    row["accepted_at"] = FREEZE
    with pytest.raises(ValueError):
        ce.validate_receipt(row, run.worker.stage2_cap)


def test_crash_before_commit_preserves_old_resume_and_inactive_slots(run, monkeypatch):
    prior = run.finish(.722)
    monkeypatch.setattr(run.worker, "snapshot", lambda *args: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        run.finish(.721)
    assert read(run.worker.ROOT / "cursor.json") == prior
    run.worker.validate_ce_cursor(prior)
    with pytest.raises(RuntimeError):
        run.worker.free_slot({i: {"checkpoint": str(run.worker.MODELS / f"slot_{i}")} for i in range(6)})


def test_intervals_count_only_verified_gains_and_repair_time(run):
    run.finish(.722)
    run.finish(.721)
    c = run.finish(.720)
    report = ce.intervals(c["trajectory"]["ce"], NOW + 2*t.LIMIT)
    a, b = report["intervals"]
    assert a["net"] == 225000 and a["repair_seconds"] == 1200 and a["direct_rate"] == 0
    assert b["net"] == 0 and b["ce_per_million"] is None and not report["sustained"]


def test_training_residual_uses_full_victim_group_and_falls_back_on_ties():
    w = torch.tensor([[2., 1., .01, .01, 1., .5, .2, .3]])
    grad = torch.ones_like(w)*1e-6
    gram = torch.eye(4).expand(2, 4, 4).clone()
    ids, extra = torch.tensor([0, 1]), torch.tensor([4, 5])
    chosen, _, original, final, _ = residual_choice(w, ids, extra, grad, gram, gram)
    assert set(chosen.tolist()) == {4, 5} and original == 5 and final == 1.25
    same, _, _, _, _ = residual_choice(w, chosen, ids, grad, gram, gram)
    assert torch.equal(same, chosen)


def test_observer_uses_existing_predictions_and_preserves_raw_ce(tmp_path):
    parent = {"step": 42, "model_sha256": "a"*64, "checkpoint": str(tmp_path / "slot_2")}
    labels = torch.tensor([0, 1, 0])

    def observe(scores):
        logits = torch.tensor(scores)
        observer = ScoreChanges()
        observer(logits, labels, logits.topk(2).indices)
        ce_loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
        result = {"ce": ce_loss, "losses": ce_loss, "loss": float(ce_loss.mean())}
        vectors = observer.consume(result, tmp_path, parent)
        assert result["loss"] == float(ce_loss.mean()) and "ce" not in result
        return vectors, result["changes"]

    previous, base = observe([[2., 0.], [3., 1.], [1., 0.]])
    assert base["reference_step"] is None
    ScoreChanges.save(tmp_path, parent, previous)
    _, changes = observe([[0., 2.], [0., 1.], [3., 0.]])
    assert changes["flips"] == 2 and changes["lost"] == changes["gained"] == 1
    assert changes["reference_step"] == 42 and changes["delta_margin"] > 0
    parent["model_sha256"] = "b"*64
    assert observe([[2., 0.], [3., 1.], [1., 0.]])[1]["reference_step"] is None


@pytest.mark.parametrize("rerank", [False, True])
def test_one_complete_fade_rechecks_the_selected_ids(monkeypatch, rerank):
    from sparsify.pruning import hybrid as edit
    from sparsify.pruning.lamp import LampMask

    monkeypatch.setattr(edit, "MIN_CUT", 100)
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Identity()] * 3 + [
        torch.nn.Sequential(*(torch.nn.Conv2d(129, 32, 1, bias=False) for _ in range(12)))
    ])
    opt = torch.optim.AdamW(model.parameters(), fused=False)
    for param in model.parameters():
        param.data.uniform_(.01, .1)
        param.grad = torch.full_like(param, 1e-5)
        opt.state[param] = {"step": torch.tensor(75.), "exp_avg_sq": torch.full_like(param, 1e-9)}
    mask = LampMask(model)
    live = mask.live
    selector = edit.SignedWindow(mask)
    gram = torch.eye(64).expand(3, 64, 64).clone()
    gram[:, 1, 0] = gram[:, 0, 1] = .25
    scales = {i.name: (torch.ones(129), None, gram, gram) for i in selector.items}
    for _ in range(edit.GATHER):
        selector()
    info = selector.select(mask, opt, scales, 100, True, .10, ordinal=1, rerank=rerank)
    assert info["rerank"] == rerank and info["residual_before"] >= info["residual_after"]
    assert sum(v["removed"] for v in info["projections"].values()) == 100
    actual = sum(float((p.detach().view(-1)[mask.pending[n]] * 1e-5).sum())
                 for n, p in model.named_parameters() if n in mask.pending)
    assert actual == pytest.approx(info["signed_sum"], rel=2e-6)
    for remaining in range(edit.FADE, 0, -1):
        selector.transfer(remaining)
        mask.fade(remaining)
    assert not mask.pending and not selector.transfers and mask.live == live-100
    for item in selector.items:
        active = item.param.flatten(1).ne(0)
        assert active.any(0).all() and active[:, -1].all() and (active.sum(1) >= 128).all()


def test_expensive_reranking_switches_off_only_after_two_slow_blocks():
    state = t.new_state(NOW, {})
    state.pop("anchor")
    parent = {"live_weights": LIVE, "window": observations(START, LIVE), "min_top1": .815, "mean_ce": .717}
    ce.initialize(state, parent, NOW, NOW)
    for i in (1, 2):
        node = {"step": i, "schedule": {"mode": "prune"}, "live_weights": LIVE-150000,
                "cuts": [{"rerank": True, "rerank_seconds": 200}]}
        ce.plan(state, node, {"passed": False, "reason": "interrupted"}, parent, NOW+i*2500)
        assert state["ce"]["ranking"] is (i == 1)
    assert state["ce"]["disabled_reason"] == "reranking_cost"


def test_resealed_unqualified_chain_cannot_hide_a_missed_floor(run):
    run.finish(.722)
    run.finish(.721)
    row = run.finish(.718)["best"]["frontier"]
    nodes = row["stages"]
    nodes[0]["window"][1]["top1"] = .8129
    for idx, stage in enumerate(nodes):
        if idx:
            stage["source_sha256"] = nodes[idx-1]["receipt_sha256"]
        ce.seal(stage)
    with pytest.raises(ValueError, match="Unqualified intermediate"):
        ce.validate_receipt(row, run.worker.stage2_cap)


def test_current_window_warning_and_two_nonoverlapping_targets():
    w = {"min_top1": .8137, "window": observations(START, LIVE, .716)}
    assert ce.warning(w)["protect"]
    w["min_top1"] = .815
    w["window"][0]["loss"] = .718624
    assert ce.warning(w)["protect"]
    w["window"][0]["loss"] = .71862
    assert not ce.warning(w)["protect"]
    timeline = [{"start": NOW+(i-1)*t.LIMIT, "t": NOW+i*t.LIMIT, "mode": "prune",
                 "gain": 300000, "min_top1": .815, "max_ce": .719, "direct": True, "frontier_ce": .718}
                for i in (1, 2)]
    info = {"timeline": timeline, "start": NOW, "initial_ce": .717}
    report = ce.intervals(info, NOW+2*t.LIMIT)
    assert report["sustained"] and all(r["net"] == 300000 for r in report["intervals"])
    assert not ce.intervals(info, NOW+2*t.LIMIT-1)["sustained"]
