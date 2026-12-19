"""The fast campaign keeps an accepted checkpoint and halves a failed budget."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def campaign_files(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    fast = importlib.import_module("fast_pruning")
    run_root = tmp_path / "runs"
    run_root.mkdir()
    monkeypatch.setattr(fast, "RUNS", run_root)
    monkeypatch.setattr(fast, "check_resources", lambda _: None)
    source = tmp_path / "source"
    source.mkdir()
    (source / "meta.json").write_text('{"step": 170000}')
    root = tmp_path / "campaign"

    def fresh(source, work, cycle, per_class):
        gradient = work / "grads/fresh.pt"
        gradient.parent.mkdir(parents=True, exist_ok=True)
        gradient.touch()
        return gradient

    budgets = []
    recoveries = {}
    training_calls = []

    def select(source, gradient, work, budget, count, *, images):
        budgets.append((budget, images))
        path = work / "selection.json"
        path.touch()
        return path

    def train(name, root, source, selection, step, steps):
        training_calls.append((name, source))
        loss = recoveries.get(name, 0.66)
        if isinstance(loss, Exception):
            raise loss
        run = root / name
        run.mkdir(exist_ok=True)
        link = run_root / name
        if not link.exists():
            link.symlink_to(run)
        endpoint = run / "ckpt" / f"step_{step + steps:08d}"
        endpoint.mkdir(parents=True, exist_ok=True)
        rows = [
            {"step": s, "kind": "holdout", "loss": loss, "top1": 0.84}
            for s in (step + steps - 500, step + steps - 250, step + steps)
        ]
        rows.append({"step": step + steps, "kind": "sparsity", "compression": 1.1})
        (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
        return endpoint

    monkeypatch.setattr(fast, "ensure_gradient", fresh)
    monkeypatch.setattr(fast, "ensure_selection", select)
    monkeypatch.setattr(fast, "train", train)
    return fast, source, root, budgets, recoveries, training_calls


def test_fast_campaign_reuses_gradient_and_accepts_smaller_cut(campaign_files):
    fast, source, root, budgets, recoveries, _ = campaign_files
    recoveries.update(fast_c001_a0=0.68, fast_c001_a0_ext=0.68)
    fast.campaign(source, root, 1)
    accepted = json.loads((root / "accepted.json").read_text())
    assert accepted["budget"] == 0.0316228 / 2
    assert budgets == [(0.0316228, 400000), (0.0316228 / 2, 400000)]
    assert Path(accepted["checkpoint"]).exists()
    assert not (root / "fast_c001_a0/ckpt").exists()


def test_fixed_mask_lineage_accepts_natural_zero_regrowth_and_rejects_replaced_bits(campaign_files):
    fast, _, root, *_ = campaign_files

    def save(name, step, mask, weights, parent=None):
        run = root / name
        checkpoint = run / "ckpt" / f"step_{step:08d}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "meta.json").write_text(json.dumps({"step": step}))
        torch.save({"masks": [torch.tensor(mask)]}, checkpoint / "halt.pt")
        torch.save({"weight": torch.tensor(weights)}, checkpoint / "model.pt")
        for component in ("optimizer", "scheduler"):
            (checkpoint / f"{component}.pt").touch()
        recipe = {key: {"enabled": False} for key in ("collector", "prune", "defrost")}
        recipe["init"] = {key: None for key in ("damage", "selection", "selection_offsets", "attenuation_steps", "exchange_reserve")}
        recipe["init"]["ckpt"] = str(parent)
        (run / "config.json").write_text(json.dumps(recipe))
        compression = len(weights) / sum(w != 0 for w in weights)
        (run / "metrics.jsonl").write_text(json.dumps({"kind": "sparsity", "step": step, "compression": compression}) + "\n")
        return checkpoint

    parent = save("accepted", 100, [True, False, False], [0., 0., 1.])
    control = save("control", 350, [True, False, False], [0., .1, 1.], parent)
    swapped = save("wrong_control", 350, [False, True, False], [0., 0., 1.], parent)
    state = {"checkpoint": str(parent), "step": 100, "compression": 3.}

    assert fast.verify_control_anchor(root, state, control) == 350
    with pytest.raises(ValueError, match="changed the accepted mask"):
        fast.verify_control_anchor(root, state, swapped)


@pytest.mark.parametrize("deadline", [None, 20_000])
def test_throughput_review_uses_the_same_clock_for_progress_and_target(campaign_files, deadline):
    fast, _, root, *_ = campaign_files
    root.mkdir()
    fast.record(root / "settings.json", {"recovery_profile": "low", "prunable_weights": 1000})
    fast.record(root / "accepted.json", {"cycle": 1, "compression": 1000 / 800})
    compute = SimpleNamespace(deadline=deadline, occupied_seconds=100.)
    initial_remaining = 19_000. if deadline else 19_900.
    assert fast.review_progress(root, compute, initial_remaining)["net_per_hour"] is None

    fast.record(root / "accepted.json", {"cycle": 2, "compression": 1000 / 700})
    compute.occupied_seconds = 500. if deadline else 7300.
    remaining = 10_000. if deadline else 12_700.
    review = fast.review_progress(root, compute, remaining)
    assert review["cycle"] == 2
    assert review["net_per_hour"] == pytest.approx(40. if deadline else 50.)
    assert review["required_per_hour"] == pytest.approx(650 * 3600 / remaining)
    assert review["occupied_seconds"] == compute.occupied_seconds

    if deadline:
        # A pause spends calendar allocation while the occupied clock and the mask stay put.
        stalled = fast.review_progress(root, compute, 2800.)
        assert stalled["sampled_at"] == 17_200.
        assert stalled["net_per_hour"] == 0
        assert len(list((root / "throughput_reviews").glob("*.json"))) == 3


def test_calendar_review_opens_a_baseline_without_reusing_a_legacy_gpu_rate(campaign_files):
    fast, _, root, *_ = campaign_files
    root.mkdir()
    fast.record(root / "settings.json", {"recovery_profile": "low", "prunable_weights": 1000})
    fast.record(root / "accepted.json", {"cycle": 8, "compression": 1000 / 700})
    legacy = {"cycle": 7, "live_weights": 800, "occupied_seconds": 900., "net_per_hour": 120.}
    fast.record(root / "throughput_review.json", legacy)
    journal = root / "throughput_reviews"
    journal.mkdir()
    fast.record(journal / "000000900.json", legacy)

    compute = SimpleNamespace(deadline=20_000, occupied_seconds=1000.)
    review = fast.review_progress(root, compute, 10_000.)
    assert review["cycle"] == 8 and review["sampled_at"] == 10_000.
    assert review["net_per_hour"] is None
    assert json.loads((journal / "000000900.json").read_bytes()) == legacy
    assert len(list(journal.glob("*.json"))) == 2


def save_settings(path, budget, images=400000):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "budget": budget,
                "images": images,
                "max_count": 3000000,
                "max_loss": 0.675,
                "min_top1": 0.835,
            }
        )
    )


def seed_legacy_cursor(source, root):
    save_settings(root / "settings.json", 0.05)
    save_settings(root / "cycle_007/settings.json", 0.05)
    (root / "accepted.json").write_text(
        json.dumps(
            {
                "initial": str(source),
                "cycle": 7,
                "step": 170000,
                "checkpoint": str(source),
                "budget": 0.0125,
                "compression": 1.1,
            }
        )
    )


@pytest.mark.parametrize("has_started", [False, True])
def test_fast_campaign_migrates_only_unstarted_legacy_settings(
    campaign_files, has_started
):
    fast, source, root, budgets, _, _ = campaign_files
    seed_legacy_cursor(source, root)
    work = root / "cycle_008"
    save_settings(work / "settings.json", 0.05)
    if has_started:
        (work / "attempt_0").mkdir()

    fast.campaign(source, root, 8)

    expected_budget = 0.05 if has_started else 0.0125
    assert budgets == [(expected_budget, 400000)]
    assert json.loads((work / "settings.json").read_text())["budget"] == expected_budget
    assert json.loads((root / "settings.json").read_text())["budget"] == 0.05


def test_fast_campaign_raises_by_half_after_two_first_attempt_acceptances(
    campaign_files,
):
    fast, source, root, budgets, _, _ = campaign_files
    seed_legacy_cursor(source, root)

    fast.campaign(source, root, 12)

    assert [budget for budget, _ in budgets] == pytest.approx(
        [0.0125, 0.0125, 0.01875, 0.01875, 0.028125]
    )


def test_fast_campaign_tries_capped_raise_then_falls_back_after_extension_stop(
    campaign_files,
):
    fast, source, root, budgets, recoveries, calls = campaign_files
    save_settings(root / "settings.json", 0.08)
    recoveries.update(
        fast_c003_a0=0.68,
        fast_c003_a0_ext=RuntimeError("fast_c003_a0_ext: safety stop recorded"),
    )
    fast.campaign(source, root, 2)
    parent = json.loads((root / "accepted.json").read_text())["checkpoint"]

    fast.campaign(source, root, 4)

    assert budgets == [
        (0.08, 400000),
        (0.08, 400000),
        (0.1, 400000),
        (0.08, 400000),
        (0.08, 400000),
    ]
    assert ("fast_c003_a1", Path(parent)) in calls
    decision = json.loads((root / "cycle_003/attempt_0/result.json").read_text())
    assert decision["reason"] == "extension_safety_stop"
    accepted = json.loads((root / "accepted.json").read_text())
    assert accepted["cycle"] == 4
    assert Path(accepted["checkpoint"]).is_dir()


def test_fast_campaign_restarts_from_recorded_rejection_and_applies_next_operator_budget(
    campaign_files,
):
    fast, source, root, budgets, recoveries, calls = campaign_files
    recoveries.update(
        fast_c001_a0=RuntimeError("fast_c001_a0: safety stop recorded"),
        fast_c001_a1=RuntimeError("interrupted during retry"),
    )
    with pytest.raises(RuntimeError, match="interrupted during retry"):
        fast.campaign(source, root, 1)
    assert not (root / "accepted.json").exists()
    save_settings(root / "settings.json", 0.025, images=100000)
    del recoveries["fast_c001_a1"]

    fast.campaign(source, root, 3)

    assert budgets == [
        (0.0316228, 400000),
        (0.0158114, 400000),
        (0.0158114, 400000),
        (0.025, 100000),
        (0.025, 100000),
    ]
    assert calls.count(("fast_c001_a0", source)) == 1
    assert json.loads((root / "cycle_002/settings.json").read_text())["budget"] == 0.025


def test_fast_campaign_exhaustion_retains_accepted_cursor(campaign_files):
    fast, source, root, budgets, recoveries, _ = campaign_files
    seed_legacy_cursor(source, root)
    before = (root / "accepted.json").read_text()
    for attempt in range(3):
        recoveries[f"fast_c008_a{attempt}"] = RuntimeError("safety stop recorded")

    with pytest.raises(RuntimeError, match="failed three budgets"):
        fast.campaign(source, root, 8)

    assert budgets == [(0.0125, 400000), (0.00625, 400000), (0.003125, 400000)]
    assert (root / "accepted.json").read_text() == before
    assert source.is_dir()
    assert fast.run_campaign(source, root, 8) == 20
    assert json.loads((root / "status.json").read_text())["state"] == "quality_stop"
    assert budgets == [(0.0125, 400000), (0.00625, 400000), (0.003125, 400000)]


def test_controller_reload_waits_for_the_accepted_checkpoint_boundary(campaign_files, monkeypatch):
    fast, source, root, _, _, calls = campaign_files
    marker = root / "controller-reload"
    cleanup = fast.cleanup_cycle
    monkeypatch.setenv("SPARSIFY_CONTROLLER_GENERATION", "first")

    def request_after_acceptance(directory, chosen, milestone):
        cleanup(directory, chosen, milestone)
        assert Path(json.loads((root / "accepted.json").read_text())["checkpoint"]).is_dir()
        marker.write_text("second\n")

    monkeypatch.setattr(fast, "cleanup_cycle", request_after_acceptance)
    assert fast.run_campaign(source, root, 2) == fast.CONTROLLER_RELOAD_EXIT
    first = json.loads((root / "accepted.json").read_text())
    assert first["cycle"] == 1 and not (root / "cycle_002").exists()
    status = json.loads((root / "status.json").read_text())
    assert status["state"] == "running" and status["controller_generation"] == "first"
    count = len(calls)
    monkeypatch.setenv("SPARSIFY_CONTROLLER_GENERATION", "second")
    assert fast.run_campaign(source, root, 2) == 0
    assert json.loads((root / "accepted.json").read_text())["cycle"] == 2
    assert json.loads((root / "status.json").read_text())["controller_generation"] == "second"
    assert all(name.startswith("fast_c002_") for name, _ in calls[count:])


def test_fast_campaign_continues_and_retains_first_twentyfold_checkpoint(
    campaign_files, monkeypatch
):
    fast, source, root, _, _, calls = campaign_files
    ratios = {172000: 19.9, 174000: 20.0, 176000: 21.0, 178000: 22.0}
    monkeypatch.setattr(fast, "compression", lambda run, step: ratios[step])

    assert fast.run_campaign(source, root, 3) == 0
    accepted = json.loads((root / "accepted.json").read_text())
    assert accepted["cycle"] == 3
    assert json.loads((root / "status.json").read_text())["state"] == "cycle_limit"
    milestone = json.loads((root / "milestone_20x.json").read_text())
    assert milestone == json.loads((root / "cycle_002/accepted.json").read_text())
    assert Path(milestone["checkpoint"]).is_dir()
    assert not (root / "fast_c001_a0/ckpt").exists()

    assert fast.run_campaign(source, root, 4) == 0
    latest = json.loads((root / "accepted.json").read_text())
    assert latest["compression"] == 22.0
    assert ("fast_c004_a0", Path(accepted["checkpoint"])) in calls
    assert json.loads((root / "milestone_20x.json").read_text()) == milestone
    assert Path(milestone["checkpoint"]).is_dir()
    assert Path(latest["checkpoint"]).is_dir()
    assert not Path(accepted["checkpoint"]).exists()


def test_fast_campaign_preserves_legacy_twentyfold_cursor_on_resume(
    campaign_files, monkeypatch
):
    fast, source, root, _, recoveries, _ = campaign_files
    fast.campaign(source, root, 1)
    cursor = root / "accepted.json"
    old = json.loads(cursor.read_text())
    old["compression"] = 20.2
    fast.record(cursor, old)
    monkeypatch.setattr(fast, "compression", lambda run, step: 20.8)
    for attempt in range(3):
        recoveries[f"fast_c003_a{attempt}"] = RuntimeError("safety stop recorded")

    assert fast.run_campaign(source, root, 3) == 20
    assert json.loads((root / "status.json").read_text())["state"] == "quality_stop"
    assert json.loads((root / "milestone_20x.json").read_text()) == old
    assert Path(old["checkpoint"]).is_dir()
    latest = json.loads(cursor.read_text())
    assert latest["cycle"] == 2
    assert Path(latest["checkpoint"]).is_dir()


def test_fast_campaign_compute_limit_leaves_accepted_checkpoint(campaign_files):
    fast, source, root, budgets, _, _ = campaign_files
    fast.campaign(source, root, 1)
    cursor = (root / "accepted.json").read_text()
    compute = fast.ComputeBudget(root / "compute.json", 60, initial_charge_seconds=55)

    assert fast.run_campaign(source, root, 3, compute=compute, attempt_seconds=10) == 0
    assert budgets == [(0.0316228, 400000)]
    assert json.loads((root / "status.json").read_text())["state"] == "compute_limit"
    assert (root / "accepted.json").read_text() == cursor
    assert Path(json.loads(cursor)["checkpoint"]).is_dir()


def test_temporary_resource_wait_keeps_cursor_and_releases_compute_lease(
    campaign_files, monkeypatch
):
    fast, source, root, *_ = campaign_files
    seed_legacy_cursor(source, root)
    before = (root / "accepted.json").read_text()

    def unavailable(_):
        raise fast.ResourceUnavailable("Less than 24 GiB free")

    monkeypatch.setattr(fast, "check_resources", unavailable)
    ledger = root / "compute.json"
    assert (
        fast.run_campaign(source, root, 8, compute=fast.ComputeBudget(ledger, 100))
        == 75
    )
    assert json.loads((root / "status.json").read_text())["state"] == "resource_wait"
    assert (root / "accepted.json").read_text() == before
    with fast.ComputeBudget(ledger, 100) as budget:
        assert budget.remaining_seconds > 0


def test_fast_campaign_measures_net_rate_including_rejection(
    campaign_files, monkeypatch
):
    fast, source, root, _, recoveries, _ = campaign_files
    seed_legacy_cursor(source, root)
    settings = root / "settings.json"
    fast.record(settings, json.loads(settings.read_text()) | {"prunable_weights": 1000})
    recoveries["fast_c008_a0"] = RuntimeError("safety stop recorded")
    monkeypatch.setattr(fast, "compression", lambda *_: 1.25)
    ticks = iter((500, 490, 470))

    class MeasuredTime:
        def checkpoint(self):
            return next(ticks)

    fast.campaign(source, root, 8, compute=MeasuredTime())

    accepted = json.loads((root / "accepted.json").read_text())
    assert accepted["live_weights"] == 800
    assert accepted["net_removed"] == 109
    assert accepted["cycle_compute_seconds"] == 30
    assert accepted["accepted_weights_per_hour"] == 109 * 3600 / 30


def test_moving_campaign_refreshes_inside_training_and_rejects_no_net_cut(
    campaign_files, monkeypatch
):
    fast, source, root, _, _, _ = campaign_files
    seed_legacy_cursor(source, root)
    settings = root / "settings.json"
    fast.record(
        settings,
        {"mode": "moving", "budget": 0.05, "max_loss": 0.675, "min_top1": 0.835},
    )
    old_train = fast.train
    used = []

    def moving_train(name, root, source, selection, step, steps, *, moving_budget):
        assert selection is None
        used.append(moving_budget)
        return old_train(name, root, source, selection, step, steps)

    def offline_gradient(*args):
        pytest.fail("Moving-mask cycles reuse their training gradients")

    monkeypatch.setattr(fast, "train", moving_train)
    monkeypatch.setattr(fast, "ensure_gradient", offline_gradient)
    monkeypatch.setattr(
        fast, "compression", lambda run, step: 1.1 if run.name.endswith("_a0") else 1.12
    )

    fast.campaign(source, root, 8)

    assert used == [0.0125, 0.00625]
    decision = json.loads((root / "cycle_008/attempt_0/result.json").read_text())
    assert decision["reason"] == "no_net_pruning"
    assert json.loads((root / "accepted.json").read_text())["compression"] == 1.12


def test_moving_campaign_keeps_a_budget_that_meets_the_observed_rate(campaign_files):
    fast, source, root, _, _, _ = campaign_files
    seed_legacy_cursor(source, root)
    settings = root / "settings.json"
    fast.record(settings, {"mode": "moving", "budget": 0.05})
    state = json.loads((root / "accepted.json").read_text()) | {
        "accepted_weights_per_hour": 2e6,
        "required_weights_per_hour": 1.5e6,
        "budget_controller": {"operator_budget": 0.05, "first_attempt_acceptances": 2},
    }
    work = root / "cycle_008"
    assert fast.effective_settings(root, work, state)["budget"] == 0.0125
    state["accepted_weights_per_hour"] = 1e6
    assert fast.effective_settings(root, work, state)["budget"] == pytest.approx(
        0.01875
    )


def test_adaptive_budget_reviews_weighted_time_across_three_cycles(campaign_files):
    fast, source, root, _, _, _ = campaign_files
    seed_legacy_cursor(source, root)
    fast.record(
        root / "settings.json",
        {"mode": "moving", "adaptive_recovery": True, "budget": 0.05},
    )
    state = json.loads((root / "accepted.json").read_text()) | {
        "accepted_weights_per_hour": 800000,
        "required_weights_per_hour": 1500000,
        "net_removed": 400000,
        "cycle_compute_seconds": 1800,
        "budget_controller": {"operator_budget": 0.05, "first_attempt_acceptances": 2},
    }
    for cycle in (5, 6):
        d = root / f"cycle_{cycle:03}"
        d.mkdir()
        fast.record(
            d / "accepted.json", {"net_removed": 800000, "cycle_compute_seconds": 1200}
        )
    decision = fast.effective_settings(root, root / "cycle_008", state)
    assert decision["budget"] == state["budget"]
    assert decision["budget_controller"]["review_rate_per_hour"] == pytest.approx(
        2000000 * 3600 / 4200
    )
    state["cycle_compute_seconds"] = 3000
    assert fast.effective_settings(root, root / "cycle_008", state)[
        "budget"
    ] == pytest.approx(0.01875)


def test_attenuation_campaign_uses_audited_selection_during_recovery(
    campaign_files, monkeypatch
):
    fast, source, root, budgets, _, _ = campaign_files
    save_settings(root / "settings.json", 0.05)
    settings = root / "settings.json"
    fast.record(settings, json.loads(settings.read_text()) | {"mode": "attenuation"})
    plain_train = fast.train
    selected = []

    def attenuated_train(name, root, source, selection, step, steps, *, attenuation):
        assert attenuation
        assert selection.is_file()
        selected.append(selection)
        return plain_train(name, root, source, selection, step, steps)

    monkeypatch.setattr(fast, "train", attenuated_train)
    fast.campaign(source, root, 1)

    assert budgets == [(0.05, 400000)]
    assert len(selected) == 1
    assert json.loads((root / "accepted.json").read_text())["cycle"] == 1


def test_adaptive_budget_can_increase_beyond_twentyfold_after_clean_accepts(
    campaign_files,
):
    fast, source, root, *_ = campaign_files
    seed_legacy_cursor(source, root)
    fast.record(
        root / "settings.json",
        {"mode": "moving", "adaptive_recovery": True, "budget": 0.05},
    )
    state = json.loads((root / "accepted.json").read_text()) | {
        "compression": 20.2,
        "required_weights_per_hour": 0,
        "accepted_weights_per_hour": 100000,
        "attempt": 0,
        "reason": "base_accepted",
        "budget_controller": {"operator_budget": 0.05, "first_attempt_acceptances": 2},
    }
    for n in (5, 6):
        d = root / f"cycle_{n:03}"
        d.mkdir()
        fast.record(d / "accepted.json", {"attempt": 0, "reason": "base_accepted"})
    work = root / "cycle_008"
    assert fast.effective_settings(root, work, state)["budget"] == pytest.approx(
        0.01875
    )
    state["reason"] = "extension_accepted"
    assert fast.effective_settings(root, work, state)["budget"] == state["budget"]


def test_recovery_override_applies_only_after_the_cut(campaign_files, monkeypatch):
    fast, source, root, _, recoveries, _ = campaign_files
    save_settings(root / "settings.json", 0.05)
    settings = root / "settings.json"
    fast.record(settings, json.loads(settings.read_text()) | {"extension_lr": 1.5e-5})
    recoveries["fast_c001_a0"] = 0.68
    ordinary_train = fast.train
    calls = []

    def train(name, root, source, selection, step, steps, *, lr=None):
        calls.append((steps, lr))
        return ordinary_train(name, root, source, selection, step, steps)

    monkeypatch.setattr(fast, "train", train)
    fast.campaign(source, root, 1)

    assert calls == [(2000, None), (1000, 1.5e-5)]
    assert (
        json.loads((root / "accepted.json").read_text())["reason"]
        == "extension_accepted"
    )


@pytest.mark.parametrize("extension", [False, True])
def test_adaptive_recovery_publishes_actual_window(
    campaign_files, monkeypatch, extension
):
    fast, source, root, _, results, _ = campaign_files
    root.mkdir()
    original = fast.train
    calls = []
    values = {"adaptive_recovery": True, "max_loss": 0.69, "min_top1": 0.835}
    if extension:
        results["cut"] = 0.695

    def train(name, root, source, selection, start, steps, **options):
        first = options["recovery_min_steps"]
        assert options["recovery_max_loss"] == 0.69
        assert options["recovery_min_top1"] == 0.835
        calls.append((name, start, steps, first))
        offset = steps if extension and name == "cut" else first
        return original(name, root, source, selection, start, offset)

    monkeypatch.setattr(fast, "train", train)
    chosen, end, run, reason = fast.recover(
        "cut", root, source, None, 170000, values, moving_budget=0.0045
    )
    assert end == (172500 if extension else 171750)
    assert run.name == ("cut_ext" if extension else "cut")
    assert int(chosen.name.split("_")[1]) == end
    assert reason == ("extension_accepted" if extension else "base_accepted")
    assert calls == [("cut", 170000, 2000, 1750)] + (
        [("cut_ext", 172000, 1000, 500)] if extension else []
    )


@pytest.mark.parametrize("outcome", ["pass", "control", "paired", "cut", "upgrade"])
def test_adaptive_reanchor_after_exhaustion(campaign_files, monkeypatch, outcome):
    fast, source, root, _, results, calls = campaign_files
    seed_legacy_cursor(source, root)
    before = json.loads((root / "accepted.json").read_text())
    values = {
        "mode": "moving",
        "budget": 0.05,
        "max_loss": 0.69,
        "min_top1": 0.835,
        "adaptive_recovery": True,
        "training_lr": 1.5e-5,
    }
    fast.record(root / "settings.json", values)
    if outcome == "upgrade":
        work = root / "cycle_008"
        (work / "attempt_0").mkdir(parents=True)
        fast.record(
            work / "settings.json",
            {**values, "adaptive_recovery": False, "budget": before["budget"]},
        )
    name = "fast_c008_reanchor"
    for attempt in range(3):
        results[f"fast_c008_a{attempt}"] = RuntimeError("safety stop recorded")
    if outcome == "cut":
        results[name] = RuntimeError("safety stop recorded")
    if outcome == "control":
        results[name + "_control"] = 0.695
    if outcome == "paired":
        results[name] = 0.68
    original = fast.train

    def train(name, root, parent, selection, start, steps, **options):
        return original(name, root, parent, selection, start, steps)

    monkeypatch.setattr(fast, "train", train)
    monkeypatch.setattr(
        fast, "compression", lambda run, _: 1.11 if run.name == name else 1.1
    )
    status = fast.run_campaign(source, root, 8)
    after = json.loads((root / "accepted.json").read_text())
    assert sum(n == name + "_control" for n, _ in calls) == 1
    if outcome in ("pass", "upgrade"):
        assert (
            status == 0
            and after["attempt"] == 3
            and after["reason"] == "reanchor_base_accepted"
        )
        assert after["step"] == 174000 and after["budget"] == before["budget"]
        assert (root / "cycle_008/reanchor.json").is_file()
        if outcome == "upgrade":
            assert not json.loads((work / "settings.json").read_text())[
                "adaptive_recovery"
            ]
            assert json.loads((work / "reanchor_settings.json").read_text())[
                "adaptive_recovery"
            ]
    else:
        assert status == 20 and after == before
    if outcome == "control":
        assert all(n != name for n, _ in calls)


@pytest.mark.parametrize("prospective_loss", [0.685, 0.699])
def test_upgraded_legacy_cut_needs_new_passing_checkpoint(
    campaign_files, monkeypatch, prospective_loss
):
    fast, source, root, _, results, calls = campaign_files
    seed_legacy_cursor(source, root)
    state = json.loads((root / "accepted.json").read_text())
    values = {"mode": "moving", "max_loss": 0.690, "min_top1": 0.835, "budget": 0.0125}
    fast.record(root / "settings.json", {**values, "adaptive_recovery": True})
    base = root / "fast_c008_a0"
    parent = base / "ckpt/step_00172000"
    parent.mkdir(parents=True)
    fast.record(parent / "meta.json", {"step": 172000})
    for component in ("model", "scheduler", "optimizer", "halt", "collector"):
        (parent / f"{component}.pt").touch()
    fast.record(
        base / "config.json",
        {
            "init": {"ckpt": str(source)},
            "prune": {"enabled": True, "budget_pos": 0.0125},
            "defrost": {"enabled": True},
            "train": {"steps": 2000},
        },
    )
    old = root / "fast_c008_a0_ext"
    old.mkdir()
    fast.record(
        old / "config.json",
        {
            "init": {"ckpt": str(parent)},
            "prune": {"enabled": False},
            "defrost": {"enabled": False},
            "train": {"steps": 1000},
        },
    )
    rows = [
        {"kind": "holdout", "step": s, "top1": 0.84, "loss": 0.69}
        for s in (172000, 172250, 172500)
    ]
    (old / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
    work = root / "cycle_008"
    attempt = work / "attempt_0"
    attempt.mkdir(parents=True)
    fast.record(work / "settings.json", values)
    rejected = {"reason": "holdout_floor", "budget": 0.0125, "run": old.name}
    fast.record(attempt / "result.json", rejected)
    key = base.name + "_window"
    results[key] = prospective_loss
    original = fast.train

    def train(name, root, parent, selection, start, steps, **options):
        assert name == key and options["recovery_min_steps"] == 500
        return original(name, root, parent, selection, start, 500)

    monkeypatch.setattr(fast, "train", train)
    monkeypatch.setattr(fast, "compression", lambda *_: 1.12)
    if prospective_loss == 0.685:
        fast.campaign(source, root, 8)
        result = json.loads((root / "accepted.json").read_text())
        assert (
            result["reason"] == "legacy_extension_recovered"
            and result["step"] == 172500
        )
        assert result["budget_controller"]["first_attempt_acceptances"] == 0
    else:
        for _ in range(2):
            assert (
                fast.replay_legacy_extension(
                    root, work, state, values, rejected, 0, None, 0
                )
                is None
            )
        assert json.loads((root / "accepted.json").read_text()) == state
    assert calls == [(key, parent)]
    assert json.loads((attempt / "result.json").read_text()) == rejected
