import importlib
import json
from pathlib import Path
from threading import Event

import pytest


@pytest.fixture
def compute(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_compute")


def occupied(path):
    return json.loads(path.read_text())["occupied_seconds"]


def test_charges_active_time_and_seeds_only_once(tmp_path, monkeypatch, compute):
    path = tmp_path / "budget.json"
    clock = [100.0]
    monkeypatch.setattr(compute, "monotonic", lambda: clock[0])

    with compute.ComputeBudget(path, 100, initial_charge_seconds=20) as budget:
        assert budget.remaining_seconds == 80
        clock[0] += 7
        assert budget.remaining_seconds == 73
        assert budget.checkpoint() == 73
        assert occupied(path) == 27
        clock[0] += 5
    assert occupied(path) == 32

    clock[0] += 1000
    with compute.ComputeBudget(path, 100, initial_charge_seconds=20) as budget:
        assert budget.remaining_seconds == 68
        clock[0] += 70
        assert budget.remaining_seconds == 0
    assert occupied(path) == 102


def test_calendar_deadline_preserves_older_clocks_and_charges_only_occupied_hours(tmp_path, monkeypatch, compute):
    path = tmp_path / "budget.json"
    wall, mono = [1000.], [100.]
    monkeypatch.setattr(compute, "time", lambda: wall[0])
    monkeypatch.setattr(compute, "monotonic", lambda: mono[0])
    old_cycle = {"remaining_seconds": 80.0}  # 20 occupied under the original 100-second allocation
    with compute.ComputeBudget(path, 100, initial_charge_seconds=30, deadline=1300) as budget:
        assert budget.checkpoint() == 300
        assert compute.charged_since(budget, old_cycle, 300) == 10
        stamp = compute.meter_stamp(budget, budget.checkpoint())
        wall[0] += 10
        mono[0] += 10
    wall[0] += 200  # GPU released during a pause
    with compute.ComputeBudget(path, 100, deadline=1300) as budget:
        assert budget.checkpoint() == 90
        assert compute.charged_since(budget, stamp, 90) == 10
        wall[0] += 90
        mono[0] += 90
        assert budget.checkpoint() == 0 and occupied(path) == 130
        assert compute.charged_since(budget, old_cycle, 0) == 110


def test_exception_persists_charge_and_releases_exclusive_lock(
    tmp_path, monkeypatch, compute
):
    path = tmp_path / "budget.json"
    clock = [100.0]
    monkeypatch.setattr(compute, "monotonic", lambda: clock[0])

    with (
        pytest.raises(RuntimeError, match="stage failed"),
        compute.ComputeBudget(path, 100),
    ):
        with pytest.raises(BlockingIOError), compute.ComputeBudget(path, 100):
            pytest.fail("A concurrent account writer obtained the lock")
        clock[0] += 9
        raise RuntimeError("stage failed")

    with compute.ComputeBudget(path, 100) as budget:
        assert budget.remaining_seconds == 91


def test_calendar_allows_final_partial_attempt_and_enforces_child_cutoff(tmp_path, monkeypatch, compute):
    import fast_pruning
    import pruning_campaign

    end = pruning_campaign.time.time() + 900
    script = tmp_path / "work.py"
    script.write_text("from pathlib import Path\nPath(__file__).with_suffix('.ran').touch()")
    with compute.ComputeBudget(tmp_path / "ledger.json", 100, deadline=end) as budget:
        assert 120 < fast_pruning.check_time(budget, 3600) <= 900
        pruning_campaign.run_script(str(script))
        assert script.with_suffix(".ran").exists()
        monkeypatch.setattr(pruning_campaign.time, "time", lambda: end + 1)
        with pytest.raises(compute.DeadlineReached):
            pruning_campaign.run_script(str(tmp_path / "absent.py"))
    assert compute.ACTIVE_DEADLINE.get() is None


def test_calendar_interrupts_running_child_in_time_to_save(tmp_path, monkeypatch, compute):
    import pruning_campaign

    script = tmp_path / "worker.py"
    script.write_text(
        "import signal, time\nfrom pathlib import Path\n"
        "def save(*args):\n    Path(__file__).with_suffix('.saved').touch()\n    raise SystemExit()\n"
        "signal.signal(signal.SIGTERM, save)\ntime.sleep(20)\n"
    )
    monkeypatch.setattr(pruning_campaign, "CHECKPOINT_GRACE_SECONDS", 0.3)
    with (
        compute.ComputeBudget(tmp_path / "ledger.json", 100, deadline=pruning_campaign.time.time() + 1.3),
        pytest.raises(compute.DeadlineReached),
    ):
        pruning_campaign.run_script(str(script))
    assert script.with_suffix(".saved").is_file()


def test_heartbeat_persists_charge_while_the_stage_is_open(tmp_path, compute):
    path = tmp_path / "budget.json"
    saved = Event()

    class ObservableBudget(compute.ComputeBudget):
        def checkpoint(self):
            remaining = super().checkpoint()
            if remaining < 100:
                saved.set()
            return remaining

    with ObservableBudget(path, 100, heartbeat_seconds=0.01):
        assert saved.wait(timeout=3)
        assert occupied(path) > 0


def test_invalid_ledger_is_preserved(tmp_path, compute):
    path = tmp_path / "budget.json"
    path.write_text('{"occupied_seconds": -1}')

    with (
        pytest.raises(ValueError, match="occupied_seconds"),
        compute.ComputeBudget(path, 100),
    ):
        pytest.fail("A corrupt ledger must not reset the remaining budget")

    assert occupied(path) == -1
