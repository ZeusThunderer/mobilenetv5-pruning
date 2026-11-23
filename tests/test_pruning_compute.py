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
