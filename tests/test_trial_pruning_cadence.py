"""CPU checks for timing, protection and qualification of the cadence trial."""

from pathlib import Path

import pytest
import torch


@pytest.fixture
def trial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import trial_pruning_cadence

    return trial_pruning_cadence


def test_inherited_protection_expires_no_earlier_than_reference(trial):
    current = torch.tensor([0, 1, 2, 3, 4], dtype=torch.uint8)
    rebased = trial.rebase_protection(current)
    assert rebased.tolist() == [0, 3, 5, 7, 9]
    assert current.tolist() == [0, 1, 2, 3, 4]


def test_rebased_parent_keeps_original_weight_and_mask_files_untouched(trial, tmp_path):
    parent = tmp_path / "parent" / "ckpt" / "step_00287500"
    parent.mkdir(parents=True)
    (parent / "model.pt").write_bytes(b"weights")
    halt = parent / "halt.pt"
    torch.save(
        {
            "masks": [torch.tensor([False, True])],
            "protect": [torch.tensor([4, 0], dtype=torch.uint8)],
        },
        halt,
    )
    original = halt.read_bytes()
    adjusted = trial.candidate_parent(parent, tmp_path / "trial")
    assert not halt.samefile(adjusted / "halt.pt")
    assert halt.read_bytes() == original
    assert (parent / "model.pt").samefile(adjusted / "model.pt")
    changed = torch.load(adjusted / "halt.pt", weights_only=True)
    assert changed["masks"][0].tolist() == [False, True]
    assert changed["protect"][0].tolist() == [9, 0]
    assert trial.candidate_parent(parent, tmp_path / "trial") == adjusted


def test_finer_cuts_finish_returns_at_the_reference_boundary(trial):
    prune, returned = trial.event_offsets(every=132, offset=69, count=8)
    assert prune == [132, 264, 396, 528, 660, 792, 924, 1056]
    assert returned == [201, 333, 465, 597, 729, 861, 993, 1125]
    assert (132 - 69) + trial.PROTECT_TICKS * 132 == 1119


def test_partial_return_cannot_be_counted_as_matching_pruning(trial):
    prune, returned = trial.event_offsets(every=132, offset=69, count=8)
    rows = [
        {
            "kind": "prune",
            "step": 287500 + step,
            "pos_n": 234495,
            "neg_n": 0,
            "collector_steps": 132,
            "pos_sum": 0.0026,
            "pos_thr": 1.2e-8,
        }
        for step in prune
    ]
    rows.extend(
        {"kind": "defrost", "step": 287500 + step, "target": 117248, "restored": 117248}
        for step in returned
    )
    summary = trial.mask_events(rows, 287500, every=132, offset=69, count=8)
    assert summary["gross_removed"] == 1_875_960
    assert summary["net_removed"] == 937_976
    assert summary["fully_returned"]
    rows[-1]["restored"] -= 1
    assert not trial.mask_events(rows, 287500, every=132, offset=69, count=8)[
        "fully_returned"
    ]


def test_candidate_must_keep_each_paired_and_absolute_check(trial):
    start = 287500
    steps = (start + 1250, start + 1500, start + 1750)
    candidate = {step: {"loss": 0.685, "top1": 0.835} for step in steps}
    control = {step: {"loss": 0.681, "top1": 0.8399} for step in steps}
    assert trial.paired_window(candidate, control, steps[-1])["passed"]
    control[steps[0]] = {"loss": 0.678, "top1": 0.8399}
    assert not trial.paired_window(candidate, control, steps[-1])["passed"]
    control[steps[0]]["loss"] = 0.681
    candidate[steps[1]]["top1"] = 0.8349
    assert not trial.paired_window(candidate, control, steps[-1])["passed"]
