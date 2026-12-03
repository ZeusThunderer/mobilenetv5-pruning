import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sparsify.models.params import prunable
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.saved_mask_repair import (
    RESTORE_SCALE_PROBES,
    apply_repair,
    apply_saved_repair,
    digest_file,
    rank_repair,
    read_lineage,
    repair_scale,
    select_restore_scale,
    source_identity,
    verify_repaired_checkpoint_mask,
)
from sparsify.train import checkpoint


def test_restore_scale_requires_a_train_improvement_on_each_panel_and_pooled_top1():
    def panel(losses, top1):
        return [{"scale": scale, "loss": loss, "top1": accuracy}
                for scale, loss, accuracy in zip(RESTORE_SCALE_PROBES, losses, top1, strict=True)]

    left = panel([.65, .64, .635, .625, .61], [.85, .85, .85, .84, .85])
    right = panel([.67, .66, .657, .64, .68], [.84, .84, .84, .84, .85])
    assert select_restore_scale([left, right]) == 1 / 16
    calibrated = {"restoration_scale": 1 / 16, "scale_calibration": {"split": "train", "panels": [left, right]}}
    assert repair_scale(calibrated) == 1 / 16 and repair_scale({}) == .5
    with pytest.raises(ValueError, match="train-only scale comparison"):
        repair_scale({**calibrated, "restoration_scale": 1 / 4})
    assert select_restore_scale([left, panel([.67, .68, .69, .70, .71], [.84] * 5)]) is None


def branch():
    model = nn.Sequential(nn.Conv2d(2, 2, 2, bias=False), nn.Linear(6, 2), nn.LayerNorm(2))
    items = prunable(model.to(memory_format=torch.channels_last))
    halt = HaltWeights([item.param for item in items])
    accepted_masks = [torch.zeros_like(mask) for mask in halt.masks]
    accepted_masks[0][0, 0, 0, 0] = True
    accepted = {item.name: torch.full_like(item.param, 2) for item in items}
    accepted[items[0].name][accepted_masks[0]] = 0
    for slot, mask in enumerate(halt.masks):
        mask.fill_(True)
        items[slot].param.grad = torch.full_like(items[slot].param, -4)
    items[1].param.grad[0, 0] = -9
    items[1].param.grad[0, 1] = 4
    halt.apply()
    return SimpleNamespace(model=model, prunables=items, halt=halt, tracker={}, step=20,
                           removed_since_defrost=0), accepted, accepted_masks


def test_selects_global_positive_benefit_with_stable_ties_and_only_new_cuts():
    state, accepted, before = branch()
    plan = rank_repair(state.prunables, state.halt.masks, accepted, before, [item.param.grad for item in state.prunables],
                       images=4, cap=3)
    assert {name: flat.tolist() for name, flat in plan["picks"].items()} == {"0.weight": [1, 2], "1.weight": [0]}
    assert plan["signed_benefit"] == pytest.approx(4.25)
    assert plan["returned"] == 3


def test_applies_once_and_preserves_every_other_position_and_protection():
    state, accepted, before = branch()
    state.halt.protect[0][0, 0, 0, 1] = 7
    # An untouched halted position has a nonzero protection byte, which is preserved.
    state.halt.protect[0][0, 1, 0, 0] = 9
    plan = rank_repair(state.prunables, state.halt.masks, accepted, before, [item.param.grad for item in state.prunables],
                       images=4, cap=3)
    apply_repair(state, accepted, before, plan, digest="digest", protect_ticks=4)
    assert state.halt.n_pruned() == 25
    assert state.halt.protect[0][0, 1, 0, 0] == 9
    assert state.prunables[0].param.reshape(-1)[:4].tolist() == [0, 1, 1, 0]
    assert state.halt.protect[0].reshape(-1)[:4].tolist() == [0, 4, 4, 0]
    assert state.prunables[1].param[0, :2].tolist() == [1, 0]
    with pytest.raises(ValueError, match="already applied"):
        apply_repair(state, accepted, before, plan, digest="digest", protect_ticks=4)


def test_rejects_late_bad_pick_without_changing_earlier_layer():
    state, accepted, before = branch()
    plan = rank_repair(state.prunables, state.halt.masks, accepted, before, [item.param.grad for item in state.prunables],
                       images=4, cap=3)
    plan["picks"]["1.weight"][0] = 12
    with pytest.raises(ValueError, match="Invalid repair indices"):
        apply_repair(state, accepted, before, plan, digest="digest", protect_ticks=4)
    assert state.halt.n_pruned() == 28
    assert all(not torch.count_nonzero(item.param) for item in state.prunables)


def test_saved_lineage_applies_and_checkpoint_verification_detects_another_change(tmp_path):
    state, accepted, before = branch()
    plan = rank_repair(state.prunables, state.halt.masks, accepted, before, [item.param.grad for item in state.prunables],
                       images=4, cap=3)
    parent_state, _, _ = branch()
    parent_state.step = 10
    parent_state.halt.masks = before
    parent_state.model.load_state_dict(accepted, strict=False)
    parent = checkpoint.save(parent_state, tmp_path / "accepted")
    candidate = checkpoint.save(state, tmp_path / "candidate")
    (tmp_path / "candidate" / "config.json").write_text(json.dumps({"init": {"ckpt": str(parent)}}))
    plan.update(version=1, split="train", objective="hard_label_ce", step=state.step,
                parent=source_identity(parent), candidate=source_identity(candidate), lineage=read_lineage(parent, candidate))
    path = tmp_path / "repair.pt"
    torch.save(plan, path)
    apply_saved_repair(state, candidate, path, digest_file(path))
    state.step += 1
    endpoint = checkpoint.save(state, tmp_path / "repaired")
    assert verify_repaired_checkpoint_mask(candidate, endpoint, path)
    state.halt.protect[0][0, 0, 0, 1] += 1
    checkpoint.save(state, tmp_path / "repaired")
    assert not verify_repaired_checkpoint_mask(candidate, endpoint, path)
