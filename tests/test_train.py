"""End-to-end loop on a tiny CNN + fake packed data (CPU, deterministic): pruning, defrost, checkpoint/resume."""
import importlib
import json
import math
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sparsify.data.loaders import train_loader
from sparsify.data.seeding import EpochSampler, SeededDataset
from sparsify.train import checkpoint
from sparsify.train.checkpoint_format import saved_collector_path
from sparsify.train.config import load, to_dict
from sparsify.train.event_probe import event_probe_hooks
from sparsify.train.hooks import defrost_hook, eval_hook, standard_hooks
from sparsify.train.log import Logger
from sparsify.train.loop import Hook, train
from sparsify.train.state import apply_hparams, aug_cfg, build_state

ROOT = Path(__file__).resolve().parents[1]
OVERRIDES = ["device=cpu", "model.compile=false", "data.workers=0", "data.batch_size=4", "aug.img_size=32",
             "optim.lr=1e-2", "optim.warmup_steps=2", "collector.beta=0.2",
             "prune.enabled=true", "prune.every=3", "prune.budget_pos=1e-3", "prune.budget_neg=1e-5",
             "defrost.enabled=true", "defrost.every=3", "defrost.offset=1", "defrost.protect_ticks=2",
             "train.ckpt_every=0", "train.log_every=5"]


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, stride=2)
        self.dw = nn.Conv2d(16, 16, 3, groups=16)
        self.pw = nn.Conv2d(16, 32, 1)
        self.classifier = nn.Linear(32, 2)

    def forward(self, x):
        return self.classifier(torch.relu(self.pw(self.dw(torch.relu(self.c1(x))))).mean((2, 3)))


class TinyBackbone(TinyNet):
    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 32)))
        self.msfa = nn.Linear(32, 32)
        self.grad_checkpointing = True

    def set_grad_checkpointing(self, enabled):
        self.grad_checkpointing = enabled

    def forward(self, x):
        h = self.pw(self.dw(torch.relu(self.c1(x)))).mean((2, 3))
        return self.classifier(self.msfa(self.blocks(h)))


def _make(packed, run_dir):
    cfg = load(ROOT / "configs/base.yaml", OVERRIDES + [f"data.root={packed}"])
    torch.manual_seed(0)
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
    logger = Logger(run_dir, tensorboard=False)
    hooks = standard_hooks(state, logger, run_dir)
    return state, loader, sampler, hooks, logger


@pytest.fixture
def stage2_live_opening(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    trainer = importlib.import_module("train")
    stage3 = "blocks.3.weight"
    stage2_linear = "blocks.2.linear.weight"
    stage2_pointwise = "blocks.2.pointwise.weight"

    def build(enabled=None):
        cfg = load(ROOT / "configs/base.yaml", [*OVERRIDES, "prune.layer_prefix=blocks.3.",
                                               "prune.exclude_groups=[stem, classifier]", "prune.bounded_method=curvature"])
        if enabled is not None:
            cfg.prune.enable_stage2_live = enabled
        model = nn.ModuleDict({
            "conv_stem": nn.Conv2d(8, 8, 1),
            "blocks": nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8), nn.ModuleDict({
                "linear": nn.Linear(65, 8), "pointwise": nn.Conv2d(8, 8, 1),
                "grouped": nn.Conv2d(8, 8, 1, groups=2), "spatial": nn.Conv2d(8, 8, 3),
            }), nn.Linear(8, 16)]),
            "classifier": nn.Linear(8, 8),
        })
        with torch.no_grad():
            model["blocks"][3].weight.fill_(.25)
        return build_state(cfg, model=model, num_classes=8)

    wdw = torch.tensor([.0001])
    pack = {"layout": {stage3: torch.eye(64)[None]}, "layer_costs": {stage3: .75},
            "edits": {stage3: {"index": torch.tensor([0]), "value": torch.tensor([.25]), "wdw": wdw}},
            "stats": {"pos_n": 1, "pos_sum": wdw.item(), "cut_target": 1}, "stage2_live_layout": {
                stage2_linear: torch.eye(64)[None].repeat(2, 1, 1), stage2_pointwise: torch.eye(64)[None],
            }}
    return trainer, build, pack


def test_frozen_opening_precedes_live_stage2_and_is_reused_on_resume(tmp_path, stage2_live_opening):
    trainer, build, pack = stage2_live_opening
    candidate, reserve, legacy = build(True), build(), build()
    trainer.apply_bounded_opening(candidate, pack, "frozen", resume=False)
    trainer.apply_bounded_opening(reserve, pack, "frozen", resume=False)
    trainer.apply_bounded_opening(legacy, {key: value for key, value in pack.items() if key != "stage2_live_layout"},
                                  "legacy", resume=False)
    slots = {item.name: i for i, item in enumerate(candidate.prunables)}
    opening = slots["blocks.3.weight"]
    assert torch.equal(candidate.prunables[opening].param, reserve.prunables[opening].param)
    assert all(state.halt.n_pruned() == 1 and state.halt.masks[opening].flatten()[0] for state in (candidate, reserve, legacy))
    assert candidate.channel_pairs is reserve.channel_pairs is legacy.channel_pairs is pack["layout"]
    assert candidate.reconstruction_layer_costs is pack["layer_costs"]
    assert candidate.stage2_live_layout is pack["stage2_live_layout"]
    assert candidate.stage2_live_slots == {slots[name] for name in pack["stage2_live_layout"]}
    assert candidate.pruner.exclude == reserve.pruner.exclude
    for arm, enabled in ((candidate, True), (reserve, False)):
        saved = checkpoint.save(arm, tmp_path / str(enabled))
        resumed = build(enabled)
        checkpoint.load(resumed, saved)
        trainer.apply_bounded_opening(resumed, pack, "frozen", resume=True)
        assert resumed.pruner.exclude == arm.pruner.exclude
        assert resumed.pruner.history == arm.pruner.history
        assert resumed.halt.n_pruned() == 1
        switched = build(not enabled)
        checkpoint.load(switched, saved)
        with pytest.raises(ValueError, match="different live Stage 2 scope"):
            trainer.apply_bounded_opening(switched, pack, "frozen", resume=True)


@pytest.mark.parametrize("cuts, resume, offsets, empty_added, maximum", [
    (2, False, None, False, None), (2, True, None, False, None), (4, False, None, False, None), (8, True, None, False, None),
    (4, True, [132, 264], False, None), (8, True, [132, 396, 924], False, None), (4, False, [132, 264], True, None),
    (13, True, [132, 264], False, None), (4, True, [132, 264], False, 1),
])
def test_archived_curvature_exposes_stage2_only_at_registered_offsets(
    tmp_path, monkeypatch, stage2_live_opening, cuts, resume, offsets, empty_added, maximum,
):
    from sparsify.pruning import reconstruction

    trainer, build, pack = stage2_live_opening
    start = 1000
    stage3 = "blocks.3.weight"
    stage2 = "blocks.2.linear.weight"
    live_names = pack["layout"].keys() | pack["stage2_live_layout"].keys()
    expected_offsets = [132] if offsets is None else offsets

    def build_arm():
        state = build(True)
        state.cfg.prune.every = 132
        state.cfg.prune.until_offset = (cuts - 1) * 132
        state.cfg.prune.live_stage2_cut_fraction = .18
        state.cfg.prune.adaptive_cut_target = 6 if maximum is None else 12
        state.cfg.prune.bounded_risk_cap = .001
        if offsets is not None:
            state.cfg.prune.stage2_live_offsets = offsets.copy()
        if maximum is not None:
            state.cfg.prune.live_stage2_max_count = maximum
        return state

    state = build_arm()
    state.step = start
    trainer.apply_bounded_opening(state, pack, "frozen", resume=False)
    if resume:
        saved = checkpoint.save(state, tmp_path / "resume")
        if offsets is not None:
            changed = build_arm()
            changed.cfg.prune.stage2_live_offsets.pop()
            checkpoint.load(changed, saved)
            with pytest.raises(ValueError, match="different live Stage 2 offsets"):
                trainer.apply_bounded_opening(changed, pack, "frozen", resume=True)
        if maximum is not None:
            changed = build_arm()
            changed.cfg.prune.live_stage2_max_count += 1
            checkpoint.load(changed, saved)
            with pytest.raises(ValueError, match="different absolute Stage 2 cut limit"):
                trainer.apply_bounded_opening(changed, pack, "frozen", resume=True)
        state = build_arm()
        checkpoint.load(state, saved)
        trainer.apply_bounded_opening(state, pack, "frozen", resume=True)
    slots = {item.name: i for i, item in enumerate(state.prunables)}
    base_exclusions = state.pruner.exclude
    attempted = []

    def select(state, layout, target, risk_cap, **ranking):
        offset = state.step - start
        live_stage2 = offset in expected_offsets
        allowed = live_names if live_stage2 else pack["layout"].keys()
        assert layout.keys() == allowed
        assert {name for name, i in slots.items() if i not in state.pruner.exclude} == allowed
        assert ranking["layer_costs"] == ({stage3: .75, **dict.fromkeys(pack["stage2_live_layout"], 1.)}
                                          if live_stage2 else pack["layer_costs"])
        assert ranking.get("live_stage2_max_count") == maximum
        if not attempted:
            attempted.append("failed selection")
            raise RuntimeError("selection failed")
        attempted.append(offset)
        selected_stage2 = live_stage2 and not (empty_added and offset == 264)
        layer_counts = {stage3: target - int(selected_stage2)}
        if selected_stage2:
            layer_counts[stage2] = 1
        edits = {}
        for name, count in layer_counts.items():
            first = offset // 132 * (target + 2) if name == stage3 else offset // 132 - 1
            indexes = torch.arange(first, first + count)
            weights = state.prunables[slots[name]].param.detach().flatten()[indexes]
            edits[name] = {"index": indexes, "value": weights, "wdw": torch.full_like(weights, .00005 if maximum else .0001)}
        return edits, {"cut_target": target, "pos_n": target, "neg_n": 0, "stage2_count": int(selected_stage2),
                       "live_stage2_cut_fraction": .18, "stage2_limit": 1,
                       "pos_sum": math.fsum(edit["wdw"].double().sum().item() for edit in edits.values())}

    monkeypatch.setattr(reconstruction, "select_edits", select)
    with closing(Logger(tmp_path / "hooks", tensorboard=False)) as logger:
        prune = next(hook for hook in standard_hooks(state, logger, tmp_path, start=start) if hook.name == "prune")
        state.step = start + 132
        state.collector.steps = 132
        with pytest.raises(RuntimeError, match="selection failed"):
            prune.fn(state)
        assert state.pruner.exclude is base_exclusions
        for offset in range(132, (cuts + 1) * 132, 132):
            state.step = start + offset
            if prune.due(state.step):
                prune.fn(state)
                assert state.pruner.exclude is base_exclusions
                if empty_added and offset == 264:
                    assert state.stop
                    assert state.tracker[trainer.STAGE2_ALLOCATION_STOP] == start + 264
                    assert state.halt.masks[slots[stage2]].count_nonzero().item() == 1
                    assert state.pruner.history[-1]["step"] == start + 132
                    return
    assert attempted == ["failed selection", *range(132, cuts * 132, 132)]
    assert state.halt.masks[slots[stage2]].count_nonzero().item() == len(expected_offsets)


@pytest.mark.parametrize("invalid", ["missing", "extra", "width", "dtype", "nonfinite", "opening"])
def test_invalid_live_stage2_layout_leaves_the_frozen_opening_unapplied(stage2_live_opening, invalid):
    trainer, build, pack = stage2_live_opening
    state = build(True)
    supplemental = pack["stage2_live_layout"]
    linear = "blocks.2.linear.weight"
    if invalid == "missing":
        del supplemental[linear]
    elif invalid == "extra":
        supplemental["blocks.2.grouped.weight"] = torch.eye(64)[None]
    elif invalid == "width":
        supplemental[linear] = supplemental[linear][:1]
    elif invalid == "dtype":
        supplemental[linear] = supplemental[linear].double()
    elif invalid == "nonfinite":
        supplemental[linear][0, 0, 0] = torch.inf
    else:
        pack["edits"][linear] = pack["edits"]["blocks.3.weight"]
    with pytest.raises(ValueError, match="Invalid supplemental Stage 2 reconstruction"):
        trainer.apply_bounded_opening(state, pack, "frozen", resume=False)
    assert state.halt.n_pruned() == 0
    assert state.pruner.history == []


def test_event_probe_captures_the_values_on_both_sides_of_the_edit(tmp_path):
    state = build_state(load(ROOT / "configs/base.yaml", OVERRIDES), model=TinyNet(), num_classes=2)
    state.step = 3
    before = state.prunables[0].param.detach().clone()
    (tmp_path / "config.json").write_text(json.dumps(to_dict(state.cfg)))

    def prune(state):
        state.halt.prune([torch.ones_like(before, dtype=torch.bool), *[None] * (len(state.prunables) - 1)])

    hooks = [Hook(3, prune, name="prune")]
    hooks = event_probe_hooks(state, hooks, tmp_path, 0, [3], first_cut_applied=False)
    for hook in hooks:
        if hook.due(state.step):
            hook.fn(state)
    event = tmp_path / "event_probe/step_00000003"
    saved = torch.load(event / "before/ckpt/step_00000003_probe/model.pt", weights_only=True)
    after = torch.load(event / "model-after.pt", weights_only=True)
    name = state.prunables[0].name
    assert torch.equal(saved[name], before) and after[name].count_nonzero() == 0


def test_generated_json_recipe_preserves_optimizer_numbers(tmp_path):
    base = load(ROOT / "configs/base.yaml", [*OVERRIDES, "optim.lr=1e-5",
                "optim.eps=1e-8", "optim.warmup_steps=0"])
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(to_dict(base)))
    cfg = load(recipe)
    assert to_dict(cfg) == to_dict(base)
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    assert state.optimizer.param_groups[0]["lr"] == 1e-5
    assert state.optimizer.param_groups[0]["eps"] == 1e-8


def test_fresh_reconstruction_uses_only_the_current_augmented_training_batch(packed):
    cfg = load(ROOT / "configs/base.yaml", [*OVERRIDES, f"data.root={packed}", "prune.refresh_reconstruction=true"])
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
    order = []

    def observe(current):
        order.append((current.step, tuple(current.reconstruction_inputs.shape)))
        assert not current.reconstruction_inputs.requires_grad

    train(state, loader, sampler, 5, [Hook(2, observe, name="prune")])
    assert order == [(2, (4, 3, 32, 32)), (4, (4, 3, 32, 32))]
    assert not hasattr(state, "reconstruction_inputs")


def test_classifier_only_recovery_updates_head_with_the_encoder_and_mask_fixed(packed, tmp_path):
    cfg = load(ROOT / "configs/base.yaml", [*OVERRIDES, f"data.root={packed}", "prune.enabled=false",
                "defrost.enabled=false", "train.head_only=true"])
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    index = next(i for i, item in enumerate(state.prunables) if item.name.startswith("classifier"))
    with torch.no_grad():
        state.halt.masks[index][0, 0] = True
        state.halt.params[index][0, 0] = 0
    before = {name: p.detach().clone() for name, p in state.model.named_parameters()}
    loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
    train(state, loader, sampler, 3, [])
    changed = {name for name, p in state.model.named_parameters() if not torch.equal(before[name], p)}
    assert changed and all(name.startswith("classifier.") for name in changed)
    assert state.halt.masks[index][0, 0] and state.halt.params[index][0, 0] == 0
    saved = checkpoint.save(state, tmp_path)
    restored = build_state(cfg, model=TinyNet(), num_classes=2)
    checkpoint.load(restored, saved)
    assert all(p.requires_grad == name.startswith("classifier.") for name, p in restored.model.named_parameters())
    assert restored.step == 3 and torch.equal(restored.halt.masks[index], state.halt.masks[index])


@pytest.mark.parametrize("last_blocks", [0, 1])
def test_fixed_tail_keeps_full_adam_and_updates_only_late_layers(packed, tmp_path, last_blocks):
    common = [*OVERRIDES, f"data.root={packed}", "prune.enabled=false", "defrost.enabled=false", "collector.enabled=false"]
    cfg = load(ROOT / "configs/base.yaml", [*common, f"train.fixed_tail_blocks={last_blocks}"])
    loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
    normal_cfg = load(ROOT / "configs/base.yaml", common)
    normal = build_state(normal_cfg, model=TinyBackbone(), num_classes=2)
    train(normal, loader, sampler, 1, [])
    for weight, mask in zip(normal.halt.params, normal.halt.masks, strict=True):
        with torch.no_grad():
            idx = (0,) * weight.ndim
            mask[idx] = True
            weight[idx] = 0
    wide_endpoint = checkpoint.save(normal, tmp_path / "wide")
    state = build_state(cfg, model=TinyBackbone(), num_classes=2)
    checkpoint.load(state, wide_endpoint, branch=True)
    before = {name: p.detach().clone() for name, p in state.model.named_parameters()}
    train(state, loader, sampler, 3, [])
    changed = {name for name, p in state.model.named_parameters() if not torch.equal(before[name], p)}
    trainable = {name for name, p in state.model.named_parameters() if p.requires_grad}
    expected = {name for name in before if name.startswith(("msfa.", "classifier.")) or
                (last_blocks and name.startswith("blocks.0.1."))}
    assert changed == trainable == expected and not state.model.grad_checkpointing
    for (name, p), initial in zip(state.model.named_parameters(), normal.model.parameters(), strict=True):
        adam, saved_adam = state.optimizer.state[p], normal.optimizer.state[initial]
        assert adam["step"] == (3 if name in expected else 1)
        if name not in expected:
            assert all(torch.equal(value, saved_adam[key]) for key, value in adam.items())
    assert all(torch.equal(old, new) for old, new in zip(normal.halt.masks, state.halt.masks, strict=True))
    tail = checkpoint.save(state, tmp_path / "tail")
    resumed = build_state(cfg, model=TinyBackbone(), num_classes=2)
    checkpoint.load(resumed, tail)
    assert {name for name, p in resumed.model.named_parameters() if p.requires_grad} == expected
    full = build_state(normal_cfg, model=TinyBackbone(), num_classes=2)
    checkpoint.load(full, tail, branch=True)
    assert all(p.requires_grad and full.optimizer.state[p]["step"] >= 1 for p in full.model.parameters())
    train(full, loader, sampler, 4, [])
    assert not torch.equal(full.model.c1.weight, state.model.c1.weight)


@pytest.mark.parametrize("average", [False, True])
def test_affine_recovery_updates_norm_and_layer_scale_with_the_mask_fixed(packed, tmp_path, average):
    class AffineNet(TinyNet):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(32)
            self.scale = nn.ParameterDict({"gamma": nn.Parameter(torch.ones(32))})

        def forward(self, x):
            h = self.pw(self.dw(torch.relu(self.c1(x))))
            return self.classifier(self.norm(h.mean((2, 3))) * self.scale["gamma"])

    averaging = ["collector.enabled=false", "train.eval_every=2", "train.recovery_weight_average_every=2",
                 "train.fixed_recovery_average_start=0"] if average else []
    cfg = load(ROOT / "configs/base.yaml", [*OVERRIDES, f"data.root={packed}", "prune.enabled=false",
                "defrost.enabled=false", "train.head_only=true", "train.recovery_affine=true", *averaging])
    state = build_state(cfg, model=AffineNet(), num_classes=2)
    index = next(i for i, item in enumerate(state.prunables) if item.name.startswith("classifier"))
    with torch.no_grad():
        state.halt.masks[index][0, 0] = True
        state.halt.params[index][0, 0] = 0
    before = {name: p.detach().clone() for name, p in state.model.named_parameters()}
    loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
    hooks = [Hook(2, lambda _: None, name="eval")] if average else []
    train(state, loader, sampler, 3, hooks)
    expected = {"classifier.weight", "classifier.bias", "norm.weight", "scale.gamma"}
    changed = {name for name, p in state.model.named_parameters() if not torch.equal(before[name], p)}
    assert changed == expected
    restored = build_state(cfg, model=AffineNet(), num_classes=2)
    checkpoint.load(restored, checkpoint.save(state, tmp_path))
    assert {name for name, p in restored.model.named_parameters() if p.requires_grad} == expected
    assert restored.step == 3 and torch.equal(restored.halt.masks[index], state.halt.masks[index])
    assert restored.halt.params[index][0, 0] == 0
    if average:
        for current in (state, restored):
            selected = {id(p) for p in current.recovery_average.parameters}
            assert {name for name, p in current.model.named_parameters() if id(p) in selected} == expected
        assert restored.recovery_average.anchors is not None
        for left, right in zip(state.recovery_average.anchors, restored.recovery_average.anchors, strict=True):
            assert torch.equal(left, right)


@pytest.mark.parametrize("train_img_size", [None, 48])
def test_classifier_phase_switch_changes_trainable_parameters_and_lr_at_the_same_step(packed, tmp_path, monkeypatch, train_img_size):
    cfg = load(ROOT / "configs/base.yaml", [*OVERRIDES, f"data.root={packed}", "prune.enabled=false",
                "defrost.enabled=false", "train.head_only_after=2", "optim.schedule=classifier_recovery",
                "optim.lr=7.5e-6", "optim.classifier_start_step=2", "optim.classifier_lr=3e-5", "model.compile=true",
                f"aug.train_img_size={train_img_size if train_img_size is not None else 'null'}"])
    compile_events = []

    def compile_model(model, **options):
        compile_events.append(("compile", model.c1.weight.requires_grad, options))
        return model

    monkeypatch.setattr(torch, "compile", compile_model)
    monkeypatch.setattr(torch.compiler, "reset", lambda: compile_events.append("reset"))
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
    states = []

    def observe(current):
        states.append((current.model.c1.weight.requires_grad, current.optimizer.param_groups[0]["lr"]))

    train(state, loader, sampler, 4, [], before_step=observe)
    assert states == [(True, 7.5e-6), (True, 7.5e-6), (False, 3e-5), (False, 3e-5)]
    opts = {"dynamic": False} if train_img_size is not None else {}
    assert compile_events == [("compile", True, opts), "reset", ("compile", False, opts)]
    saved = checkpoint.save(state, tmp_path)
    restored = build_state(cfg, model=TinyNet(), num_classes=2)
    checkpoint.load(restored, saved)
    states.clear()
    train(restored, loader, sampler, 5, [], before_step=observe)
    assert states == [(False, 3e-5)]


def _snapshot(state):
    opt = [t.clone() for st in state.optimizer.state.values() for t in st.values() if torch.is_tensor(t)]
    return ([p.detach().clone() for p in state.model.parameters()], opt,
            [g.clone() for g in state.collector.grads], [m.clone() for m in state.halt.masks],
            [p.clone() for p in state.halt.protect])


@pytest.fixture(autouse=True)
def deterministic():
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(False)


def test_resume_is_bit_identical(packed, tmp_path):
    # 14 train images, batch 4 → 3 steps/epoch; 20 steps cross several epochs, prune + defrost ticks
    s1, l1, sa1, h1, lg1 = _make(packed, tmp_path / "a")
    train(s1, l1, sa1, 20, h1, lg1, 5)
    ref = _snapshot(s1)
    assert s1.halt.n_pruned() > 0

    s2, l2, sa2, h2, lg2 = _make(packed, tmp_path / "b")
    train(s2, l2, sa2, 10, h2, lg2, 5)
    path = checkpoint.save(s2, tmp_path / "b")
    s3, l3, sa3, h3, lg3 = _make(packed, tmp_path / "b")
    checkpoint.load(s3, path)
    assert s3.step == 10
    train(s3, l3, sa3, 20, h3, lg3, 5)
    got = _snapshot(s3)
    for a_list, b_list in zip(ref, got):
        assert len(a_list) == len(b_list)
        for a, b in zip(a_list, b_list):
            assert torch.equal(a, b)
    assert s3.pruner.history[-1] == s1.pruner.history[-1]


@pytest.mark.parametrize("mixup", [False, True])
@pytest.mark.parametrize(("start", "expected_smoothing"), [(0, [0.1, 0.1, 0.4, 0.4]), (3, [0.4])])
def test_training_label_smoothing_switch(tmp_path, mixup, start, expected_smoothing):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, "optim.lr=0", "aug.re_prob=0", "aug.mixup_prob=0", "aug.smoothing=0.1",
        "train.label_smoothing_switch={step: 2, value: 0.4}",
    ])
    model = TinyNet()
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([1., -1.]))
    state = build_state(cfg, model=model, num_classes=2)
    if not mixup:
        state.gpu_train = lambda x, y: (x.float(), y)
    dataset = SeededDataset(TensorDataset(torch.zeros(16, 3, 32, 32, dtype=torch.uint8),
                                          torch.zeros(16, dtype=torch.long)), cfg.seed)
    sampler = EpochSampler(len(dataset), cfg.seed)
    loader = DataLoader(dataset, sampler=sampler, batch_size=4)
    state.step = start
    logger = Logger(tmp_path, tensorboard=False)
    try:
        train(state, loader, sampler, 4, [], logger, log_every=1)
    finally:
        logger.close()

    # Fixed logits [1, -1] and class 0 yield CE = log(1 + exp(-2)) + smoothing.
    metrics = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["loss"] for row in metrics if row["kind"] == "train"] == pytest.approx(
        [math.log1p(math.exp(-2)) + smoothing for smoothing in expected_smoothing]
    )
    assert cfg.aug.smoothing == 0.1
    assert to_dict(cfg.train.label_smoothing_switch) == {"step": 2, "value": 0.4}


@pytest.mark.parametrize("switch", [
    True, {}, {"step": 0, "value": 0.1}, {"step": True, "value": 0.1}, {"step": 2.0, "value": 0.1},
    {"step": 2, "value": True}, {"step": 2, "value": "0.1"}, {"step": 2, "value": 1},
    {"step": 2, "value": -0.1}, {"step": 2, "value": float("inf")}, {"step": 2, "value": float("nan")},
])
def test_training_rejects_invalid_label_smoothing_switch(packed, tmp_path, switch):
    state, loader, sampler, *_ = _make(packed, tmp_path)
    state.cfg.train.label_smoothing_switch = switch
    with pytest.raises(ValueError, match="label_smoothing_switch"):
        train(state, loader, sampler, 1, [])
    assert state.step == 0


@pytest.mark.parametrize("start", [0, 3])
def test_training_resolution_switch_preserves_sample_order_and_updates(tmp_path, start):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, "aug.img_size=64", "aug.train_img_size=48", "train.full_resolution_after=2",
    ])
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    state.step = start
    seen = []

    def make_loader(size):
        labels = torch.arange(20) % 2
        indices = torch.arange(20, dtype=torch.uint8).reshape(-1, 1, 1, 1)
        dataset = SeededDataset(TensorDataset(indices.expand(-1, 3, size, size).clone(), labels), cfg.seed)
        sampler = EpochSampler(len(dataset), cfg.seed)
        return DataLoader(dataset, sampler=sampler, batch_size=4), sampler

    def gpu_train(images, labels):
        seen.append((state.step, images.shape[-1], images[:, 0, 0, 0].tolist()))
        return images.float() / 255, labels

    state.gpu_train = gpu_train
    loader, sampler = make_loader(48)
    logger = Logger(tmp_path, tensorboard=False)
    try:
        train(state, loader, sampler, 6, [], logger,
              full_resolution_loader=lambda: make_loader(cfg.aug.img_size))
    finally:
        logger.close()

    expected = []
    for step in range(start, 6):
        epoch, offset = divmod(step, 5)
        indices = sampler.order(epoch)[offset * 4:(offset + 1) * 4].tolist()
        expected.append((step, 48 if step < 2 else cfg.aug.img_size, indices))
    assert seen == expected
    assert state.step == 6 and state.scheduler.last_epoch == 6 - start
    events = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    switches = [row for row in events if row["kind"] == "training_resolution_switch"]
    assert [(row["step"], row["configured_step"], row["img_size"]) for row in switches] == [
        (max(2, start), 2, cfg.aug.img_size),
    ]


def test_fixed_mask_weight_average_resumes_mid_interval(packed, tmp_path):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, f"data.root={packed}", "prune.enabled=false", "defrost.enabled=false",
        "train.eval_every=2", "train.recovery_weight_average_every=2",
    ])
    original = TinyNet().state_dict()

    def replay():
        state = build_state(cfg, model=TinyNet(), num_classes=2)
        state.model.load_state_dict(original)
        loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
        return state, loader, sampler

    whole, loader, sampler = replay()
    train(whole, loader, sampler, 4, [])
    partial, loader, sampler = replay()
    train(partial, loader, sampler, 1, [])
    stored = checkpoint.save(partial, tmp_path)
    resumed, loader, sampler = replay()
    checkpoint.load(resumed, stored)
    assert resumed.recovery_average.anchors is not None
    train(resumed, loader, sampler, 4, [])
    for wanted, actual in zip(whole.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(actual, wanted)
    assert resumed.recovery_average.state_dict()["anchors"] is None


@pytest.mark.parametrize(("tail_updates", "spaced", "ordinary"), [
    (500, False, False), (1000, False, False), (250, True, False), (500, True, False),
    (250, True, True), (500, True, True),
])
def test_staged_control_resumes_with_the_same_weights_optimizer_and_holdouts(
    packed, tmp_path, monkeypatch, tail_updates, spaced, ordinary,
):
    subprocess.run([sys.executable, str(ROOT / "scripts/predecode.py"), "--root", str(packed),
                    "--split", "holdout", "--size", "32", "--workers", "0"], check=True, capture_output=True)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    entry = importlib.import_module("train")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(entry, "build_state", lambda cfg: build_state(cfg, model=TinyNet(), num_classes=2))
    cfg = ROOT / "configs/base.yaml"
    start, stage = 13, 263
    end = stage + tail_updates
    if spaced:
        end = start + (3250 if ordinary else 2250)
        stage = end - tail_updates
        good = {"top1": .84, "top5": .96, "loss": .63}
        monkeypatch.setattr("sparsify.train.hooks.evaluate", lambda *_: good)
        monkeypatch.setattr("sparsify.train.hooks.evaluate_deterministic_holdout", lambda *_: good)
    average_from = start + (2250 if ordinary else 1000 if spaced else 0)
    options = [*OVERRIDES, f"data.root={packed}", "data.eval_splits=[holdout]", "collector.enabled=false",
               "prune.enabled=false", "defrost.enabled=false", f"train.steps={end - start}", "train.keep_last=2",
               "train.eval_every=250", "train.eval_relative=true", "train.recovery_weight_average_every=250",
               f"train.fixed_recovery_average_start={average_from}", "train.log_every=250"]
    if spaced:
        strict_start = start + 2750 if ordinary else average_from + 250
        decay_start = start + 2000 if ordinary else average_from
        options.extend(["train.eval_at_start=false", "train.early_holdout_every=500", "train.max_holdout_loss=.72",
                        "train.min_holdout_top1=.82", "train.deterministic_recovery_holdout=true",
                        f"train.deterministic_recovery_holdout_start={strict_start}", f"train.ckpt_every={end-start}",
                        "optim.schedule=linear_tail_recovery", f"optim.recovery_start_step={decay_start}",
                        "optim.recovery_decay_steps=1250", "optim.min_lr_ratio=.5"])
    parent = build_state(load(cfg, options), model=TinyNet(), num_classes=2)
    parent.step = start
    if spaced:
        parent.scheduler.last_epoch = start
    parent_path = checkpoint.save(parent, tmp_path / "parent")

    def run(name, flags=(), overrides=()):
        monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(cfg), "--init", str(parent_path), *flags,
                                       "--set", *options, f"run={name}", *overrides])
        entry.main()
        return tmp_path / "runs" / name

    whole_run = run("whole")
    stage_options = [f"train.staged_endpoint={stage}"]
    staged_run = run("staged", ["--stop-at-stage"], stage_options)
    assert checkpoint.resolve(staged_run, "latest").name == f"step_{stage:08d}"
    assert json.loads((staged_run / "config.json").read_text())["train"]["steps"] == end - start
    run("staged", ["--resume", "latest"], stage_options)
    assert checkpoint.exists(staged_run, stage) is not None
    assert checkpoint.resolve(staged_run, "latest").name == f"step_{end:08d}"

    whole, resumed = (build_state(load(cfg, options), model=TinyNet(), num_classes=2) for _ in range(2))
    checkpoint.load(whole, checkpoint.resolve(whole_run, "latest"))
    checkpoint.load(resumed, checkpoint.resolve(staged_run, "latest"))
    for wanted, actual in zip(whole.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(actual, wanted)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(resumed.optimizer.state[actual][key], whole.optimizer.state[wanted][key])
    assert resumed.scheduler.state_dict() == whole.scheduler.state_dict()

    def holdouts(run_dir):
        metrics = map(json.loads, (run_dir / "metrics.jsonl").read_text().splitlines())
        return [(row["step"], row["loss"], row["top1"], row.get("evaluator")) for row in metrics if row["kind"] == "holdout"]

    measured = holdouts(staged_run)
    expected_steps = list(range(stage, end + 1, 250))
    if spaced:
        expected_steps = [*range(start + 500, strict_start, 500), *range(strict_start, end + 1, 250)]
    assert [row[0] for row in measured] == expected_steps
    if spaced:
        assert [row[-1] for row in measured] == ["deterministic_eager" if step >= strict_start else None for step in expected_steps]
    assert measured == holdouts(whole_run)
    # A resumed reference can take more than one checkpoint before the tail completes.
    resumed.cfg.train.staged_endpoint = stage
    resumed.step = end + 1
    checkpoint.save(resumed, staged_run, keep_last=2)
    assert checkpoint.exists(staged_run, stage) is not None


@pytest.mark.parametrize("resume_step", [5, 6, 7, 8])
@pytest.mark.parametrize("raised_lr", [None, .0075])
@pytest.mark.parametrize("delay", [0, 2])
def test_bounded_weight_average_starts_after_final_return_and_resumes(packed, tmp_path, resume_step, raised_lr, delay):
    start = 13
    average_offset = 6 + delay
    lr_options = ([f"optim.averaged_recovery_lr={raised_lr}", f"optim.averaged_recovery_switch_step={start + average_offset}"]
                  if raised_lr is not None else [])
    average_options = [f"train.moving_recovery_average_start={start + average_offset}"] if delay else []
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, f"data.root={packed}", "prune.bounded_pack=calibration.pt", "prune.bounded_method=curvature",
        "prune.fresh_window=true", "prune.budget_neg=0", "prune.until_offset=3", "defrost.until_offset=4",
        f"train.collect_until_step={start + 4}", "train.eval_every=2", "train.eval_relative=true",
        "train.recovery_weight_average_every=2",
        "optim.schedule=step_recovery", f"optim.recovery_switch_step={start + 2}", "optim.recovery_lr=.005",
        *lr_options, *average_options,
    ])
    original = TinyNet().state_dict()

    def replay():
        state = build_state(cfg, model=TinyNet(), num_classes=2)
        state.model.load_state_dict(original)
        state.step = start
        state.scheduler.last_epoch = start
        apply_hparams(state)
        loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
        observed = []
        rates = []

        def watch_lr(_optimizer, _args, _kwargs):
            rates.append(state.optimizer.param_groups[0]["lr"])

        state.optimizer.register_step_pre_hook(watch_lr)

        def watch(state):
            observed.append((state.step, state.recovery_average.anchor_step))

        hooks = [Hook(3, lambda _state: None, offset=start, name="prune", after=start, until=start + 3),
                 Hook(3, lambda _state: None, offset=start + 1, name="defrost", after=start, until=start + 4),
                 Hook(2, watch, offset=start, name="eval")]
        return state, loader, sampler, hooks, observed, rates

    whole, loader, sampler, hooks, observed, rates = replay()
    train(whole, loader, sampler, start + 10, hooks)
    assert observed == [(start + offset, start + offset if offset >= average_offset else None) for offset in range(2, 11, 2)]
    assert rates == [0.01] * 2 + [.005] * (average_offset - 2) + [raised_lr or .005] * (10 - average_offset)
    partial, loader, sampler, hooks, _, _ = replay()
    train(partial, loader, sampler, start + resume_step, hooks)
    assert (partial.recovery_average.anchors is None) == (resume_step < average_offset)
    stored = checkpoint.save(partial, tmp_path)
    saved = torch.load(stored / "recovery_average.pt", weights_only=True)
    assert (saved["anchors"] is not None) == (resume_step == average_offset + 1)
    resumed, loader, sampler, hooks, _, resumed_rates = replay()
    checkpoint.load(resumed, stored)
    train(resumed, loader, sampler, start + 10, hooks)
    assert resumed_rates == rates[resume_step:]
    for wanted, actual in zip(whole.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(actual, wanted)


def test_single_opening_runs_only_its_return_and_starts_averaging_after_it(packed):
    start = 13
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, f"data.root={packed}", "prune.bounded_pack=frozen.pt", "prune.bounded_method=curvature",
        "prune.bounded_digest=checked", "prune.bounded_single_opening=true", "prune.fresh_window=true",
        "prune.budget_neg=0", "prune.until_offset=0", "defrost.until_offset=1",
        f"train.collect_until_step={start + 1}", "train.eval_every=2", "train.eval_relative=true",
        "train.recovery_weight_average_every=2", f"train.moving_recovery_average_start={start + 2}",
    ])
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    state.step = start
    observed = []
    loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
    hooks = [Hook(3, lambda _: pytest.fail("repeated the archived opening"), offset=start, name="prune", after=start, until=start),
             Hook(3, lambda state: observed.append(("return", state.step)), offset=start + 1,
                  name="defrost", after=start, until=start + 1),
             Hook(2, lambda state: observed.append(("average", state.recovery_average.anchor_step)), offset=start, name="eval")]
    with pytest.raises(ValueError, match="does not follow the bounded return"):
        train(state, loader, sampler, start + 4, hooks)
    state.tracker["bounded_initial"] = {"sha256": "checked", "method": "curvature"}
    train(state, loader, sampler, start + 4, hooks)
    assert observed == [("return", start + 1), ("average", start + 2), ("average", start + 4)]


def test_direct_no_cut_control_matches_the_checkpoint_handoff(packed, tmp_path):
    start, boundary, end = 10, 18, 24
    average_from = start + 2
    common = [*OVERRIDES, f"data.root={packed}", "collector.enabled=false", "prune.enabled=false", "defrost.enabled=false",
              "train.eval_every=2", "train.eval_relative=true", "train.recovery_weight_average_every=2"]

    def build(anchor, *optim):
        cfg = load(ROOT / "configs/base.yaml", [*common, f"train.fixed_recovery_average_start={anchor}", *optim])
        return build_state(cfg, model=TinyNet(), num_classes=2)

    def advance(state, limit):
        loader, sampler = train_loader(packed, aug_cfg(state.cfg), 4, state.cfg.seed, workers=0)
        rates, logits = [], []
        state.optimizer.register_step_pre_hook(lambda optimizer, *_: rates.append([g["lr"] for g in optimizer.param_groups]))

        def score(state):
            if state.step > boundary:
                with torch.no_grad():
                    logits.append(state.model(torch.ones(1, 3, 16, 16)).detach().clone())

        train(state, loader, sampler, limit, [Hook(2, score, start, "eval")])
        return rates, logits

    parent = build(average_from, "optim.schedule=constant")
    parent.step = parent.scheduler.last_epoch = start
    source = checkpoint.save(parent, tmp_path / "parent")

    prefix = build(average_from, "optim.schedule=linear_tail_recovery", f"optim.recovery_start_step={average_from}",
                   "optim.recovery_decay_steps=10", "optim.min_lr_ratio=1")
    checkpoint.load(prefix, source, branch=True)
    prefix_rates, _ = advance(prefix, boundary)
    handoff = checkpoint.save(prefix, tmp_path / "prefix")

    tail = build(boundary, "optim.schedule=constant")
    checkpoint.load(tail, handoff, branch=True)
    tail_rates, tail_logits = advance(tail, end)

    direct = build(average_from, "optim.schedule=constant")
    checkpoint.load(direct, source, branch=True)
    direct_rates, direct_logits = advance(direct, end)
    assert direct_rates == prefix_rates + tail_rates
    assert torch.equal(torch.stack(direct_logits), torch.stack(tail_logits))
    assert direct.scheduler.state_dict() == tail.scheduler.state_dict()
    for wanted, actual in zip(tail.model.parameters(), direct.model.parameters(), strict=True):
        assert torch.equal(actual, wanted)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(direct.optimizer.state[actual][key], tail.optimizer.state[wanted][key])


@pytest.mark.parametrize("cuts", [1, 2, 4, 8, 13])
def test_bounded_checkpoint_retires_gradients_only_after_final_return(packed, tmp_path, monkeypatch, cuts):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    pilot = importlib.import_module("pruning_pilot")
    sustained = importlib.import_module("pruning_sustained")
    start, offset, digest = 13, 69, "a" * 64
    last_cut = start + (cuts - 1) * 132
    returned = last_cut + offset
    overrides = [*OVERRIDES, f"data.root={packed}", f"init.ckpt=parent/ckpt/step_{start:08d}",
                 "collector.enabled=true", "collector.beta=0", "prune.every=132", "prune.budget_neg=0",
                 "prune.bounded_pack=frozen.pt", "prune.bounded_method=curvature", f"prune.bounded_digest={digest}",
                 f"prune.bounded_single_opening={str(cuts == 1).lower()}", "prune.fresh_window=true",
                 f"prune.until_offset={last_cut - start}", "defrost.every=132", "defrost.offset=69",
                 f"defrost.until_offset={returned - start}", "defrost.repair_recent=true",
                 f"train.collect_until_step={returned}", "train.retire_expired_collector=true", "train.eval_every=2", "train.eval_relative=true",
                 "train.recovery_weight_average_every=2", f"train.moving_recovery_average_start={returned + 1}"]
    if cuts in (2, 8, 13):
        overrides.append("prune.layer_prefix=blocks.3.")
    if cuts in (8, 13):
        overrides.extend(("prune.exclude_groups=[stem, classifier]", "defrost.protect_ticks=8"))

    class ScopedTinyNet(TinyNet):
        def __init__(self):
            super().__init__()
            self.blocks = nn.Sequential(nn.Identity(), nn.Identity(), nn.Identity(), nn.Sequential(self.pw))
            del self.pw

        def forward(self, x):
            return self.classifier(torch.relu(self.blocks(self.dw(torch.relu(self.c1(x))))).mean((2, 3)))

    model = ScopedTinyNet if cuts in (2, 8, 13) else TinyNet

    def build():
        torch.manual_seed(0)
        return build_state(load(ROOT / "configs/base.yaml", overrides), model=model(), num_classes=2)

    def apply_cut(state):
        slot = next(i for i, p in enumerate(state.halt.params) if p.ndim == 4 and p.shape[-2:] == (1, 1))
        parameter = state.halt.params[slot]
        indices = (~state.halt.masks[slot].flatten()).nonzero().flatten()[:16 if cuts == 1 else 4]
        assert indices.numel()
        state.defroster.stage_recent_victims(state.step, {slot: (indices, parameter.detach().flatten()[indices])})
        masks = [None] * len(state.halt.params)
        masks[slot] = torch.zeros_like(parameter, dtype=torch.bool)
        masks[slot].flatten()[indices] = True
        state.removed_since_defrost = state.halt.prune(masks)
        state.pruner.history.append({"step": state.step})
        state.collector.reset()

    def open_mask(state):
        state.step = start
        apply_cut(state)
        state.tracker["bounded_initial"] = {"sha256": digest, "method": "curvature"}

    def advance(state, end):
        loader, sampler = train_loader(packed, aug_cfg(state.cfg), 4, state.cfg.seed, workers=0)
        with closing(Logger(tmp_path / "logs", tensorboard=False)) as logger:
            hooks = [Hook(132, apply_cut, start, "prune", after=start, until=last_cut),
                     Hook(132, defrost_hook(logger, recent_offset=offset), start + offset, "defrost", after=start, until=returned),
                     Hook(2, lambda _: None, start, "eval")]
            train(state, loader, sampler, end, hooks)

    def same_training_state(a, b):
        for expected, actual in zip(a.model.parameters(), b.model.parameters(), strict=True):
            assert torch.equal(actual, expected)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                assert torch.equal(b.optimizer.state[actual][key], a.optimizer.state[expected][key])
        assert a.scheduler.state_dict() == b.scheduler.state_dict()
        assert all(torch.equal(x, y) for x, y in zip(a.halt.masks + a.halt.protect, b.halt.masks + b.halt.protect, strict=True))

    baseline, partial = build(), build()
    open_mask(baseline)
    open_mask(partial)
    end = returned + 7
    advance(baseline, end)
    run = tmp_path / "moving"
    run.mkdir()
    config = run / "config.json"
    config.write_text(json.dumps(to_dict(partial.cfg)))
    if cuts > 1:
        advance(partial, start + offset + 1)
        assert (checkpoint.save(partial, run) / "collector.pt").is_file()
    advance(partial, returned - 2)
    before = checkpoint.save(partial, run)
    assert (before / "collector.pt").is_file()
    resumed = build()
    checkpoint.load(resumed, before)
    assert resumed.collector.steps == offset - 2
    assert all(value.dtype == torch.float32 for value in resumed.collector.grads)
    advance(resumed, returned)
    assert (checkpoint.save(resumed, run) / "collector.pt").is_file()
    advance(resumed, returned + 3)
    compact = checkpoint.save(resumed, run)
    meta_path = compact / "meta.json"
    meta = json.loads(meta_path.read_bytes())
    expected = {"version": 1, "cut_step": last_cut, "return_step": returned, "opening_sha256": digest}
    if cuts > 1:
        expected.update(version=2, cut_steps=list(range(start, last_cut + 1, 132)))
    assert meta[checkpoint.EXPIRED_COLLECTOR] == expected
    assert not (compact / "collector.pt").exists()
    assert pilot.complete_checkpoint(run, resumed.step) == compact
    if cuts in (8, 13):
        from sparsify.train.checkpoint_format import expired_collector_receipt

        unscoped = to_dict(resumed.cfg)
        del unscoped["prune"]["layer_prefix"]
        assert expired_collector_receipt(unscoped, meta) is None
    files = sustained.checkpoint_digest_files(compact)
    assert config in files and "collector.pt" not in {file.name for file in files}
    with pytest.raises(ValueError, match="gradient window ended"):
        saved_collector_path(compact)

    continued = build()
    checkpoint.load(continued, compact)
    assert continued.collector.steps == 0
    advance(continued, end)
    same_training_state(baseline, continued)
    assert baseline.defroster.history == continued.defroster.history
    assert all(torch.equal(x, y) for x, y in zip(baseline.recovery_average.anchors, continued.recovery_average.anchors, strict=True))
    assert not (checkpoint.save(continued, run) / "collector.pt").exists()

    legacy_run = tmp_path / "legacy"
    legacy_run.mkdir()
    legacy_recipe = to_dict(resumed.cfg)
    legacy_recipe["train"].pop("retire_expired_collector")
    (legacy_run / "config.json").write_text(json.dumps(legacy_recipe))
    legacy = checkpoint.save(resumed, legacy_run)
    assert (legacy / "collector.pt").is_file()
    full_resume = build()
    checkpoint.load(full_resume, legacy)
    assert full_resume.collector.steps == offset
    fresh, from_legacy = build(), build()
    timings = {}
    checkpoint.load(fresh, compact, branch=True, fresh_gradients=True, component_timings=timings)
    checkpoint.load(from_legacy, legacy, branch=True, fresh_gradients=True)
    assert set(timings) == {"model", "optimizer", "halt"}
    assert all(row["read_seconds"] >= 0 and row["apply_seconds"] >= 0 for row in timings.values())
    same_training_state(fresh, from_legacy)
    assert fresh.collector.steps == from_legacy.collector.steps == 0
    with pytest.raises(ValueError, match="requires fresh gradients"):
        checkpoint.load(build(), compact, branch=True)

    benchmark = importlib.import_module("pruning_2070")
    pin = tmp_path / "benchmark-parent"
    benchmark.pin_checkpoint(compact, pin)
    fixed_cfg = load(ROOT / "configs/base.yaml", [*OVERRIDES, "collector.enabled=false", "prune.enabled=false", "defrost.enabled=false"])
    fixed = build_state(fixed_cfg, model=model(), num_classes=2)
    checkpoint.load(fixed, pin, branch=True)
    same_training_state(fresh, fixed)

    defroster_path = compact / "defroster.pt"
    original_return = defroster_path.read_bytes()
    changed_return = torch.load(defroster_path, weights_only=True)
    changed_return["history"][-cuts]["step"] -= 1
    torch.save(changed_return, defroster_path)
    with pytest.raises(ValueError, match="does not match the saved return history"):
        checkpoint.load(build(), compact)
    defroster_path.write_bytes(original_return)

    meta[checkpoint.EXPIRED_COLLECTOR]["return_step"] += 1
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(pilot.IncompleteCheckpoint, match="Incomplete checkpoint"):
        pilot.complete_checkpoint(run, resumed.step)
    with pytest.raises(ValueError, match="Invalid expired gradient collector receipt"):
        sustained.checkpoint_digest_files(compact)
    with pytest.raises(ValueError, match="Invalid expired gradient collector receipt"):
        checkpoint.load(build(), compact)
    meta.pop(checkpoint.EXPIRED_COLLECTOR)
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="requires saved gradients"):
        checkpoint.load(build(), compact)


def test_fixed_control_reproduces_bounded_softplus_prefix(packed):
    base = ROOT / "configs/base.yaml"
    common = [*OVERRIDES, f"data.root={packed}", "aug.smoothing=0", "aug.mixup=0", "aug.cutmix=0",
              "train.eval_every=2", "train.eval_relative=true",
              "train.recovery_weight_average_every=2", "train.averaged_recovery_margin_weight=.1",
              "optim.schedule=step_recovery", "optim.recovery_switch_step=2", "optim.recovery_lr=.005",
              "optim.averaged_recovery_switch_step=6", "optim.averaged_recovery_lr=.0075"]
    moving = load(base, [*common, "prune.bounded_pack=frozen.pt", "prune.bounded_method=curvature", "prune.fresh_window=true",
                         "prune.budget_neg=0", "prune.until_offset=3", "defrost.until_offset=4", "train.collect_until_step=4"])
    fixed = load(base, [*common, "prune.enabled=false", "defrost.enabled=false", "collector.enabled=false",
                        "train.fixed_recovery_average_start=6"])
    original = TinyNet().state_dict()
    states = []
    for cfg in (moving, fixed):
        state = build_state(cfg, model=TinyNet(), num_classes=2)
        state.model.load_state_dict(original)
        loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
        hooks = [Hook(2, lambda _state: None, name="eval")]
        if cfg.prune.enabled:
            hooks.extend([Hook(3, lambda _state: None, name="prune", until=3),
                          Hook(3, lambda _state: None, name="defrost", offset=1, until=4)])
        train(state, loader, sampler, 10, hooks)
        assert state.recovery_average.anchor_step == 10 and state.optimizer.param_groups[0]["lr"] == .0075
        states.append(state)
    for a, b in zip(states[0].model.parameters(), states[1].model.parameters(), strict=True):
        assert torch.equal(a, b)


def test_averaged_feature_phase_switches_at_the_anchor_and_resumes(packed, tmp_path):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, f"data.root={packed}", "prune.enabled=false", "defrost.enabled=false", "collector.enabled=false",
        "train.eval_every=2", "train.recovery_weight_average_every=2", "train.fixed_recovery_average_start=4",
        "train.averaged_fixed_tail_blocks=1",
    ])
    original = TinyBackbone().state_dict()

    def setup():
        state = build_state(cfg, model=TinyBackbone(), num_classes=2)
        state.model.load_state_dict(original)
        loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
        return state, loader, sampler

    def eval_weights(state):
        seen.append((state.step, state.model.c1.weight.requires_grad))

    seen = []
    hooks = [Hook(2, eval_weights, name="eval")]
    whole, loader, sampler = setup()
    train(whole, loader, sampler, 8, hooks)
    assert seen == [(2, True), (4, True), (6, False), (8, False)]
    assert whole.optimizer.state[whole.model.c1.weight]["step"] == 4
    assert whole.optimizer.state[whole.model.classifier.weight]["step"] == 8
    split, loader, sampler = setup()
    train(split, loader, sampler, 6, hooks)
    resumed, loader, sampler = setup()
    checkpoint.load(resumed, checkpoint.save(split, tmp_path))
    train(resumed, loader, sampler, 8, hooks)
    for wanted, actual in zip(whole.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(wanted, actual)


@pytest.mark.parametrize("backbone_only", [False, True])
def test_named_backbone_recovery_keeps_checkpointed_gradients_and_resumes(packed, tmp_path, backbone_only):
    from timm.models._manipulate import checkpoint_seq

    class CheckpointedBackbone(TinyBackbone):
        def __init__(self):
            super().__init__()
            self.blocks.append(nn.Sequential(nn.Linear(32, 32), nn.Linear(32, 32)))

        def forward(self, x):
            h = self.pw(self.dw(torch.relu(self.c1(x)))).mean((2, 3))
            for stage in self.blocks:
                h = checkpoint_seq(stage, h) if self.grad_checkpointing else stage(h)
            return self.classifier(self.msfa(h))

    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, f"data.root={packed}", "prune.enabled=false", "defrost.enabled=false", "collector.enabled=false",
        "train.eval_every=2", "train.recovery_weight_average_every=2", "train.fixed_recovery_average_start=4",
        "train.averaged_fixed_backbone_blocks=[[0,0],[1,0]]",
        *(["train.averaged_fixed_backbone_only=true"] if backbone_only else []),
    ])
    original = CheckpointedBackbone().state_dict()
    scope = ("blocks.0.0.", "blocks.1.0.") if backbone_only else ("blocks.0.0.", "blocks.1.0.", "msfa.", "classifier.")
    expected = {name for name in original if name.startswith(scope)}

    def replay(end, run_dir, resume=None):
        state = build_state(cfg, model=CheckpointedBackbone(), num_classes=2)
        state.model.load_state_dict(original)
        if resume is not None:
            checkpoint.load(state, resume)
        loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
        logger = Logger(run_dir, tensorboard=False)
        gradients = []

        def observe(current):
            gradients.append((current.step, {name for name, p in current.model.named_parameters() if p.grad is not None}))

        train(state, loader, sampler, end, [Hook(2, lambda _: None, name="eval")], logger, after_backward=observe)
        logger.close()
        events = [row for line in (run_dir / "metrics.jsonl").read_text().splitlines()
                  if (row := json.loads(line))["kind"] == "fixed_feature_recovery"]
        return state, gradients, events

    whole, gradients, events = replay(8, tmp_path / "whole")
    assert gradients == [(step, set(original) if step < 4 else expected) for step in range(8)]
    assert [event["step"] for event in events] == [4]
    assert events[0]["configured_step"] == 4 and events[0]["backbone_blocks"] == [[0, 0], [1, 0]]
    assert events[0]["trainable_parameters"] == sum(original[name].numel() for name in expected)
    assert events[0].get("backbone_only", False) is backbone_only and "last_blocks" not in events[0]
    assert whole.model.grad_checkpointing
    for name, param in whole.model.named_parameters():
        assert whole.optimizer.state[param]["step"] == (8 if name in expected else 4)
    if backbone_only:
        prefix, _, _ = replay(4, tmp_path / "prefix")
        for name, tensor in prefix.model.state_dict().items():
            assert torch.equal(tensor, whole.model.state_dict()[name]) is (name not in expected)

    split, _, _ = replay(5, tmp_path / "split")
    stored = checkpoint.save(split, tmp_path / "saved")
    resumed, gradients, events = replay(8, tmp_path / "resumed", stored)
    assert gradients == [(step, expected) for step in range(5, 8)]
    assert [(event["step"], event["configured_step"]) for event in events] == [(5, 4)]
    assert resumed.model.grad_checkpointing
    for wanted, actual in zip(whole.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(wanted, actual)


@pytest.mark.parametrize("overrides", [
    ["train.averaged_fixed_backbone_blocks=[[0,0],[0,0]]"],
    ["train.averaged_fixed_backbone_blocks=[[0,2]]"],
    ["train.averaged_fixed_backbone_blocks=[[1,0]]"],
    ["train.averaged_fixed_backbone_blocks=[[0,false]]"],
    ["train.averaged_fixed_backbone_blocks=[[-1,0]]"],
    ["train.averaged_fixed_backbone_blocks=[0,0]"],
    ["train.averaged_fixed_backbone_only=true", "train.averaged_fixed_backbone_blocks=[]"],
    ["train.averaged_fixed_backbone_only=true", "train.averaged_fixed_backbone_blocks=null"],
    ["train.fixed_recovery_average_start=null"],
    ["train.averaged_fixed_tail_blocks=0"],
    ["train.fixed_tail_blocks=0"],
    ["train.head_only=true"],
    ["collector.enabled=true"],
])
def test_named_backbone_recovery_rejects_invalid_scope(overrides):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, "prune.enabled=false", "defrost.enabled=false", "collector.enabled=false", "train.eval_every=2",
        "train.recovery_weight_average_every=2", "train.fixed_recovery_average_start=4",
        "train.averaged_fixed_backbone_blocks=[[0,0]]", *overrides,
    ])
    with pytest.raises(ValueError, match="(?i)backbone|averaging|average anchor"):
        build_state(cfg, model=TinyBackbone(), num_classes=2)


def test_named_backbone_recovery_rejects_separate_training_forward():
    from sparsify.train.loop import configure_training

    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, "prune.enabled=false", "defrost.enabled=false", "collector.enabled=false", "train.eval_every=2",
        "train.recovery_weight_average_every=2", "train.fixed_recovery_average_start=4",
    ])
    state = build_state(cfg, model=TinyBackbone(), num_classes=2)
    state.training_forward = state.fwd
    cfg.train.averaged_fixed_backbone_blocks = [[0, 0]]
    with pytest.raises(ValueError, match="exclusive explicit fixed-mask"):
        configure_training(state)


@pytest.mark.parametrize(("prior", "requested", "prior_only", "requested_only", "error"), [
    ([[0, 0]], "[[0,1]]", False, False, "blocks"),
    (None, "[[0,0]]", False, False, "blocks"),
    (None, "null", False, False, None),
    ([[0, 0]], "[[0,0]]", True, False, "scope"),
    ([[0, 0]], "[[0,0]]", False, True, "scope"),
])
def test_named_backbone_recovery_resume_checks_config_identity(tmp_path, monkeypatch, prior, requested,
                                                               prior_only, requested_only, error):
    import importlib
    import sys

    config = ROOT / "configs/base.yaml"
    overrides = [*OVERRIDES, "run=named", "prune.enabled=false", "defrost.enabled=false", "collector.enabled=false",
                 "train.eval_every=2", "train.recovery_weight_average_every=2", "train.fixed_recovery_average_start=4"]
    previous = to_dict(load(config, overrides))
    if prior is not None:
        previous["train"]["averaged_fixed_backbone_blocks"] = prior
    if prior_only:
        previous["train"]["averaged_fixed_backbone_only"] = True
    run = tmp_path / "runs" / "named"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(previous))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), "--resume", "latest",
                                      "--set", *overrides, f"train.averaged_fixed_backbone_blocks={requested}",
                                      f"train.averaged_fixed_backbone_only={requested_only}"])
    entrypoint = importlib.import_module("train")

    def reached_model_setup(_):
        raise RuntimeError("model setup reached")

    monkeypatch.setattr(entrypoint, "build_state", reached_model_setup)
    if error:
        with pytest.raises(ValueError, match=f"fixed backbone {error} changed on resume"):
            entrypoint.main()
    else:
        with pytest.raises(RuntimeError, match="model setup reached"):
            entrypoint.main()


def test_weight_average_rejects_moving_mask_without_a_finite_return(packed):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, f"data.root={packed}", "train.eval_every=2", "train.recovery_weight_average_every=2",
    ])
    with pytest.raises(ValueError, match="fixed-mask|bounded"):
        build_state(cfg, model=TinyNet(), num_classes=2)


@pytest.mark.parametrize(("override", "error"), [
    ("optim.averaged_recovery_switch_step=7", "first bounded weight-averaging anchor"),
    ("optim.averaged_recovery_lr=.005", "must rise"),
    ("optim.averaged_recovery_lr=.011", "at or below the initial LR"),
    ("optim.averaged_recovery_lr=.inf", "at or below the initial LR"),
    ("optim.schedule=cosine", "scheduled lower recovery LR"),
    ("train.recovery_weight_average_every=null", "first bounded weight-averaging anchor"),
])
def test_averaged_recovery_rejects_an_invalid_lr_or_anchor(packed, override, error):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, f"data.root={packed}", "prune.bounded_pack=calibration.pt", "prune.bounded_method=curvature",
        "prune.fresh_window=true", "prune.budget_neg=0", "prune.until_offset=3", "defrost.until_offset=4",
        "train.collect_until_step=4", "train.eval_every=2", "train.eval_relative=true",
        "train.recovery_weight_average_every=2", "optim.schedule=step_recovery", "optim.recovery_switch_step=2",
        "optim.recovery_lr=.005", "optim.averaged_recovery_switch_step=6", "optim.averaged_recovery_lr=.0075",
        override,
    ])
    with pytest.raises(ValueError, match=error):
        build_state(cfg, model=TinyNet(), num_classes=2)


def test_averaged_recovery_hard_label_margin_targets_the_strongest_competitor():
    from sparsify.train.loop import averaged_recovery_loss

    logits = torch.tensor([[3., 2., 1.], [4., 2., 0.]], requires_grad=True)
    labels = torch.tensor([0, 1])
    ce = torch.nn.functional.cross_entropy(logits, labels)
    loss = averaged_recovery_loss(logits, labels, .10)
    expected = ce + .10 * torch.nn.functional.softplus(torch.tensor([-1., 2.])).mean()
    assert torch.equal(loss, expected)
    assert torch.equal(averaged_recovery_loss(logits.detach().bfloat16(), labels, .10), expected.detach())
    (margin_grad,) = torch.autograd.grad(loss - ce, logits)
    assert margin_grad[0, 0] < 0 < margin_grad[0, 1]
    assert margin_grad[1, 1] < 0 < margin_grad[1, 0]
    assert torch.equal(margin_grad[:, 2], torch.zeros(2))
    with pytest.raises(ValueError, match="hard class labels"):
        averaged_recovery_loss(logits.detach(), torch.nn.functional.one_hot(labels, 3).float(), .10)


def test_averaged_recovery_rank_penalty_focuses_gradient_on_close_predictions():
    from sparsify.train.loop import averaged_recovery_loss

    logits = torch.tensor([[2., 2., 0.], [2., 4., 0.]], requires_grad=True)
    labels = torch.tensor([0, 0])
    ce = torch.nn.functional.cross_entropy(logits, labels)
    loss = averaged_recovery_loss(logits, labels, .15, .25)
    expected = ce + .15 * torch.sigmoid(torch.tensor([0., 8.])).mean()
    assert torch.equal(loss, expected)
    (rank_grad,) = torch.autograd.grad(loss - ce, logits)
    assert rank_grad[0, 0] < rank_grad[1, 0] < 0
    assert rank_grad[0, 1] > rank_grad[1, 1] > 0
    assert torch.equal(rank_grad[:, 2], torch.zeros(2))


@pytest.mark.parametrize(("rank", "from_start"), [
    ((), False), (("train.averaged_recovery_rank_temperature=.25",), False),
    (("train.averaged_recovery_rank_temperature=.25", "train.averaged_recovery_rank_from_start=true"), True),
])
def test_averaged_recovery_margin_respects_its_frozen_start_and_resume(packed, tmp_path, rank, from_start):
    options = [
        *OVERRIDES, f"data.root={packed}", "aug.smoothing=0", "aug.mixup=0", "aug.cutmix=0",
        "prune.bounded_pack=calibration.pt", "prune.bounded_method=curvature", "prune.fresh_window=true",
        "prune.budget_neg=0", "prune.until_offset=3", "defrost.until_offset=4", "train.collect_until_step=4",
        "train.eval_every=2", "train.eval_relative=true", "train.recovery_weight_average_every=2",
    ]
    original = TinyNet().state_dict()

    def run(*extra, steps=8, resume=None):
        cfg = load(ROOT / "configs/base.yaml", [*options, *extra])
        state = build_state(cfg, model=TinyNet(), num_classes=2)
        state.model.load_state_dict(original)
        if resume is not None:
            checkpoint.load(state, resume)
        loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
        snapshots = {}

        def capture(state):
            snapshots[state.step] = torch.cat([p.detach().flatten() for p in state.model.parameters()])

        hooks = [Hook(3, lambda _state: None, name="prune", after=0, until=3),
                 Hook(3, lambda _state: None, offset=1, name="defrost", after=0, until=4),
                 Hook(2, lambda _state: None, name="eval"), Hook(1, capture)]
        train(state, loader, sampler, steps, hooks)
        return state, snapshots

    margin = "train.averaged_recovery_margin_weight=.10"
    _, baseline = run()
    _, augmented = run(margin, *rank)
    if from_start:
        assert not torch.equal(baseline[1], augmented[1])
    else:
        for step in range(1, 7):
            assert torch.equal(baseline[step].view(torch.uint8), augmented[step].view(torch.uint8))
    assert not torch.equal(baseline[7], augmented[7])
    partial, _ = run(margin, *rank, steps=7)
    _, resumed = run(margin, *rank, resume=checkpoint.save(partial, tmp_path))
    assert torch.equal(resumed[8].view(torch.uint8), augmented[8].view(torch.uint8))


@pytest.mark.parametrize("override", [
    "train.averaged_recovery_margin_weight=.inf", "train.averaged_recovery_margin_weight=1.1",
    "train.averaged_recovery_margin_weight=0", "train.recovery_weight_average_every=null", "aug.smoothing=.10",
    "aug.mixup=.2", "aug.cutmix=.2", "train.label_smoothing_switch={step: 1, value: 0}",
    "train.averaged_recovery_rank_temperature=0", "train.averaged_recovery_rank_temperature=.inf",
    "train.averaged_recovery_rank_from_start=true",
])
def test_averaged_recovery_margin_rejects_invalid_training_inputs(packed, override):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, f"data.root={packed}", "aug.smoothing=0", "aug.mixup=0", "aug.cutmix=0",
        "prune.bounded_pack=calibration.pt", "prune.bounded_method=curvature", "prune.fresh_window=true",
        "prune.budget_neg=0", "prune.until_offset=3", "defrost.until_offset=4", "train.collect_until_step=4",
        "train.eval_every=2", "train.eval_relative=true", "train.recovery_weight_average_every=2",
        "train.averaged_recovery_margin_weight=.10", override,
    ])
    with pytest.raises(ValueError, match="Averaged recovery (margin|rank temperature)|Rank training from the first update"):
        build_state(cfg, model=TinyNet(), num_classes=2)


@pytest.mark.parametrize(("fraction", "first", "last"), [(.5, 4., 5.5), (.25, 3.5, 4.375)])
def test_delayed_weight_average_interpolates_at_the_following_boundaries(fraction, first, last):
    from sparsify.train.averaging import RecoveryWeightAverage

    parameter = nn.Parameter(torch.tensor([0.]))
    average = RecoveryWeightAverage([parameter], 2, activation_step=3, new_fraction=fraction)
    average.begin(0)
    observed = []
    with torch.no_grad():
        for step in range(1, 8):
            parameter.fill_(step)
            observed.append((average.update(step), parameter.item()))
    assert observed == [(False, 1.), (False, 2.), (False, 3.), (False, 4.), (True, first), (False, 6.), (True, last)]
    saved = average.state_dict()
    assert saved.get("new_fraction") == (None if fraction == .5 else fraction)
    RecoveryWeightAverage([parameter], 2, activation_step=3, new_fraction=fraction).load_state_dict(saved)
    with pytest.raises(ValueError, match="Invalid saved recovery weight average"):
        RecoveryWeightAverage([parameter], 2, activation_step=3, new_fraction=1 - fraction if fraction != .5 else .25).load_state_dict(saved)


def test_fixed_mask_training_without_collection_keeps_weights_and_resume(packed, tmp_path):
    options = [*OVERRIDES, f"data.root={packed}", "prune.enabled=false", "defrost.enabled=false"]
    with_collection = load(ROOT / "configs/base.yaml", options)
    without_collection = load(ROOT / "configs/base.yaml", [*options, "collector.enabled=false"])
    original = TinyNet().state_dict()
    loader, sampler = train_loader(packed, aug_cfg(with_collection), 4, with_collection.seed, workers=0)
    parent = build_state(with_collection, model=TinyNet(), num_classes=2)
    parent.model.load_state_dict(original)
    parent.halt.masks[0][0, 0, 0, 0] = True
    parent.halt.apply()
    saved_parent = checkpoint.save(parent, tmp_path / "parent")
    optimized = build_state(without_collection, model=TinyNet(), num_classes=2)
    checkpoint.load(optimized, saved_parent, branch=True)
    train(parent, loader, sampler, 4, [])
    train(optimized, loader, sampler, 2, [])
    saved = checkpoint.save(optimized, tmp_path / "control")
    assert not (saved / "collector.pt").exists()
    restored = build_state(without_collection, model=TinyNet(), num_classes=2)
    checkpoint.load(restored, saved)
    train(restored, loader, sampler, 4, [])
    for wanted, actual in zip(parent.model.parameters(), restored.model.parameters(), strict=True):
        assert torch.equal(actual, wanted)


@pytest.mark.parametrize("nonfinite", [False, True])
def test_fixed_mask_sam_uses_a_matched_second_pass_and_resumes(packed, tmp_path, nonfinite):
    class ObservedNet(TinyNet):
        def __init__(self):
            super().__init__()
            self.views = []
            self.register_buffer("forward_count", torch.zeros((), dtype=torch.int64))

        def forward(self, x):
            self.forward_count.add_(1)
            self.views.append((torch.rand(()).item(), self.c1.weight.detach().clone()))
            logits = super().forward(x)
            return logits * torch.nan if nonfinite and len(self.views) == 2 else logits

    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, f"data.root={packed}", "prune.enabled=false", "defrost.enabled=false", "collector.enabled=false",
        "train.eval_every=2", "train.recovery_weight_average_every=2", "train.fixed_recovery_average_start=0",
        "train.fixed_recovery_sam_radius=0.05",
    ])
    original = ObservedNet().state_dict()

    def replay(end, resume=None):
        model = ObservedNet()
        state = build_state(cfg, model=model, num_classes=2)
        model.load_state_dict(original)
        state.halt.masks[0][0, 0, 0, 0] = True
        state.halt.apply()
        if resume is not None:
            checkpoint.load(state, resume)
        loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
        start = state.step

        def observe(current):
            clean, perturbed = model.views[-2:]
            assert clean[0] == perturbed[0]
            assert clean[1][0, 0, 0, 0] == perturbed[1][0, 0, 0, 0] == 0
            assert not torch.equal(clean[1], perturbed[1])
            assert torch.equal(current.model.c1.weight, clean[1])

        hooks = [Hook(2, lambda _: None, name="eval")]
        if nonfinite:
            clean = model.c1.weight.detach().clone()
            with pytest.raises(FloatingPointError, match="perturbed SAM loss or gradients"):
                train(state, loader, sampler, end, hooks, after_backward=observe)
            assert state.step == 0 and not state.optimizer.state
            assert torch.equal(model.c1.weight, clean) and model.forward_count == 1
            return state
        train(state, loader, sampler, end, hooks, after_backward=observe)
        assert len(model.views) == 2 * (end - start)
        assert model.forward_count == end
        return state

    whole = replay(4)
    if nonfinite:
        return
    resumed = replay(4, checkpoint.save(replay(1), tmp_path / "sam"))
    for wanted, actual in zip(whole.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(wanted, actual)
        for key, value in whole.optimizer.state[wanted].items():
            assert torch.equal(value, resumed.optimizer.state[actual][key])
    for wanted, actual in zip(whole.halt.masks, resumed.halt.masks, strict=True):
        assert torch.equal(wanted, actual)


def test_masked_weights_are_zero_and_logged(packed, tmp_path):
    s, l, sa, h, lg = _make(packed, tmp_path)
    train(s, l, sa, 12, h, lg, 5)
    for p, m in zip(s.halt.params, s.halt.masks):
        assert (p[m] == 0).all()
    kinds = {line.split('"kind": "')[1].split('"')[0] for line in (tmp_path / "metrics.jsonl").read_text().splitlines()}
    assert {"train", "prune", "defrost"} <= kinds


def test_checkpoint_rotation(packed, tmp_path):
    s, *_ = _make(packed, tmp_path)
    for step in (1, 2, 3, 4):
        s.step = step
        checkpoint.save(s, tmp_path, keep_last=2)
    checkpoint.save(s, tmp_path, tag="baseline", keep_last=2)
    names = sorted(p.name for p in (tmp_path / "ckpt").iterdir() if p.is_dir())
    assert names == ["step_00000003", "step_00000004", "step_00000004_baseline"]
    assert checkpoint.resolve(tmp_path).name == "step_00000004_baseline"


def test_failed_checkpoint_flush_leaves_the_previous_step_available_for_retry(tmp_path, monkeypatch):
    cfg = load(ROOT / "configs/base.yaml", OVERRIDES)
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    previous = checkpoint.save(state, tmp_path, keep_last=1)
    with torch.no_grad():
        state.model.c1.weight.add_(1)
    state.step = 1
    flush_file = checkpoint.drop_page_cache

    def flush(path, sync):
        assert sync and checkpoint.resolve(tmp_path) == previous
        if path.name == "optimizer.pt":
            raise OSError("checkpoint flush failed")
        flush_file(path, sync=True)

    with monkeypatch.context() as changes:
        changes.setattr(checkpoint, "drop_page_cache", flush)
        with pytest.raises(OSError, match="checkpoint flush failed"):
            checkpoint.save(state, tmp_path, keep_last=1)
    assert checkpoint.resolve(tmp_path) == previous and previous.is_dir()
    assert checkpoint.exists(tmp_path, 1) is None
    current = checkpoint.save(state, tmp_path, keep_last=1)
    assert checkpoint.resolve(tmp_path) == current and not previous.exists()
    restored = build_state(cfg, model=TinyNet(), num_classes=2)
    checkpoint.load(restored, current)
    assert restored.step == 1 and torch.equal(restored.model.c1.weight, state.model.c1.weight)


def bounded_collector_state(progressive=False):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, "prune.bounded_pack=frozen.pt", "prune.bounded_method=curvature",
        "prune.fresh_window=true", "prune.budget_neg=0", "train.collect_until_step=4",
    ])
    if progressive:
        cfg.prune.until_offset = 3
        cfg.defrost.until_offset = 4
        cfg.train.eval_every = cfg.train.recovery_weight_average_every = 5
        cfg.train.eval_relative = True
        cfg.train.moving_recovery_average_start = 5
    else:
        cfg.train.recovery = SimpleNamespace(paired_holdout=[{"step": 5, "loss": .63, "top1": .836}])
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    state.model(torch.ones(1, 3, 32, 32)).sum().backward()
    state.collector.collect()
    return state


def fixed_mask_state():
    cfg = load(ROOT / "configs/base.yaml", [*OVERRIDES, "prune.enabled=false", "defrost.enabled=false"])
    return build_state(cfg, model=TinyNet(), num_classes=2)


@pytest.mark.parametrize("outcome", ["passed", "safety_stop", "flush_error"])
def test_terminal_holdout_stages_exact_payload_and_can_fall_back(tmp_path, monkeypatch, outcome):
    state = fixed_mask_state()
    state.step = 4
    state.model(torch.ones(1, 3, 32, 32)).square().sum().backward()
    state.optimizer.step()
    state.scheduler.step()
    expected = checkpoint.save(state, tmp_path / "synchronous")
    run = tmp_path / "staged"
    run.mkdir()
    logger = Logger(run, tensorboard=False)
    synchronous_flush = checkpoint.drop_page_cache
    attempts = []

    def flush(file, sync=False):
        if file.parent.name.startswith(".terminal_"):
            attempts.append(file.name)
            if outcome == "flush_error" and file.name == "optimizer.pt":
                raise OSError("the staging flush failed")
        synchronous_flush(file, sync=sync)

    def evaluate(model, batches, **kwargs):
        assert state._terminal_payload.step == state.step
        assert checkpoint.exists(run, state.step) is None
        return {"top1": .83 if outcome == "safety_stop" else .85, "top5": .95, "loss": .63}

    monkeypatch.setattr(checkpoint, "enough_memory_for_parent_pages", lambda: True)
    monkeypatch.setattr(checkpoint, "drop_page_cache", flush)
    monkeypatch.setattr("sparsify.train.hooks.evaluate_deterministic_holdout", evaluate)
    hook = eval_hook(logger, {"holdout": list}, run, deterministic_holdout_start=state.step,
                     min_holdout_top1=.835, stage_checkpoint_at=state.step)
    hook(state)
    logger.close()
    terminal = checkpoint.exists(run, state.step)
    if outcome == "safety_stop":
        assert terminal is not None and state.stop
    else:
        assert terminal is None and not state.stop
        terminal = checkpoint.save(state, run)
        assert json.loads((terminal / "meta.json").read_bytes())["tracker"]["best"] == .85
    assert attempts == ["model.pt", "optimizer.pt"]
    assert checkpoint.resolve(run) == terminal
    assert not list((run / "ckpt").glob(".terminal_*")) and not hasattr(state, "_terminal_payload")
    for name in checkpoint.COMPONENTS:
        original = expected / f"{name}.pt"
        if original.is_file():
            assert (terminal / original.name).read_bytes() == original.read_bytes()


@pytest.mark.parametrize("moving", [False, True])
def test_unchanged_halt_payload_survives_checkpoint_rotation(tmp_path, moving):
    state = bounded_collector_state(progressive=True) if moving else fixed_mask_state()
    state.halt.masks[0][0] = True
    state.halt.protect[0][1] = 4
    state.halt.apply()
    if moving:
        state.recovery_average.begin(3)
        state.recovery_average.update(4)
        state.recovery_average.update(5)
    state.step = 5
    first = checkpoint.save(state, tmp_path, keep_last=1)
    inode = (first / "halt.pt").stat().st_ino
    state.step = 6
    if moving:
        state.recovery_average.update(state.step)
    second = checkpoint.save(state, tmp_path, keep_last=1)
    assert not first.exists() and (second / "halt.pt").stat().st_ino == inode

    restored = bounded_collector_state(progressive=True) if moving else fixed_mask_state()
    checkpoint.load(restored, second)
    assert restored.step == state.step
    assert all(torch.equal(actual, original) for actual, original in zip(
        restored.halt.masks + restored.halt.protect, state.halt.masks + state.halt.protect, strict=True,
    ))


@pytest.mark.parametrize("invalidated", ["mask", "protection", "branch", "link_failure"])
def test_halt_serializes_when_unchanged_payload_cannot_be_proven(tmp_path, monkeypatch, invalidated):
    state = fixed_mask_state()
    run = tmp_path / "run"
    first = checkpoint.save(state, run)
    if invalidated == "mask":
        state.halt.masks[0][0] = True
    elif invalidated == "protection":
        state.halt.protect[0][1] = 4
    elif invalidated == "branch":
        checkpoint.load(state, first, branch=True)
        run = tmp_path / "other"
    else:
        def link(source, destination):
            assert source.name == destination.name == "halt.pt"
            raise OSError("Hard links are unavailable")

        monkeypatch.setattr(checkpoint.os, "link", link)
    state.step += 1
    second = checkpoint.save(state, run)
    assert not (first / "halt.pt").samefile(second / "halt.pt")
    saved = torch.load(second / "halt.pt", map_location="cpu", mmap=True, weights_only=True)
    assert all(torch.equal(actual, original) for actual, original in zip(
        saved["masks"] + saved["protect"], state.halt.masks + state.halt.protect, strict=True,
    ))


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("progressive", [False, True])
def test_frozen_collector_reuses_saved_bytes_after_collection(tmp_path, resume, progressive):
    state = bounded_collector_state(progressive)
    state.optimizer.step()
    state.step = 3
    if progressive:
        state.recovery_average.begin(state.step)
    before_last_return = checkpoint.save(state, tmp_path, keep_last=1)
    original_inode = (before_last_return / "collector.pt").stat().st_ino
    state.step = 5
    if progressive:
        state.recovery_average.update(4)
        state.recovery_average.update(state.step)
    first = checkpoint.save(state, tmp_path, keep_last=1)
    payload = first / "collector.pt"
    expected_bytes = payload.read_bytes()
    shared_inode = payload.stat().st_ino
    assert shared_inode != original_inode
    if resume:
        state = bounded_collector_state(progressive)
        checkpoint.load(state, first)
        if progressive:
            state.recovery_average.begin(state.step)
    state.optimizer.zero_grad(set_to_none=True)
    state.model(torch.ones(1, 3, 32, 32)).sum().backward()
    state.optimizer.step()
    state.step = 6
    if progressive:
        state.recovery_average.update(state.step)
    second = checkpoint.save(state, tmp_path, keep_last=1)
    assert not first.exists()
    assert (second / "collector.pt").stat().st_ino == shared_inode
    assert (second / "collector.pt").read_bytes() == expected_bytes
    restored = bounded_collector_state(progressive)
    checkpoint.load(restored, second)
    assert restored.step == 6 and restored.collector.steps == state.collector.steps
    expected_weight, restored_weight = state.model.c1.weight, restored.model.c1.weight
    assert torch.equal(restored_weight, expected_weight)
    assert torch.equal(restored.optimizer.state[restored_weight]["exp_avg"], state.optimizer.state[expected_weight]["exp_avg"])
    assert all(torch.equal(a, b) for a, b in zip(restored.collector.grads, state.collector.grads, strict=True))


@pytest.mark.parametrize("change", ["collect", "beta", "replace", "link_failure"])
def test_frozen_collector_serializes_when_previous_file_cannot_be_reused(tmp_path, monkeypatch, change):
    state = bounded_collector_state()
    state.step = 5
    first = checkpoint.save(state, tmp_path)
    payload = first / "collector.pt"
    original = payload.read_bytes()
    attempts = []
    if change == "collect":
        state.model.c1.weight.grad.mul_(2)
        state.collector.collect()
    elif change == "beta":
        state.collector.beta = .4
    elif change == "replace":
        updated = payload.with_suffix(".tmp")
        updated.write_bytes(b"unexpected content")
        updated.replace(payload)
    else:
        import errno

        link_file = checkpoint.os.link

        def link(source, target):
            if source.name != "collector.pt":
                return link_file(source, target)
            attempts.append((source, target))
            raise OSError(errno.EXDEV, "Cannot link across filesystems")

        monkeypatch.setattr(checkpoint.os, "link", link)
    state.step = 6
    second = checkpoint.save(state, tmp_path)
    current = second / "collector.pt"
    assert not current.samefile(payload)
    if change == "link_failure":
        assert len(attempts) == 1
    if change in ("replace", "link_failure"):
        assert current.read_bytes() == original
    result = torch.load(current, weights_only=True)
    assert (result["steps"], result["beta"]) == (state.collector.steps, state.collector.beta)
    assert all(torch.equal(a, b) for a, b in zip(result["grads"], state.collector.grads, strict=True))


@pytest.mark.parametrize(("protocol", "headroom"), [
    ("paired", True), ("paired", False), ("candidate_first", True), ("candidate_first", False), ("other", True),
])
def test_matched_cuda_branch_keeps_reusable_parent_pages(tmp_path, monkeypatch, protocol, headroom):
    cfg = load(ROOT / "configs/base.yaml", OVERRIDES)
    state = build_state(cfg, model=TinyNet(), num_classes=2)
    state.model(torch.ones(1, 3, 32, 32)).sum().backward()
    state.optimizer.step()
    state.scheduler.step()
    state.step = 1
    parent = checkpoint.save(state, tmp_path)
    cfg.prune.bounded_pack = "pack.pt"
    cfg.train.recovery = SimpleNamespace(
        paired_holdout=[{"step": 750, "top1": .84, "loss": .62}] if protocol == "paired" else None,
        stop_infeasible=protocol == "candidate_first",
    )
    if protocol == "candidate_first":
        cfg.prune.every = cfg.defrost.every = 132
        cfg.prune.fresh_window = True
        cfg.prune.bounded_method = "curvature"
        cfg.prune.budget_neg = 0.
        cfg.prune.until_offset, cfg.defrost.until_offset = 1848, 1917
        cfg.defrost.offset = 69
        cfg.train.collect_until_step = 1918
        cfg.train.eval_every = cfg.train.recovery_weight_average_every = 250
        cfg.train.deterministic_recovery_holdout = True
        cfg.train.moving_recovery_average_start = 2251
    restored = build_state(cfg, model=TinyNet(), num_classes=2)
    restored.device = torch.device("cuda:0")  # Exercise the CUDA path with CPU model and checkpoint tensors.
    dropped = set()
    load_tensor = torch.load

    def restore_tensor(path, *, map_location, **options):
        assert map_location == restored.device
        return load_tensor(path, map_location="cpu", **options)

    monkeypatch.setattr(checkpoint, "enough_memory_for_parent_pages", lambda: headroom)
    monkeypatch.setattr(checkpoint, "drop_page_cache", lambda path: dropped.add(path.stem))
    monkeypatch.setattr(torch, "load", restore_tensor)
    checkpoint.load(restored, parent, branch=True, fresh_gradients=True)
    loaded = {path.stem for path in parent.glob("*.pt")} - {"collector"}
    assert dropped == loaded - (checkpoint.NEXT_BRANCH_COMPONENTS if protocol != "other" and headroom else set())
    assert restored.step == 1 and torch.equal(restored.model.c1.weight, state.model.c1.weight)
    assert torch.equal(restored.optimizer.state[restored.model.c1.weight]["exp_avg"],
                       state.optimizer.state[state.model.c1.weight]["exp_avg"])


@pytest.mark.parametrize("mode", ["branch", "rotated_cache", "rotated_during_load", "resume", "fixed_reference",
                                  "resident_reference", "resident_legacy"])
def test_branch_storage_keeps_exact_training_state(tmp_path, monkeypatch, mode):
    from sparsify.train import branch_cache

    cfg = load(ROOT / "configs/base.yaml", OVERRIDES)
    original = build_state(cfg, model=TinyNet(), num_classes=2)
    inputs = torch.ones(1, 3, 32, 32)
    original.model(inputs).sum().backward()
    original.optimizer.step()
    original.scheduler.step()
    original.step = 1
    parent = checkpoint.save(original, tmp_path / "original")
    fixed_reference = mode in ("fixed_reference", "resident_reference", "resident_legacy")
    if fixed_reference:
        cfg.prune.enabled = cfg.defrost.enabled = cfg.collector.enabled = False
    if mode == "resident_legacy":
        legacy = parent / "optimizer.pt"
        torch.save(torch.load(legacy, weights_only=True), legacy, _use_new_zipfile_serialization=False)

    cache = tmp_path / "cache"
    cache.mkdir()
    native = {}
    for component in checkpoint.NEXT_BRANCH_COMPONENTS:
        name = f"{component}.pt"
        path = cache / name
        path.write_bytes((parent / name).read_bytes())
        native[name] = path
    if mode == "rotated_cache":
        native["optimizer.pt"].unlink()
    lookups = []

    def cached(source, directory, *, populate):
        lookups.append((source, directory, populate))
        return {} if fixed_reference else native

    baseline = build_state(cfg, model=TinyNet(), num_classes=2)
    checkpoint.load(baseline, parent, branch=mode != "resume")
    restored = build_state(cfg, model=TinyNet(), num_classes=2)
    monkeypatch.setenv("SPARSIFY_PROGRESSIVE_BRANCH_CACHE", str(cache))
    monkeypatch.setattr(branch_cache, "cached_branch_files", cached)
    resident_names = frozenset(native) if mode in ("resident_reference", "resident_legacy") else frozenset()
    if resident_names:
        receipt = {"source": str(parent), "files": branch_cache._identities(parent)}
        monkeypatch.setenv("SPARSIFY_RESIDENT_BRANCH_FILES", json.dumps(receipt))
        monkeypatch.setattr(branch_cache, "windows_branch_identity", lambda _: receipt["files"])
        monkeypatch.setattr(branch_cache.subprocess, "check_output",
                            lambda *_a, **_kw: "\n".join(str(receipt["files"][name][2]) for name in branch_cache.FILES))
    attempts = []
    mapped = set()
    load_tensor = torch.load

    def observe(path, **options):
        attempts.append(path)
        if options.get("mmap"):
            mapped.add(path.name)
        if mode == "rotated_during_load" and path == native["optimizer.pt"]:
            path.unlink()
            raise RuntimeError("The mapped storage file is gone")
        return load_tensor(path, **options)

    monkeypatch.setattr(torch, "load", observe)
    checkpoint.load(restored, parent, branch=mode != "resume")
    if mode == "resume":
        assert not lookups and all(path.parent == parent for path in attempts)
    elif fixed_reference:
        assert lookups == [(parent, cache, False)] and all(path.parent == parent for path in attempts)
    else:
        assert lookups == [(parent, cache, True)]
        assert set(native.values()) <= set(attempts)
        assert ((parent / "optimizer.pt") in attempts) is (mode in ("rotated_cache", "rotated_during_load"))
    assert mapped == resident_names
    if mode == "resident_legacy":
        assert attempts.count(parent / "optimizer.pt") == 2
    assert restored.step == baseline.step
    for m, n in zip(restored.halt.masks, baseline.halt.masks, strict=True):
        assert torch.equal(m, n)
    for current, expected in zip(restored.halt.protect, baseline.halt.protect, strict=True):
        assert torch.equal(current, expected)
    for branch in (restored, baseline):
        branch.model(inputs).sum().backward()
        branch.optimizer.step()
    for current, expected in zip(restored.model.parameters(), baseline.model.parameters(), strict=True):
        assert torch.equal(current, expected)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(restored.optimizer.state[current][key], baseline.optimizer.state[expected][key])


def test_sigint_stops_cleanly_after_current_step(packed, tmp_path):
    import os
    import signal

    from sparsify.train.loop import Hook

    s, l, sa, h, lg = _make(packed, tmp_path)
    h.append(Hook(5, lambda st: os.kill(os.getpid(), signal.SIGINT), 0, "kill"))
    train(s, l, sa, 50, h, lg, 5)
    assert s.step == 5 and s.stop
    path = checkpoint.save(s, tmp_path)
    s2, *_ = _make(packed, tmp_path)
    checkpoint.load(s2, path)
    assert s2.step == 5
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler  # handler restored


def test_branch_applies_new_hparams_and_resets_tracker(packed, tmp_path):
    s, l, sa, h, lg = _make(packed, tmp_path / "a")
    train(s, l, sa, 6, h, lg, 5)
    s.tracker.update(best=0.5, best_step=6, bad=2)
    path = checkpoint.save(s, tmp_path / "a")

    cfg = load(ROOT / "configs/base.yaml", OVERRIDES + [f"data.root={packed}", "optim.lr=3e-3",
                                                         "optim.weight_decay=0.01", "optim.betas=[0.9,0.999]",
                                                         "optim.layer_decay=0.5"])
    b = build_state(cfg, model=TinyNet(), num_classes=2)
    checkpoint.load(b, path, branch=True)
    assert b.step == 6 and b.tracker["best"] is None
    for g in b.optimizer.param_groups:
        assert g["lr"] == pytest.approx(3e-3 * g["lr_scale"])  # past warmup (2 steps), constant schedule
        assert g["weight_decay"] == (0.01 if g["kind"] == "decay" else 0.0)
        assert g["betas"] == (0.9, 0.999)
    assert {g["lr_scale"] for g in b.optimizer.param_groups} == {0.125, 0.25, 0.5, 1.0}
    assert b.scheduler.base_lrs == [3e-3 * g["lr_scale"] for g in b.optimizer.param_groups]

    r = build_state(load(ROOT / "configs/base.yaml", OVERRIDES + [f"data.root={packed}"]), model=TinyNet(),
                    num_classes=2)
    checkpoint.load(r, path)  # plain resume keeps the tracker
    assert r.tracker == {"best": 0.5, "best_step": 6, "bad": 2}


def test_load_applies_config_pruning_settings(packed, tmp_path):
    # the saved collector β / pruner budgets / defroster settings must not override the config (daily re-tune)
    s, l, sa, h, lg = _make(packed, tmp_path / "a")
    train(s, l, sa, 6, h, lg, 5)
    path = checkpoint.save(s, tmp_path / "a")
    cfg = load(ROOT / "configs/base.yaml", OVERRIDES + [f"data.root={packed}", "collector.beta=0.05",
                                                         "prune.budget_pos=2e-3", "prune.budget_neg=0.0",
                                                         "prune.noise_floor=1e-9", "defrost.ratio=0.75",
                                                         "defrost.protect_ticks=5"])
    for branch in (True, False):
        b = build_state(cfg, model=TinyNet(), num_classes=2)
        checkpoint.load(b, path, branch=branch)
        assert b.collector.beta == 0.05 and b.collector.steps == s.collector.steps
        assert (b.pruner.budget_pos, b.pruner.budget_neg, b.pruner.noise_floor) == (2e-3, 0.0, 1e-9)
        assert (b.defroster.ratio, b.defroster.protect_ticks) == (0.75, 5)
        assert len(b.pruner.history) == len(s.pruner.history)  # history is restored


def test_exclude_groups_are_never_pruned(packed, tmp_path):
    cfg = load(ROOT / "configs/base.yaml", OVERRIDES + [f"data.root={packed}", "prune.exclude_groups=[conv]",
                                                         "prune.budget_pos=1.0", "prune.budget_neg=1.0"])
    torch.manual_seed(0)
    s = build_state(cfg, model=TinyNet(), num_classes=2)
    loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
    lg = Logger(tmp_path, tensorboard=False)
    train(s, loader, sampler, 12, standard_hooks(s, lg, tmp_path), lg, 5)
    groups = [it.group for it in s.prunables]
    assert not s.halt.masks[groups.index("conv")].any()
    assert sum(int(m.sum()) for m, g in zip(s.halt.masks, groups) if g != "conv") > 0


def test_damage_masks_fraction_per_tensor(packed, tmp_path):
    from sparsify.pruning import damage

    s, l, sa, h, lg = _make(packed, tmp_path)
    st = damage.apply("magnitude:0.4", s.halt)
    for p, m in zip(s.halt.params, s.halt.masks):
        assert int(m.sum()) == int(0.4 * p.numel()) and (p[m] == 0).all()
    assert st["n"] == s.halt.n_pruned()
    lg.log(s.step, "damage", **st)  # as scripts/train.py does: no clash with the record's own keys
    train(s, l, sa, 6, h, lg, 5)
    for p, m in zip(s.halt.params, s.halt.masks):
        assert (p[m] == 0).all()


def test_magnitude_masks_pick_smallest():
    from sparsify.pruning.damage import magnitude_masks

    w = torch.tensor([[0.5, -0.1, 2.0], [-3.0, 0.05, 0.2]])
    (m,) = magnitude_masks([w], 0.5)
    assert m.tolist() == [[False, True, False], [False, True, True]]


def test_eval_tracker_best_tag_and_early_stop(packed, tmp_path):
    from sparsify.train.hooks import eval_hook

    s, *_, lg = _make(packed, tmp_path)
    x = torch.randint(0, 256, (8, 3, 32, 32), dtype=torch.uint8)
    y = torch.randint(0, 2, (8,))
    fn = eval_hook(lg, {"holdout": lambda: [(x, y)], "train10pc": lambda: [(x, y)]}, tmp_path,
                   save_best=True, patience=2, min_delta=1.0)  # nothing can gain 1.0 → only the first is best
    for step in (3, 6, 9):
        s.step = step
        fn(s)
    assert s.tracker["best_step"] == 3 and s.tracker["bad"] == 2 and s.stop
    best = sorted(p.name for p in (tmp_path / "ckpt").glob("step_*_best"))
    assert best == ["step_00000003_best"]
    assert (tmp_path / "ckpt" / "step_00000003" / "model.pt").samefile(tmp_path / "ckpt" / best[0] / "model.pt")
    kinds = [line.split('"kind": "')[1].split('"')[0] for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert {"holdout", "train10pc", "gap", "tracker"} <= set(kinds)


def test_eval_tracker_by_loss_lower_is_better(packed, tmp_path, monkeypatch):
    from sparsify.train import hooks

    s, *_, lg = _make(packed, tmp_path)
    losses = iter([0.9, 0.8, 0.85, 0.7995, 0.81])  # 0.7995 improves by < min_delta → not a new best
    monkeypatch.setattr(hooks, "evaluate", lambda *_a, **_k: {"top1": 0.5, "top5": 1.0, "loss": next(losses)})
    fn = hooks.eval_hook(lg, {"holdout": list}, tmp_path, patience=3, min_delta=0.001, metric="loss")
    for step in range(1, 6):
        s.step = step
        fn(s)
    assert s.tracker["best"] == 0.8 and s.tracker["best_step"] == 2 and s.tracker["bad"] == 3 and s.stop


def test_periodic_compiled_eval_prepares_headroom_once_without_initial_holdout(packed, tmp_path, monkeypatch):
    from sparsify.train import hooks

    state, *_, logger = _make(packed, tmp_path)
    state.cfg.model.compile = True
    state.cfg.train.eval_at_start = False
    calls = []

    def evaluate(*args, **kwargs):
        calls.append("holdout")
        return {"top1": .9, "top5": 1., "loss": .1}

    monkeypatch.setattr(hooks, "autotune_headroom", lambda gb, device: calls.append((gb, device)), raising=False)
    monkeypatch.setattr(hooks, "evaluate", evaluate)
    evals = hooks.standard_hooks(state, logger, tmp_path, {"holdout": list})
    callback = next(hook.fn for hook in evals if hook.name == "eval")
    try:
        for step in (250, 500):
            state.step = step
            callback(state)
    finally:
        logger.close()
    assert calls == [(3., str(state.device)), "holdout", "holdout"]


@pytest.mark.parametrize("anchor_key", ["fixed_recovery_average_start", "moving_recovery_average_start"])
@pytest.mark.parametrize("witness_start", [None, 2000])
def test_deterministic_recovery_holdout_starts_after_average_anchor(packed, tmp_path, monkeypatch, anchor_key, witness_start):
    from sparsify.train import hooks

    state, *_, logger = _make(packed, tmp_path)
    state.cfg.train.eval_every = 250
    state.cfg.train.recovery_weight_average_every = 250
    state.cfg.train.deterministic_recovery_holdout = True
    state.cfg.train.deterministic_recovery_holdout_start = witness_start
    setattr(state.cfg.train, anchor_key, 1500)
    state.fwd = object()
    calls = []

    def compiled(model, _):
        assert model is state.fwd
        calls.append("compiled")
        return {"top1": .9, "top5": 1., "loss": .1}

    def deterministic(model, _):
        assert model is state.model
        calls.append("eager")
        return {"top1": .9, "top5": 1., "loss": .1}

    monkeypatch.setattr(hooks, "evaluate", compiled)
    monkeypatch.setattr(hooks, "evaluate_deterministic_holdout", deterministic, raising=False)
    evaluation = next(h for h in hooks.standard_hooks(state, logger, tmp_path, {"holdout": list, "train10pc": list})
                      if h.name == "eval")
    try:
        steps = (1500, 1750, 2000, 2250, 2500)
        for state.step in steps:
            evaluation.fn(state)
    finally:
        logger.close()
    first_eager = witness_start or 1750
    assert calls == [mode for step in steps for mode in ("compiled" if step < first_eager else "eager", "compiled")]
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [(row["step"], row["kind"], row["evaluator"]) for row in rows if "evaluator" in row] == [
        (step, "holdout", "deterministic_eager") for step in steps if step >= first_eager
    ]


def _early_holdout_control(start):
    cfg = load(ROOT / "configs/base.yaml", [
        *OVERRIDES, "prune.enabled=false", "defrost.enabled=false", "collector.enabled=false",
        "train.steps=3250", "train.ckpt_every=2000", "train.eval_every=250", "train.eval_relative=true",
        "train.max_holdout_loss=.72", "train.min_holdout_top1=.82", "train.early_holdout_every=500",
        "train.recovery_weight_average_every=250", "train.deterministic_recovery_holdout=true",
        f"train.fixed_recovery_average_start={start+2250}", f"train.deterministic_recovery_holdout_start={start+2750}",
    ])
    return build_state(cfg, model=TinyNet(), num_classes=2)


@pytest.mark.parametrize("steps,fixed", [(1250, 500), (1750, 1000)])
def test_spaced_control_accepts_a_terminal_only_checkpoint(tmp_path, steps, fixed):
    start = 1_097_250
    state = _early_holdout_control(start)
    state.step = start
    state.cfg.train.steps = state.cfg.train.ckpt_every = steps
    state.cfg.train.fixed_recovery_average_start = start + fixed
    state.cfg.train.deterministic_recovery_holdout_start = start + fixed + 250
    with closing(Logger(tmp_path, tensorboard=False)) as logger:
        hooks = standard_hooks(state, logger, tmp_path, {"holdout": list}, start=start)
    assert any(hook.name == "eval" and hook.due(start + steps) for hook in hooks)
    assert any(hook.name == "ckpt" and hook.due(start + steps) for hook in hooks)


@pytest.mark.parametrize("extension", [0, 250, 500])
def test_direct_near_miss_control_keeps_prefix_and_tail_holdout_schedule(tmp_path, monkeypatch, extension):
    start = 1_122_000
    state = _early_holdout_control(start)
    cfg = state.cfg.train
    strict = start + 500 + extension
    end = strict + 500 + 750
    cfg.steps = cfg.ckpt_every = end - start
    cfg.fixed_recovery_average_start = start + 250
    cfg.deterministic_recovery_holdout_start = strict
    if extension:
        cfg.early_holdout_until_step = start + 500
    state.cfg.optim.schedule = "constant"
    healthy = {"top1": .84, "top5": .96, "loss": .63}
    monkeypatch.setattr("sparsify.train.hooks.evaluate", lambda *_: healthy)
    monkeypatch.setattr("sparsify.train.hooks.evaluate_deterministic_holdout", lambda *_: healthy)
    with closing(Logger(tmp_path, tensorboard=False)) as logger:
        hooks = standard_hooks(state, logger, tmp_path, {"holdout": list}, start=start)
        evaluation = next(h for h in hooks if h.name == "eval")
        for state.step in range(start + 250, end + 1, 250):
            evaluation.fn(state)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    measured = [(row["step"], row.get("evaluator")) for row in rows if row["kind"] == "holdout"]
    assert measured == [(step, "deterministic_eager" if step >= strict else None) for step in range(start + 500, end + 1, 250)]


@pytest.mark.parametrize("endpoint", [1000, 1250, 1500])
def test_spaced_single_opening_control_starts_holdouts_at_the_first_strict_check(tmp_path, monkeypatch, endpoint):
    start = 1_122_000
    state = _early_holdout_control(start)
    state.step = start
    train_cfg, optim = state.cfg.train, state.cfg.optim
    train_cfg.steps = train_cfg.ckpt_every = 1500
    train_cfg.staged_endpoint = start + endpoint if endpoint < train_cfg.steps else None
    train_cfg.fixed_recovery_average_start = start + 250
    train_cfg.deterministic_recovery_holdout_start = start + 500
    optim.schedule, optim.recovery_start_step = "linear_tail_recovery", start + 250
    good = {"top1": .84, "top5": .96, "loss": .63}
    monkeypatch.setattr("sparsify.train.hooks.evaluate", lambda *_: pytest.fail("unexpected compiled holdout"))
    monkeypatch.setattr("sparsify.train.hooks.evaluate_deterministic_holdout", lambda *_: good)

    with closing(Logger(tmp_path, tensorboard=False)) as logger:
        evaluation = next(h for h in standard_hooks(state, logger, tmp_path, {"holdout": list}, start=start) if h.name == "eval")
        for state.step in range(start + 250, start + endpoint + 1, 250):
            evaluation.fn(state)

    rows = (json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines())
    assert [row["step"] for row in rows if row["kind"] == "holdout"] == list(range(start + 500, start + endpoint + 1, 250))


def test_spaced_control_holdouts_keep_checkpoint_and_strict_cadences_after_resume(tmp_path, monkeypatch):
    from sparsify.train import hooks

    start = 1_097_250
    good = {"top1": .84, "top5": .96, "loss": .63}
    monkeypatch.setattr(hooks, "evaluate", lambda *_: good)
    monkeypatch.setattr(hooks, "evaluate_deterministic_holdout", lambda *_: good)
    state = _early_holdout_control(start)

    def run_checks(state, through):
        with closing(Logger(tmp_path, tensorboard=False)) as logger:
            built = standard_hooks(state, logger, tmp_path, {"holdout": list}, start=start)
            evaluation = next(h for h in built if h.name == "eval")
            assert evaluation.every == 250 and evaluation.due(start + 2250)
            for step in range(state.step + 250, start + through + 1, 250):
                state.step = step
                for hook in built:
                    if hook.due(step):
                        hook.fn(state)

    state.step = start
    run_checks(state, 2000)
    resumed = _early_holdout_control(start)
    checkpoint.load(resumed, checkpoint.exists(tmp_path, start + 2000))
    run_checks(resumed, 3250)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [(row["step"] - start, row.get("evaluator")) for row in rows if row["kind"] == "holdout"] == [
        (500, None), (1000, None), (1500, None), (2000, None), (2500, None),
        (2750, "deterministic_eager"), (3000, "deterministic_eager"), (3250, "deterministic_eager"),
    ]


@pytest.mark.parametrize("offset, metric, value, extended", [
    (500, "loss", .73, False), (2000, "top1", .81, False), (2750, "loss", math.nan, False), (1000, "top1", .81, True),
])
def test_spaced_control_holdout_safety_saves_and_stops(tmp_path, monkeypatch, offset, metric, value, extended):
    from sparsify.train import hooks

    start = 1250
    state = _early_holdout_control(start)
    if extended:
        train_cfg, optim = state.cfg.train, state.cfg.optim
        train_cfg.steps = train_cfg.ckpt_every = 1750
        train_cfg.fixed_recovery_average_start = optim.recovery_start_step = start + 500
        train_cfg.early_holdout_until_step = start + 750
        train_cfg.deterministic_recovery_holdout_start = start + 1250
        optim.schedule, optim.recovery_decay_steps = "linear_tail_recovery", 1250
    bad = {"top1": .84, "top5": .96, "loss": .63, metric: value}
    monkeypatch.setattr(hooks, "evaluate", lambda *_: bad)
    monkeypatch.setattr(hooks, "evaluate_deterministic_holdout", lambda *_: bad)
    with closing(Logger(tmp_path, tensorboard=False)) as logger:
        evaluation = next(h for h in standard_hooks(state, logger, tmp_path, {"holdout": list}, start=start)
                          if h.name == "eval")
        state.step = start + 250
        evaluation.fn(state)
        assert not state.stop and checkpoint.exists(tmp_path, state.step) is None
        state.step = start + offset
        evaluation.fn(state)
    assert state.stop and checkpoint.exists(tmp_path, start + offset) is not None
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows if row["kind"] == "safety_stop"] == [start + offset]


def test_explicit_untracked_evaluation_is_allowed_at_a_skipped_control_step(tmp_path, monkeypatch):
    from sparsify.train import hooks

    state = _early_holdout_control(0)
    monkeypatch.setattr(hooks, "evaluate", lambda *_: {"top1": .84, "top5": .96, "loss": .63})
    with closing(Logger(tmp_path, tensorboard=False)) as logger:
        evaluation = next(h for h in standard_hooks(state, logger, tmp_path, {"holdout": list}) if h.name == "eval")
        state.step = 250
        evaluation.fn(state, track=False)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["kind"] for row in rows] == ["holdout", "sparsity"]


@pytest.mark.parametrize("key,value", [
    ("early_holdout_every", 500.0), ("early_holdout_every", 250), ("eval_at_start", True), ("eval_relative", False),
    ("ckpt_every", 750), ("patience", 1), ("save_best", True), ("max_holdout_loss", .73),
    ("staged_endpoint", 2750), ("deterministic_recovery_holdout_start", 2500),
])
def test_spaced_control_holdouts_reject_unqualified_settings(tmp_path, key, value):
    state = _early_holdout_control(0)
    setattr(state.cfg.train, key, value)
    with closing(Logger(tmp_path, tensorboard=False)) as logger, pytest.raises(ValueError, match="Spaced early holdouts"):
        standard_hooks(state, logger, tmp_path, {"holdout": list})


@pytest.mark.parametrize("prior,requested", [(None, 500), (500, None), (500, 500.0)])
def test_direct_resume_rejects_changed_early_holdout_cadence(tmp_path, monkeypatch, prior, requested):
    configuration = to_dict(_early_holdout_control(0).cfg)
    configuration["run"] = "control"
    configuration["train"]["early_holdout_every"] = prior
    run = tmp_path / "runs" / "control"
    run.mkdir(parents=True)
    config = run / "config.json"
    config.write_text(json.dumps(configuration))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config), "--resume", "latest", "--set",
                                      f"train.early_holdout_every={json.dumps(requested)}"])
    with pytest.raises(ValueError, match="Early holdout cadence changed on resume"):
        importlib.import_module("train").main()


@pytest.mark.parametrize(("control_endpoint", "average_offset"), [
    (None, None), (1250, 250), (1500, 250), (1500, 500), (1750, 500), (2000, 1000), (2250, 1000),
    (2750, 1750), (3000, 1750),
])
def test_spaced_control_cli_matches_full_cadence_at_all_strict_holdouts(tmp_path, monkeypatch, control_endpoint, average_offset):
    import numpy as np

    from sparsify.data.memmap import paths
    from sparsify.train import hooks

    start = 13
    images = torch.zeros(2, 3, 8, 8, dtype=torch.uint8)
    labels = torch.arange(2)
    images[labels, labels] = 255
    image_path, label_path = paths(tmp_path, "holdout", 8, .875)
    images.permute(0, 2, 3, 1).contiguous().numpy().tofile(image_path)
    np.save(label_path, labels.numpy())

    class TinyClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = nn.Dropout(.2)
            self.classifier = nn.Linear(3, 2)
            with torch.no_grad():
                self.classifier.weight.copy_(torch.tensor([[2., -2., 0.], [-2., 2., 0.]]))
                self.classifier.bias.zero_()

        def forward(self, inputs):
            return self.classifier(self.dropout(inputs.mean((-1, -2))))

    def make_state(cfg):
        state = build_state(cfg, model=TinyClassifier(), num_classes=2)
        state.gpu_train = lambda x, y: (x.float().div(255), y)
        return state

    def loader(_root, _augmentation, batch_size, seed, _workers, **_options):
        dataset = SeededDataset(TensorDataset(images.repeat(64, 1, 1, 1), labels.repeat(64)), seed)
        sampler = EpochSampler(len(dataset), seed)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler), sampler

    cfg = _early_holdout_control(start).cfg
    cfg.data.root, cfg.data.eval_splits, cfg.data.eval_batch_size = str(tmp_path), ["holdout"], 2
    cfg.aug.img_size, cfg.aug.eval_crop_pct = 8, .875
    terminal = control_endpoint or cfg.train.steps
    staged = average_offset is not None and terminal < average_offset + 1250
    if control_endpoint is not None:
        cfg.train.steps = cfg.train.ckpt_every = average_offset + 1250
        cfg.train.keep_last = 2 if staged else 1
        if staged:
            cfg.train.staged_endpoint = start + terminal
        cfg.train.fixed_recovery_average_start = cfg.optim.recovery_start_step = start + average_offset
        cfg.train.deterministic_recovery_holdout_start = start + average_offset + 250
        cfg.optim.schedule, cfg.optim.recovery_decay_steps, cfg.optim.min_lr_ratio = "linear_tail_recovery", 1250, 1.
    parent = make_state(cfg)
    parent.step = parent.scheduler.last_epoch = start
    source = checkpoint.save(parent, tmp_path / "parent")
    config = tmp_path / "control.json"
    config.write_text(json.dumps(to_dict(cfg)))
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    monkeypatch.chdir(tmp_path)
    entry = importlib.import_module("train")
    monkeypatch.setattr(entry, "build_state", make_state)
    monkeypatch.setattr(entry, "train_loader", loader)
    monkeypatch.setattr(entry, "Logger", lambda folder: Logger(folder, tensorboard=False))
    strict_logits = []
    evaluate = hooks.evaluate_deterministic_holdout

    def record_logits(model, batches, **options):
        with model.register_forward_hook(lambda _model, _inputs, output: strict_logits.append(output.clone())):
            return evaluate(model, batches, **options)

    monkeypatch.setattr(hooks, "evaluate_deterministic_holdout", record_logits)

    def run(name, every, *, terminal_only=False):
        strict_logits.clear()
        argv = ["train.py", "--config", str(config), "--init", str(source)]
        if staged:
            argv.append("--stop-at-stage")
        argv.extend(("--set", f"run={name}", f"train.early_holdout_every={json.dumps(every)}"))
        if terminal_only:
            argv.extend((f"train.early_holdout_until_step={start+average_offset+250}",
                         f"train.deterministic_recovery_holdout_start={start+terminal-500}"))
        monkeypatch.setattr(sys, "argv", argv)
        entry.main()
        run_dir = tmp_path / "runs" / name
        end = checkpoint.resolve(run_dir, "latest")
        assert end.name == f"step_{start+terminal:08d}"
        state = make_state(cfg)
        checkpoint.load(state, end)
        rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
        metrics = [(row["step"], row["top1"], row["top5"], row["loss"]) for row in rows
                   if row.get("evaluator") == "deterministic_eager"]
        assert [row["step"] for row in rows if row["kind"] == "recovery_weight_average"] == list(
            range(cfg.train.fixed_recovery_average_start + 250, start + terminal + 1, 250))
        if control_endpoint is not None:
            checks = [row for row in rows if row["kind"] == "holdout"]
            boundary = average_offset + 250
            expected = [*range(500, boundary, 500), *range(boundary, terminal + 1, 250)]
            assert [row["step"] - start for row in checks] == expected
        if terminal_only:
            assert all(row.get("evaluator") is None for row in checks[:-3])
            assert len(metrics) == 3
        return state, metrics, torch.stack(strict_logits)

    full, full_metrics, full_logits = run("normal", 500 if control_endpoint is not None else None)
    spaced, spaced_metrics, spaced_logits = run("spaced", 500, terminal_only=control_endpoint is not None)
    assert [row[0] - start for row in spaced_metrics] == list(range(terminal - 500, terminal + 1, 250))
    assert full_metrics[-3:] == spaced_metrics and torch.equal(full_logits[-3:], spaced_logits)
    for wanted, actual in zip(full.model.parameters(), spaced.model.parameters(), strict=True):
        assert torch.equal(actual, wanted)
        for key in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(spaced.optimizer.state[actual][key], full.optimizer.state[wanted][key])
    assert spaced.scheduler.state_dict() == full.scheduler.state_dict()
    for key, wanted in full.recovery_average.state_dict().items():
        actual = spaced.recovery_average.state_dict()[key]
        if key == "anchors" and wanted is not None:
            assert all(torch.equal(x, y) for x, y in zip(actual, wanted, strict=True))
        else:
            assert actual == wanted


def test_deterministic_holdout_restores_training_settings_on_error(monkeypatch):
    from torch._inductor import config as inductor_config

    evaluation = importlib.import_module("sparsify.train.evaluate")
    model = nn.Linear(1, 1)
    original = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic, getattr(inductor_config, "deterministic", None))

    def fail(model, _):
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.benchmark
        assert torch.backends.cudnn.deterministic
        model.eval()
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(evaluation, "evaluate", fail)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        evaluation.evaluate_deterministic_holdout(model, [])
    assert model.training
    assert (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic, getattr(inductor_config, "deterministic", None)) == original


def test_holdout_batched_score_reads_preserve_metrics_and_per_sample_losses():
    from sparsify.train.evaluate import evaluate

    generator = torch.Generator().manual_seed(7)
    batches = [(torch.randint(256, (count, 6, 1, 1), dtype=torch.uint8, generator=generator),
                torch.randint(6, (count,), generator=generator)) for count in (1, 3) * 65]
    model = nn.Flatten()
    n = top1 = top5 = 0
    loss_sum = 0.0
    losses, plain = [], []
    for x, y in batches:
        logits = model(x.float().div_(255))
        indices = logits.topk(5, dim=1).indices
        top1 += int((indices[:, 0] == y).sum())
        top5 += int((indices == y[:, None]).any(1).sum())
        loss = nn.functional.cross_entropy(logits, y, reduction="none", label_smoothing=.1)
        loss_sum += float(loss.sum())
        losses.append(loss)
        plain.append(nn.functional.cross_entropy(logits, y, reduction="none"))
        n += len(y)

    result = evaluate(model, iter(batches), amp=False, smoothing=.1, per_sample=True)
    assert torch.equal(result.pop("losses"), torch.cat(losses))
    assert torch.equal(result.pop("ce"), torch.cat(plain))
    assert result == {"n": n, "top1": top1 / n, "top5": top5 / n, "loss": loss_sum / n}
    assert model.training


def test_load_head(tmp_path):
    from sparsify.train.state import load_head

    m = TinyNet()
    torch.save({"weight": torch.ones(2, 32), "bias": torch.full((2,), 0.5)}, tmp_path / "head.pt")
    load_head(m, str(tmp_path / "head.pt"))
    assert torch.equal(m.classifier.weight, torch.ones(2, 32)) and torch.equal(m.classifier.bias, torch.full((2,), 0.5))


def test_rate_controller_runs_and_survives_resume(packed, tmp_path):
    over = OVERRIDES + [f"data.root={packed}", "prune.target_compression=1.5", "prune.target_step=30"]
    cfg = load(ROOT / "configs/base.yaml", over)
    torch.manual_seed(0)
    s = build_state(cfg, model=TinyNet(), num_classes=2)
    loader, sampler = train_loader(packed, aug_cfg(cfg), 4, cfg.seed, workers=0)
    lg = Logger(tmp_path, tensorboard=False)
    train(s, loader, sampler, 12, standard_hooks(s, lg, tmp_path), lg, 5)
    assert s.pruner.budget_pos != 1e-3  # retargeted
    path = checkpoint.save(s, tmp_path)
    r = build_state(cfg, model=TinyNet(), num_classes=2)
    checkpoint.load(r, path)
    assert (r.pruner.budget_pos, r.pruner.budget_neg) == (s.pruner.budget_pos, s.pruner.budget_neg)


def test_audited_selection_validates_before_mutation_and_survives_resume(packed, tmp_path):
    import json

    from sparsify.pruning.damage import apply_selection

    s, l, sa, _h, lg = _make(packed, tmp_path)
    it = s.prunables[0]
    p = it.param
    # Saved tensor positions are deliberately irrelevant. Use row-major index in channels_last weights.
    path = tmp_path / 'selection.json'
    row = {'name': it.name, 'tensor': 999, 'index': 2, 'value': float(p.detach().reshape(-1)[2])}
    path.write_text(json.dumps({'info': {'n': 1, 'sum': 1e-6}, 'weights': [row]}))
    original = p.detach().clone()
    invalid = dict(row, index=3, value=12345.0)
    path.write_text(json.dumps({'info': {'n': 2}, 'weights': [row, invalid]}))
    with pytest.raises(ValueError, match='does not match'):
        apply_selection(path, s.halt, s.prunables)
    torch.testing.assert_close(p, original, rtol=0, atol=0)
    assert s.halt.n_pruned() == 0
    path.write_text(json.dumps({'info': {'n': 2}, 'weights': [row, row]}))
    with pytest.raises(ValueError, match='Duplicate'):
        apply_selection(path, s.halt, s.prunables)
    path.write_text(json.dumps({'info': {'n': 1, 'sum': 1e-6}, 'weights': [row]}))
    assert apply_selection(path, s.halt, s.prunables)['n'] == 1
    assert p.detach().reshape(-1)[2] == 0
    train(s, l, sa, 2, [], lg, 1)
    assert p.detach().reshape(-1)[2] == 0
    ck = checkpoint.save(s, tmp_path)
    r, *_ = _make(packed, tmp_path / 'resume')
    checkpoint.load(r, ck)
    assert r.halt.masks[0].reshape(-1)[2] and r.prunables[0].param.detach().reshape(-1)[2] == 0


def test_scheduled_selection_resumes_at_pending_cut(packed, tmp_path):
    import json

    from sparsify.pruning.damage import ScheduledSelection

    def make(name):
        state, loader, sampler, _, logger = _make(packed, tmp_path / name)
        state.pruner = state.defroster = None
        return state, loader, sampler, logger

    initial, *_ = make("initial")
    item = next(it for it in initial.prunables if it.group != "stem")
    rows = [
        {"name": item.name, "index": i, "value": float(item.param.detach().flatten()[i]),
         "wdw": (4 - i) * 1e-6}
        for i in range(4)
    ]
    path = tmp_path / "selection.json"
    path.write_text(json.dumps({"info": {"n": 4, "sum": 1e-5}, "weights": rows}))
    offsets = [0, 2, 4, 6]

    def advance(state, loader, sampler, logger, end):
        schedule = ScheduledSelection(path, state, 0, offsets)
        train(state, loader, sampler, end, [], logger, 5, before_step=schedule.apply_due)

    a, loader, sampler, logger = make("continuous")
    advance(a, loader, sampler, logger, 8)
    assert a.halt.n_pruned() == 4
    assert all((p[m] == 0).all() for p, m in zip(a.halt.params, a.halt.masks, strict=True))

    b, loader, sampler, logger = make("split")
    advance(b, loader, sampler, logger, 2)
    i = next(i for i, it in enumerate(b.prunables) if it.name == item.name)
    assert b.halt.masks[i].flatten().nonzero().flatten().tolist() == [3]
    path_ckpt = checkpoint.save(b, tmp_path / "split")
    c, loader, sampler, logger = make("resumed")
    checkpoint.load(c, path_ckpt)
    advance(c, loader, sampler, logger, 8)
    for uninterrupted, resumed in zip(_snapshot(a), _snapshot(c), strict=True):
        for x, y in zip(uninterrupted, resumed, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    # Both schedules cover the exact same set of weights.
    d, loader, sampler, logger = make("once")
    once = ScheduledSelection(path, d, 0, [0])
    train(d, loader, sampler, 1, [], logger, 5, before_step=once.apply_due)
    for x, y in zip(a.halt.masks, d.halt.masks, strict=True):
        assert torch.equal(x, y)

    rows[-1]["value"] = 12345.0
    path.write_text(json.dumps({"info": {"n": 4, "sum": 1e-5}, "weights": rows}))
    with pytest.raises(ValueError, match="does not match"):
        ScheduledSelection(path, initial, 0, offsets)
    assert initial.halt.n_pruned() == 0


@pytest.mark.parametrize('metric,value', [('loss', 0.8), ('top1', 0.7), ('top1', float('nan'))])
def test_holdout_guard_at_initial_evaluation_checkpoints(packed, tmp_path, monkeypatch, metric, value):
    from sparsify.train import hooks

    s, *_, lg = _make(packed, tmp_path)
    result = {'loss': 0.65, 'top1': 0.84, 'top5': 0.96}
    result[metric] = value
    monkeypatch.setattr(hooks, 'evaluate', lambda *_a, **_kw: result)
    fn = hooks.eval_hook(lg, {'holdout': list}, tmp_path, max_holdout_loss=0.6755, min_holdout_top1=0.833)
    fn(s, track=False)
    assert s.stop
    assert checkpoint.exists(tmp_path, 0) is not None


def test_post_cut_initial_eval_measures_damage_before_guarding_recovery(packed, tmp_path, monkeypatch):
    from sparsify.train import hooks

    s, *_, lg = _make(packed, tmp_path)
    result = {'loss': 0.703, 'top1': 0.84, 'top5': 0.96}
    monkeypatch.setattr(hooks, 'evaluate', lambda *_a, **_kw: result)
    fn = hooks.eval_hook(lg, {'holdout': list}, tmp_path, max_holdout_loss=0.70,
                         min_holdout_top1=0.82, guard_at_start=False)
    fn(s, track=False)
    assert not s.stop
    assert checkpoint.exists(tmp_path, 0) is None
    fn(s)
    assert s.stop
    assert checkpoint.exists(tmp_path, 0) is not None


def test_restart_configs_are_positive_only_one_shot():
    for name in ('control', 'cut_small', 'cut_large'):
        c = load(ROOT / f'configs/restart_{name}.yaml')
        assert not c.prune.enabled and not c.defrost.enabled and c.prune.target_compression is None
        assert c.train.steps == 2000 and c.optim.lr == 3e-5 and c.aug.smoothing == 0.1
        assert c.init.ckpt.endswith('step_00150000_prune_start')
        assert bool(c.init.selection) == (name != 'control')


@pytest.mark.parametrize('splits,every', [({}, 250), ({'train10pc': list}, 250), ({'holdout': list}, 0)])
def test_guard_requires_periodic_holdout(packed, tmp_path, splits, every):
    s, *_, lg = _make(packed, tmp_path)
    s.cfg.train.max_holdout_loss = 0.7
    s.cfg.train.eval_every = every
    with pytest.raises(ValueError, match='Holdout safety limits'):
        standard_hooks(s, lg, tmp_path, splits)


def test_recovery_gate_stops_at_first_passing_window_after_resume(packed, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sparsify.train import hooks

    start = 170750
    state, *_, logger = _make(packed, tmp_path)
    state.cfg.train.eval_every = 250
    state.cfg.train.ckpt_every = 2000
    state.cfg.train.recovery = SimpleNamespace(min_steps=1000, max_loss=0.69, min_top1=0.835)
    results = iter([0.68, 0.68, 0.701, 0.68, 0.68, 0.68])
    monkeypatch.setattr(hooks, "evaluate", lambda *_: {"loss": next(results), "top1": 0.84, "top5": 0.96})
    built = standard_hooks(state, logger, tmp_path, {"holdout": list}, start=start)
    evaluation = next(hook for hook in built if hook.name == "eval")
    periodic_checkpoint = next(hook for hook in built if hook.name == "ckpt")
    assert not periodic_checkpoint.due(172000)
    assert periodic_checkpoint.due(start + 2000)
    state.step = start
    evaluation.fn(state, track=False)
    for offset in (250, 500, 750, 1000):
        state.step = start + offset
        evaluation.fn(state)
        assert not state.stop
        assert checkpoint.exists(tmp_path, state.step) is None

    resume = checkpoint.save(state, tmp_path)
    logger.close()
    resumed, *_, logger = _make(packed, tmp_path)
    resumed.cfg = state.cfg
    checkpoint.load(resumed, resume)
    evaluation = next(hook for hook in standard_hooks(resumed, logger, tmp_path, {"holdout": list}, start=start)
                      if hook.name == "eval")
    resumed.step += 250
    evaluation.fn(resumed)
    logger.close()
    assert resumed.stop
    assert checkpoint.exists(tmp_path, start + 1250) is not None


def test_extension_recovery_can_finish_at_500_steps_with_its_initial_holdout(packed, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sparsify.train import hooks

    start = 172500
    state, *_, logger = _make(packed, tmp_path)
    state.cfg.train.eval_every = 250
    state.cfg.train.recovery = SimpleNamespace(min_steps=500, max_loss=0.69, min_top1=0.835)
    monkeypatch.setattr(hooks, "evaluate", lambda *_: {"loss": 0.69, "top1": 0.835, "top5": 0.96})
    evaluation = next(hook for hook in standard_hooks(state, logger, tmp_path, {"holdout": list}, start=start)
                      if hook.name == "eval")
    state.step = start
    evaluation.fn(state, track=False)
    state.step = start + 250
    evaluation.fn(state)
    assert not state.stop
    state.step = start + 500
    evaluation.fn(state)
    logger.close()
    assert state.stop
    assert checkpoint.exists(tmp_path, start + 500) is not None


def test_manual_trial_differs_only_by_selection_and_output():
    control = load(ROOT / 'configs/manual_control_164k.yaml')
    cut = load(ROOT / 'configs/manual_cut_164k.yaml')
    assert cut.run != control.run and cut.init.selection and not control.init.selection
    assert cut.init.ckpt.endswith('scale03_recovery_cut/ckpt/step_00164000')
    assert not cut.prune.enabled and not cut.defrost.enabled and cut.init.damage is None
    cut.run, cut.init.selection = control.run, None
    assert cut == control
