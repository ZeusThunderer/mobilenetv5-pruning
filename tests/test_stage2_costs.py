"""Shared Stage 2 calibration must not perturb the frozen Stage 3 opening."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sparsify.models.params import prunable, pruning_exclusions
from sparsify.pruning.collector import GradientsCollector
from sparsify.pruning.halt import HaltWeights
from sparsify.pruning.pruner import SignedPruner
from sparsify.pruning.stage2_costs import validate_stage2_costs


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("pruning_reconstruction")


def make_state():
    stages = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Sequential(
        nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False), nn.Linear(8, 8, bias=False)),
        nn.Linear(8, 16, bias=False)])
    model = nn.Sequential()
    model.add_module("blocks", nn.Sequential(*stages))
    entries = prunable(model)
    params = [entry.param for entry in entries]
    optimizer = torch.optim.AdamW(params)
    collector = GradientsCollector(params, beta=0.)
    with torch.no_grad():
        for i, weight in enumerate(params):
            weight.fill_(.1)
            optimizer.state[weight].update(step=torch.tensor(1.), exp_avg_sq=torch.full_like(weight, .001))
            collector.grads[i].fill_(-.001 if i == 2 else .001)
    exclude = pruning_exclusions(entries, ("stem", "classifier"), "blocks.3.")
    return SimpleNamespace(model=model, prunables=entries, pruner=SignedPruner(.05, exclude=exclude), halt=HaltWeights(params),
                           collector=collector, optimizer=optimizer)


def test_stage2_costs_preserve_opening_and_respect_signed_eligibility(calibration, monkeypatch, tmp_path):
    state = make_state()
    before = [p.detach().clone() for p in state.halt.params]
    stage2 = {entry.name: torch.eye(64)[None] for entry in state.prunables[:3]}
    cheap, expensive, negative = stage2
    stage2[cheap][:, :8, :8] = 1.
    layout = {state.prunables[3].name: torch.eye(64)[None]}
    monkeypatch.setattr(calibration, "compare_train_cut", lambda *args: {"calibrated_selected": True})
    options = {"images": 8000, "unobserved": [], "block": True, "curvature": True,
               "independent_panel": ([], [], None, "abc"), "stage2_live_layout": stage2, "row_cut_fraction": .125,
               "activation_residual": True, "minimize_signed_spend": True,
               "signed_spend_margin": .001, "max_layer_cut_fraction": .12}
    parent = tmp_path / "source"

    def freeze(name, enabled):
        path = tmp_path / name
        calibration.freeze_pack(state, layout, parent, path, .05, 96, 1., calibrate_stage2_costs=enabled, **options)
        manifest = json.loads(path.with_suffix(".json").read_text())
        pack = torch.load(path, weights_only=True)
        for obj in (manifest, pack):
            validate_stage2_costs(obj, enabled=enabled, layout=stage2)
        return pack, manifest

    baseline, _ = freeze("baseline.pt", False)
    pack, manifest = freeze("calibrated.pt", True)
    validate_stage2_costs(pack, enabled=False, layout=stage2)  # shared unweighted reserve
    assert "stage2_cost_probe" not in baseline and "stage2_layer_costs" not in baseline
    assert pack["stage2_cost_probe"] == manifest["stage2_cost_probe"]
    assert pack["stage2_cost_probe"]["layer_counts"] == {cheap: 2, expensive: 2}
    costs = pack["stage2_layer_costs"]
    assert costs == manifest["stage2_layer_costs"]
    assert costs[cheap] < costs[negative] == 1. < costs[expensive]
    for key in ("stats", "training_screen", "layer_costs", "stage2_live_layout_sha256"):
        assert baseline[key] == pack[key]
    assert pack["edits"].keys() == baseline["edits"].keys() == layout.keys()
    for name in layout:
        for key, tensor in pack["edits"][name].items():
            assert torch.equal(tensor, baseline["edits"][name][key])
    assert state.pruner.exclude == (0, 1, 2)
    assert state.halt.n_pruned() == 0
    assert all(torch.equal(p, old) for p, old in zip(state.halt.params, before, strict=True))
    for changes in ({"stage2_layer_costs": {cheap: 1.}},
                    {"stage2_layer_costs": {**costs, cheap: float("nan")}},
                    {"stage2_layer_costs": {**costs, negative: 2.}},
                    {"stage2_cost_probe": {**pack["stage2_cost_probe"], "selected": 100}},
                    {"stage2_cost_probe": {**pack["stage2_cost_probe"], "signed_spend": .1}}):
        with pytest.raises(ValueError, match="Stage 2"):
            validate_stage2_costs({**pack, **changes}, enabled=False, layout=stage2)
    with pytest.raises(ValueError, match="Stage 2"):
        validate_stage2_costs(baseline, enabled=True)
    with pytest.raises(ValueError, match="Stage 2"):
        validate_stage2_costs(pack, enabled=True, layout=layout)


def test_stage2_costs_require_opt_in_live_scope_and_propagate(calibration, monkeypatch, tmp_path):
    args = ["pruning_reconstruction.py", "--checkpoint", str(tmp_path), "--output", str(tmp_path / "pack.pt"),
            "--budget", ".05", "--target", "48263", "--risk-cap", ".00003", "--calibrate-stage2-costs"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        calibration.main()
    assert exc.value.code == 2
    seen = {}
    monkeypatch.setattr(calibration, "prepare", lambda *a, **kwargs: seen.update(kwargs))
    monkeypatch.setattr(sys, "argv", [*args, "--collect-stage2-live"])
    calibration.main()
    assert seen["calibrate_stage2_costs"] and seen["collect_stage2_live"]


def test_joint_cost_probes_reuse_one_train_gradient(calibration, monkeypatch, tmp_path):
    state = make_state()
    state.step = 42
    state.cfg = SimpleNamespace(device="cpu", aug=SimpleNamespace(smoothing=0.),
                                prune=SimpleNamespace(exclude_groups=["stem", "classifier"], layer_prefix="blocks.3."),
                                data=SimpleNamespace(root=tmp_path, batch_size=4))
    state.gpu_train = lambda x, y: (x, y)
    passes = []

    def gradients(model, forward, parameters, batches, loss, *, dropout_seed):
        passes.append(dropout_seed)
        for x, _ in batches:
            forward(x)
        for p, g in zip(parameters, state.collector.grads, strict=True):
            p.grad = 8000 * g
        return 8000

    monkeypatch.setattr(calibration, "autotune_headroom", lambda *args: None)
    monkeypatch.setattr(calibration, "PackedImageNet", lambda *args: SimpleNamespace(labels=[]))
    monkeypatch.setattr(calibration, "aug_cfg", lambda cfg: None)
    monkeypatch.setattr(calibration.grads, "grad_sums", gradients)
    monkeypatch.setattr(calibration.grads, "shuffled_subset", lambda *args: list(range(9024)))
    monkeypatch.setattr(calibration.grads, "list_loader", lambda *a, **k: [(torch.eye(8), None)])
    monkeypatch.setattr(calibration, "score_training_panel", lambda *a: None)
    monkeypatch.setattr(calibration, "compare_train_cut", lambda *a: {
        "calibrated_selected": True, "images": 1024, "baseline_ce": .5, "indices_sha256": "1" * 64})
    policy, trainer = importlib.import_module("pruning_bounded"), importlib.import_module("train")
    monkeypatch.setattr(calibration, "build_state", lambda cfg: state)
    monkeypatch.setattr(trainer, "load_training_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(policy, "check_launch", lambda *a: None)
    source = tmp_path / "accepted" / "ckpt" / "step_00000042"
    source.parents[1].mkdir()
    policy.record(source.parents[1] / "config.json", {"model": {}, "prune": {}, "collector": {}, "aug": {}})
    config = tmp_path / "recipe.yaml"
    config.write_text("prune: {layer_prefix: blocks.3., exclude_groups: [stem, classifier], noise_floor: 1.0e-8}\n")
    primary, reserve = tmp_path / "primary/calibration.pt", tmp_path / "reserve/calibration.pt"
    dose = {"budget": .05, "risk_cap": 1., "target": 96}
    reserve_dose = {**dose, "target": 64}
    options = {"block": True, "curvature": True, "pruning_config": config, "calibrated_allocation": True,
               "collect_stage2_live": True, "activation_residual": True, "minimize_signed_spend": True,
               "signed_spend_margin": .001, "calibrate_stage2_costs": True}

    def run(*arguments, timeout):
        assert timeout == 60 and "--also" in arguments and "--calibrate-stage2-costs" in arguments
        monkeypatch.setattr(sys, "argv", list(map(str, arguments)))
        calibration.main()

    monkeypatch.setattr(policy, "run_script", run)
    args = (tmp_path, primary.parent, str(source), dose, None, lambda: 60)
    also = reserve.parent, reserve_dose
    cut = policy.prepare_pack(*args, **options, also=also)
    assert cut["calibrate_stage2_costs"] and policy.prepare_pack(*args, **options, also=also) == cut
    other = policy.prepare_pack(tmp_path, reserve.parent, str(source), reserve_dose, None, lambda: 60, **options)
    assert other["calibrate_stage2_costs"] and other["sha256"] != cut["sha256"]
    assert passes == [42]
    a, b = [torch.load(path, weights_only=True) for path in (primary, reserve)]
    assert a["stage2_live_layout_sha256"] == b["stage2_live_layout_sha256"]
    assert a["stage2_cost_probe"]["target"] == 17 and b["stage2_cost_probe"]["target"] == 11
    assert a["stage2_cost_probe"]["selected"] > 0 and b["stage2_cost_probe"]["selected"] > 0
    assert a["stage2_layer_costs"].keys() == b["stage2_layer_costs"].keys() == a["stage2_live_layout"].keys()
    with pytest.raises(ValueError, match="do not match"):
        policy.prepare_pack(*args, **{**options, "calibrate_stage2_costs": False})
    with pytest.raises(ValueError, match="do not match"):
        policy.prepare_pack(*args, **options, also=(reserve.parent, {**reserve_dose, "target": 63}))
    receipt = reserve.with_suffix(".json")
    original = policy.read(receipt)
    policy.record(receipt, {**original, "stage2_cost_probe": {**original["stage2_cost_probe"], "target": 17}})
    with pytest.raises(ValueError, match="Invalid Stage 2 cost probe"):
        policy.prepare_pack(*args, **options, also=also)
    policy.record(receipt, {k: v for k, v in original.items() if k not in ("stage2_cost_probe", "stage2_layer_costs")})
    with pytest.raises(ValueError, match="do not match"):
        policy.prepare_pack(*args, **options, also=also)
