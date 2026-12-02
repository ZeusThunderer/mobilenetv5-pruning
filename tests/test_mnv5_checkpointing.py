from functools import partial
from pathlib import Path

import pytest
import torch
from timm.models.mobilenetv5 import MobileNetV5
from torch import nn
from torch._dynamo.backends.common import aot_autograd
from torch._functorch._aot_autograd.utils import make_boxed_func

from sparsify.models.mnv5 import SelectiveCheckpointForward, build_model
from sparsify.train.config import load
from sparsify.train.state import build_state


class _SumFeatures(nn.Module):
    def forward(self, features):
        return features[0] + features[1]


def _tiny_mobilenet():
    model = MobileNetV5.__new__(MobileNetV5)
    nn.Module.__init__(model)
    model.conv_stem = nn.Conv2d(3, 4, 1)
    model.blocks = nn.Sequential(*(
        nn.Sequential(nn.Sequential(nn.Conv2d(4, 8, 1), nn.GELU(), nn.Conv2d(8, 4, 1), nn.Dropout(0.25)))
        for _ in range(4)
    ))
    model.msfa_indices = (3, 4)
    model.msfa = _SumFeatures()
    model.global_pool = nn.AdaptiveAvgPool2d(1)
    model.conv_head = model.norm_head = None
    model.flatten = nn.Flatten(1)
    model.drop_rate = 0.2
    model.classifier = nn.Linear(4, 3)
    model.set_grad_checkpointing(True)
    return model


@pytest.mark.parametrize("stages", [(3,), (2, 3)])
def test_selective_checkpoint_removes_pointwise_recompute_with_matching_gradients(stages):
    def capture_backward(graphs, graph, inputs):
        graphs.append(graph)
        return make_boxed_func(graph.forward)

    model = _tiny_mobilenet()
    x = torch.randn(2, 3, 5, 5)
    outputs = []
    recomputations = []
    for forward in (model, SelectiveCheckpointForward(model, stages=stages)):
        graphs = []
        backend = aot_autograd(
            fw_compiler=lambda graph, inputs: make_boxed_func(graph.forward),
            bw_compiler=partial(capture_backward, graphs),
        )
        compiled = torch.compile(forward, backend=backend, fullgraph=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            logits = compiled(x)
            grads = torch.autograd.grad(logits.square().sum(), tuple(model.parameters()))
            outputs.append((logits, *grads, torch.get_rng_state()))
        (backward,) = graphs
        recomputations.append(sum(
            node.target == torch.ops.aten.convolution.default for node in backward.graph.nodes
            if node.op == "call_function"
        ))
    for old, new in zip(*outputs, strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    assert recomputations == [8, 8 - 2 * len(stages)]


def test_selective_checkpoint_uses_standard_evaluation_and_keeps_canonical_topology():
    with torch.device("meta"):
        model = build_model(pretrained=False)
    names = tuple(model.state_dict())
    wrapped = SelectiveCheckpointForward(model, stages=(2, 3))
    assert tuple(model.state_dict()) == names
    assert tuple(wrapped.parameters()) == tuple(model.parameters())
    assert len(model.blocks[2]) == 37
    assert len(model.blocks[3]) == 39

    model = _tiny_mobilenet()
    wrapped = SelectiveCheckpointForward(model, stages=(2, 3))
    x = torch.randn(2, 3, 5, 5)
    with torch.no_grad():
        assert wrapped.eval().model is model
        assert not model.training
        torch.testing.assert_close(wrapped(x), model(x), rtol=0, atol=0)


def test_training_state_keeps_canonical_forward_for_calibration_and_holdout():
    config = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
    cfg = load(config, ["device=cpu", "model.compile=false", "model.selective_checkpoint_stages=[3]"])
    model = _tiny_mobilenet()
    state = build_state(cfg, model=model, num_classes=3)
    assert state.model is state.fwd is model
    assert state.training_forward.model is model
    assert state.training_forward.stages == (3,)
