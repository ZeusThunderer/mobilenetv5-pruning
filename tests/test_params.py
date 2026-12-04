import timm
from torch import nn

from sparsify.models.params import count, prunable


def test_mnv5_prunable_registry():
    m = timm.create_model("mobilenetv5_300m", pretrained=False, num_classes=1000)
    items = prunable(m)
    c = count(m)
    assert c["total"] == 296_172_000 or abs(c["total"] - 296.2e6) < 0.2e6
    assert abs(c["prunable"] - 295.889e6) < 0.01e6
    names = [i.name for i in items]
    assert len(names) == len(set(names))
    assert not any(n.endswith(".bias") or "norm" in n or "bn" in n.split(".")[-2] or "gamma" in n for n in names)
    conv_lin = {f"{n}.weight" for n, mod in m.named_modules() if isinstance(mod, nn.Conv2d | nn.Linear)}
    assert set(names) == conv_lin
    groups = {i.group for i in items}
    assert {"stem", "pw", "dw", "attn", "msfa", "classifier"} <= groups
