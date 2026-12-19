"""Which parameters are prunable, and how they are grouped for stats and the optimizer."""
from dataclasses import dataclass

import torch
from torch import nn

GROUPS = ("stem", "conv", "dw", "pw", "attn", "msfa", "classifier")


@dataclass
class Prunable:
    name: str
    param: nn.Parameter
    group: str


def _group(name: str, mod: nn.Module) -> str:
    if name.startswith("classifier"):
        return "classifier"
    if name.startswith("msfa"):
        return "msfa"
    if ".attn." in name:
        return "attn"
    if name.startswith("conv_stem"):
        return "stem"
    if isinstance(mod, nn.Conv2d):
        if mod.groups > 1 and mod.groups == mod.in_channels:
            return "dw"
        if mod.kernel_size == (1, 1):
            return "pw"
    return "conv"


def prunable(model: nn.Module) -> list[Prunable]:
    """Every Conv2d / Linear `.weight`, in `named_parameters` order.

    Excluded on purpose: RMSNorm weights and LayerScale gammas (zeroing one kills a whole channel), all biases.
    """
    out = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d | nn.Linear):
            name = f"{mod_name}.weight"
            out.append(Prunable(name, mod.weight, _group(name, mod)))
    order = {id(p): i for i, (_, p) in enumerate(model.named_parameters())}
    out.sort(key=lambda x: order[id(x.param)])
    return out


def pruning_exclusions(items, groups=(), layer_prefix=None):
    if layer_prefix is not None and (not isinstance(layer_prefix, str) or not layer_prefix.endswith(".")
                                     or not any(item.name.startswith(layer_prefix) for item in items)):
        raise ValueError("The pruning layer prefix matches no parameter group")
    return tuple(index for index, item in enumerate(items)
                 if item.group in groups or layer_prefix is not None and not item.name.startswith(layer_prefix))


def depth_key(name: str) -> str:
    """Top-level unit a parameter belongs to: `conv_stem`, `blocks.<stage>`, `msfa`, `classifier`, ..."""
    k = name.split(".")
    return ".".join(k[:2]) if k[0] == "blocks" and len(k) > 2 else k[0]


def param_groups(model: nn.Module, lr: float, weight_decay: float, bias_betas: tuple[float, float] | None = None,
                 layer_decay: float = 1.0):
    """AdamW groups: decay on conv/linear weights only; no decay on norms, LayerScale, biases.

    One group per (depth unit, kind), always, so `layer_decay` can change between a checkpoint and a branch
    without changing the group layout. `lr_scale = layer_decay ** (last_depth - depth)`; depth units are the
    top-level modules in parameter order (for MNV5: stem, blocks.0-3, msfa, classifier).
    `bias_betas` puts biases in their own groups with different betas (the lecture's 2026 trick).
    """
    w = {id(p.param) for p in prunable(model)}
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    depths = list(dict.fromkeys(depth_key(n) for n, _ in named))
    groups: dict[tuple[str, str], dict] = {}
    for n, p in named:
        if id(p) in w:
            kind = "decay"
        elif n.endswith(".bias") and bias_betas is not None:
            kind = "bias"
        else:
            kind = "no_decay"
        d = depth_key(n)
        if (d, kind) not in groups:
            scale = layer_decay ** (len(depths) - 1 - depths.index(d))
            g = {"params": [], "weight_decay": weight_decay if kind == "decay" else 0.0, "lr": lr * scale,
                 "lr_scale": scale, "name": f"{kind}/{d}", "kind": kind}
            if kind == "bias":
                g["betas"] = bias_betas
            groups[(d, kind)] = g
        groups[(d, kind)]["params"].append(p)
    return list(groups.values())


def count(model: nn.Module) -> dict[str, int]:
    return {"total": sum(p.numel() for p in model.parameters()),
            "prunable": sum(p.param.numel() for p in prunable(model))}


@torch.no_grad()
def density(items: list[Prunable]) -> dict[str, float]:
    """Nonzero fraction per group + overall, and compression = total / nonzero."""
    tot = dict.fromkeys(GROUPS, 0)
    nz = dict.fromkeys(GROUPS, 0)
    for it in items:
        tot[it.group] += it.param.numel()
        nz[it.group] += int(torch.count_nonzero(it.param))
    out = {f"density/{g}": nz[g] / tot[g] for g in GROUPS if tot[g]}
    T, N = sum(tot.values()), sum(nz.values())
    out["density/all"] = N / T
    out["compression"] = T / max(N, 1)
    return out
