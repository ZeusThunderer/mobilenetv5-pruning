"""Validation shared by the Stage 2 calibration receipt and the frozen trainer pack."""

import math

MSFA_LAYERS = frozenset({"msfa.ffn.pw_exp.conv.weight", "msfa.ffn.pw_proj.conv.weight"})
MSFA_FRACTION = .05


def probe_target(target):
    """Sample at the 18% live scope fraction. The probe never applies a mask."""
    return max(1, math.floor(.18 * target))


def validate_stage2_costs(pack, *, enabled, layout=None):
    """An unweighted reserve can share a weighted pack, but cannot consume malformed inputs."""
    if type(enabled) is not bool:
        raise ValueError("Invalid Stage 2 cost calibration switch")
    if not enabled and "stage2_cost_probe" not in pack and "stage2_layer_costs" not in pack:
        return
    costs = pack.get("stage2_layer_costs")
    probe = pack.get("stage2_cost_probe")
    layers = pack.get("stage2_live_layout_layers")
    if (not isinstance(costs, dict) or not costs or not isinstance(probe, dict)
            or type(layers) is not int or len(costs) != layers
            or layout is not None and (not isinstance(layout, dict) or costs.keys() != layout.keys())
            or any(not isinstance(name, str) or not (name.startswith("blocks.2.") or name in MSFA_LAYERS)
                   or type(value) not in (int, float) or not .25 <= value <= 4. for name, value in costs.items())):
        raise ValueError("Invalid Stage 2 layer costs")
    if MSFA_LAYERS.intersection(costs) and not MSFA_LAYERS.issubset(costs):
        raise ValueError("Incomplete MSFA layer costs")
    target, budget = pack.get("target"), pack.get("budget")
    selected, counts, spend = probe.get("selected"), probe.get("layer_counts"), probe.get("signed_spend")
    if (type(target) is not int or target < 1 or type(budget) not in (int, float) or not 0 < budget < math.inf
            or type(probe.get("target")) is not int or probe["target"] != probe_target(target)
            or type(selected) is not int or not 0 <= selected <= probe["target"]
            or not isinstance(counts, dict) or not counts.keys() <= costs.keys()
            or any(type(n) is not int or n <= 0 for n in counts.values()) or sum(counts.values()) != selected
            or any(costs[name] != 1. for name in costs.keys() - counts.keys())
            or type(spend) not in (int, float) or not 0 <= spend <= budget or bool(selected) != bool(spend)):
        raise ValueError("Invalid Stage 2 cost probe")
