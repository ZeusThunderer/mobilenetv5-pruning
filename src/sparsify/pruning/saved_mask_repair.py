"""One fixed-mask branch can restore a bounded subset of its new cuts."""

import hashlib
import json
import math
from pathlib import Path

import torch

COMPONENTS = ("meta.json", "model.pt", "halt.pt")
PROTECT_TICKS = 4
RESTORE_SCALE_PROBES = (0., 1 / 32, 1 / 16, 1 / 8, 1 / 4)


def select_restore_scale(panels):
    if len(panels) != 2 or any(not isinstance(panel, list) or len(panel) != len(RESTORE_SCALE_PROBES) for panel in panels):
        raise ValueError("Saved repair scale requires two complete training panels")
    for panel in panels:
        if any(row.get("scale") != scale or not math.isfinite(row.get("loss", math.nan))
               or not 0 <= row.get("top1", math.nan) <= 1 for row, scale in zip(panel, RESTORE_SCALE_PROBES, strict=True)):
            raise ValueError("Saved repair scale requires finite training losses and accuracies")
    feasible = [index for index in range(1, len(RESTORE_SCALE_PROBES))
                if all(panel[index]["loss"] < panel[0]["loss"] for panel in panels)
                and sum(panel[index]["top1"] for panel in panels) >= sum(panel[0]["top1"] for panel in panels)]
    if not feasible:
        return None
    best = min(feasible, key=lambda index: (max(panel[index]["loss"] - panel[0]["loss"] for panel in panels), index))
    return RESTORE_SCALE_PROBES[best]


def repair_scale(plan):
    calibration = plan.get("scale_calibration")
    if calibration is None:
        return .5
    scale = plan.get("restoration_scale")
    if calibration.get("split") != "train" or scale is None or scale != select_restore_scale(calibration["panels"]):
        raise ValueError("Saved repair amplitude differs from its train-only scale comparison")
    return scale


def digest_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_identity(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": {name: digest_file(path / name) for name in COMPONENTS}}


def checkpoint_step(path):
    return json.loads((Path(path) / "meta.json").read_text())["step"]


def checkpoint_config(path):
    return Path(path).parents[1] / "config.json"


def read_lineage(parent, candidate):
    parent, current = Path(parent).resolve(strict=True), Path(candidate).resolve(strict=True)
    lineage = []
    while current != parent:
        config = checkpoint_config(current)
        content = config.read_bytes()
        lineage.append({"checkpoint": str(current), "config_sha256": hashlib.sha256(content).hexdigest()})
        previous = json.loads(content)["init"].get("ckpt")
        if not previous or checkpoint_step(previous) >= checkpoint_step(current):
            raise ValueError("Saved repair candidate does not descend from the accepted parent")
        current = Path(previous).resolve(strict=True)
    if not lineage:
        raise ValueError("Saved repair candidate and accepted parent must differ")
    return lineage


def _position(flat, weight):
    return torch.unravel_index(flat.to(weight.device), weight.shape)


def _layers(items, masks, accepted, before):
    for item, new_mask, old_mask in zip(items, masks, before, strict=True):
        param, original = item.param, accepted[item.name]
        if (param.dtype != torch.float32 or original.dtype != torch.float32
                or new_mask.dtype != torch.bool or old_mask.dtype != torch.bool
                or not (param.shape == original.shape == new_mask.shape == old_mask.shape)):
            raise ValueError(f"Incompatible saved repair tensors for {item.name}")
        yield item, new_mask, old_mask, original


@torch.no_grad()
def rank_repair(items, masks, accepted, before, sums, *, images, cap):
    if type(images) is not int or images <= 0 or type(cap) is not int or cap <= 0:
        raise ValueError("Saved repair requires positive train-image and return counts")
    groups = []
    live_before, live_after, net_halted, new_halted = 0, 0, 0, 0
    layers = _layers(items, masks, accepted, before)
    for (item, new_mask, old_mask, original), grad in zip(layers, sums, strict=True):
        param = item.param
        if not isinstance(grad, torch.Tensor) or grad.dtype != torch.float32 or grad.shape != param.shape:
            raise ValueError(f"Missing FP32 calibration gradient for {item.name}")
        live_before += int(torch.count_nonzero(original))
        live_after += int(torch.count_nonzero(param))
        net_halted += int(new_mask.sum()) - int(old_mask.sum())
        newly_halted = (new_mask.cpu() & ~old_mask.cpu()).reshape(-1).nonzero().flatten()
        if not newly_halted.numel():
            continue
        target = _position(newly_halted, param)
        if torch.count_nonzero(param[target]):
            raise ValueError(f"Newly halted weights are nonzero in {item.name}")
        restart = original[_position(newly_halted, original)] * .5
        mean = grad[target].cpu() / images
        benefit = -restart.double() * mean
        helpful = torch.isfinite(benefit) & (benefit > 0)
        new_halted += newly_halted.numel()
        groups.append((item.name, newly_halted[helpful], benefit[helpful]))
    net = live_before - live_after
    cap = min(cap, 3 * min(net, net_halted) // 20)
    if cap <= 0 or not groups:
        raise ValueError("Saved repair requires a positive net cut and a nonzero 15% return cap")
    scores = torch.cat([group[2] for group in groups])
    if not scores.numel():
        raise ValueError("No positive signed repair benefit on training images")
    # The canonical prunable order followed by flat index breaks exact score ties.
    ranked = scores.argsort(descending=True, stable=True)[:cap].sort().values
    ends = ranked.new_tensor([group[2].numel() for group in groups]).cumsum(0)
    counts = torch.searchsorted(ranked, ends).diff(prepend=ends.new_zeros(1)).tolist()
    picks, start = {}, 0
    for (name, indices, _), selected in zip(groups, ranked.split(counts), strict=True):
        if selected.numel():
            picks[name] = indices[selected - start]
        start += indices.numel()
    return {"picks": picks, "slots": {item.name: slot for slot, item in enumerate(items) if item.name in picks},
            "images": images, "returned": ranked.numel(), "cap": cap,
            "net_before": net, "newly_halted": new_halted, "net_halted": net_halted,
            "signed_benefit": float(scores[ranked].sum())}


@torch.no_grad()
def apply_repair(state, accepted, before, plan, *, digest, protect_ticks=PROTECT_TICKS):
    if "saved_mask_repair" in state.tracker:
        raise ValueError("Saved mask repair already applied")
    picks, returned, cap = (plan[key] for key in ("picks", "returned", "cap"))
    scale = repair_scale(plan)
    if (type(picks) is not dict or not picks or type(returned) is not int or type(cap) is not int
            or not 0 < returned <= cap <= 3 * min(plan["net_before"], plan["net_halted"]) // 20
            or type(protect_ticks) is not int or not 0 < protect_ticks <= 255):
        raise ValueError("Invalid saved repair count or protection")
    edits = []
    for slot, (item, mask, old_mask, original) in enumerate(_layers(state.prunables, state.halt.masks, accepted, before)):
        if item.name not in picks:
            continue
        if plan["slots"].get(item.name) != slot:
            raise ValueError(f"Saved repair position differs from canonical prunable order for {item.name}")
        flat = picks[item.name]
        if (not isinstance(flat, torch.Tensor) or flat.dtype != torch.int64 or flat.ndim != 1 or not flat.numel()
                or int(flat[0]) < 0 or int(flat[-1]) >= item.param.numel() or not (flat[1:] > flat[:-1]).all()):
            raise ValueError(f"Invalid repair indices for {item.name}")
        target = _position(flat, item.param)
        restart = original[_position(flat, original)] * scale
        if (not mask[_position(flat, mask)].all() or old_mask[_position(flat, old_mask)].any()
                or item.param[target].count_nonzero() or not (torch.isfinite(restart) & (restart != 0)).all()):
            raise ValueError(f"Saved repair targets must be newly halted, finite and zero in {item.name}")
        edits.append((slot, item.param, target, restart.to(item.param.device)))
    if len(edits) != len(picks) or sum(value.numel() for _, _, _, value in edits) != returned:
        raise ValueError("Saved repair selection differs from its declared count")
    for slot, param, target, values in edits:
        param[target] = values
        state.halt.masks[slot][target] = False
        state.halt.protect[slot][target] = protect_ticks
    receipt = {"sha256": digest, "returned": returned, "protect_ticks": protect_ticks,
               "parent_live_minus_candidate": plan["net_before"], "train_images": plan["images"],
               "signed_benefit": plan["signed_benefit"]}
    if scale != .5:
        receipt.update(restoration_scale=scale, signed_benefit=plan["signed_benefit"] * (2 * scale))
    state.tracker["saved_mask_repair"] = receipt
    return receipt


def load_plan(path, digest):
    with Path(path).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != digest:
            raise ValueError("Saved repair plan digest differs from its receipt")
        file.seek(0)
        plan = torch.load(file, map_location="cpu", weights_only=True)
    if plan["version"] != 1 or plan["split"] != "train" or plan["objective"] != "hard_label_ce":
        raise ValueError("Saved repair requires a train-only hard-label calibration plan")
    return plan


def apply_saved_repair(state, candidate, path, digest):
    plan = load_plan(path, digest)
    if (plan["candidate"]["path"] != str(candidate.resolve()) or plan["step"] != state.step
            or plan["candidate"] != source_identity(candidate)):
        raise ValueError("Saved repair candidate differs from the training checkpoint")
    parent = Path(plan["parent"]["path"])
    if (plan["parent"] != source_identity(parent) or checkpoint_step(parent) >= state.step
            or plan["lineage"] != read_lineage(parent, candidate)):
        raise ValueError("Saved repair accepted parent differs from the calibration source")
    weights = torch.load(parent / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    masks = torch.load(parent / "halt.pt", map_location="cpu", mmap=True, weights_only=True)["masks"]
    return apply_repair(state, weights, masks, plan, digest=digest)


def verify_repaired_checkpoint_mask(candidate, endpoint, path):
    """Verify the fixed continuation kept precisely the restored mask and protection."""
    endpoint = Path(endpoint)
    checkpoint = json.loads((endpoint / "meta.json").read_text())
    tracker = checkpoint["tracker"] or {}
    receipt = tracker.get("saved_mask_repair", {})
    digest = digest_file(path)
    plan = load_plan(path, digest)
    if (plan["candidate"]["path"] != str(Path(candidate).resolve()) or checkpoint["step"] <= plan["step"]
            or receipt.get("sha256") != digest or receipt.get("returned") != plan["returned"]
            or receipt.get("protect_ticks") != PROTECT_TICKS):
        return False
    old, new = (torch.load(Path(cp) / "halt.pt", map_location="cpu", mmap=True, weights_only=True)
                for cp in (candidate, endpoint))
    weights = torch.load(endpoint / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    for name, flat in plan["picks"].items():
        value = weights[name][_position(flat, weights[name])]
        if not (torch.isfinite(value) & (value != 0)).all():
            return False
    selected = {plan["slots"][name]: flat for name, flat in plan["picks"].items()}
    if len(selected) != len(plan["picks"]) or not all(0 <= slot < len(old["masks"]) for slot in selected):
        return False
    seen = 0
    for slot, (old_mask, new_mask, old_protect, new_protect) in enumerate(
        zip(old["masks"], new["masks"], old["protect"], new["protect"], strict=True)
    ):
        if slot not in selected:
            if not torch.equal(old_mask, new_mask) or not torch.equal(old_protect, new_protect):
                return False
            continue
        coords = _position(selected[slot], old_mask)
        n = selected[slot].numel()
        original_protect = old_protect[coords]
        if (not old_mask[coords].all() or new_mask[coords].any() or (old_mask != new_mask).count_nonzero() != n
                or not (new_protect[coords] == PROTECT_TICKS).all()
                or (old_protect != new_protect).count_nonzero() != (original_protect != PROTECT_TICKS).count_nonzero()):
            return False
        seen += n
    return seen == plan["returned"]
