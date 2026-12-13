"""Reproduce the supervisor's gradient, cut and defrost measurements on the accepted trajectory."""

import argparse
import csv
import json
from itertools import islice, pairwise
from pathlib import Path

import torch
import torch.nn.functional as F
from diag import load_model, precision, run_cfg

from sparsify.data.loaders import train_loader
from sparsify.data.memmap import MemmapImages
from sparsify.data.packed import PackedImageNet
from sparsify.data.transforms import AugCfg, GpuBatch
from sparsify.diagnostics import grads
from sparsify.pruning.reconstruction import select_edits, widen_row_cuts
from sparsify.train import checkpoint
from sparsify.train.checkpoint_format import saved_collector_path
from sparsify.train.config import load
from sparsify.train.evaluate import autotune_headroom, evaluate
from sparsify.train.state import build_state

AMPLITUDES = (0., .25, .5, 1.)


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def sign_counts(reference, other, floor):
    resolved = (reference.abs() > floor) & (other.abs() > floor)
    a, b = reference.sign(), other.sign()
    opposite = (a * b) < 0
    counts = torch.stack([opposite.count_nonzero(), (a != b).count_nonzero(),
                          (reference == 0).count_nonzero(), (other == 0).count_nonzero(),
                          resolved.count_nonzero(), (resolved & opposite).count_nonzero()]).tolist()
    return dict(zip(("weights", "opposite", "sign_changed", "reference_zero", "other_zero",
                     "resolved", "resolved_opposite"), [reference.numel(), *counts], strict=True))


def summarize_counts(weights, candidate, counts, dumps, slot, name, group, floor):
    values = {n: weights * grads.mean_grad(dump, slot, weights.device) for n, dump in dumps.items()}
    half, full = counts[-2:]
    latter = weights * (dumps[full]["sums"][slot] - dumps[half]["sums"][slot]) / (full - half)
    pairs = [(str(full), str(n), values[full], values[n]) for n in counts[:-1]]
    pairs.extend((str(a), str(b), values[a], values[b]) for a, b in pairwise(counts[:-1]))
    pairs.append(("first_half", "second_half", values[half], latter))
    rows = []
    for reference, other, x, y in pairs:
        for cohort, selected in (("live", torch.ones_like(candidate)), ("opening_victims", candidate)):
            if not selected.any():
                continue
            xa, ya = x[selected], y[selected]
            row = {"layer": name, "group": group, "cohort": cohort, "reference": reference, "other": other}
            rows.append({**row, "decade": "all", **sign_counts(xa, ya, floor)})
            magnitude = xa.abs()
            decade = magnitude.clamp_min(floor).log10().floor().long()
            groups = {"zero": magnitude == 0, "below_floor": (magnitude > 0) & (magnitude < floor)}
            groups.update({d: (decade == d) & (magnitude >= floor) for d in decade.unique().tolist()})
            for label, keep in groups.items():
                if not keep.any():
                    continue
                rows.append({**row, "decade": label, **sign_counts(xa[keep], ya[keep], floor)})
    return rows


@torch.no_grad()
def choose_with_frozen_layout(state, pack, dumps):
    layout = {key: value.to(state.device) for key, value in pack["layout"].items()}
    target, cap = pack["target"], pack["risk_cap"]
    state.pruner.budget_pos, state.pruner.budget_neg, state.pruner.max_count = pack["budget"], 0., target
    options = {k: pack[k] for k in ("activation_residual", "emphasize_signed_strength", "minimize_signed_spend",
                                    "signed_spend_margin") if k in pack}
    selections = {}
    for count, dump in dumps.items():
        for i, g in enumerate(state.collector.grads):
            g.copy_(dump["sums"][i]).div_(count)

        def select(fraction):
            return select_edits(state, layout, target, cap, block=True, curvature=True, row_cut_fraction=fraction, **options)

        row_fraction = pack.get("row_cut_fraction")
        cuts, stats = select(row_fraction)
        if (maximum := pack.get("first_row_cut_fraction_max")) is not None:
            cuts, stats = widen_row_cuts(cuts, stats, row_fraction, maximum, select)
        selections[count] = ({name: set(edit["index"].tolist()) for name, edit in cuts.items()}, stats)
        print(f"Guarded selection at {count} images: {stats['pos_n']} weights", flush=True)
    full_count = max(selections)
    full, stats_full = selections[full_count]
    return [{"images": n, "reference_images": full_count, "selected": stats["pos_n"],
             "reference_selected": stats_full["pos_n"], "signed_spend": stats["pos_sum"],
             "overlap": sum(len(ids & full.get(name, set())) for name, ids in selection.items())}
            for n, (selection, stats) in selections.items()]


@torch.no_grad()
def prefixes(args):
    out, source = args.out, args.ckpt.resolve()
    manifest = json.loads((args.gradients / "prefix_manifest.json").read_text())
    counts = manifest["prefixes"]
    if json.loads((args.gradients / "prefix_complete.json").read_text())["images"] != counts[-1]:
        raise ValueError("The fixed full training gradient is incomplete")
    dumps = {n: grads.load_dump(args.gradients / f"train_{n}.pt") for n in counts}
    if any(dump["n"] != n for n, dump in dumps.items()):
        raise ValueError("A gradient snapshot has the wrong sample count")
    pack = torch.load(args.calibration, map_location="cpu", mmap=True, weights_only=True)
    expected = args.calibration.with_suffix(".json")
    if (pack["source"] != str(source) or not pack.get("curvature") or not pack.get("activation_residual")
            or json.loads(expected.read_text())["training_images"] != 8000):
        raise ValueError("Expected the reference branch's train-only opening calibration from C386")
    cfg = load(source.parents[1] / "config.json", [f"device={args.device}", "model.pretrained=false",
                                                   "model.head=null", "model.compile=false"])
    state = build_state(cfg)
    checkpoint.load(state, source, branch=True, fresh_gradients=True, adam_second_moments_only=True)
    rows = []
    floor = cfg.prune.noise_floor
    for slot, item in enumerate(state.prunables):
        if slot in state.pruner.exclude:
            continue
        eligible = (state.halt.prunable(slot) & (item.param != 0)).reshape(-1)
        if not eligible.any():
            continue
        candidate = torch.zeros_like(eligible)
        if item.name in pack["edits"]:
            candidate[pack["edits"][item.name]["index"].to(item.param.device)] = True
        eligible &= torch.isfinite(item.param.reshape(-1))
        if (candidate & ~eligible).any():
            raise ValueError(f"Opening selection differs from the accepted mask at {item.name}")
        selected_dumps = {n: {"n": dump["n"], "sums": {slot: dump["sums"][slot].to(item.param.device)
                                                       .reshape(-1)[eligible]}} for n, dump in dumps.items()}
        rows.extend(summarize_counts(item.param.reshape(-1)[eligible], candidate[eligible], counts,
                                    selected_dumps, slot, item.name, item.group, floor))
    write_rows(out / "gradient-signs.csv", rows)
    write_rows(out / "gradient-cut-overlap.csv", choose_with_frozen_layout(state, pack, dumps))


@torch.no_grad()
def direction_curve(directions, sample_losses, *, amplitudes=AMPLITUDES):
    base = sample_losses().detach().double()
    repeated = sample_losses().detach().double()
    bias = float((repeated - base).mean())
    saved = [(p, coords, p[coords].clone(), delta) for p, coords, delta in directions]
    slope = sum(float((p.grad[coords].double() * delta.double()).sum()) for p, coords, _, delta in saved)
    result = []
    try:
        for amplitude in amplitudes:
            for p, coords, value, delta in saved:
                p[coords] = value + amplitude * delta
            changes = sample_losses().detach().double() - base
            result.append({"alpha": amplitude, "predicted": amplitude * slope, "actual": float(changes.mean()),
                           "paired_se": float(changes.std(unbiased=False)) / len(base)**.5, "samples": len(base),
                           "repeat_ce": bias, "repeat_abs_max": float((repeated-base).abs().max()),
                           "coordinates": sum(delta.numel() for _, _, _, delta in saved)})
    finally:
        for p, coords, value, _ in saved:
            p[coords] = value
    restored_max = float((sample_losses().detach().double() - base).abs().max())
    return [{**row, "restored_max": restored_max} for row in result]


@torch.no_grad()
def sparse_direction(items, after, *, mode, mask_before=None, mask_after=None):
    directions = []
    for i, item in enumerate(items):
        p = item.param
        end = after[item.name].to(p.device)
        selected = p != end
        if mode == "deletion":
            selected &= end == 0
        elif mode == "return":
            selected &= mask_before[i].to(p.device) & ~mask_after[i].to(p.device)
        delta = end[selected] - p[selected]
        if delta.numel():
            directions.append((p, selected.nonzero(as_tuple=True), delta))
    return directions


def make_panels(root, cfg, workers):
    aug = AugCfg(**cfg["aug"])
    labels = PackedImageNet(root, "train").labels
    train = grads.shuffled_subset(labels, 1, 20261209)
    # Materialize each fixed panel once on the CPU. Every amplitude sees these exact tensors.
    training = list(grads.list_loader(root, train, aug, 20261209, 16, workers))
    mm = MemmapImages(root, "holdout", aug.img_size, aug.eval_crop_pct)
    holdout = grads.shuffled_subset(mm.labels, 1, 20261210)
    heldout = []
    for start in range(0, len(holdout), 16):
        indices = holdout[start:start+16]
        x = torch.from_numpy(mm.images[indices].copy()).permute(0, 3, 1, 2)
        heldout.append((x, mm.labels[indices].long()))
    return {"train_panel": training, "holdout_panel": heldout}


def panel_curve(model, fwd, items, panel, device, direction):
    def batches():
        return ((x.to(device), y.to(device)) for x, y in panel)

    def normalized():
        return ((x.float().div_(255).contiguous(memory_format=torch.channels_last), y) for x, y in batches())

    n = grads.grad_sums(model, fwd, [item.param for item in items], normalized(), F.cross_entropy,
                        train_mode=False, amp=False)
    for item in items:
        if item.param.grad is not None:
            item.param.grad.div_(n)

    def sample_losses():
        return evaluate(fwd, batches(), per_sample=True, amp=False)["losses"]

    result = direction_curve(direction, sample_losses)
    model.zero_grad(set_to_none=True)
    return result


def frozen_live_window(model, fwd, items, old, cfg, device, step, workers):
    """Re-estimate the live arithmetic window at fixed weights using its actual training batches."""
    collector = torch.load(saved_collector_path(old), map_location="cpu", mmap=True, weights_only=True)
    halt = torch.load(old / "halt.pt", map_location="cpu", mmap=True, weights_only=True)
    count = collector["steps"]
    if collector["beta"] != 0 or count != cfg["prune"]["every"]:
        raise ValueError(f"Expected a full arithmetic gradient window at step {step}, got {count} updates")
    aug = AugCfg(**cfg["aug"])
    loader, sampler = train_loader(cfg["data"]["root"], aug, cfg["data"]["batch_size"], cfg["seed"],
                                   workers, persistent_workers=False)
    epoch_steps = len(sampler) // loader.batch_size
    gpu = GpuBatch(aug, device=device)

    def batches():
        offset = step - count
        while offset < step:
            epoch, within = divmod(offset, epoch_steps)
            actual = min(step - offset, epoch_steps - within)
            sampler.set_position(epoch, within * loader.batch_size)
            for x, y in islice(loader, actual):
                yield gpu(x, y)
            offset += actual

    precision(fp32=False)
    model.set_grad_checkpointing(True)
    try:
        n = grads.grad_sums(model, fwd, [item.param for item in items], batches(),
                            lambda logits, y: F.cross_entropy(logits.float(), y, label_smoothing=aug.smoothing),
                            dropout_seed=cfg["seed"], first_batch=step - count)
        if n != count * loader.batch_size:
            raise ValueError("The fixed-weight replay did not use the full live window")
        rows = []
        with torch.no_grad():
            for slot, item in enumerate(items):
                if item.group in cfg["prune"]["exclude_groups"]:
                    continue
                p = item.param
                live = (~halt["masks"][slot] & (halt["protect"][slot] == 0)).to(p.device) & (p != 0)
                x = p[live] * p.grad[live] / n
                y = p[live] * collector["grads"][slot].to(p.device)[live]
                rows.append({"step": step, "images": n, "layer": item.name, "group": item.group,
                             **sign_counts(x, y, cfg["prune"]["noise_floor"])})
        return rows
    finally:
        model.zero_grad(set_to_none=True)
        model.set_grad_checkpointing(False)
        precision(fp32=True)


def events(args):
    base, run = args.ckpt, args.reference
    cfg = run_cfg(base)
    root = Path(cfg["data"]["root"])
    origin = json.loads((base / "meta.json").read_text())["step"]
    precision(fp32=True)
    model, fwd, items, _ = load_model(base, args.device, train=False, compile_=not args.no_compile)
    if not args.no_compile:
        autotune_headroom(3., args.device)
    panels = make_panels(root, cfg, args.workers)
    probe = run / "event_probe"
    rows, live_rows = [], []

    def weights(path):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)

    def measure(case, step, directions):
        for split, panel in panels.items():
            for row in panel_curve(model, fwd, items, panel, args.device, directions):
                rows.append({"step": step, "panel": split, "event": case, **row})
        write_rows(args.out / "event-linearity.csv", rows)
        print(f"Measured {case} at step {step}", flush=True)

    for cut in (origin, origin + 7 * 64, origin + 14 * 64):
        folder = probe / f"step_{cut:08d}"
        old = base if cut == origin else folder / "before" / "ckpt" / f"step_{cut:08d}_probe"
        model.load_state_dict(weights(old / "model.pt"))
        if cut != origin:
            live_rows.extend(frozen_live_window(model, fwd, items, old, cfg, args.device, cut, args.workers))
            write_rows(args.out / "live-gradient-window.csv", live_rows)
        after = weights(folder / "model-after.pt")
        for case in ("deletion", "compensated"):
            measure(case, cut, sparse_direction(items, after, mode=case))
        returned = cut + 33
        folder = probe / f"step_{returned:08d}"
        old = folder / "before" / "ckpt" / f"step_{returned:08d}_probe"
        old_masks = weights(old / "halt.pt")["masks"]
        new_masks = weights(folder / "halt-after.pt")["masks"]
        model.load_state_dict(weights(old / "model.pt"))
        after = weights(folder / "model-after.pt")
        measure("return", returned, sparse_direction(items, after, mode="return",
                                                      mask_before=old_masks, mask_after=new_masks))
        next_weights = weights(probe / f"step_{returned+1:08d}" / "model-after.pt")
        model.load_state_dict(next_weights)
        directions = []
        with torch.no_grad():
            for i, item in enumerate(items):
                p = item.param
                selected = (old_masks[i] & ~new_masks[i]).to(p.device)
                coords = selected.nonzero(as_tuple=True)
                restored = after[item.name].to(p.device)[coords]
                delta = p[coords] - restored
                p[coords] = restored
                if delta.numel():
                    directions.append((p, coords, delta))
        measure("first_adam", returned, directions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    report = sub.add_parser("prefixes")
    report.add_argument("--gradients", type=Path, required=True)
    report.add_argument("--calibration", type=Path, required=True)
    curves = sub.add_parser("events")
    curves.add_argument("--reference", type=Path, required=True)
    curves.add_argument("--workers", type=int, default=4)
    curves.add_argument("--no-compile", action="store_true")
    for command in (report, curves):
        command.add_argument("--ckpt", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"prefixes": prefixes, "events": events}[args.command](args)


if __name__ == "__main__":
    main()
