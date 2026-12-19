"""Replay reference returns with matched AdamW and weight initialization policies."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from defense_diagnostics import make_panels, write_rows
from train import configure_cuda_training

from sparsify.data.loaders import train_loader
from sparsify.train import checkpoint
from sparsify.train.config import load
from sparsify.train.evaluate import autotune_headroom, evaluate
from sparsify.train.loop import Hook, train
from sparsify.train.state import aug_cfg, build_state

VARIANTS = ((.5, 1), (.5, 2), (.5, 4), (.25, 1))
HORIZONS = (1, 8, 32, 64)


def quantile_sample(indices, limit):
    stride = max(1, math.ceil(len(indices) / limit))
    return indices[::stride]


def match_magnitudes(indices, values, desired):
    if not indices.numel():
        return indices
    order = values.abs().argsort()
    magnitudes = values.abs()[order]
    high = torch.searchsorted(magnitudes, desired).clamp_max(len(indices) - 1)
    low = (high - 1).clamp_min(0)
    nearest = torch.where((magnitudes[high] - desired).abs() < (magnitudes[low] - desired).abs(), high, low)
    return indices[order[nearest]].unique()


class Trace:
    def __init__(self, state, old_masks, pending, from_checkpoint):
        halt = state.halt
        self.samples, self.by_layer, self.cohort_rows, self.variance_rows = [], {}, [], []
        self.start = state.step
        ranked = sorted(pending, key=lambda slot: len(pending[slot][0]), reverse=True)
        for slot in ranked[:24]:
            p = halt.params[slot]
            restored = quantile_sample((old_masks[slot] & ~halt.masks[slot]).flatten().nonzero().flatten(), 32)
            if not restored.numel():
                continue
            name = state.prunables[slot].name
            ids, originals = pending[slot]
            returned = dict(zip(ids.tolist(), originals.tolist(), strict=True))
            desired = restored.new_tensor([abs(returned.get(int(i), 0.)) for i in restored.tolist()], dtype=torch.float32)
            frozen = halt.masks[slot].reshape(-1)[ids]
            masked = match_magnitudes(ids[frozen], originals[frozen], desired)
            active = quantile_sample((~old_masks[slot]).flatten().nonzero().flatten(), 2048)
            live = match_magnitudes(active, p.detach().reshape(-1)[active], desired)
            for kind, candidates in (("returned", restored), ("still_masked", masked), ("active", live)):
                if candidates.numel():
                    coord = torch.unravel_index(candidates, p.shape)
                    original = from_checkpoint[name][tuple(c.cpu() for c in coord)].to(p.device)
                    self.samples.append((name, kind, p, coord, original))
                    self.by_layer[name, kind] = torch.zeros((2, candidates.numel()), device=p.device)

    @torch.no_grad()
    def backward(self, state):
        for name, kind, p, coord, _ in self.samples:
            g = p.grad[coord].float()
            accum = self.by_layer[name, kind]
            accum[0].add_(g)
            accum[1].addcmul_(g, g)
        if state.step + 1 - self.start in HORIZONS:
            self.pre_step = [p[coord] for _, _, p, coord, _ in self.samples]

    @torch.no_grad()
    def record(self, state):
        horizon = state.step - self.start
        for i, (name, kind, p, coord, original) in enumerate(self.samples):
            s = state.optimizer.state[p]
            value = p[coord]
            current = self.pre_step[i] if horizon else value
            step_gradient = p.grad[coord].abs().mean().item() if horizon else None
            mean, squares = self.by_layer[name, kind] / max(1, horizon)
            self.cohort_rows.append({"updates": horizon, "layer": name, "cohort": kind, "weights": value.numel(),
                                     "abs_weight_mean": value.abs().mean().item(),
                                     "abs_update_mean": (value - current).abs().mean().item(),
                                     "abs_displacement_from_pre_return_mean": (value - original).abs().mean().item(),
                                     "abs_first_moment_mean": s["exp_avg"][coord].abs().mean().item(),
                                     "second_moment_mean": s["exp_avg_sq"][coord].mean().item(),
                                     "abs_gradient_mean": step_gradient,
                                     "gradient_variance_mean": (squares - mean.square()).clamp_min(0).mean().item()
                                     if horizon else None})


def panel_losses(state, panel):
    batches = ((x.to(state.device), y.to(state.device)) for x, y in panel)
    return evaluate(state.fwd, batches, per_sample=True)["losses"].double().cpu()


def score_variant(deltas):
    improved = sum(estimate + 1.96 * se < 0 for estimate, se in deltas)
    regression = any(estimate - 1.96 * se > 0 for estimate, se in deltas)
    return improved >= 2 and not regression


def tick_protection(state):
    state.halt.tick()


@torch.no_grad()
def zero_newly_restored(halt, previous_masks):
    """Keep the original signed selection and change only the restored values."""
    for parameter, old_mask, mask in zip(halt.params, previous_masks, halt.masks, strict=True):
        parameter.masked_fill_(old_mask & ~mask, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--zero-restore-probe", action="store_true",
                        help="Measure the same returns starting at zero, with the half-value baseline")
    args = parser.parse_args()
    variants = ((.5, 1), (0., 1)) if args.zero_restore_probe else VARIANTS
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.reference / "config.json"
    raw = json.loads(source.read_text())
    cfg = load(source, [f"device={args.device}", "model.pretrained=false", "model.head=null", "train.collect_until_step=0"])
    parent = Path(cfg.init.ckpt)
    start = json.loads((parent / "meta.json").read_text())["step"]
    configure_cuda_training()
    state = build_state(cfg)
    autotune_headroom(3., str(state.device))
    panels = make_panels(cfg.data.root, raw, min(4, args.workers))
    probe_steps = (start + 33, start + 7 * 64 + 33, start + 14 * 64 + 33)
    loader, sampler = train_loader(cfg.data.root, aug_cfg(cfg), cfg.data.batch_size, cfg.seed, args.workers)
    losses, moments = [], []
    decisions = {variant: [] for variant in variants[1:]}
    durations = {variant: [] for variant in variants}

    for step in probe_steps:
        before = args.reference / "event_probe" / f"step_{step:08d}" / "before" / "ckpt" / f"step_{step:08d}_probe"
        origin = torch.load(before / "model.pt", map_location="cpu", mmap=True, weights_only=True)
        base_final, base_masks = {}, None
        for fraction, divisor in variants:
            begin = time.monotonic()
            checkpoint.load(state, before)
            state.stop = False
            # Compute the same signed benefits and return mask as the baseline.
            state.defroster.restore_fraction = .5 if fraction == 0. else fraction
            state.defroster.return_step_divisor = divisor
            state.defroster.clear_returned_updates()
            cut_step, pending = state.defroster.pending_recent
            old_masks = [m.clone() for m in state.halt.masks]
            event = state.defroster(state.halt, state.collector, state.optimizer, state.removed_since_defrost,
                                   step=step, recent_cut_step=cut_step)
            state.removed_since_defrost = 0
            if not event["restored"]:
                raise ValueError(f"No weights were returned at step {step}")
            if base_masks is None:
                base_masks = [m.clone() for m in state.halt.masks]
            if any(not torch.equal(a, b) for a, b in zip(base_masks, state.halt.masks, strict=True)):
                raise ValueError("The ablation changed the return cohort")
            if fraction == 0.:
                zero_newly_restored(state.halt, old_masks)
            trace = Trace(state, old_masks, pending, origin)
            del old_masks, pending
            trace.record(state)
            hooks = [Hook(1, trace.record, name="trace", after=step + n - 1, until=step + n) for n in HORIZONS]
            hooks.append(Hook(cfg.prune.every, tick_protection, start, "protection_tick", after=step,
                              until=start+cfg.prune.until_offset))
            train(state, loader, sampler, step + HORIZONS[-1], hooks, after_backward=trace.backward)
            if state.step != step + HORIZONS[-1]:
                raise RuntimeError("The return ablation stopped before 64 updates")
            elapsed = time.monotonic() - begin
            durations[fraction, divisor].append(elapsed)
            moments.extend({"return_step": step, "restore_fraction": fraction, "step_divisor": divisor, **row}
                           for row in trace.cohort_rows)
            write_rows(args.out / "return-moments.csv", moments)
            for label, panel in panels.items():
                final = panel_losses(state, panel)
                base_final.setdefault(label, final)
                changes = final - base_final[label]
                mean = float(changes.mean())
                se = float(changes.std(unbiased=False)) / len(changes)**.5
                losses.append({"return_step": step, "restore_fraction": fraction, "step_divisor": divisor,
                               "panel": label, "images": len(changes), "restored_weights": event["restored"],
                               "ce": float(final.mean()), "delta_vs_baseline": mean, "paired_se": se,
                               "seconds": elapsed})
                if label == "train_panel" and (fraction, divisor) in decisions:
                    decisions[fraction, divisor].append((mean, se))
            write_rows(args.out / "return-ablation.csv", losses)
            print(f"Return {step}, fraction {fraction}, divisor {divisor}, 64 updates in {elapsed:.0f}s", flush=True)

    qualified = sorted((variant for variant, deltas in decisions.items() if score_variant(deltas)),
                       key=lambda v: (sum(mean for mean, _ in decisions[v]), sum(durations[v]), v[1]))
    candidates = [{"target": cfg.prune.adaptive_cut_target, "restore_fraction": fraction, "return_step_divisor": divisor}
                  for fraction, divisor in qualified]
    outcome = {"return_steps": list(probe_steps), "comparison_updates": HORIZONS[-1]}
    if args.zero_restore_probe:
        outcome.update(restore_fraction=0., passes_paired_train_screen=bool(candidates))
    else:
        outcome.update(challenger=candidates[0] if candidates else None, qualified_candidates=candidates)
    (args.out / "ablation_decision.json").write_text(json.dumps(outcome, indent=2) + "\n")


if __name__ == "__main__":
    main()
