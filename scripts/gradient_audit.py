"""Frozen healthy-baseline audit. Explicit launch only; never runs an optimizer or persistent pruning."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diag import load_model, precision, run_cfg
from fast_pruning import record

from sparsify.data.memmap import MemmapImages
from sparsify.data.packed import PackedImageNet
from sparsify.data.seeding import seed_step
from sparsify.data.transforms import AugCfg, GpuBatch
from sparsify.diagnostics import grads
from sparsify.diagnostics.perturb import at, cohort_masks
from sparsify.oscache import drop_page_cache
from sparsify.pruning.collector import GradientsCollector
from sparsify.train.checkpoint_format import saved_collector_path
from sparsify.train.evaluate import autotune_headroom


def paired_delta(after, before):
    return float((after.double() - before.double()).mean())


def prediction(weights, gradient, alpha=1.0):
    return -alpha * float((weights.double() * gradient.double()).sum())


def measure_training_prefixes(a, out, ck):
    cfg = run_cfg(ck)
    aug = AugCfg(**cfg["aug"])
    if aug.mixup or aug.cutmix or aug.re_prob:
        raise ValueError("Fixed training prefixes require independent labelled examples")
    dataset = PackedImageNet(a.root, "train")
    n = len(dataset.labels)
    stops = [n // 8, n // 4, n // 2, n]
    batch_size = cfg["data"]["batch_size"]
    seed = 386
    order = np.random.default_rng(seed).permutation(n)
    with (ck / "model.pt").open("rb") as f:
        model_digest = hashlib.file_digest(f, "sha256").hexdigest()
    with (Path(a.root) / "train.npz").open("rb") as f:
        data_digest = hashlib.file_digest(f, "sha256").hexdigest()
    manifest = {
        "schema": 1, "model_sha256": model_digest, "train_index_sha256": data_digest,
        "train_bytes": (Path(a.root) / "train.bin").stat().st_size,
        "order_seed": seed, "augmentation_seed": seed, "dropout_seed": seed, "prefixes": stops,
        "batch_size": batch_size, "aug": cfg["aug"], "model": cfg["model"],
        "precision": "bf16" if a.device.startswith("cuda") else "fp32",
        "compile": not a.no_compile, "torch": str(torch.__version__),
    }
    path = out / "prefix_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Training prefix manifest does not match the saved experiment")
    record(path, manifest)
    model, fwd, items, _ = load_model(ck, a.device, train=True, compile_=not a.no_compile)
    if not a.no_compile:
        autotune_headroom(3.0, a.device)
    gpu = GpuBatch(aug, device=a.device)

    def batches(start, end):
        loader = grads.list_loader(a.root, order[start:end].tolist(), aug, seed, batch_size, a.workers)
        return (gpu(x, y) for x, y in loader)

    count = grads.training_prefixes(
        model, fwd, [item.param for item in items], batches,
        lambda logits, y: F.cross_entropy(logits.float(), y, label_smoothing=aug.smoothing),
        stops, batch_size, out, seed=seed,
    )
    record(out / "prefix_complete.json", {"images": count})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--ckpt', default='runs/ft_long/ckpt/step_00150000_prune_start')
    p.add_argument('--root', default='data/imagenet')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--beta', type=float, default=6e-4)
    p.add_argument('--floor', type=float, default=1e-8)
    p.add_argument('--no-compile', action='store_true')
    p.add_argument('--training-prefixes', action='store_true', help='collect exact nested train gradients only')
    a = p.parse_args()
    out, ck = Path(a.out), Path(a.ckpt)
    out.mkdir(parents=True, exist_ok=True)
    if a.training_prefixes:
        precision(fp32=False)
        measure_training_prefixes(a, out, ck)
        return
    collector_path = saved_collector_path(ck)
    manifest = vars(a) | {'model_size': (ck / 'model.pt').stat().st_size,
                          'model_mtime_ns': (ck / 'model.pt').stat().st_mtime_ns,
                          'config': run_cfg(ck), 'schema': 1,
                          'collector_mtime_ns': collector_path.stat().st_mtime_ns}
    mp = out / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError('Different run manifest; choose a new output directory')
    mp.write_text(json.dumps(manifest, indent=2))
    precision(fp32=True)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if a.device.startswith('cuda'):
        free, _ = torch.cuda.mem_get_info(a.device)
        if free < 12 * 2**30:
            raise RuntimeError('Need at least 12 GiB free GPU memory; no other process will be stopped')
    model, fwd, items, cfg = load_model(ck, a.device, train=True, compile_=not a.no_compile)
    if not a.no_compile:
        autotune_headroom(3.0, a.device)
    params = [it.param for it in items]
    mm = MemmapImages(a.root, 'holdout', cfg['aug']['img_size'], cfg['aug']['eval_crop_pct'])
    acfg = AugCfg(**cfg['aug'])
    assert acfg.mixup == 0 and acfg.cutmix == 0 and acfg.re_prob == 0, 'Audit assumes weak recipe'
    smoothing = acfg.smoothing
    start = time.monotonic()

    def collect(name, training):
        target = out / f'{name}.pt'
        if target.exists() and (not training or (out / 'EMA.pt').exists()):
            return
        model.train(training)
        sums = [torch.zeros_like(v) for v in params]
        collector = GradientsCollector(params, a.beta) if training else None
        if training:
            labels = PackedImageNet(a.root, 'train').labels
            idx = np.random.default_rng(3).permutation(len(labels)).tolist()
            loader = grads.list_loader(a.root, idx, acfg, 0, 64, a.workers)
            gpu = GpuBatch(acfg, device=a.device)
            batches = (gpu(x, y) for x, y in loader)
        else:
            batches = ((x.float().div_(255).contiguous(memory_format=torch.channels_last), y)
                       for x, y in mm.batches(a.batch_size, a.device))
        n = 0
        for b, (x, y) in enumerate(batches):
            seed_step(0, b)
            model.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=training and x.is_cuda):
                logits = fwd(x)
            # Same mathematical loss; double logits for the holdout derivative/reference.
            loss = F.cross_entropy(logits.float() if training else logits.double(), y,
                                   label_smoothing=smoothing)
            loss.backward()
            for total, param in zip(sums, params, strict=True):
                if param.grad is None or not bool(torch.isfinite(param.grad).all()):
                    raise FloatingPointError(f'{name}: absent/nonfinite gradient at batch {b}')
                total.add_(param.grad, alpha=len(y))
            if collector:
                collector.collect()
            n += len(y)
            if b % 100 == 0:
                print(f'{name}: {n} images, elapsed {time.monotonic()-start:.0f}s', flush=True)
        grads.save_dump(target, n, sums)
        if collector:
            grads.save_dump(out / 'EMA.pt', 1, collector.grads)
        model.zero_grad(set_to_none=True)
        print(f'{name} complete: {n} images', flush=True)

    collect('H', False)
    collect('T', True)
    model.eval()
    dumps = {k: grads.load_dump(out / f'{k}.pt') for k in ('H', 'T', 'EMA')}
    hist = torch.load(collector_path, map_location='cpu', mmap=True, weights_only=True)
    dumps['historical'] = {'n': 1, 'sums': hist['grads']}

    def g(name, i):
        return grads.mean_grad(dumps[name], i, a.device)

    # Cohorts defined by full-train |wdw| decade; sufficient statistics in double precision.
    moments = {}
    for i, it in enumerate(items):
        w = it.param.detach()
        ref = w * g('T', i)
        dec = ref.abs().clamp_min(1e-30).log10().floor().clamp(-30, 2).to(torch.int64)
        for name in ('H', 'EMA', 'historical'):
            other = w * g(name, i)
            for d in dec.unique().tolist():
                mask = dec == d
                x, y = ref[mask].double(), other[mask].double()
                vals = [len(x), float(x.sum()), float(y.sum()), float(x.square().sum()),
                        float(y.square().sum()), float((x*y).sum()),
                        int((x.sign() == y.sign()).sum()), int(((x == 0) | (y == 0)).sum())]
                key = (name, d)
                moments[key] = [u+v for u, v in zip(moments.get(key, [0]*8), vals, strict=True)]
    rows = []
    for (name, d), (n, sx, sy, sxx, syy, sxy, agree, zeros) in sorted(moments.items()):
        den = max(sxx-sx*sx/n, 0)*max(syy-sy*sy/n, 0)
        rows.append({'reference': 'T', 'other': name, 'decade': d, 'n': n, 'zero_fraction': zeros/n,
                         'agreement': agree/n, 'pearson': (sxy-sx*sy/n)/den**0.5 if den else None})
    (out / 'cohorts.json').write_text(json.dumps(rows, indent=2))

    @torch.no_grad()
    def losses():
        result = []
        for x, y in mm.batches(a.batch_size, a.device):
            logits = fwd(x.float().div_(255).contiguous(memory_format=torch.channels_last))
            result.append(F.cross_entropy(logits.double(), y, reduction='none',
                                          label_smoothing=smoothing).cpu())
        return torch.cat(result)

    baseline = losses()
    controls = {'repeat_delta': paired_delta(losses(), baseline), 'base_loss': float(baseline.mean())}
    (out / 'controls.json').write_text(json.dumps(controls, indent=2))
    log = out / 'cases.jsonl'
    done = {r['key'] for r in map(json.loads, log.read_text().splitlines())} if log.exists() else set()

    def measure(key, selected, alpha):
        if key in done:
            return
        preds = {name: 0.0 for name in dumps}
        saved = []
        for i, indices in selected.items():
            ix = torch.tensor(indices, device=a.device)
            coords = torch.unravel_index(ix, params[i].shape)
            vals = params[i].detach()[coords].clone()
            saved.append((i, coords, vals))
            for name in dumps:
                preds[name] += prediction(vals, g(name, i)[coords], alpha)
        try:
            with torch.no_grad():
                for i, coords, vals in saved:
                    params[i][coords] = vals * (1-alpha)
            after = losses()
        finally:
            with torch.no_grad():
                for i, coords, vals in saved:
                    params[i][coords] = vals
                    assert torch.equal(params[i][coords], vals)
        row = {'key': key, 'alpha': alpha, 'n': sum(map(len, selected.values())), 'predicted': preds,
                   'actual': paired_delta(after, baseline), 'restored_delta': paired_delta(losses(), baseline)}
        if '/weight_' in key:
            np.save(out / (key.replace('/', '_') + '.npy'), (after-baseline).numpy())
        with log.open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(row, flush=True)

    for source in dumps:
        fs = [lambda i=i, source=source: params[i].detach()*g(source, i) for i in range(len(items))]
        eligible = [lambda it=it: (it.param != 0) & (it.group != 'stem') for it in items]
        for budget in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3):
            masks, info = cohort_masks(fs, eligible, 1, budget, a.floor)
            selected = {i: m.reshape(-1).nonzero().flatten().tolist() for i, m in enumerate(masks) if m.any()}
            del masks
            key = f'{source}_{budget:g}'
            selection = {'info': info, 'weights': [{'name': items[i].name, 'tensor': i, 'index': j,
                          'value': float(params[i].detach()[at(params[i], j)])}
                         for i, ids in selected.items() for j in ids]}
            (out / f'{key}_selection.json').write_text(json.dumps(selection))
            for alpha in ((0.01, 0.1, 1.0) if budget <= 1e-6 else (1.0,)):
                measure(f'{key}/alpha_{alpha}', selected, alpha)
            if budget <= 1e-6:
                singles = [(i, j) for i, ids in selected.items() for j in ids]
                if len(singles) > 100:
                    print(f'{key}: individual tests capped at 100/{len(singles)}', flush=True)
                for i, j in singles[:100]:
                    measure(f'{key}/weight_{i}_{j}', {i: [j]}, 1.0)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results = [json.loads(s) for s in log.read_text().splitlines()]
    fig, ax = plt.subplots(figsize=(7, 6))
    for source in dumps:
        rr = [r for r in results if r['key'].startswith(source+'_') and '/alpha_' in r['key']]
        ax.scatter([r['predicted']['H'] for r in rr], [r['actual'] for r in rr], label=source, s=18)
    lim = max(abs(r['actual']) for r in results) or 1e-7
    ax.plot([-lim, lim], [-lim, lim], 'k--')
    ax.set(xscale='symlog', yscale='symlog', xlabel='Holdout gradient prediction', ylabel='Measured holdout Δloss')
    ax.set_xscale('symlog', linthresh=1e-8)
    ax.set_yscale('symlog', linthresh=1e-8)
    ax.legend()
    fig.savefig(out / 'predicted_actual.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name in ('H', 'EMA', 'historical'):
        rr = [r for r in rows if r['other'] == name and r['decade'] > -30]
        axes[0].plot([r['decade'] for r in rr], [r['agreement'] for r in rr], '.-', label=name)
        axes[1].plot([r['decade'] for r in rr], [r['pearson'] for r in rr], '.-', label=name)
    for ax, label in zip(axes, ('Sign agreement', 'Pearson correlation'), strict=True):
        ax.set(xlabel='log10 |full-train wdw| decade', ylabel=label)
        ax.legend()
    fig.savefig(out / 'cohort_comparison.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for source in dumps:
        for budget in (1e-7, 1e-6):
            rr = [r for r in results if r['key'].startswith(f'{source}_{budget:g}/alpha_')]
            ax.plot([r['alpha'] for r in rr], [r['actual']/r['alpha'] for r in rr], '.-',
                    label=f'{source} {budget:g}')
    ax.set(xscale='log', xlabel='Fraction removed (alpha)', ylabel='Measured Δloss / alpha')
    ax.legend(fontsize=7)
    fig.savefig(out / 'fractional_cuts.png', dpi=160, bbox_inches='tight')
    plt.close(fig)
    for path in out.glob('*.pt'):
        drop_page_cache(path)
    print('Audit complete. Training remains paused.', flush=True)


if __name__ == '__main__':
    main()
