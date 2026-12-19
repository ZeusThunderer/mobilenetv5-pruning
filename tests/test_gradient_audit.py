"""Exercise the entire frozen audit on CPU, including partial batches and restart."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sparsify.diagnostics import grads


def test_fixed_training_prefixes_keep_the_sum_and_batch_seed_on_restart(tmp_path, monkeypatch):
    weight = torch.nn.Linear(1, 1, bias=False)
    samples = torch.arange(1, 10, dtype=torch.float32).reshape(-1, 1)
    checkpoints = (1, 2, 4, 9)
    seeds = []
    monkeypatch.setattr(grads, 'seed_step', lambda seed, step: seeds.append((seed, step)))

    def batches(start, end):
        if start == 2:
            raise InterruptedError
        for i in range(start, end, 2):
            batch = samples[i:min(i+2, end)]
            yield batch, torch.zeros_like(batch)

    def collect(loader):
        return grads.training_prefixes(
            weight, weight, [weight.weight], loader, lambda pred, target: (pred-target).mean(),
            checkpoints, 2, tmp_path, seed=7,
        )

    with pytest.raises(InterruptedError):
        collect(batches)
    assert seeds == [(7, 0), (7, 1)]
    assert sorted(p.name for p in tmp_path.glob('*.pt')) == ['train_1.pt', 'train_2.pt']

    def remaining(start, end):
        assert start >= 2
        for i in range(start, end, 2):
            batch = samples[i:min(i+2, end)]
            yield batch, torch.zeros_like(batch)

    assert collect(remaining) == 9
    assert seeds == [(7, i) for i in range(6)]
    for n in checkpoints:
        dump = grads.load_dump(tmp_path / f'train_{n}.pt')
        assert dump['n'] == n
        torch.testing.assert_close(grads.mean_grad(dump, 0), samples[:n].mean().reshape(1, 1))

    assert collect(lambda *_: pytest.fail("completed stages must be reused")) == 9
    assert weight.weight.grad is None


def test_frozen_audit_end_to_end(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location('gradient_audit', scripts / 'gradient_audit.py')
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    monkeypatch.setattr(audit, 'precision', lambda **kwargs: None)
    monkeypatch.setattr(torch, 'use_deterministic_algorithms', lambda *args, **kwargs: None)
    model = torch.nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        model.weight.fill_(1e-5)
    original = model.weight.detach().clone()
    items = [SimpleNamespace(param=model.weight, name='classifier.weight', group='classifier')]
    cfg = {'aug': {'img_size': 224, 'eval_crop_pct': 1.0, 'mixup': 0.0, 'cutmix': 0.0,
                   're_prob': 0.0, 'smoothing': 0.1}}
    ck, out = tmp_path / 'ck', tmp_path / 'out'
    ck.mkdir()
    (ck / 'model.pt').write_bytes(b'placeholder')
    torch.save({'grads': [torch.ones_like(model.weight)]}, ck / 'collector.pt')
    monkeypatch.setattr(audit, 'run_cfg', lambda _: cfg)
    monkeypatch.setattr(audit, 'load_model', lambda *args, **kwargs: (model, model, items, cfg))
    monkeypatch.setattr(audit, 'PackedImageNet', lambda *args: SimpleNamespace(labels=list(range(7))))
    x, y = torch.tensor([[255, 128, 32]], dtype=torch.uint8).repeat(7, 1), torch.zeros(7, dtype=torch.long)

    class Memmap:
        def __init__(self, *args):
            pass

        def batches(self, bs, device):
            for i in range(0, 5, bs):
                yield x[i:min(i+bs, 5)], y[i:min(i+bs, 5)]

    # The real code uses channels_last 4D inputs; preserve that path with a flattening model.
    x = x.reshape(7, 3, 1, 1)
    net = torch.nn.Sequential(torch.nn.Flatten(), model)
    monkeypatch.setattr(audit, 'load_model', lambda *args, **kwargs: (net, net, items, cfg))
    monkeypatch.setattr(audit, 'MemmapImages', Memmap)
    monkeypatch.setattr(audit.grads, 'list_loader',
                        lambda *args, **kwargs: [(x[:3], y[:3]), (x[3:6], y[3:6]), (x[6:], y[6:])])
    monkeypatch.setattr(sys, 'argv', ['audit', '--ckpt', str(ck), '--out', str(out),
                                    '--device', 'cpu', '--no-compile', '--batch-size', '2'])
    audit.main()
    torch.testing.assert_close(model.weight, original, rtol=0, atol=0)
    dump = audit.grads.load_dump(out / 'T.pt')
    assert dump['n'] == 7
    assert audit.grads.load_dump(out / 'H.pt')['n'] == 5
    net.zero_grad()
    torch.nn.functional.cross_entropy(net(x.float()/255), y, label_smoothing=0.1).backward()
    torch.testing.assert_close(audit.grads.mean_grad(dump, 0), model.weight.grad, atol=1e-7, rtol=1e-5)
    records = [json.loads(s) for s in (out / 'cases.jsonl').read_text().splitlines()]
    assert any(r['n'] > 0 for r in records)
    assert all(r['restored_delta'] == 0 for r in records)
    assert all(r['predicted']['H'] <= 0 for r in records if r['key'].startswith('H_'))
    log_before = (out / 'cases.jsonl').read_bytes()
    audit.main()
    assert (out / 'cases.jsonl').read_bytes() == log_before
    torch.testing.assert_close(model.weight, original, rtol=0, atol=0)
