"""Probe MobileNetV5-300M: parameter breakdown, Gemma 3n weight loading, FLOPs, throughput, memory.

Usage: python scripts/probe_mnv5.py [--device cuda:0] [--skip-bench]
"""
import argparse
import time
from collections import defaultdict

import timm
import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode


def param_breakdown(model: nn.Module) -> None:
    groups = defaultdict(int)
    for mname, module in model.named_modules():
        for pname, p in module.named_parameters(recurse=False):
            if isinstance(module, nn.Conv2d):
                if module.groups == module.in_channels and module.groups > 1:
                    key = f"conv depthwise {module.kernel_size[0]}x{module.kernel_size[1]}"
                elif module.kernel_size == (1, 1):
                    key = "conv 1x1 (pointwise)"
                else:
                    key = f"conv full {module.kernel_size[0]}x{module.kernel_size[1]}"
                key += " .bias" if pname == "bias" else ""
            elif isinstance(module, nn.Linear):
                key = "linear" + (" .bias" if pname == "bias" else "")
            else:
                key = f"{type(module).__name__}.{pname}"
            if mname.startswith("classifier"):
                key = "classifier " + key
            elif "msfa" in mname:
                key = "msfa " + key
            elif "conv_head" in mname or "norm_head" in mname:
                key = "head " + key
            elif ".attn" in mname or "attn." in mname:
                key = "attn " + key
            groups[key] += p.numel()
    total = sum(groups.values())
    print(f"total params: {total / 1e6:.2f}M")
    for k, v in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {k:45s} {v / 1e6:9.3f}M  {100 * v / total:6.2f}%")


def flops(model: nn.Module, res: int, device) -> float:
    x = torch.randn(1, 3, res, res, device=device)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    return fc.get_total_flops() / 2 / 1e9  # GMACs


def bench_train(model, res, bs, device, steps=6):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    x = torch.randn(bs, 3, res, res, device=device).to(memory_format=torch.channels_last)
    y = torch.randint(0, 1000, (bs,), device=device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for i in range(steps):
        torch.cuda.synchronize(device)
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t)
    dt = sum(times[2:]) / len(times[2:])
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    del opt
    return bs / dt, peak


@torch.no_grad()
def bench_eval(model, res, bs, device, steps=6):
    model.eval()
    x = torch.randn(bs, 3, res, res, device=device).to(memory_format=torch.channels_last)
    times = []
    for _ in range(steps):
        torch.cuda.synchronize(device)
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(x)
        torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t)
    return bs / (sum(times[2:]) / len(times[2:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)

    print("=== encoder (Gemma 3n weights) ===")
    enc = timm.create_model("mobilenetv5_300m.gemma3n", pretrained=True)
    print(enc.pretrained_cfg)
    param_breakdown(enc)

    print("\n=== classifier variant mobilenetv5_300m (num_classes=1000) ===")
    clf = timm.create_model("mobilenetv5_300m", pretrained=False, num_classes=1000)
    param_breakdown(clf)
    res = clf.load_state_dict(enc.state_dict(), strict=False)
    print("missing keys (need training):", res.missing_keys)
    print("unexpected keys (unused enc weights):", len(res.unexpected_keys), res.unexpected_keys[:10])
    del enc

    clf = clf.to(device).to(memory_format=torch.channels_last)
    for r in (224, 256, 384, 768):
        print(f"GMACs @ {r}: {flops(clf, r, device):.1f}")

    if args.skip_bench:
        return
    for r in (224, 256):
        for bs in (32, 64, 128):
            try:
                ips = bench_eval(clf, r, bs, device)
                tps, peak = bench_train(clf, r, bs, device)
                print(f"res {r} bs {bs}: eval {ips:7.0f} img/s | train {tps:6.0f} img/s, peak {peak:.1f} GiB")
            except torch.OutOfMemoryError:
                print(f"res {r} bs {bs}: OOM")
                torch.cuda.empty_cache()
                break


if __name__ == "__main__":
    main()
