"""Compare MobileNetV5 vision-tower weights across Gemma 3n checkpoints without downloading them.

Reads safetensors headers and a few tensors via HTTP range requests and compares them against the
timm `mobilenetv5_300m.gemma3n` weights. Uses ungated unsloth mirrors of the Gemma 3n repos.
"""
import json
import struct
import time
import urllib.error
import urllib.request

import torch

REPOS = [
    "timm/mobilenetv5_300m.gemma3n",
    "unsloth/gemma-3n-E2B",
    "unsloth/gemma-3n-E2B-it",
    "unsloth/gemma-3n-E4B",
    "unsloth/gemma-3n-E4B-it",
]
PROBE = [  # timm-style keys
    "conv_stem.conv.weight",
    "blocks.1.0.pw_exp.conv.weight",
    "blocks.2.21.attn.query.proj.weight",
    "blocks.3.30.layer_scale.gamma",
    "msfa.ffn.pw_proj.conv.weight",
]
DT = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}


def get(url, rng=None, tries=5):
    """Fetch a URL (optionally a byte range). Follows redirects manually so the Range header survives."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # flaky CDN / SSL EOF
            if attempt == tries - 1:
                raise
            print(f"  retry {attempt + 1} for {url.split('/resolve/')[0]}: {type(e).__name__}")
            time.sleep(2 * (attempt + 1))


def header(url):
    n = struct.unpack("<Q", get(url, (0, 7)))[0]
    return json.loads(get(url, (8, 8 + n - 1))), 8 + n


def locate(repo):
    """Map timm-style key -> (url, header entry, data start)."""
    base = f"https://huggingface.co/{repo}/resolve/main/"
    try:
        idx = json.loads(get(base + "model.safetensors.index.json"))["weight_map"]
    except urllib.error.HTTPError:  # single-file repo: no index
        idx = None
    files = sorted(set(idx.values())) if idx else ["model.safetensors"]
    out = {}
    for f in files:
        h, start = header(base + f)
        for k, v in h.items():
            if k == "__metadata__":
                continue
            short = k.split("timm_model.")[-1] if "timm_model." in k else (k if idx is None else None)
            if short in PROBE:
                out[short] = (base + f, v, start)
    n_vision = sum(1 for k in (idx or {}) if "vision_tower" in k)
    return out, n_vision


def load(entry):
    url, v, start = entry
    a, b = v["data_offsets"]
    buf = bytearray(get(url, (start + a, start + b - 1)))
    return torch.frombuffer(buf, dtype=DT[v["dtype"]]).reshape(v["shape"]).float(), v["dtype"]


def main():
    tensors = {}
    for repo in REPOS:
        found, n_vision = locate(repo)
        print(f"{repo}: vision_tower tensors in index={n_vision}, probes found={len(found)}/{len(PROBE)}")
        tensors[repo] = {k: load(e) for k, e in found.items()}
    ref = REPOS[0]
    for repo in REPOS[1:]:
        print(f"\n{repo} vs {ref}")
        for k in PROBE:
            if k not in tensors[repo] or k not in tensors[ref]:
                print(f"  {k}: missing")
                continue
            (x, dx), (y, dy) = tensors[repo][k], tensors[ref][k]
            rel = ((x - y).norm() / y.norm()).item()
            print(f"  {k:40s} {dx}->{dy} rel_diff={rel:.2e} max_abs={(x - y).abs().max().item():.2e}")
    # pairwise among Gemma checkpoints
    print("\npairwise rel diff on", PROBE[2])
    for i, a in enumerate(REPOS):
        for b in REPOS[i + 1:]:
            if PROBE[2] in tensors[a] and PROBE[2] in tensors[b]:
                x, y = tensors[a][PROBE[2]][0], tensors[b][PROBE[2]][0]
                print(f"  {a:32s} {b:32s} {((x - y).norm() / y.norm()).item():.2e}")


if __name__ == "__main__":
    main()
