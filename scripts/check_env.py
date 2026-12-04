"""Environment sanity check. Run: `source scripts/env.sh && uv run python scripts/check_env.py [--model]`."""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_VARS = ["UV_CACHE_DIR", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME", "TRITON_CACHE_DIR",
              "TORCHINDUCTOR_CACHE_DIR"]


def status(ok: bool, msg: str) -> None:
    print(f"[{'ok' if ok else '!!'}] {msg}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true", help="also load MobileNetV5-300M and run a forward pass")
    a = ap.parse_args()

    import timm
    import torch
    import torchvision

    print(f"torch {torch.__version__} | torchvision {torchvision.__version__} | timm {timm.__version__}")
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        cc = torch.cuda.get_device_capability(i)
        print(f"     cuda:{i} {torch.cuda.get_device_name(i)} sm_{cc[0]}{cc[1]} "
              f"free {free / 2**30:.1f}/{total / 2**30:.1f} GiB")
    status(torch.cuda.is_available() and "5070" in torch.cuda.get_device_name(0),
           "cuda:0 is the RTX 5070 Ti (main training GPU)")

    bad = [v for v in CACHE_VARS if not os.environ.get(v) or os.environ[v].startswith("/mnt/wsl")]
    status(not bad, "ML caches on disk" + (f" — run `source scripts/env.sh` ({', '.join(bad)})" if bad else ""))

    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    tot, avail = (int(mem[k].split()[0]) / 2**20 for k in ("MemTotal", "MemAvailable"))
    status(tot >= 15, f"RAM {avail:.1f}/{tot:.1f} GiB available (WSL `memory=` in .wslconfig; want >= 16)")
    if shutil.disk_usage("/").total > 900 * 2**30 and shutil.which("powershell.exe"):
        # WSL root = sparse vhdx on C: — `df` shows its virtual size; ask Windows for the real free space
        out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", "[int]((Get-Volume C).SizeRemaining/1GB)"],
                             check=False, capture_output=True, text=True, timeout=30).stdout
        disk = int("".join(ch for ch in out if ch.isdigit()) or 0)
        where = "host C: (holds the WSL vhdx)"
    else:
        disk, where = shutil.disk_usage(ROOT / "data").free / 2**30, "data/"
    status(disk > 50, f"disk free on {where}: {disk:.0f} GiB (checkpoints are ~5 GB each)")

    inet = ROOT / "data/imagenet"
    has = {s: (inet / f"{s}.npz").exists() for s in ("train", "holdout", "val")}
    status(all(has.values()), f"packed ImageNet at {inet} {has} — else get_imagenet.sh + pack_imagenet.py")
    kaggle = any(Path(p).expanduser().exists() for p in ("~/.kaggle/kaggle.json", "~/.kaggle/access_token"))
    status(kaggle or all(has.values()), f"Kaggle credentials present: {kaggle}")

    if a.model:
        enc = timm.create_model("mobilenetv5_300m.gemma3n", pretrained=True)  # encoder only
        m = timm.create_model("mobilenetv5_300m", pretrained=False, num_classes=1000)
        res = m.load_state_dict(enc.state_dict(), strict=False)
        status(sorted(res.missing_keys) == ["classifier.bias", "classifier.weight"] and not res.unexpected_keys,
               f"Gemma 3n encoder weights load; missing={res.missing_keys}")
        m = m.cuda().eval().to(memory_format=torch.channels_last)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(torch.randn(2, 3, 224, 224, device="cuda").to(memory_format=torch.channels_last))
        n = sum(p.numel() for p in m.parameters())
        status(tuple(y.shape) == (2, 1000), f"MobileNetV5-300M forward OK, {n / 1e6:.1f}M params")


if __name__ == "__main__":
    main()
