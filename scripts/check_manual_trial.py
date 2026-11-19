"""Read-only preflight or paired results for the manual 164000 trial. Run from the repo root."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from pruning_pilot import check_recovery, complete_checkpoint, holdout

from sparsify.train.config import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=int,
        choices=(166000, 167000),
        help="compare completed endpoints at this step",
    )
    args = parser.parse_args()
    cut, control = [
        load(f"configs/manual_{name}_164k.yaml") for name in ("cut", "control")
    ]
    if args.results:
        runs = [Path(c.run) for c in (cut, control)]
        a, b = map(holdout, runs)
        for step in range(args.results - 500, args.results + 1, 250):
            print(
                f"{step}: CE {a[step]['loss'] - b[step]['loss']:+.6f}, "
                f"top-1 {100 * (a[step]['top1'] - b[step]['top1']):+.2f} pp"
            )
        print("Accepted checkpoints:", *check_recovery(*runs, args.results))
        return

    drive = Path("/mnt/d")
    if not drive.is_mount() or shutil.disk_usage(drive).free < 24 * 2**30:
        raise SystemExit("Mount D: and reserve 24 GiB for checkpoints before launch.")
    source = complete_checkpoint(Path("runs/scale03_recovery_cut"), 164000)
    for cfg in (cut, control):
        if Path(cfg.init.ckpt).resolve() != source.resolve():
            raise SystemExit(
                "Source checkpoint differs from the measured 164000 model."
            )
        print("Output:", cfg.run, "(existing)" if Path(cfg.run).exists() else "(new)")
    meta = json.loads(
        Path(
            "/mnt/d/efficient-nn-runs/20261119/campaign03_probe/cycle_01/grads/fresh.json"
        ).read_text()
    )
    if (
        Path(meta["ckpt"]).resolve() != source.resolve()
        or meta["n"] != 400000
        or meta["smoothing"] != 0.1
    ):
        raise SystemExit("Gradient provenance mismatch.")
    with Path(cut.init.selection).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "4df961e721e3d44318405480b3329edb615acda304e3b7551d2b55f64f25790d":
        raise SystemExit(
            "Selection differs from the measured 2,525,156-weight artifact."
        )
    root = Path(cut.data.root)
    for filename in (
        "train.bin",
        "train.npz",
        "holdout_224_c100.u8",
        "holdout_224_c100.labels.npy",
        "train10pc_224_c100.u8",
        "train10pc_224_c100.labels.npy",
    ):
        if not (root / filename).is_file():
            raise SystemExit(f"Missing data: {root / filename}")
    print(
        "Source, selection checksum, gradient record, data paths and checkpoint space verified."
    )


if __name__ == "__main__":
    main()
