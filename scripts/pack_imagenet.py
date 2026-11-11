"""Pack ImageNet straight from the Kaggle zip into a few large files (no 155 GB extraction).

Output in --out (default data/imagenet):
    synsets.txt                     wnid + description, line i = class i (sorted wnids = torchvision/timm order)
    {train,holdout,val}.bin         concatenated JPEG bytes
    {train,holdout,val}.npz         offsets (int64), lengths (int32), labels (int16)
    {train,holdout,val}.txt         source file name per sample (same order)
    meta.json                       parameters + counts

- holdout = N images per class taken out of train (seeded). It is never in train.bin.
- train/holdout are downscaled so the short side is <= --short-side and re-encoded at --quality
  (only downscaling; small images are re-encoded at their size). val keeps the ORIGINAL bytes, so the
  final test is on canonical ImageNet JPEGs.
- Resumable: progress is committed every chunk; re-run the same command to continue.
- Gentle on the disk: --workers controls CPU and read rate; runs at nice 19.

Run with `python -I` (the zip is untrusted input):
    uv run python -I scripts/pack_imagenet.py --zip data/downloads/imagenet-object-localization-challenge.zip
"""
import argparse
import csv
import io
import json
import os
import random
import struct
import sys
import time
import zipfile
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

TRAIN_PREFIX = "ILSVRC/Data/CLS-LOC/train/"
VAL_PREFIX = "ILSVRC/Data/CLS-LOC/val/"
CHUNK = 5000

_fd = None  # per-worker raw file descriptor (workers never parse the 2M-entry zip directory)
_cfg = None


def _init(zip_path, short_side, quality):
    global _fd, _cfg
    os.nice(19)
    _fd = os.open(zip_path, os.O_RDONLY)
    _cfg = (short_side, quality)


def _read_member(header_offset, compress_size, compress_type):
    head = os.pread(_fd, 30, header_offset)
    assert head[:4] == b"PK\x03\x04", "bad local header"
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    raw = os.pread(_fd, compress_size, header_offset + 30 + name_len + extra_len)
    if compress_type == zipfile.ZIP_STORED:
        return raw
    if compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw, -15)
    raise ValueError(f"unsupported compression {compress_type}")


def _work(job):
    loc, recode = job
    data = _read_member(*loc)
    if not recode:
        return data
    short_side, quality = _cfg
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (short_side, short_side))  # libjpeg DCT-domain downscale: much faster decode
    img = img.convert("RGB")
    w, h = img.size
    s = short_side / min(w, h)
    if s < 1:
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def list_samples(zf: zipfile.ZipFile, holdout_per_class: int, seed: int):
    names = zf.namelist()
    synsets = zf.read("LOC_synset_mapping.txt").decode().splitlines()
    wnids = [line.split()[0] for line in synsets if line.strip()]
    assert wnids == sorted(wnids), "synset mapping not sorted"
    cls = {w: i for i, w in enumerate(wnids)}

    per_class: dict[str, list[str]] = {w: [] for w in wnids}
    for n in names:
        if n.startswith(TRAIN_PREFIX) and n.endswith(".JPEG"):
            per_class[n[len(TRAIN_PREFIX):].split("/")[0]].append(n)
    rng = random.Random(seed)
    train, holdout = [], []
    for w in wnids:
        files = sorted(per_class[w])
        hold = set(rng.sample(files, min(holdout_per_class, len(files))))
        holdout += [(f, cls[w]) for f in files if f in hold]
        train += [(f, cls[w]) for f in files if f not in hold]

    val_labels = {}
    with zf.open("LOC_val_solution.csv") as f:
        for r in csv.DictReader(io.TextIOWrapper(f)):
            val_labels[r["ImageId"]] = cls[r["PredictionString"].split()[0]]
    present = {n for n in names if n.startswith(VAL_PREFIX) and n.endswith(".JPEG")}
    val = [(f"{VAL_PREFIX}{k}.JPEG", v) for k, v in sorted(val_labels.items()) if f"{VAL_PREFIX}{k}.JPEG" in present]
    splits = {"train": train, "holdout": holdout, "val": val}
    wanted = {name for samples in splits.values() for name, _ in samples}
    locs = {i.filename: (i.header_offset, i.compress_size, i.compress_type)
            for i in zf.infolist() if i.filename in wanted}
    return synsets, splits, locs


def pack_split(split, samples, locs, out: Path, pool, recode: bool):
    bin_path, idx_path = out / f"{split}.bin", out / f"{split}.npz"
    if idx_path.exists():
        print(f"{split}: done already ({idx_path})")
        return
    part = out / f"{split}.partial.npz"
    n = len(samples)
    offsets = np.zeros(n, np.int64)
    lengths = np.zeros(n, np.int32)
    labels = np.array([lab for _, lab in samples], np.int16)
    start = 0
    if part.exists():
        p = np.load(part)
        start = int(p["done"])
        offsets[:start], lengths[:start] = p["offsets"][:start], p["lengths"][:start]
    end_off = int(offsets[start - 1] + lengths[start - 1]) if start else 0
    (out / f"{split}.txt").write_text("\n".join(name.split("/")[-1] for name, _ in samples) + "\n")

    t0, done0 = time.time(), start
    with open(bin_path, "ab" if start else "wb") as fb:
        fb.truncate(end_off)  # drop bytes written after the last commit
        fb.seek(end_off)
        for c0 in range(start, n, CHUNK):
            jobs = [(locs[name], recode) for name, _ in samples[c0:c0 + CHUNK]]
            for i, blob in enumerate(pool.imap(_work, jobs, chunksize=16), start=c0):
                offsets[i], lengths[i] = fb.tell(), len(blob)
                fb.write(blob)
            fb.flush()
            os.fsync(fb.fileno())
            done = min(c0 + CHUNK, n)
            np.savez(part, offsets=offsets, lengths=lengths, done=done)
            rate = (done - done0) / (time.time() - t0)
            print(f"{split}: {done}/{n}  {rate:.0f} img/s  {fb.tell() / 2**30:.1f} GiB  "
                  f"eta {(n - done) / max(rate, 1e-9) / 60:.0f} min", flush=True)
    np.savez(idx_path, offsets=offsets, lengths=lengths, labels=labels)
    part.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/imagenet"))
    ap.add_argument("--short-side", type=int, default=288)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--holdout-per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--splits", default="holdout,val,train")
    ap.add_argument("--expect-full", action=argparse.BooleanOptionalAction, default=True,
                    help="fail unless counts match ILSVRC2012 (disable for tests)")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    # Fork workers first, while this process is still small: the zip directory (2M entries, >1 GB of
    # Python objects) is parsed only here, and workers read members by raw offset.
    with Pool(a.workers, initializer=_init, initargs=(str(a.zip), a.short_side, a.quality)) as pool:
        with zipfile.ZipFile(a.zip) as zf:
            synsets, splits, locs = list_samples(zf, a.holdout_per_class, a.seed)
        counts = {k: len(v) for k, v in splits.items()}
        print("samples:", counts, flush=True)
        if a.expect_full and (len(synsets) != 1000 or counts["train"] + counts["holdout"] != 1_281_167
                              or counts["val"] != 50_000):
            print("FAIL: counts differ from ILSVRC2012", file=sys.stderr)
            return 1
        (a.out / "synsets.txt").write_text("\n".join(synsets) + "\n")
        for split in a.splits.split(","):
            pack_split(split, splits[split], locs, a.out, pool, recode=split != "val")

    meta = {"short_side": a.short_side, "quality": a.quality, "holdout_per_class": a.holdout_per_class,
            "seed": a.seed, "counts": counts, "val": "original bytes", "source": a.zip.name}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("OK", meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
