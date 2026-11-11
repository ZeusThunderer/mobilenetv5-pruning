"""End-to-end test of scripts/pack_imagenet.py + PackedImageNet on a tiny fake Kaggle zip."""
import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sparsify.data.packed import PackedImageNet

ROOT = Path(__file__).resolve().parents[1]
WNIDS = ["n001", "n002", "n003"]


def _jpeg(color, size=(400, 300)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def fake_zip(tmp_path):
    p = tmp_path / "fake.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("LOC_synset_mapping.txt", "".join(f"{w} name {w}\n" for w in WNIDS))
        rows = ["ImageId,PredictionString"]
        for c, w in enumerate(WNIDS):
            for i in range(12):
                z.writestr(f"ILSVRC/Data/CLS-LOC/train/{w}/{w}_{i}.JPEG", _jpeg((80 * c, 0, 0)))
            for i in range(2):
                vid = f"ILSVRC2012_val_{c * 2 + i:08d}"
                z.writestr(f"ILSVRC/Data/CLS-LOC/val/{vid}.JPEG", _jpeg((80 * c, 0, 0), (200, 100)))
                rows.append(f"{vid},{w} 1 2 3 4 {w} 5 6 7 8")
        z.writestr("LOC_val_solution.csv", "\n".join(rows) + "\n")
        z.writestr("ILSVRC/Annotations/CLS-LOC/train/n001/n001_0.xml", "<x/>")  # must be ignored
    return p


def _pack(zip_path, out):
    cmd = [sys.executable, "-I", str(ROOT / "scripts/pack_imagenet.py"), "--zip", str(zip_path), "--out", str(out),
           "--short-side", "64", "--holdout-per-class", "3", "--workers", "2", "--no-expect-full"]
    subprocess.run(cmd, check=True, capture_output=True)


def test_pack_and_read(fake_zip, tmp_path):
    out = tmp_path / "out"
    _pack(fake_zip, out)

    train, hold, val = (PackedImageNet(out, s) for s in ("train", "holdout", "val"))
    assert (len(train), len(hold), len(val)) == (27, 9, 6)
    assert train.classes == WNIDS

    # holdout is disjoint from train, 3 per class
    names = {s: set((out / f"{s}.txt").read_text().split()) for s in ("train", "holdout")}
    assert not names["train"] & names["holdout"]
    assert np.bincount(hold.labels).tolist() == [3, 3, 3]

    # labels match folder / csv; train is downscaled to short side 64; val keeps original bytes
    for ds in (train, hold, val):
        for i in range(len(ds)):
            img, y = ds[i]
            assert img.getpixel((5, 5))[0] == pytest.approx(80 * y, abs=6)
    assert min(train[0][0].size) == 64
    assert val[0][0].size == (200, 100)
    with zipfile.ZipFile(fake_zip) as z:
        assert val.read_bytes(0) == z.read("ILSVRC/Data/CLS-LOC/val/ILSVRC2012_val_00000000.JPEG")


def test_resume_is_idempotent(fake_zip, tmp_path):
    out = tmp_path / "out"
    _pack(fake_zip, out)
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    _pack(fake_zip, out)  # all splits done -> nothing rewritten
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
