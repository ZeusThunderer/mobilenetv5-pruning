import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def packed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("inet")
    rng = np.random.default_rng(0)
    zp = tmp / "fake.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("LOC_synset_mapping.txt", "n001 a\nn002 b\n")
        rows = ["ImageId,PredictionString"]
        for c, w in enumerate(["n001", "n002"]):
            for i in range(8):
                buf = io.BytesIO()
                Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)).save(buf, "JPEG")
                z.writestr(f"ILSVRC/Data/CLS-LOC/train/{w}/{w}_{i}.JPEG", buf.getvalue())
            vid = f"ILSVRC2012_val_{c:08d}"
            z.writestr(f"ILSVRC/Data/CLS-LOC/val/{vid}.JPEG", buf.getvalue())
            rows.append(f"{vid},{w} 1 2 3 4")
        z.writestr("LOC_val_solution.csv", "\n".join(rows) + "\n")
    out = tmp / "out"
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/pack_imagenet.py"), "--zip", str(zp), "--out", str(out),
                    "--holdout-per-class", "2", "--workers", "1", "--no-expect-full"], check=True,
                   capture_output=True)
    return out
