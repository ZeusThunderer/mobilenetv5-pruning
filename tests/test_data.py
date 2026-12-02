
import torch

from sparsify.data.loaders import eval_loader, train_loader
from sparsify.data.packed import PackedImageNet
from sparsify.data.seeding import EpochSampler, SeededDataset, seed_step
from sparsify.data.transforms import AugCfg, GpuBatch, eval_transform, train_transform

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_same_key_same_augmentation(packed):
    ds = SeededDataset(PackedImageNet(packed, "train", train_transform(AugCfg(img_size=64))), seed=7)
    a, b = ds[(3, 5)][0], ds[(3, 5)][0]
    assert a.dtype == torch.uint8 and a.shape == (3, 64, 64)
    assert torch.equal(a, b)
    assert not torch.equal(a, ds[(4, 5)][0])  # other epoch → other augmentation


def test_sampler_resume_mid_epoch():
    s = EpochSampler(100, seed=3)
    s.set_position(2, 0)
    full = list(s)
    s.set_position(2, 37)
    assert list(s) == full[37:]
    s.set_position(3, 0)
    assert [i for _, i in s] != [i for _, i in full]
    assert sorted(i for _, i in full) == list(range(100))


def test_gpu_batch_mixup_deterministic_per_step():
    cfg = AugCfg(re_prob=0.5, mixup=0.8, cutmix=1.0)
    gb = GpuBatch(cfg, num_classes=10, device=DEV)
    x = torch.randint(0, 255, (8, 3, 32, 32), dtype=torch.uint8)
    y = torch.randint(0, 10, (8,))
    seed_step(1, 5)
    x1, y1 = gb(x, y)
    seed_step(1, 5)
    x2, y2 = gb(x, y)
    seed_step(1, 6)
    x3, _ = gb(x, y)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert not torch.equal(x1, x3)
    assert y1.shape == (8, 10) and torch.allclose(y1.sum(1), torch.ones(8, device=DEV))
    assert x1.is_contiguous(memory_format=torch.channels_last)


def test_eval_transform(packed):
    ds = PackedImageNet(packed, "val", eval_transform(224, 0.875))
    x, _ = ds[0]
    assert x.dtype == torch.uint8 and x.shape == (3, 224, 224)


def test_training_resolution_changes_train_crops_and_keeps_evaluation_size(packed):
    cfg = AugCfg(img_size=64, train_img_size=48)
    for augment in (True, False):
        training, _ = train_loader(packed, cfg, 2, seed=7, workers=0, augment=augment)
        assert next(iter(training))[0].shape == (2, 3, 48, 48)
    evaluation = eval_loader(packed, "val", cfg.img_size, batch_size=2, workers=0)
    assert next(iter(evaluation))[0].shape == (2, 3, 64, 64)


def test_randaugment_posterize_at_max_magnitude():
    # m10 with PosterizeIncreasing asks for 0 bits; Pillow >= 11 raises unless transforms.py patches it
    from PIL import Image
    from timm.data.auto_augment import rand_augment_transform

    ra = rand_augment_transform("rand-m10-n1-inc1", {})
    ra.ops = [op for op in ra.ops if op.name == "PosterizeIncreasing"]
    ra.ops[0].prob = 1.0
    out = ra(Image.new("RGB", (8, 8), (200, 100, 50)))
    assert out.getpixel((0, 0)) == (128, 0, 0)  # 1 bit kept


def test_packed_read_drops_page_cache(packed, monkeypatch):
    # every sample read is followed by DONTNEED over whole pages covering it (keeps WSL page cache from growing)
    import os

    from sparsify.data import packed as pk

    calls = []
    monkeypatch.setattr(pk.os, "posix_fadvise", lambda fd, off, n, adv: calls.append((off, n, adv)))
    ds = PackedImageNet(packed, "train")
    for i in range(min(5, len(ds))):
        b = ds.read_bytes(i)
        off, n, adv = calls[-1]
        o, length = int(ds.offsets[i]), int(ds.lengths[i])
        assert len(b) == length and adv == os.POSIX_FADV_DONTNEED
        assert off % pk.PAGE == 0 and n % pk.PAGE == 0 and off <= o and o + length <= off + n


def test_memmap_cache_policy_preserves_images_and_labels(tmp_path):
    import numpy as np

    from sparsify.data.memmap import MemmapImages, paths

    img, lab = paths(tmp_path, "x", 8, 1.0)
    np.random.default_rng(0).integers(0, 255, (10, 8, 8, 3), dtype=np.uint8).tofile(img)
    np.save(lab, np.arange(10))
    cold = MemmapImages(tmp_path, "x", 8, 1.0, drop_cache=True)
    cached = MemmapImages(tmp_path, "x", 8, 1.0)
    expected = list(cold.batches(4, device="cpu"))
    for reader in (cold, cached, cached):
        batches = list(reader.batches(4, device="cpu"))
        assert sum(len(y) for _, y in batches) == 10
        for (images, labels), (reference_images, reference_labels) in zip(batches, expected, strict=True):
            assert torch.equal(images, reference_images)
            assert torch.equal(labels, reference_labels)
