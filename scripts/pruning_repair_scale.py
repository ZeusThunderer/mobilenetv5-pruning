"""Choose a saved mask-repair amplitude on an independent augmented training sample."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from pruning_saved_mask_repair import write_plan

from sparsify.data.packed import PackedImageNet
from sparsify.data.transforms import AugCfg
from sparsify.diagnostics.grads import list_loader, shuffled_subset
from sparsify.models.mnv5 import build_model
from sparsify.pruning.saved_mask_repair import (
    RESTORE_SCALE_PROBES,
    checkpoint_config,
    digest_file,
    load_plan,
    select_restore_scale,
)
from sparsify.train.evaluate import autotune_headroom


@torch.inference_mode()
def measure(plan, *, device, seed):
    candidate, parent = (Path(plan[key]["path"]) for key in ("candidate", "parent"))
    cfg = json.loads(checkpoint_config(candidate).read_text())
    aug = AugCfg(**cfg["aug"])
    model = build_model(pretrained=False, grad_checkpointing=False)
    weights = torch.load(candidate / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(weights)
    del weights
    model = model.to(device, memory_format=torch.channels_last).eval()
    source = torch.load(parent / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    parameters = dict(model.named_parameters())
    edits = []
    for name, flat in plan["picks"].items():
        weight = parameters[name]
        indices = torch.unravel_index(flat, weight.shape)
        coordinates = tuple(index.to(device) for index in indices)
        values = source[name][indices].to(device)
        edits.append((weight, coordinates, values))
    del source

    root = Path(cfg["data"]["root"])
    labels = PackedImageNet(root, "train").labels
    original = set(shuffled_subset(labels, plan["images"] // 1000, plan["gradient"]["subset_seed"]))
    per_class = {}
    indices = []
    for index in shuffled_subset(labels, 12, seed):
        label = int(labels[index])
        if index not in original and per_class.get(label, 0) < 4:
            per_class[label] = per_class.get(label, 0) + 1
            indices.append(index)
    loader = list_loader(root, indices, aug, seed, batch_size=125, workers=4)
    autotune_headroom(3., device)
    fwd = torch.compile(model)
    counts = [0, 0]
    scores = torch.zeros(2, len(RESTORE_SCALE_PROBES), 2, dtype=torch.float64, device=device)
    for index, (images, labels) in enumerate(loader):
        panel = index // 16
        counts[panel] += labels.numel()
        images = images.to(device).float().div_(255).contiguous(memory_format=torch.channels_last)
        labels = labels.to(device)
        for column, scale in enumerate(RESTORE_SCALE_PROBES):
            for weight, coordinates, values in edits:
                weight[coordinates] = values * scale
            with torch.autocast(images.device.type, dtype=torch.bfloat16):
                logits = fwd(images)
            scores[panel, column, 0] += F.cross_entropy(logits.float(), labels, reduction="sum")
            scores[panel, column, 1] += (logits.argmax(dim=1) == labels).sum()
    if counts != [2000, 2000]:
        raise ValueError("The scale comparison did not cover both independent training panels")
    return [[{"scale": scale, "loss": loss / count, "top1": correct / count}
             for scale, (loss, correct) in zip(RESTORE_SCALE_PROBES, panel, strict=True)]
            for count, panel in zip(counts, scores.tolist(), strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.monotonic()
    digest = digest_file(args.plan)
    plan = load_plan(args.plan, digest)
    seed = plan["gradient"]["subset_seed"] + 19
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    panels = measure(plan, device=args.device, seed=seed)
    scale = select_restore_scale(panels)
    calibration = {"split": "train", "seed": seed, "images": 4000, "panels": panels, "original_plan_sha256": digest,
                   "elapsed_seconds": time.monotonic() - started}
    if scale is not None:
        write_plan(args.output, {**plan, "restoration_scale": scale, "scale_calibration": calibration})
    print(json.dumps({"restoration_scale": scale, "calibration": calibration}), flush=True)


if __name__ == "__main__":
    main()
