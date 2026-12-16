"""Measure immediate output damage on the same augmented training crops, without updating weights."""
import argparse
import itertools
from pathlib import Path

import torch
import torch.nn.functional as F
from pruning_lamp import ANCHOR_FILE, START_STEP, load_model, network, training_batches

from sparsify.models.params import prunable
from sparsify.pruning.lamp import LampMask, calibrate, live_count
from sparsify.train.lamp_checkpoint import record


@torch.no_grad()
def main(path, output):
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 5070 Ti":
        raise RuntimeError("The single reserved 5070 Ti must be visible")
    teacher = network(False)
    load_model(teacher, ANCHOR_FILE)
    candidate = network(False)
    candidate.load_state_dict(teacher.state_dict())
    data = [(x.cuda().float().div_(255).contiguous(memory_format=torch.channels_last), y.cuda())
            for x, y in itertools.islice(training_batches(START_STEP, 4), 4)]
    labels = torch.cat([y for _, y in data])

    def forward(net):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([net(x).float() for x, _ in data])

    reference = forward(teacher)
    rows = []
    items = prunable(candidate)
    base = dict(teacher.named_parameters())

    def report(name):
        logits = forward(candidate)
        dead = torch.stack([((base[it.name].flatten(1) != 0).any(1)
                            & ~(it.param.flatten(1) != 0).any(1)).sum() for it in items]).sum()
        row = {"name": name, "live": live_count(items), "lost_rows": int(dead),
               "top1": float((logits.argmax(1) == labels).float().mean()),
               "ce": float(F.cross_entropy(logits, labels)),
               "kl": float(F.kl_div(logits.log_softmax(1), reference.softmax(1), reduction="batchmean"))}
        rows.append(row)
        print(row, flush=True)
        record(output, {"split": "train", "start_step": START_STEP, "n": len(labels), "results": rows})

    report("C429")
    if path is None:
        with torch.enable_grad():
            candidate.requires_grad_(True)
            scales = calibrate(candidate, ((x.cuda().float().div_(255).contiguous(memory_format=torch.channels_last), y.cuda())
                               for bx, by in itertools.islice(training_batches(START_STEP + 4, 4), 4)
                               for x, y in zip(bx.split(8), by.split(8), strict=True)))
            candidate.requires_grad_(False)
        for method in ("fisher", "activation", "magnitude", "fisher_lamp", "activation_lamp"):
            weights = {k: (x if method != "magnitude" else torch.ones_like(x),
                           g if "fisher" in method else torch.ones_like(g)) for k, (x, g) in scales.items()}
            candidate.load_state_dict(teacher.state_dict())
            mask = LampMask(candidate)
            for target in (110_937_611, 103_452_216):
                print(mask.cut(target, scales=weights, normalize="lamp" in method))
                report(method)
        return

    old = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["model"]
    candidate.load_state_dict(old)
    damaged = {it.name: it.param == 0 for it in items}
    target = live_count(items)
    report("trained")
    for group in ("all", "msfa", "classifier", "attn", "conv", "pw", "early", "late"):
        candidate.load_state_dict(teacher.state_dict())
        for it in items:
            if (group in ("all", it.group) or group == "early" and it.name.startswith(("blocks.0.", "blocks.1."))
                    or group == "late" and it.name.startswith(("blocks.2.", "blocks.3."))):
                it.param.masked_fill_(damaged[it.name], 0)
        report("replay_" + group)
    for extra in ((), ("msfa",), ("msfa", "attn", "classifier")):
        candidate.load_state_dict(teacher.state_dict())
        mask = LampMask(candidate, protected=("stem", "dw", *extra))
        print(mask.cut(target))
        report("guarded_exclude_" + "_".join(extra))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.resume, args.output)
