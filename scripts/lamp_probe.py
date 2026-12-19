"""Measure immediate output damage on the same augmented training crops, without updating weights."""
import argparse
import itertools
from pathlib import Path

import torch
import torch.nn.functional as F
from pruning_lamp import ANCHOR_FILE, START_STEP, load_model, network, training_batches

from sparsify.models.mnv5 import build_model, bypass_dead_pixel_eval
from sparsify.models.params import prunable
from sparsify.oscache import drop_page_cache
from sparsify.pruning.lamp import LampMask, calibrate, live_count
from sparsify.train.lamp_checkpoint import digest, read, record


@torch.no_grad()
def compare_adam(root, output, start, batches, remove):
    """CPU diagnostic only. Score two edits of the same student on the same training crops."""
    cursor = read(root / "cursor.json")
    path = root / f"resume-{cursor['slot']}.pt"
    # Take a private snapshot before the writer can rotate this slot.
    state = torch.load(path, weights_only=True, map_location="cpu")
    identity = {key: cursor[key] for key in ("experiment", "step", "stage", "offset")}
    if digest(path) != cursor["resume_sha256"] or state["pending"] or state["identity"] != identity:
        raise ValueError("A complete, stable snapshot between fades is required")
    drop_page_cache(path)
    if digest(root / "activation.pt") != cursor["activation_sha256"]:
        raise ValueError("Activation scales differ from the snapshot")
    scales = torch.load(root / "activation.pt", weights_only=True, map_location="cpu")
    with torch.device("meta"):
        model = build_model(pretrained=False, grad_checkpointing=False)
    model.to_empty(device="cpu").to(memory_format=torch.channels_last).eval()
    model.load_state_dict(state["model"])
    target = live_count(prunable(model)) - remove
    moments = {}
    for it in prunable(model):
        v = torch.zeros_like(it.param)
        v[it.param != 0] = state["packed"].pop(it.name)[-1]
        moments[it.name] = v
    del state["packed"]
    data = [(x.float().div_(255).contiguous(memory_format=torch.channels_last), y)
            for x, y in itertools.islice(training_batches(start, 0), batches)]
    labels = torch.cat([y for _, y in data])
    rows = []
    for method in ("reference", "activation_lamp", "activation_adam"):
        model.load_state_dict(state["model"])
        mask = LampMask(model)
        groups = {}
        if method != "reference":
            hybrid = method == "activation_adam"
            groups = mask.cut(target, scales=scales, normalize=not hybrid, moments=moments if hybrid else None)
        with bypass_dead_pixel_eval():
            logits = torch.cat([model(b) for x, _ in data for b in x.split(16)])
        if method == "reference":
            reference = logits.softmax(1)
        rows.append({"method": method, "live": mask.live, "groups": groups,
                     "ce": float(F.cross_entropy(logits, labels)),
                     "top1": float((logits.argmax(1) == labels).float().mean()),
                     "kl": float(F.kl_div(logits.log_softmax(1), reference, reduction="batchmean"))})
    record(output, {"split": "train", "start_step": start, "n": len(labels), "results": rows,
                    "step": cursor["step"], "sha256": cursor["resume_sha256"]})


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--compare-adam", type=Path, metavar="RUN", help="CPU comparison from a fixed mask")
    parser.add_argument("--train-step", type=int, default=1_177_210)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--remove", type=int, default=1_500_000)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.compare_adam:
        if args.batches < 1 or args.remove < 1 or args.train_step < 0:
            parser.error("Use positive batch and removal counts and a nonnegative train step")
        compare_adam(args.compare_adam, args.output, args.train_step, args.batches, args.remove)
    else:
        main(args.resume, args.output)
