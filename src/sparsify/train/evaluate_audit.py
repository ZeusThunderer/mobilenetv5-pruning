"""One-shot comparison on a saved deterministic control endpoint."""

import json
import time
from contextlib import nullcontext
from hashlib import sha256
from itertools import islice

import torch

from ..models.mnv5 import bypass_dead_pixel_eval_for_audit
from .evaluate import DETERMINISTIC_HOLDOUT, evaluate_deterministic_holdout

REQUEST = ".dead-pixel-eval-request.json"
REPORT = "dead-pixel-eval-audit.json"
HOLDOUT_IMAGES = 10_000


def measure(model, batches, *, bypass):
    logits, labels = [], []

    def collect_logits(_model, _args, output):
        logits.append(output.detach())

    def observed_batches():
        for images, target in batches:
            labels.append(target.detach())
            yield images, target

    capture = model.register_forward_hook(collect_logits)
    scope = bypass_dead_pixel_eval_for_audit() if bypass else nullcontext({"bypassed": 0})
    try:
        with scope as counts:
            started = time.monotonic()
            metrics = evaluate_deterministic_holdout(model, observed_batches())
            seconds = time.monotonic() - started
    finally:
        capture.remove()

    def digest(batches):
        value = torch.cat(batches).contiguous().view(torch.uint8).cpu().numpy()
        return sha256(value).hexdigest()

    return {"seconds": seconds, "metrics": metrics, "logits_dtype": str(logits[0].dtype),
            "logits_shape": [sum(len(batch) for batch in logits), *logits[0].shape[1:]],
            "batch_sizes": [len(batch) for batch in labels], "logits_sha256": digest(logits),
            "labels_sha256": digest(labels), **counts}


def exact_match(original, alternate):
    fields = ("metrics", "logits_dtype", "logits_shape", "batch_sizes", "logits_sha256", "labels_sha256")
    return all(original[key] == alternate[key] for key in fields) and alternate["bypassed"] > 0


def compare(model, batches, authoritative):
    original = measure(model, batches(), bypass=False)
    result = {"original": original, "same_as_terminal": original["metrics"] == authoritative}
    if (not result["same_as_terminal"] or original["metrics"]["n"] != HOLDOUT_IMAGES
            or original["logits_dtype"] != "torch.bfloat16"):
        return {**result, "status": "baseline_mismatch"}

    alternate = measure(model, batches(), bypass=True)
    result["alternate"] = alternate
    if not exact_match(original, alternate):
        return {**result, "status": "alternate_mismatch"}

    warmed = [measure(model, islice(batches(), 4), bypass=bypass) for bypass in (False, True, True, False)]
    consistent = all(exact_match(warmed[0], row) for row in warmed[1:3]) and exact_match(warmed[3], warmed[1])
    return {**result, "status": "exact" if consistent else "repeated_sample_mismatch", "warmed_prefix": warmed}


def run_requested_audit(run_dir, model, batches, *, parent, step):
    request_path = run_dir / REQUEST
    report_path = run_dir / REPORT
    try:
        if not request_path.is_file() or report_path.exists():
            return
        identity = {"run": run_dir.name, "parent": str(parent), "step": step}
        if json.loads(request_path.read_bytes()) != identity:
            return
        rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_bytes().splitlines()]
        matching = [row for row in rows if row.get("step") == step and row.get("kind") == "holdout"
                    and row.get("evaluator") == DETERMINISTIC_HOLDOUT]
        if len(matching) != 1 or any(row.get("kind") == "safety_stop" for row in rows):
            return
        authoritative = {key: matching[0][key] for key in ("top1", "top5", "loss")}
        authoritative["n"] = HOLDOUT_IMAGES
        with report_path.open("x") as stream:
            json.dump({**identity, "status": "running"}, stream)
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Could not initialize the optional evaluation audit: {error}", flush=True)
        return

    try:
        result = compare(model, batches, authoritative)
    except Exception as error:  # noqa: BLE001
        # Preserve evidence of any failed shadow pass without failing the completed training.
        result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    try:
        temporary = report_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({**identity, **result}, indent=2) + "\n")
        temporary.replace(report_path)
    except OSError as error:
        print(f"Could not publish the optional evaluation audit: {error}", flush=True)
