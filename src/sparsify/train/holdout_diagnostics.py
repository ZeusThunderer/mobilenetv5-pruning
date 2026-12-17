"""Prediction changes from existing deterministic holdout forwards only."""
from pathlib import Path

import numpy as np
import torch


class ScoreChanges:
    def __init__(self):
        self.batches = []

    def __call__(self, logits, targets, top5):
        scores = logits.float()
        prediction = top5[:, 0]
        competitor = torch.where(prediction == targets, top5[:, 1], prediction)
        margin = scores.gather(1, targets[:, None]) - scores.gather(1, competitor[:, None])
        self.batches.append((targets, prediction, margin[:, 0]))

    def consume(self, result, root, source):
        data = {k: torch.cat(parts).cpu().numpy() for k, parts in
                zip(("labels", "prediction", "margin"), zip(*self.batches, strict=True), strict=True)}
        data["ce"] = result.pop("ce").cpu().numpy()
        result.pop("losses")
        correct = data["prediction"] == data["labels"]
        stats = {"mean_margin": float(data["margin"].mean()), "correct": int(correct.sum()),
                 "reference_step": None}
        path = self.path(root, source)
        if path.exists():
            with np.load(path, allow_pickle=False) as ref:
                if (str(ref["sha"]) == source["model_sha256"] and int(ref["step"]) == source["step"]
                        and np.array_equal(data["labels"], ref["labels"])):
                    was = ref["prediction"] == data["labels"]
                    delta = data["ce"].astype(np.float64) - ref["ce"]
                    stats.update(reference_step=source["step"], flips=int((ref["prediction"] != data["prediction"]).sum()),
                                 lost=int((was & ~correct).sum()), gained=int((~was & correct).sum()),
                                 delta_margin=float((data["margin"] - ref["margin"]).mean()),
                                 mean_delta_ce=float(delta.mean()), ce_increases=int((delta > 0).sum()),
                                 delta_ce_new_errors=float(delta[was & ~correct].sum() / len(delta)),
                                 delta_ce_still_correct=float(delta[was & correct].sum() / len(delta)))
        result["changes"] = stats
        return data

    @staticmethod
    def path(root, source):
        return root / ("scores_" + Path(source["checkpoint"]).name + ".npz")

    @classmethod
    def save(cls, root, source, data):
        path = cls.path(root, source)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez(stream, sha=source["model_sha256"], step=source["step"], **data)
        tmp.replace(path)
