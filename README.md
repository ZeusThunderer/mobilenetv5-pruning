# Extreme unstructured pruning of MobileNet on ImageNet

Course project for ITMO "Efficient Deep Learning Models" (Efficient NN), 2026.
Topic (supervisor: V. Goloshchapov): *"Unstructured pruning: zero out as much of MobileNet as possible."*
Reproduce a fine-tuning pipeline, study the generalization effects of different regularizers, build
diagnostics that show what happens inside the network, and carefully push sparsity further.

## Layout

```
src/sparsify/
  data/          ImageNet loading, pre-decoded val cache, fast loaders
  models/        MobileNet loading (pretrained weights), param grouping (BN / bias / depthwise)
  pruning/       gradient collector (EMA), weight masking (HaltWeights), wdw pruners, defroster
  diagnostics/   true utility, wdw-vs-utility, linearity curves, per-layer stats, plots
  train/         training loop with processor hooks, checkpointing, state save/restore
configs/         experiment configs (YAML)
scripts/         entry points: dataset prep, baseline eval, pruning runs
notebooks/       exploration and figures
docs/            research brief, open questions, experiment log
tests/           unit tests (pruner math, masking invariants)
data/            local datasets (gitignored)
runs/            checkpoints, logs, figures (gitignored)
starters/        course materials: lectures, transcripts, slides (gitignored)
```

## Setup

```bash
source scripts/env.sh                         # keep ML caches off the RAM-backed /mnt/wsl mount
uv sync                                       # torch from the CUDA 12.8 index (needed for RTX 50xx)
bash scripts/get_imagenet.sh                  # Kaggle token + joined competition; 166 GB zip, throttled, resumable
uv run python -I scripts/pack_imagenet.py --zip data/downloads/imagenet-object-localization-challenge.zip
uv run python scripts/predecode.py --split holdout
uv run python scripts/check_env.py --model    # sanity check
```

Plan and method: `docs/work-plan.md`, `docs/research-brief.md`.
