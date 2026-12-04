# Unstructured pruning of MobileNetV5-300M on ImageNet

ITMO course project, 2026. I fine-tuned the Gemma 3n vision encoder on ImageNet and tested how many
Conv/Linear weights could be set to zero while retaining accuracy. The report compares the accepted
pruning trajectory with the dense reference, measures the error of signed gradient predictions and
shows how much training time went into recovery. The holdout contains 10 images per class, drawn
from the training split and excluded from optimization.

**Материалы для защиты** · [Отчёт (PDF)](submission/report.pdf) · [Презентация (PDF)](submission/slides.pdf) · [Редактируемые слайды (PPTX)](submission/slides.pptx)

The [figures and aggregate measurements](submission/README.md) can be rebuilt without ImageNet, a
checkpoint or a GPU. The same report and slide paths will carry the final results.

## December 4 measurement

| Model | Nonzero Conv/Linear weights | Compression | Holdout top-1 |
|---|---:|---:|---:|
| Fine-tuned dense reference | 295,889,472 | 1.00× | 84.30% |
| Accepted cycle 384 | 121,939,395 | 2.43× | 83.59% |

Compression is the ratio of dense to remaining nonzero weights. Both accuracies use the same
10,000 images. The [per-cycle table](submission/data/trajectory.csv) records the source counts.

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
submission/      report, slides, four figures, their data and editable sources
tests/           pruning, training, recovery and controller regression tests
data/            local datasets (gitignored)
runs/            local checkpoints and training logs (gitignored)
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

Training expects the packed local ImageNet files and access to the base model. The two GPUs used for
the experiments were an RTX 5070 Ti for the main run and an RTX 2070 for selected diagnostics.

To initialize the classifier and start the dense fine-tune after data preparation, run

```bash
source scripts/env.sh
uv run python scripts/linear_probe.py --per-class 300 --crops 0.95 --save-head
uv run python scripts/train.py --config configs/finetune.yaml
```

[finetune_weak.yaml](configs/finetune_weak.yaml) and [finetune_long.yaml](configs/finetune_long.yaml)
document the subsequent dense stages. For a single moving-mask experiment from a trained
checkpoint, pass its directory to `scripts/train.py --config configs/prune_moving.yaml --init CHECKPOINT`.
The bounded campaign controller and its same-parent comparisons are in
[pruning_bounded.py](scripts/pruning_bounded.py) and [pruning_sustained.py](scripts/pruning_sustained.py).
