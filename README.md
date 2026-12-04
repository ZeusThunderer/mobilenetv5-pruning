# Unstructured pruning of MobileNetV5-300M on ImageNet

ITMO course project, 2026. I fine-tuned the Gemma 3n vision encoder on ImageNet and tested how many
Conv/Linear weights could be set to zero while retaining accuracy. The report compares the accepted
pruning trajectory with the dense reference, measures the error of signed gradient predictions and
shows how much training time went into recovery. The holdout contains 10 images per class, drawn
from the training split and excluded from optimization.

**Материалы для защиты** · [Отчёт (PDF)](submission/report.pdf) · [Презентация (PDF)](submission/slides.pdf) · [Редактируемые слайды (PPTX)](submission/slides.pptx)

The [figures and aggregate measurements](submission/README.md) can be rebuilt without ImageNet, a
checkpoint or a GPU. The same report and slide paths will carry the final results.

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
