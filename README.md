# Unstructured pruning of MobileNetV5-300M on ImageNet

**Закиров Тимур · ITMO · December 18, 2026**

I fine-tuned the Gemma 3n vision encoder and an ImageNet classification head, then tracked the quality
cost of removing individual Conv and Linear weights. The selected model retains **97,777,216 of
295,889,472 positions (3.026×, 66.95% zeros)**. Its last top-1 on the tuning holdout is **81.57%**.
The 20× target was missed. The experiment measures parameter counts. A dense checkpoint still stores
zeros and no inference speedup was measured.

[Отчёт, 43 страницы](submission/report.pdf) · [Презентация, PDF](submission/slides.pdf) ·
[Редактируемые слайды с заметками, PPTX](submission/slides.pptx) ·
[Интерактивные графики, скачать HTML](submission/explorer.html) · [Вопросы к защите](submission/questions.pdf)

## Measured trade-off

| Endpoint | Nonzero weights | Ratio | Last top-1 | Change from dense |
|---|---:|---:|---:|---:|
| Dense at step 150,000 | 295,873,603 | 1.000× | 84.30% | — |
| C400 | 116,035,065 | 2.550× | 83.62% | −0.68 pp |
| C429 | 112,536,713 | 2.629× | 83.50% | −0.80 pp |
| C450 | 103,452,216 | 2.860× | 82.31% | −1.99 pp |
| Selected at step 1,503,500 | 97,777,216 | 3.026× | 81.57% | −2.73 pp |

![Accepted holdout trajectory](submission/figures/defense/accuracy.png)

Each endpoint uses the same 10,000-image tuning split held out from training. The dense measurement
predates the deterministic evaluator introduced at C395. Late acceptance required top-1 ≥ 81.30% and
plain CE ≤ 0.720 in each of three measurements 250 steps apart. The selected window was 81.63%,
81.70%, 81.57%, with maximum CE 0.719120. A 3.033× candidate missed the CE limit. The last fixed-mask
refresh at step 1,521,000 had lower mean CE but lower minimum accuracy at equal density. The original
strict pilot remains separate. These are holdout measurements. The official ImageNet validation split
is reserved for the single frozen-model evaluation.

## Reproduce the analysis

The [aggregate tables, editable sources and build instructions](submission/README.md) work without
ImageNet, a checkpoint or GPU. Download the HTML file and open it locally to inspect cycles, the
effect of CE thresholds on complete windows and 218 projections. The
[experiment log](docs/experiment-log.md) covers training from November through the final stop.
The signed pipeline ran through C450. The later
[hybrid worker](scripts/pruning_hybrid.py) and [decision rules](src/sparsify/train/ce_recovery.py)
continued from C450. The separate teacher experiment did not supply the selected checkpoint.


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
submission/      defense documents, 30 charts, offline explorer and aggregate tables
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
