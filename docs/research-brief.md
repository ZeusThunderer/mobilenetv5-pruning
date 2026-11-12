# Research brief: extreme unstructured pruning of MobileNet / ImageNet

Compiled 2026-11-08 from: project description, notes on lectures 2025 (L13 + seminar 14) and 2026 (L11 + L12),
transcripts, slides (`ITMO - Advanced pruning.pdf`, `Pruning 10.26.pdf`), seminar notebooks.

> **2026-11-09:** the supervisor's answers (`work-plan.md` §1) take precedence over this brief. Dropped:
> pruning without retraining, wdw-vs-magnitude/|grad| scatter, distillation, equal-compute comparisons.
> Added: stratified true utility and outlier analysis, ± linearity re-measured regularly, pruning every K steps,
> post-defrost protection, defrost ratio 0.5 → 0.75 → 0.9. Model is MobileNetV5-300M, not V3 (§4).

## 1. Task

> «Не структурный прунинг — занулить по максимуму Mobilenet 5». Analyze how far well-known top networks
> can be pruned unstructured. Reproduce the fine-tuning pipeline, analyze the generalization effects of
> different regularizers, build diagnostics showing what happens to the network, and carefully prune
> further. A lot of research work; "SOTA results are possible". Optional collaboration with the
> sparse-matrix kernels project.

Deliverable (implied): max sparsity of MobileNet on ImageNet at (near-)baseline top-1, plus the
analysis/diagnostics explaining it. Success criterion, model variant, allowed budget → **open questions**
(see `starters/supervisor-questions.md`).

**Model ambiguity.** "Mobilenet 5" could mean:
- **MobileNetV3-Large** (~5.4M params) — the lecturer's own experiments: slide "MobileNetV3 on ImageNet",
  baseline val acc 74.96% / val loss 1.04 (matches V3-Large), transcript: "here 5 million — some elder MobileNet".
  Most likely.
- MobileNetV4 (timm has ImageNet checkpoints) or MobileNetV5 (Gemma 3n vision encoder, 300M, no ImageNet
  classifier). Less likely.

## 2. Method from the lectures (what the supervisor expects to see)

Core: **wdw = w · dLoss/dw** (first-order Taylor term), **signed**.
- wdw > 0 → removing the weight is expected to *reduce* loss. Prune positive first; negatives only with a
  much smaller budget (seminar: +1e-5 / −1e-7 per epoch).
- Cut by **sum of wdw**, not by count/percent. 4 weights @1e-2 ≈ 40 @1e-3 ≈ 400 @1e-4.
- **Linearity boundary** ≈ 1e-3 total wdw per step (for that net/state); re-measure periodically.
- Below ~1e-7 wdw is fp discretization noise (fp16 grid visible already at 1e-5..1e-7) → don't trust.
- Magnitude: small weight ⇒ small utility, but large weight means nothing. Gradient alone: no correlation.
- **Layers are not equal**: per-layer gradient medians differ by orders → never uniform per-layer sparsity.
  wdw criterion handles this automatically (global threshold over all tensors).
- **Don't prune normalization weights** (LayerNorm/BN gamma = 0 kills a whole channel). For MobileNet: BN.
  Biases: careful (seminar bug: zero-init biases got frozen by the mask → init them to 1e-10).
- New 2026 trick: if bias grads > weight grads in a layer, put biases into a separate param group with
  β1 = 0.99 ("a couple of percent").
- **Pruning = regularization.** Total regularization budget: when pruning is on, reduce dropout / wd
  (e.g. ×0.5). Strength order (Shakespeare exp.): dropout > pruning > weight decay. Pruning strength
  accumulates with sparsity → hyperparameters must change during the run.
- **Gradients**: smoothed — EMA collector (`g ← (1−β)g + β·grad`, `β = max(1/steps, β)`), or Adam's 1st
  moment. Adam default 0.9 is "too little smoothing". Halving batch → β 0.9 → 0.95. First measure on your
  dataset which subset size gives stable wdw **sign** (grokking: 1 of 10 batches → 82% sign agreement).
  For ImageNet a full-dataset gradient is feasible (~hours).
- train-wdw ↔ val-wdw correlate well down to ~1e-6 → can prune on train gradients.
- **Masking (HaltWeights)**: save zero-mask before optimizer step, re-zero after. Mask approach > threshold
  approach (controls the wdw sum; stable under gradient spikes).
- **Defrost (unfreeze) is mandatory**: after a while ~half of frozen weights get negative wdw (bringing
  them back helps). Criterion: expected wdw gain after one optimizer step (reproduce Adam's update using
  2nd moment), not raw gradient (RigL logic fits SGD only). Replenish rate: first remove 2× what you restore,
  later remove 10 / restore 9 (L13-2025 transcript).
  Don't defrost in the same tick as pruning, or restore with tiny non-zero value.
- Without defrost: "compute wasted" — net only degrades. With defrost: ×125, loss decreases monotonically.
- Pruning **without retraining** (only toggling weights on/off): MobileNetV3 ×3 with loss *better*,
  honest +0.05% acc (lecturer's 0.5% was mostly adaptation to re-compressed JPEGs).
- Channel-level wdw spread is only ~1 order (weights: 10+ orders) → structured pruning can't reach ×100.
- Start pruning only after the network is "settled" (grokking: after grokking; for us: from a converged
  pretrained checkpoint, after optimizer warm-up with lr=0 and resetting Adam `step`).
- Hyperparameters at start and end of pruning can't be the same. Pruner hooks: `on_before_epoch_close`
  so metrics are measured after pruning.

Reference implementation: `starters/slides-and-notebooks/ITMOSeminar.ipynb` (`GradientsCollector`,
`HaltWeights`, `resolve_modifiers`, `DumbUnstructuredPruner` with log-space binary search of threshold,
warm-start threshold, per-tensor candidate cap, processor-hook train loop, `State` namespace).
2026 agent-built version (`train.py`, ~1000 lines) — **not in materials, repo link was in lecture chat**.
Gradient collector repo: https://gitverse.ru/kraidiky/in_sight

Results on grokking toy: dumb pruner ×16 in 2 h; careful (max_count, defrost) ×76; all tricks ×130.
GPT-2 10M / Shakespeare: ×116 (99.14% zeros) at baseline ppl.

## 3. Diagnostics toolkit (explicitly requested: «обложиться инструментами диагностики»)

All of these are from the lectures — expected to be reproduced on MobileNet:
1. **True utility** of sampled weights: Δval-loss when zeroing one weight (lecturer: 5219 weights, ~1 min
   each on a cheap GPU, ~1 day). Per-sample loss deltas sorted (symmetric helpful/harmful picture).
2. **wdw vs true utility** scatter, by magnitude cohorts (1e-2…1e-7), with outliers and cropped/rescaled.
3. Same for magnitude and |grad| (to show they fail).
4. **Linearity curves**: remove cohorts of wdw>0 with growing total sum; actual Δloss vs Σtrue utility vs
   Σwdw; find the boundary; redo as sparsity grows.
5. **±wdw distribution** and sums before/after pruning (asymmetry from weight decay; check with wd off).
6. **train vs val wdw** correlation.
7. **Subset size → wdw sign agreement** with full-dataset gradient.
8. **Per-layer** gradient/wdw violin plots; per-layer survival ratio over time; bias-vs-weight grads.
9. **Frozen weights' wdw** over time (defrost candidates); dead weights (w=0 & g=0).
10. Pruning progress: removed/restored per step, threshold over time, zeros/compression curve, loss/acc
    train vs val (regularization effect).
11. Channel-level vs weight-level wdw spread.

## 4. Model choice (updated 2026-11-08)

**Chosen: MobileNetV5-300M** (Gemma 3n vision encoder, timm). No ImageNet checkpoint exists, so we train
the head ourselves. Facts, measurements and plan: `work-plan.md` §0. The MobileNetV3 notes below are kept
only for context on the lecturer's slides.

### MobileNetV3-Large specifics (lecturer's network, context only)

- ~5.4M params; a large share sits in the head: last 1×1 conv 960→1280 and classifier 1280→1000 (~1.28M).
  Depthwise convs have very few weights per channel — likely to stay denser. Squeeze-Excite FCs, first conv.
- BN everywhere → don't prune BN gamma/beta; decide whether to fold BN before measuring sparsity.
- hardswish/hardsigmoid, dropout 0.2 before classifier (a regularization knob).
- Use the exact preprocessing of the chosen checkpoint (torchvision vs timm differ: interpolation,
  crop_pct). Canonical ILSVRC2012 — lecturer's re-compressed JPEGs caused a visible distribution shift.
- Literature baselines to compare against (verify numbers before quoting): Zhu & Gupta 2017 (GMP,
  MobileNetV1), RigL 2019, STR 2020, WoodFisher 2020, M-FAC 2021, AC/DC 2021, CAP 2023, SparseML recipes.
  Most published MobileNet results are MobileNetV1 at 75–90% sparsity — ×10+ at small drop would be strong.
- Regularizers to study: weight decay, dropout, label smoothing, augmentation strength
  (RandAugment / mixup / cutmix), knowledge distillation from the dense model, EMA of weights.

## 5. Compute plan / constraints

- GPUs: RTX 5070 Ti 16 GB (main; Blackwell → torch CUDA 12.8+ build), RTX 2070 8 GB (diagnostics in
  parallel, e.g. true-utility sweeps).
- Disk: the WSL root is a vhdx on C: (real free space only visible from Windows); packed ImageNet is 48 GiB.
- **WSL RAM only 13 GB** and swap in use → raise via `%UserProfile%\.wslconfig` (`memory=`), data loader
  workers will need it.
- Bottleneck will be JPEG decoding, not the GPU (MobileNet is tiny). Options: pre-resized train copy
  (short side ~160–256), DALI GPU decoding, or FFCV. Val: pre-decode 50k center crops once into a uint8
  memmap (50k×3×224×224 ≈ 7.5 GB) → full val pass in seconds; essential for true-utility sweeps.
- Mixed precision: bf16/fp16 autocast for speed, but keep the gradient collector and wdw in fp32
  (lecturer saw fp16 discretization in wdw).
