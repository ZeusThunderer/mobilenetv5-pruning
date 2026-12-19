# Work plan: extreme unstructured pruning of MobileNetV5-300M on ImageNet

Window: 2026-11-08 → ~2026-11-22. Revised 2026-11-09 after the supervisor's answers (verbatim, Russian:
`starters/supervisor-answers-2026-11-09.md`; questions we sent: `starters/supervisor-questions.md`).
Lecture method summary: `research-brief.md`. Checklists: `plans/roadmap.md`, `plans/step1-infrastructure.md`.

**December defense plan.** On December 16 the operator extended the local
RTX 5070 Ti allocation through December 19 at 10:00 Moscow time. Freeze the
model at 09:30 and reserve the last half-hour for the final ImageNet test.
The operator stopped the GPU pruning run on December 18 after a final
fixed-mask refresh. Step 1,503,500 at 3.026160× is selected on holdout.
The [defense package](../submission/README.md) covers the project from
November through this stop. Only the scheduled official evaluation remains.
[Implementation plan, compute budget and acceptance criteria](plans/step4-december-defense-pruning.md)

**December 1 production decision.** Retire the depleted legacy fallback and qualify deletion with activation-based
weight compensation against ordinary deletion from a common accepted parent. Use realized count and signed spend
for retries, a shared no-cut control for qualification and hourly feedback throughout the allocation.
Cycles 316–327 delivered 589 accepted removals per calendar hour. [Diagnosis and qualification](experiment-log.md#2026-12-01--why-the-deadline-controller-stalled-at-2012)

**November 28 production decision.** Use the adaptive signed selector through the existing December 2
deadline. Two successive six-cycle windows delivered 1.936M and 2.306M accepted removals per calendar
hour. At cycle 214, 20× requires 1.795M/hour over the remaining 99.92 hours. The controller reviews
the three-cycle rate and holdout gates after every acceptance. [Measured rates and quality](../report.md#november-28-adaptive-pruning)

**Delivery deadline, 2026-11-27.** The operator authorized the local RTX 5070 Ti
through December 2. The allocation ends at 00:00 on December 3 in Moscow
(21:00 UTC on December 2) and supersedes the original 168-hour cap. The
controller uses the remaining calendar hours to calculate the rate required for
20× and charges actual occupied time for experiments and accepted throughput.
At cycle 127 the remaining 199.35M net removals required 1.55M per calendar hour.
Cycles 118–127 averaged 0.737M accepted removals per occupied hour. A larger
positive budget with two Adam second-moment bands passed the matched holdout
checks. Its first ordinary production cycle reached 2.796M per occupied hour
at 83.92% endpoint top-1. At cycle 131, 20× required 1.560M per calendar hour.
[Protocol and measurements](experiment-log.md#2026-11-27--testing-an-adam-second-moment-screen-at-four-times-the-cut-budget)

**Original allocation, 2026-11-23.** The operator allocated about one more week of compute.
The original plan covered 168 occupied hours on the RTX 5070 Ti. Charge diagnostics,
failed attempts, recovery, evaluation and checkpoint I/O. Exclude operator pauses. The
RTX 2070 is reserved. Starting at 268,182,235 live weights, 20× needs at least
253,387,762 further accepted net removals, or 1.508M/hour averaged over all 168 hours.
At 20× preserve the accepted model and continue exploring higher compression while
quality and compute permit. Earlier calendar dates below describe the original schedule.
[Current decision and quality evidence](../report.md#lecture-audit-and-the-168-hour-budget) · [Execution checklist](plans/step4-restart.md#after-the-cycle-9-quality-stop)

**Status 2026-11-10.** Phase 0 (data + infrastructure) is done: ImageNet is packed, and the pipeline runs at
161 img/s with 10 GiB GPU (`experiment-log.md`). Next is Phase 1, the baseline. Live status: `plans/roadmap.md`.

## 1. Supervisor guidance (2026-11-09) — these override earlier plans

Model
- Rule: take a model that fits a training cycle comfortably, then a bit smaller for margin.
- V5 vs V4 is a hard call. With V4, people will say "V5 is already out". V5 needs a more careful pipeline: it
  is not a usual MobileNet, so retraining from its original (Gemma) distribution is unavoidable. Plus: V5 is
  bloated, so there is hope it compresses to more impressive numbers. → **We stay on V5-300M** with a gate in
  Phase 1.

Process
- **No pruning-without-retraining.** "Show-off", not practically useful. Prune with fine-tuning from day one.
- **Validate the fine-tuning pipeline first**: build it *and run it*; confirm the net does not degrade;
  then damage the net on purpose, run the same pipeline and watch it recover; tune hyperparameters.
- **Augmentation is mandatory**, since these nets are trained on augmented images; without it they overfit. But
  augmentation is random, so effects can drown in noise → run gradient collection several times with
  augmentation and compare gradients **per cohort**. Consider **deterministic augmentation** for
  reproducible gradients. Look up the authors' augmentation (→ §3).
- Start pruning only when the fine-tuned baseline **stops improving** (the analogue of "after grokking":
  before that, too many weights haven't found their place).
- **Prune every K batches, not once per epoch. More often, weaker.**
- Labels only, **no distillation** from the dense net: removing wdw>0 can quickly make the model *better* than
  the dense one; it starts sliding back only when pruning is far along.
- Mid-run, **stop and re-tune hyperparameters**: the net needs less regularization than at the start.
  Requires solid regular checkpoints + resume.

Diagnostics
- Skip wdw vs magnitude/|grad| comparison ("obvious which wins").
- Instead: **outliers** — points whose real effect differs a lot from wdw: how big, and in which value
  regions/clusters they concentrate. Sample **stratified by |wdw| decade**, not at random. Dump gradients to a
  file first, then take N points from each decade, e.g. (1e-8,1e-7], (1e-7,1e-6], … This net's characteristic
  values can differ from MobileNetV3/grokking.
- **Linearity boundary for both signs.** Cutting positives only is painfully slow. Measure on the cohort you
  actually target: if <1e-8 is noise, use the smallest |wdw| above 1e-8. From-zero can be done for comparison,
  but near-zero weights run out quickly. **Redo these plots regularly**: the boundary moves noticeably,
  and you can break the net or prune too slowly without noticing.

Defrost
- Extend HaltWeights: **freshly defrosted weights are not prunable for y steps.**
- Study the linearity of defrosting too (non-trivial), and look for the best regimes. Can be done on a
  fresh checkpoint while the main run continues; if nothing found, continue from the same checkpoint.
- His restore/remove ratio: **~0.5** in the first half of compression, then **~0.75**, up to **~0.9** at
  the final squeeze.

Criterion, expectations, deliverables
- Equal compute is **not** a criterion. The real one: **max compression in the time you can afford**. Pushed too
  hard and time remains → roll back to a checkpoint and go slower. Going well but too slowly → raise
  budgets. (His curves show breaks where hyperparameters changed.)
- Result: plot top-1 (val and train) vs compression. Behaves erratically for a while, then starts
  degrading steadily. **The transition point is "the result".** Harsher pruning or too little defrost moves
  it to much less impressive values.
- Expectation: **×20 "for sure"** without tricks; beyond that depends on care, avoiding outliers, good regime.
  **×100+ not technically impossible.** Nobody knows (he is curious himself). May not fit in 40 epochs.
- Deliverable: **report + presentation**, pitched as to a future employer ("why me, not 100 classmates").
  Repo is welcome but not required. **Intermediate result counts.** No deadline given → our own ~11-22.

### Supervisor feedback on the steps 1–2 report (2026-11-13)
Verbatim: `starters/supervisor-answers-2026-11-13.md`. "Otherwise excellent, moving briskly."
- **Re-encoded data is not comparable to original resolution.** Our train/holdout are downscaled to 288 and
  re-saved at q90. He once saw even GPU (nvJPEG) vs CPU decoding move val by ~0.1–0.3 pp. Not our topic now, but
  the report must say so, and a future repeat may need original sizes. → step 5: val on original vs re-encoded
  JPEGs, for the dense and the final net.
- **Post-defrost protection (y ticks):** compare with vs without when there is a chance. It helped him once
  (2015). → step 4.4 branch.
- **"Plateau" is a fiction.** Raising the LR over time can show it isn't one; a sharp LR drop wins another ~1 %
  until the net overfits. Our net is "far from saturation". **Plot loss on a log y axis, with train on the same
  plot**: exponential decay is then a straight line, and a change of regime shows. He would train **at least as
  long again** so nobody can say "it doesn't degrade only because it was undertrained". → step 3.0.
- **Holdout 10k is enough** for the linearity boundary (the goal is the linear range, not an exact number).
  Outliers that happen to fall into the holdout (e.g. label errors) weigh more. → step 3.5 checks it.

## 2. Facts from the initial investigation (2026-11-08)

- `timm` `mobilenetv5_300m`, weights `timm/mobilenetv5_300m.gemma3n` = Gemma 3n vision encoder (bit-identical in
  E2B/E4B, bf16 grid). No ImageNet checkpoint anywhere, no paper, no published training recipe.
  `mobilenetv5_base` (82.6M) has no weights. Fallback with ImageNet weights: MobileNetV4 (hybrid_large 37.8M).
- 296.2M params, **99.5% are 1×1 convs** (pointwise 61.6%, attention 31.8%, MSFA 5.1%, classifier 0.7%;
  3×3 0.45%, depthwise 0.16%, RMSNorm+LayerScale 0.1%). RMSNorm2d, GELU, LayerScale, MQA attention.
  Native 768 px, mean 0 / std 1, bicubic. Loading into the timm classifier leaves only `classifier.*`
  (2048→1000) missing → we train the head.
- GMACs: 33 @224, 44 @256, 436 @768.
- Throughput, RTX 5070 Ti, bf16, channels_last:

  | mode | eager | `torch.compile` |
  |---|---|---|
  | eval @224 | 294 img/s | **762 img/s** |
  | train @224, AdamW, grad-ckpt, bs64 | 64 img/s (9.6 GiB) | **150 img/s (6.9 GiB)** |

  → 1 epoch ≈ **2.4 h**, full val ≈ 66 s, 10k holdout ≈ 13 s. RTX 2070: ~110 img/s eval fp16 (no bf16).
- GPU memory with pruning state: weights 1.2 + grads 1.2 + Adam 2.4 + EMA grads 1.2 + masks/counters 0.6 +
  activations ~2–3 ≈ **9–10 GB**. The 5070 Ti has 13–14.7 GiB free (Windows uses 1–3 GB). OK, but measure it.
- **Checkpoint ≈ 5 GB** (fp32 weights + Adam + EMA grads + counters; mask = `w==0`). Save per tensor,
  streaming: WSL has 13 GB RAM.

## 3. Augmentation reference

No recipe published for MobileNetV5/Gemma 3n. Closest: Ross Wightman's timm recipe for **MobileNetV4-hybrid-large**
(same author/family, MQA attention), `mnv4_hl_r384_e600_gpu8.yaml` in
https://gist.github.com/rwightman/f6705cb65c03daeebca8aa129b1b94ad :

`RandomResizedCrop scale (0.08,1)`, hflip 0.5, color_jitter 0.4, random interpolation, RandAugment
`rand-m9-inc1-mstd1.0`, random erasing 0.35 (pixel), mixup 0.8 + cutmix 1.0, label smoothing 0.1, dropout 0.2,
drop_path 0.35, AdamW betas (0.9, 0.98), wd 0.2, weight EMA 0.9999. That is **600 epochs from scratch**. For
fine-tuning and pruning we start from a weaker version and tune it on the holdout (Phase 1). All of these are
timm flags.

**Deterministic augmentation**: per-sample seed = f(base_seed, epoch, index), seeding `random`, `numpy`,
`torch` in `__getitem__` (timm RRC/RandAugment use `random`, erasing uses torch); mixup/cutmix seeded per
step. Same seed ⇒ same batch ⇒ reproducible gradients and bit-exact resume tests.

## 4. Phases

Budget: 5070 Ti ≈ 24 GPU-h/day. 2070 = side evals/diagnostics.

| phase | dates | 5070 Ti GPU-h |
|---|---|---|
| 0 data + infra | 11-09 → 11-11 | ~3 + download |
| 1 baseline + pipeline validation | 11-11 → 11-13 | ~20 |
| 2 diagnostics on baseline | 11-13 → 11-14 | ~10 |
| 3 main pruning run | 11-14 → 11-20 | ~140 (≈ 50 epochs) |
| 4 final eval, report, slides | 11-20 → 11-22 | ~5 |

### Phase 0 — Data & infrastructure (11-09 → 11-11)
- **ImageNet** (done): Kaggle `imagenet-object-localization-challenge` (166 GB zip, `scripts/get_imagenet.sh`,
  throttled + resumable). `scripts/pack_imagenet.py` reads straight from the zip, with no extraction:
  - train and holdout are downscaled to short side 288 and re-saved at JPEG q90 (41 GiB);
  - val keeps its original bytes;
  - holdout = 10 img/class from train, seed 0;
  - counts verified. The zip has been deleted.
- Loader: `PackedImageNet` + timm transforms, 10 workers, 0 % wait at 161 img/s. Holdout is pre-decoded to a
  uint8 memmap (13 s per eval); val memmap later.
- Port the 2025 seminar pipeline (`starters/slides-and-notebooks/ITMOSeminar.ipynb`) into `src/sparsify`:
  - `State` + `Train` with processor hooks;
  - fp32 EMA `GradientsCollector`;
  - `HaltWeights` with a **post-defrost protection countdown**;
  - signed sum-budgeted pruner with **separate + and − budgets** and log-space threshold search;
  - defroster (expected-gain criterion via Adam's 2nd moment);
  - prune tick every **K steps**.
- **Checkpoint/resume = full state**: weights, Adam, EMA grads, countdowns, pruner/defroster state and
  schedule, LR schedule, step, data order, RNG. Hourly + at each ×√2 compression milestone, with rotation.
- Tests:
  - pruned weights stay 0 through the optimizer step, including wd;
  - threshold search hits the budget;
  - protection countdown;
  - **save → load → continue is bit-identical** (thanks to deterministic aug).
- Smoke: real train step with full pruning state. Measure memory and img/s (the supervisor's "fits with margin").

### Phase 1 — Dense baseline + pipeline validation (11-11 → 11-13)
1. Head: linear probe on cached pooled features (minutes) → init `classifier`.
2. Full fine-tune with augmentation and labels at 224 **until holdout accuracy stops improving** (expect 2–4
   epochs). That checkpoint = pruning start.
3. **Pipeline validation** (supervisor):
   - (a) run the pipeline with pruning off for ~0.5 epoch → no degradation;
   - (b) damage the net on purpose (one-shot remove ~30–50% of weights by magnitude, or add weight noise), run
     the same pipeline → it recovers;
   - (c) kill and resume mid-run → curves continue seamlessly.
4. Hyperparameters on the holdout via short branches from one checkpoint: LR, wd, augmentation strength, Adam betas.
5. **Model gate**: if an epoch + evals doesn't fit comfortably, or memory with pruning state > ~12 GB → train at
   192 px (≈1.35× faster). MobileNetV4-hybrid-large only as a last resort.

### Phase 2 — Gradient diagnostics on the baseline (11-13 → 11-14)
1. **Augmentation noise**: fp32 gradient over a fixed train subset (~100k images) with 3–4 aug seeds + once with no
   aug. Per |wdw| decade cohort: sign agreement and relative spread between seeds. Decide whether measurements use
   deterministic aug.
2. **Subset size → sign agreement** with the large-subset gradient → EMA β and prune cadence K.
3. **Gradient dump** (fp32 file). |wdw| histogram by decade × sign × group (pointwise/attn/MSFA/dw/classifier)
   → this net's characteristic range and **noise floor** (weights sit on the bf16 grid).
4. **True utility, stratified**: per |wdw| decade and per sign, N≈30–50 weights → Δloss on the holdout from zeroing
   each one (~13 s/weight → ~1k weights ≈ 4 h). Output: **outliers** — size of the true-vs-wdw gap and where
   they concentrate (decade, group, magnitude, attn vs conv). Also wdw(train) vs wdw(holdout) for the same weights.
5. **Linearity boundary, both signs**: remove the target cohort (smallest |wdw| above the noise floor) with growing
   Σ|wdw|; actual Δloss vs Σwdw. Also from zero, for comparison → initial + and − budgets per tick.

### Phase 3 — Main pruning run (11-14 → 11-20)
- Prune with fine-tuning from the start, labels only, augmentation on. Prune every K steps with small + and −
  budgets, set from the linearity boundary.
- Defrost (not in the same tick as pruning):
  - restore/remove ≈ **0.5 → 0.75 → 0.9** as compression grows;
  - defrosted weights protected for y steps.
- Live in TensorBoard:
  - compression; holdout and val top-1 and loss; train loss;
  - removed/restored per tick; thresholds; Σwdw±;
  - density per group and per layer.
- **Control loop**: too aggressive → roll back to a checkpoint, go slower. Healthy but slow → raise budgets.
  Log every change (they show as breaks on the curves).
- **Daily, on a fresh checkpoint** (2070, or a short pause):
  - re-measure the ± linearity boundary and adjust budgets;
  - defrost study: linearity of restoring cohorts, best ratio and protection y.
  If nothing useful → continue from the same checkpoint.
- **Mid-run re-tune** (~×10, or when the train/holdout gap closes): short branches with less wd / drop_path /
  aug / label smoothing. Doubles as the **regularization study** (task requirement): train–holdout gap
  vs compression × regularizer.

### Phase 4 — Final evaluation & deliverables (11-20 → 11-22)
- Curve: top-1 val & train vs compression (log x). Locate the **knee** (erratic → steady degradation).
  Headline = compression at the knee + its top-1 vs dense.
- Figures:
  - per-group and per-layer survival;
  - ±wdw distributions before/after;
  - outlier map;
  - linearity boundary over time;
  - defrost and regularization findings.
- **Report + presentation** for an employer audience. Clean the repo (optional for credit).

## 5. Sparsity accounting
Count over **all conv + linear weights** (296M, incl. dw and classifier). Never prune RMSNorm weights or
LayerScale gammas: zeroing them kills whole channels. Biases are negligible; exclude them.
Compression = total / nonzero. Report per group too.

## 6. Dropped (supervisor)
Pruning without retraining; wdw vs magnitude/|grad| scatter; GMP at equal compute; distillation from the
dense model.

## 7. Risks
- **ImageNet access** — blocks everything. Needs a Kaggle account + joining the competition + token, today.
- **RAM**: WSL now has 17 GiB (of 32 GB host); the training peak is ~7 GiB main + workers. Still the tightest resource.
- **Disk**: the WSL root is an `ext4.vhdx` on C:. Free space must be checked on the Windows side (187 GB free after
  the 2026-11-10 compaction). Checkpoints are 5 GB each, so keep the rotation on.
- **Time**: 2 weeks may not reach the knee. The intermediate result counts; keep milestone checkpoints and
  curves presentable at any point.
- **V5 is fragile**: its first fine-tune has to move it off the Gemma distribution, so Phase 1 must
  really converge before pruning.
