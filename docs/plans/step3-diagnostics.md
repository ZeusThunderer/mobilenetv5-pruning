# Step 3 — Longer fine-tune + gradient diagnostics (11-13 → 11-15)

**Status 2026-11-13 17:40: 3.0 done → `prune_start` @ 150000; 3.1–3.4, 3.6 done (120k; 3.6 re-run on 150k); 3.5 done; settings approved; `prune1` running (step 4).** Results go to `../experiment-log.md`, figures to `runs/diag/<start>/`.

**Goal:** a pruning start nobody can call undertrained, and from it the numbers the main run needs:
noise floor, EMA β, prune cadence K, initial ± budgets per tick. Plus the outlier picture the supervisor asked for.

**Exit criteria**
- New `prune_start` tagged after the longer run; log-y loss plot (holdout + train) shows where the decay regime is
- Figures: |wdw| histogram by decade × sign × group; sign agreement vs decade (aug seeds, subset size);
  true utility vs wdw by decade with outliers; ± linearity curves (target cohort + from zero)
- Proposed noise floor, β, K, budget_pos, budget_neg written down with the reason, **approved by the user before
  step 4 starts**
- Diagnostics code tested (tests green, ruff clean); linearity script reusable for the daily re-measure (4.4)

**Supervisor input (2026-11-13, `../work-plan.md` §1)**
- Train at least as long again; judge it on **log-y loss with train on the same plot** → 3.0
- Holdout 10k is enough for linearity; watch outliers driven by a few holdout images (label errors) → 3.5
- Protection on/off comparison → step 4.4; re-encoded vs original resolution → step 5

**Decisions (made up front, revisit only with evidence)**
- The continuation keeps **lr 3e-5 constant** and the weak aug: the pruning run continues at this LR, so "settled"
  is measured at the LR the pruner will see. No LR-drop trick (it would buy ~1 % that the pruning run, at
  the higher LR, gives back).
- The new start is chosen by **holdout loss**, not top-1 (top-1 SE ≈ 0.4 pp on 10k; loss is smoother).
- "Train loss" on the plot = **train10pc loss** (same metric as holdout: CE, eval transform, no smoothing). The
  augmented training loss has a label-smoothing floor of H(q) ≈ 1.015 nats (ε 0.1, 1000 classes), so it is plotted
  as excess over that floor, as a thin third line.
- Gradients for diagnostics = **the training objective** (train mode, seeded dropout, smoothing 0.1, weak aug),
  bf16 forward, **fp32 accumulation**: the same gradient the collector averages. Holdout gradient (eval mode,
  plain CE) only for the train-vs-holdout wdw comparison.
- Single-weight Δloss needs a numerically quiet eval: precision (bf16 vs fp32, TF32 off) is chosen by
  measurement in 3.2, not assumed.
- Final measurements run on the **new** start. Code and a small dry run use the old start (`step_00078000`)
  on the 2070 while the 5070 Ti trains.
- **User 2026-11-13: pruning keeps label smoothing 0.1.** wdw belongs to the smoothed objective, so linearity and
  true utility are measured on holdout **smoothed CE** (`--smoothing 0.1`), plain CE kept alongside; top-1 / plain
  CE are judged only as outcomes.
- wdw sign convention as in the pruner: wdw > 0 ⇒ removal should lower the loss; "true utility" uses the same sign
  (true = −Δloss when zeroed).

**GPU budget:** 3.0 ≈ 10 h (5070 Ti) · 3.2–3.4 + 3.6 ≈ 3.5 h (5070 Ti) · 3.5 ≈ 12–24 h (2070, in the background,
may overlap step 4). Step 4 then has ~5 days (≈ 120 GPU-h) instead of 140 h.

---

## 3.0 Pruning start, revisited (supervisor: "at least as long again")
- [x] `scripts/plot_curves.py runs/ft runs/ft_weak [runs/ft_long] --out <png>`: runs stitched by step;
      panel 1 = holdout loss + train10pc loss on **log y** (+ excess augmented train loss, smoothed); panel 2 =
      top-1 holdout + train10pc. Segments marked (old aug / weak aug / continuation)
- [x] `train.track: top1 | loss` (default top1): metric for `save_best`/`patience`; loss = lower is better. Test
- [~] Run `ft_long` (`configs/finetune_long.yaml`): `--init runs/ft_weak/ckpt/step_00080000`, weak aug,
      `patience 0`, `save_best` by holdout loss, eval every 2000, ckpt every 4000. **User 2026-11-13: in batches of
      40k** (80000 → 120000, ≈ 4.8 h; launched 01:22, 160 img/s); a second 40k (→ 160000, "as long again") only if
      the log-loss plot says so (same command + `--resume latest --set train.steps=80000`; keep `--init`, it
      sets the step origin). **Batch 1 done 06:18: holdout loss 0.715 → 0.667, still −1.1 %/10k (5σ). User:
      batch 2 after the 120k measurements** (`runs/diag/after_batch1.sh`: → 160000, then A0 + H + stats +
      linearity on the final start; seeds/no-aug/calib from 120k). 120k kept as `step_00120000_batch1`
- [x] Early stop by hand only for overfitting onset: holdout loss rising ≥ 5 evals in a row while train10pc loss
      falls
- [x] At the end: plot, tag the best-holdout-loss checkpoint `prune_start` (old one stays as
      `runs/ft_weak/ckpt/step_00078000_prune_start`), `eval_ckpt.py` holdout + train10pc → experiment log.
      If the log-loss line is still clearly falling, record it and ask the user (time box: pruning starts by 11-15)
      **→ `runs/ft_long/ckpt/step_00150000_prune_start`** (holdout 0.6555 / 84.30 %; slope halved in batch 2)
- [ ] Updated fig. 1 for the supervisor (log-y loss, train on the same plot)

## 3.1 Diagnostics code (written while 3.0 runs) — `src/sparsify/diagnostics/`, `scripts/diag.py`
- [x] `grads.py`: `grad_pass(...)` over a fixed index list: `ListSampler(indices, epoch)` + `SeededDataset` with the
      aug seed; seeded dropout per batch; bf16 fwd, fp32 sum per tensor; snapshots at given image counts.
      Dumps = `torch.save(list of fp32 tensors)`, loaded with `mmap=True`, page cache dropped after use
- [x] `cohorts.py`: per-tensor streaming stats by |wdw| decade × sign × group (`models/params.py` groups):
      counts, Σwdw; sign agreement between two dumps per decade; seed-to-seed relative spread
- [x] `utility.py`: stratified sampling (N per decade × sign, uniform within a cell); per-weight zero → per-sample
      holdout loss → restore (bit-exact); stores per-sample Δ for each weight
- [x] `linearity.py`: cohort removal via `select_budget` (sign, floor, budget), evaluate, restore exactly; budgets
      on a log grid; both signs; floor = noise floor or 0
- [x] `scripts/diag.py grads|stats|utility|linearity|plots --ckpt <dir> --out runs/diag/<tag>`; JSON + PNG out
- [x] Tests (tiny model, CPU): accumulated grad = full-batch grad; cohort stats = brute force; sampler fills every
      cell; linearity/utility restore leaves weights bit-identical; Δ of an already-zero weight = 0
- [x] Dry run on the 2070 against `step_00078000` with tiny N: timings, memory (8 GB card, displays attached)

- [x] Found: `select_budget` dropped selections in non-contiguous (channels_last 3×3) tensors → fixed + test
      (experiment log 2026-11-13)

## 3.2 Eval-noise calibration (before any Δloss)
- [x] Same weights evaluated twice in one process (`cudnn.deterministic`, benchmark off): bit-identical?
- [x] "Null" perturbations: zero 20 single weights with |wdw| < 1e-12 → Δloss spread = numerical noise, in bf16 and
      fp32 (TF32 off), on the 5070 Ti and the 2070
- [x] fp32 holdout throughput on both cards → N per cell for 3.5
- [x] → precision per measurement; smallest |wdw| decade where a single-weight Δ is measurable

## 3.3 Augmentation noise + subset size (new start, 5070 Ti, ≈ 1.5 h)
Index list: `per_class_subset(train, 400, seed=3)`, shuffled once → 400k; its first 100k = the fixed subset.
- [x] A0: aug seed 0 over 400k, snapshots at 1k, 2k, 5k, 10k, 20k, 50k, 100k, 200k, 400k (≈ 45 min)
- [x] A1–A3: aug seeds 1–3 over the first 100k (≈ 11 min each); C: same 100k, no aug (eval transform); H: holdout,
      eval mode, plain CE (≈ 1 min)
- [x] Per |wdw| decade (cohorts from A0@400k) × sign: sign agreement between seeds, aug vs no-aug, and each prefix
      vs A0@400k; seed-to-seed relative spread
- [ ] Decide: deterministic aug for measurements (needed if seed-to-seed disagreement exceeds what the same
      number of extra images explains); images needed for ~90 % sign agreement in the target decade → β ≈ 2·bs/N
      (EMA averages ≈ 2/β batches); K so consecutive ticks see mostly new gradient (K ≈ 1/(4β)) and tick
      overhead stays ≤ ~2.5 % (1.2 s/tick → K ≥ 50)
- [ ] Disk: ~14 dumps × 1.2 GB ≈ 17 GB (C: 98 GB free); keep A0@400k and H, delete the rest after stats

## 3.4 |wdw| distribution + noise floor
- [x] Histogram by decade × sign × group (counts and Σwdw), from A0@400k; per-block spread of log10|wdw|
- [x] Noise floor = top of the highest decade where seed-to-seed sign agreement is near chance (~50–60 %);
      cross-check with the prefix curves
- [ ] Characteristic range of this net vs the lecture's (MobileNetV3/grokking: noise below ~1e-7)

## 3.5 True utility, stratified (2070 in the background; off the critical path)
- [x] N per decade × sign from 3.2 (target 30–50), decades spanning the observed range, both signs
- [x] Per weight: true utility = −mean Δloss on holdout (precision from 3.2); per-sample Δ kept
- [x] Outliers: true vs wdw ratio per decade, group (attn vs pw vs dw vs msfa), |w| tercile; sign flips; where
      they concentrate (supervisor 11-09)
- [x] **Few-image outliers** (supervisor 11-13): share of |Δ| from the top-10 holdout images per weight; for the
      worst ones, list image ids and labels to look for label errors
- [x] wdw(train, A0) vs wdw(holdout, H) for the same weights

## 3.6 Linearity boundary, both signs (5070 Ti, ≈ 1 h; critical path → budgets)
- [x] Target cohort = smallest |wdw| above the noise floor, per sign; Σ|wdw| removed on a log grid 1e-6 … 1e-1;
      remove → Δ holdout loss → restore. Also from zero (floor 0) for comparison
- [x] Predictors: train wdw (A0@400k) and holdout wdw (H); plot actual vs predicted, log-log
- [x] **Found (120k): label smoothing 0.1 rotates the training gradient away from plain CE** (same images: sign
      agreement 0.56 vs 0.71 without smoothing). Linearity therefore also on holdout **smoothed CE** (the loss the
      wdw belongs to): − side linear, + side 12–31 % of prediction (experiment log 2026-11-13)
- [ ] Boundary B*± = largest budget with actual/predicted in [0.5, 2]; proposed per-tick budgets ≈ B*±/4 (the net
      trains K steps between ticks); weights per tick at that budget → expected compression per day at K
- [ ] The script is the daily re-measure of step 4.4 (supervisor: the boundary moves, redo regularly)
- [x] **Stop: noise floor, β, K, budgets, defrost ratio 0.5 + protection y → user** before step 4.
      **Approved 2026-11-13** (`configs/prune.yaml`): floor 1e-8, β 6e-4, K 400, B+ 3e-3 / B− 1e-3 per tick (user
      chose the faster option: goal = maximum compression), defrost 0.5 / 4 ticks, stem excluded. A fixed Σ budget
      slows ~10× per |wdw| decade (~1.5× compression in 5 days), so budgets are ramped from the holdout loss:
      ×3 after ~6 h if holdout smoothed loss stays within ~+0.01 of the start, halve + roll back if it climbs

## Order of work
1. 3.0 plot script + `train.track` → launch `ft_long` (5070 Ti, ~10 h)
2. 3.1 code + tests; dry run on the 2070 against the old start
3. When `ft_long` ends: new `prune_start` → 3.2 → 3.3 → 3.4 → 3.6 (5070 Ti); 3.5 starts on the 2070
4. Proposed settings → user → step 4
