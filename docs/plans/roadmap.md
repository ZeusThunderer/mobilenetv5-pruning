# Roadmap — checklist

Rationale and supervisor rules: `../work-plan.md` (§1 is binding). Detailed per-step checklists live next to this
file (`step1-infrastructure.md`, …), written when the step starts. Tick boxes as work lands; add dates to the
milestones.

Legend: `[x]` done · `[ ]` todo · `[~]` in progress · **(U)** = needs the user.

On 23 November the operator allocated about 168 more hours of RTX 5070 Ti compute. The
dated phases below record the original schedule. The current aim is the highest compression
supported by recovery and quality measurements, continuing past the 20× milestone.
[Current budget and checklist](step4-restart.md#after-the-cycle-9-quality-stop)

## 0. Setup — done 2026-11-09
- [x] Repo skeleton, `pyproject.toml`, `uv sync` (torch 2.11+cu128, timm 1.0.31, scipy, tensorboard)
- [x] `scripts/env.sh` (disk-backed caches), `scripts/check_env.py`, `CLAUDE.md`
- [x] Model availability + throughput study (`scripts/probe_mnv5.py`): MobileNetV5-300M, 150 img/s train @224
- [x] Supervisor questions sent and answered (`starters/supervisor-answers-2026-11-09.md`)
- [x] ImageNet downloaded (Kaggle, 166 GB) → packed into `data/imagenet/{train,holdout,val}.bin`, verified;
      zip deleted
- [x] **(U)** Compact the WSL vhdx (done 2026-11-10: 335 → 192 GB, C: 187 GB free) via `scripts/windows/compact_wsl.ps1`
- [x] **(U)** WSL memory raised to 17 GiB by the user (`.wslconfig`)

## 1. Infrastructure — 11-09 → 11-11 · details: `step1-infrastructure.md`
- [x] 1.1 Data: packed loader, timm transforms, deterministic augmentation, resumable sampler, holdout memmap
- [x] 1.2 Model: Gemma-encoder loading, prunable-param registry, optimizer param groups, compile + grad ckpt
- [x] 1.3 Pruning core: fp32 EMA collector, persistent mask + post-defrost protection, signed ± budget pruner,
      defroster interface, sparsity stats
- [x] 1.4 Training loop: step-based hooks, eval, full-state checkpoint/resume, TensorBoard + JSONL, CLI + YAML
- [x] 1.5 Tests green (mask invariants, budget, collector, resume bit-identical, augmentation determinism)
- [x] 1.6 Real-data smoke: img/s, GPU/RAM peaks, loader stalls, checkpoint size/time → 224 vs 192 px gate
- [x] **Milestone:** pipeline runs end-to-end on ImageNet and resumes from a checkpoint (2026-11-09; 161 img/s, 10 GiB GPU; NaN fix for black pixels — see `../experiment-log.md`)

## 2. Dense baseline + pipeline validation — done 2026-11-12 · details: `step2-baseline.md`
- [x] 2.1 Eval transform: pick crop_pct (0.875 / 0.95 / 1.0) on holdout with the probe head → 1.0
- [x] 2.2 Linear probe: cache pooled features (eval transform, fp16, ~5 GB), train the head (minutes) → init
      `classifier`; record holdout top-1 → 69.2 %
- [x] 2.3 Short LR sweep for the full fine-tune (3–4 branches × ~0.1 epoch); choose warmup, layer-wise LR decay
      → lr 3e-5, no layer decay
- [x] 2.4 Full fine-tune with augmentation until holdout top-1 stops improving → `baseline` @ 50000, 81.55 %
- [x] 2.5 Pipeline validation (supervisor):
  - [x] (a) pruning off for ~0.5 epoch → no degradation
  - [x] (b) damage the net (one-shot ~30–50% magnitude prune, or weight noise) → same pipeline recovers it
  - [x] (c) kill mid-run + resume → curves continue seamlessly
- [x] 2.6 Hyperparameter branches from one checkpoint: wd, aug strength (RandAugment m, mixup/cutmix),
      drop_path, Adam betas → weak aug wins (+0.55 pp), the rest no effect or worse
- [x] 2.7 Baseline record: holdout + val top-1/top-5/loss, train–holdout gap → `docs/experiment-log.md`
      (val 79.28 %)
- [x] 2.8 Continue `baseline` with weak aug until plateau (`ft_weak`) → tag `prune_start`
- [x] **Milestone:** `prune_start` checkpoint = pruning start (`runs/ft_weak/ckpt/step_00078000_prune_start`, 2026-11-12)

## 3. Longer fine-tune + diagnostics — 11-13 → 11-15 (~14 GPU-h + 2070) · details: `step3-diagnostics.md`
- [~] 3.0 Pruning start revisited (supervisor 11-13: "at least as long again", judge on log-y loss with train):
      `ft_long` 80000 → 120000 (→ 160000 if needed), new `prune_start` by holdout loss; `scripts/plot_curves.py`
- [x] 3.1 Diagnostics code + tests (`diagnostics/`, `scripts/diag.py`); dry run on the 2070 against the old start
- [ ] 3.2 Eval-noise calibration: bf16 vs fp32 Δloss noise, fp32 throughput → precision, N per cell
- [ ] 3.3 Augmentation noise (3 aug seeds + no-aug on a fixed 100k) and subset size (prefixes of 400k) → sign
      agreement per |wdw| decade → deterministic aug?, EMA β, prune cadence K
- [ ] 3.4 |wdw| histogram by decade × sign × group → characteristic range, noise floor
- [ ] 3.5 Stratified true utility (2070, background): N per decade per sign, Δloss on holdout
  - [ ] outlier map: size of true-vs-wdw gap; where they concentrate (decade, group, magnitude, attn vs conv)
  - [ ] few-image outliers (label errors in the holdout, supervisor 11-13)
  - [ ] wdw(train) vs wdw(holdout) for the same weights
- [ ] 3.6 Linearity boundary, **both signs**, on the target cohort (smallest |wdw| above noise floor) + from-zero
      comparison → initial ± budgets per tick
- [ ] **Milestone (U):** budgets, K, β, noise floor approved by the user; figures saved

## 4. Main pruning run

**23 November.** The campaign stopped on quality at 1.10331×. The current checklist starts
with a matched fixed-density exchange and uses the accepted checkpoint for the subsequent
production decision. [Week checklist](step4-restart.md#after-the-cycle-9-quality-stop)

- [ ] 4.1 Defroster: expected-gain criterion (Adam 2nd moment), restore/remove ratio schedule 0.5 → 0.75 → 0.9,
      not in the same tick as pruning, protection countdown y
- [ ] 4.2 Launch: labels only, augmentation on, prune every K steps with small ± budgets
- [ ] 4.3 Dashboards: compression, holdout/val top-1 + loss, train loss, removed/restored per tick, thresholds,
      Σwdw±, per-group/per-layer density
- [ ] 4.4 Daily on a fresh checkpoint (2070 or short pause):
  - [ ] re-measure ± linearity boundary → adjust budgets
  - [ ] defrost study (linearity of restoring cohorts, best ratio / y); continue from same ckpt if nothing found
  - [ ] protection on/off: short branch with `protect_ticks 0` vs y from the same checkpoint (supervisor 11-13)
- [ ] 4.5 Control loop log: every rollback / budget change with reason (`docs/experiment-log.md`)
- [ ] 4.6 Mid-run re-tune (~×10 or when train–holdout gap closes): less wd / drop_path / aug / smoothing on
      short branches — doubles as the regularization study
- [ ] Record the quality and compute at achieved milestones. Retain the first accepted
      ≥20× checkpoint and the latest accepted model. Keep the measurements for intervening cycles.

## 5. Final evaluation + deliverables — 11-20 → 11-22
- [ ] 5.1 Val (test) eval of milestone checkpoints; top-1 val & train vs compression curve; locate the knee
- [ ] 5.1b Resolution caveat (supervisor 11-13): val on original JPEGs vs val re-encoded like train (288, q90)
      for the dense start and the final net → size of the shift; stated in the report
- [ ] 5.2 Figures: per-group/per-layer survival, ±wdw before/after, outlier map, linearity over time, defrost and
      regularization findings
- [ ] 5.3 Report (employer-pitch framing)
- [ ] 5.4 Presentation
- [ ] 5.5 Repo cleanup + README (optional for credit)
