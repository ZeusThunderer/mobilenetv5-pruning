# Frozen-baseline overnight gradient audit

Status: completed on 2026-11-17; 468 cases, restored loss deltas all zero.
Next: `step4-restart.md` (proposed recovery trial, not launched). Baseline: dense step 150000.

## Purpose and interpretation

Identify whether the discrepancy comes from gradient estimation, objective mismatch, finite perturbations,
floating-point resolution, or an implementation defect. Compression is not the goal of this run.
The predictor is absolute mean-loss change `-sum(w*g)`, not accuracy percentage points or relative loss.
A small sum does not guarantee a small parameter displacement: zeroing one weight can still be nonlinear.
Fixed holdout removes sampling randomness, but does not remove arithmetic error or model stochasticity.

Use existing preprocessing and smoothing 0.1 throughout. Official validation is untouched. Stem, norms,
biases and LayerScale are excluded. All cuts are positive-only, restored after each measurement.
No optimizer, defrost, rate controller or checkpoint rotation is involved. No baseline weights are saved over.

## Checklist / executable sequence

- [x] Audit current diagnostic semantics: holdout gradient path ignores smoothing; default train is 400k,
      not a full epoch. The dedicated runner below explicitly avoids both limitations.
- [x] Prepare a separate runner and CPU mathematical checks.
- [x] User authorizes launch; verify RTX 5070 Ti is free and Windows C: has at least 15 GB free.
      Do not stop Docker or other GPU users automatically.
- [x] FP32 holdout gradients: every holdout image, eval mode, smoothing 0.1, TF32 disabled.
- [x] Full train pass at fixed weights: all train images including the last partial batch, weak seeded aug,
      train mode, bf16 forward as in training. Save sample-weighted full gradient and fresh EMA beta=6e-4.
      This is one realized augmented epoch, not an exact expectation over augmentations.
- [x] Compare full train, fresh EMA, stored historical EMA and holdout by |wdw| decade:
      counts, Pearson correlation and sign agreement (zero-gradient bins reported explicitly).
- [x] Select cohorts by holdout, full train, fresh EMA and historical EMA separately, floor=1e-8,
      budgets 1e-7, 1e-6, 1e-5, 1e-4, 1e-3. Save names, flat indices, original values and *all* predictors
      on the identical selected weights. Record actual selected sum/count, not only requested budget.
- [x] Evaluate holdout before/after in FP32, compute CE on double logits and average per-image differences
      in FP64. Repeat unchanged baseline and restored baseline as numerical controls.
- [x] For 1e-7 and 1e-6 also use fractional removal alpha=0.01, 0.1, 1.0. Prediction scales by alpha.
- [x] Test each weight separately for microcohorts (at most 100 per cohort; flag truncation explicitly).
      Retain paired per-image differences for finding image-concentrated effects.
- [x] Plot signed predicted vs actual change; cohort agreement/correlation; fractional-removal slopes.
- [x] Interpret results before proposing any new pruning schedule.

## Execution and artifacts

`source scripts/env.sh && uv run python scripts/gradient_audit.py --out runs/diag/audit_150k_20261117`

The runner resumes only completed gradient stages in the same directory with matching arguments. Measurements
are append-only; completed cases are skipped. Partial gradient epochs restart. A process failure stops the
sequence; it never starts training. Use a new output directory for changed parameters.

Outputs: manifest, three new gradient dumps (~3.6 GB), cohort statistics, case JSONL with selected weights,
per-image arrays for individual microcuts, and summary plots. Existing checkpoint EMA is read-only.
Budget: provision **6–10 hours**, not a guarantee; full-epoch training-equivalent estimate is ~2.4 hours,
but deterministic settings, FP32 holdout backward, repeated evaluations and compile/startup may add substantially.
Print elapsed progress every 100 batches and every case. Calibrate ETA after the first completed stages.

## Decision rules

- Holdout derivative agrees for fractional cuts but not full removal: finite-step nonlinearity.
- Holdout derivative agrees, EMA differs from full train: investigate collection precision, averaging horizon,
  sampling and historical weight drift. Fresh vs historical EMA helps separate drift from sampling.
- Holdout derivative agrees but train predicts another sign: distribution/objective difference, not automatically
  a sign bug. Next controlled experiment: full train with eval transforms/mode and FP32.
- Effects near measured numerical controls: report unresolved, not a sign failure. Repeated deterministic
  equality does not establish absolute accuracy; refine precision and finite-difference scale.
- Holdout derivative fails for resolvable small fractional cuts: inspect indexing/sign/reduction and the
  dead-pixel stop-gradient hook (it intentionally changes backward). Do not interpret as a pruning limit.

The previous 3.5M single-cut experiment used B+=0.03 and B-=0.01; it must not be compared to a prediction
for B+=0.001 and B-=0.0001. Reconcile exact records before claiming a 50-fold discrepancy.
