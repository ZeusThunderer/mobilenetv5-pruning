# Step 2 — Dense baseline + pipeline validation (11-10 → 11-13)

**Status 2026-11-12: done. Pruning start `runs/ft_weak/ckpt/step_00078000_prune_start`.** Results go to `../experiment-log.md`.

**Goal:** a fine-tuned dense MobileNetV5-300M whose holdout accuracy has stopped improving (the pruning start),
plus evidence that the fine-tuning pipeline (a) does not degrade a converged net, (b) recovers a damaged one,
(c) survives kill/resume. Hyperparameters for the pruning run are chosen on the holdout.

**Exit criteria**
- `baseline` checkpoint tagged; holdout, train-subset and val top-1/top-5/loss recorded
- 2.5 (a)–(c) shown with curves (TensorBoard + `metrics.jsonl`), conclusions in `../experiment-log.md`
- pruning-run hyperparameters (lr, wd, aug, drop_path, betas) written down with the reason
- tests green, ruff clean, roadmap boxes ticked

**Decisions (made up front, revisit only with evidence)**
- **Constant LR** after warmup, for the baseline and the pruning run alike. "Stops improving" is then a
  property of the net, not of an LR schedule running out, and the pruning run continues at the same LR.
- Plateau = holdout top-1 not improving by ≥ 0.1 pp over `patience` evals (early stop). Holdout is 10k images,
  so top-1 has a standard error of ≈ 0.4 pp; read holdout **loss** alongside top-1, it is less noisy.
- Train accuracy is measured on a fixed **train subset (10 img/class, eval transform, no aug)**, not on the
  mixup batches. That gives the train–holdout gap the supervisor's final plot needs.
- Branches share the data stream: a branch keeps the checkpoint's `step`, so every branch sees the same next
  batches and differs only in its hyperparameters.
- Official val is touched once, in 2.7, to record the baseline. No decision is taken on it.
- No weight EMA, no distillation (supervisor).

**GPU budget (5070 Ti):** probe ~0.5 h · LR sweep ~1 h · fine-tune 6–9 h · damage test ~0.5 h ·
branches ~3 h → **≈ 12–14 h** of the 20 planned.

---

## 2.0 Code needed first
- [x] One eval-crop setting: `aug.eval_crop_pct` drives the holdout/train-subset memmaps and eval loaders;
      drop `data.holdout_crop_pct`
- [x] Train-subset memmap: `predecode.py --split train --per-class 10 --seed 1` → `train10pc_224_c<crop>.u8`
- [x] Eval hook evaluates **holdout and train10pc**; logs `gap = train_top1 − holdout_top1`; optional
      `train.eval_at_start` (needed for the damage test and branches)
- [x] Head init from a file: `model.head: <path>` loads `classifier.{weight,bias}` from the linear probe
- [x] Branching: `train.py --init <ckpt dir>` loads a checkpoint from another run into the current run dir;
      `--steps N` = run N more steps from the loaded step
- [x] After any checkpoint load, **re-apply the config's hyperparameters** (per-group lr scale, weight_decay,
      betas, eps; scheduler `base_lrs`). Otherwise a branch or mid-run re-tune silently keeps the old values from
      the optimizer state. Same values ⇒ resume stays bit-identical (test)
- [x] Layer-wise LR decay by depth (`optim.layer_decay`, default 1.0): stem, blocks.0–3, msfa, classifier
- [x] Grad-norm logging at log steps (step-1 leftover)
- [x] `best` checkpoint: on a new best holdout top-1, save tag `best` and delete the previous `*_best`
- [x] Early stop: `train.patience` evals without ≥ `train.min_delta` holdout top-1 gain → stop + checkpoint
- [x] Damage: `--damage magnitude:<frac>` prunes the smallest-|w| fraction **per tensor** into the mask before
      training (`pruning/damage.py`)
- [x] `scripts/eval_ckpt.py --ckpt <dir> --split holdout|train10pc|val` (val through the packed loader, no memmap)
- [x] Tests: hyperparameters re-applied after load (lr/wd changed; same cfg ⇒ bit-identical), layer decay
      groups, head init, damage fraction per tensor + masked, early stop, best rotation
- [x] Found on the way: timm RandAugment posterize at magnitude 10 asks Pillow 13 for 0 bits → crash; patched
      to ≥ 1 bit (`data/transforms.py`, test)
- [x] Found on the way: WSL caps total pinned host memory at ~700 MB → eval loaders unpinned;
      `evaluate.autotune_headroom()` before the first compiled call (inductor pins autotune backups otherwise)

## 2.1 + 2.2 Linear probe and eval crop — `scripts/linear_probe.py`
- [x] Features = `forward_head(forward_features(x), pre_logits=True)` (pooled MSFA, 2048-d), eval mode,
      compiled bf16 → fp16, cached in `runs/probe/feats_<split>_<crop>_<n>.npy`
- [x] Head training on GPU over cached features: AdamW, cosine, ~30 epochs, small wd sweep, pick by holdout loss
- [x] Stage A (crop choice): 50 img/class train subset + holdout at crop_pct 0.875 / 0.95 / 1.0 → probe each,
      compare holdout top-1/loss → pick crop, write down why
- [x] Predecode holdout (if crop ≠ 1.0) and train10pc at the chosen crop
- [x] Stage B: 300 img/class at the chosen crop → `runs/probe/head.pt`; record probe holdout + train10pc top-1
      (the "Gemma encoder as-is" number)

## 2.3 LR sweep — `configs/finetune.yaml`
- [x] Config: base + `model.head`, eval every 500, warmup 500, constant LR, no pruning, collector on (its
      memory must be in the measurement)
- [x] Branches from the probe head, 2000 steps each (0.1 epoch, ~15 min): lr 3e-5, 1e-4, 3e-4
- [x] Branches with `layer_decay 0.8` at 3e-5 and 1e-4
- [x] Pick by holdout loss at step 2000 + stability (grad norm, no loss spikes) → lr, layer_decay → **lr 3e-5, layer_decay 1.0**

## 2.4 Full fine-tune → `baseline`
- [x] Run `ft` from the probe head with the chosen lr: eval every 2000 steps (holdout + train10pc, ~30 s),
      checkpoint every 4000 (~27 min), `best` tag on, patience 5 evals (0.5 epoch)
- [x] Kill once mid-run and resume → this is 2.5 (c). Happened for real: a posterize crash at step 6865 (fixed,
      see the experiment log); resumed from the exit checkpoint
- [x] Expect 2–4 epochs (~20k steps/epoch, ~2.2 h/epoch). Watch the gap and holdout loss → early stop at 60000
      (2.5 epochs), best 0.8155 @ 50000, gap 1.4–2.2 pp
- [x] Tag the best checkpoint `baseline` → `runs/ft/ckpt/step_00050000_baseline` (hard link)

## 2.5 Pipeline validation (supervisor)
- [x] (a) **No degradation**: the 0.5-epoch patience tail of 2.4 runs the full pipeline (collector on, mask
      applied) on a converged net; holdout top-1 stays within noise and loss does not rise
- [x] (b) **Damage → recovery** (0.001 → 0.695 in 4000 steps, still rising; mask holds at density 0.600): from `baseline`, `--damage magnitude:0.4`, masked, `eval_at_start`, 4000 steps,
      eval every 500. Expect a big drop at step 0 and a recovery towards the baseline. Record the curve.
      No recovery ⇒ pipeline bug or LR too low, fix before step 3
- [x] (c) **Kill/resume**: curves of 2.4 continue across the resume (loss, lr, holdout, step counts)

## 2.6 Hyperparameter branches from `baseline`
4000 steps each (0.2 epoch, ~27 min), eval every 1000, all with `eval_at_start`:
- [x] control (same config): measures how much branches differ from each other at all → spread ±0.15 pp
- [x] wd 0.01 → no effect
- [x] weaker aug: RandAugment m3, mixup 0, re_prob 0 → **+0.55 pp, loss −0.03, still rising**
- [x] stronger aug: RandAugment m9, mixup 0.8 + cutmix 1.0, re_prob 0.35 (MNV4 recipe) → loss worse
- [x] drop_path 0.05 (baseline runs with 0: stochastic depth wrecks the Gemma init, see experiment log; after
      fine-tuning the net may tolerate a little) → −1 pp, grad norm 3.6e5: still breaks it
- [x] betas (0.9, 0.999) → no effect
- [x] Compare holdout loss/top-1 and gap vs control → pruning-run settings; differences below the control
      spread are "no effect". Doubles as the starting point of the regularization study (step 4.6)
      → weak aug, everything else unchanged (experiment log 2026-11-11)

## 2.8 Weak-aug continuation → pruning start (added 2026-11-11)
`baseline` was trained with the old aug, and the branches kept no weights. Pruning from it with weak aug would credit
the aug gain to the start of the compression curve.
- [x] Run `ft_weak` (`configs/finetune_weak.yaml`): from `baseline`, weak aug, eval every 2000, patience 5,
      cap 30000 steps → ran to the cap (80000) without early stop; best holdout 0.8334 @ 78000, still rising
      slowly (~+0.5 pp / 10k steps, within holdout noise); user chose to start pruning from 78000
- [x] Tag its best checkpoint `prune_start`, run `eval_ckpt.py` on holdout + train10pc (val stays untouched until
      step 5) → experiment log
      → holdout **83.21 % / 97.04 %**, train10pc 84.55 %
- [ ] Step 3 diagnostics and step 4 use `prune_start` and the weak aug

## 2.7 Baseline record
- [x] `eval_ckpt.py` on `baseline`: holdout, train10pc, **val** (once) — top-1/top-5/loss, gap
      → val **79.28 % / 95.83 %**, holdout 81.47 %, train10pc 83.03 %
- [x] `../experiment-log.md`: probe, crop choice, LR sweep, fine-tune curve, validation (a)–(c), branches,
      chosen settings
- [x] Roadmap step 2 ticked; `CLAUDE.md` updated for new flags and scripts

## Order of work
1. 2.0 code + tests
2. 2.1/2.2 probe (GPU ~0.5 h) → predecode at the chosen crop
3. 2.3 sweep (~1 h) → 2.4 fine-tune overnight (with one kill/resume)
4. 2.5 (b) damage test and 2.6 branches from `baseline` → 2.7 record
