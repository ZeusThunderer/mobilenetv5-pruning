# Step 1 — Infrastructure (11-09 → 11-11)

**Status 2026-11-09: done** (open: grad-norm logging, val memmap, layer-wise LR decay — not blocking). Results: `../experiment-log.md`.

**Goal:** a pruning-ready training pipeline that runs on real ImageNet, survives kill/resume bit-exactly, and
whose speed/memory are measured. Ported from `starters/slides-and-notebooks/ITMOSeminar.ipynb` (cells
`GradientsCollector`, `HaltWeights`, `resolve_modifiers`, `Train`, `DumbUnstructuredPruner`).

**Exit criteria**
- `uv run pytest` green; `ruff check .` clean
- 300-step real-data smoke done with full pruning state; numbers in `docs/experiment-log.md`
- resume from the smoke checkpoint reproduces the uninterrupted run
- `CLAUDE.md` matches the actual code

**Deliberate departures from the seminar code**
- hooks fire per **step** (prune every K steps), not per epoch
- collector + mask cover **prunable tensors only** (conv/linear weights) to save ~memory
- persistent mask instead of recomputing `w == 0` each step (exact zeros can also arise legitimately)
- threshold search via a global log-histogram instead of `topk` over a concatenated vector (296M weights)
- checkpoints contain the full state, not just the model

---

## 1.1 Data — `src/sparsify/data/`
- [x] `packed.py` — `PackedImageNet(root, split, transform)` over `{split}.bin/.npz` (tested)
- [x] `transforms.py`
  - [x] `train_transform(cfg)` via `timm.data.create_transform(is_training=True)`: input 224, RRC scale/ratio,
        hflip, color_jitter, `auto_augment` (RandAugment string), `re_prob`/`re_mode`, interpolation;
        **mean (0,0,0), std (1,1,1)** (Gemma preprocessing)
  - [x] `eval_transform(cfg)`: resize short side to 224/crop_pct (bicubic) → center crop 224; crop_pct configurable
  - [x] Starting recipe = MNV4-hybrid-large (`work-plan.md` §3) softened for fine-tuning; values in
        `configs/base.yaml`
- [x] `seeding.py`
  - [x] `SeededDataset(ds, seed)`: in `__getitem__(i)` seed `random`, `numpy`, `torch` from
        `hash(seed, epoch, i)`; `set_epoch(e)`
  - [x] `EpochSampler(n, seed)`: permutation from `(seed, epoch)`; `start_index` for mid-epoch resume;
        state = (epoch, position)
  - [x] Mixup/CutMix (`timm.data.Mixup`) applied on GPU in the main process, numpy RNG seeded per step from
        `(seed, step)`
- [x] `loaders.py`
  - [x] train loader: ~10 workers, `pin_memory`, `persistent_workers`, `prefetch_factor=4`, `drop_last`
  - [x] eval loaders: holdout + val, no shuffle, batch 256
  - [x] uint8 → float on GPU (`/255`, channels_last) to keep worker → main IPC small (uint8 tensors)
- [x] `scripts/predecode.py`: holdout (and optionally val) → `holdout_224.u8` memmap `[N,224,224,3]` + labels
      (~1.5 GB); `MemmapDataset` reading it — makes true-utility / linearity evals ~13 s
- [x] Tests (`tests/test_data.py`)
  - [x] same (seed, epoch, i) → identical augmented tensor; different epoch → different
  - [x] sampler resumed at position p yields the same remaining order as uninterrupted
  - [x] mixup with same step seed → identical mixed batch and targets
  - [x] eval transform output shape/dtype/range
- [~] Bench: loader alone not measured; in training it keeps up fully (0 % wait at 161 img/s, 10 workers)

## 1.2 Model — `src/sparsify/models/`
- [x] `mnv5.py` — `build_model(cfg)`: Gemma encoder weights → `mobilenetv5_300m(num_classes=1000)`, assert only
      `classifier.*` missing; `drop_rate`, `drop_path_rate`; `set_grad_checkpointing()`; channels_last
- [x] `params.py`
  - [x] `prunable(model)` → ordered list of `(name, param, group)`; conv/linear weights only; excluded: RMSNorm
        weights, LayerScale `gamma`, all biases; groups: stem, dw, pw, attn, msfa, classifier
  - [x] `param_groups(model, cfg)` for AdamW: no wd on norms/gamma/bias; optional layer-wise LR decay;
        separate bias group (hook for the 2026 β1=0.99 trick)
- [x] Compile strategy: `torch.compile(model)` for forward/backward; optimizer eager (fused AdamW);
      in-place re-zeroing after `optimizer.step()` must cause **no recompiles** (check `TORCH_LOGS=recompiles`)
- [x] Tests (`tests/test_params.py`): prunable count ≈ 295.9M of 296.2M; no norm/gamma/bias included;
      every conv/linear weight included exactly once

## 1.3 Pruning core — `src/sparsify/pruning/`
- [x] `collector.py` — `GradientsCollector(params, beta, collect_sqr=False)`
  - [x] fp32 buffers; `collect()` after backward: `b = max(1/steps, beta)`, `g.mul_(1-b).add_(grad, alpha=b)`
  - [x] `state_dict()` / `load_state_dict()`; optional second moment for std
- [x] `halt.py` — `HaltWeights(params)`
  - [x] persistent bool mask per tensor (True = pruned); `apply()` re-zeros after `optimizer.step()`
  - [x] `prune(masks)` sets weights to 0 + mask; `restore(masks)` clears mask (weight restarts from 0)
  - [x] protection countdown (uint8 per tensor, in prune ticks): restored weights are not prunable for y ticks;
        `tick()` decrements
  - [x] Adam moments of pruned weights are **kept** (needed for the defrost expected-gain criterion)
- [x] `pruner.py` — `SignedPruner(budget_pos, budget_neg, noise_floor, max_count)`
  - [x] wdw = w · g (fp32) over unpruned, unprotected weights
  - [x] positive pass: weights with `noise_floor < wdw`, smallest first, until Σwdw reaches `budget_pos`
  - [x] negative pass: weights with `noise_floor < −wdw`, smallest |wdw| first, until Σ|wdw| reaches `budget_neg`
  - [x] threshold search: per-tensor `histc` of log10|wdw| (counts + sums, ~4k bins) accumulated globally →
        bin edge where the cumulative sum hits the budget; exact cut inside the edge bin by a local sort
  - [x] returns stats: n removed, Σwdw, threshold, per-group counts
- [x] `defroster.py` — interface only now: `select(state, n_target) → masks` using expected one-step gain
      from Adam state (implemented in step 4.1)
- [x] density per group + compression → `models/params.py: density()` (logged at each eval); Σwdw± and |wdw| decade
      histograms move to step 3 diagnostics
- [x] Tests (`tests/test_pruning.py`)
  - [x] collector == manual EMA (incl. the `1/steps` warm start)
  - [x] pruner removes exactly the set below the threshold; Σwdw within one weight of the budget; never touches
        excluded or protected weights; both signs independent
  - [x] pruned weights stay exactly 0 through N AdamW steps with weight decay
  - [x] countdown: restored weight unprunable for y ticks, prunable after
  - [x] histogram threshold == brute-force sort threshold on random data

## 1.4 Training loop — `src/sparsify/train/`
- [x] `state.py` — `State`: cfg, model, optimizer, scheduler, collector, halt, pruners, defroster, step, sampler
      state, RNG states, metric history
- [x] `loop.py` — `train(state, max_steps, hooks)`; per step:
      batch → mixup → fwd (bf16 autocast) → loss → backward → `after_backward` (collector) → `before_step` →
      `optimizer.step()` → `halt.apply()` → `after_step` → `scheduler.step()` → periodic hooks
  - [x] periodic hooks declared as `(every_n_steps, fn)`: prune, defrost, eval-holdout, log, checkpoint
  - [x] SIGINT/SIGTERM → finish step, write checkpoint, exit cleanly
  - [~] NaN/inf guard raises on non-finite loss (no skip); grad-norm logging still todo
- [x] `evaluate.py` — holdout / val: top-1, top-5, mean loss; optional per-sample loss vector (for true utility);
      compiled, bf16, no grad
- [x] `checkpoint.py`
  - [x] save components separately (model, optimizer, collector, halt, pruners/defroster, scheduler, sampler,
        RNG, cfg, step) into `ckpt_<step>.tmp/` → atomic rename; tensor-by-tensor to cap host RAM
  - [x] `load(dir, state)`; `--resume latest`
  - [x] rotation: keep last N + milestone tags (compression ×√2 steps, `baseline`, manual)
  - [x] measure peak RSS (main 6.2–6.9 GiB peak incl. save; fine with 16 GiB WSL)
- [x] `log.py` — TensorBoard `SummaryWriter` + `metrics.jsonl` (one line per log event)
- [x] `configs/base.yaml` + `scripts/train.py --config ... [--resume] [--set key=value]`
- [x] Tests (`tests/test_train.py`, tiny CNN + fake data)
  - [x] **resume bit-identical**: 20 steps straight == 10 steps + save + load + 10 steps (weights, Adam,
        collector, mask, RNG)
  - [x] pruning hook at step K changes nothing outside the selected weights
  - [x] SIGINT produces a loadable checkpoint

## 1.5 Real-data smoke (5070 Ti)
- [x] 300 steps, bs 64 @224, compiled, grad checkpointing, collector + mask + pruner tick every 50 steps with a
      tiny budget, holdout eval every 150 steps, checkpoint at the end
- [x] Record:
  - [x] img/s (target ≥ 140); loader stall % (target < 5%)
  - [x] GPU peak memory (target ≤ 12 GB); host RAM peak
  - [x] checkpoint size, save and load time
  - [~] holdout eval 13 s; val eval time todo (no val memmap yet)
  - [x] recompiles = 0 after warm-up
- [x] Resume the smoke run from its checkpoint for 50 more steps; loss curve continues
- [x] Gate: if the step doesn't fit comfortably → switch train resolution to 192 px (decide here, write down why)
- [x] Write results to `docs/experiment-log.md`; update `CLAUDE.md` / roadmap boxes

## Order of work
1. 1.3 pruning core + tests and 1.1 data + tests (independent)
2. 1.2 model registry → 1.4 loop + checkpoint + tests
3. 1.5 smoke on real data
