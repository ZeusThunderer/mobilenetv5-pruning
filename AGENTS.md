# AGENTS.md - Efficient NN

Canonical development instructions for the primary ChatGPT/Codex agent.

## What this is

ITMO "Efficient NN" course project (supervisor V. Goloshchapov): extreme **unstructured pruning of
MobileNetV5-300M on ImageNet** with the signed **wdw = w·dL/dw** criterion, masking and defrost.
Python package name: `sparsify`. The original planning window was 2026-11-08 → ~11-22. On 2026-11-20 the
operator confirmed 4–5 more days for pruning, possibly 6–7; use measured rate against that current horizon.

Read before non-trivial work:
- `docs/work-plan.md`: current plan, phases, and the supervisor's rules (§1 overrides anything older).
- `docs/plans/roadmap.md`: checklist of all steps; `docs/plans/step<N>-*.md`: detailed checklist of the current step.
  Tick boxes as work lands.
- `docs/research-brief.md`: the lecture method and diagnostics in detail.
- `starters/` (gitignored): course materials.
  - `ITMOSeminar.ipynb` is the reference implementation to port.
  - Also: lecture transcripts and notes, and the supervisor's answers verbatim (Russian).

## Environment (non-obvious, required)

- **Always `source scripts/env.sh` first** (before `uv`, `python`, HF or torch.compile). The user's profile
  points every ML cache at `/mnt/wsl/ml_storage`, a 6.9 GB RAM-backed mount; downloads and compiles overflow it
  (ENOSPC) or get OOM-killed. `env.sh` redirects them to `~/.cache/*-disk`. Don't edit the user's global profile.
- `uv sync` with low parallelism (WSL has ~13 GB RAM, often <5 GB free):
  `UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 uv sync`.
  torch comes from the cu128 index (needed for the RTX 5070 Ti, sm_120).
- GPUs: **torch `cuda:0` = RTX 5070 Ti 16 GB** (main runs, bf16). **`cuda:1` = RTX 2070 8 GB** (no bf16: use fp16;
  side evals/diagnostics). `nvidia-smi` numbers them the other way round.
- RAM is the tight resource: checkpoints are ~5 GB, so save them per tensor/streaming, never as one big CPU copy.
- The Kaggle CLI runs via `uvx --with six kaggle` (the wheel is missing `six`).
- **Black-pixel NaN trap:** black pixels are exactly 0 and stay 0 through the net; RMSNorm's 1/√eps = 1e3 derivative
  at 0 compounds to inf → NaN weight grads. `build_model` installs `stop_grad_on_dead_pixels` (forward unchanged).
  Any other way of building the model must call it too.
- **Stopping background runs:** never `pkill -f <pattern>` (matches its own shell). Kill by PID, and kill the
  sweep *loop* (or its process group), not only its parent shell, or it starts the next branch.
  `pgrep -f` has the same trap for finding or watching a run: it matches the asking shell too (a watcher once
  never noticed a dead queue). Take the PID from `ps -eo pid,pgid,args` and watch it with `kill -0 <pid>`.
- WSL's root disk is an `ext4.vhdx` on C:; `df /` shows its virtual size, not real free space. Check C: from
  Windows (`powershell.exe ... Get-Volume C`). Compact with `scripts/windows/compact_wsl.ps1` (admin).
- **Page cache is Windows RAM.** Linux fills all spare VM memory with file cache, and vmmem holds it while a run
  keeps reading (`autoMemoryReclaim` only acts when idle); Windows has 32 GB, the VM up to 20. Single-use files are
  dropped from the cache after use (`sparsify.oscache.drop_page_cache`): packed samples (`posix_fadvise` per read),
  checkpoints after save (fsync first) and load; `train.py` memmaps (`MemmapImages(drop_cache=True)`) after each
  eval pass (−2.9 GB between evals, ~1 s re-read). Resume/branch skips the pretrained Gemma load. Diagnostics
  that loop over holdout many times keep the default (cached). Check with `free -m`, `fincore <file>` (reliable
  for our files, nonsense for some /usr libs). A training run then holds ~4–5 GB: main ~2 GB (heap, CUDA libs),
  10 workers ~0.22 GB PSS each (copy-on-write from main).
- **WSL caps total pinned host memory at ~700 MB** (a single ≥ 300 MB pin fails once the cache holds the rest).
  All loaders are unpinned (the budget varies; overlapping runs exhausted it at bs 64). Inductor's autotuner
  also pins backups of mutated buffers when GPU headroom looks small; call `evaluate.autotune_headroom()` before
  the first compiled call in a fresh process (eval-only scripts, `eval_at_start`).

## Commands

```bash
source scripts/env.sh
uv run python scripts/check_env.py [--model]     # GPUs, caches, RAM, disk, ImageNet, Kaggle creds; --model = load + forward
uv run pytest                                    # all tests
uv run pytest tests/test_x.py::test_name -x      # single test
uv run ruff check . && uv run ruff format .
bash scripts/get_imagenet.sh                     # throttled, resumable Kaggle zip download (RATE=30M default)
uv run python -I scripts/pack_imagenet.py --zip data/downloads/imagenet-object-localization-challenge.zip  # → data/imagenet/*.bin, resumable
uv run python scripts/train.py --config configs/smoke.yaml [--resume latest] [--set key=value ...]
uv run python scripts/train.py --config configs/finetune.yaml --init runs/ft/ckpt/step_X_baseline \
    --set run=br_x train.steps=4000 optim.weight_decay=0.01   # branch: same data stream, new hparams
#   resume a branch: the same command + --resume latest
bash scripts/sweeps/step2_branches.sh [br_wd br_drop ...]   # 2.6 branch queue (no checkpoints: a kill restarts the branch)
uv run python scripts/summarize.py runs/br_* [--last 5]     # eval table + train-loss/grad-norm/speed per run
uv run python scripts/predecode.py --split holdout [--crop-pct C]               # eval memmap
uv run python scripts/predecode.py --split train --per-class 10 --seed 1 [--crop-pct C]  # → train10pc
uv run python scripts/linear_probe.py --per-class 50 --crops 0.875 0.95 1.0     # frozen-encoder probe → head.pt
uv run python scripts/eval_ckpt.py --ckpt runs/<run>/ckpt/<step> --split holdout train10pc val
uv run python scripts/probe_mnv5.py              # param breakdown, GMACs, train/eval throughput benchmarks
uv run tensorboard --logdir runs
uv run python scripts/plot_curves.py runs/ft runs/ft_weak runs/ft_long --out <png> [--ru]  # log-y loss, runs stitched
uv run python scripts/diag.py grads|stats|calib|utility|linearity|plot-linearity --ckpt <dir> --out runs/diag/<tag> ...
#   step 3 diagnostics (usage in the script docstring); dry run of all subcommands: runs/diag/dry78k.sh (2070)
```

**Pruning start** (step 3.0 result): `runs/ft_long/ckpt/step_00150000_prune_start` (holdout 84.30 %, loss 0.6555),
weak aug (`configs/finetune_weak.yaml` → `finetune_long.yaml`: RandAugment m3, no mixup, no random erasing, label
smoothing 0.1, kept for pruning), lr 3e-5 constant. Branch pruning runs from it with `--init`. Old start
(step 2): `runs/ft_weak/ckpt/step_00078000_prune_start`. Diagnostics of the start: `runs/diag/ft_long_150000/`
(+ the fuller set on `ft_long_120000/`). wdw belongs to the **smoothed** objective: measure linearity/utility on
holdout smoothed CE (`diag.py ... --smoothing 0.1`); on plain CE its sign carries no information.

## Post-audit restart and live pruning (2026-11-20)

The frozen audit finished (468 cases): `docs/plans/step4-restart.md` records its results and the completed
restart trials. Historical EMA is not used to select weights. Validate every selected original weight before
applying a named selection, and never repeat it on resume. Automatic holdout loss/top-1 limits checkpoint and
stop a branch. Keep the old `prune1b` paused; the current campaign branches from the accepted restart, not it.

Read the top of `report.md`, `/mnt/d/efficient-nn-runs/fast_173k/settings.json`, and its `accepted.json` (when
present) for the current state. The exploratory `scripts/fast_pruning.py` run starts from the accepted
step-173000 checkpoint at `/mnt/d/efficient-nn-runs/fast_anchor_173k/cut/ckpt/step_00173000`. It collects a
fresh 400k-image training gradient, applies a positive-wdw cut, and fine-tunes with an absolute holdout floor;
the live settings can change between cycles. Inspect the actual child process and metrics before treating the
campaign as active or a cycle as accepted. The RTX 2070 side diagnostic is independent of the main run. The
target is at least 20x compression with measured quality, not 20x assumed from the configured cycle count.

## Model loading

No ImageNet head exists for MobileNetV5. Load the Gemma 3n encoder weights into the timm classifier; only
`classifier.weight/bias` (2048→1000) stay missing and must be trained:

```python
enc = timm.create_model("mobilenetv5_300m.gemma3n", pretrained=True)
model = timm.create_model("mobilenetv5_300m", num_classes=1000)
model.load_state_dict(enc.state_dict(), strict=False)
```

Preprocessing: mean 0 / std 1 (pixels in [0,1]), bicubic. We train at 224.
- 99.5% of the 296M params are 1×1 convs.
- Norms are RMSNorm2d, plus LayerScale.
- Fast path is bf16 autocast + channels_last + `torch.compile` + grad checkpointing: ~150 img/s train, ~760 img/s eval.

## Architecture (`src/sparsify/`, being ported from `ITMOSeminar.ipynb`)

- `train/`: `loop.train` is step-based; prune/defrost/eval/checkpoint are `Hook(every, fn, offset)`s
  (`hooks.standard_hooks`). `state.build_state(cfg)` builds everything; configs are YAML with `base:` inheritance and
  `--set a.b=v` overrides (`config.py`).
  - All randomness and the data position are functions of (seed, step): `seed_step` per step, per-sample seeds
    from (seed, epoch, index), `EpochSampler` starts mid-epoch. So a checkpoint needs only component state_dicts +
    `step` (`checkpoint.py`, one file per component, atomic rename, rotation). Resume is bit-identical on CPU
    (tested); on GPU up to cuDNN nondeterminism.
  - Logs: `runs/<run>/metrics.jsonl` + TensorBoard `runs/<run>/tb`. Results go to `docs/experiment-log.md`.
  - **Every checkpoint load re-applies the config's optimizer hparams** (`state.apply_hparams`: lr × per-group
    `lr_scale` from `optim.layer_decay`, wd, betas, eps, scheduler `base_lrs`); otherwise the saved values win.
    Optimizer groups are always one per (depth unit, kind), so `layer_decay` can change on a branch.
  - Eval hook: `data.eval_splits` memmaps (holdout = primary, train10pc), logs `gap`; `tracker` (saved in
    meta.json, reset on `--init`) drives `save_best` (hard-linked `step_X_best`) and `patience` early stop.
    `checkpoint.tag()` hard-links any checkpoint under a tag (survives rotation, no copy).
  - `init.ckpt` / `--init`: branch from another run's checkpoint, keeping its step; `train.steps` counts from it.
    `init.damage: magnitude:<f>` masks the per-tensor smallest-|w| fraction (`pruning/damage.py`, step 2.5 b).
- `pruning/`:
  - fp32 EMA `GradientsCollector`.
  - `HaltWeights`: persistent bool mask (True = pruned), re-zeroed after every `optimizer.step`; uint8 protection
    countdown (in prune ticks) for freshly defrosted weights. Adam moments of pruned weights are kept.
  - `select.select_budget`: exact global budgeted selection, one tensor at a time via a log-histogram (scores may be
    callables, so nothing model-sized is materialized). Used by pruner and defroster.
  - `SignedPruner`: separate + and − Σwdw budgets per tick, smallest |wdw| above `noise_floor` first.
  - `Defroster`: restores ≈ ratio × removed, ranked by expected one-step AdamW gain lr·g·m̂/(√v̂+eps).
- `data/`:
  - `PackedImageNet` (`data/packed.py`) reads `data/imagenet/{train,holdout,val}.bin` written by
    `scripts/pack_imagenet.py` straight from the Kaggle zip (train/holdout short side 288 q90; val = original
    JPEG bytes). timm transforms, with optional **deterministic augmentation**: per-sample seed from
    (seed, epoch, index), mixup/cutmix seeded per step.
  - `GpuBatch` does /255, channels_last, random erasing and mixup/cutmix on the GPU (workers ship uint8).
  - Pre-decoded uint8 memmaps (`memmap.MemmapImages`, `scripts/predecode.py`), named `<split>_<size>_c<crop>`:
    holdout, train10pc (10 img/class of train, seed 1; for train accuracy). Val goes through the packed loader.
- `diagnostics/`:
  - Gradient dumps; |wdw| histograms by decade.
  - Stratified true utility: Δloss from zeroing one weight, sampled per |wdw| decade and sign.
  - ± linearity-boundary curves; augmentation-noise per cohort; per-layer survival.
- `configs/`: YAML experiment configs. `runs/<name>/`: checkpoints, TensorBoard logs, figures (gitignored).

## Invariants that must not be broken

- **Never prune RMSNorm weights or LayerScale gammas.** Zeroing them kills whole channels. Biases are
  excluded too. Sparsity is counted over conv + linear weights; compression = total / nonzero.
- Gradients and wdw are collected and stored in **fp32**, even when the forward pass is bf16. The lecture
  saw fp discretization in wdw below ~1e-7.
- wdw is **signed**: wdw > 0 means removal should lower the loss. Budgets are sums of wdw, not counts or
  percentages.
- **Data splits**:
  - official val is **final test only**;
  - tuning, true utility and linearity curves use the `holdout` split (10 img/class, packed separately
    from train, never in `train.bin`);
  - training must exclude the holdout.
- Pruning runs **with fine-tuning**, labels only (no distillation), augmentation on. No pruning-only mode.

## Conventions

- Docs and code are in English. Messages to the supervisor are in Russian, in the user's voice.
- **Git workflow (user's request, 2026-11-11):** one branch per roadmap step (`step-2`, `step-3`, …); commit each
  finished sub-step (code + its tests + experiment-log/checklist update) with a message naming it
  (`step 2.8: …`); merge into `main` when the step's exit criteria are met. Tests green and ruff clean before
  every commit. No pushes (no remote) unless asked.
- Data, checkpoints and weights are gitignored (`*.pt`, `*.safetensors`, `*.npy`, …). Several development sessions may
  share this tree: check `git status` before committing and commit only finished work.
- Downloaded archives are untrusted: keep them in `data/downloads/` and run readers with `python -I`.

## Autonomy and task phases

- ChatGPT/Codex is the primary development agent. Complete authorized work yourself; do not depend on Claude, a supervisor agent, or an automatic planner/implementer/reviewer chain. Delegate only when explicitly requested or required by applicable instructions.
- Respect the user's phase: planning, implementation, then optional corrections. A request for a plan authorizes investigation and a reviewable plan, not implementation. Once implementation is requested or the plan is approved, execute the entire agreed scope without asking for approval at each step. Correction requests authorize implementing and verifying those corrections.
- Start implementation with a proportionate checklist of acceptance criteria. Work through it, run relevant checks, fix failures, and verify every criterion before claiming completion. Distinguish completed, failed, and unverified items honestly.
- Work autonomously until the authorized task is complete. A status message, completed subtask, recoverable failure, context compaction, or long-running command is not a reason to end the run. Never finish with an offer to continue work you can already do.
- Resolve routine ambiguity with a reasonable assumption, continue, and mention material assumptions in the final report. Diagnose errors, try supported alternatives within permissions, and continue independent work while a dependency is blocked. Never bypass an access denial or security control.
- Pause dependent work only for a critical blocker requiring unavailable user input (credentials, access, or a decision materially changing the goal), or an irreversible/external action without specific authorization (sending messages, payments, deleting user data, publishing). Prepare a concrete reviewable result before asking. Existing specific authorization remains valid; generic "continue" or "next" does not authorize a new external or destructive action.
- Keep intermediate chat updates to one short status line and continue without waiting for a reply. The final response reports the outcome, verification, and any real unresolved blockers. Do not stop implementation merely because a workflow skill suggests an additional plan approval or routine checkpoint already covered by the user's authorization.
- Preserve unrelated changes. Read current sources and Git status, stay within scope, and leave a concise durable handoff when needed; compaction does not cancel the task.

## Problem-to-result loop

This loop is distilled from the Claude project sessions of 2026-11-08 through 2026-11-16. Apply it to the
user's actual request, including complaints that imply a correction. Keep the loop short enough to act while
the main experiment runs.

1. **Translate the request into an observable outcome.** Recheck the supervisor's verbatim answers, the current
   plan, and any explicit user constraint. State the acceptance criterion and the next concrete action. For a
   timed numerical target such as 20x compression, calculate the required net removal per hour and compare it
   with the observed rate; revise the schedule early when it misses. Do not substitute a plan, a status report,
   or a side experiment for an authorized launch or fix.
2. **Reconstruct the live state before changing it.** Read the latest logs, metrics, process tree, GPU use,
   checkpoints, configuration, Git status, and relevant code. Distinguish an active child process, startup or
   compilation, a slow stage, a clean exit, and a crash. Report the exact step and last valid artifact; do not
   infer progress from an idle parent process or a queued callback.
3. **Find the limiting cause and choose a discriminating test.** Use the failure trace or measured trend to form
   a specific hypothesis. Estimate its time and resource cost, change the fewest coupled variables practical,
   and state what result would confirm or reject it. Compare against an unchanged branch when the effect would
   otherwise be ambiguous; use a cheaper diagnostic first when it can answer the same question.
4. **Execute and verify the first real unit of work.** Make the change, launch or resume the authorized run,
   then check that the intended process consumed the intended checkpoint and settings and completed its first
   batch, prune tick, or evaluation. Keep a recoverable checkpoint and note the PID, log, and output location.
5. **Measure, decide, and continue.** Compare quality, compression, throughput, and resource use with the
   pre-change baseline and the agreed gate. If quality deteriorates, reduce or revise the cut from a known good
   checkpoint; if the change helps, keep the useful pace. Run independent diagnostics on the 2070 when they do
   not slow the 5070 Ti. Avoid repeatedly paying for a full control run or a full gradient pass when existing
   evidence supports a smaller, faster next test.
6. **Close the loop in durable records.** Record the hypothesis, exact settings, measured result, decision,
   next trigger, and rollback point in the experiment log or report; update checklists and commit finished work
   under the repository rules. A watcher or callback is only a notification path: verify its delivery and keep
   monitoring the real process. Do not leave the GPU idle after a recoverable failure or a completed subtask
   when the next authorized action is clear.

## Waiting and polling

- Prefer completion notifications, event-driven waits, or a single blocking wait over repeated status calls. Never poll commands, terminals, jobs, or agents every second (1000 ms) by default.
- For long jobs, use the longest appropriate wait supported by the actual tool and higher-priority responsiveness rules. Prefer about 30 minutes (1800000 ms) or longer when supported and suitable; otherwise use the tool's supported maximum. Never pass an out-of-range timeout or invent a longer wait than the tool permits.
- A blocking wait timeout should return early on completion. If only snapshot polling exists, use a coarse interval matched to expected runtime, back off when unchanged, and shorten it only for a concrete need such as an imminent failure or interactive input. Do not simulate a long wait with a rapid loop of short tool calls.
- Keep the same process/session handle and resume waiting on it. Do useful independent work while it runs; do not restart the job, add redundant watchers, or end the task just because the first wait yielded. Check exit status and final output before reporting success.

## Instruction maintenance

- Write and maintain AGENTS.md files in English. Preserve exact names, paths, and original-language quotations when necessary. Follow the user's language for conversation and project-specific language rules for other documents.
- AGENTS.md is canonical. CLAUDE.md is a compatibility pointer only; migrate useful rules here rather than maintaining conflicting copies. Historical Claude/worker protocols do not assign the primary agent a subordinate role.
