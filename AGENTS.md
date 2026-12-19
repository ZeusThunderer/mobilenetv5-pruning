# AGENTS.md - Efficient NN

Canonical development instructions for the primary ChatGPT/Codex agent.

## What this is

ITMO "Efficient NN" course project (supervisor V. Goloshchapov): extreme **unstructured pruning of
MobileNetV5-300M on ImageNet** with the signed **wdw = w·dL/dw** criterion, masking and defrost.
The Python package is `sparsify`.

Read the sources that match the task before non-trivial work.

- For experiment planning, use the current schedule and phases. Follow the supervisor's guidance in §1 when
  older plans differ, and compare measured pruning rates with the current time budget. See [docs/work-plan.md](docs/work-plan.md).
- For roadmap work, use the matching `docs/plans/step<N>-*.md` and update its checklist as work lands.
  See [docs/plans/roadmap.md](docs/plans/roadmap.md).
- For method and diagnostic work, use the lecture summary and relevant course material in `starters/` (gitignored).
  The reference implementation is `starters/slides-and-notebooks/ITMOSeminar.ipynb`. The supervisor's verbatim
  Russian replies are in `starters/supervisor-answers-*.md`. See [docs/research-brief.md](docs/research-brief.md).

## Environment (non-obvious, required)

- **Always `source scripts/env.sh` first** (before `uv`, `python`, HF or torch.compile). It keeps ML caches
  off the RAM-backed mount. Leave the user's global profile unchanged.
- `uv sync` with low parallelism (WSL has ~13 GB RAM, often <5 GB free):
  `UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 uv sync`.
  torch comes from the cu128 index (needed for the RTX 5070 Ti, sm_120).
- GPUs: **torch `cuda:0` = RTX 5070 Ti 16 GB** (main runs, bf16). **`cuda:1` = RTX 2070 8 GB** (fp16).
  Verify device mapping before launch and honor the operator's current reservations.
- RAM is the tight resource: checkpoints are ~5 GB, so save them per tensor/streaming, never as one big CPU copy.
- The Kaggle CLI runs via `uvx --with six kaggle` (the wheel is missing `six`).
- **Black-pixel NaN trap:** black pixels are exactly 0 and stay 0 through the net; RMSNorm's 1/√eps = 1e3 derivative
  at 0 compounds to inf → NaN weight grads. `build_model` installs `stop_grad_on_dead_pixels` (forward unchanged).
  Any other way of building the model must call it too.
- **Run control:** identify the actual child and sweep loop or process group by PID. Avoid pattern-based
  `pgrep -f` and `pkill -f` for supervision. Check recent metrics or checkpoint progress as well as liveness.
- Check actual Windows volume headroom before large writes to WSL's root. Keep training loaders unpinned.
  Call `evaluate.autotune_headroom()` before the first compiled evaluation in a fresh process.
- Read [WSL and run operations](memory/operations/wsl-and-runs.md) for setup, troubleshooting, and measured resource costs.

## Commands

```bash
source scripts/env.sh
uv run python scripts/check_env.py [--model]     # GPUs, caches, RAM, disk, ImageNet, Kaggle creds; --model = load + forward
uv run pytest                                    # all tests
uv run pytest tests/test_x.py::test_name -x      # single test
uv run ruff check .
uv run python scripts/train.py --config configs/smoke.yaml [--resume latest] [--set key=value ...]
```

See [training, data and diagnostics commands](memory/operations/commands.md) and the entry points in `scripts/`.

## Post-audit pruning

- Start with the most recently recorded status, run paths, and accepted checkpoint. Check the campaign's
  `settings.json` and `accepted.json` when present. Verify the actual child process and metrics before
  reporting activity or acceptance. See [report.md](report.md) and [docs/experiment-log.md](docs/experiment-log.md).
- Keep `prune1b` paused and resume any paused campaign only with operator authorization. Base new campaign
  cuts on the accepted checkpoint. The 468-case audit and completed restart trials are recorded in
  [docs/plans/step4-restart.md](docs/plans/step4-restart.md).
- For the exploratory `scripts/fast_pruning.py` campaign, use fresh training gradients to select positive-wdw
  cuts and check the effective settings for each cycle. Validate every selected original weight before applying
  a named selection. Apply each selection exactly once, including across resumes. Fine-tune with automatic
  holdout loss and top-1 limits that save a checkpoint and stop the branch when triggered. Measure progress toward
  at least 20x compression using observed compression and holdout quality.

## Code and experiment references

- Use [`build_model`](src/sparsify/models/mnv5.py) to load the Gemma 3n encoder and train the ImageNet head.
  See the [code map](memory/operations/code-map.md) for architecture, checkpoint and data-flow details.
- Check the [experiment log](docs/experiment-log.md) and [research memory](memory/research/pruning.md)
  for historical baselines and diagnostics. For linearity and true utility, evaluate the objective that
  produced wdw. For the smoothed pruning recipe, use smoothed holdout CE with the matching smoothing.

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
- **Git workflow (standing authorization, 2026-11-11):** Work on `step-N` and make a local commit for each
  verified, finished sub-step without waiting for a separate commit request. This includes finished
  documentation and experiment milestones. Include the associated tests and experiment-log or checklist
  changes when applicable. Use `step N.M: …` or a message that identifies the roadmap step and milestone.
  Pass the project tests and Ruff before committing. Check Git status and the staged diff, include only
  the authorized changes, and verify the commit hash before reporting completion. Preserve concurrent or
  unrelated changes. If the Git directory is protected, use the supported approval path when available
  and report any remaining commit blocker. Merge into `main` when the step's exit criteria are verified.
  Push only if the operator explicitly asks.
- Data, checkpoints, weights and `memory/` are gitignored.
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

Use this loop for training, pruning, and diagnostic work. Apply the latest operator instruction, including
corrections to ongoing experiments.

1. Define the measured outcome from the current plan, supervisor guidance and operator constraints.
2. Confirm the accepted checkpoint, actual child, last metric, effective settings and resources before acting.
3. Test the limiting cause with the cheapest comparable experiment. Verify the first real training, cut or
   evaluation event after a launch or resume.
4. Compare quality and accepted net removals per occupied hour with the gates and remaining compute budget.
   Carry out the next authorized action and preserve a rollback checkpoint.
5. Record the decision, evidence and next trigger in the experiment log or report. Update the checklist,
   project memory and scoped Git commit at meaningful milestones.

See [experiment execution and recovery](memory/workflow/experiments.md) for case-based detail.

## Waiting and polling

- Keep the same handle. Prefer completion events or supported blocking waits, with coarse, backed-off
  checks when only snapshots are available. Verify notification delivery, worker results and exit status.
- For unattended runs, verify continuity at the requested boundary, including the actual worker, its
  durable cursor and the restart path. Keep work in scope through transient failures and wait timeouts.

## Project memory

- Use `memory/` at the project root. Start with [its index](memory/README.md) and read the relevant
  notes when starting, resuming or recovering context after compaction. Verify consequential claims
  against current sources, Git or run artifacts. Use the tracked records and scripts if memory is absent.
- At meaningful milestones, maintain the relevant notes with verified findings, decisions and unfinished
  work. For substantial handoffs, reconcile the current state, repair stale guidance and merge duplicate
  notes. Keep formal results and checklists in the tracked records, and keep raw chat history out of memory.

## Instruction maintenance

- Write and maintain AGENTS.md files in English. Preserve exact names, paths, and original-language quotations when necessary. Follow the user's language for conversation and project-specific language rules for other documents.
- AGENTS.md is canonical. CLAUDE.md is a compatibility pointer only; migrate useful rules here rather than maintaining conflicting copies. Historical Claude/worker protocols do not assign the primary agent a subordinate role.
