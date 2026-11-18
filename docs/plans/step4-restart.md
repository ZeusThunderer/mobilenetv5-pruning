# Step 4 restart: measured cuts and recovery

Status: prepared for review; do not launch until settings are approved.

## What the completed audit supports

The frozen 150k audit completed 468 cases. Restored-baseline deltas were exactly zero. A full augmented
train epoch, a matched smoothed holdout gradient, fresh fixed-weight EMA and historical EMA were compared.
Historical EMA is not a reliable current-gradient reference: for full-train |wdw| in [1e-6,1e-5), sign
agreement was 40.3%, versus 94.3% for fresh EMA. This implicates gradient estimation/history but does not
isolate weight drift from precision, sampling or objective differences.

| Positive selector / requested sum | Weights | Predicted holdout Δloss | Measured holdout Δloss |
| --- | ---: | ---: | ---: |
| Full train / 1e-7 | 9 | +4.660e-6 | +4.696e-6 |
| Full train / 1e-4 | 9,992 | -2.332e-5 | +2.982e-5 |
| Full train / 1e-3 | 99,278 | -7.209e-4 | -1.843e-4 |
| Fresh EMA / 1e-3 | 99,139 | -7.533e-4 | -3.215e-4 |
| Historical EMA / 1e-3 | 99,220 | +4.813e-5 | +5.674e-4 |

These are absolute **smoothed loss** deltas, not accuracy changes. Train and holdout remain poorly aligned
near the floor (sign agreement 53.4% in [1e-8,1e-7)). Holdout-selected 1e-6 also deviated substantially:
predicted -9.90e-7, actual -7.91e-6. Fractional cuts were not uniformly linear, so neither a universal
sign/indexing bug nor complete numerical correctness has been established. Baseline-repeat equality alone
cannot bound finite-difference error. The dead-pixel backward hook remains an audit target if needed.

## Proposed first trial

Return to the healthy dense 150k checkpoint. Reuse **full-train-selected** cohorts from the completed audit,
not historical EMA. Holdout is used for evaluation, not to rank or filter individual weights. Keep the
known recipe: lr 3e-5, weak augmentation, smoothing 0.1, dropout 0.2, weight decay 0.05 and Adam betas unchanged.
Three independent branches start from the same checkpoint and data position:

1. Uncut control: 2,000 fine-tuning steps.
2. One positive cut with sum 1e-4 (~10k weights), then 2,000 recovery steps.
3. One positive cut with sum 1e-3 (~100k weights), then 2,000 recovery steps.

No subsequent cuts, negative cuts, defrost or compression controller in these branches. Frozen masks persist
through optimizer updates and resume. The existing EMA may continue collecting for logging/checkpoint
compatibility, but it cannot select weights. Immediate pre-recovery evaluation occurs after the cut; the
control gives the uncut reference. Checkpoints every 1,000 steps, final checkpoint and evaluation every 250.
A holdout plain-CE loss above 0.6755 or top-1 below 0.833 stops and checkpoints that branch automatically.
These are proposed safety limits relative to dense CE 0.6555/top-1 0.843, not smoothed-audit thresholds.
No branch launches another automatically. Resume uses the same config plus `--resume latest` and never reapplies
its initial cut. Use distinct run names; never restart an existing run without resume.

Estimated compute: ~50 minutes of training plus startup/eval/checkpoint overhead per branch, roughly 3–4 h
total. This is a small regime trial, not a claim of useful compression: 100k of 296M weights is only 0.034%.

## Checklist

- [x] Analyze complete audit; record numerical/objective limitations and EMA disagreement.
- [x] Prepare exact named-selection loading with pre-mutation validation and resume protection.
- [x] Prepare control and two cut configs; disable all automatic pruning and defrost.
- [x] Add automatic loss/top-1 stop checks, CPU tests and commands.
- [ ] User approves the proposed trial settings and launch.
- [ ] Run control, inspect its trajectory and guard before running cut branches.
- [ ] Run each cut separately; compare loss/top-1 at matching steps with the control.
- [ ] Measure recovery time: return to within control +0.005 CE for three consecutive evals, without sustained
      top-1 loss exceeding 0.5 percentage points. Top-1 on 10k is noisy; prefer the full trajectory.
- [ ] If guards trigger, inspect and propose a smaller cut/longer recovery rather than ramp automatically.
- [ ] If recovery is acceptable, prepare a 10–20k-step iterative pilot: refresh gradients at current weights,
      cut once, allow measured recovery, remeasure. Explicit approval before changing settings.
- [ ] Separately test unsigned sub-floor cuts, then defrost, once the positive-only path is understood.

## Launch commands (each requires the user's go)

```bash
source scripts/env.sh
uv run python scripts/train.py --config configs/restart_control.yaml
uv run python scripts/train.py --config configs/restart_cut_small.yaml
uv run python scripts/train.py --config configs/restart_cut_large.yaml
# Resume the selected branch, without repeating the initial cut:
uv run python scripts/train.py --config configs/restart_cut_large.yaml --resume latest
```

Artifacts: `runs/restart_control`, `runs/restart_cut_small`, `runs/restart_cut_large` (metrics, TensorBoard,
checkpoints). Original dense/pruned checkpoints and audit dumps remain untouched. No official-val evaluation.

## Overnight pilot

`scripts/pruning_pilot.py queue --after-pid <large-cut launcher PID>` waits for the large-cut process
and requires a complete checkpoint at 152000. At the last three holdout evaluations, the large-cut branch
must remain within +0.005 plain CE and -0.5 percentage points of the control at the same steps.

The queue runs up to five cycles, each starting from the previous recovered checkpoint. It collects a fresh
gradient on 400,000 training images at fixed weights, using the weak augmentation recipe and smoothing 0.1.
It then masks up to 100,000 live non-stem weights with positive wdw, using a sum budget of 1e-3 and a floor of
1e-8, and gives the network 2,000 recovery steps. Each cycle uses the existing absolute holdout stop limits.
At the end of each cycle, loss and top-1 also have to stay within +0.005 CE and -0.5 percentage points of
the large-cut endpoint, so deterioration cannot compound across cycles.

The queue checks disk space and free VRAM before each cycle and retains one checkpoint per cycle.
Logs and selections go to `runs/pruning_pilot/`; per-cycle training metrics and checkpoints are in
`runs/pruning_pilot_01/` through `runs/pruning_pilot_05/`. A failure or quality stop ends the queue.

## Paired recovery outcome and continuation, 2026-11-18

The first pilot cycle initially stopped at step 153250 because plain CE exceeded 0.6755. A subsequent
paired recovery experiment continued to 154000 with absolute stop limits 0.70 CE / 0.82 top-1.
At the endpoint the pruned branch measured CE 0.665296 and top-1 0.8421, versus CE 0.661328 and top-1 0.8439
for the no-new-cut control. All last three paired evaluations passed the recovery criteria.
The control also showed the earlier loss spike, so a fixed ceiling of 0.6755 stopped recovery prematurely.

Acceptance checklist for the continuation:
- [x] Validate paired recovery at the real 154000 checkpoints, despite the historical stop marker.
- [x] Preserve existing runs and selections when continuing.
- [x] Prepare cycles 2–5 with fresh gradients, 1e-3 positive budget, count cap 100000, and 2000 recovery steps.
- [x] Extend a matched no-new-cut control at each cycle and compare the last three evaluations.
- [x] Check safety-stop records before requiring an endpoint checkpoint.
- [ ] Complete cycles 2–5 or record a measured quality/resource stop.
- [ ] Summarize the completed pilot before selecting a longer pruning schedule.

The continuation entry point is `scripts/pruning_pilot.py continue`. Each cut and control retains the
0.70 CE / 0.82 top-1 absolute stops. The paired criterion is +0.005 CE / -0.005 top-1 at matching steps.
The control continues from its own checkpoint to preserve the same data stream. The existing historical
stop in cycle 1 is accepted only after verifying its completed paired recovery. New safety stops end the queue.
