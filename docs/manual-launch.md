# Foreground pruning trial · operator checklist

**Paused on 19 November.** The secondary 0.003 cut has a complete 167000 checkpoint. Its historical control saved step 166750 after an interrupt. The last accepted cut is at 164000. Each command below is a separate human decision and exits after one job. The two new configs describe a controlled experiment. The larger positive budget is a project proposal.

## What the instructor asked for

| Source | Consequence for the launch |
|---|---|
| [Initial questions](../starters/supervisor-questions.md) and [9 November answer](../starters/supervisor-answers-2026-11-09.md) | Fine-tune with labels and augmentation. Validate healthy and damaged baselines, compare augmentation seeds by cohort, examine outliers by signed score decade, and measure both signs on the exact eligible cohort. For continuous pruning use batch-based ticks, remeasure boundaries, protect newly defrosted weights and revisit regularization mid-run. The instructor described restore/remove ratios of about 0.5, 0.75 and 0.9 across stages as his experience. |
| [Baseline report](../starters/reports/2026-11-12/report.md) and [13 November answer](../starters/supervisor-answers-2026-11-13.md) | The dense training continued from 78k to 150k. Report train and holdout loss together on a logarithmic axis. The 10k holdout is suitable for estimating the linear region. Disclose the 288-pixel JPEG re-encoding when comparing accuracy, and study protection on/off when testing defrost. |
| [16 November update](../starters/supervisor-update-2026-11-16.md) and [instructor reply](../starters/supervisor-answers-2026-11-16.md) | Prioritize preserving accuracy. Test a single cut on a healthy checkpoint, measure recovery time, show both signed curves with actual versus predicted loss at the cut budget, share a baseline for his outlier test, and profile the bottleneck. Layer targeting and unsigned sub-floor cuts were suggestions for later experiments. A slower regime that retains accuracy is a valid result. |
| [Reply draft](../starters/reply-2026-11-16/message.md) and [Telegram text](../starters/reply-2026-11-16/telegram.txt) | These are our proposed follow-ups. The baseline and loading recipe exist in the [local package](../runs/export/mnv5_baseline_2026-11-16/README.md). The text has a link placeholder, so delivery and instructor approval remain unverified. |

At 164000 the proposed positive cut predicts −0.03162 smoothed loss and actually gives −0.001917, about **6% of the predicted benefit**. Plain holdout loss increases by 0.005474. This makes the cohort a recovery experiment. The latest two-sign curve is from 161000. The 164000 curve covers positives only. A negative budget or a repeating schedule needs evidence on its own current cohort. The audit tested the historical EMA explanation and found objective and numerical limitations as well. [Two-sign curve](</mnt/d/efficient-nn-runs/20261119/scale_161000/linearity_scale.png>) · [164000 positive curve](</mnt/d/efficient-nn-runs/20261119/campaign03_probe/cycle_01/linearity_large_full.png>)

The project brief asks for an accuracy–compression study of MobileNetV5. The November 9 reply treats 20× as an expectation and explicitly allows an intermediate result. The Friday target came from our schedule. The November 17 frozen audit is recorded in the project notes. The latest verbatim instructor reply found in the workspace is dated November 16. [Project brief](../starters/project-desc.md) · [Frozen audit](plans/step4-gradient-audit.md)

At 161000 and a sum of 0.01, the measured smoothed loss changes on the actual above-floor cohorts were −0.001806 for positive scores and +0.006879 for negative scores, about 18% and 69% of their respective first-order predictions. Below-floor weights were measured separately on the older 432k checkpoint. Keep those measurements attached to their checkpoint and objective in any instructor-facing comparison.

## Manual sequence

Run the commands from the repository root on the project WSL host. Start each shell with:

```bash
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=GPU-2517c6d1-5f5f-8406-5f85-b290e239c548
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,memory.free --format=csv
uv run python scripts/check_manual_trial.py
```

- [ ] Review the GPU and preflight output. Reserve 12 GiB free GPU memory and 24 GiB on D: for this trial. Preflight checks the selection digest, source, gradient record and required data paths. The trainer checks the individual names, indices and original weight values before masking. Use fresh output directories for new branches.
- [ ] **Finish the old comparison if desired.** Resume the saved 166750 control in the foreground. Its original endpoint stays 167000. Inspect the three paired points and both checkpoints with the read-only command below.

```bash
uv run python -u scripts/train.py --config configs/manual_resume_control_166k.yaml --resume latest
uv run python -c 'import sys; from pathlib import Path; sys.path.insert(0,"scripts"); from pruning_pilot import check_recovery; print(check_recovery(Path("runs/campaign03_recovery_cut"), Path("runs/campaign03_recovery_control"), 167000))'
```

- [ ] **Reference.** Start the control when ready. It inherits the masks and Adam state of the accepted cut at 164000. Review its full holdout trace for absolute stops and verify the 166000 checkpoint.

```bash
uv run python -u scripts/train.py --config configs/manual_control_164k.yaml
```

- [ ] **One cut.** If the reference is healthy, start the sibling below. Verify exactly one damage event at 164000 for 2,525,156 weights. The run uses the same deterministic data stream, weak augmentation, smoothing 0.1, learning rate 3e-5 and batch size 64. The positive sum budget is 0.0316228 above a 1e-8 floor. The mask stays fixed through recovery. The operator can interrupt with Ctrl-C, wait for the checkpoint, then resume the chosen config with `--resume latest`.

```bash
uv run python -u scripts/train.py --config configs/manual_cut_164k.yaml
```

- [ ] **Decide.** Both branches evaluate every 250 steps. Any safety stop (loss above 0.70 or top-1 below 82%) ends the trial for review. Record all eight post-cut evaluations, the first recovery window, and any subsequent deterioration. The final three pairs must each meet the predeclared loss and accuracy limits, with both endpoint checkpoints complete. Inspect the curves relative to dense 150k as well as the sibling control. The thresholds and 2,000-step window are project choices.

```bash
uv run python scripts/check_manual_trial.py --results 166000
```

- [ ] On an isolated paired miss with both absolute guards intact, the operator can extend each branch once by running its original config with `--resume latest --set train.steps=3000`. Run `uv run python scripts/check_manual_trial.py --results 167000` to compare the final three pairs. Stop on a second miss. Any further cut or choice of a smaller budget is a new human decision.
- [ ] If recovery holds, report the accepted sparsity, elapsed hours including control and recovery, and train/holdout accuracy. Before a main repeating launch, review fresh signed boundaries, an appropriate tick interval, the restore/remove schedule and protection study. Use selected checkpoints for the final train/official-validation accuracy versus compression curve and identify where accuracy begins sustained decline. Keep the baseline package available for the instructor to test independently.
