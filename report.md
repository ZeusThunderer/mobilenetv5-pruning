# MobileNetV5 pruning decision report · 19 November 2026

**The current schedule is too slow for 8× interim compression or 20× by 20 November.** The last accepted restart checkpoint reached 1.00272× at 84.19% holdout top-1. All training is paused. A second cut reached 1.00371× and awaits one final control evaluation. The most informative next experiment is already prepared. It removes 2.53 million weights from the same starting checkpoint and needs a control branched from that same model. A five-cycle repeat of the small cut would spend several hours for roughly half a percentage point of additional sparsity.

## Where the runs stand

Pause recorded at approximately 20:42 Moscow time. Compression here means the number of eligible weights divided by the number still nonzero. It measures sparsity, rather than inference speed or checkpoint size.

| Run or checkpoint | Compression | Holdout result | Decision |
|---|---:|---|---|
| Dense reference, step 150000 | ≈1× | 84.30% top-1, plain cross-entropy 0.6555 | Reference for the restart |
| Earlier aggressive run, `prune1b` | ≈1.61× at 432000 | 78.78% top-1, loss 0.87089 at its last logged evaluation, step 430000 | Paused. This remains a real compression result with a substantial accuracy cost. |
| First enlarged cut, step 164000 | 1.00272× | 84.19%, loss 0.65915 | Accepted after 3,000 recovery steps |
| Second enlarged cut, step 167000 | 1.00371× | 84.46%, loss 0.65883 | Cut checkpoint complete. Control paused and checkpointed at 166750, with 250 steps remaining. |

The second cut removed 291,817 weights. At step 165750 its loss exceeded control by 0.007879 against a limit of 0.005. The endpoint at 166000 passed, but the protocol requires three consecutive passing evaluations. The cut then trained for 1,000 more steps with its mask fixed. Its good endpoint at 167000 is one side of that comparison. The larger 2.53-million-weight selection exists on disk and has not been applied. The two available extension pairs at 166500 and 166750 pass (loss gaps +0.003741 and +0.003691, top-1 gaps −0.28 and −0.20 percentage points). Step 167000 is unresolved.

[Experiment history](docs/experiment-log.md) · [Cut extension metrics](runs/campaign03_recovery_cut/metrics.jsonl) · [Control extension metrics](runs/campaign03_recovery_control/metrics.jsonl)

## What the research changed

The 468-case frozen-weight audit found that, in the absolute wdw range from 1e-6 to 1e-5, the gradient average carried through training agreed with the full-training-gradient sign only 40.3% of the time. A fresh average collected at fixed weights agreed 94.3% of the time. That explains the decision to refresh the gradient before selecting weights. Near the selection floor, train and holdout signs agreed only 53.4% of the time in the audited 1e-8 to 1e-7 range. A fresh gradient improves the training signal, but holdout recovery still has to be measured.

At the accepted 164000 checkpoint, the team measured the effect of zeroing each selected cohort on all 10,000 holdout images. The signed score uses the label-smoothed training objective. Plain cross-entropy is the loss used to judge recovery. Negative changes improve loss.

| Positive sum budget | Weights removed | Smoothed loss change | Plain loss change |
|---:|---:|---:|---:|
| 0.01000 | 918,073 | −0.000788 | +0.000114 |
| 0.03162 | 2,525,156 | −0.001917 | +0.005474 |
| 0.10000 | 6,083,593 | +0.015077 | +0.053037 |

The middle budget removes 8.65 times as many weights as the latest 0.003 cut. Its immediate plain-loss increase makes recovery the decisive experiment. The 0.1 budget damaged both objectives. The older 161000 checkpoint showed the same change in direction for smoothed loss between 0.03162 and 0.1. I twice started an optional 0.02 screen while the control was loading or starting training. It competed for disk reads and produced no measurement. The next decision requires recovery data for the prepared larger cut.

[Audit and restart record](docs/plans/step4-restart.md) · [Smoothed curve](/mnt/d/efficient-nn-runs/20261119/campaign03_probe/cycle_01/linearity_large_full.json) · [Plain-loss curve](/mnt/d/efficient-nn-runs/20261119/campaign03_probe/cycle_01/linearity_large_plain.json)

## Proposed change to the next run

Branch independently from the accepted **164000 cut checkpoint**. The prepared selection contains original weights from that exact checkpoint. Apply it once, after validating them, and compare with a new control from the identical cut checkpoint. The historical control shares the step and data stream but inherits different weights, masks and optimizer state. Keep it as a cumulative reference. The saved 400k gradient can be reused at its exact source. See the [manual launch checklist](docs/manual-launch.md).

| Setting | Proposed value |
|---|---|
| Selection | Fresh FP32 gradient averaged over 400,000 augmented train images at fixed weights. Select the smallest positive w·dL/dw above 1e-8 up to sum 0.0316228, capped at 3 million weights. Actual selection is 2,525,156. |
| Eligible parameters | Live non-stem convolution and linear weights. Exclude biases, normalization parameters and LayerScale. Retain the mask during training. |
| Fine-tuning | Constant learning rate 3e-5, batch size 64, weak augmentation, labels only, smoothing 0.1. Negative budget zero, defrost disabled, automatic budget changes disabled for this trial. |
| Recovery | Train 2,000 steps to 166000. Evaluate the same holdout every 250 steps. Stop and checkpoint if plain loss exceeds 0.70 or top-1 falls below 82%. |
| Acceptance | At each of the last three matched evaluations, cut loss ≤ control loss + 0.005 and cut top-1 ≥ control top-1 − 0.50 percentage points. Require complete checkpoints. |
| Decision on a miss | If the absolute limits hold, allow one 1,000-step extension with the mask fixed and compare at 166500, 166750 and 167000. On a second miss or an absolute stop, return to 164000 and test 0.01 with the same control. |

The fallback limit of one extension is a proposed time budget. The larger trial measures recovery of a single cut. Repeated pruning at this budget requires a new gradient at each accepted checkpoint and a measured net removal rate.

## How long the entire process would take

The latest fresh gradient took **41.7 minutes**. The two 2,000-step branches logged **19.9 and 28.9 minutes** from initialization record to final metrics, excluding earlier loading and later checkpointing. That totals **90.5 minutes** before selection, loading, saves, shutdown or an extension. One recent 1,000-step cut extension alone took about 45 minutes end to end. For scheduling, allow **roughly 1.5–3 hours per fresh paired cycle**, with longer runs possible under storage contention. For the manual trial, budget roughly **1–2 hours for two 2,000-step foreground branches**, plus roughly **0.5–1.5 hours** if both need 1,000 more steps. These estimates include loading, evaluation and saves at recently observed speeds. Disk stalls can take longer. Both are planning estimates.

| Target from the current restart | Further weights to remove | At 292k per cycle | At 2.53M per cycle, if repeatable |
|---|---:|---:|---:|
| 8× (87.5% sparse) | ≈258M | ≈884 cycles, 55–111 days | ≈103 cycles, 6–13 days |
| 20× (95% sparse) | ≈280M | ≈960 cycles, 60–120 days | ≈111 cycles, 7–14 days |

These scenarios assume 296 million eligible weights, continuous GPU availability, constant **net** removal per cycle, and 1.5–3 hours per cycle. The large cut has no measured recovery rate yet. Selection counts change as weights disappear, and defrost or failed recovery would extend the schedule. **There is no validated ETA for 20× at preserved quality.** By the project wrap-up around 22 November, the credible deliverable is a measured compression–accuracy comparison and the strongest accepted checkpoint. Even success at 0.03162 would leave a substantial gap to 8× on this schedule.

## Future work checklist

- [x] Establish the dense reference, audit the signed score, measure full-holdout effects, and save the larger selection.
- [x] Complete the second 0.003 cut through 167000 and preserve its checkpoint.
- [ ] **Close the current comparison.** Verify control at 167000 and record all three paired loss and top-1 differences. Mark the 0.003 result accepted or failed.
- [ ] **Run the independent 0.03162 trial** from 164000 against the new control from the identical checkpoint. Record starting sparsity, weights actually masked, all three paired differences, total elapsed time and any stop.
- [ ] **Choose the repeat budget.** If the larger cut passes, repeat it once with a fresh gradient at its accepted endpoint. If it fails after the allowed recovery, review a smaller 0.01 trial from 164000. Keep the strongest accepted checkpoint.
- [ ] **Decide whether to scale further** using accepted net weights removed per GPU-hour, including recovery. Forecast from remaining hours. If cadence dominates, test a shorter gradient refresh or recovery interval on a matched branch before adopting it. Defer further budget sweeps and infrastructure tuning until they change this decision.
- [ ] **Deliver by the time box.** Plot holdout loss and top-1 against compression for both historical and restart runs, label failed branches, and reserve official ImageNet validation for final evaluation of the chosen checkpoints. Report the achieved factor, accuracy cost and elapsed GPU time.

[Prepared selection](/mnt/d/efficient-nn-runs/20261119/scale0316/selection.json) · [Project roadmap](docs/plans/roadmap.md)
