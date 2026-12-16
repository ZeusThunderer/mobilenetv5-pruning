# How fast can this MobileNetV5 pruning run progress?

**December 16, 2026 · ImageNet · C450 · 07:28 Moscow**

The last eight accepted cycles removed **98,324 weights per calendar hour**.
The last three reached **134,361/h**. At the latter rate the December 18,
20:00 deadline projects to **3.10×**. Reaching 20× would require **1,464,620/h**,
about 10.9 times the recent rate. The active recipe limits how many weights
can be selected, where they can come from and which completed work survives.
The endpoint quality checks also matter. The final C450 top-1 was **82.31%**
on our holdout, down 1.99 percentage points from the 84.30% dense model.

## What published numbers measure

The [MobileNetV5-300M model card](https://huggingface.co/timm/mobilenetv5_300m.gemma3n/blob/main/README.md)
identifies a Gemma 3n vision encoder. I found no matched published experiment
on this encoder with our head, signed criterion and local quality gates.
MobileNetV1 is much smaller. ResNet-50 illustrates the range of reported
95% results. The papers use their own validation sets, training budgets
and definitions of eligible parameters. Here 20× means that 5% of all
convolution and linear weights remain nonzero. File size and inference
speed require separate measurements.

| Paper and model | Training and pruning schedule | What the result means |
| --- | --- | --- |
| [M-FAC, Table 3](https://arxiv.org/pdf/2107.03356#page=9) and [Appendix D.4.2](https://arxiv.org/pdf/2107.03356#page=23), MobileNetV1 | Start from a trained network, prune to 50% before epoch zero, then make 15 more changes three epochs apart. Recompute the second-order approximation within each step. Finish with 55 epochs of recovery, 100 epochs in total. | Dense top-1 was 72.0%. At 75% sparsity it was 71.0% and at 89% it was 67.3%. The separate ResNet-50 experiment fell from 77.0% to 72.6% at 95%. |
| [Elsen et al., CVPR 2020, §4](https://openaccess.thecvf.com/content_CVPR_2020/papers/Elsen_Fast_Sparse_ConvNets_CVPR_2020_paper.pdf#page=6), MobileNetV1/V2 | Extend training fourfold, prune progressively from update 28,000 to 112,000 and refresh masks every 2,000 updates with batch size 4,096. | That is 8,192,000 training examples between updates. The sparse pointwise convolutions have a different denominator from our whole-model count. |
| [RigL, §4.1.2 and Figure 3](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf#page=6), MobileNetV1/V2 | Train with a sparse mask, replacing small weights with connections selected by gradients. Use five times the baseline training steps. | The authors match dense quality at 75% nominal sparsity. Counting the first and depthwise convolutions gives about 74.2% overall. The fivefold factor measures training steps. |
| [SNOWS, ICLR 2025, Table 8](https://proceedings.iclr.cc/paper_files/paper/2025/file/57e5c3cb4c1e56cd7c12569426121a31-Paper-Conference.pdf#page=24), MobileNet with 4M parameters | One-shot reconstruction with 1,000 calibration samples. | At 70% sparsity that specific timing experiment reports 5.56 minutes and **61.1%** accuracy. It does not time the subsequent recovery to a fixed quality target. |
| [Spartan, §3.2 and Tables 1–2](https://arxiv.org/pdf/2205.14107#page=7), ResNet-50 | Learn a global mask. Use the first 20% of training to reach the target, the next 60% to adapt the mask and the last 20% to fine-tune with a fixed mask. | At 95% sparsity, 100 epochs give 74.68% vs 77.08% dense. With 400 epochs the corresponding numbers are 76.48% and 77.17%. A three-point budget at 20× is possible on some tasks. |
| [ARC, Table 3 and Appendix D.2](https://arxiv.org/html/2610.27758v1), ResNet-50 | Five warmup epochs, eight cycles of five sparse and five rewiring epochs, then 15 sparse epochs. Each rewiring phase uses five probe batches. | At 95% sparsity of eligible layers, ARC–Zero reports 73.087% and AC/DC 73.14%. The first convolution and head are excluded. The reported training cost reduction is theoretical FLOPs. |

Layer allocation can matter at the same sparsity. On ViT-L/16 at 60%,
[AlphaPruning, Table 22](https://proceedings.nips.cc/paper_files/paper/2024/file/10fc83943b4540a9524af6fc67a23fef-Paper-Conference.pdf#page=28)
reports 29.14% top-1 for global magnitude pruning, 39.45% for uniform
allocation and 55.62% for its layer allocation, all without fine-tuning.
This motivates measuring marginal cost by layer here. Those accuracies do
not forecast MobileNetV5 performance.

### A common unit for comparing schedules

M-FAC removes a fixed fraction of the **remaining** weights in each outer
step. Going from 50% to 89% sparsity in 15 steps implies
`1 − (0.11 / 0.50)^(1/15) = 9.60%` every three epochs during pruning.
The 75% target implies 4.52% every three epochs. These rates exclude the
first large cut and the last 55 epochs of recovery.

Our eight cuts start 132 updates apart, or 8,448 images at batch 64.
A successful trajectory uses 1,750 updates including recovery. That is
112,000 examples, or 0.0881 of our 1,271,167-image training split. At the
12,000 count limit and 30% returns, the nominal yield is 67,200 net,
**0.065% of C450's live weights**. We change masks very frequently.

C448–450 reduced the live count from 104,048,855 to 103,452,216. Their
nine accepted trajectories represent 0.793 candidate training epochs.
Including the three matched controls and a 750-update recovery gives
1.095 optimizer epochs. Calibration and evaluation are extra work. For a
local rate comparison, `1 − (103452216 / 104048855)^(3 / epochs)` gives
**2.15% per three candidate epochs**, or **1.56%** when all optimizer
updates count. These are normalized rates extrapolated from a short
window. No three-epoch trial was run. M-FAC's 89% schedule removes
roughly 4.5 times as much of the remaining network per three candidate
epochs in this comparison. The target, architecture and quality loss differ.

## Where the local time went

Use the change in physical nonzeros between accepted checkpoints divided
by elapsed calendar hours. Include retries, rollback, I/O and downtime.
The windows below overlap where indicated.

| Cycles included | Calendar time | Verified net | Net per hour |
| --- | ---: | ---: | ---: |
| C443–450 | 11 h 40 min 34 s | 1,148,047 | 98,324 |
| C445–447 | 4 h 34 min 26 s | 196,161 | 42,888 |
| C448–449 | 3 h 32 min 38 s | 531,937 | 150,095 |
| C450 | 53 min 48 s | 64,702 | 72,166 |
| C448–450 | 4 h 26 min 26 s | 596,639 | 134,361 |

The controller's last two nonoverlapping four-trajectory windows at C450
were 69,301/h and 150,781/h. Both fell below its 373,559/h reference.
Those windows use trajectory boundaries and span parts of public cycles.

| C448–450 phase | Elapsed seconds | Share |
| --- | ---: | ---: |
| Candidate training, evaluation and checkpoint work | 10,486 | 65.6% |
| Same-parent control | 3,089 | 19.3% |
| Calibration | 1,800 | 11.3% |
| Extra fixed-mask recovery | 606 | 3.8% |
| Outside the measured phases | 4 | <0.1% |

Phase durations run from one recorded phase start to the next start
or publication. They include loading, work on disk and waiting. Totals
use unrounded times. Inside the candidate and control phases the holdout
timers account for 2,561 s and the `prune` events for 226 s. The latter
exclude gradient collection. These timers overlap the phase totals.
Even removing the entire control interval while assuming the same yield
only gives **166,547/h**. Paired checks caught real problems in
[C432–434](experiment-log.md#2026-12-14--carry-the-qualified-recipe-into-the-next-block).

The [trainer](../src/sparsify/train/loop.py) uses the original dense
tensor shapes, then [reapplies the mask](../src/sparsify/pruning/halt.py)
after optimizer updates. Zeroing another coordinate does not remove a
multiply from the dense kernel. A separate delay occurred at the start of
C451. The calibration log measured 535.6 s for build and restore, 87.8 s
for gradients and 19.0 s for selection and writing. C451 is outside the
accepted windows above. This single slow load does not establish a typical
I/O cost.

### Why successful bursts disappear

1. **The allowed count shrinks faster than it recovers.**
   [The controller](../scripts/pruning_final.py) reduces a missed dose by at least
   20% until it hits 12,000. The accepted per-cut target fell from 42,895 at C440
   to 27,452, 21,961, 17,568, 14,054 and 12,000 by C445.
   An increase of 10% requires a four-trajectory first-pass completion,
   every net at least 98% of nominal and extra margins for CE and top-1.
   The 85% aggregate qualification threshold is much lower. C448 and C449
   each passed four trajectories. Their weakest nets were 65,665 and
   64,726 against 65,856 required to increase the target. Neither grew.
2. **The opening and both Stage 2 screens require full count.**
   [The opening check](../scripts/pruning_progressive.py) and
   [the live screens](../src/sparsify/train/hooks.py) can reject an attempt
   before its aggregate net can be measured. C450 saw 11,411 and 11,360
   eligible weights against 12,000, then spent 606 seconds on fixed-mask
   recovery. Later in the successful attempt a regular slot took 8,432.
   The final trajectory still qualified with 64,702 net. The two rejected
   openings have no measured final quality.
3. **Repeated capacity misses throw away completed training.**
   In C445, C446 and C447 the next opening missed three times. The
   controller discarded two, one and three locally passing trajectories
   respectively. Those six stages and their calibrations used **8,346 s**,
   or **50.7%** of this window. They represented 405,815 provisional removals.
   No terminal pair confirmed them. They cannot be counted or recovered
   by adding them to the published total.
4. **The global signed ceiling is no longer the main active constraint.**
   Across 72 accepted cuts in C448–450, 65 hit the count target and seven
   exhausted the eligible pool. The mean positive sum was 0.01753 and
   the maximum was 0.02678. The global 0.05 ceiling coexists with a
   smaller adaptive spend limit. Unused room below 0.05 does not imply
   that additional coordinates are safe or selectable.

## Which weights are available?

I counted nonzero elements in every convolution and linear tensor of
the verified C450 checkpoint on CPU. The sum agrees with the published
counter. Stage names below refer to the model's zero-based block names.

| Scope | Total | Nonzero | Access under the eight-cut plan |
| --- | ---: | ---: | --- |
| `blocks.3.*` | 211,383,680 | 74,860,345 | Eligible layers can participate in all eight cuts. |
| `blocks.2.*` | 63,298,176 | 18,412,742 | Only offsets 132 and 264. At 12,000 per cut, 18% permits 2,160 per slot. |
| Everything else | 21,207,616 | 10,179,129 | No new selections under this plan. |
| All counted weights | 295,889,472 | 103,452,216 | 65.037% zeros, 2.860156×. |

At 20× at most 14,794,473 nonzeros can remain. Even if every Stage 3
weight could disappear, 28,591,871 nonzeros would remain elsewhere,
equivalent to 10.35×. If the remaining layers stay fixed, Stage 2 must
lose at least 13,797,398. Its current gross quota of 4,320 per trajectory
requires **at least 3,194 trajectories** even without returns. Across
nine accepted trajectories it used all 38,880 slots, returned 8,172
and kept only 30,708 net. This is a constraint of the present allocation.
It is not a theoretical limit of the architecture.

### CPU sensitivity analysis of the Adam threshold

I used C450's saved weights, protection counters and AdamW second moments
and the actual C451 opening calibration. The implementation reserves one
survivor per occupied input block of up to 64 and filters on
`abs(w) × sqrt(exp_avg_sq / (1 − beta2^step))`, with beta2 = 0.98.
The [selection code](../src/sparsify/pruning/reconstruction.py) then also
requires a finite positive score above 1e−8 and imposes row, layer,
allocation and signed-spend constraints.

In the 116 Stage 3 tensors with a calibration layout, 74,763,717
weights were nonzero. After protection 74,736,936 remained. Reserving
survivors left 71,476,685. Only **158,612 (0.222%)** of these met the
current risk threshold. Concentration in individual layers matters too.

| Multiplier on the current threshold of 3.200899e−5 | Stage 3 after risk filter | Upper bound after 1,440 per tensor | Stage 2 after risk filter, before quotas |
| ---: | ---: | ---: | ---: |
| 1.00 | 158,612 | 54,630 | 631,891 |
| 1.02 | 179,090 | 65,981 | 677,723 |
| 1.05 | 230,639 | 84,814 | 751,054 |
| 1.10 | 405,894 | 111,305 | 886,155 |
| 1.15 | 755,028 | 121,114 | 1,035,451 |
| 1.20 | 1,345,028 | 134,015 | 1,197,997 |
| 1.25 | 2,207,180 | 147,928 | 1,371,234 |

These are upper bounds **before the gradient sign and row checks**.
The Stage 2 column describes its calibration layout at the parent.
It cannot predict the gradients at later live offsets. For Stage 3
the actual 8,000-image opening reported 18,885 eligible and selected
12,000 at the existing threshold. The larger multipliers were calculated
in memory only. Only a new training measurement can establish which
extra weights pass all checks, let alone preserve accuracy. This snapshot
shows why a fixed threshold may become restrictive. It cannot separate
the effects of changing second moments and earlier removal of low-risk
weights over time.

## What is achievable by December 18?

At C450 there were 60.53 hours left and 88,657,743 more removals needed
for 20×. The 3× milestone requires 4,822,392 more, or 79,666/h.
Maintaining the last eight-cycle rate projects to 3.03×. The three-cycle
rate projects to 3.10×. These are constant-rate scenarios. The slow
C445–447 interval would miss 3×.

Assume an optimistic 162 training images per second throughout
(the median of 420 logged intervals in C448–450 was 160.57).
At most about 27.8 training epochs fit in the remaining time at that speed.
Ignoring every other cost, 112,000 images per trajectory give 5.21
trajectories per hour, or 349,920 net/h at the current nominal dose.
Even this optimistic calculation needs about 281,271 net per trajectory
for 20×. At actual observed wall time for nine accepted trajectories
it would take about 723,000 net per trajectory. There is no evidence
that the present quality budget supports such a change.

### Recommended order of work

1. **Keep the last locally passing endpoint available for a pair.** Retain
   its immediate parent until the next opening is feasible or the endpoint
   has been paired. On a capacity failure, compare that endpoint with a
   no-cut control from its exact parent, at matching seed, data and steps.
   Publish only on all existing checks. Include restart replay and bounded
   checkpoint storage. Never reclassify historical provisional work.
2. **Choose the dose from current eligible weights.** On the same fresh
   training gradient, measure counts surviving each filter at the current
   threshold, +5% and +10%. Recalculate the real signed sum, reconstruction
   cost and the row and layer limits for each option. Use the smallest
   increase justified by a held-out training panel. Test a single paired
   candidate from the latest accepted model. A miss at a single slot
   should trigger a feasibility calculation for the remaining net budget.
   If a four-stage block passes, use its aggregate yield and quality
   margins to decide whether to test an increase. A 97.7% stage in an
   otherwise successful block warrants a measured follow-up.
3. **Move towards a global allocation with a recovery period.** Allocate
   positive signed spend across eligible Stage 2, Stage 3 and previously
   tested MSFA projections by measured training loss change per retained
   removal. Keep layer protections and limit jumps. Recheck the change
   against an uncut control. The previous ten-cut recipe exceeded paired
   CE in C432–434. Restoring it unchanged carries a known risk.
4. **Preserve the evaluation contract.** C450's last three holdouts were
   82.22%, 82.25% and 82.31%. Mean CE was 0.685306, leaving just 0.004694
   below 0.690. Keep every top-1 at least 81.30%, every CE at most 0.700,
   mean CE at most 0.690 and paired differences within +0.005 CE and
   −0.5 percentage point top-1. Retain C429, C447 and C450. Require two
   consecutive four-trajectory windows above baseline before claiming
   sustained acceleration. Use official validation only at freeze.

This study changed no pruning decisions, thresholds or runtime settings.

### Audit trail

- The campaign root is `/mnt/d/efficient-nn-runs/week_moving_production`.
  Use `cycle_N/accepted.json`, the prior `accepted_at` and the successful
  labels in `deadline_policy.progressive.chain`. The sum of their
  `net` entries matched every published net in C440–450.
- Use `cycle_N/final_v1_fit*/progressive_attempt_0.json` for local decisions,
  `calibration_0/calibration.json` for opening capacity and
  `fast_cN_final_v1_*/metrics.jsonl` for actual events. Reconstruct each
  phase start as `1797613200 − remaining_seconds` from the per-attempt
  clock files and the fixed recovery clock. Charge the interval up to
  the next start or publication to that phase.
- The checkpoint was `fast_c450_final_v1_fit1_2_candidate_0/ckpt/step_01224750`.
  I used the verified native cache and matched optimizer group names,
  tensor order, shapes and beta2. The C451 `fit1_0` calibration pack
  matched SHA-256 `1ee77a960af34ac085636db2119965a1712e8fa492030fd686285a3305df3700`.
  The campaign rotates binary calibration packs, so the recorded counts
  may outlive that file. No GPU or official validation images were used
  for the CPU sensitivity calculation.
