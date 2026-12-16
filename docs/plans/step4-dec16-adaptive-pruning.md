# December 16 pruning controller repair plan

**Status** — Superseded by the independent C429 experiment on December 16.
This proposal describes the prior signed controller and its original deadline.
All dates are Moscow time in December 2026.
[Evidence and literature](../pruning-rate-study.md) · [Defense plan](step4-december-defense-pruning.md)

## Objective and limits

Maximize verified net removals by December 18 at 20:00 on the RTX 5070 Ti.
Rank results by the physical decrease in nonzero convolution and linear
weights per calendar hour from accepted parent to accepted child. Charge
failed work, controls, disk operations and idle gaps. Log GPU hours separately.
C450 had 103,452,216 live weights out of 295,889,472, 2.860156× compression,
82.31% last holdout top-1 and 0.685306 mean CE. The initial reference window
C448–450 achieved 134,361/h. The longer C443–450 window achieved 98,324/h.

Planning at 08:12 on December 16 leaves 59.8 hours. Reserving two hours for
the last comparison and recovery gives these approximate rate requirements.
The reserve is a scheduling estimate and does not change the cutoff.

| Compression | Net still needed from C450 | Needed per hour over 57.8 h |
| --- | ---: | ---: |
| 3.0× | 4,822,392 | 83,400 |
| 3.2× | 10,986,756 | 190,100 |
| 3.5× | 18,912,367 | 327,200 |
| 4.0× | 29,479,848 | 510,000 |
| 20× | 88,657,743 | 1,533,900 |

Recompute from the live accepted cursor at every publication. The 3.2×
milestone requires both more removals and less overhead. At the observed
trajectory duration even an average of 14,400 gross selections per cut
is insufficient. There is no measured route to 20× within this allocation.

Preserve each deterministic holdout top-1 ≥ 81.30%, mean CE ≤ 0.690 and
each CE ≤ 0.700. Require all three terminal comparisons to an unchanged-mask
sibling to satisfy CE difference ≤ 0.005 and top-1 difference ≥ −0.5 pp.
Protect C429 and the confirmed 83.50%, 82.30% and 81.30% tiers, including
C447 and C450 during trials. Keep training and holdout disjoint. Use labels,
augmentation, fp32 signed gradients, only positive scores above 1e−8 and
the existing effective signed-spend rule with absolute ceiling 0.05 per cut.
Never prune normalization, LayerScale, biases, stem or classifier.

## Evidence for sizing the first experiment

C451's first provisional stage passed locally with 62,656 net removals,
82.22% minimum top-1 and 0.686039 mean CE. The controller had no matched
result for it at 08:07. The stage took 38 min 37 s including 535.6 s for
build and restore and 523.3 s for physical verification. The corresponding
medians over C448–449 were 68.7 s and 22.3 s. The two measured intervals
were 45.7% of that first C451 stage. The following build and restore took
300.1 s. The measurements identify unusually slow phases. They cannot
establish which Windows process or subsystem caused the delays.

For each of the nine published C448–450 trajectories, read the eight
`pos_available` values from its candidate metrics. Let `T` be the average
count target, `H` the catch-up ceiling and `g` the gross count already used.
At each slot with `r` slots left, including the current slot, request
`min(H, ceil((8T − g) / r))`. The quantity-only replay takes the smaller
of this request and the recorded pool. Charge `round(0.30 × selected)`
returns per slot, matching the trainer. Compare each trajectory against
`ceil(0.85 × 8 × (T − round(0.30T)))`.

| T | H | Sum across nine trajectories | Could meet 85% by count | Rate at old elapsed time |
| ---: | ---: | ---: | ---: | ---: |
| 12,000 | 12,000 | 596,639 measured | 9/9 | 134,361/h |
| 14,400 | 18,000 | 699,043 | 9/9 | 157,422/h |
| 14,400 | 21,600 | 701,563 | 9/9 | 157,989/h |
| 16,000 | 20,000 | 742,902 | 7/9 | 167,298/h |
| 18,000 | 24,000 | 784,976 | 5/9 | 176,773/h |

The last four rows are arithmetic scenarios. Even the rows below 85% are
included in those totals. The pools already reflect the old row and layer
limits. A new cut changes later gradients, candidate availability, signed
cost, restoration and quality. The table cannot predict acceptance.
Demanding the full first three counts at 14,400 would leave only 4/9
feasible using those same pools. C451's separate first-stage trace would
give 73,161 by count under 14,400/18,000. Its actual net remains provisional.
Even at 699,043 net, reaching 190,100/h would allow about 13,238 s for
the nine trajectories, down from 15,986 s. That is a further 17% time
reduction or equivalent additional yield. The 21,600 ceiling buys only
2,520 extra removals in the same replay.

## Implementation order

### 1. Keep useful work through a failed opening

- [ ] In [pruning_final.py](../../scripts/pruning_final.py), add a versioned
  policy for newly registered blocks. Keep existing plans, decisions, retry
  seeds, hashes and pending publications replayable. Activate on a block
  boundary without interrupting the current worker or changing the deadline.
- [ ] Keep the last locally passing model **and its immediate parent** until
  the next candidate has passed or that endpoint has been compared. Before
  retiring any files, account for the retained generation, a candidate and
  its control. If capacity is tight, close the current prefix early.
- [ ] When the next stage is infeasible, pair the last valid candidate with a
  control starting from its exact parent, matching seed, data order, updates
  and evaluation steps. Record a separate terminal comparison linked to the
  sealed provisional decision. Never rewrite a deferred decision. On success
  publish the verified prefix once. On a quality failure return to the last
  accepted model. If only the control fails, retry the matched comparison
  with the same pruning strength and a fresh matched seed.
- [ ] Distinguish capacity, bad quality, missing data, I/O interruption and
  invalid evidence. A valid capacity miss can change the next proposal.
  For an empty prefix, try the last qualified dose when feasible. Otherwise
  use bounded fixed-mask recovery before a new calibration. Prevent repeated
  launch of an identical failed selection. On invalid evidence preserve the
  accepted model and identify the failed check.

**Acceptance.** Replay C445–447. Each exhausted opening must reach one
terminal comparison opportunity for the preceding prefix. The 405,815
historical provisional removals remain excluded. Simulate crashes before
and after writing the control and before publication. No repeated edit,
double counting or loss of the rollback model is allowed.

### 2. Remove duplicate checkpoint reads

- [ ] Time save, cache copy, hash, physical scan, restore and queue wait
  separately. Windows D is an HDD. Debian's ext4 image is on the C SSD.
  At 08:09 there were about 20.5 GiB free on C and 28.0 GiB on D.
- [ ] For provisional checkpoints, reuse one verified copy for the physical
  scan and next restore in [pruning_progressive.py](../../scripts/pruning_progressive.py)
  and [branch_cache.py](../../src/sparsify/train/branch_cache.py). Share
  the existing cache lock. Match the exact source identity before and after
  the copy. Validate hashes, nonzeros, masks and protected groups. Keep D
  authoritative. Reuse an existing control-time prefetch where possible.
- [ ] Limit staging to one incoming generation plus the active one. Check
  actual host free space including transient copies. Prefer early pairing
  to consuming the disk reserve. On a cache miss, changed source, low space
  or a broken mount, use the existing verified disk or drive recovery path.

**Acceptance.** Test corruption, interruption, a full host volume, a stale
cache and a cache hit. Compare the next four provisional stages with
C448–449. Aim for median build/restore plus physical verification below
two minutes. Report slow outliers even if the median passes.

### 3. Replace exact per-cut counts with a bounded trajectory target

- [ ] Keep eight cuts 132 updates apart, 30% returns at +69, eight protection
  ticks, LR 1.9e−6 and the current recovery schedule. Test T = 14,400 and
  H = 18,000. Nominal net is 80,640 with a minimum of 68,544. This is the
  first change to qualify after the reliability work. Keep the current
  Adam ceiling and Stage 2 schedule for this test.
- [ ] Use the formula above only for the requested upper count. Recompute
  feasible count and minimum signed spend for the actual fresh gradient.
  Use the original signed margin of 0.00436584 and budget accounting. Carry remaining
  count across slots. Never borrow extra signed spend from a future cut.
  Preserve the 12% layer cap, row restrictions and Stage 2 allocation
  limits. Use the actual registered slot request as the denominator.
- [ ] At the opening and both Stage 2 screens admit a smaller valid cut if
  the required net is still attainable. A missing full-target minimum
  cannot substitute for evidence at the smaller count. Re-select at the
  effective width, check the selected values and store the actual cost.
  Require a nonempty selection, required Stage 2 participation, exact
  restoration accounting and a positive verified Stage 2 net. Abort
  early once even the most optimistic remaining removals cannot reach
  the registered minimum. Keep the target and minimum frozen per attempt.
- [ ] Update the trainer, [hooks](../../src/sparsify/train/hooks.py),
  [checkpoint identity](../../src/sparsify/train/checkpoint_format.py),
  [budget and allocation checks](../../scripts/pruning_deadline.py) and
  `verify_dose` together. Reconstruct the next request from stored actual
  cuts and returns. A resume must yield the same dose and digest.

**Acceptance.** Cover 11,411/12,000 and 7,734/12,000 openings, a late
8,432 slot, exact limits, rounding and a genuinely impossible remaining
budget. Reject altered counts, wrong return offsets, risk or signed-spend
overruns, unauthorized layer changes and modified source weights. The
first live pilot must show eight actual cuts, eight returns, synchronized
physical and mask counts, three absolute passes and three paired passes.

### 4. Widen eligibility only where it buys measured yield

- [ ] Use [the existing calibration](../../scripts/pruning_reconstruction.py)
  on 8,000 training images. On the same starting weights, gradient and
  reconstruction inputs, compare the current **3.200899072908214e−5**
  Adam risk ceiling with 1.05× and 1.10×. Log eligible counts after
  protection, survivor reservation, Adam risk, signed floor, row limits,
  layer quotas and effective spend. Record the cost of the probes.
- [ ] Reuse the independent 1,024-image training panel. Restore the exact
  parent between temporary edits. Compare CE change, changed decisions,
  margins and estimated additional removals. Check sign agreement on two
  disjoint halves of the gradient batch, especially in the newly admitted
  band. Report relative disagreement versus the current band. If the
  opening is already full, compare larger bands on a later naturally
  undersized slot in observation mode before proposing a wider cap.
- [ ] Prefer the lowest ceiling that supplies a real count gain at comparable
  training cost per removal. Compare the increase in train CE per 10,000
  removals with the current choice on the same samples. Inspect paired
  decision flips and disagreement before advancing. Stop screening after
  one common calibration and one independent training panel. If the
  screen is inconclusive, retain the qualified cap. Freeze one chosen
  cap for the whole new trajectory.
  Only one candidate receives training and a matched control. Do not
  launch three training branches. A cap change requires a new registered
  comparison. Preserve the same learning rate, signed budget and defrost
  policy for this comparison.
- [ ] The current `bounded_risk_backfill_caps` setting conflicts with live
  Stage 2 in [train.py](../../scripts/train.py) and is skipped by the hook.
  Bind the selected ceiling in the plan, pack, trainer configuration,
  live cuts, checkpoint and replay instead. Keep the old guard on
  unregistered combinations and the old interpretation of earlier files.

**Acceptance.** A wider band must improve the actual selected count or
retained net and pass the same quality gates. Treat the C450 potential
158,612 → 405,894 as a count before signed and row filters. Never promote
a policy from that count or a training-panel score alone.

### 5. Allocate cuts by measured layer sensitivity

- [ ] Inspect all eight slots. Stage 2 used 38,880 of 38,880 permitted
  selections in C448–450, keeping 30,708 after returns. First test one
  additional Stage 2 opportunity at +396, preserving the 18% per-slot
  cap, absolute 7,721 ceiling and total budget. Reuse the cost calibration
  and require a verified positive retained count. Compare the same
  qualified dose and risk with the previous allocation.
- [ ] If this helps, allow subsequent live offsets according to measured
  marginal CE cost per retained removal, with a registered aggregate
  Stage 2 budget. Test the two existing MSFA pointwise projections only
  in a separate qualified change, initially within the old 5% per-slot
  limit. Preserve layer protections and Stage 3 compensation. Avoid
  repeating the full ten-cut change that failed paired CE in C432–434.
- [ ] Record decisions by layer. Include counts, returns, signed spend,
  loss change and the first post-defrost update relative to weight RMS.
  Only revisit defrost LR if these measurements show a repeatable jump
  and quality remains the constraint. Do not change several factors on
  the same pilot.

**Acceptance.** Compare verified net per calendar hour with the incumbent
including calibration and rejected work. Extra gross Stage 2 selections
that displace the same number of cheap Stage 3 removals without improving
retained net or quality are insufficient evidence of an improvement.

### 6. Prevent a return to the minimum dose

- [ ] Use total physical net divided by total nominal net over the last
  qualified four-trajectory block. At C448 and C449 this was 99.38% and
  98.52%. The existing per-trajectory 98% test vetoed both. Use ≥98%
  aggregate fill to nominate a larger comparison if each trajectory
  passed its registered minimum. Use the existing growth margins of
  ≥81.60% minimum top-1, ≤0.0025 worst paired CE gap and ≤0.685 worst
  terminal CE for routine increases. These are growth criteria only.
- [ ] If two consecutive four-trajectory windows miss the next milestone
  rate, identify which phase is limiting. Address excessive reads or
  lost provisional work first. For a count limitation, allow a single
  paired proposal based on measured headroom even if the routine growth
  rule was inconclusive. Use the largest adverse CE gap and largest
  adverse top-1 gap in the latest confirmed pair, clipping favorable
  gaps to zero. Add that CE allowance to the terminal mean and peak CE.
  Subtract the top-1 allowance from the terminal minimum. Require all
  three stressed values to meet the absolute limits before trying a
  larger allocation. The score is a screening heuristic. C450 gives
  0.686864 mean CE, 0.688418 peak CE and 81.98% minimum top-1 under
  this calculation. A real pair is still mandatory. Without that room,
  favor lower-cost layer allocation or recovery at the qualified width.
  Do not repeat a failed proposal without a changed input or new evidence.
- [ ] Reassess after every block. The initial 14,400 proposal is an
  explicitly paired pilot. Further candidates can target 16,000, 18,000,
  24,000 or higher within the registered envelope only after fresh
  capacity and quality evidence. A missed count changes the next
  allocation first. A failed quality comparison returns to the best
  qualified dose. Never automatically shrink on an I/O failure.
- [ ] Show the last eight accepted trajectories, the last three public
  cycles, yield, current limitation, elapsed phase time, retry reason,
  control due time and projected compression. Recompute remaining time
  from the real wall clock and preserve the original accounting.
  Distinguish a local improvement over 134,361/h from a sustained recovery
  above 373,559/h. Require two nonoverlapping four-trajectory windows
  above the historical reference before reporting sustained acceleration.
  If the new policy is slower than the incumbent in both windows, restore
  the last faster qualified policy on the newest accepted weights.
- [ ] Qualify a change immediately with a paired comparison. On an
  unchanged policy defer controls for up to three locally passing stages,
  with a mandatory pair on the fourth or earlier closure. Keep all existing
  triggers for an earlier pair. Reuse an exact completed control only when
  its source, seed, data and endpoint all match. Count acceptance only
  once. A provisional endpoint may never be exported.

## Rollout, rollback and deadline

| Proposed time | Work and exit condition |
| --- | --- |
| December 16, first implementation hours | Keep the current worker running. Prepare prefix retention, verified cache reuse and the variable dose on CPU. Exercise restart and rejection paths. Deploy each verified change at a safe boundary. |
| December 16 after qualification | Start the first 14,400/18,000 paired candidate from the latest public checkpoint. Check calibration, the first real cut, return, next update, three holdouts, pair and durable publication. Collect threshold counts alongside normal calibration. |
| December 17 | Run the best qualified recipe. Test only the next binding constraint. If the slot is short, evaluate the risk band or the extra Stage 2 slot separately. Charge all probes, retries and controls. |
| December 18, before 14:00 | Use the best verified allocation and review the two recent windows. Recalculate remaining time using observed slow loads and complete control durations. |
| December 18, 14:00–20:00 | Avoid new method changes. Continue established cuts when full qualification still fits. Reserve time for recovery, control, verification and publication. Close a valid prefix early when needed. |
| December 18, 20:00 | Use only the most compressed qualifying model committed before cutoff. Keep the protected tiers. Run the existing final validation and defense-material workflow on the frozen model only. |

For the last block reserve at least the larger of the registered allowance
and the recent 90th percentile for each outstanding phase, including the
paired control and publication. Use the recent maximum when the sample
is too small to estimate a percentile. If a pair cannot finish in time,
keep the already published model. A recovery-only result needs its own
valid comparison before it can replace an endpoint.

Run targeted CPU tests covering final policy, progressive decisions, signed
accounting, trainer hooks, checkpoint format, cache and cutoff. Run the
full CPU suite and Ruff before committing an implementation milestone.
Replay interrupted and cold-cache cases. Check disk availability, GPU
mapping, timer, service restart count, live metrics and the published model.
If the new policy fails, resume the last qualified policy at the latest
verified parent with its original deadline. Preserve the failed comparison
and its cost. Never replace a live plan, apply a mask twice or advance the
accepted cursor without a complete verified pair.
