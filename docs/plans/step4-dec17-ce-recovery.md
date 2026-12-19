# Step 4 CE recovery and sustained pruning

Deployed on December 17, 2026 as `protected_ce_2`. All times are
Moscow time. Checkmarks track implemented behavior and its tests.
The [experiment log](../experiment-log.md) distinguishes new GPU
measurements, historical replay and CPU checks. The two-window
performance target was missed at the December 18 stop.

## What the evidence supports

At 12:46 the accepted model was step 1,371,000. It had 99,352,216 live
weights out of 295,889,472, or 2.978187×. The next 150,000 removals were
provisional. Start any migration from the latest verified state at the
transition, even if it has advanced beyond this snapshot.

| Three measurements on the 10k holdout | Minimum top-1 | Mean CE | Maximum CE | Room to 0.720 |
| --- | ---: | ---: | ---: | ---: |
| Source at 1,359,500 | 81.38% | 0.719506 | 0.719533 | 0.000467 |
| Control at 1,366,000 | 81.38% | 0.718357 | 0.718678 | 0.001322 |
| Protected cut at 1,371,000 | 81.37% | 0.719242 | 0.719264 | 0.000736 |

The cut consumed 0.000885 of the control's 0.001149 mean CE improvement.
Its largest paired CE increase was 0.001376. Its largest paired top-1
loss was seven correct answers. There are exactly seven correct answers
of headroom at the worst current reading. Even a perfect CE recovery
would leave accuracy exposed. One pair gives a warning scale, with no
guarantee that the next loss will be similar.

For the December 16–17 interval from 23:01:42 through 07:55:52, count
the terminal prune or repair decision for each physical attempt. Exclude
refreshes and intermediate transitions to recovery. The ledger at
`runs/research_20261217/blocks.csv` contains 49 such attempts. Of 38
rollbacks, 34 had acceptable top-1 at every observed check and failed
CE. Of those, 31 had one check, two had two and only one had three.
Those 34 trajectories occupied 229.8 minutes including their repairs.

| Hypothetical maximum CE | Complete terminal windows passing both criteria | Incomplete windows still inside both limits |
| --- | ---: | ---: |
| 0.720 | 11 | 0 |
| 0.721 | 11 | 11 |
| 0.722 | 12 | 22 |
| 0.725 | 12 | 33 |

Step 1,303,000 had minimum top-1 of 81.44% and maximum CE of 0.721778.
It is the only complete window whose local decision would change. This
replay cannot infer missing readings, subsequent parent choices or time
saved. The current policy already collects all three late measurements
and already provides one bounded repair for eligible unpaired misses.

## 1. Separate keeping a candidate from reporting a result

- [x] Preserve the current confirmed frontier and strict pilot. Preserve
  C429, C450 and the existing accuracy tiers. Keep the 81.30% floor in
  every one of three deterministic 10,000-image readings, 250 updates
  apart on one settled mask. Keep raw CE, the existing paired limits
  where applicable and the original strict mean and maximum of 0.690
  and 0.700. Keep official validation for the final model only.
- [x] Make 0.720 a warning for continued optimization and retain it as
  the ceiling for the comparable confirmed result. Log a separate
  top-1-only candidate with its raw measurements. Never count that
  candidate as a confirmed gain or silently select it for the defense.
- [x] The new exception applies only to an unpaired CE-only
  miss. Preserve the exact raw weights, EMA, mask, data position and
  Adam moments. Use the existing single 2,500-step fixed-mask repair
  when the maximum CE is within the existing 0.725 repair range.
  Keep the original three measurements as well as the repair window.
  A passing repair earns the full verified difference in nonzeros.
- [x] If the repair still misses only CE, allow at most one continuation
  of 75,000 weights when all six top-1 readings passed, both mean and
  maximum CE improved and maximum CE stayed within the repair range.
  Require a complete new window under the original limits to publish.
  Otherwise discard the working path and resume the last qualified
  parent with changed allocation. Never chain exceptions. Never grant
  this exception to a failed pair, a top-1 miss, a corrupt state or a
  partial cut. A conventional near miss in top-1 retains only the
  existing fixed-mask recovery route.
- [x] Debit all elapsed time to the same parent until real progress.
  A two-hour interval without confirmation or two failed cut attempts
  ends the retry sequence at the next safe boundary. This takes
  precedence over another exception or repair. A refresh cannot reset
  the clock for net progress. Budget one lower-LR refresh per failed
  sequence and rotate the allocation before resuming.
- [x] Check the cost before granting the continuation. The first pruning
  arm took 40.4 minutes including the handoff. At 159 images/s, a
  2,500-step repair plus three 39-second evaluations needs about 19
  minutes before I/O. Use actual rolling durations as they become
  available. Skip the continuation if it would overrun the two-hour
  budget or run into final polish.

## 2. Reduce damage before the next mask change

- [x] Start by keeping the two 75,000 fades and the existing 5,000
  updates, warmup and cosine decay. Do not pay for another control
  every cycle. Trigger protection if the remaining CE or top-1 margin
  is no larger than the largest observed paired cost in that metric.
  Freeze the initial warning scales at 0.001376 and seven correct
  answers for this revision. Both warnings apply at step 1,371,000.
  These are scheduling signals only. Record them before selection.
- [x] Under warning, rerank a bounded shortlist before each fade.
  Preserve fresh positive signed gradients in fp32, the signed budget
  of 0.05 per fade, all structural protections and stage limits.
  Use the existing training activation matrices to estimate the residual
  output error after compensation for each proposed set of deletions
  in a 64-input group. Fit on one training panel and score on the other.
  Include simultaneous deletions in the same group in the estimate.
  Prefer the lowest residual allocation at equal count and retain the
  original ordering when the alternative fails to improve it. Recompute
  after each fade. Time the extra selection work. Disable the alternative
  if it costs more than 5% of the original block duration over two
  blocks without improving the confirmed rate. Run one training branch.
- [x] Log candidate counts, signed spend, residuals and removals by stage,
  pointwise layer and attention projection. Reuse existing holdout
  forwards to aggregate prediction flips, correct-class margins and
  per-image CE changes relative to the accepted parent. Keep only the
  small per-image reference needed for the comparison. Never feed these
  holdout examples into gradient collection, ranking or calibration.
  The first complete window establishes a reference if none exists.
  Keep acceptance on raw logits. A better residual estimate alone
  does not establish a lower CE or better top-1.

## 3. Increase the dose only on measured progress

- [x] Hold 150,000 while the block qualifies directly but headroom is
  small. After two consecutive direct full successes with room in both
  metrics, increase by one 75,000 fade, up to 300,000. A repair, partial
  dose or same-density refresh cannot trigger growth. Return to the last
  successful dose after a failed increase. Reserve the 75,000 minimum
  for bounded recovery or a changed allocation.
- [x] Report confirmed net removals over two non-overlapping two-hour
  intervals. Include evaluation, I/O, rejections and idle time. Track
  both the worst top-1 and maximum CE, the net change in mean CE per
  million retained removals, repair time and direct acceptance rate.
  Leave the CE-per-million measure undefined at zero gains.
- [x] Treat 300,000 retained removals per two hours as a proposed
  operating target. Require two such intervals under the same gates
  before claiming sustained acceleration. Compare against 92,666/h
  overnight and 107,699/h for the opening pair. A complete failure
  interval requires a change in allocation and recovery from the
  strongest verified state at the same density. If the next interval
  also fails, disable the unsuccessful ranking revision, retain any
  qualified gains and return to the last working selector. Keep reporting
  the shortfall even if the worker remains busy.

## 4. Deploy and verify without losing the run

- [x] Introduce a versioned policy in `src/sparsify/train/trajectory.py`
  and `src/sparsify/train/hybrid.py`. Keep historical recipe hashes and
  grading rules immutable. Extend the selector in
  `src/sparsify/pruning/hybrid.py` and the existing compensation helpers.
  Keep the worker's progress display and durable revision consistent.
- [x] In `scripts/pruning_hybrid.py` persist the confirmed ancestor,
  intermediate receipts, attempt counters, exact mask history and
  cumulative counts across the exception. Count the difference from
  the last confirmed ancestor once. Protect the active and fallback
  slots from reuse. Reuse the two resume slots and check Windows disk
  headroom. Avoid another whole-checkpoint scan per cycle.
- [x] Update `scripts/lamp_freeze.py` to validate the entire chain,
  including signed spend, individual parent identities, live counts,
  raw holdout results and deadlines. Reject provisional children,
  duplicate credits, missing measurements and altered hashes. Preserve
  the ability to validate the old pilot and step 1,371,000 unchanged.
- [x] While training continues, replay the archived cases on CPU and
  test boundary equality, top-1-only and CE-only failures, repair success,
  failed continuation, interrupted writes, resume after each transition,
  slot exhaustion, deadline handling and freeze. Run Ruff and the CPU
  suite. Use one controlled service handoff at a durable boundary.
  Verify PID, revision, first optimizer update, physical fades, first
  complete window and the next saved Adam state. Roll back to the
  previous worker and compatible checkpoint if state continuity fails.

## Outcome to measure

- [ ] Confirm two consecutive, non-overlapping two-hour intervals
  with 300,000 net removals each. The new policy reports partial
  windows separately and requires both full intervals to pass.

The operator ended the campaign at 08:22 MSK on December 18. The two
final intervals retained 75,000 and zero. The target above remains
unchecked. See the [terminal audit](../experiment-log.md#2026-12-18--end-mask-changes-and-prepare-the-defense).

## Original time budget

At 12:46 MSK on December 17 there were about 41.7 hours before fixed-mask
polish at 06:30 MSK on December 19. At step 1,371,000 the gap to 3× was
722,392 weights, about 17,300/h or five 150,000 successes in total.
Recalculate after each acceptance. A 20× result needed 84,557,743 more
removals, about 2.03 million/h. Even at 159 images/s, a batch of 64
and four 75,000 fades per 5,000 steps cap this schedule at about
537,000/h before any overhead. Changing the CE rule cannot close that
gap. Stop starting new cuts before polish when a complete evaluation
window cannot fit. Freeze at 09:30 and finish the final test by 10:00.
Leave the defense report, slides and archives unchanged.
