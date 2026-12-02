# Step 4 restart: measured cuts and recovery

## December 2 48-hour target

- [x] Replay the production dose reductions and estimate the cut size required for 20×.
- [x] Schedule a larger block-reconstruction challenger from the latest accepted model. Preserve the
  qualified recipe as the fallback when the larger trial fails. Require the existing paired holdouts
  before promoting a challenger. Leave healthy routine work running while the hourly pace is low.
- [x] Observe a complete production qualification and record its realized signed dose, paired quality
  and net removals per calendar hour. Cycle 368 accepted 1,143,400 net removals at 1.729M/hour and
  passed all three paired checks. [Experiment log](../experiment-log.md#2026-12-02--test-cuts-sized-for-the-48-hour-target)
- [x] Observe a repeat of the qualified dose or a larger passing trial, with the new accepted rate.
  The cycle-369 fallback accepted at 219,884, and cycle 370 repeated it at 3.221M calendar removals/hour.
- [x] Reconcile the next two complete routine cycles and verify the pace decision preserves the
  qualified cut size while the full-cycle rate meets the deadline. Cycles 370–371 averaged
  3.187M removals/hour, all six absolute checks passed, and cycle 372 accepted at the same dose.
- [x] Deploy the same-dose rescue at a complete checkpoint. The controller reloaded after cycle 372
  and kept the qualified 219,884-weight dose for cycle 373. The three routine cycles together averaged
  3.134M/hour.
- [x] Qualify the alternate selector after a genuine failure at the full dose. Cycle 375 advanced at
  219,884 per cut and passed all three matched checks. The cycle-376 controller retained that dose.
- [ ] Measure two complete routine cycles after the live selector change and check deadline pace.
  Cycle 376 accepted at 3.064M/hour with all eight full cuts. Cycle 377 kept the qualified dose.
- [ ] Verify a complete accepted checkpoint at or below 14,794,473 nonzero conv and linear weights
  by December 4 at 01:35:45 Moscow time.

## December 2 compression deadline

- [x] Replay the 2.012× stall, verify that reductions cap actual signed spend and count, preserve the parent
  across a restart and exercise an hourly alarm while the worker has no new acceptance.
- [x] Pin cycle 330 and deploy the replacement to the local 5070 Ti at its accepted checkpoint boundary.
- [x] Qualify ordinary and compensated cuts on the same live parent and record all four paired outcomes.
  At cycle 331 both reduced candidates passed with 200,656 net removals. The complete comparison
  delivered 104,351 per calendar hour and cycle 332 started from the winning ordinary checkpoint.
- [x] Observe two automatic size increases and retirement of a failed method on the production card.
  The first six accepted cycles delivered 337,121 net/hour over 4.534 calendar hours.
- [x] Verify that the no-cut control can regrow trainable zeros with an identical pruning mask.
  The service resumed from the completed cycle-340 comparison and accepted 122,472 removals.
- [x] Exercise the alternate method at the original realized dose after a regular branch fails.
  At cycle 341 both methods failed at 23,552 weights. The single reduced compensated branch
  passed its three matched checks at 11,776 and removed 61,232 weights net.
- [x] Measure two disjoint six-cycle windows with actual nonzero counts and complete elapsed time.
  At cycle 342 they averaged 337,121 and 235,296/hour. Both missed the pace for 20×.
  [Window audit](../../runs/diag/bounded_c331_c342_windows_20261201.json)
- [ ] Measure accepted removals per calendar hour through the Moscow cutoff. [December 1 experiments](../experiment-log.md#2026-12-01--why-the-deadline-controller-stalled-at-2012)

- [x] Measure recent accepted removals per occupied hour, verify the rollback
  checkpoint and find an above-floor eligibility screen suitable for a larger cut.
- [x] Compare a fourfold positive budget with the passing conventional cut from
  the same parent. Apply the absolute and paired holdout limits and account for
  the time spent qualifying the recipe.
- [x] Deploy the calendar allocation through December 2, verify the service
  loaded the explicit Moscow cutoff and preserve the original occupied-time ledger.
- [x] If the strict RMS screen runs out of eligible weights, compare spending
  the remainder of the same budget in a wider RMS band on the same parent.
- [x] Verify that the next production child uses the winning recipe and record
  the accepted throughput against the remaining time to December 2.

Cycle 131 retained 1,241,560 net removals at 2.796M/occupied hour with
83.92% endpoint top-1. At 1.409714×, reaching 20× still required 1.560M
removals per calendar hour. [Measurements and comparison costs](../experiment-log.md#2026-11-27--testing-an-adam-second-moment-screen-at-four-times-the-cut-budget)

## 24 November single-GPU recovery and cadence qualification

Use the 5070 Ti for training and all evaluations. Include trials in the
168-hour ledger. Each attempt uses the original holdout gates and retains
the last accepted production checkpoint.

- [x] Pin two different post-cut parents with full constant-LR histories.
  Parent 32 passed at +750 and +1,000 at 7.5e-6. Parent 42a0 missed
  at all measured windows through +1,000. Preserve its +1,000 state for a
  genuine +250 continuation and its pre-cut parent for cadence comparisons.
- [x] Measure the constant-LR +1,250 window from the exact 42a0 endpoint.
  Retain the preceding two measurements when scoring the new window.
  Mean CE improved from 0.69369 to 0.69231; the 0.690 gate remained closed.
- [x] Run one 1,250-step linear trajectory on each parent using the same
  mask, data and optimizer state as its constant-LR reference. Compare
  first passing step, mean CE and minimum top-1 at +1,000. Require both
  parents to qualify, with no later first pass and no regression in
  either final-window metric, to replace constant LR. Score +1,250
  separately for the horizon decision. Parent 32 qualified with first
  pass at +750 and confirmation at +1,000. Parent 42 missed even at
  +1,250. Retain the constant extension LR of 7.5e-6.
- [x] Implement a production recovery ceiling that can grow or shrink
  in 250-step increments using late passes, improving censored runs and
  early passes. Verify the first 1,250-step cap, strict early acceptance,
  plateau handling, historical restarts and weekly compute reservation.
- [x] Evaluate smaller, more frequent fresh positive-wdw cuts at matched
  net removal before changing cadence. Keep final mask-update time,
  growth ratio, optimizer, training data and quality gates comparable.
  Eight cuts matched to within three net weights and improved the CE
  window to 0.69050; they missed the 0.690 limit. Retain four cuts.
- [x] Check one extra 250-step observation from the eight-cut endpoint,
  where the moving means were improving at a trend stop. Keep this
  result separate from the registered cadence decision. CE 0.68652
  on the new holdout gave three-check mean CE 0.68949 and minimum
  top-1 83.83%. Register one prospective interval on the first new
  matching trajectory. Track its eventual outcome separately.
- [x] Record the selected settings and the evidence for retaining or
  changing them. Verify the production cursor and actual optimizer or
  prune event on the selected profile. Cycle 43 loaded the accepted
  cycle-42 checkpoint and froze a +1,250 initial ceiling. Four real
  250-step windows made 521,713 gross cuts and four returns restored
  260,857 before fixed-mask recovery.
- [ ] Read the one prospective `recovery_window_trial.json` when the
  first new improving window meets the trial conditions. Compare its actual
  +1,250 window and occupied time with the +1,000 decision. If no
  trajectory triggers, report exposure without treating it as a miss.
- [ ] For a second matched cadence test, use an independent parent, the
  same +1,250 allowance for both schedules and recorded end-to-end
  accepted weights/hour. The first eight-cut recovery passed at +1,250
  outside the original comparison.

## 24 November unattended campaign

- [x] Replay the strict holdout windows through cycle 31 and quantify
  one-image misses, saved steps and the remaining pace deficit.
- [x] Verify early checkpoint identity, restoration after interruption,
  the rolling rate decision, and a bounded unchanged-mask recovery after
  three rejected budgets. Preserve the accepted checkpoint on failure.
- [x] Enable the persistent training and TensorBoard units and the
  current-user Windows task that holds WSL open after the terminal closes.
- [x] Verify the live transfer from the accepted cursor, reuse the
  completed in-flight cut and resume its recovery. Verify live TensorBoard
  can display its holdout while the training directory can be archived.
- [x] Verify the first cycle using the new adaptive recovery schedule.
  Cycle 32 saved a qualifying +750 recovery checkpoint. Cycle 33 ran
  the full policy, rejected its first attempt and accepted 307,413 net
  removals on its second attempt at 1.18318×.
- [x] Test a lower extension LR from identical weights, optimizer state
  and mask for 1,000 steps. Both rates first passed at +750. Only
  7.5e-6 still passed at +1,000. Cycle 34 adopted it for extensions.
- [ ] Measure accepted weights per occupied hour on subsequent adaptive
  cycles, including retries. The controller reviews the trailing three
  cycles and the remaining weekly allocation at each decision. Track
  first passing steps and acceptance on branches using the lower LR.

The [decision report](../../report.md) records thresholds, replay
assumptions and host availability requirements.

## 23 November execution checklist

The first sections record the comparison and launch that preceded the cycle-9
stop. The current 168-hour plan begins at [After the cycle-9 quality stop](#after-the-cycle-9-quality-stop).

The operator resumed work on 23 November. Keep the 2070 free until the
operator explicitly makes it available. Both workloads were stopped on
22 November, the one-cut comparison saved step 191997, and the outlier screen
exited before producing metrics. Run the remaining GPU stages in sequence on
the 5070 Ti.

At that launch the operator resumed work, authorized removal of superseded checkpoints, and set two
completion routes. Reach at least 20× with measured quality, or demonstrate that
pruning can keep running and handling routine decisions without continuous supervision.
The accepted campaign checkpoint at that time was step 191000 (1.09887×, holdout top-1
83.75%). The comparison uses the anchored step 189000 checkpoint and its 400k-image
gradient. The original candidate index file was rotated, so repeat the one-cut
branch from the regenerated cohort used by the four-cut branch.

- [x] Verify both anchors and the gradient's provenance. Copy gradient metadata
  into the experiment input directory, retaining the recorded original path and
  pointing the selection validation at its hard-linked anchor.
- [x] Start the no-new-cut control at 189000 on the 5070 Ti. Keep the 2000 and 3000
  checkpoints on D: for comparison.
- [x] Add opt-in scheduled selections and verify the same final mask, exact
  checkpoint resume at a pending cut, and whole-selection validation on CPU.
- [x] Verify reconstruction of the 0.05 cohort against the historical count
  (3,322,557) and positive wdw sum. Verify the first cut in the four-cut branch.
- [x] Complete the four-cut branch through 3000 steps. Verify all four scheduled
  cuts removed 3,322,557 weights in total and retain the 2000/3000 checkpoints.
- [x] Check the complete pause state at 191997 and preserve the one-cut 191000
  endpoint with hard links. Verify that the trainer resumes from 191997.
- [x] Complete the one-cut branch on the same selection, source and data stream
  through 3000 steps or an emergency stop. The service started it after the
  staged branch exited. The two configs match on source and selection SHA-256.
  The actual checkpoint rotation left the 2000-step endpoint under its tag.
- [x] Compare the fixed absolute and paired holdout criteria at 2000 and 3000
  steps. Neither cut schedule qualified. Record quality, accepted removals,
  and the chosen follow-up in the report.
- [x] Evaluate train10pc for all six retained endpoints, including the tagged
  one-cut 2000-step endpoint, and record those measurements.
- [x] Confirm that the resumed one-cut branch has complete checkpoints at
  191000 and 192000. Remove the superseded step 191997, reclaiming 4.96 GiB.
- [x] Verify superseded manual checkpoints at step 165000 have no downstream
  consumers and that both manual step-166000 endpoints are complete. Remove
  the two superseded directories. This reclaimed 9.93 GiB on D:.
- [x] Implement and test selection of the next budget from the accepted cursor,
  a 1.5× probe after two first-attempt passes, and bounded retries with recovery
  from both base and extension safety stops. The legacy cycle-8 settings contain
  no work artifacts, so the adaptive restart begins at 0.0125.
- [ ] If the cadence experiment succeeds, repeat it from the accepted model.
  Otherwise follow the predeclared control-drift or outlier branch. Test nested
  100k/200k/400k gradients and equal-density defrost only after the cadence result.
- [ ] Launch the next verified campaign on the 5070 Ti. Confirm real progress
  past an acceptance and an automatic continuation, recovery from an interruption
  or injected transient failure, bounded checkpoint retention, and a durable
  status record accessible after the initiating terminal closes. The job should
  retain a good checkpoint and surface a reason if quality or resources force a stop.

### Checks for shorter gradient collection

- [x] Save a JSON sidecar for each gradient snapshot. Record the source checkpoint,
  nominal target, actual sample count and elapsed time. Verify that selection can
  use the real count even when the snapshot rounds up to a batch boundary.
- [x] Implement the equal-count screen with provenance and sample-count checks.
  Restore all weights after each arm and export the shortest candidate only if
  it satisfies the predeclared screen limits against the 400k gradient.
- [x] After establishing the cut cadence, collect both prefixes in one augmented
  400k pass from the same accepted checkpoint using `--snapshots 100000 200000`.
  Verify three dumps against their sidecars. At batch size 64 the expected
  actual counts are 100032, 200000, and 400000. For cycle 8, collect at the exact
  accepted path at step 191000 with the campaign's subset, augmentation and
  dropout seeds (28, 18 and 18). Use the fully validated 400k dump for cycle 8.
- [x] Compare cohorts matched by the 400k selector's weight count on the same
  full holdout in FP32 on the 5070 Ti. Set the full-gradient sum budget to
  0.0125 and cap the count at 8,000,000. Record damage and elapsed gradient time.
- [ ] Reproduce recovery with the shortest candidate that has comparable
  one-shot damage. Use the saved 200k candidate with 1,083,842 weights and the
  complete campaign first attempt at the same density and starting step as its
  reference. Keep the common data order, optimizer settings and horizon.
  Apply the same absolute and paired-window checks. Compare total accepted
  weights per hour, including retries, before changing campaign defaults.

### Conditional outlier screen

- [x] Build and test the equal-count selector and reversible evaluation. The
  standard cut must reproduce the historical count and score sum. The variant
  excludes the largest 1% of live weights in each eligible tensor and fills
  the same count with positive-wdw candidates.
- [x] Launch the screen on the 2070 once both cut schedules have evidence of a
  failed qualifying window. At 190500 the one-cut CE gap was +0.01085. The
  remaining control window had already failed. The idle 2070 had 7024 MiB free
  with sufficient host memory, so the screen replaced its wait with a parallel
  run. Compare the 5070 Ti training speed before and during the screen.
- [x] Verify the report covers the full 10k-image holdout in FP32 and both arms
  mask exactly 3,322,557 weights. Compare smoothed and plain CE, top-1 and the
  fraction of candidates that changed. Record how many standard selections
  the filter excludes in each tensor.
- [x] Test recovery of the variant if both CE measurements improve over the
  equal-count standard cut and top-1 drops by at most 0.20 pp. Use its saved
  cohort and the matching control. Keep the accepted 191000 anchor and both
  recovery endpoints until the comparison is recorded. If the filter misses
  the screen or recovery gate, continue cycle 8 at the last accepted budget
  of 0.0125, reusing the full gradient collected in the prefix study.
  All three paired CE gaps at 2,000 steps exceeded 0.005. The 3,000-step control
  had already failed. Preserve the measured 2,000-step endpoint and proceed
  directly to cycle 8.
- [x] After stopping the variant, verify the decision, checkpoint and downstream
  references. Remove its obsolete step 190000, reclaiming 4.96 GiB on D:.
- [x] Add a single-cohort recovery mode that can reuse the measured control
  after checking its input configuration, complete checkpoints, and the
  three holdout rows in each window. This avoids repeating the same control
  for the screened outlier cohort. Compare the same count through
  `scripts/pruning_cadence.py --method once --reuse-control
  runs/cadence189_control` with a distinct output root and prefix. Supply the
  screened cohort's actual sum with `--expected-sum`.

### Unattended campaign launch and acceptance

- [x] Confirm the earlier units have released the GPU. Use the single-cut 0.0125
  recipe accepted at both 189000 and 191000. Check the initial and accepted
  paths and Windows disk space before launch.
- [x] For the single-cut continuation, launch the adaptive campaign with the
  following user service. For a confirmed staged continuation, pass the verified
  cadence settings when integrating that method. The service owns the process
  tree. Start limits bound unexpected retries, and a quality or input stop exits
  without restarting. At launch `efficient-nn-fast-pruning-191k` collected
  the current cycle's gradient, measured the prefixes and handed the
  validated 400k gradient dump to the campaign.

```bash
systemd-run --user --unit=efficient-nn-fast-pruning-191k \
  --working-directory=/home/timur/efficient-nn \
  --setenv=CUDA_VISIBLE_DEVICES=GPU-2517c6d1-5f5f-8406-5f85-b290e239c548 \
  --property=Type=exec --property=Restart=on-failure \
  --property=RestartSec=120 --property=RestartPreventExitStatus='20 21' \
  --property=StartLimitIntervalSec=2h --property=StartLimitBurst=3 \
  --property=TimeoutStopSec=300 --property=KillMode=control-group \
  /bin/bash -c 'source scripts/env.sh && exec "$@"' pruning \
  .venv/bin/python -u scripts/fast_pruning.py \
  --start /mnt/d/efficient-nn-runs/fast_anchor_173k/cut/ckpt/step_00173000 \
  --out /mnt/d/efficient-nn-runs/fast_173k --cycles 1000
```

- [x] Verify the service and actual child in `systemctl --user status
  efficient-nn-fast-pruning-191k` and `journalctl --user -u
  efficient-nn-fast-pruning-191k`. The campaign writes `status.json` at launch and
  exit, the accepted cursor at every commit, and each quality rejection separately.
  Use unit state to distinguish a live launch from a stale PID after a kill.
  The live cycle-8 trainer applied 1,083,842 weights once at step 191000 and
  progressed past 191200.
- [x] Test a controlled interruption using a disposable CPU branch with the
  real checkpoint save and resume code. After SIGKILL, systemd restarted once,
  resumed step 101 and archived the uncommitted step-102 row. The recovered
  model, AdamW state and scheduler matched the uninterrupted run exactly.
  Checkpoint rotation retained the single complete step-102 checkpoint.
- [x] Reattach from another terminal and verify a new accepted cycle followed by
  training or gradient steps in its successor. Normal operator pause uses `systemctl --user stop
  efficient-nn-fast-pruning-191k`. When quality or resource limits end the
  service, verify the accepted cursor still has its complete checkpoint. Cycle 8
  accepted at step 193000, and cycle 9 loaded that checkpoint and began its fresh
  gradient with 99% measured utilization on the 5070 Ti.
- [x] Verify systemd's restart policy on a disposable process with no GPU or
  checkpoint access. A SIGKILL caused one restart. Exit 20 on the second
  invocation ended the unit with no further restart. The five-minute stop
  timeout was applied. Checkpoint recovery in the live campaign remains to test.
- [x] Verify the service remains available across terminal detach in the
  current logged-in WSL session. On 23 November, Windows automatic sleep on
  AC was disabled (zero standby timeout). Both disk reserves were checked.
- [ ] Check persistence across logout or reboot if needed. The current Linux
  user has `Linger=no` and the run is managed by a transient user service.

### After the cycle-9 quality stop

- [x] Confirm the 06:09 Moscow stop came from three recorded quality
  rejections. Verify the accepted step-193000 checkpoint and cycle-9 gradient.
- [x] Compare the three budgets at both recovery windows. Record the shared
  top-1 dip at 194500 and CE spike at 195750. The 0.01875 probe was not reached.
- [x] Audit the production path against the two advanced lectures, seminar notebook
  and three instructor replies. Compare actual positive and negative loss changes,
  the recovery controls and the cost of the full gradient. [Findings and sources](../../report.md#lecture-audit-and-the-168-hour-budget)
- [x] Make the first accepted ≥20× endpoint a retained milestone in the fast campaign.
  Exercise crossing 20× within a run, resuming above it, checkpoint rotation and
  a later quality stop. The current runner records the endpoint in
  `milestone_20x.json` and keeps the latest accepted checkpoint for continuation.
- [x] Verify that the archived one-cut model's configuration names the available
  `runs/cadence189_inputs/selection.json` and that its SHA-256 matches
  `fd60e20dea2f9da4e871c4baebfac7b4ac53be0e3758810bafc38a3bf24522cc`.
  The parent checkpoint, its Adam state and its 400k gradient are available.

The accepted model has 1.10331× compression and 83.84% holdout top-1.
Budget **168 occupied hours on the RTX 5070 Ti**, starting with the next run.
The RTX 2070 is reserved for the operator. The gap to 20× is 253,387,762 net
weights. The weekly average must reach 1.508M/h. The last two cycles delivered
0.289M/h. At the latest 1.077M cut size, a 2,477-second gradient alone would
leave just 94 seconds for everything else. Use the next GPU block to test a
different way of training the mask at a useful net cut.

**Hypothesis.** Some weights selected by signed wdw are worth returning once
the remaining network begins to adapt. The staged trial used the same frozen
list at four times. An exchange during training can test whether the network
benefits from correcting that choice while its number of live weights stays
fixed. The earlier online campaign used a moving EMA and a changing density.
This comparison uses one fresh initial gradient, a fixed net cut, and a
post-cut gradient paired with the current Adam state to rank weights for return.

- [x] **Reuse the completed comparison.** Branch from the archived parent at
  189000. Reuse its 400k train gradient, the exact 3,322,557-weight positive-wdw
  cut, the unchanged-mask control and the completed fixed-cut metrics. Match
  the data order, augmentation, LR (3e-5), Adam state, and 2,000-step horizon.
  The older parent gives both reference curves at the required density. Keep
  the current accepted checkpoint as the campaign cursor. [Inputs and reference runs](/mnt/d/efficient-nn-runs/cadence_189k/comparison.json)
- [x] **Prepare one exchange at 500 recovery steps.** In a separate branch,
  apply exactly the reference cut. At the source also prevalidate a disjoint
  reserve of the next 500,000 live weights in the original positive-wdw ranking.
  Accumulate FP32 gradients on the newly frozen coordinates during the first
  500 training steps. Rank their expected gain on release with their post-cut
  mean gradient and current bias-corrected Adam moments. Return up to 500,000
  with positive gain, mask the same number from the reserve, and protect those
  returned through the endpoint. Half a million is a proposed test size, about
  15% of the initial cut. Record actual turnover and the signed sums separately.
  The reserve supplies coordinates only. Keep the current trained parameter
  values until the exchange and recheck eligibility at the time of application.
  This fixed reserve isolates the effect against the archived controls. Subsequent
  production cuts require a ranking refreshed on the current weights.
- [x] **Verify topology and resume on CPU before GPU execution.** The audited
  selection path currently bypasses the native prune hook's defrost counter.
  The immediate named selector also omits the native protection check. Account for
  each real mask change exactly once. Check disjoint indices, protection at
  selection and application, equal numbers removed and released, a net mask cut
  of 3,322,557 and resume immediately before and after the exchange. A released
  weight starts at zero. Verify regrowth and literal nonzeros after the next
  optimizer step. A zero exchange is an unexercised intervention. Keep the existing training guards.
- [x] **Launch the matched exchange comparison.** The service
  `efficient-nn-week-exchange.service` waits for the reserve, takes the 5070 Ti
  lock and resumes from complete branch checkpoints after an interruption. The
  trial loaded the correct parent. [Trial metrics](/mnt/d/efficient-nn-runs/week_exchange_189k/week_exchange_189k/metrics.jsonl)
- [x] **Make one quality and time decision.** Train the exchange arm on the
  5070 Ti. Compare with both archived branches at 1,500, 1,750 and 2,000 steps.
  A qualifying window has mean ordinary holdout CE ≤0.690, each CE ≤0.700
  and each top-1 ≥83.50%. At every point require CE
  ≤control +0.005 and top-1 ≥control −0.50 percentage points. Report the change
  versus the fixed mask as well. Charge the original 2,488 s gradient to a
  deployable cycle, plus selection, startup, exchange, training, evaluation,
  and saving. Debit actual time spent on this archived branch once to the week.
  Use the reconstructed full-cycle time only for comparing production recipes.
  At this net cut the initial 168-hour rate allows 132.2 minutes, including
  the share of failed attempts. Update that allowance as compute is spent.
- [ ] **Act on that decision.** A passing recovery and rate qualify the recipe
  for confirmation on the current accepted parent with freshly selected
  coordinates, followed by a six-hour block measured including retries. The
  archived diagnostic contributes zero new campaign removals. A quality miss
  ends this exchange hypothesis at the tested size and time. The distinct
  follow-up would change the initial selector to penalize disagreement across
  disjoint training samples at the same net cut. A quality pass with a time
  miss calls for timing the dominant phase before another production block.
- [x] Read the split-gradient screen and recovery decision. The exchange was
  rejected with mean CE 0.69931 and minimum top-1 83.32%. The queued screen
  compares a 3,322,557-weight cut ranked by agreement in two disjoint training
  samples. A qualifying screen launches the matched 2,000-step recovery arm.
  [Current decisions](../../report.md#matched-exchange-result)
- [x] Screen equal global, pointwise and attention cuts on the accepted
  parent with its saved 400k gradient. The global arm had the smallest
  increase in smoothed CE and the highest immediate top-1 at 83.95%.
- [x] Complete the new control and the equal-count recovery from the accepted
  parent. The service uses the existing absolute and paired gates at 2,000
  steps and retains one complete checkpoint per arm. The control passed.
  The fixed cut missed mean CE and minimum top-1, and the launch gate
  declined production with it.
- [x] Queue the production decision in `efficient-nn-week-production.service`.
  It waits on the GPU lock, validates the comparison and rate, and starts
  a fresh campaign from the qualifying checkpoint with the occupied-time
  ledger. Exit 20 records the quality or rate rejection without a restart.
  Each accepted cycle records the measured and required rates, charging
  all attempts since that cycle started.
- [x] Verify production accepted checkpoints, a live successor and an
  acceptable rolling rate before handing over to multi-day monitoring.
  At 20:37 Moscow time two first-attempt cycles averaged 2.23M net
  accepted removals/hour and the 5070 Ti was training cycle 3.

**How to spend the week and go past 20×.**

- [ ] Use the first six occupied GPU-hours as a decision point for the matched
  experiment and, if it passes, confirmation from the accepted checkpoint. Reuse
  the archived controls. Log run start/stop intervals, accepted live count and time
  for gradients, training, evaluation and writing. Include failed work and exclude
  idle time between runs. Debit overlapping activities on the same card just once.
  Six hours of diagnostics alone leave 162 hours and a required 1.564M net/h.
- [ ] Confirm that a cheaper, refreshed score predicts the cost of actual cuts
  before enabling frequent cuts between recovery evaluations. Check both signs on
  the same deterministic training sample used to score them, then on the independent
  holdout. Reuse the dense audit's paired fractional-removal check on a current cohort.
  Compare the actual change at a small fraction and at full removal with the signed
  derivative scaled by that fraction. Preserve identical inputs and dropout realizations
  within each comparison and check the unchanged baseline for numerical noise.
  The earlier EMA had only 48.6% agreement in the relevant positive bin.
  [Existing audit and controls](step4-gradient-audit.md)
- [x] Measure both signs on the current checkpoint with short and full
  frozen gradients. On a deterministic 4,096-image training sample,
  fractional changes followed the expected signs and full positive removal
  reversed its expected gain. Test recent training means in the moving
  trial and judge the completed recovery. The positive holdout cost at
  a sum of 0.0125 was 0.00569 on the short estimate.
- [ ] For a first moving-mask comparison use the archived four event times (0, 250,
  500 and 750 training steps) and its 2,000-step recovery horizon. At each event
  re-rank currently eligible weights. Use 0.0125 as a candidate positive sum per event
  only if the current screen supports it. Introduce a negative budget only at a lower,
  independently measured tolerable cost. Separate production cut and return ticks.
  Record both signed sums, actual net count and all compute time. Four updates at the
  same nominal sum can yield a different net density after re-ranking and returns.
  The historical two curves remain the matched controls for the fixed-density exchange.
- [x] Start the four-event recent-gradient trial after an initial 250-step
  collection window. Its positive sum of 0.0125 triggered the emergency
  limit at the third cut. A single repeat uses 0.00625 and has a separate
  gate for sustained production.
- [x] If the repeat misses quality, test the same 3.32M current-parent cohort
  with gradual attenuation. Compare the same 2,000-step window. This tests
  finite displacement without changing the final mask or recovery limits.
  The repeat missed its window and the attenuation branch started at 17:38.
- [x] If attenuation fails, extend the saved moving-mask endpoint by
  1,000 steps with its mask fixed. Its final check met the individual
  bounds and paired CE limit. Reuse the matching control checkpoint if the
  branch qualifies on absolute limits, then measure the full paired window.
  The unchanged-mask extension missed with mean CE 0.69530. It repeated the
  prior CE spike at 195750.
- [x] Check the same data slice on the no-cut control and compare the
  extension at 1.5e-5. Keep the original absolute and paired windows.
  Use the lower LR only for the recovery extension if this trial qualifies.
  The no-cut control repeated the spike. The lower-LR cut passed absolute
  quality and missed two paired CE comparisons.
- [x] Compare from the recovered no-cut parent at LR 1.5e-5 throughout.
  Test the same recent-gradient schedule and sum of 0.00625. Preserve
  the earlier rollback and require the same paired tolerances. Proceed
  automatically when the result also meets the remaining-time rate.
  The absolute window passed and paired CE missed on two measurements.
- [x] Confirm a positive sum of 0.0045 from the same recovered parent.
  Reuse the completed control. On promotion observe the accepted
  production trace and at least one successor before handing over.
  The paired window passed and production continued through both accepted
  cycles automatically. See the [active campaign report](../../report.md#lecture-audit-and-the-168-hour-budget).
- [ ] Advance production in six-hour blocks from accepted checkpoints. After each block
  recompute `(live - floor(total / 20)) / remaining_gpu_hours` until crossing 20×
  and compare with accepted net removals per occupied hour. Track attempts and gross
  removals, actual returns and live counts. If rate lags, use the timing breakdown.
  If the control also deteriorates, check the recovery recipe and train/holdout gap.
  If the paired gap grows, adjust the selection or return regime before the next
  block. Recheck signed cost curves after a regime change or a shift in density.
- [ ] Plot holdout and train top-1 against compression and plot their CE on a common
  log scale. Record single failed windows as trial failures. To investigate a knee,
  return to the last accepted point and test a more recovery-oriented setting or
  a gentler signed budget. Look for a continuing downward trend across successive
  densities that persists after that check. Revisit weight decay or dropout one
  at a time if the train and holdout trends suggest excess regularization.
- [ ] At 20× verify the milestone checkpoint and continue from the accepted model.
  Record the highest accepted compression, its accuracy and the first confirmed range
  of persistent deterioration if observed. At compute exhaustion save the accepted
  model and report whether quality was still holding or the tested regime had reached
  that range. Use official validation only in the final evaluation. The fast runner
  enforces quality and the requested cycle boundary. Account for the 168 hours from
  the run intervals at block boundaries and reserve time for the last save and evaluation.
  The historical paired `scripts/live_pruning.py` reproduces a separate November 20
  run with its original stopping rule. The week uses the fast campaign entry point.

**Paused at the operator’s request on 19 November.** The accepted restart is 164000. The cut extension reached 167000 and the historical control saved 166750. Use the [manual launch checklist](../manual-launch.md) for current decisions. Earlier proposals below record the experiment history.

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
- [x] User approved the proposed trial settings and launch.
- [x] Run control, inspect its trajectory and guard before running cut branches.
- [x] Run each cut separately; compare loss/top-1 at matching steps with the control.
- [x] Measure recovery time: return to within control +0.005 CE for three consecutive evals, without sustained
      top-1 loss exceeding 0.5 percentage points. Top-1 on 10k is noisy; prefer the full trajectory.
- [x] If guards trigger, inspect and allow longer paired recovery rather than ramp automatically.
- [x] If recovery is acceptable, prepare an iterative pilot: refresh gradients at current weights,
      cut once, allow measured recovery, remeasure. The user approved the scale-up plan on 2026-11-19.
- [ ] Separately test unsigned sub-floor cuts, then defrost, once the positive-only path is understood.

## Original trial launch commands (completed)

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
- [x] Complete cycles 2–5 or record a measured quality/resource stop: cycle 4 failed the paired gate;
      cycle 5 did not start.
- [x] Summarize the completed pilot before selecting a longer pruning schedule (below).

The continuation entry point is `scripts/pruning_pilot.py continue`. Each cut and control retains the
0.70 CE / 0.82 top-1 absolute stops. The paired criterion is +0.005 CE / -0.005 top-1 at matching steps.
The control continues from its own checkpoint to preserve the same data stream. The existing historical
stop in cycle 1 is accepted only after verifying its completed paired recovery. New safety stops end the queue.

## Pilot outcome and paired recovery extension, 2026-11-19

The continuation log is `runs/pruning_pilot/continue.log`. Cycles 2 and 3 passed at steps 156000 and
158000. Cycle 4 selected 99,090 positive weights with a 1e-3 sum budget and trained both branches to
160000. Its cut branch missed the +0.005 CE paired limit at 159500 (+0.008323) and 159750 (+0.006895),
although the endpoint itself passed. No cycle-5 artifact exists. Compression after cycle 4 is only
1.001732; continuing at approximately 100,000 weights per cycle cannot reach substantial compression
in the time box.

`pilot04_recovery_cut` and `pilot04_recovery_control` each continued their own 160000 checkpoint for
1,000 steps with no new cut, evaluation every 250 steps, and the 0.70 CE / 0.82 top-1 emergency limits.
New `runs/` symlinks put their checkpoints on D: because Windows C: had 7.2 GiB free; each checkpoint is
about 4.96 GiB. Original runs remain intact. All three final pairs passed:

| step | cut − control plain CE | cut − control top-1 |
| --- | ---: | ---: |
| 160500 | +0.003594 | −0.14 pp |
| 160750 | +0.001773 | −0.29 pp |
| 161000 | −0.000152 | −0.22 pp |

`pruning_pilot.check_recovery` accepted the complete 161000 cut and control checkpoints. The next trial
uses a fresh 400k-image gradient from the cut checkpoint, with the weak augmented and smoothed training
objective. Re-measure positive and negative linearity on the same eligible non-stem weights, then select
a positive-only 3e-3 budget if its one-shot loss is acceptable. The selection command now accepts an
explicit budget and count cap; the old 100,000 cap cannot be used for the larger cut. No automatic
negative cut, defrost or rate ramp is part of this trial. Keep the paired control, 250-step evaluations,
2,000 recovery steps and the existing recovery and emergency gates.

## Guarded iterative campaign implementation

`scripts/pruning_campaign.py` prepares the longer paired run after an enlarged cut has passed recovery.
It takes cut and control checkpoints at the same step, a fixed positive sum budget and count cap, the
number of cycles, recovery steps, and a D: output directory. Each cycle refreshes the gradient on 400k
augmented training images, applies a named selection once, trains both branches on the matched data
stream, and checks the last three paired holdout evaluations. A failed quality gate, safety stop,
incomplete checkpoint, incompatible resume artifact, insufficient GPU memory or insufficient D: space
ends the campaign before another cut. The script does not change the budget automatically or delete
old artifacts. A test verifies that a failed paired gate prevents the next cycle.

This campaign is prepared; its inputs depend on the scale trial's measured and recovered checkpoints.

## Fresh-gradient scale measurement, 2026-11-19

The recovered 161000 cut checkpoint was measured using 400,000 training images with the weak augmented,
smoothed objective. At the non-stem 1e-8 floor, positive cohorts of 99,013, 306,705 and 914,437 weights
(sum budgets 1e-3, 3.162e-3 and 1e-2) moved fp32 smoothed holdout loss by −0.000161, −0.000949 and
−0.001806. Plain CE moved by −0.000930, −0.000528 and +0.001577. Negative cohorts cost smoothed loss
at all three budgets. `runs/` stores the JSON curves on D: under `scale_161000/`.

The exact 3e-3 positive selection has 291,405 weights and was saved as
`/mnt/d/efficient-nn-runs/20261119/scale_161000/selection_0p003.json`. It is a measured scale-up from
the 99k pilot cuts. The next branch applies it once at 161000, with 2,000 paired recovery steps and no
automatic further cut. Windows C: had only about 7.2 GiB free; archive and compaction were attempted
before training, with the outcome recorded below.

## Larger cut recovery check, 2026-11-19

The 3e-3 selection was applied once to the recovered cut branch at 161000. `scale03_cut` and
`scale03_control` reached complete 163000 checkpoints on D: without emergency stops. Compression was
1.002721. The final paired plain-CE differences at 162500, 162750, 163000 were +0.001844, +0.008442,
and +0.002936. The 162750 pair failed the +0.005 criterion, so 163000 was not accepted as the next
cut start. Both branches were extended for 1,000 steps without another selection, under
`scale03_recovery_cut` and `scale03_recovery_control`. The 163500, 163750 and 164000 paired
CE differences were +0.000815, +0.003269 and +0.001510; top-1 differences were +0.17, −0.03 and
−0.11 pp. Both complete 164000 checkpoints passed `check_recovery` and are the next cycle's inputs.

A one-cycle 3e-3 probe ran from those checkpoints via `scripts/pruning_campaign.py`. Its fresh 400k-image
gradient selected 291,817 positive weights once. Cut and control reached complete 166000 checkpoints
on D: without emergency stops. The last three paired plain-CE gaps were −0.001305, +0.007879 and
−0.000307; the 165750 pair failed the +0.005 gate, so the campaign stopped before cycle 2.
`campaign03_recovery_cut` and `campaign03_recovery_control` started matched 1,000-step extensions. The control is paused at 166750. A new cycle requires three passing final pairs and both
complete 167000 checkpoints.

Full-holdout linearity at the 164000 source using that fresh gradient measured positive budgets
1e-2 / 3.162e-2 / 1e-1: smoothed Δloss −0.000788 / −0.001917 / +0.015077; plain-CE Δloss
+0.000114 / +0.005474 / +0.053037. The 3.162e-2 selection is prepared separately under
`/mnt/d/efficient-nn-runs/20261119/scale0316/selection.json` (2,525,156 weights, count cap 3 million).
It has not been applied. Because the fixed 3e-3 cycle adds only about 0.1% sparsity, test this
larger scale against a new sibling control initialized from the identical 164000 cut checkpoint. Do not treat the one-shot curve as a passed recovery test.

The elevated compaction attempt failed with a VHDX-in-use DiskPart error after `fstrim`; its transcript
does not establish a successful compact. Windows later reported 65.6 GiB free on C: for an unknown
reason. All new artifacts remain on D:.

## 20 November live pruning

Cycle 3's 100k-gradient cut failed the final paired loss limit after a 1,000-step extension. The 400k-gradient retry selected 915,125 weights at budget 0.01. A restart bug appeared after rejected checkpoints were removed: the retry reused the deleted first-attempt control name. The runner now resumes an existing retry directly and creates a separate control when the first-attempt checkpoint is absent. The retry control is training from accepted step 170000.

If that retry still misses the paired recovery limit, one final attempt selects a 0.005 positive budget from its existing 400k gradient. The script reuses the same accepted parent pair and complete control checkpoint. This preserves the measured gradient pass and leaves the strongest accepted checkpoint available on a second failure.

## Exploratory speed phase after cycle 3

The cycle-3 fallback accepted only 477,124 more weights after multiple paired branches and gradient passes. That rate is insufficient for substantial compression within a week. `scripts/fast_pruning.py` is a separate continuous trial from the preserved accepted step-173000 checkpoint. It starts with a fresh 400k-image gradient, positive budget 0.0316228, a 3-million-weight cap and 2,000 fine-tuning steps per cut. It omits the no-new-cut training branch on each cycle. Each of the final three holdout evaluations must have plain loss at most 0.675 and top-1 at least 83.5%; the existing 0.70/82% emergency limits remain active. One 1,000-step recovery extension is allowed. If quality still misses, retry from the last accepted checkpoint with half the budget, reusing the gradient, up to two times. Store the current accepted checkpoint and remove superseded run checkpoints after acceptance. These absolute limits are a new exploratory protocol, not a retrospective pass under the earlier paired +0.005 criterion.

- [x] Start the 0.01 fallback cut directly from accepted step 166000 with the saved 400k gradient and reuse its completed sibling control.
- [x] Queue paired evaluation, a 1,000-step recovery extension, one retry, and rotation of the continuation's superseded checkpoints.
- [ ] Measure recovery at 168000 and, on acceptance, test the 100k-image refresh with the same budget.

## 26 November recovery and second-GPU rollout

- [x] Implement the bounded improving-window continuation and preserve its evaluation history on resume.
- [x] Run mask updates, the LR change and fixed-mask recovery in one trainer with an absolute step schedule.
- [x] Bound new LR and cadence comparisons to four occupied RTX 5070 Ti hours, including matched controls.
- [x] Add fixed-mask RTX 2070 FP16 training, a resource and overlap benchmark, and an advisory LR comparison.
- [ ] Record the first live integrated endpoint, the matched LR result, and the measured RTX 2070 effect.
- [x] Review two successive throughput windows. Eight cuts per cycle met both calendar rates in cycles 203–214.

## 28 November adaptive RMS rollout

- [x] Reproduce the fixed-ceiling shortage and replay its first three-cycle pace warning at cycle 137.
- [x] Implement per-window adaptive selection, exact signed budgets and recurring calendar pace checks.
- [x] Exercise fixed-parent qualification and interrupted cursor publication through the campaign entry point.
- [x] Qualify the first adaptive branch against its same-parent fixed-mask sibling on the RTX 5070 Ti.
- [x] Measure two consecutive nonoverlapping six-cycle windows and verify the next production cut.
  Cycles 203–208 delivered 1.936M accepted removals/hour and 209–214 delivered 2.306M/hour.
  Cycle 215 selected 129,607 positives at step 702382. [Window and checkpoint audit](../../runs/diag/deadline_adaptive_12_cycles_20261128.json)
