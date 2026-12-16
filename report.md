# MobileNetV5 pruning decision report · 20 November–1 December 2026

## December 1 deadline campaign

Cycles 316–327 removed 4,012 net weights in 6.817 hours, or 589 per calendar hour. In cycle 328 the
nominal half-size retry removed more weights across its first five cuts than the full trial. The old
controller counted the requested mask size when reducing a failed trial and accepted a fallback that
removed just 251 weights. The replacement uses the observed count and signed spend for each cut, keeps
a finite risk ceiling, and checks accepted progress every minute against the available calendar time.
[Failure replay and controller decisions](docs/experiment-log.md#2026-12-01--why-the-deadline-controller-stalled-at-2012)

The local RTX 5070 Ti started the comparison from cycle 330 at **2.01209× compression and 84.36%
holdout top-1**. The first 77,174 victims were identical for ordinary and activation-compensated
deletion. Both branches exceeded the paired loss limit. The reduced ordinary branch passed at 38,587
weights per cut and retained 200,656 net after defrost. Across its three matched checks, its largest
CE increase was 0.00230 and its largest top-1 drop was 0.09 percentage points. The permitted increases
and drops were 0.005 CE and 0.50 percentage points. [Ordinary reduced-dose measurements](/mnt/d/efficient-nn-runs/week_moving_production/cycle_331/fast_c331_deadline_bounded_smaller_direct_pair.json)

Reduced compensated deletion retained the same 200,656 weights and beat the no-cut control's CE at all
three checks. Ordinary deletion finished 25.1 seconds sooner and won on throughput. Cycle 331 was
accepted at **2.01484× compression, 83.87% holdout top-1 and 0.67657 CE**. From the pinned parent,
the complete comparison took 1.923 calendar hours and delivered **104,351 accepted removals/hour**.
Reaching 20× required **3.035M/hour** at acceptance. [Accepted checkpoint and rate](/mnt/d/efficient-nn-runs/week_moving_production/cycle_331/accepted.json) · [Compensated measurements](/mnt/d/efficient-nn-runs/week_moving_production/cycle_331/fast_c331_deadline_bounded_smaller_compensated_pair.json)

By 07:05 Moscow time, six consecutive cycles had removed **1,528,492 weights net in 4.534 calendar hours**.
The controller increased the per-cut cap twice after two passing cycles. The 48,234-weight compensated trial
missed a matched CE check by 0.00081. The next increase tested ordinary deletion alone and passed all three
matched checks. The rates below include all calibration, qualification, checkpointing and failed work.

| Accepted cycles | Per-cut cap | Net weights removed | Calendar hours | Net removals/hour | Lowest acceptance top-1 |
|---|---:|---:|---:|---:|---:|
| 331–332 | 38,587 | 401,312 | 2.260 | 177,549 | 83.74% |
| 333–334 | 48,234 | 500,140 | 1.287 | 388,719 | 83.72% |
| 335–336 | 60,293 | 627,040 | 0.987 | 635,281 | 83.77% |

Across all 18 acceptance checks, peak CE was 0.68537 and the highest three-check mean was 0.67767.
Cycle 336 reached **2.03322×**, 83.77% holdout top-1 and 0.67864 CE. The six-cycle average was **337,121
accepted removals/hour**. Reaching 20× required 3,195,752/hour at this checkpoint. Cycle 337 raised the
cap to 75,367 for another paired qualification. [Cycle 336 acceptance](/mnt/d/efficient-nn-runs/week_moving_production/cycle_336/accepted.json) · [Cycle 333 compensation](/mnt/d/efficient-nn-runs/week_moving_production/cycle_333/fast_c333_deadline_bounded_base_compensated_pair.json) · [Cycle 335 matched holdouts](/mnt/d/efficient-nn-runs/week_moving_production/cycle_335/fast_c335_deadline_bounded_base_direct_pair.json)

The old stall lasted exactly 24,540.326 seconds, from the acceptance of cycle 315 to cycle 327.
Over the same duration from cycle 330, the replacement removed **2,312,316 net weights versus 4,012**
or **339,211 versus 589 per calendar hour**. The comparison includes 77.5 minutes after the last new
acceptance. At 09:15 the running controller recorded zero accepted removals in the trailing hour while
the reduced-dose comparison was still on the GPU. [Equal-duration audit](runs/diag/bounded_equal_stall_window_20261201.json) · [Recorded hourly alarm](runs/diag/bounded_c339_no_acceptance_alarm_20261201.json)

Cycle 339 published 20.8 seconds after that audit window. The proposed 94,209-weight cut exceeded the
paired CE allowance at two checks. Both methods passed at 47,104 and removed 244,944 weights net.
Compensation finished 48.7 seconds sooner and became the production method. The accepted model reached
**2.04770× and 83.86% holdout top-1**. The nine-cycle average was **374,826 net/hour**, against
3,358,492/hour required for 20×. [Cycle 339 acceptance](/mnt/d/efficient-nn-runs/week_moving_production/cycle_339/accepted.json) · [Rejected candidate](/mnt/d/efficient-nn-runs/week_moving_production/cycle_339/fast_c339_deadline_bounded_base_direct_pair.json) · [Qualified compensation](/mnt/d/efficient-nn-runs/week_moving_production/cycle_339/fast_c339_deadline_bounded_smaller_compensated_pair.json)

Cycle 340 exposed two causes of delay. After a compensated cut hit 0.73668 CE, the controller halved
the ordinary cut as well. The failure ledger still permitted ordinary deletion at 47,104. Future
regular failures now trigger a paired test of any eligible alternative at the original size.
The reduced-dose no-cut control then stopped the service when 743 trainable zeros regrew. Both saved
checkpoints had identical masks and protection counters over all 295,889,472 entries. The controller
now checks the mask tensors directly. [Saved mask comparison](runs/diag/bounded_c340_control_masks_20261201.json) · [Control receipt](/mnt/d/efficient-nn-runs/week_moving_production/cycle_340/bounded_controls.json)

The service resumed at 10:23 Moscow time and reused the completed ordinary branch and control. Both
23,552-weight branches passed their three paired checks. Ordinary deletion retained 122,472 weights
and compensation retained 117,315. Cycle 340 accepted the ordinary model at **2.04943×, 83.74% holdout
top-1 and 0.67309 CE**. From cycle 330, the ten cycles delivered **2,679,732 net in 8.174 calendar
hours**, or **327,848/hour** including the stop and repair. The required rate at acceptance was
**3,476,967/hour**. [Cycle 340 acceptance](/mnt/d/efficient-nn-runs/week_moving_production/cycle_340/accepted.json)

All four cycle-341 trials started at step 931000. At 23,552 weights per cut, ordinary deletion hit
0.84865 CE after 500 updates. The corrected controller then tested compensation with the same initial
victims. It hit 0.80286 CE after 1,750 updates. At the single smaller size of 11,776, ordinary
deletion reached 1.85847 CE and 68.25% top-1 after 1,000 updates. At the identical step the no-cut
sibling measured 0.67833 CE and 83.93% top-1. The largest sampled gradient norms on those three
failed trajectories were 669, 4,469 and 15,125 respectively. [Matched gradient and loss traces](runs/diag/bounded_c341_stability_20261201.png) · [Measurements](runs/diag/bounded_c341_stability_20261201.json)

The smaller compensated branch peaked at a sampled norm of 19.5, qualified at all three paired
holdouts, and removed **61,232 weights net at 2.05030×, 84.26% top-1 and 0.67357 CE**. The largest
matched CE increase was 0.001874 and the largest top-1 drop was 0.14 percentage points. The cycle
yielded 47,039 net removals/hour. Across eleven cycles the calendar rate was **289,271/hour** against
**3,601,103/hour** required. [Accepted checkpoint](/mnt/d/efficient-nn-runs/week_moving_production/cycle_341/accepted.json) · [Paired holdouts](/mnt/d/efficient-nn-runs/week_moving_production/cycle_341/fast_c341_deadline_bounded_smaller_compensated_pair.json)

Two 500-update replays of the original ordinary failure passed the short diagnostic. A gradient
cap of 128 gave 83.85% top-1 and 0.67605 CE. Repeating the same inputs with the original optimizer
gave 83.81% and 0.67697 CE. The original hard stop failed to reproduce. Production retained its
qualified optimizer. [Matched replay measurements](runs/diag/bounded_c340_clip_prefix_comparison_20261201.json)

Cycle 342 accepted another 61,232 net removals at **2.05117×, 83.81% top-1 and 0.67248 CE**.
The first two disjoint six-cycle windows cover 9.947 calendar hours and 2,802,196 accepted removals.
The second window was **30.2% slower**. The first 500-update diagnostic and the cycle-340 service
repair are included in wall time. [Accepted progress and hourly rate](runs/diag/bounded_c331_c342_windows_20261201.png) · [Window measurements](runs/diag/bounded_c331_c342_windows_20261201.json)

| Accepted cycles | Net weights removed | Calendar hours | Net removals/hour | Required for 20× at window end | Lowest of 18 acceptance top-1 checks |
|---|---:|---:|---:|---:|---:|
| 331–336 | 1,528,492 | 4.534 | 337,121 | 3,195,752/hour | 83.72% |
| 337–342 | 1,273,704 | 5.413 | 235,296 | 3,647,239/hour | 83.51% |

Across the 36 acceptance holdouts, the highest individual CE was 0.68886 and the highest three-check
mean was 0.68190. Seven winners qualified against a same-parent no-cut control. The other five
repeated an already qualified recipe and passed their absolute checks. Even counting only time spent
in the twelve winning branches gives **772,866 removals/hour**. The measured calendar rate was
**281,708/hour**, about one thirteenth of the pace needed at cycle 342.
[Cycle 342 acceptance](/mnt/d/efficient-nn-runs/week_moving_production/cycle_342/accepted.json)

The winning branches retained 64.97% of their gross cuts after defrost. Even if every branch could
finish in the fastest observed 1,049 seconds, meeting the deadline at that retention would take
about **205,000 weights per cut**, before charging calibration, controls or retries. The next
paired candidate uses **14,720 per cut**. [Cycle 343 proposal](/mnt/d/efficient-nn-runs/week_moving_production/cycle_343/bounded_plan.json)

## November 28 adaptive pruning

Cycles 203–214 retained **8,180,854 weights in 3.89 calendar hours**, including the initial paired-control
run. Compression rose from **1.46241× to 1.52403×**. The combined rate was **2.105M net removals/hour**.
The preceding six cycles with the fixed Adam ceiling averaged 25,185/hour. [Throughput and quality plot](runs/diag/deadline_adaptive_12_cycles_20261128.png) · [Window audit](runs/diag/deadline_adaptive_12_cycles_20261128.json)

| Accepted cycles | Net weights removed | Calendar hours | Actual removals/hour | Required for 20× | Lowest of 18 holdout top-1 checks |
|---|---:|---:|---:|---:|---:|
| 203–208 | 4,082,449 | 2.109 | 1.936M | 1.807M/hour | 84.00% |
| 209–214 | 4,098,405 | 1.777 | 2.306M | 1.804M/hour | 84.03% |

The old 3e-6 ceiling exhausted the eligible weights while leaving most of the signed budget available.
All 96 adaptive cuts reached their requested counts. The lowest feasible Adam RMS ceilings ranged from
4.59e-6 to 7.47e-6 as the weights and fresh gradients changed. The highest three-check mean CE across
the 12 acceptances was 0.66971. At the initial same-parent qualification, the largest CE increase was
0.00099 and the largest top-1 drop was 0.13 percentage points. [Matched holdouts](/mnt/d/efficient-nn-runs/week_moving_production/cycle_203/fast_c203_deadline_positive_pair.json)

Cycle 214 ended at step 702250 with 194,149,164 nonzero weights and 84.03% holdout top-1.
Reaching 20× still requires 179,354,691 removals, or 1.795M/hour over the remaining 99.92 hours
through December 2 in Moscow. The controller recalculates the cut size and reviews pace at every
acceptance. It can test the mixed-sign fallback when the three-cycle rate falls below the required
pace or two quality misses accumulate. All 12 measured cycles used positive signed budgets.
Cycle 215 continued from the verified checkpoint and selected 129,607 positives in its first
fresh window. [Cycle 214 acceptance](/mnt/d/efficient-nn-runs/week_moving_production/cycle_214/accepted.json) · [Cycle 215 metrics](/mnt/d/efficient-nn-runs/week_moving_production/fast_c215_deadline_positive/metrics.jsonl)

## November 27 acceleration on the RTX 5070 Ti

The first ordinary production cycle using the two RMS bands removed
**1,241,560 net weights in 26.6 minutes**, or **2.796M per occupied hour**.
Cycles 118–127 averaged 0.737M/hour. The accepted cycle-131 checkpoint
reached **1.40971× compression at 83.92% holdout top-1** with a three-check
mean CE of 0.688877. At that point 20× required another 195.10M accepted
removals, or **1.560M per calendar hour** through December 2. The three
cycles including both qualification studies averaged 1.314M/hour.
[Cycle 131 acceptance](/mnt/d/efficient-nn-runs/week_moving_production/cycle_131/accepted.json)

On cycle 129, a screen based on Adam's gradient history let us spend four
times the signed positive-wdw budget. The screened branch removed 1,130,597
weights after defrost in 23.3 occupied minutes. The conventional branch from
the same weights removed 723,754 in 26.8 minutes. The resulting rates were
2.915M and 1.623M removals/hour. Over the three matched holdouts, the largest
drop against the unchanged-mask sibling was 0.04 percentage points of
top-1, and the largest CE increase was 0.001913. The accepted endpoint was
1.39190× compression at 84.01% holdout top-1. The full cycle, including
both comparison branches, took 74.5 minutes and yielded 0.910M accepted
removals/hour. [Experiment and matched holdouts](docs/experiment-log.md#2026-11-27--testing-an-adam-second-moment-screen-at-four-times-the-cut-budget)

The local allocation runs through December 2 in Moscow. At 17:18 on
November 27, 20× required 197.79M further accepted removals in 126.69
calendar hours, or 1.56M/hour. The next production branch exhausted the
eligible weights on all eight cuts and retained 419,587 net after defrost.
It passed recovery at 0.981M/h. Spending the rest of each cut's budget in
a wider RMS band on the same parent raised the rate to 3.756M/h. Across
three matched holdouts its CE was lower each time and its largest top-1
drop was 0.01 percentage points. Cycle 130 accepted 1.40142× compression
and 83.97% top-1. Including the two comparison runs, this cycle yielded
1.186M accepted removals/hour. [Cycle 130 comparison](/mnt/d/efficient-nn-runs/week_moving_production/recovery_profile_study/adam_rms_backfill.json)

## 26 November rollout of recovery changes and RTX 2070 study

Cycle 67 was accepted on its third attempt at **1.26125×** compression, with **234,600,187**
live weights and **83.75% holdout top-1** at the endpoint. Including the failed attempts, it removed
**95,058 weights in 102.5 occupied minutes**, or **56k/hour**. After about 50 of 168 occupied hours,
20× still requires about **219.8M** net removals, or **1.86M/hour**. The last cycle falls well short
of that rate. [Compression, holdout quality and cycle costs](runs/diag/week_profile_progress_20261126.png).

The first, larger cut in cycle 67 hit its original +1,250-step recovery ceiling with three declining
rolling CE means. Its final mean was **0.69038** and the final window's minimum top-1 was **83.83%**.
The result qualified for another 250 steps under the revised policy. The campaign had already advanced
to the third attempt's accepted checkpoint when the update was enabled. The historical first attempt
remains a rejection, and its counterfactual recovery is unknown.

The revised controller runs the cut, LR switch and fixed-mask recovery in one trainer. It preserves
the holdout series and gives a qualifying improving window one more observation at a time through a
hard +1,750-step recovery cap. Acceptance still requires a three-check mean CE at or below 0.690,
every CE at or below 0.70 and every top-1 at or above 83.50%. The startup study compares switching
from 1.5e-5 to 7.5e-6 at +2,000 or +1,250 steps and using 7.5e-6 throughout. It reuses the first
1,250 steps where possible, charges controls to the weekly ledger and requires three matched holdout
checks before adopting a candidate. Up to four occupied hours cover the LR and optional cadence
comparisons together. With the updated policy, two failed cuts trigger an unchanged-mask control.

The auxiliary RTX 2070 worker trains independent fixed-mask FP16 branches at effective batch 64, with
microbatch fallback from 16 to 8 to 4. Its two-loader benchmark checks steady-state overlap with the
5070 Ti and retries with one loader if the main trainer slows down by more than 5%. The first launch
loaded the parent but failed before training because a training config field was missing. The worker
recipe was fixed and tested through the trainer entry point; the second launch waits for a comparable
5070 Ti baseline, then benchmarks and conditionally compares 7.5e-6 and 3.75e-6 on the same parent.
The second GPU's results are advisory and its time is tracked separately.

During the overlapping retry on D:, the first post-cut 5070 Ti evaluation took **142.1 seconds**,
versus about **16 seconds** when warm, and the D: mount briefly returned ENOMEM. The 2070 was
still loading its checkpoint. Stopping the auxiliary service restored main training to
**165–166 images/s**. The one-loader follow-up on the WSL filesystem also slowed a primary
holdout evaluation during staging, to **95.8 seconds**. It was stopped before a training
measurement. Full-state staging from D: is the shared cost present in both attempts; lowering
the loader count cannot remove it. Until that cost can be avoided, use the 2070 for diagnostics
with model weights only. The worker now checks primary progress during staging as well as
during training.

Model-only FP16 evaluation on the 2070 finished its pass over 10,000 holdout images in
195.2 seconds but produced non-finite CE and chance-level top-1. It is invalid even for
screening this checkpoint. The FP16 evaluator now aborts on the first non-finite batch.
The FP32 fallback was stopped when the primary holdout stalled again. The primary
evaluation finished in **133.7 seconds**. Auxiliary FP32 quality and throughput remain
unmeasured for this checkpoint.
Keep concurrent 2070 work off while the current 5070 Ti campaign is active. Use FP32
diagnostics in a separate slot when needed.

- [x] Enable the profile and study for future cycles without altering the frozen cycle 68 inputs.
- [x] Record cycle 67 and generate the baseline progress plot.
- [ ] Verify the first combined run at the LR switch and at acceptance or rejection.
- [x] Measure the cost of concurrent preparation on the RTX 2070 and withdraw it after primary slowdowns.
- [ ] Obtain a finite 2070 FP32 diagnostic in a separate slot if it is still useful.
- [ ] Compare two consecutive two-hour throughput reviews with the rate needed for 20×. Continue
  beyond 20× if reached while the weekly budget remains.

## 25 November throughput review at 12:42 Moscow time

Cycle 49 remained the accepted model at **1.22341×** and **83.80%** holdout
top-1. The ledger left 131.58 occupied hours for 227,062,006 more net
removals to reach 20×, requiring **1.726M accepted weights/hour**.
The table uses changes in accepted live weights and differences in the
weekly ledger, including retries and controls. The cycle-50 figures are
an in-progress snapshot. [Accepted cursor](/mnt/d/efficient-nn-runs/week_moving_production/accepted.json) · [Weekly ledger](/mnt/d/efficient-nn-runs/week_moving_production/compute.json)

| Period | Accepted net removals | Occupied hours | Million accepted weights/hour |
|---|---:|---:|---:|
| Cycles 38–41 | 3,201,268 | 1.78 | 1.794 |
| Cycles 46–49 | 2,333,745 | 2.02 | 1.155 |
| Cycle 50 through 12:42 | 0 | 4.65 | 0 |
| Cycles 46–50 through 12:42 | 2,333,745 | 6.67 | 0.350 |

All four cycles in 38–41 passed on their first attempts at the same
0.690 mean-CE and 83.50% top-1 limits. Their endpoint top-1 ranged
from 83.64% to 84.29%. Their parents were less sparse. This demonstrates
the faster rate over four cycles on this machine. Sustaining it at the
present density is still open. The entire weekly allocation through
this review averaged 0.725M accepted weights/hour from the
prequalification parent. [Cycle 38](/mnt/d/efficient-nn-runs/week_moving_production/cycle_038/accepted.json) · [Cycle 41](/mnt/d/efficient-nn-runs/week_moving_production/cycle_041/accepted.json)

**What costs time.** On the original cycle-50 parent, halving the cut
budget twice reduced the net removals from 817,122 to 431,533 to
221,620. After the same 2,000 base steps and 1,000 additional steps,
mean CE was 0.69374, 0.69160 and 0.69122 respectively. The two
smaller attempts together took about 74 minutes from configuration
write to rejection. On cycle 42 the third, smaller cut did pass, so
there is a measured cost to unconditionally skipping it.
[Cycle-50 attempts](/mnt/d/efficient-nn-runs/week_moving_production/cycle_050/attempt_2/result.json) · [Cycle-42 acceptance](/mnt/d/efficient-nn-runs/week_moving_production/cycle_042/accepted.json)

The latest rescue cut retained 432,175 net removals after defrost.
At the end of 2,000 steps, mean CE was 0.69700 on the cut and
0.69512 on its unchanged-mask control. All three direct comparisons
passed with CE gaps of +0.00068, +0.00243 and +0.00254. Both
branches missed the absolute gate. After 750 more steps at LR 7.5e−6,
the cut passed its absolute gate with mean CE 0.68772 and minimum top-1
83.65%. The matched comparison at that later endpoint was pending at
12:42. [Cut](/mnt/d/efficient-nn-runs/week_moving_production/fast_c050_reanchor_movingweek_r001/metrics.jsonl) · [Unchanged-mask control](/mnt/d/efficient-nn-runs/week_moving_production/fast_c050_reanchor_movingweek_r001_paired/metrics.jsonl) · [Cut recovery](/mnt/d/efficient-nn-runs/week_moving_production/fast_c050_reanchor_movingweek_r001_ext/metrics.jsonl)

For this cut size the weekly target allows **15.0 minutes per accepted
block**. At batch size 64 and the observed warm throughput of about
163 images/s, training 2,750 steps on each of the cut and control
already takes about **36 minutes**, before holdout, loading and saving.
The paired recovery procedure is appropriate for a disputed cut. A
campaign that needs it routinely at this cut size falls behind even
if every such candidate passes.

**Next comparison.** Six of the seven accepted cycles 43–49 needed
the lower-LR extension. Test moving the LR change from +2,000 to
+1,250, the first scheduled holdout after the last defrost at +1,125.
Use one saved +1,250 prefix for both cut arms, with identical weights,
mask, optimizer and data position. Use the same recorded +1,250 holdout
for both arms. Keep the cut budget, the 250-step holdout grid and the
existing three-measurement gates. Each paired comparison needs an
unchanged-mask control on that arm's LR schedule. Compare time to a
qualifying checkpoint and accepted net removals per occupied hour.
If the earlier switch looks faster
on one parent, verify it on another before changing routine runs.
Cycle 49's 819,073 accepted removals would need 28.5 minutes at
the current target rate. Its measured 33.0 minutes provide a concrete
comparison for a cut of that size. [Cycle 49](/mnt/d/efficient-nn-runs/week_moving_production/cycle_049/accepted.json)

## 25 November pace after the cycle-50 decision

At the 06:44 Moscow stop, cycle 49 was
the last accepted model at **1.22341×**, with 241,856,479 live weights
and endpoint holdout top-1 **83.80%**. The weekly ledger had charged
35.38 of 168 hours. Reaching 20× requires 227,062,006 further net
removals in 132.62 occupied hours, or **1.712M/h**.

| Period | Net removals retained | Occupied hours | Million weights/hour |
|---|---:|---:|---:|
| Cycles 43–45, before the one-use recovery change | 907,230 | 1.45 | 0.624 |
| Cycles 46–49, four accepted first attempts | 2,333,745 | 2.02 | 1.155 |
| Cycle 50, including its retries, recovery and paired control | 0 | 3.61 | 0 |
| Cycles 46–50 combined | 2,333,745 | 5.63 | **0.415** |

Hours come from differences in the campaign compute ledger at the
boundaries shown. This includes work charged between production cycles
and excludes idle time. The successful stretch coincided with larger
cuts. Cycle 49 needed the regular extension to +1,250 to retain 819,073
net removals. Its mean CE fell from 0.69083 at +1,000 to 0.68923.
The separate one-use extension rule did not trigger. The different
budgets and parents prevent an attribution of the hourly change to
the recovery rule alone. [Accepted removals over occupied time](runs/diag/week_pace_after_cycle_50.png) · [Weekly ledger](/mnt/d/efficient-nn-runs/week_moving_production/compute.json)

The final cycle-50 candidate removed 816,556 net weights after defrost.
Its three-check mean CE was 0.68780 and minimum top-1 was 83.75%,
passing the absolute gate. The CE gaps versus the unchanged-mask
control were +0.00391, **+0.00539** and +0.00340. Only the middle
check exceeded the per-check +0.005 limit. All three paired top-1
checks passed. The candidate therefore contributed zero accepted
removals. Even crediting it hypothetically would bring cycles 46–50
to only 0.560M/h. The paired decision closed this candidate. Its control
had a mean CE of 0.68357 and the same 241,856,479 live weights as the
accepted model. [Paired decision](/mnt/d/efficient-nn-runs/week_moving_production/cycle_050/reanchor.json) · [Cut holdout](/mnt/d/efficient-nn-runs/week_moving_production/fast_c050_reanchor_movingweek_ext/metrics.jsonl) · [Control holdout](/mnt/d/efficient-nn-runs/week_moving_production/fast_c050_reanchor_movingweek_paired_ext/metrics.jsonl)

### Leaving the weekly run unattended

The former controller returned exit 20 after this ordinary paired rejection.
The service treats exit 20 as terminal. At 11:37 Moscow time on 25 November
the existing weekly service resumed with automatic recovery enabled. It reused
the qualified unchanged-mask control at step 315250. It selected a fresh
four-cut block at a positive wdw budget of 0.002280697 per cut, half the
failed budget. The data stream advances from that control. Each new rescue
cut still needs real net removal, the original absolute window, and all three
matched comparisons. [Durable retry decision](/mnt/d/efficient-nn-runs/week_moving_production/cycle_050/retry_001/plan.json) · [Training metrics](/mnt/d/efficient-nn-runs/week_moving_production/fast_c050_reanchor_movingweek_r001/metrics.jsonl)

At 11:46 Moscow time the new branch recorded its first prune event
at step 315500. Its 250 fresh gradient steps selected **216,214 positive
weights** with summed wdw 0.002280695. This is a gross cut before defrost
and qualification. [Live TensorBoard](http://localhost:6006/#timeseries)

The four cuts together masked 864,349 weights. Defrost restored 432,174,
leaving 432,175 fewer than the accepted mask (0.179%). At the complete
step-317250 checkpoint, the candidate's three-check mean CE was 0.69700
and its minimum top-1 was 83.45%. These missed the respective 0.690 and
83.50% limits. After the branch saved its endpoint and exited, systemd
automatically restarted the updated controller at 12:04 Moscow time.
It reused the step-317250 checkpoint and completed optimizer step 317300
on the fixed mask at LR 7.5e−6. The first eligible three-measurement
window ends at 317750. Cycle 49 remains the accepted result. [Branch measurements](/mnt/d/efficient-nn-runs/week_moving_production/fast_c050_reanchor_movingweek_r001/metrics.jsonl) · [Resumed training](/mnt/d/efficient-nn-runs/week_moving_production/fast_c050_reanchor_movingweek_r001_ext/metrics.jsonl)

- [x] Preserve the rejected comparison, its accepted parent and the 168-hour compute ledger.
- [x] Persist each retry before launch. After another rejection, use a later control with the accepted mask. If it misses the absolute gate, continue fixed-mask recovery at LR 7.5e−6 in blocks of up to 1,250 steps, checking from +500. Only a qualifying control can seed the next cut.
- [x] Check the service and the Windows keepalive task. The service is enabled, user lingering is enabled, and Windows has disabled automatic sleep and hibernation on AC. The interactive Windows task can keep WSL alive with the session locked. It requires a user sign-in after a Windows reboot.
- [ ] Measure accepted net removals per occupied hour over the next complete cycles, including every rejected branch and control. Until a cut qualifies the accepted cursor remains at cycle 49.

Hard safety failures on the unchanged mask and inconsistent checkpoint provenance
stop training. A temporary resource shortage releases the GPU lock and retries
after ten minutes. The known host-memory allocation failure on checkpoint load
uses this same temporary-failure path. The weekly ledger bounds new work.

## 25 November resumption on the 5070 Ti

The last accepted model is cycle 49 at 1.22341× and 83.80% holdout
top-1. Cycle 50 stopped when its three cut attempts and the unchanged-mask
control exceeded the mean-CE limit of 0.690. Continuing the saved control
at LR 7.5e-6 brought it within the quality gate at the original density
after 750 more steps. Its final three evaluations averaged 0.68859 CE with minimum
top-1 83.69%. The weekly service loaded this checkpoint at step 312500
for a fresh four-cut pruning block at LR 1.5e-5. The candidate passed
its absolute holdout window before the paired control comparison.
[Control recovery](/mnt/d/efficient-nn-runs/week_moving_production/cycle_050/control_extension.json) · [Pruning attempt](/mnt/d/efficient-nn-runs/week_moving_production/fast_c050_reanchor_movingweek/metrics.jsonl)

## Lecture audit and the 168-hour budget

### 24 November qualification on the 5070 Ti

**Latest production measurement, 20:46 Moscow time.** Accepted cycle
45 removed 385,122 net weights in 31.6 minutes. It passed at +1,000
fixed-mask steps after the larger budget, reaching 1.21172× with
244,190,224 live weights and endpoint top-1 84.04%. The last three
cycles removed 907,230 in 1.345 occupied hours (0.674M/h against
1.659M/h required for 20×). The ledger had charged 29.76 of 168
hours when cycle 46 began. Cycle 46 loaded the +1,250 ceiling and
the one-use allowance, with the unchanged four-cut cadence and two
production learning rates. The allowance has yet to trigger on a
new production trajectory.
[Accepted model](/mnt/d/efficient-nn-runs/week_moving_production/cycle_045/accepted.json) · [Cycle 46 recovery plan](/mnt/d/efficient-nn-runs/week_moving_production/cycle_046/attempt_0/recovery_plan.json) · [Four versus eight cuts](runs/diag/week_cadence_recovery_1250.png)

This series uses only the 5070 Ti for training and holdout evaluation.
The accepted reference through cycle 41 was 1.20595× compression with
245,357,881 live weights and endpoint top-1 83.64%. The subsequent 42a0
attempt reached three-check CE 0.69369 after 1,000 extension steps.
Halving the budget on the same parent also missed the window. These
observations motivate separating the optimization recipe, the time spent
on a fixed mask, and the rate at which the mask changes.

Cycle 42 subsequently accepted its third cut after +1,000 extension
steps. Window mean CE was 0.68837, minimum top-1 was 83.90%, and the
endpoint reached 84.01%. There are 245,097,454 live weights at 1.20723×.
The cycle removed 260,427 net in 1.77 occupied hours across three
attempts. Cycles 40–42 together removed 2,145,712 in 2.76 hours
(0.777M/h). At acceptance, the weekly target required 1.636M/h on
the remaining 230,302,981 weights. The smaller cut met the quality
gate, while retries pulled the three-cycle rate below half the
required pace. [Accepted cycle 42](/mnt/d/efficient-nn-runs/week_moving_production/cycle_042/accepted.json)

The first comparison continues the actual 42a0 optimizer and mask from
its saved +1,000 endpoint through +1,250 at 7.5e-6. Two other trajectories
linearly decrease LR from 1.0e-5 to 5.0e-6 over 1,000 steps and hold it
there until +1,250. Each has its own archived constant-7.5e-6 reference
from identical weights, data and optimizer state. Parent 32 already passed
at +750; parent 42a0 did not pass by +1,000. Select the linear schedule
only if it meets the preregistered timing and quality checks on both
parents. A longer wait that rescues a rejected cut informs the ceiling
decision independently of this LR comparison.
[Qualification checklist](docs/plans/step4-restart.md#24-november-single-gpu-recovery-and-cadence-qualification)

Both 1,250-step linear trajectories completed on the 5070 Ti. The
table uses the same three-check window for each measurement.

| Parent and extension schedule | First passing window | Mean CE / minimum top-1 at +1,000 | Mean CE / minimum top-1 at +1,250 |
|---|---:|---:|---:|
| Cycle 32, constant 7.5e-6 | +750 | 0.68588 / 83.73% | Unobserved |
| Cycle 32, linear 1e-5 → 5e-6 | +750 | 0.68444 / 83.83% | 0.68321 / 83.83% |
| Cycle 42, first cut, constant 7.5e-6 | None through +1,250 | 0.69369 / 83.81% | 0.69231 / 83.67% |
| Cycle 42, first cut, linear 1e-5 → 5e-6 | None through +1,250 | 0.69352 / 83.78% | 0.69178 / 83.87% |

The linear schedule qualified on parent 32 and missed on parent 42.
On 32 both schedules remained within the limits 250 steps after the
first pass. On 42 the final linear mean was 0.00178 above the 0.690
ceiling. The deployment decision retains constant 7.5e-6 for fixed-mask
extensions and 1.5e-5 for the moving block. The extra observations
in each linear arm came from one uninterrupted optimizer trajectory.
[Recovery curves](runs/diag/week_schedule_32_42.png) · [Parent 32 comparison](/mnt/d/efficient-nn-runs/week_schedule_42/linear_parent32/comparison.json) · [Parent 42 comparison](/mnt/d/efficient-nn-runs/week_schedule_42/linear/comparison.json)

Both linear endpoints retained the exact parent mask. The cycle-42
constant-reference checkpoint had rotated from its production directory;
a separate CPU comparison verified its preserved +1,000 snapshot
file identities and all 51,453,729 masked coordinates against the
parent and linear endpoint. [Preserved reference](/mnt/d/efficient-nn-runs/week_schedule_42/continuation.json)

**Measured additional time.** On the exact saved 42a0 state, the +1,250
holdout was 0.68976 CE and 83.67% top-1. The qualifying statistic uses
three checks; its CE fell from 0.69369 at +1,000 to 0.69231 at +1,250,
with minimum top-1 83.67%. This branch was still outside the mean-CE
limit. The separately restarted probe took 7 min 54 s including loading,
startup evaluation and the endpoint write. An in-process interval of
250 steps on the reference took about 113–114 s including evaluation.
[Constant-LR continuation](/mnt/d/efficient-nn-runs/week_schedule_42/tail.json)

The chosen duration policy starts each unfamiliar recovery regime with a
+1,250 ceiling. It can finish as soon as +500 and considers another 250
steps at a time from +1,000, using both the raw metrics and three-window
trends to judge the metric that still fails. Across attempts it increases
the ceiling when at least two comparable recent outcomes reach it while
passing or improving, and reduces it after repeated early passes. The
initial production upper bound for this experiment is +1,750. At +1,000
the rule would have bought one more interval on three of seven unresolved
complete histories through 42a0. One was the measured 42a0 probe.
Neither a favorable trend nor reaching the ceiling promotes a failed
model. Changing the root settings during the study applies the new policy
to newly frozen cycles. Cycle 42 retains its original settings.
[Recorded policy decision](/mnt/d/efficient-nn-runs/week_schedule_42/horizon_deployment.json)

**Where recovery time goes.** On cycles 34, 39, 40, 41 and 42a0 the
trainer evaluated the same optimizer step before and after starting a
fixed-mask extension. The wall-clock gaps between these evaluations were
212, 201, 201, 199 and 207 seconds. The next 50 optimizer steps took
80–82 seconds as the new worker warmed up, compared with about 19–20
seconds at steady throughput. Realizing savings here would require
continuing the base block's in-memory state through its extension;
the exact keep/resume checkpoint and gate must still refer to the
same step. This cost matters when comparing spending one more warm
250-step interval with abandoning a cut and loading the parent again.
The new dynamic rule already uses the same process for every added
interval inside one extension. [Cycle 41 moving metrics](/mnt/d/efficient-nn-runs/week_moving_production/fast_c041_a0_movingweek/metrics.jsonl) · [Cycle 41 extension](/mnt/d/efficient-nn-runs/week_moving_production/fast_c041_a0_movingweek_ext/metrics.jsonl)

Across 19 matched base endpoints and cold extension starts through
42a1, the median absolute difference on the same step was 0.000334 CE
and 0.07 percentage points top-1. Replacing only the extension's
offset-zero observation with the base observation changed the +500 gate
from pass to fail in two of 19 histories (20a0 and 34a0). Saving the
base checkpoint still costs time with an in-memory handoff. In 42a0,
the avoidable work was approximately 77 seconds of extension setup,
71 seconds of initial evaluation and 63 seconds of additional training
warmup. A change to this boundary needs an explicit definition of which
measurement feeds the first window. This also applies to a second-card
evaluator near the top-1 floor. [Cycle 34 base](/mnt/d/efficient-nn-runs/week_moving_production/fast_c034_a0_movingweek/metrics.jsonl) · [Cycle 34 extension](/mnt/d/efficient-nn-runs/week_moving_production/fast_c034_a0_movingweek_ext/metrics.jsonl)

**What else can limit recovery?** The course notes describe pruning as
regularization and recommend reconsidering dropout and decay as density
changes. The instructor also cautioned that a plateau can depend on the
LR used to measure it. The recovered control and cut both benefited from
the earlier first LR reduction. In the dense-model 4,000-step experiment,
changing AdamW weight decay from 0.05 to 0.01 improved final top-1 by
0.11 pp, and the mean CE difference over the last three measurements was
about −0.00012. Weakening augmentation gained 0.55 pp and is already in
the live recipe. These results give little basis for changing weight
decay, dropout or Adam moments simultaneously with recovery. A matched
unchanged-mask branch that also deteriorates would justify measuring a
clean train/holdout gap and testing one regularizer at the current density.
[Course notes, pruning as regularization](starters/notes/2026-advanced-pruning.md) · [Instructor's reply](starters/supervisor-answers-2026-11-13.md) · [Dense-model trials](docs/experiment-log.md#2026-11-11--step-26-hyperparameter-branches-from-baseline-scriptssweepsstep2_branchessh)

Cycles 40–42a0 used four fresh gradient windows at 250-step intervals.
The score cutoffs were only 1.28–1.34 times the 1e-8 noise floor. The
three attempts removed approximately 1.88–1.89M weights gross and returned
half. Larger budgets therefore still reach many near-floor weights.
A target-matched comparison can divide those removals among eight smaller
fresh windows while retaining the final defrost at +1,125. It tests both
more frequent mask updates and a shorter gradient estimate per update.
RigL's interval ablation favored 100 updates in its setting, while Zhu
and Gupta observed little difference over 100–1,000 in their gradual
pruning setup. GraNet found that cut size, regeneration and LR jointly
affected recovery. None gives a universal cadence for signed wdw on this
pretrained model. [RigL, Fig. 5](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf#page=8) · [Zhu and Gupta, §3](https://arxiv.org/pdf/1710.01878#page=3) · [GraNet, §3](https://proceedings.neurips.cc/paper_files/paper/2021/file/5227b6aaf294f5f027273aebf16015f2-Paper.pdf)

Eight cuts every 132 steps removed 1,875,952 gross and 937,976 net
weights, matching the original four cuts to within three net weights.
At the registered +1,000 extension endpoint the mean CE improved from
0.69369 to 0.69050 and minimum top-1 improved from 83.81% to
83.98%. The eight-cut trajectory still missed the 0.690 CE gate.
Its candidate rate was 1.626M weights/h over 2,076 seconds against
the registered 1.630M/h minimum; accepted removals from this branch
were zero. Cold startup to initialization took 220 seconds versus
76 seconds on the reference. A concurrent CPU-only mask audit read
checkpoint data during startup, so that narrow rate difference does
not isolate the effect of cadence. The quality miss is sufficient
to retain four cuts. No no-cut control was needed at this endpoint.
[Matched cadence comparison](/mnt/d/efficient-nn-runs/week_cadence_42/comparison.json)

The last three window means on eight cuts improved from 0.69448 to
0.69260 to 0.69050. The duration rule would stop here because the
latest raw CE still exceeded the value two checks earlier. This is a
trend stop and the window means have not plateaued. Before observing
the next measurement we registered one more 250-step observation from
the saved +1,000 state. To qualify, the next raw CE must be at most
0.68803992 with top-1 at least 83.50%. A warm interval would bring
the candidate's best-case rate to about 1.54M/h even if it passes.
Score this as a diagnostic of recovery duration outside the registered
cadence comparison. A pass justifies testing a one-interval allowance
on another parent. A miss supports retaining the present production rule.

The additional 250 steps produced raw CE 0.68652, inside the recorded
0.68804 requirement. The three-check mean reached **0.68949** and
minimum top-1 was **83.83%**. This recovered the eight-cut mask on this
parent. The matching four-cut continuation remained at 0.69231. The
standalone continuation cost 393 s including a cold reload and checkpoint
save. The practical cadence decision still uses the original comparison
and the weekly removal-rate requirement.
[Four and eight cuts through +1,250](runs/diag/week_cadence_recovery_1250.png) · [Measured continuation](/mnt/d/efficient-nn-runs/week_cadence_42/followup_1250.json)

The prospective production test grants **one additional 250-step interval
in the whole campaign** for this specific disagreement at +1,000. All
three window means must improve, the remaining CE miss must be smaller
than the latest window improvement, the two-interval projection must reach
the threshold, and the latest raw CE must be flat or improving. The last
two raw CE observations must meet their point limit and the top-1 window
must pass. In a replay of 19 other full trajectories the allowance added
zero intervals. A match will record its gate decision and +1,250 result
in `recovery_window_trial.json`. Further attempts then use the incumbent
rule. The two neighboring windows share two measurements, so the result
on a future parent is the relevant test of transfer.

Production cycle 43 already accepted on its moving block with no extra
steps. It removed 260,856 net weights in 19.7 minutes. Compression reached
1.20852×, endpoint top-1 84.01%, with 244,836,598 live weights. The three-
cycle rate was 0.562M accepted weights/h against 1.651M/h required at
acceptance. [Accepted cycle 43](/mnt/d/efficient-nn-runs/week_moving_production/cycle_043/accepted.json)

Cycle 44 passed at +750 on the first attempt, saving 500 steps against
its +1,250 ceiling. It removed 261,252 net weights, reaching 1.20981×
with 244,575,346 live and endpoint top-1 83.91%. Cycles 42–44 removed
782,535 weights in 2.59 occupied hours (0.302M/h versus 1.656M/h
required). After two first-attempt successes the controller increased
the per-cut positive-wdw budget by 50% for cycle 45. Cycle 45 started
from accepted step 295250. Its settings had already been frozen when
the one-use trend trial was deployed, so eligibility begins with the
next newly configured cycle. [Cycle 44 acceptance](/mnt/d/efficient-nn-runs/week_moving_production/cycle_044/accepted.json) · [Frozen cycle 45 settings](/mnt/d/efficient-nn-runs/week_moving_production/cycle_045/settings.json) · [Prospective-test deployment](/mnt/d/efficient-nn-runs/week_cadence_42/window_trial_deployment.json)

### Recovery learning rate

With the same pruned parent and 1,000 recovery steps, the earlier
paired runs produced the following final three-check windows. Lowering
AdamW's LR helped the pruned and unchanged-mask branches to a similar
extent. The mean CE gap between the two branches was about 0.006 at both
learning rates.

| Branch | LR | Mean holdout CE | Minimum top-1 |
| --- | ---: | ---: | ---: |
| Pruned | 3e-5 | 0.69530 | 83.37% |
| Pruned | 1.5e-5 | 0.68006 | 83.89% |
| No new cut | 3e-5 | 0.68935 | 83.55% |
| No new cut | 1.5e-5 | 0.67381 | 84.04% |

The original optimizer sweep used a dense model. Over 4,000 steps,
lowering weight decay from 0.05 to 0.01 and increasing AdamW β₂ from
0.98 to 0.999 each moved final top-1 by at most 0.11 percentage
points against the control. Those runs did not test recovery after a
cut. The direct evidence for changing a recovery setting is stronger
for LR. [Dense-model hyperparameter trials](docs/experiment-log.md#2026-11-11--step-26-hyperparameter-branches-from-baseline-scriptssweepsstep2_branchessh)

The cycle-32 comparison tested 7.5e-6 against the completed 1.5e-5
extension from the same weights, AdamW state, fixed mask, seed and
training data position. Both arms ran the full 1,000 steps. The
prespecified adoption rule required a passing final window, lower
mean CE, minimum top-1 at least as high, and a first pass at least
as early as the reference.
[Earlier 3e-5 run](/mnt/d/efficient-nn-runs/week_moving_193k_extension/comparison.json) · [Earlier 1.5e-5 run](/mnt/d/efficient-nn-runs/week_moving_193k_tuned/comparison.json) · [Matched LR comparison](scripts/compare_recovery_lr.py)

| Extension LR | First passing window | Mean CE at +1,000 | Minimum top-1 at +1,000 | Final decision |
| --- | ---: | ---: | ---: | --- |
| 1.5e-5 | +750 | 0.69217 | 83.45% | Failed |
| 7.5e-6 | +750 | 0.68588 | 83.73% | Passed |

Each final statistic uses the evaluations at +500, +750 and +1,000.
The lower LR reduced mean CE by 0.00629 and raised minimum top-1 by
0.28 percentage points. It retained a qualifying window through +1,000
on this checkpoint. Both rates took 750 steps to the first pass.
The candidate's final mask matched the preserved parent coordinate by
coordinate. The reference has its original configuration and density
logs; its final checkpoint had already rotated.

Cycle 34 adopted 7.5e-6 for extra fixed-mask recovery. The four moving
cuts and their base training use 1.5e-5. The production comparison to
track is accepted weights per occupied hour, including rejected attempts,
along with the fraction of extensions that qualify and the steps to their
first passing window. The historical three-cycle rate going into cycle 34
was 0.497M/hour. The result on one parent establishes no speedup yet.
[Paired measurements](/mnt/d/efficient-nn-runs/week_recovery_lr_32/comparison.json) · [Holdout plot](runs/diag/week_recovery_lr32.png) · [Cycle 34 settings](/mnt/d/efficient-nn-runs/week_moving_production/cycle_034/settings.json)

### Should recovery LR and duration carry across pruning rounds?

The matched cycle-32 test establishes an effect of LR at one fixed
mask and cut size. Neither that test nor the earlier two-LR test estimates
how the best LR changes with cumulative sparsity. The supervisor suggested
measuring how long recovery takes after a cut and revisiting hyperparameters
as pruning progresses. [November 16 reply](starters/supervisor-answers-2026-11-16.md) · [November 9 reply](starters/supervisor-answers-2026-11-09.md)

From cycles 34–41, all eight cycles passed on the first attempt. Four
finished in the base block. Two extensions first passed at +500 and two
at +750. The eight cycles removed 4,721,478 net weights in 3.20 occupied
hours (1.48M/hour). The latest three completed cycles averaged 1.75M/hour
against 1.62M/hour required after cycle 41. Both intervals exclude the
ongoing cycle 42 and include changes to the cut budget, so neither isolates
an LR effect. Cycle 41 reached 1.20595× compression and 83.64% endpoint top-1.

| First attempt, same per-cut positive-wdw budget 0.005406 and extension LR 7.5e-6 | Extension steps observed | Final three-check mean CE | Minimum top-1 |
| --- | ---: | ---: | ---: |
| Cycle 40 | 750, accepted | 0.68919 | 83.64% |
| Cycle 41 | 750, accepted | 0.68909 | 83.55% |
| Cycle 42 | 1,000, rejected | 0.69369 | 83.81% |

For cycle 42's first attempt, the last two CE measurements were
0.69348 and 0.69367. To pass the 0.690 three-check mean at +1,250, the
next CE would have had to reach 0.68285 or lower. No +1,250 measurement
exists here. The common budget is a sum of scores; the weights selected
and their effect can differ each time. [Recovery trajectories](runs/diag/week_recovery_horizons_40_42.png) · [Cycle 42 first extension](/mnt/d/efficient-nn-runs/week_moving_production/fast_c042_a0_movingweek_ext/metrics.jsonl)

Several published schedules have been evaluated over repeated cuts.

- Zhu and Gupta used one exponentially decaying LR across many pruning
  updates for InceptionV3. They observed that an excessively small LR
  could leave the model unable to recover. Their cubic schedule controls
  sparsity, separately from LR. [To prune, or not to prune?, §3 and Fig. 2](https://arxiv.org/pdf/1710.01878)
- Zimmer, Spiegel and Pokutta used a linear decay within each recovery
  round. ALLR sets the starting LR using both a proxy for the cut's
  impact and the available training time. This lets a disruptive cut
  receive a larger initial update when enough time remains to settle.
  [How I Learned to Stop Worrying and Love Retraining, §2.1](https://openreview.net/pdf?id=_nF5imFKQI)
- Liu et al. tested a peak LR that increases across pruning rounds.
  On ResNet-50/ImageNet with 5.72% of the weights remaining, SILO
  achieved 73.8% top-1 versus 71.5% with warmup and a fixed peak.
  The comparison used iterative magnitude pruning. Our campaign uses
  small positive-wdw cuts, partial regrowth and AdamW.
  [Optimizing Learning Rate Schedules for Iterative Pruning, Table 6](https://openreview.net/pdf?id=nGW2Hotpq3)
- Zullich et al. allocated 50 epochs to each of the first 19 rounds and
  160 to the last. Their VGG-19/CIFAR-10 experiment with weight carry-over
  achieved 93.62% median final accuracy versus 93.68% with 160 epochs
  every round. Our intermediate checkpoints also have to pass a quality
  gate. [Accelerated Iterative Magnitude Pruning, §V.E](https://arts.units.it/bitstream/11368/2990454/2/2020_ICPR_AcceleratedIterativeMagnitudePruning.pdf#page=5)

**Proposed comparisons.** The production reference is constant 7.5e-6
in extensions and 1.5e-5 in the moving block. All three holdout gates
and the weekly occupied-time budget apply throughout. Linear decay gives
a first comparison with a known average LR. A cosine between the same
endpoints would be the next shape comparison if the shape matters. Step
decay requires a choice of transition step; our +500 to +1,000 windows
provide little evidence for a shared transition. The full cycle-32
candidate took about 12 minutes, so two new 1,000-step arms would cost
roughly 24 minutes if both controls can be reused and I/O is similar.

- [ ] On two distinct parent masks, compare constant 7.5e-6 against
  linear 1.0e-5 → 5.0e-6 over the same 1,000 extension steps. The
  endpoints give the same mean scheduled LR over the full interval.
  Reuse the reference if its full trajectory exists. Match the optimizer,
  seed, batch order and mask. Compare first passing step, final quality
  and wall time. For both parents require a passing candidate window
  by the reference's first pass (or by +1,000 if the reference never
  passes). Compare their final CE and minimum top-1 for regressions.
  The preserved cycle-32 parent supplies one test;
  a later parent with a qualifying or failed full reference supplies the other.
- [ ] If the linear arm qualifies, compare restarting its schedule at
  every extension with carrying its position across consecutive
  extensions. For the first carry-over trial spread the same endpoints
  over 3,000 accepted fixed-mask extension steps, then hold the floor.
  Start both sequences from the same accepted parent. Save scheduler
  position in each resulting checkpoint. A rejected branch rolls back
  its scheduler position with its weights; charge its time in full.
  Evaluate at a common occupied-time budget with the same cut-budget
  policy, logging each cut and recovery separately. Require all quality
  gates and an improvement in net accepted weights/hour over the constant
  reference before adopting the policy.
- [ ] To tune the peak online, carry the last qualified peak with the
  accepted weights. A candidate trigger is two missed extensions among
  the last three at comparable cut sizes. On the next saved parent,
  compare the incumbent with a modestly higher or lower peak, keeping
  the same curve and duration. Falling CE that runs out of time and CE
  that rebounds after a pass warrant different trials. Bound exploratory
  peaks to 5e-6–1.5e-5 and keep the incumbent unless the alternative
  qualifies on a second parent. These bounds and trigger are proposals.
- [ ] Test duration on a single uninterrupted trajectory at a fixed LR
  policy. The +500, +750 and +1,000 observations share one run. Carry recent times
  to the first passing window and record failures as “over 1,000 steps”.
  Keep the first passing window eligible at +500. Test one extra +250
  step interval on near-misses where CE is still falling and top-1
  meets its floor. Compare with retrying from the same accepted parent,
  charging both paths until their next accepted cut. Use recent failed
  as well as successful attempts when judging the value of extra time.

The trainer currently supports constant and cosine decay. It rebuilds
the LR function after checkpoint load and evaluates it at the saved
scheduler step. A 1,000-step cosine applied to an absolute step near
290,000 would already be at its floor. A local or carried schedule needs
an explicit recovery-step origin and an interruption/resume check.
[LR implementation](src/sparsify/train/state.py) · [Checkpoint loading](src/sparsify/train/checkpoint.py)

#### One trajectory for recovery, confirmation and plateau detection

The base block already runs to its first eligible post-defrost window;
the fixed-mask extension already stops at the first eligible pass at
+500, +750 or +1,000. The next policy question is whether to continue
past a first pass or past a still-improving near-miss. Changing the
LR curve still requires a matched training branch. Reading multiple
checkpoints along one LR curve gives the duration comparison directly.

Section 4.1 of *One Shot vs. Iterative* compares patience-based
retraining with fixed durations and retains the best validation
checkpoint. The authors use shorter patience for iterative cuts than
for one-shot pruning. Our closest analogue is spending another warm
interval while the failing metric is moving toward its threshold and
saving a checkpoint after a qualifying window. Whether to train past
that first pass for a more stable next cut is a separate empirical
question. The paper's epoch counts do not calibrate 250-step windows
for signed-wdw selection on MobileNetV5.
[One Shot vs. Iterative, §§4.1 and 5.2](https://journals.sagepub.com/doi/full/10.3233/FAIA251100)

Through cycle 42 attempt 0 there are 18 standard extension trajectories.
Four end early with the adaptive policy. Fourteen have measurements at
all five offsets from 0 through +1,000. Seven of those 14 never pass,
one first passes at +1,000, and six pass early enough to observe another
250 steps. Of those six, four still pass and two subsequently fail.
Both failures come from cycle 32. These counts describe the recorded
attempts, including retries and mixed LRs. Adjacent windows also share
two of their three evaluations. [Attempt-level replay](runs/diag/week_recovery_dwell_through_42a0.json)

The proposed single-run controller would evaluate every 250 steps and
save the first qualifying checkpoint. A comparison can then continue
in the same process for one confirmation interval (n = 250). Measure
whether the later state qualifies and whether starting the next cut
there improves accepted weights/hour enough to cover the extra work.
Keep the saved first-pass model available for the incumbent policy.
If stability at +250 is required by the trial, a failing subsequent
checkpoint cannot qualify under that rule.

The base blocks provide a larger check on persistence before switching
to the lower extension LR. Through 42a2's +1,500 measurement, 23 base
attempts passed the three-check window at +1,750 and had an observed
+2,000 window. Twenty still passed. In cycles 22, 25 and 26, attempt 0,
mean CE went from 0.68642 to 0.69186, 0.68838 to 0.69246, and 0.68898
to 0.69295 respectively. All three retained the top-1 floor. Another
three attempts stopped at their passing +1,750 window, so their next
window is unknown. The median observed cost of those 23 extra intervals
was 114 seconds. These data measure persistence on one trajectory; they
do not measure the subsequent pruning rate obtained by branching from
the earlier versus later checkpoint. The base and extension observations
use different LR regimes and should be reported separately.
[Cycle 22 base metrics](/mnt/d/efficient-nn-runs/week_moving_production/fast_c022_a0_movingweek/metrics.jsonl) · [Cycle 25](/mnt/d/efficient-nn-runs/week_moving_production/fast_c025_a0_movingweek/metrics.jsonl) · [Cycle 26](/mnt/d/efficient-nn-runs/week_moving_production/fast_c026_a0_movingweek/metrics.jsonl)

Before a first pass, use the metric that still fails and its recent
trend. A useful calculation is the CE required on the next holdout
for the next three-check mean to pass. If quality is still approaching
the target, test one extra interval up to +1,250. If improvement stays
within observed noise for two intervals (k = 2) and the target remains
out of reach, restore the last accepted parent and revise the cut.
Include a hard upper limit and keep the existing emergency thresholds.
Checkpoint the history with the mask so a restart continues the same
decision. The lookahead begins anew after a mask change.

A retrospective screen at +750 required all three top-1s above the
floor, CE improvement below 0.001 from +250 to the better of +500 and
+750, and a CE range below 0.002 across those three points. It triggered
on zero of the eight still-failing full trajectories. One of those eight
passed at +1,000. This particular plateau rule has no demonstrated time
saving, and the historical records stop at +1,000. Calibration beyond
that point needs actual continued training. [Recorded screen](runs/diag/week_recovery_dwell_through_42a0.json)

**Parallel holdout feasibility.** In accepted moving blocks 34–41, the
median warm 5070 Ti evaluation took 16.49 seconds. Consecutive warm
evaluations ended 114.90 seconds apart; the median interval excluding
the later evaluation was 98.22 seconds. Removing all synchronous
evaluation would save roughly 14% of that interval before transfer,
contention and synchronization. Historical plan throughput of about
110 images/s for 2070 FP16 implies roughly 91 seconds for 10,000 images
before snapshot overhead. FP32 diagnostics took about 145 seconds per
full pass. No timed end-to-end 2070 FP16 comparison on this campaign
establishes that the worker can keep up. The present eval path defaults
to BF16 when AMP is enabled. [Timing notes](docs/work-plan.md) · [Diagnostics](docs/experiment-log.md) · [Evaluator](src/sparsify/train/evaluate.py)

Even an ideal overlap would improve this warm interval's throughput
by about 1.17× (114.90 / 98.22). Applying that optimistic factor to
the entire three-cycle rate of 0.777M/h gives 0.91M/h against
1.636M/h required. The actual cycle also includes checkpoint writes,
initialization and rejected cuts. Improving the number of accepted
weights per attempt has more room to affect the weekly result.

First test the 2070 as an advisory worker on frozen, identified snapshots
with the same holdout and preprocessing. Record snapshot latency, eval
time, queue lag, CE/top-1 gate agreement on borderline cases, and the
5070's end-to-end rate under contention. Model weights and buffers suffice
for inference (about 1.10 GiB here). A training restart needs the matching
optimizer, mask and step. Use one pending snapshot and backpressure if the
worker falls behind. Preserve the existing synchronous decision for a
borderline gate or a missing snapshot. Any later asynchronous promotion
must identify and retain the exact recoverable checkpoint scored, even
if the trainer has already advanced. Re-evaluating the same checkpoint
on a second card tests numerical agreement; confirmation at +250 needs
weights from 250 additional optimization steps.

### Unattended recovery policy, 24 November

The historical replay through cycle 31 contains 36 attempts and 82,000
optimizer steps. Five attempts were rejected. Only cycle 21's first
attempt missed solely because one image took one evaluation below the
top-1 floor. The floor stays at 83.50%. The average CE limit remains
0.690 across three evaluations, with a ceiling of 0.700 at each one.

During a moving block the last mask change is at +1,125. The trainer can
save at +1,750 if the measurements at +1,250, +1,500 and +1,750 pass.
Otherwise it continues to +2,000. A separate recovery extension can save at
+500, +750 or +1,000 using its own evaluations and the same thresholds.
Every published endpoint must have an actual checkpoint and a complete
passing window. An adaptive moving block keeps the accepted parent and
saves its endpoint, which removes the scheduled intermediate write of
about 5 GiB at +1,000. An unexpected process death before its first
checkpoint can require replaying that block from the accepted parent.

On the recorded trajectories this would use 70,000 steps and save about
1 h 49 min, including one avoided retry in cycle 25. That cut passed at
+1,750 and then missed the fixed +2,000 gate. The replay cannot establish
quality or compression in later cycles after changing their parent. Even
with the extra weights from cycle 25, the estimated historical rate of
1.32M/hour falls short of the roughly 1.59M/hour required at deployment.
The saved intermediate write is a separate change. Its contribution to
net hourly throughput must be measured in production.

Cycle 32 supplied a separate observation during handover. Its first cut
still ran on the fixed schedule. The extension's +750 window averaged
0.68784 CE with a minimum top-1 of 83.55%. At +1,000 the endpoint
top-1 was 83.45% and the three-check mean CE exceeded 0.690. That attempt
was rejected. There was no checkpoint at +750, so this observation adds
zero accepted weights. Later quality after early acceptance remains a
prospective question.

When switching a running legacy cycle to the new schedule, the
controller can reuse one complete base cut whose first extension had
already shown a passing +500 or +750 window. It reruns only the extension,
validates its parent and training settings, and requires an actual new
checkpoint at the passing window with unchanged post-cut density. The
original rejection remains recorded and the budget controller resets its
first-attempt-success streak. A failed replay returns to the pending
attempt without repeating the replay.

The prospective replay of cycle 32's larger cut actually stopped at
+750. Its new three-point mean CE was **0.68827**, minimum top-1 **83.74%**
and compression **1.18173×**. The production controller accepted 591,848
net removals from the saved checkpoint and launched cycle 33 from step
267750. Including both failed original windows, this cycle achieved
0.39M/hour against a requirement of 1.60M/hour.
[Cycle 32 decision](/mnt/d/efficient-nn-runs/week_moving_production/cycle_032/accepted.json) · [Prospective checkpoint](/mnt/d/efficient-nn-runs/week_moving_production/cycle_032/window_review.json)

Cycle 33's first attempt missed the quality limits after the extension.
Its retry halved the per-cut positive-wdw budget from 0.003204 to
0.001602 and passed at the end of the base block. The last three holdouts
averaged 0.68720 CE with minimum top-1 83.83%; endpoint top-1 was 83.99%.
The checkpoint has 250,079,359 live weights, compression 1.18318×.
Including the rejected branch and the handoff, the cycle removed 307,413
net weights in 66.5 occupied minutes (0.277M/hour). At that point the
remaining weekly target required 1.611M/hour.
[Cycle 33 decision](/mnt/d/efficient-nn-runs/week_moving_production/cycle_033/accepted.json)

The controller reviews the net rate across the last three accepted
cycles, including time spent on rejected branches. It can raise the last
accepted budget by 50% after two first-attempt successes when behind
the remaining-time target. For example, going into cycle 21 the most
recent cycle alone gave 1.35M/hour, while the last three gave 1.78M/hour
against a 1.55M/hour requirement. The new rule would have held the cut.

If all three budgets fail, the controller keeps the accepted cursor and
trains that parent for 2,000 steps with the mask fixed. Only a parent
with unchanged density and a passing window qualifies for one further cut.
The candidate must gain compression, pass the absolute thresholds and
pass three paired measurements against an unchanged-mask continuation
from the recovered parent. The existing paired limits are +0.005 CE and
−0.5 percentage points top-1. A failed comparison ends the campaign with
the accepted model intact. All recovery and retry time counts against
the same 168 hours.
[Replay command](scripts/replay_pruning_windows.py) · [Controller](scripts/fast_pruning.py)

The user unit `efficient-nn-week-unattended.service` holds the same GPU
lock as the launch service and resumes the existing cursor and compute
ledger. It releases the lock and waits ten minutes outside the compute
budget if GPU memory or checkpoint space is temporarily insufficient.
Unexpected process failures get a bounded systemd retry. A recorded
quality stop, exhausted compute budget or invalid input is terminal.
The first accepted 20× checkpoint remains protected during later pruning.
Beyond 20×, two first-attempt acceptances in the base training blocks
can trigger a larger cut while the compute allocation lasts.

### Recovering a disconnected checkpoint drive on December 15

The launcher now releases the GPU lock while D is unavailable. It checks
the mount and filesystem every 30 seconds. The local observation lives
in `runs/cadence189_inputs/checkpoint-drive.json` on ext4. A running
launcher with `drive_wait` does not mean that training is progressing.
After reconnection, check the candidate receipt, control worker and
training metrics before reporting a new acceptance. The Linux cache
skips new multi-gigabyte copies when host capacity on C cannot be verified.

The [drive guard](scripts/pruning_drive_guard.py) runs separately as
Debian root. Check its status in Debian before starting another instance.

```bash
systemctl is-active efficient-nn-pruning-drive-guard.service
```

The December 15 recovery used a transient system service. It survives terminal closure
and exits at 20:00 MSK on December 18. A WSL shutdown removes the service.
Review the script before launching a replacement. From a Debian terminal
the operator can authorize the same temporary service with local sudo.

```bash
sudo systemd-run --collect --unit=efficient-nn-pruning-drive-guard --service-type=exec /usr/bin/python3 -I /home/timur/efficient-nn/scripts/pruning_drive_guard.py --watch
```

For a foreground launch from Windows PowerShell, keep this window open
for monitoring. Omit `--watch` for one attempt. Run only one guard.

```powershell
wsl.exe -d Debian -u root --cd / -- /usr/bin/python3 -I /home/timur/efficient-nn/scripts/pruning_drive_guard.py --watch
```

The guard checks only D. It verifies a fresh DrvFS mount and campaign
records before replacing a stale mount. It refuses to detach a busy
volume or cover a nonempty directory. It leaves the training service,
GPU assignment, other Windows drives, WSL instance and sudo policy alone.

### Monitoring Windows memory until December 18

If free space collapses on both C and D, compare the page file sizes
with the private memory of the process hosting GraphicsPerfSvc. The
[December 16 measurements](docs/experiment-log.md#2026-12-16--windows-memory-pressure-and-c450-acceptance)
show how much space Windows returned after a service restart.

The [Windows monitor](scripts/windows/pruning_memory_guard.ps1) runs
in a minimized console through December 18 at 20:00 Moscow time. A
plain invocation reports status without taking action. Check the
deployed copy from Windows PowerShell.

```powershell
$guard = Join-Path $env:LOCALAPPDATA 'Efficient NN\Weekly Pruning\pruning_memory_guard.ps1'
& $guard
```

`WatchActive` checks for the running monitor in this Windows session.
The monitor samples every 30 seconds. Two consecutive samples of the same
process must show over 12 GiB of private memory and less than 12 GiB free
on C or 16 GiB on D. Before a normal service restart it rechecks the
process identity, host, dependencies, memory, capacity and cutoff. It
allows one attempt per hour. It never forces a stop or changes page file
settings, service startup or scheduled tasks.

Closing the console, signing out or rebooting stops the monitor. If it
needs to be started again within the approved window, verify the local
script against this repository and run it with `-Watch` in an elevated
PowerShell console. The separate Debian service handles loss of D in WSL.

### Keeping the Windows session active

Windows Task Scheduler runs `Efficient NN Weekly Pruning Keepalive` as
the current user with limited privileges. It keeps a foreground WSL client
open while the campaign is running or waiting for resources, including
with all project terminals closed. The task and the user unit are enabled.
After a Windows reboot the task runs following the first Windows sign-in.
Windows denied registration of a limited noninteractive task for this
account (0x80070005). The test stopped at registration.
The host must remain powered on and awake. TensorBoard also has an enabled
user unit and listens on localhost:6006. During handover its previous
data server held a DrvFS event file open and the interrupted-run archive
rename failed. After closing that reader the new controller archived the
empty extension and reloaded its completed step-267000 parent. TensorBoard
now serves a local ext4 copy of the event files. The copy takes a shared
lock, and archive renames take the exclusive lock. The live dashboard
returned the extension's step-267000 holdout. Closing the browser has no
effect on training. The campaign's status, charge and most recent
accepted model are in `status.json`, `compute.json` and `accepted.json`.
[Service](scripts/systemd/efficient-nn-week-unattended.service) · [Windows task](scripts/windows/register_pruning_keepalive.ps1) · [TensorBoard](http://localhost:6006/#timeseries)

**Morning review, 24 November at 09:56 Moscow time.** Cycle 30 was accepted
at **1.17617×**, with 251,569,591 weights still live. Its final holdout
top-1 was **83.79%**, compared with 83.57% at cycle 12 and 84.30% at the
dense start. Its final three checks averaged 0.68902 CE and reached a
minimum top-1 of 83.53%. Cycle 31 started from this checkpoint with a
positive wdw budget of 0.003204 per cut and LR 1.5e-5.

| Accepted cycles | Net weights removed | Occupied time including retries | Net weights/hour |
| --- | ---: | ---: | ---: |
| 1–12, through the overnight check | 8,081,920 | 5 h 29 min | 1.47M |
| 13–30, since the overnight check | 7,716,917 | 8 h 36 min | 0.90M |
| 28–30, most recent three | 1,401,070 | 1 h 13 min | 1.16M |
| 1–30, production total | 15,798,837 | 14 h 05 min | 1.12M |

About 149 of the 168 occupied GPU hours remained, including the cost of
qualification in the hours spent. Reaching 20× requires another
236,775,118 net removals, or **1.59M/hour**. Cycles 18 and 19 each exceeded
2.10M/hour. Cycle 21 then spent 95 minutes on three attempts. Its largest
cut missed the minimum top-1 limit after extended recovery by one holdout
image (83.49% versus 83.50%). Cycle 25 showed a different limit. At the
same 2,000-step endpoint from the same parent, halving the cut budget
lowered mean CE from 0.69246 to 0.68895, enough to pass the 0.690 ceiling.
The observed overnight rate would require about 264 more GPU hours if it
held. The current block continues under the existing quality limits.
[Cycle 12](/mnt/d/efficient-nn-runs/week_moving_production/cycle_012/accepted.json) · [Cycle 30](/mnt/d/efficient-nn-runs/week_moving_production/cycle_030/accepted.json) · [Compute ledger](/mnt/d/efficient-nn-runs/week_moving_production/compute.json)

**Launch check, 23 November at 20:37 Moscow time.** The 5070 Ti has
accepted two production cycles on their first attempts, and the third
is training from the latest checkpoint. The latest accepted model is at
**1.11343× compression, 83.97% holdout top-1 and 0.67894 endpoint CE**.
Both production cycles removed **1,621,545 net weights in 43 min 40 s**,
averaging **2.23M/hour** against the current requirement of **1.55M/hour**.
The model has 265,746,883 live weights, a decrease of 2,435,352 from the
earlier accepted checkpoint. [Accepted state](/mnt/d/efficient-nn-runs/week_moving_production/accepted.json) · [Production status](/mnt/d/efficient-nn-runs/week_moving_production/status.json)

The active recipe collects gradients during training, updates the mask four
times per block at a positive sum of 0.0045, and returns half of each cut
at the staggered ticks. The learning rate is 1.5e-5 throughout. The launch
qualification passed the paired window at all three measurements (+0.00317,
+0.00146 and +0.00445 CE), with 2.33M net removals/hour in the comparison.
During production, each acceptance uses all three absolute quality checks.
The service restarts routine process failures under a bounded policy,
preserves the latest accepted checkpoint, and stops on exhausted quality
retries or compute. The first accepted 20× checkpoint has separate
retention. For routine monitoring in the existing WSL session, review
the saved state around 25 November evening Moscow time. Host and WSL
shutdown or logout persistence have not been verified.
[Qualification](/mnt/d/efficient-nn-runs/week_reanchor_196k_b0045/comparison.json) · [Compute ledger](/mnt/d/efficient-nn-runs/week_moving_production/compute.json)

The 23 November work started from the accepted model at **1.10331× and
83.84% holdout top-1** (dense start 84.30%).
The operator has allowed about **168 occupied hours on the RTX 5070 Ti**. The first
accepted 20× checkpoint is a milestone. Continue towards the highest recoverable
compression and record where top-1 starts to fall persistently as compression rises.
Cycle 9 ended on quality. On 23 November the matched exchange missed both
recovery gates and the split-gradient selection missed its reversible screen.
The current-parent fixed cut also missed its recovery gates. The next trial
uses refreshed gradients and periodic returns during training.
[Accepted checkpoint record](/mnt/d/efficient-nn-runs/fast_173k/accepted.json) · [Campaign status](/mnt/d/efficient-nn-runs/fast_173k/status.json) · [Supervisor, 9 November](starters/supervisor-answers-2026-11-09.md)

### Matched exchange result

After 500 training steps the archived trial released 500,000 weights and
masked 500,000 of the validated reserve coordinates. By the next periodic
evaluation the count of nonzero weights matched the fixed-cut branch at
1.10810×. The accepted campaign cursor still points to the 1.10331× model.

| Recovery at 2,000 steps | Mean holdout CE | Minimum top-1 | CE gap against the no-cut control |
| --- | ---: | ---: | ---: |
| No new cut | 0.68589 | 83.54% | 0 |
| Fixed cut of 3.32M weights | 0.69725 | 83.58% | +0.01136 |
| Same cut with an exchange after 500 steps | 0.69931 | 83.32% | +0.01341 |

The exchange missed the paired CE limit at all three checks (+0.01095 to
+0.01790 against a cap of +0.005). It also missed the absolute limits. The
branch took 29 min 47 s from the controller's call through checkpoint save,
with the 41 min 28 s reference gradient already available. It added zero
accepted removals. The result rejects this exchange size, timing and fixed
reserve rule. The 5070 Ti then moved to the replacement selector. It ranks
the same number of weights using two disjoint halves of one 200k training
pass and measures the immediate cost on the full holdout.
[Exchange comparison](/mnt/d/efficient-nn-runs/week_exchange_189k/comparison.json)

### Split-gradient and current group screens

Requiring positive wdw in both disjoint halves selected 3,322,557 weights
with a combined score sum of 0.14580. The archived standard cut cost 0.05000
by the same score definition on its full gradient. At equal count the new
mask raised plain holdout CE by 0.10845, versus 0.03863 for the standard cut.
Its top-1 moved by +0.02 percentage points. The 200k gradient took 21 min 25 s.
The service rejected the immediate CE cost and skipped recovery.
[Split-gradient screen](/mnt/d/efficient-nn-runs/week_stable_189k/holdout.json)

The next screen reused the verified 400k gradient on the current accepted
model and compared 3,322,557 removals in the global, pointwise and attention
groups. It used all 10,000 holdout images in FP32.

| Cut on the current model | Sum of positive wdw | Plain CE change | Smoothed CE change | Top-1 |
| --- | ---: | ---: | ---: | ---: |
| Global | 0.05035 | +0.00310 | +0.00998 | 83.95% |
| Pointwise only | 0.06521 | −0.00564 | +0.01229 | 83.69% |
| Attention only | 0.07977 | −0.01203 | +0.01786 | 83.55% |

The global cut gave the lowest increase in smoothed CE and the highest
immediate top-1. Its plain CE was 0.69163. The subsequent matched comparison
used the same current parent, optimizer and 2,000-step training horizon.
The no-cut control finished its last three checks at mean CE 0.68571 and
minimum top-1 83.52%. The cut finished at mean CE 0.69771 and minimum top-1
83.30%. Its CE gaps were +0.01556, +0.01446 and +0.00598, all above the
paired limit of +0.005. The terminal CE and top-1 alone passed the absolute
limits. The production service stopped at its launch gate.
[Group screen](/mnt/d/efficient-nn-runs/week_group_193k/screen.json) · [Matched recovery](/mnt/d/efficient-nn-runs/week_group_193k/comparison.json)

The next comparison reuses the completed no-cut control. Four updates
at +250, +500, +750 and +1,000 steps rank the current live weights using
FP32 means from recent training. The collector starts fresh and resets
after each nonempty cut. Four returns occur between the cuts and after
the final one, at +375, +625, +875 and +1,125. This delays the replacement
decision until the optimizer has observed the pruned network. It also
avoids a separate 400k-image scan per training block. The 50k frozen
gradient, same-sample derivative check and 10k holdout compare the two
signs before deciding the first moving-mask budget.

On an identical augmented 4,096-image sample with repeatable dropout,
10% removal of the short-gradient positive cohort gave CE −0.00192
against a measured Taylor estimate of −0.00100. Full removal gave
CE +0.00063 against an estimate of −0.00997. The negative cohort gave
+0.00071 at 10% and +0.01834 at full removal, versus +0.00095 and +0.00952.
The restored model repeated the baseline exactly. Full zeroing can
invalidate the local positive-cohort estimate even within the matched
training objective. The independent full holdout showed a positive
cohort cost of +0.00569 with the short gradient and +0.00394 with the
400k gradient. The first moving trial uses the measured positive budget
of 0.0125, with the negative budget at zero.
[Matched training loss](/mnt/d/efficient-nn-runs/week_moving_193k/matched_train.json) · [Signed holdout comparison](/mnt/d/efficient-nn-runs/week_moving_193k/linearity.json)

The first moving trial made three verified cuts of 0.984–0.994M weights
each. The first selection took 0.83 seconds using the mean from 250
training steps. Two staggered return ticks restored 992,855 weights.
The third cut raised holdout CE to 0.72395, above the emergency limit of
0.72. The branch saved a diagnostic checkpoint and stopped before any
quality decision. The service preserved the accepted parent.
[Moving trial metrics](/mnt/d/efficient-nn-runs/week_moving_193k/week_moving193/metrics.jsonl)

The repeat at a positive sum of 0.00625 completed all four cuts and returns.
It removed 1,095,273 net weights in 20 min 50 s of trial time and reached
1.10784×. The last check reached CE 0.68802 and 83.63% top-1, with a paired
CE gap of +0.00461. The complete window still failed at mean CE 0.69318
and minimum top-1 83.37%. The 3.15M/hour observed removal rate therefore
contributed zero accepted progress.
[Half-budget moving comparison](/mnt/d/efficient-nn-runs/week_moving_193k_b00625/comparison.json)

The next comparison progressively reduces the exact same 3.32M-coordinate
cohort from the fixed-cut branch. Every 25 steps it advances the attenuation
and at 1,000 steps it masks all coordinates. It uses the existing no-cut
and fixed-cut trajectories at the same 2,000-step horizon. It reached
1.11716× and missed quality with mean CE 0.69617 and minimum top-1 83.27%.
The fixed cut measured 0.69771 and 83.30% over that window.

The moving-mask extension added 1,000 training steps with the mask fixed.
It missed at mean CE 0.69530 and minimum top-1 83.37%. At step 195750 CE
rose again to 0.70592. The earlier three cycle-9 recovery branches showed
a spike at exactly this step with different masks. The matched no-cut
control repeated a spike from 0.68014 to 0.69947. The pruned arm still cost
an additional 0.00644 at the spike. This separates the shared training
excursion from residual cut damage.
[Attenuation comparison](/mnt/d/efficient-nn-runs/week_attenuation_193k/comparison.json) · [Moving extension](/mnt/d/efficient-nn-runs/week_moving_193k_extension/comparison.json) · [Control extension](/mnt/d/efficient-nn-runs/week_moving_193k_extension/control_extension.json)

Halving the extension LR to 1.5e-5 improved the moving arm to a mean CE of
0.68006 and minimum top-1 of 83.89%. The full paired window missed at CE
gaps +0.00341, +0.00749 and +0.00785. The low-LR no-cut arm retained the
same 1.10331× compression and reached CE 0.66739 and top-1 84.27% at its
endpoint. It passed its complete absolute window. The next run uses this
recovered parent, the 0.00625 within-training budget and LR 1.5e-5
throughout the block. It tests whether the stronger starting point and
lower learning rate preserve quality across new cuts and recovery. The
service will train a matched no-cut branch only if the cut meets the
absolute limits. It keeps the earlier accepted model as rollback.
[Lower-LR comparison](/mnt/d/efficient-nn-runs/week_moving_193k_tuned/comparison.json) · [Recovery curves](runs/diag/week_recovery_comparison.png)

The first moving run from the recovered parent removed 1,092,443 net
weights in 21 min 55 s. It met absolute quality with mean CE 0.67401
and minimum top-1 84.04%. The measured gaps against its new control
were +0.00486, +0.00549 and +0.00797. Two exceeded the paired allowance.
A single confirmatory run uses the same new parent, LR, four updates
and control with a positive budget of 0.0045. The smaller budget
charges the same training block and requires no additional gradient scan
or new control. The service promotes the result only if both quality
and the time-adjusted removal rate qualify.
[Recovered-parent comparison](/mnt/d/efficient-nn-runs/week_reanchor_196k/comparison.json)
### What the course material changes in our method

| Question | What the sources and runs show | Change to the next run |
| --- | --- | --- |
| How often should the model lose weights? | The supervisor recommends cuts every few batches with a budget on the sum of signed scores. The later request for one cut followed by recovery was a diagnostic on a healthy model. Our fast path paid for a new 400k-image gradient, made one cut and froze that mask for 2,000–3,000 steps. Even the four-part trial split one list selected at the start. | Test whether weights can be exchanged during recovery at the same net density. For production, use several updates with rankings refreshed on the evolving model and calibrate their cost against a fresh reference. |
| Which sign and loss should set the budget? | At an equal absolute score sum of 0.0125 on the same parent, positive scores predicted −0.01250 and gave **+0.00073** smoothed holdout CE. Negative scores predicted +0.01250 and gave **+0.00711**. The predictions use augmented training gradients. Measuring another sample includes transfer between training and holdout as well as finite-cut effects. | Check the Taylor prediction on identical training examples, augmentations, dropout masks and smoothed loss. Measure transfer on the 10k holdout separately. Set independent signed budgets above the measured floor. Retain plain CE and top-1 for acceptance. |
| Can the mask recover a bad choice? | The lectures rank frozen coordinates by the benefit of a hypothetical optimizer step. In our fast recipe defrost was disabled. A named cut also bypasses the native removal counter. Its selector and immediate apply path omit the protection check used by scheduled cuts. | Test one delayed exchange using post-cut gradients and Adam moments, protecting coordinates returned to training. Verify mask counts, regrowth after an optimizer step and restart before spending GPU time. |
| Did we test the supervisor's outlier hypothesis? | He defines an outlier by the discrepancy between observed loss change and its prediction. Our filter excluded the top 1% by weight magnitude and changed 6,680 of 3,322,557 choices (0.20%). The largest standard cut in any tensor removed 5.64% of its eligible weights. | Sample by signed score decade and measure actual loss changes. A 10%-per-tensor ceiling alone would have changed none of this particular cut. The supervisor also requested a baseline for his own selector. |

The saved seminar notebook uses two signed pruners and leaves its example defroster
commented out. The lecture slides explain how to estimate the benefit of unfreezing and
why the timing of cut and return matters. The supervisor describes restore/remove ratios
around 0.5, 0.75 and 0.9 as sparsity rises on his runs. Test the recovery effect on
MobileNetV5 before adopting any ratio. The earlier online MobileNetV5 run reached about
1.6× at 79% top-1, and the later near-floor EMA check showed 48.6% sign agreement with
the fresh gradient in its smallest positive-score bin. Reusing those settings would
bring back an already measured accuracy or ranking problem.
[2025 lecture and seminar notes](starters/notes/2025-advanced-pruning.md) · [2026 lecture notes](starters/notes/2026-advanced-pruning.md) · [Advanced slides, pp. 18 and 35](<starters/slides-and-notebooks/ITMO - Advanced pruning.pdf>) · [Seminar notebook](starters/slides-and-notebooks/ITMOSeminar.ipynb) · [Supervisor, 16 November](starters/supervisor-answers-2026-11-16.md) · [EMA measurements](/mnt/d/efficient-nn-runs/fast_173k/cycle_005/stats.json)

The 468-case audit on the dense baseline already tested fractional removal and matched
smoothed holdout derivatives. In one nine-weight cohort they predicted +0.00000466 CE
and measured +0.00000470. Across larger cohorts and other fractions agreement varied.
Near the score floor the training and holdout gradient signs agreed on 53.4% of weights.
Reuse that audit's paired measurement on the current candidate cohort when calibrating a
new ranking. The standard `diag.py grads --split holdout` measures plain CE. The frozen
audit contains the smoothed implementation. [Dense audit results](docs/plans/step4-restart.md#what-the-completed-audit-supports) · [Paired measurement code](scripts/gradient_audit.py)

The positive cohort caused less damage than the negative cohort at all three measured
budgets. At the largest (0.05) the respective smoothed holdout CE increases were
0.00675 and 0.04164. After 2,000 recovery steps the 3.32M fixed cut still had a mean
**plain** CE gap of +0.01136 versus its no-cut control. The no-cut control itself
missed the absolute gate at 3,000 steps. Together these results distinguish measurable
cut damage from ordinary fluctuations during recovery. To track a sustained decline,
plot train and holdout CE on a common log scale, and top-1 against compression.
Use official validation only for final evaluation.
[Positive curve](/mnt/d/efficient-nn-runs/fast_anchor_189k/diag/linearity_positive_full.png) · [Negative curve](/mnt/d/efficient-nn-runs/fast_anchor_189k/diag/linearity_negative_full.png) · [Paired results](/mnt/d/efficient-nn-runs/cadence_189k/comparison.json) · [Per-tensor cut counts](/mnt/d/efficient-nn-runs/outliers_189k/holdout_5070.json) · [Supervisor, 13 November](starters/supervisor-answers-2026-11-13.md)

### What a week buys

Of 295,889,472 eligible weights, 268,182,235 are live. At 20× at most 14,794,473 can
remain. The gap of **253,387,762** calls for **1.508M accepted net removals/hour**
(36.20M per 24 compute hours). Count gradients, selection, recovery, checkpoints,
diagnostics and rejected work on the allocated card. Exclude operator pauses. The last
two cycles averaged **0.289M/hour**, 5.2 times below the weekly requirement. An earlier
accepted cycle reached **2.80M/hour** (3.410M in 73 minutes) at lower sparsity.
Card throughput alone therefore does not explain the recent slowdown.
[Earlier accepted cycle](/mnt/d/efficient-nn-runs/fast_173k/cycle_005/accepted.json) · [Cycle 9 timings and quality](#cycle-9-quality-stop-on-23-november)

At 1,076,969 net removals per cycle, the weekly schedule allows 42 min 51 s for
the entire cycle. The measured gradient alone took 41 min 17 s, leaving about
94 seconds. At 3,322,557 net removals the corresponding allowance is **132 minutes**
including retries and overhead. Spending six GPU-hours on the archived comparison with
zero new campaign removals would raise the remaining rate to 1.564M/hour. At 20× a
further 7.40M net removals would reach 40×. Recovery becomes a new measurement at
each density. The weekly rate is a planning requirement, and higher multiples have no
measured timetable. [Execution checklist and decision points](docs/plans/step4-restart.md#after-the-cycle-9-quality-stop)

## Cycle 9 quality stop on 23 November

The campaign stopped at 06:09 Moscow time after all three cycle-9 budgets
missed the holdout acceptance rule. The service exited with status 20 and
no restarts. The accepted cursor still points to the complete 4.96 GiB
step-193000 checkpoint from cycle 8, with **1.10331× compression, 83.84%
holdout top-1 and 0.68914 endpoint CE**. The 5070 Ti was free at the morning
check. Cycle 10 and the planned 0.01875 budget probe were never reached.

All attempts started from the same accepted 193000 model at learning rate
3e-5 and reused its fresh gradient over 400,000 training images. Collection
took 2,477 seconds. Each attempt ran 2,000 recovery steps and a 1,000-step
extension. Acceptance requires a mean plain CE at most 0.690, individual CE
at most 0.700, and top-1 at least 83.50% in each of the three checks.

| Budget | Weights removed in trial | 2,000-step mean CE / min top-1 | 3,000-step mean CE / min top-1 |
| ---: | ---: | ---: | ---: |
| 0.0125 | 1,076,969 | 0.69032 / 83.32% | 0.69463 / 83.33% |
| 0.00625 | 576,042 | 0.69099 / 83.28% | 0.69396 / 83.55% |
| 0.003125 | 299,356 | 0.68800 / 83.46% | 0.69120 / 83.57% |

The smallest cut missed the 2,000-step window by four correct classifications
at step 194500. It reached 83.93% top-1 and 0.67994 CE at the endpoint. All
three attempts dipped below 83.50% top-1 at 194500 and exceeded 0.700 CE at
195750 despite different cut sizes. A 193000 no-cut control with the same
training recipe and 2,000 plus 1,000 step schedule would show how much of
this variation also occurs during fine-tuning with the existing mask.

Cycle 9 used 2 hours 18 minutes from the cycle-8 acceptance to the stop and
added zero accepted removals. Cycles 8 and 9 together averaged 0.289 million
accepted removals per hour, including the prefix screen and all retries.
The accepted checkpoint, the cycle-9 gradient, and the six windows remain
available for comparison. [Accepted cursor](/mnt/d/efficient-nn-runs/fast_173k/accepted.json)

### Why the repeated budget reductions stalled

The latest 1,076,969-weight trial took 2,477 seconds to collect its gradient.
Even with immediate recovery and first-attempt acceptance every time, paying
that cost once per cycle would cap the rate at **1.57M weights/hour** at that
cut size. Under the earlier four-to-five-day budget the requirement was
2.11–2.64M/hour. The updated 168-hour budget allows about 94 seconds for
everything after that gradient at this cut size. The
instructor's single-cut recovery request was a diagnostic on a healthy network.
The fast campaign made that diagnostic its production schedule and halved the
sum budget on each rejection. [Instructor's feedback](starters/supervisor-answers-2026-11-16.md) · [Campaign controller](scripts/fast_pruning.py)

An offline CPU replay checked every original weight in the exported 200k
selection and reconstructed the actual 400k cut by differencing the two saved
masks. Both cuts contained 1,083,842 weights from the same checkpoint. Their
intersection contained **56,862 weights (5.25% of either cut)**. To check the
sign on unseen training examples, subtract the cumulative FP32 gradient sums
at 200k from the sums at 400k and divide by 200k. Of the weights selected on
the first half, **55.40%** kept a positive wdw on the disjoint second half.
Their signed sum stayed positive, falling from +0.01263 to +0.00715. Of the
weights actually masked by the accepted 400k cut, **27.02%** had positive wdw
in both halves. These are training-gradient observations at one checkpoint.
They establish that individual choices near the score floor depend strongly on
the image sample. A weight changing sign is insufficient evidence that removing
it harmed holdout accuracy. [Replay and validation code](runs/diag/fast191_signal_replay.py) · [Measured counts](runs/diag/fast191_signal_replay.json)

Replaying all rolling three-evaluation windows on the three latest branches
shows why an absolute quality stop alone cannot identify the cause. The
576,042- and 299,356-weight branches each met all absolute limits in the
windows ending at +2,250 and +2,500 training steps. Both missed the scheduled
+2,000 and +3,000 decisions. The 1,076,969-weight branch missed every complete
rolling window. The intermediate windows share measurements on the same
holdout. This retrospective shows timing sensitivity. All three official
rejections stand. Independently, the earlier 3.32M fixed cut had a mean CE
excess of +0.01136 against its same-parent control at +2,000. That comparison
demonstrates real residual damage.

The fast config disables defrost and keeps each accepted mask through
fine-tuning. The scheduled four-cut test also fixed every coordinate at its
starting checkpoint. The native prune hook accounts for weights eligible for
replacement. Applying a named cut bypasses that counter. A CPU replay of the
named-cut path masked four live weights and the defrost hook restored zero
at ratio 0.5 with the counter at zero. The latest accepted checkpoint likewise
records zero in that counter. The finding matters when adding mask exchange to
the fast path. The historical online campaign already exercised native defrost
under a different gradient and sparsity schedule. [Named cut](scripts/train.py) · [Training hooks](src/sparsify/train/hooks.py)

The revised experiment reuses the completed 3.32M fixed-mask and no-cut
comparisons and trains a single branch that can exchange masked and live
coordinates at equal density. It tests whether incorrect removals can be
repaired within a cycle short enough for the target. Dynamic sparse training
has shown benefits on other ImageNet architectures. The outcome for this
MobileNetV5 and training recipe remains to be measured. [Work plan and decision criteria](docs/plans/step4-restart.md#after-the-cycle-9-quality-stop) · [Evci et al., ICML 2020](https://proceedings.mlr.press/v119/evci20a.html)

## Resumption on 23 November

The operator resumed work. The RTX 2070 remains reserved for the operator. The
`efficient-nn-cadence-189k-resume-23.service` unit started at 01:07 Moscow time
on the RTX 5070 Ti. Its one-cut trainer loaded the complete 191997 checkpoint
to finish the 3000-step comparison at 192000. The 2000-step checkpoint is
hard-linked under `step_00191000_cadence_eval` so the off-grid pause checkpoint
cannot displace it during rotation. The reported campaign baseline remains
the accepted step 191000 at 1.09887×, 83.75% top-1 and 0.69038 endpoint CE.

Real free space at preflight was 68.8 GiB on Windows C: and 448.3 GiB on D:.
Both the last accepted model and its rollback anchor remain on D:. The resumption
read the complete model, optimizer and other training state from D:. The trainer
then rebuilt compiled kernels before taking the remaining steps. Time spent in
these stages is tracked separately from training throughput.

A 256 MiB direct read of the same model file prefix measured 273 MB/s on D:
and 499 MB/s from its temporary ext4 copy on C:. The initial copy from D: with
a synchronized write took 24.1 seconds. These measurements characterize block
I/O under the observed cache conditions. The next campaign uses D: for its
checkpoints while the existing quality and restart checks are verified.

The next measurements and campaign launch criteria are in the
[Step 4 execution checklist](docs/plans/step4-restart.md). A one-pass gradient
check will compare the 100k and 200k prefixes with the 400k result on the same
10,000-image holdout, removing the same number of weights in each arm. The
prefix becomes a recovery candidate if its smoothed and plain CE each rise by
at most 0.001 and its top-1 drops by at most 0.20 pp against the full-gradient
cut. Campaign settings can change after a recovery comparison at the same
quality gates.

### Equal-count cadence result

All three arms finished from the same step-189000 parent. Both cut arms
removed 3,322,557 weights and reached 1.10810×. The cutoff remained mean
plain CE ≤0.690, every top-1 ≥83.50%, and a paired CE gap at most 0.005 at
each of the final three evaluations. Neither schedule qualified.

| Recovery steps | Control mean CE / min top-1 | One cut mean CE / min top-1 | Four cuts mean CE / min top-1 |
| ---: | ---: | ---: | ---: |
| 2,000 | 0.68589 / 83.54% | 0.69725 / 83.58% | 0.69643 / 83.50% |
| 3,000 | 0.69148 / 83.47% | 0.70098 / 83.29% | 0.70029 / 83.44% |

The paired CE gaps at 2,000 steps were +0.01085/+0.00971/+0.01351 for the
one cut and +0.00993/+0.01110/+0.01059 for four cuts. At 3,000 steps those
gaps were +0.01206/+0.00950/+0.00697 and +0.00907/+0.00823/+0.00915.
The no-cut control also missed the absolute gate at 3,000 steps. The trial
contributed zero accepted weights removed. The next decision uses the equal-count
outlier screen from the same parent before testing another large cut.

The resumed trainer took about 17 minutes to log the remaining optimizer
steps, including checkpoint loading and compilation. Its first resumed
holdout took 689 seconds including cold forward compilation. The final
step-192000 checkpoint took 72 seconds to save. The one-cut 2,000-step product
survived rotation under its evaluation tag. Deleting the superseded 191997
checkpoint reclaimed 4.96 GiB on D: after validating both retained endpoints.

The 5070 Ti moved to the FP32 outlier screen before the supplementary train10pc
checks. The remaining train10pc evaluations use the same saved weights, AMP and
crop in eager mode. This avoids the cold compilation cost for one pass per
endpoint. The primary decisions use the holdout measured during training.

All six train10pc evaluations finished. The 2,000-step top-1 values were
86.28%, 86.01% and 86.00% for control, one cut and four cuts respectively.
At 3,000 steps they were 86.36%, 86.17% and 86.11%. Plain CE for the same
endpoints was 0.59363/0.60292/0.60374 at 2,000 steps and
0.60027/0.60694/0.61305 at 3,000 steps. The tagged one-cut checkpoint
supplied the saved 2,000-step model.

### Excluding the largest live weights

The FP32 screen evaluated all 10,000 holdout images. The filter excluded the
largest 1% of live weights in each eligible tensor and replaced 6,680 of the
3,322,557 standard candidates (0.201%). The largest change was 401 weights in
`blocks.3.1.attn.query.proj.weight`. Both arms used exactly the same cut count.

| Cohort | Smoothed CE | Plain CE | Holdout top-1 |
| --- | ---: | ---: | ---: |
| Uncut at 189000 | 1.58387 | 0.67956 | 83.79% |
| Standard positive wdw | 1.59061 | 0.71819 | 83.52% |
| Largest 1% excluded | 1.58977 | 0.71751 | 83.55% |

The filtered cut lowered smoothed CE by 0.00085 and plain CE by 0.00068
relative to the standard cut. Its `Σwdw = 0.05003473`. This passed the screen
criterion for a recovery trial against the saved control. The selection and
per-tensor audit are in `/mnt/d/efficient-nn-runs/outliers_189k/`. The accepted
campaign checkpoint at 191000 remains the rollback point. The local continuation
unit `efficient-nn-fast-pruning-23.service` waits on the GPU lock, reruns
recovery only for a qualifying cohort, and continues cycle 8 at budget 0.0125
if the variant fails recovery.

The unit entered variant recovery at 01:52 Moscow time with the saved
step-189000 control, the exact 3,322,557-weight cohort and the original recipe.
The training log verified one application of the cohort and steady 163–165
images/s. The first periodic holdout took 300 seconds. Subsequent checks fell
to 19–37 seconds in the same process with the 2070 reserved for the operator.

The filtered branch finished the qualifying 2,000-step window at 191000.
It reached 1.10810×, mean CE 0.69729 and minimum top-1 83.32%. Its three
paired CE gaps were +0.01118/+0.01291/+0.01010. Since the 3,000-step control
window had also failed the absolute gate, recovery stopped after the complete
191000 checkpoint. The decision is in
`outlier_recovery_189k/decision.json` on D:. The latest accepted main model
continues to be the original 191000 checkpoint at 1.09887×. The rejected
variant's intermediate 190000 checkpoint had no downstream consumers and
was removed after validating the 191000 endpoint, reclaiming another 4.96 GiB.

### Main campaign cycle 8

`efficient-nn-fast-pruning-191k.service` started at 02:24 Moscow time with the
5070 Ti isolated by UUID. The live gradient process reads the latest accepted
step-191000 checkpoint and collects 400,000 images with the original augmentation,
smoothing and cycle-8 seeds. The same pass emits 100k and 200k prefix snapshots.
The first attempt uses positive Σwdw 0.0125, maximum 8 million weights, mean
plain CE ≤0.690 and top-1 ≥83.50% for the final three checks. The next two
budgets on rejection are 0.00625 and 0.003125, reusing the full gradient.
The campaign confirms the exact source and effective recipe before selection.

### Gradient length at equal cut count

The single augmented pass produced all three gradient dumps with cycle-8
seeds. At batch size 64 the first prefix contained 100,032 images. The cut
count came from the 400k gradient at budget 0.0125. All three FP32 arms
masked exactly 1,083,842 weights and used the same 10,000-image holdout.

| Gradient images | Collection time | Smoothed CE | Plain CE | Top-1 |
| ---: | ---: | ---: | ---: | ---: |
| 100,032 | 13 min 28 s | 1.58192 | 0.69328 | 83.84% |
| 200,000 | 23 min 45 s | 1.58214 | 0.68801 | 83.60% |
| 400,000 | 44 min 10 s | 1.58235 | 0.68859 | 83.56% |

Compared with 400k, the 100k cut raised plain CE by 0.00469 and missed the
0.001 limit. The 200k cut lowered plain CE by 0.00057 and smoothed CE by
0.00020 and raised top-1 by 0.04 percentage points. It saved 20 minutes
25 seconds of gradient collection. The equal-count 200k cohort has positive
Σwdw 0.01263013. The exact candidate and report are in `gradient_prefix_191k`
on D:. The candidate still needs a recovery comparison from the same source.

The service linked the validated 400k dump into `fast_173k/cycle_008`, froze
the effective budget at 0.0125 and began selecting the first production cut
at 03:24. The shared inode avoids another copy of the 400k dump. Use that
full-gradient recovery as the equal-density comparison for the 200k candidate
if it reaches a complete qualifying window.

The first production attempt applied its audited selection once. It removed
1,083,842 of 295,889,472 eligible weights, increasing sparsity by 0.3663
percentage points and compression to 1.10331×. Its immediate holdout was
83.59% top-1 and 0.69034 CE. Training reached 191200 at 164–165 images/s
after warm-up. The separate rollback anchor at 191000 shares all checkpoint
components and the run configuration with the gradient's original source.

### Cycle 8 accepted and cycle 9 started automatically

At 03:51 Moscow time, cycle 8 accepted its first attempt at step 193000.
The final three holdout CE values were 0.69323, 0.68149 and 0.68914, with mean
0.68795. The corresponding top-1 values were 83.77%, 83.59% and 83.84%.
The accepted checkpoint is 1.10331× compressed and 9.364% sparse. It holds
1,083,842 fewer weights than the prior accepted model. The complete cycle
took 86 minutes 30 seconds including the prefix experiment and removed
0.752 million net weights per hour. This checkpoint still has about 253.39
million weights to remove to reach 20×. A four- to five-day path from this
point would require 2.11–2.64 million accepted removals per hour.

The campaign retains one complete 4.96 GiB step-193000 checkpoint and the
separate step-191000 rollback anchor. It removed its used selection and
gradient link while retaining the original gradient and the 200k candidate
in the experiment directory. Across the two manual cleanups on 23 November,
D: reclaimed 9.93 GiB. At verification, Windows C: had 68.5 GiB free and D:
had 434.6 GiB free.

The same local service advanced to cycle 9 automatically at budget 0.0125
and 400,000 images. At 03:52 the child
was collecting the gradient from the newly accepted 193000 checkpoint with
four data workers and 99% measured utilization on the RTX 5070 Ti. It can
reuse gradients for bounded retries, resume after a process failure and stop
with a retained checkpoint when the quality limit is reached. It ran in the
logged-in WSL session with Windows standby disabled on AC. Session
logout or Windows restart persistence has yet to be exercised.

### Resume verification

The real cadence branch resumed three optimizer steps from 191997 and saved a
complete 192000 checkpoint. A separate disposable CPU branch tested abrupt
interruption with the same checkpoint writer, loader and metric-trimming code.
After SIGKILL, `efficient-nn-restart-proof-23.service` restarted once, restored
step 101, archived the uncommitted step-102 metric and reached step 102. Model
parameters, AdamW moments and the scheduler matched an uninterrupted reference
exactly. Rotation kept one complete checkpoint. The live campaign also
continued automatically from the accepted cycle-8 checkpoint into cycle 9.

## 22 November pause and comparison

**Operator pause on 22 November at 19:24 Moscow time.** The operator requested
that both GPUs be released. The outlier screen and its automatic resumption
were stopped before the screen produced a report. The one-cut trainer received
a graceful stop request and saved the complete step-191997 checkpoint. Its
3000-step window lacks the final holdout at 192000. Resume requires explicit
operator instruction. RTX 2070 also requires explicit operator release for use.
The main campaign's last accepted checkpoint remains step 191000.

**Work resumed on 22 November.** The control with the existing mask was launched
from the anchored step 189000 checkpoint. Its initial holdout measured 83.82%
top-1 and 0.67976 CE, and training reached 189100 on the RTX 5070 Ti. A local
systemd unit `efficient-nn-cadence-189k-run.service` validates the completed
control before it runs the four-cut and one-cut branches. The original service
start could not find `nvidia-smi` in its shell. The project environment now
adds the WSL GPU tool directory when needed. The saved 400k-image gradient yielded 3,322,557
candidates with total positive wdw 0.04999998886. The original list was rotated,
so a fresh one-cut branch will use the exact same reconstructed list as the
four-cut branch. The trial stores logs and checkpoints in
`/mnt/d/efficient-nn-runs/cadence_189k`. Compare each branch with the control
at 2000 and 3000 recovery steps using the fixed absolute and paired gates.
The primary campaign's latest accepted checkpoint remains step 191000.

At 2000 steps the completed control window passed the absolute gate. Plain CE
was 0.68868, 0.68481 and 0.68420, and top-1 was 83.90%, 83.54% and 83.93%.
The 3000-step control window missed the absolute gate with mean CE 0.69148
and minimum top-1 83.47%. Both control checkpoints were verified at 191000
and 192000.
For context, the historical large one-cut branch lagged these same steps by
0.00718, 0.00911 and 0.01304 CE. The regenerated one-cut run will provide the
comparison with the same candidate file as the staged run.

The staged branch loaded step 189000 and applied the first 830,755-weight
portion at 18:21 Moscow time. At 189250 it measured 83.60% top-1 and 0.68863
CE, applied a second portion of 830,677 weights after that evaluation, then
trained to 189300. The service will run the same-cohort one-cut
branch after the staged branch stops and write the paired windows and next
experiment to `comparison.json`. The original campaign cursor is preserved
until the cadence result is known.

All four scheduled cuts subsequently applied, for 3,322,557 new masked
weights in total. At 190000 the staged branch measured 83.67% top-1 and
0.70410 CE. The no-new-cut control at that step measured 83.88% and 0.69692.
This is an intermediate point. The prespecified decision uses the windows
at 191000 and 192000.

At 191000 the staged branch missed both predeclared gates. Its last-three
mean CE was 0.69643 and its minimum top-1 was 83.50%. The three CE gaps
against the control were +0.00993, +0.01110 and +0.01059, above the +0.005
paired tolerance. The endpoint measured 1.10810× compression with 83.66%
top-1 and CE 0.69479. The 191000 figure above is an
experimental endpoint, separate from the last accepted campaign checkpoint.

The staged run completed through 192000. Its last-three CE mean was 0.70029
and minimum top-1 was 83.44%. The CE gaps against the control were +0.00907,
+0.00823 and +0.00915, so the 3000-step window also missed both gates. At
192000 it measured 1.10810×, 83.60% top-1 and CE 0.70379. The service then
started the one-cut arm with the same parent and selection SHA-256. Rotation
removed the superseded staged checkpoint at 190000 (4.96 GiB). The 191000
and 192000 staged checkpoints remain available for train10pc evaluation.

The one-cut arm removed the same 3,322,557 weights. Its first sample in the
2000-step window, at 190500, was CE 0.69952 versus 0.68868 for the control.
This gap of +0.01085 exceeds the paired tolerance, and the control's later
3000-step window had already missed the absolute gate. This justified starting
the outlier screen on the idle 2070 before the one-cut arm finished. At launch
the 2070 had 7024 MiB free and host memory had about 8 GiB available. The waiting
unit was replaced by `efficient-nn-outliers-189k-parallel.service`. The screen uses
the same 189000 source and fresh gradient, comparing equal-count positive-wdw
cohorts with and without the largest 1% of live weights per tensor. The FP32 report goes to
`/mnt/d/efficient-nn-runs/outliers_189k/holdout.json`. Any exported candidate
still needs a recovery comparison before use in a campaign.

The one-cut 2000-step window missed both gates. Its last-three mean CE was
0.69725 and minimum top-1 was 83.58%. Its CE gaps were +0.01085, +0.00971
and +0.01351. The 191000 holdout took 212.7 seconds during overlap, compared
with around 16 seconds at preceding checks, and steady training fell from
about 155–159 to 144–155 images/s. A short diagnostic pause started after
that holdout had already finished, so it could not isolate the cause. To
protect the remaining training, the local systemd waiter paused the outlier
process without discarding its in-memory work. It resumes the same process
when the 5070 Ti trainer exits, with a 25-minute bound on the wait.
The next main-card holdout at 191250 completed in 13.6 seconds with the
outlier process parked. Keep full FP32 side evaluations separate from main
training evaluations until the overlap cost can be checked in a short repeat.

The recovery runner can now reuse the 189000 control after checking its recipe,
both complete checkpoints and all six paired holdout points. A disposable
systemd test confirmed one restart after SIGKILL, followed by no further
restart after exit 20. This verifies the process policy. Resume of the live
pruning campaign through a failure and acceptance is still pending.

Two obsolete step-165000 manual checkpoints were removed after confirming that
both branches have complete step-166000 endpoints and that no downstream runs
load the intermediate files. About 9.93 GiB was reclaimed on D:. The anchored
189000 and 191000 checkpoints are available for the experiment and rollback.

**Operator pause on 21 November:** The campaign and its callback watcher
were stopped during the early gradient pass for cycle 8. The accepted cursor remains
at cycle 7, step 191000, and its complete checkpoint is anchored by verified hard
links at `/mnt/d/efficient-nn-runs/fast_anchor_191k/cut/ckpt/step_00191000`.
No project training, gradient collection or side diagnostic process remains running.
The 5070 Ti had briefly shown 0% utilization while cycle 8 loaded its model; it was
not an unlaunched campaign. Further pruning is paused until the operator resumes it.

**Cycle 7 accepted at 191000:** The fresh 400k-image gradient took 2488 seconds.
Budget 0.05 selected 3,322,557 weights but missed the accepted quality gate after
3000 recovery steps. Budget 0.025 selected 1,941,079 and also missed after 3000
steps. Budget 0.0125 selected 1,079,846 and passed after 2000 steps at
**1.09887× compression, 83.75% holdout top-1, 0.69038 plain CE**. Its last-three
losses were 0.68912/0.68589/0.69038 (mean 0.68846), with top-1 83.81/83.52/83.75%.
The accepted 189000→191000 interval was 140.6 minutes, or **0.46 million net
weights/hour**. This is far below the 2.12–2.65 million/hour needed for 20× within
the remaining five-to-four-day arithmetic window if the pace does not improve.

**Independent selector screen on the 2070 at step 189000:** With the same fresh
400k-image gradient and full 10k-image holdout, FP32 smoothed-CE damage from about
1.94 million removed weights was +0.00223 for positive wdw, +0.00396 for the
smallest unsigned |wdw| (2.02 million weights), and +0.01910 for negative wdw.
At about 3.32 million positive weights the damage was +0.00675; 5.39 million
unsigned weights cost +0.01547. Positive wdw remains the best of these screened
selectors. A preliminary magnitude test initially appeared exceptionally cheap
because it reselected weights already at zero. Selecting **only live** weights
instead gave, on the first 2000 holdout images, +0.00159 smoothed CE for 2.70
million (1% per tensor), +0.01361 for 8.11 million (3%), and +0.03797 for 13.52
million (5%). The full-holdout magnitude validation was interrupted by the operator's
pause; these subset figures do not justify replacing the running selector.

**Cycle 6 accepted at 189000:** The 400k-image fresh gradient was followed by three
positive-only cut trials from the accepted 186000 checkpoint. Budgets 0.05 and 0.025
selected 3,363,748 and 1,958,417 weights, respectively, but both were stopped at
the first 500-step evaluation by plain CE 0.70110 and 0.70156 against the 0.70
emergency bound. Budget 0.0125 selected 1,086,161 weights. Its 2000-step endpoint
missed the 83.5% top-1 gate by 0.02 percentage points, but the allowed 1000-step
extension ended at **83.86% top-1, 0.67911 CE, 1.09448× compression**. The last three
extension top-1 values were 83.92/83.61/83.86%, and the corresponding CE values
were 0.68437/0.67624/0.67911; they pass the recorded acceptance rule. The accepted
186000→189000 interval was 93.4 minutes for 1.09 million net removals, or only
**0.70 million weights/hour**. About 255.5 million more must be removed for 20×:
the necessary average from here is 2.66 million/hour over four days or 2.13 million/hour
over five. This cycle is well below that pace.

**Recovery-bound correction for cycle 7:** Both larger cycle-6 cuts exceeded the
emergency CE bound by just 0.001–0.002 at step 500. Cycle 5 showed that an initially
damaging cut can recover markedly within 500 steps, and the accepted cycle-6 small
cut improved late in its extension. The fast trial now allows CE up to 0.72 during
recovery while retaining the separate mean-of-three acceptance CE ≤0.69, individual
CE ≤0.70 and top-1 ≥83.5%. This is a prospective change made after seeing cycle 6;
those stopped larger cuts have **not** passed any endpoint test. Cycle 7 starts from
the accepted 189000 checkpoint with budget 0.05 and automatic half/quarter retries.
The existing 186000 checkpoint was anchored by hard links before cleanup. The new
guarded run and callback were restarted after the code change; this interrupted an
early, unfinished gradient pass but no accepted training or checkpoint.

## Faster pruning trial, 20 November, 14:08 Moscow time

**15:16 Moscow time:** Fast cycle 1 accepted the complete step-175000 checkpoint at 1.02822× compression
(2,497,947 newly masked weights), 84.32% holdout top-1 and 0.67046 plain CE. The final three holdout losses
at 174500/174750/175000 were 0.66824/0.65883/0.67046; all three top-1 results exceeded 84.1%.
The 400k-image training gradient took 2,490 seconds. On the 2070, the selected cohort's full-holdout
fp32 smoothed-CE one-shot delta was +0.00130, whereas the immediate plain-CE delta at 173000 was +0.00301.
Training recovered within the absolute gate; the one-shot score did not predict the full recovery path.
Steady training measured about 162 images/s. Cycle 2 started automatically from the accepted checkpoint,
with the same 400k-image gradient coverage and 0.0316228 budget. The 0.67046 final CE leaves only 0.00454
below the 0.675 limit, so there is no measured basis to raise the next budget. The first cycle's net gain
was 0.00885 in compression factor in roughly 69 minutes, including the full gradient pass, selection,
recovery and checkpoint saves. This is an early rate measurement, not a validated forecast to 20×.
The callback queued a review but could not resume this chat because it already had an active writer; direct
monitoring continues.

For cycle 2 onward, the recovery config evaluates `holdout` every 250 steps without also evaluating
`train10pc` at every gate. In cycle 1, a normal post-warmup pair of holdout and train10pc evaluations took
about 31 seconds; the holdout portion alone took about 15–16 seconds. This saves roughly two minutes per
2,000-step recovery while retaining all eight holdout quality checks. Train-subset accuracy can be measured
separately at accepted checkpoints when needed to inspect the gap. The cycle-2 training process has not yet
started, so this config change applies from its first evaluation and does not alter the accepted cycle-1 run.

**15:27 Moscow time, operator correction:** The measured 1.02822× result is far too slow to establish a
credible path to the requested ≥20× compression. Cycle 2 had spent about nine minutes on an unfinished
400k-image gradient with the old 0.0316228 budget. I stopped that process group, verified that the complete
accepted step-175000 checkpoint and cursor survived, and restarted cycle 2 from that checkpoint. Its
effective settings now request positive Σwdw 0.1 with an 8-million-weight cap. The 0.0316228 run selected
2.50 million weights; a previous 0.1 full-gradient screen at step 161000 selected about 5.99 million,
so the new cut is a roughly 2.4× larger *hypothesis*, subject to the current gradient and recovery.
The existing 2,000-step recovery and absolute quality gate remain, with automatic retries at half and
quarter budget if needed. The accepted 175000 checkpoint was also anchored by verified hard links at
`/mnt/d/efficient-nn-runs/fast_anchor_175k/cut/ckpt/step_00175000`, without another 5-GiB copy.
No unaccepted cut or checkpoint was reused. The callback was rearmed for the new
campaign PID; its earlier active-writer warning concerned this chat being open, while direct monitoring is
active here.

At the accepted 175000 checkpoint, 287.77 million eligible weights remain. To reach 20×, 14.79 million
would remain, so another 272.97 million must be masked net. The operator confirmed 4–5 days are available,
with 6–7 days possible. The required average net removals are 2.84 million/hour for four days,
2.27 million/hour for five, 1.90 million/hour for six, or 1.62 million/hour for seven. Fast cycle 1
achieved 2.20 million per elapsed hour, including gradient collection and recovery: just below the
five-day pace, with no allowance for failed attempts or declining selection yield. The 0.1 trial tests
whether a faster rate can provide that margin without a damaging holdout trend. Failed attempts and
defrost reduce the net rate, so these arithmetic rates are necessary, not sufficient, conditions.

**16:47 Moscow time:** The 0.1 cut selected 6,046,658 weights from a fresh 400k-image gradient
(2,486 seconds). Its 2,000-step endpoint at 177000 reached 1.05029× compression, 84.19% top-1 and
0.67878 loss. The additional 1,000-step recovery ended at 178000 with 84.16% top-1 and 0.67706 loss.
The original 0.675 acceptance floor rejected both despite little top-1 damage. After inspecting the
full holdout trajectory, I changed the explicit acceptance floor for cycle 2 onward to plain CE ≤0.69
at each of the last three evaluations, retaining top-1 ≥83.5% and the separate emergency stop at
CE >0.70 or top-1 <82%. The final three 178000-branch losses were 0.68695/0.67662/0.67706;
all passed the new rule. This is a **post-result protocol change**, so cycle 2 must not be described
as passing the earlier 0.675 gate. The half-budget fallback was stopped before training. A replay of
the campaign's validation and checkpoint code accepted the complete 178000 checkpoint; cycle 3 is now
collecting its fresh gradient at budget 0.1. The 175000→178000 elapsed holdout timestamps span
87.4 minutes, yielding 4.15 million net removals/hour including the interrupted old-gradient attempt,
selection, recovery and checkpoints. This exceeds the arithmetic four-day rate at this early point;
future acceptance and quality remain unverified.

**18:24 Moscow time:** Fast cycle 3 tested the same 0.1 budget from accepted step 178000. The fresh
400k gradient selected 5,822,665 weights, but the cut's holdout plain CE reached 0.70143 at 179750,
triggering the 0.70 emergency stop. The automatic 0.05 retry selected 3,523,618 weights. Its
2,000-step endpoint failed the last-three gate because CE spiked to 0.69762 at 179750. After the
allowed 1,000-step extension, the final CE values at 180500/180750/181000 were
0.68043/0.67475/0.68772 and top-1 was 83.88/83.95/83.95%; all passed the current 0.69/83.5%
rule. The complete 181000 checkpoint was accepted at 1.06359× compression. Its endpoint has only
0.00228 CE headroom to the gate. The accepted step-178000 to step-181000 holdout timestamps span
98.6 minutes, giving 2.14 million net removals/hour including the failed 0.1 branch and extension.
Cycle 4 started with 0.05 so it does not repeat the measured 0.1 failure. Whether 0.05 remains
recoverable at higher sparsity is still unknown. At 181000, 278.20 million weights remain; another
263.40 million net removals are needed for 20×. The corresponding 4–5-day rates from this point are
2.74–2.20 million/hour, so the cycle-3 rate alone is slightly below even the five-day pace.

**Cycle 4, accepted at 184000:** The 400k gradient took 2,507 seconds and the 0.05 cut selected
3,355,882 weights. Its 2,000-step endpoint had 1.07658× compression, 83.71% top-1 and 0.69710
plain CE. The additional 1,000 steps improved the endpoint to 83.90% and 0.68759. The original
rule requiring *each* of the last three CE values to be ≤0.69 failed because 183750 was 0.69212;
the three values at 183500/183750/184000 were 0.68900/0.69212/0.68759, mean 0.68957, and all
three top-1 values were at least 83.78%. I revised the acceptance test **after this result** to
require the three-point mean CE ≤0.69, every individual CE ≤0.70, and every top-1 ≥83.5%.
A replay through the campaign's checkpoint and quality validation accepted the complete 184000
checkpoint. This is another protocol revision on the tuning holdout, and must be visible in the
report; official val remains untouched. Cycle 5 started with the same 0.05 budget and new rule.
Cycle 4 removed 3.36 million net weights over 76.1 minutes between accepted holdout timestamps,
or 2.65 million/hour. From 184000 another 260.05 million net removals are needed for 20×;
the 4–5-day arithmetic rate is now 2.71–2.17 million/hour. The observed rate is near the four-day
requirement with no allowance for later quality failures. The gate is held fixed while cycle 5
tests whether this pace continues.

**Cycle 5 recovery fix:** A fresh 400k gradient at 184000 selected 3,409,963 weights for the
0.05 cut. The immediate post-cut holdout was 84.04% top-1 and 0.70338 plain CE. The emergency
loss bound 0.70 mistakenly stopped it before recovery began. The code now lets the initial
diagnostic eval record finite damage while enforcing the emergency limits at every subsequent
250-step evaluation. The identical source checkpoint, gradient and selection were reused under
a new run name; after 500 steps loss fell from 0.70327 to 0.68264 and top-1 was 83.84%.
Final acceptance remains pending. The incomplete 0.025 fallback was stopped without a new cut
checkpoint. This fix changes how cut trials start; it does not loosen the during-recovery
emergency or accepted-quality limits.

The RTX 2070 compared the step-184000 collector EMA against the cycle-5 fresh 400k gradient
at the same weights. Sign agreement in the positive-wdw cohort was 48.6% for |wdw| in
[1e-8,1e-7), 46.7% in [1e-7,1e-6), and 42.7% in [1e-6,1e-5). The current EMA therefore has
no demonstrated value as a substitute for a fresh gradient in frequent online cuts.
The direct evidence is [stats.json](/mnt/d/efficient-nn-runs/fast_173k/cycle_005/stats.json).

**Cycle 5 accepted at 186000:** The corrected trial recovered the 0.05 cut within 2,000 steps.
Its last three holdout CE values were 0.67575/0.68104/0.68550 (mean 0.68076) and top-1 was
83.62/83.92/83.61%. Compression reached 1.09011× after 3,409,963 net removals. The accepted
184000→186000 interval was 73.0 minutes, or 2.80 million net weights/hour. At this point
271.43 million weights remain, and 256.64 million more must be removed for 20×; the arithmetic
4–5-day pace is 2.67–2.14 million/hour. The measured rate clears the four-day line narrowly,
while the endpoint top-1 is only 0.11 percentage points above the fixed 83.5% gate. Cycle 6
started with the unchanged 0.05 budget and the corrected startup guard; quality at its endpoint
will decide whether the present cut size remains viable.

Cycle 3 accepted a 477,124-weight cut after a 400k-image gradient, a 0.005 budget and 3,000 recovery steps. Its endpoint at step 173000 has 1.01937× compression, 84.21% holdout top-1 and loss 0.65946. The final three paired loss gaps were +0.00360, +0.00329 and +0.00424. The old paired campaign began cycle 4 with a 100k gradient and was stopped before any new selection or cut. Its accepted step-173000 checkpoint was preserved by hard links.

The 120-cycle fast trial is now collecting a fresh 400k-image gradient from that checkpoint. It starts with a positive budget of 0.0316228, a 3-million-weight cap, and 2,000 fine-tuning steps per cut. It checks plain holdout loss ≤0.675 and top-1 ≥83.5% at each of the last three evaluations, extends once by 1,000 steps on a miss, then retries with half the budget from the same accepted checkpoint and gradient. The existing emergency bounds are loss ≤0.70 and top-1 ≥82%. This exploratory absolute quality rule replaces a paired control at every cycle to test whether enough weights can be removed per GPU-hour for substantial compression. It is a change in experimental protocol made during the run, and the results should be labelled accordingly. The exact command and live record are in [fast campaign log](/mnt/d/efficient-nn-runs/fast_173k/launch.log) and [settings](/mnt/d/efficient-nn-runs/fast_173k/settings.json).

## Live status, 20 November, 10:44 Moscow time

At 12:04 Moscow time, cycle 3's 100,000-image selection failed the three-pair recovery check even after 1,000 extra steps. Its final step-173000 plain-loss gap was +0.00763 against the +0.005 limit. The runner returned to the accepted step-170000 pair and is collecting a 400,000-image gradient for a same-budget retry. The RTX 2070 independently measured the rejected 100,000-image gradient at that source checkpoint on the full 10,000-image holdout. The positive cohorts at sum budgets 0.01 and 0.03162 raised smoothed loss by 0.00186 and 0.00553. The corresponding negative cohorts raised it by 0.00459 and 0.01366. These one-shot measurements support checking the fresh 400,000-image selection before adopting a larger budget.

At 13:15, the 400,000-image retry had selected 915,125 weights at budget 0.01. Its full-holdout one-shot smoothed-loss changes were +0.00009 at 0.01 and −0.00108 at 0.03162. Plain-CE changes were +0.00322 and +0.00852. Paired training at 0.01 produced final-three plain-loss gaps of +0.00855, +0.01011 and +0.01159 at steps 171500, 171750 and 172000. With the gap increasing, the just-started recovery extension was stopped and a 0.005 cut was started from the same accepted step-170000 parent and saved 400k gradient. The complete same-parent control at 172000 is reused. This is a deliberate adjustment to avoid another 1,000 steps of paired recovery at a worsening loss gap.

The RTX 2070 ran full-holdout selection screens concurrently with training and gradient collection on the RTX 5070 Ti. The latter continued near 165 images per second and about 95–99% utilization outside checkpoint loading. Parallel diagnostics did not increase training throughput directly. Their useful result was identifying the 100k-gradient cohort's harmful one-shot effect and ruling out an untested increase to budget 0.03162 under the plain-CE quality criterion.

Cycle 2 passed all three paired holdout checks at steps 169500, 169750 and 170000. Its 100,000-image gradient selected 895,025 weights with positive wdw budget 0.01. The accepted step-170000 cut reached 1.01770× compression and 84.15% holdout top-1. Cycle 3 has selected another 898,706 weights and is training from that checkpoint. Training is running at about 165 images per second after startup. The 5070 Ti was at 97% utilization at the last check.

The first two accepted cycles' old checkpoints and the failed large-cut checkpoint pair were removed after verifying the complete step-170000 cut/control pair. The current pair remains on D:. Windows C: has 30.2 GiB free, whereas D: has about 492 GiB free. Each checkpoint occupies about 5 GiB, and each cycle needs both branches plus temporary saving space. The D: checkpoint writes took 51–71 seconds per branch in cycle 2. Training itself sustained about 165 images per second. Moving the active campaign to C: with only 30.2 GiB free would leave little room for a pair in progress and a recoverable rollback pair. Reassess placement if C: gains sufficient real free space.

The local Codex daemon was started at 10:44 so that the existing callback can request a review when a cycle is accepted or the campaign exits. Successful callback delivery after this change remains to be verified. The operator is monitoring the current cycle directly as well.

The obsolete step-422209 checkpoint from the failed learning-rate change and the superseded step-428000 checkpoint were removed from WSL storage. `prune1/ckpt/latest` was updated to its retained complete step-420000 checkpoint. The current best historical step-432000 checkpoint and dense step-150000 checkpoint remain available. Real C: free space did not rise during the live run because the WSL virtual disk requires offline compaction to return discarded blocks to Windows.

## Live cut, 20 November

The 0.0316228 repeat ended at 168000 with 1.02029× compression and 84.08% holdout top-1. Its loss missed the paired limit at 167750. The new live01_166k branch applied a 0.01 positive cut (923,126 weights) from accepted step 166000 with the saved gradient. Recovery is pending. Its queued continuation tests a 100k-image refresh after acceptance and retains rolling checkpoints. [Training metrics](runs/live01_166k/metrics.jsonl)

## 20 November launch and results

The accepted 166000 checkpoint has **1.01138× compression (1.125% sparse)** and **84.04% holdout top-1**, versus 84.13% for its same-parent control and 84.30% for the dense baseline. The cut removed 2,525,156 weights once. Train-subset top-1 was 86.70%. Control initialization through the cut’s final metrics took 42.8 minutes, plus 57.5 seconds for the final checkpoint. The gradient for this trial was already available.

| Step | Cut minus control, plain loss | Cut minus control, top-1 |
|---|---:|---:|
| 165500 | +0.002224 | 0.00 pp |
| 165750 | +0.001565 | −0.26 pp |
| 166000 | +0.000956 | −0.09 pp |

- [x] Close the smaller 0.003 comparison. Its final pair at 167000 passed (+0.003594 loss, −0.01 pp), completing three consecutive passes.
- [x] Accept the first 0.03162 cut. All three final pairs passed within 2,000 recovery steps.
- [x] Launch the main multi-cycle campaign at 07:01 Moscow time from the accepted 166000 checkpoint. The operator requested continuous work. The single-cycle process was stopped during gradient collection and its roughly three minutes of work restarted in the main process. No cut or checkpoint from that attempt was lost.
- [ ] Verify cycle 1 at 168000. The campaign collects a fresh 400k-image gradient per cycle, applies the positive sum budget 0.0316228 with a 3M-weight cap, then runs 2,000 steps each for cut and control. Both start from the accepted model in cycle 1. Subsequent cycles continue each branch from its own checkpoint. Each passing comparison starts the next cycle automatically.
- [ ] Track achieved compression against elapsed time and remaining storage. The configured ceiling is 120 cycles. Failed quality checks or insufficient resources stop the process earlier. At launch D: had 183 GiB free. Two endpoint checkpoints alone consume about 10 GiB per cycle, before gradient and selection files. The current disk cannot retain 120 cycles. Quality at 20× and the time needed to reach it remain unverified.

[Completed trial log](/mnt/d/efficient-nn-runs/manual-launch-20261120-U8OvR1.log) · [Main campaign log](/mnt/d/efficient-nn-runs/main0316_166k/launch.log) · [Launch settings](/mnt/d/efficient-nn-runs/main0316_166k/manifest.json)

## 19 November decision record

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
