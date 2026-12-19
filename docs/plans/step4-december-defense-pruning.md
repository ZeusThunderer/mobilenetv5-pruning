# Step 4 implementation plan for the December 19 defense

**Goal.** Maximize confirmed unstructured compression of MobileNetV5-300M with a stretch target of 20×. The operator extended the RTX 5070 Ti allocation through **December 19, 2026 at 10:00 Moscow time**. Freeze the selection at 09:30 to leave 30 minutes for the official test. The RTX 2070 remains reserved. The earlier acceptance records and temporary Windows service guard retain their original deadlines. The operator resumed defense preparation on December 18.

## December 18 closeout

- [x] Complete the last refresh, save the handoff and disable pruning autostart. The scheduled next cut has no updates.
- [x] Rehearse selection without accessing validation. Preserve the 3.026160× frontier, pilot, C429 and C450 separately.
- [x] Reconcile the accepted series, failed attempts, final census and diagnostic experiments. Rebuild the Russian report, slides, offline explorer, figures and speaker guide.
- [ ] Run the registered final-only ImageNet evaluation on December 19 and verify its receipt against step 1,503,500. Record its result separately.

## December 17 continuous recovery and protected allocation

- [x] Deploy [bounded CE recovery](step4-dec17-ce-recovery.md) and
  verify the first full block. Step 1,416,000 reached 3.003124× at
  81.62% minimum holdout top-1 and 0.717818 maximum CE. Verify
  sustained throughput separately over the next two complete intervals.
- [x] Reconcile the previous run. Between 23:01:42 and 07:55:52, 11 of 49
  attempts were retained. Failed branches consumed 72.6% of the time.
  The best first CE of 0.717028 missed the promotion requirement.
- [x] Pin the most recent accepted EMA for a single paired comparison.
  Keep the original strict pilot and every legacy receipt readable.
- [x] Protect occupied input columns and row groups of 64. Use a cumulative
  per-row quota with a minimum fan-in of 16 for new deletions. Count
  available candidates before truncation and reject incomplete doses.
- [x] Apply a common 5,000-step schedule and record seven image/label
  digests. Preserve all three 10k observations, including after a miss.
  Keep the 81.30% floor, 0.720 CE ceiling and paired limits of 0.005.
- [x] Keep the raw model, EMA and Adam together across an accepted handoff
  or a single unpaired repair. Rotate allocation after failure and
  schedule lower-LR fixed-mask training on repeated failures.
- [x] Allow one final complete 75k fade to cross 20× when fewer remain.
- [x] Observe both protected fades and their common end window. Step
  1,371,000 passed all three absolute and paired checks at 2.978187×.
  The seven replay digests matched. Mean paired ΔCE was +0.000885.
- [x] Check the accepted file and optimizer handoff. Both SHA-256 digests
  matched. All 550 Adam counters were 5,000. The next block ran without
  a new control. The first pair retained 150k in 83.57 minutes, including
  the control, with minimum top-1 of 81.37%.
- [x] Measure sustained net progress after the transition. The final 75k and zero windows missed the target. The two hours
  ending at 18:43 retained 225k, below the 300k operating target.

## December 16 evening correction

The operator requested a direct production change. The normal training
and acceptance measurements provide the evidence. There is no separate
GPU trial, control replay or change to the quality budget.

- [x] Measure the cost of the old reset rule. After the fourth large acceptance, ten consecutive 500,000-weight proposals failed. Preserve the 100,552,216-weight endpoint, its strict counterpart and the signed checkpoints.
- [x] Persist block size and failure history. Begin at two 75,000 cuts. Allow one level of growth only after two full successes with quality headroom. Never promote for a refresh, a repair or a partial block.
- [x] Fit correlated surviving weights on one half of the training crops. Keep corrections only when they reduce the estimated output error on the other half. Apply each correction along with the corresponding fade.
- [x] Stop spending holdout passes on a failed pruning window. Give a near miss one recovery on the same physical mask. Retain all three checks for acceptance. Keep the 81.30% floor, the 0.720 CE ceiling and separate strict receipts.
- [x] Resume the in-progress fixed-mask block at step 1,265,324 with the saved Adam state. Observe the first two compensated fades at steps 1,266,375 and 1,266,500. The live count reached 100,402,216.
- [x] Compare the first complete recovery window with the confirmed parent. All three top-1 readings passed and all CE readings failed. The worker selected the 75,000 level after rollback.
- [x] Separate the training parent from the top-1 winner after a complete refresh. Require improvement on mean, worst and last CE for the alternative. Keep all freeze thresholds.
- [x] End any disqualified window early. Keep Adam and EMA on one same-mask recovery per pair of unsuccessful proposals. Save on graceful stops and after longer ramps. Replay a short interrupted attempt from the last durable state.
- [x] Remove the permanent 10% Stage 2 ceiling beyond 3×. Limit the cap to 25% by 4×. Retain the current risk checks, the signed budget and the per-row limits.
- [x] Verify the automatic handoff from the first complete refresh to the separate training parent at step 1,271,250. The first 75,000 fade ended at step 1,271,375. The next 25 updates took 10.16 s instead of 89.22 s.
- [x] Measure the first retained cut after the execution revision, including initialization and fixed-mask time. At 23:01:42 step 1,275,000 passed with 100,477,216 active weights, 81.38% minimum and 81.48% last top-1. From service start this was 96,386 net removals/hour.
- [x] Measure sustained throughput across further acceptances and rollbacks. The 8.90-hour cohort retained 825k at 92,666/hour and slowed to 25,000/hour in its last three hours.

## December 16 hybrid run from C450

- [x] Verify the accepted C450 file and reproduce its 10,000-image holdout on the reserved 5070 Ti. Keep the signed and LAMP checkpoints separate.
- [x] Start a lock-protected worker under the user manager. Check that the signed and LAMP services are disabled. Keep the December 19 timer and add the hybrid worker to its stop list.
- [x] Check the 75,000 minimum, fixed block sizes, partial-pool rejection, stop during gradient collection and resume during a fade on CPU. Exercise the freeze decision against a modified pilot, corrupt weights and the original signed fallback.
- [x] Complete the matched control and pilot on the same starting weights, augmentation, optimizer schedule and training batches. All three pairs passed. Verify the 150,000 physical removals, zero regrowth and no newly empty output rows.
- [x] Confirm step 1,226,750 at 2.864309×, 82.31% last top-1 and 0.686790 mean CE. Verify its digest, rehearse selection without official validation and observe the first 125,000-weight cut in the next block. Launch to acceptance averaged 426,886 removals per hour including the control.
- [x] Check sustained throughput. From 16:13 to 20:50 it fell to about 163,000 net removals per hour. The strict result still had 103,302,216 nonzeros and the experimental result had 100,552,216.
- [ ] Freeze one eligible model on December 19 at 09:30 Moscow and check the official result by 10:00. Do not regenerate the documents.

## December 16 independent C429 experiment, stopped

- [x] Preserve the signed C429, C447 and C450 checkpoints. Close the provisional C451 writer before transferring the GPU lock.
- [x] Reproduce C429 on the deterministic 10,000-image holdout. Calibrate on augmented training images only. Keep the signed history separate.
- [x] Measure the failed magnitude-only opening, compare alternative ranking signals on disjoint training crops and add a gradual mask with output-row protection.
- [x] Start the activation-weighted run with automatic rollback, a user service and a single-model freeze timer. Keep official evaluation locked until the freeze.
- [x] Check the first two completed fades, holdout readings, durable optimizer state and continuation. The two provisional readings were 82.91% and 82.16%. C450 remains the confirmed fallback.
- [x] Stop new cuts on a moderate quality miss and resume on the same physical mask. Verify equality across both snapshots and test the three-point recovery and retry policy.
- [x] Verify an automatic rollback, a real mid-fade restart and two linear probes. Keep the linear schedule across subsequent successful retries. The first 299,859 removals are provisional.
- [x] Reproduce the 2,998,594-weight rejection and preserve full recovery after the last edit. Verify a separate early window and its restart after two readings.
- [x] Check the Adam-based alternative on disjoint train panels. Keep activation LAMP after the advantage reverses.
- [x] Verify that the next block returns to the regular schedule after a small success or repeated failures. Check each scheduled fade and exact milestone through 20× on CPU.
- [x] Qualify the 111,037,416-weight endpoint on the full fixed-mask window, verify its digest and check the next actual cut. The saved model had 82.92% top-1. The next 125,000 removals are provisional.
- [ ] Compare three distinct fixed-mask holdouts at the exact C450 nonzero count. Use 83.30% minimum top-1 and 0.650 mean CE as the strong target.
- [ ] Progress to 3×, 3.5×, 4× and 5× and then the remaining milestones while quality permits. Track the best confirmed model at each quality floor.
- [ ] Recover on the best mask, freeze one eligible endpoint and check the official result and model digest before the compute deadline.

## December 16 signed repairs, superseded

The [implementation sequence and acceptance checks](step4-dec16-adaptive-pruning.md)
cover retained provisional checkpoints, cache reuse, an eight-cut count
target, Adam risk and layer allocation. C448–450 supply the measured
baseline. The alternative counts are a replay of recorded capacity.
No new policy has been deployed.

## December 15 signed-budget continuation

- [x] Verify the original C439 weights, the two C440 shortfalls and the service exit. Preserve the old clock, settings, stop and decisions.
- [x] Register a new paired C440 from C439, keeping the 0.05 signed budget and all quality gates. Use an 85% minimum fill for this eight-cut schedule. Keep the historical 98% minimum on older plans.
- [x] Separate signed shortfalls, failed controls and quality failures. Reuse a qualified prefix, shrink the target when justified, change the paired seed on retry and fall back to the public model if the prefix repeatedly fails.
- [x] Exercise ten consecutive refusals, recovery, interrupted publication, replay without a second selection and rejection of altered receipts on CPU.
- [x] Confirm the first paired endpoint and observe the next block on the RTX 5070 Ti. C440 retained 234,190 physical removals at 82.65% top-1. C441 started automatically from the confirmed C440 model.
- [x] Catch undersized opening pools before launching the trainer. Verify the archived calibration and try a smaller dose from the same parent. The replacement fourth stage in C442 applied a 21,961-weight opening.
- [x] Exercise loss of the Windows volume before launch and during training, GPU lock release, recovery with the same cursor and refusal to replace a busy or unexpected filesystem.
- [x] Restore D after a real disconnect and observe the launcher resume the interrupted C442 control without selecting the candidate again. Verify that C and the submission desktop are readable.
- [x] Verify the saved C442 endpoint and inspect the matched control. All three comparisons passed. C442 retained 566,642 removals at 82.27% top-1. C443 started automatically from this endpoint.
- [x] Verify recovery from Windows memory pressure during C450, confirm the temporary monitor and observe C451 start from the newly accepted C450 endpoint.
- [x] Measure two complete four-trajectory windows of the new policy, charging failures and downtime. At C450 the windows achieved 69,301/h and 150,781/h. Both missed the reference. Keep official validation for the December 18 freeze.
- [x] Compare published pruning schedules with observed calendar time and training volume. Measure eligible weights and identify the binding allocation constraints in the [C450 study](../pruning-rate-study.md).

## December 14 final controller

- [x] Preserve C429 and the original C430 failures. Apply the 3 percentage point budget only to `final_v1`.
- [x] Verify three consecutive deterministic holdouts with top-1 ≥ 81.30%, mean CE ≤ 0.690 and each CE ≤ 0.700. Keep the 81.20% safety floor separate from acceptance. One first-check miss in [81.20%, 81.30%) may use the last 32 fresh training gradients for a Stage 3 return.
- [x] Use ten positive signed cuts with 102 updates between cuts, 30% returns at +69, 11 protection ticks, and LR 1.9e-6. Retain the 0.05 signed budget, 12% layer cap, risk limit and 98% net floor. Cap live Stage 2 at 22% and both MSFA pointwise layers together at 5%.
- [x] Pair the pilot, method changes, every fourth subsequent trajectory and the final shortened block. Every local pair must meet ΔCE ≤ 0.005 and Δtop-1 ≥ −0.005 on all three observations. Only the paired endpoint may advance the public cursor. Retain the best confirmed models at 83.50%, 82.30% and 81.30%.
- [x] Allow at most 20% growth per live slot after a stable four-trajectory block with ≥0.30 pp headroom, ≤0.0025 paired CE gaps and affordable measured prefixes. On failure use one 8 × 48,263 reserve. After both fail, recover for 750 steps with a fixed mask from the last confirmation and try one calibrated 8 × 42,895 arm.
- [x] Verify the first extended live cut, returns and paired verdict on the RTX 5070 Ti. The C430 pilot passed all three pairs on December 14 at 08:07 Moscow. Its physical net matched the 405,410-weight mask change.
- [x] Rebuild the local teacher preview from confirmed checkpoints at the three thresholds. Check the report, editable presentation, charts and ZIP before the December 18 freeze.
- [x] Compare two consecutive four-trajectory windows after the pilot confirmation against C424–429, including retries, verification and idle time. The 401,024/h and 581,893/h windows exceeded the 373,559/h reference and fell short of the required pace.
- [ ] Freeze the last confirmed cursor at 20:00 MSK December 18. Evaluate official validation once and rebuild the local desktop archive.

## December 13 protected cadence

- [x] Replay C414–C417 and C419–C428, including failed time in the calendar rate.
- [x] Register a ten-cut candidate, a single reserve and an exact matched control. Preserve in-flight registrations.
- [x] Verify training-only Stage 2 costs, independent per-slot targets and the optional 25% return comparison.
- [x] Test interrupted cuts, ordinary returns, one targeted late return, and pending acceptance replay.
- [x] Require three deterministic checks with top-1 ≥ 83.50%, mean CE ≤ 0.69 and each CE ≤ 0.70. Every matched CE gap must be ≤ 0.005 and top-1 gap ≥ −0.005.
- [x] Verify the first real ten-cut pilot on the RTX 5070 Ti. C430 failed the absolute gate and skipped its matched control. The rejected checkpoint's physical and mask counts agreed.
- [ ] Qualify a ten-cut candidate against its matched control before promoting the higher rate.
- [ ] Measure two consecutive four-cycle windows after qualification and compare with the accepted baseline and the remaining time.

See the [experiment log](../experiment-log.md) for the pilot settings, trigger conditions and calendar rates.

## Starting evidence and budget

Cycle 386, step 1,031,750, has 120,691,995 nonzero Conv/Linear weights out of 295,889,472, or 2.45161× compression. Acceptance measured 83.74% top-1 and 0.62621 CE on 10,000 holdout images, against 84.30% dense top-1. Two independent BF16 evaluations of the identical release weights scored 83.66% and 83.60%. Preserve which evaluator produced each result. The public download passed SHA-256 verification. A fresh branch from it calibrated on 8,000 training images, removed 66,000 weights and completed one AdamW update. This verifies the starting point. [C386 checkpoint, recipe and measurement](https://github.com/ZeusThunderer/mobilenetv5-pruning/releases/tag/checkpoint-c386-step1031750)

A CPU replay on December 8 fed the recorded arm outcomes through the current `run_window` and `plan_window`. The source files are `cycle_{385,386}/sustained_result.json`, the respective `accepted.json` files, and `cycle_387/sustained_plan.json` under `/mnt/d/efficient-nn-runs/week_moving_production`.

| Cycle | Registered cuts per slot | Registered outcomes | Accepted reserve | Net removed | Counter after acceptance |
|---|---|---|---:|---:|---:|
| 385 | 66,000 and 76,000 | Both failed holdout | 52,800 | 554,400 | 1 |
| 386 | 52,800 and 76,000 | Both failed holdout | 66,000 | 693,000 | 2 |
| 387 | No arm started | Controller entered hold | — | — | Four-cycle pace absent |

The unattended service reported `MainPID=0` and exit 20 on December 8. At that point its defense timer was set for 18:00 on December 18.

C386 consumed 6,777 occupied seconds including failed work and achieved **367,962 net removals per calendar hour**. Its successful arm, calibration and shared control account for about 3,116 seconds. Keeping only those costs would give about 801,000/hour. At a 693,000-weight yield and a 498,000/hour target, the **entire cycle** gets about 84 minutes. C386 took about 113 minutes. [Controller](../../scripts/pruning_sustained.py) · [Existing campaign and slow-window evidence](../experiment-log.md)

At **18:15 on December 8**, the freeze was 236.75 hours away. The 20× target allows at most 14,794,473 nonzero weights and requires 105,897,522 more accepted removals. The required rate was 447,297/hour immediately, 471,179/hour after 12 hours with no net progress, and 497,756/hour after 24. Recalculate from the latest accepted count and real clock after every event. With 24 hours reserved, the corresponding targets for 3×, 5× and 10× are about 104k, 289k and 428k/hour.

## 1. Repair the controller before live promotion

- [x] **Reproduce and split the outcomes.** Add a compact C385–C387 regression using the recorded values above to `tests/test_sustained_pruning.py`, including the normal `pruning_bounded.run_cycle` entry point. In `pruning_sustained` and the bounded evaluator, distinguish a completed quality rejection, a passed registered arm, a passed reserve, a resumable interruption, invalid inputs and the absolute cutoff. A completed rejection consumes the attempt and its time. A passed reserve may advance the accepted checkpoint, then becomes the incumbent in a newly registered comparison. It cannot certify the failed comparison. A true interruption resumes its exact durable arm. Invalid input surfaces its cause. Exhausting all quality-qualified options preserves the rollback and ends that experiment. [Bounded evaluator](../../scripts/pruning_bounded.py) · [Existing test coverage](../../tests/test_sustained_pruning.py)
- [x] **Give each experiment an identity.** Register the parent checkpoint digest, effective recipe, seed, split, precision and control schedule. Use the recipe identity for candidate directories, clocks, calibration and decisions. Tests distinguish two 66,000-weight arms with different update multipliers. Reuse an identical fixed-mask control once on the same parent and schedule. Charge changed schedules and parents separately. Verify `activation_residual=true` for the C386 variant against the effective recipe and calibration receipt.
- [x] **Restart the existing campaign safely.** Preserve the December 4 start and both accepted rows. Under the single-writer GPU lock, record a versioned continuation from C386 alongside the frozen C387 hold. Register the new comparison before running either arm. Use atomic receipt and checkpoint publication. Recover completed arms or acceptance after a crash between file writes. Checkpoint, mask and measured net advance together exactly once. The durable C386 rollback is available independently of trial cleanup.
- [ ] **Test the whole failure path.** Inject interruption before and after the cut, after calibration, after a matched control, between candidate acceptance and root cursor publication, and across the freeze. Restart twice at each boundary. Also exercise two workers racing for the lock, unavailable disk/GPU, a corrupt or wrong-parent receipt, both arms rejected, a real cutoff and the historical C315–C327 case that achieved only 589/hour. Check for duplicate cuts, duplicate charges, false promotion and unexplained idle time. Resource shortages retain the existing retry path. A deliberate quality hold keeps its reason and last usable checkpoint. Verify this through the unattended launcher and its exit codes. [Launcher](../../scripts/pruning_week_unattended.sh) · [Service](../../scripts/systemd/efficient-nn-week-unattended.service)

Two launcher processes contended for the actual `flock` in an isolated run directory. The
follower reported the held lock, then entered the test controller only after the leader
finished. Both returned the controller's terminal code 20. [Launcher regression](../../tests/test_pruning_week_service.py)

An isolated launch used the real unattended shell and weekly controller with a copy of
the C393 ledger. An injected 8 GiB of free GPU memory and then 8 GiB of free checkpoint
space each returned the temporary resource status. The shell released the GPU lock before
its retry delay in both cases. The next invocation saw an expired test allocation, returned
code 0 and left the accepted cursor byte-for-byte identical. The rehearsal used no GPU.

The registered averaged control recovered after two tested interruption points.
One fell after the trainer saved its endpoint. The other fell after the controller
saved its receipt. Two restarts from each case used the same checkpoint and
holdouts, with one trainer launch and one recorded charge. [Control restart regression](../../tests/test_bounded_pruning.py)

A CPU run through `scripts/train.py` was interrupted twice after the first cut
and before any checkpoint. Each restart archived the prior metrics and reapplied
the frozen cut from the same parent. Two further resumes from saved steps kept
one opening cut and one recent-victim return in the active run. The final masks
and weights matched the uninterrupted run bit for bit. [Trainer restart regression](../../tests/test_pruning_profiles.py)

Two isolated repetitions used the saved C390 reserve calibration. Both returned the
same SHA-256 and 52,800 signed victims without a worker launch. A changed parent
was rejected before launch. The rehearsal checked the original pack bytes and
preserved its receipt.

A rehearsal ran the cutoff command on a copy of the real C390 ledger with a wrong-parent
C391 receipt, then with malformed JSON. Both cases originally blocked the cutoff report.
Two retries of each now freeze C390 and retain the invalid entry and its reason. The
recovery checks the already accepted checkpoint on disk before writing the report.
[Cutoff regression](../../tests/test_bounded_pruning.py)

A separate rehearsal copied the accepted C393 ledger and added a C394 receipt
whose numbered checkpoint had metadata and a model but lacked optimizer state.
That incomplete checkpoint originally stopped the cutoff command. The cutoff
now records the incomplete state and checks the accepted C393 checkpoint before
writing the report. Two finalizations produced identical reports and preserved
the C394 receipt. The rehearsal also exercised the official-evaluation time guard.

A copy of C392's acceptance with its registration marker removed previously
advanced the root cursor without a commit witness. The pending-acceptance
reader now recognizes the averaged plan and rejects the missing registered
policy as invalid input. The cutoff keeps the previously accepted checkpoint
and records the reason. A regression uses the registered comparison,
serialized masks and three matched holdouts. It runs two finalizations after
the cutoff for a witnessed receipt, an unwitnessed receipt and incomplete
registered receipts. It also checks that two live resumes promote a verified
candidate once with its original recorded duration.
[Acceptance regression](../../tests/test_sustained_pruning.py)

A controller replay kept the archived C315–C327 counts and timestamps. With adoption
simulated at C315, the first four cycles achieved 318 removals/hour and requested one
new comparison. With a passing comparison simulated at C320, C320–C324 achieved
982/hour and kept the quality-qualified recipe below the target pace. The whole
archived interval removed 4,012 weights at 589/hour.

**Release condition for the fix.** The old replay must reproduce the stop. The same replay with the fix must advance to one bounded comparison from C386 with the 66,000 incumbent and no false pace result. Require the targeted suites, full pytest and Ruff, then one real cut, return, optimizer update, holdout and verified restart in a disposable pilot. Four fully observed post-comparison cycles qualify the method provisionally. A second nonoverlapping four-cycle window is required to report sustained performance.

Run the controller regression through the existing test entry points. Add the paired experiment and finalization cases to the corresponding suites.

```bash
source scripts/env.sh
uv run pytest -q tests/test_sustained_pruning.py tests/test_bounded_pruning.py tests/test_pruning_week_service.py tests/test_pruning_compute.py
uv run pytest -q tests/test_gradient_audit.py tests/test_defroster_recent.py tests/test_train.py
uv run pytest -q tests
uv run ruff check .
```

## 2. Run the supervisor's two measurements

Use the accepted parent plus snapshots from one disposable 15-cut reference branch. Save the pre-cut states for cuts 1, 8 and 15 and the pre-return states 33 updates later. Share this reference across both measurements. Use a fixed manifest of examples, crops, augmentation seeds and batches. Keep parameters and relevant model buffers fixed during each comparison, restore every perturbation and check the zero-displacement control. Use FP32 gradients and accumulation. Use the current plain CE and retain the actual BF16 training path for the production comparison. Holdout is reserved for measurement and the official validation split for the final model.

**A. The weight return and the first optimizer updates.** In all 15 returns in C386 the 19,800 restored coordinates received half their saved original values. Adam's moments continued accumulating while the weights were masked. The protection counter starts at 17 and ticks at prune events, normally 64 optimizer updates apart. The current collector uses a fresh arithmetic mean (`beta=0`). [Return implementation](../../src/sparsify/pruning/defroster.py) · [Mask and protection counter](../../src/sparsify/pruning/halt.py) · [Collector](../../src/sparsify/pruning/collector.py)

- [x] From each saved state measure the CE jump from assigning the returned weight values, then isolate the first actual AdamW displacement on those same coordinates. Test amplitudes 0, ¼, ½ and 1 of each measured displacement. Compare actual ΔCE with `g·Δw` on identical inputs and losses. At updates 1, 8, 32 and 64 record gradient magnitude, Adam moments and empirical gradient variance on the sampled coordinates. Include still-masked and active cohorts. Algebra tests verify identical updates on unaffected coordinates under the same gradient. Across separate BF16 runs, measured active-coordinate updates varied by about 1.3%.
- [x] Compare the current rate with initial divisors 2 and 4 for **the applied AdamW displacement** of newly restored coordinates. With initial divisor `d` and remaining protection `r`, use the multiplier `1 / (1 + (d − 1) r / 17)`. Implement it around the actual optimizer update and keep the tensor-wide Adam step and moment updates intact. Include ¼ versus ½ restoration in the replay and zero amplitude in the offline curve. [Training loop](../../src/sparsify/train/loop.py)

**B. Reliability of the positive signed score.** On fixed C386 run one seeded pass over **all 1,271,167 training images**, excluding holdout. Save sample-weighted gradients at 158,895, 317,791, 635,583 and 1,271,167 images. Include the last partial batch. Stream each FP32 prefix to the Windows D drive after checking physical headroom. The four prefix files alone need about 4.4 GiB. Keep a single running sum on the GPU. Persist progress and the sample cursor or restart a failed partial pass from a verified boundary with the same ordering. Label partial coverage with its actual count. [Existing audit](../../scripts/gradient_audit.py) · [Earlier dense audit and its limitations](step4-gradient-audit.md)

- [x] Report sign changes versus the full gradient, between adjacent prefixes, and between disjoint halves. Report counts for all live eligible weights and for actual positive-score candidates, by layer and by score decade. Track zeros and values below the current `1e-8` floor separately. Compare the overlap of proposed cuts at equal signed budget and guard limits. Compare the live 64-update collector with a fixed-weight estimate on the same examples.
- [x] At all three pre-cut checkpoints repeat the fractional-deletion curve on a fixed training panel and an independent holdout panel. For pure removal the prediction is `−α Σ(wg)`. For the production edit include all compensated survivor displacements in `g·Δw`. Report paired per-image uncertainty and the measured numerical floor. A previous sign-consensus arm reached 81.72% top-1 despite improving sign agreement. Preserve the existing activation and curvature risk limits. [Recorded consensus experiment](../experiment-log.md)

**Choice rule.** Rank single changes using the training panels. For resolvable signals report the prediction error relative to `max(|g·Δw|, measured noise)`. Compare actual CE after the same 64 updates and with the same number of restored coordinates. Advance a variant only if it reduces measured CE damage beyond paired uncertainty on at least two checkpoints and stays within the noise band or improves on the third. A smaller displacement alone cannot satisfy that criterion. For unstable signs test a second independent training-gradient panel with the same mask and cadence, first at calibration and then at the registered middle and last slots. For a return-assignment error test ¼ restoration. For excessive new-coordinate optimizer steps test the smallest effective divisor. If several interventions pass, use the largest measured reduction in CE damage at equal signed spend, breaking ties by lower measured cost. If none qualifies, register 66,000 versus the historically viable 52,800 with the existing method. Only the subsequent matched trial can promote a change.

## 3. Qualify, sustain and finish

| Moscow window | Work and exit condition |
|---|---|
| December 8 evening–9 noon | Pin C386, replay the controller, exercise restart cases on CPU and start the frozen-gradient audit on the free 5070 Ti. Budget up to 10 GPU-hours for that audit. Save intermediate estimates and revise its ETA after the first eighth. |
| December 9–10 | Allow 4 GPU-hours for return/linearity panels, 2 for repeated or precision controls and 8 for the first matched comparisons. Initial diagnostic and qualification budget is 24 GPU-hours in total. Run the CPU repair concurrently. If a probe overruns, preserve its completed evidence and prioritize the controller and baseline comparison. |
| December 10–17 | Run the registered pair and consecutive four-cycle windows from the accepted parent. Check the first real events and restart cursor, then review the rolling four-cycle rate after every acceptance. On December 17 rehearse freeze, exports, public links and the Windows submission archive in preview. |
| December 18, 20:00–23:00 | Stop launching work that cannot finish before 20:00. Select the last model accepted by that timestamp, perform one official validation evaluation, and build and verify the report, deck, plots and teacher ZIP. The Windows keepalive reserves three hours for finalization. Keep the intermediate release available. |

**Qualification.** Start at 66,000 requested removals per cut, 15 cuts, 30% returns, positive signed budget 0.05 and existing risk cap. Compare against just one preregistered change from the same parent, with common seeds, input order and matched no-new-cut control. Require at least 98% of the registered net dose, three consecutive 250-update holdouts with top-1 ≥83.50%, mean CE ≤0.690 and every CE ≤0.700. On every matched observation require ΔCE ≤+0.005 and Δtop-1 ≥−0.50 percentage points. If both recipes pass, require at least 5% more removals per charged hour to replace the incumbent. Record borderline independent precision checks separately. The predefined production gates decide acceptance.

**Calendar policy.** Report physical net removals after returns, divided by elapsed wall time including failed arms, calibration, controls, checkpointing and downtime. Keep the cost of each shared control once. After a successful comparison, take its endpoint as the pilot anchor and collect four complete subsequent cycles. One below-target window permits one new registered comparison using the measured limiting cause. If the next full window is still slow, retire that speed claim and carry the best quality-passing recipe towards the highest feasible milestone among 3×, 5×, 10× and 20× using the slower of the two measured window rates. Keep 20× visible as the original target. Bound a failed comparison to one distinct reserve. Repeated terminal failures of the same recipe on the same parent cannot consume more GPU time. If all options fail the quality gates, close the trial with the last accepted checkpoint and the measured reason.

Use the rolling four-cycle rate for monitoring after each acceptance. A trial or
target change requires a complete window with four cycles beyond the last
qualified window. This also applies after a pace repair. Measure elapsed time
between the two accepted endpoints and compute the required deadline rate
from the current clock.

**C395 decision.** Verify the delivered dose on disk and inspect the three
deterministic averaged holdouts once the allocation trial ends. A passing
absolute window launches its matched control and can advance the cursor
only after paired verification. If the full dose finishes below the floor,
run one no-cut diagnostic from the same warm checkpoint through the same
endpoint. It uses the candidate's seed, training settings, averaging
boundary and evaluator, with a 2,450-second allowance. That comparison
measures the effect of pruning at the tight accuracy limit. A no-cut
endpoint can supply a stronger starting point if all three checks reach
83.70% and the final CE is at most 0.631. Persist the original acceptance
until a new cut passes the registered gates.

The December 10 deterministic control gave 83.42%, 83.57% and 83.48%.
The allocation candidate gave 83.37%, 83.49% and 83.42% at the same steps.
The control's last checkpoint matched all 283 stored masks. Thirteen
trainable weights moved away from exact zero, causing the verifier's
compression equality check to reject the completed control. The verifier
now compares the mask bits. The completed checkpoints were replayed on
CPU to recover the receipt. The largest paired CE increase was 0.005026.

**December 10 progressive pilot.** The active controller starts from that
same C394 warm checkpoint at step 1,062,500 and keeps a single optimizer
trajectory. It registers 15 positive cuts of 50,688 weights every 132
updates and returns 30% at offset 69. The 1,250-update fixed-mask tail
starts at +2,000 and decays LR linearly from 7.5e-6 to 1.9e-6. Both arms
use the same input order and evaluator. The final three holdout checks
are at +2,750, +3,000 and +3,250. Every 1,000 updates the worker saves a
resume checkpoint. The unchanged mask and the real sparsity are checked
separately. The existing absolute, paired and 98% dose gates apply.

Before publishing or recovering a pending acceptance, reopen the recorded
training and reference checkpoints. Verify their effective schedules,
deterministic holdout rows, paired gates, signed edits, mask counts and
the physical nonzero count in the saved weights. The pending commit witness
must also have an actual rename timestamp before the cutoff. When storage
would prevent a reserve launch, save the verified rejection and rotate
its model files. Keep the current accepted checkpoint, the original C394
anchor and any 20× milestone available.

The layer calibration uses 8,000 labelled training images and measures
the residual energy after fitting surviving inputs on sampled rows.
One 1,024-image disjoint training panel measures CE for both proposed
opening selections on the same images. The selected calibration supplies
the allocation costs for live signed cuts. Calibration has a ten-minute
limit per candidate. There is one fallback per stage. A passing control
is reused for a half-dose candidate. A failing control gets a half-LR
reference first and can qualify a single matched candidate at that LR.
The next accepted stage uses 30 cuts with one common recovery tail.
Track speed over two non-overlapping four-stage windows after the pilot.
This registration supersedes the earlier C395 recovery screens.
[Progressive controller](../../scripts/pruning_progressive.py)

The December 10 pilot collected 8,000 labelled images and scored the two
openings on a disjoint 1,024-image training panel. The ordinary activation
ranking reduced panel CE by 0.004779 and the calibrated layer costs reduced
it by 0.002188 at the same 50,688-weight dose. The ordinary allocation was
selected. Between the first cut and the last return the worker removed
760,320 weights and returned 228,090 in 18.23 minutes. It restarted from
step 1,064,511 after the acceptance verifier update. The saved model had
116,251,245 physical nonzeros, and all frozen positions were zero. The
resumed optimizer followed the planned linear learning-rate tail.

The three qualifying-step top-1 measurements after pruning were 83.33%,
83.42% and 83.49%. The matched control gave 83.64%, 83.46% and 83.59%.
The paired CE increases were 0.005727, 0.005536 and 0.005181. The verifier
read the actual endpoint weights and confirmed both 532,230 physical
removals and 532,230 additional masked positions. The primary comparison
was rejected. The half-LR reference was selected because its primary
control missed the absolute floor at +3,000. C394 remains accepted.

At 06:30 Moscow the reserve finished with 83.49%, 83.42% and 83.48% on
the three deterministic checks. The fixed-mask checkpoint passed lineage
verification. Its accuracy window rejected the reserve before any new
cut. The controller saved both attempt receipts and ended with quality
status 20. The complete pilot and reserve charged 106.36 occupied minutes
and added zero accepted removals. The latest accepted checkpoint remains
C394 at 2.53366× and 83.59% holdout top-1. The December 18 cutoff timer
remains active for 15:00 Moscow.

**December 11 continuation.** The active settings and installed timer now
use December 18 at 20:00. The saved C395 candidate and its exact primary
control provide a single additional window of 750 updates at 1.9e-6. Begin
at their committed averaging boundary and retain the AdamW state. Verify
three new deterministic holdouts at +250, +500 and +750. Run the control
only if the candidate reaches the absolute gate. The original C395
rejection and its cutoff remain part of the evidence. A passing continuation
still requires the signed-dose replay, unchanged mask positions, physical
weight count and three paired checks before it can advance the cursor.

The candidate returned 83.48%, 83.44% and 83.57% on the three new checks.
The first two missed the 83.50% floor. The late improvement could not
qualify the complete window, so the extra no-cut arm was skipped.

The next registration keeps the same 15 cut and return events, recovery
schedule, seeds and data. It halves the target to 25,344 weights per cut
for 266,115 nominal net removals. Check the deterministic reference
after the candidate clears the absolute gate and reuse its checkpoint
when the exact inputs match. Reject the pair if any required holdout fails. One
same-rate retry halves the target again. Two consecutive first-try
acceptances with at least 0.10 percentage point absolute top-1 headroom
and at most 0.0025 paired CE increase across the three checks qualify
the 30-cut stage. A reserve acceptance brings the next stage back to 15
cuts. Measure sustained accepted throughput in the complete four-stage
windows already defined in the protocol.

New stages stop at the first deterministic check that mathematically rules
out the final three-check window. In the first C395 attempt, the check at
1,065,250 was already below the floor and had to remain in the final window.
The next 500 updates and two holdouts took 357 seconds in the recorded run.
This exit retains its checkpoint and replays its holdout decision. It
adds no accepted removals and skips the no-cut arm. An in-flight registered
stage retains its original schedule.

New stages save recovery checkpoints every 1,250 updates and still save
the terminal endpoint. A 3,250-update pair avoids one periodic save per
arm. In the archived C395 pair, periodic saves took 54–58 seconds in the
moving arm and 45–48 seconds in the reference. The longer interval can
add up to 250 updates of replay after an abrupt interruption. After the
final return, successive moving checkpoints reuse the unchanged 1.18 GB
collector payload through the existing verified hard-link path.
An archived fixed-mask reference can retain its original save interval
when the parent, training schedule and holdout checks match. A replay
confirmed that the complete C395 reference can serve a stage registered
with the new save cadence without opening a new GPU process.

The December 11 half-dose arm completed all 15 cut and return events. A
CPU read of its first fixed-mask checkpoint verified 266,115 physical
removals and 2.53945× compression. Its three deterministic qualifying
checks returned 83.44%, 83.32% and 83.34% top-1, with CE of 0.631814,
0.630066 and 0.629103. The original 83.50% floor rejected the window.
The reserve targets 12,672 weights per cut at the same schedule, for
133,050 nominal net removals. The controller saved the rejection, reused
the space from its rejected checkpoint, and skipped the no-cut phase.
The reserve calibrated on 8,000 training images and cut 12,672 weights
at step 1,062,500 on the RTX 5070 Ti. C394 remains the accepted model.

The reserve completed all cuts and returns and retained 133,050 physical
removals. The qualifying checks were 83.56%, 83.47% and 83.55%. The
middle check missed the absolute floor by three images. A read-only
comparison against the existing exact control gave CE differences of
−0.000369, +0.001275 and +0.000222, all within the paired limit.
The controller rejected the absolute window and recorded a terminal
v2 decision, which triggered the fixed-mask headroom probe.

If both C395 doses miss absolute quality, run one fixed-mask headroom
probe from the verified no-cut checkpoint at step 1,065,750. Its previous
deterministic window measured 83.64%, 83.46% and 83.59% top-1. The probe
allows 750 labelled updates at constant LR 7.5e-6. A stronger training
source requires 83.70% at all three deterministic checks and at most
0.631 endpoint CE. Keep the accepted C394 cursor until a future cut
passes the ordinary quality and physical-dose checks.

A one-shot dispatcher shares the campaign's RTX 5070 Ti lock and reads
both rejection receipts before running this probe. If the checkpoint
drive falls below the fixed-mask reserve, copy the failed rank-penalty
checkpoint to local storage and verify each component before freeing its
original space. Retain the successful references and both acceptance and
rejection evidence. The dispatcher checks the complete receipts every
30 seconds. A smoke test on D: showed that its atomic receipt rename
did not wake the systemd path unit.

After both C395 absolute rejections, the dispatcher verified the six
components of the rejected rank-penalty checkpoint in a local archive
before releasing about 3.86 GiB on D:. The fixed-mask probe loaded the
verified control on the RTX 5070 Ti and logged AdamW updates at step
1,065,800 with LR 7.5e-6. Its deterministic checks returned 83.65%,
83.70% and 83.66%, so the probe missed the stricter headroom threshold.

If the completed probe misses the headroom threshold, its checkpoint
can still serve as the exact reference for one continuation of the
saved reserve. Start from its checkpoint at the same
step, hold its mask fixed and match the probe's 750 updates, constant
LR and deterministic evaluation. Recheck the original signed dose and
require all three absolute and paired holdouts. Stage a passing
checkpoint with the cutoff witness for the regular launcher to adopt.
Charge the original cycle's calibration, rejected arms, probe and
continuation in the occupied-time rate.

The reserve continuation passed at 83.56%, 83.61% and 83.60% top-1.
The maximum paired CE increase was 0.001439, and the maximum paired
top-1 drop was 0.09 percentage points. The saved model retained all
133,050 removals and had 116,650,425 live weights, or 2.53655×
compression. The launcher replayed the witnessed receipt and adopted
step 1,066,500 as C395. The full sequence delivered 81,100 removals
per occupied hour and 3,240 per calendar hour from the previous
acceptance. The projected 3× and 20× milestones required about
104,600 and 591,400 per calendar hour at that point.

C396 registered a fresh matched pair from C395 with 15 cuts at
12,672 weights per cut. Early rejection and the 1,250-update checkpoint
cadence are enabled in its frozen plan. The first signed cut applied
the full 12,672 weights at step 1,066,500 on the RTX 5070 Ti. The saved
candidate retained 133,050 fewer nonzero weights and passed the absolute
window at 83.65%, 83.79% and 83.75% top-1. The matched no-cut control
started from C395 before the campaign considered acceptance.

The three C396 paired CE gaps were +0.001876, +0.001861 and +0.000720.
The corresponding top-1 changes were −0.05, −0.10 and −0.13 percentage
points. The exact pair passed, and the launcher accepted step 1,069,750
with 116,517,375 live weights at 2.53945×. The complete cycle delivered
111,484 removals per occupied hour and 110,507 per calendar hour. The
3× milestone required about 104,600 per calendar hour at acceptance.
Two complete four-cycle windows determine the sustained pace.

The C395 sequence spent 1,226 of its 5,906 occupied seconds evaluating
the holdout. In the archived matched arms, a warm deterministic holdout
took about 51.4 seconds and the ordinary compiled holdout took about
12.8 seconds. Start deterministic evaluation at the first qualifying
observation in newly registered pairs. Keep the preceding observation
on the compiled path with the same safety thresholds and retain all
three deterministic absolute and paired witnesses. The measured timings
imply a saving of about 77 seconds per fresh passing pair. C396's frozen
schedule and the three-check fixed-mask tails keep their original cadence.

After both registered attempts have missed the absolute gate, allow one
fixed-mask continuation of the reserve if exactly one observed top-1
check missed by at most 0.10 percentage points, the CE checks stayed
within the gate, and the saved checkpoint retained the registered signed
dose. This also covers an early rejection after all scheduled returns.
Run the compressed candidate for 750 labelled updates at the reserve's
opening learning rate. Open a matched control only if all three new
deterministic candidate checks pass. Use the original learning-rate
trajectory up to the exact candidate checkpoint step, then the same
750-update fixed-mask schedule. Commit only after the new absolute and
paired windows pass and the mask and removal counts are verified. The
durable result prevents another continuation on the same rejection.

A completed primary pair can take one shorter recovery window before
the controller cuts again. The candidate must already pass absolute
quality and retain the full signed dose. The final paired check must
pass, top-1 must stay within its paired limit, and every CE gap must be
at most 0.0075. Continue both saved masks at the original floor learning
rate for 250 or 500 updates to replace the earlier CE miss. Match the
retained deterministic observations with the fresh ones and apply the
original three-check absolute, paired and net-removal gates. A passing
continuation keeps the primary dose. A failed one leaves the ordinary
reserve available and records a terminal outcome for the continuation.

The reserve can use the same paired continuation after a close early CE
miss. In the archived C387 pair at 52,800 weights per cut, the absolute
window and paired top-1 passed. The first two CE gaps were +0.005710 and
+0.005730, and the final one was +0.004728. The continuation rule would
have prescribed 500 additional updates on each saved mask. Those results
establish eligibility for a trial. The reserve continuation uses its own
checkpoint names and cutoff proof, requires about 13.34 GiB before
launching a fresh pair, and can reopen an unattended quality stop once
while its original checkpoints and eligible result are available. The
three paired and absolute checks still decide acceptance.

After one first-attempt acceptance with at least 0.10 percentage point
top-1 headroom at each check and a maximum paired CE gap of 0.0025, a
fresh 15-cut stage can compare a 12.5% higher per-cut dose. All 14 live
selection screens in C396 could fill a 15,207-weight prefix under the
signed spend limits. The next comparison from a qualifying 12,672 dose
would request 14,256 weights per cut and target 149,685 net removals
instead of 133,050. Qualify the larger mask on the usual exact absolute
and paired holdouts. If it fails, run the proven 12,672 dose at the same
schedule and reuse any completed no-cut control. Carry the rejected dose
as a ceiling so consecutive cycles cannot keep retrying it. Registered
stages keep the dose and reserve frozen at launch.

C396 qualified this increase with its first-attempt pair. The controller
reloaded after the reference saved its final checkpoint, replayed the
pair and registered C397 from the accepted C396 model with 14,256
weights per cut and a 12,672 reserve. The 1,250-update checkpoint cadence
and three deterministic qualifying checks are active in the new stage.
Calibration used 8,000 labelled training images and a disjoint 1,024-image
training screen. The first live cut removed all 14,256 weights at step
1,069,750 with a signed spend of 0.004665.

After the C397 candidate loaded C396, the kernel reported zero resident
pages for the parent's model, optimizer and mask despite more than 9 GiB
available. Its loader used the candidate-first recovery gate, which
carries no inline paired metrics. Apply the existing checkpoint cache
policy to these registered moving arms as well. Keep the three reusable
files in reclaimable cache when at least 6 GiB is available. The next
same-parent reference will measure the effect on restore time.

C397 completed all 15 signed cuts and 15 returns. The saved candidate
passed its three deterministic absolute checks at 83.69%, 83.81% and
83.95%. Its paired CE gaps against the exact C396-based no-cut reference
were +0.002722, +0.003146 and +0.001125. The controller reloaded after the
reference exited, replayed the pair and accepted 149,685 physical net
removals at 2.54271×. The complete stage delivered 133,480 removals per
calendar hour and 133,540 per occupied hour. C398 registered from this
checkpoint at 15 cuts of 14,256 with the witnessed C396 reserve of 12,672.
Its first live cut applied all 14,256 weights at step 1,073,000 with a
signed spend of 0.004886.

C398 completed the main stage's 15 cuts and returns. Its first deterministic
recovery observation measured 83.41% top-1 and 0.626643 CE at step 1,075,750.
The top-1 result missed the floor by nine images. The controller saved that
checkpoint, skipped the no-cut reference and calibrated the registered
12,672-weight reserve from C397 on 8,000 labelled training images and the
disjoint 1,024-image training screen. The reserve applied its first
12,672-weight cut at step 1,073,000 with a signed spend of 0.004792.
All 15 cuts and returns produced 133,050 provisional removals. The
deterministic recovery window passed at 83.52%, 83.56% and 83.60% top-1
with CE 0.625707, 0.626009 and 0.625008. The completed checkpoint at
step 1,076,250 triggered the matched no-cut reference from C397 at
19:08 Moscow, while C397 remained the accepted model.

The C398 reference completed all 3,250 updates and recorded 83.60%,
83.79% and 83.70% top-1 at the three matching steps. The reserve passed
all paired checks. Its top-1 gaps were −0.08, −0.23 and −0.10 percentage
points, with CE gaps of −0.000797, +0.001972 and +0.000455. The controller
reloaded after the reference checkpoint was complete and the trainer had
exited. The physical scan took 30.0 seconds using buffered reads and
verified 116,234,640 live weights. C398 accepted 133,050 net removals at
2.54562× and 83.60% top-1. The rejected opening brought the complete
cycle rate down to 82,381 removals per calendar hour. C399 registered
15 cuts of 12,672 from C398 and retained 14,256 as the measured rejected
dose ceiling.

The two C398 calibration receipts identify the same checkpoint and the
same 8,000 gradient examples and 1,024 held-out training examples. They
selected different layer allocations. The reserve spent 60.9 seconds
building and restoring the model, 78.8 collecting gradients and 21.1 on
its own selection and screen. A newly registered comparison with a
witnessed smaller dose now prepares both packs in one gradient pass.
Each dose repeats its own screen and is frozen with its own checksum.
The moving and no-cut training branches and their holdout gates keep
their existing inputs. If interrupted after saving the reserve, replay
keeps that file and finishes the opening pack. The old C398 and C399
registrations still replay under their original policies.

C398 spent 490.0 seconds on nine checkpoint writes. Newly registered
progressive stages save every 1,750 updates and at their terminal step.
A 3,250-update arm saves once mid-run, at +1,750. A 5,250-update arm
saves at +1,750 and +3,500 before its terminal checkpoint. This removes
one periodic write in the short arm and two in the wide arm. The preceding
short pair spent 61.1 and 50.6 seconds on its two +2,500 saves. Some of
that I/O returns at the moving endpoint when there is no frozen collector
to hard-link. The upper bound on replay after an abrupt interruption
rises from 1,250 to 1,750 updates. Graceful stops still save their final
consistent update, and the registered quality checks stay at the same
steps. Frozen 1,250-update plans and archival 1,000-update references
retain their own intervals.

C399 completed 15 cuts and returns for 133,050 provisional removals.
Its first exact recovery check returned 83.39% top-1 and 0.631776 CE.
The three-check window could no longer meet the 83.50% floor. The
controller saved step 1,079,000 and skipped the primary reference.
It opened the registered 6,336-weight reserve from C398. The reserve's
calibration reused the native checkpoint and spent 8.6 seconds in build
and restore. Its moving trainer restored the same source in 1.11 seconds,
removed 6,336 weights and recorded 83.58% on its initial holdout. The
registered reserve still needs its three absolute and paired checks.

A controller replay from a hypothetical 6,336-weight reserve acceptance
showed that the old growth rule could reach 30 cuts of 7,128 and then stay
at 149,700 nominal removals regardless of further quality headroom. At
104,620 accepted removals per hour that stage has about 86 minutes. Its
updates and holdouts alone project about 82 minutes at observed rates.
New 30-cut plans can increase the dose by one eighth after two consecutive
strict qualifying windows at the same width and dose. Opening a new width
or dose starts that streak over. A comparison from 7,128 tests 8,019 and
registers the accepted 7,128 dose as its same-width reserve, using one
matched reference. If that reserve passes, the next cycle keeps 30 cuts at
its accepted dose. Only a measured rejection sets the new dose ceiling.
Frozen earlier plans and their cutoff witnesses replay with the old rules.

After a measured dose rejection, a qualified growth step can test the
midpoint between the accepted dose and the rejected ceiling when the
ordinary one-eighth increase would reach or cross that ceiling. The
midpoint must add at least 5% to the accepted dose. The observed 12,672
and 14,256 bounds permit a 13,464-weight comparison with the accepted
12,672 reserve. If 13,464 is rejected, the remaining midpoint is too
small to trigger another comparison. Both arms require the same
deterministic holdouts and the same-parent reference as before.

The live C399 reload watcher initially used a C398 reference path. It
now resolves the current registered arm through the controller's naming
function and retries transient Windows reads that return `ENODATA`.
The watcher restarted while the reserve trainer retained its PID and
kept training past its complete +1,250 checkpoint.

The C399 reserve verified 66,525 physical removals at 83.72%, 83.59% and
83.49% across its three exact observations. The last missed the absolute
floor by one image. The existing near-miss route resumed the reserve
with the same fixed mask for 750 more updates at 7.5e-6. Its own
no-cut pair launches only after the new candidate window passes. The
reload watcher targets the last matched recovery checkpoint for this
route. The rescue's reference prefix can also reuse the verified native
copy of its original input under the same registered training settings.

C399's extra candidate window returned 83.45%, 83.54% and 83.44%.
It failed the unchanged absolute gate, so no paired reference ran and
the accepted cursor stayed at C398. A dedicated probe then took the same
GPU lock and restored the accepted C398 checkpoint from its verified
native copy. It trains the fixed mask for 1,250 updates at 1.9e-6. The
three deterministic checks at +750, +1,000 and +1,250 must each reach
83.70%, with endpoint CE at most 0.631, to authorize a new matched pair.
The pair starts at the last accepted 12,672-weight dose and still verifies
its physical removals, absolute metrics and matched reference. The probe
itself does not change the accepted cursor.

The handoff process waits for a passing receipt before acquiring the GPU
lock or changing settings. The three verified C399 rejections can free
13.79 GiB on D if the successor needs room. The handoff keeps byte-checked
copies on Linux and records the witnesses before moving their originals.
The accepted C398 checkpoint and the new warm source stay in place. The
status reader checks the actual probe PID during the production quality
stop.

The probe qualified at 83.78%, 83.80% and 83.73%, with endpoint CE
0.623179. After verifying the checkpoint and mask, the handoff released
13.79 GiB on D and retained the three rejected checkpoints in verified
Linux archives. The new C399 pair registered from the warm step 1,077,500,
while the accepted cursor remained C398. It uses 15 cuts of 12,672 and
the 1,750-update checkpoint interval. The first cold calibration built
and restored in 119.6 seconds. The candidate then reused the native copy
in 2.62 seconds and completed its first 12,672-weight cut at signed spend
0.004721. The new candidate and reference still require qualification.

The accepted C398 pair lost top-1 during its high-rate phase on both
masks. At +1,000 its fixed-mask reference scored 83.27%, and the moving
arm scored 83.37%. The later fixed-mask headroom probe at 1.9e-6 reached
83.73–83.80% from the accepted endpoint. The lower-rate fallback can run
after two verified absolute rejections from the starting warm source.
It restores the same warm checkpoint, uses 3.75e-6 in both arms and
keeps the existing 1.9e-6 floor, cut dose and acceptance windows. It
reuses the signed opening selection when the registered inputs match.
The fallback requires a terminal stop, room before the cutoff and no
pending acceptance. Its GPU quality and throughput remain unmeasured.

C399 finished all 15 cuts and returns with 133,050 provisional removals.
Its 4.96 GiB periodic checkpoint at +1,750 took 64.1 seconds to write.
New pairs place the last periodic save at the start of fixed-mask
recovery, at +2,000 or +4,000. The collector has finished by then, so
the terminal checkpoint can reuse its 1.10 GiB of checkpoint data via
the existing hard-link path. The short and wide arms write one and two
periodic checkpoints, respectively. The maximum replay interval after
a hard interruption rises from 1,750 to 2,000 updates. Registered
1,250- and 1,750-update plans resume on their original cadence. The
write saving awaits a live pair.

C399's primary reached 83.46% top-1 and 0.628532 CE at its first
deterministic check. The early stop was four images short of the floor.
It saved the full-dose mask and the existing controller started the
6,336-weight reserve. For a primary miss within ten images, the new
recovery route verifies the signed cuts and saved physical dose, then
tries 750 fixed-mask updates at 1.9e-6. A passing candidate triggers
the matching no-cut prefix and tail. Future pairs can try this shorter
route before the reserve. An already started reserve has priority, and
the primary remains eligible after an unsuccessful reserve. Acceptance
requires three new absolute and matched holdout measurements. GPU
quality and throughput on the primary recovery route remain unmeasured.

Each new primary continuation starts from an already recorded finite
deterministic holdout. It uses that measurement at the source, then
evaluates the three new averaged checkpoints at +250, +500 and +750.
The earlier C399 reserve continuation spent 63.2 seconds on its separate
initial evaluation. The new primary plan records the start-evaluation
setting so a resume can replay its original schedule.

New short recoveries save a terminal checkpoint on the first averaged
observation that makes the candidate's three-check window impossible.
The paired control still supplies all three observations whenever the
candidate qualifies. C399's earlier reserve continuation scored 83.45%
at its first exact observation. The early stop would have saved 500
updates and two eager holdouts, about five minutes at the measured pace.
The in-flight C399 reserve continuation follows its recorded plan.

C399 spent 75.4 calendar minutes in the rejected v2 sequence, then
22.4 minutes on the headroom probe and handoff. Its two v3 moving
attempts occupied another 58.6 minutes before the 11.3-minute
fixed-mask recovery and matched reference. Across both registrations,
four opening calibrations accounted for about 10 minutes and the
recorded checkpoint writes for about 12 minutes. At the current 3×
pace requirement, 66,525 removals allow about 38 minutes per accepted
cycle, and 133,050 allow about 75 minutes.

If the repaired C399 reserve qualifies, the next pair can revisit
the C398 dose of 12,672 weights per cut at an initial LR of 3.75e-6.
The recorded full-dose C399 miss was four images below the first exact
threshold, within the registered near-miss band. The retry requires
the previous larger dose's committed acceptance and the new
smaller-dose recovery receipt. The reserve uses the accepted 6,336
weights and 7.5e-6 trajectory. Both comparisons require their own
same-source no-cut match and all three existing holdout checks.

At 23:04 Moscow on December 11, C399 accepted 66,525 net removals at
2.54708×, 83.56% final holdout top-1 and CE 0.626438. The maximum paired
CE gap was +0.001029 and the worst top-1 drop was 0.06 percentage points.
With both rejected sequences and the recoveries included, the calendar
rate was 19,523 removals per hour. The reloaded controller registered the
larger, lower-rate C400 trial and started joint calibration from C399.
C400 completed 15 cuts and returns for 133,050 provisional removals.
It passed its three deterministic holdouts at 83.77%, 83.59% and 83.62%
top-1, with final CE 0.623754. It saved the candidate at 1,084,250 and
started the matched control.

C400 accepted at 00:08:33 Moscow on December 12. It retained 133,050
physical removals at 2.55000× and 83.62% holdout top-1. The maximum
matched CE increase was 0.002132 and the worst top-1 drop was 0.07
percentage points. The calendar interval was 3,848.39 seconds and
delivered 124,463 accepted removals per hour. The remaining rate for
3× was 106,222 per hour. C398–C400 together delivered 54,603/hour.
The positive C400 comparison activated the qualification repeat.
C401 starts at the accepted C400 checkpoint with 15 cuts of 12,672 at
3.75e-6 and the registered 6,336 reserve at 7.5e-6. Its no-cut control
uses the recorded initial holdout. C401 applied its first 12,672-weight
positive signed cut at 1,084,250 with spend 0.00485265. The new cycle
will measure whether the C400 rate repeats at the new parent.
C401 completed all 15 registered cuts and returns. Its log records
190,080 removals and 57,030 returns, for a provisional net of 133,050.
The opening-to-final cut interval was 989.2 seconds, compared with
993.5 seconds in C400. Its latest intermediate holdout at that point
was 83.60% top-1 and CE 0.626871. The final paired holdouts and the
physical verification determine acceptance.
The C401 moving arm passed its absolute deterministic window at
83.81%, 83.76% and 83.86% top-1, with final CE 0.624192. It saved the
complete candidate at step 1,087,500. The controller started the
matched no-cut arm at 00:42:20 Moscow using the C400 checkpoint.
The no-cut arm reused the exact C400 endpoint holdout. Its first
training metric arrived 74.7 seconds after initialization, compared
with 139.5 seconds in C400. The first scheduled holdout at +250
took 52.5 seconds in C401 and 12.8 in C400. By the end of that holdout
the measured difference was 23.0 seconds (205.3 versus 228.3).
C401 accepted at 01:12:29 Moscow on December 12. It retained 133,050
physical removals at 2.55293×, with 83.86% top-1 and CE 0.624192.
The maximum paired CE gap was +0.004628 and the largest top-1 loss
against the control was 0.17 percentage points. The cycle delivered
124,883 accepted removals per calendar hour across 3,835.43 seconds.
C400–C401 averaged 124,672 per hour and C398–C401 averaged 65,065 per
hour. Reaching 3× by cutoff requires about 106,100 per hour from here.
The matched CE margin reset the growth streak. C402 therefore starts
at the same 15 cuts of 12,672 and 3.75e-6 to 1.9e-6 schedule.
Its frozen 6,336-weight reserve uses 3.75e-6. The C399 reserve that
passed after a fixed-mask tail used 7.5e-6, carried by the C400 and
C401 plans. The one-time comparison repeat ended at C401. The
same-rate historical lookup then excluded the C399 receipt.
New v3 plans can carry the recovered recipe when the primary exactly
matches its registered lower-rate counterpart. A current dose or width
promotion and a more recent qualifying same-rate reserve take precedence.
The amended planner replayed the actual C402 plan without changing its
bytes. A fresh replay from C401 recovered 6,336 at 7.5e-6 from the
committed C399 receipt. Any future use of that reserve still requires
its own same-rate no-cut control and all three deterministic checks.
The controller reloaded after the C401 trainers exited and replayed the
saved pair. It verified and retired 139.7 MiB from the C400 calibration
caches before starting C402 calibration from the accepted C401 model.
C402 applied its first 12,672-weight positive signed cut at step
1,087,500 with spend 0.00464224 and logged training through step
1,087,550 under the reloaded controller.
C402 completed all 15 signed cuts and returns. Its 190,080 removals
and 57,030 returns give 133,050 provisional net removals. The cut phase
took 987.9 seconds from first to last cut, compared with 989.2 in C401
and 993.5 in C400. The +1,250 holdout slipped to 83.41% top-1 and the
+2,000 holdout returned to 83.50%, with CE 0.627958. The three strict
decision holdouts start at +2,750. The registered primary recovery
remains eligible for a measured near miss. Its projected space after
the moving checkpoint was 18.42 GiB against 17.20 GiB needed for a
fresh reference prefix and both recovery tails.
The worker saved its complete +2,000 checkpoint in 60.0 seconds and
reported training at +2,050 on the same process.
C402 allocated 32.12% of its cuts to `blocks.2`, compared with 18.60%
in C400 and 13.71% in C401 at the same gross dose. The median share
over the 14 live cuts after the opening was 32.19% in C402, 13.42%
in C400 and 13.31% in C401. C400's opening alone had a 32.46% share.
The three arms start from distinct parents. This identifies a persistent
allocation shift within C402 and leaves its effect on quality untested.
The three strict C402 checks passed at 83.64%, 83.72% and 83.52%
top-1, with final CE 0.625940. Saving the moving endpoint took 38.8
seconds and reused 564.5 MiB of unchanged mask state. The matched
control started at 01:45:55 Moscow from the accepted C401 checkpoint.
It reused that checkpoint's deterministic holdout, matched the moving
arm's seed, data, augmentation, model and optimizer settings, and
reported optimizer updates through step 1,087,600.
C402 accepted at 02:16:12 Moscow on December 12. It retained 133,050
physical removals at 2.55586× and 83.52% top-1, with CE 0.625940. The
largest paired CE increase was 0.0020004 and the greatest top-1 drop
was 0.34 percentage points. The cycle delivered 125,289 accepted
removals per calendar hour across 3,823.00 seconds. The last three
cycles averaged 124,877 per hour. The last four averaged 70,515 per
hour. Reaching 3× by cutoff requires about 105,974 per hour from here.
The final control save reused 564.5 MiB of unchanged mask state and
took 38.7 seconds. The controller reloaded after both trainers exited,
so it repeated the physical scan in 26.0 seconds before publication.
C403 starts with the same 15 cuts of 12,672 at LR 3.75e-6 from C402.
Its frozen plan binds the 6,336-weight reserve at 7.5e-6 to the C399
recovery and shares training panels during calibration. The C402
minimum top-1 was below the growth margin, so the primary dose held.
Both C403 calibration checksums matched their manifests. C403 applied
its first 12,672-weight signed cut at 1,090,750 with spend 0.00473905
and logged training at 1,090,800 on the updated controller.
C403 completed its 15 cuts and returns in the registered order. It
logged 190,080 removals and 57,030 returns, for 133,050 provisional net
removals. The first-to-last cut span was 989.5 seconds, within 5.6
seconds of C400–C402. `blocks.2` accounted for 20.17% of the cuts.
The compiled holdout dipped to 83.46% at +1,500 and recovered to 83.57%
at +2,000 (CE 0.62960, provisional compression 2.55880×). The complete
+2,000 checkpoint took 59.3 seconds to write, and the same worker logged
+2,050 and +2,100 after the save. The strict acceptance comparisons
begin at +2,750.
C403 passed the absolute deterministic holdouts at +2,750, +3,000 and
+3,250 with 83.56%, 83.69% and 83.65% top-1. The endpoint CE was
0.624395. The final save took 38.8 seconds and reused 564.5 MiB of
unchanged mask state. The matched control started at 02:49:52 Moscow
from the accepted C402 checkpoint. Its seed, augmentation, data, model
and optimizer settings match the moving arm. It logged the first 50
optimizer updates at 02:51:16. The accepted cursor remains at C402 while
the matched control runs.
The C403 control reached 83.68% top-1 and CE 0.62844 at +2,000 on
the compiled holdout. Its complete 3.86 GiB fixed-mask checkpoint took
46.2 seconds to write, and the same worker logged +2,050 and +2,100
after the save. The three strict paired checks begin at +2,750.
C403 accepted at 03:19:35 Moscow on December 12. It retained 133,050
physical removals at 2.55880×, 83.65% top-1 and CE 0.624395. The
largest paired CE increase was 0.0018234 and the worst top-1 change
was −0.16 percentage points. The cycle delivered 125,937 accepted
removals per calendar hour across 3,803.32 seconds. C400–C403 averaged
125,143 per hour. From C403, 3× by cutoff requires about 105,843 per
hour and 20× requires about 627,617 per hour. At the recent four-cycle
rate, the simple extrapolation is 3.10× by cutoff.
The final control save took 40.4 seconds and reused 564.5 MiB of mask
state. The controller used the physical scan completed during training
and reclaimed 69.9 MiB of C402 calibration cache. C404 started calibration
from the accepted C403 checkpoint with the same 15 cuts of 12,672 and
the C399 6,336-weight reserve. The first C403 strict top-1 was below
the growth margin, so the primary dose held.
C404 verified both 8,000-image calibration packs. Calibration reported
79.9 seconds for build and restore, 78.3 for gradients and 41.2 for
selection and writes. The moving arm then reused the native copy, made
its full 12,672-weight opening cut at 1,094,000 with signed spend
0.00466926, and logged optimizer updates through step 1,094,050. Its
compiled post-cut holdout was 83.61% top-1 with CE 0.625775.
C404 completed its 15 cuts and returns with the registered positive
signed budgets. It logged 190,080 removals and 57,030 returns for
133,050 provisional net removals. The cut span was 987.7 seconds,
compared with 987.9–993.5 seconds in C400–C403. `blocks.2` accounted
for 30.29% of this cycle's cuts, compared with 20.17% in C403. At
+2,000 the compiled holdout measured 83.57% top-1 and CE 0.632295.
The 4.96 GiB checkpoint took 58.7 seconds to write, and the same
worker logged +2,050 and +2,100 after the save. The strict comparison
window begins at +2,750.
C404 passed the three absolute deterministic holdouts at 83.62%,
83.64% and 83.58% top-1, with endpoint CE 0.628945. Its final
moving checkpoint took 38.4 seconds to write and reused 564.5 MiB
of mask state. The matched control started at 03:53:32 Moscow from
the accepted C403 checkpoint, with the same model, data, augmentation,
seed and optimizer settings. The prefetch pilot identified that exact
control process and the saved C404 endpoint. The control reported its
first 100 updates and 164.09 images per second by 03:55:17.
The C404 control's compiled +2,000 holdout measured 83.67% top-1 and
CE 0.630567. The complete 3.86 GiB fixed-mask checkpoint took 47.3
seconds to write. The same worker logged +2,050 and +2,100 after it.
C404 accepted at 04:23:53 Moscow on December 12. It retained 133,050
physical removals at 2.56175×, 83.58% top-1 and CE 0.628945. The worst
paired top-1 change was −0.14 percentage points and the largest paired
CE increase was 0.002512. C401–C404 averaged 125,062 accepted removals
per calendar hour. Reaching 3× by cutoff requires about 105,720 per
hour from C404.
The final control checkpoint took 40.1 seconds to write. The service
reloaded after both arms exited and the control receipt existed. The
new controller repeated the 26.3-second physical scan before acceptance
and promoted the existing verified copy at 04:23:53. The C405 calibrator
used that exact copy and initialized from the published C404 checkpoint
at 04:24:04. The new frozen plan retains 15 cuts of 12,672 and the
6,336-weight reserve.
C405's calibration reported 4.8 seconds for build and restore, 78.9
for gradients and 40.9 for selection and writes. C404's cold start
took 79.9, 78.3 and 41.2 seconds respectively. The observed build and
restore time fell by 75.1 seconds and the full calibration by 74.8.
The one-time C404 controller reload incurred the repeated physical scan
and stays in that cycle's recorded 3,858.01-second calendar duration.
C405 verified both calibration packs and applied the full positive
12,672-weight opening cut at 1,097,250 with signed spend 0.00488964.
Its compiled post-cut holdout measured 83.57% top-1 and CE 0.627910,
and the same worker logged updates through 1,097,300.
C405 completed all 15 signed cuts and returns. Its 190,080 removals
and 57,030 returns give 133,050 provisional net removals. The cut
span was 990.1 seconds and `blocks.2` accounted for 33.94% of the
cuts. The compiled holdout rose from 83.43% top-1 and CE 0.633765
at +1,750 to 83.49% and CE 0.631001 at +2,000. The 4.96 GiB
checkpoint took 59.8 seconds to write, and the same worker logged
+2,050 after the save. The strict holdouts begin at +2,750.
C405's first two strict checks were 83.53% and 83.49% top-1. The
second check missed by one of the 10,000 holdout images. The moving
arm exited at +3,000 and saved its checkpoint in 39.5 seconds. The
controller verified 133,050 physical removals and started the frozen
750-update primary recovery at LR 1.9e-6 from that checkpoint. The
first new strict holdout reached 83.54% top-1 with CE 0.628301.
The second recovery holdout reached 83.48%, so the fixed-mask attempt
saved its rejected endpoint and stopped after 500 updates. The
registered 6,336-weight reserve started from accepted C404 at 05:02:17
Moscow, applied its full opening cut with signed spend 0.00452611,
and reported a compiled 83.72% top-1 and a subsequent optimizer update.
The failed recovery output left 14.527 GiB free on D: against 14.474
GiB required to start the reserve. Retaining both rejected primary
outputs would leave about 5.70 GiB after saving the reserve pair,
below the 13.336 GiB needed for its short paired CE continuation.
The verified retirement recorded separate witnesses for the failed
recovery endpoint and original moving rejection before reclaiming
8.83 GiB. D: free space rose from 14.527 to 23.354 GiB. Both runs'
metrics, configs and decision receipts remained, as did the C404
accepted checkpoint. The same reserve worker advanced through five
cuts and returns. At the observed checkpoint sizes the reserve pair
now leaves about 14.53 GiB free, enough for a registered CE extension
if its measured quality gap qualifies.
The C405 reserve completed all 15 signed cuts and returns in 987.6
seconds from first cut to last. It logged 95,040 removals and 28,515
returns for 66,525 provisional net removals. The compiled holdout at
+1,750 measured 83.10% top-1 and CE 0.640284. At +2,000 it recovered
to 83.34% and CE 0.634076. The complete 4.96 GiB reserve checkpoint
took 60.1 seconds to write, and the same worker logged +2,050 and
+2,100 after the save. D: had 18.39 GiB free with that checkpoint
present. The strict comparison starts at +2,750.
The reserve's first strict holdout was 83.49% top-1 with CE 0.629883,
one image short of the floor. It saved the +2,750 checkpoint in 39.8
seconds. The service reloaded after the worker exited and replayed the
measured rejection from the accepted C404 cursor. The controller
verified all 66,525 removals and started the registered 750-update
fixed-mask recovery from +2,750 at LR 7.5e-6. This frozen recovery
retains its starting evaluation.
That recovery stopped after its first new strict check at 83.34%
top-1 and CE 0.629143. The controller saved the rejected 3.86 GiB
output and recorded a verification witness before retiring the output.
D: returned to 18.39 GiB free, which admitted the 18.336 GiB reanchor
preflight. The fixed-mask probe started at 05:34:23 Moscow from C404,
loaded the verified native input, and is registered for 1,250 updates
at LR 1.9e-6. The follow-up cut requires three checks at or above
83.70% top-1 and final CE at or below 0.631. The probe's initial
compiled holdout was 83.59% top-1 and CE 0.629372. The same worker
logged its first 100 optimizer updates by 05:37:10. Its three strict
measurements were 83.57%, 83.59%, and 83.59% top-1. The last check
finished at 05:47:36 with CE 0.626994. The probe missed the 83.70%
headroom threshold.

A completed failed probe can admit one paired retry from the accepted
parent. Both original moving arms and their fixed-mask recoveries must
have measured absolute rejections. The retry requires a smaller reserve
dose run at twice the rate of the accepted primary recipe. It reuses the
reserve's signed selection from the same parent and training panels,
checks the selection and manifest hashes, and applies the accepted
primary rate to the reserve dose. For C405 this means 15 cuts of 6,336
weights at `3.75e-6`, followed by the same tail down to `1.9e-6`.
The paired control uses the same source and schedule. Acceptance requires
the existing absolute and paired gates and a physical count of net
removals. The failed probe stays recorded, and its weights are excluded
from both arms of this retry. A second retry requires a new decision.

The service resumed at 05:49 Moscow after the failed probe committed its
receipt. The C405 retry loaded the accepted C404 checkpoint in 7.8 seconds
and applied the verified selection at 05:49:19. The cut removed all 6,336
weights from the positive signed pool, with spent wdw 0.004526105 and zero
negative removals. Its opening cut receipt matched the high-rate reserve
apart from the timestamp. The two trainer configs differed in the run name
and the learning-rate parameters. At 05:51:37 the retry reported +50
optimizer updates at `3.75e-6`. The opening compiled top-1 was 83.66%, six
images below the earlier reserve's opening compiled observation. Both
observations occurred before the first optimizer update. Acceptance uses
the three deterministic holdouts and the paired control.

If the low-rate pair passes, the next accepted parent admits one comparison
at the same LR and cadence. A 6,336-weight opening removes 66,525 net over
15 cuts. The C400–C404 calendar durations of 3,803–3,858 seconds would put
its pace at 62–63 thousand per hour, below the roughly 107 thousand per hour
required for 3×. Those five cycles each accepted 133,050 removals at the
12,672-weight opening. The next comparison retains 6,336 as a measured
reserve and proposes 11,088, three quarters of the gap toward the mildly
rejected opening. At the registered 98% floor it would qualify at about
106–108 thousand net per hour over the historical durations before any
control-cadence savings. A witnessed ceiling can lower the proposal.
Both doses share one gradient collection and one matched no-cut trajectory.
The recipe freezes only when the calendar budget covers the comparison and
the previous, smaller pair and mild primary miss can be verified from their
durable evidence. Both recipes keep all six strict holdout measurements and
the independent physical removal check.

The small low-rate retry completed 95,040 signed removals and 28,515
returns. Its first deterministic holdout at +2,750 gave 83.38% top-1 and
CE 0.626649. This was 12 images below the 83.50% floor. The original
full-dose arm at the same step and LR had 83.53% top-1 and CE 0.628624.
The smaller dose reduced CE while top-1 fell by 0.15 percentage points.
The controller saved the absolute rejection on December 12 at 06:14 Moscow
and retained C404. The first strict miss exceeded the ten-image near-miss
allowance used for a short fixed-mask recovery.

One allocation trial uses the same accepted C404, the already screened
12,672-weight opening, LR `3.75e-6` down to `1.9e-6` and the existing 15-cut
schedule. Stage 2 accounted for 35.0% of the original 14 live cuts versus
17.61% in C400 and 13.97% in C401. C402 accepted at 31.87%, so these
observations motivate a controlled comparison of allocations. The trial
limits stage 2 to 18% of any live cut (2,280 weights at this dose). The
first two live cuts must fill their targets under the original signed
budget and curvature cap before editing. The original opening stays
byte-identical. Additional cuts retain the same quota and dose gate.
The no-cut reference is measured after all three strict candidate checks
pass. The main controller retains the allocation limit on subsequent
cycles if the complete pair qualifies.

The allocation worker started from C404 on December 12. Its opening cut at
06:28:35 Moscow removed 12,672 weights with signed spend 0.004889642 and
matched the original cut receipt except for the timestamp. The live screens
at +132 and +264 both filled the full target. Their layer counts each put
2,280 removals in stage 2, compared with 2,347 and 3,892 at those steps in the
original arm. The new cuts reported zero negative removals and signed spends
of 0.004797253 and 0.004805893. The worker continued training after the second
live cut. Its compiled +250 holdout was 83.51% top-1 and CE 0.629606. The
deterministic decision window starts at +2,750.

The allocation worker completed all 15 cuts and returns in 1,025.7 seconds
from the opening cut. The signed ledger contains 190,080 removals and
57,030 returns, a provisional 133,050 net. All 14 live cuts respected the
18% limit, with 1,818–2,280 selected positions in stage 2 per cut. Their
combined stage 2 share was 17.59%. The +2,000 compiled holdout measured
83.48% top-1 and CE 0.632828. The complete checkpoint at step 1,099,250
was followed by further optimizer updates on the same worker.

The final allocation checkpoint at step 1,100,500 retained 133,050 physically
verified removals. Its deterministic window measured 83.50%, 83.55%, and
83.47% top-1 with CE 0.629123, 0.628939, and 0.628995. The last measurement
missed the floor by three images. C404 remains accepted. The controller now
allows one 750-update fixed-mask continuation at 1.9e-6 from this kind of
rejected endpoint. Admission requires exactly one narrow top-1 miss, all
three qualifying losses and a verified signed dose. The candidate must pass
three new deterministic holdouts before the controller trains the no-cut
reference for the original 3,250 updates and the identical 750-update tail.
The physical and paired acceptance thresholds still apply to the final endpoints.
The service resumed at 07:12 Moscow time on December 12. It repeated the
physical verification in 26.2 seconds and restored the allocation checkpoint
in 36.5 seconds. The candidate trainer recorded the first 50 updates at
1,100,550 with LR 1.9e-6. The deterministic continuation window starts at
1,100,750.

At step 1,100,750 the continuation measured 83.38% top-1 and CE 0.629576.
It saved the unchanged mask and stopped at the first infeasible holdout.
The earlier C380 dropout trial also saved all five recent top-1 results at or
above 83.50% but missed its loss gate under the different moving-mask recipe.
The new C405 comparison changes only training dropout from 0.2 to 0.1 for
the 750-update continuation, starting again from the original capped endpoint
at 1,100,500. It keeps augmentation, LR, data order and the three deterministic
holdouts. The candidate must pass before training a matched reference with
the original prefix and the same reduced-dropout tail. A narrow accuracy-only
failure at the original continuation's first check admits this comparison once.
The reduced-dropout candidate restored the step 1,100,500 capped endpoint
at 07:25 Moscow and logged 50 optimizer updates at the registered LR by
07:28. The RTX 5070 Ti performed the training. The C395 plain-CE rank
recovery endpoint at step 1,066,500 was archived and verified by SHA-256
before launch, releasing 3.86 GiB and leaving 17.29 GiB free on D:.
The first strict reduced-dropout check reached 83.44% top-1 and CE 0.628899
at step 1,100,750. This was six additional correct predictions relative to
the original continuation, six short of the floor. The candidate saved its
endpoint and stopped. The controller retained C404 and skipped the reference.

A separate fixed-mask run starts with accepted C404 at step 1,097,250.
It uses 500 updates at 7.5e-6 and then decays to 1.9e-6 at step 1,100,250.
The run averages the final 750 updates, preserves augmentation and the accepted
mask, acquires the campaign's RTX 5070 Ti lock and charges the campaign clock.
Three deterministic measurements must each reach 83.70% top-1 with final
CE at most 0.631 to qualify the endpoint as a possible parent for a new cut.
It runs as `efficient-nn-c405-headroom-rewarm.service` with a 40-minute
ceiling. The trainer loaded C404 from the verified native cache and logged
its first 50 optimizer updates at step 1,097,300 and LR 7.5e-6 at 07:35
Moscow time. The accepted cursor still advances only after a new matched cut.
The compiled checks at +500 and +1,000 recovered from 83.27% to 83.44%
top-1 as CE improved from 0.632919 to 0.629547. The decision window uses
deterministic eager holdouts at +2,500, +2,750, and +3,000.

A qualifying refresh can reopen this cycle once with the 15-cut,
12,672-weight recipe and the 18% live stage 2 limit. The controller checks
the refresh inputs, accepted mask, holdout window, and cutoff against the
saved checkpoint before using it. It collects a fresh signed opening
selection and trains the no-cut control from the same refreshed parent
after the candidate qualifies. The control reuses the measured starting
holdout and runs early checks every 500 steps. The new checkpoint still
requires three absolute and paired holdouts and the physical net dose.
The pair and its acceptance can resume without repeating an arm that has
already written its verified result.
The two rejected C395 `long_window` and `signed_floor` endpoints at step
1,065,750 were also archived on Q: after per-file SHA-256 verification. The
moves released 9.93 GiB. D: had 23.35 GiB free before the refresh checkpoint
was written, enough for the subsequent signed candidate and its reference.

The refresh returned 83.44%, 83.47%, and 83.53% top-1 at the three strict
measurements, with CE 0.629548, 0.627053, and 0.626261. It missed the
83.70% requirement. C404 remains accepted.

A CPU screen moved the surviving C405 weights 25% toward C404 and checked
the same 115,369,815 physical nonzeros. On two disjoint 96-image training
panels, both predictions had 171 correct labels out of 192. CE changed from
0.415540 to 0.413174, with paired 95% interval [-0.009187, 0.004540] for the
change. The screen does not supply evidence of an accuracy improvement.

The shorter comparison starts from accepted C404 after the completed
fixed-mask refresh confirms a narrow first strict accuracy miss with losses
within the established gate. It keeps the 12,672-weight signed dose, the
18% live stage 2 limit, the 132-update cut interval and the 69-update return
offset. It reuses the already verified opening selection from C404. Eight
cuts and their returns finish at +993. The mask is fixed from +1,000, and
the three averaged decision holdouts occur at +1,250, +1,500 and +1,750.
A qualifying candidate opens a no-cut control on the same 1,750-update
schedule. The nominal physical removal is 70,960. Acceptance requires all
existing absolute and paired gates. An accepted short cycle preserves the
eight-cut schedule for its successor. If a later eight-cut cycle exhausts
its regular attempts and qualifies for a warm retry, that retry keeps at
most eight cuts. The existing warm retry for a 30-cut stage keeps 15 cuts.
The campaign resumed at 08:02 Moscow on December 12. The opening selection
removed 12,672 positive signed positions at spend 0.004890. The next two
live selections each filled the same count with zero negative removals and
used 2,262 and 2,280 stage 2 positions under the 2,280-position limit.
The trainer recorded both 3,802-weight returns and continued training at
3.75e-6. The recorded signed removals remain provisional until acceptance.
All eight cuts and returns followed the registered schedule in 575.1 seconds.
The ledger passed the signed-budget, recent-return and layer allocation
checks. It recorded 101,376 gross removals and 30,416 returns, or 70,960 net
positions before physical checkpoint verification. Stage 2 accounted for
17.97% of the live cuts after the opening. The trainer reached the first
weight-averaging boundary at step 1,098,500 with LR 3.1333e-6.
That deterministic check returned 83.49% top-1 and CE 0.628914, one image
below the floor. The trainer saved its early checkpoint. The controller
now allows a single 750-update continuation of that verified fixed mask at
1.9e-6. A passing candidate opens the corresponding truncated no-cut
reference to step 1,098,500, followed by the same 750-update continuation.
The final endpoint is step 1,099,250. The accepted cursor still requires
three new absolute holdouts, their matched pairs and the physical dose.
The saved early endpoint verified 70,960 physical removals. During the
restart, a concurrent historical archive competed for storage access. The
physical verification and trainer restore took 87.7 and 248.7 seconds,
respectively. Archiving paused during the end of the restore and resumed
after the trainer logged the source checkpoint. Schedule future historical
archive work outside the critical restore when both can use the same host
storage bandwidth.
The continuation logged its first 50 optimizer updates at step 1,098,550
at 08:27 Moscow, with LR 1.9e-6. The rejected C395 diagnostic reference at
step 1,065,750 was verified on Q: and released 3.86 GiB. D: had 18.39 GiB
free with the continuation trainer running, enough to save the candidate
and start the matched reference if the candidate qualifies.
The first two strict continuation measurements at steps 1,098,750 and
1,099,000 reached 83.61% and 83.62% top-1, with CE 0.628073 and 0.629432.
The last check returned 83.44% and CE 0.628727 at step 1,099,250. The
controller preserved the rejected endpoint and skipped the control.
C404 remained accepted.

The narrow final miss and the 0.00136 CE range qualify one comparison with
stronger weight interpolation. Both 750-update tails keep 75% of the
previous anchor and 25% of the newly trained weights at each 250-step
boundary. The candidate starts from the same 1,098,500 endpoint, and the
no-cut prefix uses the original schedule to reach its matching start.
The LR, mask, training recipe, and three absolute and paired checks remain
the same. The controller checks the previous endpoint and freezes the
changed fraction in the new plan. It opens the matched reference only
after the candidate clears all three absolute measurements.

The campaign restarted at 08:41 Moscow. The candidate restored the
1,098,500 endpoint in 45.1 seconds and logged its first optimizer updates
at 08:43. The first strict check returned 83.54% top-1 and CE 0.628810 at
1,098,750. The rejected C395 signed-floor comparison's intermediate
checkpoint at step 1,065,250 was archived to Q: with per-file SHA-256
verification after the new trainer began updating. This released 4.96 GiB
and left 19.49 GiB free on D: before the next checkpoint.
Stronger averaging gave 83.50% at 1,099,000 and 83.49% at 1,099,250.
The last result missed by one image even as CE reached 0.627738. The
controller saved the endpoint, rejected it, and skipped the control.

The next comparison starts a new signed selection from the existing
1,098,500 fixed-mask probe of C404. The probe preserved C404's mask and
measured 83.57%, 83.59% and 83.59% with maximum CE 0.626994. It missed
the 83.70% criterion for the earlier refresh protocol. For this compact
comparison the controller requires three results at or above 83.55%,
an endpoint with at least the accepted parent's top-1, and all three
CEs within the accepted parent's CE. The new moving arm keeps eight
cuts of 12,672 weights and the 18% live stage 2 limit. It collects a
fresh opening selection from the probe, and a passing candidate opens
a no-cut control from the same probe. C404 remains the accepted parent
until the three absolute and paired checks and physical dose pass.

The live calibration completed the 8,000-image gradient pass in 78.8
seconds. On the disjoint 1,024-image training screen, ordinary allocation
increased CE by 0.001832 and calibrated allocation increased it by 0.006186.
The calibrator selected the ordinary opening. The trainer applied it at
1,098,500 with 12,672 positive signed cuts, zero negative cuts, and spend
0.0046312. The first three cuts and returns followed the registered
132-update cadence and 69-update offset. The ledger contains 26,610 net
positions after these returns. The first intermediate training holdout
at +250 was 83.42% top-1 with CE 0.630508.
The low-dropout branch's rejected endpoint at step 1,100,750 was archived
to Q: after each file passed SHA-256 verification. Its rejection receipt
stays with cycle 405. Moving the old checkpoint released 3.86 GiB and
left 19.42 GiB free on D: for the pending comparison and the next launch.
The warm candidate continued training during the copy, with steady 50-step
intervals around 163 images/s.

The warm candidate completed eight cuts and returns in 574.4 seconds.
The live cuts assigned 15,703 of 88,704 positions to stage 2, or 17.70%.
At the first strict check at 1,099,750 the candidate reached 83.48%
top-1 and CE 0.630495. Its warm source had 83.59% top-1 and CE 0.626994.
The controller rejected the candidate and skipped the control.

One matched retry keeps the original fixed-mask probe's rate at 1.9e-6
for the entire compact schedule. Both arms use that rate. The moving
arm reuses the verified initial positive-wdw selection from that exact
source and collects fresh gradients for subsequent cuts. This holds the
opening dose, allocation, and all decision gates fixed while checking
the effect of raising the learning rate at the start. The verifier
requires the prior early rejection, a CE increase of at least 0.002
against the warm source, and the signed and physical dose of that arm.
The earlier allocation-tail endpoint at 1,100,750 was also archived on
Q: with per-file SHA-256 verification. Its rejection receipt stays on
D:. The move left 18.32 GiB free before the low-rate retry.

The low-rate trainer applied the same opening selection of 12,672
positive weights at spend 0.0046312. Its compiled holdout at +250 was
83.45% top-1 and CE 0.628012, compared with 83.42% and CE 0.630508 in
the preceding same-source run at that update. The strict acceptance
window starts at +1,250.
The low-rate arm completed all eight cuts and returns. Its first strict
result at +1,250 was 83.46% top-1 and CE 0.629655. The preceding
higher-rate run measured 83.48% and CE 0.630495 at the same endpoint.
Both fell short of the top-1 floor and C404 stayed accepted.

The low-rate comparison now runs one fixed-mask control to the rejected
arm's first strict endpoint. The control restores the same warm source,
uses the same 1.9e-6 rate and optimization schedule, and checks inputs
and masks before recording a paired result. It stops at +1,250. The
receipt records the candidate-minus-control top-1 and CE gaps.
Publication still requires three matched measurements and a
quality-qualified candidate.
The low-rate candidate's saved checkpoint verified 70,960 physical
removals before the fixed-mask controller launched at 09:37.
The control's first optimizer updates ran at 1.9e-6 from step 1,098,500.
While it trained, the two legacy 52,800-dose C395 checkpoints moved to Q:
after SHA-256 verification. The archive retains their shared collector
hard link and checkpoint pointer. The move released 8.83 GiB, leaving
22.18 GiB free on D: before the control checkpoint.
The saved control reached 83.61% top-1 and CE 0.626325 at step 1,099,750.
At the same update the moving arm was 0.15 percentage points lower in
top-1 and 0.003329 higher in CE. The control preserved the C404 mask.

The next comparison starts from this saved control and schedules four
positive signed cuts of 25,344 weights, with 30% returns. It targets
70,964 net positions, essentially the same dose as eight smaller cuts.
The last return is at +465, and the mask is fixed from +500. Both arms
stay at LR 1.9e-6 and use strict checks at +750, +1,000 and +1,250.
The controller collects a fresh opening pack from the new source.
The shorter schedule removes 500 optimizer updates per arm while
retaining the three strict measurements and signed and physical checks.
A fixed-mask arm may save once at its final strict check even when that
step falls between two early 500-update checks. Periodic saves before
the end retain their evaluation alignment.

The four-cut calibration collected 8,000 training images and selected
all 25,344 opening positions with positive wdw. On the disjoint
1,024-image training screen, ordinary allocation changed CE by
−0.005376 and calibrated allocation by −0.001403, so the calibrator
selected ordinary allocation. The worker applied it at step 1,099,750
with signed spend 0.0059852 and zero negative cuts.
The four full cuts and returns finished in 330.8 seconds and recorded
70,964 net positions. The compared eight-cut run took 574.4 seconds
for 70,960 net positions. The live stage 2 share was 17.996% over the
three post-opening cuts. The compiled holdout at +500 reached 83.52%
top-1 and CE 0.625691.
The first strict measurement reached 83.51% and CE 0.626051. The
second returned 83.43% and CE 0.624570 at step 1,100,750. The
controller recorded a seven-image near miss and saved the fixed mask.
One continuation starts from that checkpoint and uses 750 updates
at 1.9e-6 to collect a fresh three-measurement window. A qualifying
candidate opens a no-cut prefix to the same step, followed by the
same 750 updates. The continuation retains the 70,964-position dose
and requires the same absolute and paired gates.
New successor cycles cap the checkpoint interval at their actual
duration. Four- and eight-cut cycles can therefore retain their
qualified geometry and terminal save on the next launch.
The continuation verified the 70,964 physical removals at its source.
Its three strict checks reached 83.58%, 83.52% and 83.66%, with CE
0.625818, 0.624690 and 0.625067. The candidate qualified for the
no-cut prefix and matching recovery tail. The accepted cursor still
requires verification of the full pair.
The controller saved the passing candidate at step 1,101,500 and
started the no-cut prefix at 10:26:59 Moscow. Its worker restored the
registered step 1,099,750 source. Its two deterministic holdouts at
1,100,500 and 1,100,750 returned 83.71% and 83.64% top-1 with CE
0.62533 and 0.62540. The final paired comparison uses three subsequent
observations at 1,101,000, 1,101,250 and 1,101,500.
An isolated C406 registration rehearsal used the saved C405 candidate
as a hypothetical accepted parent. Two registrations resolved to four
cuts of 25,344 at 1.9e-6 from step 1,101,500, a terminal save at +1,250,
and matching control observations at +750, +1,000 and +1,250. The
publication regression also checks the four-cut recovery endpoint,
its source witness, and rejection of a cutoff earlier than acceptance.
The recorded 14,256 ceiling came from a rejected increase of the
15-cut schedule. An accepted compact stage above that count now
retires the inherited ceiling for future dose increases. A recovered
stage still repeats its accepted dose. With a subsequent qualifying
three-check window, four cuts of 25,344 can advance to 28,512 with
25,344 reserved in the same comparison. A measured rejection at
28,512 preserves that ceiling and allows a later bounded trial at
26,928 when the quality rule permits growth again. The controller
continues to replay existing registrations and acceptance receipts.
The compact paired control now starts background physical-dose verification
at +300 updates and can start the verified checkpoint copy at +550 after the
scan finishes. The copy stops 200 updates before the first registered save.
For the four-cut schedule the old copy window extended across the terminal
checkpoint write at +1,250. The copy still requires host memory and Windows
drive headroom, and acceptance waits for the same verified physical counts.

C405 was committed at 10:49:33 Moscow on December 12. All three matched
points passed. The candidate-minus-control top-1 gaps were −0.05, −0.22
and +0.10 percentage points, with CE gaps +0.001369, +0.000798 and
−0.000066. The final candidate achieved 83.66% top-1 and 0.62507 CE at
2.563325x, with 70,964 net removals and 115,431,901 surviving weights.
The full recovery cost produced 11,040 accepted removals per calendar
hour for C405. C406 registered the four cuts of 25,344 at constant 1.9e-6
from the accepted recovery endpoint and opened calibration. Rotation
after publication returned about 66 GiB of checkpoint space on D:.

The C406 calibration restored its source in 40.5 seconds and the
moving trainer restored it in 29.7 seconds. A read-only check on that
source's 1.18 GB model file found no retained pages on the D: mount.
Buffered reads took 4.51 and 4.55 seconds. Mapped reads took 5.88 and
5.75 seconds. The Debian virtual disk is hosted on C:, where available
space falls below the required reserve for a new verified native copy.

C406's moving opening holdout took 60.96 seconds, followed by 12.81
and 12.82 seconds at +250 and +500. Future direct repeats of a qualified
compact recipe can omit this post-cut diagnostic. The plan binds the
omission to the accepted source holdout and full moving recipe. Dose
changes, derived arms and older registered plans retain their opening
evaluation. The +250 and +500 safety checks and three strict holdouts
still run. Part of the opening latency can move to the first compiled
periodic evaluation. Measure the effect over the complete cycle.

C406 completed four cuts and four returns in 325.9 seconds. Its three
strict top-1 checks were 83.51%, 83.57% and 83.35%, with CE between
0.62671 and 0.62751. The controller rejected the candidate on the last
top-1 check. A controlled service reload at 11:07 Moscow used the
completed step 1,102,750 checkpoint and started after its GPU worker
exited. The new controller verified 70,964 physical removals and proceeded
to the 12,672-weight reserve from C405. The accepted checkpoint remains
the C405 pair.

For new direct compact plans the opening calibration now prepares the
registered reserve from the same 8,000-image gradient pass. Each dose
still has its own selection and training-screen result. A reserve that
already has its frozen pack reopens it directly. C406 retained its frozen
plan and spent 148.7 seconds on a separate reserve pass, including
127.7 seconds of setup, restore and gradient collection. Measure the
per-cycle cost of preparing both packs during routine acceptances.

A new constant-rate compact reanchor can open one matched reserve
comparison when its same-mask probe passes the registered absolute
top-1 floor on all three observations and ends at CE at most 0.631.
The probe still requires two measured moving-arm rejections and the
terminal evidence from any eligible near-miss recoveries. For context,
C405's completed no-cut tail measured 83.63%, 83.74% and 83.56%, with
terminal CE about 0.62513. That window cleared the campaign's absolute
floor. Wider probes use the 83.70% headroom threshold. A resumed probe
uses the threshold in its frozen plan. Publication requires the standard
absolute, matched and physical-dose gates for the fresh cut.

A future direct compact pair can register one midpoint trial after an
ordinary half-dose reserve passes. The previous full dose must have a
physical-dose receipt and exactly one absolute top-1 miss at most 0.15
percentage points below the floor, with CE varying by at most 0.003.
The paired reserve must pass with CE gaps at most 0.0025. The accepted
receipt binds both decisions. A 25,344 rejection and a 12,672 acceptance
would register 19,008 and retain 12,672 as the in-cycle reserve. Midpoint
eligibility is limited to direct paired reserve acceptances. C406's
reserve reached 83.55% and then 83.47%. Its verified endpoint retained
35,480 physical removals and opened the registered 750-update fixed-mask
recovery at constant 1.9e-6 from step 1,102,500.

C406 was committed at 11:58 Moscow on December 12. The recovery
candidate's top-1 values were 83.56%, 83.55% and 83.51%. All three
matched points passed with top-1 gaps of −0.01, −0.10 and −0.01 percentage
points. The endpoint achieved 2.564113x with 115,396,421 surviving
weights and CE 0.625319. Its 35,480 accepted removals took 68.5 calendar
minutes, or 31,098 removals per hour.

The service reloaded after the final control worker exited and its
checkpoint was durable. The controller used both saved tails and
published the C406 acceptance witness. Replaying the original absolute
rejection repeated a 27.5-second scan of the saved 25,344-dose candidate.
That path now shares the existing identity-bound physical-dose receipt
used by near-miss recovery. Changed model, mask or metric files require
a fresh scan. C407 opened one calibration process with the registered
12,672-weight primary and 6,336-weight reserve as two outputs.

New direct compact cycles with constant LR register up to 500 extra
fixed-mask updates in the same process. The candidate can qualify at
the original endpoint or at either subsequent 250-update boundary.
The no-cut control ends at that same recorded step under the same
optimizer schedule. The last three deterministic holdouts, signed
cuts and physical removals define acceptance. A rejection at the
extended horizon counts as the completed recovery attempt for that
dose. Existing plans replay their registered endpoints.

The split C406 reserve spent 57.8 seconds saving its intermediate
checkpoint, 42.2 seconds restoring it, and about 57 seconds of extra
startup before steady training. Replaying its recorded observations
through the new gate is consistent with continuing after the +1,000
miss and qualifying at +1,750. The original larger dose still reaches
a terminal rejection at +1,250 in that replay. These are control-flow
checks on saved observations. The first live continuous comparison
will measure the trajectory and calendar cost.

A direct four-cut cycle with continuous recovery can qualify for a wider
successor when all three top-1 measurements meet 83.50%, at least two
reach 83.55%, and the matched top-1 and CE gaps stay within 0.15 percentage
points of loss and +0.0025 CE at every check. Two consecutive qualifying
primary acceptances register eight cuts at the most recently accepted
per-cut dose. The wider trial keeps the four-cut schedule as its reserve
and reuses its opening calibration for that reserve. Each arm has its
own matched control window. A measured rejection of the wider trial
records a cut-count ceiling if the four-cut reserve is accepted.

C407's opening 12,672-dose arm measured 83.46% at its first strict check.
The separate recovery reached 83.52% and 83.49%. The second result fell
one image short of the floor on the 10,000-image holdout. The controller
rejected that arm and opened the registered reserve from C406. The
reserve's first cut removed 6,336 positive-wdw weights using the second
pack from the original calibration pass.

The reserve completed four cuts and returns for 17,740 logged removals.
Its first strict holdout scored 83.37% with 0.624079 CE. The service
reloaded after the rejected checkpoint was saved at step 1,104,000.
The new controller replayed both rejections and launched a 1,250-update
fixed-mask probe from C406 at 1.9e-6. Its compact probe requires all three
strict top-1 results at or above 83.50% and terminal CE at most 0.631.

A newly registered compact pair on a passing constant-rate probe now
uses the continuous recovery window. The verifier ties the accepted
checkpoint, the matched controls and pre-cutoff receipts to the actual
selected endpoint. Existing retry plans use their recorded timing.

At +750 updates, the C407 fixed-mask probe scored 83.35% and 0.623097 CE.
The 12,672- and 6,336-dose arms from the same source scored 83.46% and
83.37% at that step. They use matching seed, data, model, augmentation,
constant effective LR and recovery-average boundary. This comparison
uses one strict observation; cycle acceptance requires a full pair.

After one early miss within 0.20 percentage points of the floor, a
constant-rate compact probe can supply one new paired trial if its last
two strict scores reach 83.50% and 83.55%, and every CE stays at or below
0.631. The probe's original outcome remains recorded. The next pruning
candidate and no-cut control must satisfy the full acceptance checks,
including the signed dose and physical mask.

The constant-rate C407 probe finished at 83.35%, 83.36% and 83.48% on
its three strict checks. A single alternate-rate probe from the same
accepted parent holds LR at 3.8e-6 for 500 updates and decays to 1.9e-6
over the next 750. It uses the same fixed mask, seed, data, augmentation,
and holdout schedule. The full probe gate and the single early-miss rule
can each qualify the endpoint for one continuous compact candidate and
its matched control. The controller reconstructs
the learning-rate schedule, mask lineage and all three deterministic
measurements from the checkpoint and logs before using the probe.
An alternate-rate probe can also provide the pair's source when both
early checks miss by at most two images each, each improves by at least
ten images over the corresponding constant-rate check, and the final
check reaches 83.55% with all three CEs at most 0.631.

C407's alternate-rate probe measured 83.48%, 83.49% and 83.47%. Its
first two checks improved by 0.13 percentage points over the constant-rate
probe. Both fixed-mask probes finished below the absolute floor. At the
first strict check the original 12,672-dose candidate remained above the
constant-rate probe in top-1 and within +0.0025 CE. That evidence admits
one same-parent trial using its verified opening calibration and the
continuous compact schedule. Before publishing, the controller verifies
both rejected probes, the opening selection digest, the final physical
nonzero count and the three matched strict holdout checks. The C407
retrial applied its first 12,672 positive-wdw cuts at step 1,103,250.

A compact comparison can freeze a separate training seed for its candidate
and no-cut arm. Changing the seed changes sample order and training
augmentation while preserving the holdout panel, dose and optimizer recipe.
The saved training configurations and the control receipt key bind the
seed through resume and acceptance.
When a same-seed continuous retrial still misses the floor on all three
strict checks by at most 0.20 percentage points each, the controller can
open one fresh comparison with the next seed and the verified original
calibration. A qualifying seeded pair carries that seed into subsequent
cycles. C407's seed-0 retrial ended at 83.41%, 83.40% and 83.38%. The
seed-1 retrial applied its opening cut at the same accepted C406 step.

The rejected C395 42,240-dose checkpoints at 1,062,000 and 1,062,250
moved to Q: after SHA-256 verification. The copy preserves their
shared collector and latest-checkpoint pointer. It released 8.83 GiB
and left 22.11 GiB free on D: before the candidate's final save.

Reopening the four-cut comparison took two physical scans of unchanged
rejected candidates, at 28.0 and 26.0 seconds. A completed scan of a
rejected endpoint now records its counts under the affected run. Reuse
requires the same frozen comparison, source live count and identities
of the model, both masks and cut ledger. The controller checks identities
again after reading a receipt or completing a scan. Publication checks
the new candidate's physical nonzero count and paired holdouts.
On the rejected 70,960-weight C405 run, the physical verification returned
the mask and nonzero reductions in 37.31 seconds. A separate process
reopened the same checkpoint and returned both counts in 0.021 seconds
from the matching receipt. The regression changes the cut ledger in
place with the original size and modification time and requires a
fresh verification.

The controller can reuse an exact mask comparison within one process.
The key includes the device, inode, size, modification time and change
time of both files. A read whose files change during comparison fails.
The cached value is a Boolean equality result. On the files from
accepted C404 and its earlier fixed-mask probe, the previous reader
took 29.90 seconds for its first comparison and 2.23 seconds to repeat
it. In a separate process with the updated reader, the first comparison
took 3.37 seconds and the repeated comparison took 0.005 seconds.
The regression rewrites a mask in place with the original size and
modification time and verifies discovery of the changed bits.

The verified C404 parent cache contained all three expected files and
matched their original identities. Windows C: had 7.39 GiB free, below
the 7.86 GiB required to cache a different fixed-mask checkpoint with its
existing reserve. The cache keeps the current verified copy until the
replacement is copied, checked, published, and rechecked against its
source. An abandoned temporary copy can still be cleaned before the space
check. Tests exercise insufficient space, a copy error, and a changed
source with a usable incumbent cache.

A Windows D: probe confirmed that a cross-run hard link changes the source
mask's `ctime` on creation and removal. This would invalidate an earlier
physical-dose receipt and the same-parent branch cache. A synchronized copy
from the native cache took 9.3–11.2 seconds for the mask file, compared with
6.2–7.7 seconds for CPU serialization in the same probe. Checkpoint writes
retain the existing path. The progressive dose check now counts stored
nonzeros and validates the dose using one candidate mask read. On the
rejected C405 small-dose checkpoint, both implementations reproduced exactly
66,525 removals from the saved model and mask. The two warmed, interleaved
passes took 9.38–9.53 seconds with one read and 10.87–11.36 seconds with the
previous check. First-pass timings varied with the storage cache. Paired
holdouts and the physical weight requirements use their existing gates.

Two completed C395 diagnostic endpoints were archived on Q: with per-file
SHA-256 witnesses and their configurations and metric logs. The verified
archives released 7.72 GiB from D: before the allocation trial. The local
archive receipts identify the moved checkpoints. D: had 17.29 GiB free
against the 14.474 GiB needed for a fresh moving candidate and its reference.
Before launching the allocation continuation, the rejected C395 `stage2_curvature`
endpoint at step 1,065,750 was also moved to Q: after a per-file SHA-256
comparison. This released another 4.96 GiB and left 17.29 GiB free on D:.

A local C404 preview rehearsal rebuilt the eight-page report and ten-slide
PDF and PPTX, and checked all 27 archive entries. The author and repository
link render on the first report page and final slide. The preview uses the
accepted C404 measurements and the December 18 20:00 Moscow cutoff.

A second local preview exercised the accepted compact recovery receipt
from C405. The report has eight pages and the PDF deck has ten slides.
The ZIP passed its CRC check for all 27 entries. The archive and rendered
files agree on 115,431,901 surviving weights and 83.66% holdout top-1.
The first report page and last slide render the author and repository
link. The data window starts at C384 and ends at accepted C405, with
6,507,494 net removals over that interval.

New v3/v4 reserve recoveries can reuse the verified deterministic
holdout at their starting checkpoint, as primary recoveries already do.
Frozen earlier launches retain their initial evaluation behavior. A
terminal reserve recovery that fails its paired decision can release
only its verified tail outputs and any private shortened reference
prefix after recording the full replay digest. Standard and shared
references, original moving checkpoints, accepted checkpoints, and
the measured receipts remain available.
The next measurable I/O opportunity is the ~80-second cold build and
restore on acceptance-to-calibration handoff. The moving endpoint is
already immutable during matched control. A speculative second native
bundle must preserve the incumbent bundle, keep the 4 GiB Windows
reserve and use a separate lock so a stopped copy cannot block the
normal trainer. Promotion should require the exact published checkpoint
and its cutoff witness.
The controller now supports a CPU-only prefetch during the matched
control once physical verification finishes. It starts before +1,450
and ends by the observation at +1,800, ahead of the checkpoint write.
The speculative bundle uses its own lock. After the publication witness,
the controller can move the verified bundle into the ordinary cache
without recopying it. Busy locks, missing space and changed file
identities leave the normal restore path available. The C404 controller
process started before this change. The pilot staged its endpoint and
measured control throughput before the service handoff.
The C404 pilot completed the 3.86 GiB verified copy in 44.8 seconds
after +1,050 control updates and after the 15.1-second physical scan.
The same fixed-mask trainer measured a median of 163.12 images/s in
three preceding steady intervals, 163.02 in both fully overlapping
intervals, and 163.21 in three subsequent intervals. The ordinary
C403 cache and separate C404 copy both matched their source identities.
Windows C: retained 6.93 GiB free with both present. C404 acceptance
then authorized the promotion. The ordinary cache retained the same
04:03:47 verification manifest and the speculative directory was empty.

C400 used 190 occupied seconds before the moving arm, 1,852 seconds
from moving-arm launch to control launch and 1,805 seconds from control
launch through acceptance. The control and final verification took 47%
of the cycle. The two arms spent 322 seconds on their six deterministic
holdouts. During a 40-second C401 sample, seven readings on the RTX
5070 Ti showed 96–99% SM utilization and one showed 13%. These timings
prioritize shortening the paired path while retaining its decision
evidence. The sample gives no evidence of a sustained loader stall.
The recorded C399–C403 fixed arms supplied 47 early compiled holdouts,
including the C399 prefix and tail. The lowest top-1 was 83.32% and the
highest CE was 0.63384. None crossed the early training guards of 82%
or 0.72. Early holdouts took about 168–170 seconds in C401 and C402.
Five fewer early checks could save about 64 seconds per cycle, with
the first evaluation's warm-up still required. Evaluation and weight
averaging share the registered 250-update cadence. Any change would
need its own registered early-control schedule and unchanged strict
decision checkpoints. The current controls retain their cadence.
The five completed routine C400–C404 controls supplied 50 early
holdouts with worst top-1 83.40% and worst CE 0.631045. None reached
the 82% or 0.72 early safety limits. The new frozen policy applies to
direct 15-cut controls that can reuse their exact accepted deterministic
starting holdout. It evaluates compiled holdout at +500, +1,000,
+1,500, +2,000 and +2,500. The first compiled warm-up moves to +500.
This keeps a holdout at the periodic save and bounds early check spacing
at 500 updates. Averaging remains on the 250-step grid and all three
strict decision checks stay at +2,750, +3,000 and +3,250. Earlier frozen
plans and truncated near-miss prefixes keep their 250-step cadence.
The measured C400–C404 timings project a saving of about 64 seconds per
control once first-evaluation warm-up is included. This is a replay
estimate pending the first live run of the new schedule. A normal CPU
trainer comparison matched the strict logits and metrics, final model
and optimizer tensors, scheduler state and averaging events exactly.

C400's two fixed-control checkpoint writes took 47.8 and 43.9 seconds.
Each checkpoint includes about 564.5 MiB of masks and defrost protection
counters. A later save can now share those bytes with an earlier save
in the same run when the tensors are unchanged. This applies to fixed
controls and bounded recovery after collection ends. The load format
is unchanged, and the previous checkpoint can be rotated after the
link is created. A failed link falls back to serializing the tensors.
An isolated NTFS test on D: saved through the normal checkpoint writer,
rotated the previous generation and restored the exact mask and counters.
In production, the C401 control saved its +2,000 checkpoint in 47.8
seconds and its endpoint in 38.6 seconds. The endpoint reused 564.5 MiB
of mask state and kept the intermediate file's inode after rotation.

While the C401 control trained, a low-priority CPU check independently
confirmed all 133,050 physical removals. The complete dose verification
took 37.5 seconds and peaked at 2.16 GiB RSS. The two 50-step training
intervals overlapping the check ran at 163.10 and 163.12 images per
second. The preceding steady intervals ran at about 163.2 images per
second. Candidate-first v3 and v4 can now run that verification during
control steps +750 to +1,499 when at least 9 GiB of host memory is
available. A failed, unfinished or stale result falls back to the full
serial check. Publication still requires the matched deterministic
holdouts and the control's fixed-mask lineage.
The C402 controller launched the verifier automatically after +750
control updates. The physical scan took 27.0 seconds and the verifier
exited successfully. The GPU trainer continued on the same process.
The two observations around the scan were 162.88 and 162.95 images per
second, compared with a 163.02 median in the preceding three steady
observations. The matched decision still has to recheck the verifier's
file identities before using its result. C402's first scheduled control
holdout arrived 206.3 seconds after initialization, compared with
205.3 in C401 and 228.3 in C400.
During the C403 matched control, the verifier launched between +850
and +900 control updates and exited with status zero. The buffered
physical scan of the moving endpoint reported 16.3 seconds. The
50-update training interval overlapping the scan ran at 163.09
images per second, compared with a 163.15 median in the three prior
steady intervals. The matched decision still needs to confirm reuse.

A short paired CE extension writes one fixed checkpoint per arm. The
opening extension now checks 13.336 GiB, which covers one saved candidate
tail and the control writer's full headroom. It previously required 19.724
GiB. C402 is projected to have about 14.6 GiB after its original control
save, enough for the extension if the measured CE miss qualifies. A terminal failed
extension releases only its own checkpoints after recording the result
against the frozen plan. This keeps the original pair available for
replay and returns space for the registered reserve. The comparison
still requires the existing 250- or 500-update eligibility and the same
deterministic quality checks.

C399 and C400 each wrote about 140 MiB of binary calibration caches.
With 23.2 GiB free on D: and about 14.5 GiB needed for a fresh moving
arm and its control, this growth could block the campaign in about 69
hours at the C400 cadence. The controller now verifies the previous
cycle's accepted receipt and binary checksums before retiring its
superseded packs. The JSON receipts, the latest accepted cycle's packs
and the active cycle's packs are retained.
During C401, a temporary storage-only service applied this policy
without reloading the active worker. It reclaimed 139.7 MiB from C399,
and the checksums of both C399 JSON receipts stayed identical. C401's
training and cut steps continued. The service follows the existing
controller process until it is replaced or the campaign reaches cutoff.
During the C403 matched control, the rotated C400 and C401 stage
directories and their branch logs occupied 380 and 372 KiB respectively.
Another 150 routine cycles at that retention rate would leave under
60 MiB of these records. D: had 18.46 GiB free with both the accepted
and active checkpoints present. The native branch cache keeps one
3.86 GiB input bundle on C: and falls back to the original D: checkpoint
when copying would exceed its Windows free-space limit.

Of the twelve moving arms with a recorded 1,024-image training screen
and a completed absolute decision in C395–C400, ten had a negative
first-cut CE change on the screen. Six of those ten missed absolute
holdout quality. The screen selects the opening reconstruction pack.
The deterministic holdout still determines whether the arm qualifies.
At the same 190,080 gross removals, C398, C399 v3 and C400 allocated
23.6%, 31.8% and 18.6% of their cuts to `blocks.2`, respectively.
The three arms started from different checkpoints. C400 also used a
lower learning rate.

The 60 actual return events in C400–C403 give an estimate of the
weights gained by reducing the 30% return. A 25% prefix would retain
142,560 weights per cycle at the same gross cut count, 7.15% more than
the observed 133,050. It retained 93.36% of the measured first-order
signed benefit at the median event and 92.72% at the worst. The 20%
prefix retained 84.59% at the median and 83.24% at the worst. A single
C403 event supplied 45.68% of the benefit pooled over all 60 events.
Using the logged per-event prefixes at a 98% benefit floor would gain
an average of only 951 weights per cycle. These are training-gradient
measurements on the 30% trajectory. The current recipe keeps 30% returns
pending a same-parent quality comparison at a smaller fraction.

At +850 control updates on C400, the median training interval reached
167.9 images/s. The same measurement in C396–C398 ranged from 167.6
to 168.1 images/s. Their time from +850 updates to acceptance puts a
direct C400 pass near 00:10 Moscow, about 121,000 removals per calendar
hour. Reaching 3× requires about 107,000 accepted removals per hour.
The no-cut arm committed its complete +2,000 checkpoint at 23:55:53
Moscow and continued beyond +2,150 at the same pace.

A dose increase can pass the acceptance gates and lose the headroom
needed to repeat that dose. C397 passed at 14,256 per cut with a maximum
matched CE increase of 0.003146. Repeating that dose cost C398 about
30 minutes before its 12,672 reserve started and passed from the same
parent. A follow-up planner replay on the real C397 receipt now keeps
its accepted model and starts the next cycle at the previously qualified
12,672. If C400 passes its direct lower-rate pair, the next cycle repeats
its 12,672 dose and retains the registered 6,336 reserve at its proven
rate. The follow-up binds the exact accepted comparison and inherits
the existing absolute, paired and signed-dose checks.

The no-cut arms in C396–C398 spent 62–66 seconds on their initial
compiled holdout, including setup. New controls that use the accepted
checkpoint reuse its finite deterministic holdout at that exact step.
The plan records the measurement digest. Launch and replay verify it
before using the same recovery schedule and all three
deterministic decision measurements. The moving arm retains its
post-cut startup evaluation. The frozen C400 configuration is unchanged.
The end-to-end startup saving remains unmeasured on the GPU.

After two measured absolute rejections in an ordinary v3 or v4 cycle,
the controller can check headroom once from the last accepted mask.
It preserves both original moving decisions and completes eligible
near-miss recovery first. The fixed-mask probe runs 1,250 steps at the
recovery floor and needs three exact top-1 scores of at least 83.70%
and final CE of at most 0.631. A qualifying probe supplies the source
for one new 15-cut pair at the accepted dose or the rejected reserve
dose, whichever is smaller. Acceptance still requires the regular
signed-dose, physical removal, and deterministic paired checks. The
rejected work and probe stay in the original calendar and compute
denominators. An eligible tail waiting for disk space remains a
resource retry. GPU qualification of this fallback is pending.

Both C399 v3 doses reached the same first exact check on the same LR
schedule. Their fixed-mask recovery controls share that completed
prefix. Recovery preflight now credits the existing checkpoint and its
saved average. Replay still verifies its lineage, mask, schedule and
exact holdout before using it. If the reserve pair rejects, the local
handoff can archive its verified tails to free space while keeping the
shared prefix and both original moving endpoints. Review of the C399
reload also exposed a redundant rotation when the reserve already had
a frozen recovery and a measured moving decision. Future replays keep
the primary endpoint across that boundary.

The C398 preview uses the accepted 116,234,640 live weights and 83.60%
holdout top-1. The report and slides mark the run as ongoing. The Windows
Desktop draft contains the eight-page report, ten slides in PDF and
PowerPoint, ten plots, twelve source CSVs and the teacher message. All
27 archive entries passed verification. Official ImageNet validation
is reserved for the registered cutoff.

At the 20:00 Moscow cutoff on December 18, the installed service stops
training, evaluates the last accepted checkpoint on official ImageNet
validation and builds the verified final ZIP on the Windows desktop.
The timer also runs after the user manager starts. The service's cutoff
guard applies before any training stop or official evaluation. A restart
after the deadline reuses a saved official result when its cutoff and
model SHA-256 match. The local final build checks the same identity and
reopens the ZIP at its Desktop destination after placing it there.
GitHub publication requires the manual `--publish` command. The report,
slides and message include the course repository link.

After C398 loaded C397, the WSL client still reported zero resident
pages for the reusable checkpoint files. A separate read of a 2 MiB
slice of the mask left zero resident bytes after ordinary I/O. It
reported 2,211,840 resident bytes while the slice was mapped and zero
again after closing the mapping. The client page cache has therefore
shown no reuse on this drive. The C398 reference took 69.79 seconds to
restore C397. The C397 reference took 66.15 seconds to restore C396.

A CPU-only probe read the full C397 model, optimizer, mask and scheduler
from D: in 71.61 seconds. Copying their exact bytes to the Linux filesystem
and verifying the copies with SHA-256 took 27.18 seconds. Deserializing
the cold Linux copies took 7.55 seconds. A new progressive branch can
reuse verified Linux copies of the three large components while its
registered input path remains the original checkpoint. The controller
still verifies the original candidate and control snapshots. The timing
probe was CPU-only. In C399 the first CUDA calibration staged and loaded
the C398 checkpoint in 65.3 seconds including model construction. C398's
reserve took 60.9 seconds for that phase. The C399 moving arm reused the
verified copy and restored the checkpoint in 2.20 seconds, down from
33.69 seconds for the C398 reserve. Its first live signed cut removed
12,672 weights at step 1,076,250 with signed spend 0.004661. The C399
fixed-mask reference has yet to measure restore time from the same copy.

The C397 reference finished about 98 seconds before acceptance. A separate
CPU scan of the accepted model and its mask did not finish within 60 seconds
with mapped reads. Ordinary reads checked the same 116,367,690 nonzero
weights and every frozen position in 12.9 seconds at a peak RSS of 2.16 GiB.
Both probes ran at low CPU and disk priority while C398 trained. Physical
verification now uses ordinary reads when at least 6 GiB is available and
the two files fit within 2 GiB. Larger inputs and tight memory use mapped
reads. A separate exact comparison of the C397 mask with C398's fixed
intermediate mask took 9.68 seconds with mapped reads and 9.34 seconds
with buffered reads. The mask-only check retained mapped reads.

The first expansion from 15 to 30 cuts now registers the preceding
15-cut geometry at the full accepted dose as its reserve. At 14,256
weights per cut, it yields 149,685 nominal removals in 3,250 updates per
arm. The previous 30-cut half-dose reserve required 5,250 updates per
arm for 149,700. A rejected wide candidate that skips its control can
save 4,000 fallback updates across the two arms. If the wide control is
already complete, the short reserve requires its own reference because
the decay and averaging boundaries differ.

The shorter reserve and wider opening share their first calibration pack
when the parent and signed dose match. The pack measures one cut. The
number of later moving cuts does not enter its reconstruction or its
independent training screen. The reserve still validates the pack and
starts its own fine-tuning trajectory from the accepted checkpoint.
Frozen plans with separate packs keep their original inputs.

Routine 15-cut cycles also look for a smaller dose that passed on the
same accepted lineage and learning-rate schedule. The controller checks
the prior acceptance receipt and cutoff witness before recording its
cycle in the new plan. In the 14,256-weight stage this retains the
12,672 dose from C396, with 133,050 nominal removals instead of 74,850
for a half dose. Both doses use the same no-cut reference and must pass
fresh absolute and paired gates. An operational interruption without
measured quality or signed-dose evidence leaves the dose ceiling
untouched.

Reserve about 18.34 GiB before opening a fresh wide stage so its archived
reference can coexist with the short pair after rotating a rejected
candidate. If disk space or deadline time is too short, freeze the next
stage at 15 cuts and reconsider width after it passes. Record a width
ceiling when measured evidence rejects the expansion and the short
reserve passes. A timeout without a usable result leaves the ceiling
untouched. Previously registered stages keep their original fallback.

After a qualifying headroom probe, register a fresh pair from its
verified checkpoint while retaining the accepted C394 model and both
earlier registrations. Use the same signed criterion and quality gates
for 25,344 weights per cut with one half-dose reserve. Recheck the
headroom witness on resume and before recovering a pending first
acceptance. The new stage rotates only its own checkpoint families.

The moving phase reserves disk space for its fresh matched reference
before calibration. The current C395 reserve already has the exact
archived reference. Its complete moving checkpoint carries about 4.96 GiB
of reusable space, so a resume needs about 7.04 GiB free instead of 12.
A fresh moving and reference pair needs about 14.47 GiB. Additional
space for the headroom continuation can come from byte-verified archives
of the failed half-LR control and the failed original C395 candidate.

**Unattended evidence.** Persist active parent, actual child PID, phase, last advancing metric or checkpoint, rejected reason, net/hour and next action. Check a stalled phase against twice its recent same-phase duration with a 15-minute minimum and a 30-minute cold-compile allowance. Verify the child, GPU and checkpoint writer before a graceful retry. A resource retry must preserve its cursor. A quality stop must preserve its evidence. Rehearse the freeze with a candidate accepted before 20:00 and an in-flight one after it. Align `run_until`, the metered deadline, the timer, the service's epoch guard and the publisher's deadline check. Preserve the original calendar start in the final report. Keep the final test and the development holdout labelled separately in the report. [Cutoff service](../../scripts/systemd/efficient-nn-defense-cutoff.service) · [Publisher](../../scripts/update_defense_materials.py)

**Outputs for the supervisor.** Export the accepted accuracy versus compression curve with its dense and C386 references, the calendar net/hour curve with the required rate, predicted versus measured CE for each cut and return amplitude, and gradient sign changes versus sample count. Include the number of cases, uncertainty, training images and GPU minutes per diagnostic. Keep the underlying CSV with the plotted values. Update the report PDF, slides PDF/PPTX and message in the Windows desktop ZIP. Use Закиров Тимур on the report and slides, with the public repository link near the start of the report and on the closing slide. Open the public files and check the ZIP contents against the verified exports. [Current submission files and formats](../../submission/README.md)

## Research choices

- **Nittala et al., 2026, AC/DC on a Budget.** On ResNet-50/ImageNet the authors studied 95% sparsity using a 100-epoch schedule. Reintroduced parameters could receive large gradients, and zero initialization plus limited rewiring was competitive. This motivates measuring the initial displacement and including a zero-return control. Their theoretical FLOP results do not set a rate for this GPU campaign. [Primary paper and experiment](https://arxiv.org/html/2610.27758v1)
- **LAGA, Neural Networks, 2026.** The authors used pruning-status-dependent learning-rate adjustments and temporal sensitivity smoothing on vision transformers. Test their local-rate principle as an isolated update multiplier. Its direction and size on MobileNetV5 are empirical questions. [Primary publication](https://doi.org/10.1016/j.neunet.2026.108799)
- **REFLOW, Saikumar and Varghese, December 7 revision.** The authors measured activation variance across the depth of one-shot pruned vision models, including MobileNet. Their repair recalibrates stored BatchNorm statistics or fits LayerNorm affine parameters. On this RMSNorm model, first measure depth-wise variance on frozen, step-matched checkpoints with the original normalization. A convincing repeated drop would motivate a separately qualified repair. [Primary preprint, §§ IV–VI](https://arxiv.org/html/2502.15790v2)
- **RigL, ICML 2020, and SNOWS, ICLR 2025.** RigL studied gradient-driven regrowth on ImageNet, including MobileNets. SNOWS showed that errors in deeper nonlinear representations can guide repair of a fixed mask. Use layerwise diagnostics and the existing compensated edit as a comparison when signed predictions fail. Keep the project's signed criterion, label-only fine-tuning, augmentation and exclusions for RMSNorm, LayerScale and biases. [RigL](https://proceedings.mlr.press/v119/evci20a.html) · [SNOWS](https://arxiv.org/abs/2411.18376)
- **SparseOpt, Adnan et al., 2026.** The BatchNorm analysis predicts larger gradients at lower active fan-in. The authors report faster sparse-training convergence on ResNet and test using the original gradients for mask exploration. For MobileNetV5, measure how gradient and AdamW update sizes vary with fan-in before testing a density-dependent optimizer correction. [Primary preprint, §§ 3–5](https://arxiv.org/html/2605.27541v1)
- **Zhan, Hu and He, 2026.** Layerwise sparsity allocation changed how much accuracy the authors could recover with the same repair at high sparsity. Their comparison used magnitude masks and label-free repair on ResNets and DenseNet. The C395 experiment tests the same allocation question at its current density under signed selection and labelled fine-tuning. [Primary preprint](https://arxiv.org/abs/2605.21972)

## Execution record

December 9, 04:32. The C386 rollback is pinned at `week_moving_production/december18_c386/rollback` on
the Windows D drive. The CPU replay of the archived results now advances to a C387 comparison with no
four-cycle pace result. The ordinary bounded entry point also prepared fixture arms at 66,000 and 52,800
from the real C386 settings with activation-residual calibration enabled in both. The active campaign
cursor is C386. The legacy hold is still stored in `cycle_387` pending the production registration.

The gradient audit has saved the first two exact prefixes. Comparing the first eighth with the first
quarter changed the signed direction above the floor on 21,207,224 of 119,020,861 eligible coordinates
(17.82%). Comparing disjoint eighths changed 40,546,158 of 119,105,785 (34.04%). These preliminary
comparisons use the same fixed C386 weights. The full-pass and actual victim-selection measurements
remain pending. Files are in `/mnt/d/efficient-nn-runs/december_defense_20261209/gradient_c386`.

The audit saved the 635,583-image prefix at 05:01 Moscow. All three saved prefixes had
283 FP32 tensors covering 295,889,472 coordinates, with their registered sample counts.
The first quarter and half differed in sign at 20,053,939 of 118,957,874 eligible coordinates
above the floor (16.86%). The disjoint quarters differed at 34,380,582 of 119,021,404
(28.89%). These calculations use the same fixed weights and the same eligible positions.

At 06:04 Moscow the audit completed the 1,271,167-image pass in 7,664 seconds. The final
receipt and its 283 FP32 tensors passed the inventory check. The reference trainer started
on the released GPU at 06:04 from the pinned C386.
Its opening cut removed 66,000 weights. The first return restored 19,800 at step 1,031,783.
For the actual opening victims above the floor in both estimates, opposite signs versus the
full pass were 17,743 of 63,913 after the first eighth (27.76%), 14,612 of 63,739 after the first
quarter (22.92%) and 10,398 of 63,865 after half (16.28%).
The reference saved a graceful stop at step 1,032,006 immediately after a cut. Its
checkpoint retained all 66,000 pending victims. The new trainer loaded that
checkpoint at 06:15, performed the expected return of 19,800 weights at step
1,032,039 and advanced to step 1,032,050.
At 06:31 the reference finished at step 1,032,750 with all 15 cuts and 15 returns
once each. Its final holdout result was 83.16% top-1 at 0.64936 CE after 1,000 updates.
The accepted production parent remains C386. The return ablation started at 06:31.
All 12 return trials finished by 06:47 (about 15.6 minutes). With divisor 2, the mean
first applied update on 739 sampled returned coordinates was 50.7% of the reference
at the opening return. Every train-panel CE interval for the three alternatives
included zero across the three return checkpoints. The registered comparison therefore uses
66,000 and 52,800 requested removals per cut with the same return policy.
The frozen reconstruction comparison filled all 66,000 positions at each sample size.
The first eighth, quarter and half shared 13,726, 18,433 and 27,071 positions with
the full-gradient cut (20.80%, 27.93% and 41.02%). Across disjoint halves, 27.47% of
resolved opening victims had opposite signs. The event-linearity stage started at 06:49.
It finished in 35.0 minutes with 96 measurements on panels of 1,000 images.
Repeating the forward calculation and undoing the perturbations reproduced the
unperturbed losses exactly. On the same 64 training batches, the fixed and moving
estimates disagreed in sign on 25.25% and 25.26% of resolved weights at the middle
and final cut. The C387 registration was saved at 07:26 with a single 42,240 reserve
and a December 18, 15:00 Moscow cutoff.
The first production trainer on the RTX 5070 Ti removed 66,000 weights at
step 1,031,750, returned 19,800 at step 1,031,783 and advanced to the next cut.
The startup service saved its observation at 07:32.
The 66,000 arm completed its 693,000-mask reduction and passed absolute quality
at step 1,034,000. Against the common control, its three CE gaps were +0.00688,
+0.00672 and +0.00454. The first two exceeded the paired limit. The controller
recorded a completed rejection and started the 52,800 arm at 08:10.
The 52,800 arm passed the same absolute gate at 1,034,000 after removing
554,400 mask positions. The three paired CE gaps were +0.00571, +0.00573 and
+0.00473. The controller saved that rejection and started the reserve at 08:34.
Both completed cut schedules stopped at the first absolute three-point pass,
with a passing final paired observation and two earlier CE misses. The
registered controller can now use one fixed-mask continuation of 250 or 500
updates to replace the earlier observations. A candidate is eligible only when
the last paired result passed, all previous CE gaps were at most +0.0075 and
top-1 was within its paired limit. The saved cut and first matched control form
the input to the continuation. Acceptance requires the original mask, the same
minimum net dose and a passing window against the extended control. An already
started reserve finishes first.

The C387 reserve stopped at step 1,034,750 after recording 83.16% and 83.34%
top-1 in its last two observations. The new controller resumed at 09:02 and
trained the saved 693,000-removal mask through step 1,034,500. Its last three
top-1 results were 83.66%, 83.61% and 83.47%. The last result missed the
absolute floor by three of 10,000 images. Its CE was 0.63303 and the saved
compression was 2.46577×. C386 remained the accepted model at that point.

When a saved continuation misses the absolute window at exactly one top-1
observation within five images of the floor, the scheduler may run one rolling
recovery from that saved checkpoint. It first measures the matching no-cut
reference to a fixed ceiling. The recovery gate reads that reference during
training and accepts the first three consecutive observations that meet both
the absolute and paired gates. The rolling phase gives the borderline
observation time to leave the window and can stop once the remaining checks
cannot pass. For C387 the first possible endpoint is step 1,035,250 and the
ceiling is 1,035,500. The shared no-cut reference resumed on the RTX 5070 Ti at
09:13. The controller checks the reference against the accepted parent mask
and the recovery against the saved cut mask.
The paired control finished through step 1,035,500. In the rolling recovery,
the candidate preserved 2.46577×. At steps 1,034,750 and 1,035,000, its CE gaps
were +0.00485 and +0.00384 and its top-1 exceeded the no-cut control by 0.18
and 0.13 percentage points. The candidate itself scored 83.47% and 83.45%.
The absolute threshold made the remaining window infeasible.

Test early weight averaging as a distinct registered recipe from C386. The
C383 66,000-weight trial using this treatment and the early learning-rate
schedule passed its paired and absolute gates at 1,750 updates. For C387,
start averaging at update 1,000 after the final scheduled return. Record the
weights and holdout every 250 updates through the first qualifying window or
the 2,250-update ceiling. Use a matched no-cut reference with the same
averaging boundary. Retain the completed ordinary, fixed-tail and rolling
receipts. If the averaged recipe passes, use that schedule for the next
four-cycle qualification window and derive throughput from accepted calendar
time. [Measured C383 comparison](../experiment-log.md)

C387 early averaging repeated 15 full cuts and returns. Its first eligible
endpoint reached 83.50% top-1 and CE 0.63416. The reference reached 83.58%
and CE 0.62693 at the same step. The +0.00723 CE gap made the remaining
window infeasible. A midpoint of the two already recovered 66,000-arm
checkpoints at steps 1,034,000 and 1,035,000 preserved the mask and measured
83.61% top-1 with CE 0.63011 on the 10,000-image holdout. Under the same
evaluator, the earlier endpoint measured 83.68% and 0.63560, and the later
endpoint measured 83.43% and 0.63404. This is a fixed-mask diagnostic. The
registered comparison forms the same midpoint on the no-cut trajectory,
keeps each later checkpoint's optimizer and checks both trajectories in one
paired recovery window. Replaying the no-cut segment to step 1,035,000
recorded 83.51% and CE 0.63151, compared with 83.32% and CE 0.63054 at that
step in the longer run. The midpoint comparison uses the actual replayed
checkpoint. A pass starts the next cycle with averaging delayed until
recovery from the initial cuts.

C387 passed at step 1,035,500. Its three top-1 measurements were 83.66%,
83.73% and 83.74%, with CE of 0.62922, 0.62812 and 0.62850. The matched CE
gaps were +0.00175, +0.00387 and +0.00436. The last checkpoint had
119,998,995 nonzero weights, or 2.46577× compression, and retained 693,000
net removals. The controller preserved the selected recovery's evidence
when committing the campaign cursor at 11:03. Cycle 387 accumulated
204,751 accepted removals per occupied hour across its different attempts.
The longer calendar interval includes the historical hold. At acceptance
the required rate to reach 20× was 478,329 removals per hour. C387 is the
anchor for measuring the four complete cycles after the recovery change.

C388 started automatically from the accepted C387 checkpoint at step 1,035,500.
Its no-cut reference applied late averaging from step 1,037,750 and reached
1,039,000 in 1,714 occupied seconds. The trainer calibrated on the new parent,
removed 66,000 weights at step 1,035,500, returned 19,800 at 1,035,533 and
removed the next 66,000 at 1,035,564. The C388 physical cuts are provisional
until the complete paired recovery window qualifies. The C387 rehearsal build
verified the six-page report, nine-slide PDF and editable deck. The interim
desktop ZIP contains those documents, the figures, source data and the draft
message. The timed cutoff job prepares the separately named final archive.

C388's incumbent completed the full dose. Its averaged checks at steps
1,038,250 and 1,038,500 reached 83.77% and 83.67% top-1 with CE gaps of
+0.0049993 and +0.006154. The latter was in every remaining window through
step 1,039,000, so the trainer saved the endpoint and the controller moved
to the single registered reserve. New late-averaging plans can train to
4,000 updates with a matching reference and a saved checkpoint before the
first eligible window. A near miss in the first eligible window can age out
inside the original candidate. A frozen comparison retains its original
ceiling and paths on restart. When a single-arm averaged pilot advances with
its paired reserve, the new dose starts its own qualification window under the
qualified recovery schedule. The calendar review retains completed cycles
across reserve promotions.

C388's reserve passed at step 1,038,500 with 443,520 accepted removals,
2.47491× compression, 83.74% top-1 and CE 0.62138. The three matched CE gaps
were +0.00213, −0.00095 and +0.00089. The cycle achieved 305,245 accepted
removals per calendar hour including its incumbent trial. The required rate
to reach 20× was 479,480/hour. The service reloaded at the accepted boundary.
The C389 planning check selected one 42,240-weight incumbent with C388 as
its pace anchor. C389 preserved its already opened 3,500-update control ceiling.
When a registered reserve becomes the incumbent, use the closest remaining
registered dose for its single fallback. From 42,240, that selects 52,800.
For newly opened registered arms, the trainer receives the same 98% floor used
at acceptance. Its existing mask-count guard stops an arm once the remaining
scheduled cuts cannot meet that floor. A resumed arm keeps its frozen inputs.

C389's no-cut reference completed its 3,500 updates at 1,042,000 and scored
83.80% top-1 with CE 0.61809. The service reloaded at the completed reference
checkpoint, and the frozen C389 plan recorded the 42,240 incumbent and 52,800
fallback. The first calibration failed because the accepted C388 config
carried a delayed averaging anchor into a fresh gradient collector. The
calibration setup now clears inherited recovery settings together. Branch
training still uses the recovery schedule in the registered plan. The automatic
retry reused the complete C389 control and the original accepted C388 weights.
Calibration completed at 13:04. The first cut applied 42,240 removals at
1,038,500, restored 12,672 weights at 1,038,533 and logged training at 1,038,550.
These are physical changes in the trial. Cycle acceptance still requires its
matched three-point recovery window.

C389 passed from the first registered arm at step 1,042,000 and was accepted
at 13:35. Its last three top-1 measurements were 83.58%, 83.76% and 83.79%.
Their paired CE gaps were +0.00369, +0.00226 and +0.00248. The endpoint kept
119,111,955 nonzero weights for 2.48413× compression after 443,520 accepted
removals. The whole cycle achieved 412,853 removals per calendar hour,
including the failed calibration and automatic retry. The required rate to
reach 20× was 479,809/hour. The 42,240-weight recipe has completed the first
of its four pilot cycles from C388. C390 opened its new 4,000-step paired
reference from the accepted C389 checkpoint.

A replay of the saved 42,240-weight arms used the production absolute and
paired gates. C388's first eligible match was at +3,000 updates, 216 seconds
before the end of its full reference. C389 needed +3,500 updates. Its control
took 1,708 seconds, its accepted branch 1,807 seconds and its calibration
131 seconds. The 20× pace allowed 3,328 seconds for the whole cycle. Faster
control coverage or a larger passing dose is needed to close this gap. Any
successor must pass the same absolute and paired gates.

The registered parent's SHA-256 pass now leaves the model, optimizer and halt
pages available to the calibration and training restores when the existing
memory check permits it. The digest still covers every required file. A
96 MiB optimizer sample from the C390 control took 1.49 and 0.45 seconds
on the first reads after eviction and 0.45 seconds on both immediate rereads.
All sampled hashes agreed. Measure the effect on a complete cycle.

C390's 42,240-weight arm completed all 15 cuts and returns. The paired gate
rejected it at +3,500 updates. Its five averaged CE gaps ranged from
+0.01943 to +0.02595, and the final top-1 was 83.41%. The controller released
that arm and started the frozen 52,800-weight reserve from C389.

Between relative updates +1,000 and +2,750, the first arm logged 11 of 36
gradient norms above 2,048 and a peak of 121,111,096. Its full run reached
683,808,896 at +2,850. C390's same-parent no-cut
control peaked at 530.63 across all 80 logged norms. The accepted 42,240 arms
in C388 and C389 peaked below 17 over the matched +1,000 to +2,750 interval.
The saved C390 optimizer at +2,750 puts 94.2% of the sum of AdamW second
moments in the 64 coordinates of `conv_stem.conv.bias`. Their sum was
1.5931e15, compared with 57.83 at the accepted parent and 137.90 at the end
of the same-parent no-cut control. [Moment audit](../../runs/december_defense_20261209/c390_warm_moment_audit.json)

If the frozen comparison is exhausted, test one same-parent 42,240-weight
arm with a post-collection optimizer clip of 1,024 and a no-cut trajectory
with the same cap, seeds, batch order and recovery schedule. The cap is above
the observed no-cut peak. Keep signed collection in FP32 and verify the
physical dose and the existing paired and absolute gates. The C340 clipping
comparison failed to reproduce its original spike, so it leaves the C390
treatment unqualified.

`scripts/pruning_outlier_recovery.py --root <campaign>` registers this one
trial under the campaign's GPU lock. It requires the terminal paired
rejection and both original arms on disk. It archives the original cycle,
keeps the accepted parent and calendar deadline, and reuses the original
first-cut pack. The regular launcher runs and verifies the capped pair. If
the pair passes, its endpoint supplies a new pilot anchor for the same cap.

C390's 52,800-weight reserve passed at +3,000 updates. It removed 554,400
weights after 15 cuts and 15 returns, leaving 118,557,555 nonzero weights
(2.49575×). The three averaged paired CE gaps were +0.00020, +0.00119 and
+0.00148. The endpoint scored 83.56% top-1 and 0.62719 CE. The reserve's
largest logged gradient norm was 24.09. The controller saved and witnessed
step 1,045,000 before promoting it. Including the rejected first arm, C390
took 96.1 calendar minutes and removed 346,079 weights per hour. The 20×
target needed 480,802 per hour at acceptance.

The paired control, reserve calibration and passing reserve accounted for
1,946, 130 and 1,667 charged seconds respectively. Together they consumed
3,744 seconds. At the C390 target rate, a 554,400-weight cycle can spend
4,151 calendar seconds. With the observed timings, a successful first
attempt would leave 407 seconds for other cycle costs.

The paired reserve acceptance kept the clipping trial dormant. C391 opened
the 4,000-update paired control from C390 and logged training through step
1,045,150. The new pilot window starts at C390 for the 52,800-weight dose.
The C390 preview was rendered and the 23-entry Windows archive was checked
against the local copy. It includes the report, slides, teacher draft and
the recovery comparison with its paired metrics and sampled gradients.

C391's control saved step 1,049,000 after 1,932.60 charged seconds. An
isolated replay used those weights and seven averaged holdouts. It recovered
twice from the saved checkpoint and twice from the saved control receipt.
Each replay preserved the holdouts and charge with no trainer launch.

The service reloaded the checkpoint-cache change after the C391 control receipt
was complete. The C390 cursor and the C391 control receipt had identical contents
across the reload. The new controller went directly to calibration for the
52,800-weight arm. Build and restore took 16.3 seconds in C391's calibration
compared with 46.2 seconds in C390's reserve calibration. The moving trainer
loaded its parent in 16.84 seconds compared with 30.08 seconds in C390's reserve.
These observations used consecutive accepted parents. Measure the effect on
the calendar rate over complete cycles.

C391 applied its first 52,800-weight cut at 1,045,000 and returned 15,840
weights at 1,045,033. It recorded the next training metric at 1,045,050.
It then completed all 15 cuts and returns, leaving 554,400 provisional net
removals. The 14 timed moving cuts used 84.1 seconds in total.

C391's first arm reached 83.53% and 83.50% on two consecutive averaged
holdouts. It reached 83.36% at +3,500, the first point in its last possible
three-sample window, and received the infeasible-window stop. Its five
averaged CE gaps ranged from +0.00191 to +0.00363. The largest logged norm
after the returns was 52.10. The binding gate for this arm was absolute top-1.

The registered C391 reserve used 42,240 weights per cut and the same completed
control. Its separate calibration spent 56.3 seconds building and restoring,
78.9 collecting gradients and 1.5 writing the selection. It applied its first
cut at 1,045,000 and returned 12,672 weights at 1,045,033. For a registered
averaged cycle with one opening arm and a distinct reserve dose, the controller
now prepares both packs in the opening calibration. Each pack keeps its own
signed dose and checksum. The controller-entry regression exercises the reserve
after a rejection and after interruption immediately following calibration.
Both cases used a single calibration launch.

Replaying the C388–C390 decisions with the paired reference available only
through each evaluated step reproduced the recorded results. The latest
decision across both arms was at +3,000 in C388 and +3,500 in C390. Their
references spent a further 216 seconds training in each cycle. C389 used its
whole reference. This measures the opportunity for extending a reference on
demand while retaining the registered ceiling and all quality gates.

The first C391 selection touched 52,027 of 1,037,474 row blocks across its
edited rows. A single-thread CPU replay packed active rows within each shared
Gram block on three sampled layers with synthetic projection gradients. It
preserved the fitted weights and projection direction bit for bit and took
4.4–6.2 times less time on those layers. The CUDA comparison must check the
actual fitted weights and signed compensation before admitting this change to
a registered trial.

The calendar review previously restarted after a successful reserve changed the dose.
It now retains completed cycles across that change while starting the new dose's
qualification at its own endpoint. On the real C387–C390 history with a hypothetical
C391 reserve acceptance at 16:50, the planner now reviews the whole 326,399/hour
window against 482,426/hour required and registers one 42,240 versus 47,520 comparison.
The regression also tests fast windows with mixed doses and the next nonoverlapping
window after a pace comparison finishes on its reserve.

C391's reserve passed at step 1,048,250. Its final averaged holdouts were
83.51%, 83.52% and 83.67% top-1, with paired CE gaps of +0.00089, +0.00193
and +0.00041. The witnessed acceptance retained 118,114,035 nonzero weights
for 2.50512× compression and 443,520 net removals. The two arms, control and
checkpointing took 98.6 calendar minutes for 269,895 removals/hour.

After the acceptances following C387, the real four-cycle window measured
1,884,960 removals in 5.77 hours, or 326,540/hour against 482,420/hour required.
The planner selected a single 42,240 versus 47,520 pace comparison on the
accepted C391 parent. The service reloaded after verifying the C391 commit
witness and before the next worker started. The new service loaded step
1,048,250 and opened the shared C392 reference with the same quality gates.
The worker recorded its first training metric at step 1,048,300. The paired
comparison plan is written after the reference finishes.
The C391 preview was rebuilt from the acceptance receipt. Its Windows archive
contains the verified report, both slide formats and the paired recovery plot
with the underlying holdout values.

The two mandatory doses in a registered averaged comparison now use one
training-gradient pass. The second pack keeps its own target and checksum and
records which calibration produced it. Both arm rates include the measured
setup charge. The campaign meter measures the actual elapsed work once.
The controller regression reopens the compute ledger after interruption with
both packs saved and after interruption with only the second pack saved.
The selection test reproduced the second pack's edits, Gram matrix and
signed statistics from a separate calibration on identical inputs.

C392 saved its common control at step 1,052,250 in 1,935.94 charged seconds.
The service reloaded at 17:22 Moscow with the accepted C391 and control
receipt intact. Its persisted plan measured 326,540 removals/hour over the
four completed cycles against 483,684/hour required at the new start.
The production calibration prepared both 42,240 and 47,520 positions from one
8,000-image pass. Build and restore took 16.2 seconds, gradient collection
78.7 seconds and both selections and writes 2.8 seconds. Both files passed
checksum and dose verification. The second pack identifies the opening
calibration and resolves to its 101.54-second setup charge. The first trainer
applied the saved 42,240-weight selection at step 1,048,250, returned 12,672
weights at step 1,048,283 and recorded training at step 1,048,300.

After the C392 reference reload, the controller read 5.35 GB before it
opened calibration, 76 seconds after it announced the resumed parent.
The registered averaged path now starts the full parent SHA-256 during
the last 1,000 control updates. It checks the file identities again before
using the digest and retains the foreground verification on restarts with
completed controls or after a file changes.

A read of all 5,330,413,766 C391 bytes reproduced the digest in C392's
frozen plan. At the 32 MiB/s background rate it finished in 160.03 seconds
alongside the running C392 masked recovery. The median for four steady
training intervals just before the probe was 167.99 images/s. The median
for six during the probe was 167.89 images/s. Timing on a live paired
reference and across a complete cycle remains to be measured.

At the required C392 rate, the entire cycle can spend 3,301.1 seconds for
443,520 removals or 3,713.7 seconds for 498,960. The measured control and
shared calibration leave 1,263.6 and 1,676.2 seconds respectively for all
remaining work. C391's qualifying 42,240 path used 3,863.9 charged seconds
including the control, setup and passing arm.

The saved C391 gate decisions also matched when the controller saw only the
reference through each decision step. The final reference observation used by
either arm was at +3,500. The following 500 updates and their holdouts took
216.4 seconds. Across C388–C391, three cycles had 500 such unused updates.

A newly registered late-averaging comparison with a +4,000 ceiling can save
its matched reference at +3,500. A candidate still eligible after +3,500
triggers one continuation of the same reference for both arms. The trainer
resumes the candidate from its committed checkpoint with the same schedule,
optimizer, mask and data position. Its paired table can append only the
scheduled holdouts through the original ceiling. If the continuation crosses
a safety limit, earlier committed reference rows remain available to candidates
that already passed. The journal charges the reference continuation once across
the comparison. Previously registered cycles keep their original coverage.

Replaying the complete C390 and C391 arm traces reproduced every decision
through +3,500. Their unused reference tails took 216.2 and 216.4 seconds.
The CPU training test reproduced identical model weights, AdamW state, LR
schedule and holdout measurements across the split. Compare occupied time on
the RTX 5070 Ti across completed cycles, including any extra checkpoint,
load and compile time when an arm uses the remaining holdouts.

A replay enumerated every pass or fail combination for each unobserved paired
row at each decision in C388–C392. C390 needed its reference only through
+3,000 and C391 through +3,250. That would have avoided a further 216.1 and
108.1 seconds compared with stopping at +3,500. An observation-by-observation
schedule would have needed three reference launches in C389 and two in C392.

For new routine cycles, the controller can use +3,000 or +3,250 when four
consecutive comparable incumbent acceptances ended by that step. It takes the
latest of the four observed endpoints. A pending calendar review, a changed
dose or recovery recipe, a reserve, missing coverage or a later endpoint puts
the initial reference at +3,500. Training can still continue to +4,000 with
one shared extension. At C392's incumbent yield, removing 432 seconds from
the measured comparable cost would allow about 484,000 removals per hour.
That projection assumes an early pass and excludes the second comparison arm.

A below-target rollout can qualify again through actual accepted cycles after
an execution change. One new nonoverlapping four-cycle window at the required
pace restores provisional qualification. A second such window confirms it.
The recorded comparison allowance stays spent. A new complete slow window
returns the rollout to its measured below-target status.

C392 qualified both doses. The 42,240 and 47,520 arms measured 428,021 and
449,197 net removals per hour when each included the shared control and its
calibration charge. The challenger improved that rate by 4.95%. Promotion
requires 5%, so the controller accepted the 42,240 arm at step 1,051,250.
It retained 117,670,515 nonzero weights for 2.51456× compression after
443,520 removals. Its final averaged holdout scored 83.69% top-1 and 0.62928 CE.
The three paired CE gaps were +0.00450, +0.00476 and +0.00472. The complete
comparison ran at 279,046 removals per hour, against 483,943 per hour required
at acceptance to reach 20× by the freeze.

C393 opened its 4,000-step reference from the accepted C392 checkpoint at
18:25 Moscow. A transient read from the Windows-mounted drive interrupted the
reload watch at the preceding checkpoint. The next watch retries incomplete
reads and waits for the committed C393 reference before reloading at an idle
boundary. Its current reference keeps the original registered length.

C393 saved that reference at 18:57:43 Moscow after 1,947.86 charged seconds.
The 3.86 GiB checkpoint took 44.1 seconds to write. The service reloaded at
18:57:47, verified the parent in 61.7 seconds and reused the completed control.
One calibration prepared the 42,240 and 52,800 packs. Build and restore took
16.4 seconds, gradient collection 78.5 seconds and selection and writing 2.9
seconds. The moving worker removed 42,240 weights at step 1,051,250, returned
12,672 at step 1,051,283 and advanced to step 1,051,300.

A CPU-only probe wrote 216 MiB in four files on the same Windows volume.
Across two trials in each order, median time was 2.687 seconds for sequential
serialization and flushes and 2.229 seconds with the preceding file flushing
during serialization. The C393 GPU run then saved two 4.96 GiB reserve
checkpoints with background flushes. They took 59.7 and 51.7 seconds, against
56.2 and 54.6 seconds with sequential flushes at the same steps in the
incumbent. The two means were 55.7 and 55.4 seconds. The production writer
uses the simpler sequential path again. A failed component flush leaves the
previous checkpoint usable and a retry can save the same step.

The unattended worker observer now retries a transient Windows mount read or
activity-file rename returning `ENODATA` on its next sample. Injected failures
in the metadata read, metric read and rename retained the previous metric and
did not advance the stall clock. The observer recognized the next valid sample
once and still timed out when progress stopped. A hard filesystem error during
observer startup now signals the trainer and gives it the existing checkpoint
grace period before leaving the subprocess context.

The same Windows mount error could stop the unattended launcher permanently
while it verified a pending acceptance on startup. A replay raised `ENODATA`
while opening the candidate's checkpoint metadata. The launcher now receives
its temporary failure code and follows the existing retry interval. Two
failed reads preserved the accepted cursor, the pending receipt and the
original stop record. When the metadata became readable, startup verified the
candidate again. A receipt for the wrong parent still returned the input
error code. [Restart regression](../../tests/test_pruning_cadence.py)

C393's 42,240 arm completed all 15 cuts and returns. Its first five averaged
holdouts met the paired limits. At +3,500, top-1 was 83.42% against 83.46% for
the fixed-mask reference. The absolute 83.50% floor made the remaining
three-point window infeasible. The midpoint and terminal checkpoints were
both 4.96 GiB and took 56.2 and 54.6 seconds with the sequential writer. The
controller started the 52,800 reserve from the same C392 checkpoint and the
already written pack. It removed 52,800, returned 15,840 and logged its next
optimizer update at step 1,051,300. C392 remained the accepted model.

The reserve's first observation in the final possible window reached 83.43%
at +3,500. The controller saved that checkpoint and exited with its recorded
quality stop. The short fixed-mask diagnostic uses the smaller C393 arm,
whose five averaged pairs passed the relative checks. That arm ended 0.08
percentage points below the absolute floor. Both its checkpoint and the
no-cut reference contain the model at an averaging boundary with the same
optimizer schedule. The diagnostic reuses those endpoints and tries 1,250
more candidate updates at most. It measures the matched no-cut tail only
after a three-point absolute pass.

The saved-mask diagnostic reached 83.56% and 83.54% after 500 and 750 new
updates. The +1,000 check reached 83.45% and closed its last eligible window.
It used 667 charged seconds.
On that saved mask, a single 25% interpolation toward the accepted C392
weights changed CE from 0.63343 to 0.62871. The paired per-image CE change
was -0.00473 with a standard error of 0.00147. Both evaluations scored
83.44% top-1 with 117,226,995 nonzero weights. The test used the idea of
weight interpolation with the final sparse positions held fixed.
[WiSE-FT](https://arxiv.org/abs/2109.01903) · [Sparse Model Soups](https://arxiv.org/abs/2306.16788)

The first five averaged measurements of the original no-cut reference
scored 83.23% to 83.46% top-1. From +1,000 through +3,500 the largest logged
norm was 22.44 in that reference and 73.37 in the smaller moving arm. The
archived outlier rule requires a peak of at least 2,048 to justify clipping
at 1,024.

The next comparison freezes C392, the original 42,240 opening selection
and the 15-cut schedule. It uses 7.5e-6 from the first optimizer update in
both trajectories. The previous recipe used 1.5e-5 for its first 1,250
updates. The no-cut trajectory starts only if the moving trajectory clears
the same three-observation absolute gate. It then supplies the paired
observations at the same steps. Both workers keep the +2,250 averaging
anchor and an upper limit of +4,000. The comparison records the occupied
time and the actual gate decision. The low-LR candidate applied 42,240
removals at step 1,051,250, returned 12,672 weights at 1,051,283 and
reported an optimizer update at 1,051,300 with LR 7.5e-6.

At +3,000, +3,250 and +3,500 updates the low-LR candidate scored 83.57%,
83.59% and 83.69% top-1, with CE 0.633987, 0.631354 and 0.632229. The
15 cuts and returns recorded 633,600 removals and 190,080 returns. The
saved mask verified 443,520 net removals and 2.52407× compression.
The original 42,240-weight branch reached 83.42% at +3,500. Both used the
same opening selection. The new candidate passed the absolute gate and
the matched control loaded the same C392 checkpoint at 20:53 with the
constant lower rate.

The paired CE gaps were +0.004816, +0.002306 and +0.004245. Top-1 was
0.22, 0.19 and 0.21 percentage points higher than the same-step controls.
The comparison used 3,625 charged seconds. The production launcher
promoted the verified C393 receipt at 21:22 and opened a new pilot with
LR 7.5e-6 from the first update. C393 achieved 150,408 net removals per
calendar hour including the failed arms and diagnostics. Reaching 20×
from C393 by the freeze required 488,635 per hour at acceptance. The pilot
starts with zero qualified four-cycle windows.

The defense build includes the C393 recovery figure and its 77 holdout
observations from the accepted cycle onward. The comparison table was checked
against the acceptance witness, the original same-parent runs and the three
matched comparisons. Its checksum is in the diagnostic receipt. The report
and slides use the same table as the Desktop archive.

At 21:36 the required pace was about 489,200 removals per hour. The passing
C393 comparison alone measured 440,411 per occupied hour. With the same
443,520 removals, a complete cycle would have to fit in about 3,264 seconds.
At the observed 3,625 seconds, 15 cuts with 30% returns would instead need
about 46,900 gross removals per cut. A replay seeded with the real C393
receipt and four simulated cycles at that time and dose asked the controller
for the 47,520 comparison. Its nominal net is 498,960, or about 495,500 per
hour at that duration. The minimum signed spend for 50,688 fit below the
observed selection cap on all 14 measured live cuts after the opening.
The wider dose still needs a fresh opening, a paired holdout and real
calendar timing on the next qualified parent.

The throughput journal used occupied GPU seconds for its measured rate and
the calendar allocation for the required rate. Replaying the saved C385 and
C386 samples at their archived timestamps gives 6,256 accepted removals per
calendar hour over 110.78 hours. The old journal displayed 345,811 per occupied
hour for the same net removals. Deadline reviews now sample both rates on the
calendar clock. Quota-only runs use the occupied clock. The first deadline
review after upgrading opens a timestamped interval and keeps the legacy history.

C394 kept LR 7.5e-6 from the first update. The fixed-mask reference saved
step 1,058,250 after 1,752 charged seconds and retained the C393 mask.
Parent verification took 159 seconds in parallel with that reference.
One calibration produced both 42,240 and 52,800 opening selections.
The 42,240 branch logged 633,600 removals and 190,080 returns over all
15 slots. Its 443,520 net removals are provisional until the holdout
windows pass.

The C394 reference resumed at +3,500 and saved through +4,000. Its tail
cost 440.3 charged seconds. Six steady intervals before the split had a
median of 108.0 seconds per 250 updates and holdout. That gives a
216.0-second estimate for the same 500 updates without a split. The first
50 updates after the resume ran at 43.5 images/s, compared with about 164
at steady state. The first holdout took 52.5 seconds and the next took 12.8.

A CPU screen compared the moving and fixed-mask C394 checkpoints at
step 1,058,250 on two disjoint panels of 32 training images at 224 pixels.
It measured variance across images at each activation coordinate and averaged
over coordinates. Moving-to-control variance ratios at the 184 RMSNorm outputs
had medians 0.9935 and 0.9955 and minima 0.9335 and 0.9385. The final backbone
stage gave 1.0062 and 1.0026. Signal variance did not decay to the final stage
in these panels. The comparison measures this cut at 60.5% weight sparsity
against its equal-step reference. A separate dense baseline and evidence at
higher sparsities would be needed to judge absolute signal loss. The panel
indices, measurements and probe are in `runs/december_defense_20261209/c394_signal_probe/`.

C394 was accepted at 22:39 Moscow with 116,783,475 live weights, or 2.53366×.
Its three final top-1 measurements were 83.61%, 83.60% and 83.59% with paired
CE gaps of +0.00052, +0.00170 and +0.00049. The acceptance witness matched the
campaign's accepted cursor. The complete cycle achieved 343,112 accepted removals
per calendar hour. The freeze target still required 489,537 per hour for 20×.

C394 took 705.9 seconds between its staged holdout and its next training
metric. After subtracting the 440.3-second reference tail and a normal
19-second training interval, the moving restart added about 247 seconds.
The estimated extra cost of splitting both arms was about 471 seconds. A full
reference can spend about 216 extra seconds when the candidate would have
ended by +3,500. New unregistered cycles use the full +4,000 reference if the
last four comparable routine acceptances, or the available consecutive
subset, have a late acceptance and at most two early acceptances per late one.
The rule discards evidence across a recipe or mask-chain change. Earlier
stages still require a complete comparable window and the holdout gates stay
fixed. A replay of the actual C394 acceptance selected +4,000. C395 already
registered its +3,500 stage and trains from the accepted C394 checkpoint.

The C394 preview rebuilt the seven-page report, ten-slide PDF and editable
deck. The Windows Desktop ZIP passed its CRC check, and its 25 members
matched the verified documents and data. Its draft message gives 83.59% top-1
and identifies the accepted cycle.

A separate CPU check loaded all 283 saved Conv/Linear tensors and both
accepted mask sets. C394 had 179,102,160 masked positions, all physically
zero, and 3,837 additional trainable zeros. The mask and nonzero count each
changed by 443,520 from C393. The raw C393 and C394 holdouts before the first
averaging update had no three-check window that met both gates.

The pilot review can first use four complete cycles after C393 once C397
is accepted under the current recipe. A replay held C394's actual time and
simulated the next three cycles at the same dose. At 3,625 seconds each, the
window reached 411,288 removals per hour. At 4,182 seconds it reached 371,330,
and at 4,653 seconds it reached 343,140. Each slow forecast requests the
registered C398 comparison at 42,240 and 47,520. At the middle duration,
reaching 20× would take about 54,400 weights per cut with 30% returns.
Use completed timings and paired quality to judge the comparison.

C395 saved its +3,500 control at 23:08 after 1,722 charged seconds.
The parent digest overlapped that reference. A single calibration produced
both requested doses from C394 in 50.4 seconds of build and restore,
78.7 seconds of gradient collection and 2.8 seconds of selection and writing.
The controller reloaded at 23:10 after both pack receipts were complete and
before the first moving cut. The accepted cursor, the C395 plan and its
control receipt matched byte for byte after the reload. Rechecking the parent
digest took 47 seconds. The new launcher reused the saved calibration. It
opened a calendar journal interval from C394 and retained the old review files.
The C395 trainer restored C394 in 15.7 seconds, removed 42,240 weights from
the incumbent pack at step 1,058,500, returned 12,672 at step 1,058,533 and
recorded an optimizer update at 1,058,550 at LR 7.5e-6. The second pack is
available for the registered reserve.

C395 completed all 15 cuts and returns. Its 443,520 removals are provisional
until the averaged holdouts qualify. The logged signed minimum spend for a
50,688-weight cut fit the selection cap in all 14 measured slots after the
opening. The 59,136-weight probe fit in 13 of 14. These probes measure signed
budget and give no quality evidence at the larger doses. At the current
deadline rate, 47,520 per slot with 30% returns needs a complete cycle in about
61 minutes. The equivalent allowances for 50,688 and 52,800 are 65 and
68 minutes.

The two final C394 recovery checkpoints contained identical 1,183,642,827-byte
collector files. Each write took about 7.5 seconds by the component timestamps.
After collection ends in a bounded paired run, a later save now hard-links the
verified collector file from the same run if the in-memory collector is unchanged.
This keeps the component readable through checkpoint rotation and load. A change
to the collector or an unavailable link uses the normal writer. Tests verified
resuming and saving the collector alongside updated model and optimizer state.
A separate test on the Windows checkpoint volume reused a 33.6 MB payload across
three checkpoint saves. The initial C395 worker loaded before this writer change.

The two frozen C395 opening packs shared 42,106 of the 42,240 incumbent
positions. The reserve increased the diagonal activation-energy proxy from
1.440M to 8.473M. Eight expansion convolutions in the last backbone stage
accounted for 69.4% of the energy of the reserve-only positions. This proxy
precedes survivor compensation. A CPU check applied both complete opening
edits from the same C394 weights. On 64 training images outside the
calibration set, reserve minus incumbent CE was +0.00032, with a paired
bootstrap interval of [−0.00149, +0.00222]. The result measures the immediate
edit. The production gates still measure the full pruning and recovery cycle.

A separate CPU screen found that the RMSNorm dead-pixel hooks add work to
evaluation, where gradients are disabled. Four C394 inputs gave identical
FP32 logits in both modes. The median for a four-image CPU batch was 3.46
seconds with the hooks and 3.12 without them. The CPU Inductor layer checks
also gave identical outputs. A matched GPU timing and holdout comparison
would be needed before applying this change to a registered run.

C395's fixed-mask extension finished in 423.6 charged seconds. The
incumbent passed the single +3,500 check at 83.52% and missed +3,750 at
83.38%. At +3,750 the matched CE gap was +0.00088 and the top-1 drop was
0.21 percentage points. The absolute top-1 miss made the remaining window
infeasible. The trainer saved step 1,062,250 and stopped that arm. Its
collector and the +3,500 collector pointed to the same 1,183,642,827-byte
file. The terminal checkpoint took 42.2 seconds to write, compared with
56.5 seconds at +3,500. The controller started the distinct registered
52,800 reserve from C394 using its saved calibration. The reserve applied
all 52,800 positions at step 1,058,500. Its opening holdout measured 83.59%
top-1 and CE 0.62852. It returned 15,840 weights at step 1,058,533 and
recorded the update at 1,058,550 at LR 7.5e-6. C394 remains the accepted model.

When a first arm has finished the staged reference, a new arm can load the
complete verified reference before training. It uses the original ceiling
and starts one continuous worker with the same three-observation gate. An
already staged arm resumes on its original path. Acceptance rechecks the
full reference against the trainer configuration and the original prefix.
A replay with the real C395 reference verified five prefix observations,
seven complete observations, the parent mask and zero additional reference
charge for the reserve. The simulated launch from that receipt used one
worker with the registered ceiling. C395's actual incumbent
spent an estimated 214 seconds on the moving-worker pause and restart,
after subtracting 423.6 charged control seconds and one normal training
interval. The running C395 reserve already has the original staged config.
Measure the change on the next fresh arm that inherits a completed reference.

A separate replay asked when the moving branch could require a reference if
it ran the absolute gate first. In C388–C395, 13 of 14 completed arms had the
same first decision and step. C388's 66,000 arm stopped on its paired window
before the recorded absolute-only trajectory could decide. Both arms in C393
and both arms in C395 reached their absolute stop without requiring the
reference. Deferring those controls would have removed 1,948 and 2,146
charged seconds from the respective archived comparisons. Earlier passing
endpoints also allowed shorter reference coverage in four recorded cycles.
A prospective trial needs a durable continuation
for an absolute pass that fails the paired gate, as well as a shared control
for the reserve.

C395's reserve completed 792,000 removals and 237,600 returns. Its final
holdout at +3,500 was 83.18% top-1 and CE 0.63418, with a paired CE gap of
+0.00569. The absolute top-1 gate made the remaining window infeasible.
Its terminal checkpoint took 39.7 seconds and shared the original 1.18 GB
collector inode with its +2,750 checkpoint. The controller saved both
rejections and exited with its quality stop at 00:27 Moscow. The accepted
cursor stayed at C394. Previous four complete cycles, C391–C394, advanced
1,774,080 weights in 7.47 calendar hours (237,336 per hour).

A CPU screen averaged the 42,240 arm's two saved checkpoints at +3,500
and +3,750. Both checkpoints and their midpoint had the same mask and
116,339,955 nonzero weights. On 128 independent training images, CE changes
versus the two endpoints were +0.00203 and −0.00256. Both paired 95%
intervals included zero. The CSV and figure for the C395
holdouts are in `runs/december_defense_20261209/` and in the verified
27-entry Windows Desktop draft.

The starting holdouts of the eight C388–C395 no-cut references used the
checkpoint named in the previous acceptance. The difference from the
previous acceptance ranged from −10 to +14 correct classifications out
of 10,000. The largest absolute CE difference was 0.001384. C395's
reference scored 83.50% on the accepted C394 weights, nine images below
the acceptance measurement. A frozen-checkpoint repeatability study
compares the current BF16 evaluator with deterministic kernel settings.
It uses both first and warmed measurements in separate processes, keeps the
same image order and batch size, and checks the per-image CE checksum.

On the frozen C394 model, four standard BF16 evaluations in two independent
processes scored 83.50% to 83.61%. Each produced a different per-image CE
checksum. Four evaluations with PyTorch's deterministic algorithms
enabled scored 83.38% to 83.60%, also with four distinct checksums.
A static-shape compiled process scored 83.49% and 83.55% on consecutive
passes. The first warmed-versus-cold difference appeared without any
optimizer updates. The next controlled comparison can isolate eager
execution and FP32 on the same saved weights.

The smaller C395 arm had scored 83.52% with a +0.00200 paired CE gap at
+3,500. Both branches saved complete checkpoints exactly at this step.
A bounded fixed-mask trial starts there and trains the last two backbone
blocks, the multiscale aggregation and the classifier. It uses 224-pixel
augmentation, LR 7.5e-6 and averaging every 250 updates. The verified
candidate starts with 443,520 removals. Up to 1,000 candidate updates can
supply three absolute passing holdouts. If they pass, the original
same-step no-cut checkpoint provides a control with the same scope and
schedule. The comparison verifies the original dose, both saved masks and
three paired observations in at most 1,150 occupied seconds.

The feature-tail trial loaded the original +3,500 checkpoint and measured
83.41% top-1 at the start, eleven fewer correct classifications than the
original measurement from that checkpoint. The first launch was rejected
before training because it combined the plain fixed-tail setting with
averaging. The supported averaged feature-tail mode then recorded optimizer
updates and reached 515.6 images/s on a steady 50-update interval. Holdouts
at +250 and +500 after the restart scored 83.48% and 83.43%. The second
result made the remaining window infeasible. The saved model retained
exactly 443,520 removals. The trial used 312.5 occupied seconds, including
the first launch.

The completed C395 no-cut control at step 1,062,500 has the same mask and
nonzero count as C394 and recorded 83.74% top-1 and CE 0.62899. A new
comparison can use this verified training source with fresh calibration
and 50,688 requested removals per cut. That dose fit the measured signed
spend ceiling on all 14 later slots of the smaller C395 branch. The
new comparison keeps 15 cuts, 30% returns, the existing risk cap, LR 7.5e-6
and the original quality limits. It allows up to 3,750 moving updates and
measures the matched no-cut reference if the moving arm clears the absolute
gate. The minimum net dose is 521,586. Advancement needs the physical mask,
all three paired measurements and a verified acceptance receipt.

The first calibration inherited the no-cut control's zero score floor.
The moving trainer rejected that pack before its first cut. The retry
loads the signed floor of `1e-8` and the stem exclusion from the accepted
pruning configuration, records the source separately and keeps the first
attempt in the same compute charge.

The corrected calibration spent 15.8 seconds building and restoring,
79.1 collecting training gradients and 1.8 selecting and saving. The
moving worker restored the no-cut source in 17.6 seconds with a fresh
gradient window. Its first cut removed all 50,688 weights at step
1,062,500 and verified the signed floor and selection checksum. It
spent 0.00906487 signed WDW below the 0.00906510 cap.

`scripts/pruning_reanchored.py --root <campaign>` lets the regular launcher
resume after a passing comparison from that fixed-mask reference. It
rebuilds the prior registration, checks the opening selection and complete
cut and return schedule, and replays the absolute and paired holdouts.
It uses the original cycle's clock and predecessor when it writes the
witnessed acceptance. The ordinary launcher verifies the physical mask
and publishes the accepted cursor once. The restart tests exercise the
next plan at the new dose and reject changed evidence, a failed pair, a
changed mask or learning rate, and a result at the cutoff. The production
registration replay reproduced the saved reanchored planning inputs.

A read of six pairs of frozen opening selections measured how much of the
smaller selection was also in the larger one. C388, C390 and C391 shared
31.34%, 47.20% and 33.99% respectively. Each pair had one passing arm.
C392 shared 98.66% and both passed. C393 and C395 shared 95.05% and 99.68%
and both arms missed quality. The effect of later edits remains unmeasured.
A follow-up can keep the dose and control fixed and measure a reserve with
a distinct selection. The reanchored C395 opening shared 2,009 of 42,240
positions with the original incumbent opening. Stage 2 received 12,651 of
50,688 removals in the new opening and 7,826 of 42,240 in the incumbent.

The reanchored arm finished all 15 cuts and returns. Its saved mask retained
532,230 removals, leaving 116,251,245 nonzero weights (2.54526×). Its three
terminal averaged holdouts were 83.42%, 83.40% and 83.34% top-1, with CE
0.632947, 0.632806 and 0.629599. The absolute gate closed the last possible
three-point window at +3,250, before the matched phase. The arm charged
2,027.2 seconds including its initial rejected calibration. Replaying the
measured rejection left C394 as the accepted checkpoint.

A deterministic eager replay evaluated both saved models on all 10,000
holdout images. Within each model and precision, two passes produced
identical prediction and per-image CE vectors. C394 scored 83.51% in BF16
and 83.61% in FP32. The C395 endpoint scored 83.31% and 83.43% respectively.
Switching to FP32 changed 165 C395 predictions and added 12 net correct
classifications. Its FP32 result was seven images below the absolute
floor. The FP32 endpoint finished on a second invocation after the original
540-second allowance expired. The second invocation reused the three
completed measurement pairs and charged another 149.4 seconds.

The next comparison uses the same fixed-mask training source and eight
cuts of up to 95,040. A live gradient window now collects 132 updates
instead of 64. The planned net dose is 532,224, with the final return at
+993 updates. Matched runs use LR 7.5e-6, BF16 holdout evaluation and the
registered absolute and paired gates. The opening pack must establish that
both 98% count floors are reachable before a moving worker starts. The
controller's `--longer-windows` acceptance verifies the new cadence and
per-cut dose together and checks both again on replay before resuming.

Calibration for the eight-cut comparison used 8,000 labelled training images
and selected all 95,040 positions. The worker applied that opening at step
1,062,500 with signed spend 0.020364, a score floor of `1e-8` and the original
risk cap. The opening holdout measured 83.61% top-1 and CE 0.629275. The
trainer logged its first optimizer updates at LR 7.5e-6 and restored 28,512
weights at step 1,062,569. At step 1,062,632 it removed another 95,040 using
132 fresh gradient updates. The local service is
`efficient-nn-c395-long-gradient.service`.

At 01:56 Moscow the ledger showed eight full cuts, eight exact returns
and 532,224 net removals. All seven live cuts recorded 132 collection
updates and the signed schedule replay passed. The last return ran at
step 1,063,493. The +1,000 holdout measured 83.23% top-1 and CE 0.638100.
That measurement precedes the averaging boundary and the first eligible
three-point window.

At +3,250 the eight-cut arm reached 83.21% top-1 and 0.628803 CE and
closed the last possible absolute window. Its preceding averaged checks
were 83.33% at +2,750 and 83.43% at +3,000. The terminal checkpoint
contained the verified 532,224 removals. The arm charged 1,902.0 seconds.
The longer gradient windows delivered the dose at the same final training
step as the fifteen-cut arm. Top-1 remained the eligibility constraint in
both comparisons. The accepted checkpoint is C394.

The teacher archive on the Windows desktop retains the C394 exports and
includes the graph and CSV for both gradient window lengths. All 29 archive
entries passed the integrity check.

The next recovery screen uses the fifteen-cut endpoint, whose final top-1
was 0.13 percentage points higher. It compares 750 full-model updates on
the same saved mask, with CE in one arm and CE plus a sigmoid penalty on
the strongest competing class in the other. The penalty weight is 0.1 and
its temperature is 0.5. Both arms use the archived 224-pixel augmentation,
labels, BF16 holdout checks every 250 updates and LR 7.5e-6. Advancement to
a new matched pruning comparison requires three passing absolute checks,
the paired limits against the CE screen and at least two top-1 improvements
of 0.15 percentage points over CE. The screen charges at most 1,500 GPU
seconds. It is run by `efficient-nn-c395-rank-recovery.service`.

The CE-only screen gave 83.44%, 83.37% and 83.63%. The rank-penalty arm
gave 83.45%, 83.49% and 83.52%. Its paired CE differences were +0.00055,
−0.00241 and −0.00239. Each arm produced one check above the absolute
floor. The rank arm fell short of both its absolute window and the
registered accuracy improvement. The complete comparison charged 1,109.0
seconds and both terminal checkpoints preserved the same mask.

The CE-only terminal model supplies one 750-update fixed-mask continuation
under `efficient-nn-c395-ce-tail.service`. Its 83.63% top-1 and CE 0.628989
make a fresh three-check screen feasible. This continuation has an
850-second allowance. A passing absolute window would still require
matching the original no-cut source through both fixed-mask segments before
the controller can accept the pruning result.

The continuation reopened the CE endpoint with the same model, data,
augmentation and seed. Its starting BF16 check measured 83.46% top-1 and
0.628428 CE, 17 fewer correct images than the saved endpoint's evaluation.
The trainer logged its first optimizer update interval at step 1,066,550.
The continuation's decision uses its three newly recorded averaged checks.

The CE continuation finished after 564.4 charged seconds. Its three top-1
measurements were 83.48%, 83.53% and 83.56%. The first was two images below
the floor. A single additional interval tested the saved mask at the same
training settings and logged 83.39% top-1 and CE 0.627437. This left the
window at 83.53%, 83.56% and 83.39%. The verification retained C394.

The frozen CE endpoint at step 1,067,250 scored 83.54% and 83.47% in
consecutive compiled BF16 passes. The top class changed for 147 images.
Only five changes had a unique score maximum in both passes. Resolving
ties by class index still left 136 changed predictions, and every image
had a difference in at least one logit. The deterministic eager BF16
passes both scored 83.51% with identical logits. Using an FP32 classifier
on those BF16 features gave 83.59% with identical logits across passes
and no tied maxima. Before selecting an evaluation protocol, the shape
probe exercises the registered 128-image batch before and after the
16-image final batch. Two independent workers test padding the last batch
while scoring exactly the original 10,000 images.

The compiled worker changed all 128 logit rows and one top prediction on an
immediate replay of the same full batch, before the short batch entered the
graph. Its largest logit change was 1.5. Padding alone left 99 and 95 changed
top predictions in two C395 workers. With padding and PyTorch's deterministic
settings, two compiled workers still changed 129 and 122 predictions.
The C394 checkpoint also changed 157 top predictions between its two normal
compiled passes. The eager BF16 process measured 83.51% on C394 and produced
identical logits on its two passes. The C395 eager BF16 logits matched across
three separate workers. Holding the autocast cache or disabling gradient
checkpointing during evaluation saved less than one second per run. A pass
took about 51–59 seconds in the frozen-model audit.
[PyTorch reproducibility notes](https://docs.pytorch.org/docs/main/notes/randomness.html)

The C395 allocation comparison now registers deterministic eager BF16
holdout from the first averaged checkpoint on both arms. Early safety
evaluations use the usual compiled path. The three observations in any
accepted window must each record the registered evaluator. The reference
cache and restarts retain the protocol. Top-1 calculation, averaging, data
and quality gates retain their previous definitions. C394 remains the
accepted checkpoint and the archived audit scores remain diagnostic.
The same opt-in protocol now follows the standard staged control and its
tail through restart and cutoff verification. The tests interrupt before
and after the reference receipt and reject a changed evaluator on either
side of a pending acceptance.

The next allocation experiment keeps the verified 50,688-weight opening
from the fixed-mask training source. Its 14 live cuts use a stage-2 limit
of 9,123 weights per cut (18%). The main trainer now supports that quota
for direct signed edits with 64-update activation windows. The first two
live selections must meet the full count and actual quota before editing.
The first launch stopped before model load because the training CLI still
required attenuation. The runner and the CLI now both permit the quota on
a 64-update direct curvature schedule with recent returns. The regression
passes the runner's actual arguments through the normal training CLI until
model construction. Further tests cover a retained selection, a rejected
selection, a checkpoint reload and an unsupported interval.
The experiment shares the saved opening calibration and aims for 532,230
net removals. The retry loaded the fixed-mask parent and recorded all
50,688 opening removals at step 1,062,500.

The opening holdout measured 83.58% top-1 and CE 0.630252. The recorded
optimizer updates followed the return of 15,206 weights. At steps
1,062,564 and 1,062,628, the live selector filled the full 50,688 target
with exactly 9,123 victims in stage 2. Both allocation screens passed.

The cap held on every subsequent live selection. The final return at
step 1,063,429 left 532,230 net removals. At step 1,065,750 the saved
checkpoint verified that mask reduction and recorded 2.54526× provisional
compression. The four deterministic averaged top-1 checks were
83.48%, 83.37%, 83.49% and 83.42%. The last three CE values were
0.631022, 0.631570 and 0.628692. The absolute gate closed at the first
infeasible window. The comparison charged 1,907.7 seconds, and C394
remained the accepted checkpoint. The no-cut diagnostic resumes from the
same original warm checkpoint and ends at step 1,065,750. Its launch
inputs were checked against the actual allocation trainer configuration.

The rejected equal-dose comparisons spent 10.12 and 10.05 minutes from
the opening cut to the last return. They spent another 17.86 and 17.54
minutes before their final holdouts. Those times are wall-clock spans
from complete metric rows. The last three checks missed the accuracy
criterion in both arms. The tested jump from 64 to 132 updates per fresh
gradient window preserved the removal dose and left recovery as the
largest part of the measured candidate timeline.

The C394 preview for the defense now includes the repeatability figure and
its 18 scored observations. A local rebuild produced an eight-page report
and ten-slide PDF and PPTX, and checked the author and repository links.
The diagnostic CSV and checksum are in the cutoff publisher's results
directory. The updated Windows desktop archive passed a 31-file integrity
check.

The SparseOpt screen used the two disjoint archived C386 training halves
(635,583 and 635,584 images) and 16 pointwise convolutions in stages 2 and 3.
Within each layer, it compared sampled rows by active input fraction and
the RMS of their averaged gradients over active weights. All 16 rank
correlations were positive in each half. The median correlations were
0.38 and 0.26. The low-fan-in quartile had 0.50 and 0.41 times the gradient
RMS of the high-fan-in quartile, by the median layer ratio. Using the
saved AdamW denominator, including bias correction and epsilon, brought
those ratios to 0.95 and 0.91 and the median rank correlations to −0.02 and
0.06. The screen measures preconditioned archived gradients. Actual
optimizer displacements also depend on the first moment and the training
gradient on each step. The live comparison uses the existing AdamW update
rule. [SparseOpt's BatchNorm derivation](https://arxiv.org/html/2605.27541v1#S3.SS2)

The opening holdout measured 83.72% top-1 and CE 0.63024. The worker
restored 15,206 weights at step 1,062,533, logged an optimizer update
at 1,062,550 at LR 7.5e-6 and completed the next 50,688-weight cut
at 1,062,564. The comparison continues under its original cumulative
allowance. At 01:04 Moscow, the live C394 cursor still needed about
495,248 accepted removals per calendar hour to reach 20×.

The October 2026 ARC study motivates testing zeros when a weight returns to
training. The return replay can compare zero with half the original value
on the three saved C386 snapshots. It first runs the existing signed
selection, then sets the newly returned coordinates to zero before the next
optimizer update. Both arms restore the same positions and keep their AdamW
state, protection counters and augmented batch order. The screen uses the
labelled training panel after 64 updates and records the holdout separately.
It supplies evidence for a matched production comparison if at least two
training intervals improve beyond paired uncertainty and none regress.
[Nittala et al., NeurIPS 2026](https://arxiv.org/abs/2610.27758)

The zero-return replay completed all six branches in 728.7 occupied
seconds. Every branch returned the same 19,800 coordinates. The zero
arms took nonzero AdamW updates from their first step on the sampled
returned weights. Their paired training-panel CE changes after 64 updates
were +0.00018, −0.00056 and +0.00080. All three 95% intervals included
zero, so the variant failed the training screen.

Both C393 arms loaded the identical parent. The first restore took 16.94
seconds with warmed pages and the reserve took 50.30 seconds. After the
reserve restore, the model, optimizer and halt files had no resident pages
according to the kernel. A fresh CUDA branch with a bounded pack and a paired
holdout now leaves these three parent files in reclaimable cache when the
existing headroom check passes. The regression checks the cache policy and
verifies that restored weights and Adam moments agree. Measure the next
same-parent restore on the running campaign.

The C392 preview now distinguishes its sample date from the December 18
deadline. The required-rate plot uses 15:00 Moscow on December 18, and every
measured four-cycle point spans four consecutive acceptances. The plot keeps
large finite near-deadline rates readable on a logarithmic scale above one
million per hour. The accuracy plot marks the public C386 reference.

A full C392 preview rehearsal rebuilt both PDFs and the editable slides. The
23 ZIP entries passed the CRC check. The document and figure bytes matched the
preview, and the three historical CSVs matched the publication sources. The
archive name and instructor draft identify C392 as interim. The final filename
requires the December 18 cutoff and its official validation measurement.

The Windows keepalive passes the submission deadline to WSL when the campaign
status carries the registered December 18 cutoff. Earlier rehearsals exercised
a quality stop during pruning, a terminal result during finalization and the
18:00 boundary.

On December 11 the installed script matched the repository, but its active
Windows task was still running a foreground client set to exit at 18:00.
A temporary client kept Debian available while restarting the Windows task.
The new client is set to exit at **23:00 Moscow** and the
registered pruning timer remained at **20:00**. The C397 trainer and its
pruning service kept their original PIDs. The scheduler still triggers the
task every five minutes. [Microsoft's WSL systemd lifecycle](https://devblogs.microsoft.com/commandline/systemd-support-is-now-available-in-wsl/)

The saved second moment is a measurement after several spikes. A spike-focused replay
would sample the stem bias's squared gradient, prior second moment and actual AdamW
displacement on each affected update. These measurements would test whether the
denominator lag described in other training settings occurred here.
[Bai et al., ICML 2026](https://proceedings.mlr.press/v306/bai26o.html) · [Wortsman et al., NeurIPS 2023](https://arxiv.org/abs/2304.13013)

The full-pass, reference and diagnostic services released the RTX 5070 Ti lock after finishing their
receipts. The unattended campaign acquired it for C387. Runtime inputs and commands are in the ignored
`runs/december_defense_20261209/` directory. The diagnostic CSV outputs are under `results/` in the
same December directory on the Windows D drive.

The diagnostic stage now has a six-hour allowance after the reference finishes. An overrun
releases the GPU for the registered comparison using the available verified evidence. The
reference resumes from a durable boundary and archives metrics and probes beyond that step.
The optimizer multiplier uses the actual remaining protection, including after the last
scheduled prune tick. Registered acceptance checks the saved arm, physical mask and all
three paired observations. Cutoff recovery requires a commit witness recorded before the freeze.
The C386 files contain 120,691,995 nonzero weights and 120,695,832 unmasked positions.
The controller checks each count against its respective source and preserves the same minimum
dose for the scheduled mask change and the observed reduction in nonzero weights.

The defense timer is installed for December 18 at 15:00 Moscow. A preview from the actual C386 receipt
produced the four-page report, seven-slide PDF and PPTX, and a 14-member ZIP. A separate local template
fixture exercised the optional official validation text. The publisher builds diagnostic
sections from complete stage receipts. It builds the verified desktop ZIP from local templates
and the official measurement before opening the GitHub checkout. A network failure leaves
the finished ZIP in place. The publisher verifies anonymous document downloads on retry as
well as on first publication. The official evaluation waits for the cutoff.

The installed cutoff service and timer matched the tracked definitions on December 9.
The user's systemd environment reached the public repository with `git push --dry-run`
and reported that `main` was current. The timer was active and persistent for 15:00 Moscow.

A CPU preflight on December 9 loaded the accepted C388 weights through the
final evaluator's model and confirmed the exact ratio of 2.4749136080969945×
from 119,555,475 nonzero weights. The packed validation loader indexed all
50,000 entries across 1,000 classes, and its indexed ranges cover the
6,706,296,736-byte payload. The preflight checked the weights and index only.
The train, holdout and validation manifests had disjoint image names and
matched their packed counts of 1,271,167, 10,000 and 50,000 respectively.
