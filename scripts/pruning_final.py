"""Final MobileNetV5 campaign. Only a paired block endpoint moves the public cursor."""

import argparse
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import pruning_progressive as p
from pruning_compute import DeadlineReached, meter_stamp
from pruning_deadline import publish, recent
from pruning_dense_cadence import (
    CAP,
    PILOT_LR,
    adaptive_targets,
    calendar_window,
    evidence,
)
from pruning_sustained import committed_before, recipe_digest

from sparsify.pruning.stage2_costs import MSFA_FRACTION, MSFA_LAYERS
from sparsify.train.checkpoint_format import (
    FINAL_OFFSETS,
    FINAL_SAFETY_TOP1,
    FINAL_TOP1,
)
from sparsify.train.recovery import recovery_window_passes

WORK = "final_v1"
DEADLINE = 1797613200
TOTAL = 295889472
PARENT = "e1c19ff5b0850b55e2fbea73062b9c157239c52dcc837b44406ed8fda728c3da"
OLD_STOP = "Cadence primary and reserve failed. The accepted checkpoint is retained."
PRIMARY, RESERVE, LIGHT = 57916, 48263, 42895
LIMITS = {"strict": .835, "two_pp": .823, "three_pp": FINAL_TOP1}
BASELINE = 373559.10021973273
PAIR_SECONDS = 2500
SOLO_SECONDS = 1450


def frozen(path, value):
    if path.exists():
        if p.read(path) != value:
            raise ValueError(f"Final campaign evidence changed at {path}")
    else:
        p.record(path, value)
    return value


def registration(root, state, old, stop):
    """The one permitted migration starts from the original C429, including both rejected C430 arms."""
    if (recipe_digest(state) != PARENT or p.read(root / "cycle_429/accepted.json") != state
            or not committed_before(root / "cycle_429", state, DEADLINE, cutoff=DEADLINE,
                                    filename=p.COMMIT, check_rename_time=True)
            or old["progressive_pruning"]["version"] != 3 or old["min_top1"] != .835
            or old["run_until"] != "2026-12-18T20:00:00+03:00" or old["mode"] != "moving"
            or old["prunable_weights"] != TOTAL or old["max_loss"] != .69
            or (stop["state"], stop["reason"], stop["deadline"]) != ("quality_stop", OLD_STOP, DEADLINE)):
        raise ValueError("Final registration requires the original terminal C430 and confirmed C429")
    evidence(root, state)
    work = root / "cycle_430/progressive_v3"
    plan = p.read(work / "progressive_plan.json")
    if (plan["registration_sha256"] != recipe_digest(old["progressive_pruning"]) or plan["parent"] != state["checkpoint"]
            or plan["min_top1"] != .835 or plan["cadence_policy"]["parent_sha256"] != PARENT):
        raise ValueError("Invalid stopped cadence registration")
    failed = []
    for i, key in enumerate(("primary", "reserve")):
        row = p.read(work / f"progressive_attempt_{i}.json")
        if (row["plan_sha256"] != recipe_digest(plan) or row["stage"] != plan["cadence_policy"][key]["stage"]
                or row["passed"] is not False or row["candidate"]["passed"] is not False
                or row["candidate"] != p.read(work / f"progressive_candidate_{i}.json")
                or row["control"] != p.SKIPPED_CONTROL):
            raise ValueError("The previous C430 is not an exhausted cadence")
        failed.append(recipe_digest(row))
    request = {"version": 5, "work": WORK, "initial_cycle": 429, "initial_checkpoint": state["checkpoint"],
               "parent_sha256": PARENT, "rejections": failed, "stop_sha256": recipe_digest(stop),
               "deadline": DEADLINE, "quality": LIMITS, "targets": [PRIMARY, RESERVE, LIGHT], "control_every": 4}
    return {**old, "progressive_pruning": request, "min_top1": FINAL_TOP1, "progressive_dense_cadence": False}


def launch_authorized(root, state, settings, stop, deadline):
    if (not root or deadline != DEADLINE or time.time() >= deadline or stop.get("reason") != OLD_STOP
            or recipe_digest(state) != PARENT or (root / "cycle_430" / WORK / "progressive_plan.json").exists()):
        return False
    return settings == registration(root, state, p.read(root / WORK / "settings.before.json"), stop)


def register(root):
    """Called under the launcher's GPU lock before starting the service."""
    state, old, stop = (p.read(root / name) for name in ("accepted.json", "settings.json", "status.json"))
    directory = root / WORK
    if old["progressive_pruning"]["version"] == 5:
        if not launch_authorized(root, state, old, stop, DEADLINE):
            raise ValueError("This registration has already been consumed")
        return
    settings = registration(root, state, old, stop)
    source = Path(state["checkpoint"])
    if (p.complete_checkpoint(source.parents[1], state["step"]) != source or p.physical_nonzeros(source, TOTAL) != state["live_weights"]
            or (root / "cycle_430/accepted.json").exists() or time.time() >= DEADLINE):
        raise ValueError("C429 checkpoint verification failed or the deadline passed")
    directory.mkdir(exist_ok=True)
    frozen(directory / "settings.before.json", old)
    frozen(directory / "stop.before.json", stop)
    frozen(directory / "registration.json", settings)
    if not launch_authorized(root, state, settings, stop, DEADLINE):
        raise ValueError("Final campaign registration failed")
    p.record(root / "settings.json", settings)


def cutting_stage(start, targets=None, *, fallback=None):
    if fallback is not None:
        return p.Stage(start, 8, fallback, PILOT_LR, PILOT_LR)
    return p.TenCutStage(start, 10, PRIMARY, PILOT_LR, PILOT_LR, counts=targets)


def verify_extended_ledger(plan, stage, cuts, returns):
    if (plan.get("final_v1") is not True or stage.cuts != 10 or plan["live_msfa_cut_fraction"] != MSFA_FRACTION
            or tuple(plan["stage2_live_offsets"]) != FINAL_OFFSETS or len(cuts) != 10 or len(returns) != 10):
        raise ValueError("Missing extended live cut evidence")
    net = 0
    for i, (cut, ret) in enumerate(zip(cuts, returns, strict=True)):
        layers = cut["layer_removed"]
        count = sum(layers.get(name, 0) for name in MSFA_LAYERS)
        cap = math.floor(stage.targets[i] * MSFA_FRACTION)
        if (any(not name.startswith(("blocks.2.", "blocks.3.")) and name not in MSFA_LAYERS for name in layers)
                or count > cap or (i == 0 and count)
                or i and (cut.get("msfa_limit"), cut.get("msfa_count")) != (cap, count)
                or i and cut.get("collector_steps") != stage.interval
                or type(ret.get("msfa_restored")) is not int or type(ret.get("stage2_restored")) is not int
                or not 0 <= ret["msfa_restored"] <= ret["restored"] - ret["stage2_restored"]):
            raise ValueError("Invalid MSFA layer or return ledger")
        net += count - ret["msfa_restored"]
    return net


def group_progress(plan, stage, row):
    """Reconcile the supplemental mask edits with both saved models, including numerical zeros."""
    import torch

    if "live_msfa_cut_fraction" not in plan:
        return {"stage2": row["stage2_net"], "msfa": 0}
    checkpoint = Path(row["candidate"]["checkpoint"])
    events = [r for _, r in p.complete_metric_lines((checkpoint.parents[1] / "metrics.jsonl").read_bytes())]
    cuts, returns = ([r for r in events if r["kind"] == k] for k in ("prune", "defrost"))
    expected = verify_extended_ledger(plan, stage, cuts, returns)
    stage2 = sum(c.get("stage2_count", 0) for c in cuts) - sum(r["stage2_restored"] for r in returns)
    if stage2 != row["stage2_mask_net"] or min(stage2, row["stage2_net"]) < 1:
        raise ValueError("Stage 2 net mask does not match the return ledger")

    def counts(path):
        weights = torch.load(path / "model.pt", weights_only=True, map_location="cpu", mmap=True)
        masks = p.checkpoint_masks(path)
        slots = {name: i for i, (name, _) in enumerate(p.pruning_slot_inventory())}
        return (sum(int(torch.count_nonzero(weights[n])) for n in MSFA_LAYERS),
                sum(int(torch.count_nonzero(masks[slots[n]])) for n in MSFA_LAYERS))

    before, masked = counts(Path(plan["parent"]))
    after, halted = counts(checkpoint)
    if halted - masked != expected:
        raise ValueError("MSFA net mask does not match the return ledger")
    return {"stage2": row["stage2_net"], "msfa": before - after, "msfa_mask": expected}


def schedule(state, remaining):
    """A changed dose gets a paired pilot. Otherwise compare every fourth trajectory."""
    prev = state["deadline_policy"]["progressive"]
    targets = prev.get("next_targets")
    changed = not prev.get("final_v1") or prev["stage"]["cuts"] != 10 or prev["stage"].get("counts") != targets
    length = 1 if changed else min(4, 1 + max(0, int((remaining - PAIR_SECONDS) // SOLO_SECONDS)))
    return {"length": length, "targets": targets, "changed": changed}


def arm_plan(block, parent, label, stage, deferred):
    extended = stage.cuts == 10
    offsets = list(FINAL_OFFSETS if extended else p.STAGE2_EXPANDED_OFFSETS)
    recipe = {"stage": asdict(stage), "offsets": offsets, "calibrated": extended, "repair": extended}
    plan = {"work": f"{WORK}_{label}", "cycle": block["cycle"], "registration_sha256": block["registration_sha256"],
            "final_v1": True, "deadline": block["deadline"], "source": parent["checkpoint"], "parent": parent["checkpoint"],
            "parent_sha256": recipe_digest(parent), "defer_control": deferred, "stage": asdict(stage),
            "total": TOTAL, "max_loss": .69, "min_top1": FINAL_TOP1, "training_seed": 1, "candidate_first": True,
            "pruning_config": str(p.FINAL_CONFIG if extended else p.STAGE3_PRUNING_CONFIG),
            "exclude_groups": list(p.PROTECTED_CUT_GROUPS), "training_crop_scale": [.5, 1.], "stage3_only": True,
            "retire_expired_collector": True, "stage2_live_offsets": offsets, "max_layer_cut_fraction": .12,
            "stage2_second_cut": True, "stage2_control_precheck": True, "stage2_early_mask_guard": True,
            "live_stage2_cut_fraction": .22 if extended else .18, "continuous_compact_recovery": True,
            "stop_infeasible": True, "decision_holdout_only": True, "continue_feasible_window": True,
            "early_control_holdout_every": 500, "control_strict_window_only": True, "checkpoint_every": 1750,
            "cadence_policy": {"primary": recipe}}
    if extended:
        plan["live_msfa_cut_fraction"] = MSFA_FRACTION
    else:
        plan["live_stage2_max_count"] = CAP
    plan["control_source_holdout_sha256"] = recipe_digest(parent["holdout"])
    plan["skip_moving_opening_sha256"] = p.moving_opening_digest(plan, stage)
    return plan


def block_plan(root, state, settings, clock):
    previous = state["deadline_policy"]["progressive"]
    if (settings != p.read(root / WORK / "registration.json") or settings["min_top1"] != FINAL_TOP1
            or settings["max_loss"] != .69 or settings["prunable_weights"] != TOTAL
            or settings["progressive_pruning"]["deadline"] != DEADLINE
            or state != p.read(root / f"cycle_{state['cycle']:03d}/accepted.json")
            or not committed_before(root / f"cycle_{state['cycle']:03d}", state, DEADLINE,
                                    cutoff=DEADLINE, filename=p.COMMIT, check_rename_time=True)
            or (recipe_digest(state) != PARENT and (previous.get("work") != WORK
                or previous["registration_sha256"] != recipe_digest(settings["progressive_pruning"])))):
        raise ValueError("The final controller cannot verify its registered parent")
    return {"cycle": state["cycle"] + 1, "parent": state["checkpoint"], "parent_sha256": recipe_digest(state),
            "registration_sha256": recipe_digest(settings["progressive_pruning"]), "deadline": DEADLINE, "total": TOTAL,
            "clock": clock, "wall_start": state["accepted_at"], **schedule(state, clock["remaining_seconds"])}


def next_targets(stage, row, block, history):
    if stage.cuts != 10:
        return None
    if block["length"] != 4 or block["changed"]:
        return stage.counts
    if (min(item["min_top1"] for item in history) < FINAL_TOP1 + .003
            or max(pair["ce_gap"] for pair in row["paired"]) > .0025):
        return stage.counts
    run = Path(row["candidate"]["checkpoint"]).parents[1]
    cuts = [r for _, r in p.complete_metric_lines((run / "metrics.jsonl").read_bytes()) if r["kind"] == "prune"]
    proposal = adaptive_targets(stage, cuts, generous=True)
    if proposal is None:
        return stage.counts
    # The opening is a separate calibrated training panel. Only live slots have measured larger prefixes.
    return [min(n, old * 6 // 5) for n, old in zip(proposal, stage.targets, strict=True)]


def local_state(parent, row):
    return {"checkpoint": row["candidate"]["checkpoint"], "step": row["endpoint"],
            "holdout": row["candidate"]["window"][-1], "live_weights": parent["live_weights"] - row["net"]}


def verify_success(plan, parent, row):
    stage = p.stage_from_record(plan["stage"])
    candidate = row["candidate"]
    deferred = plan["defer_control"]
    if (row["plan_sha256"] != recipe_digest(plan) or row["stage"] != plan["stage"] or row["passed"] is not True
            or candidate["run"] != p.arm_name(None, plan, "candidate_0", moving=True)
            or not candidate["passed"] or min(row["net"], row["mask_net"]) < stage.minimum_net
            or not row["stage2_scope_ok"] or min(row["stage2_net"], row["stage2_mask_net"]) <= 0
            or candidate["endpoint"] != row["endpoint"] or plan["parent_sha256"] != recipe_digest(parent)
            or not recovery_window_passes({r["step"]: r for r in candidate["window"]}, row["endpoint"], .69, FINAL_TOP1)
            or any(r["evaluator"] != p.DETERMINISTIC_HOLDOUT for r in candidate["window"])
            or row.get("provisional", False) is not deferred or deferred != row["control"].get("deferred", False)
            or deferred and row["paired"] or not deferred and (len(row["paired"]) != 3 or not all(
                r["passed"] and r["ce_gap"] <= .0050000001 and r["top1_gap"] >= -.0050000001 for r in row["paired"]))):
        raise ValueError("The final trajectory has no verified local qualification")
    return local_state(parent, row)


def point(label, row, groups, now):
    return {"label": label, "decision_sha256": recipe_digest(row), "net": row["net"], "groups": groups,
            "provisional": row.get("provisional", False), "finished_at": now,
            "min_top1": min(r["top1"] for r in row["candidate"]["window"])}


def pace_windows(state, chain, now, live):
    """Measure four-trajectory windows after the pilot, charging all subsequent retries and downtime."""
    prev = state["deadline_policy"]["progressive"]
    anchor = prev.get("window_anchor", {"accepted_at": state["accepted_at"], "cycle": 0, "live_weights": state["live_weights"]})
    windows = list(prev["windows"][-2:]) if prev.get("final_v1") else []
    count = prev.get("trajectories", 0)
    weights = state["live_weights"]
    # The published pilot rate already includes the preceding controller's failed arms and idle gap.
    # Start steady-state evidence at its confirmation, so the first window includes a full paired block.
    if count == 1 and not windows:
        anchor = {"accepted_at": state["accepted_at"], "cycle": count, "live_weights": weights}
    for i, item in enumerate(chain):
        count += 1
        weights -= item["net"]
        if count - anchor["cycle"] == 4:
            end = {"accepted_at": now if i == len(chain) - 1 else item["finished_at"],
                   "cycle": count, "live_weights": live if i == len(chain) - 1 else weights}
            windows.append(calendar_window(anchor, end, DEADLINE, TOTAL, BASELINE))
            anchor = end
    return count, anchor, windows[-2:]


def proof_for(state, block, chain, last, now, recovery):
    stage = p.stage_from_record(last["stage"])
    live = state["live_weights"] - sum(item["net"] for item in chain)
    if recovery:
        live += recovery["live_weights"] - state["live_weights"]
    count, anchor, windows = pace_windows(state, chain, now, live)
    minimum = chain[-1]["min_top1"]
    previous = state["deadline_policy"]["progressive"]
    best = previous.get("best", dict.fromkeys(LIMITS, state["checkpoint"])).copy()
    for key, floor in LIMITS.items():
        if minimum >= floor:
            best[key] = last["candidate"]["checkpoint"]
    return {"work": WORK, "final_v1": True, "registration_sha256": block["registration_sha256"],
            "stage": last["stage"], "attempt": 0, "decision_sha256": recipe_digest(last), "chain": chain,
            "paired_scope": "terminal_trajectory_only", "control_checkpoint": last["control"]["checkpoint"],
            "recovery": recovery, "best": best, "trajectories": count, "window_anchor": anchor, "windows": windows,
            "sustained_speedup": len(windows) == 2 and all(w["faster_than_baseline"] for w in windows),
            "feasible_milestone": p.feasible_milestone(windows, live, TOTAL, DEADLINE - now),
            "measured_at": now, "next_targets": next_targets(stage, last, block, chain)}


def recovery_source(root, block, state, work, compute):
    """One 750-update, fixed-mask warm-up from the public cursor, with a fresh calibration afterwards."""
    label = "fixed_recovery"
    path = work / "fixed_recovery.json"
    name = f"fast_c{block['cycle']:03d}_{WORK}_{label}"
    start = state["step"]
    end = start + 750
    if not path.exists():
        if compute is None:
            raise ValueError("Missing fixed-mask recovery receipt during acceptance replay")
        options = {"eval_relative": True, "eval_at_start": False, "training_seed": 1, "train_img_size": 224,
                   "model_drop_rate": .2, "label_smoothing": 0., "training_crop_scale": [.5, 1.],
                   "recovery_weight_average_every": 250, "fixed_recovery_average_start": start,
                   "deterministic_recovery_holdout": True, "deterministic_recovery_holdout_start": start + 250,
                   "skip_fixed_mask_collection": True, "final_v1": True,
                   "timeout": p.timed_phase(work, compute, label, math.inf)}
        try:
            p.activity(work, block, label, p.train, name, root, Path(state["checkpoint"]), None, start, 750,
                       lr=PILOT_LR, training_options=options,
                       before_launch=lambda: p.check_resources(root, minimum_free=p.MIN_FREE_FIXED))
        except RuntimeError as error:
            if "safety stop recorded" not in str(error):
                raise
            raise p.QualityStop("Final fixed recovery crossed the safety guard. Confirmed model retained.") from error
    tip = p.complete_checkpoint(root / name, end)
    if p.verify_control_anchor(root, state, tip) != end:
        raise ValueError("The recovery changed the confirmed mask")
    p.validate_training_inputs(root / name, {"init.ckpt": state["checkpoint"], "train.steps": 750, "train.final_v1": True,
        "train.fixed_recovery_average_start": start, "train.min_holdout_top1": FINAL_SAFETY_TOP1,
        "train.deterministic_recovery_holdout_start": start + 250, "optim.lr": PILOT_LR, "collector.enabled": False})
    metrics = p.holdout(root / name)
    if not recovery_window_passes(metrics, end, .69, FINAL_TOP1) or any(
            metrics[s].get("evaluator") != p.DETERMINISTIC_HOLDOUT for s in p.holdout_window(end)):
        raise p.QualityStop("Final fixed-mask recovery did not restore the holdout window. Confirmed model retained.")
    return frozen(path, {"checkpoint": str(tip), "step": end, "live_weights": p.physical_nonzeros(tip, TOTAL),
                         "holdout": metrics[end]})


def rotate_confirmed(root, state, milestone):
    """Only retire managed binary caches after a durable commit. Preserve all logs and earlier controllers."""
    proof = state["deadline_policy"]["progressive"]
    if (proof["work"] != WORK or proof["best"]["three_pp"] != state["checkpoint"]
            or p.read(root / "accepted.json") != state):
        raise ValueError("Cannot rotate an unpublished final block")
    keep = {Path(value).parent for value in proof["best"].values()}
    if milestone is not None:
        keep.add(milestone.parent)
    for path in keep:
        if not path.is_dir():
            raise ValueError("A protected quality milestone disappeared")
    p.record(root / WORK / "best.json", {"cycle": state["cycle"], "limits": LIMITS, "checkpoints": proof["best"]})
    for path in root.glob("fast_c*_final_v1_*/ckpt"):
        if path not in keep and path.resolve() == path and path.parents[1] == root:
            cycle = path.parent.name.split("_")[1].removeprefix("c")
            if cycle.isdecimal() and 430 <= int(cycle) <= state["cycle"]:
                shutil.rmtree(path)
    for folder in (state["cycle"] - 1, state["cycle"]):
        for pack in (root / f"cycle_{folder:03d}").glob("final_v1_*/calibration_0/calibration.pt"):
            if pack.resolve() == pack and (pack.parents[1] / "sealed.json").is_file():
                pack.unlink()
    if p.promote_prefetched_branch_files(Path(state["checkpoint"]), p.native_branch_cache(root)):
        print(f"Promoted verified final branch files for {state['checkpoint']}", flush=True)


def retire_arm(root, work, plan, row, *, keep_candidate):
    """The immutable per-arm verdict precedes any rotation. Only this arm's scratch data is disposable."""
    if p.read(work / "progressive_attempt_0.json") != row or row["plan_sha256"] != recipe_digest(plan):
        raise ValueError("Cannot release unverified temporary files")
    if not keep_candidate and row["passed"] and not row.get("provisional"):
        raise ValueError("A qualified candidate cannot be retired as scratch")
    for role in ("candidate", "control"):
        if keep_candidate and role == "candidate":
            continue
        name = row[role].get("run")
        prefix = f"fast_c{plan['cycle']:03d}_{plan['work']}_{role}_"
        if not name or Path(name).name != name or not name.startswith(prefix):
            continue
        path = root / name / "ckpt"
        if path.is_dir() and path.resolve() == path:
            shutil.rmtree(path)
    pack = work / "calibration_0/calibration.pt"
    if pack.is_file() and pack.resolve() == pack:
        pack.unlink()


def arm_result(root, directory, block, parent, label, stage, deferred, compute):
    plan = arm_plan(block, parent, label, stage, deferred)
    work = directory.parent / plan["work"]
    work.mkdir(exist_ok=True)
    frozen(work / "progressive_plan.json", plan)
    path = work / "sealed.json"
    if path.exists():
        receipt = p.read(path)
        row = p.read(work / "progressive_attempt_0.json")
        if (receipt["decision_sha256"] != recipe_digest(row) or row["plan_sha256"] != recipe_digest(plan)
                or row["stage"] != plan["stage"] or receipt["label"] != label):
            raise ValueError("An archived final verdict has changed")
        if row["passed"]:
            verify_success(plan, parent, row)
        return plan, row, receipt

    p.reload_before_pruning_retry(root, block)
    if not (work / "calibration_0_clock.json").exists() and compute.remaining_seconds < (
            SOLO_SECONDS if deferred else PAIR_SECONDS):
        raise DeadlineReached("No time for another registered final trajectory")
    if p.control_source_holdout(plan, stage) != parent["holdout"]:
        raise ValueError("The immediate model lost its deterministic source holdout")
    p.record(directory / "active.json", {"work": plan["work"], "parent": parent["checkpoint"], "label": label,
                                          "provisional": deferred, "step": parent["step"], "live_weights": parent["live_weights"]})
    p.reclaim_superseded_branch_files(Path(parent["checkpoint"]), p.native_branch_cache(root))
    row = p.run_attempt(root, work, plan, parent, stage, compute, 0)
    if row["passed"]:
        verify_success(plan, parent, row)
        receipt = point(label, row, group_progress(plan, stage, row), time.time())
    else:
        receipt = {"label": label, "decision_sha256": recipe_digest(row), "rejected": True, "finished_at": time.time()}
    p.record(path, receipt)
    print(f"Final {label} from {stage.start}: passed={row['passed']}, provisional={deferred}, "
          f"net={row['net']}, paired={row['paired']}", flush=True)
    return plan, row, receipt


def run_block(root, cycle_work, directory, state, settings, compute):
    """Each public cycle contains up to four trajectories and a local paired terminal verdict."""
    if compute.deadline != DEADLINE:
        raise ValueError("Final pruning requires the December 18 cutoff")
    path = directory / "progressive_plan.json"
    clock_path = directory / "cycle_clock.json"
    clock = p.read(clock_path) if clock_path.exists() else frozen(clock_path, meter_stamp(compute, compute.checkpoint()))
    block = frozen(path, block_plan(root, state, settings, clock))
    chain, parent, recovery = [], state, None
    prior = None
    for i in range(1, block["length"] + 1):
        label = f"primary{i}"
        stage = cutting_stage(parent["step"], block["targets"])
        plan, row, receipt = arm_result(root, directory, block, parent, label, stage, i < block["length"], compute)
        work = cycle_work / plan["work"]
        if not row["passed"]:
            retire_arm(root, work, plan, row, keep_candidate=False)
            # A failed scheduled qualification discards the whole provisional chain.
            # An absolute miss can still use the same parent with a paired, narrower recipe.
            if not plan["defer_control"] and chain:
                if prior:
                    retire_arm(root, *prior, keep_candidate=False)
                parent, chain, prior = state, [], None
            stage = cutting_stage(parent["step"], fallback=RESERVE)
            plan, row, receipt = arm_result(root, directory, block, parent, "reserve", stage, False, compute)
            if not row["passed"]:
                retire_arm(root, cycle_work / plan["work"], plan, row, keep_candidate=False)
                if prior:
                    retire_arm(root, *prior, keep_candidate=False)
                parent, chain, prior = state, [], None
                if compute.remaining_seconds < PAIR_SECONDS + 650 and not (directory / "fixed_recovery.json").exists():
                    raise DeadlineReached("No time for fixed recovery and a paired retry")
                p.record(directory / "active.json", {"work": WORK, "parent": state["checkpoint"], "label": "fixed_recovery",
                                                       "provisional": False, "step": state["step"], "live_weights": state["live_weights"]})
                recovery = parent = recovery_source(root, block, state, directory, compute)
                stage = cutting_stage(parent["step"], fallback=LIGHT)
                plan, row, receipt = arm_result(root, directory, block, parent, "light", stage, False, compute)
                if not row["passed"]:
                    raise p.QualityStop("Final primary, reserve and post-recovery retry failed. Confirmed model retained.")
        chain.append(receipt)
        if not row.get("provisional"):
            break
        if prior:
            retire_arm(root, *prior, keep_candidate=False)
        prior = (work, plan, row)
        parent = local_state(parent, row)
        p.record(directory / "provisional.json", {"parent": state["checkpoint"], "chain": chain, "tip": parent})
    if row.get("provisional") or not row["passed"] or len(row["paired"]) != 3:
        raise ValueError("Only a terminal matched comparison can advance the public cursor")
    proof = proof_for(state, block, chain, row, time.time(), recovery)
    chosen = {"checkpoint": row["candidate"]["checkpoint"], "step": row["endpoint"], "budget_per_cut": p.SIGNED_BUDGET,
              "cut_cadence": (len(chain) - 1) * 10 + stage.cuts, "reason": "final_v1_paired_block",
              "recovery": {"checkpoint": row["candidate"]["checkpoint"], "status": "final_v1_verified", "attempt": 0,
                           "recipe": {"max_loss": .69, "min_top1": FINAL_TOP1}}}
    result = publish(root, cycle_work, state, settings, compute, clock_path, recent(root, state["cycle"]), block, chosen,
                     {"active": "progressive", "bounded": True, "progressive": proof})
    if not committed_before(cycle_work, result, DEADLINE, filename=p.COMMIT, check_rename_time=True):
        raise DeadlineReached("Final qualification missed the deadline")
    return result


def verify_pending(cycle_work, state, pending, cutoff):
    """Replay the receipt chain and remeasure the last local pair before repairing an interrupted publication."""
    root, directory = cycle_work.parent, cycle_work / WORK
    block = p.read(directory / "progressive_plan.json")
    if block != block_plan(root, state, p.read(root / "settings.json"), p.read(directory / "cycle_clock.json")):
        raise ValueError("Pending final block lost its registered clock or source")
    proof = pending["deadline_policy"]["progressive"]
    chain, recovery = proof["chain"], proof["recovery"]
    if not 1 <= len(chain) <= block["length"] or recovery and (len(chain) != 1 or chain[0]["label"] != "light"):
        raise ValueError("Invalid pending trajectory count")
    parent = state
    if recovery:
        if recovery != recovery_source(root, block, state, directory, None):
            raise ValueError("Unverified fixed-mask recovery")
        parent = recovery
    for i, point_row in enumerate(chain, 1):
        label = point_row["label"]
        deferred = i < len(chain)
        fallback = {"reserve": RESERVE, "light": LIGHT}.get(label)
        if ((fallback is None and (label != f"primary{i}" or deferred != (i < block["length"])))
                or fallback and deferred or bool(recovery) != (label == "light")):
            raise ValueError("Unregistered provisional or terminal recipe")
        stage = cutting_stage(parent["step"], block["targets"], fallback=fallback)
        plan = arm_plan(block, parent, label, stage, deferred)
        work = cycle_work / plan["work"]
        row = p.read(work / "progressive_attempt_0.json")
        tip = verify_success(plan, parent, row)
        if (plan != p.read(work / "progressive_plan.json") or p.read(work / "sealed.json") != point_row
                or point_row != point(label, row, point_row["groups"], point_row["finished_at"])
                or row["candidate"] != p.read(work / "progressive_candidate_0.json")):
            raise ValueError("Invalid final trajectory receipt")
        if not deferred:
            key = p.comparison_control_key(plan, stage, row["endpoint"])
            control = p.read(work / f"progressive_control_{key}.json")
            if (row != p.verify_decision(root, plan, parent, stage, row["candidate"], control)
                    or point_row["groups"] != group_progress(plan, stage, row)):
                raise ValueError("Pending final block failed its physical or paired recheck")
        parent = tip
    now = proof["measured_at"]
    if (not state["accepted_at"] <= now <= pending["accepted_at"]
            or pending["cycle"] != block["cycle"] or pending["reason"] != "final_v1_paired_block"
            or pending["net_removed"] != state["live_weights"] - parent["live_weights"]
            or any(pending[key] != value for key, value in parent.items())
            or pending["recovery_horizon"]["recipe"] != {"max_loss": .69, "min_top1": FINAL_TOP1}
            or proof != proof_for(state, block, chain, row, now, recovery)):
        raise ValueError("Pending final block differs from the verified terminal model")
    return committed_before(cycle_work, pending, DEADLINE, cutoff=cutoff, filename=p.COMMIT, check_rename_time=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, required=True)
    register(parser.parse_args().register.resolve())
