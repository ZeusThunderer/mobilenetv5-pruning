"""Replay a protected opening derived from the measured stage 3 subset."""

import hashlib
import math
from dataclasses import asdict, replace
from pathlib import Path

import torch
from pruning_campaign import complete_metric_lines
from pruning_progressive import (
    COMMIT,
    COMPACT_CUTS,
    OPENING_ONLY_CUTS,
    PROGRESSIVE_WORK,
    RECOVERY_INTERVAL,
    RISK_CAP,
    SHORT_CUTS,
    SIGNED_BUDGET,
    STAGE2_OPEN_OFFSETS,
    STAGE3_COMPACT_WIDTHS,
    STAGE3_PAIRED_CUTS,
    STAGE3_PREFIX,
    STAGE3_WIDTH_RESERVES,
    Stage,
    committed_before,
    effective_dose_ceiling,
    holdout_window,
    protected_pruning_policy,
    read,
    recipe_digest,
    recovery_window_passes,
    stage2_max_count,
    stage2_offsets,
)
from pruning_progressive_rescue import timely_receipt

from sparsify.train.evaluate import DETERMINISTIC_HOLDOUT
from sparsify.train.recovery import RAW_LOSS_LIMIT

DIRECTORY = "stage3_opening"
ARM = "opening"


def source_pack(work, deadline):
    from pruning_progressive_compact_challenger import NEW_STREAM_ATTEMPT

    pack = work / NEW_STREAM_ATTEMPT / f"calibration_{NEW_STREAM_ATTEMPT}" / "calibration.pt"
    manifest = pack.with_suffix(".json")
    if not all(timely_receipt(path, deadline) for path in (pack, manifest)):
        raise ValueError("The stage 3 opening lacks its timely signed source pack")
    return pack, read(manifest)


def stage3_challenger_plan(work, state, original):
    from pruning_progressive_compact_challenger import new_training_stream_plan

    plan, stage, sources = new_training_stream_plan(work, state, original)
    audit_path = work / "protected_opening_layer_audit.json"
    frozen_path = work / "protected_opening_layer_audit_plan.json"
    if not all(timely_receipt(path, plan["deadline"]) for path in (audit_path, frozen_path)):
        raise ValueError("The stage 3 opening lacks its timely training-panel audit")
    audit, frozen = read(audit_path), read(frozen_path)
    subset = audit["variants"]["without_other_stages"]
    target = subset["pos_n"]
    if (audit["plan_sha256"] != recipe_digest(frozen) or frozen["source"] != state["checkpoint"]
            or frozen["deadline"] != plan["deadline"] or frozen["split"] != "train"
            or len(frozen["indices_sha256"]) != 2 or len(set(frozen["indices_sha256"])) != 2
            or type(target) is not int or not stage.target // 2 < target < stage.target
            or target != audit["group_counts"]["stage3_attention"] + audit["group_counts"]["stage3_other"]
            or audit["group_counts"]["other_stages"] != stage.target - target
            or not 0 < subset["pos_sum"] < math.inf or len(subset["panels"]) != 2
            or not all(row["wrong_to_correct"] > row["correct_to_wrong"] and row["near_boundary_mean_margin_delta"] > 0
                       for row in subset["panels"])):
        raise ValueError("The stage 3 subset did not qualify on both training panels")
    _, receipt = source_pack(work, plan["deadline"])
    if receipt["sha256"] != frozen["pack_sha256"] or receipt["source"] != plan["source"] or receipt["target"] != stage.target:
        raise ValueError("The stage 3 audit used a different archived opening")
    stage = replace(stage, cuts=OPENING_ONLY_CUTS, target=target)
    plan.update(stage=asdict(stage), checkpoint_every=stage.end - stage.start,
                early_control_holdout_every=2 * RECOVERY_INTERVAL, stage3_opening_audit_sha256=recipe_digest(audit),
                source_pack_sha256=receipt["sha256"], comparison_inputs=sources)
    return plan, stage, sources


def verify_stage3_calibration(work, plan, calibration, pack_path):
    source, receipt = source_pack(work, plan["deadline"])
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (digest != receipt["sha256"] or digest != calibration["parent_pack_sha256"]
            or digest != plan["source_pack_sha256"]
            or calibration["stage3_opening_audit_sha256"] != plan["stage3_opening_audit_sha256"]):
        raise ValueError("The stage 3 calibration changed its signed source pack")
    original = torch.load(source, mmap=True, weights_only=True, map_location="cpu")
    derived = torch.load(pack_path, mmap=True, weights_only=True, map_location="cpu")
    expected = {name: edit for name, edit in original["edits"].items() if name.startswith(STAGE3_PREFIX)}
    edits = derived["edits"]
    metadata = ("source", "budget", "risk_cap", "pruning_config", "exclude_groups", "training_screen", "layer_costs")
    if (edits.keys() != expected.keys() or original["layout"].keys() != derived["layout"].keys()
            or any(original[key] != derived[key] or derived[key] != calibration[key] for key in metadata)
            or derived["stats"] != calibration["initial_cut"] or derived["target"] != plan["stage"]["target"]
            or any(edits[name].keys() != edit.keys() or not all(torch.equal(value, edits[name][key]) for key, value in edit.items())
                   or not torch.equal(original["layout"][name], derived["layout"][name]) for name, edit in expected.items())):
        raise ValueError("The stage 3 calibration changed archived coordinates, scores or survivor reconstruction")
    measurement = read(work / "protected_opening_layer_audit.json")["variants"]["without_other_stages"]
    if (sum(edit["index"].numel() for edit in edits.values()) != measurement["pos_n"]
            or not math.isclose(derived["stats"]["pos_sum"], measurement["pos_sum"], rel_tol=1e-12)):
        raise ValueError("The stage 3 calibration changed the measured signed dose")


def stage3_cut_layers_match(cuts):
    return all(name.startswith(STAGE3_PREFIX) for row in cuts for name in row["layer_removed"])


def one_elevated_ce_gap(window, gaps, floor):
    """Keep enough absolute and paired headroom when one CE gap is above 0.0025."""
    ce = sorted(row["ce_gap"] for row in gaps)
    return (len(window) == len(ce) == 3 and ce[1] <= .002 and .0025 < ce[2] <= .0035
            and gaps[-1]["ce_gap"] <= .0025 and min(row["top1_gap"] for row in gaps) >= -.0015
            and min(row["top1"] for row in window) >= floor + .0007
            and sorted(row["top1"] for row in window)[1] >= floor + .001)


def accepted_width_pair(root, state, deadline, *, quality, prior_cuts=OPENING_ONLY_CUTS, allow_scope_reserve=False):
    """Qualify a width trial from one committed full-dose, same-parent pair."""
    from pruning_profile_study import matched_window
    from pruning_progressive_tail import paired_tail_endpoint

    proof = state.get("deadline_policy", {}).get("progressive", {})
    namespace, reason = proof.get("work"), state.get("reason")
    attempt = proof.get("attempt")
    scope_reserve = allow_scope_reserve and attempt == 1 and reason == "progressive_paired_holdout"
    if (prior_cuts not in (OPENING_ONLY_CUTS, STAGE3_PAIRED_CUTS, SHORT_CUTS, COMPACT_CUTS)
            or namespace not in (PROGRESSIVE_WORK[3], PROGRESSIVE_WORK[4]) or proof.get("stage3_only") is not True
            or attempt != 0 and not scope_reserve or reason not in ("progressive_paired_holdout", "progressive_fixed_mask_tail")
            or prior_cuts == COMPACT_CUTS and reason != "progressive_paired_holdout"):
        return None
    cycle = root / f"cycle_{state['cycle']:03d}"
    work = cycle / namespace
    floor, max_loss, total = quality
    try:
        if scope_reserve:
            from pruning_progressive_compact_dose import committed_compact_pair

            if committed_compact_pair(root, state, deadline, growth_margins=False, expected_cuts=prior_cuts,
                                      allow_scope_reserve=True) is None:
                return None
        stage = Stage(**proof["stage"])
        original = read(work / "progressive_plan.json")
        if (stage.cuts != prior_cuts or stage.lr != stage.floor_lr or original["stage"] != asdict(stage)
                or original["cycle"] != state["cycle"] or original["deadline"] != deadline
                or original["source"] != original["parent"] or original["parent"] != state["previous_checkpoint"]
                or original.get("candidate_first") is not True or original.get("continuous_compact_recovery") is not True
                or (original["min_top1"], original["max_loss"], original["total"]) != quality
                or protected_pruning_policy(original) != protected_pruning_policy(proof)
                or proof.get("live_stage2_max_count") != stage2_max_count(original, attempt)
                or any(original.get(key) != proof.get(key) for key in ("registration_sha256", "training_seed",
                                                                       "grad_accum_steps", "max_layer_cut_fraction"))
                or read(cycle / "accepted.json") != state
                or not committed_before(cycle, state, deadline, cutoff=deadline, filename=COMMIT, check_rename_time=True)):
            return None
        opening = read(work / f"progressive_attempt_{attempt}.json")
        if opening["plan_sha256"] != recipe_digest(original) or opening["stage"] != asdict(stage):
            return None
        decision, measure = opening, original
        if reason == "progressive_fixed_mask_tail":
            measure = read(work / "near_miss_primary/plan.json")
            decision = read(work / "near_miss_primary/result.json")
            if (opening["passed"] or measure["attempt"] != 0 or measure["parent"] != original["parent"]
                    or measure["sources"]["candidate"] != opening["candidate"]["checkpoint"]
                    or measure["primary_sha256"] != recipe_digest(opening) or proof["rescue_sha256"] != recipe_digest(measure)
                    or measure["lr"] != stage.lr or measure.get("training_seed") != original.get("training_seed", 0)
                    or measure.get("grad_accum_steps", 1) != original.get("grad_accum_steps", 1)
                    or measure.get("training_crop_scale") != original.get("training_crop_scale")):
                return None
        candidate, control = decision["candidate"], decision["control"]
        stage2_verified = (measure.get("stage2_live") is True if reason == "progressive_fixed_mask_tail"
                           else decision.get("stage2_scope_ok") is True)
        if proof.get("stage2_second_cut") is True and (original.get("stage2_second_cut") is not True
                or not stage2_verified or decision.get("stage2_net", 0) <= 0
                or decision.get("stage2_mask_net", 0) <= 0):
            return None
        net = decision["net"]
        mask_net = measure["mask_net"] if reason == "progressive_fixed_mask_tail" else decision["mask_net"]
        end = paired_tail_endpoint(measure, candidate) if reason == "progressive_fixed_mask_tail" else decision["endpoint"]
        if (decision["passed"] is not True or candidate["passed"] is not True or end != state["step"]
                or decision["plan_sha256"] != recipe_digest(measure) or recipe_digest(decision) != proof["decision_sha256"]
                or candidate["checkpoint"] != state["checkpoint"] or control["checkpoint"] != proof["control_checkpoint"]
                or net != state["net_removed"] or min(net, mask_net) < stage.minimum_net
                or max(net, mask_net) > stage.nominal_net or not 0 < state["live_weights"] < total):
            return None

        left, right = (arm["window"][-3:] for arm in (candidate, control))
        if ([row["step"] for row in left] != holdout_window(end) or [row["step"] for row in right] != holdout_window(end)
                or left[-1] != state["holdout"] or not all(row["evaluator"] == DETERMINISTIC_HOLDOUT
                   and 0 < row["loss"] <= RAW_LOSS_LIMIT and 0 < row["top1"] <= 1 and 0 < row["t"] < state["accepted_at"]
                   for row in (*left, *right))):
            return None
        by_step = {row["step"]: row for row in left}
        paired, gaps = matched_window(by_step, {row["step"]: row for row in right}, end)
        median_slack = .0002 if prior_cuts != OPENING_ONLY_CUTS else .0005
        ce_headroom = all(row["ce_gap"] <= .0025 for row in gaps) or (
            prior_cuts == SHORT_CUTS and one_elevated_ce_gap(left, gaps, floor)
        )
        top1 = sorted(row["top1"] for row in left)
        if (not recovery_window_passes(by_step, end, max_loss, floor) or not paired or gaps != decision["paired"]
                or top1[1] < floor + median_slack
                or not ce_headroom or any(row["top1_gap"] < -.003 for row in gaps)):
            return None
        if (prior_cuts == COMPACT_CUTS and (top1[0] < floor + .0005 or top1[1] < floor + .001
                or any(row["top1_gap"] < -.0015 for row in gaps))):
            return None
        return recipe_digest((state, decision))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def slower_width_reserve(root, state, deadline, *, quality):
    """Keep the accepted checkpoint and return to the proven width if pace did not improve."""
    proof = state.get("deadline_policy", {}).get("progressive", {})
    cuts = proof.get("stage", {}).get("cuts")
    if (proof.get("stage3_only") is not True or proof.get("attempt") != 0
            or cuts not in STAGE3_COMPACT_WIDTHS or state.get("reason") != "progressive_paired_holdout"):
        return None
    try:
        from pruning_progressive_compact_dose import committed_compact_pair

        pair = committed_compact_pair(root, state, deadline, growth_margins=False, expected_cuts=cuts)
        if pair is None:
            return None
        stage, original = pair
        incumbent_width = STAGE3_WIDTH_RESERVES.get(cuts)
        if (original.get("stage3_width_growth") is not True or original.get("incumbent_cuts") != incumbent_width
                or (original["min_top1"], original["max_loss"], original["total"]) != quality):
            return None
        baseline = read(root / f"cycle_{state['cycle'] - 1:03d}" / "accepted.json")
        before = Stage(**baseline["deadline_policy"]["progressive"]["stage"])
        witness = accepted_width_pair(root, baseline, deadline, quality=quality, prior_cuts=incumbent_width,
                                       allow_scope_reserve=original.get("use_stage2_scope_reserve") is True)
        if (witness is None or original.get("stage3_paired_predecessor_sha256") != witness
                or baseline["cycle"] != state["cycle"] - 1 or baseline["checkpoint"] != state["previous_checkpoint"]
                or baseline["step"] != stage.start or state["live_weights"] != baseline["live_weights"] - state["net_removed"]
                or replace(before, start=stage.start, cuts=cuts) != stage):
            return None
        scope_reserve = original.get("use_stage2_scope_reserve") is True
        pace = preceding_scope_pair(root, baseline, deadline) if scope_reserve else baseline
        if pace is None:
            return None
        seconds, before_seconds = state["cycle_compute_seconds"], pace["cycle_compute_seconds"]
        if 0 < seconds < math.inf and 0 < before_seconds < math.inf and (
            state["net_removed"] * before_seconds < 1.05 * pace["net_removed"] * seconds
        ):
            evidence = (state, witness, pace) if scope_reserve else (state, witness)
            return replace(before, start=state["step"]), recipe_digest(evidence)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass
    return None


def small_dose_headroom(top1, gaps, floor):
    """Qualify a 10% trial in the narrower band beyond ordinary dose admission."""
    ce = sorted(row["ce_gap"] for row in gaps)
    return (len(top1) == len(ce) == 3 and top1[0] >= floor + .0005 and top1[1] >= floor + .001
            and min(row["top1_gap"] for row in gaps) >= -.0015
            and ce[1] <= .0025 and .0025 < ce[2] <= .003 and gaps[-1]["ce_gap"] <= .0025)


def signed_dose_capacity(rows, kind, target, margin):
    return all(row.get(f"pos_{kind}_target") == target
               and type(spend := row.get(f"pos_{kind}_minimum_spend")) in (int, float)
               and 0 < row["pos_min_target_spend"] <= spend <= margin * min(row["pos_selection_cap"], SIGNED_BUDGET)
               for row in rows)


def interpolated_fixed_dose(rows, incumbent, measured, target, layer_limit):
    """Bound intermediate signed spend with the same absolute selection quotas."""
    for row in rows:
        low = row["pos_min_target_spend"]
        high = row.get("pos_larger_minimum_spend")
        observed_cap = row["pos_selection_cap"]
        if (row.get("pos_larger_target") != measured or row.get("layer_count_limit") != layer_limit
                or not all(type(value) in (int, float) and math.isfinite(value) for value in (low, high, observed_cap))
                or not 0 < low < high):
            return None
        cap = .65 * min(observed_cap, SIGNED_BUDGET) - 1e-12
        if cap <= low:
            return None
        if high > cap:
            # With fixed caps the selector filters one sorted cost order.
            # Its ascending marginal costs bound each prefix by this chord.
            within_cap = incumbent + math.floor((measured - incumbent) * (cap - low) / (high - low))
            target = min(target, within_cap)
    return target if target - incumbent >= math.ceil(incumbent / 20) else None


def repeated_fixed_scope_witness(root, state, deadline, stage, plan, limit, quality):
    """Use a directly accepted identical Stage 2 scope to substantiate a marginal repeat."""
    from pruning_progressive_compact_dose import committed_compact_pair

    from sparsify.pruning.reconstruction import stage2_cut_limit

    proof = state["deadline_policy"]["progressive"]
    if proof["attempt"] != 0:
        return None
    previous_cycle = state["cycle"] - 1
    earlier = read(root / f"cycle_{previous_cycle:03d}" / "accepted.json")
    earlier_proof = earlier["deadline_policy"]["progressive"]
    if (earlier["cycle"] != previous_cycle or earlier["checkpoint"] != state["previous_checkpoint"]
            or earlier["step"] != stage.start or not 0 < earlier["accepted_at"] < state["accepted_at"]
            or earlier["live_weights"] - state["live_weights"] != state["net_removed"]
            or earlier_proof.get("attempt") != 0 or earlier_proof.get("stage3_only") is not True
            or stage2_offsets(earlier_proof) != stage2_offsets(proof)):
        return None
    pair = committed_compact_pair(root, earlier, deadline, growth_margins=False, expected_cuts=stage.cuts)
    if pair is None:
        return None
    earlier_stage, earlier_plan = pair
    if (earlier["step"] != earlier_stage.end or replace(earlier_stage, start=stage.start) != stage
            or (earlier_plan["min_top1"], earlier_plan["max_loss"], earlier_plan["total"]) != quality
            or stage2_offsets(earlier_plan) != stage2_offsets(plan) or stage2_offsets(plan) != stage2_offsets(proof)
            or protected_pruning_policy(earlier_plan) != protected_pruning_policy(plan)
            or any(earlier_plan.get(key) != plan.get(key) for key in (
                "training_seed", "grad_accum_steps", "max_layer_cut_fraction", "live_stage2_cut_fraction",
                "registration_sha256", "early_control_holdout_every", "control_strict_window_only",
            )) or stage2_cut_limit(earlier_stage.target, earlier_plan["live_stage2_cut_fraction"],
                                  earlier_proof.get("live_stage2_max_count")) != limit):
        return None
    work = root / f"cycle_{previous_cycle:03d}" / earlier_proof["work"]
    decision = read(work / "progressive_attempt_0.json")
    window = sorted(row["top1"] for row in decision["candidate"]["window"])
    gaps = decision["paired"]
    if (decision.get("stage2_scope_ok") is not True or min(decision["stage2_net"], decision["stage2_mask_net"]) <= 0
            or len(window) != 3 or len(gaps) != 3 or window[0] < quality[0] + .0002 or window[1] < quality[0] + .0003
            or any(row["ce_gap"] > .0045 or row["top1_gap"] < -.0025 for row in gaps)):
        return None
    run = Path(earlier["checkpoint"]).parents[1]
    cuts = [row for _, row in complete_metric_lines((run / "metrics.jsonl").read_bytes()) if row["kind"] == "prune"]
    if ([row["step"] for row in cuts] != earlier_stage.cut_steps
            or any(row["pos_n"] != stage.target or row["neg_n"] or row["risk_cap"] != RISK_CAP for row in cuts)
            or any(row.get("stage2_limit") != limit for row in cuts[1:])
            or not signed_dose_capacity(cuts[1:], "larger", (6 * stage.target + 4) // 5, .65)):
        return None
    return recipe_digest((earlier, earlier_plan, decision, cuts))


def stage3_dose_probe(root, state, deadline, *, quality, bracket=False, sixty_percent=False, allow_scope_reserve=False,
                      fixed_stage2=False):
    """Qualify a larger dose using a committed pair and its observed signed capacity."""
    from pruning_progressive_compact_dose import committed_compact_pair

    from sparsify.pruning.reconstruction import stage2_cut_limit

    proof = state.get("deadline_policy", {}).get("progressive", {})
    cuts = proof.get("stage", {}).get("cuts")
    if proof.get("stage2_second_cut") is not True or proof.get("stage3_only") is not True or cuts not in STAGE3_COMPACT_WIDTHS:
        return None
    try:
        pair = committed_compact_pair(root, state, deadline, growth_margins=False, expected_cuts=cuts,
                                      allow_scope_reserve=allow_scope_reserve)
        if pair is None:
            return None
        prior, original = pair
        if (original["min_top1"], original["max_loss"], original["total"]) != quality:
            return None
        endpoint = Path(state["checkpoint"]).parents[1]
        rows = [row for _, row in complete_metric_lines((endpoint / "metrics.jsonl").read_bytes()) if row["kind"] == "prune"]
        if ([row["step"] for row in rows] != prior.cut_steps
                or any(row["pos_n"] != prior.target or row["neg_n"] or row["risk_cap"] != RISK_CAP for row in rows)):
            return None
        if fixed_stage2:
            limit = stage2_cut_limit(prior.target, original["live_stage2_cut_fraction"], proof.get("live_stage2_max_count"))
            if limit <= 0 or any(row.get("stage2_limit") != limit for row in rows[1:]):
                return None
        ceiling = effective_dose_ceiling(proof)
        decision = read(root / f"cycle_{state['cycle']:03d}" / proof["work"] / f"progressive_attempt_{proof['attempt']}.json")
        observations = decision["candidate"]["window"]
        window = sorted(row["top1"] for row in observations)
        gaps = decision["paired"]
        standard = len(gaps) == 3 and all(row["ce_gap"] <= .0025 and row["top1_gap"] >= -.0025 for row in gaps)
        if (decision.get("stage2_scope_ok") is not True or min(decision["stage2_net"], decision["stage2_mask_net"]) <= 0):
            return None
        incumbent = replace(prior, start=state["step"])
        old_target = original.get("incumbent_target")
        if (sixty_percent and state["step"] == prior.end and "stage3_dose_predecessor_sha256" in original
                and type(old_target) is int and 0 < 6 * old_target <= 5 * prior.target
                and len(window) == len(gaps) == 3 and window[0] >= quality[0] + .0005
                and window[1] >= quality[0] + .0012 and observations[-1]["top1"] >= quality[0] + .0015
                and all(row["ce_gap"] <= .0015 and row["top1_gap"] >= -.0015 for row in gaps)):
            target = (8 * prior.target + 4) // 5
            if (ceiling is None or target < ceiling) and signed_dose_capacity(rows[1:], "sixty_percent", target, .85):
                return replace(incumbent, target=target), incumbent, recipe_digest((state, original, rows, target))
        full_step = standard or one_elevated_ce_gap(observations, gaps, quality[0])
        fixed_scope_pair = (fixed_stage2 and not full_step and len(stage2_offsets(proof)) > 1 and state["step"] == prior.end
                            and len(window) == len(gaps) == 3
                            and all(row["ce_gap"] <= .0045 and row["top1_gap"] >= -.0025 for row in gaps))
        repeat_witness = None
        fixed_scope_headroom = fixed_scope_pair and window[0] >= quality[0] + .0002
        if (fixed_scope_pair and not fixed_scope_headroom
                and window[0] >= quality[0] + .0001 and window[1] >= quality[0] + .0005
                and observations[-1]["top1"] >= quality[0] + .0004):
            repeat_witness = repeated_fixed_scope_witness(root, state, deadline, prior, original, limit, quality)
            fixed_scope_headroom = repeat_witness is not None
        if not (full_step or fixed_scope_headroom or bracket and small_dose_headroom(window, gaps, quality[0])):
            return None
        for kind, factor, slack in (("wider", 7, .0008), ("larger", 6, .0003)):
            observed_target = (factor * prior.target + 4) // 5
            if (window[1] < quality[0] + slack
                    or kind == "wider" and (not standard or window[0] < quality[0] + .0003)):
                continue
            target = observed_target if full_step or fixed_scope_headroom else (11 * prior.target + 9) // 10
            if ceiling is not None and target >= ceiling:
                if not bracket or kind != "larger":
                    continue
                increment = (ceiling - prior.target) // 2
                if increment < math.ceil(prior.target / 20):
                    continue
                target = prior.target + increment
            spend_margin = .65 if fixed_scope_headroom else 1.
            interpolated = not signed_dose_capacity(rows[1:], kind, observed_target, spend_margin)
            if interpolated:
                if not (bracket and fixed_scope_headroom and kind == "larger"):
                    continue
                layer_limit = math.floor(original["max_layer_cut_fraction"] * prior.target)
                target = interpolated_fixed_dose(rows[1:], prior.target, observed_target, target, layer_limit)
                if target is None:
                    continue
            evidence = (state, original, rows)
            if target != observed_target:
                evidence += (ceiling, target)
            if fixed_stage2:
                evidence += (limit,)
            if repeat_witness is not None:
                evidence += (repeat_witness,)
            if interpolated:
                evidence += ("fixed_quota_signed_chord_v1",)
            return replace(incumbent, target=target), incumbent, recipe_digest(evidence)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass
    return None


def stage2_scope_probe(root, state, deadline, *, quality):
    """Admit one additional live Stage 2 slot at the last accepted width and dose."""
    from pruning_progressive_compact_dose import committed_compact_pair

    proof = state.get("deadline_policy", {}).get("progressive", {})
    cuts = proof.get("stage", {}).get("cuts")
    if proof.get("stage3_only") is not True or stage2_offsets(proof) != STAGE2_OPEN_OFFSETS or cuts not in STAGE3_COMPACT_WIDTHS:
        return None
    try:
        pair = committed_compact_pair(root, state, deadline, growth_margins=False, expected_cuts=cuts)
        if pair is None:
            return None
        stage, original = pair
        if ((original["min_top1"], original["max_loss"], original["total"]) != quality
                or stage2_offsets(original) != STAGE2_OPEN_OFFSETS):
            return None
        decision = read(root / f"cycle_{state['cycle']:03d}" / proof["work"] / "progressive_attempt_0.json")
        observations = decision["candidate"]["window"]
        gaps = decision["paired"]
        standard = len(gaps) == 3 and all(row["ce_gap"] <= .0025 and row["top1_gap"] >= -.0025 for row in gaps)
        if (decision.get("stage2_scope_ok") is not True or min(decision["stage2_net"], decision["stage2_mask_net"]) <= 0
                or sorted(row["top1"] for row in observations)[1] < quality[0] + .0003
                or not standard and not one_elevated_ce_gap(observations, gaps, quality[0])):
            return None
        return (replace(stage, start=state["step"]), recipe_digest((state, original, decision)),
                "stage3_dose_predecessor_sha256" in original)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None


def preceding_scope_pair(root, reserve, deadline):
    """Use the committed incumbent before the scope trial as the pace baseline."""
    proof = reserve["deadline_policy"]["progressive"]
    cycle = reserve["cycle"]
    plan = read(root / f"cycle_{cycle:03d}" / proof["work"] / "progressive_plan.json")
    ordinary = read(root / f"cycle_{cycle - 1:03d}" / "accepted.json")
    if (ordinary["cycle"] != cycle - 1 or ordinary["checkpoint"] != reserve["previous_checkpoint"]
            or reserve["live_weights"] != ordinary["live_weights"] - reserve["net_removed"]):
        return None
    quality = plan["min_top1"], plan["max_loss"], plan["total"]
    proposal = stage2_scope_probe(root, ordinary, deadline, quality=quality)
    if proposal is not None and proposal[:2] == (Stage(**proof["stage"]), plan.get("stage2_scope_predecessor_sha256")):
        return ordinary
    return None


def slower_dose_reserve(root, state, deadline, *, quality):
    """Retain the accepted weights when a larger signed dose loses throughput."""
    from pruning_progressive_compact_dose import committed_compact_pair

    proof = state.get("deadline_policy", {}).get("progressive", {})
    cuts = proof.get("stage", {}).get("cuts")
    if proof.get("stage2_second_cut") is not True or proof.get("stage3_only") is not True or cuts not in STAGE3_COMPACT_WIDTHS:
        return None
    try:
        pair = committed_compact_pair(root, state, deadline, growth_margins=False, expected_cuts=cuts)
        if pair is None:
            return None
        stage, original = pair
        if "stage3_dose_predecessor_sha256" not in original:
            return None
        baseline = read(root / f"cycle_{state['cycle'] - 1:03d}" / "accepted.json")
        witness = stage3_dose_probe(root, baseline, deadline, quality=quality,
                                    bracket=original.get("stage3_dose_bracket") is True,
                                    sixty_percent=original.get("stage3_sixty_percent_dose") is True,
                                    allow_scope_reserve=original.get("use_stage2_scope_reserve") is True,
                                    fixed_stage2=original.get("stage3_fixed_stage2_dose") is True)
        if (witness is None or baseline["cycle"] != state["cycle"] - 1 or baseline["checkpoint"] != state["previous_checkpoint"]
                or state["live_weights"] != baseline["live_weights"] - state["net_removed"]):
            return None
        offered, incumbent, digest = witness
        if stage != offered or original.get("incumbent_target") != incumbent.target or original["stage3_dose_predecessor_sha256"] != digest:
            return None
        scope_reserve = original.get("use_stage2_scope_reserve") is True
        pace = preceding_scope_pair(root, baseline, deadline) if scope_reserve else baseline
        if pace is None:
            return None
        current_seconds, baseline_seconds = state["cycle_compute_seconds"], pace["cycle_compute_seconds"]
        if 0 < current_seconds < math.inf and 0 < baseline_seconds < math.inf and (
            state["net_removed"] * baseline_seconds < 1.05 * pace["net_removed"] * current_seconds
        ):
            evidence = (state, digest, pace) if scope_reserve else (state, digest)
            return replace(incumbent, start=state["step"]), recipe_digest(evidence)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        pass
    return None
