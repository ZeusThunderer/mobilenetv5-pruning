"""Standard hooks: prune tick, defrost tick, holdout eval, density stats, checkpoint."""
import math
import time
from itertools import pairwise
from pathlib import Path

import torch

from ..models.params import density
from ..pruning.compensated_attenuation import (
    CompensatedAttenuation,
    attenuation_enabled,
    attenuation_offsets,
    attenuation_source,
    pending_reservation,
    recent_compensated_returns_enabled,
    recent_postmask_enabled,
)
from ..pruning.stage2_costs import MSFA_LAYERS
from . import checkpoint
from .checkpoint_format import (
    CUT_INTERVAL,
    DENSE_INTERVAL,
    DENSE_LAST_CUT,
    DENSE_STAGE2_OFFSETS,
    FINAL_OFFSETS,
    FINAL_SAFETY_TOP1,
    PROTECTED_WIDE_CUT_OFFSETS,
    RETURN_OFFSET,
)
from .evaluate import (
    AUDITED_RMSNORM_PATH,
    DETERMINISTIC_HOLDOUT,
    audited_rmsnorm_holdout_enabled,
    autotune_headroom,
    evaluate,
    evaluate_deterministic_holdout,
)
from .loop import Hook
from .recovery import COMPLETE_STEP, RECOVERY_DECISION, RECOVERY_INTERVAL, RecoveryGate

PANEL_CONSENSUS_STOP = "panel_consensus_stop"
STAGE2_ALLOCATION_STOP = "stage2_allocation_stop"
STAGE2_MASK_SHORTFALL = "stage2_mask_shortfall"


class BoundedNetShortfall(RuntimeError):
    """The remaining scheduled cuts cannot reach the branch's net removal floor."""


class Stage2MaskShortfall(BoundedNetShortfall):
    """The branch cannot retain enough Stage 2 removals after its last eligible cut."""


def stage_bounded_defrost(state, edits, *, attenuated=False):
    if getattr(getattr(state.cfg, "defrost", None), "repair_recent", False):
        victims = {i: (edits[item.name]["index"], edits[item.name]["value"])
                   for i, item in enumerate(state.prunables) if item.name in edits}
        state.defroster.stage_recent_victims(state.step, victims)
        if not attenuated and recent_postmask_enabled(state.cfg):
            state.defroster.capture_recent_gradient_prefix(state.collector, state.step, state.step)


def check_panel_consensus(state, logger, stats, *, screen, energy_cap=None):
    baseline_count = stats.pop("baseline_count", 0)
    baseline_agreeing = stats.pop("baseline_agreeing", 0)
    count = stats.get("pos_n", 0)
    agreeing = stats.get("panel_agreement_selected", 0)
    minimum = stats.get("pos_minimum_energy_penalty")
    selected = stats.get("pos_selection_energy_penalty")
    baseline_energy = stats.get("baseline_activation_penalty")
    reason = None
    if not stats:
        reason = "incomplete_panels"
    elif (count == stats["cut_target"] or energy_cap is not None) and (
        any(type(value) not in (int, float) or not 0 <= value < math.inf for value in (minimum, selected))
        or selected > minimum + 1e-12 * max(1., minimum)
        or energy_cap is not None and (
            stats.get("live_panel_consensus_energy_cap") != energy_cap or baseline_count != count
            or type(baseline_energy) not in (int, float) or not 0 <= baseline_energy < math.inf
            or selected > min(minimum, energy_cap * baseline_energy)
        )
    ):
        reason = "activation_energy"
    elif screen and (baseline_count != count or count <= 0 or 100 * (agreeing - baseline_agreeing) < count):
        reason = "agreement_gain"
    evidence = {"pos_minimum_energy_penalty": minimum, "pos_selection_energy_penalty": selected}
    if energy_cap is not None:
        evidence.update(baseline_activation_penalty=baseline_energy, live_panel_consensus_energy_cap=energy_cap)
    if reason is not None:
        evidence["reason"] = reason
        state.tracker[PANEL_CONSENSUS_STOP] = state.step
        state.stop = True
    if screen:
        logger.log(state.step, "panel_consensus_screen", baseline_count=baseline_count, consensus_count=count,
                   baseline_agreeing=baseline_agreeing, consensus_agreeing=agreeing, passed=reason is None, **evidence)
    elif reason is not None:
        logger.log(state.step, PANEL_CONSENSUS_STOP, passed=False, consensus_count=count,
                   consensus_agreeing=agreeing, **evidence)
    return reason is None


def validate_stage2_live_offsets(offsets, *, enabled, last_cut, extended=False):
    if enabled is not True:
        raise ValueError("Stage 2 live offsets require live Stage 2")
    if last_cut == DENSE_LAST_CUT:
        if (type(offsets) is not list or not offsets or any(type(offset) is not int for offset in offsets)
                or tuple(offsets) != (FINAL_OFFSETS if extended else DENSE_STAGE2_OFFSETS[:len(offsets)])):
            raise ValueError("Stage 2 live offsets must start at +102 and follow the first three registered cuts")
        return
    if (type(offsets) is not list or not offsets or offsets[0] != CUT_INTERVAL or type(last_cut) is not int
            or any(type(offset) is not int or not CUT_INTERVAL <= offset <= last_cut or offset % CUT_INTERVAL for offset in offsets)
            or any(left >= right for left, right in pairwise(offsets))):
        raise ValueError("Stage 2 live offsets must start at +132 and strictly increase along the registered cuts")


def prune_hook(logger, *, start=0, attenuation=False):
    def cut(state, *, stage2_layout=None):
        t0 = time.time()
        stage = None
        cap = getattr(state.cfg.prune, "max_rms_wdw", None)
        options = {} if cap is None else {"optimizer": state.optimizer, "max_rms_wdw": cap}
        if getattr(state.cfg.prune, "rms_backfill_cap", None) is not None:
            options["rms_backfill_cap"] = state.cfg.prune.rms_backfill_cap
        target = getattr(state.cfg.prune, "adaptive_cut_target", None)
        targets = getattr(state.cfg.prune, "cadence_targets", None)
        if targets is not None:
            index, remainder = divmod(state.step - start, DENSE_INTERVAL)
            if remainder or not 1 <= index < len(targets):
                raise ValueError("Live cut does not match the frozen ten-cut schedule")
            target = targets[index]
        if target is not None:
            options.update(optimizer=state.optimizer, adaptive_cut_target=target)
        method = getattr(state.cfg.prune, "bounded_method", None)
        limit_compensation = method == "curvature" and getattr(state.cfg.prune, "limit_compensation", False)
        project_compensation = getattr(state.cfg.prune, "project_compensation", False)
        localize_compensation = getattr(state.cfg.prune, "localize_compensation", False)
        if project_compensation and not limit_compensation:
            raise ValueError("Compensation projection requires the live curvature compensation limit")
        if method:
            from ..pruning.reconstruction import (
                BLOCK_METHODS,
                apply_edits,
                layer_cut_limit_matches,
                refresh_block_layout,
                select_edits,
                stage2_cut_limit,
                widen_row_cuts,
            )

            consensus = getattr(state.cfg.prune, "live_panel_consensus", False)
            energy_cap = getattr(state.cfg.prune, "live_panel_consensus_energy_cap", None)
            stage2_fraction = getattr(state.cfg.prune, "live_stage2_cut_fraction", None)
            stage2_maximum = getattr(state.cfg.prune, "live_stage2_max_count", None)
            layer_fraction = getattr(state.cfg.prune, "max_layer_cut_fraction", None)
            if stage2_fraction is not None and state.cfg.prune.every not in (64, DENSE_INTERVAL, CUT_INTERVAL):
                raise ValueError("A live stage 2 quota requires 64- or 132-update cut intervals or a protected ten-cut schedule")
            compare_consensus = consensus and state.step - start in (64, 128)
            if consensus and (not state.collector.panels_ready or state.collector.panel_half != 32):
                check_panel_consensus(state, logger, {}, screen=compare_consensus, energy_cap=energy_cap)
                return
            if state.collector.steps <= 0:
                raise ValueError("Bounded pruning requires fresh training gradients")
            window = None
            if getattr(state.cfg.prune, "bounded_budget_carry", False):
                steps = list(range(start, state.step, state.cfg.prune.every))
                previous = state.pruner.history[-len(steps):]
                if not steps or [row["step"] for row in previous] != steps:
                    raise ValueError("Signed budget carry requires the complete current cut history")
                window = len(steps) + 1, math.fsum(row["pos_sum"] for row in previous)
            row_cut_fraction = getattr(state.cfg.prune, "row_cut_fraction", None)
            row_options = {"row_cut_fraction": row_cut_fraction} if row_cut_fraction is not None else {}
            ranking = {key: True for key in ("emphasize_signed_strength", "minimize_signed_spend")
                       if getattr(state.cfg.prune, key, False)}
            margin = getattr(state.cfg.prune, "signed_spend_margin", 0.)
            if margin and not getattr(state.cfg.prune, "first_cut_only_spend_margin", False):
                ranking["signed_spend_margin"] = margin
            if getattr(state.cfg.prune, "live_activation_residual", False):
                ranking["activation_residual"] = True
            layout = state.channel_pairs
            costs = getattr(state, "reconstruction_layer_costs", None)
            if stage2_layout is not None:
                layout = {**layout, **stage2_layout}
                extra_costs = getattr(state, "stage2_layer_costs", None)
                costs = {**costs, **(extra_costs or dict.fromkeys(stage2_layout, 1.0))}
            if costs is not None:
                ranking["layer_costs"] = costs
            if consensus:
                ranking.update(live_panel_consensus=True, compare_panel_consensus=compare_consensus)
            if energy_cap is not None:
                ranking["live_panel_consensus_energy_cap"] = energy_cap
            if stage2_fraction is not None:
                ranking["live_stage2_cut_fraction"] = stage2_fraction
            msfa_fraction = getattr(state.cfg.prune, "live_msfa_cut_fraction", None)
            if msfa_fraction is not None:
                ranking["live_msfa_cut_fraction"] = msfa_fraction
            if stage2_maximum is not None:
                ranking["live_stage2_max_count"] = stage2_maximum
            if layer_fraction is not None:
                ranking["max_layer_cut_fraction"] = layer_fraction
            if (carry_ceiling := getattr(state.cfg.prune, "bounded_carry_ceiling", None)) is not None:
                ranking["carry_ceiling"] = carry_ceiling
            refresh = getattr(state.cfg.prune, "refresh_reconstruction", False)
            rank_samples = getattr(state.cfg.prune, "reconstruction_rank_samples", None)
            if rank_samples is not None:
                if method != "curvature" or not refresh or not ranking.get("activation_residual"):
                    raise ValueError("Refreshed ranking requires live activation curvature and compensation")
                layout = refresh_block_layout(state.model, layout, state.reconstruction_inputs, samples=rank_samples,
                                              dtype=torch.float16 if state.scaler is not None else torch.bfloat16)
            edits, st = select_edits(state, layout, target,
                                     state.cfg.prune.bounded_risk_cap, block=method in BLOCK_METHODS,
                                     curvature=method == "curvature", budget_window=window,
                                     **row_options, **ranking)
            row_maximum = getattr(state.cfg.prune, "row_cut_fraction_max", None)
            carry_multiplier = getattr(state.cfg.prune, "bounded_budget_carry_multiplier", None)
            shortfall = st["cut_target"] - st["pos_n"]
            if row_maximum is not None and st["pos_n"] < st["cut_target"]:
                def select(fraction):
                    return select_edits(state, layout, target,
                                        state.cfg.prune.bounded_risk_cap, block=True, curvature=True,
                                        budget_window=window, row_cut_fraction=fraction, **ranking)

                edits, st = widen_row_cuts(edits, st, row_cut_fraction, row_maximum, select)
                if carry_multiplier is not None and st["pos_n"] < st["cut_target"]:
                    wider, stats = select_edits(state, layout, target,
                                                state.cfg.prune.bounded_risk_cap, block=True, curvature=True,
                                                budget_window=window, row_cut_fraction=row_maximum,
                                                carry_multiplier=carry_multiplier, **ranking)
                    if stats["pos_n"] > st["pos_n"]:
                        edits, st = wider, {**stats, "row_cut_base_shortfall": shortfall,
                                           "pos_carry_multiplier": carry_multiplier}
            backfill = {}
            panel_floor = None if consensus or stage2_fraction is not None else getattr(state.cfg.prune, "live_panel_floor", None)
            if panel_floor is not None and st["pos_n"] < st["cut_target"] and state.collector.panels_ready:
                panel_row = {"row_cut_fraction": row_maximum} if row_maximum is not None else row_options
                carry = {"carry_multiplier": carry_multiplier} if carry_multiplier is not None else {}
                panel_edits, panel_stats = select_edits(
                    state, layout, target, state.cfg.prune.bounded_risk_cap,
                    block=True, curvature=True, budget_window=window, live_panel_floor=panel_floor,
                    **panel_row, **ranking, **carry,
                )
                if panel_stats["pos_n"] > st["pos_n"]:
                    edits, st = panel_edits, panel_stats
                    backfill["live_panel_floor"] = panel_floor
                    if row_maximum is not None:
                        st["row_cut_base_shortfall"] = shortfall
                    if carry_multiplier is not None:
                        st["pos_carry_multiplier"] = carry_multiplier
            caps = () if consensus or stage2_fraction is not None else getattr(state.cfg.prune, "bounded_risk_backfill_caps", ())
            if caps and st["pos_n"] < st["cut_target"]:
                original_shortfall = st["cut_target"] - st["pos_n"]
                risk_row = {"row_cut_fraction": row_maximum} if row_maximum is not None else row_options
                carry = {"carry_multiplier": carry_multiplier} if carry_multiplier is not None else {}
                for risk in caps:
                    wider, measured = select_edits(
                        state, layout, target, risk,
                        block=True, curvature=True, budget_window=window, **risk_row, **ranking, **carry,
                    )
                    if measured["pos_n"] > st["pos_n"]:
                        edits, st = wider, {**measured, "risk_backfill_base_shortfall": original_shortfall}
                        backfill = {}
                        if row_maximum is not None:
                            st["row_cut_base_shortfall"] = shortfall
                        if carry_multiplier is not None:
                            st["pos_carry_multiplier"] = carry_multiplier
                    if st["pos_n"] == st["cut_target"]:
                        break
            if consensus and not check_panel_consensus(state, logger, st, screen=compare_consensus, energy_cap=energy_cap):
                return
            budget_limit = st.get("pos_selection_cap", st["budget_pos"]) if window else None
            if layer_fraction is not None and not layer_cut_limit_matches(st, layer_fraction, st["cut_target"], edits):
                raise ValueError("Live curvature selection exceeded its layer cut limit")
            if stage2_fraction is not None:
                interval = state.cfg.prune.every
                quota = stage2_cut_limit(target, stage2_fraction, stage2_maximum)
                limit = state.pruner.budget_pos if budget_limit is None else budget_limit
                if st["neg_n"] or st["pos_n"] > 0 and not 0 < st["pos_sum"] <= limit:
                    raise ValueError("Live stage 2 selection differs from the verified signed budget")
                allocated = sum(edit["index"].numel() for name, edit in edits.items() if name.startswith("blocks.2."))
                within_quota = (st.get("live_stage2_cut_fraction") == stage2_fraction and st.get("stage2_limit") == quota
                                and type(st.get("stage2_count")) is int and st["stage2_count"] == allocated
                                and allocated <= min(quota, st["pos_n"]))
                if msfa_fraction is not None:
                    count = sum(edit["index"].numel() for name, edit in edits.items() if name in MSFA_LAYERS)
                    cap = math.floor(target * msfa_fraction)
                    if count > cap or (st.get("msfa_count"), st.get("msfa_limit")) != (count, cap):
                        raise ValueError("Invalid combined MSFA pointwise selection")
                added_slots = getattr(state.cfg.prune, "stage2_live_offsets", ())[1:]
                if state.step - start in (interval, 2 * interval) or interval == DENSE_INTERVAL and state.step - start in added_slots:
                    passed = (within_quota and st["pos_n"] == target
                              and (msfa_fraction is not None or state.step - start not in added_slots or allocated > 0))
                    logger.log(state.step, "stage2_allocation_screen", target_count=target, selected_count=st["pos_n"],
                               stage2_count=st.get("stage2_count"), stage2_limit=quota, passed=passed)
                    if not passed:
                        state.stop = True
                        state.tracker[STAGE2_ALLOCATION_STOP] = state.step
                        return
                elif not within_quota:
                    raise ValueError("Live stage 2 selection exceeded its quota")
            if ranking.get("activation_residual"):
                st["selection_sec"] = time.time() - t0
            if rank_samples is not None:
                st["reconstruction_rank_samples"] = rank_samples
            elif refresh:
                layout = refresh_block_layout(state.model, layout, state.reconstruction_inputs,
                                              dtype=torch.float16 if state.scaler is not None else torch.bfloat16)
            if refresh:
                st["reconstruction_refresh_layers"] = len(layout)
            if attenuation:
                if getattr(state, "compensated_attenuation", None) is not None or state.removed_since_defrost:
                    raise ValueError("Cannot stage a cut before the preceding pruning slot finishes")
                stage = CompensatedAttenuation.stage(
                    state, layout, edits, st, source=attenuation_source(state), budget_limit=budget_limit, **backfill,
                )
            else:
                apply_edits(state, layout, edits, st, method, budget_limit=budget_limit,
                            limit_compensation=limit_compensation, project_compensation=project_compensation,
                            localize_compensation=localize_compensation, **backfill)
            stage_bounded_defrost(state, edits, attenuated=stage is not None)
            st.update(step=state.step, method=method)
            if stage is None:
                state.pruner.history.append(dict(st))
        else:
            st = dict(state.pruner(state.halt, state.collector, step=state.step, **options))
        st["sec"] = time.time() - t0
        state.halt.tick()
        removed = st["pos_n"] + st["neg_n"]
        if stage is None:
            state.removed_since_defrost += removed
        pc = state.cfg.prune
        if getattr(pc, "fresh_window", False):
            st["collector_steps"] = state.collector.steps
            if removed or "adaptive_cut_target" in options:
                state.collector.reset()
        if getattr(pc, "target_compression", None):
            total = sum(p.numel() for p in state.halt.params)
            alive = total - state.halt.n_pruned()
            ticks_left = max((pc.target_step - state.step) // pc.every, 1)
            ratio = state.defroster.ratio if state.defroster is not None else 0.0
            st["scale"] = state.pruner.retarget(alive, round(total / pc.target_compression), ticks_left,
                                                removed, ratio)
            st["budget_pos"], st["budget_neg"], st["alive"] = state.pruner.budget_pos, state.pruner.budget_neg, alive
        if stage is not None:
            st.update(attenuation_digest=stage.digest, applied_step=None)
            state.pruner.history.append(dict(st))
            state.compensated_attenuation = stage
            logger.log(state.step, "prune_staged", selection_step=state.step, attenuation_digest=stage.digest,
                       planned_count=st["pos_n"], planned_signed_spend=st["pos_sum"])
        else:
            logger.log(state.step, "prune", **{k: v for k, v in st.items() if k != "step"})

    def fn(state):
        prune = state.cfg.prune
        if (not getattr(prune, "enable_stage2_live", False)
                or state.step - start not in getattr(prune, "stage2_live_offsets", (CUT_INTERVAL,))):
            return cut(state)
        layout = getattr(state, "stage2_live_layout", None)
        if not layout:
            raise ValueError("The live Stage 2 cut requires the verified supplemental layout")
        excluded = state.pruner.exclude
        state.pruner.exclude = tuple(slot for slot in excluded if slot not in state.stage2_live_slots)
        try:
            return cut(state, stage2_layout=layout)
        finally:
            state.pruner.exclude = excluded

    return fn


def compensated_attenuation_hook(logger):
    def fn(state):
        stage = getattr(state, "compensated_attenuation", None)
        if stage is None:
            return
        reservation = pending_reservation(state.pruner.history)
        stage.verify_pending(state, reservation)
        start = time.monotonic()
        event = stage.apply_due(state)
        if event is None:
            return
        fraction = event["fraction"]
        logger.log(state.step, "prune_attenuation", selection_step=event["selection_step"],
                   attenuation_digest=stage.digest, fraction=fraction, sec=time.monotonic() - start)
        if fraction == 1.:
            if recent_postmask_enabled(state.cfg):
                state.defroster.capture_recent_gradient_prefix(state.collector, event["selection_step"], state.step)
            if recent_compensated_returns_enabled(state.cfg):
                state.defroster.recent_compensation = stage.capture_return_compensation(state.collector)
            state.removed_since_defrost += event["n"]
            reservation["applied_step"] = state.step
            state.compensated_attenuation = None
            logger.log(state.step, "prune", selection_step=event["selection_step"],
                       **{k: v for k, v in reservation.items() if k != "step"})
    return fn


def stage2_mask_shortfall(cuts, returns, start, offsets):
    """Use the completed mask edits as an upper bound after the last Stage 2 cut."""
    if len(offsets) < 2 or not returns or len(returns) != len(cuts):
        return None
    interval = offsets[0]
    last_step = start + (len(cuts) - 1) * interval + RETURN_OFFSET
    if last_step < start + offsets[-1] + RETURN_OFFSET:
        return None
    aggregate = tuple(offsets) == FINAL_OFFSETS
    removed = {}
    restored = 0
    for index, (cut, ret) in enumerate(zip(cuts, returns, strict=True)):
        offset = index * interval
        step = start + offset
        count = cut.get("stage2_count", 0 if index == 0 else None)
        gross = cut.get("pos_n")
        stage2_restored = ret.get("stage2_restored")
        if (cut.get("step") != step or ret.get("step") != step + RETURN_OFFSET or ret.get("recent_cut_step") != step
                or type(count) is not int or type(gross) is not int or not 0 <= count <= gross
                or (offset not in offsets and count != 0) or (not aggregate and offset in offsets[1:] and count == 0)
                or type(ret.get("restored")) is not int or type(stage2_restored) is not int
                or not 0 <= stage2_restored <= ret["restored"]):
            return None
        removed[offset] = count
        restored += stage2_restored
    minimum = (sum(removed[offset] for offset in offsets[:-1]) if interval == DENSE_INTERVAL else removed[offsets[0]]) + 1
    if aggregate:
        minimum = 1
    maximum = sum(removed.values()) - restored
    if maximum < minimum:
        return {"step": last_step, "kind": STAGE2_MASK_SHORTFALL, "maximum_stage2_mask_net": maximum,
                "minimum_stage2_mask_net": minimum}
    return None


def defrost_hook(logger, *, recent_offset=None, postmask=False, compensated=False, stage2_offsets=(), start=0):
    def msfa_halted(state):
        return int(torch.stack([torch.count_nonzero(state.halt.masks[i]) for i, item in enumerate(state.prunables)
                                if item.name in MSFA_LAYERS]).sum())

    def stage2_halted(state):
        masks = [state.halt.masks[index] for index, item in enumerate(state.prunables) if item.name.startswith("blocks.2.")]
        if not masks:
            raise ValueError("Stage 2 retention requires its pruning mask inventory")
        return int(torch.stack([torch.count_nonzero(mask) for mask in masks]).sum())

    def fn(state):
        if getattr(state, "compensated_attenuation", None) is not None:
            raise ValueError("Defrost would interrupt pending compensated attenuation")
        recent = ({"recent_cut_step": state.step - recent_offset, "recent_postmask_gradients": postmask,
                   "recent_compensated_returns": compensated}
                  if recent_offset is not None else {})
        before = stage2_halted(state) if stage2_offsets else None
        msfa_before = msfa_halted(state) if tuple(stage2_offsets) == FINAL_OFFSETS else None
        training = getattr(getattr(state, "cfg", None), "train", None)
        repair = getattr(training, "cadence_repair", False) and state.step == training.collect_until_step
        pending = state.defroster.pending_recent if repair else None
        st = state.defroster(state.halt, state.collector, state.optimizer, state.removed_since_defrost,
                             step=state.step, **recent)
        state.removed_since_defrost = 0
        if pending is not None:
            from ..pruning.cadence_repair import arm_repair

            arm_repair(state, pending)
        if before is not None:
            restored = before - stage2_halted(state)
            if not 0 <= restored <= st["restored"]:
                raise ValueError("Stage 2 defrost changed its mask outside the recorded return count")
            st["stage2_restored"] = restored
            if msfa_before is not None:
                st["msfa_restored"] = msfa_before - msfa_halted(state)
                if not 0 <= st["msfa_restored"] <= st["restored"] - restored:
                    raise ValueError("MSFA returns exceed the recorded defrost count")
        logger.log(state.step, "defrost", **{k: v for k, v in st.items() if k != "step"})
        if stage2_offsets and state.step >= start + stage2_offsets[-1] + RETURN_OFFSET:
            cuts = _bounded_history(state.pruner.history, start, state.step)
            returns = _bounded_history(state.defroster.history, start, state.step)
            if cuts and returns and (stop := stage2_mask_shortfall(tuple(cuts.values()), tuple(returns.values()),
                                                                   start, stage2_offsets)) is not None:
                logger.log(state.step, STAGE2_MASK_SHORTFALL,
                           maximum_stage2_mask_net=stop["maximum_stage2_mask_net"],
                           minimum_stage2_mask_net=stop["minimum_stage2_mask_net"])
                raise Stage2MaskShortfall("The frozen Stage 2 mask cannot retain the required removals")
    return fn


def _bounded_history(history, start, step, *, schedule=None):
    if not isinstance(history, list):
        return None
    rows = {}
    previous = start - 1
    for row in history:
        when = row.get("step") if isinstance(row, dict) else None
        if type(when) is not int:
            return None
        if not start <= when <= step or (schedule is not None and not schedule.due(when)):
            continue
        if when <= previous:
            return None
        rows[when] = row
        previous = when
    return rows


def _bounded_net_guard(logger, cuts, prune, defrost, target, minimum, *, exact_return_ratio=None, targets=None):
    limits = targets if targets is not None else [target] * len(cuts)

    def fn(state):
        step = state.step
        if not (prune.due(step) or (defrost is not None and defrost.due(step))):
            return
        # The first cut is applied at branch creation. Later cuts run in the prune hook.
        completed = cuts[:(step - cuts.start) // cuts.step + 1]
        removed = _bounded_history(state.pruner.history, cuts.start, step)
        if removed is None or removed.keys() != set(completed):
            return
        gross = 0
        completed_net = 0
        for index, row in enumerate(removed.values()):
            positive = row.get("pos_n")
            negative = row.get("neg_n")
            if type(positive) is not int or not 0 <= positive <= limits[index] or type(negative) is not int or negative != 0:
                return
            gross += positive
            if exact_return_ratio is not None:
                completed_net += positive - round(positive * exact_return_ratio)

        restored = 0
        if defrost is not None and exact_return_ratio is None:
            returned = _bounded_history(state.defroster.history, cuts.start + 1, step, schedule=defrost)
            if returned is None:
                return
            # Defroster leaves no history entry for a zero-target no-op.
            for row in returned.values():
                count = row.get("restored")
                limit = row.get("target", count)
                if type(count) is not int or type(limit) is not int or not 0 <= count <= limit:
                    return
                restored += count

        remaining = limits[len(completed):]
        if exact_return_ratio is None:
            maximum = gross - restored + sum(remaining)
        else:
            # Recent-victim qualification requires every configured return in full.
            maximum = completed_net + sum(n - round(n * exact_return_ratio) for n in remaining)
        if maximum < minimum:
            logger.log(step, "bounded_net_shortfall", maximum_net=maximum, minimum_net=minimum)
            raise BoundedNetShortfall(f"Bounded pruning maximum net {maximum} is below minimum {minimum}")
    return fn


def eval_hook(logger, evals: dict, run_dir: Path | None = None, *, save_best: bool = False, patience: int = 0,
              min_delta: float = 0.0, metric: str = "top1", max_holdout_loss=None, min_holdout_top1=None,
              guard_at_start: bool = True, recovery: RecoveryGate | None = None, start: int = 0, every: int = 0,
              prepare_compiled_eval: bool = False, deterministic_holdout_start: int | None = None,
              early_holdout_every: int | None = None, early_holdout_until_step: int | None = None,
              rmsnorm_bypass: bool = False, stage_checkpoint_at: int | None = None):
    """Evaluate every split in `evals` (name → batches factory; the first one is the primary, normally holdout).

    Logs top-1/top-5/loss per split, `gap` = train10pc − holdout top-1, density. With `track=True` (periodic
    calls) it also keeps the best primary `metric` (`top1`: higher is better, `loss`: lower is better):
    `save_best` hard-links that step's checkpoint as `*_best`; `patience` > 0 stops training after that many evals
    without an improvement of `min_delta`.
    `guard_at_start=False` records finite post-cut damage without stopping before recovery; periodic safety
    limits and nonfinite-value checks remain active.
    A recovery gate saves and stops at the first eligible pass. Dynamic extensions also save a terminal
    trend decision. The retained holdout history follows the checkpoint on resume.
    """
    assert metric in ("top1", "loss"), metric
    if recovery is not None and (run_dir is None or "holdout" not in evals or every <= 0):
        raise ValueError("Recovery requires a checkpoint directory, a holdout loader and a positive eval_every")
    dynamic_recovery = recovery is not None and recovery.max_steps is not None
    if dynamic_recovery and every != RECOVERY_INTERVAL:
        raise ValueError("Dynamic recovery requires holdout every 250 steps")
    primary = next(iter(evals))
    better = (lambda v, best: v >= best + min_delta) if metric == "top1" else (lambda v, best: v <= best - min_delta)
    early_until = deterministic_holdout_start if early_holdout_until_step is None else early_holdout_until_step

    def fn(state, track: bool = True):
        nonlocal prepare_compiled_eval
        if (track and early_holdout_every is not None and early_until is not None
                and state.step < early_until and (state.step - start) % early_holdout_every):
            return
        if prepare_compiled_eval:
            autotune_headroom(3.0, str(state.device))
            prepare_compiled_eval = False
        if track and state.step == stage_checkpoint_at:
            checkpoint.start_terminal_payload(state, run_dir)
        res = {}
        evaluate_options = {"amp_dtype": torch.float16} if getattr(state, "precision", "bf16") == "fp16" else {}
        for name, batches_fn in evals.items():
            t0 = time.time()
            eager = name == "holdout" and deterministic_holdout_start is not None and state.step >= deterministic_holdout_start
            evaluator = evaluate_deterministic_holdout if eager else evaluate
            model = state.model if eager else state.fwd
            fast = eager and rmsnorm_bypass
            options = {**evaluate_options, "rmsnorm_bypass": True} if fast else evaluate_options
            r = evaluator(model, batches_fn(), **options)
            res[name] = r
            evidence = {"evaluator": DETERMINISTIC_HOLDOUT} if eager else {}
            if fast:
                evidence["forward_path"] = AUDITED_RMSNORM_PATH
            logger.log(state.step, name, top1=r["top1"], top5=r["top5"], loss=r["loss"], sec=time.time() - t0, **evidence)
        if "train10pc" in res and "holdout" in res:
            logger.log(state.step, "gap", top1=res["train10pc"]["top1"] - res["holdout"]["top1"],
                       loss=res["holdout"]["loss"] - res["train10pc"]["loss"])
        if (track and state.step == deterministic_holdout_start
                and getattr(getattr(state, "defroster", None), "cadence_repair", None) is not None):
            from ..pruning.cadence_repair import complete_repair

            complete_repair(state, res["holdout"], logger)
        logger.log(state.step, "sparsity", **density(state.prunables))
        holdout = res.get("holdout")
        invalid = holdout is not None and (
            not math.isfinite(holdout["loss"]) or not math.isfinite(holdout["top1"])
        )
        exceeded = holdout is not None and (
            (max_holdout_loss is not None and holdout["loss"] > max_holdout_loss)
            or (min_holdout_top1 is not None and holdout["top1"] < min_holdout_top1)
        )
        safety_stop = holdout is not None and (invalid or ((track or guard_at_start) and exceeded))
        if safety_stop:
            state.stop = True
            logger.log(state.step, "safety_stop", loss=holdout["loss"], top1=holdout["top1"])
            print("safety stop: holdout limit crossed; checkpoint on exit", flush=True)
            if run_dir is not None and checkpoint.exists(run_dir, state.step) is None:
                checkpoint.save(state, run_dir, keep_last=state.cfg.train.keep_last)
        recovered = False
        recovery_terminal = False
        if recovery is not None and not safety_stop:
            history_size = 4 if dynamic_recovery else 2
            history = [row for row in state.tracker.get("recovery_holdout", [])
                       if start <= row["step"] < state.step][-history_size:]
            history.append({"step": state.step, "loss": holdout["loss"], "top1": holdout["top1"]})
            state.tracker["recovery_holdout"] = history
            results = {row["step"]: row for row in history}
            if dynamic_recovery and track:
                decision = recovery.decision(results, start, state.step, every)
                if decision is not None:
                    logger.log(state.step, RECOVERY_DECISION, **decision)
                    recovered = decision["status"] == "passed"
                    recovery_terminal = decision["status"] != "continue"
                    if recovery_terminal:
                        state.tracker[RECOVERY_DECISION] = decision
                        state.stop = True
            elif track:
                recovered = recovery.passes(results, start, state.step, every)
            if recovered:
                state.tracker[COMPLETE_STEP] = state.step
                state.stop = True
                logger.log(state.step, "recovery_stop", loss=holdout["loss"], top1=holdout["top1"])
                print(f"recovery complete at step {state.step}; checkpoint on exit", flush=True)
        if not track:
            return
        tr, v = state.tracker, res[primary][metric]
        if tr["best"] is None or better(v, tr["best"]):
            tr.update(best=v, best_step=state.step, bad=0)
            if save_best and run_dir is not None:
                path = checkpoint.exists(run_dir, state.step) or checkpoint.save(state, run_dir,
                                                                                 keep_last=state.cfg.train.keep_last)
                checkpoint.tag(path, "best", unique=True)
        else:
            tr["bad"] += 1
        logger.log(state.step, "tracker", best=tr["best"], best_step=tr["best_step"], bad=tr["bad"])
        if (recovered or recovery_terminal) and checkpoint.exists(run_dir, state.step) is None:
            # A bounded rejection can immediately seed a fixed-mask recovery.
            bounded_parent = bool(getattr(getattr(state.cfg, "prune", None), "bounded_pack", None))
            checkpoint.save(state, run_dir, keep_last=state.cfg.train.keep_last, cache_for_next_branch=bounded_parent)
        if patience and tr["bad"] >= patience:
            print(f"early stop: no holdout {metric} improvement ≥ {min_delta} for {patience} evals "
                  f"(best {tr['best']:.4f} at step {tr['best_step']})", flush=True)
            state.stop = True
    return fn


def ckpt_hook(run_dir: Path, keep_last: int):
    def fn(state):
        if checkpoint.exists(run_dir, state.step) is None:  # the eval hook may have saved this step already
            checkpoint.save(state, run_dir, keep_last=keep_last)
    return fn


def standard_hooks(state, logger, run_dir: Path, evals: dict | None = None, *, start: int = 0,
                   terminal_step: int | None = None) -> list[Hook]:
    """Build periodic hooks. Bounded mask updates use the original branch start."""
    c = state.cfg
    guarded = any(getattr(c.train, key, None) is not None for key in ("max_holdout_loss", "min_holdout_top1"))
    if guarded and (not evals or "holdout" not in evals or c.train.eval_every <= 0):
        raise ValueError("Holdout safety limits require a holdout loader and a positive eval_every")
    recovery = getattr(c.train, "recovery", None)
    recovery_prefix = getattr(c.train, "recovery_prefix", None)
    recovery_start = start if recovery_prefix is None else recovery_prefix.start
    if recovery is not None:
        if not evals:
            raise ValueError("Recovery requires a holdout loader")
        recovery = RecoveryGate(**vars(recovery))
        decision = state.tracker.get(RECOVERY_DECISION)
        if state.tracker.get(COMPLETE_STEP) == state.step or (
            decision is not None and decision["offset"] == state.step - recovery_start - recovery.trend_offset
        ):
            state.stop = True
    phase = start if recovery is not None or getattr(c.train, "eval_relative", False) else 0
    deterministic = getattr(c.train, "deterministic_recovery_holdout", False)
    if type(deterministic) is not bool:
        raise ValueError("deterministic_recovery_holdout must be a boolean")
    witness_start = getattr(c.train, "deterministic_recovery_holdout_start", None)
    if witness_start is not None and not deterministic:
        raise ValueError("A deterministic recovery start requires deterministic holdout evaluation")
    deterministic_start = None
    if deterministic:
        anchors = [step for key in ("fixed_recovery_average_start", "moving_recovery_average_start")
                   if (step := getattr(c.train, key, None)) is not None]
        every = c.train.eval_every
        if (len(anchors) != 1 or type(anchors[0]) is not int or not evals or "holdout" not in evals
                or every <= 0 or every != getattr(c.train, "recovery_weight_average_every", None)
                or (anchors[0] - phase) % every):
            raise ValueError("Deterministic recovery holdout requires an explicit averaging anchor on the holdout cadence")
        deterministic_start = anchors[0] + every
        if witness_start is not None:
            if (type(witness_start) is not int or witness_start < deterministic_start
                    or (witness_start - phase) % every):
                raise ValueError("Deterministic recovery must start on a holdout after weight averaging begins")
            deterministic_start = witness_start
    early_holdout_every = getattr(c.train, "early_holdout_every", None)
    early_holdout_until = getattr(c.train, "early_holdout_until_step", None)
    if early_holdout_until is not None and early_holdout_every is None:
        raise ValueError("An explicit early holdout boundary requires an early cadence")
    if early_holdout_every is not None:
        t = c.train
        checkpoint_every = t.ckpt_every
        steps = getattr(t, "steps", None)
        staged_end = getattr(t, "staged_endpoint", None)
        average_start = getattr(t, "fixed_recovery_average_start", None)
        every = RECOVERY_INTERVAL
        end = start + steps if type(steps) is int else None
        cadence_boundary = witness_start if early_holdout_until is None else early_holdout_until
        decision_end = cadence_boundary + 2 * every if type(cadence_boundary) is int else None
        decay_start = getattr(c.optim, "recovery_start_step", None)
        keep_last = getattr(t, "keep_last", None)
        staged_direct = (
            end is not None and decision_end == end and type(staged_end) is int
            and staged_end in (end - 2 * every, end - every) and type(keep_last) is int and keep_last >= 2
            and c.optim.schedule == "linear_tail_recovery" and type(decay_start) is int
            and average_start == decay_start + every == end - 4 * every
            and getattr(c.optim, "recovery_decay_steps", None) == end - decay_start
        )
        direct_window = staged_direct or (staged_end is None and end == decision_end)
        # A compact candidate may use the last two intervals of its frozen LR
        # schedule. Its reference keeps that schedule at either staged endpoint.
        compact_window = (
            end is not None and decision_end == end - 2 * every
            and c.optim.schedule == "linear_tail_recovery"
            and average_start == cadence_boundary - every == decay_start
            and (staged_end is None or type(staged_end) is int and staged_end in (decision_end, end - every))
        )
        recovered_control = (
            end is not None and staged_end is None and c.optim.schedule == "constant" and c.optim.warmup_steps <= start
            and average_start in (start + every, start + 2 * every) and cadence_boundary == average_start + every
            and witness_start in (cadence_boundary, cadence_boundary + every, cadence_boundary + 2 * every)
            and end - witness_start in (5 * every, 6 * every)
        )
        compact_anchors = (start + every, start + 2 * every, *(
            start + ((offset + RETURN_OFFSET) // every + 1) * every for offset in PROTECTED_WIDE_CUT_OFFSETS
        ))
        if early_holdout_until is not None and not recovered_control and (
            not compact_window or average_start not in compact_anchors
            or getattr(c.optim, "recovery_decay_steps", None) != end - decay_start
            or type(witness_start) is not int or witness_start not in (cadence_boundary + every, cadence_boundary + 2 * every)
            or witness_start + 2 * every != (end if staged_end is None else staged_end)
        ):
            raise ValueError("Extended control safety checks require a registered compact cadence and its terminal window")
        if (type(early_holdout_every) is not int or early_holdout_every != 2 * RECOVERY_INTERVAL
                or t.eval_every != RECOVERY_INTERVAL or not evals or set(evals) != {"holdout"}
                or any(component is not None for component in (state.pruner, state.defroster, state.collector))
                or any(getattr(c.init, key, None) is not None for key in ("damage", "selection", "saved_mask_repair"))
                or recovery is not None or recovery_prefix is not None or witness_start is None
                or average_start is None
                or getattr(t, "eval_relative", False) is not True or getattr(t, "eval_at_start", True) is not False
                or getattr(t, "save_best", False) or getattr(t, "patience", 0)
                or (getattr(t, "max_holdout_loss", None), getattr(t, "min_holdout_top1", None)) != (
                    .72, FINAL_SAFETY_TOP1 if getattr(t, "final_v1", False) else .82)
                or type(steps) is not int or type(checkpoint_every) is not int or checkpoint_every <= 0
                or (checkpoint_every < steps and checkpoint_every % early_holdout_every)
                or getattr(t, "checkpoint_offset", None) is not None or not (direct_window or compact_window or recovered_control)):
            raise ValueError("Spaced early holdouts require a direct fixed-mask control with the original holdout guards")
    hooks = []
    first_bounded_prune = None
    prune = defrost = None
    attenuation = attenuation_enabled(state)
    offsets = attenuation_offsets(c)
    postmask = recent_postmask_enabled(c)
    compensate_returns = recent_compensated_returns_enabled(c)
    if attenuation:
        p = c.prune
        if (state.pruner is None or state.collector is None or getattr(p, "bounded_method", None) != "curvature"
                or not all(getattr(p, key, False) for key in ("limit_compensation", "project_compensation",
                                                            "localize_compensation", "fresh_window"))
                or getattr(p, "target_compression", None) or state.pruner.budget_neg):
            raise ValueError("Compensated attenuation requires fresh, positive localized curvature cuts")
        d = getattr(c, "defrost", None)
        interval = offsets[1]
        prune_until = getattr(p, "until_offset", None)
        if (state.defroster is None or not getattr(d, "repair_recent", False)
                or type(p.every) is not int or p.every <= offsets[-1] or p.every % interval
                or type(prune_until) is not int or prune_until < p.every or prune_until % p.every
                or type(d.offset) is not int or not offsets[-1] < d.offset < p.every
                or d.every != p.every or getattr(d, "until_offset", None) != prune_until + d.offset):
            raise ValueError("Compensated attenuation requires each recent return after final masking")
        attenuation_source(state)
    if state.pruner is not None:
        prune_until = getattr(c.prune, "until_offset", None)
        if prune_until is None:
            hooks.append(Hook(c.prune.every, prune_hook(logger), 0, "prune"))
        else:
            first_bounded_prune = start if getattr(c.prune, "bounded_method", None) else start + c.prune.every
            prune = Hook(c.prune.every, prune_hook(logger, start=start, attenuation=attenuation), start, "prune",
                         after=start, until=start + prune_until)
            hooks.append(prune)
            if attenuation:
                pending = getattr(state, "compensated_attenuation", None)
                if pending is not None and not prune.due(pending.receipt["selection_step"]):
                    raise ValueError("Compensated attenuation resume changed the pending selection schedule")
                hooks.append(Hook(offsets[1], compensated_attenuation_hook(logger), start, "compensated_attenuation",
                                  after=start, until=prune.until + offsets[-1]))
    if state.defroster is not None:
        defrost_until = getattr(c.defrost, "until_offset", None)
        recent_offset = c.defrost.offset if getattr(c.defrost, "repair_recent", False) else None
        stage2_offsets = c.prune.stage2_live_offsets if getattr(c.prune, "stage2_early_mask_guard", False) else ()
        return_victims = defrost_hook(logger, recent_offset=recent_offset, postmask=postmask,
                                     compensated=compensate_returns, stage2_offsets=stage2_offsets, start=start)
        if defrost_until is None:
            defrost = Hook(c.defrost.every, return_victims, c.defrost.offset, "defrost")
        else:
            # A staggered return belongs to a preceding prune, including on resume.
            after = max(start, first_bounded_prune - 1) if first_bounded_prune is not None else start
            defrost = Hook(c.defrost.every, return_victims, start + c.defrost.offset,
                           "defrost", after=after, until=start + defrost_until)
        hooks.append(defrost)
    minimum = getattr(c.train, "bounded_minimum_net", None)
    if type(minimum) is int and minimum > 0 and prune is not None and first_bounded_prune == start:
        target = getattr(c.prune, "adaptive_cut_target", None)
        if (type(target) is int and target > 0 and state.pruner.budget_neg == 0
                and type(prune.every) is int and prune.every > 0 and type(prune.until) is int and prune.until >= start):
            cuts = range(start, prune.until + 1, prune.every)
            ratio = None
            if (defrost is not None and getattr(c.defrost, "repair_recent", False)
                    and all(defrost.due(cut + c.defrost.offset) for cut in cuts)):
                ratio = state.defroster.ratio
            guard = _bounded_net_guard(logger, cuts, prune, defrost, target, minimum, exact_return_ratio=ratio,
                                       targets=getattr(c.prune, "cadence_targets", None))
            hooks.append(Hook(1, guard, name="bounded_net", after=start))
    if evals:
        t = c.train
        rmsnorm_bypass = deterministic and audited_rmsnorm_holdout_enabled(state, run_dir)
        stage_checkpoint_at = None
        if (early_holdout_every is not None and type(terminal_step) is int and terminal_step >= deterministic_start
                and getattr(t, "save_final", False) and state.device.type == "cuda"):
            stage_checkpoint_at = terminal_step
        hooks.append(Hook(t.eval_every, eval_hook(logger, evals, run_dir, save_best=getattr(t, "save_best", False),
                                                  patience=getattr(t, "patience", 0) or 0,
                                                  min_delta=getattr(t, "min_delta", 0.0),
                                                  max_holdout_loss=getattr(t, "max_holdout_loss", None),
                                                  min_holdout_top1=getattr(t, "min_holdout_top1", None),
                                                  guard_at_start=getattr(t, "guard_at_start", True),
                                                  metric=getattr(t, "track", "top1"), recovery=recovery,
                                                  start=recovery_start, every=t.eval_every,
                                                  deterministic_holdout_start=deterministic_start,
                                                  early_holdout_every=early_holdout_every,
                                                  early_holdout_until_step=early_holdout_until,
                                                  rmsnorm_bypass=rmsnorm_bypass, stage_checkpoint_at=stage_checkpoint_at,
                                                  prepare_compiled_eval=getattr(getattr(c, "model", None), "compile", False)), phase, "eval"))
    hooks.append(Hook(c.train.ckpt_every, ckpt_hook(run_dir, c.train.keep_last), phase, "ckpt"))
    prefix_offset = getattr(c.train, "checkpoint_offset", None)
    if prefix_offset is not None:
        prefix = start + prefix_offset
        hooks.append(Hook(prefix_offset, ckpt_hook(run_dir, c.train.keep_last), start, "comparison_prefix",
                          after=start, until=prefix))
    return hooks
