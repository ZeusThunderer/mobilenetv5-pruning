"""Train / prune entry point.

    source scripts/env.sh
    uv run python scripts/train.py --config configs/smoke.yaml [--resume latest|<ckpt dir>] [--set a.b=v ...]
    # branch: new run from another run's checkpoint, same data stream, new hyperparameters
    uv run python scripts/train.py --config configs/finetune.yaml --init runs/ft/ckpt/step_X_baseline \
        --set run=br_wd001 optim.weight_decay=0.01 train.steps=4000
"""
import argparse
import errno
import hashlib
import json
import math
import os
import resource
import signal
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

from sparsify.data.loaders import train_loader
from sparsify.data.memmap import MemmapImages, paths
from sparsify.pruning import damage
from sparsify.pruning.compensated_attenuation import (
    OFFSETS,
    attenuation_offsets,
    recent_compensated_returns_enabled,
    recent_postmask_enabled,
)
from sparsify.pruning.exchange import FixedDensityExchange
from sparsify.pruning.reconstruction import BLOCK, INITIAL_LAYOUT_SAMPLES
from sparsify.pruning.saved_mask_repair import apply_saved_repair, digest_file
from sparsify.pruning.stage2_costs import MSFA_LAYERS, validate_stage2_costs
from sparsify.train import checkpoint
from sparsify.train.checkpoint_format import (
    CUT_INTERVAL,
    DENSE_INTERVAL,
    DENSE_LAST_CUT,
    DENSE_PROTECTION,
    FINAL_SAFETY_TOP1,
    FINAL_TOP1,
    PROTECTED_WIDE_CUT_OFFSETS,
    RETURN_OFFSET,
    dense_schedule,
)
from sparsify.train.config import load, to_dict
from sparsify.train.evaluate import autotune_headroom
from sparsify.train.event_probe import event_probe_hooks
from sparsify.train.hooks import (
    PANEL_CONSENSUS_STOP,
    STAGE2_ALLOCATION_STOP,
    BoundedNetShortfall,
    Stage2MaskShortfall,
    stage_bounded_defrost,
    standard_hooks,
    validate_stage2_live_offsets,
)
from sparsify.train.log import Logger
from sparsify.train.loop import Hook, train
from sparsify.train.recovery import (
    RECOVERY_DECISION,
    RECOVERY_INTERVAL,
    RecoveryGate,
    paired_recovery_extension,
    require_paired_coverage,
    valid_reference_stage,
)
from sparsify.train.state import aug_cfg, build_state


def load_training_checkpoint(state, path, *, branch=False, fresh_gradients=False, adam_second_moments_only=False,
                             component_timings=None):
    try:
        checkpoint.load(state, path, branch=branch, fresh_gradients=fresh_gradients,
                        adam_second_moments_only=adam_second_moments_only, component_timings=component_timings)
    except OSError as exc:
        if exc.errno != errno.ENOMEM:
            raise
        print(f"Insufficient host memory to load checkpoint {path}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(os.EX_TEMPFAIL) from exc


def configure_cuda_training():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def loaded_calibration_digest(state, source, path, *, resume):
    from fast_pruning import QualityStop
    from pruning_reconstruction import calibration_receipt, prepare_loaded

    from sparsify.pruning.reconstruction import BLOCK_METHODS

    cfg, prune = state.cfg, state.cfg.prune
    if prune.bounded_method not in BLOCK_METHODS or getattr(prune, "bounded_digest", None) is not None:
        raise ValueError("Loaded-state calibration requires a block selector and a receipt-owned digest")
    curvature = prune.bounded_method == "curvature"
    row_cap = getattr(prune, "row_cut_fraction", None)
    first_row_max = getattr(prune, "first_row_cut_fraction_max", None)
    strength = getattr(prune, "emphasize_signed_strength", False)
    minimum_spend = getattr(prune, "minimize_signed_spend", False)
    spend_margin = getattr(prune, "signed_spend_margin", 0.)
    prefer_panels = getattr(prune, "prefer_agreeing_panels", False)
    maximize_panels = getattr(prune, "maximize_agreeing_panels", False)
    activation_residual = getattr(prune, "activation_residual", False)
    layer_fraction = getattr(prune, "max_layer_cut_fraction", None)
    pruning_config = getattr(prune, "loaded_pruning_config", None)
    if pruning_config is not None:
        pruning_config = Path(pruning_config).resolve()
    dose = prune.budget_pos, prune.adaptive_cut_target, prune.bounded_risk_cap
    if not path.with_suffix(".json").is_file() and not resume:
        previous = load(source.parents[1] / "config.json")
        effective_pruning = previous.prune if pruning_config is None else load(pruning_config).prune
        model_options = ("drop_rate", "drop_path_rate", "grad_checkpointing", "compile")
        if (vars(cfg.aug) != vars(previous.aug) or any(getattr(cfg.aug, key) for key in ("mixup", "cutmix", "re_prob"))
                or cfg.data.batch_size != previous.data.batch_size
                or Path(cfg.data.root).resolve() != Path(previous.data.root).resolve()
                or cfg.optim.betas != previous.optim.betas or prune.noise_floor != effective_pruning.noise_floor
                or prune.exclude_groups != effective_pruning.exclude_groups
                or any(getattr(cfg.model, k) != getattr(previous.model, k) for k in model_options)):
            raise ValueError("Loaded-state calibration would change the standalone calibration recipe")
        options = {"row_cut_fraction": row_cap, "label_smoothing": cfg.aug.smoothing} if row_cap is not None else {}
        if first_row_max is not None:
            options["first_row_cut_fraction_max"] = first_row_max
        if strength:
            options["emphasize_signed_strength"] = True
        if minimum_spend:
            options["minimize_signed_spend"] = True
        if spend_margin:
            options["signed_spend_margin"] = spend_margin
        if prefer_panels:
            options["prefer_agreeing_panels"] = True
        if maximize_panels:
            options["maximize_agreeing_panels"] = True
        if activation_residual:
            options["activation_residual"] = True
        if layer_fraction is not None:
            options["max_layer_cut_fraction"] = layer_fraction
        if pruning_config is not None:
            options["pruning_config"] = pruning_config
        gradients, selection = prepare_loaded(state, source.resolve(), path, *dose, block=True, curvature=curvature, **options)
        print(f"Loaded-state calibration seconds gradients {gradients:.1f}, selection and write {selection:.1f}", flush=True)
    receipt = calibration_receipt(path, source, *dose, block=True, curvature=curvature, row_cut_fraction=row_cap,
                                  emphasize_signed_strength=strength, minimize_signed_spend=minimum_spend,
                                  signed_spend_margin=spend_margin, prefer_agreeing_panels=prefer_panels,
                                  maximize_agreeing_panels=maximize_panels, pruning_config=pruning_config,
                                  activation_residual=activation_residual, first_row_cut_fraction_max=first_row_max,
                                  train_img_size=getattr(cfg.aug, "train_img_size", None),
                                  **({"max_layer_cut_fraction": layer_fraction} if layer_fraction is not None else {}))
    if receipt["initial_cut"]["pos_n"] <= 0 or receipt["initial_cut"]["pos_sum"] <= 0:
        raise QualityStop("Loaded-state calibration has no eligible positive signed victim")
    if receipt["initial_cut"]["pos_n"] < getattr(prune, "loaded_opening_floor", 1):
        raise QualityStop("Loaded-state calibration cannot reach the signed opening floor")
    return receipt["sha256"]


def verified_bounded_pack(state, source, path, digest):
    from sparsify.pruning.reconstruction import BLOCK_METHODS, layer_cut_limit_matches

    prune = state.cfg.prune
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError("Reconstruction calibration checksum changed")
    pack = torch.load(path, map_location=state.device, weights_only=True)
    loaded_pruning_config = getattr(prune, "loaded_pruning_config", None)
    if loaded_pruning_config is not None and pack.get("pruning_config") != str(Path(loaded_pruning_config).resolve()):
        raise ValueError("Loaded calibration has a different effective pruning config")
    if (pack["source"], pack["target"], pack["budget"], pack["risk_cap"]) != (
        str(source.resolve()), prune.adaptive_cut_target, prune.budget_pos, prune.bounded_risk_cap
    ) or (pack.get("block", False), pack.get("curvature", False)) != (
        prune.bounded_method in BLOCK_METHODS, prune.bounded_method == "curvature"
    ) or ("model_drop_rate" in pack and pack["model_drop_rate"] != state.cfg.model.drop_rate):
        raise ValueError("Reconstruction calibration belongs to a different parent or dose")
    if "noise_floor" in pack["stats"] and pack["stats"]["noise_floor"] != prune.noise_floor:
        raise ValueError("Reconstruction calibration has a different signed score floor")
    if "exclude_groups" in pack and pack["exclude_groups"] != getattr(prune, "exclude_groups", []):
        raise ValueError("Reconstruction calibration has different excluded pruning groups")
    if pack.get("layer_prefix") != getattr(prune, "layer_prefix", None):
        raise ValueError("Reconstruction calibration has a different pruning layer scope")
    if "label_smoothing" in pack and pack["label_smoothing"] != state.cfg.aug.smoothing:
        raise ValueError("Reconstruction calibration has a different label smoothing")
    if pack.get("train_img_size") != getattr(getattr(state.cfg, "aug", None), "train_img_size", None):
        raise ValueError("Reconstruction calibration has a different training image size")
    if "training_crop_scale" in pack and pack["training_crop_scale"] != list(state.cfg.aug.scale):
        raise ValueError("Reconstruction calibration has a different training crop area")
    if pack.get("row_cut_fraction") != getattr(prune, "row_cut_fraction", None):
        raise ValueError("Reconstruction calibration has a different row cut limit")
    layer_fraction = getattr(prune, "max_layer_cut_fraction", None)
    if (pack.get("max_layer_cut_fraction") != layer_fraction or layer_fraction is not None
            and not layer_cut_limit_matches(pack["stats"], layer_fraction, prune.adaptive_cut_target, pack["edits"])):
        raise ValueError("Reconstruction calibration has a different layer cut limit")
    first_row_max = getattr(prune, "first_row_cut_fraction_max", None)
    if pack.get("first_row_cut_fraction_max") != first_row_max:
        raise ValueError("Reconstruction calibration has a different adaptive first row limit")
    if first_row_max is not None:
        from pruning_deadline import row_cut_limits_match

        row_limits = {"row_cut_fraction": pack["row_cut_fraction"], "first_row_cut_fraction_max": first_row_max,
                      "row_cut_fraction_max": getattr(prune, "row_cut_fraction_max", None)}
        if not row_cut_limits_match([pack["stats"]], row_limits):
            raise ValueError("The frozen first cut did not use its verified adaptive row range")
    if pack.get("emphasize_signed_strength", False) != getattr(prune, "emphasize_signed_strength", False):
        raise ValueError("Reconstruction calibration has a different signed-strength ranking")
    if pack.get("minimize_signed_spend", False) != getattr(prune, "minimize_signed_spend", False):
        raise ValueError("Reconstruction calibration has a different signed-spend ranking")
    margin = getattr(prune, "signed_spend_margin", 0.)
    if getattr(prune, "first_cut_only_spend_margin", False) and not margin:
        raise ValueError("A first-cut-only margin requires a signed-spend margin")
    if pack.get("signed_spend_margin", 0.) != margin:
        raise ValueError("Reconstruction calibration has a different signed-spend margin")
    if pack.get("prefer_agreeing_panels", False) != getattr(prune, "prefer_agreeing_panels", False):
        raise ValueError("Reconstruction calibration has a different training gradient panel ranking")
    if pack.get("maximize_agreeing_panels", False) != getattr(prune, "maximize_agreeing_panels", False):
        raise ValueError("Reconstruction calibration has a different maximum panel agreement setting")
    if getattr(prune, "loaded_calibration", False) and (
        pack.get("activation_residual", False) != getattr(prune, "activation_residual", False)
    ):
        raise ValueError("Loaded calibration has a different activation ranking")
    if getattr(prune, "live_activation_residual", False) and (
        not pack.get("activation_residual") or not getattr(prune, "bounded_budget_carry", False)
    ):
        raise ValueError("Live activation ranking requires the frozen first-cut method and carried budget")
    costs = pack.get("layer_costs")
    validate_stage2_costs(pack, enabled=getattr(prune, "calibrate_stage2_costs", False), layout=pack.get("stage2_live_layout"))
    if (costs is not None) != getattr(prune, "calibrated_allocation", False) or costs is not None and (
        not getattr(prune, "live_activation_residual", False) or not isinstance(costs, dict)
        or costs.keys() != pack["layout"].keys()
        or any(type(value) not in (int, float) or not .25 <= value <= 4 for value in costs.values())
        or not pack.get("training_screen")
    ):
        raise ValueError("Invalid calibrated layer allocation in the frozen opening")
    risk_caps = getattr(prune, "bounded_risk_backfill_caps", None)
    if risk_caps is not None:
        from sparsify.pruning.curvature_selection import risk_backfill_valid

        if not (getattr(prune, "bounded_budget_carry", False) and getattr(prune, "minimize_signed_spend", False)
                and risk_backfill_valid(prune.bounded_risk_cap, risk_caps)):
            raise ValueError("Invalid bounded live risk backfill")
    if pack.get("prefer_agreeing_panels"):
        stats = pack["stats"]
        if (not margin or stats.get("prefer_agreeing_panels") is not True
                or type(stats.get("panel_agreement_selected")) is not int
                or not 0 <= stats["panel_agreement_selected"] <= stats["pos_n"]):
            raise ValueError("Frozen first cut has invalid training gradient panel evidence")
    if margin:
        stats = pack["stats"]
        minimum = stats["pos_min_target_spend"]
        if (type(margin) not in (int, float) or not 0 < margin < math.inf or not pack.get("minimize_signed_spend")
                or stats.get("signed_spend_margin") != margin or type(minimum) not in (int, float)
                or not math.isfinite(minimum) or stats["pos_sum"] > min(prune.budget_pos, minimum + margin)):
            raise ValueError("Frozen first cut exceeds the verified signed-spend margin")
    if getattr(prune, "refresh_reconstruction", False) and prune.bounded_method != "curvature":
        raise ValueError("Refreshing the reconstruction requires bounded curvature")
    if getattr(prune, "limit_compensation", False) and prune.bounded_method != "curvature":
        raise ValueError("Limiting compensation requires bounded curvature")
    if getattr(prune, "project_compensation", False) and not getattr(prune, "limit_compensation", False):
        raise ValueError("Projecting compensation requires the signed survivor limit")
    if getattr(prune, "localize_compensation", False) and not getattr(prune, "project_compensation", False):
        raise ValueError("Local compensation requires projected reconstruction")
    row_limit = getattr(prune, "row_cut_fraction_max", None)
    if row_limit is not None and (pack.get("row_cut_fraction") is None or prune.bounded_method != "curvature"
                                  or type(row_limit) not in (float, int)
                                  or not pack["row_cut_fraction"] < row_limit <= 1):
        raise ValueError("Invalid adaptive curvature row limit")
    multiplier = getattr(prune, "bounded_budget_carry_multiplier", None)
    if multiplier is not None and (row_limit is None or not getattr(prune, "bounded_budget_carry", False)
                                   or type(multiplier) not in (int, float) or not 1.5 < multiplier <= 2.):
        raise ValueError("Additional carry requires adaptive row limits and a bounded signed budget")
    if (carry_ceiling := getattr(prune, "bounded_carry_ceiling", None)) is not None:
        from sparsify.pruning.curvature_selection import wider_carry_ceiling_valid

        interval, last = prune.every, getattr(prune, "until_offset", None)
        cadence = last // interval + 1 if type(last) is int and type(interval) is int and interval > 0 and last % interval == 0 else 0
        if (not wider_carry_ceiling_valid(carry_ceiling, prune.budget_pos, cadence)
                or not getattr(prune, "bounded_budget_carry", False) or not getattr(prune, "live_activation_residual", False)
                or prune.bounded_method != "curvature" or risk_caps or prune.budget_neg):
            raise ValueError("The wider live spend ceiling requires carried curvature with the original risk and nominal budget")
    return pack


def stage2_live_slots(state, pack):
    """Verify the complete supplemental pointwise and linear inventory for the live cut."""
    supplemental = pack.get("stage2_live_layout")
    modules = dict(state.model.named_modules())
    slots = {}
    for i, item in enumerate(state.prunables):
        msfa = getattr(state.cfg.prune, "live_msfa_cut_fraction", None) == .05 and item.name in MSFA_LAYERS
        if not (item.name.startswith("blocks.2.") or msfa) or item.group in state.cfg.prune.exclude_groups:
            continue
        module = modules[item.name.removesuffix(".weight")]
        if isinstance(module, torch.nn.Linear) or (
            isinstance(module, torch.nn.Conv2d) and module.kernel_size == (1, 1) and module.groups == 1
        ):
            slots[item.name] = i, math.ceil(item.param.shape[1] / BLOCK)
    if getattr(state.cfg.prune, "live_msfa_cut_fraction", None) is not None and not MSFA_LAYERS.issubset(slots):
        raise ValueError("The final schedule lost its two MSFA pointwise layers")
    if (not slots or not isinstance(supplemental, dict) or supplemental.keys() != slots.keys()
            or not all(name.startswith("blocks.3.") for name in pack["layout"])
            or not pack["edits"].keys() <= pack["layout"].keys()
            or not {i for i, _ in slots.values()} <= set(state.pruner.exclude)):
        raise ValueError("Invalid supplemental Stage 2 reconstruction layer scope")
    for name, (i, blocks) in slots.items():
        gram = supplemental[name]
        if (not isinstance(gram, torch.Tensor) or gram.dtype != torch.float32 or gram.layout != torch.strided
                or gram.device != state.prunables[i].param.device or gram.shape != (blocks, BLOCK, BLOCK)):
            raise ValueError(f"Invalid supplemental Stage 2 reconstruction geometry for {name}")
    if not torch.stack([gram.isfinite().all() for gram in supplemental.values()]).all():
        raise ValueError("Invalid supplemental Stage 2 reconstruction values")
    return {i for i, _ in slots.values()}


def apply_bounded_opening(state, pack, digest, *, resume):
    """Verify the original opening before registering the Stage 2 inputs for the live hook."""
    from sparsify.pruning.reconstruction import apply_initial

    enabled = getattr(state.cfg.prune, "enable_stage2_live", False)
    offsets = getattr(state.cfg.prune, "stage2_live_offsets", None)
    maximum = getattr(state.cfg.prune, "live_stage2_max_count", None)
    weighted = getattr(state.cfg.prune, "calibrate_stage2_costs", False)
    repair = getattr(state.cfg.train, "cadence_repair", False)
    schedule = dense_schedule(vars(state.cfg.prune), vars(state.cfg.defrost))
    if resume and (state.tracker.get("dense_schedule") != schedule
                   or state.tracker.get("calibrate_stage2_costs", False) is not weighted
                   or state.tracker.get("cadence_repair_enabled", False) is not repair):
        raise ValueError("The checkpoint has a different ten-cut or Stage 2 calibration policy")
    if resume and state.tracker.get("bounded_stage2_live", False) is not enabled:
        raise ValueError("The checkpoint has a different live Stage 2 scope")
    if resume and state.tracker.get("bounded_stage2_live_offsets") != offsets:
        raise ValueError("The checkpoint has different live Stage 2 offsets")
    if resume and state.tracker.get("bounded_stage2_max_count") != maximum:
        raise ValueError("The checkpoint has a different absolute Stage 2 cut limit")
    supplemental_slots = stage2_live_slots(state, pack) if enabled else None
    state.channel_pairs = pack["layout"]
    if "layer_costs" in pack:
        state.reconstruction_layer_costs = pack["layer_costs"]
    apply_initial(state, state.channel_pairs, pack["edits"], pack["stats"], state.cfg.prune.bounded_method, digest,
                  resume=resume)
    if schedule is not None:
        state.tracker["dense_schedule"] = schedule
    if repair:
        state.tracker["cadence_repair_enabled"] = True
    if enabled:
        state.stage2_live_layout = pack["stage2_live_layout"]
        state.stage2_layer_costs = pack["stage2_layer_costs"] if weighted else None
        if weighted:
            state.tracker["calibrate_stage2_costs"] = True
        state.stage2_live_slots = supplemental_slots
        state.tracker["bounded_stage2_live"] = True
        if offsets is not None:
            state.tracker["bounded_stage2_live_offsets"] = offsets.copy()
        if maximum is not None:
            state.tracker["bounded_stage2_max_count"] = maximum


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="latest | checkpoint dir of this run")
    ap.add_argument("--init", default=None, help="checkpoint dir of another run (= --set init.ckpt=...)")
    ap.add_argument("--stop-at-stage", action="store_true", help="save and stop at the registered intermediate endpoint")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load(a.config, a.set + ([f"init.ckpt={a.init}"] if a.init else []))
    deterministic_holdout = getattr(cfg.train, "deterministic_recovery_holdout", False)
    if deterministic_holdout:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    loaded_calibration = getattr(cfg.prune, "loaded_calibration", False)
    pack_path = getattr(cfg.prune, "bounded_pack", None)
    carries_budget = getattr(cfg.prune, "bounded_budget_carry", False)
    if loaded_calibration and not pack_path:
        raise ValueError("Loaded-state calibration requires a frozen output path")
    if getattr(cfg.prune, "loaded_pruning_config", None) is not None and not loaded_calibration:
        raise ValueError("A loaded calibration pruning config requires loaded-state calibration")
    if (opening_floor := getattr(cfg.prune, "loaded_opening_floor", None)) is not None and (
            not loaded_calibration or type(opening_floor) is not int
            or not 0 < opening_floor <= getattr(cfg.prune, "adaptive_cut_target", 0)):
        raise ValueError("A signed opening floor requires a bounded loaded-state calibration")
    if type(carries_budget) is not bool or carries_budget and (
            not pack_path or cfg.prune.bounded_method != "curvature" or cfg.prune.every not in (CUT_INTERVAL, DENSE_INTERVAL, 64, 40)):
        raise ValueError("Signed budget carry requires a supported bounded curvature cadence")
    rank_samples = getattr(cfg.prune, "reconstruction_rank_samples", None)
    if rank_samples is not None and (type(rank_samples) is not int or rank_samples <= INITIAL_LAYOUT_SAMPLES
            or not pack_path or not cfg.prune.enabled or cfg.prune.bounded_method != "curvature"
            or not getattr(cfg.prune, "refresh_reconstruction", False) or not getattr(cfg.prune, "live_activation_residual", False)):
        raise ValueError("Refreshed ranking requires a denser live activation sample and compensation")
    repairs_recent = getattr(cfg.defrost, "repair_recent", False)
    restore_fraction = getattr(cfg.defrost, "restore_fraction", .5)
    return_step_divisor = getattr(cfg.defrost, "return_step_divisor", 1)
    if (restore_fraction != .5 or return_step_divisor != 1) and not repairs_recent:
        raise ValueError("A different return policy requires recent-victim defrost")
    recent_postmask = recent_postmask_enabled(cfg)
    compensate_returns = recent_compensated_returns_enabled(cfg)
    long_ramp = attenuation_offsets(cfg) != OFFSETS
    last_cut_offset = getattr(cfg.prune, "until_offset", None)
    single_opening = getattr(cfg.prune, "bounded_single_opening", False)
    panel_floor = getattr(cfg.prune, "live_panel_floor", None)
    live_consensus = getattr(cfg.prune, "live_panel_consensus", False)
    consensus_energy_cap = getattr(cfg.prune, "live_panel_consensus_energy_cap", None)
    final = getattr(cfg.train, "final_v1", False)
    extended = getattr(cfg.prune, "live_msfa_cut_fraction", None) is not None
    if type(final) is not bool or final and (cfg.train.min_holdout_top1, cfg.train.max_holdout_loss) != (FINAL_SAFETY_TOP1, .72):
        raise ValueError("Invalid final controller safety guards")
    stage2_fraction = getattr(cfg.prune, "live_stage2_cut_fraction", None)
    stage2_maximum = getattr(cfg.prune, "live_stage2_max_count", None)
    layer_fraction = getattr(cfg.prune, "max_layer_cut_fraction", None)
    enable_stage2_live = getattr(cfg.prune, "enable_stage2_live", False)
    weighted = getattr(cfg.prune, "calibrate_stage2_costs", False)
    if type(weighted) is not bool or weighted and not enable_stage2_live:
        raise ValueError("Calibrated Stage 2 costs require live Stage 2")
    stage2_live_offsets = getattr(cfg.prune, "stage2_live_offsets", None)
    stage2_early_mask_guard = getattr(cfg.prune, "stage2_early_mask_guard", False)
    if hasattr(cfg.prune, "stage2_live_offsets"):
        validate_stage2_live_offsets(stage2_live_offsets, enabled=enable_stage2_live, last_cut=last_cut_offset, extended=extended)
    if type(single_opening) is not bool or single_opening and (
            not pack_path or not cfg.prune.enabled or cfg.prune.bounded_method != "curvature"
            or type(last_cut_offset) is not int or last_cut_offset != 0 or cfg.prune.every != 132
            or not cfg.defrost.enabled or cfg.defrost.offset != 69 or live_consensus):
        raise ValueError("A single bounded opening requires an archived cut at startup and its one scheduled return")
    dense = bool(pack_path) and cfg.prune.every == DENSE_INTERVAL and cfg.prune.enabled
    if extended != (final and dense):
        raise ValueError("MSFA requires the final ten-cut schedule")
    if dense and dense_schedule(vars(cfg.prune), vars(cfg.defrost)) is None:
        raise ValueError("Invalid protected ten-cut cadence, scope, return ratio or signed targets")
    if not dense and hasattr(cfg.prune, "cadence_targets"):
        raise ValueError("Per-event targets require the protected ten-cut schedule")
    archived_stage3 = (getattr(cfg.prune, "layer_prefix", None) == "blocks.3." and cfg.prune.every in (CUT_INTERVAL, DENSE_INTERVAL)
                       and not loaded_calibration and not recent_postmask and not live_consensus)
    stage3_pair = archived_stage3 and last_cut_offset == CUT_INTERVAL
    excluded_groups = getattr(cfg.prune, "exclude_groups", None)
    protected_stage3 = (archived_stage3 and bool(getattr(cfg.prune, "bounded_digest", None)) and repairs_recent is True
                        and cfg.defrost.offset == RETURN_OFFSET and cfg.defrost.protect_ticks == (DENSE_PROTECTION if dense else 8)
                        and not compensate_returns
                        and not getattr(cfg.prune, "compensated_attenuation", False) and isinstance(excluded_groups, list)
                        and all(group in excluded_groups for group in ("stem", "classifier")))
    if type(stage2_early_mask_guard) is not bool or stage2_early_mask_guard and (
            not (protected_stage3 and enable_stage2_live and stage2_live_offsets and len(stage2_live_offsets) > 1)):
        raise ValueError("Early Stage 2 mask rejection requires a protected schedule with added Stage 2 cuts")
    if (pack_path and cfg.prune.every == CUT_INTERVAL and last_cut_offset in PROTECTED_WIDE_CUT_OFFSETS[1:]
            and (not protected_stage3 or getattr(cfg.prune, "bounded_method", None) != "curvature" or not cfg.prune.enabled)):
        raise ValueError("The extended Stage 3 schedule requires explicit protected archived curvature and recent-victim returns")
    valid_last = (DENSE_LAST_CUT,) if dense else (CUT_INTERVAL, 3 * CUT_INTERVAL, *PROTECTED_WIDE_CUT_OFFSETS)
    if type(enable_stage2_live) is not bool or enable_stage2_live and (
            not protected_stage3 or last_cut_offset not in valid_last
            or getattr(cfg.prune, "calibrated_allocation", None) is not True or stage2_fraction != (.22 if extended else .18) or layer_fraction != .12):
        raise ValueError("Live Stage 2 requires a protected archived 2-, 4-, 8-, 10- or 13-cut Stage 3 schedule and calibrated quotas")
    if stage2_maximum is not None and (not enable_stage2_live or type(stage2_maximum) is not int or stage2_maximum <= 0):
        raise ValueError("An absolute Stage 2 cut limit requires a positive integer and the live Stage 2 scope")
    if type(live_consensus) is not bool:
        raise ValueError("Live panel consensus must be boolean")
    if consensus_energy_cap is not None and (
        not live_consensus or type(consensus_energy_cap) not in (int, float) or not 1 <= consensus_energy_cap < math.inf
    ):
        raise ValueError("Live panel consensus energy cap requires consensus and a finite factor at least one")
    if stage2_fraction is not None and (
        type(stage2_fraction) not in (int, float) or not 0 < stage2_fraction < 1
        or repairs_recent is not True or live_consensus
    ):
        raise ValueError("A live stage 2 quota requires recent returns without panel consensus")
    if layer_fraction is not None and (
        type(layer_fraction) not in (int, float) or not 0 < layer_fraction < 1
        or repairs_recent is not True or live_consensus
    ):
        raise ValueError("A layer cut limit requires recent returns without panel consensus")
    if live_consensus or stage2_fraction is not None or layer_fraction is not None:
        margin = getattr(cfg.prune, "signed_spend_margin", None)
        risk = getattr(cfg.prune, "bounded_risk_cap", None)
        interval = cfg.prune.every
        supported_intervals = (64,) if live_consensus else (64, DENSE_INTERVAL, CUT_INTERVAL)
        if (not pack_path or not cfg.prune.enabled or not getattr(cfg.prune, "fresh_window", False)
                or not carries_budget or cfg.prune.bounded_method != "curvature" or interval not in supported_intervals
                or type(last_cut_offset) is not int or not (single_opening or stage3_pair) and last_cut_offset < 2 * interval
                or last_cut_offset % interval
                or not cfg.collector.enabled or cfg.collector.beta != 0.
                or not getattr(cfg.prune, "live_activation_residual", False)
                or not getattr(cfg.prune, "minimize_signed_spend", False)
                or type(margin) not in (int, float) or not 0 < margin < math.inf
                or type(risk) not in (int, float) or not 0 < risk < math.inf
                or getattr(cfg.prune, "first_cut_only_spend_margin", False)
                or panel_floor is not None or getattr(cfg.prune, "bounded_risk_backfill_caps", None) is not None
                or getattr(cfg.prune, "rms_backfill_cap", None) is not None):
            setting = ("Live panel consensus" if live_consensus else "A live stage 2 quota" if stage2_fraction is not None
                       else "A layer cut limit")
            raise ValueError(f"{setting} requires fresh carried activation curvature without score or risk backfill")
    if panel_floor is not None and (
        type(panel_floor) not in (int, float) or not 0 < panel_floor < cfg.prune.noise_floor
        or not pack_path or not carries_budget or cfg.prune.every != 64 or not cfg.collector.enabled
        or cfg.collector.beta != 0. or type(last_cut_offset) is not int or last_cut_offset < cfg.prune.every
    ):
        raise ValueError("Live panel backfill requires fresh 64-update signed-budget curvature windows")
    if type(repairs_recent) is not bool or repairs_recent and (
            not pack_path or cfg.prune.bounded_method != "curvature" or not cfg.prune.enabled
            or not cfg.defrost.enabled or not cfg.collector.enabled or not cfg.prune.fresh_window
            or cfg.defrost.every != cfg.prune.every or not 0 < cfg.defrost.offset < cfg.prune.every
            or type(last_cut_offset) is not int
            or getattr(cfg.defrost, "until_offset", None) != last_cut_offset + cfg.defrost.offset):
        raise ValueError("Recent-victim defrost requires one fresh return window after each bounded curvature cut")
    repair_path = getattr(cfg.init, "saved_mask_repair", None)
    repair_digest = getattr(cfg.init, "saved_mask_repair_sha256", None)
    if repair_path is not None:
        if (not cfg.init.ckpt or cfg.prune.enabled or cfg.defrost.enabled or pack_path or cfg.init.damage
                or getattr(cfg.init, "selection", None) or "holdout" not in cfg.data.eval_splits
                or cfg.train.max_holdout_loss is None or cfg.train.min_holdout_top1 is None):
            raise ValueError("Saved mask repair needs a fixed-mask branch with holdout safety gates")
        if repair_digest != digest_file(repair_path):
            raise ValueError("Saved mask repair requires its verified plan digest")
    elif repair_digest is not None:
        raise ValueError("Saved mask repair digest requires a plan")
    run_dir = Path("runs") / cfg.run
    if not a.resume and (run_dir / "metrics.jsonl").exists():
        raise ValueError(f"Run {run_dir} already exists; use --resume latest or a new run name")
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    recovery = getattr(cfg.train, "recovery", None)
    cadence_repair = getattr(cfg.train, "cadence_repair", False)
    if type(cadence_repair) is not bool or cadence_repair and (
            not dense or not deterministic_holdout or type(getattr(cfg.train, "bounded_minimum_net", None)) is not int
            or cfg.train.bounded_minimum_net <= 0 or getattr(recovery, "continue_feasible_window", False) is not True
            or (recovery.min_top1, recovery.max_loss) != (FINAL_TOP1 if final else .835, .69)
            or type(getattr(cfg.train, "collect_until_step", None)) is not int
            or getattr(cfg.train, "deterministic_recovery_holdout_start", None)
            != cfg.train.collect_until_step - DENSE_LAST_CUT - RETURN_OFFSET + 1250):
        raise ValueError("Cadence repair requires a protected ten-cut candidate with a rolling holdout and net floor")
    recovery_prefix = getattr(cfg.train, "recovery_prefix", None)
    init = Path(cfg.init.ckpt) if cfg.init.ckpt else None
    start = None
    staged_endpoint = getattr(cfg.train, "staged_endpoint", None)
    if staged_endpoint is not None and not a.stop_at_stage and getattr(cfg.train, "early_holdout_until_step", None) is not None:
        raise ValueError("An endpoint-bound control must stop at its registered stage")
    resume_path = None
    if a.stop_at_stage or staged_endpoint is not None:
        every = RECOVERY_INTERVAL
        if type(staged_endpoint) is not int or not init or not cfg.train.steps:
            raise ValueError("Invalid averaged-training stage or original endpoint")
        start = json.loads((init / "meta.json").read_text())["step"]
        end = start + cfg.train.steps
        limit = staged_endpoint if a.stop_at_stage else end
        short_control = (recovery is None and cfg.optim.schedule == "linear_tail_recovery"
                         and not cfg.prune.enabled and not cfg.defrost.enabled)
        if (not cfg.train.save_final or not valid_reference_stage(staged_endpoint, end, allow_one_interval=short_control)
                or not start < staged_endpoint or (staged_endpoint - start) % every
                or (cfg.train.eval_every, getattr(cfg.train, "recovery_weight_average_every", None)) != (every, every)
                or (recovery is None and not getattr(cfg.train, "eval_relative", False)) or recovery_prefix is not None
                or cfg.train.keep_last < 2):
            raise ValueError("Invalid averaged-training stage or original endpoint")
        if not a.stop_at_stage and not a.resume:
            raise ValueError("The staged training tail requires a committed checkpoint")
        if recovery is not None:
            gate = RecoveryGate(**to_dict(recovery))
            if (gate.paired_holdout is None or gate.grace_max_steps is not None
                    or gate.trend_offset + gate.max_steps != cfg.train.steps or start + gate.min_steps > staged_endpoint):
                raise ValueError("The staged candidate requires its original paired recovery ceiling")
            require_paired_coverage(gate, start, limit)
        if a.resume:
            if not config_path.is_file():
                raise ValueError("The original staged training config is missing")
            resume_path = checkpoint.resolve(run_dir, a.resume)
            meta = json.loads((resume_path / "meta.json").read_text())
            if not (start <= meta["step"] <= limit and (a.stop_at_stage or meta["step"] >= staged_endpoint)):
                raise ValueError("Resume checkpoint is outside the registered training stage")
            if not a.stop_at_stage and (meta.get("tracker") or {}).get(RECOVERY_DECISION) is not None:
                raise ValueError("The staged candidate already has a terminal recovery decision")
    offsets = getattr(cfg.init, "selection_offsets", None)
    reserve = getattr(cfg.init, "exchange_reserve", None)
    exchange_offset = getattr(cfg.init, "exchange_offset", None)
    attenuation_steps = getattr(cfg.init, "attenuation_steps", None)
    attenuation_interval = getattr(cfg.init, "attenuation_interval", None)
    schedule_id = None
    exchange_id = None
    if offsets is not None:
        if not cfg.init.ckpt or not getattr(cfg.init, "selection", None) or cfg.init.damage:
            raise ValueError("Scheduled selection requires a source checkpoint and an audited selection")
        if not isinstance(offsets, list) or not offsets or not cfg.train.steps or (
            any(type(offset) is not int or not 0 <= offset < cfg.train.steps for offset in offsets)
        ):
            raise ValueError("Selection offsets must be within the configured training interval")
        with open(cfg.init.selection, "rb") as file:
            schedule_id = hashlib.file_digest(file, "sha256").hexdigest()
    if reserve is not None or exchange_offset is not None:
        if offsets != [0] or not reserve or type(exchange_offset) is not int or not 0 < exchange_offset < cfg.train.steps:
            raise ValueError("Exchange requires an initial audited cut and a later in-run reserve exchange")
        with open(reserve, "rb") as file:
            exchange_id = hashlib.file_digest(file, "sha256").hexdigest()
    if (attenuation_steps is not None or attenuation_interval is not None) and (
        offsets != [0] or exchange_id is not None or type(attenuation_steps) is not int
        or type(attenuation_interval) is not int
        or not 0 < attenuation_interval <= attenuation_steps < cfg.train.steps
        or attenuation_steps % attenuation_interval
    ):
        raise ValueError("Attenuation requires one audited cut and a valid in-training schedule")
    if a.resume and config_path.exists():
        previous_config = json.loads(config_path.read_text())
        previous_train = previous_config["train"]
        previous_prune = previous_config.get("prune", {})
        if (previous_train.get("final_v1", False) is not final
                or previous_prune.get("live_msfa_cut_fraction") != getattr(cfg.prune, "live_msfa_cut_fraction", None)
                or previous_train.get("cadence_repair", False) is not cadence_repair
                or previous_prune.get("calibrate_stage2_costs", False) is not weighted
                or previous_prune.get("cadence_targets") != getattr(cfg.prune, "cadence_targets", None)
                or dense and previous_train.get("bounded_minimum_net") != getattr(cfg.train, "bounded_minimum_net", None)):
            raise ValueError("Ten-cut schedule, repair or Stage 2 cost policy changed on resume")
        if previous_prune.get("compensated_attenuation_long_ramp", False) != long_ramp:
            raise ValueError("Compensated attenuation ramp schedule changed on resume")
        if (previous_prune.get("live_panel_consensus", False) != live_consensus
                or previous_prune.get("live_panel_consensus_energy_cap") != consensus_energy_cap
                or live_consensus and previous_prune.get("noise_floor") != cfg.prune.noise_floor):
            raise ValueError("Live panel consensus settings changed on resume")
        if (previous_prune.get("live_stage2_cut_fraction") != stage2_fraction
                or previous_prune.get("live_stage2_max_count") != stage2_maximum
                or previous_prune.get("enable_stage2_live", False) is not enable_stage2_live
                or stage2_fraction is not None and previous_prune.get("noise_floor") != cfg.prune.noise_floor):
            raise ValueError("Live stage 2 quota settings changed on resume")
        if "stage2_live_offsets" in previous_prune:
            validate_stage2_live_offsets(previous_prune["stage2_live_offsets"], enabled=enable_stage2_live,
                                         last_cut=last_cut_offset, extended=extended)
        if previous_prune.get("stage2_live_offsets") != stage2_live_offsets:
            raise ValueError("Live Stage 2 offsets changed on resume")
        if previous_prune.get("stage2_early_mask_guard", False) is not stage2_early_mask_guard:
            raise ValueError("Early Stage 2 mask rejection changed on resume")
        if (previous_prune.get("max_layer_cut_fraction") != layer_fraction
                or layer_fraction is not None and previous_prune.get("noise_floor") != cfg.prune.noise_floor):
            raise ValueError("Layer cut limit settings changed on resume")
        for key in ("bounded_pack", "bounded_digest", "bounded_method", "bounded_risk_cap", "loaded_calibration", "loaded_opening_floor",
                    "bounded_risk_backfill_caps",
                    "bounded_budget_carry", "bounded_budget_carry_multiplier", "bounded_carry_ceiling", "row_cut_fraction", "row_cut_fraction_max",
                    "emphasize_signed_strength", "refresh_reconstruction", "reconstruction_rank_samples", "limit_compensation", "project_compensation",
                    "localize_compensation", "compensated_attenuation", "minimize_signed_spend", "signed_spend_margin", "prefer_agreeing_panels",
                    "first_cut_only_spend_margin", "maximize_agreeing_panels", "activation_residual", "first_row_cut_fraction_max",
                    "live_activation_residual", "live_panel_floor", "loaded_pruning_config", "calibrated_allocation"):
            if previous_config.get("prune", {}).get(key) != getattr(cfg.prune, key, None):
                raise ValueError(f"Bounded pruning {key} changed on resume")
        if pack_path:
            if previous_prune.get("exclude_groups", []) != cfg.prune.exclude_groups:
                raise ValueError("Bounded pruning groups changed on resume")
            for section, keys in (("prune", ("every", "until_offset")),
                                  ("defrost", ("every", "offset", "until_offset", "protect_ticks", "ratio")),
                                  ("train", ("collect_until_step",))):
                previous = previous_config.get(section, {})
                if any(previous.get(key) != getattr(getattr(cfg, section), key, None) for key in keys):
                    raise ValueError(f"Bounded training {section} schedule changed on resume")
        if previous_config.get("defrost", {}).get("repair_recent", False) != repairs_recent:
            raise ValueError("Recent-victim defrost changed on resume")
        if (previous_config.get("defrost", {}).get("restore_fraction", .5) != restore_fraction
                or previous_config.get("defrost", {}).get("return_step_divisor", 1) != return_step_divisor):
            raise ValueError("Newly restored weight update policy changed on resume")
        if previous_config.get("defrost", {}).get("recent_postmask_gradients", False) != recent_postmask:
            raise ValueError("Post-mask gradient mode changed on resume")
        if previous_config.get("defrost", {}).get("recent_compensated_returns", False) != compensate_returns:
            raise ValueError("Recent compensation mode changed on resume")
        if previous_config.get("prune", {}).get("max_rms_wdw") != getattr(cfg.prune, "max_rms_wdw", None):
            raise ValueError("Pruning RMS wdw cap changed on resume")
        if previous_config.get("prune", {}).get("rms_backfill_cap") != getattr(cfg.prune, "rms_backfill_cap", None):
            raise ValueError("Pruning RMS backfill cap changed on resume")
        target = getattr(cfg.prune, "adaptive_cut_target", None)
        if previous_config.get("prune", {}).get("adaptive_cut_target") != target or target is not None and any(
            previous_config["prune"].get(key) != getattr(cfg.prune, key) for key in ("budget_pos", "budget_neg", "max_count")
        ):
            raise ValueError("Adaptive pruning target or signed budget changed on resume")
        previous_precision = previous_train.get("precision", "bf16")
        precision = getattr(cfg.train, "precision", "bf16")
        if previous_precision != precision:
            raise ValueError("Training precision changed on resume")
        if precision == "fp16":
            previous_batch = previous_config["data"]["batch_size"] * previous_train.get("grad_accum_steps", 1)
            batch = cfg.data.batch_size * getattr(cfg.train, "grad_accum_steps", 1)
            if (previous_batch, previous_config["seed"]) != (batch, cfg.seed):
                raise ValueError("Effective training batch or seed changed on FP16 resume")
        if previous_train.get("staged_endpoint") != staged_endpoint:
            raise ValueError("Training stage changed on resume")
        if previous_train.get("recovery") != to_dict(recovery) and not (
            staged_endpoint is not None and not a.stop_at_stage and paired_recovery_extension(
                previous_train.get("recovery"), to_dict(recovery), staged_endpoint, start + cfg.train.steps,
            )
        ):
            raise ValueError("Holdout recovery gate changed on resume")
        if previous_config["train"].get("recovery_prefix") != to_dict(recovery_prefix):
            raise ValueError("Recovery history changed on resume")
        if previous_config.get("model", {}).get("drop_rate", cfg.model.drop_rate) != cfg.model.drop_rate:
            raise ValueError("Classifier dropout changed on resume")
        if previous_config.get("model", {}).get("selective_checkpoint_stages") != getattr(
            cfg.model, "selective_checkpoint_stages", None
        ):
            raise ValueError("Selective activation checkpointing stages changed on resume")
        if previous_config.get("aug", {}).get("smoothing", cfg.aug.smoothing) != cfg.aug.smoothing:
            raise ValueError("Label smoothing changed on resume")
        if previous_config.get("aug", {}).get("train_img_size") != getattr(cfg.aug, "train_img_size", None):
            raise ValueError("Training image size changed on resume")
        if previous_train.get("full_resolution_after") != getattr(cfg.train, "full_resolution_after", None):
            raise ValueError("Training resolution switch changed on resume")
        averaged = getattr(cfg.train, "recovery_weight_average_every", None)
        if (previous_train.get("recovery_weight_average_every") != averaged or averaged is not None and pack_path and (
            previous_train.get("eval_every"), previous_train.get("eval_relative", False)
        ) != (cfg.train.eval_every, getattr(cfg.train, "eval_relative", False))):
            raise ValueError("Recovery weight averaging changed on resume")
        if previous_train.get("fixed_recovery_average_start") != getattr(cfg.train, "fixed_recovery_average_start", None):
            raise ValueError("Fixed recovery averaging anchor changed on resume")
        if previous_train.get("fixed_recovery_sam_radius") != getattr(cfg.train, "fixed_recovery_sam_radius", None):
            raise ValueError("Fixed-mask SAM radius changed on resume")
        if previous_train.get("moving_recovery_average_start") != getattr(cfg.train, "moving_recovery_average_start", None):
            raise ValueError("Moving recovery averaging anchor changed on resume")
        if (previous_train.get("deterministic_recovery_holdout", False) != deterministic_holdout
                or previous_train.get("deterministic_recovery_holdout_start")
                != getattr(cfg.train, "deterministic_recovery_holdout_start", None)):
            raise ValueError("Deterministic recovery holdout changed on resume")
        previous_early_holdout = previous_train.get("early_holdout_every")
        early_holdout = getattr(cfg.train, "early_holdout_every", None)
        if (type(previous_early_holdout) is not type(early_holdout) or previous_early_holdout != early_holdout
                or previous_train.get("early_holdout_until_step") != getattr(cfg.train, "early_holdout_until_step", None)):
            raise ValueError("Early holdout cadence changed on resume")
        if previous_train.get("averaged_recovery_margin_weight") != getattr(cfg.train, "averaged_recovery_margin_weight", None):
            raise ValueError("Averaged recovery margin weight changed on resume")
        if previous_train.get("averaged_recovery_rank_temperature") != getattr(cfg.train, "averaged_recovery_rank_temperature", None):
            raise ValueError("Averaged recovery rank temperature changed on resume")
        if previous_train.get("averaged_recovery_rank_from_start", False) != getattr(cfg.train, "averaged_recovery_rank_from_start", False):
            raise ValueError("Rank-loss start changed on resume")
        if previous_config.get("collector", {}).get("enabled", True) != cfg.collector.enabled:
            raise ValueError("Gradient collection changed on resume")
        if previous_train.get("label_smoothing_switch") != to_dict(getattr(cfg.train, "label_smoothing_switch", None)):
            raise ValueError("Label smoothing switch changed on resume")
        if previous_train.get("head_only", False) != getattr(cfg.train, "head_only", False):
            raise ValueError("Classifier-only recovery changed on resume")
        if previous_train.get("head_only_after") != getattr(cfg.train, "head_only_after", None):
            raise ValueError("Delayed classifier-only recovery changed on resume")
        if previous_train.get("recovery_affine", False) != getattr(cfg.train, "recovery_affine", False):
            raise ValueError("Affine recovery changed on resume")
        if previous_train.get("fixed_tail_blocks") != getattr(cfg.train, "fixed_tail_blocks", None):
            raise ValueError("Fixed tail blocks changed on resume")
        if previous_train.get("averaged_fixed_tail_blocks") != getattr(cfg.train, "averaged_fixed_tail_blocks", None):
            raise ValueError("Averaged fixed tail blocks changed on resume")
        if previous_train.get("averaged_fixed_backbone_blocks") != getattr(cfg.train, "averaged_fixed_backbone_blocks", None):
            raise ValueError("Averaged fixed backbone blocks changed on resume")
        if previous_train.get("averaged_fixed_backbone_only", False) != getattr(cfg.train, "averaged_fixed_backbone_only", False):
            raise ValueError("Averaged fixed backbone scope changed on resume")
        if previous_train.get("bounded_minimum_net") != getattr(cfg.train, "bounded_minimum_net", None):
            raise ValueError("Bounded minimum net removals changed on resume")
        for field in ("recovery_switch_step", "recovery_lr", "averaged_recovery_switch_step", "averaged_recovery_lr",
                      "classifier_start_step", "classifier_lr"):
            if previous_config["optim"].get(field) != getattr(cfg.optim, field, None):
                raise ValueError("Recovery LR phase changed on resume")
        if getattr(cfg.optim, "averaged_recovery_lr", None) is not None and any(
            previous_config["optim"].get(field) != getattr(cfg.optim, field) for field in ("lr", "schedule")
        ):
            raise ValueError("Averaged recovery base LR or schedule changed on resume")
        if "linear_tail_recovery" in (cfg.optim.schedule, previous_config["optim"].get("schedule")) and any(
            previous_config["optim"].get(field) != getattr(cfg.optim, field, None)
            for field in ("lr", "schedule", "recovery_start_step", "recovery_decay_steps", "min_lr_ratio")
        ):
            raise ValueError("Linear recovery tail changed on resume")
        clipped_collection = getattr(cfg.optim, "clip_grad_before_collect", False)
        if (previous_config["optim"].get("clip_grad_before_collect", False) != clipped_collection
                or clipped_collection and previous_config["optim"].get("clip_grad") != cfg.optim.clip_grad):
            raise ValueError("Gradient collection clipping changed on resume")
        previous = previous_config["init"]
        if (previous.get("saved_mask_repair_sha256") != repair_digest
                or repair_digest is not None and previous.get("ckpt") != cfg.init.ckpt):
            raise ValueError("Saved mask repair changed on resume")
        if (previous.get("selection_sha256"), previous.get("selection_offsets")) != (schedule_id, offsets):
            raise ValueError("Selection schedule changed on resume")
        if schedule_id is not None and previous.get("ckpt") != cfg.init.ckpt:
            raise ValueError("Selection source changed on resume")
        if (previous.get("exchange_offset"), previous.get("exchange_sha256")) != (exchange_offset, exchange_id):
            raise ValueError("Exchange plan changed on resume")
        if (previous.get("attenuation_steps"), previous.get("attenuation_interval")) != (
            attenuation_steps, attenuation_interval,
        ):
            raise ValueError("Attenuation schedule changed on resume")
    cfg.init.selection_sha256 = schedule_id
    if exchange_id is not None:
        cfg.init.exchange_sha256 = exchange_id
    serialized = to_dict(cfg)
    if staged_endpoint is not None and a.resume:
        immutable = {**serialized, "train": {key: value for key, value in serialized["train"].items() if key != "recovery"}}
        prior = {**previous_config, "train": {key: value for key, value in previous_train.items() if key != "recovery"}}
        if prior != immutable:
            raise ValueError("A staged resume changed the original training recipe")
    staged_config = config_path.with_suffix(".tmp")
    staged_config.write_text(json.dumps(serialized, indent=2))
    staged_config.replace(config_path)
    if a.resume or cfg.init.ckpt:
        # every weight comes from the checkpoint: skip the Gemma download/load (a second 1.2 GB CPU model copy
        # and 1.1 GB of page cache) and the probe head
        cfg.model.pretrained, cfg.model.head = False, None

    if not loaded_calibration:
        configure_cuda_training()

    state = build_state(cfg)
    if start is None:
        start = json.loads((init / "meta.json").read_text())["step"] if init else 0
    if dense and (getattr(cfg.train, "collect_until_step", None) != start + DENSE_LAST_CUT + RETURN_OFFSET
                  or getattr(cfg.train, "moving_recovery_average_start", None) != start + 1000):
        raise ValueError("The ten-cut collector and averaged recovery must align to the verified checkpoint")
    repair_stats = None
    fresh_window = not a.resume and getattr(cfg.prune, "fresh_window", False)
    if fresh_window and (state.pruner is None or state.collector is None):
        raise ValueError("Fresh pruning windows require a pruner and gradient collector")
    if a.resume:
        resume_path = resume_path if resume_path is not None else checkpoint.resolve(run_dir, a.resume)
        load_training_checkpoint(state, resume_path)
        if live_consensus and state.tracker.get(PANEL_CONSENSUS_STOP) == state.step:
            state.stop = True
        if stage2_fraction is not None and state.tracker.get(STAGE2_ALLOCATION_STOP) == state.step:
            state.stop = True
        if state.tracker.get("saved_mask_repair", {}).get("sha256") != repair_digest:
            raise ValueError("Resumed checkpoint differs from the saved mask repair plan")
    elif init:
        load_started = time.monotonic()
        component_timings = {}
        load_training_checkpoint(state, init, branch=True, fresh_gradients=fresh_window, component_timings=component_timings)
        load_seconds = time.monotonic() - load_started
        if repair_path is not None:
            repair_stats = apply_saved_repair(state, init, repair_path, repair_digest)
    elif fresh_window:
        state.collector.reset()
    logger = Logger(run_dir)
    if init and not a.resume:
        logger.log(state.step, "init", ckpt=str(init), load_seconds=load_seconds,
                   load_components=component_timings, fresh_gradient_window=fresh_window)
        if repair_stats is not None:
            logger.log(state.step, "saved_mask_repair", **repair_stats)
    if pack_path and (not init or not cfg.prune.enabled or not cfg.prune.fresh_window or cfg.init.damage
                      or getattr(cfg.init, "selection", None) or cfg.prune.budget_neg):
        raise ValueError("Bounded cuts require an unmodified parent with fresh positive gradients")
    if repairs_recent and not a.resume and (state.removed_since_defrost or state.defroster.pending_recent is not None):
        raise ValueError("Recent-victim defrost requires a parent that finished its scheduled returns")
    if pack_path:
        from fast_pruning import QualityStop

        digest = getattr(cfg.prune, "bounded_digest", None)
        try:
            if loaded_calibration:
                digest = loaded_calibration_digest(state, init, Path(pack_path), resume=bool(a.resume))
                if state.device.type == "cuda":
                    torch.cuda.empty_cache()
            pack = verified_bounded_pack(state, init, pack_path, digest)
        except QualityStop as exc:
            print(exc, file=sys.stderr, flush=True)
            raise SystemExit(os.EX_UNAVAILABLE) from exc
        except (ValueError, KeyError, FileNotFoundError) as exc:
            # A final run also uses immutable archived inputs. A corrupt pack
            # must reach the controller's input-error path on the first failure.
            if not loaded_calibration and not final:
                raise
            print(exc, file=sys.stderr, flush=True)
            raise SystemExit(os.EX_DATAERR) from exc
        if loaded_calibration:
            configure_cuda_training()
    if init and not a.resume:
        parent_tracker = json.loads((init / "meta.json").read_text()).get("tracker") or {}
        inherited_interval = parent_tracker.get("protection_every", 250)
        if cfg.prune.enabled and cfg.defrost.enabled and getattr(cfg.defrost, "rebase_on_branch", False):
            state.halt.rebase_protection(inherited_interval, cfg.prune.every)
            state.tracker["protection_every"] = cfg.prune.every
        elif "protection_every" in parent_tracker:
            state.tracker["protection_every"] = inherited_interval
    if pack_path:
        apply_bounded_opening(state, pack, digest, resume=bool(a.resume))
        if panel_floor is not None or live_consensus:
            state.collector.configure_panels([i for i, item in enumerate(state.prunables)
                                             if item.name in state.channel_pairs and i not in state.pruner.exclude],
                                            cfg.prune.every)
            state.panel_collect_until = start + last_cut_offset
        if not a.resume:
            stage_bounded_defrost(state, pack["edits"])
            logger.log(state.step, "prune", **pack["stats"], method=cfg.prune.bounded_method,
                       first_mask_sha256=digest, collector_source="fresh_parent_training_images")
        del pack
    if recovery_prefix is not None:
        if (
            recovery is None or not init or cfg.prune.enabled or cfg.defrost.enabled
            or cfg.train.eval_at_start or cfg.init.damage or getattr(cfg.init, "selection", None)
            or [row["step"] for row in recovery_prefix.holdout]
            != list(range(recovery_prefix.start, start + 1, cfg.train.eval_every))
            or not recovery_prefix.start < start
        ):
            raise ValueError("Recovery prefix requires consecutive prior evaluations ending at the fixed-mask source")
        if not a.resume:
            state.tracker["recovery_holdout"] = recovery_prefix.holdout[-5:]
    if not a.resume and cfg.init.damage:
        st = damage.apply(cfg.init.damage, state.halt)
        print(f"damage: {st}", flush=True)
        logger.log(state.step, "damage", **st)
    schedule = exchange = attenuation = None
    if exchange_id is not None:
        saved_exchange = None
        if resume_path is not None:
            saved_exchange = torch.load(resume_path / "exchange.pt", map_location="cpu", weights_only=True)
        exchange = FixedDensityExchange(
            cfg.init.selection, reserve, state, start, exchange_offset, resume=saved_exchange,
        )
        state.exchange = exchange
    elif attenuation_steps is not None:
        from sparsify.pruning.attenuation import AttenuatedSelection

        attenuation = AttenuatedSelection(
            cfg.init.selection, state, start, attenuation_interval, attenuation_steps,
        )
    elif offsets is not None:
        schedule = damage.ScheduledSelection(cfg.init.selection, state, start, offsets)
    elif not a.resume and getattr(cfg.init, "selection", None):
        if cfg.init.damage or not init:
            raise ValueError("Audited selection requires init checkpoint and no other damage")
        st = damage.apply_selection(cfg.init.selection, state.halt, state.prunables)
        print(f"selection: {st}", flush=True)
        logger.log(state.step, "damage", **st)
    max_steps = start + cfg.train.steps if cfg.train.steps else cfg.train.max_steps
    if a.stop_at_stage:
        max_steps = staged_endpoint
    augmentation = aug_cfg(cfg)
    staged_resolution = getattr(cfg.train, "full_resolution_after", None) is not None
    loader_options = {"persistent_workers": False} if staged_resolution else {}
    loader, sampler = train_loader(cfg.data.root, augmentation, cfg.data.batch_size, cfg.seed, cfg.data.workers,
                                   **loader_options)

    def full_resolution_loader():
        return train_loader(cfg.data.root, replace(augmentation, train_img_size=None),
                            cfg.data.batch_size, cfg.seed, cfg.data.workers)
    evals = {}
    for split in cfg.data.eval_splits:
        if not paths(cfg.data.root, split, cfg.aug.img_size, cfg.aug.eval_crop_pct)[0].exists():
            print(f"warning: no {split} memmap at crop {cfg.aug.eval_crop_pct} (scripts/predecode.py); skipped")
            continue
        # Frequent safety checks reuse these file-backed, reclaimable pages.
        frequent_holdout = split == "holdout" and 0 < cfg.train.eval_every <= RECOVERY_INTERVAL
        mm = MemmapImages(cfg.data.root, split, cfg.aug.img_size, cfg.aug.eval_crop_pct, drop_cache=not frequent_holdout)
        evals[split] = lambda mm=mm: mm.batches(cfg.data.eval_batch_size, str(state.device))
    hooks = standard_hooks(state, logger, run_dir, evals, start=start, terminal_step=max_steps)
    if (probe_offsets := getattr(cfg.train, "event_probe_offsets", None)) is not None:
        hooks = event_probe_hooks(state, hooks, run_dir, start, probe_offsets, first_cut_applied=bool(pack_path))
    before_step = schedule.apply_due if schedule is not None else None
    after_backward = None
    if exchange is not None:
        before_step = exchange.apply_initial
        after_backward = exchange.collect

        def exchange_hook(state):
            event = exchange.apply(state)
            logger.log(state.step, "damage", **event)
            print(f"exchange at step {state.step}: {event}", flush=True)

        hooks.insert(0, Hook(max_steps - start, exchange_hook, start + exchange_offset, "exchange"))
    if attenuation is not None:
        def attenuation_hook(state):
            event = attenuation.apply_due(state)
            if event is not None:
                logger.log(state.step, "damage" if event["n"] else "attenuation", **event)

        hooks.insert(0, Hook(attenuation_interval, attenuation_hook, start, "attenuation",
                             after=start, until=start + attenuation_steps))
    trained_cleanly = False
    save_after_error = getattr(cfg.train, "save_on_error", True) and all(
        action is None for action in (recovery, schedule, exchange, attenuation, repair_path)
    ) and not getattr(cfg.prune, "compensated_attenuation", False) and getattr(cfg.train, "fixed_recovery_sam_radius", None) is None
    try:
        if evals and not a.resume:
            if cfg.train.eval_at_start:
                next(h for h in hooks if h.name == "eval").fn(state, track=False)
            elif getattr(cfg.train, "deterministic_recovery_holdout", False) and getattr(cfg.model, "compile", False):
                # The initial evaluation normally reserves this allocator headroom before the first compiled update.
                autotune_headroom(3.0, str(state.device))
        resolution_options = {"full_resolution_loader": full_resolution_loader} if staged_resolution else {}
        train(state, loader, sampler, max_steps, hooks, logger, cfg.train.log_every,
              before_step=before_step, after_backward=after_backward, **resolution_options)
        trained_cleanly = True
    except BoundedNetShortfall as exc:
        # This guard runs after a complete cut or return, so its mask can still support a new branch.
        save_after_error = (not isinstance(exc, Stage2MaskShortfall)
                            and getattr(cfg.prune, "bounded_budget_carry_multiplier", None) is not None)
        print(exc, file=sys.stderr, flush=True)
        raise SystemExit(os.EX_PROTOCOL) from exc
    finally:
        # A failed step can leave the mask or optimizer only partly updated.
        # The loop handles a graceful signal by returning after a completed step.
        try:
            if ((trained_cleanly or save_after_error)
                    and cfg.train.save_final
                    and state.step > start and checkpoint.exists(run_dir, state.step) is None):
                # The loop has already finished, so let its last consistent state commit.
                stop_signal = signal.signal(signal.SIGTERM, signal.SIG_IGN)
                try:
                    checkpoint.save(state, run_dir, keep_last=cfg.train.keep_last)
                finally:
                    signal.signal(signal.SIGTERM, stop_signal)
        finally:
            if getattr(state, "_terminal_payload", None) is not None:
                checkpoint.discard_terminal_payload(state)
        logger.close()
        me = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
        gpu = (torch.cuda.max_memory_allocated(state.device) / 2**30
               if torch.cuda.is_available() and state.device.type == "cuda" else 0)
        print(f"peak host RSS: main {me:.2f} GiB, largest child {kids:.2f} GiB | peak GPU alloc {gpu:.2f} GiB")

    if (trained_cleanly and not state.stop and state.step == max_steps and deterministic_holdout
            and state.device.type == "cuda" and state.precision == "bf16" and state.pruner is state.defroster is None
            and "holdout" in evals):
        try:
            from sparsify.train.evaluate_audit import REQUEST, run_requested_audit

            if (run_dir / REQUEST).is_file() and checkpoint.exists(run_dir, state.step) is not None:
                run_requested_audit(run_dir, state.model, evals["holdout"], parent=getattr(cfg.init, "ckpt", None), step=state.step)
        except Exception as error:  # noqa: BLE001
            # A diagnostic failure cannot invalidate a committed control.
            print(f"Optional evaluation audit failed after checkpointing: {error}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
