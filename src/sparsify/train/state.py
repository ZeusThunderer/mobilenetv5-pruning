"""Everything a run needs, built from a config. Mirrors the seminar's `State` namespace."""
import math
from types import SimpleNamespace

import torch

from ..data.transforms import AugCfg, GpuBatch
from ..models.params import param_groups, prunable, pruning_exclusions
from ..pruning.collector import GradientsCollector
from ..pruning.defroster import Defroster
from ..pruning.halt import HaltWeights
from ..pruning.pruner import SignedPruner
from .loop import (
    compile_forward,
    configure_training,
    freeze_backbone_prefix,
    freeze_encoder,
)


def aug_cfg(cfg) -> AugCfg:
    a = vars(cfg.aug).copy()
    a["scale"] = tuple(a["scale"])
    return AugCfg(**a)


def lr_lambda(o):
    averaged_lr = getattr(o, "averaged_recovery_lr", None)
    averaged_switch = getattr(o, "averaged_recovery_switch_step", None)
    if (averaged_lr is not None or averaged_switch is not None) and o.schedule != "step_recovery":
        raise ValueError("Averaged recovery LR requires the scheduled lower recovery LR")
    if o.schedule == "classifier_recovery":
        switch = getattr(o, "classifier_start_step", None)
        head_lr = getattr(o, "classifier_lr", None)
        if (type(switch) is not int or switch < 0 or type(head_lr) not in (int, float)
                or not math.isfinite(head_lr) or head_lr <= 0 or not math.isfinite(o.lr) or o.lr <= 0):
            raise ValueError("Classifier recovery requires a step and two positive learning rates")
        return lambda step: head_lr / o.lr if step >= switch else 1.0

    if o.schedule == "step_recovery":
        switch = o.recovery_switch_step
        low = o.recovery_lr
        if type(switch) is not int or switch < 0 or not 0 < low <= o.lr:
            raise ValueError("Recovery switch requires a nonnegative step and a positive lower LR")
        if averaged_lr is not None or averaged_switch is not None:
            if (type(averaged_switch) is not int or averaged_switch <= switch
                    or type(averaged_lr) not in (int, float) or not low < averaged_lr <= o.lr < math.inf):
                raise ValueError("Averaged recovery LR must rise after the lower LR and stay at or below the initial LR")

            def averaged_recovery(step):
                if step >= averaged_switch:
                    return averaged_lr / o.lr
                return low / o.lr if step >= switch else 1.0

            return averaged_recovery
        return lambda step: low / o.lr if step >= switch else 1.0

    if o.schedule == "fixed_mask_recovery":
        switch = o.recovery_switch_step
        raised = o.recovery_lr
        if type(switch) is not int or switch < 0 or not 0 < o.lr < raised < math.inf:
            raise ValueError("Fixed-mask recovery requires a nonnegative step and a higher finite LR")
        return lambda step: raised / o.lr if step >= switch else 1.0

    if o.schedule in ("linear_recovery", "linear_tail_recovery"):
        anchor = getattr(o, "recovery_start_step", None)
        duration = getattr(o, "recovery_decay_steps", None)
        floor = o.min_lr_ratio
        if type(anchor) is not int or anchor < 0:
            raise ValueError("Linear recovery requires a nonnegative absolute step anchor")
        if type(duration) is not int or duration <= 0:
            raise ValueError("Linear recovery requires a positive decay duration")
        if not 0 < floor <= 1:
            raise ValueError("Linear recovery requires a minimum LR ratio in (0, 1]")

        def recovery(step: int) -> float:
            progress = min(1.0, max(0, step - anchor) / duration)
            return 1 - (1 - floor) * progress

        return recovery

    def f(step: int) -> float:
        if step < o.warmup_steps:
            return (step + 1) / o.warmup_steps
        if o.schedule == "cosine":
            t = min(1.0, (step - o.warmup_steps) / max(1, o.total_steps - o.warmup_steps))
            return o.min_lr_ratio + (1 - o.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))
        return 1.0
    return f


def apply_hparams(state) -> None:
    """Write the config's optimizer hyperparameters into the optimizer and LR schedule.

    Called after every checkpoint load: `optimizer.load_state_dict` restores the *saved* lr/wd/betas/eps and the
    scheduler its saved `base_lrs`, so without this a branch or mid-run re-tune would silently keep the old values.
    With an unchanged config every value is recomputed to the same float, so resume stays bit-identical.
    """
    o, opt, sch = state.cfg.optim, state.optimizer, state.scheduler
    ld = getattr(o, "layer_decay", 1.0)
    depths = list(dict.fromkeys(g["name"].split("/", 1)[1] for g in opt.param_groups))
    f = lr_lambda(o)
    if o.schedule in ("linear_recovery", "linear_tail_recovery", "step_recovery", "classifier_recovery") and (
        sch.last_epoch != state.step
        or (o.schedule == "linear_recovery" and state.step < o.recovery_start_step)
    ):
        raise ValueError("Checkpoint step and scheduler position must agree with the recovery schedule")
    for g in opt.param_groups:
        g["lr_scale"] = ld ** (len(depths) - 1 - depths.index(g["name"].split("/", 1)[1]))
        g["initial_lr"] = o.lr * g["lr_scale"]
        g["weight_decay"] = o.weight_decay if g["kind"] == "decay" else 0.0
        if g["kind"] != "bias":
            g["betas"] = tuple(o.betas)
        g["eps"] = o.eps
    sch.base_lrs = [g["initial_lr"] for g in opt.param_groups]
    sch.lr_lambdas = [f] * len(opt.param_groups)
    for g, base in zip(opt.param_groups, sch.base_lrs, strict=True):
        g["lr"] = base * f(sch.last_epoch)
    sch._last_lr = [g["lr"] for g in opt.param_groups]
    # same for the pruning settings: the saved β / budgets / defrost settings must not override a re-tuned config
    if state.collector is not None:
        state.collector.beta = state.cfg.collector.beta
    p, d = state.cfg.prune, state.cfg.defrost
    if state.pruner is not None:
        if not getattr(p, "target_compression", None):  # with the rate controller the saved budgets are its state
            state.pruner.budget_pos, state.pruner.budget_neg = p.budget_pos, p.budget_neg
        state.pruner.noise_floor, state.pruner.max_count = p.noise_floor, p.max_count
    if state.defroster is not None:
        state.defroster.ratio, state.defroster.protect_ticks = d.ratio, d.protect_ticks


def load_head(model: torch.nn.Module, path: str) -> None:
    """Initialize `classifier` from a linear-probe file {"weight": [C, D], "bias": [C]}."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        model.classifier.weight.copy_(d["weight"])
        model.classifier.bias.copy_(d["bias"])
    print(f"classifier initialized from {path}", flush=True)


def build_state(cfg, model: torch.nn.Module | None = None, num_classes: int = 1000) -> SimpleNamespace:
    dev = torch.device(cfg.device)
    if model is None:
        from ..models.mnv5 import build_model
        m = cfg.model
        model = build_model(num_classes, m.pretrained, m.drop_rate, m.drop_path_rate, m.grad_checkpointing)
        if getattr(m, "head", None):
            load_head(model, m.head)
    model = model.to(dev).to(memory_format=torch.channels_last)
    items = prunable(model)
    params = [i.param for i in items]
    o = cfg.optim
    groups = param_groups(model, o.lr, o.weight_decay, layer_decay=getattr(o, "layer_decay", 1.0))
    optimizer = torch.optim.AdamW(groups, lr=o.lr, betas=tuple(o.betas),
                                  eps=o.eps, fused=dev.type == "cuda")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda(o))
    p, d = cfg.prune, cfg.defrost
    if (p.enabled or d.enabled) and not cfg.collector.enabled:
        raise ValueError("Moving masks require gradient collection")
    head_only = getattr(cfg.train, "head_only", False)
    recovery_affine = getattr(cfg.train, "recovery_affine", False)
    fixed_tail = getattr(cfg.train, "fixed_tail_blocks", None)
    stages = getattr(cfg.model, "selective_checkpoint_stages", None)
    if type(head_only) is not bool:
        raise ValueError("train.head_only must be boolean")
    if type(recovery_affine) is not bool or recovery_affine and (
        not head_only and getattr(cfg.train, "head_only_after", None) is None
    ):
        raise ValueError("Affine recovery requires a fixed-mask classifier phase")
    if head_only:
        if p.enabled or d.enabled:
            raise ValueError("Classifier-only recovery requires a fixed mask")
        freeze_encoder(model, include_affine=recovery_affine)
    if fixed_tail is not None:
        if (p.enabled or d.enabled or cfg.collector.enabled or head_only or stages is not None
                or getattr(cfg.train, "head_only_after", None) is not None):
            raise ValueError("Fixed tail recovery needs an unchanged mask and an exclusive training phase")
        # Build the optimizer before freezing so every parameter retains its
        # original group and moments for the next full-model branch.
        freeze_backbone_prefix(model, fixed_tail)
    compile_model = getattr(cfg.model, "compile", False)
    forward = compile_forward(model, cfg) if compile_model else model
    training = {}
    if stages is not None:
        from ..models.mnv5 import SelectiveCheckpointForward

        if head_only or getattr(cfg.train, "head_only_after", None) is not None:
            raise ValueError("Selective activation checkpointing requires full-model training")
        selective_forward = SelectiveCheckpointForward(model, stages=stages)
        training["training_forward"] = compile_forward(selective_forward, cfg) if compile_model else selective_forward
    return configure_training(SimpleNamespace(
        cfg=cfg, device=dev, model=model, fwd=forward,
        prunables=items, optimizer=optimizer, scheduler=scheduler,
        collector=GradientsCollector(params, cfg.collector.beta) if cfg.collector.enabled else None,
        halt=HaltWeights(params),
        pruner=SignedPruner(p.budget_pos, p.budget_neg, p.noise_floor, p.max_count,
                            exclude=pruning_exclusions(items, getattr(p, "exclude_groups", None) or (),
                                                       getattr(p, "layer_prefix", None))) if p.enabled else None,
        defroster=Defroster(d.ratio, d.protect_ticks, restore_fraction=getattr(d, "restore_fraction", .5),
                            return_step_divisor=getattr(d, "return_step_divisor", 1)) if d.enabled else None,
        gpu_train=GpuBatch(aug_cfg(cfg), num_classes, device=str(dev)),
        step=0, removed_since_defrost=0, stop=False,
        tracker={"best": None, "best_step": None, "bad": 0},  # holdout top-1 for `best` checkpoints + early stop
        **training,
    ))
