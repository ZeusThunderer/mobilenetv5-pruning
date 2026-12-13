"""Step-based training loop with periodic hooks (seminar `Train`, but hooks fire every K steps, not per epoch).

Optimizer steps consume one effective batch. Periodic hooks and the scheduler advance only after a
successful update. FP16 retries use the same microbatches and augmentation seeds at a reduced scale.
"""
import math
import signal
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from types import SimpleNamespace

import torch

from ..data.seeding import seed_step
from .averaging import RecoveryWeightAverage


@dataclass
class Hook:
    every: int
    fn: Callable
    offset: int = 0
    name: str = ""
    after: int | None = None
    until: int | None = None

    def due(self, step: int) -> bool:
        return (
            self.every > 0
            and (self.after is None or step > self.after)
            and (self.until is None or step <= self.until)
            and step % self.every == self.offset % self.every
        )


def soft_ce(logits: torch.Tensor, y: torch.Tensor, smoothing: float) -> torch.Tensor:
    logits = logits.float()
    if y.dim() == 2:  # soft targets from mixup (smoothing already applied)
        return torch.sum(-y * torch.log_softmax(logits, -1), -1).mean()
    return torch.nn.functional.cross_entropy(logits, y, label_smoothing=smoothing)


def _gradient_norm(gradients):
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))


@contextmanager
def masked_sam_perturbation(state, radius):
    """Use a gradient-directed perturbation on live weights and restore the exact model."""
    with torch.no_grad():
        for parameter, mask in zip(state.halt.params, state.halt.masks, strict=True):
            if parameter.grad is not None:
                parameter.grad.masked_fill_(mask, 0.)
        parameters = [parameter for parameter in state.model.parameters() if parameter.grad is not None]
        gradients = [parameter.grad for parameter in parameters]
        norm = _gradient_norm(gradients)
        if not torch.isfinite(norm):
            raise FloatingPointError("The fixed-mask SAM gradient is nonfinite")
        original = [parameter.detach().clone() for parameter in parameters]
        buffers = tuple(state.model.buffers())
        original_buffers = [buffer.detach().clone() for buffer in buffers]
    try:
        with torch.no_grad():
            torch._foreach_mul_(gradients, radius / norm.clamp_min(1e-12))
            torch._foreach_add_(parameters, gradients)
        del gradients
        yield
    finally:
        with torch.no_grad():
            torch._foreach_copy_(parameters, original)
            for buffer, saved in zip(buffers, original_buffers, strict=True):
                buffer.copy_(saved)


def averaged_recovery_loss(logits: torch.Tensor, labels: torch.Tensor, margin_weight: float,
                           rank_temperature: float | None = None) -> torch.Tensor:
    if (logits.ndim != 2 or logits.shape[1] < 2 or labels.ndim != 1
            or labels.shape[0] != logits.shape[0] or labels.dtype != torch.long):
        raise ValueError("Averaged recovery margin requires hard class labels and at least two logits")
    logits = logits.float()
    ce = soft_ce(logits, labels, 0.)
    largest, indices = logits.topk(2, dim=1)
    competitor = torch.where(indices[:, 0] == labels, largest[:, 1], largest[:, 0])
    correct = logits.gather(1, labels[:, None]).squeeze(1)
    gap = competitor - correct
    # The bounded ranking penalty concentrates its gradient near ties. CE
    # still supplies a gradient to large mistakes and the other classes.
    penalty = (torch.nn.functional.softplus(gap) if rank_temperature is None
               else torch.sigmoid(gap / rank_temperature))
    return ce + margin_weight * penalty.mean()


def compile_forward(forward, cfg):
    crop = getattr(cfg.aug, "train_img_size", None)
    if crop is not None and crop != cfg.aug.img_size:
        # Training and holdout use fixed spatial shapes. Keep separate compiled specializations.
        return torch.compile(forward, dynamic=False)
    return torch.compile(forward)


def _label_smoothing_switch(train_cfg) -> tuple[int, float] | None:
    switch = getattr(train_cfg, "label_smoothing_switch", None)
    if switch is None:
        return None
    if isinstance(switch, SimpleNamespace):
        switch = vars(switch)
    if not isinstance(switch, Mapping) or switch.keys() != {"step", "value"}:
        raise ValueError("train.label_smoothing_switch requires a mapping with step and value")
    step, value = switch["step"], switch["value"]
    if type(step) is not int or step <= 0:
        raise ValueError("train.label_smoothing_switch.step must be a positive absolute integer step")
    if type(value) not in (int, float) or not 0 <= value < 1:
        raise ValueError("train.label_smoothing_switch.value must be finite and in [0, 1)")
    return step, float(value)


def freeze_encoder(model, *, include_affine=False):
    head = getattr(model, "classifier", None)
    if not isinstance(head, torch.nn.Module):
        raise TypeError("Classifier-only recovery requires a classifier module")
    head_parameters = {id(parameter) for parameter in head.parameters()}
    if not head_parameters:
        raise ValueError("Classifier-only recovery requires trainable classifier parameters")
    for name, parameter in model.named_parameters():
        affine = include_affine and (name.endswith(".gamma") or parameter.ndim == 1 and name.endswith(".weight"))
        parameter.requires_grad_(id(parameter) in head_parameters or affine)


def feature_tail_modules(model, last_blocks):
    stages = getattr(model, "blocks", None)
    aggregation, head = getattr(model, "msfa", None), getattr(model, "classifier", None)
    if (not isinstance(stages, torch.nn.Sequential) or not len(stages)
            or not isinstance(stages[-1], torch.nn.Sequential)
            or not all(isinstance(module, torch.nn.Module) for module in (aggregation, head))):
        raise ValueError("Fixed tail recovery requires a staged backbone with multiscale aggregation and a classifier")
    if type(last_blocks) is not int or not 0 <= last_blocks <= len(stages[-1]):
        raise ValueError("Fixed tail recovery must select a suffix of the last stage")
    suffix = stages[-1][len(stages[-1]) - last_blocks:]
    return suffix, aggregation, head


def named_backbone_modules(model, coordinates, *, backbone_only=False):
    stages = getattr(model, "blocks", None)
    aggregation, head = getattr(model, "msfa", None), getattr(model, "classifier", None)
    if (not isinstance(stages, torch.nn.Sequential) or not len(stages)
            or not all(isinstance(module, torch.nn.Module) for module in (aggregation, head))):
        raise ValueError("Named backbone recovery requires staged blocks, multiscale aggregation and a classifier")
    if type(coordinates) is not list:
        raise ValueError("Named backbone recovery requires a list of [stage, block] pairs")
    blocks = {}
    for pair in coordinates:
        if type(pair) is not list or len(pair) != 2 or any(type(index) is not int or index < 0 for index in pair):
            raise ValueError("Named backbone recovery coordinates must be nonnegative integer pairs")
        stage, block = pair
        if (stage >= len(stages) or not isinstance(stages[stage], torch.nn.Sequential) or block >= len(stages[stage])):
            raise ValueError("Named backbone recovery coordinate lies outside the model")
        if (stage, block) in blocks:
            raise ValueError("Named backbone recovery coordinates must be unique")
        blocks[stage, block] = stages[stage][block]
    if backbone_only:
        if not blocks:
            raise ValueError("Backbone-only recovery needs at least one trainable block")
        return tuple(blocks.values())
    return (*blocks.values(), aggregation, head)


def _set_trainable_modules(model, modules):
    trainable = {id(parameter) for module in modules for parameter in module.parameters()}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in trainable)


def freeze_backbone_prefix(model, last_blocks):
    """Train the multiscale aggregation, classifier and a suffix of the final stage."""
    _set_trainable_modules(model, feature_tail_modules(model, last_blocks))
    # Frozen layers need no saved activations. The trainable late blocks run at
    # low spatial resolution and can keep their activations instead of recomputing them.
    model.set_grad_checkpointing(False)


def configure_training(state):
    train_cfg = state.cfg.train
    average_every = getattr(train_cfg, "recovery_weight_average_every", None)
    average_new_fraction = getattr(train_cfg, "recovery_average_new_fraction", None)
    activation_step = getattr(train_cfg, "fixed_recovery_average_start", None)
    moving_start = getattr(train_cfg, "moving_recovery_average_start", None)
    head_only = getattr(train_cfg, "head_only", False)
    if moving_start is not None and (average_every is None or state.pruner is None or state.defroster is None):
        raise ValueError("A delayed moving average requires bounded mask updates and weight averaging")
    if activation_step is not None and (
        type(activation_step) is not int or activation_step < 0 or average_every is None
        or state.pruner is not None or state.defroster is not None or state.collector is not None
    ):
        raise ValueError("An explicit recovery average anchor requires an unchanged mask and no gradient collection")
    if average_new_fraction is not None and activation_step is None:
        raise ValueError("A custom recovery weight fraction requires an explicit fixed-mask averaging anchor")
    if average_every is not None and (
        type(average_every) is not int or average_every <= 0 or average_every != train_cfg.eval_every
        or (head_only and activation_step is None) or getattr(train_cfg, "head_only_after", None) is not None
        or getattr(train_cfg, "fixed_tail_blocks", None) is not None
    ):
        raise ValueError("Recovery weight averaging requires an eligible training scope at the evaluation cadence")
    if average_every is not None and (state.pruner is not None or state.defroster is not None):
        prune, defrost = state.cfg.prune, state.cfg.defrost
        last_cut = getattr(prune, "until_offset", None)
        single_opening = getattr(prune, "bounded_single_opening", False) is True and last_cut == 0
        last_return = getattr(defrost, "until_offset", None)
        collect_until = getattr(train_cfg, "collect_until_step", None)
        if (state.pruner is None or state.defroster is None or state.collector is None
                or not getattr(prune, "bounded_pack", None) or not getattr(prune, "bounded_method", None)
                or not getattr(prune, "fresh_window", False) or not prune.budget_pos > 0 or prune.budget_neg
                or type(prune.every) is not int or prune.every <= 0 or type(last_cut) is not int
                or not single_opening and last_cut < prune.every or last_cut % prune.every or defrost.every != prune.every
                or type(defrost.offset) is not int or not 0 < defrost.offset < prune.every
                or type(last_return) is not int or last_return != last_cut + defrost.offset
                or type(collect_until) is not int or collect_until < last_return
                or not (getattr(train_cfg, "recovery", None) or getattr(train_cfg, "eval_relative", False))):
            raise ValueError("Moving-mask recovery averaging requires a bounded schedule with a finite return and collection")
        # Evaluations are relative to the branch start. Even a return exactly
        # on an evaluation boundary must finish before the first anchor.
        activation_step = collect_until + average_every - last_return % average_every
        if moving_start is not None:
            if type(moving_start) is not int or moving_start < activation_step or (moving_start - activation_step) % average_every:
                raise ValueError("The delayed weight average must align with an evaluation after the final return")
            activation_step = moving_start
    averaged_switch = getattr(state.cfg.optim, "averaged_recovery_switch_step", None)
    if getattr(state.cfg.optim, "averaged_recovery_lr", None) is not None and (
        activation_step is None or averaged_switch != activation_step
    ):
        raise ValueError("Averaged recovery LR must switch at the first bounded weight-averaging anchor")
    feature_tail = getattr(train_cfg, "averaged_fixed_tail_blocks", None)
    if feature_tail is not None:
        if (activation_step is None or head_only or getattr(train_cfg, "fixed_tail_blocks", None) is not None
                or getattr(state, "training_forward", None) is not None):
            raise ValueError("Late feature recovery requires an exclusive fixed-mask averaging anchor")
        feature_tail_modules(state.model, feature_tail)
    backbone_blocks = getattr(train_cfg, "averaged_fixed_backbone_blocks", None)
    backbone_only = getattr(train_cfg, "averaged_fixed_backbone_only", False)
    if type(backbone_only) is not bool or backbone_only and backbone_blocks is None:
        raise ValueError("Backbone-only recovery requires explicit selected blocks")
    selected_modules = None
    if backbone_blocks is not None:
        if (getattr(train_cfg, "fixed_recovery_average_start", None) is None or head_only or feature_tail is not None
                or getattr(state, "training_forward", None) is not None):
            raise ValueError("Named backbone recovery requires an exclusive explicit fixed-mask averaging anchor")
        selected_modules = named_backbone_modules(state.model, backbone_blocks, backbone_only=backbone_only)
    margin_weight = getattr(train_cfg, "averaged_recovery_margin_weight", None)
    rank_temperature = getattr(train_cfg, "averaged_recovery_rank_temperature", None)
    rank_from_start = getattr(train_cfg, "averaged_recovery_rank_from_start", False)
    if margin_weight is not None and (
        type(margin_weight) not in (int, float) or not 0 < margin_weight <= 1
        or activation_step is None or state.cfg.aug.smoothing != 0
        or getattr(state.cfg.aug, "mixup", 0) or getattr(state.cfg.aug, "cutmix", 0)
        or getattr(train_cfg, "label_smoothing_switch", None) is not None
    ):
        raise ValueError("Averaged recovery margin requires bounded moving-mask averaging and unsmoothed hard labels, "
                         "with a weight in (0, 1]")
    if rank_temperature is not None and (margin_weight is None or type(rank_temperature) not in (int, float)
                                          or not math.isfinite(rank_temperature) or rank_temperature <= 0):
        raise ValueError("Averaged recovery rank temperature requires a margin weight and a finite positive temperature")
    if type(rank_from_start) is not bool or rank_from_start and rank_temperature is None:
        raise ValueError("Rank training from the first update requires the bounded ranking penalty")
    state.recovery_average = None
    if average_every is not None:
        parameters = state.model.parameters()
        if head_only:
            parameters = (parameter for parameter in parameters if parameter.requires_grad)
        elif backbone_only:
            trainable = {id(parameter) for module in selected_modules for parameter in module.parameters()}
            parameters = (parameter for parameter in parameters if id(parameter) in trainable)
        state.recovery_average = RecoveryWeightAverage(
            parameters, average_every, activation_step=activation_step,
            new_fraction=.5 if average_new_fraction is None else average_new_fraction,
        )
    state.precision = getattr(train_cfg, "precision", "bf16")
    state.grad_accum_steps = getattr(train_cfg, "grad_accum_steps", 1)
    state.fp16_max_retries = getattr(train_cfg, "fp16_max_retries", 8)
    if state.precision not in ("bf16", "fp16"):
        raise ValueError("Training precision must be bf16 or fp16")
    if type(state.grad_accum_steps) is not int or state.grad_accum_steps < 1:
        raise ValueError("Gradient accumulation requires a positive integer number of microbatches")
    if type(state.fp16_max_retries) is not int or state.fp16_max_retries < 0:
        raise ValueError("FP16 overflow retries must be a nonnegative integer")
    sam_radius = getattr(train_cfg, "fixed_recovery_sam_radius", None)
    if sam_radius is not None and (
        type(sam_radius) not in (int, float) or not 0 < sam_radius <= 1
        or getattr(train_cfg, "fixed_recovery_average_start", None) is None
        or state.precision != "bf16" or state.grad_accum_steps != 1 or margin_weight is not None
    ):
        raise ValueError("Fixed-mask SAM recovery requires a finite radius in (0, 1], BF16, one batch and plain CE")
    state.scaler = torch.amp.GradScaler(state.device.type, init_scale=1024) if state.precision == "fp16" else None
    return state


def train(state, loader, sampler, max_steps: int, hooks: list[Hook], logger=None, log_every: int = 20,
          *, before_step=None, after_backward=None, full_resolution_loader=None) -> None:
    cfg = state.cfg
    accumulation = state.grad_accum_steps
    batch_size = loader.batch_size * accumulation
    steps_per_epoch = len(sampler.order(0)) // batch_size
    if not steps_per_epoch:
        raise ValueError("Effective training batch exceeds the size of the dataset")
    resolution_step = getattr(cfg.train, "full_resolution_after", None)
    if resolution_step is not None:
        initial_size = getattr(cfg.aug, "train_img_size", None)
        if (type(resolution_step) is not int or resolution_step <= 0 or not callable(full_resolution_loader)
                or type(initial_size) is not int or not 0 < initial_size < cfg.aug.img_size):
            raise ValueError("train.full_resolution_after requires a positive step and a smaller initial crop")
    elif full_resolution_loader is not None:
        raise ValueError("Full-resolution loader requires train.full_resolution_after")
    smoothing = cfg.aug.smoothing
    smoothing_switch = _label_smoothing_switch(cfg.train)
    classifier_step = getattr(cfg.train, "head_only_after", None)
    if classifier_step is not None and (
        type(classifier_step) is not int or classifier_step < 0 or cfg.optim.schedule != "classifier_recovery"
        or classifier_step != getattr(cfg.optim, "classifier_start_step", None)
        or getattr(cfg.train, "head_only", False) or state.pruner is not None or state.defroster is not None
    ):
        raise ValueError("Delayed classifier-only recovery requires a fixed mask and a matched LR switch")
    clip = cfg.optim.clip_grad
    clip_before_collect = getattr(cfg.optim, "clip_grad_before_collect", False)
    if type(clip_before_collect) is not bool:
        raise ValueError("optim.clip_grad_before_collect must be boolean")
    if clip_before_collect and (type(clip) not in (int, float) or not math.isfinite(clip) or clip <= 0):
        raise ValueError("optim.clip_grad must be positive and finite when clipping before collection")
    collect_until = getattr(cfg.train, "collect_until_step", None)
    panel_until = getattr(state, "panel_collect_until", None)
    refresh = getattr(getattr(cfg, "prune", None), "refresh_reconstruction", False)
    refreshing_prune = next((h for h in hooks if h.name == "prune"), None) if refresh else None
    cuda = state.device.type == "cuda"
    scaler = state.scaler
    amp_dtype = torch.float16 if scaler is not None else torch.bfloat16
    end = max_steps
    average = getattr(state, "recovery_average", None)
    if average is not None:
        if average.activation_step is not None:
            evaluation = next((h for h in hooks if h.name == "eval"), None)
            if (evaluation is None or evaluation.every != average.interval
                    or not evaluation.due(average.activation_step) or before_step is not None):
                raise ValueError("Recovery averaging does not follow the evaluation hooks")
            if state.pruner is not None:
                prune = next((h for h in hooks if h.name == "prune"), None)
                defrost = next((h for h in hooks if h.name == "defrost"), None)
                opening_applied = (getattr(cfg.prune, "bounded_single_opening", False) is True
                                   and getattr(cfg.prune, "until_offset", None) == 0
                                   and state.tracker.get("bounded_initial") == {"sha256": cfg.prune.bounded_digest,
                                                                                "method": cfg.prune.bounded_method})
                if (prune is None or defrost is None or prune.until != collect_until - cfg.defrost.offset
                        or not opening_applied and not prune.due(prune.until)
                        or defrost.until != collect_until or not defrost.due(defrost.until)):
                    raise ValueError("Recovery averaging does not follow the bounded return and evaluation hooks")
        average.begin(state.step)
    margin_weight = getattr(cfg.train, "averaged_recovery_margin_weight", None)
    rank_temperature = getattr(cfg.train, "averaged_recovery_rank_temperature", None)
    margin_start = average.activation_step if margin_weight is not None else None
    if getattr(cfg.train, "averaged_recovery_rank_from_start", False):
        margin_start = 0
    feature_tail = getattr(cfg.train, "averaged_fixed_tail_blocks", None)
    backbone_blocks = getattr(cfg.train, "averaged_fixed_backbone_blocks", None)
    backbone_only = getattr(cfg.train, "averaged_fixed_backbone_only", False)
    sam_radius = getattr(cfg.train, "fixed_recovery_sam_radius", None)
    report_sam = sam_radius is not None

    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

    def stop(*_):
        print("stop requested: finishing step and checkpointing", flush=True)
        state.stop = True
    for s in old:
        signal.signal(s, stop)

    state.model.train()
    t_log, n_log, loss_acc, wait_acc = time.time(), 0, 0.0, 0.0
    try:
        while state.step < end and not state.stop:
            if resolution_step is not None and state.step >= resolution_step:
                new_loader, new_sampler = full_resolution_loader()
                if ((new_loader.batch_size, new_sampler.n, new_sampler.seed, new_sampler.shuffle)
                        != (loader.batch_size, sampler.n, sampler.seed, sampler.shuffle)):
                    raise ValueError("Training resolution switch changed the batch or sample order")
                loader, sampler = new_loader, new_sampler
                if logger is not None:
                    logger.log(state.step, "training_resolution_switch",
                               configured_step=resolution_step, img_size=cfg.aug.img_size)
                resolution_step = None
            epoch, pos = divmod(state.step, steps_per_epoch)
            sampler.set_position(epoch, pos * batch_size)
            t_wait = time.time()
            batches = iter(loader)
            for _ in range(pos, steps_per_epoch):
                microbatches = tuple(islice(batches, accumulation))
                if len(microbatches) != accumulation:
                    raise RuntimeError("Training loader ended before the effective batch was complete")
                wait_acc += time.time() - t_wait
                capture_batch = refreshing_prune is not None and refreshing_prune.due(state.step + 1)
                if classifier_step is not None and state.step >= classifier_step:
                    freeze_encoder(state.model, include_affine=getattr(cfg.train, "recovery_affine", False))
                    if getattr(cfg.model, "compile", False):
                        # Rewrapping the module can reuse its full-model backward graph.
                        torch.compiler.reset()
                        state.fwd = compile_forward(state.model, cfg)
                    if logger is not None:
                        logger.log(state.step, "classifier_recovery", configured_step=classifier_step)
                    classifier_step = None
                if (feature_tail is not None or backbone_blocks is not None) and state.step >= average.activation_step:
                    if backbone_blocks is None:
                        freeze_backbone_prefix(state.model, feature_tail)
                        scope = {"last_blocks": feature_tail}
                    else:
                        _set_trainable_modules(state.model, named_backbone_modules(
                            state.model, backbone_blocks, backbone_only=backbone_only,
                        ))
                        scope = {"backbone_blocks": backbone_blocks, "trainable_parameters": sum(
                            parameter.numel() for parameter in state.model.parameters() if parameter.requires_grad
                        )}
                        if backbone_only:
                            scope["backbone_only"] = True
                    if getattr(cfg.model, "compile", False):
                        state.fwd = compile_forward(state.model, cfg)
                    if logger is not None:
                        logger.log(state.step, "fixed_feature_recovery", configured_step=average.activation_step, **scope)
                    feature_tail = backbone_blocks = None
                if smoothing_switch is not None and state.step >= smoothing_switch[0]:
                    switch_step, smoothing = smoothing_switch
                    mixup = getattr(state.gpu_train, "mix", None)
                    if hasattr(mixup, "label_smoothing"):
                        mixup.label_smoothing = smoothing
                    if logger is not None:
                        logger.log(state.step, "label_smoothing_switch", configured_step=switch_step, value=smoothing)
                    smoothing_switch = None
                if before_step is not None:
                    event = before_step(state)
                    if event is not None and logger is not None:
                        logger.log(state.step, "damage", **event)
                use_margin = margin_start is not None and state.step >= margin_start
                for attempt in range(state.fp16_max_retries + 1):
                    state.optimizer.zero_grad(set_to_none=True)
                    for micro_step, (x, y) in enumerate(microbatches):
                        seed_step(cfg.seed, state.step * accumulation + micro_step)
                        x, y = state.gpu_train(x, y)
                        if sam_radius is not None:
                            cpu_rng = torch.get_rng_state()
                            if cuda:
                                cuda_rng = torch.cuda.get_rng_state(state.device)
                        with torch.autocast(state.device.type, dtype=amp_dtype, enabled=cuda or scaler is not None):
                            logits = getattr(state, "training_forward", state.fwd)(x)
                        loss = (averaged_recovery_loss(logits, y, margin_weight, rank_temperature) if use_margin
                                else soft_ce(logits, y, smoothing))
                        if micro_step == 0:
                            step_loss = loss.detach()
                        else:
                            step_loss = step_loss + loss.detach()
                        if accumulation > 1:
                            loss = loss / accumulation
                        if scaler is not None:
                            loss = scaler.scale(loss)
                        loss.backward()
                        if sam_radius is not None:
                            torch.set_rng_state(cpu_rng)
                            if cuda:
                                torch.cuda.set_rng_state(cuda_rng, state.device)
                            with masked_sam_perturbation(state, sam_radius):
                                state.optimizer.zero_grad(set_to_none=True)
                                with torch.autocast(state.device.type, dtype=amp_dtype, enabled=cuda):
                                    sharp_logits = getattr(state, "training_forward", state.fwd)(x)
                                sharp_loss = soft_ce(sharp_logits, y, smoothing)
                                sharp_loss.backward()
                            sharp_norm = _gradient_norm([p.grad for p in state.model.parameters() if p.grad is not None])
                            if not torch.isfinite(torch.stack((sharp_loss.detach(), sharp_norm))).all():
                                raise FloatingPointError("The perturbed SAM loss or gradients are nonfinite")
                            del sharp_logits, sharp_loss
                        if capture_batch and micro_step + 1 == accumulation:
                            reconstruction_inputs = x.detach()
                        del x, y, logits, loss
                    if scaler is None:
                        break
                    scaler.unscale_(state.optimizer)
                    # GradScaler already checked the gradients during unscale_. Read its result
                    # before any consumer of the unscaled gradients sees a failed batch.
                    found_inf = scaler._found_inf_per_device(state.optimizer)
                    if not any(bool(flag) for flag in found_inf.values()):
                        break
                    if not bool(torch.isfinite(step_loss)):
                        raise FloatingPointError(f"FP16 forward pass produced non-finite loss at step {state.step + 1}")
                    scaler.step(state.optimizer)  # GradScaler skips the update when it found a nonfinite gradient.
                    scaler.update()
                    scale = scaler.get_scale()
                    if logger is not None:
                        logger.log(state.step, "fp16_overflow", attempt=attempt + 1, scale=scale)
                    if attempt == state.fp16_max_retries:
                        state.optimizer.zero_grad(set_to_none=True)
                        raise FloatingPointError(f"FP16 overflow at step {state.step + 1} after {attempt + 1} attempts")
                if after_backward is not None:
                    after_backward(state)
                if clip_before_collect:
                    gnorm = torch.nn.utils.clip_grad_norm_(state.model.parameters(), clip, error_if_nonfinite=True)
                if state.collector is not None and (collect_until is None or state.step < collect_until):
                    if panel_until is None:
                        state.collector.collect()
                    else:
                        state.collector.collect(track_panels=state.step < panel_until)
                log_now = logger is not None and (state.step + 1) % log_every == 0
                if not clip_before_collect:
                    if clip:
                        gnorm = torch.nn.utils.clip_grad_norm_(state.model.parameters(), clip)
                    elif log_now:  # pre-clip global grad norm, only on log steps (one extra pass over grads)
                        gnorm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(
                            [p.grad for p in state.model.parameters() if p.grad is not None])))
                defroster = getattr(state, "defroster", None)
                if getattr(defroster, "cadence_repair", None) is not None:
                    from ..pruning.cadence_repair import accumulate_repair

                    accumulate_repair(state)
                restored = defroster.before_optimizer(state.halt) if defroster is not None else ()
                if scaler is None:
                    state.optimizer.step()
                else:
                    scaler.step(state.optimizer)
                    scaler.update()
                    state.optimizer.zero_grad(set_to_none=True)  # leave room for holdout evaluation
                if restored:
                    defroster.scale_optimizer_update(restored)
                state.halt.apply()
                state.scheduler.step()
                state.step += 1
                if report_sam:
                    if logger is not None:
                        logger.log(state.step, "fixed_recovery_sam", radius=sam_radius)
                    report_sam = False
                if (average is not None and state.step == average.activation_step
                        and (state.removed_since_defrost or getattr(state.defroster, "pending_recent", None) is not None)):
                    raise ValueError("Recovery averaging requires all scheduled returns to finish")
                if average is not None and average.update(state.step) and logger is not None:
                    logger.log(state.step, "recovery_weight_average")
                loss_acc += step_loss / accumulation if accumulation > 1 else step_loss
                n_log += 1
                if log_now:
                    loss_v = float(loss_acc) / n_log
                    dt = time.time() - t_log
                    g0 = state.optimizer.param_groups[0]
                    logger.log(state.step, "train", loss=loss_v, lr=g0["lr"] / g0.get("lr_scale", 1.0),
                               grad_norm=float(gnorm),
                               img_s=n_log * batch_size / dt, loader_wait=wait_acc / dt,
                               gpu_mem_gb=torch.cuda.max_memory_allocated(state.device) / 2**30 if cuda else 0.0)
                    if not torch.isfinite(torch.tensor(loss_v)):
                        raise FloatingPointError(f"non-finite loss at step {state.step}")
                    t_log, n_log, loss_acc, wait_acc = time.time(), 0, 0.0, 0.0
                for h in hooks:
                    if h.due(state.step):
                        if h is refreshing_prune:
                            state.reconstruction_inputs = reconstruction_inputs
                            try:
                                h.fn(state)
                            finally:
                                del state.reconstruction_inputs
                                del reconstruction_inputs
                        else:
                            h.fn(state)
                if state.step >= end or state.stop or state.step == resolution_step:
                    break
                t_wait = time.time()
            del batches
    finally:
        for s, h in old.items():
            signal.signal(s, h)
