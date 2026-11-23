"""Step-based training loop with periodic hooks (seminar `Train`, but hooks fire every K steps, not per epoch).

Per step: seed RNGs from (seed, step) → batch to GPU (+erasing/mixup) → fwd (bf16) → loss → backward →
collector.collect() → optimizer.step() → halt.apply() → scheduler.step() → step += 1 → periodic hooks.
"""
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from ..data.seeding import seed_step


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


def train(state, loader, sampler, max_steps: int, hooks: list[Hook], logger=None, log_every: int = 20,
          *, before_step=None, after_backward=None) -> None:
    cfg = state.cfg
    steps_per_epoch = len(sampler.order(0)) // loader.batch_size
    smoothing = cfg.aug.smoothing
    clip = cfg.optim.clip_grad
    amp = state.device.type == "cuda"
    end = max_steps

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
            epoch, pos = divmod(state.step, steps_per_epoch)
            sampler.set_position(epoch, pos * loader.batch_size)
            t_wait = time.time()
            for x, y in loader:
                wait_acc += time.time() - t_wait
                if before_step is not None:
                    event = before_step(state)
                    if event is not None and logger is not None:
                        logger.log(state.step, "damage", **event)
                seed_step(cfg.seed, state.step)
                x, y = state.gpu_train(x, y)
                with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=amp):
                    logits = state.fwd(x)
                loss = soft_ce(logits, y, smoothing)
                state.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if after_backward is not None:
                    after_backward(state)
                if state.collector is not None:
                    state.collector.collect()
                log_now = logger is not None and (state.step + 1) % log_every == 0
                if clip:
                    gnorm = torch.nn.utils.clip_grad_norm_(state.model.parameters(), clip)
                elif log_now:  # pre-clip global grad norm, only on log steps (one extra pass over grads)
                    gnorm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(
                        [p.grad for p in state.model.parameters() if p.grad is not None])))
                state.optimizer.step()
                state.halt.apply()
                state.scheduler.step()
                state.step += 1
                loss_acc += loss.detach()
                n_log += 1
                if log_now:
                    loss_v = float(loss_acc) / n_log
                    dt = time.time() - t_log
                    g0 = state.optimizer.param_groups[0]
                    logger.log(state.step, "train", loss=loss_v, lr=g0["lr"] / g0.get("lr_scale", 1.0),
                               grad_norm=float(gnorm),
                               img_s=n_log * loader.batch_size / dt, loader_wait=wait_acc / dt,
                               gpu_mem_gb=torch.cuda.max_memory_allocated() / 2**30 if amp else 0.0)
                    if not torch.isfinite(torch.tensor(loss_v)):
                        raise FloatingPointError(f"non-finite loss at step {state.step}")
                    t_log, n_log, loss_acc, wait_acc = time.time(), 0, 0.0, 0.0
                for h in hooks:
                    if h.due(state.step):
                        h.fn(state)
                if state.step >= end or state.stop or (state.step % steps_per_epoch == 0):
                    break
                t_wait = time.time()
    finally:
        for s, h in old.items():
            signal.signal(s, h)
