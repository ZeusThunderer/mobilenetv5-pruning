import math

import torch
import torch.nn.functional as F

DETERMINISTIC_HOLDOUT = "deterministic_eager"
_SCORE_BATCHES_PER_READ = 128


def autotune_headroom(gb: float = 4.0, device: str = "cuda") -> None:
    """Raise the CUDA allocator's high-water mark before the first `torch.compile` call in a fresh process.

    Inductor's autotuner backs up buffers that a kernel mutates; if `max_memory_allocated − memory_allocated` is
    smaller than the buffer, it copies it to *pinned host* memory, and large pinned allocations fail under WSL
    ("CUDA error: out of memory" in `copy_args_to_cpu_if_needed`). A freed dummy allocation gives it a GPU budget.
    """
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        x = torch.empty(int(gb * 2**30), dtype=torch.uint8, device=device)
        del x


@torch.no_grad()
def evaluate(model: torch.nn.Module, batches, *, amp: bool = True, per_sample: bool = False,
             smoothing: float = 0.0, amp_dtype: torch.dtype = torch.bfloat16) -> dict:
    """`batches` yields (uint8 NCHW, labels) on the model's device. Returns top-1/top-5/mean loss
    (+ per-sample loss vector, for true-utility measurements). `smoothing` > 0: the loss is label-smoothed CE
    (the training objective's loss term, for measurements that must match the gradients' objective)."""
    was_training = model.training
    model.eval()
    n, c1, c5, loss_sum, losses, ces = 0, 0, 0, 0.0, [], []
    batch_correct, batch_losses = [], []

    def read_scores():
        nonlocal c1, c5, loss_sum
        correct = torch.stack(batch_correct).tolist()
        c1 += sum(correct[::2])
        c5 += sum(correct[1::2])
        # Keep the original batch order and Python float additions for exact CE.
        for value in torch.stack(batch_losses).tolist():
            loss_sum += value
        batch_correct.clear()
        batch_losses.clear()

    for x, y in batches:
        x = x.float().div_(255).contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, dtype=amp_dtype, enabled=amp and (x.is_cuda or amp_dtype == torch.float16)):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y, reduction="none", label_smoothing=smoothing)
        top5 = logits.topk(min(5, logits.shape[1]), dim=1).indices
        batch_loss = loss.sum()
        if amp and amp_dtype == torch.float16 and not math.isfinite(float(batch_loss)):
            raise FloatingPointError("FP16 holdout forward pass produced non-finite loss")
        batch_correct.extend(((top5[:, 0] == y).sum(), (top5 == y[:, None]).any(1).sum()))
        batch_losses.append(batch_loss)
        if len(batch_losses) == _SCORE_BATCHES_PER_READ:
            read_scores()
        n += len(y)
        if per_sample:
            losses.append(loss)
            ces.append(F.cross_entropy(logits.float(), y, reduction="none") if smoothing else loss)
    if batch_losses:
        read_scores()
    model.train(was_training)
    out = {"top1": c1 / n, "top5": c5 / n, "loss": loss_sum / n, "n": n}
    if per_sample:
        out["losses"] = torch.cat(losses)
        out["ce"] = torch.cat(ces)  # plain per-sample CE (= losses when smoothing is 0)
    return out


def evaluate_deterministic_holdout(model: torch.nn.Module, batches, **options) -> dict:
    """Run the eager model for a recovery decision with repeatable CUDA kernels."""
    from torch._inductor import config as inductor_config

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    inductor_deterministic = getattr(inductor_config, "deterministic", None)
    cudnn_benchmark = torch.backends.cudnn.benchmark
    cudnn_deterministic = torch.backends.cudnn.deterministic
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    was_training = model.training
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        return evaluate(model, batches, **options)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        # PyTorch's setter also changes the compiler setting, which training can configure independently.
        if inductor_deterministic is not None:
            inductor_config.deterministic = inductor_deterministic
        if model.training != was_training:
            model.train(was_training)
