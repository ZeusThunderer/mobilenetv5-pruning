# Source before running anything: `source scripts/env.sh`
# The global shell profile points ML caches at /mnt/wsl/ml_storage — a 6.9 GB RAM-backed mount.
# Torch wheels / model weights / triton kernels overflow it (ENOSPC) and eat WSL RAM (OOM kills).
# Redirect caches for this project to the real disk.
export UV_CACHE_DIR="$HOME/.cache/uv-disk"
export HF_HOME="$HOME/.cache/huggingface-disk"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_XET_CACHE="$HF_HOME/xet"
export TORCH_HOME="$HOME/.cache/torch-disk"
export TRITON_CACHE_DIR="$HOME/.cache/triton-disk"
export TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/inductor-disk"
# A WSL user service may start without the interactive shell's GPU tool path.
if [ -x /usr/lib/wsl/lib/nvidia-smi ] && ! command -v nvidia-smi >/dev/null; then
    export PATH="$PATH:/usr/lib/wsl/lib"
fi
# Less CUDA allocator fragmentation between train steps and evals (works under WSL, checked 2026-11-10)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
