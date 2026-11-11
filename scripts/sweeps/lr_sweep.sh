#!/usr/bin/env bash
# Step 2.3: short LR branches from the probe head, run one after another on the 5070 Ti.
#   bash scripts/sweeps/lr_sweep.sh 3e-5 1e-4 3e-4            # → runs/sweep_lr<lr>
#   LD=0.8 bash scripts/sweeps/lr_sweep.sh 1e-4               # → runs/sweep_lr1e-4_ld0.8
set -euo pipefail
trap 'trap - TERM; kill 0' TERM INT   # stopping the loop stops the running branch too (no orphan trainings)
cd "$(dirname "$0")/../.."
source scripts/env.sh
LD="${LD:-1.0}"
for lr in "$@"; do
  run="sweep_lr${lr}"
  [ "$LD" != "1.0" ] && run="${run}_ld${LD}"
  echo "=== $run ($(date +%H:%M))"
  uv run python scripts/train.py --config configs/lr_sweep.yaml \
    --set run="$run" optim.lr="$lr" optim.layer_decay="$LD" train.eval_at_start=true
done
