#!/usr/bin/env bash
# Step 2.5 (b) + 2.6 + 2.7: baseline record, damage test and hyperparameter branches from `baseline`, one after
# another on the 5070 Ti. Every branch keeps step 50000 (same data stream) and runs 4000 steps.
#   bash scripts/sweeps/step2_branches.sh                 # all
#   bash scripts/sweeps/step2_branches.sh br_wd br_drop   # only these (names below)
set -euo pipefail
trap 'trap - TERM; kill 0' TERM INT   # stopping the loop stops the running branch too (no orphan trainings)
cd "$(dirname "$0")/../.."
source scripts/env.sh
BASE=runs/ft/ckpt/step_00050000_baseline
COMMON=(train.steps=4000 train.eval_at_start=true train.save_best=false train.patience=0 train.ckpt_every=0
        train.save_final=false)

declare -A SETS=(
  [damage40]="init.damage=magnitude:0.4 train.eval_every=500"
  [br_control]="train.eval_every=1000"
  [br_wd]="train.eval_every=1000 optim.weight_decay=0.01"
  [br_weakaug]="train.eval_every=1000 aug.auto_augment=rand-m3-inc1-mstd1.0 aug.mixup=0.0 aug.re_prob=0.0"
  [br_strongaug]="train.eval_every=1000 aug.auto_augment=rand-m9-inc1-mstd1.0 aug.mixup=0.8 aug.cutmix=1.0 aug.re_prob=0.35"
  [br_drop]="train.eval_every=1000 model.drop_path_rate=0.05"
  [br_betas]="train.eval_every=1000 optim.betas=[0.9,0.999]"
)
ORDER=(record damage40 br_control br_wd br_weakaug br_strongaug br_drop br_betas)
[ $# -gt 0 ] && ORDER=("$@")

for name in "${ORDER[@]}"; do
  echo "=== $name ($(date +%H:%M))"
  if [ "$name" = record ]; then   # 2.7: the only time official val is touched
    uv run python scripts/eval_ckpt.py --ckpt "$BASE" --split holdout train10pc val
    continue
  fi
  # shellcheck disable=SC2086
  uv run python scripts/train.py --config configs/finetune.yaml --init "$BASE" \
    --set run="$name" "${COMMON[@]}" ${SETS[$name]} || echo "!!! $name failed (exit $?), next branch"
done
echo "=== done ($(date +%H:%M))"
