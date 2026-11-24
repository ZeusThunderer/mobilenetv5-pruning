#!/bin/bash
set -euo pipefail
source scripts/env.sh

# Hold the incumbent's lock while the controller is using the card.
exec 9>>runs/cadence189_inputs/gpu0.lock
while true; do
    flock 9
    if mountpoint -q /mnt/d; then
        result=0
        .venv/bin/python -u scripts/pruning_week.py \
            --resume-only \
            --mode moving \
            --comparison /mnt/d/efficient-nn-runs/week_reanchor_196k_b0045/comparison.json \
            --out /mnt/d/efficient-nn-runs/week_moving_production || result=$?
        # EX_TEMPFAIL indicates that GPU memory or disk space is temporarily low.
        if [[ $result != 75 ]]; then exit "$result"; fi
    else
        printf 'Waiting for the Windows checkpoint drive at /mnt/d\n' >&2
    fi
    flock -u 9
    sleep 600
done
