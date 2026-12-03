#!/bin/bash
set -euo pipefail
source scripts/env.sh

child_pid=
run_child() {
    local result=0
    "$@" &
    child_pid=$!
    wait "$child_pid" || result=$?
    child_pid=
    return "$result"
}

stop_service() {
    trap '' TERM INT
    if [[ -n "$child_pid" ]]; then
        kill -TERM "$child_pid" 2>/dev/null || true
        wait "$child_pid" || true
    fi
    exit 143
}
trap stop_service TERM INT

# Hold the incumbent's lock while the controller is using the card.
exec 9>>runs/cadence189_inputs/gpu0.lock
while true; do
    run_child flock 9
    if mountpoint -q /mnt/d; then
        result=0
        run_child .venv/bin/python -u scripts/pruning_week.py \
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
    run_child sleep 600
done
