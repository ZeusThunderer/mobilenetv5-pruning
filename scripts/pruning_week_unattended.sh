#!/bin/bash
set -euo pipefail
source scripts/env.sh

campaign_dir=/mnt/d/efficient-nn-runs/week_moving_production
controller_generation() {
    cat "$campaign_dir/controller-reload" 2>/dev/null || true
}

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
        SPARSIFY_CONTROLLER_GENERATION=$(controller_generation)
        export SPARSIFY_CONTROLLER_GENERATION
        result=0
        run_child .venv/bin/python -u scripts/pruning_week.py \
            --resume-only \
            --mode moving \
            --comparison /mnt/d/efficient-nn-runs/week_reanchor_196k_b0045/comparison.json \
            --out "$campaign_dir" || result=$?
        if [[ $result == 22 ]]; then
            continue
        fi
        if [[ $result == 20 ]]; then
            requested=$(controller_generation)
            if [[ -n "$requested" && "$requested" != "$SPARSIFY_CONTROLLER_GENERATION" ]]; then
                continue
            fi
        fi
        # EX_TEMPFAIL indicates that GPU memory or disk space is temporarily low.
        if [[ $result != 75 ]]; then exit "$result"; fi
    else
        printf 'Waiting for the Windows checkpoint drive at /mnt/d\n' >&2
    fi
    flock -u 9
    run_child sleep 600
done
