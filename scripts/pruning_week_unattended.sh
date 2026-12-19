#!/bin/bash
set -euo pipefail
source scripts/env.sh

campaign_dir=/mnt/d/efficient-nn-runs/week_moving_production
drive_log=runs/cadence189_inputs/checkpoint-drive.json
drive_waiting=0

drive_available() {
    # A broken DrvFS session can remain in mountinfo while reads return EIO.
    timeout -k 3s 12s mountpoint -q /mnt/d &&
        timeout -k 3s 12s stat -f /mnt/d >/dev/null 2>&1
}

record_drive_state() {
    # Keep this observation on ext4. The campaign drive itself may be unreachable.
    printf '{"state":"%s","time":%s,"pid":%s,"mount":"/mnt/d"}\n' \
        "$1" "$(date +%s)" "$$" > "$drive_log.$$.tmp"
    mv -f "$drive_log.$$.tmp" "$drive_log"
}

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
    if drive_available; then
        if (( drive_waiting )) || [[ -e "$drive_log" ]]; then
            record_drive_state available
            drive_waiting=0
        fi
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
        # Preserve success, interrupted publication, and deliberate quality/input stops.
        if [[ $result == 0 || $result == 20 || $result == 21 ]]; then exit "$result"; fi
        if drive_available; then
            # EX_TEMPFAIL indicates that GPU memory or disk space is temporarily low.
            if [[ $result != 75 ]]; then exit "$result"; fi
            flock -u 9
            run_child sleep 600
            continue
        fi
    fi
    flock -u 9
    if (( ! drive_waiting )); then
        drive_waiting=1
        record_drive_state drive_wait
        printf 'Windows checkpoint drive /mnt/d unavailable. GPU lock released. Rechecking in 30 seconds.\n' >&2
    fi
    run_child sleep 30
done
