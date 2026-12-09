#!/bin/bash
set -euo pipefail

status=/mnt/d/efficient-nn-runs/week_moving_production/status.json
submission_until=${1:-0}
[[ "$submission_until" =~ ^[0-9]+$ ]]

# A foreground WSL client preserves the user manager and its finalization timer.
while
    if (( submission_until > 0 )); then
        (( $(date +%s) < submission_until ))
    else
        jq -e '.state == "running" or .state == "error" or .state == "resource_wait"' "$status" >/dev/null
    fi
do
    sleep 60
done
