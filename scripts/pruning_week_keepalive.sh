#!/bin/bash
set -euo pipefail

status=/mnt/d/efficient-nn-runs/week_moving_production/status.json

# A foreground WSL client preserves the current user manager and its restart limit.
while jq -e '.state == "running" or .state == "error" or .state == "resource_wait"' "$status" >/dev/null; do
    sleep 60
done
