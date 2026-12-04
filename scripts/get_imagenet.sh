#!/usr/bin/env bash
# Download the ILSVRC2012 (ImageNet-1k) Kaggle archive — throttled and resumable, gentle on the system disk.
#
# One-time prerequisites (manual):
#   1. Kaggle account -> open https://www.kaggle.com/c/imagenet-object-localization-challenge -> "Join" / accept rules.
#   2. API token: kaggle.com -> Settings -> API -> "Create New Token"; save it as ~/.kaggle/kaggle.json
#      (legacy {"username","key"}) or ~/.kaggle/access_token (new KGAT_ token), chmod 600.
#
# Usage:  bash scripts/get_imagenet.sh                     # ~166 GB zip -> data/downloads/, 30 MB/s cap
#         RATE=60M bash scripts/get_imagenet.sh            # other cap (curl --limit-rate syntax)
#         DATA_ROOT=/mnt/d/inet bash scripts/get_imagenet.sh
# Interrupt any time (Ctrl-C / reboot) and re-run: it resumes. The archive is not extracted (C: can't hold
# zip + 155 GB of loose files); scripts/pack_imagenet.py reads images straight from the zip.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_ROOT="${DATA_ROOT:-data}"
RATE="${RATE:-30M}"
COMP=imagenet-object-localization-challenge
DL="$DATA_ROOT/downloads"            # downloaded archive only (untrusted input)
ZIP="$DL/$COMP.zip"
API="https://www.kaggle.com/api/v1/competitions/data/download-all/$COMP"
NEED_GB=175                          # 166 GB archive + slack
RESERVE_GB=40                        # always leave this much free on the host drive

# --- auth -------------------------------------------------------------------------------------------
if [[ -f ~/.kaggle/kaggle.json ]]; then
    read -r KUSER KKEY < <(python3 -c 'import json,os;d=json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")));print(d["username"],d["key"])')
    AUTH=(-u "$KUSER:$KKEY")
elif [[ -n "${KAGGLE_API_TOKEN:-}" || -f ~/.kaggle/access_token ]]; then
    TOKEN="${KAGGLE_API_TOKEN:-$(tr -d '[:space:]' < ~/.kaggle/access_token)}"
    AUTH=(-H "Authorization: Bearer $TOKEN")
else
    echo "No Kaggle credentials (~/.kaggle/kaggle.json, ~/.kaggle/access_token or KAGGLE_API_TOKEN)." >&2
    sed -n '4,7p' "$0" >&2
    exit 1
fi

# --- space: inside WSL `df /` shows the vhdx's virtual size, so ask Windows about the real drive -----
mkdir -p "$DL"
have=$(stat -c %s "$ZIP" 2>/dev/null || echo 0)
if [[ "$(df --output=source "$DL" | tail -1)" == "$(df --output=source / | tail -1)" ]]; then
    free_gb=$(powershell.exe -NoProfile -Command "[int]((Get-Volume C).SizeRemaining/1GB)" | tr -dc 0-9)
    where="host C: (WSL vhdx)"
else
    free_gb=$(df -BG --output=avail "$DL" | tail -1 | tr -dc 0-9)
    where="$DL"
fi
left_gb=$(( NEED_GB - have / 1024**3 ))
if (( free_gb - left_gb < RESERVE_GB )); then
    echo "Not enough space on $where: ${free_gb} GB free, need ${left_gb} GB more + ${RESERVE_GB} GB reserve." >&2
    exit 1
fi
echo ">> $where: ${free_gb} GB free, ${left_gb} GB still to download, rate cap $RATE"

# --- download: get a fresh signed URL each run (they expire), then resume with curl -C - -----------
URL=$(curl -sS -o /dev/null -w '%{redirect_url}' "${AUTH[@]}" "$API")
if [[ -z "$URL" ]]; then
    echo "Kaggle API gave no download URL. Did you join the competition / accept the rules? Is the token valid?" >&2
    curl -sS "${AUTH[@]}" "$API" | head -c 500 >&2; echo >&2
    exit 1
fi
# nice/ionice: lowest CPU + idle I/O priority inside WSL; --limit-rate is the real throttle for the host disk.
nice -n 19 ionice -c3 curl -fL --retry 20 --retry-delay 10 --retry-all-errors -C - \
    --limit-rate "$RATE" -o "$ZIP" "$URL"

echo ">> checking archive directory"
unzip -l "$ZIP" | tail -1
echo ">> done: $ZIP"
