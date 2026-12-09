$ErrorActionPreference = 'Stop'
$statusPath = 'D:\efficient-nn-runs\week_moving_production\status.json'
if (-not [IO.File]::Exists($statusPath)) {
    exit 0
}

# Share delete access so the controller can replace the status file atomically.
$share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
$stream = [IO.File]::Open($statusPath, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
try {
    $reader = [IO.StreamReader]::new($stream)
    $status = $reader.ReadToEnd() | ConvertFrom-Json
} finally {
    $stream.Dispose()
}
# The registered defense cutoff is 15:00 Moscow. Keep the final evaluation and
# publication timer available through the 18:00 submission deadline.
$defenseCutoff = 1797595200
$submissionUntil = if ($status.deadline -eq $defenseCutoff) { $defenseCutoff + 3 * 3600 } else { 0 }
$keepaliveNeeded = if ($submissionUntil -gt 0) {
    [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -lt $submissionUntil
} else {
    $status.state -in @('running', 'error', 'resource_wait')
}
if (-not $keepaliveNeeded) {
    exit 0
}

$wsl = Join-Path $env:SystemRoot 'System32\wsl.exe'
& $wsl --distribution Debian --user timur --exec /bin/bash /home/timur/efficient-nn/scripts/pruning_week_keepalive.sh $submissionUntil
exit $LASTEXITCODE
