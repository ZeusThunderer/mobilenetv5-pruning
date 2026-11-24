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
if ($status.state -notin @('running', 'error', 'resource_wait')) {
    exit 0
}

$wsl = Join-Path $env:SystemRoot 'System32\wsl.exe'
& $wsl --distribution Debian --user timur --exec /bin/bash /home/timur/efficient-nn/scripts/pruning_week_keepalive.sh
exit $LASTEXITCODE
