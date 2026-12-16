$ErrorActionPreference = 'Stop'
$campaignPath = 'D:\efficient-nn-runs\week_moving_production'
$statusPath = [IO.Path]::Combine($campaignPath, 'status.json')
if (-not [IO.File]::Exists($statusPath)) {
    exit 0
}

# Share delete access so the controller can replace the campaign files atomically.
function Read-CampaignJson($path) {
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $stream = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    try {
        $reader = [IO.StreamReader]::new($stream)
        return $reader.ReadToEnd() | ConvertFrom-Json
    } finally {
        $stream.Dispose()
    }
}

$status = Read-CampaignJson $statusPath
# Keep WSL available for three hours after the 09:30 Moscow freeze so that
# the final evaluation and local logging can finish.
$defenseCutoff = 1797661800
# The signed cursor deliberately retains its own original cutoff.
$defenseScheduled = $status.deadline -in @(1797613200, $defenseCutoff)
$settingsPath = [IO.Path]::Combine($campaignPath, 'settings.json')
if (-not $defenseScheduled -and [IO.File]::Exists($settingsPath)) {
    # A terminal status can predate an extension of the campaign allocation.
    $runUntil = (Read-CampaignJson $settingsPath).run_until
    $configuredCutoff = [DateTimeOffset]::MinValue
    if ($runUntil -is [string] -and $runUntil -match '^\d{4}-\d{2}-\d{2}[T ].*(?:Z|[+-]\d{2}:\d{2})$' -and
        [DateTimeOffset]::TryParse($runUntil, [Globalization.CultureInfo]::InvariantCulture,
            [Globalization.DateTimeStyles]::None, [ref]$configuredCutoff)) {
        $defenseScheduled = $configuredCutoff -eq [DateTimeOffset]::FromUnixTimeSeconds($defenseCutoff)
    }
}
$submissionUntil = if ($defenseScheduled) { $defenseCutoff + 3 * 3600 } else { 0 }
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
