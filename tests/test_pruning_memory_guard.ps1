# Standalone Windows PowerShell checks. No administrator access or live service calls.
param([string]$Guard = (Join-Path $PSScriptRoot '..\scripts\windows\pruning_memory_guard.ps1'))
$ErrorActionPreference = 'Stop'
. $Guard

function Assert-Guard($Condition, $Message) {
    if (!$Condition) { throw $Message }
}

$now = $cutoff - 600
$first = [pscustomobject]@{
    Eligible = $true; ProcessId = 123; Time = $now - 30
    PrivateBytes = 20GB; FreeC = 8GB; FreeD = 40GB
}
$second = $first.PSObject.Copy()
$second.Time = $now
Assert-Guard ($cutoff -eq 1797613200L) 'Wrong cutoff'
Assert-Guard (Test-GraphicsRetry $first $second 0) 'Low C was missed'
Assert-Guard (!(Test-GraphicsRetry $null $second 0)) 'One sample is insufficient'
Assert-Guard (!(Test-GraphicsRetry $first $second ($now + 1))) 'Cooldown was ignored'
foreach ($change in @(
    @{Eligible=$false}, @{PrivateBytes=12GB}, @{FreeC=12GB}, @{ProcessId=456},
    @{Time=$now - 1}, @{Time=$now + 61}
)) {
    $different = $second.PSObject.Copy()
    foreach ($key in $change.Keys) { $different.$key = $change[$key] }
    Assert-Guard (!(Test-GraphicsRetry $first $different 0)) "Unexpected restart for $($change.Keys)"
}
$second.FreeC = 40GB
$second.FreeD = 15GB
Assert-Guard (Test-GraphicsRetry $first $second 0) 'Low D was missed'
$first.Time = $cutoff - 30
$second.Time = $cutoff
Assert-Guard (!(Test-GraphicsRetry $first $second 0)) 'Cutoff was ignored'

# The action itself has separate checks after the second observation.
$script:restarts = 0
$svcMock = [pscustomobject]@{ Name='GraphicsPerfSvc'; DependentServices=@(); CanStop=$true }
$svcMock | Add-Member -MemberType ScriptMethod -Name WaitForStatus -Value {}
$ownersMock = @($svcMock)
function Get-CimInstance { $ownersMock }
function Get-Service { $svcMock }
function Get-GraphicsSample { $freshMock }
function Restart-Service {
    param($InputObject)
    Assert-Guard ($InputObject.Name -eq 'GraphicsPerfSvc') 'Unexpected service'
    $script:restarts++
}
$cutoff = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 600
$freshMock = $second.PSObject.Copy()
$freshMock.ProcessId = 456
Restart-GraphicsMonitor $second
$freshMock = $second.PSObject.Copy()
$freshMock.FreeD = 20GB
Restart-GraphicsMonitor $second
$freshMock = $second.PSObject.Copy()
$ownersMock = @($svcMock, $svcMock)
Restart-GraphicsMonitor $second
$ownersMock = @($svcMock)
$svcMock.DependentServices = @('Other')
Restart-GraphicsMonitor $second
$svcMock.DependentServices = @()
Assert-Guard ($script:restarts -eq 0) 'An unsafe sample triggered a restart'
Restart-GraphicsMonitor $second
Assert-Guard ($script:restarts -eq 1) 'Expected a single simulated restart'
Write-Output 'Memory guard checks passed.'
