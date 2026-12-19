# Windows PowerShell 5.1. A plain invocation only reports the current sample.
# Run once with -Watch in an elevated console. No scheduled task or startup changes.
[CmdletBinding()]
param([switch]$Watch)

$ErrorActionPreference = 'Stop'
$cutoff = 1797613200L  # December 18, 2026 at 20:00 Moscow
$instanceName = 'Local\EfficientNN-GraphicsPerfSvc-1797613200'

function Get-GraphicsSample {
    $svc = Get-CimInstance Win32_Service -Filter "Name='GraphicsPerfSvc'" -OperationTimeoutSec 10
    $proc = $null
    if ($svc.State -eq 'Running' -and $svc.ProcessId -gt 0) {
        $proc = Get-Process -Id $svc.ProcessId -ErrorAction Stop
    }
    $expectedHost = (Join-Path $env:SystemRoot 'System32\svchost.exe') + ' -k GraphicsPerfSvcGroup'
    [pscustomobject]@{
        Time = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        ProcessId = $svc.ProcessId
        Eligible = ($svc.Name -eq 'GraphicsPerfSvc' -and $svc.AcceptStop -and
            $svc.PathName -eq $expectedHost -and $svc.StartMode -ne 'Disabled' -and
            $null -ne $proc -and $proc.ProcessName -eq 'svchost')
        PrivateBytes = [long]$proc.PrivateMemorySize64
        FreeC = [IO.DriveInfo]::new('C:').AvailableFreeSpace
        FreeD = [IO.DriveInfo]::new('D:').AvailableFreeSpace
    }
}

function Test-GraphicsPressure($Sample) {
    return ($null -ne $Sample -and $Sample.Eligible -and $Sample.PrivateBytes -gt 12GB -and
        ($Sample.FreeC -lt 12GB -or $Sample.FreeD -lt 16GB))
}

function Test-GraphicsRetry($Previous, $Current, [long]$NextAllowed) {
    return ((Test-GraphicsPressure $Previous) -and (Test-GraphicsPressure $Current) -and
        $Previous.ProcessId -eq $Current.ProcessId -and
        $Current.Time - $Previous.Time -ge 30 -and $Current.Time - $Previous.Time -le 90 -and
        $Current.Time -ge $NextAllowed -and $Current.Time -lt $cutoff)
}

function Restart-GraphicsMonitor($Observed) {
    # Refuse shared hosts, dependencies and any change since the two pressure samples.
    $owners = @(Get-CimInstance Win32_Service -Filter "ProcessId=$($Observed.ProcessId)" -OperationTimeoutSec 10)
    if ($owners.Count -ne 1 -or $owners[0].Name -ne 'GraphicsPerfSvc') { return }
    $svc = Get-Service -Name GraphicsPerfSvc
    if ($svc.DependentServices.Count -ne 0 -or !$svc.CanStop) { return }
    $fresh = Get-GraphicsSample
    if (!(Test-GraphicsPressure $fresh) -or $fresh.ProcessId -ne $Observed.ProcessId -or
        [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -ge $cutoff) { return }
    Write-Host "$(Get-Date -Format s) Restarting GraphicsPerfSvc, PID $($fresh.ProcessId)."
    Restart-Service -InputObject $svc -ErrorAction Stop
    $svc.WaitForStatus('Running', [TimeSpan]::FromSeconds(30))
    Write-Host "$(Get-Date -Format s) GraphicsPerfSvc is running."
}

function Test-MemoryGuardActive {
    $handle = $null
    $present = [Threading.Mutex]::TryOpenExisting(
        $instanceName, [Security.AccessControl.MutexRights]::Synchronize, [ref]$handle)
    if ($present) { $handle.Dispose() }
    return $present
}

if ($MyInvocation.InvocationName -eq '.') { return }
if (!$Watch) {
    $current = Get-GraphicsSample
    $current | Add-Member -NotePropertyName WatchActive -NotePropertyValue (Test-MemoryGuardActive) -PassThru
    return
}

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
if (!([Security.Principal.WindowsPrincipal]$identity).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'The operator must authorize -Watch from an elevated Windows console.'
}
if ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -ge $cutoff) { throw 'Campaign ended.' }
$created = $false
$mutex = [Threading.Mutex]::new($true, $instanceName, [ref]$created)
if (!$created) {
    $mutex.Dispose()
    throw 'The memory guard is already running.'
}
try {
    $Host.UI.RawUI.WindowTitle = 'Efficient NN - GraphicsPerfSvc guard until Dec 18, 20:00 MSK'
    Write-Host 'Leave this window minimized. Close it to stop monitoring.'
    $previous = $null
    $nextAllowed = 0L
    while ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() -lt $cutoff) {
        try {
            $current = Get-GraphicsSample
            Write-Host ('{0:s}  PID {1}  private {2:N2} GiB  free C {3:N1} GiB  D {4:N1} GiB' -f
                (Get-Date), $current.ProcessId, ($current.PrivateBytes / 1GB), ($current.FreeC / 1GB), ($current.FreeD / 1GB))
            if (Test-GraphicsRetry $previous $current $nextAllowed) {
                $nextAllowed = $current.Time + 3600
                Restart-GraphicsMonitor $current
                $previous = $null
            } else {
                $previous = $current
            }
        } catch {
            $previous = $null
            Write-Warning $_.Exception.Message
        }
        $left = $cutoff - [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        if ($left -gt 0) { Start-Sleep -Seconds ([Math]::Min(30L, $left)) }
    }
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
