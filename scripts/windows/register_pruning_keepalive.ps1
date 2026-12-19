[CmdletBinding(SupportsShouldProcess)]
param()

$ErrorActionPreference = 'Stop'
$taskName = 'Efficient NN Weekly Pruning Keepalive'
$windowsUser = [Security.Principal.WindowsIdentity]::GetCurrent().Name

if ($PSScriptRoot.StartsWith('\\')) {
    throw 'Run the registration and keepalive scripts from a local Windows folder.'
}
$runner = Join-Path $PSScriptRoot 'pruning_keepalive.ps1'
if (-not (Test-Path -LiteralPath $runner -PathType Leaf)) {
    throw "Keepalive runner is missing at '$runner'."
}
if (Get-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction SilentlyContinue) {
    throw "Task '$taskName' already exists."
}

$powerShell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
$action = New-ScheduledTaskAction -Execute $powerShell `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -File `"$runner`""
$principal = New-ScheduledTaskPrincipal -UserId $windowsUser -LogonType Interactive -RunLevel Limited
$logon = New-ScheduledTaskTrigger -AtLogOn -User $windowsUser
$periodic = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes 5)
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable

if ($PSCmdlet.ShouldProcess($taskName, 'Register current-user WSL keepalive task')) {
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal `
        -Trigger @($logon, $periodic) -Settings $settings `
        -Description 'Keep the Debian WSL instance available for the Efficient NN weekly campaign.'
}
