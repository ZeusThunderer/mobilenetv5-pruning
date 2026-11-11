# Compact the Debian WSL virtual disk so Windows gets back space freed inside WSL (e.g. the deleted ImageNet zip).
# Run from an *Administrator* PowerShell when nothing important runs in WSL (this shuts WSL down):
#   powershell -ExecutionPolicy Bypass -File \\wsl$\Debian\home\timur\efficient-nn\scripts\windows\compact_wsl.ps1
$ErrorActionPreference = "Stop"
$vhd = "C:\Users\temik\AppData\Local\wsl\{2063a27a-b863-454e-ab05-1f167ce2674b}\ext4.vhdx"

if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Run this from an Administrator PowerShell."
}
$before = (Get-Item $vhd).Length / 1GB
Write-Host ("vhdx before: {0:N1} GB, C: free {1:N0} GB" -f $before, ((Get-Volume C).SizeRemaining / 1GB))

Write-Host "1/3 fstrim inside WSL (marks freed blocks)"
wsl -d Debian -u root fstrim -v /

Write-Host "2/3 wsl --shutdown"
wsl --shutdown
Start-Sleep -Seconds 5

Write-Host "3/3 diskpart compact (5-20 min)"
$script = [IO.Path]::GetTempFileName()
@"
select vdisk file="$vhd"
attach vdisk readonly
compact vdisk
detach vdisk
"@ | Set-Content -Encoding ascii $script
diskpart /s $script
Remove-Item $script

$after = (Get-Item $vhd).Length / 1GB
Write-Host ("vhdx after: {0:N1} GB (freed {1:N1} GB), C: free {2:N0} GB" -f $after, ($before - $after),
    ((Get-Volume C).SizeRemaining / 1GB))
