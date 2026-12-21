# Register a per-user logon task that runs EchoBridge natively on Windows (no WSL, no admin).
#
#   powershell -ExecutionPolicy Bypass -File deploy\windows\install-startup-task.ps1
param(
    [string]$Bin      = "",
    [string]$EnvFile  = "E:\EchoBridge\config\echobridge.env",
    [string]$LogFile  = "E:\EchoBridge\logs\server.log",
    [string]$TaskName = "EchoBridge Server",
    [switch]$StartNow
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Bin) { $Bin = Join-Path $root "build\win\echobridge-server.exe" }
$starter = Join-Path $root "deploy\windows\start-echobridge.ps1"
if (-not (Test-Path -LiteralPath $starter)) {
    throw "starter script missing: $starter"
}
if (-not (Test-Path -LiteralPath $Bin)) {
    throw "binary missing: $Bin (run scripts\build_windows.ps1 first)"
}
if (-not (Test-Path -LiteralPath $EnvFile)) {
    throw "env file missing: $EnvFile"
}

# Clean up legacy WSL tasks if present
foreach ($legacy in @("EchoBridge WSL", "EchoBridge WSL Watchdog")) {
    Unregister-ScheduledTask -TaskName $legacy -Confirm:$false -ErrorAction SilentlyContinue
}

$arg = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$starter`" -Bin `"$Bin`" -EnvFile `"$EnvFile`" -LogFile `"$LogFile`""
$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Settings $settings `
    -Description "Run EchoBridge C++ realtime voice engine natively on Windows" `
    -Force | Out-Null

Write-Host "Registered scheduled task: $TaskName"
Write-Host "  binary:  $Bin"
Write-Host "  env:     $EnvFile"
Write-Host "  log:     $LogFile"
if ($StartNow) {
    Start-ScheduledTask -TaskName $TaskName
    Write-Host "Started task '$TaskName'."
} else {
    Write-Host "Start now: Start-ScheduledTask -TaskName '$TaskName'"
}
Write-Host "Status:    powershell -ExecutionPolicy Bypass -File deploy\windows\status.ps1"
