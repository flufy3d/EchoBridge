param(
    [string]$TaskName = "EchoBridge Server"
)

$ErrorActionPreference = "Stop"
foreach ($name in @($TaskName, "EchoBridge WSL", "EchoBridge WSL Watchdog")) {
    Stop-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
}
Get-Process -Name "echobridge-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Write-Host "Removed scheduled task '$TaskName' (and any legacy WSL tasks)."
