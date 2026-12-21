# One-screen status for native Windows EchoBridge C++ server.
param(
    [string]$Url = "http://127.0.0.1:18787"
)

$ErrorActionPreference = "Continue"

Write-Host "== process =="
$procs = Get-Process -Name "echobridge-server" -ErrorAction SilentlyContinue
if ($procs) {
    $procs | Select-Object Id, ProcessName, StartTime, @{N="RSS_MB";E={[math]::Round($_.WorkingSet64/1MB,1)}} | Format-Table -AutoSize
} else {
    Write-Host "echobridge-server: not running"
}

Write-Host "== scheduled task =="
$task = Get-ScheduledTask -TaskName "EchoBridge Server" -ErrorAction SilentlyContinue
if ($task) {
    $info = Get-ScheduledTaskInfo -TaskName "EchoBridge Server" -ErrorAction SilentlyContinue
    Write-Host "Task: $($task.TaskName)  State: $($task.State)  LastRun: $($info.LastRunTime)"
} else {
    Write-Host "Task 'EchoBridge Server': not registered"
}

Write-Host "`n== healthz =="
try {
    (Invoke-WebRequest -Uri "$Url/healthz" -TimeoutSec 3 -UseBasicParsing).Content
} catch {
    Write-Host "unreachable: $($_.Exception.Message)"
}

Write-Host "`n== readyz =="
try {
    (Invoke-WebRequest -Uri "$Url/readyz" -TimeoutSec 3 -UseBasicParsing).Content
} catch {
    Write-Host "not ready: $($_.Exception.Message)"
}

Write-Host "`n== gpu (nvidia-smi.exe) =="
& nvidia-smi.exe --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader

if (Get-Command tailscale -ErrorAction SilentlyContinue) {
    Write-Host "`n== tailscale serve =="
    & tailscale serve status
}
