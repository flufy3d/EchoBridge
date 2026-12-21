# Lightweight native Windows health watchdog for echobridge-server.exe.
# Checks /healthz and /readyz; restarts the server process if wedged for
# Threshold consecutive checks (outside startup grace period).
param(
    [string]$Url = "http://127.0.0.1:18787",
    [string]$TaskName = "EchoBridge Server",
    [string]$LogFile = "E:\EchoBridge\logs\watchdog.log",
    [int]$IntervalSec = 30,
    [int]$Threshold = 2,
    [int]$GraceSec = 60,
    [switch]$Once
)

$ErrorActionPreference = "Continue"
$logDir = Split-Path -Parent $LogFile
if ($logDir -and -not (Test-Path -LiteralPath $logDir)) {
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
}

function Write-Log([string]$Msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -LiteralPath $LogFile -Value "[$ts] $Msg"
}

$failures = 0

while ($true) {
    $proc = Get-Process -Name "echobridge-server" -ErrorAction SilentlyContinue | Select-Object -First 1
    $healthy = $true
    $reason = ""

    if (-not $proc) {
        $healthy = $false
        $reason = "process not running"
    } else {
        $age = ((Get-Date) - $proc.StartTime).TotalSeconds
        try {
            $hz = Invoke-RestMethod -Uri "$Url/healthz" -TimeoutSec 3 -ErrorAction Stop
            if (-not $hz.ok) {
                $healthy = $false
                $reason = "/healthz ok=false"
            } elseif ($age -ge $GraceSec) {
                $rz = Invoke-RestMethod -Uri "$Url/readyz" -TimeoutSec 3 -ErrorAction Stop
                if (-not $rz.ok) {
                    $healthy = $false
                    $reason = "/readyz ok=false after $([int]$age)s"
                }
            }
        } catch {
            $healthy = $false
            $reason = "probe error: $($_.Exception.Message)"
        }
    }

    if ($healthy) {
        if ($failures -gt 0) {
            Write-Log "recovered after $failures failed check(s)"
        }
        $failures = 0
    } else {
        $failures++
        Write-Log "health check failed ($failures/$Threshold): $reason"
        if ($failures -ge $Threshold) {
            if ($proc) {
                Write-Log "stopping wedged echobridge-server (pid=$($proc.Id))"
                Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
                Start-Sleep -Seconds 2
            }
            $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            if ($task) {
                Write-Log "starting scheduled task '$TaskName'"
                Start-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
            }
            $failures = 0
        }
    }

    if ($Once) { break }
    Start-Sleep -Seconds $IntervalSec
}
