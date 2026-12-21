# Run EchoBridge C++ single-process server natively on Windows (no WSL).
# Supervises echobridge-server.exe with auto-restart and log rotation.
#
#   powershell -ExecutionPolicy Bypass -File deploy\windows\start-echobridge.ps1
param(
    [string]$Bin     = "",
    [string]$EnvFile = "E:\EchoBridge\config\echobridge.env",
    [string]$LogFile = "E:\EchoBridge\logs\server.log",
    [int]$RestartDelaySec = 3,
    [int]$MaxLogMB = 32
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Bin) { $Bin = Join-Path $root "build\win\echobridge-server.exe" }

if (-not (Test-Path -LiteralPath $Bin)) {
    throw "echobridge-server.exe not found: $Bin (build via scripts\build_windows.ps1)"
}
if (-not (Test-Path -LiteralPath $EnvFile)) {
    throw "env file not found: $EnvFile"
}
$logDir = Split-Path -Parent $LogFile
if ($logDir -and -not (Test-Path -LiteralPath $logDir)) {
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
}

function Rotate-LogIfNeeded {
    if (Test-Path -LiteralPath $LogFile) {
        $lenMB = (Get-Item -LiteralPath $LogFile).Length / 1MB
        if ($lenMB -ge $MaxLogMB) {
            $bak = "$LogFile.1"
            if (Test-Path -LiteralPath $bak) { Remove-Item -LiteralPath $bak -Force }
            Move-Item -LiteralPath $LogFile -Destination $bak -Force
        }
    }
}

$binDir = Split-Path -Parent $Bin
while ($true) {
    Rotate-LogIfNeeded
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -LiteralPath $LogFile -Value "[$ts] supervisor: starting $Bin --env-file $EnvFile"
    Push-Location $binDir
    try {
        & cmd.exe /c "`"$Bin`" --env-file `"$EnvFile`" >> `"$LogFile`" 2>&1"
        $rc = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content -LiteralPath $LogFile -Value "[$ts2] supervisor: exited with code $rc; restarting in ${RestartDelaySec}s"
    Start-Sleep -Seconds $RestartDelaySec
}
