<#
.SYNOPSIS
  Build EchoBridge native Windows (MSVC 2022 + CUDA + OpenSSL 3) binaries
  without WSL: llama.cpp fork DLLs + echobridge-server.exe + tools.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
  powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1 -SkipFork
#>
param(
    [string]$LlamaDir          = "",
    [string]$LlamaBuildDir     = "",
    [string]$MemKernelDir      = "",
    [string]$MemKernelBuildDir = "",
    [string]$PythonExe         = "",
    [string]$BuildDir          = "",
    [string]$CudaRoot          = "",
    [string]$OpenSslRoot       = "E:\Users\JamesChen\anaconda3\envs\game_ai\Library",
    [string]$CudaArch          = "86",
    [switch]$SkipFork,
    [switch]$SkipMemKernel,
    [int]$Jobs                 = 0
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$EngineDir = Join-Path $RepoRoot "engine"

# Build outputs and local toolchains live under the repo's gitignored build/ directory.
if (-not $LlamaDir)          { $LlamaDir          = Join-Path (Split-Path -Parent $RepoRoot) "llama.cpp" }
if (-not $LlamaBuildDir)     { $LlamaBuildDir     = Join-Path $LlamaDir "build-win-cuda" }
if (-not $MemKernelDir)      { $MemKernelDir      = Join-Path (Split-Path -Parent $RepoRoot) "MemKernel" }
if (-not $MemKernelBuildDir) { $MemKernelBuildDir = Join-Path $RepoRoot "build\memkernel-win" }
if (-not $PythonExe)         { $PythonExe         = Join-Path $RepoRoot "build\tools\eb-py\Scripts\python.exe" }
if (-not $BuildDir)          { $BuildDir          = Join-Path $RepoRoot "build\win" }
if (-not $CudaRoot)          { $CudaRoot          = Join-Path $RepoRoot "build\tools\eb-cuda-sdk" }

# Locate VS 2022 Build Environment (vcvars64.bat)
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = $null
if (Test-Path $vswhere) {
    $vsPath = (& $vswhere -latest -products * -property installationPath | Select-Object -First 1)
}
if (-not $vsPath) {
    throw "Visual Studio 2022 not found via vswhere.exe"
}
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
}

$cmake = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$ninja = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if (-not (Test-Path $cmake)) { $cmake = (Get-Command cmake).Source }
if (-not (Test-Path $ninja)) { $ninja = (Get-Command ninja).Source }

if (-not (Test-Path (Join-Path $CudaRoot "bin\nvcc.exe"))) {
    throw "CUDA nvcc.exe not found under $CudaRoot\bin"
}
if (-not (Test-Path (Join-Path $OpenSslRoot "include\openssl\ssl.h"))) {
    throw "OpenSSL 3 headers not found under $OpenSslRoot\include"
}

if ($Jobs -le 0) {
    $Jobs = [Math]::Max(1, [Environment]::ProcessorCount)
}

Write-Host "VS2022:      $vsPath"
Write-Host "CMake:       $cmake"
Write-Host "Ninja:       $ninja"
Write-Host "CUDA root:   $CudaRoot (arch=$CudaArch)"
Write-Host "OpenSSL:     $OpenSslRoot"
Write-Host "LlamaDir:    $LlamaDir -> $LlamaBuildDir"
Write-Host "MemKernel:   $MemKernelDir -> $MemKernelBuildDir"
Write-Host "BuildDir:    $BuildDir (jobs=$Jobs)"

$nvcc = (Join-Path $CudaRoot "bin\nvcc.exe") -replace '\\', '/'
$cudaRootFwd = $CudaRoot -replace '\\', '/'
$openSslFwd  = $OpenSslRoot -replace '\\', '/'
$llamaDirFwd = $LlamaDir -replace '\\', '/'
$llamaBldFwd = $LlamaBuildDir -replace '\\', '/'
$mkDirFwd    = $MemKernelDir -replace '\\', '/'
$mkBldFwd    = $MemKernelBuildDir -replace '\\', '/'
$pyExeFwd    = $PythonExe -replace '\\', '/'
$engineFwd   = $EngineDir -replace '\\', '/'
$buildFwd    = $BuildDir -replace '\\', '/'

$cmdLines = @(
    "call `"$vcvars`" >nul"
    "set `"PATH=$CudaRoot\bin;$OpenSslRoot\bin;%PATH%`""
    "set `"CUDA_PATH=$CudaRoot`""
)

if (-not $SkipFork) {
    $cmdLines += @(
        "if not exist `"$LlamaBuildDir\build.ninja`" ("
        "  `"$cmake`" -S `"$llamaDirFwd`" -B `"$llamaBldFwd`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$($ninja -replace '\\','/')`" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=`"$nvcc`" -DCUDAToolkit_ROOT=`"$cudaRootFwd`" -DCMAKE_CUDA_ARCHITECTURES=$CudaArch -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF"
        "  if errorlevel 1 exit /b 1"
        ")"
        "`"$cmake`" --build `"$llamaBldFwd`" --target llama mtmd ggml ggml-cuda ggml-cpu ggml-base -j $Jobs"
        "if errorlevel 1 exit /b 1"
    )
}

if (-not $SkipMemKernel) {
    $cmdLines += @(
        "if not exist `"$MemKernelBuildDir\build.ninja`" ("
        "  `"$cmake`" -S `"$mkDirFwd/cpp`" -B `"$mkBldFwd`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$($ninja -replace '\\','/')`" -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=`"$pyExeFwd`" -DLLAMA_CPP_DIR=`"$llamaDirFwd`" -DLLAMA_CPP_BUILD_DIR=`"$llamaBldFwd`""
        "  if errorlevel 1 exit /b 1"
        ")"
        "`"$cmake`" --build `"$mkBldFwd`" --target memkernel test_capi -j $Jobs"
        "if errorlevel 1 exit /b 1"
    )
}

$cmdLines += @(
    "`"$cmake`" -S `"$engineFwd`" -B `"$buildFwd`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$($ninja -replace '\\','/')`" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_DIR=`"$llamaDirFwd`" -DLLAMA_CPP_BUILD_DIR=`"$llamaBldFwd`" -DMEMKERNEL_DIR=`"$mkDirFwd`" -DMEMKERNEL_BUILD_DIR=`"$mkBldFwd`" -DOPENSSL_ROOT_DIR=`"$openSslFwd`""
    "if errorlevel 1 exit /b 1"
    "`"$cmake`" --build `"$buildFwd`" -j $Jobs"
    "if errorlevel 1 exit /b 1"
)

$tmpBat = Join-Path $env:TEMP "eb_build_win_$(Get-Random).bat"
Set-Content -LiteralPath $tmpBat -Value ($cmdLines -join "`r`n") -Encoding ASCII
try {
    & cmd.exe /c "`"$tmpBat`""
    if ($LASTEXITCODE -ne 0) {
        throw "Windows build failed with exit code $LASTEXITCODE"
    }
} finally {
    Remove-Item -LiteralPath $tmpBat -ErrorAction SilentlyContinue
}

# Stage runtime DLLs next to echobridge-server.exe so it runs standalone without PATH hacks.
Write-Host "Staging runtime DLLs into $BuildDir ..."
$dllPatterns = @(
    (Join-Path $LlamaBuildDir "bin\*.dll"),
    (Join-Path $MemKernelBuildDir "memkernel.dll"),
    (Join-Path $CudaRoot "bin\cudart64_*.dll"),
    (Join-Path $CudaRoot "bin\cublas64_*.dll"),
    (Join-Path $CudaRoot "bin\cublasLt64_*.dll"),
    (Join-Path $OpenSslRoot "bin\libssl-3-x64.dll"),
    (Join-Path $OpenSslRoot "bin\libcrypto-3-x64.dll")
)
foreach ($pat in $dllPatterns) {
    Get-ChildItem -Path $pat -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $BuildDir -Force
    }
}

Write-Host "Build complete:"
Get-ChildItem -Path (Join-Path $BuildDir "echobridge-*.exe") | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
