<#
Builds build-amd\strata-nemochonk.exe for the RX 7900 XTX (gfx1100) under Windows. Downloads nothing, installs nothing.

  powershell -ExecutionPolicy Bypass -File amd\build.ps1

  -Model qwen4    the engine of Qwen4-35B-A3B instead, and the programs that check it: build-amd-qwen4\strata.exe, q4r-*.exe
  -Build PATH     another folder for the build
  -Rocm PATH      the HIP SDK (default: the newest one in C:\Program Files\AMD\ROCm)
  -Jobs N         compilers at the same time (default 6: each one takes 1 to 3 GB of RAM)
  -Clean          start again from nothing

Needs AMD's HIP SDK for Windows 7.2, and Visual Studio 2022 or newer, or its Build Tools ("Desktop development with C++", which brings
CMake and Ninja). Under Linux: build.sh
#>
param(
    [ValidateSet('nano', 'qwen4')][string]$Model = 'nano',
    [string]$Build = '',
    [string]$Rocm = '',
    [ValidateRange(1, 64)][int]$Jobs = 6,
    [switch]$Clean
)
$ErrorActionPreference = 'Stop'
function Stop-Build([string]$Text) { Write-Output "STOPPED: $Text"; exit 1 }
$root = Split-Path $PSScriptRoot
$source, $targets, $program = 'engine\src\nemochonk\hip', @('ncx'), 'strata-nemochonk.exe'
if ($Model -eq 'qwen4') { $source, $targets, $program = 'engine', @('strata', 'q4r-layer', 'q4r-lean', 'q4r-more', 'q4r-draft', 'q4r-select', 'q4r-sieve'), 'strata.exe' }
if (-not $Build) { $Build = Join-Path $root $(if ($Model -eq 'qwen4') { 'build-amd-qwen4' } else { 'build-amd' }) }

# --- The HIP SDK
if (-not $Rocm) { $Rocm = Get-ChildItem 'C:\Program Files\AMD\ROCm' -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -as [version] } | Sort-Object { [version]$_.Name } | Select-Object -Last 1 -ExpandProperty FullName }
if (-not $Rocm -or -not (Test-Path -LiteralPath "$Rocm\bin\clang++.exe")) { Stop-Build 'the HIP SDK for Windows was not found. Install it from amd.com (HIP SDK 7.2), or give its folder: -Rocm PATH' }
$short = (New-Object -ComObject Scripting.FileSystemObject).GetFolder($Rocm).ShortPath          # without a space, which the HIP flags of CMake do not take
if ($short -match ' ') { Stop-Build "the path of the HIP SDK has a space and no short name: $Rocm. Make a junction without one (mklink /J C:\hip `"$Rocm`") and give it: -Rocm C:\hip" }
$sdk = $short -replace '\\', '/'

# --- The compiler of the host code: the variables of vcvars64.bat, in this process only
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = if (Test-Path -LiteralPath $vswhere) { & $vswhere -latest -products * -version '[17.0,' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1 }
if (-not $vs) { Stop-Build 'Visual Studio 2022 or newer (or its Build Tools) with the C++ tools was not found.' }
foreach ($l in (& $env:ComSpec /d /s /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set")) {
    if ($l -match '^([^=]+)=(.*)$') { Set-Item -LiteralPath "Env:$($Matches[1])" -Value $Matches[2] }
}
$bundled = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
$env:PATH = "$bundled\CMake\bin;$bundled\Ninja;$env:PATH"
$env:HIP_PLATFORM = 'amd'; $env:HIP_PATH = $short; $env:ROCM_PATH = $short
foreach ($t in 'cmake', 'ninja') { if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { Stop-Build "$t was not found (Visual Studio installer: `"Desktop development with C++`")." } }

# --- Build
$options = @(
    '-G', 'Ninja'
    '-S', ((Join-Path $root $source) -replace '\\', '/')
    '-B', ($build -replace '\\', '/')
    '-DCMAKE_BUILD_TYPE=Release'
    "-DCMAKE_C_COMPILER=$sdk/bin/clang.exe"
    "-DCMAKE_CXX_COMPILER=$sdk/bin/clang++.exe"
    "-DCMAKE_HIP_COMPILER=$sdk/bin/clang++.exe"
    "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$sdk"
    "-DCMAKE_PREFIX_PATH=$sdk"
    "-DCMAKE_HIP_FLAGS=--rocm-path=$sdk"
    '--log-level=WARNING'
)
if ($Model -eq 'qwen4') {
    $options += '-DSTRATA_ENABLE_HIP=ON', '-DSTRATA_ENABLE_CUDA=OFF', '-DSTRATA_BUILD_TESTS=OFF', '-DSTRATA_BUILD_SPLIT=OFF', '-DSTRATA_BUILD_INKLING=OFF', '-DSTRATA_BUILD_INKLING2=OFF',
        '-DSTRATA_NATIVE_EXPERTS=ON', '-DSTRATA_GEOMETRY=q4_lite', '-DSTRATA_Q4S=OFF', '-DSTRATA_Q4R_PROBES=ON', '-DCMAKE_HIP_ARCHITECTURES=gfx1100'
} else { $options += '-DNC_HIP_ARCH=gfx1100' }
if ($Clean) { $options += '--fresh' }
$ErrorActionPreference = 'Continue'          # compilers write warnings on stderr
& cmake @options
if ($LASTEXITCODE -ne 0) { Stop-Build "cmake failed (code $LASTEXITCODE)." }
& cmake --build $build --target $targets -j $Jobs
if ($LASTEXITCODE -ne 0) { Stop-Build "the build failed (code $LASTEXITCODE)." }
Write-Output "Ready: $build\$program"
exit 0
