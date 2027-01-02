<#
Makes the ready-made zip of a release (engine, Strata's server, scripts) in dist\. For the maintainer of this fork, nobody else needs it.

  powershell -ExecutionPolicy Bypass -File .\package.ps1 -Version 0.3 [-Cuda PATH] [-Jobs N] [-Resume] [-NoBuild] [-EngineFrom ZIP]

The engine is built from scratch through two temporary drive letters (subst), so that no folder name of this PC ends up in the program; the
result is searched for the user name and the paths of this PC before it is packed. Only files known to git go in, plus the engine and the
four Visual C++ runtime libraries it needs. The CUDA libraries stay out: setup.ps1 takes them from NVIDIA's packages.

When only the scripts change, -EngineFrom takes the engine and these four libraries, as they are, from the zip of an earlier version. GitHub makes
such a zip by itself: .github\workflows\rtx-release.yml.
#>
param(
    [Parameter(Mandatory)][ValidatePattern('^[0-9][0-9A-Za-z.\-]*$')][string]$Version,
    [string]$Cuda = '',
    [ValidateRange(1, 64)][int]$Jobs = 4,
    [switch]$Resume,          # build what changed since the last run of this script, not everything
    [switch]$NoBuild,         # pack the engine that is already in engine\
    [string]$EngineFrom = ''  # pack the engine of this zip
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')
function Stop-Package([string]$Text) { Write-Output "STOPPED: $Text"; exit 1 }
$root = (Resolve-Path -LiteralPath (Join-Path $Here '..')).ProviderPath
$dist = Join-Path $Here 'dist'
Add-Type -AssemblyName System.IO.Compression.FileSystem
if (-not $Cuda) { $Cuda = if ($env:CUDA_PATH_V12_9) { $env:CUDA_PATH_V12_9 } else { $env:CUDA_PATH } }

# --- The engine
if ($EngineFrom) {
    $EngineDir = Join-Path $dist 'engine'; $Engine = Join-Path $EngineDir 'antchonk.exe'; $ArchFile = Join-Path $EngineDir 'arch.txt'
    if (Test-Path -LiteralPath $EngineDir) { Remove-Item -LiteralPath $EngineDir -Recurse -Force -Confirm:$false }
    New-Item -ItemType Directory -Force $EngineDir | Out-Null
    $old = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $EngineFrom).ProviderPath)
    try { foreach ($e in $old.Entries) { if ($e.FullName -match '^[^\\/]+[\\/]rtx[\\/]engine[\\/]([^\\/]+)$') { [IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $EngineDir $Matches[1])) } } }
    finally { $old.Dispose() }
}
elseif (-not $NoBuild) {
    if (-not $Cuda -or -not (Test-Path -LiteralPath (Join-Path $Cuda 'bin\nvcc.exe'))) { Stop-Package 'CUDA Toolkit 12.9 not found: -Cuda PATH' }
    $free = @([char[]](71..90) | Where-Object { -not (Test-Path "$($_):\") } | Select-Object -Last 2 | ForEach-Object { "$($_):" })
    if ($free.Count -lt 2) { Stop-Package 'two free drive letters are needed.' }
    $repoDrive, $cudaDrive = $free
    $oldTemp = $env:TEMP, $env:TMP
    try {
        & subst $repoDrive $root
        & subst $cudaDrive $Cuda.TrimEnd('\', '/')
        New-Item -ItemType Directory -Force "$repoDrive\rtx\build\tmp" | Out-Null
        $env:TEMP = $env:TMP = "$repoDrive\rtx\build\tmp"
        $fresh = @(if (-not $Resume) { '-Clean' })
        & powershell -NoProfile -ExecutionPolicy Bypass -File "$repoDrive\rtx\build.ps1" -Cuda "$cudaDrive\" -Arch '86;89;120a' -Jobs $Jobs @fresh
        if ($LASTEXITCODE -ne 0) { Stop-Package 'the build failed.' }
    }
    finally {
        $env:TEMP, $env:TMP = $oldTemp
        & subst $repoDrive /D
        & subst $cudaDrive /D
    }
}
foreach ($f in $Engine, $ArchFile) { if (-not (Test-Path -LiteralPath $f)) { Stop-Package "no such file: $f. Build the engine first, without -NoBuild." } }
if ("$(Get-Content -LiteralPath $ArchFile -TotalCount 1)".Trim() -ne '86;89;120a') { Stop-Package 'the engine in engine\ is not the one for RTX 30, 40 and 50. Run this without -NoBuild.' }

# --- Nothing about this PC in the program. The engine of a zip was searched when that zip was made
$text = if ($EngineFrom) { '' } else { [Text.Encoding]::GetEncoding(28591).GetString([IO.File]::ReadAllBytes($Engine)) }
$folders = @([regex]::Match($root, '^[A-Za-z]:\\[^\\]+').Value, "$Cuda".TrimEnd('\', '/')) | Where-Object { $_ }          # the first folder of this path, and the toolkit
foreach ($s in @($env:USERNAME, $env:COMPUTERNAME) + @($folders | ForEach-Object { $_, $_.Replace('\', '/'), $_.Replace('\', '\\') }) | Where-Object { $_ -and $_.Length -ge 4 }) {
    if ($text.IndexOf($s, [StringComparison]::OrdinalIgnoreCase) -ge 0) { Stop-Package "the engine contains `"$s`". Build it with this script, without -NoBuild." }
}
$text = $null

# --- The files
$name = "antchonk-$Version-win64-rtx30-40-50"
$stage = Join-Path $dist $name
if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force -Confirm:$false }
$skip = '^terminal/(tests|bench|crates|integrations)/|/test_[^/]*\.py$|/conftest\.py$|^rtx/(package\.ps1|RELEASE\.md|\.gitignore)$'
$files = @(& git -C $root -c core.quotepath=off ls-files -- rtx terminal LICENSE | Where-Object { $_ -and $_ -notmatch $skip })
if (-not $files) { Stop-Package 'git lists no file.' }
foreach ($f in $files) {
    $to = Join-Path $stage $f
    New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null
    Copy-Item -LiteralPath (Join-Path $root $f) -Destination $to
}
New-Item -ItemType Directory -Force "$stage\rtx\engine", "$stage\notices" | Out-Null
Copy-Item -LiteralPath $Engine, $ArchFile -Destination "$stage\rtx\engine"
$crt = $EngineDir
if (-not $EngineFrom) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = & $vswhere -latest -products * -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
    $crt = Get-ChildItem "$vs\VC\Redist\MSVC\*\x64\Microsoft.VC143.CRT" -Directory | Sort-Object FullName | Select-Object -Last 1 -ExpandProperty FullName
}
foreach ($d in 'msvcp140.dll', 'msvcp140_atomic_wait.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') { Copy-Item -LiteralPath (Join-Path $crt $d) -Destination "$stage\rtx\engine" }
foreach ($n in 'strata-static-components.txt', 'microsoft-vc-runtime.txt') { Copy-Item -LiteralPath "$root\tools\packaging\notices\$n" -Destination "$stage\notices" }
Copy-Item -LiteralPath "$root\engine\src\nemochonk\NOTICE.md" -Destination "$stage\notices\nemochonk-engine.md"
[IO.File]::WriteAllText("$stage\README.txt", @"
Mistral 5 Nano 95B-A7B on an RTX 30, 40 or 50 card, version ${Version}, Windows. From 8 GB of card and 32 GB of RAM.
An unofficial fork of Strata by Niko1221 (MIT). Instructions: rtx\README.md

In short, in a PowerShell window opened in this folder:
  powershell -ExecutionPolicy Bypass -File rtx\setup.ps1 -Download
  powershell -ExecutionPolicy Bypass -File rtx\start.ps1
  powershell -ExecutionPolicy Bypass -File rtx\stop.ps1
To check it on your card and measure it:
  powershell -ExecutionPolicy Bypass -File rtx\test.ps1
"@.Replace("`r`n", "`n").Replace("`n", "`r`n"), (New-Object Text.UTF8Encoding $false))

# --- The zip
$zip = Join-Path $dist "$name.zip"
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Confirm:$false }
[IO.Compression.ZipFile]::CreateFromDirectory($stage, $zip, [IO.Compression.CompressionLevel]::Optimal, $true)
$sha = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$zip.sha256", "$sha *$name.zip`n")
Write-Output "$zip : $([math]::Round((Get-Item -LiteralPath $zip).Length / 1MB, 1)) MB, $($files.Count) files of the repository, SHA-256 $sha"
exit 0
