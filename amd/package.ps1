<#
Makes the Windows zip of a release for the RX 7900 XTX, in amd\dist: the engine, the libraries of AMD it loads, the server and the scripts.
GitHub runs it on the public code: .github\workflows\amd-release.yml. To try it here, build the engine first (build.ps1), then:

  powershell -ExecutionPolicy Bypass -File amd\package.ps1 -Version 0.4

  -Rocm PATH      the HIP SDK the engine was built with (default: the newest one in C:\Program Files\AMD\ROCm)

AMD's driver brings the HIP runtime, amdhip64_7.dll. The rest of the SDK that the engine loads goes in the zip, as AMD recommends: hipblas.dll, the
two libraries behind it, and their kernels for this card only.
#>
param(
    [Parameter(Mandatory)][ValidatePattern('^[0-9][0-9A-Za-z.\-]*$')][string]$Version,
    [string]$Rocm = ''
)
$ErrorActionPreference = 'Stop'
function Stop-Package([string]$Text) { Write-Output "STOPPED: $Text"; exit 1 }
$root = Split-Path $PSScriptRoot
$engine = Join-Path $root 'build-amd\strata-nemochonk.exe'
if (-not (Test-Path -LiteralPath $engine)) { Stop-Package "no engine at $engine. Run build.ps1 first." }
if (-not $Rocm) { $Rocm = Get-ChildItem 'C:\Program Files\AMD\ROCm' -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -as [version] } | Sort-Object { [version]$_.Name } | Select-Object -Last 1 -ExpandProperty FullName }
if (-not $Rocm -or -not (Test-Path -LiteralPath "$Rocm\bin\hipblas.dll")) { Stop-Package 'the HIP SDK for Windows was not found: -Rocm PATH' }

# --- The files of the repository that the server and the scripts need
$name = "antchonk-$Version-win64-rx7900xtx"
$stage = Join-Path $PSScriptRoot "dist\antchonk-$Version"          # short: the files of AMD have long names, and Windows stops at 260 characters
if (Test-Path -LiteralPath $stage) { Remove-Item -LiteralPath $stage -Recurse -Force -Confirm:$false }
$skip = '^terminal/(tests|bench|crates|integrations)/|/test_[^/]*\.py$|/conftest\.py$|^amd/(build\.(ps1|sh)|package\.ps1|RELEASE\.md|\.gitignore|media/)'
$files = @(& git -C $root -c core.quotepath=off ls-files -- amd terminal LICENSE rtx/tokenizer_from_gguf.py engine/src/nemochonk/ncx_amd/ncx_r3.hpp | Where-Object { $_ -and $_ -notmatch $skip })
if (-not $files) { Stop-Package 'git lists no file.' }
foreach ($f in $files) {
    $to = Join-Path $stage $f
    New-Item -ItemType Directory -Force (Split-Path $to) | Out-Null
    Copy-Item -LiteralPath (Join-Path $root $f) -Destination $to
}

# --- The engine and its libraries, where serve.py and test.py look for them
$bin = Join-Path $stage 'build-amd'
New-Item -ItemType Directory -Force $bin, "$stage\notices" | Out-Null
Copy-Item -LiteralPath $engine -Destination $bin
foreach ($d in 'hipblas', 'rocblas', 'hipblaslt') {
    Copy-Item -LiteralPath "$Rocm\bin\$d.dll" -Destination $bin
    Copy-Item -LiteralPath "$Rocm\share\doc\$d\LICENSE.md" -Destination "$stage\notices\$d.md"
    if (Test-Path -LiteralPath "$Rocm\bin\$d\library") {          # the kernels of gfx1100, and the tables that name no card
        New-Item -ItemType Directory -Force "$bin\$d\library" | Out-Null
        Get-ChildItem -LiteralPath "$Rocm\bin\$d\library" -File | Where-Object { $_.Name -notmatch 'gfx' -or $_.Name -match 'gfx1100' } | Copy-Item -Destination "$bin\$d\library"
    }
}
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -version '[17.0,' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
$crt = Get-ChildItem "$vs\VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT" -Directory | Sort-Object FullName | Select-Object -Last 1
$microsoft = foreach ($d in 'msvcp140.dll', 'msvcp140_atomic_wait.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
    Copy-Item -LiteralPath (Join-Path $crt.FullName $d) -Destination $bin
    "  $d  $((Get-Item -LiteralPath "$bin\$d").VersionInfo.FileVersion)"
}
Copy-Item -LiteralPath "$Rocm\share\doc\hipblas-common\LICENSE.md" -Destination "$stage\notices\hipblas-common.md"
Copy-Item -LiteralPath "$root\tools\packaging\notices\strata-static-components.txt" -Destination "$stage\notices"
Copy-Item -LiteralPath "$root\engine\src\nemochonk\NOTICE.md" -Destination "$stage\notices\nemochonk-engine.md"
Copy-Item -LiteralPath "$root\engine\third_party\ggml\LICENSE" -Destination "$stage\notices\ggml.txt"          # the tables of the GGUF formats

# --- All that these programs load must be in the zip, in Windows or in AMD's driver
foreach ($f in Get-ChildItem -Path "$bin\*" -Include *.exe, *.dll) {
    foreach ($l in & "$Rocm\bin\llvm-readobj.exe" --coff-imports $f.FullName) {
        if ($l -notmatch '^\s+Name: (\S+)$' -or $Matches[1] -match '^(api-ms-win-.*|amdhip64_7\.dll)$' -or (Test-Path -LiteralPath "$bin\$($Matches[1])")) { continue }
        if ($Matches[1] -match '^(msvcp|vcruntime|vcomp|concrt)' -or -not (Test-Path -LiteralPath "$env:SystemRoot\System32\$($Matches[1])")) { Stop-Package "$($f.Name) loads $($Matches[1]), which is not in the zip." }
    }
}

# --- Where it comes from, and how to start
$commit = "$(& git -C $root rev-parse HEAD)"
$maker = if ($env:GITHUB_ACTIONS) { 'built by GitHub' } else { 'built by hand' }
$utf8 = New-Object Text.UTF8Encoding $false
[IO.File]::WriteAllText("$stage\notices\microsoft-vc-runtime.txt", @"
Microsoft Visual C++ runtime libraries, unmodified copies of those of Visual Studio on the machine that built the engine:

$($microsoft -join "`n")

Copyright Microsoft Corporation. All rights reserved. They are "distributable code" of Visual Studio, under the Microsoft Software License Terms
(https://visualstudio.microsoft.com/license-terms/), not under the licence of this project.
"@.Replace("`r`n", "`n").Replace("`n", "`r`n"), $utf8)
[IO.File]::WriteAllText("$bin\version.txt", "antchonk $Version, commit $($commit.Substring(0, 9)), $maker`n", $utf8)
[IO.File]::WriteAllText("$stage\README.txt", @"
Mistral 5 Nano 95B-A7B on an RX 7900 XTX 24 GB with 48 GB of RAM (32 GB: slower), version ${Version}, Windows.
An unofficial fork of Strata by Niko1221 (MIT). Instructions: amd\README.md

You need a recent AMD driver, Python 3.10 to 3.15 (python.org; tick "Add python.exe to PATH" if you see that box), and two files next to each other: the model (40 GB)
and its drafter (1.1 GB). amd\README.md gives the links.

In a PowerShell window opened in this folder, to check your card and measure it:
  python amd\test.py C:\path\to\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf

To use it:
  python -m venv amd\.venv
  amd\.venv\Scripts\python.exe -m pip install -r amd\requirements.txt
  amd\.venv\Scripts\python.exe amd\serve.py C:\path\to\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
Then http://127.0.0.1:8093. Ctrl+C in that window stops it.

The engine was $maker from https://github.com/Makdok/antchonk/tree/$commit
To check the zip, after gh auth login: gh attestation verify $name.zip --repo Makdok/antchonk
hipblas.dll, rocblas.dll, hipblaslt.dll and their kernels are those of AMD's HIP SDK, unchanged. Licences: notices\
"@.Replace("`r`n", "`n").Replace("`n", "`r`n"), $utf8)

# --- The zip
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = Join-Path $PSScriptRoot "dist\$name.zip"
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Confirm:$false }
[IO.Compression.ZipFile]::CreateFromDirectory($stage, $zip, [IO.Compression.CompressionLevel]::Optimal, $true)
$sha = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLower()
[IO.File]::WriteAllText("$zip.sha256", "$sha *$name.zip`n")
Write-Output "$zip : $([math]::Round((Get-Item -LiteralPath $zip).Length / 1MB, 1)) MB, $($files.Count) files of the repository, SHA-256 $sha"
exit 0
