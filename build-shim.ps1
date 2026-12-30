<#
.SYNOPSIS
    Builds StrixFlow.dll from the pinned FastFlowLM checkout and stages a runnable folder.

.DESCRIPTION
    Packs the kernel sets as build\kernels.zip (pack-kernels.ps1), configures FastFlowLM's own CMake project into
    build\ with inject.cmake, which adds the StrixFlow target next to flm with the archive as a resource, builds only
    that target, and copies it with the engine DLLs, model_list.json, model_info.json and the xclbins into run\.
    Needs the tools and C:\dev layout that FastFlowLM\src\WinSetup.ps1 sets up.

.PARAMETER FastFlowLMRoot
    The FastFlowLM checkout to build against, on our strixflow branch (README.md). Defaults to a FastFlowLM
    folder beside this script (ignored by git).

.PARAMETER Kernels
    The kernel set folders to build in, as pack-kernels.ps1 takes them. Defaults to pack-kernels.ps1's.

.PARAMETER NoKernels
    Builds the library without kernel sets: it then reads them from folders only.

.PARAMETER NoStage
    Builds only; nothing is copied to run\.
#>
[CmdletBinding()]
param(
    [string]$FastFlowLMRoot,
    [string[]]$Kernels,
    [switch]$NoKernels,
    [switch]$NoStage
)

$ErrorActionPreference = 'Stop'
if (-not $FastFlowLMRoot) { $FastFlowLMRoot = Join-Path $PSScriptRoot 'FastFlowLM' }
$Src = Join-Path $FastFlowLMRoot 'src'
if (-not (Test-Path (Join-Path $Src 'CMakeLists.txt'))) { throw "No FastFlowLM checkout at $FastFlowLMRoot (see README.md)" }
$Build = Join-Path $PSScriptRoot 'build'
$Run = Join-Path $PSScriptRoot 'run'

# x64 developer shell, with the bundled CMake / Ninja and cargo reachable
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'No Visual Studio with the C++ x64 tools found' }
if (-not $env:VSCMD_ARG_TGT_ARCH) {
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
}
$env:Path = (Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin') + ';' +
    (Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja') + ';' +
    (Join-Path $env:USERPROFILE '.cargo\bin') + ';' + $env:Path

# The kernel sets, built into the library
$archive = ''
if (-not $NoKernels) {
    $archive = Join-Path $Build 'kernels.zip'
    $packArguments = @{ Output = $archive }
    if ($Kernels) { $packArguments.Kernels = $Kernels }
    & (Join-Path $PSScriptRoot 'pack-kernels.ps1') @packArguments
}

$ErrorActionPreference = 'Continue'
Push-Location $Src
try {
    cmake --preset windows-ninja -B $Build `
        "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=$((Join-Path $PSScriptRoot 'inject.cmake') -replace '\\', '/')" `
        "-DSTRIXFLOW_DIR=$($PSScriptRoot -replace '\\', '/')" `
        "-DSTRIXFLOW_KERNELS=$($archive -replace '\\', '/')" `
        -DFLM_USE_HRX=OFF -DFLM_ENABLE_OGA_HIPEP=OFF -DFLM_BUILD_GEMMA4E=OFF
    if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }
    cmake --build $Build --target StrixFlow --parallel
    if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
$ErrorActionPreference = 'Stop'

if (-not $NoStage) {
    New-Item -ItemType Directory -Force $Run | Out-Null
    Copy-Item (Join-Path $Src 'lib\xrt\*.dll') $Run -Force
    Copy-Item (Join-Path $Src 'lib\*.dll') $Run -Force
    Copy-Item (Join-Path $Build 'StrixFlow.dll') $Run -Force
    foreach ($f in @('model_list.json', 'model_info.json')) { Copy-Item (Join-Path $Src $f) $Run -Force }
    $xclbins = Join-Path $Run 'xclbins'
    New-Item -ItemType Directory -Force $xclbins | Out-Null
    Copy-Item (Join-Path $Src 'xclbins\*') $xclbins -Recurse -Force
    Write-Host "Staged in $Run"
}
