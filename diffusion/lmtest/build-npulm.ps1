# Builds npulmtest.exe (the checks of npu_lm.hpp on the NPU, not part of the library) into -Out.
param([string]$Out = 'C:\AmuseTest\NpuImage\sprint7\npu-lm\run')
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$Diff = (Resolve-Path (Join-Path $Here '..')).Path
$Flm = 'C:\fastflowlm-wrapper\FastFlowLM\src'

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $env:VSCMD_ARG_TGT_ARCH) {
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
}
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Out | Out-Null
$obj = Join-Path $Out 'obj-npulm'
New-Item -ItemType Directory -Force $obj | Out-Null
cl /nologo /EHsc /O2 /MD /std:c++20 /arch:AVX2 /Zc:__cplusplus /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_CRT_SECURE_NO_WARNINGS `
    /D__WINDOWS__ /DDISABLE_ABI_CHECK=1 /DBOOST_ALL_NO_LIB `
    /I $Diff /I (Join-Path $Diff 'common') /I "$Flm\include" /I 'C:\dev\XRT\src\runtime_src\core\include' /I 'C:\dev\boost_1_88_0' `
    (Join-Path $Here 'npulmtest.cpp') (Join-Path $Diff 'common\npu_lm.cpp') (Join-Path $Diff 'common\gguf.cpp') `
    "/Fe:$Out\npulmtest.exe" "/Fo:$obj\\" `
    /link "/LIBPATH:C:\dev\xrtNPUfromDLL" xrt_coreutil.lib
if ($LASTEXITCODE -ne 0) { throw "compile failed ($LASTEXITCODE)" }
Write-Host "Built $Out\npulmtest.exe"
