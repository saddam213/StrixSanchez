# Builds tokentest.exe (the token-step trial, not part of the library) into -Out (default C:\AmuseTest\NpuImage\sprint6\run-tok).
param([string]$Out = 'C:\AmuseTest\NpuImage\sprint6\run-tok')
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$Diff = (Resolve-Path (Join-Path $Here '..')).Path

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $env:VSCMD_ARG_TGT_ARCH) {
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
}
$ErrorActionPreference = 'Continue'
New-Item -ItemType Directory -Force $Out | Out-Null
$obj = Join-Path $Out 'obj'
New-Item -ItemType Directory -Force $obj | Out-Null
cl /nologo /EHsc /O2 /MD /std:c++20 /Zc:__cplusplus /DNOMINMAX /D_CRT_SECURE_NO_WARNINGS `
    /I $Diff /I (Join-Path $Diff 'common') /I (Join-Path $Diff 'engine') `
    /I 'C:\fastflowlm-wrapper\FastFlowLM\src\include' /I 'C:\dev\XRT\src\runtime_src\core\include' `
    (Join-Path $Here 'tokentest.cpp') (Join-Path $Diff 'common\gguf.cpp') (Join-Path $Diff 'engine\npu_cache.cpp') `
    'C:\dev\xrtNPUfromDLL\xrt_coreutil.lib' bcrypt.lib "/Fe:$Out\tokentest.exe" "/Fo:$obj\\"
if ($LASTEXITCODE -ne 0) { throw "compile failed ($LASTEXITCODE)" }
Write-Host "Built $Out\tokentest.exe"
