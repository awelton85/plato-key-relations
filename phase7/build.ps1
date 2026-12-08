# build.ps1 (phase 7, key-swap v3: multi-layer patches + multiple-choice scoring): builds key-swap.exe (Vulkan) from key-swap.cpp, using the pinned llama.cpp source already in
# C:\Claude\probe\llama.cpp (read-only; nothing is written there). Output: .\build\bin\key-swap.exe
# Run from a regular PowerShell:  powershell -ExecutionPolicy Bypass -File .\build.ps1
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Start-Transcript -Path (Join-Path $root 'build_log.txt') -Force | Out-Null
function Check($what) { if ($LASTEXITCODE -ne 0) { Stop-Transcript | Out-Null; throw "$what failed (exit $LASTEXITCODE)" } }

$src = 'C:\Claude\probe\llama.cpp'
if (-not (Test-Path (Join-Path $src 'CMakeLists.txt'))) { throw "llama.cpp source not found at $src" }

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { throw 'vswhere.exe not found: Build Tools are not installed.' }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module (Join-Path $vsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null

if (-not $env:VULKAN_SDK) { $env:VULKAN_SDK = [Environment]::GetEnvironmentVariable('VULKAN_SDK', 'Machine') }
if (-not $env:VULKAN_SDK) { throw 'VULKAN_SDK is not set.' }
$env:Path = (Join-Path $env:VULKAN_SDK 'Bin') + ';' + $env:Path

$build = Join-Path $root 'build'
cmake -S $root -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON "-DLLAMA_SRC=$($src -replace '\\','/')"; Check 'cmake configure'
cmake --build $build -j --target key-swap; Check 'cmake build'
$exe = Join-Path $build 'bin\key-swap.exe'
if (Test-Path $exe) { Write-Host "`nBuilt: $exe" } else { throw 'build finished but key-swap.exe is missing' }
Stop-Transcript | Out-Null
