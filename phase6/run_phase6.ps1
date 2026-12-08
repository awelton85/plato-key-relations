# run_phase6.ps1: rotation vs. flexible linear map (ridge), both directions.
# Uses the phase-3 key-swap v2 build (..\phase3\build\bin\key-swap.exe); nothing new to build.
#   cd C:\Claude\claude_lab\experiments\2026-12-04_plato-key-relations\phase6
#   powershell -ExecutionPolicy Bypass -File .\run_phase6.ps1
# Eject any LM Studio model first. Writes about 2.5 GB of key files here (safe to delete afterwards). Log: .\run_phase6_log.txt
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location $here
Start-Transcript -Path (Join-Path $here 'run_phase6_log.txt') -Append | Out-Null
function Fail($msg) { Stop-Transcript | Out-Null; throw $msg }
function Step($msg) { Write-Host "`n==== $msg" -ForegroundColor Cyan }

$models = @{ llama = 'D:\lmstudio\models\claude_lab\Meta-Llama-3.1-8B.Q8_0.gguf'; qwen = 'D:\lmstudio\models\claude_lab\Qwen3-8B-Base.Q8_0.gguf' }
$exe = Join-Path (Split-Path $here -Parent) 'phase3\build\bin\key-swap.exe'
$py  = 'C:\Claude\claude_lab\.venv\Scripts\python.exe'
if (-not (Test-Path $exe)) { Fail "key-swap v2 not found at $exe (build it with ..\phase3\build.ps1)" }
if (-not (Test-Path $py))  { Fail "lab venv not found at $py" }
function P6 { & $py (Join-Path $here 'phase6.py') @args; if ($LASTEXITCODE -ne 0) { Fail "phase6.py $($args -join ' ') failed" } }

foreach ($pair in @(@('llama', 'qwen'), @('qwen', 'llama'))) {
    $A, $B = $pair; $tag = "${A}_to_${B}"
    Step "$A -> $B : choosing ridge strength, then fitting rotation + ridge at every layer (roughly 5-15 minutes)"
    if (-not (Test-Path (Join-Path $here "${tag}_jobs.tsv"))) { P6 prep $A $B }
    $out = Join-Path $here "${tag}_out.tsv"
    if (-not (Test-Path $out)) {
        Step "$A -> $B : running patched prompts"
        $tmp = "$out.partial"
        cmd /c "$exe -m $($models[$B]) -j $(Join-Path $here "${tag}_jobs.tsv") -k $(Join-Path $here "${tag}_keys.f32") -o $tmp -n 8 2>&1"
        if ($LASTEXITCODE -ne 0) { Fail "key-swap failed ($tag)" }
        Move-Item $tmp $out
    }
    P6 score $A $B
}
Step 'Done. Results: ..\results\llama_to_qwen_phase6.md and qwen_to_llama_phase6.md'
Stop-Transcript | Out-Null
