# run_phase4.ps1: rotations fitted on the same kind of subject (people / companies), both directions.
# Uses the phase-3 key-swap v2 build (..\phase3\build\bin\key-swap.exe); nothing new to build.
#   cd C:\Claude\claude_lab\experiments\2026-12-04_plato-key-relations\phase4
#   powershell -ExecutionPolicy Bypass -File .\run_phase4.ps1
# Eject any LM Studio model first. Writes about 2 GB of key files here (safe to delete afterwards). Log: .\run_phase4_log.txt
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location $here
Start-Transcript -Path (Join-Path $here 'run_phase4_log.txt') -Append | Out-Null
function Fail($msg) { Stop-Transcript | Out-Null; throw $msg }
function Step($msg) { Write-Host "`n==== $msg" -ForegroundColor Cyan }

$models = @{ llama = 'D:\lmstudio\models\claude_lab\Meta-Llama-3.1-8B.Q8_0.gguf'; qwen = 'D:\lmstudio\models\claude_lab\Qwen3-8B-Base.Q8_0.gguf' }
$exe = Join-Path (Split-Path $here -Parent) 'phase3\build\bin\key-swap.exe'
$py  = 'C:\Claude\claude_lab\.venv\Scripts\python.exe'
if (-not (Test-Path $exe)) { Fail "key-swap v2 not found at $exe (build it with ..\phase3\build.ps1)" }
if (-not (Test-Path $py))  { Fail "lab venv not found at $py" }
function P4 { & $py (Join-Path $here 'phase4.py') @args; if ($LASTEXITCODE -ne 0) { Fail "phase4.py $($args -join ' ') failed" } }

foreach ($pair in @(@('llama', 'qwen'), @('qwen', 'llama'))) {
    $A, $B = $pair; $tag = "${A}_to_${B}"
    Step "$A -> $B : fitting 5 rotation sets x every layer (the slow part, roughly 10-20 minutes)"
    if (-not (Test-Path (Join-Path $here "${tag}_jobs.tsv"))) { P4 prep $A $B }
    $out = Join-Path $here "${tag}_out.tsv"
    if (-not (Test-Path $out)) {
        Step "$A -> $B : running patched prompts"
        $tmp = "$out.partial"
        cmd /c "$exe -m $($models[$B]) -j $(Join-Path $here "${tag}_jobs.tsv") -k $(Join-Path $here "${tag}_keys.f32") -o $tmp -n 8 2>&1"
        if ($LASTEXITCODE -ne 0) { Fail "key-swap failed ($tag)" }
        Move-Item $tmp $out
    }
    P4 score $A $B
}
Step 'Done. Results: ..\results\llama_to_qwen_phase4.md and qwen_to_llama_phase4.md'
Stop-Transcript | Out-Null
