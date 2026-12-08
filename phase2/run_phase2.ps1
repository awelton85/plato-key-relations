# run_phase2.ps1: patch rotated donor keys into the recipient, both directions. Safe to re-run (finished steps are skipped).
#   cd C:\Claude\claude_lab\experiments\2026-12-04_plato-key-relations\phase2
#   powershell -ExecutionPolicy Bypass -File .\build.ps1        (once)
#   powershell -ExecutionPolicy Bypass -File .\run_phase2.ps1
# Eject any LM Studio model first. Log: .\run_phase2_log.txt
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location $here
Start-Transcript -Path (Join-Path $here 'run_phase2_log.txt') -Append | Out-Null
function Fail($msg) { Stop-Transcript | Out-Null; throw $msg }
function Step($msg) { Write-Host "`n==== $msg" -ForegroundColor Cyan }

$models = @{ llama = 'D:\lmstudio\models\claude_lab\Meta-Llama-3.1-8B.Q8_0.gguf'; qwen = 'D:\lmstudio\models\claude_lab\Qwen3-8B-Base.Q8_0.gguf' }
$exe = Join-Path $here 'build\bin\key-swap.exe'
$py  = 'C:\Claude\claude_lab\.venv\Scripts\python.exe'
if (-not (Test-Path $exe)) { Fail 'key-swap.exe not built yet: run build.ps1 first.' }
if (-not (Test-Path $py))  { Fail "lab venv not found at $py" }
function P2 { & $py (Join-Path $here 'phase2.py') @args; if ($LASTEXITCODE -ne 0) { Fail "phase2.py $($args -join ' ') failed" } }
function Swap($tag, $name, $recipient) {
    $out = Join-Path $here "${tag}_${name}_out.tsv"
    if (Test-Path $out) { Write-Host "$out exists, skipping"; return }
    $tmp = "$out.partial"
    cmd /c "$exe -m $($models[$recipient]) -j $(Join-Path $here "${tag}_${name}_jobs.tsv") -k $(Join-Path $here "${tag}_${name}_keys.f32") -o $tmp -n 8 2>&1"
    if ($LASTEXITCODE -ne 0) { Fail "key-swap failed ($tag $name)" }
    Move-Item $tmp $out
}

foreach ($pair in @(@('llama', 'qwen'), @('qwen', 'llama'))) {
    $A, $B = $pair; $tag = "${A}_to_${B}"
    Step "$A -> $B : depth sweep"
    if (-not (Test-Path (Join-Path $here "${tag}_sweep_jobs.tsv"))) { P2 prep-sweep $A $B }
    Swap $tag 'sweep' $B
    if (-not (Test-Path (Join-Path $here "${tag}_depth.json"))) { P2 score-sweep $A $B }
    Step "$A -> $B : test"
    if (-not (Test-Path (Join-Path $here "${tag}_test_jobs.tsv"))) { P2 prep-test $A $B }
    Swap $tag 'test' $B
    P2 score-test $A $B
}
Step 'Done. Results: ..\results\llama_to_qwen_phase2.md and qwen_to_llama_phase2.md'
Stop-Transcript | Out-Null
