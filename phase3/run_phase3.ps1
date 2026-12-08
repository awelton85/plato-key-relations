# run_phase3.ps1: blank-carrier and all-layer patches, both directions. Safe to re-run (finished steps are skipped).
#   cd C:\Claude\claude_lab\experiments\2026-12-04_plato-key-relations\phase3
#   powershell -ExecutionPolicy Bypass -File .\build.ps1        (once; builds the v2 tool in this folder)
#   powershell -ExecutionPolicy Bypass -File .\run_phase3.ps1
# Eject any LM Studio model first. Writes about 2.7 GB of key files here (safe to delete afterwards). Log: .\run_phase3_log.txt
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location $here
Start-Transcript -Path (Join-Path $here 'run_phase3_log.txt') -Append | Out-Null
function Fail($msg) { Stop-Transcript | Out-Null; throw $msg }
function Step($msg) { Write-Host "`n==== $msg" -ForegroundColor Cyan }

$models = @{ llama = 'D:\lmstudio\models\claude_lab\Meta-Llama-3.1-8B.Q8_0.gguf'; qwen = 'D:\lmstudio\models\claude_lab\Qwen3-8B-Base.Q8_0.gguf' }
$exe = Join-Path $here 'build\bin\key-swap.exe'
$py  = 'C:\Claude\claude_lab\.venv\Scripts\python.exe'
if (-not (Test-Path $exe)) { Fail 'key-swap.exe (v2) not built yet: run build.ps1 in this folder first.' }
if (-not (Test-Path $py))  { Fail "lab venv not found at $py" }
function P3 { & $py (Join-Path $here 'phase3.py') @args; if ($LASTEXITCODE -ne 0) { Fail "phase3.py $($args -join ' ') failed" } }

foreach ($pair in @(@('llama', 'qwen'), @('qwen', 'llama'))) {
    $A, $B = $pair; $tag = "${A}_to_${B}"
    Step "$A -> $B : preparing jobs (fits one rotation per layer, a few minutes)"
    if (-not (Test-Path (Join-Path $here "${tag}_jobs.tsv"))) { P3 prep $A $B }
    $out = Join-Path $here "${tag}_out.tsv"
    if (-not (Test-Path $out)) {
        Step "$A -> $B : running patched prompts"
        $tmp = "$out.partial"
        cmd /c "$exe -m $($models[$B]) -j $(Join-Path $here "${tag}_jobs.tsv") -k $(Join-Path $here "${tag}_keys.f32") -o $tmp -n 8 2>&1"
        if ($LASTEXITCODE -ne 0) { Fail "key-swap failed ($tag)" }
        Move-Item $tmp $out
    }
    P3 score $A $B
}
Step 'Done. Results: ..\results\llama_to_qwen_phase3.md and qwen_to_llama_phase3.md'
Stop-Transcript | Out-Null
