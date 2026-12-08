# run_phase7b.ps1: dark facts with the recipient's own key, multiple choice (follow-up to phase 7). Run after phase 7 finishes.
#   cd C:\Claude\claude_lab\experiments\2026-12-04_plato-key-relations\phase7
#   powershell -ExecutionPolicy Bypass -File .\run_phase7b.ps1
# Uses the quiet key-swap v3.1 in C:\Claude\claude_lab\tools\key-swap if built (build.ps1 there), otherwise phase 7's copy.
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location $here
Start-Transcript -Path (Join-Path $here 'run_phase7b_log.txt') -Append | Out-Null
function Fail($msg) { Stop-Transcript | Out-Null; throw $msg }
$models = @{ llama = 'D:\lmstudio\models\claude_lab\Meta-Llama-3.1-8B.Q8_0.gguf'; qwen = 'D:\lmstudio\models\claude_lab\Qwen3-8B-Base.Q8_0.gguf' }
$exe = 'C:\Claude\claude_lab\tools\key-swap\build\bin\key-swap.exe'
if (-not (Test-Path $exe)) { $exe = Join-Path $here 'build\bin\key-swap.exe' }
$py  = 'C:\Claude\claude_lab\.venv\Scripts\python.exe'
function P { & $py (Join-Path $here 'phase7b.py') @args; if ($LASTEXITCODE -ne 0) { Fail "phase7b.py $($args -join ' ') failed" } }
foreach ($pair in @(@('llama', 'qwen'), @('qwen', 'llama'))) {
    $A, $B = $pair; $tag = "${A}_to_${B}"
    if (-not (Test-Path (Join-Path $here "${tag}_out.tsv"))) { Fail "phase 7 output for $tag not found; run phase 7 first" }
    if (-not (Test-Path (Join-Path $here "${tag}_darkself_jobs.tsv"))) { P prep $A $B }
    $out = Join-Path $here "${tag}_darkself_out.tsv"
    if (-not (Test-Path $out)) {
        $tmp = "$out.partial"
        cmd /c "$exe -m $($models[$B]) -j $(Join-Path $here "${tag}_darkself_jobs.tsv") -k $(Join-Path $here "${tag}_darkself_keys.f32") -x $(Join-Path $here "${tag}_darkself_cands.tsv") -o $tmp 2>&1"
        if ($LASTEXITCODE -ne 0) { Fail "key-swap failed ($tag)" }
        Move-Item $tmp $out
    }
    P score $A $B
}
Write-Host "`nDone. Results: ..\results\*_phase7b_darkself.md"
Stop-Transcript | Out-Null
