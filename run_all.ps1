# run_all.ps1: plato-key-relations, start to finish. Safe to re-run: finished steps are skipped.
#   cd C:\Claude\claude_lab\experiments\2026-12-04_plato-key-relations
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1
# Before starting: eject any model loaded in LM Studio (both tools here want the GPU).
# Takes roughly 1-2 hours. Writes about 11 GB of activations into .\acts (delete them afterwards if you like).
# Log: .\run_all_log.txt

$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
Set-Location $here
Start-Transcript -Path (Join-Path $here 'run_all_log.txt') -Append | Out-Null

$models = [ordered]@{
    llama = @{ path = 'D:\lmstudio\models\claude_lab\Meta-Llama-3.1-8B.Q8_0.gguf'
               sha  = 'a1c7bcc9620920a0499718818b6567bd4dc740cd4c300c0a8bbb393d3f25684c' }
    qwen  = @{ path = 'D:\lmstudio\models\claude_lab\Qwen3-8B-Base.Q8_0.gguf'
               sha  = '2b28cadaea98be2506e289e786b531bc0d7a8acf6026bab67eca78a5da2e8456' }
}
$server  = 'C:\Claude\bigmodel\build\bin\llama-server.exe'
$extract = 'C:\Claude\probe\build\bin\probe-extract.exe'
$port    = 8091

function Step($msg) { Write-Host "`n==== $msg" -ForegroundColor Cyan }
function Fail($msg) { Stop-Transcript | Out-Null; throw $msg }

# ---- 0. tools
Step 'Checking tools'
foreach ($t in @($server, $extract)) { if (-not (Test-Path $t)) { Fail "missing: $t" } }
# Steps 2-3 need only plain Python; step 4 needs numpy. Prefers the lab's own venv (C:\Claude\claude_lab\.venv).
$venvPy = 'C:\Claude\claude_lab\.venv\Scripts\python.exe'
function FindPy($check) {
    $cands = @()
    if (Test-Path $venvPy) { $cands += ,@($venvPy) }
    $cands += ,@('py', '-3.13'); $cands += ,@('py', '-3.15'); $cands += ,@('py'); $cands += ,@('python')
    foreach ($cand in $cands) {
        try {
            $exe = $cand[0]; $a = @($cand | Select-Object -Skip 1)
            & $exe @a -c $check 2>$null
            if ($LASTEXITCODE -eq 0) { return ,$cand }
        } catch {}
    }
    return $null
}
$py = FindPy 'import json'
if (-not $py) { Fail 'No Python found (tried the lab venv, py -3.13, py -3.15, py, python).' }
$pyNp = FindPy 'import numpy'
Write-Host "Python: $($py -join ' ')"
if ($pyNp) { Write-Host "Python with numpy: $($pyNp -join ' ')" }
else { Write-Host 'No numpy yet: steps 1-3 will run, the analysis step will stop and say how to add it.' -ForegroundColor Yellow }
function RunPy($which) { $exe = $which[0]; $a = @($which | Select-Object -Skip 1) + $args; & $exe @a; if ($LASTEXITCODE -ne 0) { Fail "python $($args -join ' ') failed" } }
function Py { RunPy $py @args }

# ---- 1. model files
Step 'Verifying model files (SHA-256)'
foreach ($tag in $models.Keys) {
    $m = $models[$tag]
    if (-not (Test-Path $m.path)) { Fail "model not found: $($m.path) (download still running, or saved under another name?)" }
    $ok = Join-Path $here "sha_ok_$tag.txt"
    if (Test-Path $ok) { Write-Host "$tag already verified"; continue }
    $h = (Get-FileHash $m.path -Algorithm SHA256).Hash.ToLower()
    if ($h -ne $m.sha) {
        Write-Host "$tag hash $h, expected $($m.sha)" -ForegroundColor Yellow
        Fail "hash mismatch for $tag. The expected value came from the Hugging Face file listing; check it there before assuming the download is bad."
    }
    Set-Content $ok $h
    Write-Host "$tag OK"
}

# ---- 2. which facts each model knows (greedy completions through llama-server)
foreach ($tag in $models.Keys) {
    if (Test-Path (Join-Path $here "known_$tag.tsv")) { Write-Host "known_$tag.tsv exists, skipping"; continue }
    Step "Fact check: $tag"
    $srvLog = Join-Path $here "server_$tag.log"
    $p = Start-Process -FilePath $server -PassThru -WindowStyle Hidden `
        -ArgumentList @('-m', $models[$tag].path, '-ngl', '999', '-c', '8192', '-np', '4', '--host', '127.0.0.1', '--port', "$port") `
        -RedirectStandardError $srvLog -RedirectStandardOutput "$srvLog.out"
    try {
        $deadline = (Get-Date).AddMinutes(5); $up = $false
        while ((Get-Date) -lt $deadline) {
            Start-Sleep 3
            if ($p.HasExited) { Fail "llama-server exited early; see $srvLog" }
            try { $r = Invoke-WebRequest "http://127.0.0.1:$port/health" -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { $up = $true; break } } catch {}
        }
        if (-not $up) { Fail "llama-server did not come up in 5 minutes; see $srvLog" }
        Py (Join-Path $here 'known_check.py') $tag $port
    } finally {
        if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }
    }
}

# ---- 3. subject keys: residual stream after every layer, last subject token
New-Item -ItemType Directory -Force (Join-Path $here 'acts') | Out-Null
foreach ($tag in $models.Keys) {
    $prefix = Join-Path $here "acts\$tag"
    if (Test-Path "${prefix}_last.npy") { Write-Host "acts\${tag}_last.npy exists, skipping"; continue }
    Step "Extracting activations: $tag"
    $texts = Join-Path $here 'texts_extract.txt'
    cmd /c "$extract -m $($models[$tag].path) -i $texts -o $prefix -f16 -c 2048 2>&1"
    if ($LASTEXITCODE -ne 0) { Fail "probe-extract failed for $tag" }
}

# ---- 4. analysis, both directions
Step 'Analysis'
if (-not $pyNp) { Fail "Steps 1-3 are done. Analysis needs numpy: run  py -3.13 -m venv C:\Claude\claude_lab\.venv  then  C:\Claude\claude_lab\.venv\Scripts\python.exe -m pip install numpy  and re-run this script (it skips finished steps)." }
RunPy $pyNp (Join-Path $here 'analyze.py') llama qwen
RunPy $pyNp (Join-Path $here 'analyze.py') qwen llama

Step 'Done. Results are in .\results\ (llama_to_qwen.md and qwen_to_llama.md).'
Stop-Transcript | Out-Null
