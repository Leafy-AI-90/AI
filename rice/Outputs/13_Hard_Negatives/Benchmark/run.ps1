param([switch]$Regional)
$ErrorActionPreference='Stop'
$outputs=Split-Path (Split-Path $PSScriptRoot)
$project=Split-Path $outputs
$p=Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base=Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$base;$base\.deps;$outputs\06_Code;$outputs\09_Reviewed\Code"
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='2'
Push-Location $PSScriptRoot
try {
    & $p -u cached.py
    if ($LASTEXITCODE -ne 0) { throw 'Frozen model cache verification failed' }
    & $p -u evaluate13.py A HN control verifier HN8 control8
    if ($LASTEXITCODE -ne 0) { throw 'Screen and mask scoring failed' }
    & $p -u release13.py
    if ($LASTEXITCODE -ne 0) { throw 'Development, selection or external check failed' }
    if ($Regional) {
        & $p -u regional13.py
        if ($LASTEXITCODE -ne 0) { throw 'Separate region-level scoring failed' }
    }
    & $p -u report13.py
    if ($LASTEXITCODE -ne 0) { throw 'Report cross-check failed' }
} finally {
    Pop-Location
}
