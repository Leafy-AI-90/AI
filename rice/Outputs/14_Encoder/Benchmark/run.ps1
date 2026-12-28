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
    & $p -u logic14.py
    if ($LASTEXITCODE -ne 0) { throw 'Synthetic rule checks failed' }
    & $p -u stream14.py A FT control FTplus controlplus
    if ($LASTEXITCODE -ne 0) { throw 'Model evaluation failed' }
    & $p -u equal14.py
    if ($LASTEXITCODE -ne 0) { throw 'Matched epoch scoring failed' }
    & $p -u release14.py
    if ($LASTEXITCODE -ne 0) { throw 'Cross-check failed' }
    & $p -u report14.py
    if ($LASTEXITCODE -ne 0) { throw 'Report validation failed' }
} finally {
    Pop-Location
}
