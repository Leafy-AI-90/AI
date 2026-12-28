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
    & $p -u recheck.py
    if ($LASTEXITCODE -ne 0) { throw 'Paired scoring failed' }
    & $p -u stress.py
    if ($LASTEXITCODE -ne 0) { throw 'Image perturbation or scope check failed' }
    & $p -u tables.py bright_union_debris
    if ($LASTEXITCODE -ne 0) { throw 'Table validation failed' }
} finally {
    Pop-Location
}
