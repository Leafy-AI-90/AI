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
    & $p -u common.py B C D E legacy
    if ($LASTEXITCODE -ne 0) { throw 'Checkpoint map verification failed' }
    & $p -u evaluate.py A B C D E legacy E_de
    if ($LASTEXITCODE -ne 0) { throw 'Paired scoring failed' }
    & $p -u merge.py --force
    if ($LASTEXITCODE -ne 0) { throw 'Selection or independent checks failed' }
    & $p -u external.py
    if ($LASTEXITCODE -ne 0) { throw 'External check failed' }
    & $p -u finalize.py
    if ($LASTEXITCODE -ne 0) { throw 'Final cross-check failed' }
} finally {
    Pop-Location
}
