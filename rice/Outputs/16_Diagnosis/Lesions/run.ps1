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
    & $p -u diagnose.py
    if ($LASTEXITCODE -ne 0) {throw 'Mask audit failed'}
    if (!(Test-Path '../Augmentation/Benchmark/AddOnly/targets.csv')) {throw 'Run Augmentation/Benchmark/run.ps1 first'}
    & $p -u review.py
    if ($LASTEXITCODE -ne 0) {throw 'Review failed'}
    & $p report.py
    if ($LASTEXITCODE -ne 0) {throw 'Report failed'}
} finally { Pop-Location }
