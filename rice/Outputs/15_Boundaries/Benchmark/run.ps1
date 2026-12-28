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
    & $p -u cache15.py
    if ($LASTEXITCODE -ne 0) {throw 'cache15.py failed'}
    & $p -u launch.py masks screening
    if ($LASTEXITCODE -ne 0) {throw 'launch.py masks screening failed'}
    & $p -u release15.py
    if ($LASTEXITCODE -ne 0) {throw 'release15.py failed'}
    & $p -u review15.py
    if ($LASTEXITCODE -ne 0) {throw 'review15.py failed'}
    & $p -u report15.py
    if ($LASTEXITCODE -ne 0) {throw 'report15.py failed'}
} finally { Pop-Location }
