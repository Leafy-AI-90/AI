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
    & $p -u map17.py
    if ($LASTEXITCODE -ne 0) {throw 'map17.py failed'}
    & $p -u anchors.py
    if ($LASTEXITCODE -ne 0) {throw 'anchors.py failed'}
    & $p -u score17.py benchmark screen
    if ($LASTEXITCODE -ne 0) {throw 'score17.py benchmark screen failed'}
    & $p -u numbers17.py complete
    if ($LASTEXITCODE -ne 0) {throw 'numbers17.py complete failed'}
    & $p -u score17.py external
    if ($LASTEXITCODE -ne 0) {throw 'score17.py external failed'}
    & $p -u external_2x2.py
    if ($LASTEXITCODE -ne 0) {throw 'External comparison failed'}
    & $p -u epoch12.py
    if ($LASTEXITCODE -ne 0) {throw 'epoch12.py failed'}
    & $p -u epoch12.py compare
    if ($LASTEXITCODE -ne 0) {throw 'epoch12.py compare failed'}
    & $p -u audit17.py
    if ($LASTEXITCODE -ne 0) {throw 'Audit failed'}
    & $p -u audit17.py confirm
    if ($LASTEXITCODE -ne 0) {throw 'Audit cross-check failed'}
    & $p -u review17.py
    if ($LASTEXITCODE -ne 0) {throw 'review17.py failed'}
    & $p -u report17.py
    if ($LASTEXITCODE -ne 0) {throw 'report17.py failed'}
} finally { Pop-Location }
