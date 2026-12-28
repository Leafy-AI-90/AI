$ErrorActionPreference = 'Stop'
$project = Split-Path (Split-Path (Split-Path $PSScriptRoot))
$p = Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base = Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$base;$base\.deps;$project\Outputs\06_Code;$project\Outputs\09_Reviewed\Code"
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
Push-Location $PSScriptRoot
try {
  & $p -u replay20.py
  if ($LASTEXITCODE -ne 0) {throw 'Control replay failed'}
  & $p -u evaluate20.py held score
  if ($LASTEXITCODE -ne 0) {throw 'Evaluation failed'}
  & $p -u route20.py d972bad124248a0ab45e24f4af066a12b99f0513e0ee91ede0e5ea5f737f3fdd
  if ($LASTEXITCODE -ne 0) {throw 'Optional scene routing evaluation failed'}
  & $p -u route_report.py
  if ($LASTEXITCODE -ne 0) {throw 'Optional scene routing report failed'}
  & $p -u report20.py
  if ($LASTEXITCODE -ne 0) {throw 'Report failed'}
} finally {Pop-Location}
