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
  foreach ($stage in @('control21.py','test21.py','launch21.py','trace21.py')){
    & $p -u $stage
    if ($LASTEXITCODE -ne 0) {throw "Stage failed $stage"}
  }
} finally {Pop-Location}
