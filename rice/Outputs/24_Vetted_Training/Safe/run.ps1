param([ValidateSet("extract","train","evaluate")][string]$Task="evaluate")
$ErrorActionPreference='Stop'
$project=Split-Path (Split-Path (Split-Path $PSScriptRoot))
$python=Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base=Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$base;$base\.deps;$project\Outputs\06_Code;$project\Outputs\09_Reviewed\Code"
$env:PYTHONDONTWRITEBYTECODE="1"
$env:HF_HUB_OFFLINE="1"
$env:OPENBLAS_NUM_THREADS="1"
& $python -B -u (Join-Path $PSScriptRoot "$Task.py")
if ($LASTEXITCODE -ne 0) {throw "Failed $Task"}
