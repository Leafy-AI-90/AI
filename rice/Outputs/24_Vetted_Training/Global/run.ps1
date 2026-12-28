param([ValidateSet('prepare','fit_global','score','predict')][string]$Task, [string]$Image, [string]$Output, [ValidateSet(128,512)][int]$Grid=512)
$ErrorActionPreference = 'Stop'
$project = Split-Path (Split-Path (Split-Path $PSScriptRoot))
$python = Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base = Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$base;$base\.deps;$project\Outputs\06_Code;$project\Outputs\09_Reviewed\Code"
$env:PYTHONDONTWRITEBYTECODE="1"
$env:HF_HUB_OFFLINE="1"
$env:OPENBLAS_NUM_THREADS="1"
$extra=@()
$module=$Task
if ($Task -eq "predict") {$module="predict_global";$extra=@($Image,$Output,'--grid',$Grid)}
& $python -u (Join-Path $PSScriptRoot "$module.py") @extra
if ($LASTEXITCODE -ne 0) {throw "Failed $Task"}


