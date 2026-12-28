param(
 [Parameter(Mandatory=$true)][string]$Image,
 [Parameter(Mandatory=$true)][string]$Output,
 [ValidateSet('best','guard_control','update','clean','context','average','verified','guard','old_filter')][string]$Variant='best',
 [ValidateSet(128,512)][int]$Grid=512
)
$ErrorActionPreference='Stop'
$project=Split-Path (Split-Path (Split-Path $PSScriptRoot))
$py=Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base=Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$base;$base\.deps"
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
& $py (Join-Path $PSScriptRoot 'infer.py') $Variant $Image $Output $Grid
if ($LASTEXITCODE -ne 0) {throw 'Prediction failed'}
