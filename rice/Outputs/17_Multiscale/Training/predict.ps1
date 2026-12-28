param(
 [Parameter(Mandatory=$true)][string]$Image,
 [Parameter(Mandatory=$true)][string]$Output,
 [ValidateSet('auto','A_filtered','combined','M_raw','M_filtered','separate','detail','learned','fusion','margin','joint')][string]$Mode='auto',
 [ValidateSet(128,512)][int]$Grid=512
)
$ErrorActionPreference='Stop'
$project=Split-Path (Split-Path (Split-Path $PSScriptRoot))
$py=Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base=Join-Path $project 'RicePilot\Training'
$prior=@($env:PYTHONPATH,$env:HF_HUB_OFFLINE,$env:OPENBLAS_NUM_THREADS,$env:PYTHONDONTWRITEBYTECODE)
try {
 $env:PYTHONPATH="$base;$base\.deps"
 $env:HF_HUB_OFFLINE='1'
 $env:OPENBLAS_NUM_THREADS='1'
 $env:PYTHONDONTWRITEBYTECODE='1'
 & $py (Join-Path $PSScriptRoot 'run_image.py') $Image $Output --mode $Mode --grid $Grid
 if ($LASTEXITCODE -ne 0) { throw 'Prediction failed' }
}
finally {
 $env:PYTHONPATH,$env:HF_HUB_OFFLINE,$env:OPENBLAS_NUM_THREADS,$env:PYTHONDONTWRITEBYTECODE=$prior
}
