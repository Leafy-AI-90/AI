param(
 [Parameter(Mandatory=$true)][string]$Image,
 [Parameter(Mandatory=$true)][string]$Output,
 [ValidateSet('A','B')][string]$Model,
 [ValidateSet('raw','filtered','protected','bridge','edges','recover','full','suppress','joint','free')][string]$Mode,
 [ValidateSet(128,512)][int]$Grid=512,
 [ValidateSet('native','screen')][string]$Decode='native'
)
$ErrorActionPreference='Stop'
$project=Split-Path (Split-Path (Split-Path $PSScriptRoot))
$py=Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base=Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$base;$base\.deps"
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$paramsList=@($Image,$Output,'--grid',$Grid,'--decode',$Decode)
if ($Model -or $Mode) {
 if (!$Model -or !$Mode) { throw 'Explicit runs require both -Model and -Mode' }
 $paramsList+=@('--model',$Model,'--mode',$Mode)
}
& $py (Join-Path $PSScriptRoot 'live.py') @paramsList
if ($LASTEXITCODE -ne 0) { throw 'Prediction failed' }
