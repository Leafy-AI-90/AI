param(
 [Parameter(Mandatory=$true)][string]$Image,
 [Parameter(Mandatory=$true)][string]$Output,
 [Parameter(Mandatory=$true)][ValidateSet('combined','suppress','spatial')][string]$Mode,
 [ValidateSet(128,512)][int]$Grid=512,
 [ValidateSet('native','screen')][string]$Decode='native'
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
 & $py (Join-Path $PSScriptRoot 'candidate.py') $Image $Output --mode $Mode.ToLowerInvariant() --grid $Grid --decode $Decode.ToLowerInvariant()
 if ($LASTEXITCODE -ne 0) { throw 'Research prediction failed' }
}
finally {
 $env:PYTHONPATH,$env:HF_HUB_OFFLINE,$env:OPENBLAS_NUM_THREADS,$env:PYTHONDONTWRITEBYTECODE=$prior
}
