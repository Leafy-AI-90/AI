param([Parameter(Mandatory=$true)][string]$Photo,[string]$Mask)
$ErrorActionPreference='Stop'
$root=Split-Path (Split-Path $PSScriptRoot)
$python=Join-Path $root 'PostTraining\.venv\Scripts\python.exe'
$previous=@($env:PYTHONPATH,$env:HF_HUB_OFFLINE,$env:OPENBLAS_NUM_THREADS,$env:OMP_NUM_THREADS)
try {
    $env:PYTHONPATH="$root\RicePilot\Training;$root\RicePilot\Training\.deps;$root\Outputs\06_Code;$root\Outputs\09_Reviewed\Code;$PSScriptRoot"
    $env:HF_HUB_OFFLINE='1'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='1'
    $params=@((Join-Path $PSScriptRoot 'candidate32.py'),$Photo)
    if ($Mask) { $params+=@('--mask',$Mask) }
    & $python -B @params
    if ($LASTEXITCODE) { throw 'Research prediction failed' }
} finally {
    $env:PYTHONPATH,$env:HF_HUB_OFFLINE,$env:OPENBLAS_NUM_THREADS,$env:OMP_NUM_THREADS=$previous
}
