param(
    [ValidateSet("train","score","predict")][string]$Task='predict',
    [string]$Image, [string]$Output, [ValidateSet(128,512)][int]$Grid=512
)
$ErrorActionPreference = "Stop"
$project = Split-Path (Split-Path (Split-Path $PSScriptRoot))
$python = Join-Path $project "PostTraining\.venv\Scripts\python.exe"
$base = Join-Path $project "RicePilot\Training"
$env:PYTHONPATH="$base;$base\.deps;$project\Outputs\06_Code;$project\Outputs\09_Reviewed\Code"
$env:PYTHONDONTWRITEBYTECODE="1"
$env:HF_HUB_OFFLINE="1"
$env:OPENBLAS_NUM_THREADS="1"
$script = Join-Path $PSScriptRoot "edge24.py"
if ($Task -eq "predict") {
    if (!$Image -or !$Output) {throw 'Supply -Image and -Output for prediction.'}
    & $python -u $script predict $Image $Output $Grid
} elseif ($Task -eq "train") {
    & $python -u (Join-Path $PSScriptRoot "train_edge.py")
    if ($LASTEXITCODE -ne 0) {throw "Failed $Task"}
    & $python -u $script calibrate
} else { & $python -u $script score }
if ($LASTEXITCODE -ne 0) {throw "Failed $Task"}
