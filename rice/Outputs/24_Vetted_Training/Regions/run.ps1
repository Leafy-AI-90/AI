param([ValidateSet('fit','compare','export')][string]$Task='export',[string]$Image,[string]$Output)
$ErrorActionPreference='Stop'
$project=Split-Path (Split-Path (Split-Path $PSScriptRoot))
$python=Join-Path $project "PostTraining\.venv\Scripts\python.exe"
$base=Join-Path $project "RicePilot\Training"
$env:PYTHONPATH="$base;$base\.deps;$project\Outputs\06_Code;$project\Outputs\09_Reviewed\Code;$PSScriptRoot"
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
if ($Task -eq 'export') {
    if (!$Image -or !$Output) {throw 'Supply -Image and -Output.'}
    & $python -B -P -u "$PSScriptRoot\regions.py" $Image $Output
} else {
    & $python -B -P -u "$PSScriptRoot\$Task.py"
}
if ($LASTEXITCODE) {throw "Failed $Task"}

