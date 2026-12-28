param(
    [ValidateSet("score","live","predict")][string]$Action="score",
    [string]$Photo,[string]$Mask,
    [ValidateSet(128,512)][int]$Grid=512
)
$ErrorActionPreference='Stop'
$Project=(Resolve-Path "$PSScriptRoot/../../..").Path
$py="$Project/PostTraining/.venv/Scripts/python.exe"
$base="$Project/RicePilot/Training"
$env:PYTHONPATH="$base;$base/.deps;$Project/Outputs/09_Reviewed/Code"
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
if($Action -eq 'predict'){
    if(!$Photo -or !$Mask){throw 'Specify Photo and a fresh Mask png path.'}
    & $py "$PSScriptRoot/consensus.py" $Photo $Mask --grid $Grid
} else {
    & $py -u "$PSScriptRoot/$Action.py"
}
if ($LASTEXITCODE -ne 0){throw "Failed $Action"}
