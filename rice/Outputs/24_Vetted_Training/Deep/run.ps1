param(
    [ValidateSet("fit","score","predict")][string]$Action="score",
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
if($Action -eq 'fit'){
    if(Test-Path "$PSScriptRoot/locked.json"){throw 'Use a fresh sibling directory with just scripts to reproduce training.'}
    foreach($script in 'prepare.py','extract.py','fit_head.py'){
        & $py -u "$PSScriptRoot/$script"
        if ($LASTEXITCODE -ne 0){throw "Failed $script"}
    }
} elseif($Action -eq 'score'){
    & $py -u "$PSScriptRoot/score.py"
} else {
    if(!$Photo -or !$Mask){throw 'Specify Photo and a fresh Mask png path.'}
    & $py "$PSScriptRoot/predict_deep.py" $Photo $Mask --grid $Grid
}
if ($LASTEXITCODE -ne 0){throw "Failed $Action"}
