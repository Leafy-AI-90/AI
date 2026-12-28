param([Parameter(Mandatory)][string]$Image, [Parameter(Mandatory)][string]$Output, [ValidateSet(128,512)][int]$Grid=512)
$ErrorActionPreference='Stop'
$project = Split-Path (Split-Path (Split-Path $PSScriptRoot))
$python = Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base = Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$PSScriptRoot;$base;$base\.deps;$project\Outputs\06_Code;$project\Outputs\09_Reviewed\Code"
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
# Supply the missing torch import without editing the frozen files.
$bootstrap="import sys, runpy, torch; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__',init_globals={'torch':torch})"
& $python -B -u -P -c $bootstrap (Join-Path $PSScriptRoot 'predict_global.py') $Image $Output --grid $Grid
if ($LASTEXITCODE -ne 0) {throw 'Inference failed'}

