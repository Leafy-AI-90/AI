param([Parameter(Mandatory)][ValidateSet('calibrate','score','verify','predict')][string]$Task, [string]$Image, [string]$Output, [ValidateSet(128,512)][int]$Grid=512)
$ErrorActionPreference='Stop'
$project=Split-Path (Split-Path (Split-Path $PSScriptRoot))
$python=Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base=Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$base;$base\.deps;$project\Outputs\06_Code;$project\Outputs\09_Reviewed\Code"
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$module=$Task
$extra=@()
if ($Task -in 'verify','predict') {
  $module='live'
  $extra=@($Task)
  if ($Task -eq 'predict') {
    if (-not $Image -or -not $Output) {throw 'Image and Output required'}
    $extra+=@($Image,$Output,'--grid',$Grid)
  }
}
& $python -B -u (Join-Path $PSScriptRoot "$module.py") @extra
if ($LASTEXITCODE -ne 0) {throw "Failed $Task"}
