param(
 [ValidateSet('audit','benchmark','photo_screen','train','infer')][string]$Task='audit',
 [string]$Image,[string]$Output,[string]$Model='encoder'
)
$ErrorActionPreference='Stop'
$project=Split-Path (Split-Path $PSScriptRoot)
$py=Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base=Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$base;$base\.deps"
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$script=Join-Path $PSScriptRoot "$Task.py"
if ($Task -eq 'infer') {
 if (!$Image -or !$Output) {throw 'Specify -Image and a fresh -Output PNG path'}
 & $py $script $Image $Output --model $Model
} elseif ($Task -eq 'train') {
 & $py $script head_only encoder with_annotations all95
} else {
 & $py $script
}
if ($LASTEXITCODE -ne 0) {throw "Failed $Task"}
