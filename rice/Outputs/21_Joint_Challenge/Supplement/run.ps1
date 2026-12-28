$ErrorActionPreference = 'Stop'
$project = Split-Path (Split-Path (Split-Path $PSScriptRoot))
$p = Join-Path $project 'PostTraining\.venv\Scripts\python.exe'
$base = Join-Path $project 'RicePilot\Training'
$env:PYTHONPATH="$base;$base\.deps;$project\Outputs\06_Code;$project\Outputs\09_Reviewed\Code"
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
Push-Location $PSScriptRoot
try {
  & $p -u persist21.py
  if ($LASTEXITCODE -ne 0) {throw 'Persistence failed'}
  & $p -u additional21.py 6e21fdbc27404e9f87746beb98ef85d4f82cb311a536a7db4e4f6c635a699359
  if ($LASTEXITCODE -ne 0) {throw 'Tile failed'}
  & $p -u additional21.py
  if ($LASTEXITCODE -ne 0) {throw 'Supplementary scoring failed'}
  & $p -u healthy21.py
  if ($LASTEXITCODE -ne 0) {throw 'Healthy gallery failed'}
  & $p -u ../Benchmark/verify_gallery.py
  if ($LASTEXITCODE -ne 0) {throw 'Review check failed'}
} finally {Pop-Location}
