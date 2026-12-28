# Run inside greens. Use a new Name to retrain or use -Replay for saved decoders.
param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')]
    [string]$Name = 'bok_v1',
    [switch]$Replay,
    [string]$Python = "$PSScriptRoot/.venv/Scripts/python.exe"
)
$ErrorActionPreference = 'Stop'
function Invoke-GreensPython {
    & $Python -B @args
    if ($LASTEXITCODE -ne 0) { throw "Failed command $($args -join ' ')" }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $run = "runs/$Name"
    $out = if ($Name -eq "bok_v1") { "reports" } else { "reports/$Name" }
    if (!$Replay -and (Test-Path -LiteralPath $run)) { throw "Run exists. Supply a fresh -Name or use -Replay." }
    Invoke-GreensPython src/acquire.py
    Invoke-GreensPython audit/verify.py
    Invoke-GreensPython src/test_protocol.py
    if (!$Replay) {
        Invoke-GreensPython src/train.py --out $run
    }
    Invoke-GreensPython audit/verify.py --training "$run/split.csv"
    Invoke-GreensPython src/evaluate.py --run $run --out $out
    Invoke-GreensPython src/verify_report.py $out
    Invoke-GreensPython src/scorecard.py $out
    Write-Output "Verified $out/Validation.html"
}
finally {
    Pop-Location
}
