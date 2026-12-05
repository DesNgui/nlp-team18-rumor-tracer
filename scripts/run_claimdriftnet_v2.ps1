param([ValidateSet('all','fit','test','report')][string]$Stage = 'all')
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot
$pythonPath = Join-Path $repoRoot '.venv-baselines/Scripts/python.exe'
$env:PYTHONPATH = Join-Path $repoRoot 'src'
if ($Stage -in @('all','fit')) {
    & $pythonPath -u -m rumor_tracer.models.align_claims_v2 fit
    if ($LASTEXITCODE -ne 0) { throw 'Development run failed.' }
}
if ($Stage -in @('all','test')) {
    & $pythonPath -u -m rumor_tracer.models.align_claims_v2 test
    if ($LASTEXITCODE -ne 0) { throw 'Test run failed.' }
}
if ($Stage -in @('all','report')) {
    & $pythonPath scripts/export_claimdriftnet_v2.py
    if ($LASTEXITCODE -ne 0) { throw 'Report export failed.' }
}
