param([string]$Run = 'fixed-split-v1', [switch]$FitOnly)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot
$pythonPath = Join-Path $repoRoot '.venv-baselines/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Create .venv-baselines and install requirements-baselines.txt first.' }
$env:PYTHONPATH = Join-Path $repoRoot 'src'
$logDir = Join-Path $repoRoot "runs/$Run/logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
# Sequential processes release GPU and CPU memory between model families.
foreach ($model in @('tfidf_message_lr','deberta_ft','sbert_message_lr','sbert_cosine','nli_zeroshot','alignscore')) {
    & $pythonPath -u -m rumor_tracer.models.fixed_split fit --run $Run --only-model $model | Tee-Object -FilePath (Join-Path $logDir "fit-$model.log")
    if ($LASTEXITCODE -ne 0) { throw "Fit failed for $model; no test evaluation started." }
}
if (-not $FitOnly) {
    foreach ($model in @('tfidf_message_lr','deberta_ft','sbert_message_lr','sbert_cosine','nli_zeroshot','alignscore')) {
        & $pythonPath -u -m rumor_tracer.models.fixed_split test --run $Run --only-model $model | Tee-Object -FilePath (Join-Path $logDir "test-$model.log")
        if ($LASTEXITCODE -ne 0) { throw "Test evaluation failed for $model; completed results are preserved." }
    }
}
