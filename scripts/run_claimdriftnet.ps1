param(
    [ValidateSet('pilot','prepare','fit','test','coverage','export','all')]
    [string]$Stage = 'prepare',
    [string]$Run = 'claimdriftnet-v1',
    [int]$ExtractionBatchSize = 8
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$python = Join-Path $repo '.venv-baselines/Scripts/python.exe'
if (!(Test-Path -LiteralPath $python)) { throw 'Create .venv-baselines and install requirements-claimdriftnet.txt first.' }
Push-Location $repo
try {
    $env:PYTHONPATH = Join-Path $repo 'src'
    function Run-Python([string[]]$Arguments) {
        & $python @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Python stage failed (exit $LASTEXITCODE): $Arguments" }
    }
    if ($Stage -eq 'pilot') {
        Run-Python @('-u','-m','rumor_tracer.extract.claims','pilot','--batch-size',"$ExtractionBatchSize")
    }
    if ($Stage -in @('prepare','all')) {
        Run-Python @('-u','-m','rumor_tracer.extract.claims','all','--batch-size',"$ExtractionBatchSize")
        Run-Python @('-u','-m','rumor_tracer.align.claims')
        Run-Python @('-u','scripts/audit_claim_inputs.py','--run',$Run)
    }
    if ($Stage -in @('fit','all')) {
        Run-Python @('-u','-m','rumor_tracer.models.claim_experiment','fit','--run',$Run)
    }
    if ($Stage -in @('test','all')) {
        Run-Python @('-u','-m','rumor_tracer.models.claim_experiment','test','--run',$Run)
    }
    if ($Stage -in @('coverage','all')) {
        Run-Python @('-u','-m','rumor_tracer.eval.coverage','--run',$Run)
    }
    if ($Stage -in @('export','all')) {
        Run-Python @('scripts/export_claimdriftnet_results.py','--run',$Run)
    }
} finally { Pop-Location }
