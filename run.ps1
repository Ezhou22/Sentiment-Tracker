# run.ps1 - pipeline runner for Windows
param(
    [Parameter(Position=0)]
    [string]$Stage = "help"
)

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = $PSScriptRoot

function Get-ProjectPython {
    $venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        return $venvPython
    }
    return "python"
}

function Check-Env {
    if (-not $env:SEC_USER_AGENT) {
        Write-Error "SEC_USER_AGENT not set. Run: `$env:SEC_USER_AGENT = 'Your Name your@email.com'"
        exit 1
    }
    Write-Host "Environment OK. SEC_USER_AGENT=$env:SEC_USER_AGENT"
}

function Run-PythonModule {
    param(
        [Parameter(Mandatory=$true)]
        [string]$Module
    )

    $python = Get-ProjectPython
    & $python -m $Module
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Python module '$Module' failed with exit code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
}

switch ($Stage) {
    "check"    { Check-Env }
    "universe" { Check-Env; Run-PythonModule "src.ingest.build_universe" }
    "ingest"   { Check-Env; Run-PythonModule "src.ingest.fetch_filings" }
    "parse"    { Run-PythonModule "src.parse.extract_sections" }
    "validate" { Run-PythonModule "src.parse.validator" }
    "features" { Run-PythonModule "src.features.compute_all" }
    "plots"    { Run-PythonModule "src.analysis.plots" }
    "help" {
        Write-Host "Earnings Sentiment Pipeline"
        Write-Host ""
        Write-Host "Usage: .\run.ps1 <stage>"
        Write-Host ""
        Write-Host "Stages:"
        Write-Host "  check     Verify SEC_USER_AGENT is set"
        Write-Host "  universe  Build company universe from SEC tickers"
        Write-Host "  ingest    Download 10-K filings"
        Write-Host "  parse     Extract Risk Factors / MD&A sections"
        Write-Host "  validate  Report on parse quality (read-only)"
        Write-Host "  features  Compute LM + readability + YoY change features"
        Write-Host "  plots     Render overview plots"
    }
    default {
        Write-Error "Unknown stage: $Stage. Run '.\run.ps1 help' for options."
        exit 1
    }
}
