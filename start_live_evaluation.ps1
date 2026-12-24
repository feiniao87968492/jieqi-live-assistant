$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
python -m live_evaluation @args
exit $LASTEXITCODE
