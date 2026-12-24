$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..')
try { python -X utf8 -m live_evaluation.local_services }
finally { Pop-Location }
