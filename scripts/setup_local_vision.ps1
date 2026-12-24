param([string]$RuntimeRoot = '', [switch]$SkipInstall)
$ErrorActionPreference = 'Stop'
$setupArgs = @('-X', 'utf8', "$PSScriptRoot\setup_local_vision.py")
if ($RuntimeRoot) { $setupArgs += @('--runtime-root', $RuntimeRoot) }
if ($SkipInstall) { $setupArgs += '--skip-install' }
python @setupArgs
exit $LASTEXITCODE
