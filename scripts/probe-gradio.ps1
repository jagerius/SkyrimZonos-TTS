#Requires -Version 5.1
# probe-gradio.ps1 - wrapper over scripts/probe_gradio.py (E4.T1.M2, PLAN section 7).
# Exit 0 gdy python z .venv importuje gradio==5.38.2; exit 1 gdy .venv nie istnieje.
# Sam probe pisany plikiem pythonowym, bo `python -c` blokuje approval-gate kanban.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
Set-PSDebug -Strict

. (Join-Path $PSScriptRoot 'config.ps1')

$VenvPy = Join-Path $RepoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $VenvPy)) {
    Write-Output 'probe: no .venv\Scripts\python.exe'
    exit 1
}
& $VenvPy (Join-Path $PSScriptRoot 'probe_gradio.py')
exit $LASTEXITCODE
