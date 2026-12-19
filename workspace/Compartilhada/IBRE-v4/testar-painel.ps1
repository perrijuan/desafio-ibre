$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$env:BROWSER_DIR='D:\docker\ibre-local'
$env:PYTHONPATH=Join-Path $env:BROWSER_DIR 'py'
$env:PYTHONUTF8='1'
python selenium_local.py
if ($LASTEXITCODE -ne 0) {throw 'Falha na validação do painel.'}