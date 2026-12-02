# 3.2 - checks the Azure voice, Azure Lebanese listening and Bedrock with the keys in .env.
# Prints only OK / FAIL and the reason - never the keys themselves.
# Run from the project folder:  powershell -ExecutionPolicy Bypass -File .\scripts\check-keys.ps1
$Root = Split-Path -Parent $PSScriptRoot
Set-Location (Join-Path $Root "server")
.\.venv\Scripts\python.exe -m app.check_keys
