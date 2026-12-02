# Compares the description models (Qwen3.5-0.8B through Ollama vs Florence-2-base) on your newest frames.
# Ollama must be running (taskbar tray). Add "all" to also time Qwen3.5 through Python (slow on Windows).
# Close window "2 - AI server" first so the GPU is free, then run from the project folder:
#   powershell -ExecutionPolicy Bypass -File .\scripts\benchmark-describers.ps1
# Optional: number of frames, e.g.  ...\benchmark-describers.ps1 40

$Root = Split-Path -Parent $PSScriptRoot
Push-Location (Join-Path $Root "server")
.\.venv\Scripts\python.exe -m app.bench_describers @args
Pop-Location
