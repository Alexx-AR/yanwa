# Compares OCR engines on your stored frames: EasyOCR (used by Yanwa), PaddleOCR and Tesseract (if installed).
# Close window "2 - AI server" first so the GPU is free, then run from the project folder:
#   powershell -ExecutionPolicy Bypass -File .\scripts\benchmark-ocr.ps1
# Optional: number of frames, e.g.  ...\benchmark-ocr.ps1 40

$Root = Split-Path -Parent $PSScriptRoot
Push-Location (Join-Path $Root "server")
.\.venv\Scripts\python.exe -m app.bench_ocr @args
Pop-Location
