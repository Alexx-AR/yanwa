# One-time setup for Yanwa (Windows).
# Run from the project folder with:
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

# 1. Check prerequisites -------------------------------------------------------
Step "Checking Python and Node"
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) { $PythonCmd = "py"; $PythonArgs = @("-3.12") } else { $PythonCmd = "python"; $PythonArgs = @() }
& $PythonCmd @PythonArgs --version
node --version
npm --version

# 2. Download MediaMTX (streaming server) ---------------------------------------
$MtxDir = Join-Path $Root "tools\mediamtx"
if (Test-Path (Join-Path $MtxDir "mediamtx.exe")) {
    Step "MediaMTX already downloaded"
} else {
    Step "Downloading the latest MediaMTX for Windows"
    New-Item -ItemType Directory -Force -Path $MtxDir | Out-Null
    $release = Invoke-RestMethod "https://api.github.com/repos/bluenviron/mediamtx/releases/latest" -Headers @{ "User-Agent" = "world-out-loud" }
    $asset = $release.assets | Where-Object { $_.name -like "*windows_amd64.zip" } | Select-Object -First 1
    if (-not $asset) { throw "Could not find a Windows build of MediaMTX in the latest release." }
    $zip = Join-Path $MtxDir "mediamtx.zip"
    Invoke-WebRequest $asset.browser_download_url -OutFile $zip
    Expand-Archive $zip -DestinationPath $MtxDir -Force
    Remove-Item $zip
    Write-Host "MediaMTX $($release.tag_name) installed in tools\mediamtx"
}

# 2b. Face detector model (YuNet, ~350 KB) - used to blur faces before storing ---
$ModelsDir = Join-Path $Root "tools\models"
$Yunet = Join-Path $ModelsDir "face_detection_yunet_2023mar.onnx"
if (-not (Test-Path $Yunet)) {
    Step "Downloading the YuNet face detector"
    New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null
    try {
        Invoke-WebRequest "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile $Yunet
    } catch {
        Write-Host "Could not download YuNet; the server will fall back to the Haar face detector." -ForegroundColor Yellow
    }
}

# 2c. Database image (PostgreSQL + pgvector) -------------------------------------
Step "Pulling the database image (needs Docker Desktop running)"
docker compose -f (Join-Path $Root "docker-compose.yml") pull
if ($LASTEXITCODE -ne 0) { Write-Host "Docker isn't running - start Docker Desktop and run setup again." -ForegroundColor Yellow }

# 3. Python virtual environment for the AI server -------------------------------
Step "Creating the Python environment (server\.venv) and installing packages"
$Venv = Join-Path $Root "server\.venv"
if (-not (Test-Path $Venv)) { & $PythonCmd @PythonArgs -m venv $Venv }
$VenvPy = Join-Path $Venv "Scripts\python.exe"
& $VenvPy -m pip install --upgrade pip
& $VenvPy -m pip install -r (Join-Path $Root "server\requirements.txt")

Step "Installing the AI models' packages (PyTorch CUDA, YOLO-World, CLIP, EasyOCR) - about 3 GB, be patient"
& $VenvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
& $VenvPy -m pip install -r (Join-Path $Root "server\requirements-ai.txt")
& $VenvPy -m pip install easyocr --no-deps
& $VenvPy -m pip install "git+https://github.com/ultralytics/CLIP.git"
$Cuda = & $VenvPy -c "import torch; print('GPU OK: ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO-GPU')"
if ($Cuda -like "GPU OK*") { Write-Host "  $Cuda" -ForegroundColor Green }
else { Write-Host "  WARNING: PyTorch cannot see the NVIDIA GPU - models will run on CPU (slow). Update the NVIDIA driver, then re-run this script." -ForegroundColor Yellow }

# 4. Web app packages -----------------------------------------------------------
Step "Installing web app packages (web\node_modules)"
Push-Location (Join-Path $Root "web")
npm install
Pop-Location

# 5. Settings file --------------------------------------------------------------
if (-not (Test-Path (Join-Path $Root ".env"))) {
    Copy-Item (Join-Path $Root ".env.example") (Join-Path $Root ".env")
    Step "Created .env from .env.example (add your keys there later)"
}

Step "Setup complete. Next: run scripts\firewall.ps1 as Administrator (once), then scripts\start-all.ps1"

Step "Frame describer: Qwen3.5-0.8B through Ollama (~1 GB)"
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    ollama pull qwen3.5:0.8b
} else {
    Write-Host "  Ollama not found - install it from https://ollama.com (descriptions fall back to Florence-2 until then)." -ForegroundColor Yellow
}
