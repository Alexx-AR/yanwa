# Starts the three parts of the system, each in its own window:
#   1. MediaMTX   - receives the phone's live video (WebRTC) and re-serves it (RTSP / WebRTC / HLS)
#   2. AI server  - Python, reads frames from MediaMTX and reports live status
#   3. Web app    - phone page + dashboard (HTTPS, needed by Safari for camera access)
#
# Run from the project folder with:
#   powershell -ExecutionPolicy Bypass -File .\scripts\start-all.ps1

$Root = Split-Path -Parent $PSScriptRoot

$mtx = Join-Path $Root "tools\mediamtx\mediamtx.exe"
if (-not (Test-Path $mtx)) { Write-Host "MediaMTX not found. Run scripts\setup.ps1 first." -ForegroundColor Red; exit 1 }

# 0. Database (Docker). Frames are only stored while it runs; streaming works without it.
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker Desktop is not running - start it first (the database runs in Docker)." -ForegroundColor Yellow
    Write-Host "Continuing without the database: live view works, frames won't be stored." -ForegroundColor Yellow
} else {
    docker compose -f (Join-Path $Root "docker-compose.yml") up -d
}

Start-Process powershell -WorkingDirectory (Join-Path $Root "tools\mediamtx") `
    -ArgumentList "-NoExit", "-Command", "`$host.UI.RawUI.WindowTitle='1 - MediaMTX'; .\mediamtx.exe"

Start-Process powershell -WorkingDirectory (Join-Path $Root "server") `
    -ArgumentList "-NoExit", "-Command", "`$host.UI.RawUI.WindowTitle='2 - AI server'; .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

Start-Process powershell -WorkingDirectory (Join-Path $Root "web") `
    -ArgumentList "-NoExit", "-Command", "`$host.UI.RawUI.WindowTitle='3 - Web app'; npm run dev"

# Show the addresses to open
$ips = Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" -and $_.InterfaceAlias -notlike "vEthernet*" } |
    Select-Object InterfaceAlias, IPAddress

Write-Host "`nAll three windows are starting. Give them ~10 seconds." -ForegroundColor Cyan
Write-Host "`nOn the LAPTOP open:   https://localhost:5173/dashboard"
Write-Host "On the iPHONE open one of these (use the Wi-Fi one that matches the hotspot):"
foreach ($ip in $ips) { Write-Host ("   https://{0}:5173/phone    ({1})" -f $ip.IPAddress, $ip.InterfaceAlias) -ForegroundColor Green }
Write-Host "`nBoth browsers will warn about the certificate the first time: choose 'Advanced' / 'Show details' -> continue / visit this website."
