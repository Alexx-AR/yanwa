# Opens the ports the iPhone needs to reach the laptop. Run ONCE, as Administrator:
#   Right-click PowerShell -> "Run as administrator", go to the project folder, then:
#   powershell -ExecutionPolicy Bypass -File .\scripts\firewall.ps1
#
# 5173/TCP : web app (phone page + dashboard, HTTPS)
# 8189/UDP : WebRTC media from the phone to MediaMTX
# 8189/TCP : WebRTC fallback if UDP is blocked

$rules = @(
    @{ Name = "World Out Loud - Web app (5173/TCP)";    Protocol = "TCP"; Port = 5173 },
    @{ Name = "World Out Loud - WebRTC media (8189/UDP)"; Protocol = "UDP"; Port = 8189 },
    @{ Name = "World Out Loud - WebRTC TCP (8189/TCP)";  Protocol = "TCP"; Port = 8189 }
)

foreach ($r in $rules) {
    if (Get-NetFirewallRule -DisplayName $r.Name -ErrorAction SilentlyContinue) {
        Write-Host "Already exists: $($r.Name)"
    } else {
        New-NetFirewallRule -DisplayName $r.Name -Direction Inbound -Action Allow `
            -Protocol $r.Protocol -LocalPort $r.Port -Profile Any | Out-Null
        Write-Host "Added: $($r.Name)" -ForegroundColor Green
    }
}
Write-Host "`nFirewall ready."
