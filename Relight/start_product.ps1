param([switch]$Scan, [switch]$Offline, [switch]$Objects)
if ($Objects -and $Offline) { throw "Objects requires the RGB-D stream." }
if ($Scan -and $Offline) { throw "Choose either -Scan or -Offline." }
$ErrorActionPreference = "Stop"
$py = Join-Path $env:USERPROFILE "anaconda3\envs\graduation-cu124-o3d\python.exe"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$ports = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port
if ($ports -notcontains 8791) {
    Start-Process -FilePath $py -ArgumentList "serve.py" -WorkingDirectory $here -WindowStyle Hidden
}
if (-not $Offline) {
    $argsScan = if ($Objects) { "scan_or_replay.py --objects" } else { "scan_or_replay.py" }
    Start-Process -FilePath $py -ArgumentList $argsScan -WorkingDirectory $here -WindowStyle Hidden
    if ($Objects) { Write-Host "http://127.0.0.1:8791/objects_rt.html" }
    else { Write-Host "http://127.0.0.1:8791/stream.html?mode=remat" }
    Write-Host "Space: freeze | M: mode"
    return
}
if ($ports -notcontains 8792) {
    Start-Process -FilePath $py -ArgumentList "splat_server.py","--port","8792" -WorkingDirectory $here -WindowStyle Hidden
}
$deadline = (Get-Date).AddSeconds(45)
do {
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:8792/health" -TimeoutSec 5
        $viewer = Invoke-WebRequest -Uri "http://127.0.0.1:8791/live_viewer.html" -UseBasicParsing -TimeoutSec 3
        if ($health.ok -and $viewer.Content.Contains("room_walk.js")) { break }
    } catch {
        $failure = $_.Exception.Message
    }
    if ((Get-Date) -gt $deadline) { throw "Relight startup failed. $failure $($health.error)" }
    Start-Sleep -Milliseconds 500
} while ($true)
if (!$health.detail) { Write-Warning "Native 3DGS only. Check the training cache and renderer version." }
Write-Host "http://127.0.0.1:8791/live_viewer.html?mode=t"
Write-Host "Space: walk | F: fullscreen | H: controls | Home: reset"
