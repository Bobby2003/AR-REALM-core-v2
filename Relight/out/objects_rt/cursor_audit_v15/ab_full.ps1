# Controlled full-length (1362 frame) objects off/on benchmark.
#
# Runs the lead's protocol (live_scan.py replay + check_stream.cjs bench-*)
# in ABBA order for -Rounds rounds, waits for the machine to be idle before
# every run, records power plan / GPU state, keeps each run's metrics and
# stream.jsonl under -Out, and prints a median/spread table at the end.
#
# check_stream.cjs always writes into out/objects_rt/bench-{off,on}; each run
# is copied out of there immediately, so those two folders only hold the last
# run afterwards.
#
# A run only starts once GPU utilisation is at or below -IdleGpu percent
# (the Cursor app alone holds about 20-23%); games or other GPU apps left open
# keep it waiting and would skew results.
#
# Usage (from Relight, serve.py already listening on 8791):
#   powershell -File ..\temp\cursor_debug\ab_full.ps1 -Rounds 3
#   powershell -File ..\temp\cursor_debug\ab_full.ps1 -DryRun
param(
  [int]$Rounds = 3,
  [string]$Out = '..\temp\cursor_debug\ab_full',
  [int]$IdleGpu = 30,
  [int]$CoolSeconds = 20,
  [switch]$DryRun
)
# Windows PowerShell 5.1 turns any native stderr line into an error record, so
# 'Stop' would abort on Chrome's or Python's harmless warnings. Exit codes are
# checked explicitly instead.
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe'
if (-not (Test-Path 'live_scan.py')) { throw 'Run from the Relight directory' }

function Busy {
  Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match 'python|node' -and $_.CommandLine -match 'live_scan|check_stream|audit_run|bench_run|modes_run'
  }
}
function GpuState {
  (nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits) -join ''
}
function WaitIdle {
  while ($true) {
    $b = Busy
    $util = [int]((GpuState).Split(',')[0])
    if (-not $b -and $util -le $IdleGpu) { return }
    Write-Host "waiting: $(@($b).Count) heavy processes, GPU $util%"
    Start-Sleep 15
  }
}

try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 'http://127.0.0.1:8791/stream.html' | Out-Null }
catch { throw 'serve.py is not answering on 127.0.0.1:8791' }

$order = @()
for ($r = 1; $r -le $Rounds; $r++) { $order += if ($r % 2) { 'off', 'on' } else { 'on', 'off' } }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$root = Join-Path $Out $stamp
$scheme = (powercfg /getactivescheme) -join ' '
Write-Host "order: $($order -join ' ')  power: $scheme"
if ($DryRun) { Write-Host "dry run: would write to $root"; exit }
New-Item -ItemType Directory -Force $root | Out-Null

$saved = @{}
foreach ($v in 'LS_STREAM', 'LS_OBJECTS', 'LS_REPLAY_SLEEP', 'LS_GRID', 'LS_GORIGIN') { $saved[$v] = [Environment]::GetEnvironmentVariable($v) }
$env:LS_STREAM = '1'; $env:LS_REPLAY_SLEEP = '.03333333'; $env:LS_GRID = '384,160,448'; $env:LS_GORIGIN = '-6,-2.5,-7'
$rows = @()
try {
  for ($i = 0; $i -lt $order.Count; $i++) {
    $mode = $order[$i]; $key = "bench-$mode"
    WaitIdle
    Start-Sleep $CoolSeconds
    if ($mode -eq 'on') { $env:LS_OBJECTS = '1' } else { Remove-Item Env:LS_OBJECTS -ErrorAction SilentlyContinue }
    $before = GpuState
    $run = Join-Path $root ('{0:00}-{1}' -f ($i + 1), $mode)
    New-Item -ItemType Directory -Force $run | Out-Null
    $scan = Start-Process $py -ArgumentList 'live_scan.py', '--out', "out/objects_rt/$key", '--replay', '../temp/tum/fr1_room_52full.npz', '--seconds', '600' `
      -PassThru -NoNewWindow -RedirectStandardOutput "$run\scan.log" -RedirectStandardError "$run\scan.err"
    # Without touching Handle, ExitCode reads as null once the process ends.
    $null = $scan.Handle
    $browser = Start-Process node -ArgumentList 'check_stream.cjs', $key -PassThru -NoNewWindow -Wait `
      -RedirectStandardOutput "$run\browser.log" -RedirectStandardError "$run\browser.err"
    $scan.WaitForExit()
    $after = GpuState
    if ($browser.ExitCode -ne 0 -or $scan.ExitCode -ne 0) {
      throw "run $($i + 1) ($mode) failed: browser $($browser.ExitCode), scan $($scan.ExitCode); see $run"
    }
    Copy-Item "out/objects_rt/$key/metrics.json", "out/objects_rt/$key/times.json", "out/objects_rt/$key/stream.jsonl" $run
    $m = Get-Content "$run\metrics.json" -Raw | ConvertFrom-Json
    $split = & $py ..\temp\cursor_debug\stream_split.py "out/objects_rt/$key" 2>$null | Out-String
    $pyMs = if ($split -match 'python ms/packet\s+p50\s+([\d.]+)') { [double]$Matches[1] } else { [double]::NaN }
    $row = [pscustomobject]@{ run = $i + 1; mode = $mode; fps = [math]::Round($m.fps, 2); p50 = [math]::Round($m.p50, 1);
      p95 = [math]::Round($m.p95, 1); python_p50 = $pyMs; frames = $m.frames; gpu_before = $before; gpu_after = $after }
    $row | ConvertTo-Json | Set-Content "$run\row.json"
    $rows += $row
    $row | Format-Table -AutoSize | Out-String | Write-Host
  }
}
finally {
  # live_scan.py spawns multiprocessing workers that outlive a plain kill.
  if ($scan -and -not $scan.HasExited) { taskkill /PID $scan.Id /T /F | Out-Null }
  foreach ($v in $saved.Keys) { [Environment]::SetEnvironmentVariable($v, $saved[$v]) }
}

$rows | ConvertTo-Json | Set-Content "$root\runs.json"
$summary = foreach ($mode in 'off', 'on') {
  $r = $rows | Where-Object mode -eq $mode
  $f = @($r.fps | Sort-Object); $l = @($r.p50 | Sort-Object); $p = @($r.python_p50 | Sort-Object)
  [pscustomobject]@{ mode = $mode; runs = $f.Count; fps_median = $f[[int][math]::Floor($f.Count / 2)]; fps_min = $f[0]; fps_max = $f[-1];
    p50_median = $l[[int][math]::Floor($l.Count / 2)]; python_p50_median = $p[[int][math]::Floor($p.Count / 2)] }
}
$summary | ConvertTo-Json | Set-Content "$root\summary.json"
$summary | Format-Table -AutoSize
"power: $scheme" | Set-Content "$root\power.txt"
