@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] conda python not found: %PY%
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
echo ============================================================
echo  RealtimePointcloud - point cloud playback from dataset
echo  Close the window to exit. No camera needed.
echo ============================================================
"%PY%" main.py --mode vis --source dataset --dataset "..\..\temp\research_data\dataset_20261116_195550" --seconds 60 --realtime
echo.
echo finished (exit code %ERRORLEVEL%)
pause

