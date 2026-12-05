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
echo  RealtimePointcloud - LIVE point cloud (camera)
echo  Close the window to exit.
echo  Make sure OrbbecViewer is closed (camera must be free).
echo ============================================================
"%PY%" main.py --mode vis --source camera --seconds 3600
echo.
echo finished (exit code %ERRORLEVEL%)
pause
