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
echo  RealtimePointcloud - FAST live point cloud
echo  (template only; lowpass/dynamic-template/hole-fill disabled)
echo  Close the window to exit. Camera must be free.
echo ============================================================
"%PY%" main.py --mode vis --source camera --seconds 3600 --lowpass-sigma 0 --no-dynamic-template --max-hole-px 0 --gf-radius 2
echo.
echo finished (exit code %ERRORLEVEL%)
pause
