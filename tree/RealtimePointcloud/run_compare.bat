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
echo  RAW vs PROCESSED realtime compare
echo  left  = RAW point cloud (no processing)
echo  right = PROCESSED point cloud (template + lowpass + fast)
echo  Close the window to exit. Camera must be free.
echo ============================================================
"%PY%" compare_raw_vs_processed.py
echo.
echo finished (exit code %ERRORLEVEL%)
pause
