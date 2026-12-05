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
echo  RAW point cloud - NO processing at all
echo  (just depth pixels projected to 3D, depth-colored)
echo  Close the window to exit. Camera must be free.
echo ============================================================
"%PY%" visualize_raw.py
echo.
echo finished (exit code %ERRORLEVEL%)
pause
