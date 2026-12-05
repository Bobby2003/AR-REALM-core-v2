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
echo  POINT CLOUD + BALL PRESS (flatten small bumps)
echo  ball radius 40mm. Close the window to exit.
echo ============================================================
"%PY%" pointcloud_ball.py --ball-mm 40
echo.
echo finished (exit code %ERRORLEVEL%)
pause