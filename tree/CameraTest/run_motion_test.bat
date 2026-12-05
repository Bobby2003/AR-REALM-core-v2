@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause
  exit /b 1
)
echo ============================================================
echo   MotionTest: camera image + VO displacement + IMU accel
echo   move/rotate the camera to verify directions
echo   ESC = quit (CSV saved to output\motion_test.csv)
echo ============================================================
set "PYTHONUTF8=1"
"%PY%" motion_test.py
pause
endlocal