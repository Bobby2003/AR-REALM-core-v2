@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
echo ============================================================
echo   IMU RAW test (no VO)
echo   still: check which acc axis is ~ +/-9.8 (gravity)
echo   then: look up/down, turn left/right, roll left/right -> watch gyro axes
echo   ESC = quit
echo ============================================================
set "PYTHONUTF8=1"
"%PY%" imu_raw_test.py
pause
endlocal