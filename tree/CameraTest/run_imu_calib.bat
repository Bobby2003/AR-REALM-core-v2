@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
echo ============================================================
echo   IMU axis calibration (needs ~18 seconds)
echo   follow prompts: still -^> look up -^> look down -^> turn left -^> turn right
echo ============================================================
set "PYTHONUTF8=1"
"%PY%" imu_calib.py
pause
endlocal