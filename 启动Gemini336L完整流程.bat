@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0ALL"

set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
    echo Missing conda python:
    echo %PY%
    echo Create env graduation-cu124-o3d with pyorbbecsdk and open3d.
    pause
    exit /b 1
)

echo Starting Gemini 336L full pipeline...
echo Point cloud, IMU seed, mesh repair, material model.
echo Use USB3. Close Orbbec Viewer before starting.
"%PY%" run_gemini336l_full.py
echo.
echo Process exited. code %ERRORLEVEL%
pause
