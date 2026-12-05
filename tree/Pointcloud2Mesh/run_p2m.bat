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
set "CENTER_TEXTURE_ENABLE=0"
echo ============================================================
echo  Pointcloud2Mesh - live model building (step 2)
echo  Camera + depth cleanup + multi-scale ICP + TSDF fusion
echo  Close the window to stop and export the white mesh.
echo  Make sure OrbbecViewer is closed (camera must be free).
echo ============================================================
"%PY%" main.py --mode vis
echo.
echo finished (exit code %ERRORLEVEL%)
pause
