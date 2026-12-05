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
echo  Depth-mesh "weaving" prototype (CPU)
echo  Row/column line linking + multi-frame incremental stitching
echo  Close the window to export mesh.
echo  Make sure OrbbecViewer is closed (camera must be free).
echo ============================================================
"%PY%" depthmesh_main.py --mode vis
echo.
echo finished (exit code %ERRORLEVEL%)
pause
