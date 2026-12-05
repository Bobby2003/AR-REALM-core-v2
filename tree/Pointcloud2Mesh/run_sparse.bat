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
echo  Sparse TSDF + Incremental Marching Cubes (CPU)
echo  Pure numpy blocks (no CUDA). Close window to export mesh.
echo  Make sure OrbbecViewer is closed (camera must be free).
echo ============================================================
"%PY%" sparse_main.py --mode vis
echo.
echo finished (exit code %ERRORLEVEL%)
pause
