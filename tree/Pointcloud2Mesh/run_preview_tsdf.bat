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
echo  TSDF single-frame LIVE PREVIEW (no stitching)
echo  Per frame: depth+color -> single-frame TSDF (voxel 0.02)
echo  -> Marching Cubes mesh -> window refresh.
echo  Close the window to exit.
echo  Make sure OrbbecViewer is closed (camera must be free).
echo ============================================================
"%PY%" preview_frame_tsdf.py
echo.
echo finished (exit code %ERRORLEVEL%)
pause
