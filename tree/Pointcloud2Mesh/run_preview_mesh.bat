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
echo  Depth-mesh LIVE PREVIEW (single frame, no stitching)
echo  Row/column line linking -> triangle mesh, refreshed each frame.
echo  Close the window to exit.
echo  Make sure OrbbecViewer is closed (camera must be free).
echo ============================================================
"%PY%" preview_frame_mesh.py
echo.
echo finished (exit code %ERRORLEVEL%)
pause
