@echo off
setlocal
pushd "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause
  exit /b 1
)
echo ============================================================
echo   Oasis - One-click launcher
echo   1) Realtime scan   2) Viewer   3) Refine   4) Render
echo   Close OrbbecViewer before scanning (camera must be free)
echo ============================================================
"%PY%" oasis_app.py
echo.
echo exited (code %ERRORLEVEL%)
pause
popd