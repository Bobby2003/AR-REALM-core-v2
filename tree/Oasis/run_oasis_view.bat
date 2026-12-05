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
echo  Oasis VIEWER (roam, textured dual-track)
echo  Loads output/fast.ply + output/persist.ply (vertex colors)
echo  Mouse: left=rotate, wheel=zoom, shift+left=pan. Close to exit.
echo ============================================================
"%PY%" renderer.py
echo.
echo finished (exit code %ERRORLEVEL%)
pause
