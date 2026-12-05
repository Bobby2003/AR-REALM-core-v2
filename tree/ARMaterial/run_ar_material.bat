@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause
  exit /b 1
)
echo ============================================================
echo   Oasis AR Material (augmented reality, no reconstruction)
echo   camera -> plane detect (wall/floor/ceiling) -> material replace
echo   keys 1-5 = switch material, ESC = quit
echo ============================================================
set "PYTHONUTF8=1"
"%PY%" ar_material.py
pause
endlocal