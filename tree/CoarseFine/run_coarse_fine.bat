@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause & exit /b 1
)
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
  call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)
set "PYTHONUTF8=1"
set "TORCH_CUDA_ARCH_LIST=8.9"
echo ============================================================
echo   CoarseFine: scan -^> coarse geometry -^> cloud refine
echo   1) scan slowly around the room (ESC/Ctrl+C to stop)
echo   2) auto: loop closure + BA -^> coarse primitives -^> cloud 1cm refine
echo ============================================================
"%PY%" run_coarse_fine.py
echo.
start "" "output"
pause
endlocal