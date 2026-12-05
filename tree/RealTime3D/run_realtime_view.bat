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
echo   RT3D REALTIME VIEW (camera -^> live 3D reconstruction)
echo   A window will open and show the live mesh being built.
echo   Move camera slowly around the room. ESC / Ctrl+C to stop.
echo ============================================================
echo.
"%PY%" rt3d_scan_loopa.py
echo.
echo done. check output\scan_loopba_*
pause
endlocal