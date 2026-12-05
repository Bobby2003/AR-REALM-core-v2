@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause
  exit /b 1
)
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
  call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)
set "PYTHONUTF8=1"
set "TORCH_CUDA_ARCH_LIST=8.9"
echo ============================================================
echo   RT3D live scan: camera -^> CUDA pose/TSDF/MC -^> STL/PLY export
echo   (ESC or Ctrl+C to stop and export)
echo ============================================================
"%PY%" rt3d_live.py
echo.
echo exports: output\live_*\mesh.stl / mesh.ply
start "" "%~dp0output"
pause
endlocal