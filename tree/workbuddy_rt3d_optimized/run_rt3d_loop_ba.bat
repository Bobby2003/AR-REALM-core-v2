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
echo   RT3D scan + loop closure + BA  (one-click)
echo   1) scan: camera move slowly around the room (ESC/Ctrl+C to stop)
echo   2) auto: FPFH loop closure -^> BA pose graph -^> re-fuse -^> export STL/PLY
echo ============================================================
"%PY%" rt3d_scan_loopa.py
echo.
echo output: output\scan_loopba_*\mesh_ba.stl / mesh_ba.ply / render_ba.png
start "" "%~dp0output"
pause
endlocal