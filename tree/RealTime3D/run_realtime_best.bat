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
echo   RT3D REALTIME (workspace pipeline, 29fps, textured preview)
echo   A window will open: live mesh + texture being built.
echo   Move camera slowly around the room. Close window / Ctrl+C to stop.
echo ============================================================
echo.
cd /d "%~dp0..\Oasis\hq"
"%PY%" bench_camera.py --seconds 300 --voxel 0.015 --mesh-interval 128 --tracking-div 4 --icp-stages "0.5,5;0.2,5" --tex-px 64 --tex-every 8 --out "%~dp0..\..\temp\research_data\bench_camera_live"
echo.
echo done. outputs: temp\research_data\bench_camera_live
pause
endlocal