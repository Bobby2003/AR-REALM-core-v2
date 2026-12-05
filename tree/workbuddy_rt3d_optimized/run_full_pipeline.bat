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
echo   RT3D FULL PIPELINE (one-click)
echo   1) scan room (camera) -^> loop closure + BA
echo   2) semantic segmentation (floor/wall/furniture)
echo   3) TripoSR generate furniture -^> replace AABB
echo   4) mixed scene STL export
echo ============================================================
echo.
echo  [1/3] SCAN: move camera slowly around the room (ESC/Ctrl+C to stop)
echo.
"%PY%" rt3d_scan_loopa.py
echo.
echo  [2/3] SEMANTIC + [3/3] TripoSR REPLACE (auto)...
"%PY%" run_full_pipeline.py --skip-scan --max-objects 3
echo.
echo output: output\scan_loopba_*\semantic_replace\mixed_scene.stl
pause
endlocal