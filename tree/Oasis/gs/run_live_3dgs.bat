@echo off
setlocal
cd /d "%~dp0..\..\.."
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
set "SCAN=temp\research_data\live_scan"
set "GS=temp\research_data\gs_live"
set "OUT=temp\research_data\gs_live_out"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause
  exit /b 1
)
echo ============================================================
echo   LIVE -^> OFFLINE pipeline
echo   1) realtime gaussian splat (ESC to stop, auto-save scan)
echo   2) convert to COLMAP data  3) deep-supervised 3DGS training  4) renders
echo ============================================================
if exist "%VCVARS%" call "%VCVARS%" >nul 2>&1
set "PYTHONUTF8=1"
set "TORCH_CUDA_ARCH_LIST=8.9"
echo [1/4] realtime scan ^(ESC to stop^) ...
"%PY%" tree\Oasis\gs\live_splat.py --save-scan %SCAN%
if errorlevel 1 ( echo realtime scan failed & pause & exit /b 1 )
echo [2/4] convert ...
"%PY%" tree\Oasis\gs\convert_colmap.py --dataset %SCAN% --traj %SCAN%\traj.json --out %GS%
if errorlevel 1 ( echo convert failed & pause & exit /b 1 )
"%PY%" tree\Oasis\gs\make_init_points.py --dataset %SCAN% --traj %SCAN%\traj.json --out %GS%\sparse\0\points3D.ply --voxel 0.01 --max-points 600000
echo [3/4] 3DGS training (depth-supervised, 8000 iters) ...
"%PY%" tree\Oasis\gs\train_gs.py --data %GS% --iters 8000 --depth 0.03 --normal 0.05 --out %OUT%
echo [4/4] done. renders: %OUT%\renders
start "" "%OUT%\renders"
pause
endlocal