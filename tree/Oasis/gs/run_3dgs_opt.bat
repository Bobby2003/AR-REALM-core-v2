@echo off
setlocal
cd /d "%~dp0..\..\.."
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause
  exit /b 1
)
echo ============================================================
echo   3DGS with POSE-GRAPH-OPTIMIZED poses
echo   1) convert COLMAP data (optimized traj)  2) train  3) render
echo ============================================================
if not exist "temp\research_data\traj_opt.json" (
  echo [ERROR] traj_opt.json not found. Run pose optimization first:
  echo         python tree\Oasis\oasis_app.py poseopt   (after a scan)
  pause
  exit /b 1
)
if exist "%VCVARS%" call "%VCVARS%" >nul 2>&1
set "PYTHONUTF8=1"
set "TORCH_CUDA_ARCH_LIST=8.9"
echo [1/3] convert COLMAP data ...
"%PY%" tree\Oasis\gs\convert_colmap.py --dataset temp\research_data\dataset_20261116_195550 --traj temp\research_data\traj_opt.json --points tree\Oasis\hq\oasis_hq_quality.ply --out temp\research_data\gs_opt
if errorlevel 1 ( echo convert failed & pause & exit /b 1 )
echo [2/3] training 3DGS (12000 iters, ~5-15 min) ...
"%PY%" tree\Oasis\gs\train_gs.py --data temp\research_data\gs_opt --iters 12000 --out temp\research_data\gs_opt_out
echo [3/3] output renders: temp\research_data\gs_opt_out\renders
start "" "temp\research_data\gs_opt_out\renders"
pause
endlocal