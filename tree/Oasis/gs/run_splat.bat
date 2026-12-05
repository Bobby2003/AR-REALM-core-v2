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
echo   Oasis - 0-Training Gaussian Splat (5 frames)
echo   point cloud -> gaussians -> direct render (no training)
echo ============================================================
if exist "%VCVARS%" call "%VCVARS%" >nul 2>&1
set "PYTHONUTF8=1"
set "TORCH_CUDA_ARCH_LIST=8.9"
"%PY%" tree\Oasis\gs\zero_train_splat.py --out temp\research_data\splat_zero2
echo.
echo output: temp\research_data\splat_zero2
echo (renders: frame_XXX.jpg + interp_XXX.jpg)
start "" "temp\research_data\splat_zero2"
pause
endlocal