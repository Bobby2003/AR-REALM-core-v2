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
echo   Oasis - LIVE single-frame Gaussian splat (real-time)
echo   camera -> point cloud -> gaussians -> render (ESC to quit)
echo ============================================================
if exist "%VCVARS%" call "%VCVARS%" >nul 2>&1
set "PYTHONUTF8=1"
set "TORCH_CUDA_ARCH_LIST=8.9"
"%PY%" tree\Oasis\gs\single_frame_splat.py
pause
endlocal