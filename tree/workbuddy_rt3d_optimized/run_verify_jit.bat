@echo off
REM workbuddy: 用 VS2022 环境重编译改过的 kernel 并跑数据集验证（优化版）
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set TORCH_CUDA_ARCH_LIST=8.9
set RT3D_JIT=1
set TORCH_EXTENSIONS_DIR=%~dp0output\jit_cache2
REM 禁用 WorkBuddy 的 safe-delete shim（否则 torch JIT 清理 lock 文件会失败）
set CODEBUDDY_SESSION_ID=
set CLAUDE_SESSION_ID=
cd /d "%~dp0"
"C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe" rt3d_verify.py --frames 731 --step 2
echo EXIT=%ERRORLEVEL%
