@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
set "PYTHONUTF8=1"
echo ============================================================
echo   RT3D postprocess: latest live mesh -^> clean STL/PLY/OBJ
echo ============================================================
"%PY%" rt3d_postprocess.py --min-cluster 30
echo.
echo done. check latest output\live_* folder
pause
endlocal