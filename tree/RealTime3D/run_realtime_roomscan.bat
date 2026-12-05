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
echo   RT3D REALTIME ROOMSCAN (workspace VBG 1cm, live window)
echo   Open3D window will open, live mesh grows as you scan.
echo   ESC to stop (auto export room.obj/stl/ply)
echo ============================================================
echo.
"%PY%" "%~dp0..\RoomScan\room_scan_imu.py" --voxel 0.01 --display-every 60
echo.
echo done. outputs in tree\RoomScan\output\ or scan_*
pause
endlocal