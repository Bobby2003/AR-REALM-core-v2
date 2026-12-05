@echo off
setlocal
cd /d "%~dp0"
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
  call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
)
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause & exit /b 1
)
set "PYTHONUTF8=1"
echo ============================================================
echo   RT3D LIVE CAMERA - room scan (VBG 1cm, live Open3D window)
echo   - Open3D window opens, white mesh grows as you scan
echo   - Slow scan facing textured surfaces (floor tiles / cabinets / door)
echo   - Press ESC to stop, or wait 120s auto-stop
echo   - Auto export: room.obj / room.stl / room.ply / room_colored.ply
echo ============================================================
echo.
"%PY%" "%~dp0..\RoomScan\room_scan_imu.py" --seconds 120 --voxel 0.01 --display-every 30
echo.
echo === done, output folder: ===
dir /b /ad "%~dp0..\..\tree\RoomScan\output" 2>nul | findstr /i "scan_" 
echo (also check tree\RoomScan\output)
pause
endlocal