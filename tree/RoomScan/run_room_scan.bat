@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause
  exit /b 1
)
echo ============================================================
echo   RoomScan - realtime room scan (white mesh) -> STL/OBJ/PLY
echo   ESC to stop and export. Close OrbbecViewer first.
echo ============================================================
set "PYTHONUTF8=1"
"%PY%" room_scan.py
echo.
echo exports: tree\RoomScan\output\<timestamp>\room.obj / room.stl / room.ply
start "" "%~dp0output"
pause
endlocal