@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] python not found: %PY%
  pause & exit /b 1
)
set "PYTHONUTF8=1"
echo ============================================================
echo   PANORAMA PHOTO STITCH (images -^> panorama)
echo   Put images into .\input\  (jpg/png), then run this bat.
echo ============================================================
echo.
"%PY%" panorama_stitch.py --dir input
echo.
echo done. output: output\panorama_*\panorama.jpg
start "" "output"
pause
endlocal