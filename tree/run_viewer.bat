@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   STL BATCH VIEWER  -^> http://localhost:8123/viewer.html
echo   Close this window to stop the server.
echo ============================================================
start "" http://localhost:8123/viewer.html
"C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe" -m http.server 8123
pause
