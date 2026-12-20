@echo off
cd /d %~dp0
set PY=%USERPROFILE%\anaconda3\envs\graduation-cu124-o3d\python.exe
if not exist live mkdir live
start "Relight server" %PY% serve.py
timeout /t 1 >nul
start "" http://127.0.0.1:8791/live_viewer.html
%PY% live_scan.py --seconds 600
