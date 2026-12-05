@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================
rem  AR-REALM-core-v2 : one-click odometry viewer
rem
rem  This file is intentionally ASCII-only. cmd.exe parses .bat
rem  line by line using the console code page; CJK comment lines
rem  can be mis-decoded and split into stray commands
rem  ("Maximum setlocal recursion level reached" / "is not
rem  recognized as an internal or external command").
rem  All Chinese user-facing text lives in odo_launcher.py.
rem
rem  usage:
rem    this bat              capture 60s, then analyze and open
rem    this bat 30           capture 30s
rem    this bat last         analyze newest odo csv only
rem    this bat check        environment self-check only
rem    this bat help         show help
rem ============================================================

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "DEFAULT_PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
set "LAUNCHER=%ROOT%\ALL\Pointcloud2mesh\tools\odo_launcher.py"

if not exist "%LAUNCHER%" goto :no_launcher

set "PY="
if exist "%DEFAULT_PY%" set "PY=%DEFAULT_PY%"

if not defined PY for /f "delims=" %%i in ('where python 2^>nul') do if not defined PY set "PY=%%i"
if not defined PY for /f "delims=" %%i in ('where python3 2^>nul') do if not defined PY set "PY=%%i"
if not defined PY goto :no_python

"%PY%" "%LAUNCHER%" %*
set "RC=%ERRORLEVEL%"
endlocal & exit /b %RC%

:no_python
echo.
echo [x] Python interpreter not found.
echo     Expected: %DEFAULT_PY%
echo     Fix: create the conda env graduation-cu124-o3d,
echo          or add python.exe to PATH.
echo.
pause
endlocal & exit /b 1

:no_launcher
echo.
echo [x] Launcher script not found.
echo     Expected: %LAUNCHER%
echo     Make sure this bat sits in the AR-REALM-core-v2 root,
echo     next to the ALL folder.
echo.
pause
endlocal & exit /b 1
