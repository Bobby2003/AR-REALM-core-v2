@echo off
setlocal
set PKG=%~dp0..
set PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe
echo ============================================================
echo  VO threshold retest - 60s capture + auto analysis
echo  IMPORTANT: as soon as capture starts, MOVE THE CAMERA.
echo  Walk forward/back, turn left/right, tilt up/down.
echo  Standing still produces a useless 100 pct result.
echo ============================================================
timeout /t 5 /nobreak >nul
"%PY%" "%PKG%\tools\capture_odo.py" --seconds 60 --tag retest
echo.
echo ---- running analysis ----
"%PY%" -c "import glob,os,subprocess;d=os.path.join(r'%PKG%','log');fs=sorted(glob.glob(os.path.join(d,'odo_*_retest.csv')),key=os.path.getmtime);print('CSV:',fs[-1]);subprocess.call([r'%PY%',os.path.join(r'%PKG%','tools','analyze_odo_log.py'),fs[-1]])"
echo.
pause
