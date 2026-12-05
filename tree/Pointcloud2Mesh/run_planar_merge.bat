@echo off
setlocal
cd /d "%~dp0"
set "PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"
if not exist "%PY%" (
  echo [ERROR] conda python not found: %PY%
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "OUT=output\depthmesh_planar.obj"
set "VIEWS=output\planar_views"

echo ============================================================
echo  Weave-mesh planar merge (offline, 15s scan)
echo  1) scan 15s with camera, build quad mesh
echo  2) merge co-planar quads into big polygons (hybrid)
echo  3) export OBJ (polygons + quads)
echo  4) render preview images to %VIEWS%
echo  Close OrbbecViewer first (camera must be free).
echo ============================================================
echo.

"%PY%" depthmesh_main.py --mode headless --seconds 15 --stride 4 --out "%OUT%"
if errorlevel 1 (
  echo [ERROR] merge/export failed
  pause
  exit /b 1
)

echo.
echo Rendering preview images...
if not exist "%VIEWS%" mkdir "%VIEWS%"
"%PY%" render_obj_preview.py "%OUT%" "%VIEWS%" >nul 2>nul
if exist "%VIEWS%" (
  echo Preview images: %CD%\%VIEWS%
  explorer "%CD%\%VIEWS%"
) else (
  echo [WARN] render script not found, open OBJ manually: %CD%\%OUT%
  explorer "%CD%"
)
echo.
echo done. OBJ file: %CD%\%OUT%
pause
