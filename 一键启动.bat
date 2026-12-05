@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================
rem  AR-REALM-core-v2  一键启动（Gemini 336L 完整重建管线）
rem  用法：双击 = 完整流程；或在本目录执行
rem        一键启动.bat full      完整流程（渲染窗口 + 相机轨迹 + 四阶段）
rem        一键启动.bat norender  无渲染窗口（只看日志与落盘产物）
rem        一键启动.bat gpu       强制 tensor ICP（历史有 0xC000001D 崩溃，仅对照用）
rem        一键启动.bat check     只做环境自检，不启动
rem        一键启动.bat paths     只汇报最新产物路径
rem        一键启动.bat help      查看全部选项
rem ============================================================

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "ALLDIR=%ROOT%\ALL"
set "LOGDIR=%ALLDIR%\Pointcloud2mesh\log"
set "DEFAULT_PY=C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe"

set "MODE=%~1"
if "%MODE%"=="" set "MODE=full"

title AR-REALM-core-v2 一键重建

if /i "%MODE%"=="help" goto :usage
if /i "%MODE%"=="-h" goto :usage
if /i "%MODE%"=="/?" goto :usage

echo ============================================================
echo  AR-REALM-core-v2  一键重建
echo  根目录: %ROOT%
echo  模式  : %MODE%
echo ============================================================
echo.

rem ---------------- 1. 目录自检 ----------------
if not exist "%ALLDIR%\Center_pipeline.py" goto :err_layout
if not exist "%ALLDIR%\run_gemini336l_full.py" goto :err_layout
if not exist "%ALLDIR%\Pointcloud2mesh\pipeline_api.py" goto :err_layout
echo [1/5] 目录结构检查通过

rem ---------------- 2. Python 解释器与版本 ----------------
set "PY="
if exist "%DEFAULT_PY%" set "PY=%DEFAULT_PY%"
if not defined PY (
    for /f "delims=" %%i in ('where python 2^>nul') do if not defined PY set "PY=%%i"
)
if not defined PY (
    for /f "delims=" %%i in ('where python3 2^>nul') do if not defined PY set "PY=%%i"
)
if not defined PY goto :err_nopy

"%PY%" -c "import sys;raise SystemExit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul
if errorlevel 1 goto :err_pyver
echo [2/5] 解释器:
echo       %PY%
"%PY%" --version

rem ---------------- 3. 依赖探测 ----------------
"%PY%" -c "import numpy,open3d" >nul 2>nul
if errorlevel 1 goto :err_depopen3d
"%PY%" -c "import pyorbbecsdk" >nul 2>nul
if errorlevel 1 (
    echo [3/5] 警告: 当前解释器缺 pyorbbecsdk，Gemini 336L 采集会失败
    echo       如改用其他相机后端可忽略，否则请切回 graduation-cu124-o3d 环境
) else (
    echo [3/5] 依赖检查通过 numpy / open3d / pyorbbecsdk
)

rem ---------------- 4. 相机占用检测 ----------------
tasklist /fi "imagename eq OrbbecViewer.exe" 2>nul | find /i "OrbbecViewer.exe" >nul
if not errorlevel 1 (
    echo [4/5] 警告: OrbbecViewer 正在运行，会独占相机
    echo       请先关闭它，否则采集会报打开设备失败
    echo.
    choice /c YN /n /m "已关闭 OrbbecViewer 后按 Y 继续，按 N 退出: "
    if errorlevel 2 goto :cancelled
) else (
    echo [4/5] 相机未被 OrbbecViewer 占用
)

rem ---------------- 5. 参数装配 ----------------
if /i "%MODE%"=="check" (
    echo [5/5] 模式: 环境自检，不启动管线
    echo.
    echo 全部前置检查通过，可正常启动。
    pause
    exit /b 0
)

if /i "%MODE%"=="paths" (
    echo [5/5] 模式: 只汇报最新产物，不启动管线
    echo.
    call :print_latest "%ALLDIR%\Material\outputs" "*.glb" "最新模型 GLB"
    call :print_latest "%ALLDIR%\Pointcloud2mesh\model" "white_latest.*" "最新白模 PLY/OBJ"
    call :print_latest "%ALLDIR%\MeshFix\outputs_realtime" "*.ply" "最新精修网格 PLY"
    call :print_latest "%LOGDIR%" "*camera_trail*.csv" "最新相机轨迹 CSV"
    echo.
    pause
    exit /b 0
)

if /i "%MODE%"=="norender" (
    set "CENTER_RENDER=0"
    echo [5/5] 模式: 无渲染窗口
) else if /i "%MODE%"=="gpu" (
    set "CENTER_TRACKING_BACKEND=gpu_icp"
    set "CENTER_RENDER=1"
    echo [5/5] 模式: tensor ICP 对照（有崩溃史，异常退出属已知现象）
) else if /i "%MODE%"=="full" (
    set "CENTER_RENDER=1"
    echo [5/5] 模式: 完整流程（渲染窗口 + 相机轨迹 + 四阶段）
) else (
    echo [x] 未知模式: %MODE%
    goto :usage
)

rem 外部已显式设置的变量一律不覆盖
if not defined CENTER_CAMERA_BACKEND set "CENTER_CAMERA_BACKEND=gemini336l"
if not defined CENTER_TRACKING_BACKEND set "CENTER_TRACKING_BACKEND=cpu_rgbd"
if not defined PYTHONUTF8 set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

echo.
echo ------------------------------------------------------------
echo  即将启动。请确认:
echo   - 相机 USB3 线已接，且未被其他程序占用
echo   - 退出请直接关闭 Open3D 预览窗口，或在本窗口按 Ctrl+C
echo ------------------------------------------------------------
echo.

pushd "%ALLDIR%"
"%PY%" run_gemini336l_full.py
set "RC=%ERRORLEVEL%"
popd

echo.
echo ============================================================
echo  进程退出，退出码 %RC%
echo  日志目录: %LOGDIR%
call :print_latest "%ALLDIR%\Material\outputs" "*.glb" "最新模型 GLB"
call :print_latest "%ALLDIR%\Pointcloud2mesh\model" "white_latest.*" "最新白模 PLY/OBJ"
call :print_latest "%ALLDIR%\MeshFix\outputs_realtime" "*.ply" "最新精修网格 PLY"
call :print_latest "%LOGDIR%" "*camera_trail*.csv" "最新相机轨迹 CSV"
echo ============================================================
pause
exit /b %RC%

rem ================= 子过程 =================
:print_latest
setlocal
set "SCANDIR=%~1"
set "PATTERN=%~2"
set "LABEL=%~3"
if not exist "%SCANDIR%" (
    echo  %LABEL%: 目录不存在
    endlocal & exit /b 0
)
set "FOUND="
for /f "delims=" %%f in ('dir /b /s /a-d /o-d "%SCANDIR%\%PATTERN%" 2^>nul') do (
    if not defined FOUND set "FOUND=%%f"
)
if defined FOUND (
    echo  %LABEL%: %FOUND%
) else (
    echo  %LABEL%: 无
)
endlocal & exit /b 0

:usage
echo.
echo 用法:
echo   一键启动.bat            完整流程（默认，等同 full）
echo   一键启动.bat full       完整流程（渲染窗口 + 相机轨迹 + 四阶段）
echo   一键启动.bat norender   无渲染窗口
echo   一键启动.bat gpu        tensor ICP 对照（有 0xC000001D 崩溃史）
echo   一键启动.bat check      只做环境自检，不启动管线
echo   一键启动.bat paths      只汇报最新产物路径
echo   一键启动.bat help       显示本帮助
echo.
echo 可先自行 set 的环境变量（bat 不覆盖已有值）:
echo   CENTER_RENDER              1 开渲染 / 0 关渲染
echo   CENTER_CAMERA_BACKEND      默认 gemini336l
echo   CENTER_TRACKING_BACKEND    默认 cpu_rgbd，可设 gpu_icp
echo   CENTER_MESH_BASE_HEIGHT_M  模型底面高度，默认 1.65
echo   CENTER_WHITE_FORMAT        白模格式 ply(默认) / obj(旧行为)
echo   CENTER_WORKER_MAX_TRIANGLES     后处理网格面数上限，默认 60000
echo   CENTER_WORKER_MIN_INTERVAL_SEC  后处理最小间隔秒，默认 8
echo   CENTER_WORKER_COOLDOWN_SEC      每轮后处理冷却秒，默认 15
echo   CENTER_WORKER_BUDGET_SEC        单轮预算秒，超出只告警，默认 30
echo.
exit /b 0

:err_layout
echo [x] 目录结构不符：未在 %ALLDIR% 找到 Center_pipeline.py / run_gemini336l_full.py / Pointcloud2mesh\pipeline_api.py
echo     请把本 bat 放在 AR-REALM-core-v2 根目录（与 ALL 文件夹同级）。
goto :fail

:err_nopy
echo [x] 未找到可用 Python 解释器
echo     期望路径: %DEFAULT_PY%
echo     请创建 conda 环境 graduation-cu124-o3d（含 pyorbbecsdk 与 open3d），或把 python 加入 PATH。
goto :fail

:err_pyver
echo [x] Python 版本低于 3.10: %PY%
goto :fail

:err_depopen3d
echo [x] 当前解释器缺 numpy 或 open3d
echo     执行: "%PY%" -m pip install numpy open3d
goto :fail

:cancelled
echo 已取消，未启动管线。
pause
exit /b 1

:fail
echo.
pause
exit /b 1
