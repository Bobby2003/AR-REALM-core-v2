# AGENT_CONTEXT — 本工作区速览（写给 AI 代理）

> 生成时间：2026-11-15 21:20（UTC+8）
> 扫描范围：本目录全部 **约 1160 个文件 / 2.49 GB**；方法 = 全树静态阅读 + 运行日志/产物比对 + 与兄弟目录哈希对比。
> 用途：**给下一个接手的人/代理做 onboarding**。先读本文件，再读代码；路径均相对本工作区根目录。
> ⚠️ 工作区是"活的"：最后一次源码改动是 **2026-11-15 21:56**（`Center_pipeline.py` 等 7 个文件的 P0 质量/速度改造，见 [`P0_CHANGES.md`](P0_CHANGES.md)；之前 21:05–21:07 改过 `Pointcloud2mesh/pipeline_api.py` / `config.py` / `tracking/tracker.py` / `tracking/imu_odometry.py`），看到本文件时请先核对最新 mtime，别默认这里的结论仍然成立。

---

## 0. 30 秒速览

| 项 | 内容 |
|---|---|
| 项目 | **AR-REALM**（毕业设计）：实时 RGB-D 扫描 → 点云/TSDF 重建 → 白模精修 → 语义分区 + PBR 换材质 → 推给 Django + Three.js 的"AR 位面" Web 应用 |
| 主链路 | Gemini 336L 相机 → `Pointcloud2mesh`（tracking + TSDF）→ 白模 mesh → `MeshFix`（平面化精修）→ `Material`（分割 + 贴图）→ `Center_pipeline`（编排）→ Django `/api/center/*` → 浏览器 Three.js 沉浸页 |
| 技术栈 | Python 3.10 + Open3D 0.19（CUDA）+ pyorbbecsdk 2.1.3 + Django 4.2 + Channels + Three.js |
| 运行环境 | `C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe`（Python 3.10.20 / numpy 2.2.6 / open3d 0.19.0 CUDA / pyorbbecsdk 2.1.3 / torch 2.6.0+cu124，`cuda=True`） |
| 硬件 | Orbbec **Gemini 336L**（USB3，SN `CPCA963000SG`，FW 1.8.10；机内 IMU 200Hz）+ 可选串口 IMU（STM32，COM6，当前 Gemini 模式已关闭） |
| 版本控制 | **没有 git**。历史靠 7 个 `_backup_2026*` 目录 + `temp/tracker_backup_20261114/` 手工快照 |
| 当前状态 | 11/13–11/15 连续开发：机内 IMU 里程、相机轨迹、odo 诊断工具刚加入；**跟踪质量仍是主要问题**（最近一次真机运行 20:38，tracking 反复 lost，但 mesh/material 有产出）；**2026-11-15 21:56 已完成质量/速度 P0 改造**（PLY 白模、60k 抽稀、worker 冷却、预览网格 + known_version 短路，见 [`P0_CHANGES.md`](P0_CHANGES.md)） |
| 红线 | ① 不要拆散 `ALL/` 结构 ② 不要默认开 `gpu_icp`（本机 0xC000001D 崩溃）③ Django 必须 `runserver --noreload` ④ 根 `README.md`/`MIGRATION.md` 是 8 月快照，已过期 |

---

## 1. 这个项目到底是什么

一句话：**"把真实房间扫成 3D 场景，再在 Web 里以 AR/沉浸方式使用它"** 的全栈产品。

产品闭环：

```
真实房间 ──Gemini 336L──► 彩色+深度(1280x800, 硬/软对齐) + 机内IMU
   │
   ├─ tracking：IMU 帧间旋转作初值 → 视觉 ICP 给位姿（cpu_rgbd）──► 相机轨迹
   │
   ├─ mapping：Open3D VoxelBlockGrid (CUDA) TSDF 融合 ──► Marching Cubes 白模 mesh
   │                                                        │
   │                          ┌─────────────────────────────┘
   │                          ▼
   ├─ MeshFix：平面识别 + 平面精修 + 补洞/去噪（slim 路径）──► 干净白模 .obj
   │                          │
   │                          ▼
   ├─ Material：按法线/几何启发式切成 wall/floor/ceiling/doors/others
   │            ──► 每个 segment 换 PBR 材质 ──► scene.glb + segments/*.glb + targets.json
   │                          │
   ▼                          ▼
Center_pipeline.py（编排 + 版本 + 事件 + 恢复状态机）
   │  Python API                     │ Django HTTP API（同进程直调）
   ▼                                 ▼
test_center_api.py          ARproject（/realm/ 沉浸页、Three.js、MediaPipe 手势、WebSocket）
```

除了 AR 扫描主线，Django 侧还有一套**游戏化"位面"系统**：等级/战力/信用点、任务、成就、装备、市场、私人位面（`private_realm_json`）、房间模板与材质协议。扫描结果可作为 "Scan Ghost"（扫描幽灵）导入私人位面，也支持"现实覆盖"（Reality Override，现已被下线，仅剩 302 重定向）。

---

## 2. 谱系：这些"副本"分别是什么（重要）

| 目录（同级 `end\` 下） | 时间 | 是什么 |
|---|---|---|
| `Graduation-Project` | git 最后 commit **2026-05-10**；工作区有 11/13 的未提交改动 | **权威源仓库**（有 `.git`）。`xmjx_final/` 是 11/13 的 pointcloud 实验包（含 `orbbec_sdk.py`、`UnifiedDepthScanner.py`），有 5 个未提交改动 + 新增 `gemini336l_scanner.py` |
| `Graduation-Project\ALL` | 11/13 | ⚠️ 现在**只剩空目录骨架**（`ARproject/ Meshfix/ PCAC/ Pointcloud2mesh/` 均无文件）。MIGRATION 里"源 ALL"的说法已过时 |
| `AR-REALM-core-v2` | 8/25 | 干净抽取版（`MIGRATION.md` 自检通过），此后未动；**是 README/MIGRATION 描述的那个版本** |
| **`AR-REALM-core-v2 - 副本 - 副本` ← 本目录** | 内容 11/13–11/15 | **当前唯一活跃开发树**。相对 8/25 的 v2 多出约 110 个文件：`run_gemini336l_full.py`、3 个 bat、`Log/`、Gemini 采集、IMU 里程、相机轨迹、odo 工具、大量运行产物 |
| `AR-REALM-core` | 8/22 | 旧的有问题抽离（业务码被改写、掺入实验文件），已弃用。`MIGRATION.md` 记录了它的 7 大问题 |
| `AR-REALM-core-v2 - 豆包 / 马维斯 / workBuddy` | 8/25–8/26 | 各家 AI 工具生成的变体（含 `OPTIMIZATION_REPORT.md`、`open3d-gpu-vbg-tsdf.zip`、一堆 `test_*.py`），**未参与当前主线** |
| `temp/tracker_backup_20261114` | 11/14 12:52 | tracker 链路大改前的 10 文件手工快照（tracker 当时 959 行 → 现在 2008 行） |

结论：
1. **本目录不是"干净的 v2 拷贝"，而是 v2 之上继续开发的事实工作树**；根 `README.md` / `MIGRATION.md` 只描述 8 月状态。
2. 本目录里的 `Center_pipeline.py`、`Material/`、`run_gemini336l_full.py` 等**产品编排文件在 Graduation-Project 里不存在**（GP 只有 pointcloud 实验包）。所以：**产品栈唯一完整形态 = 本目录**。
3. 与 `GP\xmjx_final` 同源：30 个同名 py 中 11 个字节一致、19 个已不同，本目录另有 69 个新 py → 本目录是它的后代。

---

## 3. 目录地图

### 根目录

| 路径 | 大小 | 作用 | 状态 |
|---|---|---|---|
| `ALL/` | 2.49 GB / 约 1150 文件 | **运行时 import 根，勿拆散** | 活跃（文件数在变） |
| `temp/tracker_backup_20261114/` | 10 文件 | 旧 tracker 链路快照 | 归档 |
| `README.md` / `MIGRATION.md` | 8 KB | 8/25 抽取说明 | ⚠️ 过期（缺新文件/新功能） |
| `requirements.txt` | 434 B | **从 import 推断**，非官方 | ⚠️ 缺 pyorbbecsdk / matplotlib / fastapi 等 |
| `一键启动.bat` | 7.7 KB | 主入口：自检 + 启动 Gemini 完整流程（支持 full/norender/gpu/check/paths/help） | ★ 日常用 |
| `一键看里程.bat` | 2 KB | 里程诊断：采集 → 分析 → 出图（ASCII-only 薄壳，中文在 `odo_launcher.py`） | ★ 排查用 |
| `启动Gemini336L完整流程.bat` | 546 B | 无自检直启 `run_gemini336l_full.py` 的简易版 | 备用 |
| `.gitignore` | — | 忽略 `__pycache__`、日志、outputs、db | 无 git，仅参考 |

### `ALL/`（115 py / 约 2.06 万行 Pointcloud2mesh 源码）

| 路径 | 文件/大小 | 职责 | 关键入口 |
|---|---|---|---|
| `Center_pipeline.py` | 1677 行 / 66 KB | **总编排**：单例 Service、后台 Worker、版本库、恢复状态机、全部 Python API | `start_pipeline()` / `stop_pipeline()` / `get_service()` |
| `run_gemini336l_full.py` | 88 行 | Gemini 336L 一键入口（环境变量 setdefault → 调 Center） | `python run_gemini336l_full.py` |
| `openni_process_runtime.py` | 47 行 | OpenNI 进程级引用计数（解决 oniInitialize/Shutdown 二次调用堆损坏） | 被 `PCAC/orbbec_sdk.py` 调用 |
| `test_center_api.py` | 153 行 | 15 个接口存在性 + 13 个接口调用冒烟 | `cd ALL; python test_center_api.py` |
| `Center_API说明.md` | 88 行 | Python API + HTTP 说明 | 文档 |
| `Pointcloud2mesh/` | 650 文件 / 1.7 GB（源码 ~2.06 万行） | **重建核心**：采集/跟踪/TSDF/渲染/工具 | `pipeline_api.py` |
| `MeshFix/` | 225 文件 / 719 MB（产物 210 个） | 网格精修（产品主路径 = slim） | `mesh_refine_adapter_slim.py` |
| `Material/` | 98 文件 / 62.7 MB | 语义分割 + PBR 材质 + GLB 导出 | `material_engine_adapter.py` |
| `PCAC/` | 52 文件 / 10.8 MB | 相机后端（OpenNI ctypes + UnifiedDepthScanner）与 SDK DLL | `orbbec_sdk.py` |
| `ARproject/` | 107 文件 / 4.3 MB | Django 4.2 + Channels Web（"AR REALM"） | `manage.py` |
| `Log/OrbbecSDK.log.txt` | 713 KB | Orbbec SDK 日志（首行 11/13 21:46，尾行 **11/15 20:39**） | 排查相机 |
| `model/` | 空 | 占位（真正的 mesh 输出在 `Pointcloud2mesh/model/`） | — |

---

## 4. 架构与数据流

### 4.1 三进程/线程模型（关键，多次踩坑的地方）

```
┌─ 进程 A：`run_gemini336l_full.py`（或 Django 进程）───────────────┐
│                                                                    │
│  Center_pipeline.service (单例, RLock)                             │
│    ├─ RealtimeMappingPipeline (pipeline_api.py:323)                │
│    │    ├─ TrackingWorker 线程 → tracker.track() → 位姿             │
│    │    ├─ MappingWorker 线程 → mapper.update() → TSDF/VBG → mesh   │
│    │    └─ Renderer（Open3D 窗口，必须在主线程 run_once）           │
│    ├─ ModelProcessingWorker 线程（daemon，8s 间隔 + 15s 冷却）      │
│    │     → export_white_mesh → MeshFix 精修 → Material 分割 → 发布  │
│    └─ emit_event() → 订阅队列（asyncio 事件流）                     │
│                                                                    │
│  渲染开：主线程 while run_once()；渲染关：start_background()        │
└────────────────────────────────────────────────────────────────────┘
```

- **Django 与 Center 同进程**：`ARapp/center_bridge.py:13` 用 `Path(__file__).resolve().parents[2]` 回到 `ALL`，`sys.path` 后 `import Center_pipeline`。所以 Django 能直接读 Center 内存里的 mesh；代价是**必须 `--noreload`**，否则父/子进程抢相机。
- **Center 的 `ModelProcessingWorker`**：`_current_mesh_revision()` 读 `mapper.integrated_frames` 判断是否更新；**先过"顶点/面变化 ≥10%"门**，不满足直接跳过（不写白模、不跑 MeshFix/Material）；满足后导出白模（默认 **PLY**，`CENTER_WHITE_FORMAT=obj` 可回退）→ 抽稀到 **60k 面**（`CENTER_WORKER_MAX_TRIANGLES`）→ MeshFix（`save_files=False`，Center 统一写一份 PLY）→ Material 分割并发布；抽稀结果同时作为前端预览网格发布。跑完一轮有 **15s 冷却**（`CENTER_WORKER_COOLDOWN_SEC`），避免与 tracker/mapper 抢资源。
- **事件**：`Center.get_event_subscriber()` 提供 `__aiter__`，目前 Django 未使用（前端只轮询）。

### 4.2 跟踪/建图细链（`cpu_rgbd` 默认后端）

`TrackingWorker.run` → 取最新帧（`LatestFrameSlot`，只留最新）→ `Tracker.track:985` → `_track_impl:1387`：
validate → preprocess → 深度反投影点云+法线 → **机内 IMU 帧间旋转作 ICP 初值**（`_onboard_prior`）→ Open3D legacy `registration_icp`（point-to-plane，失败回退 point-to-point）→ fitness/rmse 门 → **可观测性门**（特征值比，扣法向平移）→ 信息量/score → **旋转裁决 + 陀螺桥接** → **IMU-VO 残差门** → **平移裁决**（旋转主导上限 / ZUPT 清零）→ `T_c_w = fused @ T_c_w` → 重力锁 → CPU 回环。

`MappingWorker.run` → `Mapper.update:802` → 回环修正 → tracking 失败/vo_degraded/imu_residual_skip 三个冻结出口 → preprocess → integrate 门 → **GapResolver**（单帧 >0.55m / >22.5° 进 PENDING_GAP，30 帧/3s 超时丢）→ VBG integrate → 纹理 tile → LocalMap → 脏块重放 → 每 5 个融合帧整网 Marching Cubes（`_publish_full_mesh`）。

- **CLF 不是跟踪后端**：是 Center 侧"连续丢帧"恢复状态机的阈值名（`_consecutive_lost_frames` / `_clf_*`）。
- 状态机：`normal → hard_paused_lost（默认 30 帧失败）→ recovering（resume）→ normal（连续 5 帧成功）` 或 `recovery_failed（resume 后再 200 帧失败）`。

### 4.3 坐标与放置（前端对齐用）

- 统一坐标系：**`reconstruction_world`**（米）。
- `Center.get_pose_latest()` 返回 `world_to_camera`、`camera_to_world`、可选 `imu_to_world`。
- `compute_metric_mesh_placement()`（`Center_pipeline.py:108`）：mesh 底面按 8% 分位对齐到 `CENTER_MESH_BASE_HEIGHT_M`（默认 1.65m，与前端 eyeHeight 一致）、XZ 居中、scale=1 → 前端把模型固定在 reconstruction_world，靠相机位姿移动虚拟相机（**不要让模型粘在相机前方**）。
- 另有"摆放标定"：`_capture_depth_placement_sample` / `_lock_placement_from_samples`（采集多帧深度样本锁定 placement）。

### 4.4 两个 IMU 不是一回事

| | 机内 Gemini IMU | 串口 IMU（STM32） |
|---|---|---|
| 数据 | accel + gyro 200Hz | 四元数帧（`0x7E 0x23` 包头 / `0x16` 类型） |
| 用途 | 只做 ICP **旋转初值**、陀螺桥接、ZUPT、重力方向；**不积分位移** | 首帧世界系初始化（`imu/world_initializer.py`） |
| 当前 | ✅ 使用（`config.imu.enable_world_init=False`） | ❌ Gemini 模式显式关闭（`Center_pipeline.py:782`，避免等 COM6 超时） |
| 代码 | `input/gemini336l_scanner.py`、`imu/onboard_relative.py` | `imu/serial_provider.py`、`PCAC/123.txt`（协议文档，放错目录） |

---

## 5. 怎么跑

### 5.1 一键启动（推荐）

```powershell
# 双击 = full；也可带模式参数
.\一键启动.bat              # 完整流程（渲染窗口 + 相机轨迹 + 四阶段）
.\一键启动.bat norender     # 无渲染窗口，只看日志与落盘产物
.\一键启动.bat check        # 只做环境自检
.\一键启动.bat paths        # 只汇报最新产物路径
.\一键启动.bat gpu          # 强制 tensor ICP（有 0xC000001D 崩溃史，仅对照）
.\一键启动.bat help
```

bat 内部流程：① 目录自检（`Center_pipeline.py` / `run_gemini336l_full.py` / `pipeline_api.py`）② 找 Python（默认 conda 环境，要求 ≥3.10）③ 依赖探测（numpy/open3d/pyorbbecsdk）④ OrbbecViewer 占用检测 ⑤ 装配环境变量并 `cd ALL && python run_gemini336l_full.py`。
**前置条件**：相机 USB3 已接、未被 OrbbecViewer 占用、关闭时直接关 Open3D 窗口或 Ctrl+C。

### 5.2 里程诊断（一键看里程）

```powershell
.\一键看里程.bat            # 采集 60s → 分析 → 自动打开报告图
.\一键看里程.bat 30         # 采集 30s
.\一键看里程.bat last       # 只分析最新 odo CSV
.\一键看里程.bat check      # 仅环境自检
```

内部：`ALL/Pointcloud2mesh/tools/odo_launcher.py` 5 步 → `capture_odo.py`（强制 `CENTER_RENDER=0`、`CENTER_ODO_LOG=1`，只落逐帧里程 CSV）→ `odo_report.py --open`（六联诊断图 + summary + events）。
⚠️ 已知：stop 时 Open3D CUDA 可能崩 `0xC0000409`，但 CSV 已逐帧写盘，不影响分析。

### 5.3 Django Web

```powershell
cd ALL\ARproject
C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe manage.py migrate
C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe manage.py seed_sprint2_progress
C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe manage.py runserver --noreload   # 接相机时必须 --noreload
```

- 需要 **本机 MySQL**（库 `arproject`，见 `settings.py:83-96`；当前工作区无 `db.sqlite3`）。
- 可选种子：`seed_realm_data`（完整基础数据）。
- 主页面：`/` 门户、`/realm/` AR 沉浸页、`/dashboard/`、`/settings/`、`/reality-override/`（已下线，302）。

### 5.4 冒烟测试

```powershell
cd ALL
python test_center_api.py --skip-start --no-pause    # 无相机也能跑接口存在性/查询
python test_center_api.py                            # 完整（会启相机、建图、再停）
```

批量 API 示例：`ALL/Pointcloud2mesh/examples/All_API_Test.py`（463 行）。

---

## 6. 环境变量总表

> 注意：`Pointcloud2mesh/config.py` 内部**零 `os.environ`**；所有 `CENTER_*` 都在 `Center_pipeline.py` / 脚本里读。

| 变量 | 默认 | 作用 | 生效位置 |
|---|---|---|---|
| `CENTER_RENDER` | `""`（必须 `"1"` 才开） | 渲染窗口开关 | `Center_pipeline.py:771` |
| `CENTER_CAMERA_BACKEND` | `""` → `openni`；脚本 setdefault `gemini336l` | 相机后端 | `:773`、`run_gemini336l_full.py:24` |
| `CENTER_TRACKING_BACKEND` | `cpu_rgbd` | `cpu_rgbd` / `gpu_icp` | `:802` |
| `CENTER_MESH_BASE_HEIGHT_M` | `1.65` | 模型底面放置高度（米） | `:74` |
| `CENTER_PAUSE_CLF_THRESHOLD` | `30` | 连续失败帧 → hard_paused_lost | `:339` |
| `CENTER_FAIL_AFTER_RESUME_CLF` | `200` | resume 后失败上限 → recovery_failed | `:340` |
| `CENTER_RECOVER_SUCCESS_FRAMES` | `5` | recovering 回到 normal 的成功帧数 | `:341` |
| `CENTER_ODO_LOG` | `1` | 里程 CSV 开关（`0/off/false` 关） | `tracking/odo_log.py:260` |
| `CENTER_ODO_LOG_PATH` / `_DIR` / `_TAG` | `""` / 包内 `log/` / `""` | 里程 CSV 路径/标签 | `odo_log.py:266-276` |
| `CENTER_PBR_MATERIAL_ROOT` | `""` | PBR 材质库根目录覆盖 | `Material/material_engine_adapter.py:13,55` |
| `ARREALM_IMU_DIAG` / `_INTERVAL` | `1` / `30` | 机内 IMU 诊断输出与间隔 | `input/gemini336l_scanner.py:143-150` |
| `ORBBEC_SDK_PATH` | — | ⚠️ README 声称支持，**源码里没有读取**；实际靠 `PCAC/Camera driver/...` 相对路径 + `get_default_sdk_path()` 硬编码路径兜底 | `PCAC/orbbec_sdk.py:580` |

---

## 7. 模块详解

### 7.1 `Center_pipeline.py`（1677 行，产品编排核心）

- 依赖导入：`resolve_child_dir(BASE_DIR, "pointcloud2mesh")` **大小写兼容**定位真实目录 `Pointcloud2mesh`；`importlib` 动态导入 `config` / `pipeline_api` / `imu.world_initializer`；直接 import `MeshFix`、`Material` 适配器。
- `ModelProcessingWorker`（184 行起）：见 §4.1。
- `CenterPipelineService`（316 行起）：`lock`、`pipeline`、`worker`、`material_engine`、版本字典、恢复状态机、IMU-only 线程、placement 标定。
- 关键方法：`_build_pipeline:769`（Gemini 内参写死 609.90/610.13/647.31/401.58，depth_scale=1000，depth_trunc=6，关串口 IMU）、`start:962`、`stop:1001`、`status:1037`、`get_latest_mesh_api_payload:1154`（≤60k 顶点下发前端）、`export_white_mesh:1296`、`_export_material_files:1326`、`publish_material_result:1377`、`change_material:1417`、`latest_pose:1438`。
- 模块级 API（给脚本/Django）：`get_service` / `start_pipeline` / `stop_pipeline` / `get_pipeline_status` / `resume_center_recovery` / `reset_center_reconstruction` / `get_white_model_latest` / `get_white_model_file` / `get_pose_latest` / `get_material_*` / `change_material` / `get_event_subscriber`。
- **坑**：`material_version` 每次进程重启从 0 开始 → 版本号 ≠ 时间顺序；`latest/` 是整目录**拷贝**不是指针。

### 7.2 `Pointcloud2mesh/`（重建核心，源码 ~2.06 万行）

| 子包 | 关键文件 | 说明 |
|---|---|---|
| 顶层 | `pipeline_api.py`(1522)、`config.py`(846)、`main_pipeline.py`(15)、`main_pipeline_legecy.py`(478) | `RealtimeMappingPipeline` 生命周期 + 外部喂帧；`main_pipeline_legecy` 是旧单文件流程，**缺 IMU/增量网格/轨迹等，勿用** |
| `common/` | `types.py`、`queue_utils.py`、`shared_state.py`、`timing.py` | RGBDFrame / TrackingResult / MapPacket；LatestFrameSlot（丢旧帧）、BoundedDropQueue |
| `imu/` | `serial_provider.py`、`world_initializer.py`、`onboard_relative.py` | 串口 IMU、首帧世界系、机内 IMU 相对旋转 |
| `input/` | `gemini336l_scanner.py`、`input_adapter.py`、`rgbd_preprocessor.py` | pyorbbecsdk 采帧（彩色 60fps / 深度 30fps，硬件对齐失败回退软对齐） |
| `tracking/` | `tracker.py`(2008)、`gpu_icp_tracker.py`(1476)、`imu_odometry.py`(598)、`loop_closure.py`、`odo_log.py`、`tracking_worker.py` | 三种后端：cpu_rgbd（默认）/ gpu_icp（tensor，本机崩）/ 纯 IMU（新，`odometry_source="imu"`） |
| `mapping/` | `mapper.py`(1473)、`incremental_mesher.py`、`reversible_integrator.py`、`block_registry.py`、`gap_resolver.py`、`texture_tile_grid.py`、`local_map.py`、`mapping_worker.py` | VBG TSDF + 增量网格（记账，`_publish_incremental_mesh` 恒 False）+ 跳变门 + 纹理 tile |
| `rendering/` | `renderer.py`、`camera_trail.py`、`render_worker.py` | Open3D 窗口 + 相机轨迹（绿线=成功，红线=失败，橙锥=当前位姿） |
| `tools/` | `odo_launcher.py`、`capture_odo.py`、`analyze_odo_log.py`、`odo_report.py`、`analyze_camera_trail.py`、`test_imu_live.py`、`verify_camera_imu_pose.py`、`interactive_imu_camera_calibration.py`、`debug_imu_camera_extrinsic.py` | 里程/轨迹/IMU 诊断三件套 + 标定 |
| `examples/` | `All_API_Test.py`、`run_pipeline_external.py`、`imu_monitor.py`、4 个 test_* | 外部喂帧、重置/回环/重锚测试 |
| `docs/` | `camera_trail.md` | 轨迹可视化说明（含 AI 生成水印，但内容准确） |
| `_backup_2026*/` | 7 个目录 | 见 §10 时间线 |
| `model/` | 47 obj / 1.66 GB + 259 keyframes | **运行产物，不是权重**（纯几何算法，无需预训练模型） |
| `log/` | 49 log txt + 6 trail csv + 22 odo csv + odo_report/ | 运行日志与诊断数据 |

### 7.3 `MeshFix/`（719 MB，其中 718.5 MB 是 `outputs_realtime/` 产物）

- **产品主路径 = slim**：`Center_pipeline.py:46` 只 import `mesh_refine_adapter_slim.refine_mesh_in_memory` → `_run_pipeline_core`（7 步：清理→补洞→分量过滤→平面识别→平面精修→去噪→最终清理，`preset="fast"`）。
- 四套并存实现：`mesh_refine_pipeline.py`(2151) → `mesh_refine_pipelineGPU.py`(2349) → `mesh_refine_slim.py`(1499) → slim adapter；`mesh_refine_pipeline_Ge.py`(1488) 另一份独立 CLI。
- **"GPU 版"名不副实**：cupy 只做可用性探测，代码自述"当前 pipeline 全部走 CPU"。
- 两份 adapter：`mesh_refine_adapter.py`（包 GPU 版，给独立 demo）、`mesh_refine_adapter_slim.py`（产品）。
- 作者备注：`暂时性说明.txt`（"运行简化版 slim…需要 adapter/config"）、`运行.txt`（GPU 版 40 条 CLI 用法，自称"正式版" ← 与产品实际不符）、`1111.txt`（历史终端日志，含一次 KeyboardInterrupt 崩溃）。
- **落盘**：2026-11-15 P0 改造后 `save_files=False`，adapter 不再双写 OBJ；Center 统一写一份 `refined_v####.ply` + `refined_latest.ply` + `meta_v####.json`（P0 前是 adapter 两份 OBJ + Center 再一份 OBJ + copy，见 [`P0_CHANGES.md`](P0_CHANGES.md)）。

### 7.4 `Material/`（62.7 MB）

- `material_pipeline.py`：`MRMaterialEngine` 按**几何启发式**分割（不是神经网络）：Y 轴法线 → wall/floor/ceiling/others；门从垂直面按深度带 0.13–0.22m + 面积/高度/长宽比提取；墙按法线+平面距聚成 `wall_N`；代码里显式交换 floor/ceiling 语义键（因朝向相反）。
- 同文件 `:408` 起是 FastAPI Web 层；`material_engine_adapter.py` 用 `exec` **截断到 Web 层之前**复用引擎，从而避开 fastapi 依赖（很巧但脆弱）。
- 材质库 `1/ 2/ 3/`：文件夹→语义映射（1=门、2=墙、3=地/顶，未映射的夹只给 others）；每夹 albedo/normal/ao/roughness/metallic(+1/2 有 height)。height 贴图**未被使用**。
- 输出：`material_id = 文件夹/albedo 文件名`（如 `1/1_albedo.jpg`）。
- 每版产物 = `scene.glb`（整场景）+ `segments/*.glb`（每分区）+ `targets.json`（version、各分区 current_material/available_materials/bbox/area/model_path）；`latest/` 是最后发布版本的整目录拷贝。

### 7.5 `PCAC/`（相机后端）

- 两种：① **OpenNI**（`orbbec_sdk.py`，ctypes 直调 OpenNI2 C API；`UnifiedDepthScanner.py` 做点云/取帧/Viewer）；② **pyorbbecsdk**（`Pointcloud2mesh/input/gemini336l_scanner.py`，Gemini 336L）。
- 选择：`pipeline_api.py:429-461`；config 默认 `openni`，Center/脚本设 `gemini336l`。
- DLL：`PCAC/Camera driver/Orbbec_Win64-Release/sdk/libs/OpenNI2.dll` + `OpenNI2/Drivers/orbbec.dll`；共 7 个 DLL；`sdk/Include` 是头文件，`tools/NiViewer` 是官方查看器。
- `openni_process_runtime.py`：OpenNI2 的 init/shutdown 全进程只能配对一次，Django 页 + 点云模块各自 new SDK 会二次 shutdown → **原生堆损坏直接杀进程**；引用计数修的就是这个。
- 坑：`get_default_sdk_path()` 写死桌面绝对路径（本机不存在）；`README` 的 `ORBBEC_SDK_PATH` 未实现；`Camera driver` 里还有一份旧 `orbbec_sdk.py` 和硬编码 WSL IP 的 `camera_sender.py`；`123.txt` 其实是串口 IMU 协议。

### 7.6 `ARproject/`（Django 4.2 + Channels，107 文件 / 4.3 MB）

- 结构：`ARproject/settings.py`(159) / `urls.py`(94，**全项目唯一 URLConf**) / `asgi.py` / `wsgi.py`；`ARapp/views.py`(1262，所有页面+API 单文件) / `models.py`(317，12 张表) / `center_bridge.py`(304，同进程桥) / 其余 service 小文件。
- `settings.py`：MySQL 硬编码 `root/123456@127.0.0.1:3306/arproject`；`SECRET_KEY` 硬编码；`DEBUG=True`；`ALLOWED_HOSTS` 含局域网 IP；Channels `InMemoryChannelLayer`（无 Redis，仅单进程）；无 `MEDIA_*`。
- 数据模型 12 张：Realm / Loot / UserInventory / UserProfile（含 `private_realm_json`）/ MarketProduct / EquipmentItem / UserEquippedItem / Mission / UserMission / UserEventStat / Achievement / UserAchievement；迁移 0001~0005 的演进见 `ARapp/migrations/`。
- `center_bridge.py`：惰性单例 + 失败缓存（导入失败后永久降级，需重启进程）；把 `pipeline_last_error` 提为顶层并注入中文 `center_hint`；给每个材质 segment 注入 Django 同源下载 URL。
- 前端：`templates/realm.html`（694 行，AR 沉浸主入口）、`user_center.html`（dashboard）、`settings.html`（907 行）；`static/js/realm/realm-main.js`（1638 行，Three.js 桌面位面、房间模板、Scan Ghosts）、`center-realtime-mesh.js`（2274 行，轮询 latest-mesh）、`center-reconstruction-material.js`（497）、`realm-imu-tracker.js`（683，80ms 轮询 pose-latest 驱动相机）、`gesture.js`（998，MediaPipe 手势 + WS 中继）；`consumers.py` 只做手势跨标签页广播（`ws/gestures/`）。
- 游戏化路由大多已收敛为 302：`/market /ranking /missions /achievements /equipment` → `/progress/?tab=*`；`/my-realm /realm/editor` → `/worlds/?tab=*`；`/reality-override/` 已下线。
- 死代码：`ARapp/end.py`（732 行，独立 Open3D/Orbbec 扫描脚本，与 `UnifiedDepthScanner.py` 仅差 22 行，全仓库零 import）、`ARapp/utils.py`、11 个孤儿模板、`static/js/reality-override.js`。
- 命令：`seed_realm_data`(551) / `seed_sprint2_progress`(213) / `clear_web_reality_scans`(19)。

### 7.7 `Pointcloud2mesh/tools/` 与 `log/`（诊断体系）

- `odo_*.csv`：每帧一行，含 VO/IMU/门控全量列（`odo_log.py`，默认开）。
- `camera_trail_*.csv`：逐帧位姿（位置 + 四元数 + 旋转矩阵）。
- `odo_report/`：`*_summary.txt`（成功率、lost 段、路径长度、异常计数）+ `*_report.png`（六联图）+ `*_events.csv`。
- `analyze_camera_trail.py` → 3D 轨迹/XY 俯视/位移转角/速度图 + jumps.csv。

---

## 8. API 速查

### 8.1 Center Python API（`ALL/Center_API说明.md`）

| 用途 | API |
|---|---|
| 生命周期 | `start_pipeline(input_mode="scanner")`、`stop_pipeline()`、`get_pipeline_status()`、`get_service()` |
| 恢复/重置 | `resume_center_recovery()`、`reset_center_reconstruction(**kw)`、`clear_published_material()` |
| 白模 | `get_white_model_latest()`、`get_white_model_file(version=None)`、`get_latest_mesh_api_payload(max_vertices=60000)` |
| 位姿 | `get_pose_latest()`（`reconstruction_world`） |
| 材质 | `get_material_targets()`、`get_material_status()`、`get_material_library()`、`change_material(segment_key, material_id, tiling=1.0)`、`get_material_segment_file()`、`get_material_scene_latest()`、`get_material_scene_file()` |
| 事件 | `get_event_subscriber()`（异步迭代器） |

### 8.2 HTTP（Django，除页面外均 `@login_required`，POST 需 CSRF）

| 分组 | 端点 |
|---|---|
| 中心控制 | `POST /api/center/start/` `stop/` `resume/` `reset-reconstruction/` `clear-material/`、`GET /api/center/status/` |
| 白模/download | `GET /api/center/latest-mesh/?max_vertices=&known_version=`（4096~250000；有 worker 预览网格时下发约 3–4.5 万顶点；`known_version` 等于当前版本时只回 `not_modified`；**没有独立的 white_model 下载路由**） |
| 位姿/IMU | `GET /api/center/pose-latest/`、`POST /api/center/start-imu/` `stop-imu/`（只跑串口 IMU，不开深度相机） |
| 材质 | `GET /api/center/material/{targets,library,status,scene-latest}/`、`POST /api/center/material/change/`、`GET /api/center/material/scene.glb`、`GET /api/center/material/segment/<path:segment_key>/` |
| 上传/导入 | `POST /api/depth-scan/import/`（写 `last_reality_scan`，64 面清洗上限）、`POST /api/reality-scan/clear/` |
| 其他 | `/api/realm/save/`、`/api/progress/event/`、`/api/settings/{save,change-password,export,delete-account}/`、`/api/reality-override/save/`（恒 410） |

页面路由速记：`/` 门户、`/realm/` ★、`/dashboard/`、`/settings/`、`/worlds/`、`/progress/`、`/training/`、`/material-library/`、`/guide/` `/tutorial/`、`/depth-scan/tester/`（staff/DEBUG）、法务 4 页。

---

## 9. 产物地图（运行后东西都落哪）

| 位置 | 内容 | 命名 |
|---|---|---|
| `ALL/Pointcloud2mesh/model/` | 白模 | `white_final_<ts>.obj`（mapper 保存，仍是 OBJ）、`white_final.obj`、**`white_vNNNN.ply` / `white_latest.ply`（Center，P0 后改 PLY）**、`keyframes/<kf_id>.json`；P0 之前的 `white_vNNNN.obj/.mtl/_0.png` 是历史文件 |
| `ALL/MeshFix/outputs_realtime/` | 精修 mesh | **P0 后：`refined_v####.ply` / `refined_latest.ply` / `meta_v####.json`**；历史：`refined_v####_<ts>.obj` + `_meta_<ts>.json`（adapter 旧双写） |
| `ALL/Material/outputs/` | 材质场景 | `vNNNN/{scene.glb, segments/*.glb, targets.json}` + `latest/`（拷贝） |
| `ALL/Pointcloud2mesh/log/` | 运行日志/诊断 | `log_<ts>.txt`、`camera_trail_<ts>.csv`、`odo_<ts>.csv`、`odo_report/*` |
| `ALL/Log/OrbbecSDK.log.txt` | SDK 日志 | 追加写 |
| `ALL/ARproject/db.sqlite3` | — | **不存在**（用 MySQL） |

截至本文件生成时的最新产物（2026-11-15）：
- 最新成功白模：`Pointcloud2mesh/model/white_final_20261115_164247.obj`（232 MB，16:43 保存）
- 最新精修：`MeshFix/outputs_realtime/refined_v0001.obj`（20:39:02）
- 最新材质：`Material/outputs/v0001/scene.glb` + `latest/`（20:39:13）
- 最近日志：`log/log_20261115_203835.txt` 等 3 个（20:37–20:39）

> 体积提示：`Pointcloud2mesh/model` 1.66 GB + `MeshFix/outputs_realtime` 718 MB 都是可再生的历史产物；清理前先确认最新版本，别删 `white_final.obj`。

---

## 10. 当前状态：最近在做什么、卡在哪

### 10.1 开发时间线（从备份目录 + 文件 mtime 还原）

| 时间 | 事件（推断依据） |
|---|---|
| 11/13 21:46–23:32 | 首次 Gemini 336L 真机跑通：Material v0001–v0006 产出；`Log/OrbbecSDK.log.txt` 从 21:46 开始 |
| 11/14 14:03 | `Center_pipeline.py` 最后一次改（之后没再动） |
| 11/14 15:46–16:08 | `_backup_step123` / `_backup_rollback_full`：增量网格 + 可撤销融合改造，全量 Marching Cubes 回滚锚点 |
| 11/14 17:27–17:41 | `_backup_step123_r2` / `_backup_obs_gate`：block_registry + 全量发布；可观测性门控改造（tracker +414 行） |
| 11/14 19:05–19:11 | `_backup_camtrail`：相机轨迹可视化（renderer +93 行、7 个 `camera_trail_*` 配置） |
| 11/14 18:05–18:13 | mapper/增量网格/gemini scanner 一批更新 |
| 11/14 19:42–20:21 | odo 诊断三件套 + 一键看里程落地 |
| 11/15 16:32 | `_backup_163237`：**放宽阈值**回滚点（旧值 max_trans=0.05、pose jump 0.08m/12°） |
| 11/15 16:41 | retest 采集（367 帧/78s，见 §10.2）→ 16:42 出 v0002 材质 |
| 11/15 20:37–20:39 | 三次完整运行（渲染开），全部以 "window closed, stopping pipeline" 正常退出，无 Traceback |
| 11/15 20:47 | `_backup_20261115_imu_odom` 备份 |
| 11/15 20:52–21:07 | **纯 IMU 里程改造**：新增 `tracking/imu_odometry.py`（598 行）、tracker 改到 2008 行、config/pipeline_api/odo_log 同步改 → **最新代码，尚未有对应完整运行日志** |
| 11/15 21:09–21:12 | `tracking/__pycache__` 生成 cpython-310 pyc（有人用 conda 环境 import 了 tracker/imu_odometry）→ 21:10:43 / 21:11:50 / 21:12:14 连出 3 个 `odo_*.csv`（外部触发的采集，本文件写作期间发生，尚未出 summary） |

### 10.2 最近一次诊断结论（11/15 16:41 retest，367 帧 / 78s / 4.69fps）

| 指标 | 值 | 含义 |
|---|---|---|
| success 帧占比 | **72.2%** | 约 1/4 时间跟踪失败 |
| vo_ok 帧占比 | **46.6%** | 视觉里程仅一半可用 |
| lost 段 | **24 段**，全部 `odometry_failed_or_gated` | 频繁丢失 |
| 参考帧复位 | **26 次**（纯视觉兜底 25 次） | 位姿链反复重置 |
| gyro_bridge | 93 帧 | IMU 在顶视觉失效 |
| fused 路径 vs vo_only 路径 | **4.89 m vs 69.57 m**；端点差 **11.78 m** | 视觉里程严重漂移，融合在硬压 |
| IMU 帧间隔 >0.5s | **96 帧（26.2%）** | IMU 缺席 → 残差门静默失效（`interval_too_long`） |

### 10.3 最近三次运行（20:37:31 / 20:38:15 / 20:38:35）

- 启动正常：Gemini 336L 软件对齐 `SW_MODE` 1280x800、`mapper device=CUDA:0`、camera_trail CSV 生成、tracker/mapper 启动。
- 跟踪反复 `lost`：`visual_fallback` 复位 5~6 次/轮、IMU-VO 残差超限时 `pose held, mapping skip`、fps 仅 2~7。
- TSDF 有产出：integrated_frames 47→89，mesh 顶点 ~27 万，Material `scene.glb` 重新生成。
- 日志里两条已知异常：`camera trail update failed: Visualizer has no attribute reset_bounding_box`（每帧失败被吞）、`Write OBJ can not include triangle normals`（Open3D 警告）。
- 20:37 那轮的 stop 统计：`processed 98 / pushed 86 / failed 11`，mapping `57 integrated / 56`。

### 10.4 正在进行的实验：纯 IMU 里程（21:10–21:12，写作时刚发生）

`CENTER_TRACKING_BACKEND=cpu_rgbd` 之外，`odometry_source="imu"` + 新的 `tracking/imu_odometry.py` 已经在跑：

| 文件 | 帧数/时长 | success | odometry_source | imu_odom_ready | 备注 |
|---|---|---|---|---|---|
| `odo_20261115_211043.csv` | 60 帧 / 5.9 s | 63% | 全 `imu` | 62% | 与下一行几乎完全相同（疑似重复采集） |
| `odo_20261115_211150.csv` | 60 帧 / 5.9 s | 63% | 全 `imu` | 62% | 同上 |
| `odo_20261115_211214.csv` | 60 帧 / 5.9 s | **100%** | 全 `imu` | **98%** | `gravity_ready=97%`、`speed≈0.30 m/s`、`vision_used=0`、`trans_decision=imu_integrated`×59 |

- CSV 表头已扩展（90+ 列），新增 `imu_odom_*` 系列：`ready/reason/dt/clipped/zupt/delta_trans/delta_rot_deg/px..pz/vx..vz/speed/speed_clamped/trans_clamped/acc_world_norm/bg_norm/ba_norm/gravity_*/vision_used/vision_correct_m`。
- **判读**：第 3 次会话 100% success、重力就绪、纯 IMU 积分（`vision_used=0`）说明新链路已能独立出位姿；`cam_z` 从 0 漂到 -1.77m 说明纯 IMU 有明显积分漂移（预期内），后续必然要靠视觉/回环纠偏。
- 下一步应该就是：拿 `analysis/odo_report` 出 summary 对比 IMU-only vs fused，再接回 mapper 看 TSDF 会不会被 IMU 漂移带歪。

### 10.5 我认为的"当前卡点"（给接手者的提示）

1. **cpu_rgbd 跟踪质量**是主线卡点：门控链太长（fitness / 可观测性 / 信息量 / 旋转裁决 / IMU-VO 残差 / ZUPT / 平移上限 / gap resolver），互相耦合，导致 vo_ok 只有 46.6%。20:52 之后的纯 IMU 里程改造很可能就是冲这个去的。
2. **IMU 时间窗断裂**：帧间隔 >0.5s 时 IMU 增量直接判 `interval_too_long`（26.2% 帧），残差门静默失效 → 建议查为什么会有 0.5s 的帧间隔（渲染/材质线程抢 CPU？Open3D 窗口卡顿？）。
3. **保存竞态**：交互关窗路径下 stop 保存的 white_final 不一定落盘（最近 3 次没有新的 `MAPPER][SAVE`），而 16:42 那次是正常保存的 → `pipeline_api.py:896-953`（join timeout 1.0s 后立刻锁内 save）值得复现。
4. **MeshFix/Material 产物版本号每进程归零**，导致 v0001..v0008 与时间不对应；判断"最新"要看 mtime 不是版本号。

---

## 11. 坑与红线（按严重度）

### P0 会咬人

1. **`CENTER_TRACKING_BACKEND=gpu_icp` 在本机会崩 `0xC000001D`**（tensor ICP），Center 默认 cpu_rgbd 就是为了绕它。不要为了"提速"改默认值。
2. **OpenNI 双 shutdown → 进程直接死**：必须走 `openni_process_runtime` 引用计数；不要自己 `oniInitialize/oniShutdown`。
3. **Django 必须 `runserver --noreload`**，否则父/子进程抢相机。
4. **OrbbecViewer 会独占相机**：跑之前确认关掉（bat 已检测）。
5. **stop 时 Open3D CUDA 可能崩 `0xC0000409`**（driver shutting down）：诊断脚本都强制独立进程、逐帧落盘。
6. **日志编码**：log txt 是 UTF-8，用 GBK 读会乱码（`Get-Content` 要 `-Encoding UTF8`）；`log/_cap_t1_stdout.txt` 反而是 GBK。
7. **路径含中文+空格**（`杂项文件夹`、`AR-REALM-core-v2 - 副本 - 副本`）：bat 用了 `chcp 65001` + 引号，自己写脚本时注意。

### P1 结构性技术债

- **无 git**：改 `tracker.py`/`mapper.py` 前先手工备份到 `_backup_YYYYMMDD_主题/`（现有惯例）。
- **双写产物**（2026-11-15 P0 已修 MeshFix 段）：MeshFix 现在只由 Center 写一份 PLY；Material 版本目录仍只清 latest 不清 version（旧 segment 残留）。
- **版本号重启归零**，`latest/` 是拷贝不是指针。
- **重复实现**：MeshFix 四套 pipeline（~7500 行）+ 两套 adapter；`Pointcloud2mesh/main_pipeline_legecy.py` 复制了 pipeline_api 的 4 个 builder；`ARapp/end.py` ≈ `PCAC/UnifiedDepthScanner.py`；`Camera driver` 里还有旧版 orbbec_sdk。
- **7 个 `_backup_*` 混在运行包里**（21 文件 / 1.95 万行），虽不被 import，但干扰检索。
- **默认值与实际相反**：config 默认 `camera_backend="openni"` / `tracking_backend="gpu_icp"` / `imu.enable_world_init=True`，但 Center 实际设 gemini336l / cpu_rgbd / 关串口 IMU。看 config 别被骗。
- **文档/代码不一致**：`README` 的 `ORBBEC_SDK_PATH` 未实现；MeshFix `运行.txt` 把 GPU 版称"正式版"；`Center_API说明.md` 的白模下载接口 Django 未暴露。
- **依赖清单不全**：`requirements.txt` 缺 pyorbbecsdk / matplotlib / fastapi（Material 的 FastAPI 层被 exec 截断避开）/ scikit-image 等。
- **`__pycache__` 混有 cpython-38/310/311/312 四种标签** → 多环境漂移。

### P2 部署/安全（毕业设计可不管，上生产必须改）

- `settings.py`：`SECRET_KEY` 硬编码、MySQL `root/123456`、`DEBUG=True`、`ALLOWED_HOSTS` 含局域网 IP。
- `InMemoryChannelLayer` → 多 worker/多进程下 WebSocket 失效。
- `private_realm_json` 经 `mark_safe(json.dumps(...))` 注入 `<script>`，客户端 JSON 未转义 → 存储 XSS 面。
- `urls.py:25` `from django.conf.urls import handler404`（旧路径，Django 5 会挂）。

---

## 12. "我要改 X" → 看哪个文件

| 任务 | 入口 |
|---|---|
| 改跟踪算法/门控 | `Pointcloud2mesh/tracking/tracker.py`（2008 行）+ `config.py` TrackingConfig(179 起)；门控参数名：obs gate / zupt / imu residual / pose_jump / translation limit |
| 换跟踪后端 | `pipeline_api.py:66 build_tracker`；`CENTER_TRACKING_BACKEND` |
| 改 TSDF/增量网格 | `mapping/mapper.py`（`_update_impl:806`、`_publish_full_mesh:1211`）、`incremental_mesher.py`、`reversible_integrator.py`、`block_registry.py` |
| 改跳变门/缺口处理 | `mapping/gap_resolver.py`、`config.py` MappingConfig(475 起) |
| 改相机采集/内参 | `input/gemini336l_scanner.py`、`Center_pipeline.py:_build_pipeline:769`（内参写死）、`PCAC/orbbec_sdk.py`（OpenNI） |
| 改 IMU 融合 | `imu/onboard_relative.py`、`tracking/imu_odometry.py`、`tracker.py:_onboard_prior/_compute_imu_delta/_gyro_bridge_ok` |
| 改渲染/轨迹 | `rendering/renderer.py`、`rendering/camera_trail.py`、`config.py` RenderConfig(608) |
| 改白模导出/放置 | `Center_pipeline.py:export_white_mesh:1296`、`compute_metric_mesh_placement:108` |
| 改网格精修 | `MeshFix/mesh_refine_adapter_slim.py`（260 行，产品入口）、`mesh_refine_slim.py`、`config_slim.py` |
| 加材质/换贴图 | `Material/1|2|3/`（放图）+ `material_engine_adapter.py:41-46`（语义映射）、`:174 register_pbr_styles_from_disk`；分割逻辑 `material_pipeline.py:159 _process_geometry` |
| 改材质输出 | `Center_pipeline.py:_export_material_files:1326` |
| 改 Web API | `ARproject/ARproject/urls.py` + `ARapp/views.py` + `ARapp/center_bridge.py`（三层） |
| 改 AR 前端 | `static/js/center-realtime-mesh.js`（mesh 轮询）、`center-reconstruction-material.js`（材质）、`realm-imu-tracker.js`（位姿驱动相机）、`realm/realm-main.js`（Three.js 场景）、`templates/realm.html` |
| 改游戏化数据 | `ARapp/models.py` + `progress_service.py` + `management/commands/seed_*` |
| 排查相机 | `ALL/Log/OrbbecSDK.log.txt`、`PCAC/orbbec_sdk.py`、`bat` 的占用检测 |
| 排查里程/跟踪质量 | `一键看里程.bat` → `tools/odo_report.py`；`tools/analyze_camera_trail.py`；`log/odo_report/*_summary.txt` |

---

## 13. 文档可信度速查

| 文档 | 可信度 | 说明 |
|---|---|---|
| `README.md` / `MIGRATION.md` | 🟠 结构参考 | 8/25 抽取说明，**缺** `run_gemini336l_full.py`、3 个 bat、IMU 里程、轨迹、odo 工具、Log/ 等；"已知缺口"一节仍有价值（硬编码密钥、无官方 requirements、未端到端跑通） |
| `ALL/Center_API说明.md` | 🟡 部分过期 | Python API 与恢复状态机/环境变量准确；但 §"白模下载"的 Django 示例未落地（实际走 `latest-mesh`） |
| `ALL/Pointcloud2mesh/API说明.md` | 🟢 准确 | `RealtimeMappingPipeline` 方法速查表 |
| `ALL/Pointcloud2mesh/docs/camera_trail.md` | 🟢 准确 | 含 AI 生成水印（AIGC front-matter），但轨迹/CSV/判读说明与代码一致；"已知限制"值得读 |
| `ALL/ARproject/README.md` + `docs/REALITY_SCAN_SCHEMA.md` | 🟢 准确 | Django 侧运行方式与 `last_reality_scan` 契约 |
| `ALL/MeshFix/暂时性说明.txt` | 🟢 关键备注 | 作者说"运行简化版 slim，main_pipeline_slim 需要 adapter/config" |
| `ALL/MeshFix/运行.txt` / `1111.txt` | 🟠 历史 | GPU 版 CLI 用法/终端日志；`运行.txt` 自称 GPU 版"正式版"与产品实际不符 |
| `ALL/PCAC/123.txt` | 🟢 但错位 | 是 STM32 串口 IMU 协议，不是相机资料 |
| `本文件` | 🟢 | 2026-11-15 21:20 生成，基于全树静态阅读；"当前状态"部分以文件 mtime 与日志推断 |

---

## 14. 术语表（读日志必备）

| 术语 | 含义 |
|---|---|
| 白模 / white model | TSDF 提取出的纯几何 mesh（无材质），落 `model/white_*` |
| 材质场景 / material scene | 分割 + 换材质后的 `.glb`（整场景 + 每 segment） |
| segment / target | 语义分区（floor/ceiling/walls_wall_N/doors_door_N/others）；`targets.json` 描述每块的当前/可选材质 |
| `reconstruction_world` | 统一 3D 坐标系（米），所有位姿/放置接口都用它 |
| VO / odometry | 视觉里程计（这里特指深度 ICP） |
| TSDF / VBG | truncated signed distance field / Open3D VoxelBlockGrid（CUDA） |
| Marching Cubes | 从 TSDF 提取 mesh 的算法（日志 `_publish_full_mesh`） |
| ZUPT | zero-velocity update：静止时把平移置零 |
| obs gate | 可观测性门（特征值比低 → 说明该方向平移不可观测 → 扣掉） |
| gyro bridge | 视觉旋转不可信时用陀螺增量顶替 |
| imu residual / pose held | IMU 与 VO 旋转差超限 → 冻结位姿、跳过建图 |
| CLF | 连续丢帧计数（Center 恢复状态机阈值），不是后端 |
| `hard_paused_lost` / `recovering` / `recovery_failed` | Center 跟踪丢失恢复状态机 |
| GapResolver / PENDING_GAP | 单帧跳变超限时先挂起、超时丢弃的机制 |
| camera_trail | 相机轨迹可视化 + CSV |
| odo | odometry 逐帧诊断 CSV（VO/IMU/门控全列） |
| Scan Ghost / Reality Scan | Web 侧把扫描结果以"幽灵"形式放进私人位面 |
| placement | mesh 在 reconstruction_world 里的落地位置/高度（默认底面 1.65m） |
| keyframes | `model/keyframes/<id>.json`，block_registry 落盘的帧位姿 |
| Gemini 336L | Orbbec 深度相机（彩色 1280x800@60 + 深度@30 + 机内 IMU 200Hz） |

---

## 15. 下次开工前的 5 步自检

1. **确认工作区是否又变**：`Get-ChildItem ALL -Recurse -File -Filter *.py | Sort LastWriteTime -Desc | Select -First 5`（看有没有人/别的会话在改）。
2. **确认环境**：上面那个 conda python 是否存在；`python -c "import open3d, pyorbbecsdk"`。
3. **确认相机空闲**：任务管理器没有 OrbbecViewer；USB3 已接。
4. **改动前先备份**（没有 git）：把要改的文件复制到 `ALL/Pointcloud2mesh/_backup_YYYYMMDD_<主题>/`，沿用现有命名。
5. **跑之前先看最新日志尾部**：`ALL/Pointcloud2mesh/log/` 里最新 `log_*.txt` 的 tail（`-Encoding UTF8`），确认上一次是正常停还是崩的；如果改了 tracker/mapper，先用 `一键看里程.bat` 做小样本（30~60s）对比再上完整流程。

### 验证改动的推荐顺序

```powershell
# 1) 语法/导入级
cd ALL
python -c "import Center_pipeline"                      # 需要能 import open3d/MeshFix/Material

# 2) 接口级（不需要相机开建图）
python test_center_api.py --skip-start --no-pause

# 3) 小样本真机（无渲染、只落里程）
.\一键看里程.bat 30

# 4) 完整流程（渲染 + 四阶段，产物落 model/MeshFix/Material）
.\一键启动.bat
```
