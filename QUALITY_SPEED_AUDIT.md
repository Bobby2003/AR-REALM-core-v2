# QUALITY_SPEED_AUDIT — 影响质量与速度的因素清单

> 生成：2026-11-15 21:40（UTC+8）· 基于 50 次运行日志 / 3002 帧 odo / 100 个 MeshFix meta / 本机实测 benchmark
> 配套文档：[`AGENT_CONTEXT.md`](AGENT_CONTEXT.md)（工作区全景）
> ⚠️ 写作期间工作区仍在被编辑（`mapper.py` 21:34:09 被改），下列代码行号以写作为准、可能已漂移；结论以"行为"为准。
> 口径说明：`~` 表示日志采样口径（有偏）；无前缀为 odo/CSV 逐帧口径或本机实测。
> ✅ **2026-11-15 21:45–21:56 已实施 P0-1/2/3/4/5/6**（PLY 白模、60k 抽稀、MeshFix 单写、worker 冷却、预览网格 + known_version 短路、删无效 reset_bounding_box）。本文档的"改前"数字保留作基线；改动清单、实测收益与回滚方式见 [`P0_CHANGES.md`](P0_CHANGES.md)。

---

## 0. 结论速览（先看这 12 条）

| # | 结论 | 类型 | 量级 |
|---|---|---|---|
| 1 | **mapping 是端到端限速器**：mapping 1.7–1.8 fps，tracker 3.2–4.3 fps 被队列反压到同一节奏 | 速度 | 直接决定总帧率 |
| 2 | **丢失/重定位抖动吃掉有效帧率**：处理帧间隔 P99 0.90 s、max 7.76 s、3.66% 帧 >0.5 s | 速度+质量 | 有效 5.6–8.6 fps |
| 3 | **后处理 worker 每轮 15–45 s 且不停歇**（白模写盘 + 抽稀 + MeshFix + Material），全程与 tracker 抢 CPU/磁盘 | 速度 | 一轮 15–45 s |
| 4 | **白模 OBJ 写入是隐藏大头**：实测 31.6 MB 写 4.81 s（6.6 MB/s）；同一 mesh 写 PLY 仅 0.04 s（**240×**） | 速度 | 每轮 5–12 s + 一份 copy |
| 5 | **TSDF 网格超过 15 万面就抽稀**（实测 50 万面→15 万面 6.5 s），且结果只给后处理、不回写 mapper，下轮重来 | 速度 | 3–10 s/轮 |
| 6 | **IMU 时间窗被帧率拖累**：帧间隔 >0.5 s 的帧占 26.2%，此时 IMU 增量直接作废 → 残差门静默失效 | 质量 | 1/4 帧失去 IMU 保护 |
| 7 | **真实的 ICP 接受门是硬编码的 fitness 0.30 / rmse 0.03**（tracker.py:200-201），`min_info_trace` 在代数上被抵消，调它没用 | 质量 | 不可配 |
| 8 | **pose jump 门从 0.08 m/12° 放宽到 0.55 m/22.5°**，而历史日志里 pose jump reject 共 246 次 —— 放宽=把漂移写进 TSDF，收紧=空洞变多 | 质量 | 分层/重影 vs 空洞 |
| 9 | **前端实时 mesh 基本看不到**：默认 60k 顶点上限，而真实网格 10 万–98 万顶点 → 永远 `MESH_TOO_LARGE`；且每 0.8 s 轮询仍先付一次深拷贝+法线 | 质量 | 交互退化 |
| 10 | **MeshFix 每轮有 47% 时间在框架开销**（o3d↔trimesh 转换 + 双份落盘），核心只有 P50 2.54 s，elapsed P50 5.51 s | 速度 | 2–3 s/轮 |
| 11 | **Material 版本产物要 4.6–33 s**（实测一次 30 s），且每次换材质要同步重导 6–7 MB GLB | 速度 | 用户体验延迟 |
| 12 | **两个"以为很贵但其实不贵"**：Material 引擎重建仅 0.17 s（不是 1.95 s）；odo 逐帧 107 列 CSV 仅 0.055 ms/行 | — | 不要优先优化 |

---

## 1. 实测基线（本审计的数据来源）

| 指标 | 数值 | 来源 |
|---|---|---|
| 运行日志 | 50 个，总墙钟 44.9 min；TRACKING 记录 4153 条；profile 样本 618 条 | `ALL/Pointcloud2mesh/log/log_*.txt` |
| 逐帧 odo | 20 个文件 / 3002 帧 | `log/odo_*.csv` |
| 有效处理帧率 | P50 间隔 0.117 s（**8.56 fps**）、均值 0.179 s（**5.59 fps**）、P99 0.90 s、max **7.76 s** | odo ts 差分 |
| 最近一次运行（21:20:34） | tracking 215 帧/56 s（**3.21 fps**，failed 39）；mapping **1.73 fps**；integrate 均 366 ms；mesh_full 66 ms | `log_20261115_212034.txt` |
| tracking 成功率 | 11/14 **79.3%**、11/15 **87.0%**、16:41 retest **72.2%**、21:20 运行 82% | odo / 日志 |
| 单帧耗时（integrate=True, n=414） | preprocess 10.7 / gate 0.01 / **integrate 140.6**（P50 58.5, P95 461, max 3019）/ mesh_full 71.1（P95 181）/ total 448.4 ms | profile 池化 |
| 时间去向 | v1：网格抽取占 72.5% 计算量；v2：integrate 占 83.7% 计算量，且**墙钟 59.8% 在等待**（与上一帧 mapper 耗时 corr 0.738） | profile 拆解 |
| 相机帧 vs 消费帧 | 相机 59.9 fps，消费 4.33 fps → **92.8% 帧被 LatestFrameSlot 丢弃** | `odo_20261115_212035.csv` |
| 白模规模 | `white_v0001` 30.6 MB / 191,632 面；`white_v0002` 74.7 MB / 500,351 面；`white_final` **232.4 MB / 1,748,952 面**；运行中顶点 10 万–64 万 | `model/white*.obj` + 日志 |
| MeshFix | `timings.total` P50 **2.54 s** / P95 7.07 / max 12.27；`total_elapsed` P50 5.51 → 框架开销中位 **3.20 s（47%）** | `MeshFix/outputs_realtime/*meta*.json` |
| Material | refined→scene.glb：P50 4.65 s / P95 **33.06 s**；实测一轮 21:20:59→21:21:29 ≈ 30 s | mtime 配对 |
| 本机实测（本次） | 50 万面抽稀→15 万面 **6.52 s**；写 31.6 MB OBJ **4.81 s**；写同 mesh PLY **0.04 s**；Material 注册 **0.166 s** | conda `graduation-cu124-o3d` |

---

## 2. 速度 — 端到端时间账单

### 2.1 单帧墙钟拆解（v2 版本，n=221）

| 分项 | 占计算量 | 均摊到墙钟 | 说明 |
|---|---|---|---|
| integrate（VBG TSDF 融合） | **83.7%** | mean 231 ms / P95 868 ms / max 3019 ms | 1280×800 + voxel 0.02 + 深度 6 m |
| mesh_full（全量 Marching Cubes） | 12.0% | mean 71 ms / P95 181 ms / max 306 ms | 每 5 个融合帧一次 |
| preprocess | 4.3% | mean 10.7 ms | 降采样/法线/点云 |
| **等待（total − 分项）** | — | **mean 411 ms / P95 2089 ms** | 帧内异步等待，与上一帧 mapper 耗时相关 0.738 |
| gate | ~0% | 0.01 ms | 可忽略 |

> 关键：v2 的 `total_ms` **不能当计算耗时用**，其中约 60% 是在等 mapper（主线程 `run_once` 内等待）。真正计算瓶颈是 integrate。

### 2.2 输入侧

| 项 | 数值 | 代码位置 | 判断 |
|---|---|---|---|
| 相机输出 | color 60 fps + depth 30 fps，`OBAlignMode.SW_MODE`（**软件 D2C 对齐**：硬件 d2c 不支持，SDK 日志 49 次 fallback） | `log` 头行、`Log/OrbbecSDK.log.txt` | 每帧 CPU 重投影（5–15 ms 量级） |
| 每帧转换 | color 0.53 ms + depth 0.36 ms + mask/清零 2.34 ms ≈ **3.2 ms/帧**（60 fps → ~0.19 核） | `input/gemini336l_scanner.py:184-243` | 其中 93% 帧白做 |
| IMU 窗口扫描 | `_imu_log` maxlen=8000，每帧扫 2 s 窗口 → 约 800 个样本/dict，实测 **1.70 ms/帧**（→0.10 核） | `gemini336l_scanner.py:393-440` | 下游只用 2–5 个 gyro 样本 |
| 丢弃策略 | `LatestFrameSlot` 只留最新帧（93% 丢弃是有意设计，但转换成本已付出） | `common/queue_utils.py` | 可把转换下沉到消费端 |

### 2.3 跟踪侧（tracker，`cpu_rgbd`）

| 项 | 数值/位置 | 说明 |
|---|---|---|
| 分辨率 | tracking 640×400（设备 1280×800 的一半） | `pipeline_api.py:486-494`（设备标定覆盖 Center 预填值） |
| 点云 | stride=2 硬编码，voxel 0.025，法线 radius 0.08/max_nn 20 | `tracker.py:390,414,197` |
| ICP | Open3D legacy `registration_icp`，point-to-plane（失败回退 point-to-point），**max 20 迭代**，max_corr **0.20 m** | `tracker.py:196-202` |
| 回环 | CPU FPFH+RANSAC（voxel 0.06/800 点/12 帧），**日志 `loop_corrected_kf` 恒 0 → 从未命中** | `loop_closure.py:82-97` |
| 实际帧率 | 3.2–4.3 fps（最近运行）；P50 8.56 fps（全量池化） | odo |
| 反压 | `mapping_queue` 满 → tracking 线程 `put_blocking` 阻塞 → **tracker 被限速到 mapping 帧率** | `tracking_worker.py:188-209`、`queue_utils.py:33-35` |

### 2.4 建图侧（mapper）

| 项 | 数值/位置 | 说明 |
|---|---|---|
| integrate | mean 140 ms / P50 58 / P95 461 / max **3019 ms** | `mapper.py:_integrate_vbg` |
| 体素 | **voxel_length 0.02 m**、sdf_trunc 0.05、block_res 16、block_count 8192（≈268 m³ 上限）、device=CUDA:0 | `config.py:500,506`、`mapper.py:103-106` |
| 全量 MC | 每 `mesh_update_interval=5` 个融合帧一次；实测中位每 **78 帧**一次 | `config.py:536`、`mapper.py:1203-1211` |
| 脏块重放 | 每帧预算 128 blocks / **60 ms**；增量模式 64/40 | `mapper.py:1182-1188` |
| 纹理 | 每帧最多 32 块；atlas ≥600 ms 才重建 | `mapper.py:1146`、`texture_tile_grid.py:27` |
| 关键帧 | 每融合帧 copy depth+color 并 PNG 落盘；LRU 32 / ring 256 | `mapper.py:1301-1323`、`block_registry.py` |
| 帧率 | 1.7–1.8 fps（最近两次）；`mapping fps 1.73` | 日志 |
| mapping 锁 | 全程持 RLock（含 MC），HTTP 取 mesh 也要等这把锁 | `mapper.py:803` | 

### 2.5 后处理 worker（`ModelProcessingWorker`，最大非算法开销）

单轮顺序：`export_white_mesh` →（>15 万面）抽稀 → MeshFix → Material → 落盘，**实测一轮 15–45 s**，而循环间隔 `min_interval_sec=5`，跑完只等 0.2 s 又开下一轮（`Center_pipeline.py:219-233`）。

| 步骤 | 代码 | 实测/推算 | 证据 |
|---|---|---|---|
| 白模导出（每轮无条件，早于 10% 变化门） | `Center_pipeline.py:273,1296-1304` | **OBJ 写 5–12 s**（6.6 MB/s 实测）；再 `copyfile` 一份 | 21:20 run：`white_v0001/2` 30.6/74.7 MB；mapper 已给 mesh 附加纹理 uv（`mapper.py:1437-1444,1479-1486`），因此确实走"带 uv 的慢 OBJ 写路径" |
| 抽稀到 15 万面 | `Center_pipeline.py:242-248,279` | **6.52 s**（50 万面实测）；`white_v0001` 19.2 万面也要抽 | 结果不回写 mapper，下轮重算 |
| MeshFix（fast/workers=2/关补洞） | `Center_pipeline.py:280-291` | 核心 P50 2.54 s；**elapsed P50 5.51 s**（转换+双写 3.2 s） | meta timings |
| 双份落盘 | adapter 写 `*_ts.obj`+`*_latest`，外层再写 `refined_vNNNN.obj`+copy | 多 ~3 s / 20 MB | `meta_v0001.json` elapsed 9.08 vs core 5.73 |
| Material 引擎重建 + PBR 重注册 | `Center_pipeline.py:305-306` | **0.166 s**（实测，非 1.95 s） | 本机 benchmark |
| Material 分割 + GLB 导出 | `Center_pipeline.py:307-310,1326-1375` | **P50 4.65 s / P95 33 s**；实测一轮 ~30 s | refined→scene.glb mtime |
| 材质变化门 | `Center_pipeline.py:235-240` | 顶点/面变化 ≥10% 才重算材质；但白模导出不受此门约束 | 代码 |

### 2.6 IO / 日志 / 渲染 / Web

| 项 | 数值 | 位置 | 判断 |
|---|---|---|---|
| OBJ vs PLY | OBJ 6.6 MB/s；**PLY 195 MB/s** | 本机实测 | 格式不对是主要 IO 成本 |
| 白模累计 | `model/` 48 个 obj，约 **1.57 GB** | 目录 | 每轮 50–460 MB 写入 |
| MeshFix 累计 | `outputs_realtime/` 212 文件 **729 MB** | 目录 | 无清理策略 |
| odo CSV | 107 列，0.055 ms/行（4.3 fps 下 2.2 KB/s） | `tracking/odo_log.py` | **不是瓶颈**；`buffering=1` 可改大 |
| camera_trail CSV | 21 列 193 B/行，每跟踪帧一次 | `rendering/camera_trail.py:250-342` | 可忽略 |
| 日志双写 | 每行 write+flush 两路；`[RENDER][STATUS]` 1124 B/条（1.5 s 一条） | `utils/log_redirect.py` | 吞吐影响 <1%，但**会撕裂日志行**（诊断质量受损） |
| Open3D 渲染 | 每次 mesh 更新全量拷 19 MB 几何；`reset_bounding_box()` 每 200 轨迹点调一次但 `_view_initialized` 已 True → **只有成本没有效果** | `renderer.py:138-208` | 建议删掉该调用 |
| `/api/center/latest-mesh/` | 每次请求：`compute_vertex_normals` + 2×`deepcopy` + 3×`tolist` + `json.dumps`；**无缓存**；`too_large` 分支也先付这些成本 | `Center_pipeline.py:1154-1294` | 60k 顶点 payload ≈9.5 MB / ~127 ms |
| 轮询 | mesh 800 ms、status 1000 ms、scene 2400 ms、位姿 **80 ms** | `static/js/*.js` | 合计 ≈2.7 req/s；status 每次 44 ms/s，latest-mesh 52 ms/s |
| 材质切换 | `POST /material/change/` 同步重写 scene+segments（6–7 MB），先 `rmtree(latest)` 再写 | `Center_pipeline.py:1326-1375` | 同步阻塞 + 删除窗口可 404 |
| three.js | 同时加载 `three.min.js` + `three.module.js` | `templates/realm.html` | 首屏多 ~1.8 MB |

---

## 3. 质量 — 跟踪与位姿

### 3.1 真实生效的门控链（`tracker.py`，`cpu_rgbd`）

| 门 | 实际值 | 位置 | 后果 |
|---|---|---|---|
| ICP 接受 | **fitness ≥ 0.30**、**rmse ≤ 0.03 m**（组合成 quality≥0.30） | `tracker.py:200-201,1612-1626` | 真正的质量门；白墙退化会 lost |
| 回环/对应距离 | max_corr **0.20 m**（历史 0.07）、20 迭代、voxel 0.025 | `tracker.py:196-202` | 放宽后快动不丢，但错配更容易进 TSDF |
| 可观测性门 | obs_min_eig_ratio **0.02**；退化时扣掉法向平移 | `tracker.py:1595-1608` | 白墙漂移被锁住，但开阔结构的真实平移也可能被削 |
| 单帧旋转 | ≤ **15°**；>8° 视为"旋转主导"→ 平移帽 **0.15 m** | `tracker.py:294,303,308` | 快速转身时真实位移被清零 → 轨迹"拉伸" |
| 单帧平移 | ≤ **0.35 m**、最小 **1e-4 m**、平滑 α=1.0 | `tracker.py:356-367` | 抖动会进位姿（α=1 完全信当帧） |
| IMU 残差门 | 上限 `max(3*imu_rot, 2.0)°` → 超限 **pose held + mapping skip** | `tracker.py:959` | 实测触发 52 次；IMU 失效时反而更糟 |
| 重力锁 | 0.2°–20° 修正带、冻结 30 次 | `tracker.py:835-871` | 抑 roll/pitch 漂移；冻结后不再更新 |
| 参考帧复位 | 连续 3 帧失败→视觉兜底复位 | `tracker.py:525-528` | 实测每轮 26–36 次复位，位姿链反复重锚 |
| 回环 | CPU FPFH+RANSAC，修正 3–35°/0.04–0.6 m | `loop_closure.py` | **从未触发**（`loop_corrected_kf=0`） |
| 建图跳变门 | **0.55 m / 22.5°**（历史 0.08/12）；缺口 30 帧/3 s 丢弃 | `config.py:554-557` | 放行大跳=把漂移写死；收紧=空洞 |

### 3.2 实测质量异常

| 现象 | 量化 | 影响 |
|---|---|---|
| 丢失原因 | 11/15：`odometry_failed_or_gated` **182 帧**、`depth_pcd_failed` **44 帧**；11/14 还有 `translation_too_large` **49 帧** | 直接决定 12–28% 时间无位姿 |
| 参考帧复位 | 11/14 峰值 **36 次/轮**、11/15 **26 次/轮**（`visual_fallback` 共 47 次） | 重锚跳变 → TSDF 重影/分层 |
| pose jump reject | 全量日志 **246 次**（单轮最高 116 次） | 位姿被拒 → 地图残段 |
| 静止 ZUPT / 空推 | 短测里 zupt 232/255 帧 | 站着不动时轨迹锁死（正常），但会掩盖漂移 |
| IMU 缺席 | 帧间隔 >0.5 s 占 **26.2%**（96/367）→ `interval_too_long` | 残差门"静默失效"，质量门形同虚设 |
| 融合 vs 纯 VO 路径 | 4.89 m vs **69.57 m**（差 14×），端点差 11.78 m | 视觉里程严重漂移，融合在硬压 |
| 网格顶点 | 496 – **643,786**，11/14 P95 436k | 顶点爆炸 → extract 最慢 4819 ms、内存压力 |

### 3.3 几何/TSDF 质量旋钮

| 参数 | 当前值 | 位置 | 调大/调小 |
|---|---|---|---|
| `voxel_length` | **0.02 m** | `config.py:500` | ↓ 更细（内存/耗时约立方↑）；↑ 更快更糊 |
| `sdf_trunc` | 0.05 m（2.5 体素） | `config.py:506` | ↑ 边界厚/糊；↓ 薄但噪声敏感 |
| `depth_trunc` | **6.0 m**（Center 覆盖 config 的 3.0） | `Center_pipeline.py:779` | ↑ 远端更全、噪声/内存↑ |
| 深度范围 | 相机 0.17–20 m，融合只用 6 m | `gemini336l_scanner.py:212` | 远端直接丢 |
| 输出坐标 | R=diag(1,-1,-1)，`auto_align_output_yaw=False` | `config.py:583-594` | 不自动对齐房间长轴 |
| mesh 更新频率 | 每 5 个融合帧全量 MC | `config.py:536` | ↓ 预览快但 MC 更频 |
| 纹理 | 4×4 tile / 64 px（≈800 px/m） | `config.py:565-566` | ↓ 快但糊 |

### 3.4 后处理质量旋钮

| 项 | 当前实际 | 位置 | 后果 |
|---|---|---|---|
| MeshFix preset | **fast**（min_plane_faces 100 vs balanced 80） | `Center_pipeline.py:287`、`config_slim.py:31-62` | 平面识别更少 → 墙面更"毛" |
| 早期补洞 | **关闭**（`disable_early_hole_fill=True`） | `Center_pipeline.py:289` | 白模孔洞保留 |
| 裂缝桥接 | **关闭**（`disable_gap_stitch=True`） | `Center_pipeline.py:290` | 接缝不修 |
| 线程数 | num_workers=2（默认 8）；OMP 等被 `setdefault` 到 2 | `Center_pipeline.py:288`、`mesh_refine_slim.py:7-8` | 修网格质量/速度双低 |
| 精修效果 | before→after 顶点中位 −11.5%（最大 −17.4%），planes 13–95 | meta json | 平面精修依赖检测到的平面数 |
| 材质分割 | 纯几何启发式：\|ny\|<0.3 判墙、ny<−0.7 且顶部 0.3 m 判地、门深度带 0.13–0.22 m、`MIN_WALL_AREA=1.0`、最多 5 门 | `material_pipeline.py:101,118-133,167-169,194` | 白墙/斜墙/家具会误分类；v0007/v0008 只剩 3 个 segment（墙/门丢失） |
| 材质高度图 | `*_height.jpg` 存在但**未使用** | `material_engine_adapter.py:194-201` | 少了凹凸细节 |
| 材质版本 | 版本号每进程归零；latest 是整目录拷贝 | `Center_pipeline.py:324,1326-1375` | 版本≠时间顺序 |

### 3.5 前端展示质量

| 项 | 数值 | 位置 | 后果 |
|---|---|---|---|
| 实时 mesh 上限 | 默认 **60,000 顶点**；前端**从不传** `max_vertices` | `Center_pipeline.py:1154`、`views.py:799-802`、`center-realtime-mesh.js:1468` | 网格 10 万–98 万顶点 → 恒 `MESH_TOO_LARGE`，浏览器拿不到实时几何 |
| too_large 成本 | 判断前已 `compute_vertex_normals` + `deepcopy` | `Center_pipeline.py:1218-1239` | 每 0.8 s 白付 ~50–100 ms |
| 材质 GLB 大小 | scene.glb 3.45 MB + 5 段 3.85 MB，版本变整包重下 | `Material/outputs/v0001` | 版本跳变时网络/解析峰值 |
| 位姿轮询 | 80 ms（12.5 req/s） | `realm-imu-tracker.js:9` | 沉浸页 CPU/网络占用 |
| 无 SSE | `get_event_subscriber()` 已实现但前端未用 | `Center_pipeline.py:1547-1563` | 只能轮询 |

---

## 4. 已被证伪 / 不要优先动的项

| 项 | 常见误判 | 实测/代码事实 |
|---|---|---|
| Material 引擎重建 | "每轮 1.95 s" | **实测 0.166 s**（17 张贴图 28.7 MB，暖缓存）；可缓存但收益小 |
| `min_info_trace` | "调大收紧质量" | `info_trace_est = min_info_trace × quality/icp_min_fitness`，判据 `info_trace ≥ min_info_trace` 代数抵消 → **调它无效**（`tracker.py:1623-1626,1691`） |
| odo 逐帧 CSV | "107 列会拖慢" | 0.055 ms/行、2.2 KB/s，**不是瓶颈**（`odo_log.py`） |
| `InMemoryChannelLayer` | "WS 慢" | 只服务手势中继，Center 数据走 HTTP（`settings.py:150-153`、`consumers.py`） |
| tracking 二次质量门 | "把 mapper 饿死" | 已放宽为 `success and icp_estimation!="icp_failed"`（`tracking_worker.py:147-150`） |
| `gpu_icp` 提速 | "换成 tensor ICP 就快" | 本机 **0xC000001D 崩溃**，Center 默认 cpu_rgbd 就是绕它（`Center_pipeline.py:800-802`） |
| 事件队列 | "订阅队列有积压" | 前端未订阅，`put_nowait` 到空队列（`Center_pipeline.py:1547-1553`） |

---

## 5. 优先级建议（按性价比）

### P0 — 不动算法语义就能拿到大收益

> ✅ 2026-11-15 已全部实施（第 1–8 项），实测：白模写盘 4.81 s→0.06 s、MeshFix 5.51 s→0.35 s、轮询流量 8.85 MB→304 B、后处理加冷却。详见 [`P0_CHANGES.md`](P0_CHANGES.md)。

| # | 动作 | 位置 | 预期收益 | 风险 |
|---|---|---|---|---|
| 1 | **白模改 PLY / 只写最新一份 / 去掉 copyfile** | `Center_pipeline.py:1296-1304`、`mapper.py` 保存路径 | OBJ→PLY 实测 **240×**（4.81 s→0.04 s）；每轮省 5–12 s + 几十~几百 MB 写 | 前端/其他工具若只认 OBJ 需同步改 |
| 2 | **抽稀结果按 mesh 签名缓存 + 目标降到 3–5 万面** | `Center_pipeline.py:242-248` | 省 3–10 s/轮（实测 50 万面→15 万面 6.5 s） | 材质细节略降；不要回写 mapper 需求确认 |
| 3 | **MeshFix `save_files=False`，外层只写最新版** | `Center_pipeline.py:280-301` | 省 ~3 s/轮（35–47% 的 elapsed 是转换+双写） | 需要保留可回看版本时改成"按需留档" |
| 4 | **`mesh_update_interval` 5→8~10** | `config.py:536` | 全量 MC 降频，省 integrate 后等待；质量几乎不变 | 预览刷新变慢 |
| 5 | **worker 节流改成真正 debounce（合并 3–5 s 内的版本变化）+ 每轮硬预算** | `Center_pipeline.py:219-233` | 后处理不再连轴转，给 tracker 让出 CPU/磁盘 | 材质更新更"批处理" |
| 6 | **latest-mesh 加版本缓存（签名→payload）+ 未变直接回 `{version}`** | `Center_pipeline.py:1154-1294` | 消除每 0.8 s 的深拷贝/法线/9.5 MB 序列化 | 低 |
| 7 | **前端传 `max_vertices` + 服务端先抽稀再下发**（≤5 万面） | `views.py:799-802`、`center-realtime-mesh.js:1468` | 恢复实时 mesh 显示（质量↑） | 低 |
| 8 | **删 `reset_bounding_box()` 无效调用；关掉或降低 `[RENDER][STATUS]`/`[IMU][DIAG]` 频率** | `renderer.py:178-208` | 渲染线程每帧少 0.2–0.5 ms；日志可读性恢复 | 低 |

### P1 — 参数/门控调优（需要实机 A/B）

| # | 动作 | 位置 | 预期 | 风险 |
|---|---|---|---|---|
| 9 | **先把集成耗时降下来再看 fps**：voxel 0.02 已是质量线，建议先查 integrate 为什么 P95 到 868 ms / max 3 s（是否与后处理抢 GPU/CPU） | `mapper.py` | 提升最直接 | 中 |
| 10 | **tracking 分辨率 640×400 保持，但把 ICP 迭代 20→10~15、max_corr 0.20→0.12** | `tracker.py:196-202` | 跟踪耗时下降、错配减少 | 快动会丢帧；需配 max_trans 一起看 |
| 11 | **IMU 窗口：起点改上一帧 ts、maxlen 8000→2000** | `gemini336l_scanner.py:393-440` | 输入线程省 ~0.1 核、减少 GC | 低 |
| 12 | **帧间隔 >0.5 s 的根因查清**（很可能是 mapping 反压 + 渲染主线程阻塞） | 见 §2.4/2.5 | 让 26% 的帧重新拿到 IMU 保护 | 低（只是查） |
| 13 | **建图跳变门 0.55/22.5 回到 0.15/12 或至少 0.25/15**（A/B 对比重影） | `config.py:554-555` | 减少漂移位姿入 TSDF（质量） | 空洞/缺口↑ |
| 14 | **obs_min_eig_ratio 0.02→0.05**（白墙漂移 vs 误削） | `config.py:331` | 抑制法向漂移 | 开阔结构误削 |
| 15 | **重开 MeshFix 补洞/gap stitch、preset fast→balanced、workers 2→4** | `Center_pipeline.py:287-290` | 网格质量直接提升、可能更快 | CPU 占用↑；过度桥接风险 |
| 16 | **把 ICP 门限（fitness/rmse）与 pose jump 提为 config 字段** | `tracker.py:200-201`、`config.py` | 未来可调，不必改代码 | 低 |

### P2 — 结构性改造（收益大但工程量大）

17. **mapper 侧直接产出低分辨率预览 mesh**（替代 Python 线程抽稀）
18. **抽稀/材质拆成两个 worker 各自节流**，并通过 `get_event_subscriber()` 改 SSE 替代轮询
19. **mesh 快照双缓冲引用**，读不加 mapper 锁；`mapping_queue` 满时 drop-oldest 而不是阻塞 tracking
20. **材质切换改为"只重导变化段 + 原子 rename + 版本清理后台化"**
21. **日志整行拼好一次 write + 定时 flush**（修复撕裂行）
22. **采集侧只转换被消费的帧**（把 SW 对齐/转换下沉到消费端）

---

## 6. 复现命令（本审计用的实测片段）

```powershell
# 1) TSDF 网格抽稀耗时（实测 50 万面 -> 15 万面 6.52 s）
& $py -c "import open3d as o3d,time; m=o3d.io.read_triangle_mesh(r'ALL/Pointcloud2mesh/model/white_v0002.obj'); t=time.perf_counter(); s=m.simplify_quadric_decimation(150000); print(time.perf_counter()-t)"

# 2) OBJ vs PLY 写入差距（实测 4.81 s vs 0.04 s）
& $py -c "import open3d as o3d,time,tempfile,os; m=o3d.io.read_triangle_mesh(r'ALL/Pointcloud2mesh/model/white_v0001.obj'); p=os.path.join(tempfile.gettempdir(),'x.obj'); t=time.perf_counter(); o3d.io.write_triangle_mesh(p,m,write_vertex_normals=True); print('obj',time.perf_counter()-t)"

# 3) Material 贴图注册耗时（实测 0.166 s）
& $py -c "import sys,time; sys.path.insert(0,'ALL'); from Material.material_engine_adapter import MaterialEngineAdapter; a=MaterialEngineAdapter(); t=time.perf_counter(); n=a.register_pbr_styles_from_disk('ALL/Material'); print(n, time.perf_counter()-t)"

# 4) 从日志复算门控统计（success/lost 原因/复位/IMU skip）
Select-String -Path ALL\Pointcloud2mesh\log\log_*.txt -Pattern "\[TRACKER\]\[TRACKING\]|\[TRACKER\]\[FALLBACK\]|imu residual|pose jump reject" -Encoding UTF8 | Measure-Object
```

---

## 7. 审计方法与已知不确定性

- 耗时类指标：`integrate_ms` 等来自管线内置 profile；`total_ms` 在 v2 含等待，**不能当纯计算耗时**；v1/v2 以 profile 是否含 `mesh_full` 字段切分。
- 成功率主口径用 odo 逐帧 `success`（无偏）；日志 `[TRACKER][TRACKING]` 打印有采样偏差（lost 逐帧打、tracking 跳帧打），故加 `~`。
- MeshFix 耗时来自其自带 `timings`（可信）；Material 无内置计时，只能用文件 mtime 配对（P50 4.65 s / P95 33 s，样本 9）。
- 本机 benchmark 在 2026-11-15 21:24–21:35 之间运行，期间用户可能同时在跑管线，**绝对耗时可能偏高**（但 OBJ/PLY 的相对差距 240× 与 PLY 的绝对速度 195 MB/s 稳定）。
- `simplify` 实测 500,351→150,000 面 = 6.52 s（此前子代理估的 26.6 s 偏高，以实测为准）；Material 注册实测 0.166 s（此前估 1.95 s 偏高）。
