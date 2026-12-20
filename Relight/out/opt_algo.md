# Relight 实时重建管线：算法逻辑 / 数据流优化分析

- 分析对象：`Relight/live_scan.py`（主循环 + `pub_loop` worker）、`live_texture.py`、`live_ao.py`、`live_posegraph.py`、`ALL/Pointcloud2mesh/input/gemini336l_scanner.py`、`live_viewer.html`
- 现场窗口：2026-12-18 19:48:36 – 20:03:36 的 900 s 真机扫描（PID 25928 主进程 / 14584 worker，启动参数 `--seconds 900`，默认 `mesh_every=20`、`voxel=0.03125`）。**未 kill 扫描、未开相机、未改主文件**；只写 `Relight/opt/algo/` 与 `Relight/out/opt_algo.md`。
- 证据：`Relight/opt/algo/snap/live_scan_final.log`（最终日志 2884 行）、`meta_final.json`、`mesh_final.bin`、`relight/live_scan.err`（faulthandler 栈，15 次 60 s dump）、`Relight/Log/OrbbecSDK.log.txt`（SDK 只读日志）、`bench_*.out.txt`、`final_log_stats.txt`。
- 说明：`fps=` 行打印的是**从 t_start 起的累计平均**（`frames / (time.time() - t_start)`），不是窗口 fps；下文的“瞬时 fps”由相邻 `f=` 行帧号差 / 2 s 打印周期估算（行间实测 2 s + 单帧耗时，估算略偏高 ~2%）。

---

## 1. 结论摘要（先看）

1. **“22–26 fps”不是本次扫描的真实端到端表现，GPU 也不是瓶颈。**
   - 按 `f=` 行差估算，真实瞬时 fps 分三段：**健康期 24.5（20.0–30.5）→ worker 停摆后主循环独跑 27.5（24.0–29.5）→ 里程计持续回退期 13.5（9.5–15.0）**。累计 `fps=` 最终只跌到 **14.8**（f=13280），远滞后于真实值；`meta.json` 最后写的是 **15.6**。
   - nvidia-smi 采样 100 s：GPU 利用率 **均值 11.4% / 中位 8% / 90 分位 22%**，57/100 个采样 <10%；功耗均值 7 W；显存 1.06–2.33 GiB。**不是 GPU 算力瓶颈**。
   - 相机 SDK 日志显示同一次运行中 color/depth 后端回调稳定 **30.0 fps**（中位 30.0，min 30.0，max 31.6；IMU 200.4 Hz）。**640×400@30 下采集上限 = 30 fps**；当前主循环 13–29 fps 是计算/调度拖慢，且 `_latest` 邮箱只保留最新帧，慢下来就静默丢帧。
2. **发现一次 10 分 38 秒的发布停摆（最严重的缺陷）**：`pub #47` 在 f≈1020（**19:49:30**，meta.frames=1020）写完 `mesh.bin/meta.json` 后，直到 **20:00:08–20:00:11** 才再次更新；期间 `color.jpg` 一直在刷新，但 `mesh.bin/meta.json/ao.bin` 全部冻结。`pub #48` 的 snapshot 字段 `track=8.6 ms, fb=0` 证明它是约 19:49:40（f≈1060）制作、**在 `q_pub` 里排队 10 分钟才被消费的旧快照**。恢复后 3 次发布（#48–50）产出的是积压期间长出的 **365,897 顶点 / 726,206 三角**网格；最后 `live/` 又停在 **20:00:11 / meta.frames=9660**，扫描实际跑到了 13,298 帧。
3. **停摆根因（证据链一致指向）**：worker 的 `pub_loop` 每轮循环**先无上限排空 `q_kf`（关键帧）和 `q_tex`，再取 `q_pub`**（`live_scan.py:531-558`）。`handle_kf` 对每个新关键帧最多试 8 个候选，每个候选做 ORB `match_pose`（PnP+RANSAC）并调用一次整图 `pg.optimize()` GN（`live_scan.py:485-514`）；被拒后只 `edges.pop()`，**没有负缓存、没有尝试预算**，失败后下个关键帧继续重复。本次运行日志出现 **1,934 行 `loop ... rejected`**，仅 **2 次**回环被接受。worker 线程采样为 **1 个线程 99% 单核**；主进程 faulthandler 15 次 dump 中 7 次主线程停在 `live_scan.py:844 legacy_odom(...)`，每次 dump 有 3 个 `multiprocessing/queues.py _feed → _send_bytes` 阻塞（`q_pub/q_tex/q_kf` 管道满、worker 不读）。`q_pub maxsize=1` + `put_nowait` 静默丢弃（985-987 行），所以主循环照常出帧、日志照常 `fps=`，UI 却展示过期网格。
4. **第二大人为/算法损耗：PointToPlane 失败后每帧回退 legacy Hybrid**。f≈3363（约 19:52:5x）起 `track` 中位从 **8.75 ms → 59.6 ms**（+50.9 ms，占总周期 74 ms 的 69%），瞬时 fps 27.5 → 13.5；`live_scan.err` 15 次栈 dump 中 7 次在 844 行 legacy 调用、4 次在 816 行取帧、3 次在 830 行 PointToPlane。`fb` 中位 1.0 并非“每帧都接受回退”：`tim['fb']` 只在 legacy 结果被采纳时 append 1.0（851-852 行），进入过 30 个元素窗口后会永久显示 1.0；`meta.fallbacks=600` 是“被采纳次数”（f=9660 时），实际 legacy **调用**几乎每帧一次（由 track 跳变与栈证实）。lost 仅 40/13298，跟踪多数仍有效，但每帧白付 ~50 ms。
5. **其余确定的浪费**：
   - 主线程同步快照 `mesh=` 每 20 帧一次：**35.5 → 131.6 ms**（4 个 3D 视图 `.contiguous().cpu().numpy()`，`live_scan.py:962-974`），满网格上限 393 MB；离线测 52.6 MB 页锁定页 D2H 6.8 ms、pinned 4.1 ms、Queue feeder 再 pickle 一份 25.1 ms。每 20 帧一次 130 ms 卡顿会让 30 fps 邮箱丢 2–4 帧。
   - `exp` 的 9 次尖峰（**124.9–217.9 ms**，正好每 5 次发布）不是 PNG 编码：离线复现 `PlaneTexturer.export` 在低有效覆盖（valid 0.03–0.38）下 **120–124 ms**，强制全图 EDT 可达 **837 ms**；而 333×330 PNG 编码仅 3 ms、写盘 3 ms。尖峰来自**为 alpha=0 的未观测 texel 做 6 轮 blur + EDT 外推**——在 `t` 模式 `alphaTest:0.5` 下这些像素根本不显示，纯属浪费（跳过可回到全有效时的 ~33 ms）。
   - `classify_mesh` 在 61.7k 顶点快照上 141 ms，其中单次 `open3d.segment_plane` 38.4 ms，每次发布最多做 4 次新平面 RANSAC（≈154 ms 的预算）；大网格 cls=426 ms。已有 track 平面时仍每帧全量 RANSAC。
   - AO：61.7k 顶点 4 射线 306 ms；8 射线 327 ms、16 射线 434 ms——**固定建树开销主导，提升射线数几乎不加时，降射线数也省不了多少**；大网格 366k 顶点达 **1,563 ms**。
   - 网格随扫描时长增长 6 倍：60k → **366k 顶点**后单次发布 MC 896 + cls 407–426 + exp 560 + AO 1563 + win 211 ≈ **3.66 s**，远超 0.8 s 发布周期。最终相机位姿 `cam=(-6.18, 5.92, 0.08)` 已越出固定 TSDF 立方体 `x∈[-5,5], y∈[-2.5,2.5], z∈[-4,6]`，固定包围盒/无 LOD/无滑动窗口的设计无法支撑大范围扫描。
6. **Top 3 建议（按性价比）**：
   - **① 立即做 worker 调度止血**：发布优先 + 关键帧处理设时间预算/候选上限/负缓存 + 回环放到独立低优先级进程；`q_pub` 改“最新快照覆盖”语义并计数丢弃。可消除 10 分钟级停摆和网格无限滞后。
   - **② 里程计回退状态机 + 轻量 legacy**：连续回退时直接走 legacy，跳过每帧 9 ms 的 PointToPlane；legacy 降到 128×80 / 更少迭代或重标 `depth_agree` 门限。预计 track 60 → 25–35 ms，瞬时 fps 13.5 → 22–26。
   - **③ 快照异步化 + 后台任务拆分**：pinned 缓冲 + 侧流异步 D2H + 双/三缓冲，按占用块列表或 shared_memory 传输（去掉 25 ms/52.6 MB 的 pickle）；AO / 纹理导出（跳过无用外推）/ ADE 窗口 / 位姿图移出发布关键路径，publish 进程只做 mesh→轻 classify→写盘。主循环可回到相机上限附近（27–30 fps），发布关键路径典型 <250 ms。

---

## 2. 基线实测

### 2.1 本次 900 s 扫描真实时间线

| 阶段 | 帧号 f | 约时钟 | 现象 |
|---|---|---|---|
| A 健康期 | 1–1020 | 19:48:36–19:49:30 | 发布 #0–47 基本每 ~20 帧一次（28 s 内 35 次，≈1.25 Hz）；track 8.45 ms，fuse 7.95 ms，mesh 35–98 ms/20 帧；回环 2 次成功（kf 4↔26、18↔38，GN 28/70 ms，RE-FUSE 173/231 ms） |
| B worker 饥饿、主循环独跑 | 1068–3311 | 19:49:40–19:52:5x | **无任何发布**；回环拒绝日志 8–16 行/2 s；主循环瞬时 24–29.5 fps；q_pub/q_tex/q_kf feeder 线程阻塞 |
| C 回退 legacy 段 | 3363–13298 | ≈19:52:5x–20:03:36 | `track` 永久跳到 ~60 ms；瞬时 fps 9.5–15.0；worker 仍消费 q_kf 但发布稀疏：#48–50 于 ≈19:59:5x–20:00:11 才出现（#48 是 10 分钟前的旧快照；#49/#50 为 365,897 顶点新快照，fb=597/600）；之后再次无发布，`live/` 冻结在 20:00:11；`done frames 13298 lost 40 elapsed 904.0s` |

关键原始行：
- `f=1020 fps=23.6 | track=8.5 fuse=9.1 mesh=98.4 tex=1.6`（meta.frames=1020，`live/mesh.bin` mtime 19:49:30）
- 20:00:11 meta：`frames=9660 fps=15.6 lost=15 fallbacks=600 verts=365897 faces=726206`；timings `track=63.5 fuse=5.7 mesh=132.1 tex=1.2 fb=1.0 mc=896.1 cls=426.4 exp=560.1 ao=1563.4 extra=1.7 win=211.1`；`pg={kfs:323, loops:2}`
- 最终日志：`lines=2884 pubs=51 rejected=1934`；`done frames 13298 lost 40 elapsed 904.0s`

### 2.2 `f=` 行分段统计（最终日志，`final_log_stats.txt`）

| 段 | 行数/帧范围 | 累计 fps 首→尾 | 瞬时 fps min / 中位 / max | track 中位(p10–p90) | fuse 中位(p10–p90) | mesh 中位(p10–p90) | tex 中位 |
|---|---|---|---|---|---|---|---|
| A 健康期 f≤1020 | 22 / 1–1020 | 2.9 → 23.6 | 20.0 / **24.5** / 30.5 | 8.45 (7.90–9.20) | 7.95 (4.70–9.10) | 56.9 (35.5–98.3) | 1.50 |
| B 停摆期 1068–3311 | 42 / 1068–3311 | 23.6 → 25.8 | 24.0 / **27.5** / 29.5 | 8.75 (8.40–9.60) | 7.40 (6.00–8.20) | 75.05 (68.9–82.5) | 1.70 |
| C 回退期 f≥3390 | 376 / 3390–13280 | 25.6 → 14.8 | 9.5 / **13.5** / 15.0 | **59.60** (57.60–62.70) | 5.00 (3.80–6.70) | **130.40** (99.1–132.1) | 1.20 |

- 注意 A 段 22 行里包含前 60 帧冷启动（f=50 累计 21.3、f=1 fps 2.9）；A 段 12→47 号发布用了 660 帧 ≈27.5 s → 每次发布间隔 ≈18.8 帧，**健康期基本不丢发布**。
- C 段 `fb=1.0` 全程出现，但如上所述 `fb` 只是“接受过回退”的历史列表，不代表比例；`meta.fallbacks=600` 同理。
- 累计 fps 的误导：C 段前 100 多秒累计仍在 20–25，实际已经只有 13–14。

### 2.3 相机实际能力（只读调查，未打开相机）

- `Gemini336LScanner.__init__` 选项（`gemini336l_scanner.py:88-119`）：`width/height`（当前 640×400）、`color_fps=30`、`depth_fps=30`、`imu_hz=200`、`align='hw'`（可选 sw/off）、`min_depth_mm=170`、`max_depth_mm=20000`、`depth_preset='High Accuracy'`。
- `_start` 的 `_pick_video_profile`（165-179 行）按 `(width,height,格式,fps)` 精确请求：color 依次试 RGB/MJPG/YUYV/BGR@color_fps，depth 试 Y16@depth_fps；不匹配则静默回退默认 profile。当前 `live_scan.py:654` 只传 `width=640,height=400,align='hw',depth_preset='High Accuracy'`，fps 用默认 30。
- 本次 SDK 日志（`Relight/Log/OrbbecSDK.log.txt`，12/18 19:48 起 108 个采样）：设备 `Gemini 336L, PID 0x0807, SN CPCA963000SG, USB3.2, FW 1.8.10`；`Try to start stream: Color RGB 640x400 fps 30 → backend YUYV 640x400@30`、`Depth Y16 640x400@30 → backend Z16 640x400@30`；`Color backend frame callback frameRate` 中位 **30.0**（min 30.0 / max 31.6），Depth 同（min 30.0 / max 31.4）；Accel/Gyro 200.4 Hz。日志中启动首秒 31.5 fps 是均值初始化毛刺。
- 因此**当前配置的采集上限 = 30 fps**（33.3 ms/帧）。主循环平均 13–29 fps 时，SDK 回调仍按 30 fps 产出，但 `_latest` 邮箱被覆盖：C 段主循环 13.5 fps → **约 55% 帧被静默丢弃**；A 段 24.5 fps → 丢约 18%。之前 NOTES Round 65/67/68 也记录“关 worker 主循环 29.4–29.6 fps（=采集上限）”。
- 能否 60 fps：**未知，必须枚举 profile**。`StreamProfileList` 支持 `__len__/get_stream_profile_by_index(i)`，`VideoStreamProfile` 有 `get_width/get_height/get_fps` 和 `convert_format_to_string`（见 `pyorbbecsdk.pyi:6196-6280`）。方法见 §7。注意 NOTES Round 60 曾记录 1280×800 彩色 60 fps 约 184 MB/s 把 USB3 管线拖到 10–15 fps；640×400 若 60 fps 带宽约 77 MB/s（RGB 23 + 深度 15 MB/s 翻倍），但当前计算 13–29 fps，**提传感器帧率不是当前优先项**。

### 2.4 主循环每帧时间预算（单位 ms；tex 已包含在 fuse 内，避免重复计入）

| 段 | track | fuse(含 tex) | mesh/20 摊销 | 估算 JPEG80/2 帧 | 已计时合计 | 实测周期 1/瞬时fps | 未计时差额 | 主要构成 |
|---|---|---|---|---|---|---|---|---|
| A 健康期（24.5 fps） | 8.45 | 7.95 | 56.9/20=2.85 | 0.65 | **19.9** | 40.8 | ≈20.9 | 30 fps 采集节拍/邮箱等待、同进程相机回调与 GIL、每 2 帧 JPEG（单线程 1.29 ms）、q_tex 构造（每 4 帧）、q_pub feeder 线程 pickle 大数组、发布帧的 `mesh` 偶发长停顿、轮询 3 ms sleep |
| B 主循环独跑（27.5 fps） | 8.75 | 7.40 | 75.05/20=3.75 | 0.65 | **20.6** | 36.4 | ≈15.8 | 相机 30 fps 节拍 + 错帧/轮询延迟；q_pub 满时 `put_nowait` 立即失败，无 pickle；q_tex 也满丢；回调 Python 约 1.9 ms/帧（30 Hz 占 5.7% 单核）+ `_imu_window` 2.3 ms/被服务帧 |
| C 回退期（13.5 fps） | **59.60** | 5.00 | 130.4/20=6.52 | 0.65 | **71.8** | 74.1 | ≈2.3 | track 占 80.4%（其中 legacy ≈50.9 ms）、fuse 6.7%、mesh 摊销 8.8% —— 预算闭合，纯 CPU 串行瓶颈 |

- 每帧小操作实测（单线程 cv2）：rgb 640×400→320×200 `cv2.resize` **0.08 ms**、depth 最近邻 resize **0.09 ms**、`cvtColor+imencode JPEG80` **1.29 ms**、`rgb.copy()` 0.033 ms、`cvtColor gray` 0.09 ms。它们不是主要耗时。
- **发布帧的同步长停顿**：`mesh` = 4 次 `slice.contiguous().cpu().numpy()`，A 段 35.5→98.4 ms、C 段 99–132 ms，每 20 帧一次。平均只摊 2–6.6 ms，但单帧卡 100+ ms：30 fps 邮箱下每次发布至少丢 2–4 帧，并造成可见的节奏抖动/`lost` 风险；`RE-FUSE`（173–231 ms，回环时 200 ms–1.6 s）同样整段阻塞主循环。
- 快照体积：由快照网格顶点所在 8³ 块估计**下界** `144×112×136 = 2.19 M voxel = 52.6 MB`（tsdf+w+cs+cw）；实际 `weight>0` 还要包含视线方向被雕刻的自由空间块，`mesh` 达 131 ms 说明子体积已接近全网格。全网格 `320×160×320=16.38 M voxel`，四数组合计 **393.2 MB**（65.5+65.5+196.6+65.5 MB）。
- 离线 D2H/pickle（52.6 MB，`bench_ipc.out.txt`）：4×页锁定页 `.cpu().numpy()` **6.8 ms**；pinned 预分配 + `copy_(non_blocking=True)` + 一次 sync **4.1 ms**（1.7×）；`pickle.dumps` **25.1 ms**、`loads` **15.1 ms**、裸 `np.copyto` 6.4 ms。即主线程 D2H 外，** feeder 线程还要再说一遍 pickle（每 52.6 MB 约 25 ms，满网格约 180 ms/次发布）**；主进程线程 CPU 观测与此吻合（见 2.6）。
- 相机回调自身 Python 成本（合成缓冲镜像 `_on_frames`，`bench_capture.out.txt`）：YUYV→RGB **0.55 ms**（BGR→RGB 0.30 ms）、depth frombuffer+copy+mask+copy **1.35 ms**、`_imu_window` 重建 1600 样本窗口 **2.30 ms/次**（含 dict 重建；只在 `get_rgb_and_depth` 服务帧时调用）。SDK 回调在**主进程内**、每 30 fps 都做转换与拷贝（≈1.9 ms×30=5.7% 核），`get_rgb_and_depth` 还在持 `_lock` 时跑 `_imu_window`，与回调抢锁；总 ≈4.2 ms/服务帧，是未计入 `tim` 的成本。

### 2.5 Worker 阶段耗时（`pub=` 行）

**健康期 pub #0–47（48 次；`final_log_stats.txt`）**

| 阶段 | n | 中位 ms | 均值 ms | 最大 ms | 备注 |
|---|---|---|---|---|---|
| mc（整个 `mesh_from_volume`：MC+三线性体素色+稀疏平滑+Taubin+屏幕照片色） | 48 | **160.3** | 185.4 | 1079.8（冷启动） | 前 10 次均值 252，后 10 次均值 170.8；随网格 34k→62k 顶点缓慢上升 |
| cls（`classify_mesh`） | 48 | **67.7** | 106.3 | 1987.7（冷启动 #0） | 第 2 次起 40.7–106.5；与 RANSAC 次数相关 |
| exp（`text.match`+每 5 次 `text.export`） | 48 | 1.8 | 32.0 | 217.9 | **9 次 >100 ms**：124.9/128.2/146.6/176.3/148.9/159.7/165.9/208.0/217.9（恰为 #5,10,15,20,25,30,35,40,45），合计 1476 ms |
| ao（每 5 s 且奇数次发布） | 7 | 227.8 | 230.8 | 276.1 | 均摊 33.7 ms/pub |
| win（ADE 窗口，每 6 s） | 7 | 216.5 | 257.3 | 448.5（首次含载模型） | 均摊 37.5 ms/pub |
| extra（踢脚线） | 48 | 2.5 | 2.5 | 4.0 | — |
| flt（`filter_islands`，每 12 次） | 4 | 18.8 | 20.3 | 25.8 | 均摊 1.7 ms/pub |
| **每 pub 已计时阶段之和** | 48 | **276.9** | 328.6（剔除 #0） | ≈582（剔除 #0 的尖峰） | 不含 `write_rlm`（2.65 MB 写盘）、kf/ORB/GN、`text.update` |

- 健康发布周期 ≈20 帧/24.5 fps = **0.816 s**；典型 worker 负载 277 ms（**34% 占空**），尖峰 ~0.58 s 已逼近周期；再加 `write_rlm` 和每 20 帧一次的关键帧处理（ORB 特征 + 最多 8 候选匹配/优化），一旦有 1–2 个昂贵 GN 就过载。
- **停摆后恢复的 3 次发布（#48–50）**：`#48` 是旧快照（verts=62,125；mc 167.7 / cls 69.1 / exp 1.5 / ao 269.4 / win 243.8 / flt 26.5，已计时和 780 ms）；`#49` 新快照 verts=365,897（mc 897.0 / cls 407.0 / exp 9.0，和 1,316 ms）；`#50` 同网格（mc 896.1 / cls 426.4 / **exp 560.1** / **ao 1563.4** / win 211.1，和 **3,658.8 ms**）。此时每发布周期 20 帧/13.5 fps=1.48 s，单次发布已 3.66 s，**结构性跟不上**。
- 最终 meta 的纹理平面：5 个，尺寸 614×429 / 800×551 / 368×431 / 577×409 / 693×488，有效 texel 比例仅 **16.1% / 10.4% / 5.7% / 4.8% / 3.0%**；分类面数 other 506,808 / wall 181,035 / floor 38,363 / ceiling 0。长时间停摆导致 `q_tex(maxsize=2)` 更新被大量丢弃，覆盖率很差，同时低 valid 让导出外推更贵（exp=560 ms）。

### 2.6 CPU / GPU 占用

| 观测 | 数值 | 说明 |
|---|---|---|
| GPU 利用率（nvidia-smi 1 Hz × 100 s，19:50:05–19:51:45） | 均值 11.4%、中位 8%、p90 22%、最大 69%；<10% 占 57/100 | GPU 远未饱和；周期性 20–32% 脉冲与发布/融合节拍相关 |
| GPU 功耗 / 显存 / SM 频率 | 7.0 W 均值 / 17 W 最大；1058–2334 MiB；375–2370 MHz 抖动（P8–P0） | 低负载下频繁降频，进一步说明不是算力瓶颈 |
| 主进程 25928 进程级 CPU（psutil `cpu_times` 与 WinAPI `GetProcessTimes` 一致） | **1583–1989%（≈16–20 逻辑核）** 持续于 19:52–19:57 采样；上一段 5 s 采样 1897.5% | 32 逻辑核机器，单进程吃掉约 60% 整机核时却只有 ~0.9 核的有效 Python 线程时间 → 强烈提示原生库线程池超订/自旋；需限制线程数验证 |
| 主进程线程级（`GetThreadTimes` 3 s 采样） | 活跃线程合计 **217–221%**：Python 主线程 88–92%，约 36 个 Open3D/Torch 线程各 4–6%，其余 66+ 近 0%；线程数 97–103，约每 0.9 s 有 4–5 个线程生灭 | 与进程级 19 核的差额主要来自短生命周期线程（计时已退出线程仍计入进程总数）；Open3D/Torch/OpenCV 多线程池 + 每帧 cv2 调用的自旋/建池嫌疑最大 |
| worker 14584 | 单线程 **96–114%（≈1 核）**，其余 155 线程空闲；RSS 在停摆时 1.18 GB、后期 0.65 GB（工作集被系统裁剪） | 单核跑满在 `handle_kf` 匹配/GN；说明 worker 需要“拆分”而不是加线程 |
| serve.py 21464 / 本分析基准 | 忽略（0.0% / 短时单线程） | — |
| 整机（psutil 1 s） | 71.5% | 当时包含其他后台负载；不代表只有本扫描 |

> 结论：GPU 利用率 <15%，CPU 侧被**单线程调度结构**（worker 串行 + kf 风暴）和 **legacy odometry** 卡住；主进程存在多线程库超订迹象，建议试 `OMP_NUM_THREADS=4`、`OPENBLAS_NUM_THREADS=1`、`torch.set_num_threads(4)`、`cv2.setNumThreads(2)`、Open3D `set_num_threads`（离线对比后采用），不要把 32 核全部放开。

### 2.7 离线微基准（同机、扫描运行期间，单线程/轻量；`bench_*.py`, `bench_*.out.txt`）

快照：`V=61,706 / F=123,328`，文件 2,652,194 B；顶点范围 min(-2.388,-1.999,0.183) max(1.860,1.482,4.043)，尺寸 4.25×3.48×3.86 m。

| 项目 | 实测 | 解读 |
|---|---|---|
| `mesh_from_volume` 端到端（合成盒状房间体素 144×112×136，输出 146,928 V / 293,848 F） | 首次 332.5 ms，后续 **283.8 / 312.0 ms** | 合成曲面约为快照 2.4× 顶点数，作相对拆解用 |
| └ `skimage.measure.marching_cubes` 仅 MC | **78.4–83.7 ms** | 纯 Cython 单线程，网格越大越贵 |
| └ MC + 三线性体素色 | 187.5 ms（→着色 ≈106 ms） | 8 邻域循环 Python 开销大，可 numba/GPU/向量化 |
| └ MC + 稀疏邻接构建 + 2 轮颜色 + 4 遍 Taubin | 179.3 ms（→建 CSR+平滑 ≈98 ms） | 每次重建都重新建 CSR（e=3F 条）；可 numba 或复用邻接 |
| `classify_mesh`（快照，track=5 个平面，max_planes=4） | 2358.5（首次冷启动）→ **141.4 / 137.1 ms** | 与日志 cls 68–106 同量级（本机同时有扫描/其他负载，偏保守） |
| `classify_mesh`（track=None） | **192.7 ms**（3 次） | 只找到 1 个平面仍 193 ms，说明 GPU/轻量 RANSAC 空间大 |
| `open3d.geometry.PointCloud.segment_plane` 单次（12,869 点，dist=.035，3 采样/220 迭代） | **38.4 ms**（36.1–40.1） | cls 基本由“新平面 RANSAC 次数 × ~38 ms” + 已知面重拟合/面归属组成 |
| `filter_islands` | 592（首含 import）/ **29.9–26.2 ms** | 稳态与日志 18–26 ms 接近 |
| `ao_for_mesh`（61,706 V，max_dist 2.5）rays=4 / 8 / 16 | **305.9 / 327.0 / 433.8 ms** | 4→16 射线只多 42% 时间，固定建 BVH/取法线/numpy 组织占大头；**降射线数救不了 AO，要后台化/缓存/GPU** |
| `PlaneTexturer.export` 5 平面（valid 比例同 meta：0.385/.319/.145/.107/.076） | **119.9–123.8 ms** | 精确复现日志 exp 125–218 ms 尖峰 |
| 同上，全 valid（无填充路径） | **32.8–35.2 ms** | 只做 col=sum/w + RGBA + PNG 编码/写盘 |
| 同上，极小 valid（强制全图 EDT） | **837.2 ms** | 低覆盖/大贴图（800×551）时灾难性 |
| PNG 编码 333×330 RGBA / 800×800 RGBA | 3.0 ms + 写 3.0 ms / 22.5 ms + 写 2.4 ms | 编码不是尖峰主因 |
| 快照 D2H 52.6 MB（4 数组）页锁定页 vs pinned | 6.8 ms vs 4.1 ms | pinned + 异步可省主线程等待，但更关键是块级/增量传输 |
| `pickle.dumps/loads` 52.6 MB vol 元组 | 25.1 ms / 15.1 ms | Queue 路径的隐藏成本；shared_memory 可直接映射零拷贝/零 pickle |

---

## 3. 瓶颈与浪费（按根因）

### P0-A worker 排空顺序 + 回环风暴 → 发布饥饿（10.5 min 停摆）
- 代码：`pub_loop` 531-558 行先 `while True: q_kf.get_nowait()` 全量处理，再 `q_tex`，最后 `q.get(timeout=0.02)`；`handle_kf` 458-529 行对每个 kf 最多 8 个候选（按距离）逐个 `match_pose` → 若 inliers≥30、位移<2 m、角度<60° 且非冗余就直接 `pg.optimize()`；只有成功才设 `cooldown=kf_idx`；拒绝只 pop edge，无“此对已拒”记录，下一个 kf 继续对同一批旧 kf 重试。1,934 次 rejected / 2 次 accepted 即证据。
- 任务优先级全部相同：ORB/回环/贴图/分类/AO/ADE/写盘都在同一 Python 线程。14584 单线程 99% 整场；`pending_kf` 在主进程还能无界增长（939-944 行“不丢关键帧”，但队列满时只重试，不合并）。
- `q_pub maxsize=1` + `put_nowait` 失败 `pass`（984-987 行）：无丢弃计数、无告警；`meta` 仍写旧快照 `frames`。GUI/lead 全部被“fps=23.7 / LIVE”蒙蔽，而 `mesh.bin` mtime 已停 10 分钟。
- `tim['fb']` 同类问题：只记录成功事件，中位显示 1.0 会误导诊断。

### P0-B PointToPlane 持续被拒 → 每帧 legacy Hybrid（track 8.75→59.6 ms）
- 代码 826-861 行：先跑 Tensor PointToPlane（~9 ms），若 `fit<0.25` 或 `agree<0.45` 或 T 无效，再跑 `legacy_odom`（160×100 Hybrid RGB-D，`[10,5,3]` 迭代，日志/栈证明每次 ~50 ms），`depth_agree` 还做一次全半分辨率点变换（~?ms）。从 f≈3363 到结束 376 个 2 s 行全部 `track≈60 ms`。
- 后果：瞬时 fps 从 27.5 掉到 13.5（−51%），相机 30 fps 的 55% 帧被丢；`lost` 只增 40 说明跟踪多数仍可用，只是每帧白付 50 ms。最终相机位姿已跑出固定网格，说明场景/运动条件与静态验收假设差异很大；需要状态机，而不是每帧“先试贵的再试更贵的”。
- 另：`refusion()`（790-813 行）在主线程逐关键帧重积分并做与 fuse 相同的颜色点云 `index_add_`，kfs 越多越慢（NOTES Round 74 记录 1061 kf 要 2.5 s；本次 173/231 ms），且阻塞采集/显示。

### P1-C 主循环同步 D2H 快照 + 队列 pickle（`mesh` 35→132 ms/20 帧）
- 962-974 行用 `blk = weight.view(...).amax((1,3,5))>0` 求占用块，但随后取的是**所有占用块的最小–最大轴对齐包围盒**（`x0:x1 × y0:y1 × z0:z1`），中间的空白块也整块搬运；体素网格 320×160×320 下最坏 393 MB。3D 切片在 x/y 非连续，`.contiguous()` 先做 GPU 内重排再 D2H；四次各自同步，全部在主线程。之后 `q_pub.put_nowait(item)` 的大数组在 feeder 线程 pickle 再复制一遍（25 ms/52.6 MB，且与主线程争 GIL/内存带宽）。
- 每 20 帧的 100 ms 级停顿会直接丢掉 2–4 个相机帧（latest-frame 邮箱），是“平均 fps 看似 25 但实际节奏卡顿”的来源，也拖慢 `q_tex` 等其它工作。

### P1-D worker 关键路径上串行高开销任务 + 尖峰
- 发布路径：`mesh_from_volume`（MC 81 + 着色 106 + 平滑 98 的相对拆分）→ `classify_mesh`（RANSAC 38 ms/次×最多 4 次）→ `text.match/export`（正常 2 ms，每 5 次 125–218 ms；低 valid 更糟）→ `skirting` → 条件 `ao`（228 ms，每 5 s）→ 条件 `win`（217 ms/6 s，首次 448 ms 含 ADE 模型）→ `write_rlm`（写 2.65 MB，网格大时 15.7 MB）。任一长任务都会推迟下一次 `q.get`，叠加 kf 后彻底饱和。
- 366k 顶点时各阶段线性放大：MC 896、cls 426、AO 1563、exp 560、win 211 ms → 3.66 s/次发布，而周期只有 1.48 s（13.5 fps）或 0.68 s（30 fps）。

### P1-E 固定大网格 + 无 LOD/无 ROI + 扫描越长越慢
- 顶点 34k→62k→366k；三角 68k→123k→726k。所有阶段（传输量、MC、三线性色、CSR 平滑、classify、AO、PNG 尺寸、写盘、viewer 解析/JS `colorToLinear` 逐元素 pow）都随顶点/体素数增长；`max_side=800` 只限制了单贴图分辨率，不限制网格量。
- TSDF 固定 `origin(-5,-2.5,-4)`、`320×160×320`（10×5×10 m）；最终 `cam=(-6.175,5.924,0.084)` 已越界。没有滑动窗口/区域 LOD/活动块裁剪，持续扫描 15 min 后大范围场景自然把网格推到 70 万面。

### P2-F Viewer 轮询与重载
- `live_viewer.html:562-593`：`setInterval(poll, 700)`，无 in-flight 保护（异步重叠时可能并发 fetch/rebuild）；每次 poll 都无条件 `fetch('live/meta.json?...')` 并 `camEl.src='live/color.jpg?t='+Date.now()`（即使未变也重新下载/解码，约 37 KB×1.43/s）；`m.time !== lastStamp` 时下载整个 `mesh.bin`（2.65 MB；最终快照 15.66 MB）并 `parseLive`：`buf.slice` 拷贝 5 个数组、`colorToLinear` 对 3nV 元素逐个 `Math.pow`、`computeVertexNormals`、`t` 模式还额外建一份 `underMesh` 照片顶点色几何 → 每版本几十至上百 ms 主线程卡顿，与 700 ms 轮询叠加易错过/抖动；AO 更新（220 KB–1.46 MB）只在 stamp 变化时拉取，extra/window 同理；`tex_*.png` 无按 stamp 增量拉取逻辑（改平面时靠整网格重建）。每 700 ms 才看到新网格，使本已 1 Hz 左右的更新额外增加 ~0.35 s 平均显示延迟。viewer 在浏览器进程，不直接阻塞采集，但会占共享 CPU/GPU 并造成观感卡顿。

### P2-G 采集回调与主循环同进程 + 无帧龄监控
- `get_rgb_and_depth` 以 3 ms sleep 轮询最新 `frame_id`；没有“帧被丢/帧龄”的统计；`mesh/color` 文件没有版本号之外的时间戳；meta 无 `data_age`/`queue_drops`/窗口 fps。回调每 30 fps 做转换+拷贝（≈1.9 ms），`get_rgb_and_depth` 持锁做 `_imu_window`（2.3 ms）；主循环处理变慢不会被告警，只是默默丢帧。

---

## 4. 算法优化手段逐项评估（收益 / 成本 / 风险）

> 收益数字除标注“实测”外均为基于上表数据的**估算**；成本 S≈0.5–1 天、M≈2–4 天、L≈1–2 周（含回归验证）；风险按对现有重建质量验收指标的影响评估。

| 排名 | 措施 | 预期收益（量化估算） | 成本 | 风险 / 代价 | 优先级 |
|---|---|---|---|---|---|
| 1 | **Worker 发布优先调度 + 回环负缓存/预算 + 移出发布进程**：publish 先于 kf；每轮最多处理 1 个 kf 或 80–100 ms 预算；`q_kf` 只保留最新/合并同类；`handle_kf` 候选 8→3、先做 PnP+残差检查再 GN、同一 (idx,kf) 拒绝后写入 negative cache、每个 kf 最多 1 次 GN、失败也冷却 N 个 kf、GN 迭代 14→6–8/window 200；把 PoseGraph/ORB 放到单独低优先级进程（或每 2–3 个 kf 做一次）；`q_pub` 改成“最新快照覆盖”（不超过 1 个待处理版本）+ 丢弃计数日志 | 消除 10.5 分钟停摆与 1,934 次无效 GN；worker 不再被 kf 占满，发布回到 ~1 Hz（健康态）；大网格下也保证不饿死 publish | S–M | 回环接受率进一步下降（本次仅 2/1934，可接受；可稍后放宽 r1 0.15→0.18 或仅对强内点接受）；需保留位姿图正确性回归 | **P0** |
| 2 | **里程计回退状态机 + legacy 提速**：上一帧走了 legacy/agree 持续偏低时，下一帧直接走 legacy（省 9 ms PointToPlane）；legacy 160×100→128×80、迭代 `[10,5,3]`→`[6,4,2]` 或复用上一帧 T 作为初值；重新评估 `depth_agree` 的 0.45/0.30 阈值与 `fit<0.25`（当前大量帧触发 legacy 却仅 600 次采纳，说明门限与实际质量错配）；`depth_agree` 采样减半或 numba | track 59.6 → 估计 25–35 ms；C 段 fps 13.5 → 22–26；减少 3–4 个相机丢帧/帧 | S | 降 legacy 迭代/分辨率可能略降跟踪精度，需用 `lost`、`depth_agree`、RE-FUSE 次数回归；阈值放宽需防漂移 | **P0** |
| 3 | **快照异步化 + 块级/共享内存传输**：pinned 预分配 4 缓冲 + `copy_(non_blocking=True)` 到侧流 + event；主循环不等待，worker 取最近 ready 版本（双/三缓冲）；传输只发实际占用块列表（8³/16³ block indices + 压缩子块/稀疏 voxel）或至少用块列表跳过 bbox 内空洞；`torch.shared_memory`/`multiprocessing.shared_memory` 环形缓冲替代 Queue pickle（numpy `frombuffer` 零拷贝，消费方用 `torch.from_numpy` 直接上 GPU/CPU） | 主线程发布停顿 35–131 ms → 近 0（后台 4–15 ms，pinned 实测 1.7×）；省去 feeder 25 ms/52.6 MB 的 pickle；B 段 27.5 → 28.5–30 fps；A 段去掉发布抖动后约 +1–3 fps；块列表还可把传输量降 30–70%（视空洞比例） | M | 多缓冲/流同步与 `refusion` 期间一致性需仔细处理（版本号 + 完成 event）；shared_memory 生命周期/Windows 清理；块稀疏重组增加解码逻辑 | **P1** |
| 4 | **拆分 worker 优先级**：publish 进程只做 `mesh_from_volume → 轻 classify → 写盘`；独立后台进程做 AO、贴图 export（及 PNG 编码）、ADE window、skirting、PoseGraph/ORB；`q_tex` 更新也放贴图进程本地累积；background 可降优先级/偶发丢帧 | 发布关键路径（当前典型已计时 277 ms）→ 约 230–250 ms，尖峰 0.58 s → <0.35 s；健康期不再因 AO+export+win 偶发叠加超周期；大网格 3.66 s → 关键 ~1.3 s + 后台；CPU 核足够（32 逻辑核，其余空闲） | M | 多进程各持一份网格/位姿的同步与内存（只传必要 numpy，共享内存）；后台结果与主发布版本号需匹配（AO 作用于旧网格需丢弃） | **P1** |
| 5 | **纹理导出去外推 + 脏平面增量**：`PlaneTexturer.export` 中当 `alpha=0` 的 texel 不被 `t` 模式显示时，跳过 6 轮 blur/EDT 填充（或只 debug 开关保留）；只对 `dirty` 平面重新编码/写 PNG；PNG 压缩等级降到 1；更新 `q_tex` 合并最新帧（maxsize=2 → 只留最新，不要每 4 帧都排队） | exp 9 次尖峰 124.9–217.9 → ~30 ms，低 valid 大图 560→~40–60 ms；均值 32→~10 ms；同时改善 `t` 模式贴图新鲜度 | S | 若未来 viewer 用 alpha=0 区域做 feather/回退色，则需保留低分辨率外推或仅在需要时算（目前 `alphaTest:0.5` 不显示，安全）；PNG 压缩等级略增文件体积 | **P1** |
| 6 | **Classify 轻量化**：仅在“已有 track 平面未解释的表面占比高/出现新大平面”时跑新平面 RANSAC（如每 2–3 次发布或残差顶点>阈值才跑，最多 1–2 个新面）；采样 12,869→4,000–6,000 点（`segment_plane` 38 ms 可降到 ~12–15 ms）；把 4 个候选 RANSAC 并行（线程/进程）或自写 numba RANSAC（法线一致 + 法向直方图选种）；已知面重拟合可保持；大网格面归属用分块/向量化 | cls 中位 67.7 → 25–35 ms（−50–60%）；大网格 426 → 150–200 ms；释放 worker 30–40% 单核 | S–M | 采样点减少/降频可能漏掉小平面或让 plane ID 抖动（已有 miss<12 迟滞可缓解）；需用 texture valid 覆盖率回归 | **P1** |
| 7 | **网格生成降本（保拓扑）**：着色 8 邻域循环改 numba/向量化/torch（合成拆解中约占 37%）；CSR 邻接用 `scipy` 一次构建或 numba 邻居聚合，替换重复的 `csr_matrix` 构造；颜色/Taubin 轮次自适应（小变化只 1+2 或仅颜色）；`allow_degenerate` 与 float32 内存布局调优；长期做**脏块/增量 MC**（只在 TSDF/weight 变化的 8³/16³ 块重算 MC，接缝用完整边界块，静止区域直接复用顶点） | mc 160 ms：向量化着色+CSR 预计 −30–40%（~160→100–115 ms）；增量 MC 在稳定场景可省 60–90%，变化大时退化全量；366k 顶点 mc 896→预计 500–600（不含增量） | M–L | 增量 MC 有接缝/非流形风险，会破坏目前 0 边界边/0 非流形验收，需保持“全量 skimage MC”作为周期性校验与回退；numba 首次编译冷启动 | **P1–P2** |
| 8 | **规模治理：自适应 LOD / 体素粗化 / 滑动网格**：当 V 超过阈值（如 150k/250k）时在线框/交互层用采样/简化网格或粗一级 TSDF；全局 `0.03125→0.04`：体素数 ×0.477（−52%）、三角数约 ×0.61；`→0.05`：体素 ×0.244、三角约 ×0.39；固定网格改相机周围活动块 + 滑动窗口/重新居中 | 全链路近似线性降本：0.04 时传输/mc/cls/AO/viewer 解析约 −40–50%；0.05 约 −60%；避免相机移出 `(-5..5,-2.5..2.5,-4..6)` 后 TSDF 失效 | S–M（LOD/滑动窗 M） | 粗体素损失薄结构（窗框/暖气片/管线）与贴图细节；对 r/v/t 视觉验收有风险，建议只做第二 LOD 或默认参数可回退；滑动窗口需迁移权重/颜色 | **P1–P2** |
| 9 | **AO 后台化/时间切片/GPU**：移出发布进程；按顶点分 4–8 块每帧算一块（帧间平滑过渡）或 5 s→10–15 s 且均匀排队；缓存静止区域 AO；GPU 上用 torch/CUDA BVH 或屏幕空间 AO 做预览；不要把射线从 4 加到 16（实测 306→434 ms 且 AO 本身才是要隐藏的延迟） | 移除 228 ms/5 s（健康）与 1,563 ms（大网格）的关键路径阻塞；AO 均摊 <10 ms/发布 | S–M | 交互预览 AO 可能滞后于网格/AO 版本错配需丢弃旧结果；GPU 自写 BVH 成本高；时间切片在快速移动时可能出现 AO 分块亮度接缝 | **P1–P2** |
| 10 | **主循环重叠 odometry 与 integrate/颜色累积**：把 frame N 的 TSDF integrate + 颜色 index_add 放到 CUDA 侧流，与 frame N+1 的采集/CPU odometry 重叠（T_wc(N) 在 odometry 结束时已确定；集成只需与下次读取/refusion 同步）；CPU 端 `rgbd_for_odom` 的双 resize/张量构造可缓存缓冲；`depth_agree` 与 `legacy` 只在需要时算；`torch.from_numpy(rgb).to(dev)` 改 pinned 异步预取（实测 1 MB pinned H2D+alloc 0.13 ms） | 隐藏 fuse 5–8 ms 的大部分（A/B 段约 +1.5–2.5 fps）；C 段 fuse 只有 5 ms，收益小 | M | CUDA 流竞争/内存一致性；refusion 清空 TSDF 需等前一帧 integrate 完成；双缓冲 TSDF 提高显存与复杂度；需 CUDA 图形调试 | **P2** |
| 11 | **线程数治理**：`OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS=1–4`、`cv2.setNumThreads(1–2)`、`torch.set_num_threads(2–4)`、Open3D 线程配置；实测离线各小步骤单线程已足够快 | 主进程进程级 CPU 16–20 核 → 估计降到 2–4 核；减少与 worker/相机回调的缓存与 GIL 争用；A/B 段尾部延迟可能改善 +1–2 fps | S | 某些 Open3D 多尺度 odometry 内部依赖 TBB 并行，限太狠会变慢，需 A/B 测 track p50/p90 | **P1 快速试验** |
| 12 | **相机取帧与处理流水化**：保持 latest-frame 邮箱但降低回调成本（预分配缓冲、避免 `depth.copy` 两次、`_imu_window` 移到主线程且只对窗口内增量维护或 numba、持有锁时不重建）；main 轮询 sleep 3 ms 改 event/条件变量；记录 `provider_fps`、`served_fps`、`dropped_frames`、`frame_age_ms` | 回调 1.9 ms/帧 + `_imu_window` 2.3 ms/服务帧 → 预计省 2–4 ms/帧（≈+1–2 fps 在 30 fps 边缘时减少掉帧）；提供真实采集上限/丢帧证据 | S | 改动 scanner 需真机回归（目前不要与扫描同时占相机）；`_imu_window` 目前未被主循环使用（pkt['imu_samples'] 没消费），可完全跳过或惰性计算 | **P1（低风险部分）** |
| 13 | **Viewer 推送 + 平滑显示**：700 ms 轮询改 SSE/WebSocket 或至少 `meta` 推送 + in-flight 保护；`color.jpg` 只在 mtime/版本变化时重载或直接 MJPEG/H.264；`mesh.bin` 用版本号 + 增量顶点缓冲/GPU 端 patch，避免每次全量重建 `colorToLinear`（可让后端直接写线性色或 WebGL shader 里解码）；新版本淡入/旧版本几何用最新位姿重投影；`t` 模式 `underMesh` 懒创建；`document.hidden` 暂停 | 观感从 1 Hz 跳变 + 0.35 s 轮询延迟 → 网格版本淡入平滑、相机/轨道运动 30–60 fps；减少 2.65–15.7 MB 整包重载与主线程卡顿；每版本延迟少约 0.35 s | S–M | 不改善重建正确性/追踪；旧网格按新位姿重投影在回环 RE-FUSE 后会错位（需版本 pose 匹配、突变时直接切换不插值）；增加前端代码复杂度 | **P2** |
| 14 | **对 fps 不足的插帧/外推**：(a) 2D 相机视图像素插帧/光流合成（rAF 60 Hz，仅提升 c 模式流畅度，1–2 帧延迟）；(b) 网格版本间顶点对应 morph 或交叉淡入（需同拓扑，仅稳定期可行）；(c) 用最新 T_wc 对上一帧网格做 SE(3) 刚体重投影，让视图跟随相机/物体运动，直到新网格到达；(d) 光流/位姿外推生成中间帧位姿并插入 TSDF（**不推荐**：会虚构几何，增加漂移） | (c) 让 0.8 s 延迟在视觉上消失（视角运动跟手）；(a)/(b) 提升观感连续性；**均不提高真实重建更新率/精度** | (c) S–M；(a)/(b) M–L | 重投影在动态场景/回环前后会重影；插值/淡入可能掩盖几何错误但不修复；不要用插帧数字冒充端到端重建 fps | **P2（体验优化）** |
| 15 | **事件驱动发布 + 异步流水线整体重构**：主循环只做 capture→track→integrate（GPU 侧流），后台 transfer 线程监听脏块计数/时间触发快照；worker 拆成 mesh 进程与 AO/tex/posegraph 进程；mesh 频率与体积自适应（变化小降频、回环/大位移立即发布）；`refusion` 也放到复制出的 TSDF 异步做再交换指针 | 主循环稳态目标 30 fps（相机上限），发布 p95 延迟 <0.8 s，回环不再卡顿；CPU 主进程占用降到 2–4 核 | L | 大改，需要版本化 TSDF/快照、错误恢复和一致性验证；建议按 1–4→3→4→15 分步落地，每步有 KPI 回归 | **P2 终局** |

**“只重算脏块/增量 MC”单独说明**：本管线 TSDF 每次 integrate 只改视锥内 8–16 块，静止场景大部分表面不再变化；按块哈希/版本号对比，把表面块分为“干净（复用上版顶点/三角）”和“脏（重算 MC）”，脏块向外扩 1 voxel 并固定边界以缝合。收益上限最高（稳定期 MC 及后续着色、平滑、AO、分类、写盘、传输全可降 60–90%），但代价是要写块拼接/顶点去重/边界一致性，且目前验收把“0 边界边、0 非流形”当硬指标（Round 86/98）；建议放在 P2 并保留定期全量重建做对账。短期更稳的是 numba 着色/CSR + 传输块列表 + 后台拆分。

**“体素 0.03125 改粗/细”**：粗到 0.04/0.05 是全局成本最省的一刀（体积项 2.1×/4.1×，表面三角 1.6×/2.6×），但窗户框/暖气片等薄结构会丢失（Round 86/94 已指出天花板/窗框/暖气是难点），建议只用于 preview LOD 或上限阈值触发，不作为默认精度；改细 0.025 会让体素和三角 ×2 以上，只会把发布周期从 0.8 s 推到 2 s+，当前不可取。

**“半分辨率关键帧回环频率”**：关键帧已是 320×200 半分辨率、每 20 帧一个，ORB 600 特征；瓶颈不在特征提取本身，而在**每 kf 最多 8 候选 × 完整 GN 无预算**。候选 8→3、特征 600→300、每 2–3 个 kf 做一次回环检测、`cooldown` 对所有尝试生效，已足够把回环 CPU 从 ~100% 单核降到 <20%；ORB 只在与 `q_pub` 解耦的独立进程跑最稳。

**“fps 不够时的插帧（运动补偿/光流/位姿外推）”代价**：若指真实重建，插帧只是观感：2D 光流合成需前后帧与场估计（每帧 2–5 ms GPU/CPU，遮挡处破损），只对 c 透传视图有意义；3D 侧唯一低风险的是“版本 pose 差刚体重投影 + 新旧网格交叉淡入”，代价是回环后需检测跳变并硬切、动态物体不适用；拿位姿外推去喂 TSDF 会引入假表面与漂移，不建议。真正该做的是把主循环/worker 提升到真实 26–30 fps + 至少 1.25 Hz 发布，显示层再做插值。

---

## 5. 推荐路线（按顺序、可验收）

### 第 0 步（P0，当天可做，先止血）
1. `pub_loop` 调度：每轮先非阻塞 `q.get_nowait()`/最后处理发布；关键帧处理加 `budget_ms=80` 与每轮 ≤1 个 kf；`handle_kf` 候选上限 8→3、加入 `rejected_pairs` 集合、每个 kf 最多 1 次 `pg.optimize()`，失败也 `cooldown=kf_idx`（如每 8 个 kf 才允许再次尝试）；`q_kf` 满时丢最旧（或合并）而不是让 `pending_kf` 在主进程无限累积。
2. `q_pub` 改“最新快照覆盖”槽（或共享内存单槽 + Sequence lock），丢弃计数写日志/meta；对 `last_pub` 设 watchdog（主循环或 serve.py 发现 `meta.time` 超过 3 s 未更新就在 viewer 显示“STALE”并打印告警）。
3. 里程计状态机：记录 `legacy` 使用率；连续 N=3 帧走 legacy 时下一帧直接跳过 PointToPlane；legacy 可选 128×80 + `[6,4,2]` 迭代（A/B 对比 `lost`、`track`、回环次数）；单独记录 `tensor_ok/legacy_calls/legacy_accepted`，不要再用会被历史污染的中位数 `fb=1.0`。
4. 指标修正：`fps` 改最近 30/60 帧窗口；每阶段加 p50/p95/max、`pub_age_s`、`q_pub_drops`、`kb_dropped`、`frames_capture/served/dropped`、`fallback_rate`；meta 写入 `snapshot_frame` 与 `snapshot_wall`。

### 第 1 步（P1，1–2 天，高回报）
5. 快照异步化：pinned 4 缓冲 + CUDA event/侧流异步 D2H；三缓冲版本号；主循环在 `frames%mesh_every==0` 只“请求快照”，不阻塞；为简化可先只做 pinned+异步+双缓冲（不改传输格式），预期 `mesh` 卡顿 35–131 ms 从主线程消失；随后把传输改为占用块列表/子块或 shared_memory 环形缓冲，消除 Queue pickle。
6. Worker 拆分：立即把 `text.export` 的外推填充跳过（`alpha=0` 不需要颜色）、PNG 压缩 1、仅脏平面导出；把 AO/窗口/踢脚线/PoseGraph 移到独立后台进程或至少独立线程 + 优先级，发布进程只做 mesh→轻量 classify→写盘；AO 由 5 s 一次改时间切片/更稀。
7. `classify_mesh`：track 平面覆盖足够时跳过新 RANSAC（每 2–3 次发布或残差阈值触发）；采样点 12,869→5,000；每轮最多 1–2 新面。
8. 线程数治理快速 A/B（`OMP_NUM_THREADS=4, OPENBLAS=1, cv2.setNumThreads(2), torch.set_num_threads(4)`），观察主进程 CPU 从 16–20 核降到个位数且 `track/fuse` p50/p90 不变差。

### 第 2 步（P1–P2，1 周内）
9. `mesh_from_volume`：numba 三线性着色 + numba CSR/邻居平滑，或缓存/复写稀疏邻接；可选 `mesh_every` 自适应（顶点>150k 时 30 帧、变化小降频并用 viewer 淡入补平滑）。
10. 规模与网格自适应：相机周围活动块/滑动 TSDF 窗口（解决越界与全图扫描增长）；`V>150k` 时启用简化 LOD 给 viewer/AO/贴图，或参数 `--voxel 0.04` 做可选预览档；对 viewer 用简化网格 + 贴图/重光照分层。
11. CUDA 流重叠 integrate 与下一帧 odometry；回调瘦身（`_imu_window` 惰性化、去重复 copy、pinned H2D 预取）。

### 第 3 步（P2，架构升级）
12. 脏块增量 MC + 增量 AO/classify/写盘 + WebSocket 增量顶点缓冲 + 版本淡入/位姿重投影；事件驱动发布；GPU AO/classify 视需要再上。
13. 相机 60 fps/其他 profile 枚举与压测放到主循环能稳定 ≥28 fps 之后再做。

### 验收 KPI（建议）
- 真实窗口 fps（每 2 s 窗口）：正常回退率 <5% 时 ≥28 fps（640×400@30 相机上限的 ≥93%）；回退态 ≥22 fps。
- 发布间隔：900 s 内 **最大 `pub` 间隔 <1.5 s**（当前 638 s）；`snapshot_frame` 与当前 `frames` 差 <40 帧；`data_age_s` p95 <1 s。
- worker 单次发布关键路径 p95 <0.8 s（366k 顶点下 <1.5 s 或触发 LOD）；`kf` 处理单核占用 <25%。
- `q_pub_drops/mesh_skips/track_fallbacks` 可观测；主进程 CPU <4 核（线程治理后）；GPU 利用率仍 <50%。
- 质量回归：Round 86/98 的 0 边界边/0 非流形、覆盖、亮度、`t` 有效 texel 等指标不退化（新增 LOD/增量 MC 必须用全量结果对账）。

---

## 6. 相机 profile 枚举与采集上限短测方法（本次未执行、未开相机）

只在确认没有 `live_scan.py` 占用相机时，用独立短 subprocess（≤10 s）执行：
```python
# Relight/opt/algo/enum_camera_profiles.py  —— 仅当相机空闲时运行；不要与 live_scan 同时
from pyorbbecsdk import Pipeline, OBSensorType, convert_format_to_string
pipe = Pipeline()
for name, sensor in (("COLOR", OBSensorType.COLOR_SENSOR), ("DEPTH", OBSensorType.DEPTH_SENSOR)):
    lst = pipe.get_stream_profile_list(sensor)
    for i in range(len(lst)):
        p = lst.get_stream_profile_by_index(i)
        vp = p.as_video_stream_profile() if hasattr(p, "as_video_stream_profile") else p
        try:
            print(name, i, vp.get_width(), vp.get_height(), "fps", vp.get_fps(), convert_format_to_string(vp.get_format()))
        except Exception as e:
            print(name, i, "non-video profile", e)
pipe = None
```
- 本次未执行原因：任务要求先询问；且扫描期间相机独占。SDK 日志已足以证明**当前 profile（640×400 RGB/YUYV 30 + Depth Y16/Z16 30）实际稳定 30.0 fps**，所以即便枚举出更高 fps，当前计算侧也吃不下。
- 若未来拿到 60 fps：重新核算 USB 带宽（color RGB 640×400×3×60≈46 MB/s + YUYV 后端 640×400×2×60≈30.7 MB/s + depth 15.4 MB/s，合计 ~77 MB/s 在 USB3.2 内，但硬件对齐与 ISP 是否支持 640×400@60 只能枚举确认；NOTES Round 60 记录过 1280×800@60 把 USB3 拖到 10–15 fps 的教训）。只有主循环处理时间 <16.7 ms 且 odometry 稳定时，60 fps 才值得开。

---

## 7. 交付物与复现

| 文件 | 内容 |
|---|---|
| `Relight/out/opt_algo.md` | 本报告 |
| `Relight/opt/algo/bench_micro.py` → `bench_micro.out.txt` | MC/着色/平滑拆解、classify/RANSAC、filter_islands、AO rays 4/8/16、PNG 编码、主循环小操作 |
| `Relight/opt/algo/bench_export.py` → `bench_export.out.txt` | `PlaneTexturer.export` 在 meta valid 比例/全 valid/极小 valid 下的耗时与 PNG/写盘拆解 |
| `Relight/opt/algo/bench_ipc.py` → `bench_ipc.out.txt` | 52.6 MB 子体积页锁定页 vs pinned D2H、pickle.dumps/loads、memcpy、pinned H2D |
| `Relight/opt/algo/bench_capture.py` → `bench_capture.out.txt` | 不开相机的回调镜像成本：YUYV→RGB、depth mask+copy、`_imu_window` |
| `Relight/opt/algo/final_log_stats.txt` | 最终日志分段统计、worker 阶段统计、events、final meta |
| `Relight/opt/algo/snap/` | 扫描快照：`mesh.bin/meta.json/ao.bin`（19:49:30，用于基准）、`live_scan_final.log`、`meta_final.json`、`mesh_final.bin`（20:00:11） |
| `Relight/opt/algo/bench_*.py` 复现 | `%USERPROFILE%\anaconda3\envs\graduation-cu124-o3d\python.exe Relight\opt\algo\bench_micro.py`（其余同名） |

> 备注：bench 均在本机扫描同时运行、单线程/短时执行（各 1–8 s，GPU 峰值仅小张量 52.6 MB），与扫描/其他后台负载有轻微互扰，绝对值以同段日志为准；AO 射线数 4/8/16 的均值同为 0.738 是因为同一 mesh/种子下不同射线数的遮挡率舍入，不影响耗时结论。快照网格与最终网格分别来自 19:49:30（61,706 V）和 20:00:11（365,897 V），中间 10.5 分钟冻结及大网格数据均在 `live_scan_final.log` 与 `meta_final.json` 可复核。
