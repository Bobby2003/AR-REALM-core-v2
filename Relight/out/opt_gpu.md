# GPU / 硬件（指令集）路线探索报告（Relight 实时重建管线）

> 角色：优化小组「GPU / 硬件」探索者。只做离线分析 + 原型验证，未改 `live_scan.py / live_viewer.html / serve.py`，未开相机，未干扰正在运行的扫描进程。
> 原型代码：`Relight/opt/gpu/`（`probe_tools.py`、`make_volume.py`、`bench_mc_gpu.py`、`bench_ao_gpu.py`、`mc_tables.py`；测试数据缓存在 `Relight/opt/gpu/_cache/`）。
> 重要口径：标注「实测」的为本次离线微基准/日志统计；标注「估算」的未做独立端到端验证；标注「未验证」的只做了可用性探针。

---

## 0. 结论速览（TL;DR）

1. **GPU 基本空转**：实时扫描期间 `nvidia-smi` 利用率仅 **9–14%**、显存 1.2–1.7 GB；主进程唯一常驻 GPU 工作是 TSDF 积分（`rt3d_tsdf.integrate` 全网格 16.4M 体素 **0.54 ms**，实测）和体素色 scatter。**瓶颈 100% 在 CPU 串行主循环 + 子体积传输 + worker CPU 热路径**，不是 GPU 算力。
2. **主循环热路径（900 s 真机日志实测，中位数/均值/p90/max，ms）**：
   `track 8.6 / 10.7 / 9.6 / 63.5`（后段 fallback 时长飙到 ~60）、`fuse 8.1 / 7.6 / 9.7 / 10.9`、`tex 1.5`、**`mesh(发布) 57.5 / 67.6 / 98.3 / 132.1`**（每 20 帧一次，随体积累积增长，最初 30–37 → 57 → 98 → 132 ms）。fps 前半段 **25.0–25.8**；900 s 末段 `done frames 13298 elapsed 904.0s` = **14.7 fps**（见 §2.3 后段退化）。
3. **最高杠杆 = 把「MC + 顶点色 + 发布传输」搬上 GPU**。本次已写出可运行的 **numba.cuda 版 Marching Cubes 原型**（不需要 MSVC / torch cpp_extension 编译）：
   - **1.5 ms/次**（中位，含清哈希表；45,017 顶点 / 90,088 三角），quiet CPU 上 skimage 同体积 **26.4–47.8 ms**（真机 worker 里 `mc` 162–212 ms，max 1080 ms）→ **~17×（静 CPU）/ 100×+（对真机 worker 口径）**；
   - 拓扑：边界边 **4（0.003%）**、非流形边 **0**、不一致边 **0**，与 skimage(lewiner) 完全同级（skimage: 边界 4、非流形 0）；顶点位置对 skimage-lewiner NN 误差 mean 0.0007 voxel、p99 0 voxel；顶点数 45,017 = skimage-lorensen 45,017；
   - **顺带查明并修复了 `rt3d_mc` 破碎的真因**（3 个 bug：mask 的角点位序与 Bourke 表不一致；edgeVerts 的第 10/11 条边写反；用浮点坐标去重而不是规范边键）→ 旧 kernel「修 3 处即可用」；
   - **GPU 三线性顶点色 0.23 ms**（numpy 版 **195 ms**，max|diff| 6e-8）；
   - 因此每次发布只需传 **V/F/C ≈ 1.8 MB（45k 顶点）～2.4 MB（60k 顶点）**，而不是现在 62–74 MB 体素子体积（且随 bbox 增长，最坏 459 MB）。
4. **次高杠杆 = fuse 段瘦身**：TSDF kernel 本身仅 **0.54 ms**，`fuse` 8.1 ms 里 ~7.5 ms 是 torch 逐帧小算子/多次 H2D/布尔索引同步。建议合并为「深度+颜色 → TSDF/权重/颜色累积」单 kernel，输入常驻 pinned buffer 异步 H2D（估算 8.1 → ~1.5–2.5 ms，实测依据：0.54 ms integrate + 0.23 ms 顶点色 + 65.5 MB pinned D2H 9–12 GB/s）。
5. **GPU AO（TSDF 光线步进）**：速度实测 **3.2 ms（4 ray）/ 10.7 ms（16 ray）/ 20.0 ms（32 ray）** vs `live_ao.ao_for_mesh` CPU **179 ms（4 ray）/ 223 ms（16 ray）**（~55×），但本次朴素 TSDF 步进**质量不达标**（mean AO 0.970 vs CPU 0.806；与 CPU-4ray 相关仅 0.20–0.38）：TSDF 只存 ±trunc(6 cm=2 voxel)，远处遮挡体在网格里是「未观测=+1=自由」，光线直接穿过。**不能直接替换**，需要先用完整占据/距离场或 GPU BVH 才能用于生产；AO 在 worker 侧，优先级低于主循环。
6. **不推荐优先级**：Open3D CUDA odometry 本机**可运行但没更快**（合成数据 7.82 ms vs CPU 8.5 ms，且未验精度）；cuPy/pycuda/OpenCV-CUDA/Open3D CUDA RaycastingScene 均不可用；TensorRT 未装。
7. **最优硬件路线排序（推荐执行顺序）**：
   **P0 ①** GPU MC + GPU 顶点色（修好的 `rt3d_mc` 内核重编译，或 numba.cuda 版）→ 发布只传 V/F/C，主循环 `mesh` 段 57–100 ms → ~2–4 ms（估算）+ worker `mc` 170–900 ms → ~2 ms；同时消除「bbox 随扫描面积膨胀」的悬崖。**P0 ②** fuse 单 kernel + pinned 异步输入（8.1 → ~2 ms 估算）。**P1 ③** worker 侧：`PlaneTexturer.export` 1.7 s 尖峰、PNG 编码与 AO 移到 GPU/降频；AO 若要用 GPU，需改为「GPU 网格 BVH」或在扩展 TSDF 基础上做。**P2 ④** 主循环剩余 ~15 ms 未计入开销（抖动/取帧/拷贝/IMU/JPEG）先加分段计时再动。**P3 ⑤** odometry 自研 CUDA 点对面 ICP（`rt3d_pose2` 路线）——成本/风险最高，最后做。
8. **650 字以内数字版总结见 §8**。

---

## 1. 现状：代码热路径与「GPU 空转」证据

### 1.1 主进程（每帧，`live_scan.py`）

| 行号 | 代码 | 实测/说明 |
|---|---|---|
| 815–822 | `sc.get_rgb_and_depth()`（后台抓帧线程 `_latest` 轮询，3 ms 间隔；`gemini336l_scanner.py:598–617`） + `rgb.resize/depth.astype(uint16)` | 相机 29.96 fps（由日志 `[IMU][DIAG] frame=927→969, ts 2714572442→2715974109us = 42 帧/1.4017 s` 算得），一个相机周期 33.3 ms；主循环却 40 ms/帧 → 主循环算力不够，相机在等主循环 |
| 664–686, 824–862 | `rgbd_for_odom()`：2×`cv2.resize`+`astype(float32)`+o3d Tensor/Image；`o3d.t.pipelines.odometry.rgbd_odometry_multi_scale(PointToPlane)`（320×200，三级）CPU；`depth_agree` numpy | `track` 中位 8.6 ms（前半段；后段 fb 触发时 ~57–61） |
| 863–886 | `fuse`：`torch.from_numpy(depth).to(dev).float()`（pageable H2D 512 KB）→ `rt3d_tsdf.integrate(...)` → 体素色：`d_m[::2,::2]` 布尔掩码 + `torch.stack` + `floor` + 6×比较 + `rgbt = torch.from_numpy(rgb).to(dev)[::2,::2][val][inb]...`（pageable H2D 768 KB）+ `col_sum.index_add_` + `col_w.index_add_` + 多次 `bool(...any())` 同步 | `fuse` 中位 8.1 ms；其中 `rt3d_tsdf.integrate` 本身实测 **0.54 ms**（见 §4.4）→ 其余 ~7.5 ms 全是 torch 逐帧开销/同步 |
| 887–903 | 每 4 帧：numpy 全点投影 `Pc2/Pw2` → `q_tex.put_nowait` | `tex` 中位 1.5 ms |
| 945–948 | 每 2 帧：`cv2.imencode('.jpg')` + `buf.tofile(color.jpg)`（主线程写盘） | 未单独计时（估算 1–2 ms/次，每 2 帧一次） |
| 949–987 | **发布**：`weight.view(...).amax(dim=(1,3,5))>0` + `torch.nonzero`（GPU→CPU 同步取 N×3 块索引）+ `bmin/bmax` + 对 `tsdf / weight / col_sum / col_w` 做 `view(nx,ny,nz)` 三维切片 → `.contiguous()`（GPU 拷贝）→ `.cpu().numpy()`（4 次 pageable D2H，同步）→ 组装 `('vol', …, snap, rgb, depth, T_wc)` → `q_pub.put_nowait`（mp.Queue 后台 feeder 线程再 pickle；`q_pub maxsize=1`） | `mesh` 中位 **57.5 ms**，均值 67.6，p90 98.3，max 132.1；早期（体素少）30–37 ms，随占用 bbox 增长到 57→98→132 ms |
| 790–813 | `refusion()`：loop closure 后全部关键帧重积分（GPU）+ 颜色 index_add | 日志 `RE-FUSE loop [18, 38]: 39 kfs in 231 ms` |
| 931–944 | 每 20 帧：关键帧 `rgb/depth` resize(320,200) 副本 + 入 `q_kf`；`pending_kf` 逐条 `put_nowait` | 小开销，但 feeder 线程 pickle `q_kf` 与 `q_pub` 争 GIL |

**时间账**：主循环 40 ms/帧（25 fps）；已计时中位数合计 `track 8.6 + fuse 8.1 + tex 1.5 + mesh 57.5/20≈2.9` ≈ **21.1 ms**，加 JPEG ≈ 22 ms → **约 15–18 ms/帧 未计入**（分布尾部/均值>中位数：`track` mean 10.7、`mesh` mean 67.6；`get_rgb_and_depth` 轮询等待、`np.asarray/astype/copy` 每帧约 2 MB 拷贝、`_imu_window`、feeder 线程 pickle 与大对象分配/page fault、Python GC、worker 线程抢占 CPU 与内存带宽）。**建议下一步在主循环加分段计时（含相机等待、包处理、JPEG、keyframe、feeder pickle）取 mean/p95**——本次未改动 `live_scan.py`，无法在线插桩。

### 1.2 worker 进程（`pub_loop`，独立进程，非直接限速但决定「发布是否被丢弃 / 网格新鲜度 / CPU 竞争」）

| 行号 | 代码 | 日志实测（900 s，median / mean / p90 / max, ms） |
|---|---|---|
| 379–436 `mesh_from_volume` | skimage `measure.marching_cubes`（约 26–48 ms 静 CPU，实测本节 §4.1；真机 worker 里 145–300+）+ numpy 8 角三线性色循环（**实测 195 ms**，静 CPU/2.2M 体素）+ scipy.sparse 颜色 2 轮 + Taubin 4 次稀疏 matmul + 屏幕照片投影着色 | `mc` **169.4 / 213.0 / 212.4 / 1079.8**；`flt`(filter_islands, 每 12 次) 19.3 |
| 104–226 `classify_mesh` | 已知平面重拟合（numpy cov/eigh，逐点 `V@n+d`）+ Open3D `segment_plane`（最多 4 个新平面，每个 220 次迭代、≤15000 点）+ `add_plane`（百分位、均值）+ 面级重投影打分（`cen @ n` 等） | `cls` **68.4 / 117.8 / 92.6 / 1987.7** |
| 131–166 `PlaneTexturer.update` | 每 4 帧一次（q_tex），numpy 对每个平面做 `Pw@n+d`、`bincount` ×4 | `tex`（主循环侧计时）1.5；worker 内 update 未单独计时 |
| 169–217 `PlaneTexturer.export` | 每 5 次发布：最多 6 个平面，col/valid 计算 + 6 轮 `cv2.blur` 扩散 + distance_transform + `cv2.imencode('.png')` + 写盘 | `exp` **1.9 / 41.3 / 165.9 / 560.1**（Round 85–90 日志曾见 1.7 s 尖峰） |
| `live_ao.ao_for_mesh`（`live_ao.py:14–46`） | Open3D CPU `RaycastingScene` 建三角面 + 法线 + 4 ray/顶点 cosine-weighted | `ao` **252.3 / 383.1 / 1563.4 / 1563.4**（每 5 s 一次；实测静 CPU 179 ms/4 ray、223 ms/16 ray） |
| `detect_windows`（ADE Parser + ndimage.label） | 每 6 s 一次 | `win` **216.5 / 250.7 / 448.5 / 448.5** |

`q_pub` 只保留 1 个待处理项：worker 任一慢步骤叠加都会让主循环 `put_nowait` 抛 Full 丢发布，或让 feeder 线程持 GIL/内存不释放；`mesh` 段 57–130 ms 的 spike 与 worker 的 `mc/exp/ao` 尖峰同时出现（日志多行 `mc=207.9… ao=276… exp=176.3`）。

### 1.3 日志实证：900 s 扫描性能与「后段退化」

- 日志统计（`Relight/live_scan.log`，51 条 `pub`、441 条 `f=` 行）：`track 8.6/10.7/9.6/63.5`、`fuse 8.1/7.6/9.7/10.9`、`tex 1.5/1.5/1.7/1.7`、`mesh 57.5/67.6/98.3/132.1`、`mc 169.4/213.0/212.4/1079.8`、`cls 68.4/117.8/92.6/1987.7`、`exp 1.9/41.3/165.9/560.1`、`ao 252.3/383.1/1563.4/1563.4`、`win 216.5/250.7/448.5/448.5`、`flt 19.3`、`extra 2.5`。
- fps：`f=50 → 21.3`；`f=164 → 25.7`；`f=2001 → 25.1`（track 9.1 / fuse 7.8 / mesh 74.5）；末段 `f=13280 → 14.8`（track 60.8 / fuse 5.5 / mesh 131.5 / tex 1.3 / fb 1.0）。
- **后段退化（重要，非 GPU 问题）**：从 `f≈3363–3390` 起日志出现 `fb=1.0` 且 `track` 从 8.6 ms 跳到 **56.6–60.8 ms**，`pub ... fb=597`（9 分钟累计 597 次 fallback），网格膨胀到 **365,897 顶点 / 726,206 三角**（mc=897 ms、cls=407 ms），`done frames 13298 lost 40 elapsed 904.0s`。含义：一旦 `PointToPlane` 的 `fit<0.25 or agree<0.45` 持续不满足，主循环每帧都跑 `legacy_odom`（Open3D 旧版 Hybrid，~55 ms/帧）+ 网格暴涨 → fps 25 → 14.8。GPU 路线救不了这一条，但 GPU MC 可显著缓解「网格变大 → mc/cls/传输线性恶化」的恶性循环；**odometry 触发条件/回退策略本身需要另一条线排查**。
- 扫描运行期间 `nvidia-smi`：`utilization.gpu 4–14%`、显存 0.9–1.7 GB / 8 GB（RTX 4060 Laptop 8 GB，sm_89，24 SM）。

---

## 2. 本机硬件 / 指令集工具盘点（实测）

| 项 | 实测结果 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，CC **8.9**（sm_89），24 SM，8 GB；`torch.cuda.is_available()=True` |
| CPU / RAM | i9-13980HX **24 核 / 32 线程**，32 GB（扫描运行时仅剩 ~5.9 GB 空闲） |
| Python 环境 | `graduation-cu124-o3d`：Python 3.10.20；**torch 2.6.0+cu124**；**open3d 0.19.0**；**numba 0.65.1（`numba.cuda` 可用，cc (8,9)）**；skimage 0.25.2；scipy 1.15.3；numpy 2.2.6；cv2 4.13.0；onnxruntime 1.23.2；pybind11 2.13.6 |
| **cuPy / pycuda / cuda-python / TensorRT** | **均未安装**（`ModuleNotFoundError`） |
| **OpenCV CUDA** | **不可用**：`cv2.cuda.getCudaEnabledDeviceCount() = 0`，build 信息无 CUDA 项（只有 OpenCL） |
| **Open3D CUDA** | Tensor 设备 `o3d.core.Device("CUDA:0")` 可用；**tensor RGB-D odometry 在 CUDA 上可运行**（见 §4.6）；**`RaycastingScene` 仅 CPU/SYCL**：传 CUDA tensor 给 `add_triangles` 直接报 `Tensor has device CUDA:0, but is expected to have CPU:0` → **GPU AO 不能用 Open3D 光线求交** |
| **nvcc** | `CUDA v12.4, V12.4.99`（`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe`） |
| **MSVC / cl.exe** | 已装 VS 2022 Community 17.13（`...\2022\Community\VC\Tools\MSVC\14.43.34808\bin\Hostx64\x64\cl.exe`，旧缓存 build.ninja 的链接器就是它）+ BuildTools 17.14；但 **cl.exe 不在 PATH**。本次未做 nvcc 直编测试（时间用于 numba 原型）；numba.cuda 路线已证明**完全不需要 MSVC**、首启 JIT 编译 0.5–1.3 s（可用 `cache=True` 落盘） |
| 已有 torch 扩展缓存 | `%LOCALAPPDATA%\torch_extensions\torch_extensions\Cache\py310_cu124\`：`rt3d_tsdf`、`rt3d_mc`、`rt3d_pose2`（另有旧 `rt3d_mc_wb`、`rt3d_tsdf_wb`、`rt3d_pose`、`gsplat_cuda`）。`rt3d_tsdf.pyd` **可直接 import 复用**，`integrate` 实测 **0.54 ms**（全 16.4M 体素 + sync，min 0.42，20 次）；`rt3d_mc.pyd` 可加载但拓扑坏（根因已查明，§4.1）；`rt3d_pose2.pyd` 未再测（此前验证 ICP 不准） |
| Host↔Device 带宽（实测，65.5 MB 连续拷贝） | pageable H2D **7.15–8.39 ms（~8–9 GB/s）**；pageable D2H **8.0–16.5 ms（4–8 GB/s）**；**pinned 异步 D2H 5.25–7.26 ms（9–12.5 GB/s）**； pinned 内存 `.numpy()` 包装 **0.028–0.113 ms**（零拷贝） |

**结论**：本机可落地的 GPU 手段按「成本/可控性」排序为：① **torch 自带 GPU 算子**（无编译、改动最小）；② **numba.cuda**（零 MSVC 依赖、JIT 秒级、原型已验证，可 `cache=True` 固化）；③ 修好的 `rt3d_*.cu` 用 torch `cpp_extension` 重编译（需 vcvars/短超时，缓存目录已有 ninja 基础设施，风险中等）；④ 手写 nvcc→DLL+ctypes（成本最高，不必要）。

---

## 3. 离线测试数据（原型验证用，无相机）

`make_volume.py`（读只读快照 `Relight/live/mesh.bin` + `meta.json`，不写入 `live/`）：
- 快照网格：V=61,706、F=123,328，世界坐标 bbox 4.25×3.48×3.86 m；映射到 8³ 块网格后 bbox 为 19×15×18 = **5,130 块**（32,000 块中），bbox 体素 **152×120×144 = 2.63M → ×28 B = 73.6 MB**（即当前生产每 20 帧 `.cpu()` 4 个数组的逻辑体量；全网格上限 320×160×320=16.38M → **459 MB**）。
- 用 Open3D CPU 光线投射从快照网格渲出 5 个视角（主位姿 + 左右上下各 8° 虚拟转动）的 640×400 RGB-D（5 帧共 0.55 s），再调用与 `live_scan.py:863–886` 相同的 GPU TSDF 积分与颜色累积，得到真实分布的 TSDF 子体积：**144×120×128 = 2.21M 体素，392,642 个占用体素（17.75%）**，其中占用 8³ 块 1,223 个；4 个数组 float32 共 **61.9 MB**。`_cache/vol.npz`（未观测体素 weight=0）+ `_cache/frames.npz`（含一对已知 1.5° 转动 + 1.2 cm 平移的 RGB-D 帧）。
- 说明：这只是「从快照重建的近似体积」；真机当时体积可能更大（mesh 61.7k 顶点对应 bbox 2.63M 体素 ≈ 74 MB，与日志 `mesh 98 ms` 一致；后段 366k 顶点时更大）。

---

## 4. 原型与微基准（实测）

### 4.1 GPU Marching Cubes：`bench_mc_gpu.py`（numba.cuda）

**算法**：每线程一个立方体；读取 `tsdf` 与 `weight`（`weight<=0` 视为 1.0），按 Bourke 表选择三角形；每条跨边顶点用**规范全局边键** `key = ((gx*ny+gy)*nz+gz)*3 + axis`（取边的低端点体素坐标 + 轴向）在 GPU 开放寻址哈希表（2²² 槽，`atomicCAS` claim key + `atomicCAS` 发布/自旋取 vertex id）中去重；插值点一律从**低端点**出发计算 `t=(0-v_lo)/(v_hi-v_lo)`，保证共享该边的所有立方体得到**逐位相同**的坐标；三角形由全局 `atomicAdd` 写入紧凑输出；绕序翻转一次使法线朝 TSDF 下降方向（与 skimage 默认 `gradient_direction='descent'` 一致）。输出为网格索引坐标（`v`），世界坐标 `V = origin + (x0 + v)*voxel`。

**实测结果**（缓存体积 144×120×128；静 CPU 上运行；`--reps 8`）：

| 方法 | 时间中位（min） | V | F | E | 边界边 | 非流形边 | 不一致边 |
|---|---|---|---|---|---|---|---|
| skimage `lewiner`（生产默认） | **26.4–47.8 ms**（min 25.8；多次运行波动） | 45,093 | 90,280 | 135,422 | **4（0.003%）** | 0 | 0 |
| skimage `lorensen` | 26.5–43.6 ms | 45,017 | 90,332 | 135,500 | 4（0.003%） | 0 | 0 |
| **GPU 规范边 MC（本原型）** | **1.51–1.54 ms**（min 1.46；8 次重复） | **45,017** | 90,088 | 135,134 | **4（0.003%）** | **0** | **0** |

- 首次启动（含 numba JIT）0.7–1.3 s；之后 1.5 ms。峰值显存：哈希表 2²²×(8+4) B=50 MB + 顶点/面/颜色缓冲约 40 MB（可复用）。
- 与 skimage-lewiner 的几何一致性：顶点 NN 距离 mean **0.0007 voxel**、p99 **0.0**、max 0.70 voxel；三角形质心距离 mean 0.166、p99 0.38、max 0.67 voxel；绕序同向率 98.94%；`V=45017` 与 skimage-lorensen 的 45,017 完全一致。F 少 244（0.27%）来自 skimage 对个别退化/歧义模式的内部处理差异，不影响流形性。
- 对比真机 worker 的 `mc` 段：median 169 ms / p90 212 ms / max 1080 ms（含 skimage + 颜色 + 稀疏平滑；其中 skimage 单跑静 CPU 26–48 ms，worker 在争用下更慢）→ **GPU MC 1.5 ms 是 ~17×（对静 CPU skimage）到 100×+（对真机 worker `mc`）**。
- **旧 `rt3d_mc`（`tree/RealTime3D/csrc/mc_kernel.cu`）破碎根因（已定位，3 处）**：
  1. **mask 位序错**：`mc_kernel.cu:190–195` 用二进制角点 `c=dx+2dy+4dz` 直接 `mask |= 1<<c`，但 Bourke `triTable` 的位序是 v0,v1,v2=(1,1,0),v3=(0,1,0),v4,v5,v6=(1,1,1),v7=(0,1,1) → 二进制 2↔3、6↔7 互换（即 bit0 在 bit1=1 时取反：`bc = c ^ ((c>>1)&1)`）。验证：修正前我们复现同样症状（三角形数偏多 13.4%、平均边界边 45%）；仅修正边端点还不够，必须同时修 mask。
  2. **edgeVerts 第 10/11 条边写反**：`mc_kernel.cu:155` 的 `{2,6}` 与 `{3,7}` 对调了（Bourke e10=v2–v6 对应二进制角点 {3,7}；e11=v3–v7 对应 {2,6}）。
  3. **去重方式**：`mc_kernel.cu:200–253` 每个三角形独立写 3 个顶点、由 Python 按浮点坐标去重；同一网格边在相邻立方体中以相反方向插值（`vx+t` vs `vx+1-(1-t)`）产生 1 ulp 差异 → 去重失败 → 大量边界边。必须改为**规范边键**（规范低端点插值 + 哈希表/边表给 vertex id）。
  - 结论：Round 84 记录的「边界边 46916/94654、每顶点邻居常为 8」与上述 bug 完全吻合；**`rt3d_mc` 并非不可救**，修 3 处 + 重编译即可获得与 skimage 同级的流形 GPU 网格（本原型就是修复后的参考实现）。旧 kernel 的另一缺点是只支持 dirty block 增量且固定 `out_tri_block` 等，若要生产化建议直接用本原型逻辑改写成 `.cu`（torch 扩展）或保留 numba 版。

### 4.2 GPU 三线性顶点色（`bench_mc_gpu.py: GPUMarchingCubes.color`）

- 移植 `live_scan.py:387–406` 的 8 角点三线性体素色（`cs_s/cw_s`）为 numba.cuda kernel（每顶点 1 线程）：
  - **GPU 0.23 ms**（中位，10 次，含 sync；`cs/cw` 已常驻 GPU）
  - **numpy 版 195.1 ms**（同一 45,017 顶点、静 CPU；生产 worker 里同逻辑在 `mc` 总时长中占大头）
  - 数值一致：max|diff| **5.96e-8**、mean 4.24e-11（float32 舍入级）。
- 每次发布 GPU 侧总账单：**MC 1.54 + 顶点色 0.23 + D2H V/F/C 1.76 MB（45k 顶点/90k 面对应 12B+12B+3B/顶点，约 0.32 ms @ 5.5 GB/s，实测 pinned 9–12.5 GB/s 则 ~0.15–0.2 ms）≈ 2.1 ms**。另需 CPU 侧 `filter_islands`/稀疏平滑/Taubin/照片色投影（`mesh_from_volume` 后半段，未在本次单独计时；可按需搬 GPU）。

### 4.3 GPU AO：`bench_ao_gpu.py`（numba.cuda，TSDF 光线步进）

**设计**：顶点法线由面法线面积加权（GPU 原子加，与 `live_ao.py:21–25` 相同）；每顶点余弦加权半球采样（与 `live_ao.py:33–40` 相同）；沿光线在 TSDF 子体积中球面步进（`step = max(tsdf*trunc*0.9, 0.6 voxel)`，命中 `tsdf<=0`，未观测 weight=0 当 +1 自由空间，max_dist 2.5 m，≤48 步，48 次迭代）；**全程 GPU，无网格/BVH/H2D**。同一 skimage 网格（45,093 顶点）与 CPU `live_ao.ao_for_mesh` 对比：

| 方法 | 时间（实测） | mean AO | std | 与 CPU-4ray 相关 / MAD |
|---|---|---|---|---|
| CPU `live_ao.ao_for_mesh` 4 rays（生产） | **178.6 ms** | 0.806 | 0.246 | — |
| CPU `live_ao.ao_for_mesh` 16 rays | **223.3 ms** | 0.805 | 0.192 | — |
| **GPU TSDF AO 4 rays** | **3.23 ms**（含法线，10 次中位） | 0.970 | 0.091 | corr **0.196** / MAD 0.183 |
| **GPU TSDF AO 16 rays** | **10.74 ms** | 0.970 | 0.054 | corr **0.318** / MAD 0.181 |
| **GPU TSDF AO 32 rays** | **19.96 ms** | 0.970 | 0.045 | corr **0.378** / MAD 0.181 |

- 速度：4 ray 快 **~55×**（3.2 vs 179 ms），16 ray 也只要 10.7 ms（CPU 16 ray 223 ms），可白拿 4→16/32 ray 的质量。
- **但质量不达标（诚实结论）**：GPU 命中率仅 1.8–3%（mean AO 0.970），CPU 遮挡率 ~19%（mean 0.806），相关 0.20–0.38。numpy 逐像素复现同一算法同样只有 1.8% 命中（排除 GPU 移植 bug）；原因是 **TSDF 只在表面 ±trunc=6 cm（2 体素）内有符号距离**，2 体素以外全是未观测（按 +1=自由）→ 光线看不到房间另一侧的遮挡面。**不能直接替换生产 AO**。要 GPU AO 达标需要：在 TSDF 之外维护占据/ESDF（例如把 trunc 扩大到 dm 级、或膨胀表面体素），或者把网格上传 GPU 自建 BVH（成本高）。AO 在 worker 且每 5 s 一次（~252 ms，max 1.56 s），收益主要是减少 worker CPU 竞争，**优先级低于主循环**。

### 4.4 子体积传输 / 发布（`live_scan.py:949–987`）

- 逻辑体量（由快照 bbox 实测推算）：当前 **~62–74 MB/次**（4 个 float32 数组 × 28 B/体素 × 2.2–2.6M 体素），随扫描面积单调增长；上限 16.38M 体素 × 28 B = **459 MB**（全网格）。日志 `mesh` 从 30–37 ms（初始）→ 57.5 ms（中位）→ 98–132 ms（面积更大/网格膨胀后）。
- 对照实测带宽：pinned 异步 D2H 65.5 MB 仅 5.25–7.26 ms（9–12.5 GB/s）；pageable D2H 8–16.5 ms；因此 62–74 MB 的纯传输理论只需 **~6–8 ms（pinned）**，57–100+ ms 的其余部分是：GPU 侧 `.contiguous()` 4 次拷贝 + 4 次同步 pageable D2H + 每次新分配几十 MB numpy（Windows 首次触页/page fault）+ 组装 tuple + mp.Queue pickle 20–70 MB（feeder 线程持 GIL）与 worker 争用。**未单独拆解到每项毫秒数（时间原因，标注为估算）**。
- 推荐（按收益/风险）：
  1. **架构级（最彻底）**：GPU 上完成 MC + 顶点色（本原型已实现并验证），发布只传 `V(float32[N,3])/F(uint32[M,3])/C(uint8[N,3])` 共 **~1.8–2.4 MB**（pickle 与 D2H 都 <1 ms），worker 端 `mesh_from_volume` 前半段（skimage + numpy 颜色 195 ms + 体素采样）整体消失；bbox 膨胀悬崖消失。估算主循环 `mesh` 段 **57–132 ms → ~2–4 ms**，worker `mc` **170–900 ms → ~2 ms + 稀疏平滑**。
  2. **过渡级（若暂不动 MC 归属）**：预分配 pinned 缓冲 + 独立 CUDA stream 异步 `copy_`（不 `.contiguous()`，用 kernel 把 4 路打包或直接对非连续 slice 写 pinned）；或用 `multiprocessing.shared_memory` 环形缓冲传 numpy（免 pickle 拷贝），并把 D2H 与主循环 compute 重叠；估算 62–74 MB 的 stall 可降到 ~10–15 ms（不重叠）/ ~0（重叠好），但逻辑体量仍随 bbox 线性涨到 459 MB。
  3. 只传「含表面的 8³ 块（带 1 邻域 halo）」压缩传输：块占用率 1,223/5,130≈24%（快照）/ 体素占用 17.75%，可省 3–4× 字节，但 worker 需先解包重建稠密体积（新增复杂度与 CPU 成本），**不如路线 1**。

### 4.5 fuse 段与 TSDF 积分

- 实测：`rt3d_tsdf.integrate` 对全 16.38M 网格 **0.54 ms**（含 sync，min 0.42，20 次）；每帧主循环 `fuse` 中位 **8.1 ms**（max 10.9）。
- 差值 ~7.5 ms 来源（代码 `live_scan.py:865–886`）：`torch.from_numpy(depth).to(dev).float()/1000`（pageable H2D 512 KB + 类型转换 kernel）、`torch.from_numpy(np.linalg.inv(T_wc)...).to(dev)`、体素色里 `Xg_t[val]`/`zs[val]`/`masked_select`/`torch.stack`/`floor`/6 次比较/`bool(any())` 同步、`torch.from_numpy(rgb).to(dev)[::2,::2][val][inb]`（pageable H2D 768 KB + 两次布尔索引）、`index_add_`（3 通道 + 权重）等约 30+ 个小 kernel 与多次 host 同步。
- 建议（未实现，估算）：写一个融合 CUDA kernel：`depth(uint16)+rgb(uint8)` 输入常驻 pinned/device 双缓冲，异步 H2D；kernel 每线程处理一个半分辨率像素：算世界点→写 TSDF（与现 `integrate_kernel` 相同规则；可选像素反投影式稀疏更新替代 16.4M 全网格扫描，进一步省电/省时）并同点做体素色 `atomicAdd` 到 `col_sum/col_w`；`T_wc` 求逆可在 GPU/Python 小矩阵完成；仅一次同步/无同步（下一帧用）。预期 **8.1 ms → ~1.5–2.5 ms**（依据：0.54 ms integrate + 0.23 ms 级 color + 512 KB+768 KB 异步 H2D ≪0.5 ms + launch 开销 ~0.1 ms×5）。对 40 ms 帧预算节省 ~6 ms（≈+3–4 fps 潜力）。
- 注：现 `tsdf_kernels.cu` 的 `dirty` 原子标记已无人使用（MC 改成 worker 后），且全网格 16.4M 线程/帧可换为稀疏像素回投（每帧约 32 万半分辨率像素 × ±trunc 内 ~5 体素 ≈ 1.6M 更新），预计 kernel 可再降一半以上（未测）。

### 4.6 Odometry：Open3D CUDA 探针（仅可用性，未验证精度）

- `probe_tools.py`：`o3d.t.pipelines.odometry.rgbd_odometry_multi_scale(PointToPlane)` 在 `CUDA:0` 上可运行（RGBDImage/K/init 均为 CUDA tensor；10 次中位 **7.82 ms**），与 CPU 版同量级（日志 `track` 中位 8.6 ms；注释称 160×100 时 3–4.5 ms，实际 `OW,OH=W//2,H//2=320×200`）。**没有显示出加速**（Open3D 该路径每次调用有多次内核启动/内部同步，且 `rgbd_for_odom` 的 `cv2.resize+astype+Tensor` 包装拷贝仍占时）。
- 测试用的是随机深度图（退化为恒等变换，fitness 0.99），**未在真实运动对上验证精度**；代码注释还提醒该 build 的 Hybrid/Intensity Jacobian 有 bug，故只试了 PointToPlane。
- 结论：odometry 保持 CPU Open3D 不动；若要 GPU 化需自研 CUDA 点对面 ICP（`rt3d_pose2.cu` 路线：投影关联 + 6×6 法方程归约；旧实现已知不准，需重推 Jacobian 与法线并做金字塔 + 与 CPU 轨迹对齐验证）——**成本高、风险高、收益上限 ~7 ms/帧，排最后**。
- 备选小优化（未测）：`rgbd_for_odom` 可让相机回调直接产出半分辨率图/复用缓冲，省一次 `cv2.resize` 与 float 转换（~0.5–1 ms 估算）。

---

## 5. 路线对比（加速比 / 成本 / 风险）与推荐排序

| 优先级 | 路线 | 实测加速/收益 | 实现成本 | 风险 | 证据等级 |
|---|---|---|---|---|---|
| **P0-①** | **GPU MC + GPU 三线性顶点色 → 发布只传 V/F/C**（修好的 `rt3d_mc.cu` 重编译，或 numba.cuda 版） | MC: **1.5 ms** vs skimage 26–48 ms（静 CPU）/ worker `mc` 169–212 ms；顶点色: **0.23 ms** vs numpy **195 ms**；发布: 62–74 MB → **1.8–2.4 MB**（`mesh` 段 57–132 ms → 估算 2–4 ms） | 中：numba 原型已跑通并验证拓扑/几何/颜色；生产化需移植进 `live_scan`/worker（本次按约束未改）、把顶点色/裁剪/法线等接入、处理 `mesh_every` 与 `refusion` | 中低：经典 MC 表与 skimage-lewiner 在个别歧义体素有 0.27% 三角形差异（边界边同为 4、非流形 0，几何一致）；numba JIT 首启 0.5–1.3 s（可用 `cache=True`）；需保留 skimage 回退开关 | **实测**（原型+拓扑+颜色一致性）；端到端 `mesh` 段为估算 |
| **P0-②** | **fuse 融合 kernel + pinned 异步输入缓冲**（深度+颜色 → TSDF/权重/颜色累积） | `fuse` 8.1 ms 中 TSDF kernel 仅 0.54 ms → 估算 **8.1 → 1.5–2.5 ms**（省 ~6 ms/帧） | 中：需写 1 个 CUDA kernel（numba.cuda 或 `tsdf_kernels.cu` 扩展）+ 常驻缓冲；注意与体素色/`col_sum` 语义一致 | 低：数值逻辑与现有 integrate/颜色累积相同，可逐体素对拍 | integrate 0.54 ms、带宽 **实测**；融合后时延为**估算** |
| **P1-③** | **worker 侧降载**：`PlaneTexturer.export` 尖峰（exp mean 41 / p90 166 / max 560–1700 ms）、AO（252 ms，max 1.56 s）、window（216 ms） | 减少 worker 排队→少丢发布、`mesh`/`mc`/`ao` 尖峰减少，间接稳 fps | 低–中：export PNG 压缩级别/降频/移出关键路径；AO 若用 GPU 需先解决遮挡表示（见 P2） | 低（不改算法语义时） | 日志**实测** |
| **P1-④** | **传输过渡方案**（若先不动 MC）：pinned 双缓冲 + 独立 stream 异步 D2H + shared_memory（免 pickle） | 估算 62–74 MB：57–132 ms → ~10–15 ms（不重叠）或 ~0（重叠）；**但体量仍随 bbox 涨到 459 MB** | 中：需改 `live_scan` 发布与 worker 收包 | 中：CUDA stream 同步/缓冲区生命周期；收益不如 ① 彻底 | 带宽**实测**，整体为**估算** |
| **P2-⑤** | **GPU AO（TSDF 光线步进）** | 速度：**3.2 ms**/4 ray、10.7 ms/16 ray、20 ms/32 ray vs CPU 179/223 ms（~55×）；但质量 corr 0.20–0.38、mean 0.970 vs 0.806 → **当前不可直接替换** | 高：需完整占据/ESDF 或 GPU BVH；否则只算近场 | **高（质量）**：会改变 r 模式间接光/AO 观感（现 viewer 用 AO 0.15） | 速度/质量均**实测** |
| **P2-⑥** | **GPU / 批处理 RANSAC classify + PlaneTexturer.update** | classify 68 ms（p90 93，max 1988）在 worker；torch 批量假设（如 256–512 个平面假设 × 15k 点矩阵乘）估算可到 <5 ms，但**未做原型** | 中 | 中：RANSAC 结果可复现性/平面 ID 稳定性影响贴图追踪；在 worker，非主循环瓶颈 | 未验证（仅估算） |
| **P3-⑦** | **GPU odometry**（Open3D CUDA 或自研 ICP） | Open3D CUDA 实测 7.82 ms ≈ CPU 8.6 ms，无加速；自研 CUDA ICP 潜力 8.6→1–2 ms（估算） | 高（自研 kernel + 金字塔 + 精度/鲁棒性验证） | 高：位姿精度直接决定重建质量；旧 `rt3d_pose2` 已证不准 | 探针**实测**，自研未做 |
| **P3-⑧** | **nvcc 直编/DLL + ctypes、torch cpp_extension 重建缓存** | 无直接收益；仅为部署形态 | 中–高：cl.exe 不在 PATH（需 vcvars64 或 `-ccbin`）；cpp_extension 历史卡死风险 | 中 | 工具盘点**实测**，编译未测 |

### 推荐「最优硬件路线」一句话

**先把网格提取 + 顶点着色整体上 GPU（本报告的 numba.cuda 原型已验证可行且把拓扑 bug 修好），发布从 62–74 MB 体素降为 ~2 MB V/F/C；再把 fuse 的 torch 碎算子合成 1 个 CUDA kernel 并加 pinned 异步输入；worker 的 export/AO 尖峰同步治；AO 的 GPU 化需先补全遮挡表示，odometry 维持 CPU Open3D 并另线排查后段 fallback 触发。** 这样主循环可先从 ~40 ms/帧（25 fps）压向相机周期 33.3 ms（30 fps，省 `mesh` ~3–5 ms/帧均摊 + 消 60–100 ms spike，省 `fuse` ~6 ms/帧，合计 ~9–11 ms/帧），并去掉「网格一大就雪崩」的两处（体素传输体量、worker mc/color 线性成本）。

---

## 6. 明确未完成 / 下一步（给领队）

1. **未改任何生产文件**；原型在 `Relight/opt/gpu/`，可与 `live_scan.py` 逐项对拍后由集成线合并。
2. **未完成项**：
   - 发布传输的逐项拆解微基准（`.contiguous()` GPU 拷贝 / 4× pageable D2H / 新分配 page fault / pickle 各占多少 ms）——本次只有理论带宽 + 日志证据，总时长为日志实测；
   - GPU RANSAC 分类、PlaneTexturer GPU 化（未写原型）；
   - nvcc 直编测试（cl.exe 路径已确认，但未实跑 vcvars/nvcc）；
   - Open3D CUDA odometry 精度验证（仅随机图探针）；
   - GPU 顶点色之后，worker 余下的稀疏平滑/Taubin（scipy）与照片色投影的耗时拆分（`mc` 段扣掉 skimage 26–48 ms、numpy 颜色 195 ms 后应主要剩这些 + 争用，但未实测）。
3. **建议的下一步实验（按 ROI）**：
   - 用 `bench_mc_gpu.py` 的 kernel 接上 `filter_islands`/平滑，做离线端到端 `mesh_from_volume` 对比（时间 + 顶点/面/颜色逐项 diff），然后把 `rt3d_mc.cu` 按 3 处修复重编（或直接采用 numba 版）；
   - 写融合 `fuse` kernel 并与现 `fuse` 逐体素（tsdf/weight/col_sum/col_w）对拍；
   - 在主循环临时插桩（不改生产文件的前提下可做 `live_scan` 的副本）定位未计入的 ~15 ms；
   - 另线排查 f≈3363 之后 `fb=1.0` 持续触发的原因（`fit/agree` 阈值 vs 点对面退化）。

---

## 7. 复现命令与文件

```powershell
$py = "$env:USERPROFILE\anaconda3\envs\graduation-cu124-o3d\python.exe"
& $py Relight/opt/gpu/probe_tools.py        # 工具链探针（rt3d_tsdf 0.54ms / Open3D CUDA 能力 / H2D-D2H 带宽）
& $py Relight/opt/gpu/make_volume.py        # 从只读快照生成离线体积与帧缓存 -> Relight/opt/gpu/_cache/
& $py Relight/opt/gpu/bench_mc_gpu.py       # GPU MC 1.5ms + 拓扑对照 + GPU 顶点色 0.23ms vs numpy 195ms
& $py Relight/opt/gpu/bench_ao_gpu.py       # GPU TSDF AO 3.2/10.7/20ms vs CPU live_ao 179/223ms（质量未达标）
```

文件清单：
- `Relight/opt/gpu/probe_tools.py` — 能力/带宽探针（只读缓存扩展 `rt3d_tsdf`，不改环境）。
- `Relight/opt/gpu/make_volume.py` — 离线数据构建（只读 `Relight/live/`，输出到 `_cache/`）。
- `Relight/opt/gpu/mc_tables.py` — 从 `tree/RealTime3D/csrc/mc_kernel.cu` 提取的 Bourke edgeTable/triTable（Python 数组）。
- `Relight/opt/gpu/bench_mc_gpu.py` — numba.cuda 规范边 MC（含哈希表去重、mask 位序修复、edge10/11 修复、绕序翻转、三线性顶点色 kernel、拓扑指标与对照）。
- `Relight/opt/gpu/bench_ao_gpu.py` — numba.cuda 法线 + TSDF 半球光线步进 AO 与 CPU `live_ao` 对照。
- `Relight/opt/gpu/_cache/{vol.npz,frames.npz}` — 测试体积（144×120×128，45k 顶点/90k 面）与一对运动帧（可删，自动重建）。
- 读取过的生产代码（未修改）：`Relight/live_scan.py`（第 104–226、379–436、439–635、664–686、790–813、815–903、931–987 行）、`Relight/live_ao.py`、`Relight/live_texture.py`、`Relight/live_posegraph.py`、`Relight/build_rt3d.py`、`tree/RealTime3D/csrc/{mc_kernel,tsdf_kernels,pose_kernel_v2}.cu`、`Relight/NOTES.md`（Round 84–99）、`ALL/Pointcloud2mesh/input/gemini336l_scanner.py`（598–622 行）、`Relight/live_scan.log`、`Relight/live/meta.json`。

---

## 8. 数字版总结（≤300 字口径）

- **瓶颈**：扫描时 GPU 仅 9–14%；主循环 40 ms/帧（25 fps，相机 30 Hz）。日志中位：track 8.6、fuse 8.1、发布 mesh **57.5（p90 98，max 132）ms/20 帧**、tex 1.5；worker：mc 169、cls 68、AO 252、exp 尖峰 166–560 ms。后段 fallback 持续触发 track→60.8 ms、网格 366k 顶点、fps 14.8（需另查 odometry）。
- **实测手段**：GPU MC（numba.cuda，修好 mask 位序/edge10-11/规范边键）**1.5 ms**，边界边 4（0.003%）/非流形 0，V=45,017 对照 skimage 26–48 ms；GPU 顶点色 **0.23 ms**（numpy 195 ms，差 6e-8）；rt3d_tsdf 全网格积分 0.54 ms；pinned D2H 9–12.5 GB/s；GPU AO 3.2 ms/4 ray（179 ms CPU）但质量不达标（mean 0.97 vs 0.81，corr<0.4）。
- **推荐**：① GPU MC+顶点色 → 发布只传 ~2 MB V/F/C（mesh 57–132→~2–4 ms，mc→~2 ms）；② fuse 融合 kernel + pinned 异步（8.1→~2 ms）；③ worker export/AO 降载；AO/odometry GPU 化缓行（Open3D CUDA odom 7.82 ms 无益）。
