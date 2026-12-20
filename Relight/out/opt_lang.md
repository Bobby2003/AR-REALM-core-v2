# 编程语言 / 编译器 / 指令集底层优化路线探索（opt-lang）

> 范围：只做工具链盘点 + 合成数据原型基准，**没有改** `live_scan.py / live_viewer.html / serve.py`，没有开相机、没有动正在跑的扫描进程。
> 原型与原始结果在 `Relight/opt/lang/`；本机同时有一个 900 s 扫描在跑（fps 21–25），所有数字都是在该背景下测得。

## 0. 一句话结论

**不值得为实时循环整体换 Rust / 手写汇编。** Rust 工具链本机不存在（rustup 下载端点 6 s 超时），而 MSVC C DLL、pybind11 `.pyd`、nvcc `.cu` DLL 都能直接编出来并加载；实测 **numba（已装）与 MSVC C 的性能几乎相同（1.1–1.6× 以内）、比 NumPy 快 9–150×**。
真正值得做的是 **“下沉 Python 胶水 + 去掉算法浪费”**：`classify_mesh` 约 75 ms → ~21 ms，`mesh_from_volume` 的着色+平滑约 42 ms → ~2 ms（整体 129 → ~89 ms），`PlaneTexturer.update` 9.2 ms → 0.1 ms；**推荐 P0 用 numba `@njit(parallel=True, fastmath=True)`，P2 需要更低冷启动/更稳 ABI 时再用 MSVC C DLL + ctypes**。worker 每 publish 约可省 100–160 ms，但**主循环 fps 上限由 track 9 ms + fuse 8.5 ms + 每 20 帧 `.cpu()`/队列 ~98 ms 决定，换 worker 语言不会直接带来大幅 fps 提升**。

## 1. 本机工具链盘点（实测）

| 工具 / 组件 | 状态 | 证据 |
|---|---|---|
| Rust `cargo` / `rustc` | **无** | `where.exe`、`~/.cargo`、Program Files、scoop 均无；rustup 下载 HEAD 6 s 超时 |
| gcc / clang / clang-cl / zig | **无** | `where.exe` 全部 MISSING（只有 Git 自带 msys 工具，不是编译器） |
| Python | 3.10.20 Anaconda, MSC v.1942 64-bit | `C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe` |
| 关键包 | numpy 2.2.6, scipy 1.15.3, torch 2.6.0+cu124, **numba 0.65.1 / llvmlite 0.47.0**, **pybind11 2.13.6**, cffi, ninja, cmake, cv2, skimage, open3d | `importlib` 探测 |
| Cython | 仅 base 的 `anaconda3\Scripts\cython.exe` 存在；target env `import Cython` 为 False | 不额外安装不可用 |
| MSVC | **VS2022 Community 14.43.34808** `cl.exe`（x64）+ BuildTools 17.14 + VS2019；vcvars64.bat 可用；Windows SDK 10.0.22621.0 | vswhere + `Test-Path` |
| nvcc | **CUDA 12.4** `...\CUDA\v12.4\bin\nvcc.exe`，可 `--shared` 编 DLL | 见下 |
| numba 并行 | 默认 threading layer = **openmp**，`NUMBA_NUM_THREADS` 默认 32；`USING_SVML=False` | `numba.threading_layer()` |
| CPU / GPU | i9-13980HX 24 核 32 线程（AVX2）；RTX 4060 Laptop（sm_89） | 进程/设备探测 |
| 网络 | pip index 可用（能查到 maturin 1.16.0）；pypi.org 46 s 才回；static.rust-lang.org 超时 | 短超时探测 |

**真正编出并加载过的产物**（`Relight/opt/lang/build.bat`，四条全编 + 链接合计 **13.3 s**）：

1. `tc_kernels.dll` / `tc_kernels_st.dll`：`cl /nologo /O2 /arch:AVX2 /fp:fast /openmp /LD tc_kernels.c`，**纯 C、无 Python/torch 头文件**，ctypes 直接调用（OpenMP 版 8 线程；st 为单线程）。⚠️ MSVC 老式 OpenMP 2.0 要求 `for` 循环变量在循环外声明，否则 C3015。
2. `_tc_pybind.cp310-win_amd64.pyd`：**裸 `cl` + pybind11 头**直接生成 CPython 3.10 extension（不需 setuptools / torch cpp_extension），`import _tc_pybind` 成功，`version()==1`，trilerp 最大误差 5.96e-8，单线程 1.55 ms。
3. `tc_cuda.dll`：`nvcc -O2 --shared -arch=sm_89 -Xcompiler "/MD" -o tc_cuda.dll tc_cuda.cu` **编译链接成功**（导出 host C API `cuda_probe_info` / `cuda_tex_dist`，内含一个 trivial kernel）。为避免干扰正在跑的 GPU 扫描，**没有在 Python 里实际调用该 DLL**；链接时有 LNK4098（LIBCMT 与 /MD 冲突）警告，仅探针级可用。

> torch `cpp_extension` 未再尝试（已知会卡）；以上路线完全绕开它。

## 2. 扫描日志里的真实耗时（正在跑的 `live_scan.log`，单次扫描统计）

- 主循环：`fps 21–26`；`track 8.5–9.6 ms`，`fuse 7.7–10.9 ms`，`tex 1.4–1.7 ms`（每 4 帧），`mesh 82–98 ms`（每 20 帧，含 `.cpu()`×4 + 入队）。
- worker：`mc` **median 162.1 ms**（n=48，min 128.1，max 1079.8）；`cls 56–89 ms`；`exp` 有效导出时 median **~160 ms**（n=9，max 217.9，不导出时 ~2 ms）；`ao` median **252.3 ms**（n=7，max 276.1）；`extra 2–4 ms`；`win ~226 ms`（每 6 s）；`GN 28 ms / 70 ms`（全程仅 2 次回环）。

**关键判断**：`mc/cls/exp/ao` 的大头多数**已经是原生 C/C++**：skimage marching_cubes 是 Cython→C 编译、cv2.blur/imencode 是 C++/SIMD、scipy 稀疏乘是 C++、Open3D RANSAC 与 RaycastingScene 是 C++ BVH。慢在 Python 层临时数组、循环和算法选择，而不是解释器逐行执行。

## 3. 原型实测（合成数据；numba/OMP 各 8 线程；脚本 + JSON 在 `Relight/opt/lang/`）

### 3.1 (a) `mesh_from_volume`：三线性体素着色 + scipy 稀疏平滑 —— `bench_core.py`

合成卷 `144×144×160`（2.95 M voxel），MC 得 **V=44,400 / F=88,792**（与实际 45–62k 顶点同量级）。NumPy 分阶段中位数（5 次）：

| 阶段 | NumPy/SciPy ms | 占总量 |
|---|---:|---:|
| `vol = np.where(w>0, tsdf, 1.0)` | 10.14 | 7.9% |
| `skimage.measure.marching_cubes`（已是编译代码） | **60.48** | 46.9% |
| `clip/floor/fr` 索引 | 2.54 | 2.0% |
| 8 角点三线性着色（`trilerp_8corners`） | **28.08** | 21.8% |
| 归一化 | 0.98 | 0.8% |
| scipy 邻接 `coo→csr` 构建 | 11.52 | 8.9% |
| 2 轮颜色平滑（3 通道） | 5.06 | 3.9% |
| 4 轮 Taubin 几何平滑 | 9.03 | 7.0% |
| **合计（不含照片投影）** | **128.83** | 100% |

与日志 worker `mc≈130–195 ms` 对得上。**三线性着色（N=44,400）对比**：

| 实现 | 中位 ms | 相对 NumPy | 最大误差 vs NumPy |
|---|---:|---:|---:|
| NumPy 8 角点（全流程） | 30.48 | 1× | — |
| numba `@njit(fastmath=True)` 单线程 | 1.407 | **21.7×** | 1.19e-7 |
| numba `@njit(parallel=True, fastmath=True)` 8 线程 | **0.202** | **151×** | 1.19e-7 |
| MSVC C DLL `/O2 /arch:AVX2 /openmp` | 0.268 | 114× | 5.96e-8 |
| MSVC C DLL 单线程 | 1.356 | 22.5× | 5.96e-8 |
| pybind11 `.pyd`（C++ 单线程） | 1.554 | 19.6× | 5.96e-8 |

**CSR 平滑（nV=44,400，nnz=266,376，平均度数 6.0）**：

| 实现 | 单轮颜色 ms | 单轮几何 ms | 完整 2 色+4 几何 ms |
|---|---:|---:|---:|
| NumPy/SciPy（`A @ X`） | 0.41（单通道）/ 2.53（3 通道均摊） | 2.73 | 5.06+9.03=**14.09** |
| numba parallel 8 线程（手写 CSR SpMV） | 0.256 | 0.185 | **1.55**（9.1×） |
| MSVC C DLL OpenMP | 0.105 | 0.141 | **1.27**（11.1×） |
| MSVC C DLL 单线程 | — | 0.698 | — |

误差：numba 颜色 5.96e-8 / 几何 1.53e-5；C 颜色 5.96e-8 / 几何 7.63e-6。
**小结**：着色+平滑+归一化合计 42.1 ms →（numba）~2.0 ms，省 **~40 ms/publish（整体 129 → 89 ms，约 −31%）**。剩下的 `vol_prep` 10 ms、`adjacency_build` 11.5 ms 也各有 numba 融合空间（未做原型）；MC 60 ms 已是 C 扩展，除非上 GPU 否则不动。

### 3.2 (b) `PlaneTexturer.update / export` —— `bench_texture.py`

5 个平面（3 面墙 300×260 / 260×400、地板/天花板 400×300，1 cm/px），一帧 **N=16,176** 点，每帧每平面都做距离筛选（N×P 次检查）：

| 实现 | 中位 ms | 相对 NumPy | 最大误差（wsum / csum） |
|---|---:|---:|---:|
| 原 `PlaneTexturer.update`（NumPy matmul+mask+bincount×3） | **9.19**（8.31–12.54） | 1× | — |
| numba 单线程融合（每平面一 kernel，Python 循环 5 次） | 0.509 | **18×** | 2.38e-7 / 1.79e-7 |
| numba parallel（按平面 prange，扁平缓冲） | **0.100** | **92×** | 0（与 serial 完全一致） |
| MSVC C 单线程（每平面一次 ctypes） | 0.654 | 14× | 2.38e-7 / 1.79e-7 |
| MSVC C OpenMP（按平面并行） | 0.237 | 39× | 5.96e-8（对 numba serial） |

**`export()`（同一状态，覆盖率 2–6% 以触发填补路径，输出 5 张 RGBA PNG 共 1.08 MB）**：真实 `PlaneTexturer.export` 中位 **112.7 ms**（107.7–119.0），分阶段内联复刻：

| 阶段 | ms | 说明 |
|---|---:|---|
| `col = sum / max(w)` 归一化 | 7.23 | NumPy 临时数组 |
| **6 轮 `cv2.blur` 归一化填补** | **80.77** | 占 72%，`cv2.blur` 本身是 C++/SIMD，慢在 6 轮全图、临时 `col*m[...,None]`、两次 blur |
| `distance_transform_edt` | 0.05 | 本合成状态被 6 轮 blur 基本填满，未走 EDT |
| clip/cast/alpha/dstack | 4.07 | |
| `cv2.imencode('.png', RGBA)` | 14.40 | 默认压缩等级 |
| `buf.tofile` | 3.85 | |

PNG 压缩等级扫描（5 张图，仅编码）：level 0 **15.45 ms** / level 1 18.92 / level 3 19.73 / level 6 24.64 / level 9 69.91；RGB(无 alpha) level1 16.75；JPEG q92 RGB 10.11。→ **PNG 编码不是瓶颈，改压缩等级几乎无收益；瓶颈是 6 轮全图浮点 blur 填补（算法问题）**，可改为 1 轮 EDT 最近邻 + 边界羽化，或仅对无效像素 ROI 迭代，预计可省 60 ms 量级（未实现/未实测）。日志中真实 `exp` 160–220 ms，比合成更重，结论方向一致。

### 3.3 (c) `classify_mesh`（tracked 平面重拟合 + Open3D RANSAC + 面标注） —— `bench_classify.py`

合成带噪声盒状房间网格 **V=85,730 / F=171,496**。真实 `live_scan.classify_mesh`：untracked 中位 **87.6 ms**（78.6–90.5），tracked **109.3 ms**（89.4–129.5，受并发扫描波动）。插桩复刻（tracked，7 次中位数）：

| 阶段 | 原版 ms | 仅换 numba RANSAC | numba RANSAC + 融合面标注 |
|---|---:|---:|---:|
| 已知平面重拟合 `refit`（`np.cov/eigh` + mask） | 7.34 | 6.16 | 6.37 |
| `add_plane`（mask、percentile、mean） | 11.60 | 10.27 | 9.95 |
| RANSAC 采样 | 0.12 | 0.12 | 0.10 |
| **RANSAC**（Open3D `segment_plane` → numba parallel 220 iters） | 4.68 | 1.45 | 1.36 |
| RANSAC 后处理 / mask | 0.03 + 1.76 | 0.39 + 1.36 | 0.39 + 1.44 |
| **面质心 + 面法线**（`V[F].mean` / `np.cross`） | **34.37** | 31.16 | 0（融合进下一行） |
| **面归属循环**（`cen @ n`、`fn @ n`…） | **26.20** | 22.01 | **1.38**（融合 kernel） |
| **合计（插桩）** | **86.14** | **72.96** | **21.03** |

- RANSAC 微基准（15k 采样点、220 次迭代）：Open3D `segment_plane` **5.50 ms** vs numba parallel **0.51 ms**（10.8×）。
- 融合面标注 kernel（`face_label_nb`）与 Open3D 版标签一致率 **99.81%**、`fidx` 一致率 **99.65%**（浮点 1/3 与边界阈值造成少量差异）；它把质心计算与对所有平面的 `dd<thr && dd<best` 一次完成，并且**删掉了原代码里算了却从未使用的 `fn`/`al`（面法线、法线对齐）**。
- **小结**：classify 约 **86 → 21 ms（约 4.1×，省 ~65 ms/publish）**；收益最大头是消除 NumPy 花式索引/cross 的临时数组（54 ms → 1.4 ms），RANSAC 仅占 4.7 ms。剩余可下沉的还有 `add_plane`+`refit` ~16 ms（未做）。

### 3.4 (d) AO —— `live_ao.py`：仅代码审查 + 日志实测，**未做 numba 原型**

`ao_for_mesh` 实际调用 Open3D `t.geometry.RaycastingScene`（C++ BVH + `cast_rays`，不是 NumPy 光线求交）；NumPy 只做法线/切线/方向生成。日志 4 rays、~55k 顶点中位 **252 ms**（每 5 s 以上、隔一次 publish 才跑）。手写 numba 暴力 Möller–Trumbore 需要 220k 射线 × ~110k 三角形 ≈ 2.4e10 次求交（即便 early-exit 也远慢于 BVH），**不可取**；换 Rust 同样打不过已有 Embree 类 BVH。若必须提速：用 nvcc（已验证可编 DLL/可用 CUDA 12.4）写 GPU RT/BVH 版 AO，或降低刷新频率/把 AO 移出关键路径。**语言层优化对 AO 无意义。**

### 3.5 (e) `PoseGraph.optimize`（稀疏 GN）—— 仅日志 + 代码审查，**未做原型**

`optimize()` 只在 ORB+PnP 回环被接受时调用，整段日志仅 2 次：**28 ms 与 70 ms**（非每帧/非每 publish）；`spsolve(Hd, -g)` 的规模是 `(6E+6) × 6·na`（窗口最多 300 节点 = 1800 列）。不是当前 fps 瓶颈；若未来移动扫描频繁回环，可再比较 `scipy.linalg.cho_factor` 稠密 Cholesky / 带状消元 / CHOLMOD，但目前不值得投入。

### 3.6 (f) Rust 替代与原生性能路径

- `rustc/cargo` 缺席；`pip install maturin` 只是构建前端，**不附带 rustc/cargo**，仍需 rustup (~GB 级下载)，而 rust-lang.org 端点当前超时；`zig` 也需额外下载约 80 MB 且不在 PATH。
- 关键对比：**MSVC C（已可用）与 numba 的性能已在 1.1–1.6× 内**（trilerp 0.27 vs 0.20 ms；CSR 1.27 vs 1.55 ms；纹理累积 0.24 vs 0.10 ms）。即使装上 Rust，也没有可预期的额外加速，只增加 LLVM 工具链、绑定层与维护成本。
- 原生替代路径（按“最快拿到性能”排序）：① numba（零构建、已装、最接近行内集成）；② MSVC `cl /LD` C DLL + `ctypes`（~1 s 编译单个文件、稳态与 numba 持平）；③ pybind11 `.pyd`（裸 cl 可编，已加载验证）；④ `nvcc --shared` DLL（已编译，未运行；适合 AO/光栅等 GPU 大并行，但需管理 CUDA context、显存共享与在跑扫描的 GPU 争用）。

## 4. 该不该 / 值不值得换语言（工程评估）

| 项 | 实测加速比 | 工程量 | 维护 / 部署风险 | 建议 |
|---|---|---|---|---|
| trilerp + CSR 平滑 → numba | 着色 30.5→0.20 ms（151×）；平滑 14.1→1.55 ms（9×）；整体 129→89 ms | 低：两个 `@njit`，~30 行，接进 `mesh_from_volume`；数据要 C 连续 float32 | 中低：首次 JIT ~秒级冷启动（worker 启动一次性）；固定 numba 0.65.1/numpy 2.2.6；8 线程以内避免与主循环/odometry 抢核；`fastmath` 误差 ≤1.5e-5 | **P0 做** |
| classify → numba RANSAC + 融合面标注 | 86→21 ms（4.1×），省 ~65 ms/publish；RANSAC 5.5→0.51 ms | 低：~80 行 kernel，替换 `segment_plane` 与 212–225 行；需保留 inlier 语义/阈值 | 中低：标签一致率 99.8%（边界 face 可能翻转 0.2%，需回归 labels 覆盖/视觉）；去掉死代码 `fn/al` 零风险 | **P0 做（最大单点收益）** |
| PlaneTexturer.update → numba | 9.2→0.10 ms（92×）；省 ~8 ms/publish | 低：~40 行，需把每平面缓冲改扁平或按平面循环 | 低：误差 ~2e-7；收益绝对值小，排在 mesh/classify 后 | P1 顺手做 |
| export 填补优化 | 6 轮 blur 80.8 ms / 合计 107 ms；算法改 1 轮 EDT+羽化可省 ~60 ms（预期，未实测）；PNG 调级几乎无收益 | 中：改图像算法并回归 t 模式观感 | 中：影响贴图质量/视觉验收 | P1 算法优化，不改语言 |
| AO | Open3D BVH 已原生；252 ms/次 | GPU 版高；降频/异步很低 | GPU 与扫描争用；视觉 r 模式亮度 | P2 降频/异步，必要时 CUDA |
| PoseGraph | 28/70 ms 仅回环时；非瓶颈 | 中高：CHOLMOD/稠密 Cholesky | 低收益 | 暂不做 |
| MSVC C DLL（ctypes） | 稳态≈numba（见上表） | 中：`.c` + `build.bat` + ctypes 封装；已实测 13 s 全量构建 | 中：DLL 与 Python ABI 无关但需管理 32/64 位与导出符号；调试跨语言 | P2：numba 原型验收后如需更低冷启动/无 JIT 抖动再上 |
| Rust 重构 | 无额外收益（预期≈C）；工具链缺失 | 高：安装 rustup（网络超时）+ PyO3/maturin + 重写 worker 模块 | 高：新增构建链/CI/部署负担 | **不做** |
| 手写汇编 / SIMD intrinsics | 收益很小：C/numba 已自动向量化，瓶颈是内存与临时数组；实测单线程→8 线程才 6–7× | 很高 | 很高（可移植性/正确性） | **不做** |

**部署约束提醒**：numba 并行默认用满 32 逻辑线程；在跑相机/GPU 的主循环旁建议 `NUMBA_NUM_THREADS=4~8`（或 `set_num_threads`）并实测 fps，防止与 Open3D odometry、mp feeder 抢核。改完必须用真实 `mesh.bin/meta.json` 或回放验证：顶点/面数量、颜色误差、`labels` 覆盖率、`exp`/`tex` 输出 PNG 视觉效果。

## 5. 推荐路线（落地顺序）

1. **P0（1–2 天，最划算）**：在 worker 进程加入 `numba` 内核模块：① `trilerp_color_nb` + `csr_round*_nb` 接进 `mesh_from_volume`（预期 `mc` 162→~120 ms，合成 129→89 ms）；② numba RANSAC + `face_label_nb` 接进 `classify_mesh`（75–87→~21 ms）。两者合计 worker 每 publish 省 **~100 ms**，回归以数值误差（≤1.5e-5、标签一致率 ≥99.5%）为门槛。
2. **P1（算法，0.5–1 天）**：`PlaneTexturer.update` 用 numba 融合核（9 ms→0.1 ms/消息）；`export` 的 6 轮 `cv2.blur` 改单轮 EDT+羽化/ROI 填补（预期省 ~60 ms，改善 t 模式同时提速）；删除 `classify_mesh` 里未使用的面法线计算。
3. **P2（按需）**：AO 降频/异步（252 ms/次不是当前 fps 瓶颈）；若要 GPU 化，nvcc 12.4 已可 `--shared` 出 DLL（需另做安全调用与显存测试）；若后续想统一 ABI/去 JIT，再把已验证的 numba 内核搬成 `tc_kernels.c` 风格 MSVC C DLL + ctypes（已证明可行）。
4. **不投入**：Rust 重写（工具链缺失 + 无预期加速）、手写 asm/SIMD、PoseGraph 求解器重写。

> 预期效果边界：上述只把 **worker 每 publish 的 CPU 时间** 降约 35–45%（约 300–450 → 180–290 ms），能让 worker 更稳定地跟上每 20 帧发布、给 `mesh_every` 降到 10–16 留余量；但**不会直接改变主循环 `track 9 ms + fuse 8.5 ms + 每 20 帧 98 ms 的 `.cpu()`/队列`** 的 21–26 fps 天花板。要进一步提升 fps，需要优化主进程的 `.cpu()` 同步（异步/锁页内存/共享内存）与 GPU TSDF 融合，而不是换 worker 语言。本结论中 fps 提升为推算，**未在实机扫描中验证**。

## 6. 复现与文件

```
cd Relight\opt\lang
# 构建（约 13 s；需要先 call VS2022 Community vcvars64.bat）
cmd /c "call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" && build.bat"
# 基准（每个 5–10 s；8 线程）
$env:OMP_NUM_THREADS=8; $env:NUMBA_NUM_THREADS=8
python bench_core.py       # -> bench_core_result.json
python bench_texture.py    # -> bench_texture_result.json
python bench_classify.py   # -> bench_classify_result.json
```

- `tc_kernels.c / tc_kernels.dll(_st)`：C 内核（trilerp、纹理累积、CSR 平滑、OpenMP 扁平变体）
- `tc_pybind.cpp / _tc_pybind.cp310-win_amd64.pyd`：pybind11 3.10 扩展验证
- `tc_cuda.cu / tc_cuda.dll`：nvcc 探针（已编未运行）
- `bench_core.py / bench_texture.py / bench_classify.py` 及对应 `*_result.json`

## 7. 局限与未完成项（诚实边界）

- 全部基准为**合成数据**：卷 144×144×160、网格 44.4k/85.7k 顶点、5 平面 16k 点；数值量级与日志真实耗时吻合，但非真实帧回放，且扫描进程在并发占用 CPU/GPU，绝对 ms 有波动（同配置重复运行 ±10–20%）。
- 线程数固定为 8（numba/OMP）；未测 32 线程或线程亲和性下的表现，也未在生产 worker 中集成验证。
- AO、PoseGraph **未写原型**；只给出日志实测、代码审查与定性判断。Rust / Cython / CUDA DLL 未实际跑性能；CUDA DLL 只验证编译链接成功，未在 Python 加载执行。
- numba JIT 首次编译冷启动只观察到每次基准进程总耗时 5–9 s（含编译+运行），未单独计时；未验证 `cache=True` 磁盘缓存在生产环境的可用性。部署前需固定 numba/llvmlite/numpy 版本并做回放回归。
