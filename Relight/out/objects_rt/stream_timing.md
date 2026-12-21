# 同帧跟踪的等待时间

在启动 `live_scan.py` 的进程环境中设置 `LS_STREAM_TIMING=1`，按[现有在线测量流程](../../OBJECTS_RT.md#可复查命令)回放。物品开关两种状态均支持。每次启动时读取开关，默认关闭。结果只追加到 `stream.jsonl` 每行的 `timing` 字段，RGB-D 包、浏览器协议和旧的 `ms` 字段保持原样。

## 读数

写包线程用 `perf_counter_ns` 在提交跟踪前、结构与 JPEG 完成时、取到本帧跟踪结果时、写入 `current.rgbd` 的回调返回时分别打点。按段相减，单位毫秒。

| 字段 | 含义 |
| --- | --- |
| geometry_ms | 从准备提交到结构与 JPEG 就绪，包括提交开销、与跟踪重叠的时间和调度延迟 |
| wait_tracking_ms | 结构就绪后取结果的耗时，包括 Future 调用开销。关闭物品时为 0 |
| pack_write_ms | 整理掩码、序列化、组包及写入回调，包含文件替换重试 |
| writer_ms | 第一个到最后一个计时点。排除队列等待、推理、额外证据文件、日志与浏览器呈现 |

从 `timing.geometry_parts_ms` 可以读取 `geometry_ms` 内部的九段耗时。沿用同一开关，关闭计时时不打点。各段按单调时钟的相邻差计算，保留三位小数。逐包求和与 geometry_ms 相差至多约 0.005 ms。不同段的 P95 不能直接相加。

| 子段 | 范围 |
| --- | --- |
| submit | 开始处理至进入 packet，包括按需提交跟踪 |
| prepare | 降采样、环境光、深度小孔、印刷物保护和水平面先验 |
| planes | 平面拟合与投影，生成平面候选标签 |
| surfaces | 前景过滤、材料区域确认与反射率 |
| edges | 细线、线缆、窄缝及小孔保护 |
| sensor | 恢复传感器分辨率，复核深度和颜色 |
| opacity | 引导滤波或本地回退滤波及透明度边界 |
| map | 组装深度、材料和亮度四通道数据 |
| jpeg | JPEG 编码及本帧头部准备，止于取跟踪结果之前 |

在锁内取走 ready 时同时快照四个累计计数。每次 push 增加 `pushed`，推理返回并放入 ready 增加 `predicted`。推理前待取的输入被替换记入 `pending_overwrites`，推理完成但写包线程未取走的结果被替换记入 `ready_overwrites`。不要把逐行累计值求和。正常排空、无异常时，末行应满足 pushed = predicted + pending_overwrites，predicted = 写包行数 + ready_overwrites。中途切段要看计数差，边界处可能还有在途帧。写入回调返回不能保证浏览器已收到该包。另查错误日志及同轮 times.json。

在 Relight 目录用以下 Python 片段读取一轮完整记录，改路径可对比归档。计时未开启时先重新采集。

```python
from pathlib import Path
import json
import numpy as np

rows = [json.loads(line) for line in Path("out/objects_rt/scan/stream.jsonl").read_text().splitlines()]
t = [r["timing"] for r in rows]
print("packets", len(rows), "last seq", rows[-1]["seq"])
for k in ("pushed", "predicted", "pending_overwrites", "ready_overwrites"):
    print(k, t[-1][k])
for k in ("geometry_ms", "wait_tracking_ms", "pack_write_ms", "writer_ms"):
    print(k, "P50/P95", np.percentile([r[k] for r in t], [50, 95]).round(3))
if t and all("geometry_parts_ms" in r for r in t):
    for k in t[0]["geometry_parts_ms"]:
        values = [r["geometry_parts_ms"][k] for r in t]
        print(k, "P50/P95", np.percentile(values, [50, 95]).round(3))
print("wait %", round(100 * sum(r["wait_tracking_ms"] for r in t) / sum(r["writer_ms"] for r in t), 3))
```

## 初次计时对照与边界

基于 `d3223ab`。复用[四段 CPU 类别缓存](tracker_validation.md#复现)，用缓存代替网络推理，每次写完临时文件并替换后才提交下一帧。真实 Stream 双线程、跟踪、结构计算、JPEG、序列化及本机写盘均运行。分别关闭和开启物品，各 237 帧。对照原版、改后关闭计时、改后开启计时，474 组三方 RGB-D 包摘要一致，去掉耗时和新增诊断后日志逐行相同。

| 物品 | 结构阶段 P50 / P95 | 等待跟踪 P50 / P95 | 组包写入 P50 / P95 | 写包线程合计 P50 / P95 |
| --- | --- | --- | --- | --- |
| 关 | 10.990 / 13.793 | 0 / 0 | 0.879 / 1.099 | 11.913 / 15.297 |
| 开 | 11.406 / 15.055 | 0.002 / 0.004 | 0.933 / 1.207 | 12.360 / 16.062 |

这次开启物品后等待合计约占写包时间的 0.020%。单步供帧没有持续负载，未跑原机 ONNX、1362 帧或浏览器。不能据此解释原机整轮差值或推算帧率。先按相同电源、线程、前端与回放设置测旧新版，各自保留关闭物品的对照。历史版本本身无这些读数，旧串行版跟踪耗时和并行版剩余等待含义不同。若等待短而结构阶段变长，继续查 CPU 竞争、覆盖计数和调度。

保留同帧配对。静止锚点可以重投影，旧掩码缺少新遮挡和刚显露的表面。覆盖还可能跨过多帧、换桌或重置。若原机确有长等待，再单独比较当前深度和遮挡复核后的方案，不能直接把旧掩码附到新包上。

## 结构阶段拆分与打包优化

以 `0406100` 为基线。三组分别为基线、只加九段计时、加计时并优化。沿用上述四段缓存和逐帧供给方式，每段分别初始化六个流（每组物品关、开）。同一源帧轮转六个流的先后顺序，一个流写完才提交给下一个。各流内部仍使用生产代码的预测、写包和可选跟踪线程。真实网络推理由缓存替代。

- 把原来分多次写入交错内存的深度、材质和亮度合并，保留原有的两字节深度、五位透明度及线缆优先级。亮度阈值用八位饱和加法。低亮度掩码直接覆盖已有输出，回退滤波只求一次掩码均值。
- Python 3.12 / OpenCV 5.1 / NumPy 2.5.5，默认 GCD 设置，四段计 237 帧。下表为写包线程内部的单机耗时 P50 / P95，单位毫秒。

| 阶段 | 基线 | 只加计时 | 加计时并优化 |
| --- | --- | --- | --- |
| 物品关 geometry_ms | 11.454 / 13.864 | 11.434 / 13.667 | 10.414 / 12.672 |
| 物品开 geometry_ms | 12.303 / 15.542 | 12.340 / 15.467 | 11.247 / 14.372 |
| 物品开 map | 无分段 | 1.270 / 1.357 | 0.496 / 0.540 |
| 物品开 writer_ms | 13.353 / 16.585 | 13.350 / 16.563 | 12.223 / 15.413 |

优化后，对同一输入逐帧用开启物品减去关闭物品，结构阶段平均多 1.068 ms。其中 prepare、planes、surfaces、edges 分别多 0.357、0.391、0.195、0.116 ms，差异主要出现在与跟踪并行的前半段。map 在开、关两路都有收益。未复现原机约 13–16 ms 的差距，不能据此将其归因于某个库或锁。

只在独立测试进程尝试 OpenCV 串行。该 GCD 构建设置 1 后仍报告 18，故另用 `cv2.setNumThreads(0)` 并确认返回的线程数为 1。串行时新版物品开的 geometry_ms 为 11.366 / 14.945，物品关为 10.957 / 13.508，没有稳定的整体收益。产品未改线程、进程或 BLAS 配置。原机可先按相同源帧区间比较上述九段、写包数量及覆盖计数。若推理或呈现帧率变化较大，需同时保留各轮原始分布。

在以下四种配置内分别比较三组，每种 474 组同帧 RGB-D 包的 SHA-256 均相同。排除计时和原有 ms 后日志一致。每个新分段非负，分段和与 geometry_ms 相符。不同版本间未做字节相等假设。

- Python 3.12，OpenCV 5.1 默认及串行各一次。
- Python 3.11，OpenCV 4.8.1，NumPy 1.24.4。物品开 geometry_ms 为 17.399 / 34.278 → 16.505 / 33.772。
- Python 3.12，OpenCV contrib 4.10，NumPy 1.26.4，启用 guidedFilter。物品开 geometry_ms 为 14.931 / 26.683 → 14.214 / 24.806，等待跟踪 P95 从 0.006 升到 0.537 ms，写包总时间 P95 从 28.780 降至 26.626 ms。

未跑原机 CUDA、持续满载 1362 帧和浏览器验收。上述固定输入实验用于定位 CPU 阶段和检验包一致性。

## 减少 prepare / planes 的开销与同帧调度对照

基线为 `7ba5356`。环境光直接按 XYZ 正负方向取样，按原光栅顺序取色，窗户标签不足时跳过亮度筛选。深度只在内部切片上先横后纵补洞。平面拟合复用候选点，省略单次拟合后无用的筛选。墙面补全只在候选连通分量中传播实测支撑，排除背景。未调拟合阈值或随机数序列。

默认仍在进入 packet 前提交物品跟踪。仅在 `LS_OBJECTS=1` 时，可设置 **`LS_TRACK_AFTER_PLANES=1`**，待 planes 结束再提交同一帧，仍在组包前等待该帧结果。此模式下 submit 只含进入 packet 前的准备，提交开销计入 surfaces；开启计时后在 timing 中额外记录 `tracking_after_planes: true`。未更改线程数和推理配置。

沿用前述四段 237 帧，另加[杯复核的六个区间](cup_rejection.md) 221 帧。每段分别初始化五个流，逐帧轮换次序、写完再供给。使用缓存标签、实际跟踪和文件替换。下表是本机 Python 3.12、NumPy 2.5.5、OpenCV 5.1 的 P50 / P95，单位毫秒。

| 配置 | prepare | planes | geometry_ms | wait_tracking_ms | writer_ms |
| --- | --- | --- | --- | --- | --- |
| 基线关 | 1.746 / 1.952 | 1.156 / 2.186 | 8.242 / 11.702 | 0 / 0 | 9.186 / 12.636 |
| 优化关 | 1.454 / 1.737 | 1.074 / 2.052 | 7.964 / 11.364 | 0 / 0 | 8.906 / 12.327 |
| 基线开 | 2.141 / 2.466 | 1.621 / 3.083 | 9.736 / 13.801 | 0.003 / 0.004 | 10.762 / 14.792 |
| 优化开，默认 | 1.768 / 2.192 | 1.446 / 2.935 | 9.301 / 13.665 | 0.003 / 0.005 | 10.286 / 14.729 |
| 优化开，平面后提交 | 1.448 / 1.727 | 1.037 / 1.994 | 8.842 / 12.739 | 0.002 / 1.487 | 10.012 / 13.906 |

平面后提交时，前两段接近物品关闭，但 edges P95 从默认 2.740 升至 3.395，等待跟踪的长尾也增加。Python 3.11、NumPy 1.24.4、OpenCV 4.8.1 下，物品开的基线、优化默认、平面后提交三组 writer_ms 依次为 16.795 / 35.181、16.195 / 34.050、16.007 / 33.046，等待 P95 分别为 1.007、2.615、3.771。

每套环境内独立比较 458 组物品关的两路和 458 组物品开的三路，逐帧包 SHA-256 相同，去除 ms、timing 后日志一致，分段和误差小于 0.0051 ms。固定供给下没有覆盖帧，结果不代表持续满载帧率。建议在原机同一序列和同等负载下轮换物品关、物品开默认、物品开平面后提交三组，全程设 `LS_STREAM_TIMING=1`。同时比较各段、等待及写包 P50 / P95、两类覆盖数、写包数与实际呈现帧率。

## Windows 进程配置和内存复核

建议把独立进程作为 Windows 实时物体换装的可选配置。默认仍使用线程。已有扫描需先正常结束。以下命令在项目根目录、独立 PowerShell 窗口中运行，仅在该窗口及其新启动的进程中设置变量。关闭测试窗口前先完成测量。要改回线程，可在新窗口直接用原启动命令，或把 `LS_TRACK_PROCESS` 设为 `0` 再启动。

```powershell
$env:LS_TRACK_PROCESS = '1'
$env:LS_TRACK_AFTER_PLANES = '0'
$env:LS_STREAM_TIMING = '1'
& '.\Relight\start_product.ps1' -Objects
```

`-Objects` 会由 `scan_or_replay.py` 打开 `LS_OBJECTS` 和 `LS_STREAM`。直接运行 `live_scan.py` 仍须自行设置这两个变量。只想使用独立进程时可省略计时。当前示例会写入 `Relight/scan/stream.jsonl`，按在线测量流程跑独立回放时改用该轮 `--out` 目录。

### 只采样跟踪进程

在新一轮开始写包后，从项目根目录另开一个 PowerShell 窗口。仅当计时开启、进程模式实际工作时，`timing.tracking_pid` 才是处理该帧的跟踪进程 ID。若已回退，`tracking_process` 为 false，PID 字段缺省。旧日志没有 PID。请使用本次正在增长的日志，不能拿历史 PID 对照当前进程。

```powershell
$log = '.\Relight\scan\stream.jsonl'
$row = Get-Content -LiteralPath $log -Tail 1 -Encoding UTF8 | ConvertFrom-Json
if ($row.timing.tracking_process -ne $true -or !$row.timing.tracking_pid) {
    throw 'No active tracker PID in this row.'
}
$trackerProcessId = [int]$row.timing.tracking_pid
$tracker = Get-Process -Id $trackerProcessId -ErrorAction Stop
[pscustomobject]@{
    Frame = $row.seq
    Id = $tracker.Id
    StartTime = $tracker.StartTime
    WorkingSet_MiB = [math]::Round($tracker.WorkingSet64 / 1048576, 1)
    PrivateBytes_MiB = [math]::Round($tracker.PrivateMemorySize64 / 1048576, 1)
}
```

- 每次重新读取一行和进程信息。记录序号、时间、PID 与启动时间，分开看预热、稳定运行及退出。采样期间若回退或进程结束，停止使用该 PID。扫描器另有发布进程，按名称或子进程顺序容易混淆。
- [WorkingSet64](https://learn.microsoft.com/en-us/dotnet/api/system.diagnostics.process.workingset64) 反映当前驻留的工作集，含共享页；[PrivateMemorySize64](https://learn.microsoft.com/en-us/dotnet/api/system.diagnostics.process.privatememorysize64) 对应 Private Bytes，反映私有提交量，部分页可能未驻留。两项有重叠，不能相加，也不能据此计算显存或整机新增 RAM。父、子进程的工作集还可能重复统计共享页。
- [原机 #35 记录](lead_pr35_process_lifecycle.md)中的 RSS 82–87 MiB 与 private 约 830 MiB 可以同时成立。以 [psutil 6.1.1 的 Windows 映射](https://github.com/giampaolo/psutil/blob/release-6.1.1/psutil/_pswindows.py#L804-L812)及[底层字段](https://github.com/giampaolo/psutil/blob/release-6.1.1/psutil/arch/windows/proc.c#L366-L377)为例，RSS 对应 WorkingSetSize，private 对应 [PrivateUsage](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex)。原记录未注明 psutil 版本，建议同一 PID、同一时段用上述两列交叉核对。单次差值不能证明存在泄漏，也不能说明提交量全部常驻。

### OpenBLAS 单独对照

使用与启动脚本相同的 Python 环境。先看基线，在新的测试窗口按实际后端设置变量，再启动新的 Python 重复探测。以下示例仅适用于非 OpenMP 构建的 OpenBLAS。

```powershell
$py = Join-Path $env:USERPROFILE 'anaconda3\envs\graduation-cu124-o3d\python.exe'
$probe = "import numpy as np; print(np.__version__); np.show_config(); getattr(np, 'show_runtime', lambda: None)()"
& $py -c $probe
$env:OPENBLAS_NUM_THREADS = '1'
& $py -c $probe
```

[show_config](https://numpy.org/doc/1.26/reference/generated/numpy.show_config.html) 给出构建信息。[show_runtime](https://numpy.org/doc/1.26/reference/generated/numpy.show_runtime.html) 自 NumPy 1.24 起提供，运行时库信息依赖可用的 threadpoolctl。核对 OpenBLAS 条目的 `threading_layer` 和 `num_threads`，缺少这些字段时标为未确认。探针只反映该 Python 已加载的库。

[OpenBLAS 启动变量](https://www.openmathlib.org/OpenBLAS/docs/runtime_variables/)取决于构建方式。若为 OpenMP 构建，另开一轮用 `OMP_NUM_THREADS=1`，并记录该设置对其他 OpenMP 库的影响。若是 MKL 或其他后端，跳过 OpenBLAS 对照。不要写入系统环境或覆盖应用默认设置。按[原机交替回放](lead_abba_proc_7c78fcc.md)在每套环境分别轮换关闭物品、线程、进程，保持回放节奏、电源和负载相近，比较呈现帧率、writer 与等待 P50/P95、覆盖数、回退及内存采样。

## 独立 CPU 跟踪进程（默认关闭）

[原机三组计时](lead_pr31_timing.md)显示平面后提交使后段和等待长尾增加。为单独比较解释器争用，建议保留 `LS_TRACK_AFTER_PLANES=0`，开启 `LS_STREAM_TIMING=1`，固定同一输入、回放节奏、推理和浏览器设置。交替跑以下三组，默认线程与进程两组可按 A、B、B、A 顺序重复。

| 组 | LS_OBJECTS | LS_TRACK_PROCESS | 预期 timing.tracking_process |
| --- | --- | --- | --- |
| 关闭物品 | 0 | 0 | 无 |
| 默认线程 | 1 | 0 | 无 |
| 独立进程 | 1 | 1 | true |

- 仅物品开启时生效。每个 Stream 通过 spawn 启动一个子进程，保留一个 ObjectTracker。沿用 live_scan.py 的主入口保护。子进程只做 CPU 跟踪，分割推理和写包仍在原进程。父进程现有线程负责传输，复制同一帧的 RGB、毫米深度和半分辨率类别到一个共享槽（640×480 共 1,612,800 字节）。管道发送位姿、序号、质量与重置标记，返回锚点和掩码。写包前等本帧结果，几何失败也先等该任务结束。没有增加帧队列。
- 计时从写包线程开始处理算起，启动预热另计。submit 仍只到进入 packet 为止，传输和跟踪与后续几何计算重叠。记录每组九段、等待、写包 P50 / P95，另核对两类覆盖、发布帧数和实际呈现。进程模式会增加启动开销、内存和进程间通信，未改 OpenCV 或 BLAS 线程配置。
- 启动未就绪（15 秒）或启动异常时回退线程。运行中跟踪异常、管道断开或等待回复超时（5 秒）时跳过失败帧，关闭本流的子进程，下一帧在本地重置跟踪。请求过进程但发生回退时，后续 timing.tracking_process 为 false。检查日志，回退段应单列。关闭流时先排空本帧，再关闭连接并回收子进程。

### 本机固定输入

基线 `4d8169e`，四段缓存共 237 帧。每段初始化五个流，按相同源帧轮换先后，写完再供给，计入文件替换。物品开时，基线线程、本版线程、本版进程、进程且平面后提交四路逐帧比较包摘要；另跑一组物品关。Python 3.12 / NumPy 2.5.5 / OpenCV 5.1，单位 ms，前四列为 P50。

| 组 | prepare | planes | surfaces | edges | 等待 P95 | writer P50 / P95 |
| --- | --- | --- | --- | --- | --- | --- |
| 关闭物品 | 1.545 | 1.523 | 1.461 | 1.963 | 0 | 10.814 / 13.641 |
| 基线线程 | 1.876 | 1.797 | 1.621 | 2.042 | 0.005 | 11.765 / 15.618 |
| 本版线程 | 1.870 | 1.745 | 1.690 | 2.059 | 0.005 | 11.747 / 15.464 |
| 独立进程 | 1.592 | 1.540 | 1.454 | 2.019 | 0.006 | 10.994 / 13.687 |
| 进程且平面后提交 | 1.542 | 1.529 | 1.593 | 1.998 | 2.138 | 11.173 / 14.323 |

再用 chair_666 连续四遍，每遍首帧请求重置，按 7 ms 间隔送入 244 帧，故意令写包跟不上。线程、进程、进程、线程分别发布 144、158、160、139 帧，推理前覆盖均为 0，写包前覆盖 100、86、84、105。按各自实际发布序号和跨段重置重跑跟踪器，锚点元数据一致。两次进程等待 P95 为 0.321、0.184 ms，高于线程的 0.005 ms。缓存代替实时推理，不能据此推算原机帧率。

### 库配置与长尾

采用相同固定供给方式，比较本版默认线程和独立进程。每组各 237 帧。单独的单线程 BLAS 实验只给该次测试命令及其子进程设置 `OPENBLAS_NUM_THREADS=1`，启动 Python 前生效。两种模式均受影响。

| Python / NumPy / OpenCV | OpenBLAS 环境变量 | 线程 writer P50 / P95 | 进程 writer P50 / P95 | 进程等待 P95 |
| --- | --- | --- | --- | --- |
| 3.11 / 1.24.4 / 4.8.1 | 未设置 | 16.981 / 85.061 | 15.876 / 67.770 | 41.566 |
| 同上 | 1 | 16.933 / 20.798 | 15.713 / 19.881 | 0.006 |
| 3.12 / 1.26.4 / contrib 4.10 | 未设置 | 14.335 / 75.439 | 13.076 / 91.646 | 73.091 |
| 同上 | 1 | 13.669 / 19.792 | 12.680 / 17.214 | 0.005 |

未设变量时，contrib 4.10 的进程模式写包 P95 **变差**。另一次三路轮换只在一条子进程路径执行 `cv2.setNumThreads(0)`，OpenCV 报告从 18 线程降为 1，contrib 4.10 进程 writer P95 从 96.832 上升至 105.858 ms，4.8.1 从 111.951 上升至 127.893 ms，5.1 从 14.145 降至 13.793 ms。配置和负载影响很大，未采用该限制。若原机 NumPy 使用 OpenBLAS，可将单线程 BLAS 单独作为一轮对照，同时记录对推理和整个采集流程的影响。

上述五套固定输入配置中，每套内部四路物品开启的包 SHA-256 一致，去除 ms 与 timing 后日志相同。每段启动含预热约 95–237 ms。未跑 Windows、原始 ONNX/CUDA、完整 1362 帧或浏览器。保留线程默认值，待原机复测。

### 进程内存、回退与配置复核

基线 `7c78fcc`，原机已有[一轮三组对照](lead_c7_pr32_34_33.md)。下面另用 macOS arm64、chair_666 的 61 帧和同一份半分辨率类别缓存。每轮新建 Stream，从首帧到末帧回放四遍，每遍首帧重置。写完文件再提交下一帧，按线程、进程、进程、线程顺序重复。每套环境内四轮各 244 个 RGB-D 包的 SHA-256 逐帧一致，没有覆盖和回退。

| Python / NumPy / OpenCV | OPENBLAS_NUM_THREADS | 线程两轮 writer P50 / P95（ms） | 进程两轮 writer P50 / P95（ms） | 子进程启动后 RSS（MiB） | 回放中子进程 RSS（MiB） |
| --- | --- | --- | --- | --- | --- |
| 3.13 / 2.5.5 / 5.1 | 未设置 | 12.95 / 15.70 · 12.77 / 15.29 | 11.97 / 14.21 · 11.12 / 12.97 | 54.4–54.5 | 73.1–80.7 |
| 3.12 / 1.26.4 / contrib 4.10 | 未设置 | 22.11 / 28.66 · 22.07 / 27.11 | 17.59 / 24.56 · 16.94 / 25.13 | 68.5–68.6 | 98.9–102.5 |
| 同上 | 1 | 15.00 / 17.22 · 14.79 / 16.93 | 13.14 / 15.21 · 13.12 / 14.99 | 67.3–67.4 | 84.6–98.0 |
| 3.11 / 1.24.4 / 4.8.1 | 1 | 17.61 / 20.52 · 17.53 / 20.59 | 16.08 / 18.95 · 16.04 / 18.77 | 60.3 | 77.1–87.9 |

- 在进程回报就绪后、每遍末帧写完后，分别用 `ps -o rss= -p <子进程 PID>` 采样，KiB 除以 1024。表中是子进程本身的采样范围，包括共享页，无法直接换算为整机新增内存或峰值。没有加载 GPU 模型。八轮进程模式的 Stream 初始化（含预热）88–175 ms，正常关闭 11.7–14.3 ms，停止后未遗留跟踪子进程。640×480 共享槽约 1.54 MiB，关闭后即使保留 Stream，三个输入视图也能释放。
- 测试先在第 3 帧触发一次重置，再于第 5 帧断管。原实现从组号 3 退回 2，容易把新帧误记到旧组。修正后仅将最新组号交给本地跟踪器，失败时清理异常栈对共享槽的引用。第 5 帧不发布，第 6 帧从第 4 组重新确认，首帧无旧桌锚点，第 7 帧才重新显示。可执行 `python -W error -m unittest test_objects_rt -k process_tracker`。
- 另在上述三个 Python 版本用独立测试流强制退出本流子进程、关闭管道，以及让测试子进程就绪后不回复。均退回本地线程，后续两帧无旧锚点残留或组号回退，关闭后没有活动子进程。无响应时从提交到回退日志约 7 秒（等待回复 5 秒加回收宽限 2 秒），其间新帧可能被覆盖。未缩短超时。
- 建议在原机继续优先对照 `LS_OBJECTS=1 LS_TRACK_PROCESS=1 LS_TRACK_AFTER_PLANES=0 LS_STREAM_TIMING=1`，嵌入式入口无法 spawn 或内存紧张时仍用默认线程。先用 `python -c "import numpy as np; np.show_config()"` 确认 BLAS。若使用 OpenBLAS，单独给测试进程设 `OPENBLAS_NUM_THREADS=1` 再重复，线程组也使用相同环境。只在某个库配置下测到的收益不能外推到 MKL、其他平台或持续满载。保留默认值，待原机带浏览器的重复对照。
