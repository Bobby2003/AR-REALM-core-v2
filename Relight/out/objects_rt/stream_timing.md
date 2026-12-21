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
