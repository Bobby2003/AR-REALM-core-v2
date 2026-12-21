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
print("wait %", round(100 * sum(r["wait_tracking_ms"] for r in t) / sum(r["writer_ms"] for r in t), 3))
```

## 本机对照与边界

基于 `d3223ab`。复用[四段 CPU 类别缓存](tracker_validation.md#复现)，用缓存代替网络推理，每次写完临时文件并替换后才提交下一帧。真实 Stream 双线程、跟踪、结构计算、JPEG、序列化及本机写盘均运行。分别关闭和开启物品，各 237 帧。对照原版、改后关闭计时、改后开启计时，474 组三方 RGB-D 包摘要一致，去掉耗时和新增诊断后日志逐行相同。

| 物品 | 结构阶段 P50 / P95 | 等待跟踪 P50 / P95 | 组包写入 P50 / P95 | 写包线程合计 P50 / P95 |
| --- | --- | --- | --- | --- |
| 关 | 10.990 / 13.793 | 0 / 0 | 0.879 / 1.099 | 11.913 / 15.297 |
| 开 | 11.406 / 15.055 | 0.002 / 0.004 | 0.933 / 1.207 | 12.360 / 16.062 |

这次开启物品后等待合计约占写包时间的 0.020%。单步供帧没有持续负载，未跑原机 ONNX、1362 帧或浏览器。不能据此解释原机整轮差值或推算帧率。先按相同电源、线程、前端与回放设置测旧新版，各自保留关闭物品的对照。历史版本本身无这些读数，旧串行版跟踪耗时和并行版剩余等待含义不同。若等待短而结构阶段变长，继续查 CPU 竞争、覆盖计数和调度。

保留同帧配对。静止锚点可以重投影，旧掩码缺少新遮挡和刚显露的表面。覆盖还可能跨过多帧、换桌或重置。若原机确有长等待，再单独比较当前深度和遮挡复核后的方案，不能直接把旧掩码附到新包上。
