# Lead `LS_STREAM_TIMING=1` 整轮诊断（PR #27，5a785ac，2026-12-21 15:09）

机器：本机 RTX 4060 Laptop，原始 `RealityEdit/indoor_ade512.onnx` + CUDA，Windows；用户 `stellaris.exe` 仍在运行（GPU 争用），故为**满载诊断**而非受控性能分数。命令：`live_scan.py --out out/objects_rt/timing_{on,off} --replay ../temp/tum/fr1_room_52full.npz --seconds 600`，环境 `LS_STREAM=1 LS_STREAM_TIMING=1 LS_REPLAY_SLEEP=0.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`（on 加 `LS_OBJECTS=1`）；未并发浏览器。`stream.jsonl` 每行含 `timing` 字段（见 `stream_timing.md`）。

## 读数（毫秒，P50 / P95 / max）

| 状态 | 处理/发布行 | geometry_ms | wait_tracking_ms | pack_write_ms | writer_ms | 旧 ms P50/P95 |
|---|---:|---|---|---|---|---|
| **on（LS_OBJECTS=1）** | 705 | **55.07 / 79.97 / 277.06** | **0.02 / 0.04 / 6.92** | 5.08 / 7.16 / 36.48 | **60.40 / 85.94 / 282.05** | 112.3 / 148.5 |
| **off（无 objects）** | 894 | **41.86 / 64.86 / 214.92** | 0.00 / 0.00 / 0.00 | 4.80 / 6.60 / 19.17 | **46.97 / 70.09 / 220.46** | 93.4 / 131.3 |

- 扫描日志均 `done frames 1362 lost 0`；on elapsed 49.6 s，off 48.9 s。
- **等待跟踪几乎为零**：on 的 `wait_tracking_ms` P50 0.02 / P95 0.04 / max 6.92 ms；仅 12/705 行 >0.05 ms；总等待仅占写包线程 **0.063%**。→ 在本机（即使有 GPU 争用）**“组包前等待同帧跟踪结果”不是 on−off 差距的主因**；Cursor 的“等待占大头”假设不成立，Codex 固定供帧测得 0.020% 的方向一致。
- **差距主要在 geometry_ms**：on 比 off P50 **+13.21 ms（+31.6%）**、P95 **+15.11 ms（+23.3%）**；pack_write_ms 仅 +0.28/+0.56 ms；writer_ms 差 +13.43/+15.85 ms 与 geometry 差基本一致，也与旧 `ms` 差（+18.9/+17.2 ms，含其它段）同向。→ 开启 objects 后并行跟踪线程（以及可能的本机 CPU 竞争/调度/GIL）**拖慢了结构处理阶段**，而不是写包在等同帧跟踪。
- **覆盖计数（末行累计）**：on `pushed 1362, predicted 1292, pending_overwrites 70, ready_overwrites 587`（写包行 705 = predicted − ready_overwrites ✓）；off `pushed 1362, predicted 1308, pending_overwrites 54, ready_overwrites 414`（894 = 1308 − 414 ✓）。on 推理完成结果被丢弃的比例更高（587/1292 ≈45.4% vs off 414/1308 ≈31.7%），与 on 写包更慢一致；pending 前置覆盖较低（70/1362）。

## 含义与建议

1. **不改滞后一帧锚点**：等待仅 0.04 ms(P95)，滞后只会引入旧掩码/遮挡风险而无收益。
2. 下一步若要降 on−off 差距，应针对 **geometry/CPU 竞争**：检查开启跟踪线程后 `Structure.packet` 内部哪些段变慢（Codex 可对 geometry_ms 内细分；例如单/多线程 OpenCV/NumPy BLAS 竞争、GIL 释放、线程优先级/亲和性、把跟踪放入独立进程或限制其突发占用）；也可在空闲（关闭用户 GPU 游戏、最佳性能电源）下用同脚本重测，确认多少差距是环境的 CPU 竞争、多少是内在竞争。
3. 受控 ABBA（旧 4a527db vs 新 0dda5bd on、各自 off 负对照）仍需在用户关闭 Stellaris 后执行；本轮绝对 fps 不作性能验收。
