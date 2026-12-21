# Lead 九段 geometry 计时诊断（PR #29，6488499，2026-12-21 15:46–15:48）

机器/条件：本机 RTX 4060 Laptop，原始 `RealityEdit/indoor_ade512.onnx` + CUDA，Windows；`LS_STREAM_TIMING=1`，`live_scan.py --out out/objects_rt/timing2_{on,off} --replay ../temp/tum/fr1_room_52full.npz --seconds 600`（`LS_STREAM=1 LS_REPLAY_SLEEP=.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`；on 加 `LS_OBJECTS=1`），无并发浏览器。用户 Stellaris 已退出；Cursor 应用仍有后台 GPU/CPU 活动（未受控）；因此是诊断读数，不是受控性能分数。代码 `6488499`（PR #29 合并；含 PR #28；工作树另有 Cursor 未提交渲染，不影响 Python 扫描）。

## 顶层读数（ms，P50 / P95）

| 状态 | 行 | pushed / predicted / pending_ow / ready_ow | geometry_ms | wait_tracking_ms | pack_write_ms | writer_ms | wait 占 writer |
|---|---:|---|---|---|---|---|---|---:|
| **on** | 823 | 1362 / 1309 / 53 / 486 | **45.84 / 72.17** | **0.018 / 0.042** | 4.69 / 6.64 | **50.87 / 77.69** | **0.170%** |
| **off** | 893 | 1362 / 1308 / 54 / 415 | **40.09 / 70.81** | 0 / 0 | 5.13 / 7.86 | **45.84 / 77.64** | 0% |

- on 行 823 = predicted 1309 − ready_ow 486 ✓；pushed 1362 = predicted 1309 + pending_ow 53 ✓。off 893 = 1308 − 415 ✓。
- 本次 on 的 geometry/writer P50 45.84/50.87 ms，比 15:10 诊断（PR #27 + 更早代码，on geometry 55.07 / writer 60.40）低约 9 ms；off 基本同（40.09/45.84 vs 41.86/46.97）。同期环境不同（Cursor/后台负载、PR #29 数组优化），**不是 PR #29 的受控 A/B 结论**，但显示 on 开销有下降趋势；P95 on writer 77.69 ≈ off 77.64。等待仍可忽略（P95 0.042 ms，占 writer 0.17%）。

## `geometry_parts_ms` 九段（on vs off；中位数/均值/P95，ms）

| 段 | 含义 | on P50 / P95 | off P50 / P95 | ΔP50 / ΔP95 | on 均值 / off 均值 (Δ) |
|---|---|---:|---:|---:|---:|
| submit | 提交/取帧开销 | 0.06 / 0.11 | 0.01 / 0.01 | +0.05 / +0.10 | 0.07 / 0.01 (+0.06) |
| **prepare** | 降采样、环境光、深度小孔、印刷物保护、水平面先验 | **10.95 / 16.63** | 8.55 / 14.88 | **+2.39 / +1.75** | 11.35 / 8.99 (**+2.37**) |
| **planes** | 平面拟合与投影、平面候选标签 | **7.29 / 17.59** | 5.07 / 13.83 | **+2.22 / +3.76** | 8.01 / 6.02 (**+1.99**) |
| surfaces | 前景过滤、材料区域确认与反射率 | 4.83 / 11.24 | 4.03 / 9.55 | +0.80 / +1.69 | 5.31 / 4.49 (+0.82) |
| edges | 细线、线缆、窄缝及小孔保护 | 7.73 / 14.37 | 6.65 / 14.05 | +1.08 / +0.32 | 8.16 / 7.39 (+0.77) |
| sensor | 传感器/感知相关处理 | 4.73 / 8.46 | 4.93 / 11.13 | −0.21 / −2.67 | 4.81 / 5.47 (−0.66) |
| opacity | 引导/本地回退滤波与透明度边界 | 3.40 / 6.27 | 3.48 / 6.70 | −0.08 / −0.43 | 3.88 / 3.82 (+0.07) |
| map | 组装深度/材料/亮度四通道数据 | 2.94 / 4.76 | 3.10 / 5.65 | −0.17 / −0.89 | 3.11 / 3.36 (−0.25) |
| jpeg | JPEG 编码 | 2.46 / 4.07 | 2.69 / 4.79 | −0.24 / −0.72 | 2.67 / 2.92 (−0.26) |

- 九段逐包求和 ≈ geometry_ms；on−off 的 P50 差主要来自 **prepare（+2.39 ms）+ planes（+2.22 ms）+ edges（+1.08）+ surfaces（+0.80）+ submit（+0.05）**，其余段（sensor/opacity/map/jpeg）反而略快；均值差：prepare +2.37、planes +1.99、surfaces +0.82、edges +0.77。
- 与 Codex 本机（快 CPU）观察到的 top 段相同：**prepare / planes 最敏感**，但 lead 原机幅度更大且还有 surfaces/edges 差异。推断仍为开启跟踪线程后的 CPU/GPU 调度/GIL 等争用（而非等待 Future）：这些阶段含大量 NumPy/OpenCV 操作（降采样/环境光/平面拟合等），与跟踪线程争用核或 GIL/内存带宽。下一步建议 Codex 对 prepare/planes 做更细粒度或消除冗余分配/拷贝，并试验限制跟踪线程 CPU 突发/优先级或独立进程；并在 Cursor 应用低占用时做同版本 on/off 对照以排除环境噪声。
- 数据保存在 `Relight/out/objects_rt/timing2_on/stream.jsonl`（823 行含 timing）与 `timing2_off/stream.jsonl`（893 行）；日志 `lead_timing2_{on,off}.log`。
