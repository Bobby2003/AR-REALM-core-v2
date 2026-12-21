# Lead 原机三配置计时 · PR #31（7a3d69e，2026-12-21 16:12–16:15）

代码：`objects-rt-wip@7a3d69e`（PR #31 合并；含 PR #29/#30；工作树另有 Cursor 未提交的 frag/js 桌面平面倾斜/边缘补绘 WIP，不影响 Python 扫描）。原始 `RealityEdit/indoor_ade512.onnx` + CUDA、Windows；`LS_STREAM_TIMING=1`，`live_scan.py --out out/objects_rt/pr31_{off,on,after} --replay ../temp/tum/fr1_room_52full.npz --seconds 600`（`LS_STREAM=1 LS_REPLAY_SLEEP=.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`），无并发浏览器。条件说明：用户 Stellaris 已退出；Cursor 应用在 16:09–16:14 间有后台 GPU/CPU 活动及改动（`audit/levelbottle` 等），故为**单轮诊断读数，非受控绩效分数**。三组按 off → on 默认 → on+`LS_TRACK_AFTER_PLANES=1` 顺序各跑一次。

## 1) 顶层读数（ms，P50 / P95 / max）

| 配置 | 行 | pushed / predicted / pending_ow / ready_ow | geometry_ms | wait_tracking_ms | pack_write_ms | writer_ms | wait 占 writer | 旧 ms P50/P95 |
|---|---:|---|---|---|---|---|---|---:|---|
| **off** | 968 | 1362 / 1298 / 64 / 330 | 37.21 / 57.28 / 265.01 | 0 / 0 / 0 | 4.83 / 6.94 / 25.93 | **41.99 / 63.16 / 274.28** | 0% | 88.1 / 120.3 |
| **on 默认（提前提交）** | 760 | 1362 / 1298 / 64 / 538 | **49.06 / 80.91 / 164.06** | **0.02 / 0.07 / 11.26** | 5.14 / 7.94 / 38.85 | **54.25 / 87.70 / 169.08** | **0.253%** | 105.7 / 154.0 |
| **on + LS_TRACK_AFTER_PLANES=1** | 716 | 1362 / 1288 / 74 / 572 | **51.28 / 82.25 / 229.63** | **0.02 / 10.34 / 27.30** | 5.59 / 8.66 / 37.00 | **58.10 / 89.86 / 240.02** | **2.233%** | 115.2 / 164.5 |

- 全部 `done frames 1362 lost 0`（日志 elapsed 48.0/48.6/49.0 s；驱动约 59–60 s）；计数守恒：968=1298−330、760=1298−538、716=1288−572 ✓。`after_flag` 在第三组 timing 中为 `true`，前两组无此标志。
- **on 默认相对 off（同一轮）**：geometry P50 **+11.85 ms（+31.8%）**、P95 **+23.63 ms（+41.3%）**；pack_write +0.31/+1.00 ms；writer P50 **+12.26 ms（+29.2%）**、P95 **+24.54 ms（+38.9%）**；呈现写包行 968→760（−21.5%），ready_overwrites 330→538。等待仍可忽略（P50 0.02 / P95 0.07 ms，占 writer 0.253%）。
- **平面后提交（after-planes）相对默认 on**：wait P50 仍 0.02，但 **P95 0.07→10.34 ms（≈148×）、max 27.30 ms、占总 writer 2.233%**；geometry P50 49.06→51.28、writer P50 54.25→58.10 / P95 87.70→89.86；写包行 760→716、ready_ow 538→572、旧 ms 105.7→115.2（P50）/154.0→164.5（P95）。→ **在本机移动提交到 planes 后反而更慢**，与 Codex 本机“writer 略降但 wait P95 增至 1.487 ms”的方向相反（本机 wait 长尾大得多）；**不应默认开启该实验开关**。

## 2) `geometry_parts_ms` 九段（ms）

| 段 | off P50 / P95 | on 默认 P50 / P95 | after-planes P50 / P95 | on默认−off P50 |
|---|---|---|---|---:|
| submit | 0.01 / 0.01 | 0.06 / 0.13 | 0.01 / 0.01 | +0.05 |
| prepare | 7.32 / 11.63 | **10.44 / 18.87** | **8.72 / 14.19** | +3.12 |
| planes | 4.56 / 10.74 | **7.92 / 19.78** | **5.42 / 13.30** | +3.36 |
| surfaces | 3.96 / 8.74 | 5.31 / 12.72 | 5.99 / 13.73 | +1.35 |
| edges | 6.46 / 12.78 | **8.49 / 17.38** | **10.50 / 23.31** | +2.03 |
| sensor | 4.79 / 8.89 | 5.12 / 11.64 | 6.38 / 14.58 | +0.33 |
| opacity | 3.35 / 5.66 | 3.84 / 7.26 | 4.86 / 8.94 | +0.49 |
| map | 2.97 / 4.64 | 3.09 / 5.23 | 3.72 / 6.52 | +0.12 |
| jpeg | 2.49 / 4.04 | 2.66 / 4.67 | 3.07 / 5.25 | +0.17 |

- **after-planes** 的确让前段接近 off（prepare 8.72 vs 7.92、planes 5.42 vs 4.56；相对默认 on 降低 1.72/2.50 ms），提交开销按设计计入 surfaces（5.31→5.99）。但随后跟踪线程与后段重叠，使 **edges P95 17.38→23.31、surfaces、sensor、opacity、map、jpeg 全部变慢**，且组包前等待长尾 P95 10.34 ms 成为新开销，总 writer 反而更差。→ 调度对照结论与 Codex 一致：保持默认提前提交。
- **on 默认仍慢于 off**：额外 ~12–24 ms 分散在 prepare（+3.1）、planes（+3.4）、edges（+2.0）、surfaces（+1.4）等段（P50），说明这些含 NumPy/OpenCV 的结构阶段与跟踪线程/后台负载竞争。PR #31 优化了 prepare/planes 绝对量，但本轮单次读数无法隔离收益。

## 3) 与 15:46 `timing2`（PR #29，6488499）的横向参考（条件不同，仅参考）

- off：geometry 37.21/57.28（本次）vs 40.09/70.81（前次）→ 本次更快；writer 41.99/63.16 vs 45.84/77.64；rows 968 vs 893。
- on：geometry 49.06/80.91 vs 45.84/72.17 → 本次更慢；writer 54.25/87.70 vs 50.87/77.69；rows 760 vs 823。
- 前次 off 后跑 on 亦出现 on 更高；本次可能受 Cursor 后台活动/GPU 时钟/CPU 占用变化影响。**不能据单项断言 PR #31 让 on 变慢或让 off 变快**；需要在低占用、轮换顺序（如 off,on,off,on 或 ABBA）的受控重复中比较。可确定的是：wait 仍极小（P95 0.07 ms）、after-planes 在本机明显更差、默认保持提前提交。

## 4) 数据与结论
- 数据：`out/objects_rt/pr31_off/stream.jsonl`（968 行含 timing 九段）、`pr31_on/stream.jsonl`（760 行）、`pr31_after/stream.jsonl`（716 行）；日志 `lead_pr31_{off,on,after}.log`。
- 结论：PR #31 保持默认提前提交、实验开关默认关是正确选择；本机 after-planes 增加 wait P95 至 10.34 ms 且拖慢后段，不建议开启。下一步若要缩小 on−off 差距，需降低 prepare/planes/edges/surfaces 与跟踪线程的争用，并在无后台负载时做受控重复以确认 PR #31 默认优化的真实收益。
