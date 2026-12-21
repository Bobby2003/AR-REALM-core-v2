# Lead 低负载受控 ABBA：object tracking off / 默认线程 / 独立进程（原始 ONNX/CUDA，2026-12-21 18:35:36–18:42:08）

测试对象：`objects-rt-wip@260ec9e`（v1.43 docs / code 18b2587 = PR #37+#38+#39 + lead 暗窗 fallback）。条件：Windows 本机 RTX 4060 Laptop、原始 `RealityEdit/indoor_ade512.onnx`（CUDA）、电源方案**平衡**、用户 `stellaris` 未运行；**Cursor 后台 GPU 基本空闲：六轮开始前 `nvidia-smi` utilization 全为 0%（after 仅第五轮后出现 1%）**，与先前重负载 ABBA（Cursor 后台占 GPU 20–29%，绝对 fps ~11–12）不同。headless Chrome 1180×810，TUM `fr1_room_52full.npz` 1362 帧回放，`check_stream.cjs bench-off`（stream.html 无物体层）vs `bench-on`（objects_rt.html，线程/进程物体跟踪）。脚本 `temp/ours_objs/abba_proc.py`（cooldown 8s，等待 GPU idle）；原始数据 `out/objects_rt/lead_abba_proc_lowload_260ec9e/`（6 轮 metrics/times/stream/scan.log/browser.log + summary.json）。

## 顺序与原始轮次
off → thread → proc → proc → thread → off（每配置 2 轮，约 56–57 s/轮）。
| 轮 | 模式 | fps | present 帧数 | present P50/P95 ms | geometry P50 ms | wait P95 ms | writer P50/P95 ms | stream 行数 | pushed/predicted/pending/ready | tracking_process | GPU before→after (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | off | 21.859 | 978 | 102.54 / 159.51 | 29.91 | 0 | 37.20 / 81.06 | 983 | 1362/1321/41/338 | – | 0→0 |
| 2 | thread | 19.133 | 849 | 115.00 / 168.37 | 37.81 | 0.04 | 46.10 / 90.31 | 852 | 1362/1320/42/468 | –（线程） | 0→0 |
| 3 | proc | 22.010 | 985 | 105.19 / 152.47 | 30.54 | 2.09 | 37.66 / 84.91 | 990 | 1362/1328/34/338 | **True** | 0→0 |
| 4 | proc | 21.916 | 981 | 104.73 / 159.27 | 30.48 | 0.91 | 37.75 / 89.96 | 982 | 1362/1327/35/345 | **True** | 0→0 |
| 5 | thread | 19.715 | 882 | 112.72 / 161.84 | 37.14 | 0.06 | 44.31 / 84.18 | 885 | 1362/1327/35/442 | –（线程） | 0→1 |
| 6 | off | 23.087 | 1032 | 96.82 / 150.86 | 27.93 | 0 | 34.46 / 76.41 | 1039 | 1362/1328/34/289 | – | 0→0 |

各轮 scan_rc=0、browser_rc=0，first≈21–24、last=1362；所有轮 GPU after 为 0–1%、显存 62–63 MiB（测试期间后台无重负载）。九段 P50 在各配置内部两轮一致（见 summary.json）。

## 汇总（中位数，两轮）
| 配置 | fps（两轮值） | fps 中位 | present P50 / P95 ms | writer P50 / P95 ms | geometry P50 ms | wait P95 ms | present 帧数 | stream 行数 | ready_ow |
|---|---|---|---|---|---|---|---|---|---|
| **off** | 21.859, 23.087 | **22.473** | 99.70 / 155.20 | 35.83 / 78.74 | 28.92 | 0 | 978, 1032 | 983, 1039 | 338, 289 |
| **thread（默认）** | 19.133, 19.715 | **19.424** | 113.90 / 165.10 | 45.21 / 87.25 | 37.48 | 0.04–0.06 | 849, 882 | 852, 885 | 468, 442 |
| **proc（opt-in 推荐）** | 22.010, 21.916 | **21.963** | 105.00 / 155.90 | 37.71 / 87.44 | 30.51 | 0.91–2.09 | 985, 981 | 990, 982 | 338, 345 |

## 对照差值（中位数）
- **proc vs off**：fps −0.510（**−2.27%**，21.963 vs 22.473）；present P50 +5.30 ms（+5.3%）；P95 +0.70 ms；writer P50 **+1.88 ms**（+5.2%）；writer P95 +8.70 ms；geometry P50 +1.59 ms；stream 行数均值 off1011→proc986（−2.5%）。→ 独立进程跟踪在干净低负载下仍只比完全关闭物体层低约 2%，绝对实时帧率约 **22 fps**。
- **thread vs off**：fps −3.049（**−13.57%**，19.424 vs 22.473）；present P50 +14.20 ms（+14.2%）；P95 +9.90 ms；writer P50 **+9.38 ms**（+26.2%）；writer P95 +8.51 ms；geometry P50 +8.56 ms（+29.6%）；stream 行数均值 off1011→thread869（−14.1%）；ready_ow 均值 off313.5→thread455（+45%）。线程等待极短（P95 0.04–0.06ms），代价来自 GIL/CPU 竞争（geometry 的 prepare/planes/surfaces/edges 等）。
- **proc vs thread**：fps **+2.539（+13.07%）**；present P50 −8.90 ms；P95 −9.20 ms；writer P50 **−7.50 ms**；writer P95 +0.19 ms（持平）；geometry P50 −6.97 ms；stream 行数 +13.5%；ready_ow 341.5 vs 455（−25%）。proc 等待尾部 P95 0.91–2.09 ms（远小于每帧 ~50–100ms 量级），有时略高但换来几何/写入大幅下降。

## 与先前重负载 ABBA 对照（`lead_abba_proc_7c78fcc.md`）
- 重负载（Cursor 后台 GPU 20–29%）：off 中位 12.169、thread 10.985、proc 12.277 fps；proc vs off +0.9%、proc vs thread +11.8%、thread vs off −9.7%。**结论方向一致**：线程使 fps 降约一成，独立进程几乎消除该开销；本次低负载干净数据更精确：thread −13.6%、proc −2.3%（仍略低于 off）、proc 较 thread +13.1%。
- 绝对帧率：本机干净低负载 off≈22.5fps、proc≈22.0fps、thread≈19.4fps（1180×810 headless Chrome、原始 ONNX/CUDA、TUM 回放；受浏览器/模型/分辨率/驱动影响，非通用承诺）。此前低帧率主要含 Cursor 后台占 GPU 的重负载。

## 对象/杯锚观察（bench-on 轮；off 不启用物体）
- **proc 两轮**：`[[127,156],[274,294],[607,722]]` 与 `[[146,156],[274,294],[612,723]]`——连续、无单帧碎片；早段白杯（含暗窗 fallback 版本）、中段白杯、蓝罐稳定。tracking_process 两轮均 True。
- **thread 两轮**：轮2 `[[149,157],[277,292],[607],[623],[638,724],[1083],[1105,1112],[1138]]`；轮5 `[[131,133],[150,157],[275,294],[610,724],[1080,1089]]`——tracker 本身在相同种子下因调度时序/帧流差异仍出现早段/晚段碎片（如 607、623、1083、1138 单帧），proc 两轮未见；不改变性能结论，但对象侧持续性/时序一致性仍有残余，Ongoing。

## 结论与建议
- **推荐 opt-in 进程模式**（`LS_TRACK_PROCESS=1 LS_TRACK_AFTER_PLANES=0`，配合 `LS_OBJECTS=1`；默认仍线程、不改启动脚本）：真实相机 27fps 采集 + 推荐进程跟踪 wait≈0.01–0.03ms；TUM 整轮含浏览器干净低负载下 proc≈22fps，较默认线程 +13%，仅比完全关闭物体低 2.3%。OPENBLAS_NUM_THREADS=1 对照仍未在原机做（PR#37 文档已给方法，见 stream_timing.md）；本次未设置该变量。
