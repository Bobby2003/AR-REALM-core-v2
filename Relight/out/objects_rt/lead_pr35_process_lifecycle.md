# PR #35 进程回退/生命周期修复 · lead 验证（合并 68673d0，2026-12-21 17:28–17:33）

PR #35（Codex `9dc53076`，基于 `7c78fcc`）合并为 **`68673d0`**：进程模式回退时仅同步已完成包的 generation 计数、不复制锚点；失败帧跳过，下一帧从新组重新确认；关流释放 wrapper 引用；异常回退清理失败任务栈帧对共享 NumPy 视图/管道缓冲的引用。+72/−3：stream_room.py +11/−3、test_objects_rt.py +45、stream_timing.md +16；不改默认线程、超时、推理、跟踪规则/包结构。

## 1) 审阅阶段（worktree `pr-35` = 9dc53076）
- lead 默认与进程环境（`LS_STREAM_TIMING=1 LS_TRACK_PROCESS=1 LS_OBJECTS=1 LS_TRACK_AFTER_PLANES=0`）相关测试均 **OK**。
- Codex 证据：Python 3.11/3.12/3.13 真实断管、进程退出、就绪后无回复（约 7 s 回退，5+2 s，无响应期间新帧可被覆盖）均成功回退本地线程，无旧锚残留、组号不回退、关闭后无活动子进程；弱引用检查三个 NumPy 视图释放；四套环境 ABBA（每轮新建 Stream，chair_666 61 帧×4遍，首帧重置，线程/进程/进程/线程）各 244 包逐帧 SHA-256 一致；子进程就绪 RSS 54–69 MiB、运行采样 73–103 MiB（macOS ps rss 含共享页，不等同整机新增/峰值），Stream 初始化含预热 88–175 ms、正常关闭 11.7–14.3 ms；3.12/NumPy1.26.4/contrib4.10 进程 writer P95 两轮 24.56/25.13 ms，单测命令设 OPENBLAS_NUM_THREADS=1 后 15.21/14.99 ms；159 项单测、3.11/3.13 三模块各79。建议保持显式 opt-in、after-planes 关闭；OpenBLAS 变量单独对照；嵌入式不能 spawn/内存紧张仍用默认线程。

## 2) 合并后 lead 原始 ONNX/CUDA 进程模式整轮（`68673d0`，17:32–17:33）
- 命令：`live_scan.py --out out/objects_rt/c35_proc --replay ../temp/tum/fr1_room_52full.npz --seconds 600`，环境 `LS_STREAM=1 LS_STREAM_TIMING=1 LS_OBJECTS=1 LS_TRACK_PROCESS=1 LS_TRACK_AFTER_PLANES=0 LS_REPLAY_SLEEP=.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`；无并发浏览器。用户 Stellaris 未运行；Cursor 应用后台仍占 GPU ~22%（本时段负载较 ABBA 时轻）。
- **scan rc0；`done frames 1362 lost 0 elapsed 51.2 s`；驱动 63.8 s；stream.jsonl 843 行（seq 1–1362）；843/843 timing 行 `tracking_process=True`（无回退线程）。**
- 计数：`pushed 1362 / predicted 1292 / pending_overwrites 70 / ready_overwrites 449`（843 = 1292−449 ✓）。等待 `wait_tracking_ms` P50 0.02 / P95 0.98 / max 10.93 ms（仍远小于 writer）；`geometry_ms` P50 43.64 / P95 68.24 / max 202.50；`pack_write_ms` P50 5.34 / P95 8.71；`writer_ms` P50 49.32 / P95 75.45 / max 210.43；旧 `ms` P50 103.1 / P95 146.8。
- 九段 P50：submit 0.06、prepare 8.79、planes 5.46、surfaces 4.23、edges 7.39、sensor 5.51、opacity 3.82、map 3.55、jpeg 2.82 ms。吞吐 843 行/1.36k帧（与上一轮 v1.37 实况线程 783 行、ms96.2/P95 153.9 相当偏优；本轮更轻负载，writer49.32 vs ABBA proc 72.4）。
- **子进程内存（Windows psutil 采样）**：`live_scan` 自身还有一个发布子进程（RSS 逐步增至 ~1.39 GB，非跟踪器）；`TrackingProcess` 的跟踪子进程在运行中稳定 **RSS 82–87 MiB**（采样 14.3s–51.5s，PID 34236；启动后首采 82.0），与 Codex macOS 73–103 MiB 同量级。psutil 的 `private` 计数显示 ~830 MiB，与 RSS 明显不一致，未将其当作跟踪器私有内存结论（Windows 计数口径待核）。运行结束检查无残留 `tracking_process`/`live_scan` python 子进程（psutil 递归仅见 publisher 及外部进程；结束另查 python 命令行无 tracking_process）。
- **杯锚（该整轮）**：cup 68 行，区间 [150,157] [275,303] [387,387] [620,624] [637,736] [1112,1114]。白杯候选 [150,157]/[275,303] 更连续；蓝银罐 [620,624]/[637,736] 保留；**[387] 单帧仍复现**——Codex 对齐原始 RGB 说明 387 是画面左边缘残留透明瓶（误检），943 为笔记本屏幕左下/转轴（误检），1069 在插排深色小物（误检），1088–1091（本轮 1112–1114 邻近）确有显示器旁白容器（待核对）；因此 **PR #34 尚未在原机全序列消除所有透明瓶/其他单帧误检**，精度残余仍在。

## 3) 结论
- PR #35 正常路径无回归：lead 原机进程模式整轮全部 843 行 `tracking_process=True`、无回退、输出到 1362、吞吐/等待/写入正常、无残留子进程；跟踪子进程 Windows RSS ~82–87 MiB（与 Codex 一致量级）。回退代次/共享帧释放由 3 个 Python 版本单测/真实断管/退出/无回复覆盖，lead 未在原机自动化复现真实断管（仅运行正常进程整轮 + 单测）。
- 结合此前两次原机实测（proc≈off、较 thread fps +11.8%、writer P50 −9.82 ms、tracking_process=true），**独立进程跟踪现可作为实时 objects 的推荐 opt-in 配置**（`LS_OBJECTS=1 LS_TRACK_PROCESS=1 LS_TRACK_AFTER_PLANES=0`）；默认线程保持不变，OpenBLAS/低负载绝对值/内存口径待进一步验证。
- **仍未最终验收**：杯单帧误检（387 透明瓶、943 屏幕、1069 插排小物）与其他文具容器、桌面边缘锯齿白块/远桌/整体程序化观感；受控低负载绝对 fps（本机此时段后台重负载限制，最佳实况 17.8fps）；目标保持 active。
