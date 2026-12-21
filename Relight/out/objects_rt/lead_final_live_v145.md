# Lead 最终代码集成实况（v1.44 `79ff649` / docs `de8a9ee`，2026-12-21 18:48–18:50）

对象：`objects-rt-wip@de8a9ee`（代码 `79ff649` = PR#32–39 + Cursor v1.33/1.35/1.37 渲染 + lead 暗窗 fallback `18b2587` + 窗画质/定向修补 v1.44）。原始 `RealityEdit/indoor_ade512.onnx` + CUDA；推荐进程模式环境 `LS_STREAM=1 LS_OBJECTS=1 LS_TRACK_PROCESS=1 LS_TRACK_AFTER_PLANES=0 LS_STREAM_TIMING=1 LS_REPLAY_SLEEP=.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`；TUM `fr1_room_52full.npz` 1362 帧；并发 headless Chrome `check_stream.cjs objects`（1180×810）。电源平衡、Stellaris 未运行、Cursor 后台 GPU 约 0%。旧 v1.40 捕获/流本地移至 `browser_v140_before_v145/`、`scan_v140_before_v145/`（原证据仍在归档 468dddd）。

## 1) scan（`lead_final_live_v145.log`）
- **scan rc0；`done frames 1362 lost 0 elapsed 46.6 s`；驱动/总耗时 56.3 s；stream 1001 行（seq1–1362，单调无重复）。**
- **1001/1001 timing 行 `tracking_process=True`（无回退），`tracking_pid=34580` 单一 PID。**
- `wait_tracking_ms` P50 **0.01** / P95 **1.58 ms**；`writer_ms` P50 **38.47** / P95 **70.67 ms**；`geometry_ms` P50 **31.51** / P95 **46.33 ms**；计数 `pushed1362 / predicted1324 / pending_overwrites38 / ready_overwrites323`（1001=1324−323 ✓）。
- 锚点行数：**desk 591、cup 85、window 69、chair 31**（共1001行）。cup 行覆盖早段白杯 [134..156]、中段白杯 [277..292]、蓝银罐 [612..724]；在本轮更快的发布节奏（~1001行）下，cup 锚点在部分发布行上出现单帧缺省（如 680–712 区段 hits 从35单调递增到52、center 平滑 [0.675,1.137,−1.492]→[0.682,1.164,−1.498]，但 687/692/711 等个别行无 cup 字段）；固定顺序原始 ONNX 稳定性仍为 fr1_desk 杯 41/64、chair_666 杯 49/61（见 §3）。tracker 追踪持久（hits 不重置），单行输出抖动/预测缺帧为残余时序现象，不掩盖报告。
- window 行数 69（比 v1.40 的46多；暗窗 fallback/新定向在 TUM 某些帧也参与；`199-materials` 目视正常）。

## 2) browser（`lead_final_live_v145_browser.log` + `browser/`）
- **browser rc0；65 组抓帧（347 文件，seq 21…1356）+ times.json；65/65 抓帧 GL 错误 0。**
- `Verified styles` = **top, table, mug, rim, blind, fabric, seat 七项全通过**；页面 **“TUM 回放 · #1362 · 21.7 fps”**，最终计数 920 present（timestamps 20.668 fps，非受控但低负载接近 off 22.5/proc 22.0，受本轮并发/页面截图影响）。
- 抓帧锚点角色：desk 61、cup 10、window 9、chair 5；含 cup 抓帧 **134、152、277、612、633、650、660、677、695、712**；含 window 抓帧 **182、199、209、388、405、1046、1049、1191、1209**；含 chair 抓帧 543、609、612、660、677。
- **lead 目视**：
  - `browser/199-materials.jpg`：TUM 木框窗场景，新渲出的**象牙白矩形窗框 + 胡桃木横百叶**覆盖右下窗格，百叶连续、无白色裂纹/锯齿；其它原木框与白色百叶保持原图；v1.44 窗层 alpha=1、旧窗 mask 不遮挡对 TUM 亮窗无回归。
  - `browser/695-materials.jpg`：桌面场景，橡木木纹覆盖右侧台面大面，键盘/鼠标/显示器/蓝色胶带/纸张保留原图，画面出现带柔和杯底接触阴影的青瓷色杯（含 cup 锚点）；台面/物体边缘仍有锯齿状留白与程序化观感（已知残余）。
  - 65 组 + times 证据已入库；cup 抓帧集中在早/中白杯与蓝罐，晚段 [1080..] 本轮未在发布行中抓到（ABBA 低负载 proc 与之前 v1.40 曾出现）。

## 3) 最终代码 v1.44 的原始 ONNX 稳定性与测试
- default 测试（v1.44 修改后）：**101 tests OK**（含暗窗单测；此前 v1.42 报告默认101/进程计时87均 OK）。
- 原始 ONNX/CUDA `check_objects_stability.py`（v1.44 `79ff649`，与 PR#38/39+fallback 相同）：
  - **fr1_desk**：`failures=[]`；base desk62/62、**cup 41/64**，rigid 41/41 0.00；reverse both35 p95 14.91、stride3 both8 6.01、resize both39 2.73、noise both40 5.93；cup 下标 [21..29,32..63]（缺30–31），相邻步长 p95 **3.73mm**；desk 62/62 各变体不降。
  - **chair_666**：`failures=[]`；base desk60/60、chair21/21、**cup 49/61**，rigid 全部 0.00；reverse both：desk60、chair13（p95 135.82）、cup42（p95 23.01）；stride3 both：desk20、chair6（p95 8.37）、cup15（p95 15.95）；resize：desk60、chair20（p95 27.03）、cup44（p95 13.24）；noise：desk60、chair20（p95 26.72）、cup47（p95 10.10）。**resize 变体仍出现 `window:0/1` 单帧新锚（暗窗 fallback 副作用，不构成 failures）**，待后续收紧。
- 性能：低负载 ABBA（`lead_abba_proc_lowload_260ec9e.md`，GPU空闲）off 22.473/thread 19.424/proc 21.963 fps，proc −2.27% vs off、+13.07% vs thread；本轮 v1.44 集成浏览器 21.7fps 与之量级一致（本实况并发截图、非受控）。

## 4) 结论与残余
- **最终代码 v1.44 在原始 ONNX/CUDA、推荐进程模式、含浏览器七类样式切换的整轮集成通过**：100% `tracking_process=True`、单 tracker PID、GL0、65 抓帧、七类样式全通过；TUM 亮窗无回归，真实相机夜间窗户画质可用（`lead_real_camera_window_polish.md`）。
- 残余（如实保留）：① 固定顺序白杯 41/64，仍缺 30–31；蓝罐49/61；② 本轮发布行 cup 单帧缺省/碎片（hits 单调、视觉样本正常；ABBA proc 两轮连续，thread/部分集成轮有碎片，发布/预测时序一致性待优化）；③ 渲染台面边缘锯齿白块/部分覆盖/程序化观感；④ 真实相机世界 center 随 live SLAM/深度波动（投影对齐良好）；⑤ 真实相机当前仅窗户类在视野；⑥ TUM chair_666 resize 单帧 window 副作用；⑦ OpenBLAS_NUM_THREADS=1 原机对照未测（文档已备）；⑧ 文具容器其他误检间歇残余。
- 当前 `objects-rt-wip` = `de8a9ee`（v1.45 docs；代码 `79ff649`）；本报告作为 v1.46 docs 与 browser65/scan1001/日志入库。
