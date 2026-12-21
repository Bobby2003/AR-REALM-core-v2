# Lead 真实相机验证（Orbbec Gemini 336L 已连接）· 实时窗框/百叶换装（2026-12-21 18:25–18:31）

用户通知“真实相机已经连上”。本机设备管理器见 **Orbbec Gemini 336L RGB Camera / Depth Camera（OK）**；`pyorbbecsdk` `Context().query_devices().get_count() == 1`。相机输出 640×400 RGB-D、内参可由 live_scan 正常读取；`scan_or_replay.py` 的探测逻辑会选真实相机而非 TUM 回放。条件：Windows、电源“平衡”、Cursor 后台占 GPU ~22–29%、Stellaris 未运行。

## 1) 真实相机原始流验证（暗窗 fallback 之前）
- 以**推荐进程模式**运行 `live_scan.py --out scan --seconds 75`：`LS_STREAM=1 LS_OBJECTS=1 LS_TRACK_PROCESS=1 LS_TRACK_AFTER_PLANES=0 LS_STREAM_TIMING=1 LS_REPLAY_SLEEP=.03333333 LS_GRID=384,160,448 LS_GORIGIN=-6,-2.5,-7`（未传 `--replay`）。
- **exit 0；`done frames 2039 lost 0 elapsed 76.9 s`；`meta.json` replay=False/final_replay=False, frames 2016, fps 27.2, t_elapsed 74.2, lost 0, fallbacks 0**；`scan/current.rgbd`、`color.jpg` 持续推进；真实相机彩色画面（`Relight/scan/color.jpg` → `out/objects_rt/camera_real_color.jpg`）：夜间室内，白墙、中央 3 扇窗（夜间暗窗/少量反光）、两侧蓝色窗帘、下方暖气片、蓝灰地面。
- `scan/stream.jsonl` 958 行（seq1–2039）：**958/958 `timing.tracking_process=True`，`timing.tracking_pid=35808` 唯一 PID（PR #37 新字段工作正常）**；pushed2039/predicted2028/pending11/ready1070；`wait_tracking_ms` P50 .02 / P95 .03；geometry P50 67.11 / P95 82.70；writer P50 73.25 / P95 89.37；旧 ms P50 147.8 / P95 184.1。运行结束无残留 tracking_process/live_scan 子进程。
- 同时以 headless Chrome 打开**正常实时模式** `objects_rt.html`（非 testStream）：标题“室内换装 · 实时物体”；aside **“相机 · #415/#417 · 12.0 fps”**；canvas 640×400；14 s 内 `present` 164 次（~12 fps）、GL 错误 0；7 个下拉控件均存在；右侧显示“自动标定 · 第 2 组 · **检出 0 类**”，桌子/转椅/窗户/杯状物全“未检测”。截图 `out/objects_rt/camera_real.png`（原始相机实时显示，无崩溃/无错误，但没有任何替换）。
- **原因**：逐帧 anchors 为空（generation 2）。在保存的真实帧上跑原 ONNX 结构与 ObjectTracker：
  - ADE 原始标签：window 类共 **14637** 半分辨率像素（≥1050），其中 **id8 窗玻璃 7633 像素、id18 蓝窗帘 7004 像素**（少量其他）；语义模型能识别窗/帘。
  - 但 `window()` 的亮窗路径以 `bright=(gray>96)` 开 5×5 做连通域：全图仅得 2 个巨大亮块，bounding fill **0.54 / 0.55 < 0.61**、window 标签占比仅 **0.02**（白墙/高光把玻璃连在一起）；窗玻璃本身在夜景里是暗的（window 组灰度 10%分位2、中位39、90%分位128）。因此没有候选 opening，亮窗检测器在夜景/暗玻璃+白墙场景失效。
  - 原型：改以 ADE 窗玻璃 `ids==8` 为 opening（7633 像素，bbox 半分辨率 (99,0,93,95)），环带拟合平面 normal≈[-0.13,-0.17,-0.98]、入射 den_p90≈−1.00、宽≈1.62m、高≈1.70–1.78m、宽/高0.96、中心离地1.85m（>0.91）——几何门槛全部通过。

## 2) 暗窗/夜景 fallback（commit `18b2587`，v1.42 code；objects_rt.py + test_objects_rt.py）
- 在 `ObjectTracker.window()` 原亮窗 `choices` 循环之后：**若 `choices` 为空**，用 `opening=(self.ids==8)`（仅 ADE 窗玻璃，不含窗帘 id18）作为候选：
  - 要求 opening 像素 ≥1050、bbox min(w,h)≥30、面积 ≥ bbox 的61%、**平均灰度 <110（仅暗窗；不影响日光路径）**；opening 完整在画面内，或**只允许顶部裁切**（相机上仰；左右/底部裁切仍拒绝）。
  - `ring=(dilate(opening,19)&~opening)`；`self.surface(ring,'window',.045)` 拟合平面；法向朝相机；沿用 right/up 基；采样光线入射 p90 ≤−.28；与平面求交后 1–99 分位 extents：0.29<宽<3.4m、0.29<高<2.6m、0.34<宽/高<4.3；地面已知时中心离地≥0.91m（沿用原门槛）。
  - 通过后 append 到 `choices`，由**原有** `self.track('window', center, right, up, [w,h,.045], dilate(opening,15), .87)` 做 2 次命中显示/平滑/mask；不修改亮窗路径、默认开关、进程调度、渲染/样式/协议。
- **单测**：新增 `test_dim_measured_pane_is_tracked_when_bright_detector_has_no_pane`（暗窗+实测玻璃深度 → 第2帧出 window 锚点、mask 非空、宽<2m）。lead 原机：默认 **101 tests OK**；进程计时环境 **87 tests OK**。
- **原模型稳定性回归**（原始 ONNX/CUDA）：fr1_desk `failures=[]`，desk62/cup41 不变，无新增 window 锚；chair_666 `failures=[]`，desk60/chair21/cup49 不变；**新观察**：resize 扰动变体出现 `window 0→1` 单帧（此前无；不构成 failures，倾向背景暗窗被新 fallback 识别，需后续核对/可收紧）；其余变体无 window。**原机白色杯/蓝罐指标仍为 PR #38/#39 后：fr1_desk 杯 41/64、chair_666 蓝罐 49/61。**

## 3) 加 fallback 后真实相机实时验证（18:30–18:31）
- 再次相机 38 s、推荐进程模式（`--out scan --seconds 38`，环境同上），同时 headless Chrome 正常 `objects_rt.html` 实时查看：
  - **相机 exit 0；`done frames 1048 lost 0 elapsed 39.0 s`；stream 481 行（seq1–1048）；481/481 `tracking_process=True`、`tracking_pid=45940` 单一 PID**；最后计数 pushed1048/predicted1037/pending11/ready556，wait .011ms，writer44.35ms。
  - **window 锚：480/481 行发布**（首帧 seq1–14 尚未确认，seq15 hits=2 开始；`window anchor rows {'window':480}`）。size 稳定 **[1.59–1.61, 1.69, 0.045]m**；第一锚 center [-0.297,-1.019,2.91]，末帧 [-0.119,-0.78,3.013]（39 s 内中心移动约0.39m/收敛漂移，待进一步平滑/稳健化；期间相机位姿/depth在前几秒初始化）。
  - **浏览器正常实时模式**：标题“室内换装 · 实时物体”；aside **“相机 · #480 · 12.6 fps”**；canvas640×400；13 s 内 present 162 次（~12.4fps）、**GL 错误 0**；右侧面板 **“自动标定 · 第 2 组 · 检出 1 类”**，**窗户 “已定位 · 211 次”**（窗框象牙白、窗内帘胡桃百叶可选），桌/椅/杯未检测（当前画面确实没有这些目标）。
  - **截图 `out/objects_rt/camera_real_window.png`**：真实相机夜间房间（蓝窗帘、暖气片、蓝灰地面、白墙）中，中央窗洞被**象牙白窗框 + 胡桃木百叶**覆盖，正好位于两片蓝窗帘之间，窗帘/暖气片/墙面/地面保持原图；窗框上沿贴画面顶端；百叶整体横条纹理可辨。**这是真实相机实时输入下首次七类之一（窗户）被自动标定并实时换装的实证。**
  - **目视残留**：百叶左半出现若干**白色水平裂纹/锯齿断条**（原窗中梃/玻璃反光/实测玻璃深度遮挡或半分辨率掩码投影造成）；右半较完整；窗锚中心 39s 内漂移约0.3–0.4m（尺寸稳），可能造成框边缘不稳定；真实相机当前只看到窗户这一个目标类，桌/椅/杯不在视野所以未检测是正常。

## 4) 结论 / 下一步
- **真实相机链路已打通**：Orbbec Gemini 336L 实时 RGB-D 27fps 采集 → live_scan/Structure → 推荐进程跟踪（tracking_process=True、tracking_pid 可采样、wait≈0.01–0.03ms）→ `objects_rt.html` 正常实时模式（相机 12fps、GL0）→ 自动标定窗户并渲染窗框/百叶。暗窗 fallback 补齐了原亮窗检测器在夜间/暗玻璃场景的盲区，且不改日光/TUM 路径。
- 需继续：① 修复/减轻真实相机百叶左侧白色断条（检查玻璃实测深度/中梃遮挡、mask/投影与 shader 深度测试；可尝试放宽窗玻璃自身的遮挡或使用环带/全窗矩形）；② 窗中心漂移（初始/持续）平滑/稳健；③ 在真实相机前移到桌/椅/杯场景验证其余类（目前视野仅窗）；④ 对 resize 变体新增单帧 window 评估是否收紧暗窗 fallback（如增加连续性/尺寸稳定性门槛）；⑤ 低负载 ABBA 与最终验收。目标保持 active。
