# Lead 真实相机窗户画质/稳定性修补（2026-12-21 18:41–18:46，code 79ff649 / v1.44）

承接 `lead_real_camera_window.md`（v1.42 暗窗 fallback，真实相机首次渲出窗框+百叶，残留：百叶白条裂纹、窗框矩形倾斜/偏移、center 漂移）。本轮在真实 Orbbec Gemini 336L 上连续验证两个中间版本并保留证据。

## 1) 现象复现与根因
- **白条/锯齿边**：`camera_real_window.png`（18:30 首版）放大 `camera_real_window_crop.png` 可见百叶内多处白色水平裂隙，右/左边缘锯齿；旧窗语义掩码 `mask==3` 10021 半分辨率像素，包含 ADE ids8 窗玻璃空洞（窗中梃/玻璃反光被标为其他类）。分析保存帧 `camera_real_window_current.rgbd` + `camera_real_window_stream.jsonl`：
  - 旧窗掩码内实测深度与拟合窗平面差 t−z 的 99% 分位约 +0.037m（>0.095m 约 0.09%），**并非深度遮挡本身大面积触发**；但 shader 窗分支 `alpha` 会因相邻像素 `tag!=id` 每边减 0.22（空洞/边缘处降到 0.12–0.56），把**原图旧窗亮框/反光透出来**形成白条；同时 `z<t-.095` 会保留旧窗中梃/反光前景，在锚点倾斜时产生锯齿边。
  - 另存 `camera_real_mask_overlay.png`：绿色旧窗 mask 与红/蓝锚点矩形并不重合，anchor 更新受每帧平面法向抖动驱动。
- **矩形倾斜/中心滑动**：第二轮（先只把窗结果 alpha 改为 1，`camera_real_window2.png` / `camera_real_window2_crop.png`）仍见矩形变小、倾斜、右侧蓝色锯齿；流显示 `up_z` 由 −0.061→+0.152（约 8° 倾角漂移）、center 平滑摆动。根因是暗窗 fallback 对每帧细环带重新 RANSAC 拟合平面，法向/倾角抖动被投影到 3D 锚点。只改 alpha 不足以解决，故继续做方向冻结 + 旧窗不遮挡。

## 2) 修补（code `79ff649`，v1.44；`objects_rt.py` +12，`objects_rt.frag` +9/−4）
- **跟踪器**（仅在暗窗 fallback 分支）：若 `prev` 已有 window 跟踪且带 right/up，则沿用首次稳健拟合的 `right`、`up`（`normal=unit(cross(right,up))`），只用当前有效环带点 `median(pts@normal)` 重新锚定平面偏移（≥20 点）；首帧仍用 `surface` RANSAC。日光亮窗路径不变。
- **窗 shader**（layer2 else 分支）：① 遮挡判定改为 `if(t<.2||(z>.2&&z<t-.095&&id!=3))discard;`——旧窗自身 mask（id==3）的玻璃/窗框/反光实测深度不再把新窗矩形打出洞，旧窗 mask 之外的真实前景（窗帘等）仍遮挡；② 窗框 trim 结果与百叶/罗马帘结果 `alpha=1.`（完整不透明矩形），不再受语义空洞/掩码边缘衰减影响把旧窗亮框透出来；不修改桌面层/椅/杯/其他层。
- **测试**：lead 原机 default 101 tests OK（含暗窗单测）；已提交 objects_rt.py/objects_rt.frag（test 已在 18b2587 提交）。fr1_desk/chair_666 原始 ONNX 稳定性在 v1.42 后为 failures=[]/杯41/49等；v1.44 仅动暗窗 fallback 后续帧方向 + 窗 shader，不改杯/桌/椅路径。

## 3) 真实相机第三轮实时验证（18:44–18:46，推荐进程模式，`cam_real5.log`）
- 相机：`live_scan.py --out scan --seconds 38`（真实相机，推荐进程环境同前）exit0；stream **498 行（seq1–1064）**，**498/498 `tracking_process=True`，`tracking_pid=41588` 唯一 PID**；**window 锚 497/498 行**（首帧确认后全部）。
- **锚几何稳定性**：冻结后 `right`/`up` 逐帧变化量 ptp 均 **0.000**（修复前 up_z 变幅 0.213）；size 均值 **[1.564,1.636,0.045]m**、ptp [.086,.099,0]；center 首 [−.305,−1.02,2.907] → 末 [−.174,−.849,2.951]、ptp [.391,.55,.074]（行间最大跳变 .077m）。**说明**：世界坐标 center 仍随真实相机 live SLAM/深度/ADE opening 变化约 0.4–0.55m；本轮不冻结世界中心（需跟随真实位姿/尺度漂移），投影对齐由截图核对良好。此前“方向冻结消除倾斜”有效，世界中心漂移作为 live SLAM/开孔噪声现象继续观察。
- **浏览器正常实时模式**（非 testStream）：headless Chrome `objects_rt.html`，`cam_check.cjs` 截屏；状态 **“相机 · #503 · 12.8 fps”**，canvas640×400，12s 内 present154 次（~12.8fps）、**GL0**；右栏 **“自动标定 · 第 2 组 · 检出 1 类 / 窗户 已定位 · 227 次”**（窗框象牙白、窗内帘胡桃百叶）；桌/椅/杯仍未在视野。
- **截图 `camera_real_window3.png`（v1.44）**：真实夜间房间两片蓝窗帘之间，**直立象牙白窗框 + 连续胡桃木百叶**完整覆盖原窗洞；相对 `camera_real_window.png`（首版）与 `camera_real_window2.png`（中间版），**白色横向裂纹/断条和右侧蓝色锯齿基本消失**；百叶上半仍有细窄浅色叶缘高光（属样式自然高光，不再是大块原窗透出）；蓝窗帘/暖气片/白墙/地面保持原图；窗框上沿贴画顶、左右在窗帘内。第三轮真实相机实时窗框+百叶换装达到可用画质。
- 证据：`camera_real_window3.png`、`camera_real_window3_current.rgbd`、`camera_real_window3_color.jpg`、`camera_real_window3_meta.json`、`camera_real_window3_stream.jsonl`、`cam_real5.log`；对照 `camera_real_window.png`/`camera_real_window2.png`、crop 图、`camera_real_mask_overlay.png`、`cam_real4.log`、`cam_real.log`、`cam_real2.log`、`cam_real3.log`。

## 4) 结论 / 残余
- 真实相机窗户实时换装：从“能检测能画”提升到**画质可用**——旧窗 mask 自身不遮挡 + 完整不透明窗矩形 + 首帧方向冻结，消除白条裂纹/倾斜；真实相机链路（27fps 采集 → 进程跟踪 100% True → 正常实时 UI 12.8fps GL0 → 窗户自动定位并渲出窗框百叶）稳定。
- 残余：① 世界坐标 center 仍随 live SLAM/深度/开孔变动（约0.4–0.55m/38s，尺寸稳定±5%，投影画面目视对齐；非 TUM 固定位姿）；
② 当前真实相机视野只有窗，桌/椅/杯仍需把相机对准相应物体后验证；③ 百叶浅色高光可再柔化（观感非功能）；④ 暗窗 fallback 在 TUM chair_666 resize 扰动产生单帧 window（见 v1.42 报告；未影响杯/桌/椅 failures=[]），待 Codex/后续评估是否收紧；⑤ OpenBLAS/更低负载进一步调优与最终验收。
