# 实时物体自动检测 lead 探针（2026-12-21）

对象：现有 `RealityEdit/indoor_ade512.onnx` 的完整 150 类 ADE20K argmax（不是在线 LUT 的 7 类粗映射）。
输入：`temp/tum/fr1_room_52full.npz`，seq−1 帧；CPU onnxruntime（4 线程）单帧推理约 145–185 ms；logits 128×128 → argmax → 最近邻放大到 320×240 做连通域。
类别并集：chair=[19 chair,30 armchair,75 swivel chair,31 seat]；desk=[33 desk,15 table,11 dining table]；window=[8 windowpane,63 blind,18 curtain]；cup 候选=[98 bottle,125 pot,135 vase,47 sink,142 plate,147 glass]（模型无 cup/mug 类）。

## 1) 单帧类别可用性（px 数为 320×240 网格）
| seq | 主要检出 | 说明 |
|---|---|---|
| 546 | **chair 27,051**；seat 1,986；refrigerator 5,510；towel 4,169；curtain 864 | 近景旧转椅清晰可检 |
| 666 | **desk 15,050**；**chair 8,490 + swivel chair 8,072**；computer 7,959；windowpane 1,383；plant 1,405 | 桌、转椅、显示器都能分出来 |
| 672 | desk 13,996；chair 8,636；windowpane 2,395；swivel chair 2,343；computer 7,304 | 同上 |
| 1198 / 1200 | **windowpane 32,889 / 38,269**；desk 2,654/2,146；computer 2,606… | 主窗清晰可检（含窗帘区域） |
| 701 | desk 27,486；computer 9,042；plant 951；bottle 104 | 桌面很大；饮料罐只有 bottle 104 px（不可靠） |
| 907 | desk 12,449；**windowpane 10,016**；computer 9,064；curtain 3,055；chair 1,108 | 窗与桌都检出 |
| 505 | floor 34,630；wall 32,032；curtain 5,266；chair 1,727；ashcan 983 | chair 为远处/局部椅，需几何门控 |

## 2) 噪声与误检（原始逐帧 argmax 不能直接用）
整段 40 个 seq 的探针（见 `lead_ade_probe_rows.json`，bbox 为 320×240 坐标、z 为 bbox 中心原图深度）显示：
- desk/table 类极不干净：seq 1、24、60、150、1000、1100、1150、1230、1300、1340 等无键盘桌/或只见少量台面时仍常有 12k–48k px 的 desk/table 区域（白色墙/天花板/床/桌面反光都会触发）；seq 1100 达 48,581 px（整幅）。不能仅靠语义面积置信。
- chair 类同样有误检：seq 500（9,697 px @(208,0,112,162) z=1768）可能为远处亮面/其它家具；seq 24、60、100、620、950、1260、1340 均出现 1k–7k px 的非目标/小区域；seq 546 最大 23,029 px（320×240）才是真正近景目标。
- window 类会被天花板/窗外/亮墙触发（seq 306、450、850、1000、1186 等），但 1198/1200 的 33k–38k px 是主窗；需要限制在已拟合墙面附近 + 矩形/亮度/深度一致性。
- cup 候选（bottle/pot/vase/glass/plate…）噪声大：各帧常有 200–1,200 px 误检，真正蓝银罐通常 <100–200 px 或完全不触发 → 必须依赖桌面平面 + 小直立 blob 几何 + 颜色/尺寸门控，不能用语义当检测器。

## 3) 对架构的含义
- 单帧 ADE 类只能作为**候选/先验**；稳定实时检测需要：**多帧跟踪（同一实例在空间中持续一致）+ 几何验证**：
  * desk：水平面拟合（法向 ≈ −gravity、floor 上方约 0.55–1.0 m、面积/距离合理、与 computer/键盘位置相容）比语义更可靠；语义只做邻域先验。
  * chair：要求候选连通域在约 0.3–1.1 m 高度范围内、位于地面附近、具有一定体积/高度、连续多帧（或高置信首次后锁 track）；用 depth 世界点云拟合座面/包围盒。
  * window：限制在拟合的竖直墙面平面/上方区域；语义 windowpane 占比高 + 区域横平竖直、深度/亮度一致；可跨帧累积固定到世界平面（平面坐标 anchor 自动生成）。
  * cup：在 desk 平面之上的小物体（高度 0.07–0.16 m、宽度 0.04–0.10 m、底座接近桌面、非键盘/鼠标/显示器），颜色先验仅作加权，找不到就不渲染。
- 实时性：整轮 1362 帧上 ADE 推理在在线里本来就走 GPU torch 绑定；CPU 单帧 145–185 ms 只是探针数字，不代表在线帧率。建议 150 类输出只在现有 predict 里多返回目标类证据（不额外推理一遍），并对齐到现有半分辨率/整分辨率网格。
- 该探针只是 lead 的快速可行性验证（40 帧采样，不是最终检测器）；数据/脚本细节供 Codex/Cursor 参考。
