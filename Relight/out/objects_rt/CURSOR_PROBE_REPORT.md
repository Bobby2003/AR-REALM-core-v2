# Cursor 探针报告：`objects_rt_probe.py` 与 `ObjectTracker` 对照（2026-12-21）

> **⚠ 需随下次快照修正（Cursor，16:30）**：`e66718a`（v1.25）起直到 `origin/objects-rt-wip` = `36e4bd9`，`objects_rt.frag` 里误带了一段 Cursor 的**临时调试着色**（`onDesk=…` 之后的 `if(layer==0&&id==0&&styles.x!=0&&!onDesk){… vec4(0,1,0,.7) …}`）：桌面材质开启时，所有未着色像素会被涂成红/绿/蓝/黄半透明。这是快照时工作树里诊断用的代码，不是功能。工作树已删除（见下文 v1.27），请以工作树 `objects_rt.frag` 为准；v1.25 之后用“桌面”样式拍的实况图需重拍。

> **最终状态（Cursor 渲染侧，截至 `eaca1df` + 工作树）**
> - 各对象的核对结论与残留见 `Relight/OBJECTS_RT.md`“验收状态与已知残留”表；本报告后文按版本（v1.4–v1.16）记录每次改动的证据图与审计。
> - 渲染侧已完成：桌面近/远覆盖与平整检测、整桌（抽屉柜避腿、实测桌面处不画桌体、矩形 3 包确认）、窗框/百叶/亚麻帘、椅面软包、整椅（`model`/`partial="back"`/`null`）、陶瓷杯（擦除 + 轴向插值 + 边缘羽化），以及 `stream.frag` / `objects_rt.frag` 的 `textureLod` 性能修复（页面物体绘制 RTX 4060 约 1–2 ms）。
> - 需跟踪侧继续的项：多桌实例、白杯长漏检与误锚（如 375 的水瓶、1270/1289 的纸盒），以及开物体后 `geometry_ms` 增加 13–16 ms 的 CPU 争用（PR #27 实测，等待跟踪可忽略）。`desk.model` L 形跳变（PR #25）与椅扶手/侧板（PR #28）已由 Codex 处理。
> - 整轮帧率需受控交替测量：`temp/cursor_debug/ab_full.ps1`（ABBA 顺序、每轮前等待无重任务且 GPU 空闲、记录电源方案与 GPU 温度/频率、逐轮保存 metrics/stream.jsonl 并输出中位数与范围）。结果见文末“受控整轮 A/B”。

本文件只覆盖分工 (a)：ADE-150 + 深度的离线探针。未改 `stream_room.py` / `stream.frag` / `stream.js` / `objects_rt.py`；v38 基线未动。

## 结论

1. **探针不应替换 `ObjectTracker`**：在 Codex 的 `verify_objects_rt.py` 套件上，探针在短片段冷启动（`start_*`）和 desk 中心稳定性上明显更差，单帧几何也更慢（p95 38–48 ms vs 8–21 ms）。
2. **但有三处做法在同一套件上明显更稳，建议移植到 `objects_rt.py`**：
   - **窗格用“玻璃在墙面之后”拆分**：窗框木条落在墙面上，玻璃/百叶的深度在墙面之后（或无回波）。把墙面 (u,v) 3 cm 栅格上的 `window 概率 > .5` 与 `墙后比例 > .5` 相与，再做连通域，就能把 ADE 连成一片的两扇窗分开（fr1_room 起点 400 时，中间窗从合并的 half 1.37 m 变为 0.57 m，中心误差 0.73 m → 0.12 m）。
   - **度量单位的门槛，而不是像素计数**：探针所有面积门槛都在墙面/桌面 cm 栅格上，因此 `resize`（0.75×）下：cold_window window 27/27 帧、p95 36 mm（ObjectTracker 12/21、356 mm），cold_desk cup p95 5 mm、多检 0（ObjectTracker 25 mm、多检 10）。ObjectTracker 的 `candidate.sum()<650`、`support.sum()<530`、`components(...,600)`、`chair.sum()<850`、`components(chair,830)` 等是绝对像素数，0.75× 下像素少 44%，这就是 `resize` 下 desk miss20 / window miss9 的直接原因。建议按 `(z/fx)·(z/fy)` 换成 m²，或至少按 `(w·h)/(640·480)` 缩放。
   - **杯子用桌面高度图多阈值切割 + 等高检查**（1 cm 顶面图，切 2/4.5/7 cm，要求 ≥55% 足迹高于 0.55×峰值），不依赖颜色。ObjectTracker 杯子用 `blue=(b-r>26)&(b-g>14)&(r<115)` 颜色先验，这是本场景蓝色罐子的特征，换场景（白瓷杯）会失效，违背“不硬编码、新场景自动标定”的要求。
3. **修了探针自身一个真 bug**：空输入（深度全 0）后桌面仍报 `present`。现在足迹上无深度时只隐藏、不删除轨迹（套件 `blank_leaks` 全部为空）。`test_objects_rt_probe.py` 覆盖此项（变异测试确认能抓到旧行为）。

## 鲁棒性对照（同一 `evaluate()`、同一 `Structure.predict(full=True)` 标签）

格式：`同时检出/基准帧 p95漂移 m漏检 a多检`。ObjectTracker 数据来自 `validation9/*/stability.json`；探针来自 `cursor_probe_stability/*/stability.json`（`temp/cursor_debug/probe_stability.py` 生成，argmax 标签转 one-hot 组分数）。

| 片段 | 变体 | 类 | ObjectTracker | 探针 |
|---|---|---|---|---|
| fr1_desk | base | desk | 62/62 | 47/47 |
| fr1_desk | start_21 | desk | 41/42 40mm m1 | **0/35 m35** |
| fr1_desk | resize | desk | 60/62 125mm m2 a1 | **0/47 m47** |
| fr1_desk | noise | desk | 61/62 71mm | 46/47 184mm |
| cold_desk | start_20 | desk | 40/41 76mm | 32/41 514mm m9 |
| cold_desk | reverse | desk | 59/60 224mm | 33/52 657mm m19 a9 |
| cold_desk | resize | cup | 28/31 25mm m3 a10 | **46/47 5mm m1 a0** |
| cold_desk | noise | chair | 14/15 24mm a2 | **13/14 2mm** |
| cold_desk | noise | cup | 29/31 15mm a10 | **47/47 27mm a1** |
| cold_window | resize | window | 12/21 356mm m9 | **27/27 36mm a1** |
| cold_window | reverse | window | 20/21 357mm a4 | 23/27 2672mm a5 |
| cold_window | start_20 | window | 20/21 83mm | **0/23 m23** |
| chair540 | noise | chair | 5/9 291mm m4 | **13/13 11mm a2** |
| chair540 | resize | chair | 9/9 3mm | 13/13 893mm a11 |
| 全部 | 单帧 p95 | — | 8–21 ms | 21–48 ms |

完整表见 `cursor_probe_stability/`（每片段 `stability.json`）。探针的冷启动短板来自重力锁定：需要 ≥8 帧、≥2000 内点、跨度 ≥0.8 m 的地面才锁定，60 帧片段从中段开始往往锁不上。ObjectTracker 的冷启动地面判定（Codex 正在放宽 `fit/surface` 的 `cold_floor`）在这一点上更合适，不建议移植探针的锁定方式到短片段。

## 全序列结果（fr1_room 1362 帧，step 2）

与手工标定锚点（同一世界系）对比：

| 类 | 基线（seq 1 起） | 起点 400 | 刚体变换（seed 3） |
|---|---|---|---|
| window 中心 | 0.099 m（half 0.59×0.60，手标 0.67×0.65 含窗框） | 0.122 m（half 0.57×0.62） | 窗 #105 0.07 m，其余 0.000 |
| cup 底心 | 0.039 m（637–743 连续跟踪） | 0.063 m | 0.000 |
| chair 地面中心 | 0.057 m | 0.066 m | 0.000 |
| desk 平面高度 | −0.022 m（倾角 5.2°） | −0.062 m | 0.000 |

- 重力：锁定于 seq 155；基线与全局参考差 2.6°，起点 400 差 1.0°；刚体变换下 0.02°。
- 时序（present 区间）见 `cursor_probe/calibration.json` 的 `present`；窗在 179–1289 共 7 段，桌 11 段，杯 8 段，椅 6 段。
- 叠加图：`cursor_probe/{25,301,...,1301}-objects.jpg`；墙面投票图 `cursor_probe*/wall*-map.png`（上：窗概率，下：墙后比例，黄框为窗格）。图片被 `.gitignore` 忽略，需 `git add -f` 才能进归档。

## 已知问题（探针）

- 杯：杂物区仍有多个低置信候选（笔筒、盒子、手机）。试过用 ADE `small` 组概率排序，真杯 #52 得分 0.017，比杂物还低（ADE-150 无“杯”类），无效，已撤回。
- 窗：seq 907 木板墙上有一个误检窗（#77）；`reverse` 下窗中心漂移 2.7 m（反向时先见到的墙不同）。
- 桌：L 形桌被拆成多块；`resize` 在 fr1_desk 完全丢失（地面不足以锁定）。
- 椅：转椅只在座面可见时成立（需 ≥25 个座高 3 cm 格）。
- 性能：几何单帧中位约 20 ms、p95 约 49 ms（未优化，CPU numpy）；ADE 推理另计。

## 实时渲染改进（在 `4d88b91` 之上，未提交：`objects_rt.frag`、`objects_rt.js`）

按 issue 分工（渲染文件与整椅/整桌建模留给 Cursor），用真实 `.rgbd` 包离线渲染 `objects_rt.html`（`cursor_render/render_packets.cjs`：CDP 拦截 `current.rgbd` 换成指定包，不改共享 `scan/` 目录）。椅子包来自 `chair_clip_640_700.npz` 的 61 帧短回放（`live_scan.py --replay`，输出到 `out/objects_rt/cursor_chair666/`，`keep_packets.py` 逐帧保存）。

- **桌面覆盖与遮挡**：原来只画 `mask==1` 像素，标注漏掉的台面（键盘、鼠标四周的浅色边，桌面后部、左侧）留白，正是 lead 看到的“键盘区浅色半透明”。现在按实测高度判断：台面范围内、深度距桌面平面 < 0.6·(1.1 cm + 0.4 cm·z)、且上下左右 3 px 邻域同样平整的像素也画材质；高出台面超过 1.1 cm + 0.4 cm·z 的像素一律保留原图（原阈值 5 cm 会把键盘、鼠标画成半透明）。对照 `cursor_render/703-desk-{before,after}.jpg`、`1001-desk-{before,after}.jpg`：703 桌面后部和左侧补齐、键盘鼠标边缘紧贴；1001 合上的笔记本和显示器底座保持原样。
- **整椅模型**：坐垫/靠背原为椭球（厚约 15 cm，像气球），改为圆角盒（超二次曲面，法线用对偶指数），坐垫厚 10 cm、靠背厚 9 cm，下加底壳和靠背连接件。对照 `chair25-model-{before,after}.jpg`、`chair21-model2-after.jpg`（赤陶）。
- **已目视、未改**：软包 `chair25-fabric.jpg`、百叶 `1203-blind.jpg`、亚麻 `1203-linen.jpg`、杯子（三维杯身+把手）。整桌模型的抽柜位于模型左端，可能与真实桌腿交叠（`chair25-model-after.jpg` 右侧），仍是程序化叠加、未擦除原物。

## v1.5 渲染审计（在 `42032fb` 之上，未提交：`objects_rt.frag`、`objects_rt.js`）

按 Codex `audit_object_styles.js` 口径（RGB 差 > 30 计为变化）重跑七类×两款。20 帧（520 540 544 548 652 659 665 666 670 681 696 1190 1193 1196 1199 1200 1204 1208 1210 1227）来自 `cursor_full/` 全回放包，`audit_run.cjs` 用 CDP 拦截 `scan/sample*` 喂 `?audit=1` 页面，不写共享 `scan/`。v14 = `42032fb`，v30 = 本轮。全部帧关闭后均 `restored`；`test_objects_rt_probe test_objects_rt test_stream_room test_scan_or_replay test_verify_objects_rt` 51 OK。对照图与 `audit_*.json` 在 `cursor_audit_v15/`；拼图已刷新为左 v14、右 v39（含后续各版改动）。

| 帧/开关 | v14 变化像素 | v30 | 说明 |
|---|---|---|---|
| 1227 桌面 | 64183 | 74217 | 近处 L 形桌延伸段补齐，杂物（书、电话、手柄、鼠标）保持原图 |
| 1208 桌面 | 5570 | 11616 | 1.4 m 内台面补齐；更远桌只画标注像素 |
| 652 桌面 | 56293 | 55420 | 与 v14 基本一致，键鼠仍不透明 |
| 666 / 696 杯 | 1991 / 1974 | 4085 / 3884 | 增量为擦除杯底旧物（蓝色罐）后的周边填充 |
| 1196 帘 | 48576 | 52923 | 帘向窗框下沿延伸 2.5 cm，窗台亮线消失 |
| 1227 整桌（只开整桌−只开桌面） | 4794 | 4794 | 整桌结构像素不变；Codex 记录中此处为 0，本机复测不为 0 |

改动：

- **桌面贴纸穿色/桌沿缺块**：深度噪声按距离平方增长，台面容差改为 1 cm + 0.45 cm·z²；中心像素与四邻（3 px）都需在容差内，且五点平均高度 < 0.35×容差（平均后噪声约 2 mm，可排除高 ≤1 cm 的键盘前沿）。1.4 m 内允许在锚点台面外 0.8 m 内补 L 形延伸，更远只扩 2 cm。见 `1227-top1.jpg`、`1208-top1.jpg`、`652-top1.jpg`。
- **键鼠透色**：高出台面超过容差的标注像素保留原图，652/1227 键盘、鼠标、手柄均不透明。1208（约 1.7 m）键盘右缘仍有零星木纹点。
- **杯底旧物**：新增 `erase` 层（选杯款时开启），在杯掩码外扩 5/9/14 px 的环内，用八方向第一个非杯像素的稳健均值填充，再画三维杯身。666/696 原蓝色罐消失（`666-mug1.jpg`、`696-mug2.jpg`）；665 杯底仍残留小尖角，填充略斑驳。
- **百叶/亚麻**：两款都向窗框下沿内侧延伸 2.5 cm，消除窗台亮线；亚麻改为六道横向鼓起+折痕+粗纱结（`1196-blind{1,2}.jpg`）。
- **整桌材质**：木质抽柜原为青绿柜体配黄铜色把手，与橡木台面不协调；改为胡桃木纹柜体、浅一档的抽屉面、暗钢桌腿。石面钢架的台面原为正弦波纹（像等高线），改为多尺度斑驳加细砂粒的哑光青石。见 `652-table{1,2}.jpg`、`1227-top2.jpg`。
- **软包外溢**：软包像素超出座椅锚点盒（x ±12 cm、z +20 cm、高于椅高）即丢弃，544/548 外溢减少约 30 px，作用小。
- **整椅错位（未解决，跟踪侧）**：544/548 真椅被画面右缘截断，锚点中心落在可见部分，模型左移。试过按靠背剪影在渲染端配准（未覆盖率 544 1.8→1.4%、548 3.7→5.2%），时好时坏且残留在掩码外，已撤回。需 `objects_rt.py` 在截断时冻结尺寸/外推中心，留给 Codex。

仍未解决：整椅截断错位（Codex PR #21 已给 `chair.model`，渲染端已读取）；665 杯底小残留与填充斑驳；>1.4 m 远桌补洞；整桌抽柜与真实桌腿交叠（程序化叠加未擦原物）。

## v1.7 渲染耗时（在 `247c359` 之上，未提交：`objects_rt.frag`、`objects_rt.js`）

`bench_run.cjs`：无头 Chrome（`--use-angle=d3d11`，实际 GPU 为 Intel UHD 核显，非 NVIDIA），640×480，真包。每种状态先预热 10 次，再连续 120 次触发重绘并 `readPixels` 1 像素同步，取单帧均值（ms）。“相机”为相机原图视图，“关”为实时换装且全部关闭，“开”为该帧可用开关全选第一款。无其他重跑在进行。

| 帧 | 相机 | 关（前） | 开（前） | 关（后） | 开（后） |
|---|---|---|---|---|---|
| 544 椅 | 1.1 | 28.0 | 27.8 | 19.9 | 18.2 |
| 652 桌 | 0.8 | 25.9 | 26.3 | 19.5 | 20.0 |
| 666 桌椅杯 | 0.8 | 35.6 | 34.7 | 22.0 | 24.1 |
| 1196 窗 | 1.1 | 18.8 | 19.7 | 13.2 | 13.0 |
| 1208 桌窗 | 1.0 | 28.1 | 28.5 | 14.7 | 15.8 |
| 1227 桌 | 0.9 | 21.8 | 22.1 | 15.2 | 16.3 |

- 原来全部关闭时仍为每个锚点各画一遍全屏层，叠加层共 8–17 ms。现在没有选中任何款式时跳过叠加，未选的层不画，椅、窗、杯三层裁剪到锚点框外扩 24 px；桌面层可越出锚点框，仍画全屏。
- 主要耗时在桌面层的四邻平整检测：数据相关循环里用 `texture()`，ANGLE 的 D3D11 后端为求导数把循环展平。改为 `textureLod(…,0.)`（标签、深度邻域、接触阴影、杯擦除），并把 `transpose(axes)*R` 提到循环外。叠加层全开现为 0–2 ms，20 帧审计与 v30 相比各计数差 ≤50 px、全部 `restored`，单测 57 OK。
- **给 lead 的建议（未改主文件）**：`stream.frag` 有十余处循环内 `texture()`，同样问题。仅在测试中用 CDP 换入 `#version` 后加一行 `#define texture(s,p) textureLod(s,p,0.)` 的副本：实时换装底图 652 / 666 / 1227 由 17.6 / 19.8 / 14.5 ms 降到 9.7 / 9.4 / 6.7 ms；652、1196、1227 共 15 个开关状态的 PNG 逐像素相同（最大差 0）。只验证了 remat 视图；`stream.frag` 若有采样器启用 mipmap，需逐处改。数据见 `cursor_audit_v15/bench*.json`。

### `stream.frag` 独立补丁（未应用到主文件）

`cursor_audit_v15/stream_textureLod.patch`（`lod_patch.py` 生成，`git apply --check` 在仓库根目录通过）：把 13 处 `texture(s,p)` 逐处改为 `textureLod(s,p,0.)`，不用宏。mipmap 安全性按 `stream.js` 核对：

| 采样器 | 过滤 | 有无 mipmap | 本补丁 |
|---|---|---|---|
| photo、dataMap、pastDepth | NEAREST | 无 | 改（6、1、2 处） |
| past | LINEAR | 无 | 改 |
| occupancy（3D，`texStorage3D` 1 级） | LINEAR | 无 | 改 |
| brick、wood | LINEAR_MIPMAP_LINEAR | 有 | 原本已用 `textureLod`，不动 |

所以对每个调用 `textureLod(…,0.)` 与原来完全等价。`stream_resolve.frag` 无循环内采样，不改。

六个视图同帧核对（`modes_run.cjs`，CDP 换入补丁副本，PNG 无损，ms/帧，前→后）：

| 帧 | 实时换装 | 相机 | 重光 r | 表面 t | 反照率 v | 掩码 |
|---|---|---|---|---|---|---|
| 652 | 19.2→10.1 | 0.9→0.9 | 19.0→10.2 | 2.9→2.6 | 10.2→10.0 | 1.0→0.9 |
| 1196 | 12.5→6.3 | 0.9→0.9 | 12.4→6.0 | 2.5→2.7 | 6.1→6.1 | 1.1→1.1 |
| 1227 | 14.2→7.1 | 1.0→0.9 | 15.3→7.3 | 2.9→2.5 | 8.0→7.0 | 1.0→1.3 |

18 张 PNG 逐像素相同（差异像素 0）。限制：同一静态包反复重绘，时域复用（`past`/`pastDepth`）只走了单帧路径；连续回放下的复用分支需 lead 在整轮里再核对。

### RTX 4060 页面绘制耗时

同一 `bench_run.cjs` 加 `HIGHGPU=1`（Chrome `--force_high_performance_gpu`，实际 `NVIDIA GeForce RTX 4060 Laptop GPU`，ANGLE D3D11），当前 `objects_rt` 着色器；“旧底图”用 CDP 换回补丁前的 `stream.frag`。ms/帧：

| 帧 | 相机 | 关（旧底图→新） | 开（旧底图→新） |
|---|---|---|---|
| 544 | 0.37 | 2.12→1.12 | 1.83→1.54 |
| 652 | 0.33 | 1.50→0.97 | 2.15→1.18 |
| 666 | 0.41 | 1.57→1.01 | 2.08→1.98 |
| 1196 | 0.41 | 1.14→0.82 | 1.26→0.81 |
| 1208 | 0.42 | 1.18→0.77 | 1.40→0.93 |
| 1227 | 0.42 | 1.31→0.69 | 1.42→0.99 |

独显上整页绘制全开也只有约 1–2 ms，补丁省 0.3–1 ms，换装开/关差别在 1 ms 内。旧整轮基准 off 19.47 / on 15.65 fps（p50 111.5 / 121.7 ms）的瓶颈因此不在浏览器 GPU 绘制，更可能在 Python 端或传输解码（短片回放的网格发布日志样例中 `lat` 700–1400 ms，大头是 `mesh`、`col`；未逐帧剖析）。整轮端到端 fps 仍需最终版测量。数据：`bench_rtx4060*.json`。

注：以上均为单帧耗时（ms），不是 fps；如 20 ms ≈ 50 fps。仅为本机核显、页面绘制部分，不含解码、网络与 Python 端；最终整轮端到端口径另测。

## v1.11 远处桌面（在 `a4e5225` 之上，未提交：`objects_rt.frag`）

台面外 0.8 m 的 L 形延伸从 1.4 m 内放宽到 2.2 m 内；1.4 m 外深度噪声更大，平整检测的四邻从 3 px 加宽到 6 px（均值阈值仍为 0.35×容差）。20 帧审计 `audit_v34`：全部 `restored`；桌面变化像素 1227 74,217→82,323、1204 6,019→8,371、1208 11,616→12,732、1200 5,273→6,236、652 55,420→56,175，其余桌帧 +300～+1,100。1227 键盘后方与右上台面补齐，杂物仍保持原图。1208 左侧和后排的远桌仍未覆盖：它们不在该锚点台面附近，或高度与锚点桌不同，属跟踪侧的多桌实例。座椅计数比 v32 少约 1,000–1,300 px，来自 v1.9 扶手缩小。单测 57 OK；桌面全开 652 / 1227 为 10.7 / 7.7 ms（已含 lead 应用的 `stream.frag` 补丁，关 9.9 / 7.0 ms）。

杯底擦除填充（同为未提交 `objects_rt.frag`）：原来八方向样本按颜色一致性加权平均，杯上方海报与下方桌面会混成棕色斑块。现在四条轴各取两端样本按距离插值，选两端颜色最接近的轴；四轴都不干净（差方 > .03）才退回加权平均。`cup_fill_v34_v35.jpg`（放大，左旧右新）：665 杯左侧斑块消失，桌沿与海报边缘连续；杯底下方仍留一小块蓝色旧罐尖，位于 14 px 搜索环之外。665/666/696 `restored`，杯变化像素基本不变（3,799 / 4,078 / 3,859）。

## v1.13 整桌抽柜与椅面误涂（在 `c30c6c2` 之上，未提交：`objects_rt.frag`）

- 抽柜内移（已在 `c30c6c2`）：原柜体贴在模型左端，正好压在真实桌腿上；现从端部内移 min(15 cm, 8%·桌宽)。652 真实黑色桌腿露在柜体旁边，不再被半遮。
- 椅面木纹线：v1.5 起的台面几何补洞会在 665/666/670 的真椅靠背上画出一条斜木纹线，因为桌面高度平面与椅背相交处在 3 px 邻域内高度近乎不变。现在几何补洞只用于未标注像素（`id==0`），椅、杯、窗标注像素不再被当成台面。`audit_v39`：20 帧全部 `restored`；665/666/670 桌面变化像素各少约 1,000（即误涂线），其他帧桌面计数与 v34 相同；整桌计数 ±600 内的变化来自抽柜内移；单测 57 OK。
- lead 13:58 整轮 `bench-on`（`out/objects_rt/bench-on/metrics.json`）：显示 573/1362 帧、13.05 fps、延迟 p50 144.9 / p95 192.4 ms。上节测得 RTX 4060 页面绘制 1–2 ms，可见端到端瓶颈不在着色器。

## 端到端耗时拆分（交给跟踪侧）

`stream_split.py` 读 lead 13:58 两轮整轮的 `stream.jsonl`（Python 每包 `ms`、`stamp`）与 `times.json`（浏览器呈现）：

| 轮 | 包数 | 流 fps | Python ms/包 p50 / p95 | 包间隔 p50 | 浏览器延迟 p50 / p95 | 延迟−Python p50 |
|---|---|---|---|---|---|---|
| bench-off | 739 | 16.6 | 102.9 / 156.3 | 60.9 | 124.0 / 183.3 | 21.0 |
| bench-on | 572 | 12.9 | 123.9 / 168.5 | 75.4 | 144.9 / 192.2 | 20.8 |

浏览器只显示 573 帧，是因为 Python 只发了 572 包（不是丢帧）。传输、解码、绘制与呈现在开/关两轮都是约 21 ms。开物体多出的约 21 ms/包全部在 Python。

`profile_objects.py`（`chair_clip_640_700.npz` 61 帧×2，`c769bcc` 含 PR #22，CUDA ONNX）：

| 阶段 | p50 | p95 |
|---|---|---|
| `Structure.predict` | 19.6 ms | 24.3 ms |
| `predict(full=True)` | 19.4 ms | 22.9 ms |
| `ObjectTracker.update` | 27.9 ms | 37.3 ms |

`full=True` 的原始类别无额外开销。`update` 在写包线程内与 `scene.packet` 串行，正好对应多出的约 21 ms。cProfile 累计：`desk()` 约 19 ms/帧，其中 `cup()` 8.3 ms（PR #22 高度图）、`table_edge` 3.4 ms，`surface`/`fit` 2.6 ms；另有约 13 次/帧 `np.percentile`（1554 次共 265 ms）、`connectedComponentsWithStats`、`dilate`。

建议（Codex 定，`objects_rt.py`、`stream_room.py` 都不是 Cursor 的文件）：
- `update` 移到单独线程，与 `scene.packet` 并行。代价是物体锚点晚一帧，但该路径已用位姿投影，静物影响很小。
- 杯检测隔帧运行，确认后只在锚点附近局部更新。
- 合并 `np.percentile` 调用（一次传多个分位数），或改用 `np.partition`。

## PR #22 杯几何检测的渲染核对（`b35d8cf`）

用合并后的跟踪器重放 `chair_clip_640_700.npz`，包存 `cursor_chair666_v22/`（原帧 639+k）。杯锚点由 19 帧（PR #21 版 `cursor_chair666_v17`）增至 35 帧，新增 654、657、672–675、678–680、683–684、687–689、691–692。审计 664、674、684、696 全部 `restored`，两款均有变化。

`cup_pr22_zoom.jpg`（按包内杯框放大，左关右开）：664、696 原 Red Bull 罐完全被新杯盖住，位置与 PR #21 版基本一致；674、684 为新检出帧，罐同样被盖住。仍有：696 杯右侧擦除填充呈浅色块状晕；684 杯底下方留一小块暗色。`cup_pr22.jpg` 为整幅对照。

## PR #21 整椅校正的渲染核对（`4b3eea0` 跟踪器 + 本地 v1.7 着色器）

两段短片用当前 `objects_rt.py` 重新回放（`live_scan.py --replay`，`LS_REPLAY_SLEEP=.15`），包存到 `cursor_chair540_v17/`（`chair_clip_520_570.npz`，包号 k = 原帧 519+k）和 `cursor_chair666_v17/`（`chair_clip_640_700.npz`，原帧 639+k）。回放有丢帧：前一段 545–549 与 551–552 无包，后一段 641–647 与 665–671 无包，所以 548、665 无法核对。

- 椅锚点：541–544 完整 + `model`；550、553–559 `partial="back"` + `model`（靠背延续）；655–658 `model=null`（整椅停用、软包保留）；659–664 完整；672、674–678 靠背延续。
- 审计 12 帧全部 `restored`，软包、整椅两款均有变化。
- `chair_pr21_seat.jpg`：544 新版整椅右移贴合真椅，右缘旧深蓝只剩细条（旧版露出一整条）；554、674 仅靠背可见时模型仍贴在靠背上；663 新旧基本相同。整椅扶手垫在近距离俯视下呈深色椭圆；已由 8.8×31.6 cm 缩为 7.2×25 cm（常见办公椅尺寸），544 近处扶手仍明显，因其离相机很近。
- 审计结果：`cursor_audit_v15/audit_c540_v17.json`、`audit_c666_v17.json`、`audit_c666_old.json`；锚点清单脚本 `chair_anchors.py`。

## v1.14 杯擦除边缘羽化（`objects_rt.frag`，已随 `50c8388` 提交为 WIP；此处补验证）

- 擦除区由半分辨率标签决定，边缘呈 2 px 台阶；696（PR #22 包 57）杯下方的亮色块状光晕主要来自这道硬边。
- 改动：layer 3 用 8 方向行进中最近的出界距离 `edge` 做 alpha，`.35+.65*smoothstep(2,8,edge)`，外圈 2–8 px 与原图渐变，内部仍全填充。
- 对照 `cursor_audit_v15/cup_feather.jpg`：665 左侧台阶边消失；696 杯下亮光晕明显减弱；684 下方小块暗残留基本不变（在杯体内部，羽化不覆盖）。
- 回归：20 帧审计 v40 全部 true；`test_objects_rt test_stream_room test_scan_or_replay test_verify_objects_rt test_objects_rt_probe` OK。

## v1.15 1227 桌体下沿碎条（工作树 `objects_rt.frag`）

- 诊断图 `cursor_audit_v15/1227-desk_body_discard_debug.jpg`（临时着色，桌体 layer 4 在桌面以下的片元：红=无深度、蓝=桌面标签、绿=真实表面在前）：1227 跟踪得到的桌面近边比真实近边短约 5 cm，桌体前板投到真实桌面上；绝大部分已被正确遮挡（蓝/绿），漏出来的木纹碎条是**未标注但有深度的真实桌面像素**。
- 改动：layer 4 若该像素实测点位于桌面平面高度带内（与 layer 0 同一 `.01+.0045z²`）则丢弃——看得到桌面的地方不可能看到桌面下方的桌体。
- 结果 `1227-table1_v41.jpg`（左 v40 / 右 v41）：底部横贯的木纹条消失；左下真实桌沿下方的桌体保留。652 抽屉柜/前板不变。20 帧审计 v41 全 true，5 个测试模块 OK。
- 剩余（跟踪侧）：652/1227 近边的白色桌沿厚度带落在跟踪范围外，渲染器不能画出桌面板前沿；若 Codex 把 desk `size` 的近边扩到实测边缘（例如沿相机方向取桌面点的分位而非 RANSAC 内点盒），前沿会自动出现。

## v1.16 PR #23 渲染核对 + 桌体模型保持（工作树 `objects_rt.js`）

- 用 `fc7715a`（含 PR #23）重放 `chair_clip_640_700.npz` → `out/objects_rt/cursor_chair666_v23/`（原帧 639+k，46/61 包）。椅锚点与 v22 一致（34 包为回放丢包）；杯锚点 684 消失、690 新增，其余相同。审计包 25/35/45/57 全 `restored=true`。
- **发现（跟踪侧，@Codex）**：`desk.model`（桌体网格用的拟合矩形）在两个矩形间来回跳：长臂 1.2–1.6 m 与短段约 0.6×0.36 m（深度正好是 0.36 下限），后者旋转约 90°，即 L 形桌的另一臂/退化拟合。逐包统计（角度 >10° 或中心 >0.2 m 记一次跳变）：v22 11 次（3 次约 90°），v23 12 次（5 次约 90°：674、675、677、679、683、685）。684 在 v23 恰好落在短段上，桌体与抽屉柜被画到左侧笔记本桌前、压在椅子上（`desk_hold_684.jpg` 中图）。`desk` 锚点本身（桌面层用）稳定，只有 `model` 跳。建议跟踪侧在 `model` 上做与锚点相同的关联/平滑（例如与上一帧矩形 IoU 关联，或固定取最长臂），并避免 0.36 下限的退化矩形。
- **渲染侧缓解**（`objects_rt.js` `steadyDesk`）：仅桌体网格使用；与当前显示矩形方向差 <20°、中心差 <0.2 m 视为同一矩形，直接跟随；不同矩形须连续 3 包一致才切换；seq 断开 ≥12 或无 model 时重置；同 seq 重绘保持不变。按 v22/v23 包序离线模拟：可见切换 11→4、12→4（保持 2 包为 6/8，4 包为 2/2，取 3 作延迟折中）。684 结果见 `desk_hold_684.jpg` 右图（桌体回到键盘桌）。
- 回归：20 帧审计 v42 全 true，c666_v23h 4 包全 true，5 个测试模块 OK。不改 Codex 的椅 `model` 读取路径。
- 另：`profile_objects.py` 新增 `--no-profile`。本机（RTX 4060，CUDA，`fc7715a`，chair_666 61 帧×3）关闭 profiler：`ObjectTracker.update` p50 28.6 / p95 36.7 ms（开 profiler 30.5 / 38.6）；`predict` 20.7 / 24.1，`predict(full=True)` 20.3 / 23.6。profiler 只多约 2 ms，前述 ~21 ms/包结论不变。

## 亚麻/百叶目视核对（v42 审计图，`temp/cursor_debug/audit/v42/`）

- 百叶（1193–1210，blind1 木百叶 / blind2 亚麻卷帘）：铺满窗洞，叶片/褶与窗框方向一致，窗台保留，无溢出到墙面或桌面。
- 椅面织物（544/548/665/666/670，fabric1 绿色菱格 / fabric2 红色亚麻编织）：座面与靠背轮廓贴合，纹理随表面方向。小残留：544 原深色扶手与座椅右侧蓝色侧板仍为原色；666 靠背外缘约 2–4 px 深色描边。这些像素不在椅掩码内（半分辨率掩码边界），渲染器不越界着色以免染到背景；若需改善应在跟踪侧扩展椅掩码（扶手/侧板）。

## PR #24 后整轮拆分（lead 14:31–14:33 的 bench-off/on，`stream_split.py`）

| 1362 帧整轮 | 浏览器 fps | 浏览器 p50/p95 ms | Python ms/包 p50/p95 | 延迟−Python p50 |
|---|---|---|---|---|
| off | 12.91 | 156.0 / 227.1 | 127.8 / 191.7 | 25.2 |
| on | 10.89 | 177.6 / 249.3 | 149.6 / 217.7 | 26.9 |

- 本轮机器整体偏慢（off 的 Python 段由此前 102.9 升到 127.8 ms，off fps 16.83→12.91），绝对值不能与 13:5x 那轮直接比。
- **开/关差仍约 +22 ms/包，全在 Python 段**（浏览器侧开/关都约 26 ms），与 PR #24 之前的 +21 ms 相同 → PR #24 的单独提速在整轮里**尚未体现**。
- 单独计时（`profile_objects.py --no-profile`，`eaca1df`，chair_666 61 帧×3）：`ObjectTracker.update` p50 **23.1** / p95 32.1 ms（PR #23 时 28.6 / 36.7，−19%）。
- **更正（PR #27 计时后）**：下面的“等待跟踪结果在关键路径上”推断**不成立**。lead 用 `LS_STREAM_TIMING=1` 整轮实测，`wait_tracking_ms` P50 0.02 / P95 0.04 ms，占写包线程 0.04–0.06%；开物体多出的 13–16 ms 在 `geometry_ms`（跟踪线程与结构阶段争用 CPU），因此滞后一帧锚点不会提速，不建议做。原推断保留如下仅供对照：
- 原推断：组包前要等同帧跟踪结果；若该帧几何+JPEG 比 `update` 短，等待即落在关键路径上，并行只能省下两者的重叠部分。整轮中模型推理、建图线程同时占 CPU，并行段受 GIL/核数挤压。建议在 `stream_room` 记录每包"等待跟踪结果"的毫秒数，即可确定。如果等待占大头，可考虑让跟踪滞后一帧（用上一帧锚点 + 当前位姿投影，静物无可见差别）以完全移出关键路径。

## 受控整轮 A/B（`temp/cursor_debug/ab_full.ps1`）

- 脚本：ABBA 交替 off/on，每轮开始前等待无 live_scan/check_stream/审计进程且 GPU 利用率 ≤15%，再冷却 20 s；记录电源方案（本机当前“平衡”）和运行前后 GPU 利用率/温度/SM 频率/功耗；每轮把 `metrics.json`、`times.json`、`stream.jsonl` 复制到 `temp/cursor_debug/ab_full/<时间>/<序号>-<模式>/`，并用 `stream_split.py` 取 Python ms/包；最后输出 off/on 的 fps 中位数、范围和 p50。中断时连同 multiprocessing 子进程一起结束。`-DryRun` 只检查服务与顺序。
- **14:37 尝试未能开始**：没有任何重任务时，RTX 4060 仍持续 16–44% 占用，来自 `stellaris.exe`（游戏，11:49 起运行）和 Cursor。这很可能就是 lead 14:2x–14:3x 两轮 off/on 绝对帧率都比 13:5x 那轮低的原因（off 16.83→13.42/12.91 fps）。我没有关闭用户的程序；在等待中停止了脚本，已启动的第一轮 off 回放连同子进程一并结束，部分结果已删除。注意：这次中断前回放已改写 `out/objects_rt/bench-off/stream.jsonl`（lead 该轮 `metrics.json` 未变，其 Python 拆分数已在上节记录）。
- 受控测量前请关闭 Stellaris 等 GPU 程序，电源切到“最佳性能”并接通电源，然后 `cd Relight; powershell -File ..\temp\cursor_debug\ab_full.ps1 -Rounds 3`。
- **lead 15:29–15:42 受控 ABBA×3（Stellaris 已退出，用 lead 自己的 `abba_lead.py`）**：off 中位 16.91 fps（稳定），on 中位 13.54 fps（10.84–15.48），中位 −19.9%、p50 +23.6 ms、p95 +32.0 ms。
- **`ab_full.ps1` 修复**：lead 报告它在 Windows PowerShell 5.1 下跑不完——`$ErrorActionPreference='Stop'` 时 node/Python 的任何 stderr 行都被当成终止错误。现改为 `Continue` 并显式检查退出码；浏览器端用 `Start-Process -Wait` 分别重定向 stdout/stderr；回放进程先取 `Handle` 以便结束后读退出码；任一端非 0 退出即报错并保留该轮目录。默认空闲阈值改为 GPU ≤30%（Cursor 本身约占 20–23%）。`temp/cursor_debug/ab_smoke.ps1` 在 5.1 下验证：带 stderr 的 node 退出码 0、Python stderr 不中断且能解析拆分值。

## v1.25 桌面材质接续到杯擦除区（工作树 `objects_rt.frag` / `objects_rt.js`，在 `b7673e9` 上）

- 问题（lead 实况 `375-materials.jpg`）：桌面换成橡木且杯开启时，擦除区用原图周边颜色填充，原白桌面在新橡木桌上留下白色光环。v1.23（`2071ee2`）的第一版只按“周边点在桌面高度且带桌标签”判断，在 375 只去掉一小部分。
- 复现数据：从 `fr1_room_52full.npz` 切 330–390 帧 → `temp/cursor_debug/bottle_clip_330_390.npz`，用当前跟踪器重放到 `out/objects_rt/cursor_bottle360/`（原帧 = 329+包号）；杯锚点 337–387（实为水瓶，跟踪侧误锚）。
- 改动：
  - 新函数 `tabletop()` 复现桌面层的实际着色判据（桌标签且在桌面带内，或未标注但 4 邻域平整）。擦除区像素沿 8 方向走到擦除边缘外 4 px 取点，**按到达边缘的方向计比例**（深处不到边的方向不计），≥0.6 时桌面层用台面材质覆盖该像素（alpha 在 0.6–0.9 渐变，`detail` 不取原物明暗）；否则保留原图填充。
  - 擦除区内桌面层其他像素一律不画，保持擦除填充（避免原罐明暗印到桌面上）。
  - `cupBox` uniform（杯框外扩 32 px）：桌面层只在框内做这些判断，平时不增加全屏开销。
- 结果 `cursor_audit_v15/cup_on_oak_375.jpg`（左原图，右 桌面橡木+青瓷杯；上两行 375 旧/新，下两行 344 旧/新）：白色光环基本消失，橡木一直延伸到新杯边。剩余：375 瓶颈与红盖在杯掩码外（跟踪侧），杯上方靠红色文件盘处仍用原图填充（周边不是桌面，属预期）。
- 回归：665/666 的“桌+杯”与仅杯、仅桌相比，本改动只多 90–150 px 差异（其余差异来自分支上 stream 底图更新，关闭样式的图同样有）；20 帧审计 v43 全 true；5 个测试模块 OK。页面耗时（RTX 4060，桌+杯）：344 1.31→1.22 ms、375 0.99→1.02 ms，无变化。
- `audit_run.cjs` 增加 `<seq>-topmug.jpg`（桌面 1 + 杯 1 同时开启）。

## v1.27 桌面平面逐包校正（工作树 `objects_rt.frag` / `objects_rt.js`，在 `7a3d69e` 上）

- 问题（lead 实况 301/662/663）：桌面材质只盖住标签附近，键盘周围、笔记本两侧和远端台面留白，边界锯齿。临时调试着色（按拒绝原因上色）显示：远端白台面几乎全因“高出/低于桌面带”被拒，平整度只在窄边缘失败。
- 原因（`temp/cursor_debug/desk_refit.py` 按包实测）：锚点平面在其中心附近准确（标签像素中位偏差 ≤6 mm），但法向偏 1.1–2°。666 包上笔记本左侧台面 +35 mm、右后台面 −30 mm，超出 17–19 mm 的带宽。整段 chair 片段（包 9–61）估得的倾斜随帧平滑变化（z 向约 −20 mm/m），是锚点 `up` 的系统误差，不是噪声。包头 `planes` 里的平面是地面（与桌面差 0.74 m），不能直接用。
- 改动：
  - `objects_rt.js` 的 `refit()`：每包从 `upload()` 拿到的同一缓冲区读深度（头部之后的深度块，不改 `stream.js`），按 4 px 步长取 160×120 点，换到锚点坐标；只用 |高度|<5 cm、在桌面范围（尺寸/2+0.8 m）内的点，按 5/2.5/1.5/1 cm 逐步收紧内点，最小二乘拟合高度 = a·x + b·z + c。内点 <2000 或 |a|,|b|≥0.07、|c|≥3 cm 时不校正。结果按包号缓存，经 `level` uniform 传给着色器。
  - `objects_rt.frag`：`above(p)=p.y−dot(level,(p.x,p.z,1))` 取代 `origin.y+z·dir.y`，用于桌面带判据、4 邻域平整度和 `tabletop()`。材质贴图位置、整桌模型（层 4）不变。删除临时调试着色。
- 结果 `cursor_audit_v15/desk_level_refit.jpg`（每行：原图 / 旧 / 新；652、666、696、662、1227）。桌面像素：652 56.2k→67.7k（+20%）、659 +14%、665/666 +12%、696 +14%、1227 +11%、包 23（=662）31.8k→36.1k（+14%）。键盘、笔记本、鼠标、杯、书、手柄仍保持原样（键盘 +21–24 mm、笔记本 +28–42 mm，仍在带外）。670、1200–1208 内点不足，不校正，与旧图逐像素一致。bottle 包 33 的桌+杯图与 v1.25 目视无差别（右侧远处木色架子原图即为木色）。
- 校正量与 Python 原型逐位一致（666：−13.4/−28.2 mm/m、−1.3 mm）。JS 拟合预热后每包 0.25–0.38 ms（主线程，仅桌面样式开启且有桌锚时运行）。页面绘制（RTX 4060，桌+杯，bottle 15/46）：0.36/0.38 → 0.45/0.65 ms，与同轮测量噪声同量级。71 项测试 OK。
- 试过但撤回：深度图右/上边缘无深度带（约 40 px）从内侧台面延伸材质。无深度时看不到遮挡，662/670 把键盘末端、652 把黑色底座、1227 把桌沿外侧涂成橡木，收紧到锚点矩形并要求两点都是台面后仍有条纹，故不做；该白边属传感器限制。
- 仍留白：远端另一张矮约 3 cm 的后桌（666 右后）按不同平面处理，不涂；纸堆等低矮平物与台面同高时会被涂（与旧行为相同）。

## 复现

```
cd Relight
python objects_rt_probe.py --render 25,301,505,547,601,641,667,675,701,907,1001,1199,1201,1301
python objects_rt_probe.py --start 400 --out out/objects_rt/cursor_probe_start400
python objects_rt_probe.py --seed 3 --out out/objects_rt/cursor_probe_rigid
python ../temp/cursor_debug/probe_stability.py          # 四片段鲁棒性
python ../temp/cursor_debug/stability_table.py          # 与 validation9 对照
python -W error -m unittest test_objects_rt_probe test_objects_rt test_stream_room test_scan_or_replay test_verify_objects_rt   # 51 OK
node ../temp/cursor_debug/audit_run.cjs v30 520 540 544 548 652 659 665 666 670 681 696 1190 1193 1196 1199 1200 1204 1208 1210 1227
python ../temp/cursor_debug/montage.py v14 v30 out/objects_rt/cursor_audit_v15
node ../temp/cursor_debug/bench_run.cjs bench 544 652 666 1196 1208 1227   # OVERRIDE=<stream.frag 副本> 可换底图着色器
```
