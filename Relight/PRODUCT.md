# 数据集重建交互式查看器（成品说明）

## 采集、换装与独立验收

验收时先在扫描过程中运行 `node Relight/check_stream.cjs record`。等采集和浏览器记录都结束后，依次运行 `python Relight/stream_metrics.py` 和 `python Relight/archive_stream.py v23`，每次使用新的字母数字编号。归档脚本检查截图元数据和扫描时间戳，保存同轮截图、日志、性能与时序数据，拒绝覆盖已有归档。时序比较只用于诊断，四个模式的视觉分数仍需独立评审。

[实时换装](http://127.0.0.1:8791/stream.html) 支持单独开关砖墙、木地板和涂料顶。[扫描实录对照](http://127.0.0.1:8791/stream_compare.html) 可拖动分隔线检查同一帧的前景、掩码、受光和换装效果。各轮评分见 [在线验收记录](out/stream/acceptance.md)。**最新在线基线独立复评（v38，合并 `0714b69`）：整体 PASS 且优于 v34/v35—— t 8.5（稳过）、r 8.1、v 8.0、remat 8.3；四项均 ≥8。** 归档见分支 `online-v38-archive`（`94dae21`），v34/v35 记录见在线验收记录。 归档见分支 `online-v34-archive`（`98d0939`），详情见在线验收记录顶部“v34 实时结果”。

- 在项目根目录运行 `./Relight/start_product.ps1` 启动相机优先的扫描进程，支持显式传入 `-Scan`。相机探测失败、进程提前退出或 20 秒未更新彩色帧时，扫描进程改用 TUM 数据重建。日志在 `scan/session.log`。本次未检测到相机，使用数据集真值位姿，按每秒 30 帧送入 1362 帧。根据负载，浏览器显示最新发布的同步帧。
- [实时换装](http://127.0.0.1:8791/stream.html?mode=remat) 也可通过旧的 `?source=auto` 入口进入。相机和 TUM 回放走同一 RGB-D 数据通道，只需 8791 端口。每次启动扫描从头建立结构平面和材质坐标。数据集回放一遍约 46 秒，结束后显示末帧。空格定格，M 换视图，窗光滑杆调节直接光。网页关闭后采集进程仍可继续至扫描结束。
- 同帧彩色、深度、位姿、语义和结构平面通过 `scan/current.rgbd` 原子更新。c 为相机 JPEG，t 为有深度一致性检查的双帧重投影融合，v 为估计的反照率，r 为在线重光，remat 替换墙地顶的反照率并计算新光照。三维网格异步更新。[在线网格核对](http://127.0.0.1:8791/live_viewer.html?source=scan&mode=remat) 可检查 TSDF 网格，仍有未观测区和较大缺口。主视图限于当前相机位置。
- 实时路径通过图像估计环境与窗向光，结合深度法线、可见性体素、屏幕空间遮挡和 GGX 计算反射。未知的原始光照、相机曝光和材质反射率无法完全分离。深度无效或低置信区域通过图像亮度估计近似补光，可能残留原来的阴影。下文所有预建 3DGS、烘焙光照、离线评分均与本次实时验收分开。
- 在线平面拟合使用半分辨率深度，在原分辨率复核遮挡。地面局部倾角可随当前深度修正，木纹沿用建图时锚定的坐标。新出现的材质区域结合上一帧深度和颜色渐入，跟踪重置或相机参数变化时停用重投影。浏览器在第二个 WebGL 通道用原图引导滤波，只滤除渲染差值中的孤立噪声。c、t 和掩码不经过这层滤波。
- [离线换装演示](http://127.0.0.1:8791/live_viewer.html?mode=remat&frame=1020) 复用同一 TUM 序列先前生成的高精度 TSDF 和 3DGS。相机新场景需要单独生成配套的模型和烘焙数据。运行 `python Relight/bake_room.py` 重建六个结构平面、窗光可见性、AO、环境光和材质纹理。运行 `python Relight/bake_labels.py` 为训练帧缓存 ADE20K 语义。平面搜索范围与窗光位置按该房间设置。
- 离线 r 使用基于图像的六方向环境光、窗面 12 点遮挡采样、环境遮蔽和 GGX 镜面反射。窗光滑杆改变直射强度。remat 按射线与拟合平面的交点贴砖、铺木地板和刷浅色顶。原始照片保留了采集时的明暗，现有照明属于混合近似。用 `?mode=r&grade=1` 查看原版调色。
- `python Relight/check_lighting.py` 对 14 个留出视角做渲染服务对照，生成 [自然色、窗光关闭、窗光开启、换材质](out/lighting/comparison.jpg)。在查看器 URL 中加 `&frame=464` 等可切换到对应视角。部分白板、柜体和门框会误贴，反光区和遮挡边缘存在缺口。技术检查无法代替人眼评分。
- [实时盲评](http://127.0.0.1:8791/review.html?online=1) 按每 100 帧分组，取每组第一份在线截图，随机展示。c 是实拍对照，r、v、t、remat 分别计算平均分，每种均达到 8 才通过。评审结束可导出逐项 JSON。独立代理审查与人类盲测分开记录。
- 复测时先在浏览器打开实时页面。启动扫描后立即在另一个终端运行 `node Relight/check_stream.cjs record`。它在单独的 Chrome 进程记录约 58 秒，抽取同帧七种输出。扫描与记录都结束后运行 `python Relight/stream_metrics.py` 检查本轮时间戳、网格边界和受光面积。延迟计时从 RGB-D 交付给扫描循环起，到 WebGL 提交后的动画回调为止，不包含传感器曝光和屏幕显示延迟。结果见 [本次测量](out/stream/metrics.json)。

数据集：**TUM RGB-D `freiburg1_room`**（公开数据集，1362 帧 640×480 RGB-D + mocap GT 位姿）。相机掉线期间的替代路线。

## 沉浸漫游

离线对照需在项目根目录运行 `./Relight/start_product.ps1 -Offline`，打开 [本地查看器](http://127.0.0.1:8791/live_viewer.html?mode=t)。脚本会复用已启动的服务并检查状态。渲染端 `/health` 的 `detail: true` 表示已加载训练视角。

拖动环视，右键或 Shift 拖动平移，滚轮前后移动。空格或“漫游”沿平滑的相机轨迹播放，进度条可跳转。双击或 Home 返回初始视角，F 全屏，H 显隐控件，M 切换模式。默认按屏幕裁切，`?fit=contain` 显示完整画幅。

增强版沿用终版高斯模型。渲染器根据 3DGS 期望深度将最多四个邻近训练视角重投影到当前相机，结合传感器深度、颜色差和拍摄距离抑制错位。近距离视角用光流对齐两幅主要来源。远离相机轨迹时，增强权重逐渐降低。移动时请求 640×480 预览，停稳 130 毫秒后请求 1280×960 图像。使用 `?mode=t&detail=0` 对照原模型，`?mode=t&gs=0` 查看旧网格。

增强依赖 `temp/tum/splat/train_cache.npz`、`temp/tum/recon/diag.npz` 和 `temp/tum/fr1_room_52full.npz`。训练视角的 RGB 和深度常驻显存约 1.24 GB。缓存缺失时可使用原模型。参考照片仅对应最初的第 1020 帧，漫游途中切换到 c 会回到该照片。

## 增强版对照评测

在相同的 175 个留出位姿、640×480、黑色背景下，原模型平均 PSNR 20.70 dB、SSIM 0.7382，增强版为 **23.82 dB、0.7869**。165 帧 PSNR 上升，10 帧下降。第 1020 帧由 19.83 dB 提高到 24.21 dB。训练视角与留出帧索引互斥。这组指标衡量渲染图与记录图像的相似度，主观真实感仍需盲测。

从根目录运行 `python Relight/evaluate_detail.py` 可生成 [逐帧结果](out/detail/eval.json) 和 [第 1020 帧对照](out/detail/1020.png)（从左至右为原模型、增强版、实拍）。运行 `python Relight/evaluate_detail.py --http` 可复测 [本机 HTTP 请求和 JPEG 解码](out/detail/http.json)。本次高清增强中位耗时 37.8 ms，移动预览 12.7 ms。HTTP 测试使用灰色背景，高清图像缩至原始尺寸后评分，计时截至 JPEG 解码，浏览器绘制另计。

## 基础模型与显示模式
一个可在浏览器里交互查看的 3D 场景重建结果（`http://127.0.0.1:8791/live_viewer.html`）：
- **主渲染 = 3D Gaussian Splatting（3DGS）**：`temp/tum/splat/model.pt`（gsplat 训练，step 16,088，1,353,216 高斯，SH degree 3，原生 640×480；留出 175 帧 **PSNR 20.70 dB / SSIM 0.7382 / 覆盖 0.984**）。
- **渲染服务** `Relight/splat_server.py`（:8792）：按 viewer 当前相机位姿实时渲染 3DGS（2× 原生输出 1280×960）。
- **viewer** `Relight/live_viewer.html` 的三种显示风格基于同一 3DGS 模型。离线场景默认使用 t，c 显示参考照片。
  - `t`（自然色彩）保留重建颜色，停稳后对亮度做限幅锐化。
  - `r` 使用几何重光照，`remat` 在相同光照下展示新材质。
  - `v`（温和基础色视图）：去饱和 −7% + 对比 ×0.935 + 均值对齐（略淡的实拍观感）。
- **回退路径**：3DGS 服务不可用或 `?gs=0` 时，回退到旧 three.js 路径（14 mm TSDF 离线网格 `room_fine` + 多视 UV 图集 v4 + AO + light G8 重光预设；验收 5.2）。`?splat=0` 同 `?gs=0`。

## 场景文件
`Relight/live/` 目录：`meta.json`（含 `pose`=TUM 帧1020 GT 位姿、`intr`、`splat{url,w:1280,h:960,scale:2}`，以及回退用 `atlas`/mesh 字段）、`color.jpg`（真帧参考）、以及网格回退路径的 `mesh.bin/ao.bin/uv.bin/atlas.jpg`。

## 数据集与重建
- 数据：`temp/tum/hf/rgbd_dataset_freiburg1_room/`（rgb 1362 / depth 1360 / groundtruth）；`Relight/tum_to_scene.py` → `temp/tum/fr1_room_52full.npz`（K、poses c2w、rgb、depth；重力对齐 + 居中）。
- 3DGS：`temp/tum/splat/{prep.py, train_gs.py, render_views.py}`，训练 27.5 min（RTX 4060 Laptop 8 GB），807 训练帧（Laplacian 锐度 ≥32 分位筛选），深度点云初始化 320k 点；`REPORT.md` 有完整超参/曲线/留出指标/新视角结果。
- 网格+图集（回退/对照）：`temp/tum/recon/`（`room_fine.npz`：836,780 顶点/1,558,432 面，14 mm TSDF + 多视一致性滤波 + Taubin-4 + 多视着色）；`temp/tum/uvatlas/`（`room_uv.npz` + `room_atlas.jpg` 8192×4096 v4 adaptive：逐 texel 多视融合 + 深度残差权重 + 边缘自适应 γ + WB）；`Relight/dataset_npz_to_live.py`、`Relight/dataset_mesh_to_live.py` 发布到 `Relight/live/`。

## 原版验收记录（增强前）
- **历史 G6-D2 / G6-D3** 在第 1020 帧获得 r 8.2 / v 8.0 / t 8.2，均分 8.1，边缘通过。该评分仅适用于当时的三模式，未覆盖本次重光与换装。
- 轨迹：TUM 网格路线 G4-D1 2.9 → G5-D2 4.3 → G5-D3 4.8 → G5-D4 5.1 → G5-D5 5.2（平台）；3DGS G6-D1 7.9 → G6-D2 8.1 PASS → 终版 G6-D3（见报告）。
- 报告：`out/acceptance_report_g4_d1.md`、`g5_d2.md`…`g5_d5.md`、`g6_d1.md`、`g6_d2.md`、`g6_d3.md`。

## 原版已知局限
- 3DGS 渲染整体偏软（原帧手持运动模糊被学到）；t 的窗玻璃/笔记本屏天然过曝（≥250 ≈10%，真帧 11%）；r 暗部偏重（纯黑 0.36%）；右缘椅背/暗处有糊团；±14° 以上大角度新视角有拉伸云絮。
- r/v 是同一 3DGS 渲染的**显示分级**（不是物理重光照/albedo 分解）。
- 3DGS 视图依赖 `splat_server.py` 常驻（回退网格版仅 5.2）。
- 相机仍离线；实时扫描路径（`live_scan.py`）保留，设备恢复后可直接再用。


## 物品与材质替换（objects）与交互画廊

除在线墙/地/顶 remat 与 3DGS 查看器外，`Relight/` 还包含一组离线「物品与材质替换」预览（TUM `fr1_room` 真实 RGB-D 片段、相机视角、覆盖式近似，非 3DGS 任意视角、未接入在线流）：

- `window_preview.py`：窗框改装（象牙白十字 / 石墨上亮窗 / 无分格；`--require-depth` 严格诊断）——独立验收默认款 **8–9/10、直觉 8/10 PASS**；**窗内帘 v2（压线 PASS）**：`--style single --blind walnut` 胡桃木百叶（18 片倾斜叶片、受光斜面/深下沿/亮缝透光）**8.6/10 直觉 8**、`--blind linen` 六折亚麻罗马帘（固定织线/折痕/透光渐变、灰米色不过亮）**8.5/10 直觉 8**；共用 v3 刚性直边窗套、旧木横档被遮净、框&帘一起不透明切换（1182–1206 共 25 帧完整，其余原图；硬切无过渡）。strict 为诊断档（无帘面）。
- `chair_preview.py`：转椅软包换面料（青绿格纹 plaid / 铁锈斜纹 rust；v3 渐暗滚边 + 相邻帧权重渐变 ≤0.2）——独立验收 **plaid 默认 9/10 直觉 8 PASS；rust 默认 / strict 8/10 直觉 8 PASS（压线）**。
- `chair_model.py`：**整椅三维模型替换 v1**（压线 PASS）——程序化三维转椅：弧形竖槽靠背、坐垫、包覆式扶手、底盘/气杆、五爪腿+脚轮；实测深度遮挡与地面接触；棕色 saddle / 苔绿 moss 皮面，按法向近似窗光。独立验收 **saddle 8.5/10 直觉 8 PASS（压线）；moss 8.5/10 直觉 8 PASS（压线）**；strict 仅 556–563 局部靠背为诊断档。仍存渐出叠影/脚轮接触简化；用较大新椅覆盖旧椅，原旧椅仍在、未接入 3DGS/在线。
- `cup_preview.py`：桌面饮料罐 → 程序化三维陶瓷杯（青釉 jade / 珊瑚 coral，带/不带把手，杯沿/液面/接触阴影）——独立验收 **jade / coral 默认 9/10 直觉 8 PASS**；strict 8/10 直觉 7（边缘）。
- `desk_preview.py`：白色键盘桌面 → 木纹 oak / 灰石 slate（v4：低饱和灰棕木纹+细纤维、多尺度灰石颗粒+低反差矿脉、弱光泽；3 px 邻域柔化键鼠/纸张亮边并单列轮廓混合推断；沿桌面法向镜像实测物件生成近似倒影；接触阴影/后缘倒角）；`--scene` 同屏叠加桌面 oak v4 + 椅子 plaid v2 + 陶瓷杯 jade v2——独立验收 **oak v4 / slate v4 / scene v4 均 8.5/10、直觉 8 → 压线 PASS**（桌面 oak/slate 直觉分首次达 8）；strict 为诊断档。 另新增 **`desk_model.py`：整桌三维模型 v2**（压线偏稳 PASS，基于桌面 v4）——55 mm 厚板、三抽柜（11–12 mm 暗缝、竖向染色木纹、黄铜/银灰圆柱支座拉手）、另一端落地侧板、内收底座与地板柔和接触阴影；独立验收 **oak 8.9/10 直觉 8 PASS、slate 8.9/10 直觉 8 PASS**；strict 为诊断档（无新结构）。较大新桌覆盖旧桌（原旧桌仍在、右侧板基本出画）；仍存后沿残余白边、柜底投影偏柔、slate 拉手对比偏低。
- 输入样本：`temp/tum/samples/{window_1200,chair_540,chair_666,objects_candidates}/`；`export_object_clip.py` 可导出同格式 clip。
- **交互画廊**：`python Relight/objects_gallery.py` 生成 `Relight/objects_gallery.html`（已入库），经 `serve.py` 打开 `http://127.0.0.1:8791/objects_gallery.html`（支持 `#cat=chair&set=2&f=666&mode=compare` 深链）。预览图在 `Relight/outputs/accept_*`（gitignore，按 `OBJECT_REPLACEMENTS.md` 命令重建）。
- 逐件方法/命令/独立验收记分板/逐项问题与局限见 `OBJECT_REPLACEMENTS.md`；各件详情 `WINDOW_PREVIEW.md`、`CHAIR_PREVIEW.md`、`CUP_PREVIEW.md`、`DESK_PREVIEW.md`、`DESK_MODEL.md`；完整往返记录见 GitHub issue #1 与 PR #2–#17。**当前普通款全部独立复评 PASS（多数压线）**：在线 v34/v35（t 8.5/r 8.1/v 8.0/remat 8.0）；窗框 v3 ivory/graphite、窗内百叶/罗马帘 v2（walnut 8.6/8、linen 8.5/8）；转椅软包 v3（plaid 9/8、rust/strict 8/8）与整椅三维模型 v1（saddle/moss 8.5/8）；陶瓷杯 v2（jade/coral 9/8）；桌面 v4（oak/slate/scene 8.5/8）与整桌三维模型 v2（oak/slate 8.9/8）。各 strict 变体为保守诊断档、不单独 PASS；整椅渐出叠影、桌沿残余白边、窗内帘硬切、覆盖式模型/缺测推断、右侧板出画等为保留的后续验证项；相机实机与人类盲评未做，公开片段仅开发验证、非盲测。
