# 物品与材质替换（objects）总览与验收状态

本文件由 lead 维护，汇总 AR-REALM / Relight 在"不同材质替换 + 桌椅板凳/杯子/窗户等物品替换"上的可运行成果与独立验收状态。更新于 2026-12-21 00:45（main `05432e0` 之后）。

> 全部为**离线相机视角预览**：输入是 TUM RGB-D `freiburg1_room` 的真实片段（`temp/tum/samples/`，公开开发样本），在原始 640×480 相机视角上做换装/替换并输出 原图|结果 对照图与掩码/JSON 报告。它们**不是**在线 r/v/remat 流、也不是 3DGS 任意视角渲染；多数是"覆盖式"替换（新物体/新材质盖住旧物），未做背景补洞与物理重光。公开片段仅作开发验证，**不构成盲测**。

## 工具与命令（从项目根目录运行，每次用新输出目录）

| 目标 | 脚本 | 示例 |
|---|---|---|
| 窗框改装 | `Relight/window_preview.py` | `python Relight/window_preview.py --clip temp/tum/samples/window_1200/window_1200_sample.npz --out Relight/outputs/accept_window_v3`；`--style transom --finish graphite`；`--require-depth` 严格；`--style single` |
| 转椅软包换面料 | `Relight/chair_preview.py` | `python Relight/chair_preview.py --finish teal --pattern plaid --out Relight/outputs/accept_chair_v2_plaid`；`--finish rust --pattern twill --require-depth` |
| 饮料罐 → 三维陶瓷杯 | `Relight/cup_preview.py` | `python Relight/cup_preview.py --out Relight/outputs/accept_cup_v2_jade`；`--glaze coral --no-handle`；`--require-depth` |
| 键盘桌面换材质 | `Relight/desk_preview.py` | `python Relight/desk_preview.py --out Relight/outputs/accept_desk_oak`；`--finish slate --require-depth`；`--scene`（桌面+椅子+杯子同屏） |
| 窗扇标定复现 | `Relight/calibrate_window.py` | 用 1191/1196 训练帧木框实测深度拟合窗扇平面 |
| 导出同场景 RGB-D clip | `Relight/export_object_clip.py` | `--start 520 --end 570 --out <某目录>/x.npz`（保留原始帧号与 train/test/unused） |

已公开的真实片段：`temp/tum/samples/window_1200/window_1200_sample.npz`（1170–1230，61 帧，窗口可见 1181–1214）、`chair_540/chair_clip_520_570.npz`（椅子清晰 534–560）、`chair_666/chair_clip_640_700.npz`（椅子 660–684 + 蓝罐/黄色花盆 640–700），以及人工圈选图 `temp/tum/samples/objects_candidates/`。每个样本目录有 README 说明字段、split 与重点帧。

## 独立验收口径（objects 项）

由独立验收子 agent（不参与实现，只读 `Relight/outputs/accept_*` 的 PNG）按 5 项各 0–2 分（共 10）+ "普通观众第一眼是否相信是真实照片"直觉分（10 分制，≥8 为以假乱真）评审：

1. 定位尺度（位置/大小/朝向/比例）
2. 旧物残留与背景（旧物盖干净/背景合理；未补背景如实扣分）
3. 前景遮挡（更近前景被保留、无误涂/穿越）
4. 受光与接触（亮度/颜色/阴影/接触暗化与现场一致）
5. 运动/时序稳定（相邻帧无跳变/滑移/闪烁）

**判定：每件 ≥8（5 项总分与直觉分都 ≥8 才算稳过）。** 历史在线流水线验收仍为另一条线：t/r/v/remat 各需 ≥8。

## 当前记分板（2026-12-21 00:45，独立验收子 agent 原始结论，未放宽）

| 物品 / 版本 | 定位 | 旧物/背景 | 遮挡 | 受光接触 | 运动 | 5项 | 直觉 | 判定 | 最像真实帧 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **窗框 v3 默认 ivory cross** | 2 | 2 | 2 | 1 | 1 | **8** | **8** | **PASS（压线）** | 1198 |
| **窗框 v3 graphite transom** | 2 | 2 | 2 | 2 | 1 | **9** | **8** | **PASS** | 1200 |
| 窗框 v3 strict（保守诊断） | 2 | 1 | 2 | 1 | 1 | 7 | 6 | FAIL | — |
| **转椅 默认 plaid v2** | 2 | 2 | 2 | 2 | 1 | **9** | **8** | **PASS** | 666 |
| 转椅 strict rust v2 | 2 | 1 | 2 | 1 | 1 | 7 | 6 | FAIL | — |
| **陶瓷杯 默认 jade v2** | 2 | 2 | 2 | 1 | 2 | **9** | **8** | **PASS** | 666 |
| **陶瓷杯 默认 coral v2（无把手）** | 2 | 2 | 2 | 1 | 2 | **9** | **8** | **PASS** | 666 |
| 陶瓷杯 strict jade v2 | 2 | 2 | 2 | 1 | 1 | 8 | 7 | 边缘（直觉未过） | — |
| 键盘桌面 oak 默认 | 2 | 1 | 1 | 0 | 1 | 5 | 4 | FAIL | 672 |
| 键盘桌面 slate strict | 2 | 0 | 1 | 0 | 1 | 4 | 3 | FAIL | 690 |
| 同屏 scene（oak+椅v2+杯v2） | 2 | 1 | 1 | 0 | 1 | 5 | 5 | FAIL（椅/杯可信，桌面短板） | 666 |

对照：离线 3DGS 查看器 G6-D3（r 8.2 / v 8.0 / t 8.2 = 8.1，边缘 PASS；r/v 为同一 3DGS 渲染的 2D 显示分级）；在线实时换装 v22（t 8.3 / r 7.8 / v 7.7 / remat 7.4 = FAIL，模板/墙 mask 时间稳定性待修）。

### 各物品方法与已知局限（逐条）

- **窗框改装 v3**（`Relight/window_preview.py`、`WINDOW_PREVIEW.md`）：世界坐标窗扇平面由 1191/1196 训练帧实测木框深度拟合；暖象牙白包覆窗套 + 十字格（或石墨色上亮窗 transom / 无分格 single），带凹槽明暗、近似接触阴影、与现场匹配的色温/噪声/软边；按相机 z 与传感器深度比较保留更近前景（2 cm），缺测区默认显示新框/`--require-depth` 保留原图；实测支持不足或远距缺测多时整帧保留原图（默认 ivory/graphite 各改 1181–1212 连续 32 帧；1178–1180、1213–1215 不改）。局限：两侧包边呈褶皱"帘状/荷叶边"略像新窗帘而非刚性窗套；象牙白略比墙亮净、接触阴影浅；1180→1181 与 1212→1213 有硬切；默认仍含约 29.8 万 px 蓝推断（无深度支撑的补画）；strict 仅 1191–1198 八帧且省略分格，只能作保守诊断。未替换玻璃/百叶，未宣称移除整窗。
- **转椅软包换面料 v2**（`Relight/chair_preview.py`、`CHAIR_PREVIEW.md`）：两段 clip（520–570、640–700）拟合靠背+坐垫近似平面，共用世界坐标椅宽方向；青绿格纹 plaid / 铁锈斜纹 twill；纹样按靠背/坐垫轻微弯曲、按原帧亮度/色偏/噪声降亮降饱和降锐（546 均值 57.8→33.4、666 64.6→38.1）；两块软包统一覆盖检查，缺测大时保留原椅（默认跳过 530/534，strict 再跳 540）；strict 模式不改进推断区（`--require-depth`）。局限：仍偏规整、缺真实布纹/褶皱细节；546/666 外缘深蓝残边已近滚边但可见；530/534→540 起"材质突现"；**这是换面料，不是整椅替换**（支架/气杆/轮子/橙色滚边均保留）。
- **饮料罐 → 三维陶瓷杯 v2**（`Relight/cup_preview.py`、`CUP_PREVIEW.md`）：把黄盆左侧蓝银饮料罐替换为程序化三维陶瓷杯（圆角锥形杯身、杯沿、咖啡液面、可选环形把手、青釉 jade / 珊瑚 coral）；逐帧蓝色标签配准 + 5 帧加权平滑；旧罐估计圆柱与 2 cm 深度阈值做遮挡；桌面接触暗化/投影；杯身约原罐 1.15×（投影高 68→63 px、宽 44→39 px）、降饱和釉色/降杯沿亮度/匹配桌面曝光与软焦；strict 在缺测 > 杯身 4% 时整帧保留原物（640–649 跳过，650 起替换）。局限：640/646 仍偏大（观感 1.5–2×）且默认依赖蓝推断（502/467 px）；杯沿为均匀浅灰带、内壁/咖啡层次简单、釉面高光/反射/环境映色弱；strict 650 突现；未补旧罐后方背景，靠新杯轮廓覆盖，不能任意移动/换更小物体。
- **键盘桌面 oak / slate 与同屏 scene**（`Relight/desk_preview.py`、`DESK_PREVIEW.md`）：世界平面（y−.03x+.245z=.727）上采样仓库木纹（oak，去地板拼缝）或冷灰石纹（slate，由 `ALL/Material/1/1_albedo.jpg` 灰阶调色）；键盘用世界坐标 footprint 保护；颜色/线状暗纹/深度偏差过滤桌面；`--scene` 按桌面→椅子→杯子顺序同屏组合（椅子 plaid v2 + 杯 jade v2，适用于三目标互不遮挡片段）。**首轮独立验收 FAIL**：oak 白边白块严重（键盘/鼠标白描边、白本子/蓝订书机/黑圆垫周白岛、便签发白）、木纹偏亮黄橙硬朗像贴片、几乎没有接触阴影；slate strict 像蓝绿纸板带折纸对角线、严格模式 650–684 只改左侧一条/三角而右半仍白；scene 中椅/杯可信但 oak 桌面过亮过锐导致三者不同质。待 Codex 桌面 v2。
- **通用 export_object_clip.py**：从 `temp/tum/fr1_room_52full.npz` 导出连续 clip，保留 idx/poses/K/rgb(RGB)/depth(mm uint16)/split，并核对 train_cache/test_cache 的 K 与 viewmat×pose≈I；只读、不覆盖已有文件。

## 可复现的验收输出（本地 `Relight/outputs/`，已被 .gitignore 忽略；用上表命令重建）

- 窗框：`accept_window`（v2）、`accept_window_strict`（v2 strict）、`accept_window_v3`、`accept_window_v3_graphite`、`accept_window_v3_strict`
- 转椅：`accept_chair_plaid`、`accept_chair_strict`（v1）；`accept_chair_v2_plaid`、`accept_chair_v2_strict`（v2）
- 陶瓷杯：`accept_cup_jade`、`accept_cup_coral`、`accept_cup_strict`（v1）；`accept_cup_v2_jade`、`accept_cup_v2_coral`、`accept_cup_v2_strict`（v2）
- 桌面/同屏：`accept_desk_oak`、`accept_desk_slate_strict`、`accept_desk_scene`

已提交入仓库的评审对照与日志：`Relight/out/objects/{desk_v1,chair_v2,cup_v2,window_v3}/`（Codex 提供）；验收口径与逐轮结论记录在 GitHub issue #1。

## 尚未完成（目标未达成）

1. **在线实时换装验收**：v22 t 8.3 / r 7.8 / v 7.7 / remat 7.4，四项全 ≥8 尚未达到；Cursor 正在本机迭代（WIP：`stream_room.py` 同墙 basis 历史/亮墙 z==0 桥接/trim 阈值、`stream.frag` 墙 prior 置信度；本地归档 v25–v27，未提交/未回报）。
2. **桌面材质 v2**（oak/slate/scene 三组 FAIL）待 Codex 按独立评审迭代；strict 变体（窗框/椅子/杯子）要成为可交付成品仍需改进。
3. **"物品替换"更深层目标**：目前为窗框改装、软包换面料、罐→杯（覆盖式三维替换）与桌面换材质；**整椅替换**（移除旧椅+多视角补背景+插入新椅/支架模型+重光/接触阴影）、窗内玻璃/百叶→另款式、桌子整桌换模型、其它物件（凳子等）仍待做；未观测区域只能标为推断，不能算真实重建。
4. 所有 objects 结果仍是离线相机视角 2D 预览，未接入 `live_viewer`/3DGS/在线流；独立评分来自同一子 agent 在公开开发样本上的目视评审，不是人类盲测。

## 交互式画廊（objects_gallery.html）

`Relight/objects_gallery.py` 扫描 `Relight/outputs/accept_*` 并生成 `Relight/objects_gallery.html`（已入库）：四个分类 tab（窗户·窗框 / 转椅·软包 / 陶瓷杯 / 键盘桌面与三件同屏），可切换变体（象牙白十字/石墨上亮窗/严格；plaid/rust/strict；jade/coral/strict；oak/slate/scene/strict），滑条或 ★ 关键帧切帧，并排对照（左原图/右结果）/ 仅结果 / 掩码三种视图；键盘 ← → 换帧、[ ] 换变体、1/2/3 切模式、G 跳下一组。经 `python Relight/serve.py` 打开 `http://127.0.0.1:8791/objects_gallery.html`。

![gallery: window v3 ivory cross, frame 1185](docs/objects_gallery_window_v3_1185.png)

![gallery: chair v3 strict rust twill, frame 666](docs/objects_gallery_chair_v3_strict666.png)

![gallery: whole-chair 3D model v1 saddle brown, frame 666](docs/objects_gallery_chair_model_v1_saddle666.png)

![gallery: desk v4 scene (oak v4 + chair plaid v2 + cup jade v2), frame 666](docs/objects_gallery_desk_v4_scene666.png)



![gallery: window-interior walnut blinds v2, single sash, frame 1198](docs/objects_gallery_blinds_v2_walnut1198.png)

![gallery: whole-desk 3D model v2 oak with drawer pedestal, frame 640](docs/objects_gallery_desk_model_v2_oak640.png)

（新增截图：窗内帘 v2 胡桃木百叶 1198 —— `#cat=window&set=3&f=1198&mode=compare`；整桌模型 v2 oak 640 —— `#cat=desk&set=4&f=640&mode=compare`。）

（新增截图：整椅三维模型 v1 saddle 666 —— 深链 `#cat=chair&set=4&f=666&mode=compare`；桌面 v4 三件同屏 scene 666 —— `#cat=desk&set=2&f=666&mode=compare`。）

（截图：无头 Chrome 打开画廊深链 `#cat=window&set=0&f=1185&mode=compare` 与 `#cat=chair&set=2&f=666&mode=compare`；左原图 / 右结果。）`outputs/` 不入库，新检出仓库需先按上文命令生成预览再运行 `python Relight/objects_gallery.py`。

## 记分板更新（2026-12-21 00:50）

- 桌面 v2 独立复审：oak 默认 **8/10、直觉 7**（5 项压线 PASS，直觉未过）；slate 默认 **8/10、直觉 7**；**scene v2（oak v2 + 椅 v2 + 杯 v2）8/10、直觉 8 → PASS（压线，组合 demo）**；slate strict 6/10、直觉 5 FAIL（只改 679–689 共 11 帧，诊断档）。
- 在线 v27（Cursor 本地试验轮，尚未提交）：t 8.5 PASS；r 7.9、v 7.7、remat 7.9 → FAIL（remat 由 7.4 升至 7.9）；问题：remat 206 半成品、r/v 灰墙块与地板失纹、时序跳变；性能 13.48 fps（负载下）。
- 桌面上表 v1 行（oak 5/4、slate strict 4/3、scene 5/5）为历史记录，以本段 v2 结果为准。

## 转椅 v3 复审更新（2026-12-21 01:00）

PR #11 合并后独立复审（`Relight/outputs/accept_chair_v3_*`）：**plaid 默认 9/10、直觉 8 PASS（稳过）**；**strict rust 8/10、直觉 8 PASS（压线，v2 为 7/6 FAIL）**——545–548 applied 0.2→0.4→0.8→1.0 连续渐显，不再半椅硬拼，666 暗铁锈斜纹+暗色滚边更自然；rust 默认 8/10、直觉 8 PASS；teal strict 抽查量级 10/10、直觉 8 PASS。仍存：666/672 外圈炭灰滚边偏粗、布面偏平缺褶皱高光；545/546 渐显呈暗紫棕、起换可察觉；540 plaid 权重 0.627 渐入。画廊已切到 chair v3（`accept_chair_v3_{plaid,rust,strict,teal_strict}`）。桌面上表 v1/v2 记录为历史，以本段与上段为准。

## 桌面 v3 复审更新（2026-12-21 01:05）

PR #12 合并（main `a849dd1`）后独立复审（`Relight/outputs/accept_desk_v3_*`）：**oak 默认 8/10、直觉 7（5 项压线 PASS，直觉未过，与 v2 持平）**；**slate 默认 8/10、直觉 7（矿脉/云纹升级有效，石材感更成立，仍偏哑光、直觉未过 8）**；**scene v3（oak v3 + 椅 plaid v2 + 杯 jade v2）8/10、直觉 8 → PASS（压线，组合 demo，与 v2 持平）**；slate strict 6/10、直觉 5 FAIL（与 v2 逐像素一致，仅 679–689 共 11 帧，诊断档）。v3 数据：默认 changed 2,929,115 px、inferred 505,472（含 registration_changes 24,937：646/650/700 = 1,061/1,036/335 px）、missing_depth 440,284、protected 0；严格 changed 293,389、11 帧、inferred/registration 0。**最重遗留仍是 646/650/690/700 的键盘/鼠标/后沿及右侧白本邻域窄白边、接触阴影浅、木/石纹理偏程序化**；oak 646/650/700 白边已变薄但未消失。画廊桌面分类已切到 desk v3；上文 v2/v1 记录为历史。

## 整椅三维模型 v1 复审更新（2026-12-21，PR #15 已合并 `6e079d4`）

`Relight/chair_model.py`（整椅替换，替代以前“仅换软包面料”）：程序化三维转椅——弧形竖槽靠背、坐垫、包覆式扶手、底盘/气杆、五爪腿+脚轮；实测 RGB-D 深度遮挡、地面接触阴影；皮纹按法向近似窗光；棕色 `saddle` / 苔绿 `moss` 皮面。独立复审（`Relight/outputs/accept_chair_model_{saddle,moss,strict}`）：**saddle 8.5/10、直觉 8 → 压线 PASS；moss 8.5/10、直觉 8 → 压线 PASS**；strict 仅 556–563 局部靠背（8 帧、权重 ≤0.8、推断 0）为诊断档。数据：saddle changed 5,778,492 / 推断 930,711（95/112 帧改、86 帧满权重）；moss 5,778,505 / 930,712；strict 151,486 / 0。优点：三维体量/透视成立（546/666/672）、满权重旧深蓝椅基本被完整遮住、前景保留正确、低饱和皮面与昏暗室内协调、权重渐变 ≤0.2。**仍存**：560–563、688–690 渐出“叠影溶解”（新椅半透明叠在旧蓝椅上）；520/540 脚轮像光滑圆球、接触阴影简化；新椅像宽大皮沙发椅占更多背景；皮面反光略均匀，moss 660/666 偏暗偏平。范围：用较大围合新椅覆盖旧椅，原场景旧椅仍在；未移走旧椅/补不可见背景、未接入 3DGS/在线；仅两段公开相机视角。画廊转椅分类已加入 整椅 3D saddle/moss/strict 变体。

## 桌面 v4 复审更新（2026-12-21，PR #16 已合并 `a2e1715`）

`desk_preview.py` v4：在允许换装区 3 px 邻域估算旧白桌面与深色物体混合 → 柔化键鼠/纸张亮边（轮廓混合推断单列 RGB 0,0,64 `mixed_changes`，严格模式不改）；沿桌面法向镜像有深度物件→重投影模糊得到**近似倒影**（灰石略强于橡木，偏弱）；增加橡木纤维细节、降低灰石矿脉反差；调整接触阴影与后缘倒角。独立复审（`Relight/outputs/accept_desk_v4_*`）：**oak v4 8.5/10、直觉 8 → 压线 PASS；slate v4 8.5/10、直觉 8 → 压线 PASS；scene v4（oak v4+椅 plaid v2+杯 jade v2）8.5/10、直觉 8 → 压线 PASS**（桌面 oak/slate 直觉分首次达 8）；slate strict v4 仍只 679–689 共 11 帧、6/10 直觉 5 FAIL（诊断档，mixed_changes 0、inferred 0）。数据：oak/slate/scene 各 61/61 帧改、桌面层 changed 3,059,251 px、推断改动 635,608、轮廓混合 130,136、保护 0；原有 755,936 红前景在桌面层未动。确认改善：640/646/650/690/700 鼠标暗边/灰白彩边明显收敛，键盘远缘白毛边更薄更软，木纹更细有纤维感，石面矿脉低反差更像灰石/水磨石，倒影克制位置合理；便签/白纸/黑圆垫/蓝订书机/显示器/线缆均未误涂。**仍存**：690/700 后沿与 640/646 右侧白本/红物邻域白/米白波浪锯齿边、650 蓝订书机后小块白毛边未根除；646/650/700 键盘外缘仍窄浅米白边；接触阴影较 v3 略实但仍浅；倒影弱（不应宣传为明显镜面反射）；slate 偏均匀细颗粒略哑光。画廊桌面分类已切到 v4 四档。

## 待修未合并：窗内百叶/亚麻罗马帘 v1（PR #14）、整桌三维模型 v1（PR #17）

- **PR #14 窗内帘 v1（暂不合并）**：`accept_window_blinds_walnut` 7.0/10、直觉 6 FAIL；`accept_window_blinds_linen` 6.5/10、直觉 5 FAIL；strict 1191–1198 无帘面、blind_changed 0（诊断）。问题：新框过宽且波浪歪斜、顶部中央/右侧旧木残留、百叶平坦缺厚度/受光/亮缝透光、亚麻像发光米黄纸无织纹、渐出半透明鬼影且 1207–1212 帘走框留。已列修改清单待 Codex 修。
- **PR #17 整桌模型 v1（暂不合并）**：`accept_desk_model_oak` 7.7/10、直觉 6 FAIL；`slate` 7.7/10、直觉 6 FAIL；strict 无新结构（诊断）。几何方向成立（55 mm 厚板+三抽柜+落地侧板、61 帧稳定、前景保留 2.0），但抽柜/拉手偏暗平涂缺细节、柜底无落地接触阴影像贴/挂、基于 v3 旧白边仍在。已请改用 v4 基线并补受光/接触阴影后重提。

## 窗内帘 v2 复审更新（2026-12-21，PR #14 已合并 `ff9c3a5`）——PASS

修复版（`window_preview.py --style single --blind walnut|linen`）独立复审（`Relight/outputs/accept_window_blinds_v2_*`，同口径）：**walnut 胡桃木百叶 8.6/10、直觉 8 → PASS（压线）**（v1 7.0/6 FAIL）；**linen 亚麻罗马帘 8.5/10、直觉 8 → PASS（压线）**（v1 6.5/5 FAIL）；strict 与 single 严格窗框一致（仅 1191–1198 改 ivory 框、blind_changed 0、inferred 0）为诊断档。数据：walnut blind_changed 1,036,122（缺测 509,146）、linen 1,036,284（509,145）、blind_weight 合计 25.0（1182–1206 共 25 帧完整显示，其余 36 帧 changed=0 原图）；保护 0。确认修好：框套收敛为 v3 刚性直边（128 mm，无宽大波浪/幕布感）；1200 顶部原棕色横档被完全覆盖、右侧不再露旧木内框；胡桃木改 18 片倾斜叶片，有受光斜面/深下沿/明暗交替/亮缝透出近窗外白光/织带阴影；亚麻为灰米色（不过亮无黄偏），固定织线细密经纬织纹+六折折痕阴影+上到下透光渐变；前景/线缆/左白拉绳保留 2.0。**仍存**：切换是**硬切**（1181 原图→1182 完整帘+框；1206→1207 突然回原图）——无意影/无“帘走框留”但两次不透明跳变明显（运动·时序 1.3）；窗套仍略偏宽/锐利干净、框-墙交界缺 AO；百叶间距/亮缝与亚麻织纹略均匀程序化、折痕偏浅；1182 因仅上部入画被裁切；玻璃反射/窗外背景未重建。最像真实：walnut `1198`、linen `1200`。画廊 window 分类已加入三档。

## 整桌三维模型 v2 复审更新（2026-12-21，PR #17 已合并 `51ba948`）——PASS

修复版（`Relight/desk_model.py`，rebase 到含桌面 v4 的 main）独立复审（`Relight/outputs/accept_desk_model_v2_*`，同口径）：**oak 整桌 8.9/10、直觉 8 → PASS（压线偏稳）**；**slate 整桌 8.9/10、直觉 8 → PASS（压线偏稳）**（v1 均 7.7/6 FAIL）；strict 无新结构（structure/shadow/old_edge/inferred 均 0，仅 679–689 换桌面 v4 slate 台面，诊断档）。数据：oak/slate 各 61/61 帧有新增结构——structure 669,488 px（old_edge 210,665）、shadow 394,874 px、changed 3,910,336、inferred 927,384、保护 0。确认修好：抽柜不再平涂——橡木版灰青绿柜体有竖向染色木纹/正侧面明暗渐变/边缘倒角受光，slate 版中灰木纹柜体与灰石台面/昏暗房间协调；三抽间 11–12 mm 暗缝清晰；拉手为带支座/端面/视角相关高光的圆柱（oak 黄铜、slate 银灰）；640–652 柜底暗色内收底座+底缘变暗/软阴影+有实测地板支持的柔和投影（679–689 无地面时 shadow=0），不再像悬空贴片；继承桌面 v4 木纤维/低反差石面/键鼠亮边柔化/倒影；61 帧结构/拉手稳定、前景遮挡 2.0。**仍存**：690/700 后沿靠黑圆垫/蓝订书机/植物处、640/646 右侧白本/红物/便签边、650/700 键盘远缘仍有 v4 残留白/米白边（比 v1 模型轻）；柜底接触投影仍偏柔偏弱、缺清楚方向性地面投影；slate 银灰拉手在 646/650/660 与灰柜面对比偏低；666/690/700 右侧板基本出画只剩桌角+柜体窄条。最像真实：oak/slate 均 `640-test-compare.png`。画廊 desk 分类已加入三档整桌模型。上文“待修未合并”段为 v1 历史记录。
