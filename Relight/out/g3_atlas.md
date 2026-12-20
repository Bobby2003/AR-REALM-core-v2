# G3：世界空间照片图集升级报告（`Relight/live_texture.py`）

> 范围：只改了 [`Relight/live_texture.py`](../live_texture.py)。未改 `live_scan.py` / `live_viewer.html` / `live_ao.py`，未开相机、未重启/终止任何 python 进程。
> 自测脚本：[`Relight/opt/atlas/test_atlas.py`](../opt/atlas/test_atlas.py)（旧实现逐字备份为 [`Relight/opt/atlas/legacy_texture.py`](../opt/atlas/legacy_texture.py)）。
> 全部原始数字在 [`Relight/out/atlas/results.json`](atlas/results.json)，过程图在 [`Relight/out/atlas/`](atlas/)。

## 0. 一页结论

| 项目 | 旧版 | 新版（默认参数） |
|---|---|---|
| 默认分辨率 | 0.01 m/px（`max_side=800`） | **0.007 m/px**（`LS_TEX_RES`；超大平面仍按 800 上限自动降采样，如 6.69 m 宽墙 → 0.00837 m/px） |
| 累积方式 | 无界加权平均 `sum/w` | 每 texel 有界有效样本量（`w_cap=3`）+ 方差驱动 Cauchy 降权 + 自适应变点重置 + 双线性足迹；`LS_TEX_ROBUST=0` 可退回普通加权平均（仍带新导出） |
| 合成抗污染（墙，300 帧，1.22M 有效样本，5% 粗离群 + 前 60 帧蓝窗帘覆盖 1.2×1.1 m） | 10 mm：MAE 11.05 / 8-bit，PSNR 23.3 dB，坏 texel(>30级) 8.1%，窗帘区 MAE 21.60，蓝偏移 +20.1 | **7 mm：MAE 1.53，PSNR 30.0 dB，坏 texel 0.4%，窗帘区 MAE 1.64，蓝偏移 +0.0**（同分辨率旧法 7 mm：MAE 11.79，坏 11.85%） |
| 合成 valid 覆盖（稀疏测试，204k 有效样本） | 10 mm：墙 valid **0.594** / 覆盖 3.92 m²；7 mm 旧法：valid **0.475** / 3.14 m² | 7 mm 新法：valid **0.628** / 覆盖 **4.16 m²**（同分辨率 +32% 相对；相对旧 10 mm +5.7% 面积、但 texel 数 1.86×） |
| update（2 平面，dense 全在平面内 ~4000 点/帧） | 旧 10 mm 均值 2.24 ms；旧 7 mm 均值 5.79 ms | **均值 6.19 ms，p95 8.16 ms**（与旧 7 mm 同量级；sparse 1.69 ms/帧） |
| export（2 平面合成，429×315 + 429×286） | 旧 10 mm 全量 26–31 ms；旧 7 mm 50–72 ms | 首次全量 64 ms；重复全量（预算=0）均值 57 ms / 最大 68 ms；**预算模式（8 ms 预算施压）均值 24.1 ms / 最大 28.1 ms，每次只刷 1 个最旧平面、两平面严格轮换** |
| export（真实 live 当前平面尺寸/照片内容，5 平面共 1.37M texel） | 旧加载版在 22:32 启动的实时扫描里 `exp` 偶发 **92–152 ms** | 最终版按真实内容/尺寸估算单平面完整渲染 **23–60 ms**（总和 215 ms 全刷）；预算 40 ms 下每次最多刷“最旧 1 个 + 装得下的后续”，单次预计 **≈25–70 ms** |
| 兼容性 | — | API 完全兼容：`PlaneTexturer()` / `match` / `update(Pw,rgb,cam)` / `export(out_dir)`、元数据旧字段、RGBA PNG 语义不变；新增字段可选读取 |

> **当前运行中的 worker 是在 22:32 用上一版新模块启动的（日志 `exp=69.3/152.2 ms` 仍是它的表现），不会热重载**；最终优化版（sort+reduceat、增量扩散、level0 PNG、自适应重置、导出预算判定）需要 lead 下次重启扫描才生效。`live_scan.py` 无需任何改动。

---

## 1. 改了什么

### 1.1 鲁棒累积（`update`，3 参数旧调用不变）

每个 texel 维护 4 个 float32 状态：`m`(均值 RGB 3 通道)、`w`(有效权重)、`m2`(加权平方偏差和)、`r`(被拒样本质量累加器)。
权重仍为视角/距离权重 `facing³/(0.5+dist)`，再乘鲁棒因子。每帧先按 texel 聚合该帧贡献（见 1.4），然后对每个命中 texel：

1. **噪声尺度**：`s² = max( (m2/w)/3 , sigma_floor² )`，`sigma_floor=0.05`（≈13/255 每通道），`gate = k·s`，`k=3.0`（`LS_TEX_K`）。方差来自实际观测到的残差（Winsorize 截断，粗离群不会把方差撑大）。
2. **方差驱动 Cauchy 降权**：`d = ||c_batch − m||`，`f = gate²/(gate² + d²) = 1/(1+(d/gate)²)`。与当前均值差 1 个 gate 权重 0.5，差 3 个 gate 只剩 0.1；首观测（`w=0`）权重 1。被降权的样本只以极小权重进入均值，且对 `m2` 使用截断到 `gate` 的偏差（winsorize）。
3. **有界记忆（样本数上限/EMA）**：加入后总有效质量超过 `w_cap=3.0`（`LS_TEX_WCAP`）时整体等比缩放，相当于约 3~10 次高权重观测的记忆窗口（权重 0.3~1 时）。旧污染会被逐渐遗忘，颜色均值不会被长期锁死。
4. **自适应变点重置（解决“先被遮挡、后干净”的死锁）**：与当前均值显著不符（`d>gate`）的样本质权 `f` 很小，同时把本帧原始权重累加到 `r`；一旦 `r ≥ min(reset_w, 0.6·w + 0.1)`（`reset_w=reset_ratio·w_cap=1.2`），判定为“texel 真实颜色已变/遮挡物已离开”，直接用本帧颜色重置该 texel（`m←c_batch, w←min(w_b,w_cap), m2←0, r←0`）。证据薄（刚建立 1 次观测）的 texel 一次反证即切换，证据厚的 texel 需约 3 次连续反证。任何被接受（`d≤gate`）的观测都会把 `r` 清零，因此零星离群点不会触发重置。
5. **双线性足迹（`LS_TEX_SPLAT=1`）**：每个样本按平面坐标的小数部分把权重分给相邻 4 个 texel（权重和为 1）。在 7 mm 网格上显著减少针孔，提升有效覆盖（见 §2.2），代价是极轻微 1 texel 平滑；关闭后 valid 与旧法相同（稀疏合成 0.475）。零权重角点在聚合前丢弃，保证每个写入 texel 权重严格 >0（无 NaN/警告）。

**为什么能减少帘子/窗框污染**：
- 窗框/帘边深度混合、姿态抖动、平面法向偏移使同一 texel 收到两种颜色时，偏离当前均值的样本被 Cauchy 降权、且不放大方差；
- 帘子先遮住、后来移开（或先误采、后持续采到真墙面）时，自适应变点重置在 1~3 个持续反证后切换到真墙色，而不是旧法的永久平均；
- 有界 `w_cap` 让早期污染权重随时间衰减；
- `dist=0.03 m` 的平面带过滤仍是第一道防线（真实位于平面 ±3 cm 之外的窗帘/暖气点本就不会进入）。

**诚实边界（做不到的部分）**：
- 若遮挡物在整段扫描中**持续**覆盖同一 texel 且与真墙色自洽（例如镜头全程只看到帘子），无分割/无真值情况下纯颜色统计无法区分，只能靠 `dist` 收紧、未来语义分割或几何可见性。
- 合成中最终仍有 0.4% 墙 texel 误差 >30 级：主要是前 60 帧被帘子/粗离群点命中、后面 240 帧**再也没有被采样到**的 texel（未再观测就无法纠正）以及 ROI 边界 1 texel 双线性外溢。
- **可选深度一致性剔除**：`update(Pw, rgb, cam, dist=.03, facing_min=.2, depth=None, T_wc=None, intr=None)`。只有三者都传入时才启用：把世界点用 `T_wc` 投到相机、与 `depth`（uint16 毫米；float 视为米）比较 `|z−d_obs| ≤ max(4 cm, 1.5% z)`。它剔除的是姿态跳变/丢帧造成的过期世界点与遮挡前沿不一致点，**不是**对深度图里不存在的遮挡物做光线遮挡测试（那需要沿 cam→texel 射线检查深度缓冲，当前调用没有该信息；未来若 `q_tex` 顺带放入 `depth,T_wc,intr` 即可用，旧 3 参数调用零开销）。单元结果：4/4 一致点保留，混合 2 点中 1 个过期点被拒，仅输入过期点时有效 texel 数 7→7 不变。

### 1.2 更高质量导出（`_render`）

- **分辨率**：默认 `RES=0.007 m/px`；`max_side=800` 保留（避免单张大图过大）；可用 `LS_TEX_RES`、`LS_TEX_MAX_SIDE` 或 `PlaneTexturer(res=..., max_side=...)` 调。
- **Alpha 羽化**：`feather=2`（`LS_TEX_FEATHER`，0–3），对观测 mask 做 `(2r+1)²` 盒式模糊（默认 5×5，26 个 alpha 级别）。观测内部 alpha=255；边界观测 texel 部分透明；邻近未观测 texel 外扩 1–2 px 淡出。`feather=0` 退回旧硬 mask。
- **有限邻域 RGB 扩散**：仅对 `vmask=0` 的 texel 做归一化 3×3 卷积逐圈扩散，半径 `fill_iter = min(6, max(fill_px, feather))`，默认 `fill_px=2` 恰覆盖全部 alpha>0 可见 texel（最大可调到 6）；用增量 `sepFilter2D`（只更新新填 texel 的 masked product），不触碰全局均值/大核模糊。超过半径的无效 texel 保持 `RGB=0, alpha=0`（不可见），**不再有旧版 0.35 全局灰填充**。检查：合成两数据集所有 `alpha>0` 的 texel 中 `RGB≈0` 的数量 = **0**。
- **PNG**：RGBA 8-bit（内部 BGRA 送 `cv2.imencode`，文件仍是标准 RGBA PNG，与旧版一致）。默认 `png_level=0`（最快，文件约 4 B/px 量级）；`LS_TEX_PNG_LEVEL=1..9` 换更小文件（合成 429×315 墙：level0 542 KB；level1 约 266 KB 且编码约慢一倍；旧 10 mm 仅 118 KB 是因其半尺寸）。
- **新增可选元数据字段**（旧字段全部保留原义）：
  - `res`：有效 m/px；`valid_texels`：`w>1e-6` 的 texel 数；`px = w*h`；
  - `feather`（半径 px）、`fill_px`（实际扩散半径）、`alpha_mode`（`'feather'` 或 `'mask'`）；
  - `conf`：有效 texel 上 `mean(1 − exp(−w / conf_wref))`，`conf_wref=1.0`；越小说明越依赖单次/低权重观测；
  - `noise`：有效 texel 鲁棒 per-channel 标准差中位数 ×255（8-bit 灰度级），来自 `m2/w/3`。
- **保留字段**：`id, kind, file, w, h, valid, e1, e2, lo, hi` 名称/类型/单位不变；`valid = mean(w>1e-6)` 仍是“有观测权重占比”（现在包含双线性足迹，因此与旧 nearest 的 valid 语义有这点差异，见 §4）。

### 1.3 性能

`update` 内部用“对本帧命中的 ~4~10k 个 texel 排序 + `np.add.reduceat`”取代旧版 4 次全图 `np.bincount(minlength=H*W)`，并改用整数下标 gather/scatter；鲁棒运算只作用在唯一命中 texel 上。微基准（429×315 墙，单帧）：聚合+颜色 4.69 → **0.89 ms**。增量扩散把 6 轮、每轮全图 `col*mask` 重新相乘，改为 2 轮、只写新填 texel（429×315 单平面扩散从 ~32 ms 降到 ~7–10 ms 量级）。实测见 §2。

**export 预算/轮转机制**（无 API 改动，`export(out_dir)` 仍返回完整列表）：
- 按 `_rev` 判定脏平面；未脏直接复用缓存元数据（不重编码）；
- 已有缓存的脏平面按 `_exp_time` 最旧优先；每次调用**必刷最旧 1 个**，之后若 `已耗时 + 0.7×该平面上次渲染耗时 > LS_TEX_EXPORT_MS(默认40ms)` 则跳过并保留上次缓存（文件+元数据成对保留，磁盘 PNG 与返回的 `w,h` 一致），下次调用继续轮转；
- 从未导出过的新平面（缓存为空）必须当场渲染（否则 viewer 没文件）——首次出现的新平面是一次性开销；AUTO-RESET 清空 `text.planes` 后同理是“首刷”；
- `self.last_export_stats = {planes, refreshed, skipped, ms}` 可用于日志/诊断（不需要可忽略）。
- 控制办法汇总：`LS_TEX_EXPORT_MS` 调预算（0=关闭，回到每次全刷）；`LS_TEX_PNG_LEVEL=0`；`LS_TEX_FILL_PX=2`；`LS_TEX_MAX_SIDE=640` 降最大平面；`LS_TEX_FEATHER=0` 可省 alpha 模糊（约 <1 ms，不关键）。如果希望完全不占 worker：未来可由 lead 把 `export` 放到独立线程/进程或每次只刷一个平面（当前逻辑已朝该方向）。

### 1.4 兼容性与内存

- 公开 API 与旧版一致；`PlaneTexturer()` 无参构造即启用全部新默认；`cls` worker 里 `classify_mesh(V,F,track=dict(text.planes))` 只读 `n,d,count(缺省0)`，旧 `q['sum']` 已由 `m,w,m2,r` 替代，不影响；`ids = text.match(planes)`、`text.planes.clear()`、`text.next_id` 行为不变（`clear()` 同时清空导出缓存）。
- 自检：`match` 用 `pid` hint → `[1]`；`clear()` 后重新 `match` → 新 id `[2]`、`next_id=3`；导出的 PNG 维度/通道数与 meta 一致；`export_keys` 是 `legacy_keys` 超集（见 `results.json.compat`）。
- 状态内存：新 24 B/texel（`m` 3×f32 + `w,m2,r` 各 f32），旧 16 B/texel（`sum` 3×f32 + `w`）。7 mm 无上限时 texel 数约为 10 mm 的 2.04×（受 `max_side=800` 限制后实测约 1.86×）；每 texel 内存 1.5×，叠加 texel 数后同内容总状态内存约为旧版的 **1.86×1.5 ≈ 2.8 倍**（未计导出时临时 RGBA/PNG 缓冲）。预升级旧快照 7 平面 1,218,426 texel → 7 mm 预测 2,261,923 texel、状态约 54 MB；当前 live 5 平面 1.37M texel → 约 32.9 MB。若内存紧张可 `LS_TEX_RES=0.008`（texel 数降 ~23%）或 `LS_TEX_MAX_SIDE=640`。
- `depth/T_wc/intr` 是新增可选参数，旧调用位置参数/关键字完全不受影响。

---

## 2. 实测数字（自测脚本，合成数据 + 真实 live 只读参考）

环境：Python 3.10.20 / numpy 2.2.6 / cv2 4.13.0，Windows；测试时实时扫描同时在跑，**墙钟时间受共享 CPU 抖动影响**，故同时给出 mean / p95 / median；结论在多次运行间一致。

合成世界：两块平面——墙 3.0×2.2 m（n=[0,0,1]），地板 3.0×2.0 m（y=−1.2）；相机在墙前 ~1.55 m 移动；每平面有椭圆“已扫描 ROI”（墙 4.25 m² 再挖去 0.4×0.3 m 从未扫描的洞），使覆盖率部分而非满格，模拟真实扫描。

### 2.1 Dense 鲁棒/抗污染测试

- 300 帧 × (3840 墙候选 + 2560 地板候选) = 768k 候选/帧组合，ROI 内实际**有效样本 1,220,334**（墙 702k+ 地板 518k）。
- 高斯噪声 σ=0.018；**帧 0–59**：墙的帘子区 u∈[−0.35,0.85], v∈[−0.55,0.55]（1.2×1.1 m）内 78% 样本变成带竖褶的蓝色帘子（仍位于平面上，模拟近墙帘/窗框/被子）；帧 60–299 帘子消失（真墙重新可见）。
- 全程 **5% 粗离群点**：从黑/白/红/绿极端色随机替换（模拟窗框混合像素、高光、错深度）。

| 变体 | update 均值/p95 (ms) | 墙 texel / res | valid / 覆盖 m² | 墙 MAE↓ | RMSE↓ | PSNR↑ | 坏 texel(>30级)↓ | 窗帘区 MAE↓ | 窗帘区坏比例↓ | 蓝偏移 (B−R, 8-bit)↓ | 地板 MAE↓ | PNG 字节 / alpha 唯一值 / 部分透明占比 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 旧版 10 mm（默认） | 2.24 / 3.09 | 300×220 / 0.01 | 0.630 / 4.16 | 11.05 | 17.41 | 23.3 | 8.06% | 21.60 | 23.1% | **+20.1** | 5.20 | 118 KB / 2 / 0% |
| 旧版 7 mm（同分辨率对照） | 5.79 / 7.37 | 429×315 / 0.007 | 0.627 / 4.15 | 11.79 | 20.62 | 21.9 | 11.85% | 22.15 | 28.1% | **+20.0** | 6.25 | 245 KB / 2 / 0% |
| 新版 7 mm 普通平均（`robust=False, splat=False, feather=2`） | 2.41 / 3.13 | 429×315 / 0.007 | 0.627 / 4.15 | 11.79 | 20.62 | 21.9 | 11.85% | 22.15 | 28.1% | +20.0 | 6.25 | 542 KB / 26 / 4.89% |
| **新版 7 mm 全量（鲁棒+双线性+羽化）** | **6.19 / 8.16**（median 5.97, max 10.46） | 429×315 / 0.007 | **0.633 / 4.19** | **1.53** | **8.02** | **30.0** | **0.40%** | **1.64** | **0.46%** | **+0.0** | **2.63** | 542 KB / 26 / 4.58% |

- 相对同分辨率旧法：墙 MAE **11.79 → 1.53（−87%）**、RMSE **20.62 → 8.02**、PSNR **+8.2 dB**、坏 texel **11.85% → 0.40%**、窗帘区 MAE **22.15 → 1.64（−93%）**、帘子蓝偏移 **+20.0 → 0.0 级**；相对旧默认 10 mm 也 −86% MAE、坏 texel 8.06%→0.40%。地板 MAE 5.20→2.63（旧默认 10 mm 对照）。对粗离群点/半透明混合的抑制直接体现在坏 texel 比例与窗帘区蓝偏移归零。
- 新 plain 与旧 7 mm 的墙体像素误差完全一致（相同最近邻加权平均，验证复现）；`new_full` 的提升来自鲁棒累积（同网格下）而非网格变化。
- α 羽化：墙 429×315 中 4.58% texel 为 0<α<255（26 个级别），34.4% α=0，61.0% α=255；所有 α>0 texel 均无黑 RGB（`alpha>0 & RGB≈0` = 0）。稀疏测试中仅 56% 内部 texel，部分透明占比 9.28%（边界比例更高），同样 0 个黑 RGB alpha。
- 双线性足迹会把已观测 ROI 边界外扩约 1 texel：从未扫描洞内“泄漏”有效 texel 139 个（洞共约 2450 texel，主要是一圈边界插值；旧 10 mm 为 0，旧 7 mm 39）。这是真实空间外推 1 texel 的预期行为，如不接受可 `LS_TEX_SPLAT=0`（valid 回到 0.475 同分辨率旧值，误差略降 RMSE 6.69 vs 6.37，因无插值平滑）。
- 可视化：![wall old vs new vs ground truth](atlas/compare_wall_old_vs_new_vs_gt.png)。左起：真值（仅 ROI 外为暗背景的是合成真值渲染）、旧版 10 mm（整片蓝灰帘子涂抹+粗噪点）、新版 plain（同样蓝灰涂抹）、新版全量（墙恢复暖白条纹+画框，只有前 60 帧被帘子命中且之后再未被采样到的极少数蓝点及粗离群未覆盖点）。另有 `atlas/wall_new_full_alpha.png`（羽化 alpha 灰度）、`atlas/wall_new_alpha_edge_zoom4x.png`（边缘 4×放大）、`atlas/wall_new_full_on_dark.png`（黑底合成图）、`atlas/compare_floor_old_vs_new_vs_gt.png`。

### 2.2 Sparse 覆盖（valid 提升）测试

- 300 帧 × (640 墙候选 + 430 地板候选)，ROI 内实际**有效样本 204,159**（满足“~200k 随机平面样本 + 两块平面”）；无帘子、无粗离群，仅 σ=0.018 噪声。
- 目的：模拟真实扫描“样本密度不足以填满 7 mm 网格”的部分覆盖，对比旧 10 mm / 旧 7 mm / 新 plain / 新无 splat 鲁棒 / 新全量。

| 变体 | 墙 valid↑ | 墙覆盖面积 m²↑ | 地板 valid↑ | 地板覆盖 m²↑ | 墙 MAE↓ | update 均值/p95 (ms) |
|---|---|---|---|---|---|---|
| 旧版 10 mm | 0.594 | 3.92 | 0.576 | 3.46 | 2.60 | 1.36 / 2.02 |
| 旧版 7 mm | 0.475 | 3.14 | 0.423 | 2.54 | 3.20 | 5.06 / 7.40 |
| 新版 7 mm plain（`robust=False,splat=False`） | 0.475 | 3.14 | 0.423 | 2.54 | 3.20 | 0.80 / 1.15 |
| 新版 7 mm 鲁棒无 splat（`splat=False`） | 0.475 | 3.14 | 0.423 | 2.54 | 3.19 | 0.85 / 1.21 |
| **新版 7 mm 全量** | **0.628**（+32% 相对同分辨率旧法） | **4.16**（+32%；相对旧 10 mm +6%） | **0.644** | **4.04** | **2.60** | **1.69 / 2.41** |

- 结论：稀疏覆盖下 valid 提升来自双线性足迹（每样本最多喂 4 个 texel，权重和为 1），在更高分辨率下把“最近邻针孔”补上；对旧默认 10 mm，墙有效覆盖面积 3.92→4.16 m² 且 texel 面积缩小 51%，细节明显更细；`conf` 字段可区分“仅被边角小权重偶遇”的 texel（其 conf 偏小）。若样本极稀疏（每 texel 平均 <1 次命中），鲁棒统计与普通均值结果接近（单次观测无历史可判），此时收益主要是分辨率+覆盖+羽化。

### 2.3 导出/更新耗时与预算行为

- Dense 新全量 **单次 update**：墙+地板两平面、每帧约 4000 个落地样本：均值 **6.19 ms**、median 5.97、p95 8.16、max 10.46（临时 CPU 抢占时偶发 12–17 ms）。旧 10 mm 2.24 ms、旧 7 mm 5.79 ms。即新全量约为旧 10 mm 的 2.8×，与旧 7 mm 基本持平；主进程 `tex` 投递耗时（~4.5 ms，日志）未变——worker 侧每 2 帧一次消费，实时扫描日志 `tex=4.3–4.9 ms` 未见拖慢 fps（仍 ~25.9 fps，与改动前同档）。
- **Export 全量刷新（预算=0，2 平面合成）**：每次 2 平面都脏 → 均值 57.4 ms，min 48.5 / max 68.0 ms（合成墙+地板共 258k px）。首次导出 64.1 ms（全部新平面）。旧 10 mm 单次导出 26–31 ms、旧 7 mm 50–72 ms。可见新全量在 258k px 规模与旧 7 mm 相当，但因默认分辨率提升，平面像素数增加；如果每次 5–6 个平面都重编码，全量一次可到 200+ ms，必须预算轮转。
- **预算轮转（同一对平面，预算压到 8 ms 以强制绑定）**：首次 54.6 ms（两个新平面无缓存必须都写）；随后 16 次带新更新的导出：均值 **24.1 ms**、最大 **28.1 ms**；`refreshed_total=16, skipped_total=16`，墙在第 0,2,4,…,14 次刷新、地板在第 1,3,5,…,15 次刷新（严格轮流，无饥饿）；缓存 PNG 校验全部通过。即每次调用只完成约 1 个平面的完整渲染，另一平面返回上次缓存元数据。
- **按真实 live 平面尺寸与真实照片内容估算最终版单平面完整 `_render`**（读取当前 live PNG 重采样到其 7 mm 尺寸、用其 alpha 生成观测 mask，置于真实尺寸网格，含扩散+羽化+PNG level0+统计）：5 个平面分别 **60.3 / 40.4 / 49.7 / 40.9 / 23.4 ms**（合计 214.6 ms，最大 60.3 ms）。因此默认预算 40 ms 下，每次 `export` 典型 25–65 ms；最坏情形是只有 1 个大平面脏且它是首次（未缓存）→ 约 60–70 ms；不会再出现旧加载版 92–152 ms 的单次全刷尖峰（除非同一时刻多个**全新**平面首刷）。如需更保守：`LS_TEX_EXPORT_MS=20`（仍保证最旧 1 个刷新），或 `LS_TEX_PNG_LEVEL=1`（文件更小，编码约 +40% 时间；实测合成 429×315 level1 ~11 ms vs level0 ~5.8 ms）。
- 真实 live 日志对照：升级版首次上线时（22:32 启动的进程加载的是旧性能版）`pub ... exp=14.2 / 91.7 / 118.0 / 69.3 / 152.2 ms`，原因正是旧性能版每平面扩散 6 轮 + level1 PNG + 只按“整平面开始前是否已超 55 ms”判断，单平面 80–150 ms 时必超预算；最终版已把单平面渲染压到 23–60 ms 并加入“预估下一平面是否装得下”判定。**请重启扫描 worker 以加载最终版**。

### 2.4 真实 live 只读参考（不写入 live 目录）

- 升级前旧版快照（约 22:26 读取，仅作旧格式基线）：7 个平面，总 texel 1,218,426，`valid` 0.324–0.667（均值 0.489），PNG 全部 `alpha_unique=2`（硬 mask），总 PNG 1.66 MB；按 7 mm 预测 texel 2,261,923（1.86×），状态 ~54 MB。
- 升级后实时快照（测试脚本运行瞬间读取，扫描持续刷新，数字随时间变动）：meta 的 `texplanes` 已包含新字段，例如
  `id=1 w=714 h=559 valid=0.691 res=0.007 conf=0.64 noise=6.88 feather=2 alpha_mode=feather`，其余 `id=5/9/14` w=495/589/644 等，`valid` 约 0.565–0.695（启动/复位初期个别平面刚出生时接近 0，属正常过渡）；导出 PNG `alpha_unique=26`（=5×5 羽化级别），总 PNG ~2–3 MB（level1）而 level0 单平面约 4 B/px。`texplanes valid` 在真实扫描运行中稳定于 **0.4–0.7**（与旧版 0.3–0.65 同量级；注意 finer grid texel 数约 1.9×，valid 比例不能与旧 10 mm 直接横比，应看 `valid×W×H×res²` 的有效覆盖面积；`conf/noise` 反映权重与噪声，真实内容 `noise` 约 3–7 级）。
- 真实尺寸下 PNG 仅编码耗时（level1 / level3，live 内容缩放）：全 5 平面约 88.7 ms / 140.6 ms（level0 约减半，最终 `_render` 实测 23–60 ms/平面 已含 level0 编码与扩散）。结论：分辨率提升 1.86× texel 与新增鲁棒状态代价可控；worker 内存约 33 MB（5 平面），CPU 单帧 update 6 ms 级，导出由预算控制。

---

## 3. 自测脚本与复现

```powershell
& "$env:USERPROFILE\anaconda3\envs\graduation-cu124-o3d\python.exe" Relight\opt\atlas\test_atlas.py
```
- 依赖仅 numpy + opencv（pip 环境已有）；无需相机/GPU，不改 `Relight/live/`。
- 脚本内容：`make_frame` 合成器；`run_dataset` 计时与误差评测；`eval_variant` 状态与 PNG 双通道检查；`_diffuse_fill`/alpha/黑 RGB 检查；预算轮转 8 ms 绑定测试与缓存 PNG 一致性；`_depth_consistent` 单元测试；`match`/`clear`/pid 兼容；真实 live 只读统计与真实尺寸渲染耗时估计；最后生成拼图。
- 产物：`Relight/out/atlas/results.json`（全部指标原始值）、`compare_wall_old_vs_new_vs_gt.png`、`compare_floor_old_vs_new_vs_gt.png`、`wall_new_full_alpha.png`、`wall_new_alpha_edge_zoom4x.png`、`wall_new_full_on_dark.png`、`atlas/dense/<variant>/tex_*.png`、`atlas/sparse/<variant>/tex_*.png`。
- 复跑注意：live 正在变化，真实快照部分数字每次不同；合成部分的随机种子固定（20261218），结论可重复（计时受 CPU 负载 ±20% 抖动）。

---

## 4. 给 viewer / lead 的集成说明

1. **live_scan.py 不用改**：`text = live_texture.PlaneTexturer()`、`text.update(*tu)`（3 参数）、`text.match(planes)`、`text.export(out_dir)`、`text.planes.clear()`、`text.next_id` 全部照旧。`q_tex` 无需新增字段；若未来想把深度一致性剔除接上，把 `q_tex.put_nowait((Pw2, rgb, cam))` 改为附带 `(depth, T_wc, intr)` 并用 `text.update(*tu)` 即可（`intr=(FX,FY,CX,CY)`；不传时该过滤自动关闭、无开销）。`live_scan.py` 若想观测导出统计，可读 `text.last_export_stats` / `text.last_update_stats`。
2. **Alpha 羽化后的 viewer 材质**：
   - **不想改 viewer**：保持当前 `MeshBasicMaterial({map, alphaTest: 0.5, ...})` 仍能工作——内部观测 texel α=255 全不透明；边界观测 texel 5×5 模糊后 α≈0.36–0.80，其中 α≥0.5 的（直边 0.6、次边 0.8）仍被画成不透明，α<0.5 的（角 0.36、外侧 1 圈 ≤0.36、外侧 2 圈 ≤0.2）被丢弃。视觉上几乎等同旧硬 mask（仅角 texel 略收），**不会有半透明黑边**，因为所有 α>0 的 RGB 都已从邻域扩散填充。
   - **想要真正平滑过渡（推荐）**：把 `buildTexGeometry` 中材质改为
     ```js
     new THREE.MeshBasicMaterial({
       map: loadTex('live/' + x.file + '?t=' + Date.now()),
       side: THREE.DoubleSide,
       transparent: true,
       alphaTest: 0.01,     // 仅丢弃完全透明，保留 1–2 px 羽化带；可按需用 0.02–0.05 抗低 alpha 噪声
       depthWrite: false,   // 让底层 vertex-colour 照片网格(renderOrder -1)透出来完成边缘混合
       polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
     })
     ```
     `underMesh` 已在 `renderOrder = -1` 先画，透明贴图后画混合即可；多个平面相接处可能出现轻微透明排序差异，但每平面边界 alpha→0 且 AO/underMesh 颜色同源，观感是“照片 atlas 边缘渐隐到顶点色照片网格”，比硬切自然。若仍要写深度（避免透明排序问题），可先试 `alphaTest: 0.02, transparent: true, depthWrite: true`，但相邻平面交叠处可能产生透明边缘深度遮挡；推荐前者。完全不想混合则 `alphaTest: 0.5`（或 `0.3` 多保留一圈）维持 cutout。
   - 纹理过滤：three.js 默认线性滤波；羽化带 RGB 已由 2 px 邻域扩散填满、`alpha>0 & RGB≈0` 检查为 0，不会采到黑边。若开启 mipmap，alpha 0 的远处 RGB=0 会在高层 mip 轻微变暗，可用 `alphaTest` 或保持 `generateMipmaps=false`（实时照片图集通常无需 mipmap）。
   - 想回到旧硬边：`LS_TEX_FEATHER=0`（`alpha_mode='mask'`，PNG alpha 仅 0/255）；想保留旧累积语义：`LS_TEX_ROBUST=0`。
3. **meta 新字段**：`res`（用于核对 UV 比例；`hi-lo` 已含 `res*W/H` 的舍入误差，仍以 `lo/e1/e2/hi` 为准）、`feather`/`alpha_mode`（viewer 可据此切换材质模式）、`conf`/`noise`（调试/质检：如 conf<0.1 的平面可暂缓显示或提示覆盖不足）、`fill_px`/`valid_texels`/`px`。旧字段语义不变；`hi` 仍为 `lo + [W,H]*res`。
4. **重启提醒**：本报告最终性能版落盘时，当前正在运行的 worker 还是 22:32 启动时加载的上一版新模块（日志仍见 `exp=69/152 ms`）。请 lead 在对实时性影响最小的时机重启 `live_scan.py` worker；重启后预期 `exp` 尖峰从 100–150 ms 降到 **≈一个最旧平面 25–65 ms**（首次出现全新平面时一次性 ~60–70 ms）。若希望更保守可设 `LS_TEX_EXPORT_MS=20` 或 `LS_TEX_PNG_LEVEL=1`（后者牺牲编码时间换 ~2× 更小 PNG）。
5. **给后续改进的接口**：`depth/T_wc/intr` 可选深度一致性已就绪；要做真正的遮挡剔除需在 `q_tex` 随帧携带深度图并在相机→texel 射线上比较深度缓冲（当前模块只做样本点的深度一致性，未做射线可见性）。一致遮挡的根治仍需分割（窗帘/窗框语义）或在 `dist`/`facing_min` 上收紧平面带，本模块的鲁棒统计只能处理“有干净观测竞争”或“遮挡后离开”的污染；这一点在验收中请如实表述。

---

## 5. 参数/环境变量速查（默认即最终版）

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `LS_TEX_RES` | `0.007` | m/px（构造参数 `res=` 同效；0.002–0.05 夹取） |
| `LS_TEX_MAX_SIDE` | `800` | 单边 texel 上限，超限按比例降 res |
| `LS_TEX_FEATHER` | `2` | alpha 模糊半径 px（0–3；0=旧硬 mask） |
| `LS_TEX_FILL_PX` | `2` | RGB 扩散半径上限（0–6；实际 `min(6,max(fill_px,feather))`） |
| `LS_TEX_ROBUST` | `1` | 0=普通无界加权平均（旧语义，保留新导出） |
| `LS_TEX_SPLAT` | `1` | 0=最近邻单 texel 投影（旧采样） |
| `LS_TEX_K` | `3.0` | 鲁棒 gate 的 σ 倍数 |
| `LS_TEX_SIGMA_FLOOR` | `0.05` | 噪声尺度下限（RGB 0–1，≈13/255） |
| `LS_TEX_WCAP` | `3.0` | 每 texel 有效样本权重上限（有界记忆） |
| `LS_TEX_RESET_RATIO` | `0.4` | 变点重置阈值 `reset_w=ratio*wcap`（1.2） |
| `LS_TEX_RESET_ADAPT` | `1` | 0=关闭低证据 texel 的自适应低阈值（退回固定 1.2） |
| `LS_TEX_CONF_WREF` | `1.0` | `conf=1-exp(-w/conf_wref)` 的参考权重 |
| `LS_TEX_PNG_LEVEL` | `0` | PNG 压缩级别（0 最快；1–9 更小文件） |
| `LS_TEX_EXPORT_MS` | `40` | 脏平面轮转预算 ms（0=不限，每次全刷） |

自测脚本默认显式传这些值，因此不受运行环境变量影响；生产环境不设任何变量即取上表默认。
