# G5-Light — 数据集场景（TUM fr1_room 回放）的自动曝光、色调映射、v/t 亮度、宽高比/FOV 与 r 光照收尾报告

子代理 `light` · 2026-12-19 · 仅改动 `Relight/live_viewer.html`（+ 测试脚本/截图/指标在 `Relight/out/light5_*`）；`Relight/live/*`、`live_scan.py`、`serve.py` 均未改动。测试对象为当时 `Relight/live`（TUM fr1_room frame 1361，838,762 顶点 / 1,662,274 面，RLM3，meta.dataset_frame=1361，color.jpg 640×480 sha256 `438a5e7f`）。`light5_before_*` 为改动前版本截图（1280×960，`?ui=0`），`light5_after_*` 为最终版本截图（同一 URL 规则 + 实时缓存破坏参数 `_cb=`）。

---

## 1. 结果总览（1280×960，`?mode=r|v|t|c&ui=0`，对比 `live/color.jpg`）

参考真帧 `live/color.jpg`：mean luma601 **109.68**，luma709 **108.39**，mean RGB **110.82**，median 108.35，p05 3.36，**p95 229.55**，p99 245.50，luma≥250 **0.17%**，any≥254 0.48%，纯黑(max<6) **4.22%**，std 82.4。

| 截图 | 全幅 mean luma601 | 占真帧(l601) | 全幅 mean luma709 (占真帧) | mean RGB 比 | p95 luma709 | p99 | luma≥250 高光裁切 | any≥254 | 纯黑 max<6 | std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 真帧 color.jpg | 109.68 | 100% | 108.39 (100%) | 100% | 229.55 | 245.50 | 0.17% | 0.48% | 4.22% | 82.4 |
| `light5_before_r.png`（旧：ACES，固定 exp 0.97，floor gloss 自动开） | 120.99 | **110.3%** | 120.23 (110.9%) | 108.8% | 221.99 | 228.05 | 0.00% | 0.00% | 1.16% | 66.9 |
| `light5_before_v.png`（旧：unlit+ACES） | 132.41 | **120.7%** | 131.43 (121.3%) | 119.8% | 215.43 | 221.36 | 0.00% | 0.00% | 3.65% | 60.4 |
| `light5_before_t.png`（旧） | 133.47 | **121.7%** | 132.67 (122.4%) | 120.6% | 223.21 | 226.00 | 0.00% | 0.00% | 4.10% | 69.0 |
| `light5_before_c.png`（c 透传） | 110.14 | 100.4% | 108.86 (100.4%) | 100.4% | 229.13 | 245.35 | 0.12% | 0.22% | 4.19% | 81.9 |
| **`light5_after_r.png`**（最终：Neutral + 自动曝光 + AO .65 + srad 4 + 数据集关闭 floor gloss） | 109.99 | **100.3%** | 108.86 (**100.4%**) | 98.8% | **222.59** | 232.04 | **0.00%** | **0.00%** | 2.47% | 69.0 |
| **`light5_after_v.png`**（最终：Neutral + 输出域自动增益，触底 0.8） | 110.59 | **100.8%** | 109.45 (**101.0%**) | 100.2% | 190.48 | 202.42 | 0.00% | 0.00% | 1.85% | 52.5 |
| **`light5_after_t.png`**（最终：同 v 增益作用于 under-mesh 与平面贴图） | 110.08 | **100.4%** | 109.14 (**100.7%**) | 99.6% | 193.71 | 197.28 | 0.00% | 0.00% | 2.37% | 58.8 |
| `light5_after_c.png`（c 透传，验证未受影响） | 110.14 | 100.4% | 108.86 (100.4%) | 100.4% | 229.13 | 245.35 | 0.12% | 0.22% | 4.19% | 81.9 |
| `light5_after_t_notex.png`（`?notex=1` 模拟新网格无 texplanes 的 t 回退） | 110.59 | 100.8% | 109.45 (101.0%) | 100.2% | 190.48 | 202.42 | 0.00% | 0.00% | 1.85% | 52.5 |

- r 全幅亮度：**110.9% → 100.4%**（l601 100.3%，mean RGB 98.8%，三种口径都在 ±3% 内）。高光零裁切（luma≥250 = 0.00%，any≥254 = 0.00%），p95 222.6（真帧 229.6，旧 ACES 221.99）；白桌不再发白爆掉（Neutral 保住高光层次，见 §3）。
- v/t 全幅亮度：**121.3% / 122.4% → 101.0% / 100.7%**（mean RGB 100.2% / 99.6%），均落在 ±3%；v/t 增益被 [0.8, 1.25] 钳位（本帧触底 0.8）。旧版在这帧其实过亮（之前 reviewer 在 frame 1020 看到的 76.5%/89% 是另一帧/另一网格的帧，增益是双向的：>1 时最高 1.25）。
- c 透传：统计与改动前逐位一致（mean RGB 111.251、std 81.859），未受影响；默认带 UI 的 c 视图 `light5_after_default_c_ui.png` 正常（状态栏/真帧预览/模式栏都在）。
- 全部 13 个最终运行日志审计：**页面 JS / Shader / WebGL 错误 = 0**；只剩 Chrome 自带的 `GPU stall due to ReadPixels` 性能提示（改动前的 c 模式截图里就有，是截图读回本身触发的）与一条无关的 `network_change_notifier` 启动 ERROR。`?dbg=1` 时会多出我们自己的 `INFO:CONSOLE relight-dbg/relight-ae` 调试日志（console.log，非错误）。
- 汇总指标 JSON：`Relight/out/light5_metrics.json`；抓图+测量脚本：`Relight/out/light5_capture.py`。

---

## 2. 改了什么（全部在 `Relight/live_viewer.html`）

### 2.1 r 模式自动曝光（`AE_R`、`measureRenderedLuma()`、`exposureTick()`、`autoExposureTimer()`）
- **参考亮度**：`updatePhotoTexture()` 每 500 ms 拉到的 `live/color.jpg` 解码后，额外 `drawImage` 到 64×48 离屏 2D canvas（`willReadFrequently`），按 sRGB 字节算 Rec.709 luma 均值 → `REF.mean`（并记录 `REF.imgW/imgH`）。无法解码/均值≤1 时保留旧值，不更新。
- **渲染帧亮度**：`tick()`/`renderNow()` 渲染后，`gl.readPixels` 读默认帧缓冲的**当前活动 viewport**（缩小采样步长约 25 万样本；viewport 内的 `gl_FragCoord`/像素坐标一致，`pixelRatio` 固定 1），同样是 sRGB 字节 Rec.709 luma 均值。直接读默认帧缓冲（不用 render target）是因为 three r187 对 render target 会跳过 tone mapping，那样测到的不是最终成片。letterbox/pillarbox 时只测活动区域，所以黑边不会把曝光带偏。
- **控制律**：每 700 ms 一步（默认 `?expint=700`），`ratio = REF.mean * target / outMean`；`|ratio-1| ≤ 1%`（dead-band `expdead=0.010`）即认为收敛。调整时在 log 空间做带阻尼的牛顿步：步长指数 `expo = speed / elastic`（speed 默认 0.6，elastic 初值 0.42，按上一步实测的 `d ln(out)/d ln(gain)` 在线更新，且检测到误差变号/过冲时 elastic×0.6 阻尼），单步增益变化钳位在 **[0.74, 1.35]**，总增益钳位 `[expmin=0.30, expmax=5.0]`；到钳位仍不达标则视为 stable（`lim=true`），不会无限追。**只改 `renderer.toneMappingExposure = baseR(0.97) × gain`**，LIT_R 的所有灯光参数（hemi/dir/amb/env/winlight/bounce/ao/srad/floorRough…）原样保留。
- **鲁棒保护**：需 `mesh && liveData`、`REF.mean > 1`、`outMean > 0.5`、非背景覆盖率 `cov ≥ 2%` 才调整，绝不除零、也不会追着空场景/纯背景把曝光拉飞（开发中实测过早期版本在网格未加载时把 gain 拉高 12% 的问题，已由上述条件+仅计时器驱动修复）。收敛后 `aeWatchKey`（模式、viewport、REF.mean、meta.time/frames、相机位姿/四元数/fov/aspect、nV）不变就**完全 idle**，不再做额外渲染或 readPixels；新帧/新位姿/新网格/窗口尺寸变化时自动重新收敛。
- **为什么由 `setInterval` 驱动而不是 rAF**：headless `--virtual-time-budget` 下定时器会快进、而 rAF 只偶尔触发；若把控制环放在 rAF 里，25 s 虚拟预算内只能调 1–2 步（实测 111.9% 没收敛）。现在每个计时器 tick 自己 `renderNow()` 一帧再测量，收敛后 idle，截图耗时基本回到原来水平（r 约 15–17 s/张，含软件光栅 166 万面）。
- **实测收敛轨迹**（`?mode=r&ui=0&dbg=1`，最终代码 Neutral）：t=2917 ms 测得 real 107.91 / out 109.75（ratio 0.9832）→ 1 步：gain 0.9761，exp 0.9469；t=3617 ms 测得 out 108.84（ratio 0.9914，落入 ±1% dead-band）→ 收敛，nR=1。最终 1280×960 截图 100.4%。旧 ACES 参数下收敛更吃力（弹性 0.34–0.38）：5 步 gain 1.0→0.857→0.776→0.7395→0.7247、exp 0.703，out 108.4 vs 107.91（ratio 0.9955），虚拟时间 2.9→5.7 s，无振荡。
- **其它参数/URL 语义**：
  - `?exp=<x>`：仍然有效，**r 模式下视为手动固定曝光（自动曝光关闭）**，非 r 模式照旧 `qf('exp',1.0)`。实测 `?exp=1.4` → 113.1%（不再被自动拉回）；`?exp=1.4&autor=1` → 以 1.4 为基准、自动校准到 100.1%；`?autor=0` → 固定 base 0.97 → 101.3%（当前 Neutral + AO.65 下）。
  - 调参：`?autor=0`（关 r 自动）、`?exptarget=1.0`、`?expint=700`、`?expspeed=0.6`、`?expdead=0.010`、`?expmin=0.30`、`?expmax=5.0`。
  - 切换模式（M 键 / 下拉框 / `onModeChange()`）：非 r 模式 `renderer.toneMappingExposure` 恢复为 `qf('exp', LIT_OTHER.exp)`（默认 1.0），r 的 gain 只存于 `AE_R.gain`，不会泄漏到 c/v/t。
  - 诊断：`?dbg=1` 打印 `relight-ae {...}`（每步）、`relight-dbg {...}`（含 `brdf.gloss/floorAreaRaw/nFloorV/aoStrength`）；隐藏 `<div id="lightdiag">` 始终保存最新 `lightState()` JSON；`window.__light = {AE_R, AE_V, REF, state(), measure()}` 供控制台查看；`window.__light.state()` 在 headless 可用 `--dump-dom` 读到。

### 2.2 色调映射（`?tm=`）
`renderer.toneMapping` 可选 `aces|agx|neutral|reinhard|cineon|linear|none`。**默认由 ACESFilmic 改为 Neutral（Khronos PBR Neutral）**，`?tm=aces` 一键回到旧观感。同一帧、同样自动曝光校准到 ~100% 的对比（r 模式、旧 AO .50/srad 3 时测得，仅比较色调映射）：

| `?tm=` | mean luma709 (占真帧) | p95 | p99 | luma≥250 | 纯黑<6 | std | 截图 |
|---|---:|---:|---:|---:|---:|---:|---|
| **neutral（新默认）** | 108.60 (100.2%) | **221.39** | 231.26 | 0.00% | 2.28% | **68.0** | `light5_tm_neutral.png` |
| aces（旧默认） | 108.39 (100.0%) | 210.06 | 217.77 | 0.00% | 2.74% | 65.3 | `light5_after_r_aces.png` |
| agx | 108.56 (100.2%) | 183.42 | 190.91 | 0.00% | 0.64% | 50.4 | `light5_tm_agx.png` |
| cineon | 108.45 (100.0%) | 198.55 | 206.49 | 0.00% | 3.70% | 60.1 | `light5_tm_cineon.png` |
| linear | 108.50 (100.1%) | 203.39 | 221.16 | 0.00% | 0.00% | 55.1 | `light5_tm_linear.png` |
| reinhard | 108.87 (100.4%) | 180.76 | 188.91 | 0.00% | 0.00% | 46.2 | `light5_tm_reinhard.png` |

Neutral 在同样全幅均值下高光层次保留最多（p95 221 vs ACES 209，真帧 229.6）、对比最接近真帧、且 0 裁切；AgX/Reinhard 把白桌压平发灰，Cineon 偏暗部，Linear 丢高光。视觉上 Neutral 的白桌保留纸面/键盘细节，ACES 更灰、层次更少。`v/t/c` 都不受影响（c 用不带 tonemap 的 ShaderMaterial；v/t 的 unlit 材质另见 2.3，且默认 Neutral 后它们也更接近原片对比，p95 190/194 vs ACES 时 172/178）。

### 2.3 v/t 亮度（`AE_V`、`vtGainUniform`、`patchUnlitGain()`）
- 给 `matPhoto`（v 主网格、t 的 under-mesh 与无贴图回退）和 t 的平面贴图 `MeshBasicMaterial` 注入 `onBeforeCompile`：在 `<dithering_fragment>` 之前（即 tone mapping + colorspace 之后）乘 `uVTGain`。**关键**：增益作用于**输出域 sRGB 字节**，均值随 gain 近似线性（≈g^1.0）；之前试过乘 `material.color`（线性域、ACES 之前），实测弹性只有 ~0.37，gain 触底 0.8 也只能从 121% 降到 112.7%，无法达标，因此改为输出域。gain=1.0 为恒等，`?autov=0` 时 v/t 与旧版逐位一致（除了默认 `tm=neutral` 的影响；`?autov=0&tm=aces` 则完全回到旧观感）。
- 同一个渲染帧测量（`measureRenderedLuma()`）与参考 `REF.mean`，dead-band 1.5%，分步钳位 [0.90, 1.11]，总增益钳位 **[0.8, 1.25]**，到边界即停；只在 v/t 模式生效，不碰 `toneMappingExposure`（v/t 的 exp 仍为 1.0）。t 的 under-mesh 与贴图材质、v 的 `matPhoto` 共用 `unlitTexMats`/`vtGainUniform`。
- 实测（本帧）：v 121.3% → 101.0%（mean RGB 100.2%），gain 1.0→0.9→0.8217→0.8 触底（`lim=true` 后 idle）；t 122.4% → 100.7%（99.6% RGB）。对 reviewer 之前 frame 1020 的 v 76.5%：增益会向 1.25 方向拉（提升 ~25%，本帧反向 0.8 拉低 ~20%），双向都受钳位约束。
- **t 无 texplanes 回退**：`tp = (liveMeta.texplanes && !params.notex) ? ... : []`，当 `tp.length===0` 时 `rebuild()` 走最终 else 分支用 `matPhoto`（顶点色）渲染主网格，并隐藏旧 `underMesh` 避免残留/重影。`?mode=t&ui=0&notex=1` 实测与 v 像素一致（hash `851ee88f…`），101.0%，0 错误。`?notex=1` 是专门留给 lead 预览“新数据集网格无 texplanes”的开关。

### 2.4 宽高比 / FOV（`applyCameraView()`、`setViewportState()`、`renderNow()`、`resize`、`photoUniforms.off`）
- 原代码只写死 `camera.fov = 2 atan((H/2)/fy)`、`camera.aspect = W/H`：在 4:3 画布正确，但在非 4:3 画布会被拉伸（如 16:10 横向拉 1.2×）。现在 r/v/t：
  - **默认 `?fit=contain`**：按源 W:H（由 `intr[4],intr[5]`，并在与 `color.jpg` 实际宽高比不一致>1% 时以真帧为准修正——见 §5）在画布内居中一个源比例的 viewport（宽画布 pillarbox、高画布 letterbox），`camera.aspect = viewport w/h = W/H`，`camera.fov = 2 atan((H/2)/fy)` → **水平与垂直 FOV 同时精确、零拉伸**，黑边为页面底色 `#0d0f13`（每帧先全画布清屏再 scissor 到 viewport 渲染；three 的 `setViewport/setScissor`；`photoUniforms` 改为 `res/off` 活动 viewport 尺寸/偏移，gl_FragCoord 采样在非全屏 viewport 也精确）。
  - **`?fit=extend`**（`fill|cover` 同义）：填满画布，`camera.fov` 仍为精确垂直 FOV，`camera.aspect = canvas w/h` → 水平 FOV 随画布变宽/变窄，同样无拉伸。
  - **c 模式**：保持原全画布 + `camera.aspect=W/H` + `off=(0,0)` 行为不变。
  - 轨道调试 `?orbit=1` 全画布；resize 时重置缓存并重新套用；`tick()`/`renderNow()` 每帧调用 `applyCameraView()` → **meta.pose/intr 一变化相机立即更新**（AO 自动曝光 watchKey 也含位姿，从而重新校准）。
- 实测（截图）：
  - `light5_aspect_1600x900_contain.png`：左右各 200 px 黑边（RGB 19,15,13 = #0d0f13），中间 1200×900 活动区与 `light5_after_r.png` 缩到 1200×900 的平均绝对差 **0.82 灰阶**（同一 4:3 取景无畸变）；活动区 mean luma709 108.86 → **100.4%** 真帧（自动曝光只按活动区测，不被黑边干扰）。
  - `light5_aspect_1600x900_extend.png`：满幅 1600×900，无黑边，整幅 mean luma709 109.10 → **100.7%**；垂直方向物体大小/位置与 contain 一致，左右多出场景（水平 FOV 变宽，无拉伸）。
  - `light5_aspect_900x1200_contain.png`：上下各约 262 px 黑边，#0d0f13；活动区行 263–937 = 900×675；活动区 mean luma709 108.69 → **100.3%** 真帧（整张含黑边所以全幅比 62.5%，属预期）。
  - 1280×960（4:3）下 contain/extend 等价：整数 viewport = 1280×960，`camAspect=1.3333`，`camFov=49.845°`（= 2 atan(240/516.5)），水平 FOV = 2 atan(320/517.3) = 63.5°。

### 2.5 地板/桌面 BRDF 启发式（`addFloorBRDFAttributes`）—— TUM 上确实误判，但本视角几乎不可见；已按场景 gate
- 在 TUM 网格上复算旧启发式：yMin −2.002 / yMax 2.315 / yMid 0.588；水平面面积直方图**没有明显地面峰**（最高 bin y≈0.90 仅 4.58 m²，而 |n.y|>0.65 的水平面总面积 76.05 m²，峰值占比仅 6%）；`yFloor=0.898` 落在场景中部；`|ny|>0.70 && yc>yFloor-0.35 (=0.548)` 把 **35.84 m² = 全网格面积 17.1%**、**125,881 个顶点（t>0.5）** 标成“地板”，其中包含**相机视锥内可见面面积的 19.5%**（投影叠加图 `light5_dbg_floorproj.png` 红点大面积落在桌面/杂物上）。对数据集桌面场景，这个判定没有物理依据。
- 但定量对照：固定曝光 `autor=0` 下 `?floorbrdf=1` vs `?floorbrdf=0` 的整图只有 **37 个像素不同（平均绝对差 3.7e-5 灰阶）**；即使极端 `floorrough=0.03&floormetal=0.9` 也只有 45 个像素变化。原因：被标成 floor 的近处面多在相机前方下层/被近处桌面遮挡（视锥内 1.5 m 以内的 floor 面仅 291 个、0.038 m²；红点大多是 z≈2.6 m 的远处/背面），真正可见的近处桌面没有被判定成 floor。同时用 `wallrough=0.03` 验证过 per-vertex `aRough/aMetal → roughnessFactor/metalnessFactor` 注入本身是生效的（20.5% 像素变化）——即不是 shader 失效，而是本视角下该启发式“误判但不显露”。
- **改动**：新增 `floorbrdf` 开关（`auto|1|0`，默认 auto）：`floorGlossAllowed()` 当 `liveMeta.dataset_frame !== undefined || liveMeta.source || liveMeta.dataset` 时判为数据集场景 → gloss **关闭**（全体 `wallRough=0.90 / metal=0`，不再算地板粗糙度/金属度；仍写 aRough/aMetal 以保持材质程序不变）；room02 实时扫描（meta 无这些字段）保持原行为；`?floorbrdf=1` 强制开启旧启发式、`?floorbrdf=0` 强制关闭。`brdf` 诊断里新增 `gloss / floorAreaRaw / fRough / fMetal / wRough`。对当前视角零画质损失，同时消除新网格/新位姿下“白桌被涂上 rough .48 / metal .07 后泛 IBL 光泽”的隐患。

### 2.6 r 光照与材质微调（数据集场景评价）
- **保持**：LIT_R 的 hemi 0.27 / dir 4.8 / amb 0.05 / env 0.62 / winlight 4.2 / bounce 0.9、RoomEnvironment PMREM IBL、AO 只乘间接光（`patchAO`）、PCFShadowMap 2048²、bias −0.0008 / normalBias 0.05、窗向主光逻辑（`window.json` 有 quad 时自动使用窗中心内移 0.75 m 的主光 + RectAreaLight + bounce；TUM 当前 `window.json quads=[]` → 自动退回室内上方日光方向 `az=50°, el=54°` 的平行主光 + 阴影，`winKey=null, bounce=0, winLights=0`）。
- **改动 1 — 接触阴影更强**：`LIT_R.ao` 0.50 → **0.65**（`?aos=` 仍可覆盖）。实测（Neutral+自动曝光）：std 68.0→**69.1**，p95 221.4→**222.7**，纯黑 2.28%→2.48%，mean 仍 100.4%；`light5_cmp_aos.png` 可看到物体根部/褶皱接触阴影更深、层次更好。`?aos=0.85` 会更硬（std 70.3、纯黑 2.96%），没有继续加。
- **改动 2 — 软阴影半径**：`LIT_R.srad` 3.0 → **4.0 texel**（`?srad=` 可覆盖；ortho 半宽 5.22 m / 2048 → 1 texel≈5.1 mm，半径 4≈2 cm 半影）。`?srad=5` 与 3 的对照：整图 mean/std 几乎不变（std 67.76 vs 67.97，p95 221.17 vs 221.39），阴影边缘更柔和（`light5_cmp_srad.png`，阴影区 p99 差异 27 灰阶）。取 4.0 为折中。
- **未加的项（有数据依据）**：提高 `env` 0.62→0.78 会降低对比（std 66.0 vs 68.0，p95 219.3 vs 221.4），故保持 0.62；`amb/hemi/dir` 保持。IBL+方向光对 TUM 办公室的观感：主光从上方偏侧入射 + RoomEnvironment 中性室内漫反射/高光补光，白桌/纸面有柔和明暗变化、褶皱处有 AO 接触阴影、无明显塑料感/过曝；在没有窗 quad 的数据集场景下这是合理的“天光为主 + 室内环境反射”近似；若新 meta/window 带窗 quad，原窗向主光 + RectAreaLight + bounce 会照常自动接管。剩余的不真实感主要来自旧 TSDF 网格本身（融化的几何 + `live/shell.json` 的灰色无光照补片，后者不参与 r 光照/曝光，替换 `live/` 后应消失）。

### 2.7 poll/元数据健壮性（为 lead 换数据集网格铺路）
- `m.time` 缺失时用 `verts/faces/frames/pose/intr` 生成稳定 stamp，避免每 250 ms 重复拉 35 MB 的 `mesh.bin`；`m.ao.time` 缺失时用 `nV:mean:rays:bytes` 生成 stamp；`m.window.time / m.extra.time` 缺失时不再反复触发 fetch。
- `intr` 缺失 W/H 时默认 640×480；fx/fy 非正或 pose 缺失则跳过相机更新（保留上一次视角，不抛异常）。
- 新 meta 无 `texplanes`/`window`/`extra`、`shell.json` 404 或为空都能正常工作（相关分支已判空/捕获异常）。

---

## 3. 验证命令与如何快速复测

```powershell
$py = "$env:USERPROFILE\anaconda3\envs\graduation-cu124-o3d\python.exe"
# 抓图 + 自动测量（Chrome headless swiftshader，1280x960，25 s 虚拟预算；自动加 _cb= 防缓存 + 临时 profile）
& $py Relight\out\light5_capture.py shot after_r "mode=r&ui=0"
& $py Relight\out\light5_capture.py shot after_v "mode=v&ui=0"
& $py Relight\out\light5_capture.py shot after_t "mode=t&ui=0"
& $py Relight\out\light5_capture.py shot after_c "mode=c&ui=0"
# 只测量已有图片：mean luma/RGB 比值、p95、高光裁切、纯黑比例
& $py Relight\out\light5_capture.py measure light5_after_r.png light5_after_v.png light5_after_t.png
```
- 换网格后：直接重跑上面 4 条即可（`live_viewer.html` 默认自动曝光/自动增益，无需改参数；截图约 10–25 s/张，软件光栅下 1–2M 面较慢）。需要轨迹：URL 加 `&dbg=1`，在 `Relight/out/light5_after_r.log` 搜 `relight-ae`；或 `--dump-dom` 读 `<div id="lightdiag">` / 浏览器控制台 `window.__light.state()`。
- 手动对照：`?mode=r&ui=0&autor=0`（固定 0.97）、`?mode=r&ui=0&exp=1.4`（手动 1.4）、`?mode=r&ui=0&tm=aces`（旧色调映射）、`?mode=r&ui=0&floorbrdf=1`（旧地板启发式）、`?mode=t&ui=0&notex=1`（无贴图回退）、`?mode=r&ui=0&fit=extend`（满幅无黑边）。`?mode=r&ui=0` 在 1600×900 / 900×1200 下查看 pillarbox/letterbox。
- 截图清单：`light5_before_{r,v,t,c}.png`；`light5_after_{r,v,t,c,t_notex,default_c_ui,r_dbg,r_aces,r_exp14,r_autor0,r_exp14_auto}.png`；色调映射对比 `light5_tm_{neutral,agx,reinhard,cineon,linear}.png`；光照对比 `light5_r_aos65.png`、`light5_r_aos85.png`、`light5_r_neutral_s5.png`、`light5_r_neutral_e78.png`、`light5_cmp_{srad,aos}.png`；宽高比 `light5_aspect_1600x900_{contain,extend}.png`、`light5_aspect_900x1200_contain.png`；逐张 Chrome stderr 在对应 `light5_*.log`。中间调试图 `light5_dbg_*` 可忽略。

---

## 4. 给 lead 的集成提醒（替换 `live/*` 时）
1. **`meta.intr[4:6]` 请写真实的 640×480**：`dataset_mesh_to_live.py` 第 80 行目前硬编码 `intr=[fx,fy,cx,cy,640,400]`（16:10），与 TUM 真帧 640×480 不符。viewer 现在会在 `intr` 宽高比与 `live/color.jpg` 实际宽高比差 >1% 时以真帧像素网格为准修正（640×400 → 640×480，fov 从 42.3° 改回正确 49.85°、aspect 4:3），但最好源头也改对。
2. **保留 `meta.dataset_frame` 或 `meta.source`**：`floorbrdf=auto` 靠它识别数据集场景并关闭地板光泽；若新 meta 没有这两个字段，会自动走旧启发式（可显式 `?floorbrdf=0`）。
3. **`meta.time` / `meta.ao.time`**：有则用于增量更新；缺失也有 stamp 回退，但显式写入最稳。`ao.bin` 的 `nV == mesh.bin nV` 时直接逐顶点应用 AO；不等时走最近邻重采样（RAO2）。
4. **shell.json / window.json / extra.bin**：删掉/404 均可（已判空）；若新场景仍保留 `shell.json` 灰色补片，注意它们是 `toneMapped:false` 的无光照 MeshBasicMaterial，不随 r 曝光/灯光变化，会拉低自动曝光一致性——建议按计划移除或清空 quads。若新场景有真实窗 quad 检测，写 `window.json`（可无 `extra.bin`）即可自动切到窗向主光+RectAreaLight+bounce。
5. 新网格（~1M 顶点）首帧解析/法线/BRDF 属性构建 & 无匹配 AO 时的重采样在 JS 里可能多 1–3 s，属一次性开销；之后自动曝光每 700 ms 最多 1 帧额外渲染，收敛后 idle。

## 5. 已知边界/未处理
- 自动曝光校准目标是**全幅 luma 均值**（`exptarget=1.0`），色彩/白平衡不做校正：r 的 mean RGB 98.8%（R 通道略高、B 略低，暖色主光导致），在 ±3% 口径内；如需严格 RGB 中性可后续加 `?wb=`。
- 若网格覆盖率很低且背景大面积露出，整幅均值目标会抬高非背景区域亮度（带高光裁切风险）；已有 cov≥2%、outMean 检查与 [expmin, expmax] 限制，且高光裁切可用 `?exptarget=0.95` 或换 `?tm=` 调整；当前 TUM 覆盖率 99.9–100%，未触发。
- v/t 增益被钳位 [0.8, 1.25] 时可能达不到 ±3%（本帧 v/t 已 100.7–101.0%；极端偏离 >±25% 的网格/帧只到边界值）。v/t 的 `p95` 比真帧低（190/194 vs 229.6）是因为 v/t 本就是无光照顶点色的平光调试视图，增益只做全幅亮度对齐，不改变其性质。
- `light5_before_*` 是在旧代码上截的；`live/*` 在本次工作中未被修改（时间戳仍为 17:03–17:04）；若 lead 已替换 `live/*`，请以新截图重跑测量为准，勿混用旧 before 数值。


---

# G6-Light 追加（续作）— 数据集网格 r 模式平滑/柔光重平衡 + v/t 柔和肩部高光

时间：2026-12-19 17:48–18:0x。仍然只改 `Relight/live_viewer.html`（+ `Relight/out/light5_capture.py` 的截图名前缀/临时 profile 小改）。`Relight/live/*` 未被我修改，但 **lead 在测试中途把 live 网格换成了更干净的版本**：

- `light6_before_{r,v,t}.png`（17:48–17:49 抓取）：旧代码 + **1.50M 顶点 / 2.80M 面**网格（TUM f1020，与 lead 消息中的基线一致：r=99.0%、v/t=94.3% 且 ≥250 为 10.8%）。
- 17:51:39 lead 重新发布 live：**836,780 顶点 / 1,558,432 面**，`dataset_frame=1020, offline=true, source="TUM RGB-D ... offline fine reconstruction"`，AO RAO2 16 rays mean 0.488（nV=836780 匹配），无 texplanes/window/shell。`color.jpg` 未变（sha256 `2f37018c`，640×480）。
- **`light6_after_{r,v,t}.png`（最终交付）** 抓取于 17:56 左右的这个 836,780 顶点网格（`meta.time=1797673642`→ 重新发布后的 `1797673906.58`）。因此 before→after 的总改善有一部分来自 lead 的新网格本身更干净；为隔离代码改动，下面 §G6.4 在同一 836k 网格上做了 `nsmooth=0 + 旧 LIT_R 光参`、`nsmooth=0 + 新预设`、`nsmooth=3/6/10`、`nocs=0`、`tm=` 对照。

## G6.1 改了什么（`Relight/live_viewer.html`）

### 1) 数据集/离线网格的光照法线平滑（`buildPhotoGeometry` + `smoothVertexNormals()`）
- 仅 r 模式（`forLit=true`，c/v/t 的无光照材质不读法线）在 `computeVertexNormals()` 之后：由三角形边构建顶点邻接 CSR（每条无向边两个邻接项；1.5M 顶点 / 2.8M 面一次性 ~0.1 s 量级），做 `N` 轮 Jacobi/Laplacian 平滑：`n_i ← normalize( (1-λ)·n_i + λ·normalize(Σ_{j∈ring(i)} n_j) )`，λ 默认 0.6、N 默认 **6**（仅 `isDatasetScene()` 时；room02 默认 N=0 保持原样）。再执行 `addFloorBRDFAttributes()`。
- 参数：`?nsmooth=N`（0 关闭，任意场景可强制）、`?nslam=λ`。`g.userData.nsmooth={iters,lambda,nV,nT}`，`?dbg=1` 的 `relight-dbg` 会打印。
- 判据 `isDatasetScene()`：`liveMeta.offline === true || liveMeta.dataset_frame !== undefined || liveMeta.source || liveMeta.dataset`（带缓存，meta 对象变化时重算）；第一帧 `rebuild()` 结束前会重跑 `applyModeLighting()`，所以 meta 到达后才加载网格也能立刻套用数据集预设。

### 2) 数据集 r 模式光照预设 `LIT_DS`（room02 的 `LIT_R` 完全保留）
| 参数 | room02 `LIT_R` | 数据集 `LIT_DS`（新默认） | 说明 |
|---|---:|---:|---|
| hemi | 0.27 | **0.95** | 半球天光为主（室内漫反射） |
| dir | 4.8 | **1.60** | 柔和天光主光，不再硬方向光 |
| amb | 0.05 | **0.22** | 少量恒定环境光 |
| env (IBL) | 0.62 | **1.00** | RoomEnvironment 漫反射/环境补光为主力 |
| ao (`?aos=`) | 0.65 | **0.40** | 接触阴影保留但不过深；`getAOStrength()` 改为按 meta 惰性取值，`?aos=` 仍覆盖 |
| 材质 roughness/metal | floor 0.48/0.07, wall 0.90/0 | **wall 1.00 / metal 0，floor 也 1.00/0（gloss 关闭）** | 纯漫反射 PBR，消除噪法线上的 IBL/高光闪点；`matPhotoLit.envMapIntensity = ?matenv=`（默认 1.0） |
| 主网格自投影 `castShadow` | true | **false（nocs 默认开）** | 10 mm TSDF 的凸起几何自投影会在桌面产生黑色针孔/斑点；数据集默认不投自阴影（`?nocs=0` 可强制打开，实测当前网格仍干净且对比略高），软接触阴影交给顶点 AO |
| 软阴影半径 `srad` | 4.0 | 6.0（仅在强制 `nocs=0` 时生效） | — |
| 主光方向默认 `sunel` | 54° | 62° | 无窗 quad 时的室内上方日光回退；`?sunaz= ?sunel=` 可覆盖；若 meta 带 `window.json` quad 仍自动走窗向光 + RectAreaLight + bounce |
| 法线平滑 | 0 | **6 轮 λ=0.6** | 见上 |

- 所有字段仍由同名 URL 参数覆盖（`?hemi= &dir= &amb= &env= &aos= &srad= &wallrough= &nsmooth= &nslam= &nocs= &sunel= &matenv=`）；不传时按 `isDatasetScene()` 自动选 `LIT_DS` / `LIT_R`。
- 自动曝光逻辑不变（仍只缩放 `toneMappingExposure = 0.97 × gain`，gain 钳位 [0.3, 5.0]）。因数据集预设整体变柔变暗，控制器自动把 gain 收敛到 ~2.03（exp 1.97）；轨迹见 G6.3。色调映射默认仍为 Neutral（见 G6.4 对照，当前预设下仍最优）。

### 3) v/t：增益钳位放宽 + 输出域指数软肩（`patchUnlitGain` / `applyVTGain` / `AE_V`）
- 先说明实测方向：frame 1020 真帧本身很亮（`color.jpg` 均值 luma709 137.53、median 159.56、p95 254.0、**luma≥250 占 11.08%**、any≥254 10.39%，即窗户+过曝墙/屏幕本来就白掉 11%）。v 无光照顶点色在 Neutral + gain 1.0 下只有 76.8% 均值；g5 的钳位上限 1.25 使其停在 **94.3% 且 10.8% 像素 ≥250**（lead 说的“floor 0.8”实际是撞到 **上限 1.25**，不是下限）。单纯再加大线性增益只会让裁切更严重（g=1.33 时 mean 98.9% 但 ≥250 达 14.9%）。
- 新方案（满足 lead 的 v≈98–102%、<2% 裁切）：
  1. `AE_V` 钳位放宽为 **[0.65, 1.6]**（`?vmin= ?vmax=`；本帧向上用到 1.3583）。分步钳位 [0.88, 1.15]，弹性初值 0.80 并继续在线自适应。
  2. 在 `patchUnlitGain` 的片元注入里（tone mapping + colorspace 之后，紧跟 `#include <dithering_fragment>` 之前）：
     ```
     c = gl_FragColor.rgb * uVTGain;
     if (uVTShoulder > 0.5) {
       k = 0.80; m = 0.955;                 // sRGB 0..1；?vtknee= / ?vtmax= 可调
       over = max(c - k, 0);
       c = min(c, k) + (m - k) * (1 - exp(-over / (m - k)));
     }
     gl_FragColor.rgb = c;
     ```
     膝点处函数值与一阶导数都连续（C1）：knee 以下严格线性乘 gain 提亮中间调；knee 以上指数滚降，渐近上限 m=0.955 → 最大 243.5/255，**任何像素都不可能到 250**，同时保留高光层次（不是硬截断）。`?autov=0` 时 gain=1、shoulder 关闭 → v/t 与旧版逐位一致；`?vtknee= ?vtmax=` 可调（若想更接近真帧的纯白窗，可设 `vtmax=0.975`）。
  3. 同一套 uniform 作用于 `matPhoto`（v 主网格、t 的 under-mesh/无贴图回退）与 t 的平面贴图材质；c 模式 ShaderMaterial 不受影响。
  4. 仿真（对 `?autov=0` 的 v 基底图做离线变换，k=0.80/m=0.955）：g*=1.414 时 mean/ref=1.000、p95 240.9、p99 241.9、median 155.7、std 86.8（真帧 86.8）、≥250=0.00%。网页闭环实测 g=1.3583、mean 98.3%（l709）/99.1%（l601）/100.3%（mean RGB）、median 156.3、p95 239.2、p99 241.0、**≥250 = 0.00%**、any≥254=0.00%、std 85.71、纯黑 0.03%。

### 4) 诊断增强
- `relight-dbg` 新增 `dataset`, `aoStrength`（惰性值）, `nsmooth:{iters,lambda,nV,nT}`；`brdf` 仍含 `gloss/floorAreaRaw/...`。`relight-ae`、`window.__light.state()`、`#lightdiag` 同 g5。

## G6.2 最终结果（1280×960，`?ui=0`；真帧 `live/color.jpg` f1020）

真帧参考：mean RGB [143.06,135.92,137.29]（138.76），l601 138.21，l709 **137.53**，median 159.56，p05 7.90，p95 **254.0**，p99 254.15，luma≥250 **11.08%**，≥245 14.27%，any≥254 10.39%，纯黑(max<6) **0.115%**，std **86.82**。

| 截图 | 网格/代码 | l601 (占真帧) | l709 (占真帧) | mean RGB 比 | median | p95 | p99 | luma≥250 | any≥254 | 纯黑<6 | std |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `light6_before_r.png` | 1.50M，旧代码（g5） | 137.61 (99.6%) | 136.21 (**99.0%**) | 100.8% | 140.0 | 235.93 | 239.86 | 0.019% | 0.01% | 0.008% | 71.2 |
| `light6_before_v.png` = `_t` | 1.50M，旧代码 | 131.30 (95.0%) | 129.64 (**94.3%**) | 96.6% | 137.7 | 255.0 | 255.0 | **10.77%** | 16.20% | 0.334% | 86.9 |
| **`light6_after_r.png`** | **836,780 顶点，g6 新代码** | 137.55 (**99.5%**) | 136.08 (**98.9%**) | **100.4%** | 146.95 | **236.98** | 241.41 | **0.003%** | **0.00%** | **0.00%** | **74.5** |
| **`light6_after_v.png`** | 836,780 顶点，g6 新代码 | 137.07 (**99.1%**) | 135.22 (**98.3%**) | **100.3%** | 156.33 | **239.21** | 241.00 | **0.00%** | **0.00%** | 0.031% | **85.7** |
| **`light6_after_t.png`** | 同上（无 texplanes→under-mesh 回退，与 v 逐像素相同 hash `681652cb`） | 137.07 (99.1%) | 135.22 (98.3%) | 100.3% | 156.33 | 239.21 | 241.00 | 0.00% | 0.00% | 0.031% | 85.7 |
| `light6_after_c.png`（对照） | 836,780 顶点，c 透传 | 138.47 (100.2%) | 137.76 (100.2%) | 100.2% | 159.76 | 254.0 | 254.07 | 10.91% | 9.99% | 0.099% | 86.5 |

- r：全幅亮度 **99.5% (l601) / 98.9% (l709) / 100.4% (RGB)**，均在 ±3% 内；高光裁切 0.003%（约 37 px / 123 万，基本为 0），纯黑 0.00%，median 147（真帧 160），std 74.5（真帧 86.8；旧代码/旧网格 71.2，同网格旧光参 69.7，离线软件渲染 69.6）——比真帧略柔但高于离线参考，不发灰洗白（白墙/桌面/蓝屏层次都在）。
- v/t：**98.3% (l709) / 99.1% (l601) / 100.3% (RGB)**；**≥250 = 0.00%、any≥254 = 0.00%**（旧 10.77% / 16.20%）；p95 239.2、p99 241.0（上限 243.5）、median 156.3（真帧 159.6）、std 85.7（真帧 86.8）。分布与真帧几乎一致，只是把真帧被裁白的 11% 窗户/过曝区压到 236–243 的柔和亮白。
- c 透传：100.2%，直方图与真帧一致（≥250 10.91% vs 真帧 11.08%），未受 g6 影响。
- 日志审计：`light6_after_{r,v,t,c}.log` 中 `Shader Error / Uncaught / TypeError / ReferenceError / SyntaxError / RangeError / ERROR:CONSOLE / GL_INVALID / WebGL: INVALID` 均为 **0**，除 Chrome 自带 `GPU stall due to ReadPixels` 外无其它 `INFO:CONSOLE` 行（`debugConsole=0`）。`?dbg=1` 运行（`light5_g6_r_ns6.log`、`light5_g6_v_sh.log`）仅有我们自己的 `relight-dbg/relight-ae` 调试 INFO 行，同样 0 错误。

## G6.3 自动曝光/自动增益收敛轨迹（当前 836k 网格，g6 默认参数）

- r（`light5_g6_r_ns6.log`，Neutral、LIT_DS，约 700 ms 一步）：t=2942 ms 基准 exp 0.97 时 out 94.51 vs real 137.14（ratio 1.4512）→ gain 1.35 (exp 1.3095) → 1.7245 (1.6728, out 111.9) → 1.9009 (1.8439, out 126.47) → 1.9897 (1.93, out 132.26) → 2.0329 (1.9719, out 134.92, ratio 1.0165) → 同 gain 再测 out 136.17（ratio 1.0072，落入 ±1% dead-band）→ 停，nR=5，无振荡。最终 1280×960 截图 98.9%/99.5%。
- v（`light5_g6_v_sh.log`，带肩部）：gain 1.15 → 1.2695 → 1.32790 → 1.3583，t=1802→4611 ms：out 105.01 → 119.10 → 128.92 → 133.21 → 135.30（ratio 1.0136，±1.5% dead-band 内）→ 停，nV=4。elastic 0.80→0.856→0.826→0.772 在线自适应。最终 1280×960：98.3%/99.1%。
- 保护逻辑沿用 g5（无网格/无参考/outMean≤0.5/cov<2% 不调整；到 clamp 记 `lim=true` 稳定；`aeWatchKey` 收敛后 idle；切模式恢复其余模式 base exposure）。

## G6.4 同一 836k 网格上的对照 / 消融（1280×960，全部 r 模式自动曝光 ~99%）

| 配置（URL 参数或默认） | l709 比 | mean RGB 比 | p95 | median | std | 备注 |
|---|---:|---:|---:|---:|---:|---|
| **g6 默认（LIT_DS + ns6，Neutral）** | **98.9%** | 100.4% | 236.98 | 146.95 | **74.51** | `light6_after_r.png` |
| 旧光参 + ns0（`?aos=.65&dir=4.8&hemi=.27&amb=.05&env=.62&nocs=0&sunel=54&nsmooth=0`） | 98.9% | 100.5% | 231.29 | — | 69.87 | 新网格上旧观感：更平、更灰（`light5_g6_r_oldlight.png`） |
| 新光参 + `nsmooth=0` | 98.9% | 100.4% | 237.05 | — | 74.56 | 新网格较干净，6 轮平滑的全局统计差 <0.05 |
| 新光参 + `nsmooth=3` | 99.0% | 100.4% | 237.05 | — | 74.54 | — |
| 新光参 + `nsmooth=10` | 99.0% | 100.4% | 236.98 | 146.96 | 74.48 | 平滑 3/6/10 视觉几乎一致，默认取 6 兼顾更噪网格（1.5M 那种） |
| 新光参 + `nocs=0`（开启自投影） | 99.1% | 100.8% | 235.28 | 146.29 | 76.29 | 上台面下阴影更深、对比略高；默认仍 `nocs=1` 更宽容，可一键启用 |
| 更多方向光/更少环境（`?hemi=.75&dir=2.3&amb=.16&env=.85&aos=.38`） | 98.8% | 100.1% | 237.47 | 145.92 | 73.32 | std 反降，保留 LIT_DS 原值 |
| 更强方向光（`?hemi=.65&dir=2.8&amb=.12&env=.75&aos=.35`） | 98.7% | 99.8% | 238.11 | 144.94 | 72.51 | std 更低；Neutral 把新增高光再次压缩 |
| `?tm=aces` | 99.0% | 99.7% | 224.78 | 154.73 | 69.43 | 更平更灰，不采用 |
| `?tm=linear` | 99.2% | 100.1% | 247.62 | 139.11 | 64.87 | ≥250 = 4.32%、any≥254=6.24%，有裁切且 std 更低 |
| `?tm=none` | 81.5% | 82.3% | 205.62 | 114.0 | 54.8 | NoToneMapping 下整体收暗，均值也拉不回来，不用 |

**斑点/高频噪声代理指标**（均缩到 640×480 后计算；`hf_std` = luma − Gaussian(σ=2) 的标准差，`lap_abs` = 轻度平滑后 Laplacian 绝对值均值，`grad` = Sobel 梯度幅值均值；脚本结果存 `Relight/out/light6_sharpness_metrics.json`）：

| 图像 | hf_std | lap_abs | grad | l709 | std | ≥250 |
|---|---:|---:|---:|---:|---:|---:|
| 真帧 `live/color.jpg` | 9.63 | 3.26 | 45.51 | 137.5 | 86.8 | 11.08% |
| 离线软件渲染 `recon_test/mv10raw_f1020.png` | 10.09 | 2.18 | 32.73 | 121.0 | 69.6 | 1.31% |
| `light6_before_r.png`（1.5M 网格，旧代码） | **14.66** | **6.73** | **82.60** | 136.2 | 70.8 | 0.01% |
| `light5_g6_r_oldlight.png`（836k 网格，旧光参+ns0） | 8.23 | 3.28 | 47.07 | 136.0 | 69.7 | 0.01% |
| `light6_after_r.png`（836k 网格，g6 默认） | **8.20** | **3.08** | **44.92** | 136.1 | 74.4 | 0.00% |
| `light5_g6_r_nocs0.png`（g6 + nocs=0） | 8.37 | 3.10 | 44.73 | 136.2 | 76.2 | 0.03% |
| `light6_before_v.png`（1.5M 网格旧） | 16.49 | 7.33 | 90.60 | 129.6 | 86.5 | 10.54% |
| `light6_after_v.png`（836k 网格 g6 肩部） | **9.40** | **3.42** | **49.70** | 135.2 | 85.6 | 0.00% |

解读：1.5M 网格旧 r 的高频能量是真帧的 1.5×（lap 6.73 vs 3.26、grad 82.6 vs 45.5），视觉上就是“crumbly/斑点/黑坑”；换成 836k 网格后旧光参已降到 lap 3.28/grad 47.1（说明很大一部分是那份 1.5M 网格自身几何/颜色噪声），g6 的法线平滑 + 柔光预设再降到 3.08/44.9，并把 std 从 69.7 提到 74.4（更接近真帧 86.8、高于离线渲染 69.6），同时保持 mean ~99–100%。v 的高频也降到 lap 3.42/grad 49.7，几乎正好等于真帧（3.26/45.5）。对照图：`light6_compare_r.jpg`（真帧 | 离线渲染 | 1.5M 旧 r | 836k g6 r）。

## G6.5 产物与复测
- 新增/更新截图：`Relight/out/light6_after_{r,v,t}.png`（交付），`light6_before_{r,v,t}.png`（1.5M 网格旧代码基线），`light6_compare_r.jpg`，`light6_v_base0.png`（v 增益 1.0 基底，用于肩部仿真），`light5_g6_r_ns6.png`、`light5_g6_r_B/C.png`、`light5_g6_r_ns0/ns3/ns10.png`、`light5_g6_r_nocs0.png`、`light5_g6_r_oldlight.png`、`light5_g6_r_tm_{aces,linear,none}.png`、`light5_g6_crops.jpg`（8 宫格局部对照）。
- 指标：`Relight/out/light6_metrics.json`（before/after 全量统计）、`Relight/out/light6_sharpness_metrics.json`；对应 Chrome stderr 日志 `Relight/out/light5_g6_*.log` / `light6_*.log`。
- 复测：`& $py Relight\out\light5_capture.py shot light6_after_r "mode=r&ui=0"`（`shot` 现在保留 `light6_` 前缀）；`& $py Relight\out\light5_capture.py measure light6_after_r.png light6_after_v.png light6_after_t.png`。
- 换网格后无需任何参数：`isDatasetScene()`（meta.offline / dataset_frame / source）自动启用 nsmooth 6 + LIT_DS + c-mode 不受影响；若下一版 recon 网格再次变噪，可先试 `?nsmooth=10` 或 `?nocs=0`；若觉得太柔，`?dir=2.3&hemi=0.75&amb=0.16&env=0.85&aos=0.38` 或 `?tm=aces` 可调回更硬对比；v/t 想保留更接近纯白窗可 `?vtmax=0.975&vtknee=0.83`（会重新出现少量 ≥250）。`?autov=0` 完全回到旧 v/t 输出（无肩部、gain=1）；`?autor=0` / `?exp=` 仍为 r 手动曝光。


---

# G7-Light 追加（续作 2）— 全内参主点偏移（cx,cy）对齐 + UV 图集（atlas）支持（预备）

时间：2026-12-19 17:59–18:15。只改 `Relight/live_viewer.html`（`Relight/live/*` 未动；当前 live 仍是 836,780 顶点 / 1,558,432 面离线网格，`dataset_frame=1020`，无 atlas）。测试脚本/截图在 `Relight/out/light7_*`。`light5_capture.py` 的截图名前缀已支持 `light7_`。

## G7.1 主点偏移（principal-point）修复 — `applyCameraView()`

**问题**：three 的 `PerspectiveCamera` 是中心对称视锥（主点在视口中心），而 TUM fr1 内参 `K=[fx 517.3, fy 516.5, cx 318.6, cy 255.3, W 640, H 480]` 的 `cy` 比中心 240 低 15.3 px（`cx` 比 320 低 1.4 px），导致 r/v/t 画面相对真帧整体上移 ~14 px。

**实现**：沿用现有坐标约定（位置 `P[0..2][3]`；相机姿态把 OpenCV 的 Y/Z 列取反，即 three 相机空间 `(Xc,Yc,Zc)=(x,−y,−z)`、`clip.w = z`）。对称 `updateProjectionMatrix()` 之后直接写投影矩阵元素并同步逆矩阵：
```js
const E = camera.projectionMatrix.elements;
if (!extendFit) E[0] = 2 * fx / W;     // 精确水平像素焦距（contain / c；extend 保持纵向 FOV 等比缩放）
E[5] = 2 * fy / H;                     // 精确垂直像素焦距（= 2 atan((H/2)/fy) 的对称结果）
E[8] = 1 - 2 * cx / W;                 // three 矩阵符号约定：光轴 (0,0,−z) 的 ndc_x = −E[8] = 2cx/W − 1 → u = cx
E[9] = 2 * cy / H - 1;                 // 光轴 ndc_y = −E[9] = 1 − 2cy/H → v = cy
camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
```
> **注意符号**：因为 three 相机看向 −Z 且 Y 取反，`makePerspective` 里 `te[8]=(right+left)/(right−left)`、`te[9]=(top+bottom)/(top−bottom)` 乘的是 `Zc=−z`，所以主点偏移应为 `E[8] = 1 − 2cx/W`、`E[9] = 2cy/H − 1`（与 lead 消息示例里的 `2cx/W−1`、`1−2cy/H` 恰好反号；若照示例写会把画面再上移 30 px）。数值验证（直接套用该矩阵）：对 (0,0,1)、(0.3,−0.2,1.2)、(−0.4,0.35,0.8)、(0.1,0.25,2.0) 四点，viewer 投影像素与 `fx*x/z+cx, fy*y/z+cy` **逐位一致**（如光轴点 → (318.60, 255.30)）。TUM 下 `E[8]=+0.004375, E[9]=+0.06375`，画面整体下移 15.3 px、左移 1.4 px。c 模式同样应用（相机与真实帧严格同 K，屏幕空间采样逻辑不变）；`?fit=extend` 时只偏移主点、`E[0]` 仍随画布宽高比缩放（不拉伸）；`?fit=contain` / c 全画布下 `E[0]=2fx/W` 精确。若 `intr[2]/[3]` 缺失回退到 W/2、H/2；`intr` 宽高比与 `color.jpg` 不符而按真帧重缩放时，`cx,cy` 与 `fx,fy` 同乘比例 k。

**对齐验证**（`Relight/out/light7_align.py`：截图缩到 640×480 与 `live/color.jpg` 比较；`score(dx,dy)=corr(B[y,x], A[y+dy,x+dx])`，即渲染 A 相对真帧 B 的位移；结果存档 `light7_align.txt`）：

| 截图 | phaseCorrelate (dx, dy) | 模糊 luma 最佳位移；corr@0 → 最佳 | 梯度幅值最佳位移；corr@0 → 最佳 |
|---|---|---|---|
| `light7_before_v.png`（修复前） | (+1.91, **−12.96**) px | (−2, **−14**)；0.8765 → 0.9689 (+0.092) | (−1, **−13**)；0.4889 → 0.7407 (+0.252) |
| `light7_before_r.png`（修复前） | (+0.33, **−13.51**) px | (−1, **−14**)；0.8845 → 0.9669 (+0.082) | (0, **−13**)；0.4953 → 0.7218 (+0.227) |
| **`light7_after_v.png`**（修复后） | (+0.03, **+2.00**) px | (−3, **+1**)；**0.9695** → 0.9721 (+0.0027) | (−2, **+2**)；**0.7208** → 0.7414 (+0.0205) |
| **`light7_after_t.png`**（=v，修复后） | (+0.03, +2.00) px | (−3, +1)；0.9695 → 0.9721 | (−2, +2)；0.7208 → 0.7414 |
| **`light7_after_r.png`**（修复后） | (−0.73, **+2.08**) px | (−3, **+1**)；**0.9682** → 0.9702 (+0.0021) | (−1, **+2**)；**0.7023** → 0.7219 (+0.0196) |
| `light7_after_c.png`（对照） | — | 透传统计不变：100.2%，≥250 10.91% | — |

- 纵向平移从 **−13~−14 px → +1~+2 px**（一次到位，15.3 px 主点差被准确补偿；残余 1–2 px 属相位相关整像素/残差）；phaseCorrelate 的 dy 从 −12.96 → +2.00 px。
- 模糊 luma 相关系数在 **零位移** 下从 0.8765 升到 **0.9695**（几乎等于最优位移的 0.9721，提升空间仅 +0.0027）；梯度相关在零位移下从 0.4889 升到 **0.7208**（0.7414 最优）。
- 残余水平 −3 px（梯度 −2 px）主要不是主点（cx 只偏 −1.4 px，且修复前就已偏 −2 px），属网格/位姿/深度残差；纵向主点误差已消除。

## G7.2 当前 live 回归（无 atlas，`?ui=0`，1280×960，836,780 顶点网格，f1020）

| 截图 | l709 比真帧 | l601 比 | mean RGB 比 | median | p95 | p99 | ≥250 | any≥254 | 纯黑<6 | std |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `light7_before_r.png`（g6，仅主点修复前） | 98.9% | 99.5% | 100.4% | 146.9 | 237.0 | 241.4 | 0.000% | 0.000% | 0.000% | 74.5 |
| `light7_before_v.png` = `_t` | 98.3% | 99.1% | 100.3% | 156.3 | 239.2 | 241.0 | 0.000% | 0.000% | 0.031% | 85.7 |
| **`light7_after_r.png`**（g7 主点修复后） | **99.1%** | 99.6% | 100.5% | 146.8 | 237.1 | 243.9 | 0.04% | 0.000% | 0.000% | 73.7 |
| **`light7_after_v.png`** | **98.7%** | 99.4% | 100.6% | 155.7 | 238.5 | 240.8 | 0.000% | 0.000% | 0.04% | 83.6 |
| **`light7_after_t.png`**（无 atlas→顶点色回退，与 v 像素相同） | **98.7%** | 99.4% | 100.6% | 155.7 | 238.5 | 240.8 | 0.000% | 0.000% | 0.04% | 83.6 |
| `light7_after_c.png` | 100.2% | 100.2% | 100.2% | 159.8 | 254.0 | 254.1 | 10.91% | 9.99% | 0.10% | 86.5 |

- `?dbg=1`（`light7_dbg_r.log`、`light7_dbg_v.log`）：r `mat=photoLit, atlas=null, hasUV=false, castShadow=false, nsmooth=6`；v `mat=photoBasic, atlas=null, hasUV=false` —— 无 atlas 时完全走 g6 原路径。
- 日志审计：`light7_after_{r,v,t,c}.log` 页面 JS/Shader/WebGL 错误 = **0**。均值比仍全部在 ±3% 内（r 99.1%、v/t 98.7%、RGB 100.5–100.6%）；r 的 ≥250 从 0.003% 变为 0.04%（约 500 px，画面下移 15 px 后取景略有变化，自动曝光均值不变，裁切仍远小于 1%）；v/t 仍 0.00%。

## G7.3 UV 图集（atlas）支持（按 lead 规格实现，当前 live 无 atlas、未触发）

**加载（`poll()` + `loadAtlas()`，`atlasStampOf()`）**
- `meta.atlas` 存在且含 `file` 时：由 `atlasStampOf(m)` 生成图集戳：`file | w | h | uv文件(默认 'uv.bin'，可用 atlas.uv 覆盖) | time(atlas.time → atlas.mtime → meta.time) | flip(默认 f1)`。`poll()` 每 250 ms 检查，戳变化且不在加载中 → `await loadAtlas(m, key)`（在 mesh 读取之前调用，使首个 `buildPhotoGeometry` 即带 uv；若图集晚于网格到达或更换，`loadAtlas()` 自己 `applyAtlasToLiveData(); rebuild()`）。
- `loadAtlas`：`fetch('live/' + uvFile + '?t=…', {cache:'no-store'})`（检查 `resp.ok` 与 byteLength 为 4 的倍数且非 0）→ `liveData.uv = Float32Array` 拷贝（长度须等于 `nV*2`，否则视为无 uv）；`new Image()` 解码 `live/<file>` → `THREE.Texture`：`colorSpace = SRGBColorSpace`、`flipY = !(meta.atlas_flipY === false || atlas.flipY === false)`（默认 **true**，与 GL 约定 UV + three 默认一致）、`wrapS/T = ClampToEdgeWrapping`、`magFilter = LinearFilter`；**POT 纹理**（宽高均为 2 的幂）→ `generateMipmaps=true` + `minFilter=LinearMipmapLinearFilter`，**NPOT** → `generateMipmaps=false` + `minFilter=LinearFilter`；`anisotropy=4`。加载期间若 meta 又变（`key !== atlasStampOf(liveMeta)`）则丢弃过期结果。`meta.atlas` 被移除 → `clearAtlas()` 并 rebuild 回退。
- 缓存/诊断：`atlasTex`、`atlasInfo={key,file,uvFile,w,h,flipY,uvCount,mip}`；`?dbg=1` 打印 `relight-atlas {ok:true,…,flipY,uvCount,mip}`（失败打印 `ok:false,err` 并保留旧图集/回退）；`relight-dbg` 新增 `mat`（`atlasLit / atlasUnlit / photoLit / photoBasic / screenPhoto / multi / other`）、`atlas`、`hasUV`。`aeWatchKey` 加入图集状态（`A<key>` / `-`），图集加载/更换后自动曝光/增益会重新测量收敛。

**几何/材质（`buildPhotoGeometry`、`rebuild`、`patchUnlitGain`、`patchAO`）**
- `buildPhotoGeometry(d, forLit)`：若 `d.uv && d.uv.length===d.nV*2` 则 `g.setAttribute('uv', BufferAttribute(d.uv, 2))`；顶点色属性照旧保留（v 用）。
- **r + atlas**：`matPhotoAtlasLit = new THREE.MeshStandardMaterial({ map: atlasTex, vertexColors:false, roughness:0.92, metalness:0, side:DoubleSide })`。沿用同一套 `patchAO(mat, perVertexBRDF=false)`（vAO 只乘间接光，逐顶点 aRough/aMetal 不参与，用材质自身 rough .92/metal 0）、`LIT_DS` 数据集光照预设（hemi .95 / dir 1.60 / amb .22 / env 1.00 / AO .40 / 无自阴影 / nsmooth 6）、Neutral tone mapping 与自动曝光（校准到真帧均值）。
- **t + atlas**：`matPhotoAtlasUnlit = new THREE.MeshBasicMaterial({ map: atlasTex, vertexColors:false, side:DoubleSide, toneMapped:false })`，经 `patchUnlitGain()` 注入与 v 相同的 `uVTGain` 输出增益 + 软肩（`vtShoulderUniform` 在 autov 开启时为 1；`AE_V` 在 t 模式照常闭环校准到真帧均值，钳位 [0.65,1.6]）。这样 t 是真正的照片贴图无光照模式，独立于 v 的顶点色。
- **v**：不变（`matPhoto`，顶点色 + Neutral + 输出增益/软肩；几何虽带 uv 属性但材质不用）。
- **c**：不变（`screenPhotoMat` 屏幕空间采样；几何带 uv 不影响）。
- **优先级/回退**：t 模式 `atlasReady() → atlas 贴图`，否则沿用原逻辑（有 `texplanes` → 平面照片贴图 + under-mesh；无 → `matPhoto` 顶点色）。r 模式 `atlasReady() → matPhotoAtlasLit`，否则 `matPhotoLit`（原逐顶点色 + aRough/aMetal）。`atlasReady() = atlasTex && liveData.uv && liveData.uv.length===liveData.nV*2`；**无 `meta.atlas`、uv 缺失/长度不符、图集加载失败 → 与 g6 行为完全一致**（已回归验证）。t 的 atlas 分支会隐藏旧 `underMesh`，避免残留。

## G7.4 合成图集场景实测（不碰 `live/`）

在 `Relight/out/light7_atlas_test/` 搭了一个完全独立的小场景（静态服务同源 `/out/light7_atlas_test/viewer.html`，`node_modules` 为指向 `Relight/node_modules` 的 junction）：4 顶点 / 2 三角面片（z=2 m，identity pose，intr 640×480），**顶点色故意设为纯绿**；`uv.bin` 按 GL 约定（v up，左上=(0,1)，右下=(1,0)）；`atlas.png` 256×256（POT）四象限：**左上红+白圈黑点+“TL”、右上绿、左下蓝、右下黄+“BR”**；`meta.atlas={file:"atlas.png", w:256, h:256, time:…}`、`offline:true, dataset_frame:0`。

| 测试截图 | 期望 | 实测 |
|---|---|---|
| `light7_atlas_test_t.png` (`?mode=t&ui=0&dbg=1`) | t 用 atlas 无光照贴图 | `relight-atlas {"ok":true,…,"flipY":true,"uvCount":4,"mip":true}`；`relight-dbg mat=atlasUnlit, hasUV=true`；四象限红/绿/蓝/黄**方向正确**（“TL”左上正立、“BR”右下正立），meanRGB [81.14,103.68,65.38]，≥250=0% |
| `light7_atlas_test_r.png` (`?mode=r&ui=0`) | r 用 atlas 作 albedo 的 Standard 材质 + LIT_DS 柔光 | `mat=atlasLit`，同样四象限正立，颜色被柔光漫反射冲淡（meanRGB [102.29,111.55,93.79]，p95 239.3，≥250 1.45%），无错误 |
| `light7_atlas_test_v.png` (`?mode=v&ui=0`) | v 仍只显示顶点色（纯绿面片） | `mat=photoBasic`，画面为纯绿矩形（meanRGB [9.44,129.97,12.39]），证明 v 未使用 atlas |
| `light7_atlas_test_nouv_t.png`（临时移走 `uv.bin`） | uv 缺失回退到顶点色，无 JS 错误 | `relight-atlas {"ok":false,…}`；t 回退纯绿顶点色（与 v 统计一致 [9.44,129.97,12.39]），`bad=0` |

（合成场景只有一个占 ~51% 画面的大面片 + 暗背景，自动曝光在 r/t 中会顶到增益上限，这是测试场景覆盖率造成的，与材质/方向验证无关；真实全幅网格不会如此。）全部测试日志（`light7_atlas_test_{r,v,t,nouv_t}.log`）页面错误 = 0。测试目录 `out/light7_atlas_test/` 可直接留作 uvatlas 真图集到位前的彩排；不需要时可整目录删除（含 node_modules junction）。

## G7.5 等真图集发布后的核对清单（给 lead）
1. 发布 `live/uv.bin`（float32 [nV,2]，与 mesh.bin 顶点顺序一致、GL/three v-up 约定）、`live/atlas.jpg|png`、`meta.json` 加 `atlas:{file,w,h,time?}`；若 uvatlas 的 UV 实际是 v-down / 需要不翻转，再加 `"atlas_flipY": false`（或 `atlas:{flipY:false}`）。`meta.time`/`atlas.time` 更新会触发重新加载；uv.bin 也可用 `atlas.uv` 指定别的文件名。
2. 抓 `&dbg=1` 的 r/t 截图：日志应出现 `relight-atlas {"ok":true,…,"flipY":true,"uvCount":<nV2>,"mip":…}`，`relight-dbg` 中 r 为 `mat:"atlasLit"`、t 为 `mat:"atlasUnlit"`、`hasUV:true`。若 `ok:false` 或 `hasUV:false`：看 `uvCount` 是否等于 meta.nV（uv.bin 顶点数须与 mesh.bin 一致；拆缝后 nV2 变了要同步重导 uv.bin 与 ao.bin）；若图集上下颠倒把 `atlas_flipY` 设为 false。
3. 无 atlas 时的一切行为、参数（`?autor=0`、`?exp=`、`?autov=0`、`?fit=`、`tone mapping`、`?nsmooth=` 等）均与 g6/g7 回归一致；图集到位后 r 仍走自动曝光（含 Neutral + LIT_DS + AO .40 + 无自阴影），t 走无光照贴图 + v/t 自动增益/软肩（输出域增益校准到真帧均值），v 仍是顶点色，c 仍是屏幕空间真帧透传。


---

# G8-Light 追加（续作 3）— 数据集 r 模式「真重光」预设（soft / medium / strong）+ meta.wb 色偏安全网

时间：2026-12-19 18:14–18:26。只改 `Relight/live_viewer.html`（+ `light5_capture.py` 前缀加 `light8_`）。测试床：live atlas **v2**（965,896 顶点，atlas.jpg 8192×4096，atlas.time 1797675140.43，mesh 18:12:13）；抓最终图时 lead 正好在 18:20:28–37 把 live 切到 atlas **v3**（同名文件、atlas.jpg 8,154,715 B、atlas.time **1797675637.07**，wb 未设置——v3 已烘入白平衡），随后重新抓了 `light8_final_{r,v,t,c}.png`（全部在 v3 上一次完成，live 稳定）。

## G8.1 改动（`Relight/live_viewer.html`）

### 1) 数据集 r 模式三档预设 `?rpreset=soft|medium|strong`（默认 `medium` = 推荐）
- `LIT_DS_PRESETS = {soft, medium, strong}` + `LIT_DS_COMMON`，`LIT_DS` 由 `params.get('rpreset')` 选取（未知值回退 medium）；所有既有 URL 覆盖仍然生效且优先级最高：`?dir= ?hemi= ?amb= ?env= ?aos= ?srad= ?smap= ?sbias= ?nbias= ?nocs=0/1 ?sunaz= ?sunel= ?rough= ?matenv= ?wallrough= ?nsmooth=`。room02 的 `LIT_R` 完全未动。
- 新增可调项：
  - `rough`（atlas-lit 材质 `matPhotoAtlasLit.roughness`，soft 0.92 / medium 0.62 / strong 0.60；对应非 atlas 回退的 `wallRough` 同步取同值）→ 让桌面/屏幕在 RoomEnvironment + 主光下出现克制的介质高光（metalness 仍 0，F0=0.04，不塑料）。
  - `matenv`（`envMapIntensity`，同时作用于 `matPhotoAtlasLit` 与 `matPhotoLit`）：soft 1.0 / medium 1.28 / strong 1.25 → 适度 IBL 高光 sheen。
  - `smap`（阴影贴图尺寸，soft 2048 / medium、strong 3072；变化时自动 dispose 阴影贴图并重建）、`sbias`（bias，medium/strong −0.0012）、`nbias`（normalBias，medium/strong 0.015，避免 peter-panning 与 acne）、`srad`（PCF 半径）。这些在 `applyModeLighting()` 中按预设/URL 应用到 `dl.shadow`。
  - `sunaz/sunel` 默认随预设：soft 50/62（旧）、**medium 26/30**、**strong 20/28**——主光从 TUM f1020 画面顶部窗户方向（世界方向约 +x/+z 上方）射入，形成从左后上方来的柔和日光；`updateLighting()` 无窗 quad 的 else 分支自动使用；若 meta 带窗 quad 仍走窗向光。
  - `nocs`：soft=true（无自阴影），**medium/strong=false → 重新开启 `mesh.castShadow`**（用 3072² 贴图 + nbias .015/sbias −.0012 + PCF radius 6 做近场柔和自阴影/接触阴影），`?nocs=1` 可关、`?nocs=0` 可强制开。
- `relight-dbg` 新增 `wb / rpreset / rough / matenv / sun:{az,el}`；`aeWatchKey` 纳入 `wb`、预设名、`dir/hemi/amb/env/rough AO`，改参数后自动重新曝光收敛。

### 2) `meta.wb` 可选色偏校正（默认无 = 恒等）
- `getWB()`：读 `meta.wb=[gR,gG,gB]`（正线性乘子；缺失/非法 → `[1,1,1]`）；`applyWBTint()` 把 `THREE.Color.setRGB(gR,gG,gB)`（线性工作空间）设为 `matPhotoAtlasLit / matPhotoAtlasUnlit / matPhotoLit / matPhoto` 及旧 t 平面贴图材质的 `color` 染色，在 `onModeChange()` 与每次 `rebuild()` 调用；**c 模式 `screenPhotoMat`、窗玻璃、shell、splats 不染色**（真帧透传保持真实）。`?dbg=1` 的 `relight-dbg.wb` 可查。
- 合成图集测试（`out/light7_atlas_test/`，临时写入 `wb:[0.8,1.0,1.2]`，测完已移除）：t meanRGB [81.14,103.68,65.38] → [78.98,103.68,67.78]（R↓ B↑ G不变）；r [102.29,111.55,93.79] → [91.89,103.98,80.74]；v [9.44,129.97,12.39] → [8.42,129.97,23.58]；`relight-dbg.wb=[0.8,1,1.2]`；0 错误（`light8_wbtest_{r,v,t}.png/.log`）。正确白平衡的 atlas v3 无需设置 `meta.wb`（当前 live `wb=null`，实测 v3 已消除粉偏，见下）。

## G8.2 三档预设参数（最终写入代码）

| 参数 | soft（= g6 基线） | **medium（推荐默认）** | strong |
|---|---:|---:|---:|
| hemi | 0.95 | **0.34** | 0.30 |
| dir | 1.60 | **3.40** | 3.80 |
| amb | 0.22 | **0.07** | 0.06 |
| env (IBL) | 1.00 | **0.68** | 0.60 |
| ao (`aos`) | 0.40 | **0.66** | 0.70 |
| sunaz / sunel | 50° / 62° | **26° / 30°** | 20° / 28° |
| 自阴影 `nocs` | true（关） | **false（开 castShadow）** | false（开） |
| shadow map / srad | 2048 / 6 | **3072 / 6** | 3072 / 6 |
| sbias / nbias | −0.0008 / 0.050 | **−0.0012 / 0.015** | −0.0012 / 0.015 |
| roughness（atlas-lit / wallRough） | 0.92 / 1.00 | **0.62 / 0.62** | 0.60 / 0.60 |
| matenv（IBL 高光权重） | 1.00 | **1.28** | 1.25 |
| nsmooth / nslam | 6 / 0.60 | 6 / 0.60 | 6 / 0.60 |

## G8.3 对照组结果（atlas v2，1280×960，`?mode=r&ui=0&rpreset=…`；真帧 f1020：l709 137.53、mean RGB [143.06,135.92,137.29]、p95 254.0、median 159.56、std 86.82）

| 截图（v2） | l709 比 | l601 比 | meanRGB | 比真帧 R/G/B 差 | median | p95 | p99 | ≥250 | any≥254 | 纯黑<6 | std | vs t：mean\|Δluma\| / p95 / 像素>10 / 局部 r/t 比 std |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `light8_r_variants_soft.png`（g6 旧预设） | 98.8% | 99.5% | 148.20,132.24,136.47 | +5.1/−3.7/−0.8 | 143.54 | 238.26 | 245.14 | 0.07% | 0.00% | 0.00% | 78.77 | 8.23 / 23.9 / 31.3% / 0.207 |
| **`light8_r_variants_medium.png`（推荐）** | **99.2%** | **99.6%** | 145.63,133.36,139.22 | +2.6/−2.6/+1.9 | 140.59 | **235.20** | 245.08 | **0.07%** | 0.00% | **0.00%** | 72.83 | **15.80 / 37.0 / 61.0% / 0.493** |
| `light8_r_variants_strong.png` | 98.8% | 99.3% | 145.04,132.90,138.75 | +2.0/−3.0/+1.5 | 139.96 | 235.04 | 245.00 | 0.06% | 0.00% | 0.00% | 72.82 | 15.90 / 38.2 / 61.0% / 0.475 |
| （对照）`light8_before_t.png` = 真帧直出贴图 | 98.4% | 98.9% | 145.05,132.26,137.81 | +2.0/−3.7/+0.5 | 146.33 | 237.37 | 240.21 | 0.00% | 0.00% | 0.02% | 79.07 | — |

- 相对 t 的差异（`light8_distinctness.json`）：soft 时 mean|luma−t| 仅 8.23、局部 r/t 亮度比 std 0.207、31% 像素差 >10 → 难怪 reviewer 说 r≈t；**medium 提升到 15.80 / 0.493 / 61%**，strong 15.90 / 0.475 / 61%——r 现在是明显被重打光的一版（方向性日光渐变、物体下方/桌沿/墙角的柔和遮蔽、桌面与屏面的克制高光），同时保持照片级纹理不过曝、不发灰。
- 也试过更激进的候选（`light8_r_testA.png`：dir 4.2/hemi .25/amb .05/env .55/ao .72/rough .55/sunel 30 → 均值仅 96.2% 掉出 97–102%，less ambient 下 Neutral 高光压缩让曝光追不回；`light8_r_testB.png` 即 strong 的候选；`light8_r_testC.png` 即较温和候选）——最终 medium 取 testB/C 与 M1 之间的折中（`light8_r_M1.png` 与 medium 参数一致）。
- 三档均满足：r 亮度 97–102%、p95 ≤245、≥250 <0.1%、纯黑 0、页面错误 0（`light8_r_variants_{soft,medium,strong}.log` bad=0）。

## G8.4 最终复测（live 已切到 atlas v3：atlas.time 1797675637.07、atlas.jpg 8,154,715 B、965,896 顶点、wb=null）

`light8_final_r.png` 用默认设置（= `?rpreset=medium`，无任何 URL 光照覆盖），`?ui=0`，1280×960；`relight-atlas {"ok":true,…,"uvCount":965896,"mip":true}`、`relight-dbg {mat:"atlasLit", castShadow:true, dir:3.4, hemi:0.34, amb:0.07, envI:0.68, aoStrength:0.66, rough:0.62, matenv:1.28, sun:{az:26,el:30}, nsmooth:6}`。

| 截图（v3） | l709 比 | l601 比 | mean RGB 比 | meanRGB | 比真帧 R/G/B 差 | median | p95 | p99 | ≥250 | any≥254 | 纯黑<6 | std |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`light8_final_r.png`**（默认 medium） | **99.2%** | 99.2% | 99.1% | 141.35,135.03,136.31 | −1.7/−0.9/−1.0 | 141.42 | **235.57** | 245.72 | **0.01%** | 0.00% | **0.00%** | 71.29 |
| **`light8_final_v.png`**（v 未受影响：顶点色） | 99.0% | 99.1% | 99.2% | 143.10,134.07,135.95 | +0.0/−1.9/−1.3 | 150.85 | 234.86 | 235.93 | 0.00% | 0.00% | 0.26% | 80.12 |
| **`light8_final_t.png`**（t：atlas 无光照贴图 + 增益/软肩） | 98.3% | 98.2% | 98.2% | 140.33,133.63,134.94 | −2.7/−2.3/−2.4 | 143.69 | 230.86 | 232.00 | 0.00% | 0.00% | 0.00% | 70.23 |
| `light8_final_c.png`（c 透传对照） | 100.2% | 100.2% | 100.2% | 143.26,136.15,137.49 | +0.2/+0.2/+0.2 | 159.76 | 254.00 | 254.07 | 10.91% | 9.99% | 0.10% | 86.55 |

- **v3 白平衡已烘入 atlas**：r 的 R/G/B 与真帧差从 v2 的 +5.1/−3.7/−0.8 降到 **−1.7/−0.9/−1.0**；t 从 +2.0/−3.7/+0.5 降到 −2.7/−2.3/−2.4；粉偏消失（不需要 `meta.wb`）。v 顶点色本就随 v3 网格重导而改善（R 148.5→143.1，+0.0）。
- **r 在 v3 上仍明显区别于 t**：`light8_distinctness.json` 中 `v3_final_r_vs_t`：mean|luma 差| **14.91**（p95 31.3），**63.6%** 像素 luma 差 >10，局部 r/t 亮度比 std **0.348**（视觉上：左下桌面/桌沿/墙角柔和渐暗、上方搁板下方接触阴影更实、桌面与蓝屏有温和 IBL/主光高光；t 为平光原贴图）。
- 一致性：r 99.2%/99.2%/99.1%、v 99.0%/99.1%/99.2%、t 98.3%/98.2%/98.2% 均在 97–102%；r p95 235.6 ≤245、≥250 0.01% <0.1%、纯黑 0；v/t/c 不受 r 预设影响（v/t 仍走原 `AE_V` + 输出增益/软肩；c 100.2% 与真帧直方图一致）。所有 `light8_*.log` 页面 JS/Shader/WebGL 错误 = **0**；`light8_final_c.log` 等同样 bad=0。
- 说明：`light8_r_variants_*` 在 v2 上测的三档对照用于“同一底图、不同光照预设”的公平比较；`light8_final_*` 是 v3 上线后的最终实测。v3 的 r-vs-t 差异（14.91/0.348）比 v2 的 medium（15.80/0.493）略小但仍远大于 soft 旧预设（8.23/0.207），因为 v3 贴图本身更干净、高光/白平衡更统一。

## G8.5 产物与用法
- 交付：`Relight/out/light8_final_{r,v,t}.png`（另含 `light8_final_c.png` 对照）、`light8_r_variants_{soft,medium,strong}.png`（v2 同底图三档）、`light8_before_{r,v,t}.png`（v2 上旧 g6 预设基线）、`light8_metrics.json`、`light8_distinctness.json`、`light8_wbtest_{r,v,t}.png`（meta.wb 合成测试）及对应 `.log`。
- URL：默认即推荐 medium（无需参数）；`?rpreset=soft` 回到 g6 极柔观感；`?rpreset=strong` 更硬朗；任意微调：`?dir=3.2&hemi=0.4&amb=0.08&env=0.72&aos=0.62&rough=0.66&matenv=1.3&sunel=34&smap=3072&nbias=0.015&sbias=-0.0012&nocs=0`；关自阴影 `?nocs=1`；纯漫反射 `?rough=1&matenv=1`。色偏安全网：`meta.wb`（如 `[0.965,1.027,1.0]` 之类线性乘子；uvatlas 已烘白平衡则不要设）。


---

# G9-Light 追加（续作 4）— 3D Gaussian Splatting（3DGS）显示通路 + 每模式显示分级

时间：2026-12-19 18:49–19:05。只改 `Relight/live_viewer.html`（+ `light5_capture.py` 截图名前缀支持 `gsview_`）。当前 live（965,896 顶点 / 1,558,432 面，atlas v3 `atlas.time=1797676225.81`，`live/color.jpg` 仍为 TUM f1020 sha `2f37018c`）**尚无 `splat` 键**——按要求未改 `live/*`，所有 GS 截图用页面 URL 调试覆盖 `?splat=http://127.0.0.1:8792/render` 实测；`meta.splat` 正式通路在 `out/light7_atlas_test/`（合成测试目录的副本 live/meta.json）里验证通过。splat 服务 `http://127.0.0.1:8792/` 当时 `/health = {"ok":true,"gaussians":1353216,"renders":…}`，warm 26–150 ms，模型未改动。

## G9.1 实现（`Relight/live_viewer.html`，g9 代码块位于 `poll()` 与 `onModeChange()` 调用之间）

**激活/开关**
- `splatSpec()`：`?gs=0` → 永远 null（强制旧 three.js 路径，A/B 用）；否则若 URL 有 `?splat=<url>` → 调试覆盖（`splat=0|off` 等同关闭）；否则读 `liveMeta.splat`（`{url, w:640, h:480, time, [bg:0.5]}`）；spec stamp `url|w|h|time|bg` 变化即视为新模型（重置失败标志、丢弃旧图、重新请求）。
- `gsActive()`：`mode !== 'c'` 且存在 spec 且 `gs.failedKey !== spec.key`；**c 模式永远保持真帧透传（three.js 路径）不变**。`?gsgrade=0` 可关闭 r/v 分级（r/v/t 全为原生 GS 图）。

**2D Canvas overlay**
- `#gscanvas`：`position:fixed; left/top:0; width:100vw; height:100vh; z-index:4; background:#0d0f13`（在 WebGL canvas 之上、UI `#status/#cam/#tip` z=5 与 `#modebar` z=6 之下；`ui=0` 时 UI 隐藏）；backing store = `innerWidth×innerHeight`（渲染器 pixelRatio 固定 1）；resize 事件 → `gsResize()` 重设尺寸并重绘缓存图（也重新请求）。
- GS 激活时：`renderer.domElement.style.display='none'`、gsCanvas 显示；`renderNow()` 在 `applyCameraView()` 之后 `if (gsActive()) { gsPump(); return; }` → **跳过 three.js 网格渲染**；`autoExposureTimer()` 开头 `if (gsActive()) return;` → **three.js 自动曝光/增益在 GS 模式完全 idle**（实测 GS r/orbit debug 日志 `relight-ae` 行数 = 0；fallback/`gs=0` 时恢复为 8 行收敛轨迹）；`aeWatchKey` 增加 `G/W` 状态位使 fallback 后重新评估。
- 绘制：先填 `#0d0f13`；GS 图按 `contain` 等比居中（aspect-fit；1280×960 4:3 画布正好满幅 2× 放大），`ctx.imageSmoothingEnabled=true; imageSmoothingQuality='high'`；`?fit=extend|cover|fill` 时改为等比裁剪铺满（与 three.js 的 extend 一致）。图像就绪在 promise 回调里**立即 `gsDraw()`**（不等 rAF），且 `setInterval(gsPump,150)` + rAF `tick()` 双驱动，headless `--virtual-time-budget` 下也能在预算内完成抓图（实测 GS 截图仅 **2.7–3.0 s** 真实耗时）。

**相机位姿（three.js camera → OpenCV c2w 4×4）**
- `gsPose()`：`camera.updateMatrixWorld(true)` 后取 `matrixWorld` 列向量：`right = col0`、`down = −col1`、`forward = −col2`、`pos = col3`；按行主序 16 浮点：`[right.x, down.x, fwd.x, pos.x, right.y, down.y, fwd.y, pos.y, right.z, down.z, fwd.z, pos.z, 0,0,0,1]`（即 `R_cv = R_three · diag(1,−1,−1)`，列 = right/down/forward）。
- 非 orbit 模式：`applyCameraView()` 每帧从 `meta.pose` 设置 camera → `gsPoseString()`（`toFixed(6)`，`−0` 归零）与 `meta.pose` 格式化后**逐字符完全一致**（实测日志：viewer `0.871620,-0.220240,0.437918,-0.533069,0.150334,0.970433,0.188835,-0.333210,-0.466560,-0.098758,0.878959,1.407307,0,0,0,1.000000` == meta.pose，`POSE MATCH: True`）。
- `?orbit=1` 模式：`tick()` 每帧 `controls.update()` 后 `gsPump()` 也从移动后的 camera 计算位姿 → 拖拽/缩放触发 GS 新视角请求（实测 orbit 首帧 seq=1 初始相机被 abort，seq=2 用拟合后位姿 `pos≈(6.44,−4.92,−12.06)` 成功渲染；画面为远离房间的 3DGS 整体模型，说明 orbit 位姿转换有效）。

**异步请求 / 防抖 / 过期丢弃 / 回退**
- `gsPump()` 每 150 ms（以及 poll 每次 meta 更新、rAF tick、mode change、resize 时）检查：spec 变化重置；`!liveMeta.pose` 时只画占位暗底；非 orbit 时 `applyCameraView()`；`kickKey = specKey|mode|pose` 变化才 `gsKick()` → `setTimeout(gsFlush, 60 ms)` 防抖（`?gsdebounce=` 可调）；`gsFlush()` 调 `gsRequest(poseStr, sp)`。
- `gsRequest`：URL = `sp.url + (?或&) + 'pose=' + poseStr + '&fmt=jpg&bg=' + bg`（默认 0.5）；`AbortController` 取消上一个在途请求；全局递增 `seq`，响应 `fetch → resp.ok → blob → createImageBitmap(blob)`（无 createImageBitmap 时回退 `Image`+objectURL）任一阶段 `seq !== gs.seq` 即丢弃（`ImageBitmap.close()`），过期/被 abort 的请求**不会**触发失败标志；成功后替换 `gs.img`、`gs.imgSeq++`、立即 `gsDraw()`；`?dbg=1` 打印 `relight-gs {"ok":true,seq,latencyMs,w,h,n,mode,grade,pose}`。
- **失败回退**：当前请求 `fetch` 抛错 / `!resp.ok` / 解码失败 → `gs.failedKey = sp.key`、`errCount++`、`relight-gs {ok:false,err,fallback:"three.js",mode}`；`gsSyncCanvas()` 立刻隐藏 GS canvas、恢复 WebGL canvas，调用 `renderNow()` 让 three.js 网格路径接管（AE 定时器恢复）；**同一 spec 不再重试**（无无限循环；只有 `meta.splat.time/url/w/h/bg` 改变即新 spec 才重试一次）。
- 诊断：`lightState().gs = {active, visible, ready, failed, seq, ok, err, latencyMs, imgW, imgH, pose, grade, drawn:{w,h,dx,dy,dw,dh,mode,graded}, lastErr}`；`window.__gs = gs`。

## G9.2 每模式显示分级（同一 3DGS 模型、2D canvas 显示级 grade；不重新渲染、无反馈环）
`GS_CFG`（URL 可调）：`?gsgrade=0` 关闭全部 grade（r/v/t=原生）；`?gscontrast=0.32` `?gswarm=1.0` `?gslight=1.1` `?gsvig=0.10` `?gsknee=0.84` `?gstop=0.975`（r）；`?gsdesat=0.15` `?gsflat=0.16`（v）。像素运算在 640×480 源图上做一次并缓存（`gsBuildGrade` 按 imgSeq/参数/REF 均值缓存到离屏 canvas），显示时再 `drawImage` 高质量放大。
- **t（原生 3DGS 渲染）**：不处理，直接画服务器返回的 640×480 jpg（`gsview_t_ui0` 缩回 640×480 与服务器原始 jpg 的平均绝对差 0.24 灰阶 = 仅 2× 双线性缩放误差）。
- **r（重光风格 grade）**：在 sRGB 上：① luma 软 S 曲线 `s=l²(3−2l); l'=(1−0.32)l+0.32s` 保持色相比；② 略暖白平衡 `R×1.022, G×1.004, B×0.974`；③ 窗侧日光渐变 `×(1 + 1.1·0.072·(−0.55·v − 0.22·u))`（左上/窗侧更亮，右下渐暗，u,v∈[−1,1]）；④ 柔和暗角 `×(1 − 0.10·clip((√(0.85u²+v²)−0.72)/0.65,0,1)^1.4)`；⑤ **单次图内均值校准**：目标 = `REF.mean`（真帧 `color.jpg` 64×48 采样 Rec.709 均值，当前 137.14）→ 迭代求 gain 使输出均值命中目标，随后施加 C1 指数高光肩 `y=x (x≤0.84); y=0.84+0.135·(1−exp(−(x−0.84)/0.135)) (x>0.84)`，渐近 0.975 → 最大 ~248.6/255，**零裁切**。这是纯显示级调色（非 three.js 灯光、非反馈闭环）。
- **v（albedo-like 平坦化 grade）**：去饱和 15%：`c'=l+(1−0.15)(c−l)`；对比度降低 16% 围绕中灰：`c''=0.5+(c'−0.5)·0.84`（阴影抬升、高光压低）；再乘以保持真帧均值 `REF.mean` 的 gain（钳位 [0.7,1.4]）→ 观感为平光、偏灰、无高光的“基础色”视图（实测平均饱和度 27.9 vs 原生 48.6，std 71.5 vs 84.5，p95 236.7 vs 254.5）。

## G9.3 实测（1280×960，`?ui=0&splat=http://127.0.0.1:8792/render`；真帧 `color.jpg` f1020：l709 137.53、l601 138.21、meanRGB [143.06,135.92,137.29]、mean 138.76、median 159.6、p95 254.0、≥250 11.08%、any≥254 10.39%、纯黑<6 0.115%、std 86.82）

| 截图 | 模式 | l709 比 | l601 比 | mean RGB 比 | meanRGB | median | p95 | p99 | ≥250 | any≥254 | 纯黑<6 | std | 备注 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 真帧 color.jpg | — | 100% | 100% | 100% | 143.06,135.92,137.29 | 159.6 | 254.0 | 254.15 | 11.08% | 10.39% | 0.115% | 86.8 | 参考 |
| **`gsview_t_ui0.png`** | t | **100.00%** | 100.21% | 100.70% | 144.40,135.31,139.46 | 157.8 | 254.5 | 255.0 | 9.69% | 9.09% | 0.01% | 84.4 | 原生 3DGS，近似真帧 |
| **`gsview_r_ui0.png`** | r | **100.06%** | 100.24% | 100.17% | 145.77,135.38,135.82 | 165.5 | **238.0** | 242.1 | **0.00%** | **0.00%** | 0.11% | 86.0 | 重光 grade：略暖/略高对比/窗侧光/暗角，高光不裁切 |
| **`gsview_v_ui0.png`** | v | **100.07%** | 100.08% | 100.32% | 142.57,136.02,139.02 | 154.9 | 236.7 | 237.0 | 0.00% | 0.00% | 0.00% | 71.5 | albedo-like 平坦化（-15% 饱和、低对比、阴影抬升） |
| `gsview_c_ui0.png`（对照） | c | 100.17% | 100.16% | 100.15% | 143.26,136.15,137.49 | 159.8 | 254.0 | 254.07 | 10.91% | 9.99% | 0.10% | 86.5 | c 仍真帧透传（three.js），未受 GS 影响 |
| `gsview_fallback_r.png`（坏 URL `:8799`） | r | 99.3% | — | 99.2% | 140.91,135.23,136.59 | — | 236.7 | — | — | — | 0.001% | 73.9 | GS 失败一次→three.js r 路径（AE 收敛） |
| `gsview_gs0_r.png`（`?gs=0` A/B） | r | 99.3% | — | 99.2% | 140.91,135.23,136.59 | — | 236.7 | — | — | — | 0.001% | 73.9 | 强制旧 three.js 路径（与 fallback 相同） |

- 三种 GS 视图均在 **100.0–100.3%**（l709/l601/RGB 三口径 ±3% 内）；r 的 p95 238 ≤245（原图 254），≥250=0.00%、any≥254=0.00%，纯黑 0.11%（与真帧 0.115% 相当），std 86.0≈真帧 86.8；v 有意压平（std 71.5、p95 236.7、饱和度 27.9 vs 原生 48.6）。
- 相对 t 的显示差异（`gsview_distinctness.json`，缩到 640×480）：r：mean|Δluma| 8.28、p95 17.7、36.5% 像素差>10、局部 r/t 亮度比 std 0.096、平均饱和度 49.56（t 48.64）；v：11.53 / 19.8 / 55.2% / 0.624 / 27.94。三档视觉上：t 自然原片、r 略暖更有方向光感与高光层次、v 灰平如 albedo。
- 加载/请求：GS 截图真实耗时 2.7–3.0 s/张（含 Chrome 启动）；`?dbg=1` 日志 `relight-gs {"ok":true,"seq":1,"latencyMs":94–148,"w":640,"h":480,"n":1,"mode":"r","grade":true,"pose":"<== meta.pose>"}`；`t_ui0` 与服务器原始 jpg（`gsview_native_test.jpg`）差 0.24 灰阶。
- 回退：`gsview_fallback_r.log` 中 `relight-gs` 仅 **1 行**（`ok:false,"err":"Failed to fetch","fallback":"three.js"`）→ 无重试循环；随后 `relight-ae` 8 行正常收敛，截图即 three.js r 视图（99.3%/std 73.9）。`?gs=0`：`relight-gs` 行数 0、`relight-dbg` 正常；与 fallback 同统计（决定性）。
- `meta.splat` 正式通路：在 `out/light7_atlas_test/`（独立合成测试 live/，非 `Relight/live`）的 `meta.json` 里临时加 `"splat":{"url":"http://127.0.0.1:8792/render","w":640,"h":480,"time":…}`，不带 `?splat` 参数直接 `?mode=r&ui=0&dbg=1` / `?mode=t&ui=0&dbg=1` 抓图（`gsview_metasplat_{r,t}.png/.log`）：`relight-gs {"ok":true,"seq":2,"latencyMs":59–70,"w":640,"h":480,"n":1,"mode":"r|t","grade":true,"pose":"<identity pose>"}`，页面错误 0（测完已从测试目录移除 splat）。
- **错误审计**：`gsview_r_ui0.log / gsview_v_ui0.log / gsview_t_ui0.log / gsview_c_ui0.log / gsview_r_dbg.log / gsview_posecheck_r.log / gsview_fallback_r.log / gsview_gs0_r.log / gsview_orbit_r.log / gsview_metasplat_{r,t}.log` 全部 `Shader Error / Uncaught / TypeError / ReferenceError / SyntaxError / RangeError / ERROR:CONSOLE / GL_INVALID / WebGL: INVALID` = **0**；无 dbg 的 gsview_{r,v,t,c}_ui0 日志除 Chrome 自带 `GPU stall due to ReadPixels`/网络启动行外无任何 CONSOLE 行。

## G9.4 产物 & 启用方式
- 交付截图：`Relight/out/gsview_r_ui0.png`、`gsview_v_ui0.png`、`gsview_t_ui0.png`（1280×960，`?ui=0`，`?splat=http://127.0.0.1:8792/render`）；对照/验证：`gsview_c_ui0.png`、`gsview_r_dbg.png`、`gsview_posecheck_r.png`、`gsview_fallback_r.png`、`gsview_gs0_r.png`、`gsview_orbit_r.png`、`gsview_metasplat_{r,t}.png`、`gsview_native_test.jpg`、原型 `gsproto_{native,r,v}.jpg`；指标 `gsview_metrics.json`、`gsview_distinctness.json` 及全部 `.log`。
- **请 lead 在 `Relight/live/meta.json` 加**：`"splat": {"url":"http://127.0.0.1:8792/render", "w":640, "h":480, "time": <epoch秒>}`（改 time 即视为新模型；`time` 缺省时回退用 `meta.time`）。加完后无需改 viewer：普通 `?mode=r&ui=0`（或 v/t）在 250 ms 内自动切到 3DGS 显示；`?gs=0` 一键回 three.js 网格路径做 A/B；`?splat=http://127.0.0.1:8792/render` 也可不依赖 meta 直接强制 GS；`?splat=0` 或 `?gs=0` 关闭。若 8792 服务未启动/重启中，首个请求失败即自动回退到 three.js 网格路径（同一 spec 不重试，服务恢复并更新 `meta.splat.time` 或刷新页面后恢复 GS）。
- 备注：GS 模式下 three.js 网格/atlas 仍会在后台加载构建（供回退与 A/B），但不渲染、不测光、不自动曝光；c 模式始终走 three.js 屏幕空间真帧透传，不受 `splat`/`gsgrade` 影响。r/v 分级只作用于 2D canvas 成片（同一 3DGS 模型的三种显示风格），不是重新光照/重建。


## G9 追加调优（g10，G6-D1 评审后：原生 1280×960 GS + grade 微调 + luma-only unsharp）
时间 2026-12-19 18:57–19:08。只改 `Relight/live_viewer.html` 的 GS 显示级（`GS_CFG`、`gsUnsharp()`、`gsBuildGrade()`、`gsDraw()`）；`meta.splat` 已由 lead 写入 live（url `http://127.0.0.1:8792/render`, w 640/h 480, time 1797677680.48）；splat_server 现返回 **1280×960** 原生渲染（`/health`: width 1280, height 960, scale 2.0, newer checkpoint snapshot），viewer 以实际 `img.width/height=1280×960` 做 grade 并用 `drawImage` 1:1 绘制（不再上采样，aspect-fit 逻辑天然支持任意自然尺寸）。live 其余（color.jpg sha `2f37018c`、atlas v3）未变。

### 改了什么
1. **v 改为更温和、仍像正常照片**：`?gsdesat` 默认 0.15 → **0.07**（−7% 饱和），`?gsflat` 默认 0.16 → **0.065**（对比 ×0.935，轻微抬阴影），均值仍按真帧 `REF.mean` 保持；v 不做 unsharp（保留略柔的“基础色”观感）。实测 std 71.8→**79.4**（原生 84.7）、p95 236→**247.1**、mean saturation 27.9→**37.4**（原生 49.1，旧版 −43% → 现 −24%），与 t 的 mean|Δluma| 11.5→**4.8**（p95 8.4，无像素差>10），仍可通过降饱和/低对比/局部 r-t 比 std 0.283 区分。
2. **r 暖白平衡收淡 + 高光肩抬高**：`wbR/wbG/wbB` 默认 +2.2%/+0.4%/−2.6% → **+0.8% / 0.0% / −1.2%**（灯 ×1.008/1.000/0.988，可 `?gswbr= ?gswbg= ?gswbb=`）；高光肩 knee **0.84→0.90**、渐近 **0.975→0.988**（最大 ~252/255）；保持 S 曲线 contrast **0.32**、窗侧光渐变（amp 0.072×light 1.1）与 vignette 0.10，均值仍锁定真帧（100.06%）。白桌不再奶油色：r meanRGB [144.89,135.43,137.83] vs 真帧 [143.06,135.92,137.29]（ΔR +1.8 / ΔG −0.5 / ΔB +0.5，旧 ΔR +2.7 / ΔB −1.5）；p95 238.0→**243.14**（更接近真帧 254），p99 247.21；≥250 **0.00%**、any≥254 0.00%（≤1% 目标内，实际无裁切），std 87.2（真帧 86.8）。
3. **r & t 轻度 luma-only unsharp**（`gsUnsharp()`，默认 `?gsunsharp=0.30`、σ=1.3 px@1280，可 `?gsunsharp=0` 关闭、`?gsunsharp_sigma=` 调）：在源图 1280×960 的 RGB 像素上算 luma `L=0.2126R+0.7152G+0.0722B`，可分离 Gaussian 模糊（半径 2.6σ，边缘钳位），`out = in + amount·(L − Lblur)`，**同一 Δ 加到 R/G/B** → 色度差 (R−G, B−G) 不变（结构上无色边），只作用于 r（在 relight grade 之后）与 t（原生图上），v 不加。已缓存（按 mode/imgSeq/参数/REF），不重复计算。
   - 锐度（全分辨率 1280×960 luma，Laplacian ksize=1 的 std）：原生 t GS = **2.62**；0.30 → **3.13（+19.5%）**，0.35 → 3.23（+23.3%）；r：2.85(无) → **3.42（+20.0%，0.30，含 grade）**，0.35 → 3.53；缩到 640×480 后 t 5.93→6.50、r 6.48→7.12。对照：真帧 `color.jpg`（640×480）lapstd 13.64，three.js atlas r `light8_final_r` 20.41（更硬更噪），所以 GS 仍属柔和但已比原生提锐 ~20%。
   - 色边/振铃：**chromaGrad（Lab a/b 梯度均值）t 0.335→0.336、r 0.348→0.351（变化 ≤0.003，无彩边）**；unsharp 引起的 luma 改变均值 0.11、p99 2.0、max 11 灰阶（0.35 时 max 13），|Δ|>8 的像素 0.00% → 无可见 halo/ringing；1:1 局部对照 `gsview2_cmp_sharp.jpg`（laptop 屏/键盘边缘）0.30 与 0.35 均更清晰且无振铃，**默认取 0.30**（保守、在 0.25–0.35 建议区间中部）；`?gsunsharp=0`/`?gsunsharp=0.35` 消融截图 `gsview2_t_noU.png`/`gsview2_t_u35.png`/`gsview2_r_noU.png`/`gsview2_r_u35.png`。

### 最终实测（1280×960，`?ui=0`，live meta.splat 自动激活 GS；真帧 f1020：l709 137.53，meanRGB [143.06,135.92,137.29]，p95 254.0，≥250 11.08%，std 86.82，lapstd 13.64）

| 截图 | 版本 | l709 比 | l601 比 | mean RGB 比 | meanRGB | median | p95 | p99 | ≥250 | any≥254 | 纯黑<6 | std | lapstd(1280) | chromaGrad |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 真帧 color.jpg | ref | 100% | 100% | 100% | 143.06,135.92,137.29 | 159.6 | 254.0 | 254.2 | 11.08% | 10.39% | 0.115% | 86.8 | 13.64* | 0.950* |
| `gsview2_before_t.png` | g9 旧（无 unsharp） | 99.94% | 100.14% | 100.63% | 144.28,135.23,139.37 | 157.6 | 254.07 | 255.0 | 9.70% | 8.61% | 0.044% | 84.74 | 2.62 | 0.335 |
| **`gsview2_t_ui0.png`** | **g10（native + unsharp 0.30）** | **99.94%** | 100.14% | 100.62% | 144.28,135.23,139.36 | 157.7 | 254.07 | 255.0 | 9.71% | 8.64% | 0.045% | 84.79 | **3.13** | 0.336 |
| `gsview2_before_r.png` | g9 旧 grade | 100.06% | 100.23% | 100.16% | 145.73,135.39,135.81 | 165.6 | 238.00 | 241.86 | 0.00% | 0.00% | 0.349% | 86.32 | 2.86 | 0.348 |
| **`gsview2_r_ui0.png`** | **g10（新 WB/肩 + unsharp 0.30）** | **100.06%** | 100.23% | 100.45% | 144.89,135.43,137.83 | 163.9 | **243.14** | 247.21 | **0.00%** | **0.00%** | 0.355% | **87.20** | **3.42** | 0.351 |
| `gsview2_before_v.png` | g9 旧（−15% 饱和/x.84） | 100.07% | 100.08% | 100.32% | 142.55,136.03,139.00 | 154.8 | 236.15 | 237.0 | 0.00% | 0.00% | 0.000% | 71.81 | 2.31 | 0.290 |
| **`gsview2_v_ui0.png`** | **g10（−7% 饱和/x.935）** | **100.08%** | 100.20% | 100.57% | 143.60,135.71,139.32 | 156.4 | **247.07** | 248.00 | **0.00%** | **0.00%** | 0.000% | **79.42** | 2.51 | 0.323 |

（*真帧 lapstd/chromaGrad 按 640×480 原生像素算；为便于比较其 640 等效值 13.64，GS 的 lapstd640 列为 t 5.93→6.50、r 6.48→7.12、v 5.05→5.57。）

- 相对 t 的显示差异（`gsview2_distinctness.json`）：r mean|Δluma| 7.04（旧 8.28）、p95 15.3、27.1% 像素差>10、局部 r/t 比 std 0.096、平均饱和 48.82（t 49.09）；v 4.80（旧 11.53）、p95 8.4、0% 像素差>10、局部比 std 0.283、平均饱和 **37.44**（t 49.09；旧 27.94）→ v 现在更接近正常照片，同时仍能看出更低饱和/对比的“基础色”风格。
- 日志：`gsview2_{r,v,t}_ui0.log`（带 `?dbg=1`，仅自己的 `relight-gs`/`relight-atlas`/`relight-dbg` INFO 行）与 `gsview2_{t,r}_{noU,u35}.log`、`gsview2_fallback_r.log` 审计页面 JS/Shader/WebGL 错误 = **0**；`relight-gs {"ok":true,…,"w":1280,"h":960,"latencyMs":79–435,"mode":"r|v|t","grade":true,"pose":"<== meta.pose>"}`。
- 回退回归：坏 URL `?splat=http://127.0.0.1:8799/render` → `relight-gs` 失败 1 次、`relight-ae` 8 行重新收敛，three.js r 视图（l709 99.28%、p95 236.72、std 73.91、lapstd 23.71），0 错误；`?gs=0`/`?gsgrade=0`/`?gsunsharp=0` 仍有效。
- 产物：`Relight/out/gsview2_{r,v,t}_ui0.png`（交付）、`gsview2_before_{r,v,t}.png`（旧 grade）、`gsview2_t_noU/r_noU/t_u35/r_u35.png`（unsharp 消融）、`gsview2_fallback_r.png`、`gsview2_cmp_sharp.jpg`、`gsview2_native_srv.jpg`、`gsview2_metrics.json`、`gsview2_distinctness.json`、`gsview2_sharpness.json` 及全部 `.log`。复测：`& $py Relight\out\light5_capture.py shot gsview2_r_ui0 "mode=r&ui=0"`。
