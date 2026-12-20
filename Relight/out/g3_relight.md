# G3 物理重光（r 模式）升级报告 — 物理重光小组

改动文件仅两个：`Relight/live_ao.py`、`Relight/live_viewer.html`（未改 `live_scan.py` / `live_texture.py` / `live_shell.py`；未开相机、未重启任何 python 进程）。截图：`out/g3rel_r_ui0.png`、`out/g3rel_v_ui0.png`、`out/g3rel_t_ui0.png`、`out/g3rel_c_ui0.png`（1280×800，`ui=0`，live 服务 8791）。

## 1. AO（`live_ao.py`）

### 实现
- **16 rays 默认 + 兼容旧调用**：`MIN_RAYS = int(os.environ.get('LIVE_AO_MIN_RAYS', '16'))`；`ao_for_mesh()` 取 `n_rays = max(rays, MIN_RAYS)`（`min_rays=0` 或 `LIVE_AO_MIN_RAYS=0` 可恢复字面值）。worker 仍调用 `live_ao.ao_for_mesh(V, F, max_dist=2.5, rays=4)`，**无需改调用**，实际以 16 rays 计算（`live_ao.last_timing['rays_effective'] == 16`）；显式传 16/24/32 也支持，上限 128。注意 `live_scan.py` 写入 `meta.json` 的 `ao.rays` 仍是硬编码的 4（仅标签，不是实际值），实际值见 `last_timing`。
- 采样：余弦加权半球 + 每顶点随机移位的 R2 低差异序列（16 档分层，等效分层余弦采样，方差低于独立随机）；法线用 bincount 聚集（比 `np.add.at` 快 ~10×）；RaycastingScene 直接由 float32/uint32 Tensor 构建（热态建树 2.4 ms）。
- 输出不变：`float32[nV] ∈ [0,1]`，worker 仍写 `'RAO1' + u32 nV + f32[nV]`，viewer 读取方式不变。
- **双边平滑**：`smooth_ao(ao, V, F, iters=2, sigma_a=0.08)`，邻接来自面边去重；每次迭代权重 `w_ij = exp(-(L_ij/(2·L_med))²) · clamp(n_i·n_j,0,1)² · exp(-(ao_i-ao_j)²/(2·0.08²))` + 自权重 1.0。法线项阻断墙/地折痕，值域项保留遮蔽边界（亮墙/暗角不互相糊），只抹同面内射线噪声。`LIVE_AO_SMOOTH`、`LIVE_AO_SIGMA_A` 可调；`smooth_iters=0` 关闭。

### 真实 `live/mesh.bin`（RLM3，172,602 verts / 343,110 faces / 7.39 MB 快照）实测
参考真值 = 128 rays 未平滑（均值 0.7284）。耗时含建树+投射+平滑，热态。

| 配置 | 耗时 s | 量化级数(1e-4) | 均值 | 标准差 | RMSE vs 128-ray | 相关 |
|---|---:|---:|---:|---:|---:|---:|
| 4 rays 原始 | 0.302 | 5 | 0.7281 | 0.2701 | 0.1462 | 0.841 |
| 8 rays 原始 | 0.409 | 9 | 0.7283 | 0.2459 | 0.0943 | 0.924 |
| 16 rays 原始 | 0.624 | 17 | 0.7283 | 0.2340 | 0.0570 | 0.970 |
| **16 rays + 2 轮双边** | **0.799**（建树 0.0024 / 投射 0.617 / 平滑 0.176） | 9711（近连续） | 0.7295 | 0.2269 | **0.0413** | **0.983** |
| 32 rays 原始 | 1.057 | 33 | 0.7284 | 0.2291 | 0.0335 | 0.989 |
| 32 rays + 2 轮双边 | 1.236 | 9694 | 0.7295 | 0.2238 | 0.0302 | 0.991 |
| worker 旧调用 `rays=4`（自动提升 16 + 平滑） | 0.796（重复 0.797） | — | 0.7295 | 0.2269 | 0.0413 | 0.983 |

- 16-ray 热态 **0.80 s ≤ 1 s** 目标；32-ray 1.24 s。首次调用因 Open3D 冷启动多 ~1.4 s（之后同进程内 2.4 ms 建树）。
- 平滑效果：16 rays 原始 RMSE 0.0570 → 2 轮双边 0.0413（降 28%）；4-ray 即使平滑仍 0.1434（相关 0.846），16-ray+双边噪声约为 4-ray 的 1/3.5。AO 饱和到 1.0 的顶点从 16.3% 降到 0.36%，min/max 仍保持 0/1（暗角未被抬亮）；均值仅 +0.0012。
- 量化：原始 16 rays 只有 17 个离散值；双边平滑后 ~9.7k 个不同值（不再有可见五档台阶）。

## 2. viewer r 模式升级（`live_viewer.html`）

### 改了什么
1. **IBL**：启动时 `PMREMGenerator.fromScene(new RoomEnvironment(), 0.04)` 生成 `envTex`；`applyModeLighting()` 中仅当 `mode==='r'` 时赋给 `scene.environment`（`scene.environmentIntensity` 默认 0.62），`?env=` 可调，`env=0` 关闭。c/v/t 材质是 `MeshBasicMaterial`/`ShaderMaterial`（unlit），且非 r 模式 environment 为 null；`v/t` 的原预设 hemi 1.1 / dir 2.4 / amb 0.25 / exp 1.0 原样保留（`onModeChange` 每次按模式恢复；显式 URL 参数仍覆盖）。
2. **软阴影**：three r187 已移除 `PCFSoftShadowMap`（仅别名并告警），故默认 `renderer.shadowMap.type = THREE.PCFShadowMap`（r187 的 5-tap Vogel-disk PCF + 硬件双线性，`dl.shadow.radius=3` 控制软化；`?vsm=1` 仍可切 VSM，radius/blurSamples=12）。DirectionalLight `castShadow` 默认开（`?noshadow=1` 关），shadow map 2048²，bias -0.0008 / normalBias 0.05。
   - **主网格 r 模式 `castShadow=true` + `receiveShadow=true`**（`?nocs=1` 可只接收；c/v/t 仍沿用原 `nocs=0 → castShadow=false`）。
   - 关键：r 的平行光**从窗方向射入**——位于窗 quad 面积加权中心沿入室法线内移 0.75 m（`?winoff=`），指向包围球中心沿 +Y(向下) 偏移 0.48×半径 的点（`?windrop=`），即窗→室内偏下。灯光起点在室内，整壳不会挡住全部光（旧"天光在壳外→全黑"问题消失）；shadow camera 正交半宽 4.69 m（覆盖 ~9.4 m，含 ~6 m 房间）、near 0.05 / far 8.47。`?windir=0` 回到原 sunaz/sunel 方向（r 下置于室内避免全黑）。
3. **AO 只乘间接光**：`patchAO()` 在片元着色器 `#include <lights_fragment_maps>` 后注入
   `float aoVis = mix(1.0, vAO, aoS); irradiance *= aoVis; iblIrradiance *= aoVis; radiance *= aoVis;`
   （`irradiance` = ambient+hemi，`iblIrradiance`/`radiance` = IBL 漫反射/镜面；直接项 DirectionalLight 与 RectAreaLight LTC 已在 `lights_fragment_begin` 累加进 `reflectedLight.direct*`，不被 AO 衰减）。移除了旧的 `gl_FragColor.rgb *= mix(1.0,vAO,aoStrength)` 最终色乘法。r 默认 `aoStrength=0.50`（`?aos=` 可调；仅 `isMeshStandardMaterial` 才打补丁，unlit 材质绝不注入）。
4. **地板半光泽**：`buildPhotoGeometry(d, true)` 新增 `addFloorBRDFAttributes()`，按网格几何逐顶点写入 `aRough/aMetal`（不是依赖漂移的 plane label：世界 +Y 向下，对 |n.y|>0.65 的水平面做 32-bin 面积直方图取峰得 yFloor=2.259 m，再取 |n.y|>0.70 且质心 y>yFloor-0.35 的面，面积加权累计到顶点）。本快照判定地板面积 11.80 m²、16,865 个顶点（t>0.5）。`matPhotoLit` 的 `onBeforeCompile` 在 `roughnessmap_fragment`/`metalnessmap_fragment` 后写 `roughnessFactor=vRough; metalnessFactor=vMetal;`：**地板 roughness 0.48 / metalness 0.07，墙/其它 0.90 / 0**（`?floorrough= &floormetal= &wallrough=` 可调）。地面同时受 IBL（RoomEnvironment 反射）与窗 RectAreaLight LTC 高光。
5. **一次反弹近似**：`bounceLight = PointLight(0xffe8cc, 0.9, 0, 2)`，位于窗中心沿入室法线 0.45 m 处，无阴影、平方反比衰减（`?bounce=`，仅 r）。窗面光 RectAreaLight 强度默认 4.2（`?winlight=`，仅 r；c/v/t 仍 10）。
6. **保持的接口**：c 模式真帧透传（背景 `photoTex` + `screenPhotoMat`）一行未改；`photoUniforms`/`window`/`glassPhotoMat`/`splat` 点层、`extra.bin`、`texplanes`/`matInvisible`、键盘 M/H、250 ms `poll()`、`photoTick()`、`orbit/remat/other/psz/sbs` 均保留；`skirtMesh`/`winGroup`/`winKey`/`winLights`/`bounceLight` 清理逻辑保留且只为 r 增补。`?dbg=1` 会打印一行 `relight-dbg` 参数/阴影相机/地板判定状态（默认不打印）。

### 最终 LIT_R 默认参数（URL 同名参数均可覆盖）
| 参数 | 值 | 说明 |
|---|---:|---|
| hemi / dir / amb | 0.27 / 4.8 / 0.05 | HemisphereLight(白/0x445566) / DirectionalLight(0xfff2dd, 窗向) / AmbientLight |
| env（IBL） | 0.62 | RoomEnvironment PMREM，仅 r |
| winlight | 4.2 | 窗 RectAreaLight(0xfff2e0) |
| bounce | 0.9 | 窗内 0.45 m PointLight(0xffe8cc, decay 2) |
| winoff / windrop | 0.75 m / 0.48 | 平行光起点内移量 / 目标向 +Y 偏移 × radius |
| exp | **1.08** | ACES toneMappingExposure（按当前 live 网格重标定，见下） |
| ao（aoStrength） | 0.50 | 只乘间接光；v/t/c 默认不受影响 |
| floorRough / floorMetal / wallRough | 0.48 / 0.07 / 0.90 | 逐顶点 aRough/aMetal |
| shadow | PCFShadowMap, radius 3, 2048², bias -0.0008, normalBias 0.05, ortho 半宽 4.69 m | `?vsm=1` 可切 VSM |

### 亮度标定与最终截图（实测）
标定说明：最初在冻结的 172k 顶点旧快照（有黑洞、均值真帧 119.49）上标定到 r≈100%；lead 重启实时扫描后新网格完整得多（白墙/地面连续，r 无 AO 时在 exp 1.30 下为真帧 114%）。最终按当前 live 真帧重新标定为 **exp=1.08**。下列为最终交付截图的实测（截图时 live 约 frame 4584、161,344 verts；`live/color.jpg` 与截图同步抓取，均值 117.37）：

| 截图（1280×800） | 全幅灰度均值 | 相对真帧 | RGB 均值 |
|---|---:|---:|---|
| `out/g3rel_r_ui0.png`（r） | **117.19** | **99.8%**（对后一帧 99.9%） | [113.0, 118.3, 120.3]；真帧 [108.6, 116.9, 126.6] |
| `out/g3rel_v_ui0.png`（v, unlit） | 111.27 | 94.8% | 正常、无 Shader Error |
| `out/g3rel_t_ui0.png`（t, unlit） | 113.70 | 96.9% | 正常、无 Shader Error |
| `out/g3rel_c_ui0.png`（c，真帧透传，附加验证） | 117.60 | 100.2% | 与真帧一致，c 未改动 |

r 局部 ROI 相对真帧：上 1/3 **90.9%**、中 1/3 **79.1%**、下 1/3 **152.0%**；地板 ROI **174.3%**（反光/直射偏亮，地面高光明显）、中心 ROI **106.2%**、右墙 ROI 67.5%、左墙 ROI 68.2%（暗侧墙，r 的 IBL 侧向环境光比真实相机噪白墙弱）。全幅 99.8% 达标。

### 机制消融（冻结 172k 快照、同一帧真实帧，非最终参数，仅证明各通道确实生效）
- **IBL**：关 env 全幅均值 106.3→47.0（-59.3）；RoomEnvironment 是主要环境光/反射来源。
- **AO**：同组参数下 `aos=0` → `aos=0.5` 全幅均值 126.32→121.47（-3.8%，+4.84 灰度），墙中 ROI -4.42、上 -4.81、地板 -3.55；因为只乘间接项，直接窗光/地面高光不被压暗。
- **阴影**：`noshadow=1` vs 开：全幅 +1.01 灰度，墙中 ROI +1.73（右墙出现柔和斜向投影，局部差最大 ~140 灰度）；`nocs=1`（主网格不 cast）与 `noshadow=1` 像素一致，证明投影来自主网格；暗像素（<12）仅 2.4%，无全黑。
- **地板光泽**：地板改平（rough .9/metal 0）→ 全幅 -0.96，地板 ROI -1.38，墙中 -2.95（地板顶点与邻接面混合）。
- **一次反弹**：`bounce=0` → 全幅 -2.89（上 -4.37，墙中 -2.23，地板 -2.58），克制补光不过曝。
- 控制台：最终 r/v/t/c 截图 stderr 除驱动的 "GPU stall due to ReadPixels" 性能提示外**没有任何 CONSOLE 行、无 Shader Error、无 three 告警**（已改用 PCFShadowMap 消除 r187 的 PCFSoft 移除告警）。

## 3. 如何让 worker 用到 16 rays（无需改 `live_scan.py`）
- 现有 worker 调用 `live_ao.ao_for_mesh(V, F, max_dist=2.5, rays=4)` 已自动提升为 16 rays + 2 轮双边（新进程 import 新 `live_ao.py` 即生效；lead 新 PID 10796 已加载新版）。`live_ao.last_timing` 可核对 `rays_requested=4, rays_effective=16`。若不想提升：启动 worker 前设 `LIVE_AO_MIN_RAYS=0`；想提高：`LIVE_AO_MIN_RAYS=24/32`。
- **注意**：`live_scan.py` 写入 `meta.json` 的 `ao.rays` 仍固定写 4（只是标签），可选的后续改进是让 worker 写 `live_ao.last_timing['rays_effective']`，本次按要求未改 worker。
- **nV 对齐（重要集成事实）**：viewer 只在 `ao.bin` 的 nV == 当前 `mesh.bin` 的 nV 时应用 AO，否则把 `aAO` 置 1（忽略过期 AO），避免错位。worker 每 5 s 才重算 AO、每次发布都换网格，因此多数发布里 `ao.nV` 比当前网格少几千个顶点（例如最终截图时 ao nV=159,497 vs mesh nV=161,344）。**交付的 r 截图因此实际未乘 AO 权重**（AOS 通道是由冻结快照上 nV 匹配的 16-ray ao.bin 验证的：F1 组从 126.32→121.47）。待 worker 把 AO 与网格在同一次发布中原子写成同一 nV（或后续做 AO 重投影）后，viewer 会自动启用 `vAO` 与 `aoStrength=0.50`；按实测会使全幅再降约 4%（99.8%→约 96%，仍在 95–105% 内）。

## 4. 仍缺什么
- 无真正全局光照/蒙特卡洛一次反弹：`bounceLight` 是窗边不加阴影的暖色 PointLight 近似；地面无屏幕空间反射/平面反射，仅 IBL 镜面 + LTC 窗面高光；墙侧仍偏暗（墙 ROI 68%）。
- 阴影仅来自 DirectionalLight 的 PCF（VSM 可选），RectAreaLight 本身不投影；窗区 TSDF 碎片多，平行光起点需内移 0.75 m 避开窗帘/窗框碎片，不是真正太阳穿过窗洞的物理投影。PCF 半径/偏移未做逐场景自动调参。
- IBL 是通用 RoomEnvironment，不是由真帧/窗洞生成的 HDR 环境图；无逐帧环境光探针/时域积累。
- AO 仍是每顶点烘焙（16 rays 固定图案 + 双边平滑，无时域重投影/历史累积），顶点级（非逐像素），不处理镜面遮蔽；当前 worker nV 不同步导致 AO 常被 viewer 跳过（见上）。
- 地板判定依赖几何 y/法线直方图（阈值对大幅漂移的网格鲁棒但非语义分割），墙地接缝处为面积加权平滑过渡；roughness/metalness 为顶点属性（非贴图），高光边缘精度受网格密度限制。
- 无真实 HDRI 窗景/自发光的物理亮度匹配；`r` 的窗玻璃仍由 c 帧 `glassPhotoMat` 透传显示。
