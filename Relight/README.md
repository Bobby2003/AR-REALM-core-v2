# Relight — room_02：几何重建 + 重光照 + three.js 交互

> 汇总导航页：<http://127.0.0.1:8791/index.html>（`Relight/index.html`）— 看器入口、走查视频、对照图、文档、已知问题。

目标：把 `temp/research_data/room_02` 的 RGB-D 扫描重建成整间屋的三维场景，换上新材质、重新打光，
在浏览器（three.js）里能走一圈看。**眼睛看到的"像不像真的"是唯一验收标准**。

产物都在 `Relight/out/`，看器是 `Relight/viewer.html`（three.js 0.187，npm 在 `node_modules/`）。

## 怎么打开

```powershell
cd Relight
python -m http.server 8791 --bind 127.0.0.1      # 本机目前已经起着
# 浏览器打开：
http://127.0.0.1:8791/viewer.html?glb=out/room02_global_photo.glb&views=out/views_global.json
```

底部控制条（`?shot=1` 时隐藏，供无头截图）：

| 控件 | 作用 |
|---|---|
| ◀ ▶ / ← → / 滑条 | 在 298 个关键帧视角之间切换（`?view=N`） |
| ▶ 自动走查 / `?walk=1` | 在位姿之间做位置+slerp 插值，连续镜头巡游 |
| 下拉：顶点色 / 平面纹理 / 换材质 | 切换三套 GLB（照片顶点色｜墙面 1 cm 照片纹理｜PBR 换材质） |
| AO 开/关（`?aos=`） | 逐顶点烘焙的环境光遮蔽强度 |
| `?unlit=1` | 纯反照率（不参与光照），看纹理/照片本身 |

其它参数：`?hemi=&dir=&amb=&exp=&env=` 调光照/曝光/IBL 强度；`?sunaz=&sunel=&sunc=` 把主方向光挪到
任意方位/仰角（世界 y 朝下）；`?nrm=0` 去法线贴图。
无头截图：Chrome `--headless=new --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader
--window-size=640,400 --virtual-time-budget=180000 --screenshot=x.png "…&shot=1"`（GLB 24 MB 时要给够虚拟时间）。

## 流水线（按顺序）

| 步骤 | 脚本 | 结果 |
|---|---|---|
| 1. 位姿修正 | `refine_poses.py` | `out/keyframe_poses.npy`。RGB-D 里程计（Hybrid，256×160）+ 84 条回环（深度 warp 验收）+ Open3D 位姿图 LM。回环对 0.13–0.41 m → 0.009–0.019 m（82–100% <5 cm） |
| 2. 整屋 TSDF | `build_global.py --skip 0,1,2,3` | `out/room02_global.ply/.glb`、`views_global.json`。298 关键帧、voxel 2.5 cm、trunc 6 cm → 220,143 顶点 / 429,476 三角；raycast 对深度中位误差 ~2 cm、<5 cm 0.8–0.99 |
| 3. 白平衡 + 去噪 | `neutral_balance.py`, `denoise_colors.py` | ADE wall 顶点当白点；顶点色双边平滑 2 轮 → `room02_global_photo.ply/.glb`（默认照片版）|
| 4.（可选）补洞 | `fill_holes.py` | 小环扇形闭合 + 大环平面耳切（残留用微扇形补齐）：开边 11,968 → 0；`room02_global_fplanar.*` |
| 5. 照片纹理 | `bake_texture.py` | `out/textures/*.png`（墙/地/顶 1 cm/px，多帧加权）、`out/room02_tex.glb`、`_ao.json` |
| 6. 换材质 | `rematerialize.py --global-scene … --no-snap` | 平面 RANSAC + 位置分类（墙/地/顶）+ ADE 语义（窗玻璃片、窗帘布、门/黑板/桌/暖气保照片色）+ AO → `out/room02_global_remat.glb`、`_ao.json` |

其它脚本：`build_scene.py`（早期局部窗口重建 + 顶点色烘焙试验）、`render_py.py`（CPU raycast 自检）、
`color_normalize.py`（逐帧曝光增益，用于步骤 2 的 `--color-gains`）。

## 重要磕（都写细在 `NOTES.md`）

- 扫描位姿**局部自洽、全局漂移**；不做位姿图直接用 298 帧融合会把墙抹花（旧整屋网格中位误差 0.02–0.48 m）——
  修正后 2 cm 级。
- 扫描世界 **+Y 朝下**（相机 y 轴 = 世界 +Y）→ three.js 要 `camera.up=(0,-1,0)`；glTF 顶点色/贴图是线性值，
  UV 原点在左上（烘焙纹理要 `v_uv = 1 - v`）。
- ADE 里 14=door 被产品 Parser 映射到 4(窗帘)；本目录只用原始 150 类：18=curtain、5=ceiling、
  14=door / 22=painting / 146=radiator / 15=table / 7 / 89 作为"道具保护"。
- 关键帧 0–3 过曝橙化（38% 像素 B<10 且 R>60）且位姿差（帧 0→1 warp 误差 0.47 m）→ `--skip 0,1,2,3`，
  否则地面一大片橙红。
- ALL/Material 的 ORM 贴图把材质标成全金属（metallic ~250/255）→ 看器里 `metalness=0, roughness=.9`。
- 换材质时 `--no-snap`：吸附（把顶点投影回平面）会在低视角出现尖刺/台阶；不吸附地面虽起伏但连续。
- 逐 texel 挑"最佳帧"会让纹理撕裂（帧间曝光/视角不一致）→ 改多帧加权 `facing^3/(0.5+dist)`。

## 现状 / 已知问题

- 三位一体：照片顶点色整屋、平面照片纹理整屋、PBR 换材质整屋；298 视角可切/自动走查/自由拖拽。
- 阴影只有一盏方向光（2048² shadow map）+ 半球 + RoomEnvironment IBL + 顶点 AO —— 不是物理重光照，没有二次反弹。
- 几何：整屋 TSDF，仍有 28 个大的边界洞（地面 1125、天花 908、窗区 …）；窗洞没有真实几何（换材质版用一块
  拟合玻璃片盖住）；桌面/黑板等道具在换材质版被分割切碎；墙边有锯齿。
- 贴图：顶点色是 2.5 cm 分辨率；平面纹理 1 cm/px 但墙面好、地面/窗区一般。
- 没有碰撞检测；走查是关键帧插值（非 30 fps 原始轨迹）。

## 证据图

| 文件 | 内容 |
|---|---|
| `out/walkthrough_photo_sheet.png` / `.mp4` | 照片版（封洞+去噪顶点色 + AO）30 视角走查 |
| `out/walkthrough_remat_sheet.png` / `.mp4` | 换材质 + 重光照版走查（砖墙/木地板/踢脚线/窗棂） |
| `out/walkthrough_compare_sheet.png` / `.mp4` | 照片版 ｜ 换材质版 同视角并排 |
| `out/relight_sun.png` | 三种太阳方向的重光照对比 |
| `out/texture_compare.png` | 顶点色 vs 平面纹理 |
| `out/global_voxel_compare.png` | voxel 2.5 cm vs 1.6 cm |
| `out/holefill_compare.png` | 小孔填充 vs 全填（窗洞彩虹扇形）|
| `out/global_remat_views.png` | kf24/100/200 源图 vs 换材质渲染 |
| `out/global_views.png` | kf24/100/200 源图 vs 整屋网格（修正位姿） |


## 实时相机（视觉定位）

```powershell
cd Relight
python serve.py        # 静态服务 + POST /locate（在 127.0.0.1:8791）
```
打开 `viewer.html` → 底部 **📷 相机追踪** → 允许浏览器摄像头 →
每 0.7 s 采一帧（640×400 居中裁剪）POST 到 `/locate?hfov=90`，后台 ORB 检索（64×40 缩略图粗筛 top6 →
ORB 匹配 → PnP-RANSAC）得到 6DoF 位姿，看器相机直接跳到这个位姿。

- 数据库：`build_locdb.py` → `out/locdb.npz`（297 关键帧 × ~1000 ORB + 每个关键点的世界 3D 点）。
- 精度（用扫描原始帧做查询）：kf24 → 0.016 m / 0.3°（654 inliers）、kf100 → 0.014 m / 0.2°、kf200 → 0.011 m / 0.5°，查询 7–220 ms。
- 局限：假定方形像素 + 中心主点 + 无畸变；摄像头 FOV 用 `?hfov=` 调（默认 90°，扫描相机 92.7°）；
  画面纹理不足/离库里的机位太远会 "未定位"。
- 离线验证：`?camsrc=out/src/kf200.jpg` 把一张图当摄像头源；`?cam=1` 直接开相机。


## 实时扫描（任意场景）

```powershell
cd Relight
python serve.py            # http://127.0.0.1:8791/
python live_scan.py --seconds 600   # 需要 Orbbec Gemini 336L（本机已检测到）
# 浏览器打开 http://127.0.0.1:8791/live_viewer.html
```
- `live_scan.py`：相机（Gemini336LScanner，640×400）→ 半分辨率 RGB-D odometry（Open3D hybrid）→
  ScalableTSDFVolume（voxel 3 cm）→ 每 10 帧 / 2 s 提取三角网格，原子写入 `live/mesh.bin`
  （'RLM1' + nV,nF + float32 verts + uint8 colours + uint32 faces）与 `live/meta.json`，另有 `live/color.jpg` 实时预览。
- `live_viewer.html`：three.js 轮询 meta/mesh，实时叠加网格 + 相机预览 + 状态（frame / verts / fps / lost）。
- 实测（静态机位，25 s）：160 帧 / 6.6 fps / 33k verts / 64k faces / lost 0 / mesh 48 ms。
- 局限：帧间里程计 **没有回环**，大范围移动会累积漂移；CPU 管线 ~6 fps；无 VR 头显；
  工作区另有 CUDA 版 RT3D 管线（`tree/RealTime3D`），其预编译 `.pyd` 在当前环境 **DLL 缺失无法导入**，未采用。


### 实时网格 → 三版本渲染

- `live_scan.py` 现在每次出网格后做 **RANSAC 平面分类**（最多 7 个平面；水平面按高度分 floor/ceiling，
  竖直面 wall），写 `live/mesh.bin` 的新格式 **RLM2**：magic + nV,nF + float32 顶点 + uint8 颜色 +
  uint32 面 + **每面 uint8 类别**（0 other / 1 wall / 2 floor / 3 ceiling）；`meta.json` 增加 `planes` 与 `cls` 统计。
- `live_viewer.html` 加模式下拉：
  - `顶点色（照片）`：unlit 顶点色（原来的照片版）；
  - `换材质 + 重光`：按类别分 4 个材质组（other=顶点色 PBR、wall=砖、floor=木、ceiling=白），
    平面 UV 由面法向推出（墙 (x|z, y)、地/顶 (x, z)，砖 0.7 m、木 0.85 m 一个平铺周期），
    hemi + 方向光 + ambient + ACES；相机 `up=(0,-1,0)`（世界 +Y 朝下，和 RGB-D 一致）。
  - 平面照片纹理（t）：`PlaneTexturer` 每平面 1 cm/px 多帧加权累积 → `live/tex_<id>.jpg`，
    网格 RLM3 带每面 plane id；viewer 的 `t` 模式按平面贴图。平面跨帧按法向/距离匹配保 id。
- 实测（真实相机 30 s）：190 帧 / 6.4 fps / 33,519 顶点 / 64,610 面 / 6 个平面；
  cls = other 3,368 / wall 47,381 / floor 10,305 / ceiling 3,556。
  结果：`out/live_remat.png`（砖墙①木地板①白顶①重光）、`out/live_photo.png`（顶点色照片）。


### 实时扫描性能（Round 60，P0）

- **CUDA TSDF/MC**：`tree/RealTime3D/csrc` 的预编译 `.pyd`（`ext/`）在本机缺 DLL；但
  `%LOCALAPPDATA%/torch_extensions/.../Cache/py310_cu124/rt3d_*/rt3d_*.pyd` 里旧构建可直接加载
  （`build_rt3d.py` 的 `load_rt3d()`）。网格 320×160×320 @ 3.125 cm，origin (-5,-2.5,-4)。
- `tsdf_ext.integrate` ≈ **0.1 ms**/帧，全量 `mc_incremental`（~1500 块 / 170k 三角）≈ **2–10 ms**。
- 位姿改用 **Open3D Tensor multi-scale odometry**（`o3d.t.pipelines.odometry.rgbd_odometry_multi_scale`，
  160×100，CPU）≈ **4 ms**/帧（旧的 legacy API 320×200 要 145 ms，128×80 37 ms）。
- 顶点色改为 **体素颜色累积**（torch `index_add_`，隔行采样，逐帧）→ 恒定持久；顶点色查表。
- 平面分类（Open3D RANSAC，15k 抽样）≈ 60 ms 放到**后台线程**，不阻塞跟踪/融合。
- 实测（真实 Gemini 336L，静态机位 10–12 s）：**~29 fps**，track 4.1 / fuse 8–9 / mesh 9–25 ms（每 5 帧一次）/
  cls 58–61 ms（后台），发布 ≈ 5.8 Hz；`lost 0`；约 105k 顶点 / 174k 面。
- 本阶段目标完成：采集 30 fps、融合 ≤30 ms、网格 ≥5 Hz。


### 实时重光（Round 63，P2）

- `live_scan.py` 的后台发布线程额外产出：`live/ao.bin`（`'RAO1'`，逐顶点 AO，6 射线，每 4 次发布且≥2 s）、
  `live/extra.bin`（`'RXT1'`，踢脚线条带，10 cm）、`live/window.json`（ADE 窗矩形）。
- `live_viewer.html`：`aAO` + `?aos=`（默认 0.45）；阴影/太阳参数 `sunaz/sunel/sunc`、`hemi/dir/amb/env/exp`、
  `vsm=1&srad=`、`noshadow`、`nbias`、`sbias`、`sbs`、`nocs=0`（壳层也投射，默认只接收——室内壳层自遮挡会全黑）；
  踢脚线节点；窗玻璃片+框。证据图 `out/live_p2_relight.png`。
