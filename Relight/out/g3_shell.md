# G3 在线平面参数化外壳（`live_shell.py`）

**结论**：新增纯在线、无预扫描、纯函数模块 `Relight/live_shell.py`（仅依赖 numpy + 标准库，无相机、无模型、无文件读）。输入 `classify_mesh` 平面（或 `meta['planes']` 的紧凑 5 元组 `[nx,ny,nz,d,kind]`）、`meta['texplanes']` 和当前网格 bbox，输出按房间 bbox 延展的 wall/floor/ceiling 四边形（`corners` + `uv` / `uv_three` + 纹理文件名 + 扩展标记 + 无纹理兜底色），无 ceiling 平面时按规则合成天花板；`write_shell` 原子写 `live/shell.json`。
自测 `Relight/opt/shell/test_shell.py`：**574 项断言全部通过**（合成房间、缺/错 kind、真实 ceiling、斜平面/越界/坏输入/去重/紧凑行、顶点 1%–99% 分位 bbox 与 pad、原子写、倾斜墙、实时状态只读 smoke）。**未改** `live_scan.py / live_viewer.html / live_texture.py / live_ao.py`，未开相机，未碰任何 python 进程；**viewer 尚未接线**（见第 5 节，给 lead 的 2+1 处改动）。

文件：
- `Relight/live_shell.py` — 模块（`build_shell` L552、`shell_from_state` L884、`write_shell` L899、`vertex_bbox` L185）
- `Relight/opt/shell/test_shell.py` — 自测（可直接运行）
- `Relight/out/g3_shell.md` — 本报告

---

## 1. 坐标与输出约定

- 世界系与 `live_scan.py`/viewer 一致：**+X 右，+Y 向下（floor 的 y 较大，ceiling 的 y 较小），+Z 前**；平面 `n·p + d = 0`，`|n|=1`。
- 每个 real quad 的 `n` 是**指向室内（bbox 中心一侧）的单位法向**，`d` 与这个 `n` 配套；`corners` 从室内看为逆时针（`(c1−c0)×(c2−c0) ∥ n`），是矩形（相邻边正交、对边等长）。
- 输出所有 float 已 `round(x, 4)`（`-0.0` 归 0），全部 python 原生类型，`json.dumps(..., allow_nan=False)` 可序列化；`write_shell` 再校验一次。
- `bbox` 返回归一化后的 6 元组 `[xmin,ymin,zmin,xmax,ymax,zmax]`（输入 6 元组 / `(2,3)` / 端点反序均可；宽或高 ≤1e-6 视为退化）。

## 2. 算法

1. **输入归一化**
   - 平面：dict 取 `n`（缺则 `e1×e2`）、`d`（缺则 `-n·cen`），都除以 `‖n‖`；或紧凑序列 `[nx,ny,nz,d,kind]`。`numpy (N,5)` 数组也可。失败记 `skipped`（`bad_plane/bad_normal/missing_d/nonfinite`）。
   - texplane：校验 `file, e1, e2, lo, hi` 有限且非退化，`n_t = normalize(e1×e2)`；`lo/hi` 自动排序；`valid < min_tex_valid(0.02)` 丢弃（`low_valid`）；`valid` 缺省视作可用。
2. **归一化到主轴**：`max|n_i| < axis_tol(0.9)` → 斜平面，跳过（`oblique`，附 `max_abs_n`）。
3. **kind 判定（防缺失/错标）**（`_resolve_kind`）
   - 主轴为 Y（水平面）：`y0 = -d/n_y`；`y0 ≥ bbox y 中点` → floor(2)，否则 ceiling(3)。
   - 主轴为 X/Z（竖直面）→ wall(1)。
   - 给定 kind∈{1,2,3} 且与几何一致 → `kind_source='given'`；缺失/0/非法 → `'inferred'`；与几何明显矛盾（水平面在 bbox 中线的 `±8%` 高度带宽以外）→ 按几何改正，`'corrected'`，`kind_given` 保留原值；带宽内（如桌面中部）信任给定 kind。输出 `kind / kind_given / kind_source`。
   - 例：实时快照中一个 `kind=3` 但位于下半空间的平面被改正为 floor，随后正常触发合成天花板。
4. **朝内定向**：若 `n·bbox中心 + d < 0` 则 `n,d` 同时取反。
5. **一般化裁剪到 bbox**（`_basis` + `_clip_rect`）：取与 `n` 最不对齐的世界轴，**投影进平面**得到面内正交基 `a1`（`n·a1=0`），`a2=n×a1`（`a1×a2=n`）；把无限平面与 bbox（先各向外扩 `bbox_pad`）做 6 个半空间的 Sutherland–Hodgman 多边形裁剪；取 `(α=p·a1, β=p·a2)` 的包围矩形，角点 `p=α a1+β a2−d n` 严格落在原平面上。因此：平面完全在 bbox 外 → `outside_bbox`（不会凭空生成悬空墙）；轴对齐平面退化为精确的 bbox 截面；轻度倾斜面（6° 仍在 `axis_tol` 内）得到贴合该斜面的外接矩形（见局限：可能略超出 bbox）。
6. **尺寸门限**：wall 两面内尺寸都 ≥ `min_wall_extent(0.6 m)`；floor/ceiling ≥ `min_horiz_extent(0.25 m)`；否则 `too_small`。
7. **共面去重**（`dedup=True`）：同 kind、`|n·n'| ≥ 0.995` 且偏移差 `≤ 0.06 m` 视为重复，保留优先级 `(有 pid, count, 面积)` 更高者，另一个记 `duplicate`（记录 `kept_index`）。
8. **纹理匹配（一对一贪心）**
   - 候选对：`|n·n_t| ≥ match_tol(0.9)`；若 texplane 额外带可选 `d`（相对 `n_t` 的平面偏移）或 `cen`，还要求距离 `≤ match_dist(0.25)`（现有 `live_texture.export` 不写这两个字段，故默认只靠法线）。
   - 排序：**tier 0**（平面 `pid`/`id` == texplane `id`）优先；tier 1 按 `score = |n·n_t| + 1e-3·(|e1_p·e1_t|+|e2_p·e2_t|) + 1e-4·(kind 相同) + 1e-5·valid` 降序；再按平面序/纹理序稳定打破平手。配对后双方均不可再被占用。
   - 典型作用：左右相对墙法线都 ∥ X 时，`pid==id` 或 `kind`/微小的倾角差异决定归属；floor/ceiling 法线都接近 +Y 时，靠 `pid==id`（完整 planes）或 kind+倾角；残留歧义见局限。
   - 匹配成功：`tex=file`、`tex_id`、`valid`、`color=None`。未匹配：`tex=None`，`color` 用按 kind 的调色板。
9. **UV 与扩展标记**（`_uv_from_tex`）
   - 用**被匹配 texplane 自己的** `e1_t,e2_t,lo,hi`：`u=(p·e1_t−lo[0])/(hi[0]−lo[0])`，`v=(p·e2_t−lo[1])/(hi[1]−lo[1])`（与 `PlaneTexturer.update/export` 的像素行方向一致：PNG 第 0 行 = `v=lo[1]`）。
   - 同步输出 `uv_three=(u, 1−v)`：three.js `TextureLoader` 默认 `flipY=true` 时直接用它（与现有 `buildTexGeometry` 的 `1 − (w−lo1)/(hi1−lo1)` 完全一致）；或 `flipY=false` 时直接用 `uv`。
   - `uv_range=[[umin,umax],[vmin,vmax]]`；在**四舍五入后的 uv** 上任一分量 `<0` 或 `>1` 则 `extended=True`（超出部分由 viewer clamp-to-edge 拉伸边缘像素）。无纹理/合成 quad 的 uv 为规范化矩形 `[[0,0],[1,0],[1,1],[0,1]]`，`extended=False`。
10. **合成天花板**
    - 条件：结果中没有任何 `kind==3` 的真实 quad，且 `allow_synthetic_ceiling=True`、通过门限的 wall 数 ≥ `min_walls_for_ceiling(2)`、bbox 合理（`dx,dz ≥ 0.5 m`，`0.3 ≤ dy ≤ 8.0 m`，最大边 ≤ 20 m）。
    - 位置：`y = ymin − bbox_pad`（即裁剪后房间盒的顶面，与按 pad 延展的墙顶精确相接），覆盖整个 x/z 范围；`n=[0,1,0]`（朝室内向下），`d=−y`。
    - 字段：`plane_id='synthetic_ceiling'`、`src='synthetic'`、`kind=3`、`kind_source='synthetic'`、`synthetic=True`、`tex=None`、`extended=False`、`color=ceiling_color`（默认 `[0.82, 0.82, 0.80]` 中性暖灰）。**不采样墙顶纹理**（保持纯函数、零 I/O；中性色在不抢眼的同时与白墙照片色调接近，且不会把某面墙的图案错误拉满整个天花）。
    - 未合成时在 `skipped` 记 `scope='synthetic_ceiling'`：`disabled` / `too_few_walls` / `unreasonable_bbox` / `degenerate`。
11. **最终化**：组装公开字段并四舍五入；`plane_id` 唯一性：优先平面 `pid`/`id`，其次匹配到的 `tex_id`，再次输入下标 `index`；若后两者与已用 id 冲突则改用 `'plane_<index>'`。合成天花板固定 `'synthetic_ceiling'`。

## 3. 接口

```python
from live_shell import build_shell, shell_from_state, write_shell, vertex_bbox

shell = build_shell(planes, texplanes, bbox,
                    min_wall_extent=0.6, allow_synthetic_ceiling=True,
                    axis_tol=0.9, match_tol=0.9, match_dist=0.25, min_tex_valid=0.02,
                    min_horiz_extent=0.25, min_walls_for_ceiling=2, bbox_pad=0.0,
                    dedup=True, dedup_cos=0.995, dedup_dist=0.06,
                    min_room_width=0.5, min_room_height=0.3, max_room_height=8.0, max_room_span=20.0,
                    wall_color=(0.86,0.86,0.84), floor_color=(0.56,0.52,0.47),
                    ceiling_color=(0.82,0.82,0.80), now=None)          # 纯函数，无 I/O

# 实时 worker 推荐入口：V 为 postprocess 后的网格顶点 (N,3)，bbox 取每轴 1%–99% 分位并外扩 0.03 m
shell = shell_from_state(planes, texplanes, V, trim=0.01, bbox_pad=0.03)   # 其余 kwargs 透传 build_shell
write_shell(out_dir, shell)                                                # 原子写 out_dir/shell.json
```

- `shell_from_state(planes, texplanes, V_or_bbox, *, trim=0.01, bbox_pad=0.03, **kw)`：`V_or_bbox` 为 `(N,3)` 顶点时用 `vertex_bbox(V, trim)`（每轴 q%/1−q% 分位，忽略 NaN/Inf 行）；为 6 元组或 `(2,3)` 时**原样使用**（不 trim）。`bbox_pad=0.03` 用于吸收「RANSAC 平面落在裁剪后顶点凸包外几毫米~2 cm」的情况（`build_shell` 自身默认 `bbox_pad=0.0`，干净 bbox 下角点即精确 bbox 坐标）。
- `vertex_bbox(V, trim=0.01) -> (6,) ndarray | None`。
- `write_shell(out_dir, shell) -> None`：`mkdir(parents=True, exist_ok=True)`，写 `shell.json.tmp` → `flush/fsync` → `os.replace`（Windows `PermissionError` 退避重试 8 次，最后兜底直接写并清理 tmp）；JSON 用紧凑分隔符、`ensure_ascii=False, allow_nan=False`。

返回 dict：

| 键 | 内容 |
|---|---|
| `quads` | 列表，见下表 |
| `bbox` | 归一化 bbox（未加 pad），6 个 float |
| `time` | `now` 或 `time.time()`，4 位小数 |
| `skipped` | `[{'scope':'plane'|'texplane'|'synthetic_ceiling'|'bbox','index':int|None,'reason':str,'detail'?:{...}}]` |
| `stats` | `planes_in, planes_used, tex_in, tex_parsed, tex_matched, tex_unused, quads, wall, floor, ceiling, ceiling_real, ceiling_synthetic, synthetic, textured, extended, untextured, skipped` |
| `version` | `1` |
| `bbox_pad`, `axis_tol` | 实际生效值 |
| `uv_convention` | 约定说明字符串 |

每个 quad：

| 字段 | 说明 |
|---|---|
| `plane_id` | 见上（int 或 str；唯一，含 `'synthetic_ceiling'`） |
| `index` | 输入 planes 下标；合成为 `None` |
| `src` | `'plane'` / `'synthetic'` |
| `kind` | 1 wall / 2 floor / 3 ceiling（已解析） |
| `kind_given`, `kind_source` | 原始合法 kind 或 None；`given/corrected/inferred/synthetic` |
| `synthetic` | bool |
| `n`, `d` | 朝室内的单位法向（4 位小数）与该法向下的平面偏移 |
| `corners` | `[[x,y,z]×4]`，世界坐标，室内看向逆时针 |
| `extent`, `area` | 面内两轴尺寸（m）与面积（m²） |
| `uv` | `[[u,v]×4]`，与 `corners` 同序；规范坐标（未翻转） |
| `uv_three` | `[[u, 1−v]×4]`，three.js 默认 `flipY=true` 直接用 |
| `uv_range` | `[[umin,umax],[vmin,vmax]]` |
| `extended` | 纹理超出 [0,1] 需 clamp-to-edge；无纹理恒 False |
| `tex` | 匹配的 `tex_*.png` 文件名或 `None` |
| `tex_id` | 匹配的 texplane id 或 `None` |
| `valid` | 匹配纹理的 `valid`（观测 texel 占比）或 `None` |
| `color` | 有纹理为 `None`；否则调色板 `[r,g,b]`（sRGB 0..1）：wall `[0.86,0.86,0.84]`、floor `[0.56,0.52,0.47]`、ceiling（含合成）`[0.82,0.82,0.80]` |

`skipped.reason` 一览：`bad_bbox / degenerate_bbox / bad_plane / bad_normal / missing_d / nonfinite / oblique / outside_bbox / too_small / duplicate / no_file / bad_basis / bad_bounds / low_valid / disabled / too_few_walls / unreasonable_bbox / degenerate`。

## 4. 自测

运行（相机可同时运行，脚本只读 `live/meta.json`、`live/mesh.bin`）：

```
%USERPROFILE%\anaconda3\envs\graduation-cu124-o3d\python.exe Relight\opt\shell\test_shell.py
```

**结果（最近一次完整运行）：`574 checks passed, 0 failed — ALL TESTS PASSED`**（Python 3.10.20 / numpy 2.2.6；`build_shell` 合成 5 平面房间平均 **~1.3–3 ms/次**（随系统负载波动），`shell.json` 约 3.5 KB，`write_shell` ~5 ms）。

### 4.1 合成房间 A：4 墙 + 地 + 无 ceiling，3 个部分纹理

bbox `(-2.10, -0.95, -0.10, 2.30, 1.70, 3.30)`；floor `y=1.65`；左墙 `x=-2.10`(tex_12)、右墙 `x=+2.30`(无)、后墙 `z=+3.30`(tex_11)、前墙 `z=-0.10`(无)；三个 tex 只覆盖墙/地的一部分。输出 `quads=6, skipped=[]`：

| plane_id | kind | tex | synthetic | extended | corners (世界坐标) | uv_range |
|---|---|---|---|---|---|---|
| 12 | wall | `tex_12.png` | F | **True** | `[-2.10,-0.95,-0.10] [-2.10,1.70,-0.10] [-2.10,1.70,3.30] [-2.10,-0.95,3.30]` | u `[-0.033,1.100]`, v `[-0.065,1.087]` |
| 1 | wall | None（灰 `[.86,.86,.84]`） | F | False | `[2.30,-0.95,3.30] [2.30,1.70,3.30] [2.30,1.70,-0.10] [2.30,-0.95,-0.10]` | `[0,1]×[0,1]` |
| 11 | wall | `tex_11.png` | F | **True** | `[-2.10,1.70,3.30] [2.30,1.70,3.30] [2.30,-0.95,3.30] [-2.10,-0.95,3.30]` | u `[-0.261,1.652]`, v `[-0.194,1.278]` |
| 3 | wall | None | F | False | `[-2.10,-0.95,-0.10] [2.30,-0.95,-0.10] [2.30,1.70,-0.10] [-2.10,1.70,-0.10]` | `[0,1]×[0,1]` |
| 13 | floor | `tex_13.png` | F | **True** | `[-2.10,1.65,-0.10] [2.30,1.65,-0.10] [2.30,1.65,3.30] [-2.10,1.65,3.30]` | u `[-0.088,1.206]`, v `[-0.029,0.971]` |
| `synthetic_ceiling` | ceiling | None（`[.82,.82,.80]`） | **True** | False | `[-2.10,-0.95,3.30] [2.30,-0.95,3.30] [2.30,-0.95,-0.10] [-2.10,-0.95,-0.10]` | `[0,1]×[0,1]` |

`stats`: `wall=4, floor=1, ceiling=1, ceiling_synthetic=1, textured=3, extended=3, untextured=3, tex_matched=3`。
后墙 `uv` 逐角：`[[-0.2609,1.2778],[1.6522,1.2778],[1.6522,-0.1944],[-0.2609,-0.1944]]`，与手算 `(x+1.5)/2.3, (y+0.6)/1.8` 一致；`uv_three` 的第二分量为 `1−v`。左右墙 `tex_12` 只配给带 `pid=12` 的左墙（右墙得到调色板色），后墙/前墙同理——一对一 + pid 优先生效。

### 4.2 其它用例（全部通过）

- **B 缺失/为 0 的 kind**：5 个平面全部去掉/置 0 `kind` → 仍 6 quads（4 wall inferred、floor `y=1.65` 在下半区 inferred、合成 ceiling）；非单位法向 `[0,2,0], d=-2·YF` 正确归一化。
- **C 错误 kind**：floor 谎报 `kind=3` → 被改正为 floor（`kind_source='corrected'`,`kind_given=3`），无真实 ceiling → 自动合成；竖直墙谎报 `kind=2` → 改正为 wall。
- **D 真实 ceiling（`y=-1.0, kind=3`）**：6 quads，无合成；ceiling `synthetic=False, kind_source='given'`，`tex_13.png`（kind 2）仍归 floor 不归 ceiling，未贴图 ceiling 得 `[0.82,0.82,0.8]`；`ceiling_real=1, ceiling_synthetic=0`。
- **E 边界**：斜平面(`max|n|=0.6`,`oblique`)、远在 bbox 外的平面(`outside_bbox`)、零法向(`bad_normal`)、NaN `d`(`nonfinite`)、缺 `d/cen`(`missing_d`)、`'garbage'/None`(`bad_plane`) → 全进 `skipped` 且 JSON 合法；坏 bbox（1e-8 盒 / None / 长度 3 / NaN）→ 空 quads + `scope='bbox'`；仅 1 面墙 → 不出合成 ceiling（`too_few_walls`）；`allow_synthetic_ceiling=False` → 5 quads + `disabled`；44 m 宽荒诞 bbox → 不合成（`unreasonable_bbox`）；`min_wall_extent=5.0` → 墙全 `too_small`，仅剩 floor，无合成；近共面重复平面（2 cm、1° 偏差）→ `duplicate`，保留带纹理/带 pid 的跟踪墙（重复项在前也能被更优者替换）；**紧凑 5 元组**与完整 dict 输出 corners/uv/纹理归属逐项一致；坏 texplane（空 file/bad_basis/bad_bounds/valid=0/low_valid）跳过且不匹配；可选 `d` 距离校验（d=-3.30 接受，d=-6.0 拒绝）。
- **F `shell_from_state` + 离群顶点**：0.3% 顶点甩到 ±30 m，`trim=0.01` bbox 仍贴合房间（`trim=0` 会被撑爆）；floor 平面放到裁剪 bbox `ymax+0.01 m`（在凸包外）→ `bbox_pad=0` 会 `outside_bbox` 丢掉，默认 `bbox_pad=0.03` 找回 → 6 quads（4 墙+地+合成顶在 `ymin−0.03`，与墙顶相接）；显式 bbox、`(2,3)` bbox 原样接受。
- **G `write_shell`**：自动建目录、返回 None、内容 `json.loads` 与 shell 完全相等、无 `.tmp` 残留、可原子覆盖。
- **I 倾斜但主轴主导的墙**（`n≈[0.995,0,0.105]`，约 6°）：正确输出 7 quads，角点严格在斜面上（`|n·c+d|<1e-3`，也满足原平面方程）；矩形在一个边角比 bbox 外伸 8.6 cm（外接矩形的固有属性，见局限）；tex id 改名为 0/1/2 与未贴图平面下标冲突时 `plane_id` 自动变为 `[1,'plane_1',0,3,2,'synthetic_ceiling']` 全唯一，几何/UV 不变。

### 4.3 实时状态只读 smoke（`live/meta.json` + `live/mesh.bin`，扫描器同时在跑）

某次快照 `frames=936, verts=78127, planes=5, texplanes=6`（`meta['planes']` 是紧凑 5 元组，`texplanes` 来自 `text.export`）：耗时 **10.5 ms**（含读文件、解析 7.4 MB 级 mesh.bin 顶点），输出 `quads=6`：**4 面墙(`tex_01/04/05/06`) + 1 地面(`tex_03`) + 1 合成天花板(`synthetic_ceiling`, `[0.82,0.82,0.8]`)**，`textured=5, extended=5, untextured=1, skipped=[]`，全部角点共面性/四舍五入/JSON 断言通过。另一次较早快照 `planes=3` 只有 1 面墙 + 2 个 floor（其中一个 `kind=3→corrected` 为 floor），因 wall 数 <2 未合成天花板（`too_few_walls`），输出 3 quads、全部带纹理。实时文件每次发布都在变，脚本对每种状态只做不变量校验、不写死数量。

## 5. Viewer / worker 集成建议（给 lead；我未改这些文件）

### 5.1 worker 侧（`live_scan.py`，约 2 行 + 1 个 import）

`serve.py` 是 `Relight/` 根目录的静态服务器，因此 `live/shell.json`、`live/tex_XX.png` 直接可 GET。在 worker 发布路径里已有 `snap['texplanes'] = last_meta.get('texplanes', [])`（`write_rlm` 之前）插入：

```python
import live_shell                                   # 文件顶部，与 live_texture / live_ao 并列
...
try:
    _sh = live_shell.shell_from_state(planes, snap['texplanes'], V)   # 完整 planes(带 pid) + 后处理后的 V
    live_shell.write_shell(out_dir, _sh)                              # 原子写 live/shell.json
except Exception:
    traceback.print_exc()
```

- 放在 worker 而不是主进程：`planes` 是 `classify_mesh` 的完整 dict（带 `pid`，纹理一对一最稳），`V` 已有；实测函数本体 1–3 ms，相对每 ~0.86 s 一次发布可忽略。若放在 `text.match` 之后、`last_meta['texplanes']` 更新之后更好（本帧刚导出的纹理）。主进程也可：只需 `import live_shell` 并在 `snap['planes']` 处调用（但那时只有紧凑行，没有 pid）。
- 自动复位时 worker 会清空 `last_meta['texplanes']=[]`；shell 会退化为无纹理调色板（或几何不足时 `quads=[]`），viewer 要能处理空列表并隐藏外壳。
- 可选：只在 shell 内容变化时写（比较 `quads` 的 hash）以省去浏览器重复拉纹理，见 5.2。

### 5.2 viewer 侧（`live_viewer.html`，约 50 行）

约定：`tex_*.png` 是 1 cm/px 的平面照片（RGBA，alpha=已观测 texel 掩码，但 RGB 在未观测处已被 export 填充模糊/均值色）；UV 用我们给出的 `uv_three`（默认 `flipY=true`）+ **ClampToEdgeWrapping**；纹理主色 `SRGBColorSpace`、`LinearFilter`、不要 mipmap（NPOT 安全）。注意现有 `loadTex()` 设的是 `RepeatWrapping`——**外壳纹理不要用它**，单独写一个 clamp 版加载器。

```js
// ---- online parametric room shell (live/shell.json) ----
let shellGroup = null, shellStamp = -1, shellBusy = false;
const shellTexLoader = new THREE.TextureLoader();
function disposeShell() {
  if (!shellGroup) return;
  scene.remove(shellGroup);
  shellGroup.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); }
  });
  shellGroup = null;
}
function loadShellTex(file, stamp) {
  const t = shellTexLoader.load('live/' + file + '?t=' + stamp);
  t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping;   // uv 超出 [0,1] 时拉伸边缘像素
  t.colorSpace = THREE.SRGBColorSpace;
  t.minFilter = THREE.LinearFilter; t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = false;
  // t.flipY 默认 true -> 直接用 uv_three=(u,1-v)；若设 false 则用 uv
  return t;
}
function buildShell(sh) {
  const grp = new THREE.Group(); grp.name = 'roomShell';
  for (const q of sh.quads) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(q.corners.flat(), 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute((q.uv_three || q.uv).flat(), 2));
    g.setIndex([0, 1, 2, 0, 2, 3]);               // corners 已从室内看逆时针；DoubleSide 两面都渲染
    g.computeVertexNormals();
    const matOpt = {
      side: THREE.DoubleSide, transparent: false, depthWrite: true, depthTest: true, toneMapped: false,
      polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2,   // 让真实照片网格压在壳前面，避免共面 z-fighting
    };
    let mat;
    if (q.tex) {
      mat = new THREE.MeshBasicMaterial(Object.assign({ map: loadShellTex(q.tex, sh.time) }, matOpt));
    } else {
      const c = q.color || [0.82, 0.82, 0.80];
      mat = new THREE.MeshBasicMaterial(Object.assign({ color: new THREE.Color().setRGB(c[0], c[1], c[2]) }, matOpt));
    }
    const m = new THREE.Mesh(g, mat);
    m.renderOrder = -2;                           // 在 underMesh(-1)/真实网格之前画，只填真实网格没覆盖的地方
    m.castShadow = false; m.receiveShadow = false;
    grp.add(m);
  }
  return grp;
}
async function updateShell(force) {
  if (shellBusy) return; shellBusy = true;
  try {
    const r = await fetch('live/shell.json?t=' + Date.now(), { cache: 'no-store' });
    if (!r.ok) { disposeShell(); return; }
    const sh = await r.json();
    if (!force && sh.time === shellStamp) return;
    shellStamp = sh.time;
    disposeShell();
    if (sh.quads && sh.quads.length) {
      shellGroup = buildShell(sh);
      shellGroup.visible = (mode !== 'c' || orbitMode);   // c 相机透传模式不显示；r/v/t/orbit 显示
      scene.add(shellGroup);
    }
  } catch (e) { /* ignore */ } finally { shellBusy = false; }
}
```

接线建议：
1. `poll()` 里 `liveMeta = m;` 之后：`if (performance.now() - lastShellPull > 900) { lastShellPull = performance.now(); updateShell(); }`（约 1 s 一次；每次重建会重新加载最多 6 张 tex PNG，故不要每个 250 ms poll 都重建；想更省可在 worker 侧只在 `quads` 变化时写并保持 `time` 不变）。
2. `onModeChange()`/`rebuild()` 里同步可见性：`if (shellGroup) shellGroup.visible = (mode !== 'c' || orbitMode);`（c 模式相机真帧已覆盖全屏，不需要壳）。
3. **alpha 坑（重要）**：`t` 模式现有平面纹理用 `alphaTest:0.5` 让未观测 texel 透出下层照片网格。外壳**不要**加 `alphaTest`：我们的延展区经 clamp-to-edge 取到的边缘 texel 很可能 alpha=0（未观测），会整块被裁掉变回空洞。推荐 `transparent:false`（忽略 alpha，直接用 RGB；export 已把未观测填成模糊/均值色），延展边呈现柔和的中性延展色而不是黑/白洞。若一定要保留 alpha 语义，用自定义 shader：`mix(vec3(q.color), tex.rgb, tex.a)`。
4. `r` 模式是 `MeshStandardMaterial` + 灯光/AO：外壳是 `MeshBasicMaterial`，在 r 模式下呈均匀无光照的照片/调色板色；若希望受光可把 `MeshBasicMaterial` 换成 `MeshStandardMaterial({map/color, roughness:0.95, side:DoubleSide, ...})`，`r` 模式下外壳会接收阴影/灯光（`receiveShadow=true`），但需自己决定是否替换（当前建议先只用 basic，避免影响已有评分）。
5. 刷新时务必 `dispose()` 旧几何/纹理（上面 `disposeShell` 已处理），否则 1 Hz 重建会泄漏 GPU 纹理。tex 图片由 `cv2.imencode(...).tofile` 非原子写出，极端情况下拉到半张 PNG 会加载失败；下一次刷新自愈，可加 `onError` 清缓存。

## 6. 局限与诚实边界

1. **未做端到端浏览器渲染验证**：我的写权限仅限 `live_shell.py / test_shell.py / g3_shell.md`，未改 viewer/worker、未截图；上述 JS 片段按现有 `live_viewer.html`（`three.js`、`loadTex`、`buildTexGeometry` 的 `1−v`、`underMesh.renderOrder=-1`、`mode==='c'` 隐藏窗口/裙线层）编写，仍需 lead 接线后肉眼/截图确认遮挡、颜色与 z-fighting。`r` 模式下未受光是已知取舍。
2. **texplane 无平面偏移 `d`**：`live_texture.export` 只给 `id,kind,file,w,h,valid,e1,e2,lo,hi`，不含 `d`/`cen`/原始平面。匹配只能靠 `e1×e2` 法线 + `pid`；对于近似平行、同向/反向法线的两堵墙（如相对墙）或 floor/ceiling，完整 `planes` 时 `pid==id` 能稳配；若调用方只传 `meta['planes']` 紧凑行（无 pid），则依赖法线倾角差异 + kind/valid 微加分的一对一贪心，极端对称时可能互换纹理。支持可选 `d`/`cen` 字段做距离校验，但现有导出不写。
3. **texplanes 多于 planes 时**（滞回保留、当前 classify 没找到的平面）：无偏移无法把它放回世界，直接忽略（`tex_unused`，不报错）。实时早段只有 1–3 个平面时，外壳只能覆盖已检测到的朝向，缺失的墙不会有四边面（不是万能的房间补全）。
4. **斜平面**（`max|n_i| < 0.9`，约 >26° 倾离主轴）跳过，不延展；`0.9–1.0` 的倾斜面按一般化裁剪输出贴合该平面的外接矩形，可能在一个角略微伸出 bbox（测试 I 中 6° 倾斜外伸 8.6 cm，仍是 4 角矩形 + 平面内 uv 精确的代价）。
5. **合成天花板是 bbox 顶面的水平中性色平面**（`ymin−pad`），不是真实天花几何/纹理：真实天花板更高或更低、有吊顶/灯槽时无法知道；bbox 高度受当前网格可见范围限制（没扫到的上方不算入，除非顶点已到那里）；若 bbox 高度 <0.3 m 或横向 <0.5 m 或单边 >20 m 会拒绝合成并记 `unreasonable_bbox`。未做「墙顶附近纹理均值采样」——保持纯函数零 I/O，且避免错误纹理被拉伸到整个天花。
6. **bbox 由当前可见网格决定**：相机没扫到的右墙/天花本身撑不出 bbox，外壳是"把已见朝向延展到已见范围"，不是无中生有恢复未知房间尺寸；自动复位后网格/平面跳变，外壳随之跳变（与实时网格同步）。
7. **drift/噪声数据**：实时漂移时平面可能自相矛盾（测试中曾见 `kind=3` 平面落到下半空间、同一时刻两个近似水平面高度仅差 0.16 m）；本模块会按几何改 kind 并如实输出/去重，但不修 SLAM/TSDF，外壳观感上限受平面质量约束；`kind` 的中线判定对「室内中部的水平面（桌面）」会推断成 floor/ceiling（已用 ±8% 高度带保守处理，但仍有误分可能）。
8. **性能**：`build_shell` 合成房间约 1.3–3 ms/次（纯 Python/numpy，小数据量），`write_shell` ~5 ms 含 fsync+retry；实时 smoke 的 10.5 ms 含读 7 MB 级 mesh.bin（仅测试脚本读取，worker 内调用不需要读文件）。浏览器每次 `shell.time` 变化会重新拉最多 6 张 PNG，建议 1 s 节流或 worker 侧仅内容变化时写。
9. **未触碰**：未改 `live_scan.py / live_viewer.html / live_texture.py / live_ao.py / NOTES.md`，未开相机，未 kill/重启任何进程；只新建了上述 3 个文件。
