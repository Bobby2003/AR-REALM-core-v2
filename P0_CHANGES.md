# P0_CHANGES — 2026-11-15 质量/速度 P0 改造记录

> 实施时间：2026-11-15 21:45–21:56（UTC+8）
> 依据：[`QUALITY_SPEED_AUDIT.md`](QUALITY_SPEED_AUDIT.md) 第 5 节 P0 清单
> 备份位置：`temp/p0_backup_20261115_2150/`（改动前的 7 个文件，按 `路径__文件名` 平铺）
> 原则：不改算法语义；全部改动可用环境变量或还原备份回退；不碰 `mapper.py`（用户当时正在编辑）。

---

## 一、改了什么

| # | 文件 | 改动 | 对应 P0 |
|---|---|---|---|
| 1 | `ALL/Center_pipeline.py` | `export_white_mesh` 默认改 **PLY**（`CENTER_WHITE_FORMAT=obj` 可回退），写失败抛异常而不是静默 | P0-1 |
| 2 | `ALL/Center_pipeline.py` | **白模导出移到"材质变化 ≥10%"门之后**：不足 10% 的 revision 不再写白模、不跑 MeshFix/Material | P0-1/P0-4 |
| 3 | `ALL/Center_pipeline.py` | 抽稀目标 **150,000 → 60,000 面**（`CENTER_WORKER_MAX_TRIANGLES` 可调）；抽稀结果同时发布为前端预览网格 | P0-2 |
| 4 | `ALL/Center_pipeline.py` | MeshFix 改 `save_files=False`，由 Center 统一写 **一份 PLY**（版本 + latest），删除 adapter 内部的双写 OBJ | P0-3 |
| 5 | `ALL/Center_pipeline.py` | worker 加**冷却**（默认 15 s，`CENTER_WORKER_COOLDOWN_SEC`）+ 最小间隔 8 s（`CENTER_WORKER_MIN_INTERVAL_SEC`）+ 单轮预算 30 s（`CENTER_WORKER_BUDGET_SEC`，超预算打 `[WORKER][WARN]`） | P0-4 |
| 6 | `ALL/Center_pipeline.py` | 新增 `publish_preview_mesh` / `_preview_payload_for`：`latest-mesh` 直接下发 worker 抽稀后的网格（约 3–4.5 万顶点），带签名缓存；无预览时回退原全量逻辑 | P0-5 |
| 7 | `ALL/Center_pipeline.py` | `latest-mesh` 支持 `known_version`：版本没变只回 `not_modified`（实测 **304 B**，原来 8.85 MB） | P0-5 |
| 8 | `ALL/Center_pipeline.py` | 开始新一轮建模 / Stop-and-Clear 时清空预览网格 | P0-5 |
| 9 | `ALL/Pointcloud2mesh/rendering/renderer.py` | 删除无效的 `reset_bounding_box()` 调用（该版本 Visualizer 无此方法，每 200 轨迹点抛一次异常被吞，日志刷 warning） | P0-6 |
| 10 | `ALL/Pointcloud2mesh/rendering/renderer.py` | 轨迹摘要打印 30 帧 → 120 帧（`[RENDER][STATUS]` 保留 30 帧，诊断需要） | P0-6 |
| 11 | `ALL/ARproject/static/js/center-realtime-mesh.js` | 显式传 `max_vertices=60000`；轮询带 `known_version`；处理 `not_modified` | P0-5 |
| 12 | `ALL/ARproject/ARapp/views.py` | `latest-mesh` 解析 `known_version` 并透传 | P0-5 |
| 13 | `ALL/ARproject/ARapp/center_bridge.py` | `get_latest_mesh_snapshot(max_vertices, known_version)` 透传 | P0-5 |
| 14 | `ALL/ARproject/templates/realm.html` | JS 缓存戳 `?v=20260522mirror` → `?v=20261115p0`（否则浏览器仍加载旧 JS） | P0-5 |
| 15 | `一键启动.bat` | `paths`/退出汇报：白模（`Pointcloud2mesh/model/white_latest.*`）与精修网格（`MeshFix/outputs_realtime/*.ply`）分开显示；`help` 补上 P0 新增的 5 个环境变量 | P0-1/3 |

新增环境变量（都带默认值，不设即按新默认行为）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `CENTER_WHITE_FORMAT` | `ply` | 白模落盘格式；`obj` 回退旧行为 |
| `CENTER_WORKER_MAX_TRIANGLES` | `60000` | 送 MeshFix/Material 的网格面数上限 |
| `CENTER_WORKER_MIN_INTERVAL_SEC` | `8` | worker 轮询最小间隔 |
| `CENTER_WORKER_COOLDOWN_SEC` | `15` | 一轮后处理跑完后的冷却时间 |
| `CENTER_WORKER_BUDGET_SEC` | `30` | 单轮预算，超出打 warning |

---

## 二、实测收益（本机 conda 环境，2026-11-15 21:5x）

| 场景 | 改前 | 改后 | 说明 |
|---|---|---|---|
| 白模写盘（19.2 万面 / 30.6 MB） | OBJ **4.81 s**（6.6 MB/s） | PLY **0.06 s** | 实测；PLY 写 50 万面也只要 0.11 s |
| 白模写盘（50 万面 / 74.7 MB） | OBJ 约 11–16 s | PLY **0.11 s** | 同上 |
| 白模双份（版本+latest） | 写 + copy 两份 OBJ | 写 0.1 s + copy 0.01 s | copy 本身不是瓶颈，慢的是 OBJ 文本写 |
| 抽稀（19.2 万面→6 万面） | — | **1.34 s** | 目标从 15 万面降到 6 万面，耗时基本持平 |
| 抽稀（50 万面→6 万面） | 6.52 s（→15 万面） | **5.17 s**（→6 万面） | 输出更小、还略快 |
| MeshFix（15 万面输入，含双写） | core P50 2.54 s / elapsed P50 **5.51 s** | — | 历史 meta 基准 |
| MeshFix（6 万面输入，`save_files=False`） | — | core **0.30 s** / elapsed **0.35 s** | 面数降 60% + 去掉双写与重复转换 |
| Material 预览网格 payload | 全量 27 万顶点 → 永远 `MESH_TOO_LARGE` | 4.3 万顶点 / 8.85 MB，构建 11–15 ms | 前端终于能收到实时网格 |
| 稳态轮询流量（0.8 s/次） | 每次 8.85 MB（≈11 MB/s） | 版本未变 **304 B** | `known_version` 短路 |
| 后处理触发 | 每 5 s 检查、跑完 0.2 s 又开跑（连轴转） | 8 s 间隔 + 15 s 冷却；不足 10% 变化不启动 | 给 tracker/mapper 让 CPU/磁盘 |
| 渲染 warning | 每 200 轨迹点抛 `reset_bounding_box` AttributeError | 不再抛 | 日志干净 |

> 单轮后处理（白模+MeshFix）预计从 10~20 s 降到 **6~7 s**（抽稀 1.3–5.2 s + MeshFix 0.35 s + PLY 0.1 s），Material（4.6–33 s）仍是最大项但不在本次范围。

---

## 三、验证记录

```text
py_compile  Center_pipeline.py / renderer.py / center_bridge.py / views.py   OK
node --check center-realtime-mesh.js                                        OK
Django: cd ALL\ARproject && python manage.py check                          "no issues"
```

离线功能验证（不启动相机）：

| 检查 | 结果 |
|---|---|
| `export_white_mesh` 产 PLY，可被 Open3D 读回，面数一致 | ✅ |
| `publish_preview_mesh` → payload `source=preview`、含 vertices/indices | ✅ |
| 同版本二次请求命中缓存（`from_cache=True`） | ✅ |
| 新 preview → version+1，返回完整 payload | ✅ |
| `max_vertices=100` → `too_large=True` | ✅ |
| `known_version == 当前` → `not_modified=True`、304 B、无 mesh | ✅ |
| `known_version` 为旧值 → 返回完整 payload | ✅ |
| worker 默认值 8 s / 60,000 面 / 15 s / 30 s | ✅ |
| 无 pipeline 时 `worker.process_once()` 安全返回 | ✅ |

---

## 四、没做的（明确延后）

1. **`mapper.save_mesh` 的 `white_final.obj`**：停止时仍写 OBJ（232 MB 实测约 35–45 s）。`mapper.py` 当时正在被编辑（21:34），本次未动。建议下次把它也改 PLY。
2. **Material 导出 4.6–33 s**：`_export_material_files` 每版重写 scene+segments 并用 `rmtree` 重建 `latest/`；属于 P1/P2（只重导变化段、原子 rename、后台清理）。
3. **integrate 慢的诊断**（P95 461 ms / max 3 s）：需要真机 profiling（`mapper.last_integrate_breakdown` 已有细分字段），本次只列假设不动代码。
4. **Material 引擎常驻**：实测重建只要 0.17 s，不做。
5. **`[RENDER][STATUS]` 精简**：保留完整 profile 以兼容既有日志分析脚本，只降了轨迹摘要频率。
6. **`mapping_queue` drop-oldest / mesh 双缓冲**：属于 P2 结构性改造。

---

## 五、回滚方式

1. 停止管线 → 用 `temp/p0_backup_20261115_2150/` 里对应文件覆盖回去（文件名 `ALL__...py` 对应原路径，`一键启动.bat` 同名）。
2. 只回退白模格式（其他改动保留）：设 `CENTER_WHITE_FORMAT=obj`。
3. 只回退后处理节流：设 `CENTER_WORKER_COOLDOWN_SEC=0`、`CENTER_WORKER_MIN_INTERVAL_SEC=5`。
4. 只回退抽稀目标：设 `CENTER_WORKER_MAX_TRIANGLES=150000`。
5. 回退后**重启进程**（Center 是进程内单例，Django 必须重启）。前端改过 JS/模板：浏览器强刷即可。

---

## 六、真机首次验证（21:59:04–21:59:28，用户执行）

| 观测 | 值 | 结论 |
|---|---|---|
| 白模 | `white_v0001.ply` / `white_latest.ply` **4.5 MB**，21:59:14 落盘 | PLY 路径生效（旧版同场景是几十 MB OBJ） |
| 精修 | `refined_v0001.ply` / `refined_latest.ply` **2.2 MB**，21:59:17 落盘 | `save_files=False` + 单写 PLY 生效；白模→精修只隔 3 s |
| 运行时长 | 24 s（101 tracking 帧 / 70 集成帧） | 无 Traceback、无 `[WORKER][WARN]`（未超 30 s 预算） |
| 帧率 | tracking **4.15 fps**、mapping **3.18 fps** | 对比 20:38 那轮（3.21 / 1.73）：mapping 明显提升 |
| 日志异常 | `[RENDER] camera trail update failed` 不再出现 | `reset_bounding_box` 修复生效 |
| integrate 拆解 | `tex_ms=77.9 ms` 占 integrate（89 ms）的 **87%**，`vbg_ms=6.5`、`kf_ms=3.9` | 新发现：TSDF integrate 的主要成本是**纹理集成**，是下一轮优化首选 |

---

## 七、注意事项

- 工作区无 git，本次改动以备份目录为准；`_backup_2026*` 惯例同样适用。
- 旧 `white_vNNNN.obj` / `refined_*.obj` 仍留在目录里，不会被删；新产物才是 `.ply`。
- `get_white_model_file()` 返回的路径扩展名会变成 `.ply`（Django 未暴露该接口，`test_center_api.py` 只检查 Path 类型）。
- `一键启动.bat paths` 已改为找 `*.ply`；若你更习惯 OBJ，设 `CENTER_WHITE_FORMAT=obj` 后 bat 的 paths 会找不到新文件（可改回 `*.obj`）。
- 前端 `center-realtime-mesh.js` 的缓存戳已升到 `20261115p0`，`realm.html` 已同步；部署到其他机器时记得一起改。
