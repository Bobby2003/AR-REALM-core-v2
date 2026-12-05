# 抽离说明（v2）

## 基准路径

| 角色 | 路径 |
|------|------|
| **唯一权威源** | `C:\Users\Bobby2003\Desktop\杂项文件夹\end\Graduation-Project` |
| **本抽离结果** | `C:\Users\Bobby2003\Desktop\杂项文件夹\end\AR-REALM-core-v2` |
| **有问题的旧抽离** | `C:\Users\Bobby2003\Desktop\杂项文件夹\end\AR-REALM-core`（保留对照，未在其上修补） |

## 旧 `AR-REALM-core` 诊断出的主要问题

相对源 `Graduation-Project/ALL` 对比后，旧目录**不是干净镜像**，主要问题：

1. **业务代码被改写**（SHA 不一致）：`Center_pipeline.py`、`ARapp/center_bridge.py`、`PCAC/orbbec_sdk.py`、`Pointcloud2mesh/config.py`、`Material/material_engine_adapter.py`、`test_center_api.py` 等与源分叉。
2. **掺入源中不存在的实验/重构文件**：如 `Pointcloud2mesh/mapping/realm_model_v2.py`、`tsdf_backend.py`、`tracking/realm_stitch_v2.py`、`scheduling/*` 等；另有大量根级 `test_*.py`、`_legacy/`、整理用 `docs/`。
3. **文档与入口被「原地整理」**：根级 `scripts/`、`.env.example`、重写过的 README 等，容易让人以为是源结构；与「只抽核心可跑代码」目标混淆。
4. **风险**：在已改码树上继续修补 → 半残、与 Graduation-Project 行为不一致。

v2 策略：**新建目录 + robocopy 从源完整复制**，不做业务改码。

## 已保留（已复制）

| 源路径 | 新路径 | 备注 |
|--------|--------|------|
| `...\ALL\ARproject\` | `...\AR-REALM-core-v2\ALL\ARproject\` | 排除 `__pycache__`、`db.sqlite3` |
| `...\ALL\Pointcloud2mesh\` | 同结构 | 排除 `__pycache__`、`log\` 内容；保留空 `log/`、`model/` |
| `...\ALL\PCAC\` | 同结构 | 含 `Camera driver` DLL；排除 `__pycache__`、`.accelerate` |
| `...\ALL\MeshFix\` | 同结构 | 排除 `outputs_realtime` 内容；保留空目录 |
| `...\ALL\Material\` | 同结构 | 含 PBR `1/` `2/` `3/`；排除 `outputs` 内容；保留空目录 |
| `Center_pipeline.py` | 同名于新 `ALL\` | 与源哈希一致 |
| `openni_process_runtime.py` | 同名 | 一致 |
| `test_center_api.py` | 同名 | 一致 |
| `Center_API说明.md` | 同名 | 一致 |

## 剔除清单

| 路径 / 类别 | 原因 |
|-------------|------|
| `Graduation-Project\text\` | Benchmark / 大体量（约 1.4GB+），非产品最小依赖 |
| `Graduation-Project\Talex\` | 论文 |
| `Graduation-Project\word\`、根下媒体/输出目录（`3d_*`、`orbbec_*`、`r200_*` 等） | 杂项输出 / 非核心 |
| `ALL\scripts\` | 开题/答辩/论文生成脚本 |
| `ALL\docs\defense_diagrams\` | 答辩配图 |
| `ALL\` 根目录 PDF/DOCX 等 | 非代码 |
| 各包 `__pycache__`、`*.pyc` | 可再生 |
| `Pointcloud2mesh\log\` 内日志 | 运行产物 |
| `Material\outputs\`、`MeshFix\outputs_realtime\` 内文件 | 可再生输出 |
| `ARproject\db.sqlite3` | 本地库文件；产品配置为 MySQL |
| `PCAC\...\ .accelerate` | 缓存 |
| 工作区外 `librealsense` 等 | 不拷 |
| 旧 `AR-REALM-core` 中后加实验文件 / `_legacy` / 整理脚本 | 刻意不迁入 |

## 相对旧版修了什么

- **恢复与源一致的业务文件**（关键入口哈希对齐 Graduation-Project）。
- **去掉旧树掺入的实验模块与后加测试**，避免 import/行为分叉。
- **不在半残旧目录上打补丁**；交付为独立 `AR-REALM-core-v2`。
- **复制更完整可靠**：robocopy + 关键文件存在性 / SHA / DLL 数核对；运行所需空目录已建。

## 相对 import 约定（未改）

- `center_bridge.py` → `parents[2]` = `ALL` → `import Center_pipeline`
- `Center_pipeline` → 动态导入同级 `Pointcloud2mesh`，并 `from MeshFix...` / `from Material...`
- `PCAC.orbbec_sdk` ↔ `openni_process_runtime`、相对 `Camera driver`

## 自检结果（抽离时）

| 检查项 | 结果 |
|--------|------|
| 关键入口文件存在 | 通过（`manage.py`、`Center_pipeline.py`、`orbbec_sdk.py`、`pipeline_api.py`、slim adapter、material adapter、API md） |
| 关键 `.py` 与源 SHA | 一致（抽样：Center / bridge / orbbec / config / Material adapter） |
| Camera driver `*.dll` | 源与 v2 均为 7 |
| 关键模块 AST 可解析 | 通过 |
| `center_bridge` → `ALL` 树内路径 | 指向本树 `AR-REALM-core-v2\ALL`，子包齐全 |
| 源内「关键扩展」相对缺失 | 0（已排除日志/输出/sqlite 后） |

## 剩余缺口

1. **依赖清单**：产品树无官方 `requirements.txt`（仅 `text/` 下有一份偏 benchmark）；根目录 `requirements.txt` 为**根据 import 推断**，需按本机环境验证（尤其 Open3D CUDA）。
2. **硬编码配置**：`ARproject/ARproject/settings.py` 含开发用 `SECRET_KEY`、MySQL `root`/`123456`、部分局域网 `ALLOWED_HOSTS`——源如此，抽离未改；生产前必须外置。
3. **运行环境**：需本机 MySQL、可选 Orbbec 硬件与 OpenNI DLL 加载路径；无相机时完整 `start_pipeline` 可能失败。
4. **未做端到端跑通**：本任务仅做结构抽离与静态自检，未在本机执行 migrate / 真机扫描。
5. **MeshFix 旁路实现**：源内仍有非 slim 的多份 pipeline；产品主路径用 slim，其余保留以便对照，未做删减改码。
