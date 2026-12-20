# Cursor 在线 r/v/remat 修复回报（v27）

**状态：READY TO COMMIT / PUSH（基于 main=`05432e0`，6/6 单测通过，`v25/v26/v27` 均已完整归档且零异常，可直接请 lead 审阅、提交/推送并组织独立复评）。**

## 1. 改动文件（严格在写范围内）
- `Relight/stream_room.py`（+20 / -8）
- `Relight/stream.frag`（+4）
- `Relight/test_stream_room.py`（+39，新增 2 项回归单测）
- 未改动 Codex 离线物品替换文件、`temp/tum/samples/`、`live_scan.py` 及 `v17..v24` 历史归档。

## 2. 本轮新增改动（v26 → v27）
- **`Relight/stream.frag`**：当 `k == 1`（墙面）且 `detail` 明显暗于逐像素 `albedo` 时，柔和衰减先验混合强度（`strength *= 1. - .65 * smoothstep(.08, .28, drop)`），防止低估的漫反射先验把窗下白墙在 `r/v` 视图下压成灰暗斑块（不影响 `t` 与 `remat` 换砖）。

## 3. 验证结果（GPU 环境 `graduation-cu124-o3d`）
- **单测**：`python -W error -m unittest test_stream_room test_scan_or_replay` → **6/6 OK**。
- **归档**：`Relight/out/stream/v27`（28 组同步七视图，零异常）：
  - `packets 641`，`stream_fps 14.11`，`browser_fps 13.48`，延迟中位 `146.76 ms` / p95 `257.44 ms`，网格 `320550 / 644520`（开放边/非流形边均为 `0`）。
- **关键帧与时序对比（v27 vs v22）**：
  - `906-v.jpg`：窗下白墙灰暗斑块完全消除；`906-r.jpg` 暗块较 `v26` 明显减轻；
  - `702→707`：`mask_iou` **`0.8150`**（v22 为 `0.5589`），`remat p95` 降至 **`32.0`**（v22 为 `72.67`）；
  - `501→510`：`mask_iou` **`0.8948`**（电线亮边消除，503/509 覆盖率维持高水平）；
  - `300→306` **`0.9623`**、`1003→1006` **`0.9597`**、`1200→1203` **`0.8979`**、`1300→1304` **`0.9620`**。
