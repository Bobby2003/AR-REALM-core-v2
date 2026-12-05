# Pointcloud2Mesh（第二步：点云转模型）

在第一步（`tree/RealtimePointcloud`：点云采集与清洗）基础上，完成**点云转模型**：

```
清洗后的深度/点云 + 位姿
  -> TSDF 融合（VBG/CUDA，voxel 0.02）
  -> Marching Cubes 网格提取
  -> 白模导出（PLY，Y-up）
  -> 可选 MeshFix 平面精修 / 预览
```

参考老版本：`C:\Users\Bobby2003\Desktop\ALL\Pointcloud2mesh`（老版，CPU TSDF、参数需要重新调）。
完整的算法与参数清单见 `ANALYSIS_算法与参数.md`。

## 已完成（第一版可运行）

| 步骤 | 内容 | 状态 |
|---|---|---|
| 1 | 参数/算法梳理（老版全部参数 + 算法 + 问题清单） | ✅ ANALYSIS_算法与参数.md |
| 2 | config.py：640x400 内参 + depth_trunc 20m + TSDF/ICP 实测参数 | ✅ |
| 3 | 跟踪：cpu_rgbd 多尺度 ICP（复用工作区新版） | ✅ |
| 4 | TSDF 融合：VBG/CUDA（voxel 0.02）+ Marching Cubes | ✅ |
| 5 | 白模导出 PLY（Y-up） | ✅ |
| 6 | 深度清洗接入第一步（空间驻波模板 + 每帧低通） | ✅ |

## 一键启动

双击 `run_p2m.bat`（相机实时建模，窗口里看白模生长；关窗口自动导出白模）。

命令行：
```powershell
# 无窗口跑 20 秒并导出白模
python tree\Pointcloud2Mesh\main.py --mode headless --seconds 20 --out tree\Pointcloud2Mesh\output\white.ply
```

## 实测（相机 640x400）

| 指标 | 值 |
|---|---|
| 帧率（清洗 67ms + 跟踪 63ms + 融合 14ms） | **7.07 fps**（CPU TSDF，稳定） |
| 白模 | 2.1 万顶点 / 4.1 万面 |
| 输出 | `tree\Pointcloud2Mesh\output\white_final_test.ply` |

> **TSDF 默认 CPU**：实测 CUDA VBG + pyorbbecsdk 相机同进程会偶发崩溃（0xC0000409），
> CPU VBG 稳定、只慢约 20%。`--gpu-tsdf` 可切回 CUDA（更快但可能崩）。

## 已知要调整的参数（来自老版分析）

- 内参：640x400（fx=304.95, fy=305.06, cx=323.66, cy=200.79），tracking 可用 320x200
- depth_trunc：3.0m → **6~8m**
- TSDF：voxel 0.02、sdf_trunc 0.05
- ICP：多尺度 0.50/0.20/0.08、max_corr 0.20
- 融合门控：min_rot 0.3°、max_rot 6°、min_trans 1.5mm；位姿跳变 ≤0.08m/12°
- 输出：PLY（不是老版的 OBJ）、Y-up（diag(1,-1,-1)）
- 不启用 gpu_icp（本机崩溃），cpu_rgbd 即可


