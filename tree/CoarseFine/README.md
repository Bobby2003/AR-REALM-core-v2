# CoarseFine —— 两阶段房间重建（先粗后精）

> 快速扫一遍拿到**抽象粗模**（墙/地=平面、柜子/桌子=立方体、柱子=圆柱），再上传云端做**精细化重建**。

## 目录结构

```
tree/CoarseFine/
├── scan_coarse_fine.py   # 扫描（复用 RT3D 的 CUDA TSDF/增量MC/回环BA）→ 输出上传包
├── geom_fit.py           # 【阶段一】RANSAC 平面/房间盒/家具 AABB 立方体/圆柱 → 低多边形粗模
├── cloud_refine.py       # 【阶段二】云端精化：上传包 → 1cm 高分辨率 TSDF → 精细 mesh
├── input/                # （可选）把待处理 mesh 放这里
├── output/               # 粗模输出（coarse.stl/ply + prims.json + render_coarse.png）
├── run_coarse_fine.bat   # 一键：扫描 → 粗模 → 云端精化
└── README.md
```

## 两阶段流程

```
① 实时扫描（双击 run_coarse_fine.bat 或 python scan_coarse_fine.py）
   相机 → CUDA 位姿/TSDF/增量MC（ms 级）→ 回环 FPFH + BA → 上传包
   上传包 = keyframes/（彩色）+ keyframes_depth/（深度）+ traj_ba.json + meta.json

② 阶段一：粗模（本地，秒级）
   python geom_fit.py
   RANSAC 平面 → 房间盒；欧式聚类 → 家具 AABB 立方体；圆柱检测
   输出：coarse.stl（约 168 三角）+ prims.json（几何参数）+ render_coarse.png

③ 阶段二：云端精化
   python cloud_refine.py --pack <上传包目录> --voxel 0.01
   1cm 高分辨率 TSDF 精融合 → fine.stl/ply（数百万三角）+ render_fine.png
```

## 实测数据

| 阶段 | 实测 |
|---|---|
| 扫描（相机） | 28fps、关键帧 14 个/8 秒 |
| 回环 + BA | 回环 8 个、BA 残差 0.104→0.015 |
| **阶段一粗模** | 66 万点 → **112 顶点 / 168 三角**（房间盒 + 9 家具块），RANSAC 0.5s |
| **阶段二精模** | 14 关键帧 → **1cm TSDF → 427 万顶点 / 543 万三角（0.2s）** |

## 依赖

- CUDA 引擎复用 `tree/RealTime3D/csrc/`（TSDF/MC/ICP kernel）
- Python 环境：`graduation-cu124-o3d`（torch/open3d/cv2/numpy/scipy）
- 相机：Orbbec Gemini 336L

## 后续可扩展

1. **粗模实时显示**：扫描时边扫边显示盒子+家具轮廓
2. **云端 API**：HTTP 上传/下载（部署服务器）
3. **粗模引导精化**：用粗模平面/立方体作为先验约束精模（更高平面度）
