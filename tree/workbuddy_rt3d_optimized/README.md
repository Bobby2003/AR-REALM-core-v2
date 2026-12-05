# RT3D —— ms 级实时三维重建（CUDA）+ VR 渲染接口

## 项目结构

```
tree/RealTime3D/
├── csrc/
│   ├── tsdf_kernels.cu      # CUDA TSDF 融合（固定网格 + 脏块标记，~0.5ms/帧）
│   ├── mc_kernel.cu         # CUDA 增量 Marching Cubes（脏块，1.3-5ms/帧）
│   └── pose_kernel_v2.cu    # CUDA 稀疏点到面 ICP（3 迭代 0.54ms/帧）
├── rt3d_live.py             # 端到端实时管线（相机 → 位姿 → TSDF → 增量MC → 导出/共享内存）
├── rt3d_shm.py              # 共享内存协议（Python 写端 → Unity/UE 读取）
├── rt3d_postprocess.py      # 白模后处理（去碎片 + Laplacian 平滑 + 快速 STL/PLY/OBJ 导出）
├── rt3d_verify.py           # 数据集完整房间验证（离线 + numpy 渲染）
├── rt3d_render.py           # 数据集管线调试（增量 MC/去重/重复率统计）
├── test_*.py / bench_kernel.py  # 各模块性能测试
├── unity/RT3DSharedMesh.cs  # Unity C# 读取端示例（OpenXR 接入）
├── run_rt3d_live.bat        # 一键实时扫描（导出 STL/PLY）
├── run_rt3d_postprocess.bat # 一键后处理（最近一次扫描）
└── output/                  # 扫描输出（mesh.stl/ply + stats.json）
```

## 架构（ms 级管线）

```
相机 SDK（~30ms IO 硬底，640×400）
  → IMU 陀螺积分旋转先验
  → CUDA 稀疏点到面 ICP（0.54ms/帧，帧间误差 0.34cm）
  → 丢失检测/恢复（跳变帧不融合）
  → CUDA TSDF 融合（0.45-2.5ms/帧，10.08×6.08×6.08m 固定网格 2cm）
  → CUDA 增量 Marching Cubes（1.3-13ms/帧，脏块批处理）
  → 全局去重（跨帧重复率 2.8%）
  → 快速导出 STL/PLY（0.1-0.8s）/ 共享内存 → Unity/UE VR 渲染（OpenXR）
```

## 实测数据

| 模块 | 耗时 | 说明 |
|---|---|---|
| TSDF 融合（CUDA） | **0.45-2.5 ms/帧** | 4500 万体素网格（pad8） |
| 增量 MC（CUDA） | **1.3-13 ms/帧** | 脏块批处理（max-blocks 400） |
| 点到面 ICP（CUDA） | **0.54 ms/帧**（单 kernel 0.086ms/迭代） | 帧间位移误差 0.34cm |
| 全局去重 | 重复率 39%→**2.8%** | 顶点+三角形跨帧 |
| 端到端实时（相机） | **28-31 fps** | 相机 IO 30ms 硬底 |
| 数据集完整房间 | 366 帧 → 500 万三角（30ms 全量 MC） | 10×6×6m 房间 |
| 白模后处理 | **1.62 s** | 去碎片+平滑+三格式导出 |
| 快速导出 | STL 0.8s / PLY 0.09s / OBJ 2.8s | 二进制/文本 |

## 用法

### 一键实时扫描
双击 `run_rt3d_live.bat` → 相机实时扫描（默认无窗口）→ ESC/Ctrl+C 结束 → 自动导出 `output/live_*/mesh.stl|ply`

### 一键后处理
双击 `run_rt3d_postprocess.bat` → 处理最近一次 live 输出 → `clean.stl / clean.ply / clean.obj`

### 命令行
```
python rt3d_live.py --seconds 30 --no-window           # 实时扫描 30 秒
python rt3d_live.py --shm                              # 同时写共享内存（VR）
python rt3d_postprocess.py --min-cluster 30            # 后处理
python rt3d_verify.py                                  # 数据集完整房间验证
```

## VR 接口（共享内存 → Unity/UE OpenXR）

- 写端：`rt3d_live.py --shm`（每 MC 更新写一次；路径 `%TEMP%/rt3d_shm.bin`）
- 协议：header 256B（magic/version/frame_id/n_verts/n_tris/flags/timestamp + pose 4×4 float64 + scale）+ body（verts float32[n*3] + tris int32[n*3]），最大 500 万顶点/三角
- Unity 读取端：`unity/RT3DSharedMesh.cs`（MemoryMappedFile → MeshFilter 每帧更新）
- **当前模式**：点云模式（tris=0，verts 为累积点云，Unity 侧可用点/粒子渲染或后续补全三角形流）；
  mesh 模式（顶点+三角形）在 `rt3d_render` 离线管线已验证（500 万三角），接入 rt3d_live 的三角形累积为后续工作
- **VR 渲染**：Unity/UE + OpenXR（双目 90-120Hz）→ 读共享内存 mesh → 渲染；管线核心 ms 级已达标

## 已知限制 / 路线图

1. **相机 IO 30ms** 是端到端 fps 硬底（30fps）；VR 需要更低延迟 → 相机 SDK 异步/双缓冲优化
2. 位姿：无全局回环（长时间扫描漂移）→ 可加回环/位姿图
3. MC 的 CPU 侧去重/显示更新在 Python（VR 层移到 C++/Unity）
4. VR 头显/引擎需确认（Unity/UE OpenXR 集成）
