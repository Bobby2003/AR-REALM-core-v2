# RealtimePointcloud

点云实时处理（**第一步：只做点云**，处理链参考 `ALL/PCAC/UnifiedDepthScanner.py`）。

> 本目录暂时 **不做** ICP、位姿跟踪、TSDF 融合、网格提取——这些留给后续步骤。

## 算法链路（参考 PCAC）

```
原始深度
  -> 深度范围裁剪（min_depth_mm ~ max_depth_mm）
  -> 形态学开运算（去孤立噪点）
  -> 去飞点（相邻像素深度差 > edge_threshold_mm，膨胀 erode_px 后清零）
  -> 小洞填充（连通域面积 <= max_hole_px，最近邻有效值填充；默认关）
  -> EMA 时间平滑（跨帧，ema_alpha）
  -> 引导滤波（保边缘平滑，guide=归一化深度，gf_radius/gf_eps）
  -> final_mask（范围 + 原始有效区域限制）
  -> 逐像素反投影成点云（带深度伪彩：近红远蓝）
```

**实时优化**（相对 PCAC 原版，1280×800 下）：
- 处理链在 `process_scale=0.5`（640×400）上跑，点云反投影用缩放内参，世界坐标不变；
- 小洞填充默认开启（`max_hole_px=100`，PCAC 原值；1280×800 下约 10ms/帧，延迟可接受）；
- 引导滤波前的最近邻填充降到 1/2 分辨率计算。

## 目录结构

| 文件 | 作用 |
|---|---|
| `pointcloud.py` | 数据源（`DatasetSource` / `CameraSource`）+ PCAC 风格处理器 `PointcloudProcessor` |
| `visualizer.py` | **可视化接口**：Open3D 窗口实时显示点云（同一对象更新，标题栏实时帧率） |
| `main.py` | 命令行入口（可视化 / 非可视化） |
| `run_vis.bat` | 双击：相机实时显示点云 |
| `run_vis_dataset.bat` | 双击：数据集回放显示 |

## 接口

```python
from pointcloud import DatasetSource, PointcloudProcessor

src = DatasetSource("temp/research_data/dataset_20261116_195550")
proc = PointcloudProcessor(
    src,
    on_points=lambda pcd, frame: ...,   # 每帧点云回调（可视化/落盘/后续算法入口）
    on_status=lambda s: ...,            # 状态回调（processed / points / fps / depth_ms）
    min_depth_mm=170, max_depth_mm=6000,
    edge_filter=True, edge_threshold_mm=100.0, erode_px=2,
    max_hole_px=0,                      # >0 开启小洞填充
    gf_radius=4, gf_eps=50.0, ema_alpha=0.5,
    process_scale=0.5,                  # 0.5=640x400；1.0=全分辨率（更慢）
)
stats = proc.run(max_frames=100)        # 或 run(seconds=30)
proc.save_last("out/pcd_last.ply")      # 点云带颜色
proc.close()
```

可视化接口：

```python
from visualizer import PointcloudVisualizer
vis = PointcloudVisualizer()
vis.update(pcd, frame_no=123, fps=30.0)
while vis.poll():
    ...
vis.close()
```

## 命令行用法

```powershell
# 非可视化：数据集跑 100 帧
python tree\RealtimePointcloud\main.py --mode headless --source dataset `
  --dataset temp\research_data\dataset_20261116_195550 `
  --max-frames 100 --out temp\research_data\rp_out --save-last

# 可视化：相机实时（关窗口退出）
python tree\RealtimePointcloud\main.py --mode vis --source camera --seconds 3600

# 可视化：数据集回放
python tree\RealtimePointcloud\main.py --mode vis --source dataset `
  --dataset temp\research_data\dataset_20261116_195550 --seconds 60 --realtime
```

常用参数：`--process-scale 0.5|1.0`、`--max-hole-px 0|100`、`--no-edge-filter`、
`--voxel-size 0.01`、`--normals`、`--ema-alpha`、`--gf-radius/--gf-eps`。

## 实测（数据集 dataset_20261116_195550，1280×800 → 处理链 640×400）

| 配置 | 帧率 | 单帧深度链 | 点云 |
|---|---|---|---|
| 全分辨率 PCAC 链（process_scale=1.0） | 4.7 fps | ~164 ms | ~79 万点 |
| **半分辨率 + 填洞开（默认，PCAC 原值 100）** | **19.6 fps**（数据集，含读图） | **22.3 ms** | **18.3 万点** |
| 半分辨率 + 填洞关（--max-hole-px 0） | 26.0 fps（数据集，含读图） | 15.9 ms | 18.3 万点 |
| 相机模式（无读图开销，填洞开） | 预计 ~27 fps | — | — |

点云带深度伪彩（近红远蓝），可视化窗口实时刷新，标题栏显示 `frame / fps / pts`。

## 后续步骤（逐步接入，每步独立可验证）

1. **本步**：点云处理（已完成，PCAC 链）。
2. 位姿跟踪（Coarse-to-fine 多尺度 ICP）——输入点云，输出帧间位姿。
3. TSDF 体素融合（Open3D VoxelBlockGrid）。
4. 网格提取（Marching Cubes）+ MeshFix 平面精修。
5. 纹理/材质（现有 Center 后处理链路）。


