# Oasis 启动说明（一键操作）

## 启动

双击 **`tree\Oasis\Oasis启动.bat`**（或命令行 `python oasis_app.py`）。

```
============================================================
  Oasis 大空间重建 —— 一键操作
============================================================
  1) 实时建图（相机 -> 模型+纹理，~30fps）
  2) 漫游查看（加载最近扫描模型）
  3) 精修（去碎片+平面化+平滑+颜色 -> 干净模型）
  4) 质量渲染（PBR 离屏出图）
  5) 退出
============================================================
```

建图前请**关闭 OrbbecViewer**（相机需空闲）。

实时建图时弹出 **两个窗口**：
1. **Oasis Realtime Map（累积地图窗口）**：已扫描的空间网格逐渐长出来（每 32 帧更新一次），鼠标可旋转/缩放/平移查看；
2. **Oasis Camera（相机画面）**：左侧彩色图、右侧深度伪彩色，ESC 停止扫描并保存。

控制台每 2 秒显示帧率。建图输出：`tree/Oasis/scan/<时间戳>/`（mesh.ply / 纹理 OBJ / 轨迹 / stats）。

## 实测数据（2026-11-18）

| 功能 | 数据 |
|---|---|
| 实时建图（相机 640x400） | **28.6 fps**（10 秒 287 帧） |
| 建图输出 | 3.3 万顶点（10 秒），持续扫描自动增长（120 秒 ~26 万顶点） |
| 精修 | 去碎片 + MeshFix 平面化 + Taubin 平滑（3.2 万顶点） |
| 渲染 | 离屏出图 1600x1000（view_a/b/c） |

## 输出目录

```
tree/Oasis/scan/<时间戳>/
  mesh.ply                # 白模
  mesh_textured.obj       # 纹理模型（+ .mtl + _0.png 贴图）
  traj.json               # 相机轨迹（731 位姿）
  stats.json              # 帧数/帧率/耗时/顶点数
  mesh_clean.ply          # 精修后干净模型（选项 3）
  render/view_*.png       # 渲染图（选项 4）
tree/Oasis/scan/latest.txt # 最近一次扫描目录
```

## 参数（可选）

```bash
python oasis_app.py scan 300     # 直接建图 300 秒
python oasis_app.py view         # 直接漫游
python oasis_app.py refine       # 直接精修
python oasis_app.py render       # 直接渲染
```

## C++ 加速（已集成）

- `tree/Oasis/csrc/oasis_fast.cpp`（pybind11 扩展）：深度图 -> 点云+法线 C++ 实现，**1.8ms**（原 Python/Open3D 路径 ~19ms）
- 实测：tracker 单帧跟踪 **18.8ms -> 3.3ms（5.7×）**
- 编译：`tree/Oasis/csrc/setup.py`（VS2022 cl.exe + pybind11，已编译出 `oasis_fast.cp310-win_amd64.pyd`）
- 启动脚本自动启用（打印 `[scan] C++ 加速已启用`）

## 已知限制

1. 渲染图当前偏素（颜色/光照待继续优化，PBR 渲染器在调试中）；
2. C++/CUDA 加速扩展：VS Build Tools 安装中（编译器就绪后补）——当前建图已 28.6fps 满足实时；
3. 白墙低纹理场景跟踪可能漂移（场景限制，建议有物体的房间扫描）。
