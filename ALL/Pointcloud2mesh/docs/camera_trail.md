---
AIGC:
    Label: "1"
    ContentProducer: 001191440300708461136T1XGW3
    ProduceID: 5dcc5d57f6e208c6762f106670f6247c_8f152595e01c11f18c5752540024e231
    ReservedCode1: hVi18hdiDtkLp8qsGj7B3TCBjgqutpuGlOtiTg8LoARwNY8AikLGTEowAQEpF3/1azTNe/PH68LnKvEi4KZ0UuXP/yV3E0Tx3ZRThzswFUQgPN61rUuQJTzSLqMzuE7dsBKnoHqg+9dfkztJLnqc/UDxeIgi6qsXLlMsj+mDMUlyS3+lljZJNToerAg=
    ContentPropagator: 001191440300708461136T1XGW3
    PropagateID: 5dcc5d57f6e208c6762f106670f6247c_8f152595e01c11f18c5752540024e231
    ReservedCode2: hVi18hdiDtkLp8qsGj7B3TCBjgqutpuGlOtiTg8LoARwNY8AikLGTEowAQEpF3/1azTNe/PH68LnKvEi4KZ0UuXP/yV3E0Tx3ZRThzswFUQgPN61rUuQJTzSLqMzuE7dsBKnoHqg+9dfkztJLnqc/UDxeIgi6qsXLlMsj+mDMUlyS3+lljZJNToerAg=
---

# 板块一：相机移动可视化（Camera Trail）

目的：先把“相机在空间里到底怎么走的”直接看明白，再回头判断位姿链对不对。
本板块只做观测，不改 tracking / mapping 的任何判定逻辑。

---

## 1. 窗口里能看到什么

`render_enabled=True` 时，渲染窗口中叠加：

| 元素 | 含义 |
| --- | --- |
| 绿色折线 | 相机光心在世界系下的运动轨迹（由 `inv(T_wc)` 得到真正的相机位姿） |
| 红色线段 | 该段轨迹对应的帧 `tracking.success == False` |
| 橙色锥体 | 当前帧相机位姿：顶点为光心，锥体朝向为相机光轴 |
| 锥体里的红线 | 光轴方向（相机 +Z），用来判断朝向有没有反、有没有被推翻 |
| 灰白 mesh | TSDF 重建结果（可用 `camera_trail_only` 关掉，只看轨迹） |

日志里每 30 帧打印一条：

```
[CAMTRAIL] frames=.. trail_pts=.. decim=.. cur_frame=.. ok=.. mode=.. cam_pos=(x, y, z)
```

`decim` 大于 0 表示可视化轨迹已经因为超过 `camera_trail_max_points` 被隔点抽稀
（CSV 仍是逐帧全量，不受影响）。

---

## 2. 开关（`config.py` → `RenderConfig`）

```python
enable_camera_trail: bool = True        # 总开关
camera_trail_max_points: int = 6000     # 可视化轨迹点上限，满了隔点抽稀
camera_trail_min_point_dist: float = 0.01  # 位移小于该值不落点（0 = 逐帧落点）
camera_trail_axis_size: float = 0.12    # 相机锥体尺寸（米）
camera_trail_show_camera: bool = True   # 是否显示当前位姿锥体
camera_trail_save_csv: bool = True      # 逐帧位姿是否落盘 CSV
camera_trail_csv_dir: str = ""          # 留空 = 跟随 logging.log_dir
camera_trail_only: bool = False         # True = 只画轨迹不画 TSDF mesh
```

**先校验相机**时建议把 `camera_trail_only` 设为 `True`，画面里只有轨迹和锥体，最干净。

---

## 3. CSV（`<log_dir>/camera_trail_<时间戳>.csv`）

逐帧全量记录，字段：

```
frame_id, timestamp, success, mode, score,
cam_x, cam_y, cam_z,
qw, qx, qy, qz,
r00, r10, r20, r01, r11, r21, r02, r12, r22
```

- 位置 `cam_*`：**相机光心在世界系**的坐标（已对 `T_wc` 取逆）
- 姿态 `q*` / `r**`：相机到世界的旋转（`world_R_cam`），行优先
- `success/mode/score`：tracker 当帧上报的状态，用来把轨迹按可信度分段

---

## 4. 离线出图 / 判读

```powershell
& "C:\Users\Bobby2003\anaconda3\envs\graduation-cu124-o3d\python.exe" `
  "…\ALL\Pointcloud2mesh\tools\analyze_camera_trail.py" `
  "…\Pointcloud2mesh\log\camera_trail_XXXX.csv"
```

产出：

- 控制台摘要（路径长度、时长、速度、帧间跳变、mapper 门控命中数、失败段）
- `camera_trail_report.png`：3D 轨迹 / XY 俯视 / 帧间位移与转角 / 速度与角速度
- `camera_trail_jumps.csv`：所有跳变帧的前后位姿

判读要点：

1. **形状**：绕房间走一圈，3D 图应沿内壁闭合、无穿墙、无原地打转。
2. **平滑度**：`d_trans` 曲线应连续；尖峰说明位姿链突跳。
3. **转角**：`d_rot` 若长时间贴着一个固定值（例如 20°），且 `d_trans` 却很小，
   说明姿态在被反复推翻、位置被钉住 —— 与 `pose jump reject` 现象一致。
4. **失败段**：红段若跟着轨迹乱跳，说明丢失期间的位姿不可信，需要单独隔离。
5. **mapper-gate 行**：`d_trans > 0.08m` 或 `d_rot > 12°` 的帧会被 mapper 直接拒收，
   这些帧就是“地图分层”的直接弹药来源。

---

## 5. 已知限制

- 轨迹 `LineSet` 是**预分配固定容量**的，只增不删；抽稀会保留形状，但会丢细节。
- 窗口内不做深度偏移，mesh 若把轨迹裹在里面，需要把 `camera_trail_only` 打开。
- CSV 每 30 帧 flush 一次；进程被强杀可能丢最后不到 30 帧。
- 相机位姿来源是 **tracker 上报的 `T_wc`**，不是 mapper 的 `last_integrated_T_wc`。
  两者不一致时（当前分层现场就是这种情况），本视图反映的是**跟踪器的位姿**，
  用于判断“跟踪器认为相机在哪”。
*（内容由AI生成，仅供参考）*
