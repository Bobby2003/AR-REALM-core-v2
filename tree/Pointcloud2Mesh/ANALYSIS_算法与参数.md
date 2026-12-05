# 第二步：点云转模型 —— 老版本 Pointcloud2mesh 算法与参数梳理

参考源码：`C:\Users\Bobby2003\Desktop\ALL\Pointcloud2mesh`（老版，2026/4-6 月，39 个 py 文件）
对比：工作区 `ALL\Pointcloud2mesh` 是 11 月改过的 78 文件版本（多出 VBG/CUDA、多尺度 ICP、gap_resolver、texture_tile 等）。

> 本文档目标：把老版**用到的所有参数**和**算法**列清楚，找出"老/没做好"的地方，
> 作为 `tree/Pointcloud2Mesh` 新实现的参数基线与改进清单。

---

## 一、总体算法链路

```
UnifiedDepthScanner（相机采集 640x480 深度 + 可选 RGB）
  -> RGBDPreprocessor（resize 到目标分辨率 / depth_scale 换算 / depth_trunc 截断）
  -> Tracker（逐帧位姿估计）
       cpu_rgbd: Open3D registration_icp（point-to-plane 主 + point-to-point 回退）
       gpu_icp : Open3D CUDA Tensor ICP
       + 质量门（fitness/rmse/info_trace）
       + 旋转/平移单帧门限、旋转主导时抑制假平移
       + 可选 frame-to-model（current frame vs LocalMap）
       + lost 状态 + 局部/全局重定位
  -> Mapper（TSDF 融合 + 网格提取）
       legacy ScalableTSDFVolume（CPU, voxel 0.01~0.02, sdf_trunc 0.05）
       integrate 门控（运动阈值 + 位姿跳变保护）
       extract_triangle_mesh（Marching Cubes）
       输出轴变换 diag(1,-1,-1) + 可选 PCA yaw 对齐
  -> RenderWorker（Open3D 窗口显示）
```

并发架构：`TrackingWorker`（tracking 线程）+ `MappingWorker`（mapping 线程）+ `RenderWorker`
+ `LatestFrameSlot`（最新帧覆盖）+ `BoundedDropQueue`（mapping 队列，丢旧保新）。

---

## 二、各模块算法与实现

| 模块 | 算法 | 实现细节 |
|---|---|---|
| 输入预处理 | resize + 单位换算 + 截断 | `RGBDPreprocessor`：color INTER_LINEAR、depth INTER_NEAREST、`_auto_depth_scale`（p95>20 → 1000，否则 1.0） |
| 跟踪（cpu_rgbd） | 多轮 ICP | `registration_icp`：默认 point-to-plane（法线半径 0.08/20nn），失败回退 point-to-point；每帧最多 2 轮（收敛判据） |
| 跟踪质量控制 | fitness/rmse/info | `icp_min_fitness=0.08`、`icp_max_rmse=0.06`、`min_info_trace=5e5` |
| 运动门控 | 旋转/平移阈值 | 单帧最大旋转 12°、最大平移 0.03m、旋转主导（>0.25°）时平移限 0.008m |
| 平移平滑 | EMA | `trans_smooth_alpha=0.3`（轨迹平滑） |
| IMU | 仅首帧世界初始化 | 四元数 → world 姿态；不参与逐帧跟踪；`R_cam_imu` 固定硬件外参 |
| frame-to-model | current→LocalMap ICP | `use_map_tracking`；local map ≥3000 点启用；max_corr 0.15、fitness≥0.22、rmse≤0.045；单帧跳变门限 0.06m/10° |
| 重定位 | local / full map | lost 后每 2 帧尝试；full map max_corr 0.30、fitness≥0.08、rmse≤0.09 |
| GPU ICP | CUDA Tensor ICP | `GpuICPTracker`：tensor 点云/法线、`o3d.t.pipelines.registration.icp`；voxel 0.015、max_corr 0.05、fitness≥0.15、rmse≤0.04 |
| TSDF 融合 | **legacy ScalableTSDFVolume（CPU）** | voxel_length 0.01~0.02、sdf_trunc 0.05、color RGB8 |
| 融合门控 | 运动阈值 + 跳变保护 | `integrate_only_when_motion`；min_rot 0.3°、max_rot 6°、min_trans 0.0015m；相邻 integrate 跳变 ≤0.08m/12° |
| 网格提取 | Marching Cubes（全量） | `volume.extract_triangle_mesh()`；每 `mesh_update_interval=5` 个融合帧抽一次；顶点>10 才展示 |
| 输出修正 | 轴变换 + PCA yaw | `R_output_from_reconstruction = diag(1,-1,-1)`；可选 PCA 主方向对齐（min 500 顶点、2° 阈值） |
| LocalMap | 点云累积 + 下采样 | voxel 0.03、max 120000 点、局部半径 2.5m（相机附近裁剪） |
| 渲染 | Open3D 窗口 | fps 20、1280x720 |

---

## 三、参数清单（config.py 全集）

### 3.1 相机内参（三套，必须与输入分辨率匹配）

| 参数 | 默认值 | 说明 |
|---|---|---|
| input_camera | 640x480, fx=fy=525, cx=319.5, cy=239.5 | 输入设备原始内参 |
| tracking_camera | **320x240**, fx=fy=262.5, cx=159.75, cy=119.75 | 跟踪用低分辨率（提速） |
| mapping_camera | 640x480, fx=fy=525 | 建图分辨率 |

> 我们相机是 **640x400（HW）/1280x800（SW）**，这三套内参必须全部重算；tracking 320x200 对应 fx=152.5。

### 3.2 InputConfig

| 参数 | 默认 | 说明 |
|---|---|---|
| device_timestamp_unit | "us" | 输入时间戳单位 |
| validate_input_frame | False | 输入合法性校验 |
| input_color_is_bgr | False | 彩色通道顺序 |
| depth_scale | None（自动） | 深度→米 缩放（mm 图=1000） |
| depth_trunc | **3.0** | 深度截断（米）——房间场景需调大 |
| print_timestamp_debug_once | True | 时间戳调试打印一次 |

### 3.3 IMUConfig

| 参数 | 默认 | 说明 |
|---|---|---|
| enable_world_init | True | 是否用 IMU 做首帧世界初始化 |
| required | False | IMU 缺失时是否启动失败 |
| serial_port / baudrate / timeout | COM7 / 115200 / 0.05s | 串口参数 |
| init_timeout_sec | 0.5 | 初始化超时 |
| quaternion_convention | "imu_to_world" | 四元数约定（反了改 world_to_imu） |
| initial_alignment_mode | "align_initial_camera_to_forward" | 初始对齐方式（另有 imu_absolute_world / disabled） |
| zero_initial_camera_rotation | True | 旧兼容项 |
| R_cam_imu | [[0,-1,0],[0,0,-1],[1,0,0]] | IMU→camera 固定外参 |
| R_reconstruction_imu_world | 全 0（未用） | IMU world→重建 world |

### 3.4 TrackingConfig

| 参数 | 默认 | 说明 |
|---|---|---|
| sleep_ms | 1 | tracking 线程空转 sleep |
| tracking_backend | "gpu_icp" | cpu_rgbd / gpu_icp |
| min_valid_pixels | 500 | 可跟踪最少有效像素 |
| max_rotation_deg_per_frame | 15.0 | 单帧最大旋转（超了拒绝） |
| rotation_dominant_angle_deg | 8.0 | 旋转主导判定 |
| max_translation_when_rotating | 0.08 | 旋转主导时最大平移 |
| min_info_trace | 1e5 | 配准信息量下限 |
| min_translation_per_frame | 0.0001 | 单帧最小平移 |
| max_translation_per_frame | 0.10 | 单帧最大平移 |
| trans_smooth_alpha | 1.0 | 平移平滑（1=不平滑） |
| gpu_device | "CUDA:0" | GPU 设备 |
| gpu_tracking_voxel_size | 0.04 | GPU ICP 点云体素 |
| gpu_tracking_pcd_stride | 2 | 深度图取样步长 |
| gpu_icp_max_correspondence_distance | 0.08 | GPU ICP 对应距离 |
| gpu_icp_max_iteration | 8 | GPU ICP 迭代 |
| gpu_normal_radius / max_nn | 0.08 / 12 | 法线估计 |
| gpu_min_icp_fitness / max_icp_rmse | 0.12 / 0.055 | GPU ICP 质量门 |
| gpu_allow_point_to_point_fallback | True | 点面失败回退点对点 |
| use_map_tracking | True | frame-to-model 开关 |
| map_tracking_min_points | 3000 | local map 启用阈值 |
| map_tracking_max_correspondence_distance | 0.15 | map ICP 对应距离 |
| map_min_icp_fitness / map_max_icp_rmse | 0.22 / 0.045 | map ICP 质量门 |
| map_max_delta_trans / rot_deg | 0.06 / 10.0 | map ICP 单帧跳变上限 |
| map_icp_cooldown_after_fail | 3 | 失败冷却帧 |
| relocalize_try_interval | 2 | 重定位尝试间隔 |
| lost_print_interval | 30 | lost 日志间隔 |
| relocalize_use_full_map_fallback | True | 全局地图兜底 |
| relocalize_full_map_max_correspondence_distance | 0.30 | 全局重定位对应距离 |
| relocalize_full_map_min_fitness / max_rmse | 0.08 / 0.09 | 全局重定位质量门 |
| local_map_min_points_for_tracking | 1500 | local map 可跟踪下限 |
| local_map_voxel_size | 0.025 | local map 体素 |
| local_map_max_points | 100000 | local map 点数上限 |
| local_map_radius | 3.0 | 局部地图半径（m） |
| output_mapping_stride | 2 | tracking→mapping 送包步长（帧） |

### 3.5 MappingConfig

| 参数 | 默认 | 说明 |
|---|---|---|
| queue_size | 4 | mapping 队列长度 |
| voxel_length | **0.02** | TSDF 体素（建议 0.005~0.02） |
| sdf_trunc | 0.05 | TSDF 截断距离 |
| integrate_only_when_motion | True | 有运动才融合 |
| min_integrate_rot_deg / max_integrate_rot_deg | 0.3 / 6.0 | 融合旋转阈值 |
| min_integrate_trans_m | 0.0015 | 融合平移阈值 |
| mesh_update_interval | 5 | 抽网格间隔（融合帧） |
| mesh_min_vertices_to_show | 10 | 展示最小顶点 |
| mapping_lost_print_interval | 30 | lost 日志间隔 |
| max_mapping_pose_jump_trans / rot_deg | 0.08 / 12.0 | 相邻融合位姿跳变上限 |
| local_map_frame_pcd_voxel_size / stride | 0.03 / 4 | local map 帧点云 |
| model_dir | BASE_DIR/model | 模型保存目录 |
| apply_output_axis_transform | True | 输出轴变换开关 |
| R_output_from_reconstruction | diag(1,-1,-1) | 输出坐标修正矩阵 |
| auto_align_output_yaw | False | PCA 水平 yaw 对齐 |
| auto_align_min_vertices / min_angle_deg | 500 / 2.0 | yaw 对齐条件 |
| output_translate_to_positive | False | 平移到正坐标 |

### 3.6 RenderConfig

| 参数 | 默认 | 说明 |
|---|---|---|
| enabled | True | 渲染线程开关 |
| fps | 20.0 | 渲染帧率 |
| window_name | "TSDF Fusion (Pipeline)" | 窗口标题 |
| width / height | 1280 / 720 | 窗口尺寸 |

### 3.7 LoggingConfig（约 10 类日志开关+节流）

| 参数 | 默认 | 说明 |
|---|---|---|
| enable_console | True | 控制台输出总开关 |
| save_log / log_dir / log_prefix | True / BASE_DIR/log / "log" | 日志文件 |
| profile（enabled/interval） | False / 30 | 性能日志（tracker/mapper 分项耗时） |
| debug | True / 30 | 低层调试 |
| status / tracking_state / mapping_state | True / 30~10 | 生命周期/跟踪/建图状态 |
| relocalization / pose / warning / save | True / 1 | 重定位/位姿/警告/保存 |

### 3.8 模块内硬编码参数（config 管不到的）

**tracker.py**

| 参数 | 值 | 说明 |
|---|---|---|
| OdometryOption.depth_diff_max | 0.07 | 旧 odometry 容差（若用 cpu_rgbd odometry） |
| icp_max_correspondence_distance | 0.07 | 普通 ICP 对应距离 |
| icp_max_iteration | 20 | ICP 迭代 |
| icp_min_fitness / icp_max_rmse | 0.08 / 0.06 | ICP 质量门 |
| icp_voxel_size | 0.025 | 跟踪点云体素 |
| min_imu_rot_deg_per_frame | 0.30 | IMU 旋转门控 |
| imu_as_vo_init_only / allow_imu_fallback_when_vo_fails | True / True | IMU 使用方式 |
| trans_smooth_alpha | 0.3 | 平移平滑（构造默认） |

**mapper.py（构造默认，config 传入值可能覆盖）**

| 参数 | 值 | 说明 |
|---|---|---|
| voxel_length / sdf_trunc | 0.01 / 0.05 | TSDF（config 默认 0.02） |
| mesh_update_interval | 10 | 抽网格间隔（config 默认 5） |
| apply_output_axis_transform | False | 构造默认（config 默认 True） |
| local_map_frame_pcd_voxel_size / stride | 0.03 / 4 | local map 帧点云 |
| max_mapping_pose_jump_trans / rot_deg | 0.08 / 12.0 | 跳变保护 |

**local_map.py**

| 参数 | 默认 | 说明 |
|---|---|---|
| voxel_size | 0.03 | 累积点云体素 |
| max_points | 120000 | 点数上限（超了随机保留） |
| local_radius | 2.5 | 只取相机附近 2.5m |

---

## 四、老版本的问题与需要调整的点

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| 1 | TSDF 用 **legacy ScalableTSDFVolume（CPU）** | 融合慢、内存大、无法 CUDA 加速 | 换 **VBG + CUDA tensor**（工作区新版已有） |
| 2 | 内参、分辨率写死 640x480/320x240 | 与 Gemini 336L（640x400 / 1280x800）不匹配 → 位姿/建图全错 | 全部按 640x400 HW 重算 |
| 3 | depth_trunc=3.0m、IMU/深度范围 2~3m | 房间/走廊 6~20m 墙面被裁 | 调到 6~8m（或按场景） |
| 4 | ICP 参数偏保守（max_trans 0.03~0.10、rot 12~15°） | 快速运动频繁拒绝更新 → 跟踪丢 | 多尺度 ICP + 自适应门限（工作区新版） |
| 5 | **没有空间驻波模板/低通** | 深度带相机固有驻波（我们已发现）→ 表面粗糙 | 接第一步的模板+低通结果 |
| 6 | GPU ICP 在本机崩溃（`0xC000001D`） | 不能开 gpu_icp | 用 cpu_rgbd + 多尺度 ICP |
| 7 | 网格提取全量、间隔 5~10 | 大场景提取慢 | 增量/分块提取（工作区新版有调优） |
| 8 | 没有 frame-to-model 的多尺度/回环 | 长轨迹漂移 | 保留 frame-to-model + 可选 gap/回环 |
| 9 | IMU 只做首帧初始化，不参与跟踪 | 快速旋转时跟踪不稳 | 可选 gyro 先验（工作区新版有） |

---

## 五、新实现（tree/Pointcloud2Mesh）规划

1. 输入：第一步成果（RAW 深度 + 模板/低通清洗后的深度 + 相机内参 640x400）。
2. 跟踪：cpu_rgbd + 多尺度 ICP（0.5→0.2→0.08 对应距离）+ 质量门 + 运动自适应。
3. 融合：VBG/CUDA TSDF（voxel 0.02、sdf_trunc 0.05）+ 运动门控 + 位姿跳变保护。
4. 网格：全量 MC 提取（weight_threshold 2）+ 可选 MeshFix 精修。
5. 输出：Y-up 白模 PLY + 实时预览网格。
6. 参数统一从新 config 读，先对齐本清单再调（voxel、trunc、ICP 门限、融合门控）。

下一步：先把新文件夹建起来，写第一版 config（对齐上面参数）+ 最小可运行链路。
