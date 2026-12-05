# RESEARCH_NOTES — 实时 RGB-D 重建的业界做法（2026-11-15）

> 目的：不改代码，先看别人怎么解决「漂移 / 层纹 / 帧率低 / 位姿不跟手」。
> 本项目现状：Gemini 336L → 深度点云帧间 ICP（cpu_rgbd，无 frame-to-model）→ Open3D VBG TSDF → Marching Cubes → MeshFix/Material。
> 已知瓶颈：tracking ~4.5 fps、mapping ~3.4 fps；移动时 VO 失败/桥接丢平移（位姿冻结）；旋转时假平移；层纹/拖尾。

---

## 1. 我们的问题在业界叫什么

| 我们的现象 | 业界名称 | 根因共识 |
|---|---|---|
| 移动后层纹/拖尾/碎片 | ghosting / layering / drift | 帧间（frame-to-frame）跟踪误差逐帧累积；位姿更新后旧融合没有撤销 |
| 快速移动/lost 后地图崩 | tracking failure / no relocalization | 没有 frame-to-model 对齐与重定位；低帧率放大帧间位移 |
| 帧率低、位姿不跟手 | latency / throughput | 单线程管线、CPU ICP、纹理集成与 MC 抽取重 |
| 纹理/材质错位 | texture ghosting | 位姿与深度/彩色不同步、TSDF 抹平细节 |

> 中文硕士论文也把 RGB-D 重建质量归结为三点：深度噪声、相机位姿漂移累积、TSDF 抹平几何导致纹理不齐/鬼影（[万方摘要](https://s.wanfangdata.com.cn/thesis?q=%E5%AF%BC%E5%B8%88%3A%22%E8%82%96%E6%98%A5%E9%9C%9E%22%20%E5%AD%A6%E4%BD%8D%E6%8E%88%E4%BA%88%E5%8D%95%E4%BD%8D%3A%22%E6%AD%A6%E6%B1%89%E5%A4%A7%E5%AD%A6%22)）。

---

## 2. 方向一（最相关）：frame-to-model tracking —— KinectFusion 范式

**做法**（KinectFusion 2011，几乎所有实时重建系统的默认）：
1. 维护稠密模型（TSDF 或 surfel）；
2. 用上一帧位姿从模型 **ray-cast 出预测的顶点/法线图**；
3. 实时深度帧与预测图做 **coarse-to-fine（金字塔 3 层）point-to-plane ICP**；
4. 融合。

**为什么能解决我们的问题**：
- 模型表面是多帧平均，比单帧平滑 → 对齐更稳、漂移更慢；
- 局部丢失后可以对着模型重新对齐（重定位），而不是冻结位姿；
- 金字塔 ICP 对快速运动/大帧间位移更鲁棒。

**我们的现状**：`local_map=off`，tracker 是纯 frame-to-frame 深度 ICP（Open3D legacy ICP 单尺度 20 迭代）。**这正是"移动就崩、lost 后位姿冻结"的结构性原因。**

**可直接复用的实现**：Open3D 0.19 的 tensor reconstruction system 自带 dense RGB-D SLAM（frame-to-model），并且提供 `vbg.ray_cast` 从 TSDF 渲染深度/法线图，专门用于 frame-to-model：
- [Dense RGB-D SLAM 文档](https://www.open3d.org/docs/latest/tutorial/t_reconstruction_system/dense_slam.html)（示例 `examples/python/t_reconstruction_system/dense_slam.py`，CPU/CUDA/SYCL 都支持）
- [Ray Casting in a Voxel Block Grid](https://www.open3d.org/docs/latest/tutorial/t_reconstruction_system/ray_casting.html)（`vbg.ray_cast` 用法，明确写"useful for frame-to-model tracking"）
- [frame-to-model 原理速览](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/refs/heads/main/level-04-rgbd-slam/frame-to-model-tracking.md)、[KinectFusion 笔记](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/ec120c40738c3b33a3a97c302ef983b06453303d/level-04-rgbd-slam/kinectfusion.md)、[KinectFusion 论文](https://ieeexplore.ieee.org/document/6162880)

**落地成本**：中等。要么接入 Open3D t_slam（`open3d.t.pipelines.slam.Model`），要么在现有 mapper 上加 `ray_cast` 生成参考点云、把 ICP target 从"上一帧"换成"模型预测"。

---

## 3. 方向二：位姿更新后的 de-integration / re-integration（根治层叠）

**ElasticFusion** 用 surfel 的可逆融合：
```
F_i = (W_{i-1}·F_{i-1} − w_i·T) / (W_{i-1} − w_i)
W_i = W_{i-1} − w_i
```
位姿被修正/回环时，**在新位姿 de-integrate 旧观测、再 re-integrate**，模型不会留下旧位姿的"鬼影"。

**BundleFusion** 把这件事做到实时：全局位姿优化 + on-the-fly surface re-integration（旧位姿移除、新位姿重融合），这是它解决漂移/层叠的核心机制。
- [BundleFusion 论文](https://pure.mpg.de/rest/items/item_2351932_1/component/file_2351931/content)
- [ElasticFusion 相关公式（综述引用）](https://workshops.aapr.at/wp-content/uploads/Proceedings/2018/proceedings.pdf)

**我们的机会**：mapper 已有 `reversible_integrator.py`、`block_registry.py`（脏块记账），但目前 `use_incremental_mesh=False`、回环从未命中（`loop_corrected_kf=0`）。把"位姿跳变/复位后的局部体积重置或重融合"接上，就能把层纹从源头去掉，而不是靠门控拒帧。

---

## 4. 方向三：离线/半离线精修（保底提升质量）

Open3D reconstruction system 的成熟套路（离线）：
1. 按运动切 **fragment**（每段内部用 frame-to-model 融合）；
2. 多尺度 ICP + FPFH 全局配准 **register fragments**（[文档](https://www.open3d.org/docs/latest/tutorial/reconstruction_system/register_fragments.html)）；
3. **refine registration**：多尺度 ICP（voxel 从粗到细、distance_threshold = voxel*1.4）+ **pose graph 多way 优化**（[refine_registration](https://www.open3d.org/docs/latest/tutorial/reconstruction_system/refine_registration.html)）；
4. 全局位姿积分成最终场景。

**对我们的意义**：现有 `camera_trail_*.csv` 已有逐帧位姿，扫完可以离线跑一次 fragment+pose graph refine，再重新 integrate，质量会有肉眼可见提升；不必强求在线完美。

---

## 5. 鲁棒 ICP 与参数（低成本）

- **鲁棒核**：Open3D 支持 `CauchyLoss/TukeyLoss/GMLoss`（[Robust kernels 文档](https://www.open3d.org/docs/latest/tutorial/pipelines/robust_kernels.html)）——可压掉移动时的错配点。
- **多尺度 ICP**：金字塔 3 层（coarse-to-fine）比单尺度 20 迭代更不容易陷局部极小；Open3D 有 `multi_scale_icp`。
- **信息矩阵加权**：Open3D RGB-D odometry 的 `compute_odometry_information_matrix` 可以给 pose graph 用。
- **点云预处理**：体素降采样 + 法线估计（我们已有）；深度双边/中值滤波可减噪声。
- 相关基础：[RGBD odometry](https://www.open3d.org/docs/latest/tutorial/pipelines/rgbd_odometry.html)、[ICP registration](https://www.open3d.org/docs/latest/tutorial/pipelines/icp_registration.html)

---

## 6. IMU / VIO（根治快速运动）

**紧耦合 VIO**（ORB-SLAM3、VINS-Mono、OpenVINS、pyorbslam3）：
- IMU 预积分 + 重力对齐 + bias 估计，提供高频位姿与更好的初始化；
- RGB-D + IMU 模式可直接输出 metric scale + gravity；
- 参考：[ORB-SLAM3/pyorbslam3](https://pypi.org/project/pyorbslam3/)、[RGB-D 惯性融合相关综述](https://ieeexplore.ieee.org/ielx8/6287639/10380310/10559591.pdf)

**我们的现状**：只把机内陀螺用于"帧间旋转初值/桥接旋转"，没有 bias 估计、没有重力约束（IMU world init 被关）。实测 IMU 累计旋转比视觉高 20% —— 说明陀螺 bias 在漂。

**代价**：高（需要标定、时间同步、滤波器/优化器）。但可以只用"静止段估 gyro bias + 重力方向约束 roll/pitch"这种轻量做法，成本中等。

---

## 7. 操作层最佳实践（零成本，官方文档明确写了）

来自 ZED 空间映射最佳实践 / Teleport / DroneDeploy：
- **缓慢平稳移动**：快速运动产生运动模糊 → 降低跟踪与几何质量（我们的 4.5 fps 下尤其致命）；
- **保持高重叠、闭合环路**：重新经过已扫描区域，能显著减少漂移；
- **光照充足、纹理丰富**：无纹理白墙/玻璃/镜面是跟踪杀手；
- **避免反光/透明表面**，保持合适距离（深度精度随距离下降，我们 depth_trunc=6m 是合理的）；
- **跟踪丢失时回到已映射区域**再继续（对应 frame-to-model 重定位思路）。
- [ZED 最佳实践（中文）](https://support.stereolabs.com/zh-cn/articles/5459585284-spatial-mapping-best-practices)、[Teleport 3D 扫描指南](https://get.teleport.varjo.com/blog/how-to-create-best-quality-3d-scans-of-your-environment-with-teleport)、[DroneDeploy 移动扫描最佳实践](https://help.dronedeploy.com/hc/en-us/articles/32522630620311-Mobile-3D-Scan-Best-Practices)

---

## 8. 给本项目的路线建议（按代价排序）

| 顺序 | 做什么 | 解决什么 | 代价 |
|---|---|---|---|
| 0 | 扫描规范：慢移、闭合环路、够光够纹理；`norender` 提帧率 | 立竿见影减层纹/失真 | 零 |
| 1 | ICP 换**多尺度 + 鲁棒核**；桥接/lost 处理（已做部分） | 移动/旋转鲁棒性 | 低（改 tracker 几十行） |
| 2 | **frame-to-model tracking**：用 `vbg.ray_cast` 出模型深度图做 ICP target | 根除漂移、丢失后可重定位 | 中（1–2 天） |
| 3 | **de-integration 重融合**：位姿跳变/复位后清局部体积重写（已有 reversible_integrator 雏形） | 根除层纹/鬼影 | 中 |
| 4 | **离线 fragment + pose graph refine**（Open3D 思路） | 最终模型质量保底 | 中（可复用现有 trajectory CSV） |
| 5 | 轻量 IMU：静止估 gyro bias + 重力约束 roll/pitch | 旋转/俯仰漂移 | 中 |
| 6 | 换 Open3D t_slam dense SLAM 或 ORB-SLAM3+TSDF 全栈 | 一次性解决跟踪+重定位+回环 | 高 |

**我倾向的顺序：0 → 1 → 2（主攻）→ 4（保底）→ 3/5/6 视时间。**

理由：我们已经有 VBG TSDF 和轨迹/位姿数据，缺的核心是（a）模型级对齐（frame-to-model）和（b）位姿更新后的重融合。这两点是业界解决"漂移+层纹"的标准答案，而且 Open3D 官方给了现成组件（`vbg.ray_cast`、`t.pipelines.slam`、`multi_scale_icp`、pose graph）。

---

## 9. 参考链接汇总

- Open3D Dense RGB-D SLAM（frame-to-model）：https://www.open3d.org/docs/latest/tutorial/t_reconstruction_system/dense_slam.html
- Open3D VBG Ray Casting：https://www.open3d.org/docs/latest/tutorial/t_reconstruction_system/ray_casting.html
- Open3D reconstruction system（fragment / multi-scale ICP / pose graph）：https://www.open3d.org/docs/latest/tutorial/reconstruction_system/register_fragments.html · https://www.open3d.org/docs/latest/tutorial/reconstruction_system/refine_registration.html
- Open3D Robust Kernels：https://www.open3d.org/docs/latest/tutorial/pipelines/robust_kernels.html
- KinectFusion 论文：https://ieeexplore.ieee.org/document/6162880
- BundleFusion（on-the-fly re-integration）：https://pure.mpg.de/rest/items/item_2351932_1/component/file_2351931/content
- ElasticFusion（surfel de-integration）：RSS 2015；公式引用见 https://workshops.aapr.at/wp-content/uploads/Proceedings/2018/proceedings.pdf
- ZED 空间映射最佳实践：https://support.stereolabs.com/zh-cn/articles/5459585284-spatial-mapping-best-practices
- Teleport 高质量 3D 扫描指南：https://get.teleport.varjo.com/blog/how-to-create-best-quality-3d-scans-of-your-environment-with-teleport
- DroneDeploy 移动扫描最佳实践：https://help.dronedeploy.com/hc/en-us/articles/32522630620311-Mobile-3D-Scan-Best-Practices
- ORB-SLAM3 的 Python 封装（RGB-D/IMU）：https://pypi.org/project/pyorbslam3/
