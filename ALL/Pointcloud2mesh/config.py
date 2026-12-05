from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ============================================================
# 通用相机内参
# ============================================================
@dataclass
class CameraIntrinsics:
    """
    相机内参定义

    含义：
    - width, height: 图像分辨率
    - fx, fy: 焦距（像素单位）
    - cx, cy: 主点（像素坐标）

    注意：
    1. width / height 必须和实际输入图像尺寸一致
    2. 如果图像分辨率发生缩放，fx/fy/cx/cy 也应按比例缩放
    3. tracking_camera / mapping_camera 可以与 input_camera 不同，
       但其内参与对应分辨率必须匹配，否则会直接影响位姿估计或建图结果
    """
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

# ============================================================
# 输入参数
# ============================================================
@dataclass
class InputConfig:
    """
    输入与预处理相关配置

    这些参数主要影响：
    - 输入帧时间戳解释方式
    - RGB/BGR 颜色通道解释方式
    - 深度图单位换算
    - 深度有效范围截断
    """

    # 输入设备时间戳单位
    device_timestamp_unit: str = "us"

    # 是否对输入帧做额外合法性校验
    # True:
    #   更安全，能更早发现输入异常；
    # False:
    #   开销更低，适合输入源稳定时使用
    validate_input_frame: bool = False

    # 输入彩色图是否为 BGR 排列
    # - OpenCV 默认常见为 BGR
    # - 某些设备或库输出可能本来就是 RGB
    # 如果设置错误，会导致颜色看起来不对，并可能影响某些依赖颜色的后续流程
    input_color_is_bgr: bool = False

    # 深度缩放因子
    # 用于把原始 depth 转成米（m）
    # 常见情况：
    # - 若深度本身已经是 float32 米单位，可保持 None
    # - 若深度是毫米整数，通常需要 scale=1000.0 或对应换算方式
    depth_scale: float | None = None

    # 深度截断距离（米）
    # 超过该距离的深度将被视为无效或被裁掉
    # 调大：
    # - 保留更远处深度
    # - 远距离噪声更多
    # 调小：
    # - 更关注近距离稳定区域
    # - 可减少远处噪声影响
    depth_trunc: float = 3.0

    # 是否只在启动初期打印一次时间戳调试信息
    # 用于确认输入时间戳单位是否正确
    print_timestamp_debug_once: bool = True

    # 相机后端
    # - openni：原来的 OpenNI 深度相机，算法不改
    # - gemini336l：奥比中光 Gemini 336L，pyorbbecsdk，彩色 + 对齐深度 + 机内 IMU
    camera_backend: str = "openni"

    gemini_width: int = 1280
    gemini_height: int = 800
    gemini_color_fps: int = 60
    gemini_depth_fps: int = 30
    gemini_min_depth_m: float = 0.17
    gemini_max_depth_m: float = 20.0
    gemini_imu_hz: int = 200
    gemini_align: str = "hw"

# ============================================================
# IMU 参数
# ============================================================
@dataclass
class IMUConfig:
    """
    串口 IMU 只给旧的外置模块做首帧世界坐标。Gemini 336L 没有这条串口，
    启动路径必须把 enable_world_init 关掉，不能等 COM6 上的四元数。
    机内陀螺不在这里，只在 tracker 里给视觉 ICP 做帧间旋转初值。

    坐标约定：
    - R_cam_imu: 固定旋转外参，把 IMU 坐标轴旋到 camera 坐标轴。
      不包含平移，不做光心对齐。
    - quaternion_convention:
      "imu_to_world" 表示四元数旋转矩阵为 IMU -> world；
      "world_to_imu" 表示四元数旋转矩阵为 world -> IMU。
      默认保留 "imu_to_world"；如果发现姿态方向反了，可以改成
      "world_to_imu" 测试。
    - initial_alignment_mode:
      "imu_absolute_world" 使用 IMU 绝对世界坐标初始化；
      "align_initial_camera_to_forward" 用启动时姿态差值把首帧相机摆正；
      "disabled" 不使用 IMU 姿态修正。
    - R_reconstruction_imu_world:
      把 IMU 自己的世界坐标轴旋到本工程重建世界坐标轴。
      如果 IMU 输出的 world 是 ENU/NED，而你希望 Open3D 模型使用另一套轴，
      应优先调这个矩阵，而不是改 tracking/mapping 逻辑。
    """

    enable_world_init: bool = True
    # False: missing/wrong COM or timeout → identity world pose, tracking can still run.
    # True: fail startup of world alignment if IMU sample is unavailable (strict rigs).
    required: bool = False

    # 串口通信参数，对应通信协议中的 0x7E 0x23 帧。
    serial_port: str = "COM6"
    serial_baudrate: int = 115200
    serial_timeout_sec: float = 0.05
    init_timeout_sec: float = 0.5

    quaternion_convention: str = "imu_to_world"
    initial_alignment_mode: str = "align_initial_camera_to_forward"

    # 旧配置兼容项，后续建议改用 initial_alignment_mode。
    # True 等价于 "align_initial_camera_to_forward"；
    # False 等价于 "imu_absolute_world"。
    zero_initial_camera_rotation: bool = True

    # 固定硬件外参：IMU 坐标轴 -> camera 坐标轴。
    #
    # 【2026-11-13 修正】原值 (0,-1,0 / 0,0,-1 / 1,0,0) 是外置 IMU 时期的标定结果，
    # 对应 IMU X=forward, Y=left, Z=up（飞机系），与本机不符。
    # 现用 Orbbec Gemini 336L 机内 IMU，轴定义见 Gemini 330 Series Datasheet v1.1:
    #   X, Y, Z = right, downward, forward relative to the camera front
    # 与 OpenCV camera 系 (x/right, y/down, z/forward) 同向同构，故旋转外参为单位阵。
    # 杆臂 t_ci 为同一外壳内的贴装位移，量级可忽略；时间基准取 device/global
    # timestamp，与深度帧同源，无需另标时延。
    # 若将来换回外置 IMU，务必重新标定，勿沿用本值。
    R_cam_imu: tuple = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    # 把 IMU 自身 world 轴旋到本工程重建 world 轴。
    # 【2026-11-13 修正】原值为全零矩阵（非旋转，任何矩阵乘后仍为零），
    # 仅在 initial_alignment_mode == "imu_absolute_world" 时被 world_initializer
    # 第 276 行读取，届时会把重建位姿整体归零。默认模式
    # "align_initial_camera_to_forward" 不读该值，故此前未暴露。
    # 改为单位阵：默认认为 IMU world 轴与重建 world 轴一致。
    # 若实测 IMU 输出为 ENU/NED 而模型需另一套轴，在此填入对应旋转，不要改主逻辑。
    R_reconstruction_imu_world: tuple = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )

# ============================================================
# Tracking 参数
# ============================================================
@dataclass
class TrackingConfig:
    """
    跟踪模块（位姿估计）参数

    主要控制：
    - 跟踪线程轮询节奏
    - VO/ICP 对输入质量的要求
    - 单帧旋转/平移的接受范围
    - IMU 是否参与初始化 / 失败回退
    - profiling 与调试输出
    - 向 mapping 发送数据的频率
    """

    # tracking 线程空转时的 sleep 时间（毫秒）
    # 调大：
    # - 降低 CPU 占用
    # - 会增加一点响应延迟
    # 调小：
    # - 响应更及时
    # - CPU 占用可能上升
    sleep_ms: int = 1

    # 跟踪后端
    # 可选：
    # - "cpu_rgbd": 使用旧的 Open3D legacy RGBD odometry
    # - "gpu_icp" : 使用新增 CUDA Tensor ICP tracker
    tracking_backend: str = "gpu_icp"

    # ---------------- 位姿来源（仅 tracking_backend="cpu_rgbd" 生效） ----------------
    # "vo"  : 原链路。ICP -> fitness/rmse/info_trace 门 -> 可观测性门 -> 平移决策 ->
    #         清零出口 -> 复位降级状态机 -> 重力锁 -> VO-IMU 残差门 -> 回环。
    # "imu" : 纯 IMU 主干。上列整段分支群全部旁路，位姿唯一来源是 ImuOdometry
    #         （陀螺积分旋转 + 加速度去重力后双积分平移 + ZUPT 零速校正）。
    #         视觉只剩两个职责：给 mapper 供点云；可选的低频平移观测。
    #
    # 必须认清的风险（这是物理限制，不是参数能调的）：
    #   1) 加速度双积分的误差按 t^2 增长。零偏残差 0.01 m/s^2 时，走 10 s 就能偏出
    #      0.5 m。没有绝对观测，纯 IMU 撑不住长时间建图。
    #   2) ZUPT 是唯一的重锚机会：每一步都停一下，漂移会被压回零；一路平滑走不停，
    #      漂移无处可修。imu_odom_zupt=1 的帧占比就是这套方案的"氧气"。
    #   3) 原来的回环没有了，长回路不会收回来；要收只能用 imu_odom_vision_correct_every
    #      打开低频视觉平移观测，代价是这一步不再是"纯"IMU。
    # 默认保持 "vo"，行为与改造前完全一致。
    odometry_source: str = "vo"

    # ZUPT（零速修正）开关。关掉就没有任何绝对参照，纯 IMU 会一直漂。
    imu_odom_zupt_enable: bool = True

    # 静止判据：窗口内陀螺峰值（rad/s）与 |‖a‖-g|（m/s^2）同时满足才判静止。
    # 调大：更容易判静止 -> 漂移压得住，但真慢走会被吃掉位移（车/云台缓移尤其危险）。
    # 调小：判静止更严 -> 位移保留多，但零偏估计收敛慢、漂移大。
    imu_odom_zupt_gyro_max_rad_s: float = 0.15
    imu_odom_zupt_accel_tol: float = 1.5

    # 判静止的三道闸（缺一不可，都是实测踩出来的）：
    #   min_still_duration：窗口太短时 1 m/s^2 加速只让 ‖a‖ 偏 0.05，看不出在动。
    #   max_v_drift       ：匀加速下速度持续增长、真静止纹丝不动，唯一能分开两者的量。
    #   max_speed         ：匀速时 drift≈0，只看 drift 会把匀速整段当静止清零，位移全丢。
    imu_odom_zupt_min_still_duration: float = 0.20
    imu_odom_zupt_max_v_drift: float = 0.05
    imu_odom_zupt_max_speed: float = 0.15

    # 零偏学习保护：连续静止够久才学（起步那一帧速度也≈0，会命中 ZUPT 但窗口比力
    # 含真实加速度，学进去就把 ba 一次写偏 0.05 = 每帧少积 0.05*dt，位移系统性偏小）；
    # 单次修正限幅；且窗口比力与上一次干净静止窗之差必须小于 accel_jump。
    imu_odom_zupt_bias_min_still_duration: float = 0.50
    imu_odom_zupt_bias_max_ba_step: float = 0.02
    imu_odom_zupt_bias_max_bg_step: float = 0.01
    imu_odom_zupt_bias_max_accel_jump: float = 0.10

    # 重力模长（m/s^2）。重力方向由首次静止窗口锁定（g_w = -R_wc @ f_cam）。
    imu_odom_gravity_mag: float = 9.81

    # 单窗最大时长（秒）。超过即视为断流：只积分旋转，不推进平移。
    # 与 imu/onboard_relative.py 的 0.5 s 口径保持一致，避免一次断流把位置弹到几米外。
    imu_odom_max_dt: float = 0.5

    # 速度硬上限（m/s）与单帧位移硬上限（米）。防止积分发散直接顶掉 mapper 的位姿跳变门
    # （mapping.max_mapping_pose_jump_trans=0.15）。超限置 imu_odom_speed_clamped /
    # imu_odom_trans_clamped 并清速度，便于事后定位。
    imu_odom_max_speed: float = 3.0
    imu_odom_max_delta_trans: float = 0.6

    # 静止段在线零偏估计的 EMA 系数。越大收敛越快，但单窗噪声进来也越多。
    imu_odom_bg_ema: float = 0.05
    imu_odom_ba_ema: float = 0.05

    # 低频视觉平移观测（可选，纯 IMU 下唯一的绝对平移参照）。
    # 0 = 关闭，严格纯 IMU。N>0 = 每 N 帧用一次 ICP 平移做互补滤波校正位置与速度。
    # 打开后这一路不再是"纯"IMU：位移精度回到视觉水平，但会重新引入 ICP 的退化失效。
    imu_odom_vision_correct_every: int = 0
    imu_odom_vision_correct_gain: float = 0.35
    imu_odom_vision_correct_gain_v: float = 0.20
    # 视觉观测的采纳上限（米/帧）。超过即丢弃——这么大的单帧平移基本都是误配。
    imu_odom_vision_correct_max_trans: float = 0.35

    # 是否维护 LocalMap（供 gpu_icp 的 frame-to-model 跟踪与丢失重定位使用）
    # None = 自动：仅 tracking_backend == "gpu_icp" 时启用
    # 说明：cpu_rgbd 下强制启用没有收益（CPU tracker 不消费），
    #      只会每帧白做一次深度反投影 + 体素插入，并常驻 local_map_max_points 点内存
    enable_local_map: bool | None = None

    # 认为当前帧“可用于跟踪”的最少有效像素数
    # 调大：
    # - 对输入质量要求更高
    # - 能减少坏帧误跟踪
    # - 可能更容易丢帧
    # 调小：
    # - 更容易接受弱纹理/弱深度帧
    # - 误匹配风险上升
    min_valid_pixels: int = 500

    # 单帧允许的最大旋转角（度）。
    # 必须低于 mapping.max_mapping_pose_jump_rot_deg（8.0）。
    # 跟踪接受的一包不能大到建图按单包瞬移拒绝。
    max_rotation_deg_per_frame: float = 15.0

    # 静止帧的视觉旋转死区（度）。
    # 2026-11-15 修复：实测 IMU 判定静止的 211 帧里 209 帧采用了视觉旋转，
    # 平均 0.62°/帧、累计 130°（同期 IMU 只测到 0.23°/帧）——ICP 在静止时
    # 把噪声当旋转累积，"站着不动位姿也在转"，直接造成拼接角度错位。
    # 当 IMU 判定静止且视觉转角 <= 该值时，判定为 ICP 噪声，旋转归零。
    stationary_rot_deadband_deg: float = 1.0

    # 认为“旋转主导”的阈值角度（度）
    # 2026-11-15 修复层纹：原值 8°，但低帧率下每帧只转 0.5~2°，
    # 该条件从不触发 -> 旋转时 ICP 沿墙面滑出的 5~20mm 假平移被接受并写进 TSDF。
    # 降到 2° 并把平移帽压到 3cm；另外用 IMU 角速度识别"正在旋转"（见下）。
    rotation_dominant_angle_deg: float = 2.0

    # 2026-11-15：IMU 角速度阈值（rad/s）。陀螺 >= 该值且视觉也在转时，
    # 直接按"旋转主导"处理（低帧率下比单帧角度更可靠）。0.03 rad/s ≈ 1.7°/s。
    rotation_gyro_threshold_rad_s: float = 0.03

    # 旋转主导时的平移上限（米）。
    # 必须严于 max_translation_per_frame。只在旋转主导分支里当作平移上限，
    # 用来压掉纯转动时 ICP 造出来的假平移。
    # 2026-11-15：0.15 -> 0.03。实测旋转帧接受的假平移 5~20mm/帧，累计 0.43m 造成层纹。
    max_translation_when_rotating: float = 0.03

    # 信息矩阵 / Hessian / 对齐质量相关的最小阈值
    # 通常用于判定当前配准是否“信息量足够”
    # 调大：
    # - 只接受更高质量匹配
    # - 更稳，但更容易拒绝更新
    # 调小：
    # - 接受更多帧
    min_info_trace: float = 1e5

    # 几何可观测性门控开关。
    # fitness/rmse/info_trace/score 四个量同源，退化解必然全部为绿（fit≈1、rmse≈0、
    # score=1.0），无法识别"位姿沿平面法向缓慢漂移"。这个门控改看当前帧点云自身的
    # 空间分布：把位置协方差做一次特征分解，最小/最大特征值比低于阈值即视为几何退化，
    # 此时只扣掉平移中沿不可观测方向的分量，切向分量与旋转保持原样。
    # 关掉即完全恢复改造前行为。
    obs_gate_enable: bool = True

    # 退化判据阈值：位置协方差 λ_min / λ_max。
    # 调大：更容易判退化，抑制更积极，但开阔结构场景可能误伤部分平移。
    # 调小：更保守，只在极扁平几何（单面白墙、大面积玻璃）下介入。
    # 参考量级：房间/墙角 0.05~0.3；单面白墙充满视野 <1e-3。
    obs_min_eig_ratio: float = 0.02

    # 纯视觉参考帧兜底（cpu_rgbd）。
    # _bridge_reference_after_loss 原本把“推进参考帧”硬绑在“有 IMU 先验”上：
    # 机内 IMU 一旦归零（gyro_samples=0 / imu_delta_ok=False），它就只剩
    # `if not imu_prior_ok: return` 这一条路。参考帧冻结 → ICP 对应点全部落在
    # 走开后的旧视野上 → success 恒 False → success=False 又不推进参考帧，
    # 单向不可逆，跟踪永久 lost、mapper 永久断供。
    # 该值为纯视觉复位门槛：连续视觉失败达到该帧数且 IMU 仍不可用，就按当前帧
    # 复位参考帧，并置 vo_degraded 让 mapper 冻结融合等重锚定。
    # 调大：更保守，不会因 IMU 短暂抖动丢掉位移；调小：恢复更快。
    # 代价：复位会丢掉旧参考帧到当前帧之间的那段平移（只丢运动，不写假位姿）。
    vo_reset_fail_frames: int = 3

    # 复位后的冷却帧数：留给新参考帧一次真正的配准机会。
    # 置 0 会退化成“每帧都复位”，此时相邻帧几乎同视，ICP 必然成功但位姿不动，
    # 等于用假成功掩盖真丢帧，务必保留非零值。
    vo_reset_cooldown_frames: int = 3

    # 单帧最小平移阈值（米）
    # 小于此值时，可能被认为“几乎没动”
    # 调大：
    # - 更不容易认定为有效位移，可抑制小噪声抖动
    # 调小：
    # - 对细微运动更敏感，更容易受到噪声影响
    min_translation_per_frame: float = 0.0001

    # 单帧最大平移阈值（米）。
    # 必须低于 mapping.max_mapping_pose_jump_trans（0.15）。
    max_translation_per_frame: float = 0.35

    # 平移平滑系数，通常范围建议在 [0, 1]
    # 越接近 0：更平滑、更保守
    # 越接近 1：更相信当前帧估计、响应更快
    # 如果轨迹抖动明显，可适当减小
    # 如果跟踪反应太钝，可适当增大
    trans_smooth_alpha: float = 1.0

    # ========================================================
    # GPU ICP 后端参数
    # ========================================================

    # Open3D CUDA device
    gpu_device: str = "CUDA:0"

    # tracking 点云 voxel 下采样体素大小（米）
    # 调大：
    # - 点更少，速度更快
    # - 位姿精度下降
    # 调小：
    # - 点更多，位姿更细
    # - 速度变慢
    gpu_tracking_voxel_size: float = 0.04

    # tracking 点云从 depth 图生成时的 stride
    gpu_tracking_pcd_stride: int = 2

    # ICP 最大对应距离（米）
    # 过小：
    # - 快速运动时找不到对应
    # 过大：
    # - 错误对应变多
    gpu_icp_max_correspondence_distance: float = 0.08

    # ICP 迭代次数
    gpu_icp_max_iteration: int = 8

    # 法线估计半径（米）
    gpu_normal_radius: float = 0.08

    # 法线估计最多邻居数
    gpu_normal_max_nn: int = 12

    # ICP fitness 最小阈值
    # GPU ICP 没有旧 odometry 的 info matrix，所以用 fitness/rmse 判断质量
    gpu_min_icp_fitness: float = 0.12

    # ICP RMSE 最大阈值（米）
    gpu_max_icp_rmse: float = 0.055

    # point-to-plane 失败时，是否回退到 point-to-point
    gpu_allow_point_to_point_fallback: bool = True

    # ========================================================
    # Frame-to-model / LocalMap tracking 参数
    # ========================================================

    # 是否启用 current frame -> local map 的跟踪模式
    use_map_tracking: bool = True

    # local map 至少多少点以后才启用 frame-to-model
    map_tracking_min_points: int = 3000

    # frame-to-model ICP 最大对应距离
    map_tracking_max_correspondence_distance: float = 0.15

    # frame-to-model ICP 的质量门限
    map_min_icp_fitness: float = 0.22
    map_max_icp_rmse: float = 0.045

    # frame-to-model 单帧允许的最大相对位姿跳变
    map_max_delta_trans: float = 0.06
    map_max_delta_rot_deg: float = 10.0

    # local map ICP 失败后的冷却帧数，避免每帧重复尝试和刷屏
    map_icp_cooldown_after_fail: int = 3

    # lost 状态下，每隔多少帧尝试一次 local map relocalization
    relocalize_try_interval: int = 2

    # tracking lost 状态日志打印间隔
    lost_print_interval: int = 30

    # lost 后是否允许用整张 local map 做一次更宽松的重定位兜底。
    # 只在相机附近 local target 不足或失败时启用，不影响正常 frame-to-model。
    relocalize_use_full_map_fallback: bool = True

    # 全局重定位使用的最大对应距离和质量门限。
    # 相比正常 map ICP 更宽松，目的是让“已经丢了”的相机有机会接回。
    relocalize_full_map_max_correspondence_distance: float = 0.30
    relocalize_full_map_min_fitness: float = 0.08
    relocalize_full_map_max_rmse: float = 0.09

    # local map 至少多少点才允许作为 tracking target
    local_map_min_points_for_tracking: int = 1500

    # ---------- frame-to-model 位姿修正（2026-11-16 跟踪升级） ----------
    # 帧间 ICP 在正常速度下会累积误差（层纹/漂移）。开启后 tracker 每帧再用
    # LocalMap 的累积模型点云做一次 ICP，把位姿拉回全局一致位置。
    # 只在"小幅度修正"内生效（超过 max_trans/max_rot 视为误匹配丢弃），
    # 避免把位姿拉飞。
    # 2026-11-16：采集帧率修复后（30fps、帧间旋转 0.9~1.3°），位姿总体可信，
    # 重新启用 frame-to-model；8~15fps 旧数据下会正反馈，若用旧数据需手动关闭。
    frame_to_model_enable: bool = True
    frame_to_model_max_corr: float = 0.15
    frame_to_model_max_trans: float = 0.10
    frame_to_model_max_rot_deg: float = 3.0
    # 每 N 帧做一次 frame-to-model（摊薄 t 版 ICP 开销），target 点数上限
    frame_to_model_interval: int = 2
    frame_to_model_max_points: int = 20000

    # local map 下采样体素
    local_map_voxel_size: float = 0.025

    # local map 最大点数，太大会拖慢 ICP
    local_map_max_points: int = 100000

    # 只取相机附近多少米的局部地图参与 ICP
    local_map_radius: float = 3.0

    # tracking -> mapping 的送包步长，单位：帧。
    # 必须是 1：每一个被接受的跟踪位姿都要进队列。
    # 隔帧送包会在建图侧留下位姿空洞，下一次融合相对上次融合的锚点可以跳过十多度。
    output_mapping_stride: int = 1

# ============================================================
# Mapping 参数
# ============================================================
@dataclass
class MappingConfig:
    """
    建图模块参数

    主要控制：
    - mapping 队列大小
    - TSDF 体素分辨率
    - 深度融合截断距离
    - 什么情况下允许 integrate
    - mesh 抽取频率与展示门槛
    - 模型输出目录
    """

    # mapping 输入队列容量。队列保存每一个已接受的跟踪包，按顺序融合。
    # 满了以后跟踪线程阻塞等待，不丢中间包。不靠丢包维持“实时”。
    # 单包大约是一帧彩色+深度；64 是内存上限，不是抽帧步长。
    # TSDF 体素仍是 voxel_length，不因追赶而放粗。
    queue_size: int = 64

    # TSDF 体素边长（米）
    # 调小：
    # - 模型更精细，内存与计算开销更高
    # 调大：
    # - 模型更粗，但速度更快、占用更低
    # 范围：0.005~0.02
    voxel_length: float = 0.02

    # TSDF 截断距离（米）
    # 一般建议与 voxel_length 保持合理比例
    # 截断太小：融合范围过窄，噪声敏感
    # 截断太大：边界会更厚、更糊
    sdf_trunc: float = 0.05

    # 是否仅在“检测到有足够运动”时才 integrate
    # True:
    # - 可减少重复融合、静止帧堆积
    # - 代价：ZUPT / 静止段把 translation_norm 清零后，运动门判为「没动」，
    #   TSDF 长时间不融合（实测 integrated_frames 卡在 2~3，mesh 顶点只涨 1.4k）。
    # False:
    # - 每次都尽量融合。静止帧重复积分同一批体素，权重累积但几何不变，
    #   消耗的是 integrate 时间而不是精度，当前 integrate_ms≈0 完全承受得起。
    integrate_only_when_motion: bool = False

    # 允许 integrate 的最小旋转角阈值（度）
    # 若旋转或平移至少有一个达到阈值，就认为有运动
    min_integrate_rot_deg: float = 0.3

    # 允许 integrate 的最大旋转角阈值（度）。
    # 与 tracking.max_rotation_deg_per_frame 对齐。跟踪已经接受的转动不能再被融合门拒掉，
    # 否则锚点停住，后面的包会相对上次融合位姿挖出一个大洞。
    max_integrate_rot_deg: float = 8.0

    # 允许 integrate 的最小平移阈值（米）
    # 平移或旋转任一达到条件即触发融合
    min_integrate_trans_m: float = 0.0015

    # 抽取 mesh 的间隔
    # 调小：mesh 更新更频繁，显示更及时
    # 调大：可视化模型刷新更慢
    # 2026-11-15 fps 优化：5 -> 8。全量 Marching Cubes 实测 84~112 ms/次，
    # 降到每 8 个融合帧一次可把 mapping 线程的 MC 开销降约 37%。
    mesh_update_interval: int = 8

    # 只有 mesh 顶点数超过该阈值时，才认为值得展示/更新
    # 用于过滤极小、无意义的初期 mesh
    mesh_min_vertices_to_show: int = 10

    # 只控制脏块增量记账。预览窗口始终是整张 extract_triangle_mesh，
    # 不会把逐块方片送进 last_mesh。
    use_incremental_mesh: bool = False

    # 旧的毫秒节流。实时预览已改回按 mesh_update_interval 个已融合帧抽一次整网。
    mesh_full_interval_ms: float = 1200.0

    # tracking lost 时 mapping 暂停日志打印间隔
    mapping_lost_print_interval: int = 30

    # 相对「上一次真正写入 TSDF 的位姿」超过下面的门限就进入 PENDING_GAP。
    # 缺口里的帧一律不写。只有回到 0.02m / 2° 内才恢复。超时则丢掉这一段。
    # 2026-11-15 质量修复：原值 0.55 m / 22.5° 会把"复位/重力锁一次性拉回"造成的
    # 20° 级位姿突跳放行并融进 TSDF，直接产生平行层叠。收紧到 0.15 m / 8°：
    # 超限帧交给 GapResolver 挂起（30 帧/3 s 后丢弃），宁可有空洞，不要层叠。
    max_mapping_pose_jump_trans: float = 0.15
    max_mapping_pose_jump_rot_deg: float = 8.0
    MAX_GAP_FRAMES: int = 30
    MAX_GAP_SECONDS: float = 3.0
    gap_resume_trans_m: float = 0.02
    gap_resume_rot_deg: float = 2.0
    MAX_DIRTY_BLOCKS: int = 4096
    # 增量 mesh 的抽取步长基准。必须等于 voxel_length，否则 stride>1：
    # 块 core 边界落不到采样格点上，相邻块各插各的，接缝处直接出台阶。
    # 想降面数请改 voxel_length，不要单独调大这里。
    mesh_preview_voxel: float = 0.02
    texture_tile_res: int = 4
    texture_tile_px: int = 64
    keyframe_lru: int = 32
    keyframe_ring: int = 256

    # local_map 点云生成下采样体素
    local_map_frame_pcd_voxel_size: float = 0.03

    # local_map 点云生成 stride
    local_map_frame_pcd_stride: int = 4

    # 模型保存目录
    # 支持相对路径，主流程中会统一解析为绝对路径
    model_dir: str = str(BASE_DIR / "model")

    # 输出 mesh 坐标修正。只作用于抽取/保存/后处理输出，不影响 TSDF 内部融合。
    # 默认给 Open3D 相机系常见的 Y-down 结果做 180 度 X 轴旋转，
    # 让导出的模型更接近 Y-up 的建模坐标习惯。
    apply_output_axis_transform: bool = True

    R_output_from_reconstruction: tuple = (
        (1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
        (0.0, 0.0, -1.0),
    )

    # 是否在输出 mesh 上做水平 yaw 自动对齐。
    # 用顶点在 XZ 平面的 PCA 主方向估计“房间长轴”，再绕 Y 轴旋转到 X 轴。
    # 注意：这不是 IMU 校正。为了确认 IMU 是否真正生效，默认关闭。
    auto_align_output_yaw: bool = False

    # 至少多少顶点才执行 PCA yaw 对齐，避免初始小片噪声误判。
    auto_align_min_vertices: int = 500

    # PCA 主方向和坐标轴夹角小于该阈值时不旋转，避免微小噪声导致输出抖动。
    auto_align_min_angle_deg: float = 2.0

    output_translate_to_positive: bool = False

# ============================================================
# Render 参数
# ============================================================
@dataclass
class RenderConfig:
    """
    渲染与显示相关参数
    """

    # 是否启用渲染线程
    # False:
    # - 不创建渲染流程
    # True:
    # - 启用可视化窗口与状态展示
    enabled: bool = True

    # 渲染帧率
    # 2026-11-15 fps 优化：20 -> 12。渲染在主线程跑 Open3D 窗口，
    # 每次 mesh 更新还要全量拷贝 30 万顶点几何；12 fps 预览足够，能明显让出 CPU。
    fps: float = 12.0

    # 窗口标题
    window_name: str = "TSDF Fusion (Pipeline)"

    # 渲染窗口尺寸
    # 只影响显示窗口，不影响实际 tracking/mapping 分辨率
    width: int = 1280
    height: int = 720

    # ========================================================
    # 相机运动可视化（板块一：相机移动）
    # ========================================================

    # 是否在渲染窗口中叠加相机轨迹与当前相机位姿
    enable_camera_trail: bool = True

    # 可视化轨迹最大点数（满了隔点抽稀一次；不影响 CSV 全量记录）
    camera_trail_max_points: int = 6000

    # 可视化抽稀阈值（米）：相机位移小于该值时不新增轨迹点。
    # 0 表示逐帧落点（静止时会堆点）。
    camera_trail_min_point_dist: float = 0.01

    # 当前相机锥体尺寸（米）
    camera_trail_axis_size: float = 0.12

    # 是否显示“当前相机”的锥体（光心 + 朝向）
    camera_trail_show_camera: bool = True

    # 是否把逐帧位姿落盘为 CSV（供离线分析 / 出图）
    camera_trail_save_csv: bool = True

    # CSV 目录；留空则使用 logging.log_dir
    camera_trail_csv_dir: str = ""

    # 只显示轨迹、不显示 TSDF mesh。
    # 打开后窗口里只有相机轨迹 + 当前位姿锥体，用来单独校验“相机走得对不对”。
    camera_trail_only: bool = False

# ============================================================
# 日志参数
# ============================================================
@dataclass
class LogCategoryConfig:
    """
    单类日志配置。

    enabled:
        是否启用该类日志。
    interval:
        按 frame_id 节流打印时的间隔。
        例如 interval=30 表示每 30 帧打印一次。
    """
    enabled: bool = False
    interval: int = 30

@dataclass
class LoggingConfig:
    """
    统一日志配置。

    设计：
    - enable_console 控制是否允许 ModuleLogger 输出到控制台
    - save_log 控制是否通过 LogRedirectManager 保存 stdout/stderr 到文件
    - 每个 LogCategoryConfig 控制一类日志是否打印及按 frame_id 节流间隔
    """

    # 总控制：False 时关闭 ModuleLogger 的所有控制台输出。
    # 注意：save_log 的 stdout/stderr 文件重定向仍由 LogRedirectManager 独立控制。
    enable_console: bool = True

    # 是否把 stdout/stderr 同时保存到文件。
    # 控制 LogRedirectManager 是否创建 log 文件；不决定某类日志是否生成。
    save_log: bool = True

    # 日志文件目录，仅在 save_log=True 时使用。
    log_dir: str = str(BASE_DIR / "log")

    # 日志文件名前缀，仅在 save_log=True 时使用。
    log_prefix: str = "log"

    # 性能耗时日志：
    # - tracker 每帧 validate/preprocess/pcd/icp/post/total
    # - mapper preprocess/gate/integrate/extract_mesh/normal/total
    profile: LogCategoryConfig = field(default_factory=lambda: LogCategoryConfig(
        enabled=False,
        interval=30,
    ))

    # 低层调试日志：
    # - ICP reject 的详细 rot/trans/fitness/rmse
    # - timestamp debug
    # - 其他开发阶段诊断信息
    debug: LogCategoryConfig = field(default_factory=lambda: LogCategoryConfig(
        enabled=True,
        interval=30,
    ))

    # 通用生命周期状态：
    # - pipeline/scanner/tracker/mapper 初始化、启动、停止
    # - 配置打印
    # - 不属于 tracking/mapping/pose 专项的普通状态信息
    status: LogCategoryConfig = field(default_factory=lambda: LogCategoryConfig(
        enabled=True,
        interval=30,
    ))

    # tracking 状态日志：
    # - tracking lost 进入/持续提示
    # - tracking worker 每隔一段输出 frame/mode/success/fps
    # - 不含重定位尝试细节，重定位由 relocalization 控制
    tracking_state: LogCategoryConfig = field(default_factory=lambda: LogCategoryConfig(
        enabled=True,
        interval=10,
    ))

    # 重定位日志：
    # - lost 后尝试局部/全局地图重定位
    # - 重定位成功/失败原因、target 点数、fitness/rmse
    relocalization: LogCategoryConfig = field(default_factory=lambda: LogCategoryConfig(
        enabled=True,
        interval=1,
    ))

    # mapping 状态日志：
    # - mapping paused/resumed
    # - integrated/mesh_vertices/fps 周期信息
    mapping_state: LogCategoryConfig = field(default_factory=lambda: LogCategoryConfig(
        enabled=True,
        interval=10,
    ))

    # 位姿/坐标轴日志：
    # - IMU 首帧四元数
    # - camera_to_world / imu_to_world / world_to_camera 的 rpy 和 x/y/z 轴方向
    pose: LogCategoryConfig = field(default_factory=lambda: LogCategoryConfig(
        enabled=True,
        interval=1,
    ))

    # 警告日志：
    # - pose jump reject
    # - local map/normal update failed
    # - 串口 IMU checksum/帧格式异常
    warning: LogCategoryConfig = field(default_factory=lambda: LogCategoryConfig(
        enabled=True,
        interval=1,
    ))

    # 保存类日志：
    # - mesh 保存成功/失败
    # - 保存路径提示
    save: LogCategoryConfig = field(default_factory=lambda: LogCategoryConfig(
        enabled=True,
        interval=1,
    ))

# ============================================================
# 总配置
# ============================================================
@dataclass
class PipelineConfig:
    """
    总配置入口

    设计原则：
    - 所有运行参数尽量从这里集中管理
    - main_pipeline.py 作为唯一配置分发入口

    配置分层：
    - input_camera   : 输入设备原始分辨率对应内参
    - tracking_camera: 跟踪使用的内参，通常可低分辨率以提升速度
    - mapping_camera : 建图使用的内参，通常与输入一致或较高
    - input          : 输入预处理参数
    - imu            : IMU 首帧世界坐标初始化参数
    - tracking       : 跟踪参数
    - mapping        : 建图参数
    - render         : 渲染参数
    - logging        : 日志参数
    """

    # --------------------------------------------------------
    # 三套相机参数
    # --------------------------------------------------------

    # 输入设备原始内参
    # 应与 UnifiedDepthScanner 实际输出图像完全匹配
    input_camera: CameraIntrinsics = field(default_factory=lambda: CameraIntrinsics(
        width=640,
        height=480,
        fx=525.0,
        fy=525.0,
        cx=319.5,
        cy=239.5,
    ))

    # tracking 使用的相机内参
    tracking_camera: CameraIntrinsics = field(default_factory=lambda: CameraIntrinsics(
        width=320,
        height=240,
        fx=262.5,
        fy=262.5,
        cx=159.75,
        cy=119.75,
    ))

    # mapping 使用的相机内参
    mapping_camera: CameraIntrinsics = field(default_factory=lambda: CameraIntrinsics(
        width=640,
        height=480,
        fx=525.0,
        fy=525.0,
        cx=319.5,
        cy=239.5,
    ))

    # --------------------------------------------------------
    # 分模块配置
    # --------------------------------------------------------
    input: InputConfig = field(default_factory=InputConfig)
    imu: IMUConfig = field(default_factory=IMUConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    mapping: MappingConfig = field(default_factory=MappingConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

