import time
import numpy as np
import open3d as o3d

from ..common.types import RGBDFrame, TrackingResult
from ..imu.onboard_relative import relative_camera_motion, rotation_aligning, summarize_interval
from ..input.rgbd_preprocessor import RGBDPreprocessor
from .loop_closure import CpuLoopClosure
from .odo_log import OdoLog, pose_fields, rot_to_rotvec
from .imu_odometry import ImuOdometry

class Tracker:
    """
    基于 RGBD Odometry 的 tracking 前端。
    时间统一使用 frame.device_timestamp。
    """

    def __init__(
        self,
        imu_manager=None,
        width=320,
        height=240,
        fx=262.5,
        fy=262.5,
        cx=159.75,
        cy=119.75,
        input_color_is_bgr=False,
        depth_scale=None,
        depth_trunc=2.0,
        min_valid_pixels=1000,

        max_rotation_deg_per_frame=12.0,
        # 2026-11-15 修复：静止帧视觉旋转死区（IMU 判静止且视觉转角<=该值时归零）。
        stationary_rot_deadband_deg=1.0,
        rotation_dominant_angle_deg=0.25,
        # 2026-11-15 修复层纹：IMU 角速度阈值（rad/s），用于识别"正在旋转"。
        rotation_gyro_threshold_rad_s=0.03,

        max_translation_when_rotating=0.008,
        min_info_trace=5e5,
        min_translation_per_frame=0.0008,
        max_translation_per_frame=0.03,
        trans_smooth_alpha=0.3,

        min_imu_rot_deg_per_frame=0.30,

        imu_as_vo_init_only=True,
        allow_imu_fallback_when_vo_fails=True,

        # ---------- 纯 IMU 主干（odometry_source="imu" 时生效） ----------
        odometry_source="vo",
        imu_odom_gravity_mag=9.81,
        imu_odom_max_dt=0.5,
        imu_odom_max_speed=3.0,
        imu_odom_zupt_enable=True,
        imu_odom_zupt_gyro_max_rad_s=0.15,
        imu_odom_zupt_accel_tol=1.5,
        imu_odom_zupt_min_still_duration=0.20,
        imu_odom_zupt_max_v_drift=0.05,
        imu_odom_zupt_max_speed=0.15,
        imu_odom_zupt_bias_min_still_duration=0.50,
        imu_odom_zupt_bias_max_ba_step=0.02,
        imu_odom_zupt_bias_max_bg_step=0.01,
        imu_odom_zupt_bias_max_accel_jump=0.10,
        imu_odom_bg_ema=0.05,
        imu_odom_ba_ema=0.05,
        imu_odom_max_delta_trans=0.6,
        imu_odom_vision_correct_every=0,
        imu_odom_vision_correct_gain=0.35,
        imu_odom_vision_correct_gain_v=0.20,
        imu_odom_vision_correct_max_trans=0.35,

        # 几何可观测性门控（与 fitness/rmse 完全解耦）
        obs_gate_enable=True,
        obs_min_eig_ratio=0.02,

        # 纯视觉参考帧兜底：机内 IMU 不可用时的复位门槛与冷却帧数
        vo_reset_fail_frames=6,
        vo_reset_cooldown_frames=3,

        imu_world_initializer=None,
        debug_print_odom=False,

        # frame-to-model 位姿修正（2026-11-16）
        local_map=None,
        frame_to_model_enable=True,
        frame_to_model_max_corr=0.15,
        frame_to_model_max_trans=0.10,
        frame_to_model_max_rot_deg=3.0,
        frame_to_model_interval=2,
        frame_to_model_max_points=20000,

        # profiling
        enable_profile=True,
        profile_print_interval=30,
    ):
        self.imu_manager = imu_manager
        self.min_valid_pixels = min_valid_pixels

        self.preprocessor = RGBDPreprocessor(
            width=width,
            height=height,
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            input_color_is_bgr=input_color_is_bgr,
            depth_scale=depth_scale,
            depth_trunc=depth_trunc,
            convert_rgb_to_intensity=True,
        )

        self.option = o3d.pipelines.odometry.OdometryOption()
        self.option.depth_diff_max = 0.07

        self.max_rotation_deg_per_frame = max_rotation_deg_per_frame
        self.stationary_rot_deadband_deg = float(stationary_rot_deadband_deg)
        self.rotation_dominant_angle_deg = rotation_dominant_angle_deg
        self.rotation_gyro_threshold_rad_s = float(rotation_gyro_threshold_rad_s)

        self.max_translation_when_rotating = max_translation_when_rotating
        self.min_info_trace = min_info_trace
        self.min_translation_per_frame = min_translation_per_frame
        self.max_translation_per_frame = max_translation_per_frame
        self.trans_smooth_alpha = trans_smooth_alpha

        self.min_imu_rot_deg_per_frame = min_imu_rot_deg_per_frame

        self.imu_as_vo_init_only = imu_as_vo_init_only
        self.allow_imu_fallback_when_vo_fails = allow_imu_fallback_when_vo_fails

        # ---------- 纯 IMU 主干 ----------
        # odometry_source="imu" 时，track() 直接走 _track_impl_imu：
        #   ICP / fitness 门 / info_trace 门 / 可观测性门 / 平移决策 /
        #   陀螺接管 / 复位降级状态机 / 重力锁 / VO-IMU 残差门 / 回环 全部不执行。
        # 位姿链唯一来源是 ImuOdometry（陀螺积分旋转 + 加速度双积分平移 + ZUPT）。
        self.odometry_source = str(odometry_source or "vo").lower().strip()
        if self.odometry_source not in ("vo", "imu"):
            self.odometry_source = "vo"
        self.imu_odom = ImuOdometry(
            gravity_mag=imu_odom_gravity_mag,
            max_dt=imu_odom_max_dt,
            max_speed=imu_odom_max_speed,
            zupt_enable=imu_odom_zupt_enable,
            zupt_gyro_max_rad_s=imu_odom_zupt_gyro_max_rad_s,
            zupt_accel_tol=imu_odom_zupt_accel_tol,
            zupt_min_still_duration=imu_odom_zupt_min_still_duration,
            zupt_max_v_drift=imu_odom_zupt_max_v_drift,
            zupt_max_speed=imu_odom_zupt_max_speed,
            zupt_bias_min_still_duration=imu_odom_zupt_bias_min_still_duration,
            zupt_bias_max_ba_step=imu_odom_zupt_bias_max_ba_step,
            zupt_bias_max_bg_step=imu_odom_zupt_bias_max_bg_step,
            zupt_bias_max_accel_jump=imu_odom_zupt_bias_max_accel_jump,
            bg_ema=imu_odom_bg_ema,
            ba_ema=imu_odom_ba_ema,
            max_delta_trans=imu_odom_max_delta_trans,
            vision_correct_every=imu_odom_vision_correct_every,
            vision_correct_gain=imu_odom_vision_correct_gain,
            vision_correct_gain_v=imu_odom_vision_correct_gain_v,
            vision_correct_max_trans=imu_odom_vision_correct_max_trans,
        )
        self._imu_odom_hold_reason = ""

        # 几何可观测性门控：只看点云自身的空间分布，不看 ICP 的 fitness/rmse。
        # 这两者同源，退化解必然全绿，必须用独立的几何量才能识别。
        self.obs_gate_enable = bool(obs_gate_enable)
        self.obs_min_eig_ratio = float(obs_min_eig_ratio)

        # 纯视觉参考帧兜底参数。vo_reset_fail_frames 是"IMU 完全不可用时还允许
        # 继续拿旧参考帧硬配多少帧"，超过就按当前帧重置参考帧；
        # vo_reset_cooldown_frames 防止重置后逐帧连着重置（那样每帧都对几乎同一张
        # 图配准，ICP 必然"成功"，位姿却一步不动，等于用假成功掩盖真丢帧）。
        self.vo_reset_fail_frames = max(2, int(vo_reset_fail_frames))
        self.vo_reset_cooldown_frames = max(0, int(vo_reset_cooldown_frames))
        self._vo_reset_cooldown = 0
        self._vo_reference_resets = 0
        self._vo_reference_resets_visual = 0
        # 采集侧 IMU 诊断摘要（每帧在 track() 开头刷新）；空字典表示输入源未提供。
        self._last_imu_diag = {}

        self.debug_print_odom = debug_print_odom
        self.enable_profile = enable_profile
        self.profile_print_interval = max(1, int(profile_print_interval))

        self.prev_rgbd = None
        self.prev_pcd = None
        self.prev_frame = None
        self.prev_cam_ts = None
        self._consecutive_vo_failures = 0
        # VO 降级状态：视觉连续失败、参考帧只能靠 IMU/桥接推进时置 True。
        # 该状态下位姿链缺少可信平移，下游 mapper 必须冻结融合。
        self.vo_degraded = False

        # 保存 world -> current_camera 的外参，兼容 TSDF integrate 用法
        self.T_c_w = np.eye(4, dtype=np.float64)
        self.imu_world_initializer = imu_world_initializer
        self.local_map = local_map
        self.frame_to_model_enable = bool(frame_to_model_enable) and local_map is not None
        self.frame_to_model_max_corr = float(frame_to_model_max_corr)
        self.frame_to_model_max_trans = float(frame_to_model_max_trans)
        self.frame_to_model_max_rot_deg = float(frame_to_model_max_rot_deg)
        self.frame_to_model_interval = max(1, int(frame_to_model_interval))
        self.frame_to_model_max_points = max(1000, int(frame_to_model_max_points))
        self._f2m_frame_counter = 0
        self._f2m_last_correct = (0.0, 0.0)
        self._f2m_applied_count = 0
        self._f2m_skip_count = 0

        self.last_trans = np.zeros(3, dtype=np.float64)
        # 世界系重力方向。静止加速度低通若干帧后冻结，之后只修正横滚/俯仰。
        self._gravity_world = None
        self._gravity_updates = 0
        # 2026-11-15 修复：首次静止记录后即冻结重力方向。
        # 原来的 EMA 持续更新会"用被漂移位姿污染的重力方向"反过来修正位姿，
        # 形成正反馈（实测静止帧 168/211 帧都在修，37 帧顶满 2°/帧）。
        self._gravity_freeze_after = 1
        self.loop_closure = CpuLoopClosure()
        self._loop_status = None
        # 回环修正增量：delta = T_new @ inv(T_old)（世界系左乘）。任意关键帧按
        # T_kf' = delta @ T_kf 整体刚性跟随，当前帧恰好落到修正后的位姿。
        # 带着序号下发，供 mapper 去重后回写体素。
        self._loop_delta = None
        self._loop_delta_seq = 0
        self._loop_seq = 0
        self.icp_max_correspondence_distance = 0.20
        self.icp_max_iteration = 20
        # 低纹理白墙场景下 0.08 的匹配率完全没有约束力：退化的 ICP 解仍被判成功，
        # 退化位姿随后被融合进 TSDF，形成分层断裂与重影。
        self.icp_min_fitness = 0.30
        self.icp_max_rmse = 0.03
        self.icp_voxel_size = 0.025

        # ---------- 里程可视化落盘（只读旁路，不参与任何位姿计算） ----------
        # tracking 线程每帧全量写一行，不经渲染侧抽稀。CENTER_ODO_LOG=0 可关闭。
        # 落盘异常只在 OdoLog 内部吞掉，绝不影响跟踪主流程。
        self.odo_log = OdoLog.from_env()
        # 本帧 VO 侧的中间量（_track_impl 里填充，track() 出口统一取值落盘）。
        self._odo_vo = {}
        
        # print(
        #     f"[Tracker.__init__] width={width}, height={height}, "
        #     f"fx={fx}, fy={fy}, cx={cx}, cy={cy}, "
        #     f"depth_trunc={depth_trunc}, min_valid_pixels={min_valid_pixels}, "
        #     f"enable_profile={self.enable_profile}, "
        #     f"profile_print_interval={self.profile_print_interval}"
        # )


    # ---------- utils ----------
    @staticmethod
    def normalize_rotation(Rm):
        U, _, Vt = np.linalg.svd(Rm)
        Rn = U @ Vt
        if np.linalg.det(Rn) < 0:
            U[:, -1] *= -1
            Rn = U @ Vt
        return Rn

    @staticmethod
    def rot_deg(Rm):
        trace = np.trace(Rm)
        trace = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
        return float(np.degrees(np.arccos(trace)))

    def reset(self):
        self.prev_rgbd = None
        self.prev_pcd = None
        self.prev_frame = None
        self.prev_cam_ts = None
        self._consecutive_vo_failures = 0
        # 纯视觉兜底状态一并清零，避免上一段运行留下的冷却/计数影响新会话。
        self._vo_reset_cooldown = 0
        self._vo_reference_resets = 0
        self._vo_reference_resets_visual = 0
        self._last_imu_diag = {}
        # 纯 IMU 主干状态随会话清零；不 reset 会把上一段的零偏/速度带进新会话。
        self.imu_odom.reset()
        self._imu_odom_hold_reason = ""
        # VO 降级状态：视觉连续失败、参考帧只能靠 IMU/桥接推进时置 True。
        # 该状态下位姿链缺少可信平移，下游 mapper 必须冻结融合。
        self.vo_degraded = False
        self.T_c_w = np.eye(4, dtype=np.float64)
        self.last_trans = np.zeros(3, dtype=np.float64)

        self._gravity_world = None
        self._gravity_updates = 0
        self._loop_status = None
        # 位姿图清零后旧修正量已经失去意义，不能带着旧 seq 让下游重放。
        self._loop_delta = None
        self._loop_delta_seq = 0
        self._loop_seq = 0
        if self.loop_closure is not None:
            self.loop_closure.reset()

    def reset_lost_counters_for_resume(self) -> None:
        """Symmetry with GpuICPTracker; cpu_rgbd path has no lost_count streak."""

    def get_intrinsic(self):
        return self.preprocessor.get_intrinsic()

    def _initial_world_to_camera(self, frame: RGBDFrame):
        if self.imu_world_initializer is None:
            if hasattr(self, "logger") and self.logger is not None:
                self.logger.pose(
                    f"tracker initial pose: frame={frame.frame_id} "
                    "IMU initializer missing; using identity world_to_camera",
                    frame_id=frame.frame_id,
                    force=True,
                )
            return np.eye(4, dtype=np.float64), {
                "imu_world_init_success": False,
                "imu_world_init_reason": "initializer_missing",
            }

        result = self.imu_world_initializer.initialize_world_to_camera(
            frame_timestamp=frame.device_timestamp,
        )
        if hasattr(self, "logger") and self.logger is not None:
            self.logger.pose(
                f"tracker initial pose: frame={frame.frame_id} "
                f"imu_success={result.success} "
                f"reason={result.reason} "
                f"T_wc_r0={result.T_world_to_camera[0].tolist()} "
                f"T_wc_r1={result.T_world_to_camera[1].tolist()} "
                f"T_wc_r2={result.T_world_to_camera[2].tolist()}",
                frame_id=frame.frame_id,
                force=True,
            )
        return result.T_world_to_camera.copy(), {
            "imu_world_init_success": result.success,
            "imu_world_init_reason": result.reason,
            "imu_quaternion_wxyz": (
                None
                if result.imu_quaternion_wxyz is None
                else result.imu_quaternion_wxyz.copy()
            ),
        }

    def _is_frame_trackable(self, frame: RGBDFrame) -> bool:
        return frame.has_valid_depth and frame.valid_pixel_count >= self.min_valid_pixels

    def _make_lost_result(self, frame: RGBDFrame, reason: str, extras=None):
        ext = {} if extras is None else dict(extras)
        ext["reason"] = reason
        ext["tracker_backend"] = "cpu_rgbd"
        # 每个 lost 出口都带上同一组分诊量，这样 TRACKING 行不必回头翻 ODOM 行：
        # reason 说明"哪一步丢的"，streak 说明"连丢多久"，ref_resets 说明
        # "参考帧是否已经被兜底复位过"，imu_now/imu_offset_us 说明"IMU 到底有没有"。
        ext["vo_fail_streak"] = int(self._consecutive_vo_failures)
        ext["vo_reference_resets"] = int(self._vo_reference_resets)
        ext["vo_degraded"] = bool(self.vo_degraded)
        diag = getattr(self, "_last_imu_diag", None) or {}
        if diag:
            ext["imu_now"] = diag.get("imu_now")
            ext["imu_offset_us"] = diag.get("imu_offset_us")
            ext["imu_window_n"] = diag.get("imu_window_n")
            ext["imu_window_gyro"] = diag.get("imu_window_gyro")
        return TrackingResult(
            frame_id=frame.frame_id,
            timestamp=frame.device_timestamp,
            success=False,
            T_wc=self.T_c_w.copy(),
            score=0.0,
            mode="lost",
            extras=ext,
        )

    def _compute_imu_delta(self, t0, t1):
        if self.imu_manager is None:
            return np.eye(3, dtype=np.float64), 0.0, False

        dR_imu = self.imu_manager.get_delta_rotation(t0, t1)
        if dR_imu is None:
            return np.eye(3, dtype=np.float64), 0.0, False

        dR_imu_cam = self.imu_manager.imu_delta_to_cam_delta(dR_imu)
        imu_rot_deg = self.imu_manager.rot_deg(dR_imu_cam)

        ok = (
            self.min_imu_rot_deg_per_frame <= imu_rot_deg <= self.max_rotation_deg_per_frame
        )
        return dR_imu_cam, imu_rot_deg, ok

    def _need_print(self, frame_id: int) -> bool:
        return frame_id % self.profile_print_interval == 0

    def _make_depth_pcd(self, rgbd, frame_id=None):
        """
        cpu_rgbd 用深度点云 ICP。Gemini 336L 的彩色是真彩色，这一路仍只用深度配准。
        机内陀螺不在这里积分，只作为 ICP 的初始变换。
        """
        if rgbd is None:
            return None, {"reason": "rgbd_is_none"}

        depth = np.asarray(rgbd.depth)
        if depth.size == 0:
            return None, {"reason": "depth_empty"}

        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        valid = np.isfinite(depth) & (depth > 0.0) & (depth <= float(self.preprocessor.depth_trunc))
        valid_count = int(np.count_nonzero(valid))

        if valid_count < self.min_valid_pixels:
            return None, {
                "reason": "too_few_valid_depth_for_cpu_icp",
                "valid_count": valid_count,
                "min_valid_pixels": self.min_valid_pixels,
                "depth_min": float(depth[valid].min()) if valid_count > 0 else None,
                "depth_max": float(depth[valid].max()) if valid_count > 0 else None,
            }

        depth_img = o3d.geometry.Image(np.ascontiguousarray(depth))
        try:
            pcd = o3d.geometry.PointCloud.create_from_depth_image(
                depth_img,
                self.preprocessor.get_intrinsic(),
                depth_scale=1.0,
                depth_trunc=float(self.preprocessor.depth_trunc),
                stride=2,
            )
        except Exception as e:
            return None, {"reason": "create_depth_pcd_failed", "error": repr(e)}

        if pcd is None or len(pcd.points) == 0:
            return None, {
                "reason": "depth_pcd_empty",
                "valid_count": valid_count,
            }

        try:
            pcd = pcd.voxel_down_sample(self.icp_voxel_size)
        except Exception:
            pass

        if pcd is None or len(pcd.points) == 0:
            return None, {
                "reason": "depth_pcd_empty_after_downsample",
                "valid_count": valid_count,
            }

        try:
            pcd.estimate_normals(
                o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=20)
            )
        except Exception:
            pass

        return pcd, {
            "valid_count": valid_count,
            "pcd_points": len(pcd.points),
            "icp_voxel_size": self.icp_voxel_size,
            "frame_id": frame_id,
        }

    def _onboard_imu_samples(self, frame: RGBDFrame):
        extras = frame.extras or {}
        samples = extras.get("imu_samples")
        if samples:
            return samples
        raw = extras.get("raw_input")
        if isinstance(raw, dict):
            return raw.get("imu_samples") or []
        return []

    def _imu_diag_info(self, frame: RGBDFrame):
        """
        取采集侧（gemini336l_scanner）透传过来的 IMU 诊断摘要。

        gyro_samples=0 只是结果，原因有三种，必须靠这里的字段分辨：
          imu_now=none          -> 回调这一帧根本没出 accel/gyro 帧；
          imu_win=0 且 log 很大  -> 样本在，但纠正后时间戳整体落在窗口外（时钟偏移）；
          imu_log_dropped 暴涨  -> _imu_log 被 keep_us 不可逆裁剪。
        拿不到摘要（例如非机内 IMU 的输入源）时返回空字典，不改变任何既有逻辑。
        """
        extras = getattr(frame, "extras", None) or {}
        raw = extras.get("raw_input")
        if not isinstance(raw, dict):
            return {}
        diag = raw.get("imu_diag")
        if not isinstance(diag, dict):
            return {}
        return {
            "imu_now": diag.get("imu_now", "na"),
            "imu_offset_us": diag.get("offset_us"),
            "imu_log_n": diag.get("imu_log_n", -1),
            "imu_window_n": diag.get("imu_window_n", -1),
            "imu_window_gyro": diag.get("imu_window_gyro", -1),
            "imu_diag_alert": bool(diag.get("alert", False)),
        }

    def _onboard_imu_init(self, prev_ts, frame: RGBDFrame):
        """机内 IMU 的帧间运动，只作为视觉 ICP 的初始位姿。"""
        samples = self._onboard_imu_samples(frame)
        return relative_camera_motion(samples, prev_ts, frame.device_timestamp)

    def _onboard_prior(self, prev_ts, frame: RGBDFrame):
        """
        机内陀螺积分出的旋转先验。

        返回 (R_current_to_prev, rot_deg, used, info)。
        平移不进入先验。转角离谱时 used=False，这一帧退回单位阵。
        """
        transform, info = self._onboard_imu_init(prev_ts, frame)
        rot_deg = float(info.get("imu_init_rot_deg", 0.0) or 0.0)
        if transform is None or not info.get("imu_init_used"):
            return np.eye(3, dtype=np.float64), rot_deg, False, info
        rotation = self.normalize_rotation(np.asarray(transform[:3, :3], dtype=np.float64))
        return rotation, rot_deg, True, info

    def _bridge_reference_after_loss(
        self,
        dR_current_to_prev,
        imu_prior_ok: bool,
        current_rgbd,
        current_pcd,
        frame: RGBDFrame,
        cam_ts: float,
    ) -> None:
        """
        视觉失败时的降级处理。

        修复前：连续失败 >= 2 次就把 IMU 旋转左乘进 T_c_w，并强制替换参考帧。
        左乘会改变 world -> camera 的整个变换（含平移分量），旋转误差永久写进
        位姿链；平移又没有可信来源，误差既不能回滚也无法观测，恢复后直接进 TSDF。

        修复后：
        1) 只推进参考帧，不改写 T_c_w —— 位姿链仅由 VO 成功帧推进；
        2) 置 vo_degraded，让 mapper 冻结融合；
        3) 视觉恢复的那一帧由 mapper 重锚定，不把缺口帧融进模型。

        参考帧复位有两条路：
        - imu_prior_ok=True：连续失败 2 帧后复位（原逻辑，先让下一帧带 IMU 初值
          再对上一张成功帧配一次）；
        - imu_prior_ok=False：纯视觉兜底。修复前这里直接 return，机内 IMU 一断，
          prev_pcd 就永久冻结在最后一帧健康帧上：相机一动，ICP 的对应点全部失效，
          success 恒为 False，而 success=False 又不推进参考帧 —— 单向不可逆的死锁。
          现在连续失败达到 vo_reset_fail_frames 就按当前帧复位参考帧，让跟踪从
          当前视野重新起算，代价是丢掉这段缺口里的平移（只丢运动，不写假位姿：
          T_c_w 保持不动，并置 vo_degraded 让 mapper 冻结融合）。
        """
        # 标记必须在所有 return 之前置位：只要走到桥接，本帧位姿链就已不可信。
        self.vo_degraded = True

        if current_rgbd is None or current_pcd is None:
            return

        # 冷却期：刚复位过就先把机会让给新参考帧，避免逐帧连着重置。
        if self._vo_reset_cooldown > 0:
            self._vo_reset_cooldown -= 1
            return

        if imu_prior_ok:
            path = "imu_prior"
            threshold = 2
        else:
            path = "visual_fallback"
            threshold = self.vo_reset_fail_frames

        # 先让下一帧带着 IMU 初值，对上一张成功的视觉帧再配一次。
        # 连续失败后再把参考帧推到当前，避免相机走开以后永远对不上。
        if self._consecutive_vo_failures < threshold:
            return

        self.prev_rgbd = current_rgbd
        self.prev_pcd = current_pcd
        self.prev_frame = frame
        self.prev_cam_ts = cam_ts

        self._vo_reset_cooldown = self.vo_reset_cooldown_frames
        self._vo_reference_resets += 1
        if path == "visual_fallback":
            self._vo_reference_resets_visual += 1
        # 连续失败计数在复位后重新起算：否则冷却一过 streak 必然仍 >= 阈值，
        # 变成"每 冷却+1 帧就复位一次"，参考帧被高频刷新，位姿链会被切碎成
        # 一串短基线碎片。复位等于"这一段失败已经处理完了"，所以从 1 重新计
        # （本帧确实还是失败帧，置 1 而不是 0，TRACKING 行才不会显示 streak=0）
        streak_at_reset = self._consecutive_vo_failures
        self._consecutive_vo_failures = 1
        # 复位是关键事件，前几次全打，之后按 10 次限流，避免长时间 lost 刷屏。
        if self._vo_reference_resets <= 3 or (self._vo_reference_resets % 10 == 0):
            print(
                f"[TRACKER][FALLBACK] frame={frame.frame_id} "
                f"reset_reference path={path} "
                f"streak={streak_at_reset} "
                f"threshold={threshold} imu_prior_ok={bool(imu_prior_ok)} "
                f"resets={self._vo_reference_resets}"
                f"(visual={self._vo_reference_resets_visual}) "
                f"t_c_w_updated=False",
                flush=True,
            )


    def _run_depth_icp(
        self,
        source_pcd,
        target_pcd,
        init_transform=None,
        max_correspondence_distance=None,
        max_iteration=None,
    ):
        if source_pcd is None or target_pcd is None:
            return None, "missing_pcd"
        if len(source_pcd.points) == 0 or len(target_pcd.points) == 0:
            return None, "empty_pcd"

        if init_transform is None:
            init = np.eye(4, dtype=np.float64)
        else:
            init = np.asarray(init_transform, dtype=np.float64).reshape(4, 4).copy()

        max_corr = (
            self.icp_max_correspondence_distance
            if max_correspondence_distance is None
            else float(max_correspondence_distance)
        )
        max_iter = self.icp_max_iteration if max_iteration is None else int(max_iteration)

        used_point_to_plane = False
        estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()
        try:
            if target_pcd.has_normals():
                estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
                used_point_to_plane = True
        except Exception:
            pass

        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=max_iter
        )
        try:
            return (
                o3d.pipelines.registration.registration_icp(
                    source_pcd,
                    target_pcd,
                    max_corr,
                    init,
                    estimation,
                    criteria,
                ),
                None,
            )
        except Exception as e:
            if used_point_to_plane:
                try:
                    return (
                        o3d.pipelines.registration.registration_icp(
                            source_pcd,
                            target_pcd,
                            max_corr,
                            init,
                            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                            criteria,
                        ),
                        f"point_to_plane_failed:{repr(e)}",
                    )
                except Exception as e2:
                    return None, f"point_to_point_failed:{repr(e2)}"
            return None, repr(e)

    def _run_depth_icp_multi(self, source_pcd, target_pcd, init_transform=None):
        """coarse-to-fine 多尺度 ICP：先大对应距离把大位移/大旋转拉回来，再收紧。

        2026-11-16 跟踪升级：实测帧间旋转 2~14°、位移可达 0.3m 时，单尺度
        0.20m 对应距离会失配（fitness 掉到 0.3~0.5，位姿错），融合表面被拧碎。
        多尺度用 0.50m -> 0.20m -> 0.08m 三级对应距离，粗层先收敛到邻域，
        细层再精确对齐。返回最后一级 result（fitness/rmse 取细层口径）。
        """
        if source_pcd is None or target_pcd is None:
            return None, "missing_pcd"
        n_src = len(source_pcd.points)
        n_tgt = len(target_pcd.points)
        if n_src == 0 or n_tgt == 0:
            return None, "empty_pcd"
        if n_src < 800 or n_tgt < 800:
            return self._run_depth_icp(source_pcd, target_pcd, init_transform)

        T = (
            np.eye(4, dtype=np.float64)
            if init_transform is None
            else np.asarray(init_transform, dtype=np.float64).reshape(4, 4).copy()
        )
        stages = getattr(self, "icp_stages", None) or ((0.50, 8), (0.20, 8), (0.08, 12))
        last = None
        last_err = None
        for max_corr, iters in stages:
            last, last_err = self._run_depth_icp(
                source_pcd,
                target_pcd,
                T,
                max_correspondence_distance=max_corr,
                max_iteration=iters,
            )
            if last is None:
                return None, f"multi_scale_failed_at_{max_corr:.2f}:{last_err}"
            T = np.asarray(last.transformation, dtype=np.float64)
            if not np.all(np.isfinite(T)):
                return None, "multi_scale_non_finite"
        return last, None

    def _frame_to_model_correct(self, current_pcd) -> float:
        """frame-to-model 位姿修正（2026-11-16 跟踪升级）。

        用 LocalMap 的累积模型点云（世界系）作为 ICP target，对当前估计位姿做
        一次小幅修正。帧间 ICP 只对齐"相邻两帧"，误差逐帧累积；模型是多帧
        累积、更平滑，对齐模型可以把位姿拉回全局一致的位置，从根上减少层纹。

        只接受小幅度修正（默认 <0.10m / <3°），超过视为误匹配直接丢弃，
        避免把位姿拉飞。返回修正的平移量（米）。
        """
        if not self.frame_to_model_enable:
            return 0.0
        # 每 N 帧才做一次（默认 2），把 t 版 ICP 的开销摊薄
        self._f2m_frame_counter = int(getattr(self, "_f2m_frame_counter", 0)) + 1
        if self._f2m_frame_counter % max(1, int(self.frame_to_model_interval)) != 0:
            return 0.0
        lm = self.local_map
        if lm is None or current_pcd is None or len(current_pcd.points) == 0:
            return 0.0
        try:
            if not lm.has_enough_points():
                self._f2m_skip_count += 1
                return 0.0
        except Exception:
            return 0.0

        T_wc = np.asarray(self.T_c_w, dtype=np.float64)
        try:
            R = T_wc[:3, :3]
            t = T_wc[:3, 3]
            cam_pos_world = -R.T @ t
            T_cam_world = np.linalg.inv(T_wc)
        except np.linalg.LinAlgError:
            return 0.0

        target = lm.get_tracking_target(cam_pos_world)
        if target is None or target.is_empty():
            self._f2m_skip_count += 1
            return 0.0

        try:
            import open3d.t.pipelines.registration as treg

            # 当前帧点云按估计位姿变换到世界系，与模型 target 同系做 ICP
            src = o3d.t.geometry.PointCloud.from_legacy(current_pcd)
            src.transform(o3d.core.Tensor(T_cam_world, dtype=o3d.core.float64))
            tgt = target.clone()
            # 限制 target 点数（局部地图局部半径内点可能几万），并把点云降到 CPU 侧
            # 采样后重建，避免每帧对全量点做预处理；ICP 用 point-to-point，免估法线。
            try:
                n_tgt = int(len(tgt.point.positions))
                if n_tgt > self.frame_to_model_max_points:
                    idx = np.random.default_rng(0).choice(
                        n_tgt, self.frame_to_model_max_points, replace=False
                    )
                    tgt = tgt.select_by_index(o3d.core.Tensor(idx, dtype=o3d.core.int64))
            except Exception:
                pass
            res = treg.icp(
                src,
                tgt,
                self.frame_to_model_max_corr,
                o3d.core.Tensor(np.eye(4), dtype=o3d.core.float64),
                treg.TransformationEstimationPointToPoint(),
                treg.ICPConvergenceCriteria(max_iteration=15),
            )
            dT = np.asarray(res.transformation.cpu().numpy(), dtype=np.float64)
        except Exception:
            self._f2m_skip_count += 1
            return 0.0

        if not np.all(np.isfinite(dT)):
            self._f2m_skip_count += 1
            return 0.0

        dt = float(np.linalg.norm(dT[:3, 3]))
        drot = float(
            np.degrees(
                np.arccos(max(-1.0, min(1.0, (np.trace(dT[:3, :3]) - 1.0) / 2.0)))
            )
        )
        if dt > self.frame_to_model_max_trans or drot > self.frame_to_model_max_rot_deg:
            # 修正幅度过大 = 误匹配（或确实发生了大跳变，交给帧间链路处理）
            self._f2m_skip_count += 1
            return 0.0

        # dT 把"错的 world 点"变成"对的 world 点"：p_world_ok = dT @ p_world_bad
        # p_world_bad = T^{-1} p_cam => p_cam = T @ dT^{-1} p_world_ok
        try:
            self.T_c_w = self.T_c_w @ np.linalg.inv(dT)
        except np.linalg.LinAlgError:
            self._f2m_skip_count += 1
            return 0.0
        self._f2m_last_correct = (dt, drot)
        self._f2m_applied_count += 1
        return dt

    def _maybe_print_profile(
        self,
        frame_id,
        t_validate_ms,
        t_pre_ms,
        t_imu_ms,
        t_odom_ms,
        t_post_ms,
        t_total_ms,
    ):
        if not self.enable_profile:
            return
        if not self._need_print(frame_id):
            return

        print(
            f"[TRACK_PROFILE] frame={frame_id} "
            f"validate={t_validate_ms:.2f}ms "
            f"pre={t_pre_ms:.2f}ms "
            f"imu={t_imu_ms:.2f}ms "
            f"odom={t_odom_ms:.2f}ms "
            f"post={t_post_ms:.2f}ms "
            f"total={t_total_ms:.2f}ms"
        )

    def _maybe_print_rgbd_shape(self, frame_id, current_rgbd):
        if current_rgbd is None:
            return
        if not self._need_print(frame_id):
            return

        print(
            "tracker rgbd:",
            np.asarray(current_rgbd.color).shape,
            np.asarray(current_rgbd.depth).shape,
        )

    def _maybe_print_odom_summary(
        self,
        frame_id,
        success,
        vo_rot_deg,
        imu_rot_deg,
        info_trace,
        odom_t_norm,
        accepted_t,
        trans_refined,
        imu_delta_available,
        residual_info=None,
    ):
        if not self.debug_print_odom:
            return
        if not self._need_print(frame_id):
            return

        residual = residual_info or {}
        residual_text = (
            f"vo_imu_abs={float(residual.get('vo_imu_rot_abs_diff_deg', 0.0)):.2f}deg, "
            f"imu_limit={float(residual.get('imu_residual_limit_deg', 0.0)):.2f}deg, "
            f"imu_sufficient={bool(residual.get('imu_samples_sufficient', False))}, "
            f"imu_residual_warn={bool(residual.get('imu_residual_warn', False))}, "
            f"gyro_samples={int(residual.get('imu_gyro_samples', 0))}"
        )

        icp = getattr(self, "_icp_diag", None) or {}
        # 注意 score 与 info_trace 不是独立观测量：info_trace 由 fitness/rmse 反推
        # （见 _icp_diag 构造处 info_trace_est），score = min(1, info/(2*min_info_trace))。
        # 所以退化帧会出现 fit≈1、rmse≈0、info≈3.3*阈值、score=1.0 的"全绿"假象，
        # 必须把 min_info_trace 一起打出来才能看出分母只有 2e5。
        min_info = float(icp.get("min_info_trace", getattr(self, "min_info_trace", 0.0)))
        icp_text = (
            f"icp_ok={bool(icp.get('icp_ok', False))}, "
            f"icp_fit={float(icp.get('icp_fitness', 0.0)):.4f}"
            f"/>={float(icp.get('icp_min_fitness', 0.0)):.2f}, "
            f"icp_rmse={float(icp.get('icp_rmse', 0.0)):.5f}"
            f"<={float(icp.get('icp_max_rmse', 0.0)):.3f}, "
            f"info_est={float(icp.get('info_est', 0.0)):.1f}, "
            f"min_info={min_info:.1f}, "
            f"vo_info_ok={bool(icp.get('vo_info_ok', False))}, "
            f"score={float(icp.get('score', 0.0)):.3f}, "
            # obs 是唯一与 fitness/rmse 不同源的量：obs_ratio 掉到阈值以下就说明
            # 当前几何约束不住平移，tn 是原始平移里落在不可观测方向上的占比。
            f"obs={float(icp.get('obs_ratio', 1.0)):.5f}"
            f"/min={float(icp.get('obs_min_eig_ratio', 0.0)):.3f}, "
            f"tn={float(icp.get('trans_normal_ratio', 0.0)):.3f}, "
            f"tsupp={bool(icp.get('trans_suppressed', False))}"
        )

        if success:
            print(
                f"[ODOM] frame={frame_id}, "
                f"vo_rot={vo_rot_deg:.2f}deg, "
                f"imu_rot={imu_rot_deg:.2f}deg, "
                f"info={info_trace:.1f}, "
                f"t_raw={odom_t_norm:.4f}m, "
                f"accepted_t={accepted_t}, "
                f"t_use={np.linalg.norm(trans_refined):.4f}m, "
                f"imu_delta_ok={imu_delta_available}, "
                f"{icp_text}, "
                f"{residual_text}"
            )
        else:
            diag = getattr(self, "_last_imu_diag", None) or {}
            print(
                f"[ODOM] frame={frame_id}, "
                f"failed, imu_rot={imu_rot_deg:.2f}deg, "
                f"imu_delta_ok={imu_delta_available}, "
                # 失败帧的关键分诊量：连丢多久、参考帧复位过几次、IMU 到底有没有出帧。
                # imu_now=none 说明回调没出样本；imu_win=0 而 imu_log 很大说明时间戳被
                # 时钟偏移推出窗口；两者都在则说明样本被 keep_us 裁剪吃掉。
                f"streak={int(getattr(self, '_consecutive_vo_failures', 0))}, "
                f"ref_resets={int(getattr(self, '_vo_reference_resets', 0))}, "
                f"imu_now={diag.get('imu_now', 'na')}, "
                f"imu_offset_us={diag.get('imu_offset_us')}, "
                f"imu_log={diag.get('imu_log_n', -1)}, "
                f"imu_win={diag.get('imu_window_n', -1)}"
                f"/gyro={diag.get('imu_window_gyro', -1)}, "
                f"{residual_text}"
            )

    def _translation_observability(self, pcd, max_points=1024):
        """
        用点云位置协方差的最小/最大特征值比，估计当前几何能不能约束平移。

        为什么不用 fitness/rmse：这两个量衡量"点到点贴不贴"，单面白墙下沿法向
        平移一整段也照样贴得完美，于是 fit≈1、rmse≈0、score=1.0 全绿，位姿却在
        慢慢漂，漂量直接写进 TSDF 就是分层。几何分布是独立的观测量，退化时一眼可见。

        性能：抽样到固定点数（默认 1024）后做一次 3x3 特征分解，开销与点云规模
        无关，实测在 0.02ms 量级，相对单帧 ~130ms 完全可忽略；不新增任何数据依赖，
        不碰 ICP 结果，也不改变原有拟合链路。

        返回 (ratio, normal)：
          ratio  —— λ_min/λ_max，越小说明点越退化成平面/直线
          normal —— 对应最小特征值的特征向量，即退化（不可观测）方向，相机系单位向量
        """
        fallback = (1.0, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        if pcd is None:
            return fallback
        try:
            pts = np.asarray(pcd.points)
        except Exception:
            return fallback
        if pts.ndim != 2 or pts.shape[1] != 3:
            return fallback
        n = int(pts.shape[0])
        if n < 32:
            return fallback

        step = max(1, n // int(max(16, max_points)))
        sample = np.asarray(pts[::step], dtype=np.float64)
        m = int(sample.shape[0])
        if m < 16:
            return fallback

        sample = sample - sample.mean(axis=0)
        cov = (sample.T @ sample) / float(m - 1)
        try:
            evals, evecs = np.linalg.eigh(cov)
        except Exception:
            return fallback

        lam_max = float(evals[-1])
        if not np.isfinite(lam_max) or lam_max <= 1e-12:
            return fallback
        ratio = float(np.clip(float(evals[0]) / lam_max, 0.0, 1.0))
        normal = np.asarray(evecs[:, 0], dtype=np.float64)
        norm = float(np.linalg.norm(normal))
        if not np.isfinite(norm) or norm < 1e-9:
            return fallback
        return ratio, normal / norm

    def _translation_decision(self, odom_t_norm, rot_deg, info_trace, gyro_rate=0.0):
        """
        返回 ("reject_frame" | "accept" | "zero", trans_cap)。

        旋转主导时平移上限是 max_translation_when_rotating，不再先用更松的
        max_translation_per_frame 把帧丢掉。非旋转帧仍用 max_translation_per_frame，
        超过就拒绝整帧。

        2026-11-15 层纹修复：低帧率下每帧只转 0.5~2°，单帧角度阈值（原 8°）从不触发，
        旋转时 ICP 沿墙面/地板滑出的 5~20mm 假平移被当真实位移接受（实测 62 个旋转帧
        中 52 帧接受平移、累计 0.43m），写进 TSDF 就是层纹。现用 IMU 角速度识别
        "正在旋转"：gyro >= 阈值且视觉也在转 -> 按旋转主导处理，平移帽压到 3cm。
        """
        rotating_by_gyro = (
            float(gyro_rate) >= float(self.rotation_gyro_threshold_rad_s)
            and float(rot_deg) >= 0.4
        )
        rotation_dominant = (
            float(rot_deg) >= float(self.rotation_dominant_angle_deg)
            or rotating_by_gyro
        )
        trans_cap = (
            float(self.max_translation_when_rotating)
            if rotation_dominant
            else float(self.max_translation_per_frame)
        )
        if (not rotation_dominant) and float(odom_t_norm) > float(self.max_translation_per_frame):
            return "reject_frame", trans_cap
        info_ok = float(info_trace) >= float(self.min_info_trace)
        in_band = float(self.min_translation_per_frame) <= float(odom_t_norm) <= trans_cap
        if info_ok and in_band:
            return "accept", trans_cap
        return "zero", trans_cap

    def _gyro_bridge_ok(self, imu_rot_deg, prior_ok, serial_ok) -> bool:
        """机内陀螺有效且不超过跟踪转角上限时，可以接上这一段旋转。串口不是前提。"""
        source_ok = bool(prior_ok or serial_ok)
        return bool(
            self.allow_imu_fallback_when_vo_fails
            and source_ok
            and float(imu_rot_deg) <= float(self.max_rotation_deg_per_frame)
        )

    def _apply_gravity_lock(self, summary) -> float:
        """
        用低通后的加速度方向锁世界系横滚/俯仰。

        加速度不积分成 xyz。先在静止帧上把重力方向记到世界系，修正位姿之后
        才允许它继续低通；满 30 次静止更新后冻结重力，避免俯仰漂移把重力向量带跑。
        还没出现过静止帧时不锁。
        """
        if not isinstance(summary, dict):
            return 0.0
        accel = summary.get("accel_mean")
        if accel is None:
            return 0.0
        accel = np.asarray(accel, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(accel))
        # 2026-11-15 修复：判据必须严。运动时加速度计里混着运动加速度
        # （实测水平分量可达 60~85%，如 accel=(-0.61,-5.22,8.44)），
        # 若仍拿来当重力修 roll/pitch，会把位姿越拧越歪；之后静止时再一次性
        # "拉回"（实测一帧 18.6°），这一跳被 TSDF 融合就形成大面积层叠。
        # 因此只在真正静止（陀螺 <=0.15 rad/s）且模长非常接近 g 时才允许修正。
        if norm < 1e-6 or abs(norm - 9.81) > 0.5:
            return 0.0
        gyro_max = float(summary.get("gyro_max_rad_s", 0.0) or 0.0)
        stationary = bool(summary.get("stationary", False))
        if not stationary or gyro_max > 0.15:
            return 0.0
        a_hat = accel / norm
        rotation = self.T_c_w[:3, :3]
        if self._gravity_world is None:
            if not stationary:
                return 0.0
            self._gravity_world = rotation.T @ a_hat
            self._gravity_world = self._gravity_world / np.linalg.norm(self._gravity_world)
            self._gravity_updates = 1
            return 0.0

        g_pred = rotation @ self._gravity_world
        g_pred_norm = float(np.linalg.norm(g_pred))
        if g_pred_norm < 1e-8:
            return 0.0
        g_pred = g_pred / g_pred_norm
        _align_full, angle = rotation_aligning(g_pred, a_hat)
        angle_deg = float(np.degrees(angle))
        applied = 0.0
        if 0.2 <= angle_deg <= 20.0:
            # 静止时用中等增益把 roll/pitch 拉向重力（每帧 <=1°）；
            # gravity_world 已冻结，方向不会随漂移位姿更新，不存在正反馈。
            gain = 0.5 if stationary else 0.2
            # 单帧限幅：即使检测到 18° 偏差也不许一帧拧回去（那等于把地图掰断，
            # 新旧朝向各融一遍就是层叠）。让位姿在接下来若干静止帧里平滑收敛。
            max_step_deg = 1.0
            applied = min(angle_deg * gain, max_step_deg)
            gain = applied / max(angle_deg, 1e-9)
            mixed = (1.0 - gain) * g_pred + gain * a_hat
            mixed_norm = float(np.linalg.norm(mixed))
            if mixed_norm > 1e-8:
                axis_angle, _partial = rotation_aligning(g_pred, mixed / mixed_norm)
                self.T_c_w[:3, :3] = self.normalize_rotation(axis_angle @ rotation)

        if stationary and self._gravity_updates < self._gravity_freeze_after:
            rotation = self.T_c_w[:3, :3]
            measured_world = rotation.T @ a_hat
            mixed_world = 0.9 * self._gravity_world + 0.1 * measured_world
            mixed_norm = float(np.linalg.norm(mixed_world))
            if mixed_norm > 1e-8:
                self._gravity_world = mixed_world / mixed_norm
                self._gravity_updates += 1
        return applied

    def _consume_loop_correction(self) -> None:
        if self.loop_closure is None:
            self._loop_status = None
            return
        T_old = np.array(self.T_c_w, dtype=np.float64, copy=True)
        updated = self.loop_closure.apply_pending(self.T_c_w)
        if updated is None:
            self._loop_status = None
            return
        T_new = np.asarray(updated["T_wc"], dtype=np.float64)
        self.T_c_w = T_new
        self._loop_status = updated["info"]
        # 回环原先只改跟踪位姿，已经写进 TSDF 的体素不会被改写，所以"离开再回来"
        # 叠上去的那一层永远去不掉，表现为顽固分层。这里把修正量翻译成世界系增量
        # delta = T_new @ inv(T_old) 一并下发（世界系左乘），mapper 侧对历史关键帧
        # 施加 T_kf' = delta @ T_kf，所有帧作为刚体整体跟随，相对关系不变；
        # 当前帧恰好落到 T_new。再配合脏块重放，已写入的体素才会真正被纠正。
        try:
            delta = T_new @ np.linalg.inv(T_old)
        except np.linalg.LinAlgError:
            delta = None
        if delta is not None and np.all(np.isfinite(delta)):
            self._loop_seq += 1
            self._loop_delta = delta
            self._loop_delta_seq = self._loop_seq

    def _note_loop_keyframe(self, pcd, frame_id) -> None:
        if self.loop_closure is None or pcd is None:
            return
        try:
            self.loop_closure.consider(pcd, self.T_c_w, frame_id)
        except Exception:
            return

    def _loop_extras(self) -> dict:
        info = self._loop_status or {}
        seq = int(getattr(self, "_loop_delta_seq", 0))
        delta = getattr(self, "_loop_delta", None)
        carried = {
            "loop_correction_seq": seq,
            "loop_delta_4x4": (
                np.asarray(delta, dtype=np.float64).tolist() if delta is not None else None
            ),
        }
        if not info:
            return {"loop_closure_applied": False, **carried}
        return {
            "loop_closure_applied": bool(info.get("accepted", False)),
            "loop_closure_fitness": info.get("fitness"),
            "loop_closure_rot_deg": info.get("applied_rot_deg", info.get("rot_deg")),
            "loop_closure_reason": info.get("reason"),
            **carried,
        }

    def _observe_imu_vo_residual(
        self,
        frame_id,
        vo_rot_deg,
        imu_rot_deg,
        samples_sufficient,
        vo_measured,
        onboard_imu_info,
        apply_gate=False,
    ):
        """
        比较视觉转角和机内陀螺转角。

        样本足够：机内积分已被采用，且窗口里至少有 2 个陀螺样本。
        单样本或没有陀螺时不触发。没有视觉转角时也不触发。
        apply_gate 为真时，超限的视觉位姿不写入位姿链，建图也不融合这一帧。
        陀螺桥接帧不走这条拒绝：视觉转角太大时用的是陀螺旋转。
        """
        info = onboard_imu_info or {}
        gyro_n = int(info.get("imu_init_gyro_samples") or 0)
        sample_n = int(info.get("imu_init_samples") or 0)
        sufficient = bool(samples_sufficient and gyro_n >= 2)
        abs_diff = (
            abs(float(vo_rot_deg) - float(imu_rot_deg))
            if vo_measured
            else 0.0
        )
        limit = max(3.0 * float(imu_rot_deg), 2.0)
        warn = bool(vo_measured and sufficient and abs_diff > limit)
        reject = bool(warn and apply_gate)
        observed = {
            "imu_samples_sufficient": sufficient,
            "imu_gyro_samples": gyro_n,
            "vo_imu_rot_abs_diff_deg": abs_diff,
            "imu_residual_limit_deg": limit,
            "imu_residual_warn": warn,
            "imu_residual_skip": reject,
        }
        if warn:
            action = "pose held, mapping skip" if reject else "not a mapping skip"
            print(
                f"[TRACKER] imu residual frame={frame_id} "
                f"vo_rot={float(vo_rot_deg):.2f}deg "
                f"imu_rot={float(imu_rot_deg):.2f}deg "
                f"abs_diff={abs_diff:.2f}deg "
                f"limit={limit:.2f}deg "
                f"gyro_samples={gyro_n} imu_samples={sample_n} "
                f"({action})",
                flush=True,
            )
        return observed

    # ---------- 里程可视化落盘 ----------
    def track(self, frame: RGBDFrame) -> TrackingResult:
        """对外入口：跑一帧跟踪，并把本帧的 VO / IMU / 融合位姿全量落一行 CSV。

        真实逻辑在 _track_impl。包一层的原因是 _track_impl 有 9 个 return 出口
        （3 个前置 lost、IMU 世界初始化失败、init 帧、odom lost、残差 hold、
        平移过大 lost、正常 tracking），逐出口插桩容易漏且易改坏判定；
        包装层只在出口读结果，不修改 result，也不改变任何既有逻辑。
        """
        self._odo_vo = {}
        self._odo_imu = {}
        # 防止本帧在 ICP 之前就 lost 时，把上一帧的 ICP 诊断量写进本帧。
        self._icp_diag = None
        if self.odometry_source == "imu":
            # 纯 IMU 主干：VO 的 9 个分支出口整段旁路，位姿只由 ImuOdometry 给出。
            result = self._track_impl_imu(frame)
        else:
            result = self._track_impl(frame)
        self._emit_odo(result)
        return result

    def _track_impl_imu(self, frame: RGBDFrame) -> TrackingResult:
        """纯 IMU 主干：位姿唯一来源是 IMU，视觉只负责给 mapper 供点云。

        被旁路的整段（odometry_source="imu" 时不再执行）：
          L7  IMU 初值双源（机内/串口二选一）
          L8  陀螺接管 _gyro_bridge_ok
          L9  ICP 质量门 fitness / rmse / info_trace
          L10 可观测性门 _translation_observability
          L11 平移决策 _translation_decision
          L12 清零出口 trans_zeroed_by 四类
          L13 复位降级状态机 _bridge_reference_after_loss / vo_degraded
          L14 重力锁 _apply_gravity_lock（重力改由 ImuOdometry 在静止段锁定）
          L15 VO-IMU 残差门 _observe_imu_vo_residual
          L16 回环 CpuLoopClosure
        保留的只有 L17 落盘（更全，新增 imu_odom_* 列）。

        与 VO 链路的关键差别：success=False 只在"IMU 根本没有样本"时出现。
        没有 IMU 就没有位姿，硬报 success 会让 mapper 把同一位置反复融合（原地叠帧）。
        """
        t0 = time.perf_counter()
        # 回环整体旁路：既不消费修正量也不投递关键帧。
        self._loop_status = {"status": "bypassed", "reason": "odometry_source=imu"}

        frame.validate()
        t1 = time.perf_counter()

        if not self._is_frame_trackable(frame):
            t_end = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id, (t1 - t0) * 1000.0, 0.0, 0.0, 0.0, 0.0,
                (t_end - t0) * 1000.0,
            )
            return self._make_lost_result(
                frame,
                "not_enough_valid_pixels",
                {"valid_pixel_count": frame.valid_pixel_count},
            )

        current_rgbd, rgbd_info = self.preprocessor.preprocess(frame.color, frame.depth)
        t2 = time.perf_counter()
        self._maybe_print_rgbd_shape(frame.frame_id, current_rgbd)
        if current_rgbd is None:
            t_end = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, 0.0, 0.0, 0.0,
                (t_end - t0) * 1000.0,
            )
            return self._make_lost_result(frame, "rgbd_preprocess_failed", rgbd_info)

        # 点云只喂 mapper，不参与位姿。纯 IMU 不需要深度，但没有点云就没有图可建。
        current_pcd, pcd_info = self._make_depth_pcd(current_rgbd, frame_id=frame.frame_id)
        if current_pcd is None:
            t_end = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, 0.0, 0.0, 0.0,
                (t_end - t0) * 1000.0,
            )
            return self._make_lost_result(
                frame,
                "depth_pcd_failed",
                {
                    "valid_pixel_count": frame.valid_pixel_count,
                    "rgbd_info": rgbd_info,
                    "pcd_info": pcd_info,
                },
            )

        cam_ts = float(frame.device_timestamp)
        self._last_imu_diag = self._imu_diag_info(frame)
        imu_samples = self._onboard_imu_samples(frame)

        # ---------- 首帧：用 IMU 世界初始化建立位姿链起点 ----------
        if self.prev_rgbd is None:
            self.T_c_w, imu_init_info = self._initial_world_to_camera(frame)
            if (
                not imu_init_info.get("imu_world_init_success", False)
                and getattr(self.imu_world_initializer, "required", False)
            ):
                return self._make_lost_result(
                    frame,
                    "imu_world_init_failed",
                    {
                        "valid_pixel_count": frame.valid_pixel_count,
                        "rgbd_info": rgbd_info,
                        **imu_init_info,
                    },
                )

            # T_c_w 是 world -> camera；ImuOdometry 要的是 camera -> world。
            self.imu_odom.reset()
            self.imu_odom.set_world_rotation(self.T_c_w[:3, :3].T)

            self.prev_rgbd = current_rgbd
            self.prev_pcd = current_pcd
            self.prev_frame = frame
            self.prev_cam_ts = cam_ts

            t_end = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, 0.0, 0.0, 0.0,
                (t_end - t0) * 1000.0,
            )
            return TrackingResult(
                frame_id=frame.frame_id,
                timestamp=frame.device_timestamp,
                success=True,
                T_wc=self.T_c_w.copy(),
                score=1.0,
                mode="init",
                extras={
                    "valid_pixel_count": frame.valid_pixel_count,
                    "rgbd_info": rgbd_info,
                    "pcd_info": pcd_info,
                    "tracker_backend": "imu_only",
                    "odometry_source": "imu",
                    **imu_init_info,
                },
            )

        # ---------- IMU 积分 ----------
        delta, imu_diag = self.imu_odom.step(imu_samples, self.prev_cam_ts, cam_ts)
        t3 = time.perf_counter()

        if not imu_diag.get("imu_odom_ready", False):
            # 没有 IMU 样本 = 没有位姿。报 lost 而不是 hold，避免 mapper 原地叠帧。
            reason = str(imu_diag.get("imu_odom_reason") or "imu_samples_missing")
            self._consecutive_vo_failures += 1
            self._odo_imu = {
                "gyro_n": imu_diag.get("imu_odom_gyro_n"),
                "accel_n": imu_diag.get("imu_odom_accel_n"),
                "stationary": imu_diag.get("imu_odom_zupt"),
            }
            t_end = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, 0.0, 0.0, 0.0,
                (t_end - t0) * 1000.0,
            )
            return self._make_lost_result(
                frame,
                "imu_samples_missing",
                {
                    "valid_pixel_count": frame.valid_pixel_count,
                    "rgbd_info": rgbd_info,
                    "pcd_info": pcd_info,
                    "imu_odom_reason": reason,
                    "odometry_source": "imu",
                    **imu_diag,
                },
            )

        # ---------- 可选视觉平移观测（默认关闭，严格纯 IMU 时不会走到） ----------
        if self.imu_odom.vision_correct_every > 0 and self.imu_odom.should_use_vision():
            vis_delta, _vis_err = self._run_depth_icp(
                current_pcd, self.prev_pcd, np.eye(4, dtype=np.float64)
            )
            if vis_delta is not None:
                dt_win = max(1e-3, cam_ts - float(self.prev_cam_ts or cam_ts))
                corrected = self.imu_odom.apply_vision_translation(
                    vis_delta[:3, 3], dt_win
                )
                imu_diag.update(
                    {
                        "imu_odom_vision_used": True,
                        "imu_odom_vision_correct_m": float(corrected),
                    }
                )

        # ---------- 位姿链更新 ----------
        self.T_c_w = delta @ self.T_c_w
        self.imu_odom.note_pose_commit()
        self._consecutive_vo_failures = 0

        dt_win = float(cam_ts - float(self.prev_cam_ts or cam_ts))
        delta_trans = float(imu_diag.get("imu_odom_delta_trans") or 0.0)
        self._odo_vo = {
            "vo_ok": False,
            "trans_decision": "imu_integrated",
            "odom_t_norm": delta_trans,
            "accepted_t": not bool(imu_diag.get("imu_odom_zupt")),
            "vo_t_norm": delta_trans,
        }
        self._odo_imu = {
            "prior_ok": True,
            "serial_ok": False,
            "gyro_n": imu_diag.get("imu_odom_gyro_n"),
            "accel_n": imu_diag.get("imu_odom_accel_n"),
            "stationary": imu_diag.get("imu_odom_zupt"),
        }
        if imu_diag.get("imu_odom_clipped"):
            # 断流窗口：旋转照积，平移不推进，落盘要说清是谁清掉的。
            self._odo_vo["trans_decision"] = "imu_dt_clipped"
            self._odo_vo["accepted_t"] = False

        self.prev_rgbd = current_rgbd
        self.prev_pcd = current_pcd
        self.prev_frame = frame
        self.prev_cam_ts = cam_ts

        t_end = time.perf_counter()
        self._maybe_print_profile(
            frame.frame_id,
            (t1 - t0) * 1000.0,
            (t2 - t1) * 1000.0,
            (t3 - t2) * 1000.0,
            0.0,
            0.0,
            (t_end - t0) * 1000.0,
        )

        return TrackingResult(
            frame_id=frame.frame_id,
            timestamp=frame.device_timestamp,
            success=True,
            T_wc=self.T_c_w.copy(),
            score=1.0,
            mode="tracking",
            extras={
                "valid_pixel_count": frame.valid_pixel_count,
                "rgbd_info": rgbd_info,
                "pcd_info": pcd_info,
                "tracker_backend": "imu_only",
                "odometry_source": "imu",
                "imu_rot_deg": float(imu_diag.get("imu_odom_delta_rot_deg") or 0.0),
                "imu_delta_available": True,
                "vo_rot_deg": None,
                "pose_rot_deg": float(imu_diag.get("imu_odom_delta_rot_deg") or 0.0),
                "vo_rot_used": False,
                "gyro_bridge": False,
                "vo_degraded": False,
                "vo_recovered": False,
                "imu_residual_skip": False,
                "zupt": bool(imu_diag.get("imu_odom_zupt")),
                "gravity_lock_deg": 0.0,
                "info_trace": None,
                "translation_norm": delta_trans,
                "imu_window_dt": dt_win,
                **imu_diag,
                **self._loop_extras(),
            },
        )

    def _emit_odo(self, result):
        log = getattr(self, "odo_log", None)
        if log is None or not getattr(log, "enabled", False):
            return
        try:
            extras = getattr(result, "extras", None) or {}
            diag = getattr(self, "_icp_diag", None)
            diag = diag if isinstance(diag, dict) else {}
            vo = getattr(self, "_odo_vo", None) or {}
            imu = getattr(self, "_odo_imu", None) or {}
            imu_diag = getattr(self, "_last_imu_diag", None) or {}

            row = {
                "frame_id": result.frame_id,
                "ts": result.timestamp,
                "mode": result.mode,
                "success": result.success,
                "score": result.score,
                "reason": extras.get("reason"),
                # ---- VO 增量与质量 ----
                "vo_ok": vo.get("vo_ok", extras.get("vo_success")),
                "vo_rot_deg": extras.get("vo_rot_deg", vo.get("vo_rot_deg")),
                "vo_tx": vo.get("vo_tx"),
                "vo_ty": vo.get("vo_ty"),
                "vo_tz": vo.get("vo_tz"),
                "vo_rvx": vo.get("vo_rvx"),
                "vo_rvy": vo.get("vo_rvy"),
                "vo_rvz": vo.get("vo_rvz"),
                "vo_t_norm": vo.get("vo_t_norm"),
                "icp_fitness": diag.get("icp_fitness", extras.get("icp_fitness")),
                "icp_rmse": diag.get("icp_rmse", extras.get("icp_rmse")),
                "icp_quality": diag.get("icp_quality"),
                "info_trace": extras.get("info_trace", diag.get("info_trace")),
                "min_info_trace": diag.get("min_info_trace", self.min_info_trace),
                "vo_rot_ok": vo.get("vo_rot_ok"),
                "vo_info_ok": diag.get("vo_info_ok", vo.get("vo_info_ok")),
                "obs_ratio": diag.get("obs_ratio"),
                "obs_min_eig_ratio": diag.get("obs_min_eig_ratio"),
                "trans_normal_ratio": diag.get("trans_normal_ratio"),
                "trans_suppressed": diag.get("trans_suppressed"),
                "trans_decision": vo.get("trans_decision"),
                "odom_t_norm": vo.get("odom_t_norm", extras.get("odom_t_norm")),
                "accepted_t": vo.get("accepted_t"),
                # ---- IMU 预积分 ----
                "imu_rot_deg": extras.get("imu_rot_deg"),
                "imu_delta_available": extras.get("imu_delta_available"),
                "prior_ok": imu.get("prior_ok"),
                "serial_ok": imu.get("serial_ok"),
                "imu_init_used": extras.get("imu_init_used"),
                "imu_init_source": extras.get("imu_init_source"),
                "imu_init_rot_deg": extras.get("imu_init_rot_deg"),
                "imu_init_trans_m": extras.get("imu_init_trans_m"),
                "imu_init_samples": extras.get("imu_init_samples"),
                "imu_init_gyro_samples": extras.get("imu_init_gyro_samples"),
                "imu_init_accel_samples": extras.get("imu_init_accel_samples"),
                "gyro_n": imu.get("gyro_n"),
                "accel_n": imu.get("accel_n"),
                "gyro_max_rad_s": imu.get("gyro_max_rad_s"),
                "accel_mean_x": imu.get("accel_mean_x"),
                "accel_mean_y": imu.get("accel_mean_y"),
                "accel_mean_z": imu.get("accel_mean_z"),
                "accel_mean_norm": imu.get("accel_mean_norm"),
                "stationary": imu.get("stationary"),
                # ---- VO / IMU 残差 ----
                "imu_samples_sufficient": extras.get("imu_samples_sufficient"),
                "imu_gyro_samples": extras.get("imu_gyro_samples"),
                "vo_imu_rot_abs_diff_deg": extras.get("vo_imu_rot_abs_diff_deg"),
                "imu_residual_limit_deg": extras.get("imu_residual_limit_deg"),
                "imu_residual_warn": extras.get("imu_residual_warn"),
                "imu_residual_skip": extras.get("imu_residual_skip"),
                # ---- 融合决策与结果 ----
                "fused_rot_deg": extras.get("pose_rot_deg"),
                "vo_rot_used": extras.get("vo_rot_used"),
                "gyro_bridge": extras.get("gyro_bridge"),
                "translation_norm": extras.get("translation_norm"),
                "zupt": extras.get("zupt"),
                "gravity_lock_deg": extras.get("gravity_lock_deg"),
                "vo_degraded": extras.get("vo_degraded", getattr(self, "vo_degraded", None)),
                "vo_recovered": extras.get("vo_recovered"),
                "vo_fail_streak": getattr(self, "_consecutive_vo_failures", None),
                "vo_reference_resets": getattr(self, "_vo_reference_resets", None),
                "vo_reference_resets_visual": getattr(self, "_vo_reference_resets_visual", None),
                # ---- 采集侧 IMU 诊断 ----
                "imu_now": imu_diag.get("imu_now"),
                "imu_offset_us": imu_diag.get("imu_offset_us"),
                "imu_log_n": imu_diag.get("imu_log_n"),
                "imu_window_n": imu_diag.get("imu_window_n"),
                "imu_window_gyro": imu_diag.get("imu_window_gyro"),
                "imu_diag_alert": imu_diag.get("imu_diag_alert"),
                # ---- 纯 IMU 主干（odometry_source="imu" 时有效，VO 模式下为 None） ----
                "odometry_source": extras.get("odometry_source", self.odometry_source),
                "imu_odom_ready": extras.get("imu_odom_ready"),
                "imu_odom_reason": extras.get("imu_odom_reason"),
                "imu_odom_gyro_n": extras.get("imu_odom_gyro_n"),
                "imu_odom_accel_n": extras.get("imu_odom_accel_n"),
                "imu_odom_dt": extras.get("imu_odom_dt"),
                "imu_odom_clipped": extras.get("imu_odom_clipped"),
                "imu_odom_zupt": extras.get("imu_odom_zupt"),
                "imu_odom_delta_trans": extras.get("imu_odom_delta_trans"),
                "imu_odom_delta_rot_deg": extras.get("imu_odom_delta_rot_deg"),
                "imu_odom_px": extras.get("imu_odom_px"),
                "imu_odom_py": extras.get("imu_odom_py"),
                "imu_odom_pz": extras.get("imu_odom_pz"),
                "imu_odom_vx": extras.get("imu_odom_vx"),
                "imu_odom_vy": extras.get("imu_odom_vy"),
                "imu_odom_vz": extras.get("imu_odom_vz"),
                "imu_odom_speed": extras.get("imu_odom_speed"),
                "imu_odom_speed_clamped": extras.get("imu_odom_speed_clamped"),
                "imu_odom_trans_clamped": extras.get("imu_odom_trans_clamped"),
                "imu_odom_acc_world_norm": extras.get("imu_odom_acc_world_norm"),
                "imu_odom_bg_norm": extras.get("imu_odom_bg_norm"),
                "imu_odom_ba_norm": extras.get("imu_odom_ba_norm"),
                "imu_odom_gravity_ready": extras.get("imu_odom_gravity_ready"),
                "imu_odom_gravity_x": extras.get("imu_odom_gravity_x"),
                "imu_odom_gravity_y": extras.get("imu_odom_gravity_y"),
                "imu_odom_gravity_z": extras.get("imu_odom_gravity_z"),
                "imu_odom_vision_used": extras.get("imu_odom_vision_used"),
                "imu_odom_vision_correct_m": extras.get("imu_odom_vision_correct_m"),
            }
            try:
                # T_wc 是 world -> camera，相机位姿要取逆。
                row.update(pose_fields(np.linalg.inv(np.asarray(result.T_wc, dtype=np.float64))))
            except Exception:
                pass
            # 口径澄清：trans_decision 只代表决策层是否放行，最终平移还可能被
            # zupt（静止判定）或 gyro_bridge（纯陀螺桥接）清零。单看
            # accepted_t=0 分不清是谁清零的，实测里 280 帧中 184 帧属这种情况。
            if row.get("accepted_t"):
                row["trans_zeroed_by"] = ""
            elif row.get("zupt"):
                row["trans_zeroed_by"] = "zupt"
            elif row.get("gyro_bridge"):
                row["trans_zeroed_by"] = "gyro_bridge"
            else:
                decision = row.get("trans_decision")
                row["trans_zeroed_by"] = str(decision) if decision else "no_delta"
            log.write(row)
        except Exception:
            # 落盘不允许影响跟踪。
            return

    def _track_impl(self, frame: RGBDFrame) -> TrackingResult:
        t0 = time.perf_counter()
        self._consume_loop_correction()

        # ---------- validate ----------
        frame.validate()
        t1 = time.perf_counter()

        if not self._is_frame_trackable(frame):
            t_end = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id,
                (t1 - t0) * 1000.0,
                0.0,
                0.0,
                0.0,
                0.0,
                (t_end - t0) * 1000.0,
            )
            return self._make_lost_result(
                frame,
                "not_enough_valid_pixels",
                {"valid_pixel_count": frame.valid_pixel_count},
            )

        # ---------- preprocess ----------
        current_rgbd, rgbd_info = self.preprocessor.preprocess(frame.color, frame.depth)
        t2 = time.perf_counter()

        self._maybe_print_rgbd_shape(frame.frame_id, current_rgbd)

        if current_rgbd is None:
            t_end = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id,
                (t1 - t0) * 1000.0,
                (t2 - t1) * 1000.0,
                0.0,
                0.0,
                0.0,
                (t_end - t0) * 1000.0,
            )
            return self._make_lost_result(frame, "rgbd_preprocess_failed", rgbd_info)

        current_pcd, pcd_info = self._make_depth_pcd(current_rgbd, frame_id=frame.frame_id)
        if current_pcd is None:
            t_end = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id,
                (t1 - t0) * 1000.0,
                (t2 - t1) * 1000.0,
                0.0,
                0.0,
                0.0,
                (t_end - t0) * 1000.0,
            )
            return self._make_lost_result(
                frame,
                "depth_pcd_failed",
                {
                    "valid_pixel_count": frame.valid_pixel_count,
                    "rgbd_info": rgbd_info,
                    "pcd_info": pcd_info,
                },
            )

        cam_ts = float(frame.device_timestamp)

        # 采集侧 IMU 诊断摘要先落到实例上，后面的 [ODOM] 行和所有 lost 出口都复用，
        # 不必改各个 _make_lost_result 调用点的参数。取不到时为空字典，行为不变。
        self._last_imu_diag = self._imu_diag_info(frame)

        # ---------- 第一帧 ----------
        if self.prev_rgbd is None:
            self.T_c_w, imu_init_info = self._initial_world_to_camera(frame)
            if (
                not imu_init_info.get("imu_world_init_success", False)
                and getattr(self.imu_world_initializer, "required", False)
            ):
                return self._make_lost_result(
                    frame,
                    "imu_world_init_failed",
                    {
                        "valid_pixel_count": frame.valid_pixel_count,
                        "rgbd_info": rgbd_info,
                        **imu_init_info,
                    },
                )

            self.prev_rgbd = current_rgbd
            self.prev_pcd = current_pcd
            self.prev_frame = frame
            self.prev_cam_ts = cam_ts
            self._note_loop_keyframe(current_pcd, frame.frame_id)

            t_end = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id,
                (t1 - t0) * 1000.0,
                (t2 - t1) * 1000.0,
                0.0,
                0.0,
                0.0,
                (t_end - t0) * 1000.0,
            )

            return TrackingResult(
                frame_id=frame.frame_id,
                timestamp=frame.device_timestamp,
                success=True,
                T_wc=self.T_c_w.copy(),
                score=1.0,
                mode="init",
                extras={
                    "valid_pixel_count": frame.valid_pixel_count,
                    "rgbd_info": rgbd_info,
                    "pcd_info": pcd_info,
                    "tracker_backend": "cpu_rgbd",
                    **imu_init_info,
                },
            )

        # ---------- IMU delta ----------
        # 串口 IMU 只作为没有机内样本时的旋转兜底。
        # Gemini 机内陀螺给出帧间旋转，作为视觉 ICP 的初值；最终位姿仍由视觉决定。
        serial_R, serial_rot, serial_ok = self._compute_imu_delta(
            self.prev_cam_ts, cam_ts
        )
        prior_R, prior_rot, prior_ok, onboard_imu_info = self._onboard_prior(
            self.prev_cam_ts, frame
        )
        if prior_ok:
            dR_imu_cam = prior_R
            imu_rot_deg = prior_rot
            imu_delta_available = True
        elif serial_ok:
            dR_imu_cam = serial_R
            imu_rot_deg = serial_rot
            imu_delta_available = True
        else:
            dR_imu_cam = np.eye(3, dtype=np.float64)
            imu_rot_deg = prior_rot if prior_rot > 0.0 else serial_rot
            imu_delta_available = False
        # 机内陀螺可以在视觉转角被拒绝时接上这一段。没有串口时也不能把这条路堵死。
        # ICP 初值仍然只有旋转，平移是 0。
        imu_summary = summarize_interval(self._onboard_imu_samples(frame), self.prev_cam_ts, cam_ts)
        # 落盘：IMU 侧本帧统计量（陀螺峰值/加速度均值/静止判据）。
        self._odo_imu = {
            "prior_ok": bool(prior_ok),
            "serial_ok": bool(serial_ok),
            "gyro_n": imu_summary.get("gyro_n"),
            "accel_n": imu_summary.get("accel_n"),
            "gyro_max_rad_s": imu_summary.get("gyro_max_rad_s"),
            "accel_mean_norm": imu_summary.get("accel_mean_norm"),
            "stationary": imu_summary.get("stationary"),
        }
        _accel_mean = imu_summary.get("accel_mean")
        if _accel_mean is not None:
            try:
                self._odo_imu.update(
                    {
                        "accel_mean_x": float(_accel_mean[0]),
                        "accel_mean_y": float(_accel_mean[1]),
                        "accel_mean_z": float(_accel_mean[2]),
                    }
                )
            except Exception:
                pass
        init_T = np.eye(4, dtype=np.float64)
        if prior_ok or serial_ok:
            init_T[:3, :3] = dR_imu_cam
        t3 = time.perf_counter()

        # ---------- depth ICP odometry ----------
        # 视觉配准仍然给出最终位姿。机内 IMU 只提供 p_prev ≈ T_init @ p_curr。
        # 2026-11-16：改用 coarse-to-fine 多尺度 ICP，容忍正常速度下的帧间
        # 大旋转（2~14°）/大位移（可达 0.3m）。
        odom_error = None
        result, icp_error = self._run_depth_icp_multi(current_pcd, self.prev_pcd, init_T)
        if result is None:
            success = False
            delta_refined = np.eye(4, dtype=np.float64)
            info = None
            odom_error = icp_error
            icp_fitness = 0.0
            icp_rmse = 0.0
            obs_ratio = 1.0
            trans_normal_ratio = 0.0
            trans_suppressed = False
        else:
            icp_fitness = float(result.fitness)
            icp_rmse = float(result.inlier_rmse)
            success = (
                icp_fitness >= self.icp_min_fitness
                and icp_rmse <= self.icp_max_rmse
            )
            # Open3D ICP returns current_camera -> previous_camera.
            # Mapper needs world -> current_camera, so use the inverse delta.
            try:
                delta_refined = np.linalg.inv(np.asarray(result.transformation, dtype=np.float64))
            except Exception as e:
                success = False
                delta_refined = np.eye(4, dtype=np.float64)
                odom_error = f"icp_transform_inverse_failed:{repr(e)}"
            # 几何可观测性门控：fitness/rmse 对"沿不可观测方向漂移"完全免疫，
            # 这里用当前帧点云自身的空间分布做独立判断。代价只是一次 1024 点抽样的
            # 3x3 特征分解（~0.02ms），且只在几何退化时才改动 delta，正常帧零影响。
            obs_ratio = 1.0
            trans_normal_ratio = 0.0
            trans_suppressed = False
            if self.obs_gate_enable:
                obs_ratio, obs_normal = self._translation_observability(current_pcd)
                if success and obs_ratio < self.obs_min_eig_ratio:
                    # 退化：只扣掉平移里沿不可观测方向的分量，切向分量与旋转原样保留。
                    # 不整帧否决——那样会把画面一起冻掉；扣掉法向后若位移落到
                    # min_translation_per_frame 以下，下游自然判 zero，位姿保持不变，
                    # 相当于把这帧的漂移锁死，而不是让它进 TSDF。
                    t_vec = delta_refined[:3, 3].copy()
                    t_norm = float(np.linalg.norm(t_vec))
                    if t_norm > 1e-9:
                        along = float(np.dot(t_vec, obs_normal))
                        trans_normal_ratio = min(1.0, abs(along) / t_norm)
                        delta_refined[:3, 3] = t_vec - along * obs_normal
                        trans_suppressed = True

            quality = 0.0
            info_trace_est = 0.0
            if success:
                # 用真实配准质量构造信息量。
                # 修复前这里无条件写 eye * (min_info_trace / 6.0)，使 info_trace
                # 恒等于 min_info_trace：下游 vo_info_ok=(info_trace >= min_info_trace)
                # 恒真、score 恒 0.5，整套质量门控被绕过，退化位姿照样被融合。
                fit_ratio = float(np.clip(icp_fitness, 0.0, 1.0))
                rmse_ratio = float(
                    np.clip(self.icp_max_rmse / max(icp_rmse, 1e-6), 0.0, 1.0)
                )
                quality = fit_ratio * rmse_ratio
                # 归一到阈值口径：fitness 刚好及格且 rmse 刚好达标时信息量 = min_info_trace。
                info_trace_est = self.min_info_trace * (
                    quality / max(self.icp_min_fitness, 1e-6)
                )
                info = np.eye(6, dtype=np.float64) * (info_trace_est / 6.0)
            else:
                info = np.eye(6, dtype=np.float64) * max(icp_fitness, 0.0)
        # 诊断：低纹理平面场景下，退化解常表现为 fitness 接近 1、inlier_rmse 极小，
        # 但沿平面法向的平移完全不可观测。这两个量对退化免疫，所以必须把它们和
        # 推导出来的 info_trace / score 一起打出来，才能判断 success 是不是假阳性。
        self._icp_diag = {
            "icp_ok": bool(success),
            "icp_fitness": float(icp_fitness),
            "icp_rmse": float(icp_rmse),
            "icp_quality": float(quality),
            "info_est": float(info_trace_est),
            "min_info_trace": float(self.min_info_trace),
            "icp_min_fitness": float(self.icp_min_fitness),
            "icp_max_rmse": float(self.icp_max_rmse),
            # 独立于 ICP 质量的几何可观测性：obs_ratio < obs_min_eig_ratio 即退化。
            # trans_normal_ratio 是原始平移中落在不可观测方向上的占比（1.0 = 全在漂移方向上）。
            "obs_ratio": float(obs_ratio),
            "obs_min_eig_ratio": float(self.obs_min_eig_ratio),
            "trans_normal_ratio": float(trans_normal_ratio),
            "trans_suppressed": bool(trans_suppressed),
        }
        # 落盘：本帧 VO 增量（prev_cam -> cur_cam，相机系平移 + 旋转向量），
        # 旋转向量用于离线独立重积分，避免借用融合位姿的旋转轴。
        _vo_rv = rot_to_rotvec(delta_refined[:3, :3])
        self._odo_vo.update(
            {
                "vo_ok": bool(success and info is not None),
                "vo_tx": float(delta_refined[0, 3]),
                "vo_ty": float(delta_refined[1, 3]),
                "vo_tz": float(delta_refined[2, 3]),
                "vo_rvx": float(_vo_rv[0]),
                "vo_rvy": float(_vo_rv[1]),
                "vo_rvz": float(_vo_rv[2]),
                "vo_t_norm": float(np.linalg.norm(delta_refined[:3, 3])),
            }
        )
        t4 = time.perf_counter()

        # ---------- post / gating ----------
        bad_frame = False
        fused_delta = np.eye(4, dtype=np.float64)
        fused_R = np.eye(3, dtype=np.float64)

        info_trace = float(np.trace(info)) if (success and info is not None) else 0.0
        vo_rot_deg = 0.0
        # 本帧旋转是否真的来自 VO（False 表示靠 IMU 兜底）。
        vo_rot_used = False
        # 落盘用：未走到旋转判定（视觉直接失败）时保持 None，CSV 留空。
        vo_rot_ok = None
        vo_info_ok = None
        trans_refined = np.zeros(3, dtype=np.float64)
        accepted_t = False
        odom_t_norm = 0.0

        # 旋转策略：
        # 1. 视觉转角和信息量都过关：用视觉旋转
        # 2. 视觉转角超过单帧上限，或视觉失败：机内陀螺在跟踪上限内就桥接这一段
        # 串口陀螺只在没有机内样本时才算数。桥接帧的平移保持 0。
        gyro_bridge = False
        if success and info is not None:
            dR_vo = self.normalize_rotation(delta_refined[:3, :3])
            vo_rot_deg = self.rot_deg(dR_vo)

            # 2026-11-15 修复：静止时视觉旋转是噪声，直接归零。
            # 实测（22:06 轮）IMU 判定静止的 211 帧里 209 帧采用了视觉旋转，
            # 均值 0.62°/帧、累计 130°，而同期 IMU 只测到 0.23°/帧 —— 站着不动
            # 位姿也在持续转动，是"拼接角度错位"的直接来源。
            # 双条件（IMU 静止 + 视觉转角死区）避免误杀真实的慢速转动。
            _imu_stationary = bool((imu_summary or {}).get("stationary", False))
            _gyro_max_now = float((imu_summary or {}).get("gyro_max_rad_s", 0.0) or 0.0)
            if (
                _imu_stationary
                and _gyro_max_now <= 0.15
                and vo_rot_deg <= self.stationary_rot_deadband_deg
            ):
                dR_vo = np.eye(3, dtype=np.float64)
                vo_rot_deg = 0.0

            vo_rot_ok = (vo_rot_deg <= self.max_rotation_deg_per_frame)
            vo_info_ok = (info_trace >= self.min_info_trace)

            if vo_rot_ok and vo_info_ok:
                fused_R = dR_vo
                vo_rot_used = True
            elif self._gyro_bridge_ok(imu_rot_deg, prior_ok, serial_ok):
                fused_R = dR_imu_cam
                gyro_bridge = True
            else:
                bad_frame = True
        else:
            if self._gyro_bridge_ok(imu_rot_deg, prior_ok, serial_ok):
                fused_R = dR_imu_cam
                gyro_bridge = True
            else:
                bad_frame = True

        # 落盘：本帧视觉转角与两个判定分量（供离线核对门控是否与残差一致）。
        self._odo_vo.update(
            {
                "vo_rot_deg": float(vo_rot_deg),
                "vo_rot_ok": vo_rot_ok,
                "vo_info_ok": vo_info_ok,
            }
        )
        vo_rotation_measured = bool(success and info is not None)
        residual_info = self._observe_imu_vo_residual(
            frame.frame_id,
            vo_rot_deg,
            imu_rot_deg,
            prior_ok,
            vo_rotation_measured,
            onboard_imu_info or {},
            apply_gate=bool(vo_rot_used and not gyro_bridge),
        )

        if bad_frame:
            self._consecutive_vo_failures += 1
            self._bridge_reference_after_loss(
                dR_imu_cam,
                imu_delta_available,
                current_rgbd,
                current_pcd,
                frame,
                cam_ts,
            )
            t5 = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id,
                (t1 - t0) * 1000.0,
                (t2 - t1) * 1000.0,
                (t3 - t2) * 1000.0,
                (t4 - t3) * 1000.0,
                (t5 - t4) * 1000.0,
                (t5 - t0) * 1000.0,
            )

            self._maybe_print_odom_summary(
                frame_id=frame.frame_id,
                success=False,
                vo_rot_deg=vo_rot_deg,
                imu_rot_deg=imu_rot_deg,
                info_trace=info_trace,
                odom_t_norm=odom_t_norm,
                accepted_t=accepted_t,
                trans_refined=trans_refined,
                imu_delta_available=imu_delta_available,
                residual_info=residual_info,
            )

            return self._make_lost_result(
                frame,
                "odometry_failed_or_gated",
                {
                    "imu_rot_deg": imu_rot_deg,
                    "imu_delta_available": imu_delta_available,
                    "info_trace": info_trace,
                    "vo_success": success,
                    "odom_error": odom_error,
                    "icp_fitness": icp_fitness,
                    "icp_rmse": icp_rmse,
                    "pcd_info": pcd_info,
                    **onboard_imu_info,
                    **residual_info,
                },
            )

        fused_delta[:3, :3] = fused_R

        # 视觉和陀螺差得太多：位姿停在上一帧，参考帧也不往前推。建图看到标记后跳过融合。
        if residual_info.get("imu_residual_skip"):
            t5 = time.perf_counter()
            self._maybe_print_profile(
                frame.frame_id,
                (t1 - t0) * 1000.0,
                (t2 - t1) * 1000.0,
                (t3 - t2) * 1000.0,
                (t4 - t3) * 1000.0,
                (t5 - t4) * 1000.0,
                (t5 - t0) * 1000.0,
            )
            return TrackingResult(
                frame_id=frame.frame_id,
                timestamp=frame.device_timestamp,
                success=True,
                T_wc=self.T_c_w.copy(),
                score=0.0,
                mode="tracking",
                extras={
                    "valid_pixel_count": frame.valid_pixel_count,
                    "rgbd_info": rgbd_info,
                    "pcd_info": pcd_info,
                    "imu_rot_deg": imu_rot_deg,
                    "imu_delta_available": imu_delta_available,
                    "vo_rot_deg": vo_rot_deg,
                    "pose_rot_deg": 0.0,
                    "vo_rot_used": False,
                    "gyro_bridge": False,
                    "vo_degraded": False,
                    "vo_recovered": False,
                    "imu_residual_skip": True,
                    "info_trace": info_trace,
                    "translation_norm": 0.0,
                    "odom_error": odom_error,
                    "icp_fitness": icp_fitness,
                    "icp_rmse": icp_rmse,
                    "tracker_backend": "cpu_rgbd",
                    "zupt": False,
                    **onboard_imu_info,
                    **residual_info,
                    **self._loop_extras(),
                },
            )

        # 平移只信视觉。陀螺桥接和加速度都不提供位移。
        # 旋转主导时用更严的 max_translation_when_rotating 决定这一帧平移能不能要，
        # 不再先按 max_translation_per_frame 拒绝、再去比一个更松的 0.08。
        zupt = bool(imu_summary.get("stationary", False))
        if gyro_bridge:
            # 2026-11-15 修复"移动时位姿冻结/拖尾"：
            # bridge 帧的旋转用陀螺接管，但视觉平移在合理范围内要保留。
            # 实测移动时 VO 常因旋转门/info 门未过而走 bridge（28/165 帧），
            # 旧逻辑整帧清零平移 -> 位姿跟不上真实移动 -> 点云重复融合成拖尾/碎片。
            # 这里只丢旋转、保住平移；平移是否可信交给 _translation_decision
            # （info 门 + max_translation_per_frame 上限），超出则仍清零。
            if success and info is not None:
                raw_t = delta_refined[:3, 3].copy()
                odom_t_norm = float(np.linalg.norm(raw_t))
                _bd, _bc = self._translation_decision(
                    odom_t_norm,
                    0.0,
                    info_trace,
                    gyro_rate=float(imu_summary.get("gyro_max_rad_s", 0.0) or 0.0),
                )
                if _bd == "accept" and not zupt:
                    accepted_t = True
                    self._odo_vo["accepted_t"] = True
                    self._odo_vo["trans_decision"] = "accept_bridge"
                    self._odo_vo["odom_t_norm"] = float(odom_t_norm)
                    trans_refined = (
                        self.trans_smooth_alpha * raw_t
                        + (1.0 - self.trans_smooth_alpha) * self.last_trans
                    )
                    self.last_trans = trans_refined.copy()
                else:
                    accepted_t = False
                    trans_refined = np.zeros(3, dtype=np.float64)
                    self.last_trans[:] = 0.0
                    self._odo_vo["trans_decision"] = "zero_bridge"
            else:
                self.last_trans[:] = 0.0
                trans_refined = np.zeros(3, dtype=np.float64)
                accepted_t = False
                self._odo_vo["trans_decision"] = "zero_bridge"
        elif success and info is not None:
            raw_t = delta_refined[:3, 3].copy()
            odom_t_norm = float(np.linalg.norm(raw_t))
            decision, _trans_cap = self._translation_decision(
                odom_t_norm,
                self.rot_deg(fused_R),
                info_trace,
                gyro_rate=float(imu_summary.get("gyro_max_rad_s", 0.0) or 0.0),
            )
            # 落盘：平移判定结果（accept / zero / reject_frame 与原始位移模长）。
            self._odo_vo.update(
                {
                    "trans_decision": decision,
                    "odom_t_norm": float(odom_t_norm),
                    "accepted_t": False,
                }
            )
            if decision == "reject_frame":
                self.last_trans[:] = 0.0
                self._consecutive_vo_failures += 1
                self._bridge_reference_after_loss(
                    dR_imu_cam,
                    imu_delta_available,
                    current_rgbd,
                    current_pcd,
                    frame,
                    cam_ts,
                )

                t5 = time.perf_counter()
                self._maybe_print_profile(
                    frame.frame_id,
                    (t1 - t0) * 1000.0,
                    (t2 - t1) * 1000.0,
                    (t3 - t2) * 1000.0,
                    (t4 - t3) * 1000.0,
                    (t5 - t4) * 1000.0,
                    (t5 - t0) * 1000.0,
                )

                self._maybe_print_odom_summary(
                    frame_id=frame.frame_id,
                    success=False,
                    vo_rot_deg=vo_rot_deg,
                    imu_rot_deg=imu_rot_deg,
                    info_trace=info_trace,
                    odom_t_norm=odom_t_norm,
                    accepted_t=False,
                    trans_refined=np.zeros(3, dtype=np.float64),
                    imu_delta_available=imu_delta_available,
                    residual_info=residual_info,
                )

                return self._make_lost_result(
                    frame,
                    "translation_too_large",
                    {
                        "odom_t_norm": odom_t_norm,
                        "imu_rot_deg": imu_rot_deg,
                        "info_trace": info_trace,
                        "icp_fitness": icp_fitness,
                        "icp_rmse": icp_rmse,
                        **onboard_imu_info,
                        **residual_info,
                    },
                )

            if decision == "accept" and not zupt:
                accepted_t = True
                self._odo_vo["accepted_t"] = True
                trans_refined = (
                    self.trans_smooth_alpha * raw_t
                    + (1.0 - self.trans_smooth_alpha) * self.last_trans
                )
                self.last_trans = trans_refined.copy()
            else:
                accepted_t = False
                trans_refined = np.zeros(3, dtype=np.float64)
                self.last_trans[:] = 0.0
        else:
            self.last_trans[:] = 0.0

        fused_delta[:3, 3] = trans_refined
        self._consecutive_vo_failures = 0

        # 陀螺桥接是被接受的一段旋转，不是视觉降级。降级只留给视觉和陀螺都不成立的丢帧。
        vo_degraded_at_entry = bool(self.vo_degraded)
        if gyro_bridge:
            self.vo_degraded = False
            vo_recovered_now = False
        elif vo_degraded_at_entry and vo_rot_used:
            self.vo_degraded = False
            vo_recovered_now = True
        elif not vo_rot_used:
            self.vo_degraded = True
            vo_recovered_now = False
        else:
            vo_recovered_now = False

        score = 0.0
        if info_trace > 0:
            score = min(1.0, info_trace / (self.min_info_trace * 2.0))
        diag = getattr(self, "_icp_diag", None)
        if isinstance(diag, dict):
            diag["score"] = float(score)
            diag["info_trace"] = float(info_trace)
            diag["vo_info_ok"] = bool(info_trace >= self.min_info_trace)

        self._maybe_print_odom_summary(
            frame_id=frame.frame_id,
            success=True,
            vo_rot_deg=vo_rot_deg,
            imu_rot_deg=imu_rot_deg,
            info_trace=info_trace,
            odom_t_norm=odom_t_norm,
            accepted_t=accepted_t,
            trans_refined=trans_refined,
            imu_delta_available=imu_delta_available,
            residual_info=residual_info,
        )

        # ---------- 位姿链更新 ----------
        # world -> current_camera。加速度不进入平移。
        self.T_c_w = fused_delta @ self.T_c_w
        # 2026-11-16 跟踪升级：帧间链路之后，用 LocalMap 累积模型再做一次
        # frame-to-model 修正，把位姿拉回全局一致位置（抑制层纹/漂移）。
        try:
            self._frame_to_model_correct(current_pcd)
        except Exception:
            pass
        gravity_lock_deg = self._apply_gravity_lock(imu_summary)

        self.prev_rgbd = current_rgbd
        self.prev_pcd = current_pcd
        self.prev_frame = frame
        self.prev_cam_ts = cam_ts
        self._note_loop_keyframe(current_pcd, frame.frame_id)

        t5 = time.perf_counter()
        self._maybe_print_profile(
            frame.frame_id,
            (t1 - t0) * 1000.0,
            (t2 - t1) * 1000.0,
            (t3 - t2) * 1000.0,
            (t4 - t3) * 1000.0,
            (t5 - t4) * 1000.0,
            (t5 - t0) * 1000.0,
        )

        return TrackingResult(
            frame_id=frame.frame_id,
            timestamp=frame.device_timestamp,
            success=True,
            T_wc=self.T_c_w.copy(),
            score=score,
            mode="tracking",
            extras={
                "valid_pixel_count": frame.valid_pixel_count,
                "rgbd_info": rgbd_info,
                "pcd_info": pcd_info,
                "imu_rot_deg": imu_rot_deg,
                "imu_delta_available": imu_delta_available,
                "vo_rot_deg": vo_rot_deg,
                "pose_rot_deg": float(self.rot_deg(fused_R)),
                "vo_rot_used": bool(vo_rot_used),
                "gyro_bridge": bool(gyro_bridge),
                "vo_degraded": bool(vo_degraded_at_entry and not gyro_bridge),
                "vo_recovered": vo_recovered_now,
                "imu_residual_skip": False,
                "zupt": bool(zupt),
                "gravity_lock_deg": float(gravity_lock_deg),
                "info_trace": info_trace,
                "translation_norm": float(np.linalg.norm(trans_refined)),
                "odom_error": odom_error,
                "icp_fitness": icp_fitness,
                "icp_rmse": icp_rmse,
                "tracker_backend": "cpu_rgbd",
                **onboard_imu_info,
                **residual_info,
                **self._loop_extras(),
            },
        )