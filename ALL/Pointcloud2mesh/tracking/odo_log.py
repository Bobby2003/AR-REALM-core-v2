"""VO / IMU 融合里程逐帧落盘。

为什么不复用 rendering/camera_trail.py：
1) camera_trail 跑在渲染侧（约 20fps）且自带抽稀（min_point_dist、缓冲满隔点丢），
   无法用来核对"IMU 预积分 vs VO 增量 vs 融合位姿"的逐帧口径；跟踪线程每帧都要，
   否则 IMU 与 VO 的时间窗对不上。
2) 本模块只消费 TrackingResult 与 Tracker 内部诊断量，不碰点云、面片、纹理，
   也不改任何位姿计算。渲染 / 拼接出问题时可以先把它排除掉。

用法：
    Tracker.__init__:  self.odo_log = OdoLog.from_env()
    Tracker.track():   self.odo_log.write(row)      # 每帧一行
    enabled=False 时 write 立即返回，零 IO 开销。

环境变量：
    CENTER_ODO_LOG=0|off|false   关闭（默认开启）
    CENTER_ODO_LOG_PATH=<file>   指定输出文件（绝对路径）
    CENTER_ODO_LOG_DIR=<dir>     输出目录，默认 Pointcloud2mesh/log
    CENTER_ODO_LOG_TAG=<str>     文件名标签，默认空

列顺序固定；缺失字段写空串，保证多份 CSV 可纵向拼接。
"""

import csv
import os
import threading
import time
from pathlib import Path

import numpy as np

# 相机世界位姿（= inv(T_wc)）的列名，write_pose() 会填这 7 列。
POSE_FIELDS = ("cam_x", "cam_y", "cam_z", "cam_qw", "cam_qx", "cam_qy", "cam_qz")

FIELDS = (
    # ---- 帧标识 ----
    "frame_id",
    "ts",
    # ---- 融合后位姿（相机在世界系下的位姿） ----
    *POSE_FIELDS,
    # ---- 跟踪状态 ----
    "mode",
    "success",
    "score",
    "reason",
    # ---- VO 侧（本帧视觉 ICP 增量，prev_cam -> cur_cam） ----
    "vo_ok",
    "vo_rot_deg",
    "vo_tx",
    "vo_ty",
    "vo_tz",
    "vo_rvx",
    "vo_rvy",
    "vo_rvz",
    "vo_t_norm",
    "icp_fitness",
    "icp_rmse",
    "icp_quality",
    "info_trace",
    "min_info_trace",
    "vo_rot_ok",
    "vo_info_ok",
    "obs_ratio",
    "obs_min_eig_ratio",
    "trans_normal_ratio",
    "trans_suppressed",
    "trans_decision",
    "odom_t_norm",
    "accepted_t",
    "trans_zeroed_by",
    # ---- IMU 侧（机内陀螺/加速度预积分） ----
    "imu_rot_deg",
    "imu_delta_available",
    "prior_ok",
    "serial_ok",
    "imu_init_used",
    "imu_init_source",
    "imu_init_rot_deg",
    "imu_init_trans_m",
    "imu_init_samples",
    "imu_init_gyro_samples",
    "imu_init_accel_samples",
    "gyro_n",
    "accel_n",
    "gyro_max_rad_s",
    "accel_mean_x",
    "accel_mean_y",
    "accel_mean_z",
    "accel_mean_norm",
    "stationary",
    # ---- VO / IMU 一致性残差 ----
    "imu_samples_sufficient",
    "imu_gyro_samples",
    "vo_imu_rot_abs_diff_deg",
    "imu_residual_limit_deg",
    "imu_residual_warn",
    "imu_residual_skip",
    # ---- 融合决策与结果 ----
    "fused_rot_deg",
    "vo_rot_used",
    "gyro_bridge",
    "translation_norm",
    "zupt",
    "gravity_lock_deg",
    "vo_degraded",
    "vo_recovered",
    "vo_fail_streak",
    "vo_reference_resets",
    "vo_reference_resets_visual",
    # ---- 采集侧 IMU 诊断（gemini336l 透传） ----
    "imu_now",
    "imu_offset_us",
    "imu_log_n",
    "imu_window_n",
    "imu_window_gyro",
    "imu_diag_alert",
    # ---- 纯 IMU 主干（odometry_source="imu"，替代 VO 分支群后的位姿来源诊断） ----
    # 这组列是排除"纯 IMU 为什么漂/为什么不动"的唯一依据：
    #   imu_odom_delta_trans 恒 0 且 accel_n=0  -> 采集侧没给加速度
    #   imu_odom_zupt=1 连续出现                -> 静止判据过松，位移被清零
    #   imu_odom_clipped=1                      -> 断流窗口，只积旋转不推平移
    #   bg_norm/ba_norm 单调涨                   -> 零偏未收敛，双积分必然漂
    "odometry_source",
    "imu_odom_ready",
    "imu_odom_reason",
    "imu_odom_gyro_n",
    "imu_odom_accel_n",
    "imu_odom_dt",
    "imu_odom_clipped",
    "imu_odom_zupt",
    "imu_odom_delta_trans",
    "imu_odom_delta_rot_deg",
    "imu_odom_px",
    "imu_odom_py",
    "imu_odom_pz",
    "imu_odom_vx",
    "imu_odom_vy",
    "imu_odom_vz",
    "imu_odom_speed",
    "imu_odom_speed_clamped",
    "imu_odom_trans_clamped",
    "imu_odom_acc_world_norm",
    "imu_odom_bg_norm",
    "imu_odom_ba_norm",
    "imu_odom_gravity_ready",
    "imu_odom_gravity_x",
    "imu_odom_gravity_y",
    "imu_odom_gravity_z",
    "imu_odom_vision_used",
    "imu_odom_vision_correct_m",
)


def mat_to_quat(R):
    """3x3 旋转矩阵 -> (w, x, y, z)，w 强制非负。"""
    m = np.asarray(R, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q /= n
    if q[0] < 0.0:
        q = -q
    return q


def rot_to_rotvec(R):
    """3x3 旋转矩阵 -> 旋转向量（轴 * 角度，弧度）。

    落盘旋转向量而不是只有转角，是为了让离线能独立重建 VO 轨迹：
    只有 |angle| 而不知道轴，就只能借融合位姿的轴，等于把被检验的对象
    混进检验基准里。
    """
    m = np.asarray(R, dtype=np.float64)
    q = mat_to_quat(m)
    w = float(np.clip(q[0], -1.0, 1.0))
    v = np.asarray(q[1:], dtype=np.float64)
    n = float(np.linalg.norm(v))
    angle = 2.0 * float(np.arctan2(n, w))
    if n < 1e-12:
        # 角度接近 0 或 2pi：用半角公式兜底，保持数值稳定。
        return np.zeros(3, dtype=np.float64)
    return v / n * angle


def pose_fields(T_pose):
    """相机位姿矩阵（camera -> world）-> 7 个位姿列。"""
    T = np.asarray(T_pose, dtype=np.float64)
    q = mat_to_quat(T[:3, :3])
    return {
        "cam_x": float(T[0, 3]),
        "cam_y": float(T[1, 3]),
        "cam_z": float(T[2, 3]),
        "cam_qw": float(q[0]),
        "cam_qx": float(q[1]),
        "cam_qy": float(q[2]),
        "cam_qz": float(q[3]),
    }


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (np.bool_,)):
        return "1" if bool(value) else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if not np.isfinite(v):
            return ""
        return f"{v:.6f}"
    if isinstance(value, np.ndarray):
        return "" if value.size == 0 else _fmt(float(value.reshape(-1)[0]))
    text = str(value)
    return text.replace("\n", " ").replace("\r", " ")


class OdoLog:
    """单文件 CSV 落盘器。tracking 线程独占写入，close() 可与 write 争锁。"""

    def __init__(self, path=None, enabled=True, flush_every=16):
        self.enabled = bool(enabled)
        self.path = str(path) if path else ""
        self.flush_every = max(1, int(flush_every))
        self._fh = None
        self._writer = None
        self._rows = 0
        self._lock = threading.Lock()
        self._failed = False

    # ---------- 构造 ----------
    @classmethod
    def from_env(cls):
        raw = str(os.environ.get("CENTER_ODO_LOG", "1")).strip().lower()
        enabled = raw not in ("0", "off", "false", "no", "")
        if not enabled:
            return cls(path="", enabled=False)

        explicit = str(os.environ.get("CENTER_ODO_LOG_PATH", "")).strip()
        if explicit:
            return cls(path=explicit, enabled=True)

        out_dir = str(os.environ.get("CENTER_ODO_LOG_DIR", "")).strip()
        if not out_dir:
            out_dir = str(Path(__file__).resolve().parent.parent / "log")
        tag = str(os.environ.get("CENTER_ODO_LOG_TAG", "")).strip()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = f"odo_{stamp}" + (f"_{tag}" if tag else "") + ".csv"
        return cls(path=str(Path(out_dir) / name), enabled=True)

    # ---------- 写入 ----------
    def _open(self):
        if self._writer is not None:
            return
        path = Path(self.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "w", newline="", encoding="utf-8", buffering=1)
        self._writer = csv.writer(self._fh)
        # 首行加 # 前缀，便于 pandas 用 comment='#' 跳过。
        self._writer.writerow(["#" + FIELDS[0], *FIELDS[1:]])
        self._fh.flush()

    def write(self, row):
        if not self.enabled or self._failed:
            return
        try:
            with self._lock:
                self._open()
                self._writer.writerow([_fmt((row or {}).get(key)) for key in FIELDS])
                self._rows += 1
                if self._rows % self.flush_every == 0:
                    self._fh.flush()
        except Exception:
            # 落盘失败绝不影响跟踪主流程。
            self._failed = True
            self.close()

    def close(self):
        try:
            with self._lock:
                if self._fh is not None:
                    try:
                        self._fh.flush()
                    finally:
                        self._fh.close()
                self._fh = None
                self._writer = None
        except Exception:
            pass

    @property
    def rows(self):
        return self._rows
