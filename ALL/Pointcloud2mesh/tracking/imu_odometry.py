"""纯 IMU 里程计主干：陀螺积分旋转 + 加速度双积分平移 + ZUPT 校正。

本模块用于替换 VO 链路上的整段分支群（IMU 初值双源 / 陀螺接管 / ICP 质量门 /
可观测性门 / 平移决策 / 清零出口 / 复位降级状态机 / 重力锁 / VO-IMU 残差门 /
回环），即 config.tracking.odometry_source = "imu" 时生效。

为什么不能直接复用 _imu_pose_from_quaternion：
    那条路只有 `make_transform(R)`，平移分量结构性为 0。纯 IMU 一旦接管整段，
    位移恒零，mapper 会把每一帧都叠在原点，建图原地糊成一团。所以纯 IMU 主干
    必须自带平移来源，这里的来源是**加速度双积分**，并用 ZUPT 压漂移。

精度口径（务必如实理解，不要当 VO 用）：
    1. 旋转可信。机内陀螺 200Hz，零偏在线估计，短时（<5 s）姿态误差可忽略。
    2. 平移是"双积分 + 零速校正"，不是闭环观测：
       - 零偏残差会让位置误差按 t^2 增长，未静止时约 0.5~3 cm/s^2 量级；
       - 静止段（ZUPT）把速度清零并反推零偏，能把漂移按"走走停停"节奏重锚；
       - 持续平滑行走 >10 s 不静止，误差可到分米级。
    3. 本模块**不做**回环、不做尺度恢复、不做视觉残差门。要压长期漂移，
       只能在外部打开 vision_correct（低频视觉平移观测）或后续接回环。

坐标约定（与 onboard_relative.py 一致）：
    相机系（= 机内 IMU 系，R_cam_imu 为单位阵）：X 右、Y 下、Z 前。
    世界系：由首帧姿态与首帧静止重力方向确定，Y 轴不强制朝下，看 R_wc0。
        重力向量 g_w 满足 |g_w| ≈ 9.81，方向朝下。
        加速度计测的是比力 f = a - g，静止时 a=0 → f = -g_cam
        → g_w = -R_wc @ f_cam。
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- 数学工具
def skew(v):
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64
    )


def so3_exp(rotvec):
    """旋转向量（axis*angle）-> 3x3 旋转矩阵。"""
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = skew(rv / theta)
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(theta) * k
        + (1.0 - np.cos(theta)) * (k @ k)
    )


def orthonormal(R):
    """SVD 正交化，避免长链乘法把 R 累积成非正交矩阵。"""
    m = np.asarray(R, dtype=np.float64)
    U, _, Vt = np.linalg.svd(m)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0.0:
        U = U.copy()
        U[:, -1] *= -1.0
        Rn = U @ Vt
    return Rn


def _sample_time_sec(sample):
    if "t_sec" in sample:
        try:
            return float(sample["t_sec"])
        except (TypeError, ValueError):
            return None
    if "t_us" in sample:
        try:
            return float(sample["t_us"]) / 1e6
        except (TypeError, ValueError):
            return None
    return None


def _sample_vector(sample):
    if "xyz" in sample:
        try:
            return np.asarray(sample["xyz"], dtype=np.float64).reshape(3)
        except (TypeError, ValueError):
            return None
    kind = sample.get("kind")
    block = sample.get(kind) if kind in ("accel", "gyro") else None
    if isinstance(block, dict):
        try:
            return np.array(
                [float(block["x"]), float(block["y"]), float(block["z"])],
                dtype=np.float64,
            )
        except (KeyError, TypeError, ValueError):
            return None
    return None


def collect_events(samples, t0, t1):
    """取 (t0, t1] 内的 accel / gyro 样本，按时间升序。"""
    events = []
    for sample in samples or []:
        if not isinstance(sample, dict):
            continue
        kind = str(sample.get("kind", "")).lower()
        if kind not in ("accel", "gyro"):
            continue
        ts = _sample_time_sec(sample)
        vec = _sample_vector(sample)
        if ts is None or vec is None:
            continue
        if not np.isfinite(ts) or not np.all(np.isfinite(vec)):
            continue
        if t0 < ts <= t1:
            # gyro 排在 accel 前，与 onboard_relative 中的排序规则保持一致。
            events.append((ts, 0 if kind == "gyro" else 1, kind, vec))
    events.sort(key=lambda item: (item[0], item[1]))
    return events


class ImuOdometry:
    """纯 IMU 里程计。

    用法（tracker 内）：
        self.imu_odom = ImuOdometry(...)
        delta, diag = self.imu_odom.step(samples, t_prev, t_cur)
        self.T_c_w = delta @ self.T_c_w          # delta = T_c_new_c @ inv(T_c_prev_w)

    首次调用时用当前相机系建立世界系，delta 为单位阵；重力方向在第一次
    静止窗口里才锁定（之后不再改，靠 ZUPT 修零偏而不是修重力）。
    """

    def __init__(
        self,
        gravity_mag=9.81,
        max_dt=0.5,
        max_speed=3.0,
        zupt_enable=True,
        zupt_gyro_max_rad_s=0.15,
        zupt_accel_tol=1.5,
        zupt_min_gyro_samples=2,
        zupt_min_still_duration=0.20,
        zupt_max_v_drift=0.05,
        zupt_max_speed=0.15,
        zupt_bias_min_still_duration=0.50,
        zupt_bias_max_ba_step=0.02,
        zupt_bias_max_bg_step=0.01,
        zupt_bias_max_accel_jump=0.10,
        bg_ema=0.05,
        ba_ema=0.05,
        gravity_min_samples=20,
        vision_correct_every=0,
        vision_correct_gain=0.35,
        vision_correct_gain_v=0.20,
        vision_correct_max_trans=0.35,
        accel_deadband=0.0,
        max_delta_trans=0.6,
    ):
        self.gravity_mag = float(gravity_mag)
        # 与 onboard_relative 一致：单窗超过 0.5 s 时陀螺可信、加速度不可信，
        # 只积分旋转不推进平移（否则一次 2 s 的断流窗口能把位置弹到几米外）。
        self.max_dt = float(max_dt)
        self.max_speed = float(max_speed)

        self.zupt_enable = bool(zupt_enable)
        self.zupt_gyro_max_rad_s = float(zupt_gyro_max_rad_s)
        self.zupt_accel_tol = float(zupt_accel_tol)
        self.zupt_min_gyro_samples = int(zupt_min_gyro_samples)
        # 判静止必须跨足够长的时间窗，且窗内积分速度不许自己涨起来。
        # 为什么不能只看 |‖a‖-g| 小：1 m/s^2 的匀加速只让模长偏 0.05，静止判据必然误判
        # （原 VO 链路的 ZUPT 实测就有 11/20 误判）。纯 IMU 里 ZUPT 是唯一重锚点，
        # 误判一次就把真实位移抹掉，所以这里加两道闸：持续时长 + 速度漂移上限。
        self.zupt_min_still_duration = max(0.0, float(zupt_min_still_duration))
        self.zupt_max_v_drift = max(1e-6, float(zupt_max_v_drift))
        # 施加 ZUPT 时速度必须已经接近 0。匀速 1 m/s 时 ‖a‖≈g、速度不变，
        # 光看"速度没涨"会把匀速当成静止，位移被整段吃掉，所以必须有绝对值闸。
        self.zupt_max_speed = max(1e-6, float(zupt_max_speed))
        # 零偏学习的两道保护：连续静止够久才学 + 单次修正限幅。
        # 起步那一帧速度也≈0，ZUPT 照样命中，但窗口比力里含着真实加速度，
        # 拿它反推 ba 会一次写偏 0.05（= 每帧少积 0.05*dt），位移系统性偏小。
        self.zupt_bias_min_still_duration = max(0.0, float(zupt_bias_min_still_duration))
        self.ba_max_step = max(1e-6, float(zupt_bias_max_ba_step))
        self.bg_max_step = max(1e-6, float(zupt_bias_max_bg_step))
        # 学零偏前还要比一次「比力跳变」：静止候选对 1 m/s^2 的加速完全不敏感，
        # 但窗口比力均值会偏 0.3 以上，与上一次干净静止窗一减就能看出来。
        self.zupt_bias_max_accel_jump = max(1e-6, float(zupt_bias_max_accel_jump))

        # 跨帧保留上一帧最后一个陀螺/加速度样本，否则每帧窗口开头的 h 段会被丢掉。
        # 帧率越低丢得越少、帧率越高丢得越多（200 Hz IMU + 20 ms 帧 = 每帧丢 25% 的积分），
        # 会表现为"位移系统性偏小"，是最隐蔽的一类 bug，必须跨帧接续。
        self._last_w = None
        self._last_a_world = None

        self.bg_ema = float(np.clip(bg_ema, 0.0, 1.0))
        self.ba_ema = float(np.clip(ba_ema, 0.0, 1.0))
        self.gravity_min_samples = max(1, int(gravity_min_samples))

        # 视觉平移观测（可选，默认关闭 = 严格纯 IMU）。开启后每 N 帧用一次
        # 外部平移 delta 做互补滤波，只修平移和速度，不修旋转。
        self.vision_correct_every = max(0, int(vision_correct_every))
        self.vision_correct_gain = float(np.clip(vision_correct_gain, 0.0, 1.0))
        self.vision_correct_gain_v = float(np.clip(vision_correct_gain_v, 0.0, 1.0))
        self.vision_correct_max_trans = float(vision_correct_max_trans)
        self.accel_deadband = float(max(0.0, accel_deadband))
        # 单帧位移硬上限，防止积分爆炸直接顶掉 mapper 的位姿跳变门。
        self.max_delta_trans = float(max_delta_trans)

        self._frames = 0
        self.reset()

    # ------------------------------------------------------------ 状态生命周期
    def reset(self):
        self.R_wc = np.eye(3, dtype=np.float64)   # camera -> world
        self.p_w = np.zeros(3, dtype=np.float64)  # camera origin in world
        self.v_w = np.zeros(3, dtype=np.float64)
        self.bg = np.zeros(3, dtype=np.float64)   # 陀螺零偏（camera 系）
        self.ba = np.zeros(3, dtype=np.float64)   # 加速度零偏（camera 系）
        self.g_w = np.array([0.0, self.gravity_mag, 0.0], dtype=np.float64)
        self.gravity_ready = False
        self._initialized = False
        self._still_streak = 0
        self._still_duration = 0.0
        self._still_since_start = 0.0
        self._still_start_v = None
        self._still_accel_count = 0
        self._zupt_count = 0
        self._still_accel_ref = None
        self._last_p_w = np.zeros(3, dtype=np.float64)
        self._last_w = None
        self._last_a_world = None
        self._frames = 0

    # ------------------------------------------------------------ 外部写入
    def set_world_rotation(self, R_wc):
        """用首帧的 IMU 世界初始化结果对齐世界系（可选）。"""
        m = np.asarray(R_wc, dtype=np.float64)
        if m.shape != (3, 3) or not np.all(np.isfinite(m)):
            return
        self.R_wc = orthonormal(m)
        self._initialized = True

    # ------------------------------------------------------------ 内部：零偏/重力
    def _update_biases_from_still(self, gyro_mean, accel_mean):
        """静止窗口反推零偏。

        静止时真实角速度为 0，陀螺读数即零偏；真实线加速度为 0，
        加速度计读数满足 f = -g_cam，于是 ba = a_mean - (-R^T g_w) = a_mean + R^T g_w。

        单次修正量必须限幅：静止判据一定会偶发误判（真机噪声、轻微晃动），
        一次误判就把 ba 写偏 0.05，后面几百帧的位移全被吃掉且毫无报错。
        限幅后误判只影响 0.02 m/s^2 量级，可被后续正确窗口重新收敛回来。
        """
        if gyro_mean is not None:
            target = np.asarray(gyro_mean, dtype=np.float64)
            bg_new = (1.0 - self.bg_ema) * self.bg + self.bg_ema * target
            delta = np.clip(bg_new - self.bg, -self.bg_max_step, self.bg_max_step)
            self.bg = self.bg + delta
        if accel_mean is not None:
            g_cam = self.R_wc.T @ self.g_w
            ba_obs = np.asarray(accel_mean, dtype=np.float64) + g_cam
            ba_new = (1.0 - self.ba_ema) * self.ba + self.ba_ema * ba_obs
            delta = np.clip(ba_new - self.ba, -self.ba_max_step, self.ba_max_step)
            self.ba = self.ba + delta

    def _init_gravity(self, accel_mean):
        """首次静止段锁定重力方向：g_w = -R_wc @ f_cam，再按标准重力重标模长。"""
        f = np.asarray(accel_mean, dtype=np.float64).reshape(3)
        g_w = -(self.R_wc @ f)
        n = float(np.linalg.norm(g_w))
        if n < 1e-6:
            return False
        self.g_w = g_w / n * self.gravity_mag
        self.gravity_ready = True
        return True

    # ------------------------------------------------------------ 主入口
    def step(self, samples, t_prev, t_cur):
        """积分 (t_prev, t_cur] 的 IMU，返回 (delta 4x4, diag dict)。

        delta 语义与 tracker 现有链路一致：world -> camera 的左乘增量，
        即 T_c_w_new = delta @ T_c_w_old。
        """
        diag = {
            "imu_odom_ready": False,
            "imu_odom_reason": "",
            "imu_odom_gyro_n": 0,
            "imu_odom_accel_n": 0,
            "imu_odom_dt": 0.0,
            "imu_odom_zupt": False,
            "imu_odom_px": float(self.p_w[0]),
            "imu_odom_py": float(self.p_w[1]),
            "imu_odom_pz": float(self.p_w[2]),
            "imu_odom_vx": float(self.v_w[0]),
            "imu_odom_vy": float(self.v_w[1]),
            "imu_odom_vz": float(self.v_w[2]),
            "imu_odom_speed": float(np.linalg.norm(self.v_w)),
            "imu_odom_delta_trans": 0.0,
            "imu_odom_delta_rot_deg": 0.0,
            "imu_odom_bg_norm": float(np.linalg.norm(self.bg)),
            "imu_odom_ba_norm": float(np.linalg.norm(self.ba)),
            "imu_odom_acc_world_norm": 0.0,
            "imu_odom_gravity_ready": bool(self.gravity_ready),
            "imu_odom_gravity_x": float(self.g_w[0]),
            "imu_odom_gravity_y": float(self.g_w[1]),
            "imu_odom_gravity_z": float(self.g_w[2]),
            "imu_odom_clipped": False,
            "imu_odom_speed_clamped": False,
            "imu_odom_trans_clamped": False,
            "imu_odom_vision_correct_m": 0.0,
            "imu_odom_vision_used": False,
        }
        identity = np.eye(4, dtype=np.float64)

        try:
            t0 = float(t_prev)
            t1 = float(t_cur)
        except (TypeError, ValueError):
            diag["imu_odom_reason"] = "bad_timestamp"
            return identity, diag
        if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
            diag["imu_odom_reason"] = "bad_timestamp"
            return identity, diag

        dt_total = t1 - t0
        clipped = dt_total > self.max_dt
        # 超长窗口仍然积旋转（陀螺不依赖 dt 上限），但平移不推进。
        integrate_translation = not clipped

        events = collect_events(samples, t0, t1)
        if not events:
            diag["imu_odom_reason"] = "no_samples"
            diag["imu_odom_dt"] = float(dt_total)
            diag["imu_odom_clipped"] = bool(clipped)
            self._frames += 1
            return identity, diag

        gyro_vecs = [ev[3] for ev in events if ev[2] == "gyro"]
        accel_vecs = [ev[3] for ev in events if ev[2] == "accel"]
        diag["imu_odom_gyro_n"] = len(gyro_vecs)
        diag["imu_odom_accel_n"] = len(accel_vecs)
        diag["imu_odom_dt"] = float(dt_total)
        diag["imu_odom_clipped"] = bool(clipped)

        if not gyro_vecs and not accel_vecs:
            diag["imu_odom_reason"] = "no_valid_vectors"
            self._frames += 1
            return identity, diag

        # ---- 静止「候选」判定（只看 IMU 原始量，此时还没有积分速度可用）----
        gyro_max = float(max(np.linalg.norm(v) for v in gyro_vecs)) if gyro_vecs else float("inf")
        accel_mean = (
            np.mean(np.stack(accel_vecs, axis=0), axis=0) if accel_vecs else None
        )
        accel_norm = float(np.linalg.norm(accel_mean)) if accel_mean is not None else 0.0
        gyro_mean = (
            np.mean(np.stack(gyro_vecs, axis=0), axis=0) if gyro_vecs else None
        )

        candidate = bool(
            self.zupt_enable
            and accel_mean is not None
            and len(gyro_vecs) >= self.zupt_min_gyro_samples
            and gyro_max <= self.zupt_gyro_max_rad_s
            and abs(accel_norm - self.gravity_mag) <= self.zupt_accel_tol
            and not clipped
        )
        if candidate:
            self._still_streak += 1
            self._still_duration += dt_total
            self._still_since_start += dt_total
            self._still_accel_count += len(accel_vecs)
        else:
            self._still_streak = 0
            self._still_duration = 0.0
            self._still_since_start = 0.0
            self._still_start_v = None
            self._still_accel_count = 0

        R_before = self.R_wc.copy()
        p_before = self.p_w.copy()
        v_before = self.v_w.copy()
        # 候选段起点速度：用来判"这段静止候选期间速度是否自己涨起来了"。
        # 匀加速时 ‖a‖ 几乎等于 g（1 m/s^2 只偏 0.05），只看模长必然误判成静止；
        # 但匀加速下速度会持续增长，真静止下速度纹丝不动 —— 这是唯一能分开二者的量。
        if candidate and self._still_start_v is None:
            self._still_start_v = v_before.copy()

        # 重力方向必须用静止段的比力锁定：g_w = -R_wc @ f_cam。
        # 锁错一次就永久错，所以要求累计静止样本数够（默认 20 个，200 Hz 下 0.1 s）。
        if candidate and not self.gravity_ready:
            if self._still_accel_count >= self.gravity_min_samples:
                self._init_gravity(accel_mean)

        # ---- 逐样本积分（梯形：速度用两端加速度均值）----
        R = self.R_wc.copy()
        p = self.p_w.copy()
        v = self.v_w.copy()

        last_t = t0
        last_w = self._last_w
        last_a_world = self._last_a_world
        first_a_world = None
        acc_world_norm = 0.0
        motion_observed = False

        for ts, _order, kind, vec in events:
            h = float(ts) - last_t
            if h > 0.0 and last_w is not None:
                h = min(h, 0.05)
                R = R @ so3_exp((last_w - self.bg) * h)
            if h > 0.0 and last_a_world is not None and integrate_translation:
                h = min(h, 0.05)
                if h > 1e-6:
                    # 梯形积分：p += v h + 0.5 a h^2，v += a h
                    p = p + v * h + 0.5 * last_a_world * h * h
                    v = v + last_a_world * h
                    if float(np.linalg.norm(last_a_world)) > 1e-4:
                        motion_observed = True
            last_t = float(ts)

            if kind == "gyro":
                last_w = np.asarray(vec, dtype=np.float64)
            else:
                a_c = np.asarray(vec, dtype=np.float64) - self.ba
                if self.accel_deadband > 0.0:
                    n = float(np.linalg.norm(a_c))
                    if n < self.accel_deadband:
                        a_c = np.zeros(3, dtype=np.float64)
                a_w = R @ a_c + self.g_w
                acc_world_norm = float(np.linalg.norm(a_w))
                last_a_world = a_w
                if first_a_world is None:
                    first_a_world = a_w

        tail = t1 - last_t
        if tail > 0.0:
            tail = min(tail, 0.05 if not clipped else 0.05)
            if last_w is not None:
                R = R @ so3_exp((last_w - self.bg) * tail)
            if last_a_world is not None and integrate_translation and tail > 1e-6:
                p = p + v * tail + 0.5 * last_a_world * tail * tail
                v = v + last_a_world * tail

        R = orthonormal(R)

        # ---- 正式判静止：持续时长够 + 速度没自己涨起来 + 速度本身接近 0 ----
        # 这是纯 IMU 唯一的绝对参照。位置不往回拉，静止段只保证"不再继续漂"，
        # 避免相机在零速附近来回抽动。
        #
        # 三个闸缺一不可（都是实测踩出来的）：
        #   ① duration：窗口太短时 1 m/s^2 的加速会让 ‖a‖ 只偏 0.05、Δv 只有 a*dt，
        #      与噪声同量级，看不出在动。
        #   ② drift：匀加速下速度持续增长，真静止下纹丝不动 —— 唯一能分开两者的量。
        #   ③ max_speed：匀速时 drif≈0，只看 ② 会把匀速整段当静止并清零，位移全丢。
        # 判过一次就重置计时，避免"清零后速度重新从 0 涨回来"造成每帧自锁。
        still = False
        if (
            candidate
            and self._still_start_v is not None
            and self._still_duration >= self.zupt_min_still_duration
        ):
            drift = float(np.linalg.norm(v - self._still_start_v))
            speed_now = float(np.linalg.norm(v))
            still = bool(drift <= self.zupt_max_v_drift and speed_now <= self.zupt_max_speed)
            if still:
                v = np.zeros(3, dtype=np.float64)
                self._zupt_count += 1
                # 零偏只在「确实停了足够久」的静止段学习：
                # 刚起步的那一帧速度也接近 0（0.0002 m/s），ZUPT 会照样命中，
                # 但此时窗口里的比力已经含着 1 m/s^2 的真实加速度，拿它反推 ba
                # 会把 ba 直接写成 0.05，此后每帧少积 0.05*dt —— 位移系统性偏小，
                # 且没有任何报错。实测就是这样把 2.0 m 走成 1.53 m 的。
                if self._still_since_start >= self.zupt_bias_min_still_duration:
                    # 再加一道：当前窗口比力必须与上一次「干净静止窗口」接近。
                    # 1 m/s^2 的起步加速只让 ‖a‖ 偏 0.05，静止候选照样成立，
                    # 但窗口均值已经偏了 0.33 m/s^2 —— 用它反推 ba 就是错的。
                    ok = True
                    if accel_mean is not None and self._still_accel_ref is not None:
                        jump = float(np.linalg.norm(accel_mean - self._still_accel_ref))
                        ok = jump <= self.zupt_bias_max_accel_jump
                    if ok:
                        self._update_biases_from_still(gyro_mean, accel_mean)
                        if accel_mean is not None:
                            self._still_accel_ref = np.array(accel_mean, dtype=np.float64)
                diag["imu_odom_zupt"] = True
                self._still_duration = 0.0
                self._still_start_v = np.zeros(3, dtype=np.float64)
            else:
                # 这段静止候选被否掉：以当前速度为新起点重新起算。
                self._still_duration = 0.0
                self._still_start_v = v.copy()

        # ---- 速度/位移限幅 ----
        speed = float(np.linalg.norm(v))
        if speed > self.max_speed:
            v = v / speed * self.max_speed
            speed = self.max_speed
            diag["imu_odom_speed_clamped"] = True

        d_trans = p - p_before
        d_trans_norm = float(np.linalg.norm(d_trans))
        if d_trans_norm > self.max_delta_trans:
            p = p_before + d_trans / d_trans_norm * self.max_delta_trans
            v = v * 0.0
            diag["imu_odom_trans_clamped"] = True

        self.R_wc = R
        self.p_w = p
        self.v_w = v
        self._last_w = last_w
        self._last_a_world = last_a_world
        self._initialized = True
        self._frames += 1

        # ---- 组装 delta（world -> camera 左乘增量）----
        delta = np.eye(4, dtype=np.float64)
        R_prev_inv = R_before.T
        delta[:3, :3] = orthonormal(R_prev_inv @ self.R_wc)
        delta[:3, 3] = R_prev_inv @ (self.p_w - p_before)

        rot_deg = 0.0
        tr = float(np.clip((np.trace(delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
        rot_deg = float(np.degrees(np.arccos(tr)))

        diag.update(
            {
                "imu_odom_ready": True,
                "imu_odom_reason": "integrated",
                "imu_odom_px": float(self.p_w[0]),
                "imu_odom_py": float(self.p_w[1]),
                "imu_odom_pz": float(self.p_w[2]),
                "imu_odom_vx": float(self.v_w[0]),
                "imu_odom_vy": float(self.v_w[1]),
                "imu_odom_vz": float(self.v_w[2]),
                "imu_odom_speed": float(np.linalg.norm(self.v_w)),
                "imu_odom_delta_trans": float(np.linalg.norm(delta[:3, 3])),
                "imu_odom_delta_rot_deg": rot_deg,
                "imu_odom_bg_norm": float(np.linalg.norm(self.bg)),
                "imu_odom_ba_norm": float(np.linalg.norm(self.ba)),
                "imu_odom_acc_world_norm": acc_world_norm,
                "imu_odom_gravity_ready": bool(self.gravity_ready),
                "imu_odom_gravity_x": float(self.g_w[0]),
                "imu_odom_gravity_y": float(self.g_w[1]),
                "imu_odom_gravity_z": float(self.g_w[2]),
            }
        )
        return delta, diag

    # ------------------------------------------------------------ 可选视觉平移观测
    def should_use_vision(self):
        if self.vision_correct_every <= 0:
            return False
        return (self._frames % self.vision_correct_every) == 0

    def apply_vision_translation(self, t_prev_cam, dt_sec):
        """用外部（视觉）帧间平移做一次互补滤波校正。

        t_prev_cam：上一帧相机系下的平移增量（即 dR_cam 的平移分量）。
        只修平移位置与速度，不修旋转，也不接受位移超过 vision_correct_max_trans
        的观测（多半个边界外的观测基本都是视觉自己的误配）。
        返回实际纠正量（米），0 表示未采纳。
        """
        if self.vision_correct_every <= 0:
            return 0.0
        t_prev = np.asarray(t_prev_cam, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(t_prev)):
            return 0.0
        if float(np.linalg.norm(t_prev)) > self.vision_correct_max_trans:
            return 0.0
        dt = float(dt_sec)
        if not np.isfinite(dt) or dt <= 1e-3:
            return 0.0

        t_w = self.R_wc @ t_prev
        p_target = self._last_p_w + t_w
        err = p_target - self.p_w
        self.p_w = self.p_w + self.vision_correct_gain * err
        v_target = t_w / dt
        self.v_w = (
            (1.0 - self.vision_correct_gain_v) * self.v_w
            + self.vision_correct_gain_v * v_target
        )
        return float(np.linalg.norm(self.vision_correct_gain * err))

    def note_pose_commit(self):
        """每帧位姿提交后调用，记录视觉校正的基准位置。"""
        self._last_p_w = self.p_w.copy()

    # ------------------------------------------------------------ 只读属性
    @property
    def T_wc(self):
        """camera -> world 的 4x4（供需要正向外参的调用方使用）。"""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R_wc
        T[:3, 3] = self.p_w
        return T
