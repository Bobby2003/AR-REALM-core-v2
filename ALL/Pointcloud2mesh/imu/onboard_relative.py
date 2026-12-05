"""
Gemini 336L 机内 IMU 的帧间相对运动。

只给视觉配准提供初始位姿。轴与彩色/深度相机一致：X 右、Y 下、Z 前
（依据 Gemini 330 Series Datasheet v1.1，机内 IMU 与相机系同构，
故 config.IMUConfig.R_cam_imu 为单位阵）。

陀螺仪 rad/s，加速度计 m/s^2，时间戳与图像同一设备时钟。

加速度不积分成位移。它只给跟踪做两件事：静止时估计重力方向，
以及和陀螺一起判断相机是不是停着。返回的 4x4 里平移恒为 0。
"""

from __future__ import annotations

import numpy as np


def _skew(w: np.ndarray) -> np.ndarray:
    x, y, z = w
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def _so3_exp(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = rotvec / theta
    k = _skew(axis)
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(theta) * k
        + (1.0 - np.cos(theta)) * (k @ k)
    )


def _orthonormal(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U = U.copy()
        U[:, -1] *= -1.0
        Rn = U @ Vt
    return Rn


def _sample_time_sec(sample: dict) -> float | None:
    if "t_sec" in sample:
        return float(sample["t_sec"])
    if "t_us" in sample:
        return float(sample["t_us"]) / 1e6
    return None


def _sample_vector(sample: dict) -> np.ndarray | None:
    if "xyz" in sample:
        v = np.asarray(sample["xyz"], dtype=np.float64).reshape(3)
        return v
    kind = sample.get("kind")
    block = sample.get(kind) if kind in ("accel", "gyro") else None
    if isinstance(block, dict):
        return np.array(
            [float(block["x"]), float(block["y"]), float(block["z"])],
            dtype=np.float64,
        )
    return None


def relative_camera_motion(samples, t0: float, t1: float) -> tuple[np.ndarray | None, dict]:
    """
    积分 (t0, t1] 内的机内 IMU。

    返回的 4x4 把当前相机坐标系中的点变到上一帧相机坐标系：
    p_prev = T @ p_curr。视觉 ICP 用它做初始值，不用它直接当结果。
    """
    info = {
        "imu_init_used": False,
        "imu_init_source": "gemini336l",
        "imu_init_rot_deg": 0.0,
        "imu_init_trans_m": 0.0,
        "imu_init_samples": 0,
    }
    try:
        t0 = float(t0)
        t1 = float(t1)
    except (TypeError, ValueError):
        info["imu_init_source"] = "bad_timestamp"
        return None, info
    if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
        info["imu_init_source"] = "bad_timestamp"
        return None, info
    if t1 - t0 > 0.5:
        info["imu_init_source"] = "interval_too_long"
        return None, info

    events = []
    for sample in samples or []:
        if not isinstance(sample, dict):
            continue
        kind = str(sample.get("kind", "")).lower()
        if kind not in ("accel", "gyro"):
            continue
        ts = _sample_time_sec(sample)
        vec = _sample_vector(sample)
        if ts is None or vec is None or not np.isfinite(ts) or not np.all(np.isfinite(vec)):
            continue
        if t0 < ts <= t1:
            events.append((ts, 0 if kind == "gyro" else 1, kind, vec))
    if not events:
        info["imu_init_source"] = "no_samples"
        return None, info
    events.sort(key=lambda item: (item[0], item[1]))
    info["imu_init_samples"] = len(events)
    info["imu_init_gyro_samples"] = sum(1 for item in events if item[2] == "gyro")

    # 只用陀螺更新旋转。加速度不进入速度，也不进入位移。
    R = np.eye(3, dtype=np.float64)
    last_t = t0
    last_w = None
    accel_n = 0

    def _step(dt: float) -> None:
        nonlocal R
        if dt <= 0.0 or last_w is None:
            return
        dt = min(float(dt), 0.05)
        R = R @ _so3_exp(last_w * dt)

    for ts, _order, kind, vec in events:
        _step(ts - last_t)
        last_t = ts
        if kind == "gyro":
            last_w = vec
        else:
            accel_n += 1
    _step(t1 - last_t)

    R = _orthonormal(R)
    if not np.all(np.isfinite(R)):
        info["imu_init_source"] = "non_finite"
        return None, info

    # 2026-11-15 修复：陀螺积分得到的是 R_cur_prev（当前帧 -> 上一帧），
    # 而本函数约定返回 R_prev_cur（p_prev = T @ p_curr），必须取转置。
    # 此前缺这一步，导致 IMU 先验 / 陀螺桥接的旋转方向整体反向：
    # 实测 bridge 帧与邻近视觉帧 pitch 方向 13/15 相反、roll 9/11 相反；
    # 残差门只比较角度大小所以从未报警，最终表现为"上下颠倒 / 拼接角度错误"，
    # 同时让 ICP 初值方向反了，快转时更容易 lost。
    R = R.T

    trace = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    rot_deg = float(np.degrees(np.arccos(trace)))
    info["imu_init_rot_deg"] = rot_deg
    info["imu_init_trans_m"] = 0.0
    info["imu_init_accel_samples"] = accel_n
    # 只拒绝离谱的帧间转角。平移项保持 0，加速度不双积分。
    if rot_deg > 45.0:
        info["imu_init_source"] = "motion_rejected"
        return None, info

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    info["imu_init_used"] = True
    return T, info


def summarize_interval(samples, t0: float, t1: float) -> dict:
    """
    统计 (t0, t1] 内的陀螺峰值和加速度均值。

    stationary 同时看陀螺和加速度：陀螺几乎不动，加速度模长接近重力。
    不把加速度积成位置。
    """
    result = {
        "gyro_n": 0,
        "accel_n": 0,
        "gyro_max_rad_s": 0.0,
        "accel_mean": None,
        "accel_mean_norm": 0.0,
        "stationary": False,
    }
    try:
        t0 = float(t0)
        t1 = float(t1)
    except (TypeError, ValueError):
        return result
    if not np.isfinite(t0) or not np.isfinite(t1) or t1 <= t0:
        return result

    gyros = []
    accels = []
    for sample in samples or []:
        if not isinstance(sample, dict):
            continue
        kind = str(sample.get("kind", "")).lower()
        if kind not in ("accel", "gyro"):
            continue
        ts = _sample_time_sec(sample)
        vec = _sample_vector(sample)
        if ts is None or vec is None or not np.isfinite(ts) or not np.all(np.isfinite(vec)):
            continue
        if not (t0 < ts <= t1):
            continue
        if kind == "gyro":
            gyros.append(vec)
        else:
            accels.append(vec)

    result["gyro_n"] = len(gyros)
    result["accel_n"] = len(accels)
    if gyros:
        result["gyro_max_rad_s"] = float(max(np.linalg.norm(v) for v in gyros))
    if accels:
        mean = np.mean(np.stack(accels, axis=0), axis=0)
        result["accel_mean"] = mean
        result["accel_mean_norm"] = float(np.linalg.norm(mean))
        result["stationary"] = bool(
            len(gyros) >= 2
            and result["gyro_max_rad_s"] <= 0.15
            and abs(result["accel_mean_norm"] - 9.81) <= 1.5
        )
    return result


def rotation_aligning(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """返回把单位向量 src 转到 dst 的旋转，以及转角（弧度）。"""
    a = np.asarray(src, dtype=np.float64).reshape(3)
    b = np.asarray(dst, dtype=np.float64).reshape(3)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return np.eye(3, dtype=np.float64), 0.0
    a = a / na
    b = b / nb
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    angle = float(np.arctan2(s, c))
    if s < 1e-8:
        if c > 0.0:
            return np.eye(3, dtype=np.float64), 0.0
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, helper)
        axis = axis / np.linalg.norm(axis)
        return _orthonormal(_so3_exp(axis * np.pi)), float(np.pi)
    return _orthonormal(_so3_exp(axis / s * angle)), angle
