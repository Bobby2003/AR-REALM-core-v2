"""IMU 轴标定：求解 IMU 设备系 -> 相机系的固定旋转 R_dc。

原理：
- 运动时 gyro(设备系) 应与从 VO 位姿差分得到的相机系角速度一致：ω_cam ≈ R_dc @ gyro_dev
  -> 用正交 Procrustes（SVD）最小二乘求 R_dc
- 静止时 acc(设备系) 应指向相机系重力 (0, g, 0)（相机系 Y 下）-> 用于验证/优化 roll/pitch

用法：python imu_calib.py [--seconds 18]
按提示做动作：静止 3s -> 抬头 2s -> 低头 2s -> 左转 3s -> 右转 3s -> 回正
输出：output/imu_calib.json（R_dc 4x4 + 残差）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh"), str(ROOT / "tree" / "Oasis" / "csrc")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def log_so3(R: np.ndarray) -> np.ndarray:
    c = (np.trace(R) - 1.0) / 2.0
    c = float(np.clip(c, -1.0, 1.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (th / (2.0 * math.sin(th)))


def procrustes(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """求 R 最小化 sum ||R a_i - b_i||^2（A/B 是列向量列表 N x 3）。"""
    H = A.T @ B
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=18.0)
    args = ap.parse_args()

    import cv2
    import open3d as o3d
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from Pointcloud2mesh.common.types import RGBDFrame
    from Pointcloud2mesh.config import CameraIntrinsics, PipelineConfig
    from Pointcloud2mesh.pipeline_api import build_tracker

    out_dir = ROOT / "tree" / "CameraTest" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[calib] 相机初始化失败（关掉 OrbbecViewer）", flush=True)
        return 1
    cal = sc.get_calibration()
    W, H = 640, 400
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    cfg = PipelineConfig()
    cfg.input_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.mapping_camera = CameraIntrinsics(W, H, fx, fy, cx, cy)
    cfg.tracking_camera = CameraIntrinsics(W // 4, H // 4, fx / 4, fy / 4, cx / 4, cy / 4)
    cfg.tracking.tracking_backend = "cpu_rgbd"
    cfg.tracking.frame_to_model_enable = False
    cfg.render.enabled = False
    cfg.logging.enable_console = False
    tracker = build_tracker(cfg)
    tracker.loop_closure = None
    tracker.preprocessor.depth_edge_filter_enable = False

    def get_imu(pkt):
        ax = ay = az = gx = gy = gz = 0.0
        imu = pkt.get("imu_samples") or []
        try:
            accs = [x for x in imu if str(x.get("kind", "")) == "accel"]
            gyrs = [x for x in imu if str(x.get("kind", "")) == "gyro"]
            if accs:
                ax, ay, az = [float(v) for v in accs[-1]["xyz"]]
            if gyrs:
                gx, gy, gz = [float(v) for v in gyrs[-1]["xyz"]]
        except Exception:
            pass
        return np.array([ax, ay, az]), np.array([gx, gy, gz])

    print("[calib] 开始标定：请按提示动作", flush=True)
    t0 = time.perf_counter()
    last_t = None
    last_R = None
    samples = []  # (t, R_c2w, acc, gyro)
    n = 0
    cues = [(0, 3, "静止 (still)"), (3, 5, "抬头 (look up)"), (5, 7, "低头 (look down)"),
            (7, 10, "左转 (turn left)"), (10, 13, "右转 (turn right)"), (13, 18, "回正 (center)")]
    shown = set()
    while time.perf_counter() - t0 < args.seconds:
        el = time.perf_counter() - t0
        for (s0, s1, msg) in cues:
            if s0 <= el < s1 and msg not in shown:
                shown.add(msg)
                print(f"  [{el:4.1f}s] {msg}", flush=True)
        pkt = sc.get_rgb_and_depth()
        if pkt is None:
            continue
        depth = np.asarray(pkt["depth"]).astype(np.uint16)
        color = np.asarray(pkt.get("color_rgb"))
        frame = RGBDFrame(frame_id=int(pkt["frame_id"]), device_timestamp=0.0, host_timestamp=None,
                          color=color, depth=depth, mask=(depth > 0).astype(np.uint8), extras={"imu_samples": pkt.get("imu_samples") or []})
        try:
            tracking = tracker.track(frame)
        except Exception:
            continue
        if getattr(tracking, "mode", "ok") == "lost":
            continue
        T_w2c = np.asarray(tracking.T_wc, dtype=np.float64)
        R_c2w = T_w2c[:3, :3].T
        acc, gyro = get_imu(pkt)
        now = time.perf_counter()
        samples.append((now - t0, R_c2w.copy(), acc.copy(), gyro.copy()))
        n += 1
        time.sleep(0.01)
    try:
        sc.close()
    except Exception:
        pass
    print(f"[calib] 采集 {n} 帧", flush=True)
    if len(samples) < 30:
        print("[calib] 样本不足", flush=True)
        return 1
    # ---- 角速度对齐（Procrustes）：ω_cam ≈ R_dc @ gyro_dev ----
    A, B = [], []
    for i in range(len(samples) - 1):
        t0_, R0, a0, g0 = samples[i]
        t1_, R1, a1, g1 = samples[i + 1]
        dt = max(t1_ - t0_, 1e-3)
        if dt > 0.2 or dt < 1e-3:
            continue
        w_cam = log_so3(R0.T @ R1) / dt
        g_avg = 0.5 * (g0 + g1)
        # 只用较大的角速度样本（噪声小）
        if np.linalg.norm(g_avg) > 0.15 and np.linalg.norm(w_cam) > 0.1:
            A.append(g_avg)
            B.append(w_cam)
    if len(A) < 10:
        print(f"[calib] 运动样本不足（{len(A)}），请多转/仰头", flush=True)
        return 1
    A = np.array(A)
    B = np.array(B)
    R_dc = procrustes(A, B)
    # ---- 重力验证（静止段）----
    still = [s for s in samples if s[0] < 3.0]
    acc_still = np.mean([s[2] for s in still], axis=0) if still else np.zeros(3)
    acc_n = float(np.linalg.norm(acc_still))
    g_dev = acc_still / max(acc_n, 1e-6)
    g_cam_pred = R_dc @ g_dev  # 预测相机系重力方向
    # 相机系重力 = (0, +1, 0)（世界/相机初始系 Y 下）
    ang_err = math.degrees(math.acos(float(np.clip(float(np.dot(g_cam_pred, np.array([0.0, 1.0, 0.0]))), -1, 1))))
    print(f"[calib] R_dc = {np.round(R_dc, 4).tolist()}", flush=True)
    print(f"[calib] 静止重力方向（设备系）={np.round(g_dev, 3).tolist()}", flush=True)
    print(f"[calib] 预测相机系重力={np.round(g_cam_pred, 3).tolist()}（期望 ≈ (0,1,0)）", flush=True)
    print(f"[calib] 重力对齐误差 = {ang_err:.1f}°", flush=True)
    # 解析 R_dc 到欧拉角（判断轴交换/翻转）
    def euler(R):
        return (math.degrees(math.atan2(R[1, 0], R[0, 0])),
                math.degrees(math.atan2(-R[2, 0], math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))),
                math.degrees(math.atan2(R[2, 1], R[2, 2])))
    yaw_dc, pitch_dc, roll_dc = euler(R_dc)
    print(f"[calib] R_dc 欧拉角: yaw={yaw_dc:.1f} pitch={pitch_dc:.1f} roll={roll_dc:.1f}", flush=True)
    out = dict(R_dc=R_dc.tolist(), gravity_angle_err_deg=ang_err,
               g_dev=g_dev.tolist(), samples=len(samples), motion_samples=len(A),
               euler_deg=dict(yaw=yaw_dc, pitch=pitch_dc, roll=roll_dc))
    (out_dir / "imu_calib.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[calib] 保存: {out_dir / 'imu_calib.json'}", flush=True)
    sys.stdout.flush()
    os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
