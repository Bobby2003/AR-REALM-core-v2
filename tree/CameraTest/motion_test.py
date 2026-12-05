"""VO vs IMU 虚拟相机对比：3D 空间里两个立方体分别模拟 VO 相机和 IMU 相机。

- 蓝立方体 = VO 相机：按 VO 位姿（平移+旋转）移动，带坐标轴（红X/绿Y/蓝Z）
- 橙立方体 = IMU 相机：按 IMU 姿态（陀螺积分 + 重力校正）旋转，带坐标轴
- 两者并排放在同一虚拟空间，转头/移动时对比两者转向是否一致（看误差）
- 控制台打印：VO/IMU 的 yaw/pitch/roll、旋转误差角、VO 平移、IMU 加速度

同时保存 3D 截图到 tree/CameraTest/output/virtual_cameras.jpg，便于验证。

用法：python motion_test.py [--seconds 20]
"""
from __future__ import annotations

import argparse
import csv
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


def so3_exp(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def rot_to_euler_deg(R: np.ndarray):
    """R (3x3) -> (yaw, pitch, roll) 度（约约定：R = Rz(yaw)Ry(pitch)Rx(roll)）。"""
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    R = Ra.T @ Rb
    c = (np.trace(R) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


def make_box(size, color):
    import open3d as o3d
    m = o3d.geometry.TriangleMesh.create_box(size, size, size)
    m.compute_vertex_normals()
    m.paint_uniform_color(color)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--imu-flip-x", type=int, default=0, help="翻转 IMU 陀螺 X 轴（官方约定不需要；默认 0）")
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
        print("[test] 相机初始化失败（关掉 OrbbecViewer）", flush=True)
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
    try:
        import oasis_fast
        import numpy as _np
        from Pointcloud2mesh.tracking.tracker import Tracker as _TrackerCls

        def _fast_make_depth_pcd(self, rgbd, frame_id=None):
            depth = _np.asarray(rgbd.depth)
            K = self.preprocessor.get_intrinsic()
            k = _np.asarray(K.intrinsic_matrix)
            fxx, fyy = float(k[0][0]), float(k[1][1])
            cxx, cyy = float(k[0][2]), float(k[1][2])
            dmax = float(_np.max(depth)) if depth.size else 0.0
            scale = 1000.0 if dmax > 20.0 else 1.0
            trunc = float(self.preprocessor.depth_trunc)
            pts, nrm = oasis_fast.depth_to_points(
                _np.ascontiguousarray(depth, dtype=_np.float32), fxx, fyy, cxx, cyy,
                scale, trunc, 2, True)
            if len(pts) == 0:
                return None, {"reason": "cpp_empty"}
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts.astype(_np.float64))
            pcd.normals = o3d.utility.Vector3dVector(nrm.astype(_np.float64))
            return pcd, {"reason": "ok_cpp"}

        _TrackerCls._make_depth_pcd = _fast_make_depth_pcd
        print("[test] C++ 加速已启用", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[test] C++ 加速不可用: {exc!r}", flush=True)

    # 官方约定：IMU 坐标系 = 相机坐标系（X右/Y下/Z前）-> R_dc = I，不需要标定
    R_dc = np.eye(3)
    print("[test] IMU 使用官方约定（IMU系=相机系，R_dc=I）", flush=True)

    # ===== 虚拟空间：两个立方体（蓝=VO 相机，橙=IMU 相机） =====
    vis = o3d.visualization.Visualizer()
    vis.create_window("Virtual cameras: BLUE=VO (pose)  ORANGE=IMU (gyro+gravity)",
                      width=1280, height=800, left=0, top=0)
    opt = vis.get_render_option()
    opt.background_color = np.array([0.06, 0.06, 0.09])
    # 地面网格
    gpts, glines = [], []
    for i in range(-6, 7):
        x = i * 0.5
        glines.append([len(gpts), len(gpts) + 1]); gpts += [[x, 0, -3], [x, 0, 3]]
        glines.append([len(gpts), len(gpts) + 1]); gpts += [[-3, 0, x], [3, 0, x]]
    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(np.array(gpts, np.float64))
    grid.lines = o3d.utility.Vector2iVector(np.array(glines, np.int32))
    grid.colors = o3d.utility.Vector3dVector(np.tile([0.22, 0.22, 0.28], (len(glines), 1)))
    vis.add_geometry(grid)
    # 立方体 + 坐标轴
    SIZE = 0.45
    vo_box = make_box(SIZE, [0.30, 0.55, 1.00])
    imu_box = make_box(SIZE, [1.00, 0.55, 0.20])
    vo_axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.65)
    imu_axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.65)
    acc_arrow = o3d.geometry.LineSet()
    acc_arrow.points = o3d.utility.Vector3dVector(np.zeros((2, 3)))
    acc_arrow.lines = o3d.utility.Vector2iVector([[0, 1]])
    acc_arrow.colors = o3d.utility.Vector3dVector([[1.0, 0.9, 0.1]])
    fwd_arrow = o3d.geometry.LineSet()
    fwd_arrow.points = o3d.utility.Vector3dVector(np.zeros((2, 3)))
    fwd_arrow.lines = o3d.utility.Vector2iVector([[0, 1]])
    fwd_arrow.colors = o3d.utility.Vector3dVector([[1.0, 0.35, 0.35]])
    grav_arrow = o3d.geometry.LineSet()
    grav_arrow.points = o3d.utility.Vector3dVector(np.zeros((2, 3)))
    grav_arrow.lines = o3d.utility.Vector2iVector([[0, 1]])
    grav_arrow.colors = o3d.utility.Vector3dVector([[0.9, 0.15, 0.15]])

    vis.add_geometry(vo_box, reset_bounding_box=False)
    vis.add_geometry(vo_axes, reset_bounding_box=False)
    vis.add_geometry(imu_box, reset_bounding_box=False)
    vis.add_geometry(imu_axes, reset_bounding_box=False)
    vis.add_geometry(acc_arrow, reset_bounding_box=False)
    vis.add_geometry(fwd_arrow, reset_bounding_box=False)
    vis.add_geometry(grav_arrow, reset_bounding_box=False)
    base_vo_v = np.asarray(vo_box.vertices).copy() - SIZE / 2
    base_imu_v = np.asarray(imu_box.vertices).copy() - SIZE / 2
    base_vo_ax = np.asarray(vo_axes.vertices).copy()
    base_imu_ax = np.asarray(imu_axes.vertices).copy()
    base_vo_t = np.asarray(vo_axes.triangles).copy()
    base_imu_t = np.asarray(imu_axes.triangles).copy()
    # 视角
    try:
        vc = vis.get_view_control()
        vc.set_lookat([0.0, 0.4, 0.0])
        vc.set_front([0.5, 0.45, -1.0])
        vc.set_up([0.0, 1.0, 0.0])
        vc.set_zoom(0.55)
    except Exception:
        pass
    D = np.diag([1.0, -1.0, -1.0])  # 世界(Y下) -> 显示(Y上)

    # IMU 姿态（陀螺积分 + 重力校正），初始与 VO 对齐（IMU 无绝对 yaw）
    R_imu = np.eye(3)
    R_align = None
    prev_t = time.perf_counter()
    g_meas = None
    print("[test] 虚拟相机对比启动（蓝=VO 橙=IMU）——移动/转动相机看两者是否同步", flush=True)

    rows = []
    n = 0
    t0 = time.perf_counter()
    last_print = 0.0
    prev_pos = None
    vo_fail = 0
    cooldown = 0
    last_vo_R = np.eye(3)
    try:
        while True:
            if args.seconds > 0 and time.perf_counter() - t0 >= args.seconds:
                break
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            color = np.asarray(pkt.get("color_rgb"))
            depth = np.asarray(pkt["depth"])
            imu = pkt.get("imu_samples") or []
            frame = RGBDFrame(frame_id=int(pkt["frame_id"]),
                              device_timestamp=float(pkt["timestamp"]) / 1e6,
                              host_timestamp=None, color=color,
                              depth=depth.astype(np.uint16),
                              mask=(depth > 0).astype(np.uint8), extras={"imu_samples": pkt.get("imu_samples") or []})
            try:
                tracking = tracker.track(frame)
            except Exception:
                vo_fail += 1
                cooldown += 1
                if cooldown >= 10:
                    try:
                        tracker.reset()
                        print("[test] VO 丢失 -> tracker.reset() 重新初始化", flush=True)
                    except Exception:
                        pass
                    cooldown = 0
                    prev_pos = None
                continue
            if getattr(tracking, "mode", "ok") == "lost":
                cooldown += 1
                if cooldown >= 10:
                    try:
                        tracker.reset()
                        print("[test] VO 丢失 -> tracker.reset() 重新初始化", flush=True)
                    except Exception:
                        pass
                    cooldown = 0
                    prev_pos = None
                continue
            cooldown = 0
            n += 1
            now = time.perf_counter()
            dt = max(1e-3, min(now - prev_t, 0.2))
            prev_t = now
            T_w2c = np.asarray(tracking.T_wc, dtype=np.float64)
            R_c2w = T_w2c[:3, :3].T
            C = -R_c2w.T @ T_w2c[:3, 3]  # 相机世界位置

            # ===== IMU 独立姿态：互补滤波（陀螺积分 + 重力校正，不跟随 VO）=====
            ax = ay = az = gx = gy = gz = 0.0
            if imu:
                try:
                    accs = [x for x in imu if str(x.get("kind", "")) == "accel"]
                    gyrs = [x for x in imu if str(x.get("kind", "")) == "gyro"]
                    if accs:
                        ax, ay, az = [float(v) for v in accs[-1]["xyz"]]
                    if gyrs:
                        gx, gy, gz = [float(v) for v in gyrs[-1]["xyz"]]
                except Exception:
                    pass
            # 设备系 -> 相机系（标定旋转）
            acc_c = R_dc @ np.array([ax, ay, az], dtype=np.float64)
            gyro_c = R_dc @ np.array([gx, gy, gz], dtype=np.float64)
            acc_n = float(np.linalg.norm(acc_c))
            g_world = np.array([0.0, 1.0, 0.0])  # 世界重力方向（世界 Y 下）
            # (a) 重力低增益校正：设备系重力测量 = -acc/|acc|；预测 = R^T g_world
            if 5.0 < acc_n < 15.0:
                g_meas = -acc_c / acc_n
                g_pred = R_imu.T @ g_world
                err = np.cross(g_meas, g_pred)
                if float(np.linalg.norm(err)) > 1e-9:
                    R_imu = R_imu @ so3_exp(err * 2.0 * dt)
            # (b) 陀螺积分（相机系，已标定）
            gx_used = -gyro_c[0] if args.imu_flip_x else gyro_c[0]
            w_dev = np.array([gx_used, gyro_c[1], gyro_c[2]], dtype=np.float64)
            if float(np.linalg.norm(w_dev)) > 1e-6:
                R_imu = R_imu @ so3_exp(w_dev * dt)
            # 初始 yaw 对齐（第一帧一次性，之后 IMU 独立演化）
            if R_align is None:
                R_align = R_c2w @ R_imu.T
            R_imu_aligned = R_align @ R_imu
            last_vo_R = R_c2w
            # VO 旋转显示（世界->显示）
            R_vo_disp = D @ R_c2w @ D
            R_imu_disp = D @ R_imu_aligned @ D
            # 位置（VO 平移缩放，限幅；IMU 与 VO 并排）
            p_vo = np.clip(D @ C, -1.5, 1.5) * 0.5 + np.array([-0.6, 0.0, 0.0])
            p_imu = p_vo + np.array([1.6, 0.0, 0.0])
            vo_box.vertices = o3d.utility.Vector3dVector(base_vo_v @ R_vo_disp.T + p_vo)
            vo_axes.vertices = o3d.utility.Vector3dVector(base_vo_ax @ R_vo_disp.T + p_vo)
            imu_box.vertices = o3d.utility.Vector3dVector(base_imu_v @ R_imu_disp.T + p_imu)
            imu_axes.vertices = o3d.utility.Vector3dVector(base_imu_ax @ R_imu_disp.T + p_imu)
            # IMU 箭头：橙色块上 黄色=加速度(世界系, 用 VO 旋转转) 红色=重力(世界-Y)
            acc_world = D @ (R_c2w @ np.array([ax, ay, az], dtype=np.float64))
            an = float(np.linalg.norm(acc_world))
            base_acc = p_imu
            if an > 0.5:
                acc_arrow.points = o3d.utility.Vector3dVector(
                    np.vstack([base_acc, base_acc + acc_world / an * min(0.9, an * 0.05)]))
            else:
                acc_arrow.points = o3d.utility.Vector3dVector(np.vstack([base_acc, base_acc]))
            grav_arrow.points = o3d.utility.Vector3dVector(np.vstack([base_acc, base_acc + np.array([0, -0.9, 0])]))
            # 相机镜头前向箭头（红）：抬头 -> 世界系指向"上"（显示系 +Y）
            cam_fwd_w = R_c2w @ np.array([0.0, 0.0, 1.0])
            cam_fwd_d = D @ cam_fwd_w
            fwd_origin = p_vo
            fwd_arrow.points = o3d.utility.Vector3dVector(
                np.vstack([fwd_origin, fwd_origin + cam_fwd_d * 0.9]))
            vis.update_geometry(fwd_arrow)
            vis.update_geometry(acc_arrow)
            vis.update_geometry(grav_arrow)
            vis.update_geometry(vo_box)
            vis.update_geometry(vo_axes)
            vis.update_geometry(imu_box)
            vis.update_geometry(imu_axes)
            vis.poll_events()
            vis.update_renderer()
            # 误差
            rot_err = rot_angle_deg(R_c2w, R_imu_aligned) if R_align is not None else 0.0
            # 相机下轴（世界）vs 世界重力（-Y）夹角：静止时应接近 0（验证 VO 方向正确性）
            cam_down = R_c2w @ np.array([0.0, 1.0, 0.0])
            grav_w = np.array([0.0, 1.0, 0.0])
            tilt_deg = math.degrees(math.acos(float(np.clip(np.dot(cam_down, grav_w), -1, 1))))
            yaw_vo, pitch_vo, roll_vo = rot_to_euler_deg(R_c2w)
            yaw_imu, pitch_imu, roll_imu = rot_to_euler_deg(R_imu_aligned)
            d_cam = np.zeros(3)
            if prev_pos is not None:
                d_cam = R_c2w.T @ (C - prev_pos)
            prev_pos = C
            rows.append([n, round(now - t0, 3), *[round(float(v), 5) for v in C],
                         round(float(rot_err), 3), round(yaw_vo, 2), round(pitch_vo, 2), round(roll_vo, 2),
                         round(yaw_imu, 2), round(pitch_imu, 2), round(roll_imu, 2),
                         ax, ay, az, gx, gy, gz])
            if n % 60 == 0:
                try:
                    img3 = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
                    cv2.imencode(".jpg", cv2.cvtColor(img3, cv2.COLOR_RGB2BGR))[1].tofile(
                        str(out_dir / "virtual_cameras.jpg"))
                except Exception:
                    pass
            if now - last_print >= 0.5:
                last_print = now
                print(f"  VO: pos=({C[0]:+.2f},{C[1]:+.2f},{C[2]:+.2f}) "
                      f"yaw={yaw_vo:+.1f} pitch={pitch_vo:+.1f} roll={roll_vo:+.1f} | "
                      f"IMU: yaw={yaw_imu:+.1f} pitch={pitch_imu:+.1f} roll={roll_imu:+.1f} "
                      f"acc=({ax:+.1f},{ay:+.1f},{az:+.1f}) | tilt(down vs gravity)={tilt_deg:.1f}deg",
                      flush=True)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"[test] 异常: {exc!r}", flush=True)
        traceback.print_exc()
    finally:
        try:
            vis.destroy_window()
        except Exception:
            pass
        try:
            sc.close()
        except Exception:
            pass
        try:
            with open(out_dir / "motion_test.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow(["frame", "t_s", "Cx", "Cy", "Cz", "rot_err_deg",
                             "vo_yaw", "vo_pitch", "vo_roll", "imu_yaw", "imu_pitch", "imu_roll",
                             "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"])
                wr.writerows(rows)
            print(f"[test] CSV: {out_dir / 'motion_test.csv'}（{len(rows)} 行）", flush=True)
        except Exception:
            pass
        print(f"[test] 结束：{n} 帧，VO 失败 {vo_fail}", flush=True)
        sys.stdout.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
