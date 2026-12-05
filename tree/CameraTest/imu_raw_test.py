"""纯 IMU 原始数据测试（不涉及 VO）：验证 Orbbec Gemini 336L IMU 轴向/单位/符号。

官方文档：IMU 坐标系 X右/Y下/Z前（与深度相机系一致）；陀螺 rad/s，加速度 m/s²。
实测验证：
- 静止时加速度计读数 = 支撑力反方向（重力反向）-> 若系 Y 下（重力 +Y），则 acc_y ≈ -9.8
- 抬头（绕 X 正/负）：gyro X 变化
- 左转（绕 Y 轴）：gyro Y 变化
- 左滚（绕 Z 轴）：gyro Z 变化

用法：python imu_raw_test.py [--seconds 30] [--no-window]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud"),
           str(ROOT / "tree" / "Pointcloud2Mesh")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def so3_exp(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    import cv2
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    out_dir = ROOT / "tree" / "CameraTest" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv) if args.csv else (out_dir / "imu_raw.csv")

    sc = Gemini336LScanner(width=640, height=400, align="hw", depth_preset="High Accuracy")
    if not sc.init():
        print("[imu] 相机初始化失败（关掉 OrbbecViewer）", flush=True)
        return 1
    # ===== 3D 立方体（IMU 姿态可视化）=====
    import open3d as o3d
    vis = o3d.visualization.Visualizer()
    vis.create_window("IMU cube (follows IMU attitude)", width=1100, height=800, left=0, top=0)
    opt3 = vis.get_render_option()
    opt3.background_color = np.array([0.06, 0.06, 0.09])
    SIZE = 0.5
    box = o3d.geometry.TriangleMesh.create_box(SIZE, SIZE, SIZE)
    box.compute_vertex_normals()
    box.paint_uniform_color([0.25, 0.75, 0.95])
    box_axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.8)
    base_box = np.asarray(box.vertices).copy() - SIZE / 2
    base_ax = np.asarray(box_axes.vertices).copy()
    # 地面网格
    gpts, glines = [], []
    for i in range(-5, 6):
        x = i * 0.5
        glines.append([len(gpts), len(gpts) + 1]); gpts += [[x, 0, -3], [x, 0, 3]]
        glines.append([len(gpts), len(gpts) + 1]); gpts += [[-3, 0, x], [3, 0, x]]
    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(np.array(gpts, np.float64))
    grid.lines = o3d.utility.Vector2iVector(np.array(glines, np.int32))
    grid.colors = o3d.utility.Vector3dVector(np.tile([0.22, 0.22, 0.28], (len(glines), 1)))
    vis.add_geometry(grid)
    vis.add_geometry(box)
    vis.add_geometry(box_axes)
    try:
        vis.reset_view_point(True)
        vc3 = vis.get_view_control()
        vc3.set_lookat([0.0, 0.7, 0.0])
        vc3.set_front([0.45, 0.35, -1.0])
        vc3.set_up([0.0, 1.0, 0.0])
        vc3.set_zoom(3.0)
        vis.poll_events()
        vis.update_renderer()
    except Exception:
        pass
    D = np.diag([1.0, -1.0, -1.0])
    R_imu = np.eye(3)          # 设备->世界（官方约定：设备系=相机系）
    prev_t = time.perf_counter()
    box_pos = np.array([0.0, 0.9, 0.0])
    win = "IMU RAW | acc(m/s2) gyro(rad/s) | ESC quit"
    print("[imu] 纯 IMU 测试启动", flush=True)
    print("[imu] 静止看 acc 哪个轴 ≈ ±9.8（判断重力轴）；然后: 抬头/低头/左转/右转/左滚/右滚 看 gyro 哪个轴变", flush=True)
    rows = []
    t0 = time.perf_counter()
    n = 0
    last_print = 0.0
    try:
        while True:
            if args.seconds > 0 and time.perf_counter() - t0 >= args.seconds:
                break
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            imu = pkt.get("imu_samples") or []
            ax = ay = az = gx = gy = gz = 0.0
            t_acc = t_gyr = 0.0
            if imu:
                try:
                    accs = [x for x in imu if str(x.get("kind", "")) == "accel"]
                    gyrs = [x for x in imu if str(x.get("kind", "")) == "gyro"]
                    if accs:
                        ax, ay, az = [float(v) for v in accs[-1]["xyz"]]
                        t_acc = float(accs[-1].get("t_us", 0)) * 1e-6
                    if gyrs:
                        gx, gy, gz = [float(v) for v in gyrs[-1]["xyz"]]
                        t_gyr = float(gyrs[-1].get("t_us", 0)) * 1e-6
                except Exception:
                    pass
            n += 1
            now_t = time.perf_counter()
            dt = max(1e-3, min(now_t - prev_t, 0.2))
            prev_t = now_t
            # IMU 姿态（互补滤波，官方约定 R_dc=I）
            acc_n = math.sqrt(ax * ax + ay * ay + az * az)
            g_world = np.array([0.0, 1.0, 0.0])
            if 5.0 < acc_n < 15.0:
                g_meas = -np.array([ax, ay, az], dtype=np.float64) / acc_n
                g_pred = R_imu.T @ g_world
                err = np.cross(g_meas, g_pred)
                if float(np.linalg.norm(err)) > 1e-9:
                    R_imu = R_imu @ so3_exp(err * 2.0 * dt)
            w_dev = np.array([gx, gy, gz], dtype=np.float64)
            if float(np.linalg.norm(w_dev)) > 1e-6:
                R_imu = R_imu @ so3_exp(w_dev * dt)
            R_disp = D @ R_imu @ D
            box.vertices = o3d.utility.Vector3dVector(base_box @ R_disp.T + box_pos)
            box_axes.vertices = o3d.utility.Vector3dVector(base_ax @ R_disp.T + box_pos)
            vis.update_geometry(box)
            vis.update_geometry(box_axes)
            vis.poll_events()
            vis.update_renderer()
            if n % 60 == 0:
                try:
                    img3 = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
                    cv2.imencode(".jpg", cv2.cvtColor(img3, cv2.COLOR_RGB2BGR))[1].tofile(
                        str(out_dir / "imu_cube.jpg"))
                except Exception:
                    pass
            now = now_t - t0
            rows.append([n, round(now, 3), ax, ay, az, gx, gy, gz])
            # 静止重力判断（acc 幅值接近 9.8 的轴）
            mag = math.sqrt(ax * ax + ay * ay + az * az)
            grav_axis = "-"
            if abs(mag - 9.81) < 1.5:
                vals = {"X": ax, "Y": ay, "Z": az}
                k = max(vals, key=lambda kk: abs(vals[kk]))
                grav_axis = f"{k}{'+' if vals[k] > 0 else '-'} ({vals[k]:+.2f})"
            if not args.no_window:
                W, H = 640, 300
                canvas = np.full((H, W, 3), 30, np.uint8)
                def bar(v, scale, y, color, label):
                    cx0 = 120
                    ln = int(np.clip(v * scale, -180, 180))
                    cv2.line(canvas, (cx0, y), (cx0 + ln, y), color, 14)
                    cv2.putText(canvas, f"{label} {v:+.2f}", (10, y + 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                bar(ax, 12, 40, (80, 120, 255), "accX")
                bar(ay, 12, 80, (80, 255, 120), "accY")
                bar(az, 12, 120, (255, 160, 80), "accZ")
                bar(gx, 60, 170, (255, 255, 100), "gyrX")
                bar(gy, 60, 210, (100, 255, 255), "gyrY")
                bar(gz, 60, 250, (255, 100, 255), "gyrZ")
                cv2.putText(canvas, f"|a|={mag:.2f} m/s2  gravity axis: {grav_axis}",
                            (10, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
                cv2.imshow(win, canvas)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break
            if now - last_print >= 1.0:
                last_print = now
                print(f"  acc=({ax:+6.2f},{ay:+6.2f},{az:+6.2f}) |a|={mag:5.2f} "
                      f"grav_axis={grav_axis} | gyro=({gx:+6.2f},{gy:+6.2f},{gz:+6.2f})", flush=True)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"[imu] 异常: {exc!r}", flush=True)
        traceback.print_exc()
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        try:
            vis.destroy_window()
        except Exception:
            pass
        try:
            sc.close()
        except Exception:
            pass
        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow(["n", "t_s", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"])
                wr.writerows(rows)
            print(f"[imu] CSV: {csv_path}（{len(rows)} 行）", flush=True)
        except Exception:
            pass
        print(f"[imu] 结束：{n} 帧", flush=True)
        sys.stdout.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
