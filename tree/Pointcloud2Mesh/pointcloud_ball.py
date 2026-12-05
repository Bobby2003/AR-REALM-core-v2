"""点云预览 + 球压平（在点云上验证"球压平"效果）。

流程：相机 -> PointcloudProcessor（模板/去飞点，fast 参数）-> 球压平（球结构元闭运算）
      -> 反投影点云（深度伪彩）-> 实时显示。

球压平：半径 r 的球滚过表面，把宽度小于球径的小凸起压平；大物体保留。

用法：
  python pointcloud_ball.py --ball-mm 40
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealtimePointcloud")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ball-mm", type=float, default=20.0, help="球半径 mm（0=关闭）")
    ap.add_argument("--max-delta-mm", type=float, default=4.0,
                    help="压平幅度上限 mm（只压小于它的起伏，保留褶皱/物体）")
    ap.add_argument("--strength", type=float, default=0.5, help="压平强度 0-1")
    ap.add_argument("--gf-radius", type=int, default=1, help="引导滤波半径（越小越保边）")
    ap.add_argument("--no-protect-edge", dest="protect_edge", action="store_false",
                    default=True, help="关闭边缘保护")
    ap.add_argument("--color-edge", type=float, default=8.0,
                    help="彩色边缘阈值（0=不用彩色保护）")
    ap.add_argument("--rgb", action="store_true", help="显示相机真实颜色")
    ap.add_argument("--sharpen", type=float, default=1.0,
                    help="转角/棱线锐化强度（0=关，越大棱角越尖）")
    ap.add_argument("--sharpen-max-mm", type=float, default=5.0,
                    help="锐化最大位移 mm（防飞点）")
    ap.add_argument("--mode", choices=["plane", "eye"], default="plane",
                    help="plane=只压平面区域（沿法线等效，保留物体）；eye=沿视线全压")
    args = ap.parse_args()

    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from pointcloud import PointcloudProcessor
    from ball_press import ball_press_depth, ball_press_plane, edge_sharpen
    import open3d as o3d

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？）")
        return 1
    cal = sc.get_calibration()
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    W, H = 640, 400
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    class Src:
        def get_calibration(self):
            return cal

    proc = PointcloudProcessor(Src(), template_path="auto", dynamic_template=False,
                               lowpass_sigma=0.0, process_scale=1.0, use_kalman=False,
                               use_median_residual=False, refly_after_fill=False,
                               max_hole_px=0, gf_radius=max(1, args.gf_radius))

    vis = o3d.visualization.Visualizer()
    vis.create_window("Point cloud + BALL PRESS", width=1280, height=720)
    opt = vis.get_render_option()
    try:
        opt.background_color = np.array([0.10, 0.10, 0.12])
        opt.point_size = 2.5
    except Exception:
        pass
    pc = o3d.geometry.PointCloud()
    added = False
    n = 0
    t0 = time.perf_counter()
    last_print = 0.0
    hwnd = None
    title = "Point cloud + BALL PRESS"
    try:
        while True:
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            d, _m = proc.process_depth(pkt["depth"].astype(np.float32))
            if args.ball_mm > 0:
                if args.mode == "plane":
                    d = ball_press_plane(d, args.ball_mm, fx,
                                         max_delta_mm=args.max_delta_mm,
                                         strength=args.strength,
                                         protect_edge_px=(3 if args.protect_edge else 0),
                                         color=pkt.get("color_rgb"),
                                         color_edge_thresh=args.color_edge)
                if args.sharpen > 0:
                    d = edge_sharpen(d, args.sharpen, args.sharpen_max_mm)
                else:
                    d = ball_press_depth(d, args.ball_mm, fx)
            sel = d > 0
            if not sel.any():
                continue
            z = d[sel] / 1000.0
            x = (uu[sel] - cx) * z / fx
            y = -(vv[sel] - cy) * z / fy
            pts = np.stack([x, y, z], axis=-1)
            if args.rgb and pkt.get("color_rgb") is not None:
                col = pkt["color_rgb"][sel].astype(np.float64) / 255.0
            else:
                t = np.clip(z / 6.0, 0.0, 1.0)
                col = np.zeros_like(pts)
                col[:, 0] = 1.0 - t
                col[:, 2] = t
            pc.points = o3d.utility.Vector3dVector(pts)
            pc.colors = o3d.utility.Vector3dVector(col)
            if not added:
                vis.add_geometry(pc, reset_bounding_box=True)
                try:
                    vc = vis.get_view_control()
                    vc.set_lookat([0.0, 0.0, 2.0])
                    vc.set_front([0.0, 0.0, -1.0])
                    vc.set_up([0.0, -1.0, 0.0])
                    vc.set_zoom(0.35)
                except Exception:
                    pass
                added = True
            else:
                vis.update_geometry(pc)
            n += 1
            now = time.perf_counter()
            if now - last_print >= 0.5:
                last_print = now
                fps = n / max(now - t0, 1e-9)
                title = (f"Point cloud + BALL PRESS r={args.ball_mm:.0f}mm "
                         f"mode={args.mode} | {fps:.1f} fps")
                try:
                    if hwnd is None:
                        hwnd = ctypes.windll.user32.FindWindowW(None, "Point cloud + BALL PRESS")
                    if hwnd:
                        ctypes.windll.user32.SetWindowTextW(hwnd, title)
                except Exception:
                    pass
                print(f"[pcd-ball] {title}", flush=True)
            if not vis.poll_events():
                break
            vis.update_renderer()
    finally:
        try:
            sc.close()
        except Exception:
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
