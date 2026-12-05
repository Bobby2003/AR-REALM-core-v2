"""只显示完全未处理的原始点云（RAW）。

- 不做任何滤波/模板/低通/平滑：只用 depth>0 的像素反投影成点云；
- 深度伪彩（近红远蓝），固定视角保证始终可见；
- 关窗口退出。
"""
from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ALL"))

import open3d as o3d  # noqa: E402


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？先关闭实时窗口/OrbbecViewer）")
        return 1
    cal = sc.get_calibration()
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    W, H = 640, 400
    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    combined = o3d.geometry.PointCloud()
    vis = o3d.visualization.Visualizer()
    vis.create_window("RAW point cloud (no processing)", width=1280, height=720)
    opt = vis.get_render_option()
    try:
        opt.background_color = np.array([0.10, 0.10, 0.12])
        opt.point_size = 2.5
    except Exception:
        pass

    hwnd = None
    n = 0
    added = False
    t0 = time.perf_counter()
    try:
        while True:
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            d = pkt["depth"].astype(np.float32)
            sel = d > 0
            if not sel.any():
                continue
            z = d[sel] / 1000.0
            x = (uu[sel] - cx) * z / fx
            y = -(vv[sel] - cy) * z / fy
            pts = np.stack([x, y, z], axis=-1)
            t = np.clip(z / 6.0, 0.0, 1.0)
            col = np.zeros_like(pts)
            col[:, 0] = 1.0 - t
            col[:, 2] = t

            combined.points = o3d.utility.Vector3dVector(pts)
            combined.colors = o3d.utility.Vector3dVector(col)
            if not added:
                # 只在首帧添加并设置一次视角，之后用户可以自由旋转/缩放
                vis.add_geometry(combined, reset_bounding_box=True)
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
                vis.update_geometry(combined)

            n += 1
            if n % 10 == 0:
                fps = n / max(time.perf_counter() - t0, 1e-9)
                title = f"RAW point cloud (no processing) | {len(pts)} pts | {fps:.1f} fps"
                try:
                    if hwnd is None:
                        hwnd = ctypes.windll.user32.FindWindowW(None, "RAW point cloud (no processing)")
                    if hwnd:
                        ctypes.windll.user32.SetWindowTextW(hwnd, title)
                except Exception:
                    pass
                print(f"[raw] {title}", flush=True)
            if not vis.poll_events():
                break
            vis.update_renderer()
    finally:
        try:
            vis.destroy_window()
        except Exception:
            pass
        try:
            sc.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
