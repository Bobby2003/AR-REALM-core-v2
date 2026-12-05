"""实时对比：左侧原始点云（完全不做处理） vs 右侧处理后点云（模板+低通+fast）。

实现注意：
- 两片点云先合并成一个 PointCloud 再渲染（避免两个几何体各自 reset 导致另一片出视锥）；
- 每帧 clear_geometries + add_geometry(reset_bounding_box=True) 并设定固定相机视角，
  保证点云始终在视野内（旋转视角会被下一帧重置；这是"实时对比"的取舍）。

用法：python tree\\RealtimePointcloud\\compare_raw_vs_processed.py
关窗口退出。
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
sys.path.insert(0, str(ROOT / "tree" / "RealtimePointcloud"))

import open3d as o3d  # noqa: E402

OFFSET_X = 1.6  # 处理点云右移（相机系 X）


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    from pointcloud import PointcloudProcessor

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？先关闭实时窗口/OrbbecViewer）")
        return 1
    cal = sc.get_calibration()
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    W, H = 640, 400

    class _Src:
        def get_calibration(self):
            return cal

        def close(self):
            pass

    proc = PointcloudProcessor(
        _Src(),
        template_path="auto",
        dynamic_template=True,
        lowpass_sigma=10.0,
        process_scale=1.0,
        use_kalman=False,
        use_median_residual=False,
        refly_after_fill=False,
    )
    print("template:", proc._wave_template is not None, flush=True)

    vv, uu = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    combined = o3d.geometry.PointCloud()

    vis = o3d.visualization.Visualizer()
    vis.create_window("RAW (left) vs PROCESSED (right)", width=1600, height=720)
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
            # ---- RAW：完全不处理（只排除 0 深度）----
            raw_pts = np.zeros((0, 3))
            raw_col = np.zeros((0, 3))
            sel = d > 0
            if sel.any():
                z = d[sel] / 1000.0
                x = (uu[sel] - cx) * z / fx
                y = -(vv[sel] - cy) * z / fy
                raw_pts = np.stack([x, y, z], axis=-1)
                raw_col = np.full_like(raw_pts, 0.55)  # 灰色
            # ---- PROCESSED：完整处理链 ----
            d_p, m_p = proc.process_depth(d)
            pts_p, col_p = proc.depth_to_pointcloud(d_p, m_p)
            if pts_p is None or len(pts_p) == 0:
                continue
            pts_p = pts_p.copy()
            pts_p[:, 0] += OFFSET_X
            all_pts = np.vstack([raw_pts, pts_p]) if len(raw_pts) else pts_p
            all_col = np.vstack([raw_col, col_p]) if len(raw_col) else col_p

            combined.points = o3d.utility.Vector3dVector(all_pts)
            combined.colors = o3d.utility.Vector3dVector(all_col)
            if not added:
                vis.add_geometry(combined, reset_bounding_box=True)
                # 只在首帧设置视角，之后可自由旋转/缩放
                try:
                    vc = vis.get_view_control()
                    vc.set_lookat([OFFSET_X * 0.5, 0.0, 2.0])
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
                title = (f"RAW(left,{len(raw_pts)}) vs PROCESSED(right,{len(pts_p)}) "
                         f"| {fps:.1f} fps")
                try:
                    if hwnd is None:
                        hwnd = ctypes.windll.user32.FindWindowW(None, "RAW (left) vs PROCESSED (right)")
                    if hwnd:
                        ctypes.windll.user32.SetWindowTextW(hwnd, title)
                except Exception:
                    pass
                print(f"[cmp] {title}", flush=True)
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

