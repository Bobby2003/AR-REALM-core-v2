"""织布网格 —— 实时预览（单帧，不拼接；含四边形面片 + 平面区域合并）。

模式：
- 每帧：深度图 -> 行/列连边 -> 单帧 quad 面片 -> 三角化实时显示（深度伪彩）；
- 平面区域合并属离线/实验功能（run_planar_merge.bat），暂不接入实时。

用法：python tree\\Pointcloud2Mesh\\preview_frame_mesh.py
关窗口退出。
"""
from __future__ import annotations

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

from depthmesh_pipeline import backproject_full, build_frame_mesh  # noqa: E402
from ball_press import ball_press_depth, ball_press_plane, edge_sharpen  # noqa: E402


def _clean(depth: np.ndarray, trunc_mm: float) -> np.ndarray:
    d = depth.astype(np.float32)
    d[(d < 170) | (d > trunc_mm)] = 0.0
    try:
        import cv2
        dx = np.abs(np.diff(d, axis=1, append=0))
        dy = np.abs(np.diff(d, axis=0, append=0))
        bad = ((dx > 100.0) | (dy > 100.0)).astype(np.uint8)
        bad = cv2.dilate(bad, np.ones((3, 3), np.uint8))
        d[bad > 0] = 0.0
    except Exception:
        pass
    return d


def _depth_colors(pts: np.ndarray) -> np.ndarray:
    z = pts[:, 2]
    t = np.clip(z / 6.0, 0.0, 1.0)
    cols = np.zeros_like(pts)
    cols[:, 0] = 1.0 - t
    cols[:, 2] = t
    return cols


def _quads_to_tris(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]], axis=0)


def _update_mesh(vis, mesh, added, verts_pts, tris, colors=None):
    import open3d as o3d
    mesh.vertices = o3d.utility.Vector3dVector(verts_pts.astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(tris.astype(np.int32))
    if colors is not None and len(colors) == len(verts_pts):
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0))
    else:
        mesh.vertex_colors = o3d.utility.Vector3dVector(_depth_colors(verts_pts))
    try:
        mesh.compute_vertex_normals()
    except Exception:
        pass
    if not added:
        vis.add_geometry(mesh, reset_bounding_box=True)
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
        vis.update_geometry(mesh)
    return added


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Depth-mesh quad preview")
    ap.add_argument("--gray", action="store_true", help="纯灰显示（不用相机颜色，避免颜色噪点）")
    ap.add_argument("--ball-mm", type=float, default=20.0, help="球压平半径 mm（0=关闭）")
    ap.add_argument("--max-delta-mm", type=float, default=4.0, help="压平幅度上限 mm")
    ap.add_argument("--strength", type=float, default=0.5, help="压平强度 0-1")
    ap.add_argument("--color-edge", type=float, default=8.0, help="彩色边缘保护阈值（0=关）")
    ap.add_argument("--sharpen", type=float, default=1.0, help="棱线/转角锐化强度（0=关）")
    ap.add_argument("--sharpen-max-mm", type=float, default=5.0, help="锐化最大位移 mm")
    args = ap.parse_args()
    use_color = not args.gray
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    import open3d as o3d

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？先关闭实时窗口/OrbbecViewer）")
        return 1
    cal = sc.get_calibration()
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    trunc_mm = 20000.0

    vis = o3d.visualization.Visualizer()
    vis.create_window("Depth-mesh preview (quad)",
                      width=1280, height=720)
    opt = vis.get_render_option()
    try:
        opt.background_color = np.array([0.10, 0.10, 0.12])
        opt.mesh_show_back_face = True
        opt.mesh_show_wireframe = False  # 关闭线框，避免密网格线造成色斑视觉
    except Exception:
        pass
    mesh = o3d.geometry.TriangleMesh()
    added = False
    n = 0
    t0 = time.perf_counter()
    last_print = 0.0
    hwnd = None
    title_text = "Depth-mesh preview (quad)"
    try:
        while True:
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            depth = _clean(pkt["depth"], trunc_mm)
            if args.ball_mm > 0:
                depth = ball_press_plane(depth, args.ball_mm, fx,
                                         max_delta_mm=args.max_delta_mm,
                                         strength=args.strength,
                                         color=pkt.get("color_rgb"),
                                         color_edge_thresh=args.color_edge)
            if args.sharpen > 0:
                depth = edge_sharpen(depth, args.sharpen, args.sharpen_max_mm)
            pts_cam = backproject_full(depth, fx, fy, cx, cy)
            color = pkt.get("color_rgb")
            verts, quads, colors, q_uv = build_frame_mesh(depth, pts_cam, np.eye(4),
                                                          depth_diff_mm=35.0, stride=2,
                                                          color=color)
            n += 1
            if verts is None or quads is None or len(quads) == 0:
                continue
            q = np.asarray(quads, dtype=np.int32)
            # 单帧 quad 实时显示（三角化）；平面合并属离线/实验，暂不接入实时
            added = _update_mesh(vis, mesh, added, verts, _quads_to_tris(q),
                                colors=(colors if use_color else None))
            ball_txt = (f" ball={args.ball_mm:.0f}mm" if args.ball_mm > 0 else "") + \
                       (f" sharp={args.sharpen:.1f}" if args.sharpen > 0 else "")
            title_text = (f"Depth-mesh preview (quad {'gray' if not use_color else 'RGB'})"
                          f"{ball_txt} | quads={len(q)}")
            now = time.perf_counter()
            if now - last_print >= 0.5:
                last_print = now
                fps = n / max(now - t0, 1e-9)
                title = f"{title_text} | {fps:.1f} fps"
                try:
                    if hwnd is None:
                        hwnd = ctypes.windll.user32.FindWindowW(
                            None, "Depth-mesh preview (quad)")
                    if hwnd:
                        ctypes.windll.user32.SetWindowTextW(hwnd, title)
                except Exception:
                    pass
                print(f"[preview] {title}", flush=True)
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
