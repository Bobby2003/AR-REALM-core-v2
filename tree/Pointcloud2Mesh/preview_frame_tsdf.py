"""TSDF 单帧实时预览（不拼接）——与织布预览对比用。

每帧：清洗深度 + 相机颜色 -> 新建一个单帧 TSDF（VBG, voxel 0.02）
      -> Marching Cubes 提取网格 -> 窗口实时显示（带颜色）。
不做多帧累积/拼接，纯"单帧 TSDF 网格"效果展示。

用法：python tree\\Pointcloud2Mesh\\preview_frame_tsdf.py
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

VOXEL = 0.03
TRUNC = 0.06
DEPTH_TRUNC_M = 20.0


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


def main() -> int:
    from Pointcloud2mesh.input.gemini336l_scanner import Gemini336LScanner
    import open3d as o3d

    sc = Gemini336LScanner(width=640, height=400, align="hw")
    if not sc.init():
        print("相机初始化失败（被占用？先关闭实时窗口/OrbbecViewer）")
        return 1
    cal = sc.get_calibration()
    fx, fy, cx, cy = cal["fx"], cal["fy"], cal["cx"], cal["cy"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    K_t = o3d.core.Tensor(K, dtype=o3d.core.float64)
    extr = o3d.core.Tensor(np.eye(4), dtype=o3d.core.float64)
    dev = o3d.core.Device("CPU:0")
    trunc_mm = DEPTH_TRUNC_M * 1000.0

    vis = o3d.visualization.Visualizer()
    vis.create_window("TSDF preview (single frame, no stitching)", width=1280, height=720)
    opt = vis.get_render_option()
    try:
        opt.background_color = np.array([0.10, 0.10, 0.12])
        opt.mesh_show_back_face = True
    except Exception:
        pass
    live = o3d.geometry.TriangleMesh()
    added = False
    n = 0
    t0 = time.perf_counter()
    last_print = 0.0
    hwnd = None
    try:
        while True:
            pkt = sc.get_rgb_and_depth()
            if pkt is None:
                continue
            depth = _clean(pkt["depth"], trunc_mm).astype(np.uint16)
            color = pkt.get("color_rgb")
            if color is None:
                color = np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)
            color = np.ascontiguousarray(color.astype(np.uint8))
            # 每帧新建单帧 TSDF（不累积）
            vbg = o3d.t.geometry.VoxelBlockGrid(
                ("tsdf", "weight", "color"),
                (o3d.core.float32, o3d.core.float32, o3d.core.float32),
                ((1), (1), (3)), VOXEL, 16, 512, dev)
            depth_t = o3d.t.geometry.Image(o3d.core.Tensor(depth[:, :, None].astype(np.uint16), device=dev))
            color_t = o3d.t.geometry.Image(o3d.core.Tensor(color, device=dev))
            try:
                bc = vbg.compute_unique_block_coordinates(depth_t, K_t, extr, 1000.0, DEPTH_TRUNC_M)
                vbg.integrate(bc, depth_t, color_t, K_t, extr, 1000.0, DEPTH_TRUNC_M, TRUNC / VOXEL)
                n += 1
                if n % 2 == 0:
                    mesh = vbg.extract_triangle_mesh(weight_threshold=0.5).to_legacy()
                else:
                    mesh = None
            except Exception as exc:  # noqa: BLE001
                print(f"[tsdf-preview] integrate/extract failed: {exc!r}", flush=True)
                continue
            if mesh is None:
                if not vis.poll_events():
                    break
                vis.update_renderer()
                continue
            if len(mesh.triangles) > 0:
                live.vertices = mesh.vertices
                live.triangles = mesh.triangles
                if mesh.has_vertex_colors():
                    live.vertex_colors = mesh.vertex_colors
                try:
                    live.compute_vertex_normals()
                except Exception:
                    pass
                if not added:
                    vis.add_geometry(live, reset_bounding_box=True)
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
                    vis.update_geometry(live)
            now = time.perf_counter()
            if now - last_print >= 2.0:
                last_print = now
                fps = n / max(now - t0, 1e-9)
                title = (f"TSDF preview | {len(live.vertices)} verts | "
                         f"{len(live.triangles)} tris | {fps:.1f} fps")
                try:
                    if hwnd is None:
                        hwnd = ctypes.windll.user32.FindWindowW(
                            None, "TSDF preview (single frame, no stitching)")
                    if hwnd:
                        ctypes.windll.user32.SetWindowTextW(hwnd, title)
                except Exception:
                    pass
                print(f"[tsdf-preview] {title}", flush=True)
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
