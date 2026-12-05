"""M4：Oasis 渲染漫游器（加载双轨 mesh + 顶点色 + 鼠标漫游 + fps 显示）。

用法：
  python tree\\Oasis\\renderer.py                 # 加载 output/fast.ply + persist.ply
  python tree\\Oasis\\renderer.py --persist-only   # 只看持久层
  python tree\\Oasis\\renderer.py --simplify 100000  # 持久层简化到 10 万三角（30fps 用）
窗口：鼠标左键旋转 / 滚轮缩放 / Shift+左键平移；关窗退出。
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "tree" / "Oasis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402


def _load(path: Path, simplify: int = 0):
    import open3d as o3d

    m = o3d.io.read_triangle_mesh(str(path))
    if len(m.vertices) == 0:
        return None
    m.compute_vertex_normals()
    if simplify > 0 and len(m.triangles) > simplify:
        m = m.simplify_quadric_decimation(simplify)
        m.compute_vertex_normals()
    return m


def main() -> int:
    import open3d as o3d
    from oasis_config import DEFAULT_OUT_DIR

    ap = argparse.ArgumentParser(description="Oasis viewer (dual-track roam)")
    ap.add_argument("--fast", default=str(DEFAULT_OUT_DIR / "fast.ply"))
    ap.add_argument("--persist", default=str(DEFAULT_OUT_DIR / "persist.ply"))
    ap.add_argument("--persist-only", action="store_true")
    ap.add_argument("--simplify", type=int, default=120000, help="持久层简化目标三角数")
    args = ap.parse_args()

    vis = o3d.visualization.Visualizer()
    vis.create_window("Oasis viewer (roam)", width=1280, height=720)
    opt = vis.get_render_option()
    try:
        opt.background_color = np.array([0.10, 0.10, 0.12])
        opt.mesh_show_back_face = True
        opt.point_size = 2.0
    except Exception:
        pass

    added = 0
    if not args.persist_only and Path(args.fast).exists():
        fm = _load(Path(args.fast))
        if fm is not None:
            vis.add_geometry(fm, reset_bounding_box=True)
            added += 1
    if Path(args.persist).exists():
        pm = _load(Path(args.persist), simplify=args.simplify)
        if pm is not None:
            vis.add_geometry(pm, reset_bounding_box=(added == 0))
            added += 1
    if added == 0:
        print("no mesh loaded (run main.py headless first)")
        return 1
    try:
        vc = vis.get_view_control()
        vc.set_lookat([0.0, 0.0, 2.0])
        vc.set_front([0.0, 0.0, -1.0])
        vc.set_up([0.0, -1.0, 0.0])
        vc.set_zoom(0.4)
    except Exception:
        pass

    hwnd = None
    n = 0
    t0 = time.perf_counter()
    last = 0.0
    try:
        while True:
            n += 1
            now = time.perf_counter()
            if now - last >= 0.5:
                last = now
                fps = n / max(now - t0, 1e-9)
                title = f"Oasis viewer | meshes={added} | {fps:.1f} fps"
                try:
                    if hwnd is None:
                        hwnd = ctypes.windll.user32.FindWindowW(None, "Oasis viewer (roam)")
                    if hwnd:
                        ctypes.windll.user32.SetWindowTextW(hwnd, title)
                except Exception:
                    pass
                print(f"[viewer] {title}", flush=True)
            if not vis.poll_events():
                break
            vis.update_renderer()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
