"""最终质量打磨：Taubin 平滑去毛刺 + 颜色全覆盖（邻居扩散）+ 平滑着色渲染。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "ALL")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SRC = ROOT / "tree" / "Oasis" / "hq" / "oasis_hq_final.ply"
OUT = ROOT / "tree" / "Oasis" / "hq" / "oasis_hq_polished.ply"
RENDER_DIR = ROOT / "temp" / "research_data" / "hq_render8"


def main() -> int:
    import open3d as o3d
    import cv2

    mesh = o3d.io.read_triangle_mesh(str(SRC))
    print(f"[polish] loaded verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
    # 1) Taubin 平滑（去毛刺，保体积）
    times = 10
    try:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=times, lambda_filter=0.5, mu=-0.53)
        mesh.compute_vertex_normals()
        print(f"[polish] taubin {times} iter done", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[polish] taubin failed: {exc!r}", flush=True)
    # 2) 颜色全覆盖：未覆盖（灰色 ~0.55）顶点用 KD 树邻居颜色扩散
    if mesh.has_vertex_colors():
        cols = np.asarray(mesh.vertex_colors).copy()
        gray = np.linalg.norm(cols - np.array([0.55, 0.55, 0.55]), axis=1) < 0.02
        n_gray = int(gray.sum())
        print(f"[polish] uncovered(gray) verts={n_gray}/{len(cols)}", flush=True)
        if n_gray > 0 and n_gray < len(cols):
            from scipy.spatial import cKDTree
            pts = np.asarray(mesh.vertices)
            valid_idx = np.nonzero(~gray)[0]
            tree = cKDTree(pts[valid_idx])
            k = min(8, len(valid_idx))
            dists, idxs = tree.query(pts[gray], k=k)
            if k == 1:
                dists = dists[:, None]; idxs = idxs[:, None]
            w = 1.0 / np.maximum(dists, 1e-6)
            w = w / w.sum(axis=1, keepdims=True)
            cols[gray] = np.einsum("nk,nkc->nc", w, cols[valid_idx][idxs])
            mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0))
            print("[polish] colors filled by neighbor diffusion", flush=True)
    o3d.io.write_triangle_mesh(str(OUT), mesh, write_vertex_normals=True)
    print(f"[polish] wrote {OUT}", flush=True)
    # 3) 渲染（平滑着色）
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    views = {"a": [0.0, 0.0, -1.0], "b": [1.0, 0.0, -0.3], "c": [-1.0, -0.2, -0.2],
             "d": [0.0, 0.6, -0.8]}
    for name, front in views.items():
        try:
            vis = o3d.visualization.Visualizer()
            vis.create_window(visible=False, width=1280, height=800)
            vis.add_geometry(mesh, reset_bounding_box=True)
            opt = vis.get_render_option()
            opt.background_color = np.array([0.09, 0.09, 0.11])
            opt.mesh_show_back_face = True
            try:
                opt.mesh_shade_option = o3d.visualization.MeshShadeOption.SmoothShading
            except Exception:
                pass
            vc = vis.get_view_control()
            vc.set_front(np.asarray(front, dtype=float) / np.linalg.norm(front))
            vc.set_up([0.0, 1.0, 0.0])
            vc.set_zoom(0.5)
            for _ in range(3):
                vis.poll_events(); vis.update_renderer()
            img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
            cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(RENDER_DIR / f"view_{name}.png"))
            vis.destroy_window()
            print("rendered", name, flush=True)
        except Exception as exc:  # noqa: BLE001
            print("render failed", name, repr(exc), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
