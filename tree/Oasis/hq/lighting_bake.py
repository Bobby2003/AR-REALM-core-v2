"""光照烘焙渲染：纹理颜色 -> 顶点色 -> 方向光+环境光烘焙 -> 平滑着色渲染。

输入：hq_opt/async_mesh_textured.obj（优化后纹理白模，ASCII 路径）
输出：oasis_hq_lit.ply + hq_render_lit/ 渲染图
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "ALL")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SRC_DIR = ROOT / "temp" / "research_data" / "hq_opt"
ASCII = Path(r"C:\Users\Bobby2003\AppData\Local\Temp\oasis_hq_opt")
OUT = ROOT / "tree" / "Oasis" / "hq" / "oasis_hq_lit.ply"
RENDER_DIR = ROOT / "temp" / "research_data" / "hq_render_lit"


def main() -> int:
    import open3d as o3d
    import cv2
    import trimesh

    ASCII.mkdir(parents=True, exist_ok=True)
    for f in SRC_DIR.iterdir():
        if f.suffix.lower() in (".obj", ".mtl", ".png"):
            shutil.copy2(f, ASCII / f.name)
    tm = trimesh.load(str(ASCII / "async_mesh_textured.obj"), process=False, force="mesh")
    tm.merge_vertices()
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int32)
    vc = tm.visual.to_color().vertex_colors[:, :3].astype(np.float64) / 255.0
    print(f"[lit] mesh verts={len(verts)} tris={len(faces)}", flush=True)
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    mesh.compute_vertex_normals()
    normals = np.asarray(mesh.vertex_normals)
    # 光照烘焙：方向光（斜上方）+ 环境光
    light_dir = np.array([0.3, 0.8, 0.5]); light_dir /= np.linalg.norm(light_dir)
    lam = np.clip(normals @ light_dir, 0.0, 1.0)
    ambient = 0.78
    shade = ambient + 0.42 * lam
    lit = np.clip(vc * shade[:, None] * 1.15, 0.0, 1.0)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(lit, 0.0, 1.0))
    o3d.io.write_triangle_mesh(str(OUT), mesh, write_vertex_normals=True)
    print(f"[lit] wrote {OUT}", flush=True)
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    views = {"a": [0.0, 0.0, -1.0], "b": [1.0, 0.0, -0.3], "c": [-1.0, -0.2, -0.2]}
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
            vc2 = vis.get_view_control()
            vc2.set_front(np.asarray(front, dtype=float) / np.linalg.norm(front))
            vc2.set_up([0.0, 1.0, 0.0])
            vc2.set_zoom(0.5)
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
