"""高质量白模：去碎片 -> MeshFix balanced 精修 -> 颜色投影 -> 渲染。

输入：oasis_hq_projected.ply（65 万顶点/115 万三角，带顶点色）
输出：oasis_hq_final.ply + hq_render5/ 渲染图
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "ALL" / "MeshFix")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATASET = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
TRAJ = ROOT / "temp" / "research_data" / "hq_quality" / "traj.json"
SRC = ROOT / "temp" / "research_data" / "hq_quality" / "async_mesh.ply"
OUT = ROOT / "tree" / "Oasis" / "hq" / "oasis_hq_final.ply"
RENDER_DIR = ROOT / "temp" / "research_data" / "hq_render7"


def _read_rgb(path: Path):
    import cv2
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                                     cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _read_dep(path: Path):
    import cv2
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def project_colors(mesh, kf_step: int = 10):
    meta = json.loads((DATASET / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = float(itr["fx"]), float(itr["fy"]), float(itr["cx"]), float(itr["cy"])
    W, H = int(itr["width"]), int(itr["height"])
    frames = json.loads((DATASET / "frames.json").read_text(encoding="utf-8"))
    poses = json.loads(TRAJ.read_text(encoding="utf-8"))
    verts = np.asarray(mesh.vertices)
    vw = verts * np.array([1.0, -1.0, -1.0])
    n = len(vw)
    acc = np.zeros((n, 3)); wsum = np.zeros(n)
    for k in range(0, min(len(frames), len(poses)), kf_step):
        pose = poses[k]
        if pose["index"] != k:
            continue
        T = np.asarray(pose["T_wc"], dtype=np.float64)
        R, t = T[:3, :3], T[:3, 3]
        pc = vw @ R.T + t
        z = pc[:, 2]
        ok = z > 0.2
        if not ok.any():
            continue
        u = pc[:, 0] * fx / z + cx
        v = -pc[:, 1] * fy / z + cy
        inb = ok & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not inb.any():
            continue
        idx = int(frames[k].get("index", k))
        try:
            depth = _read_dep(DATASET / "depth" / f"{idx:05d}.png").astype(np.float32)
            color = _read_rgb(DATASET / "color" / f"{idx:05d}.jpg")
        except Exception:
            continue
        ui = np.clip(u[inb].astype(np.int32), 0, W - 1)
        vi = np.clip(v[inb].astype(np.int32), 0, H - 1)
        d = depth[vi, ui]
        ok2 = d > 0
        if not ok2.any():
            continue
        sel = np.nonzero(inb)[0][ok2]
        zz = z[sel] * 1000.0
        vis = np.abs(zz - d[ok2]) < 120.0
        sel = sel[vis]
        if len(sel) == 0:
            continue
        ui2 = np.clip(u[sel].astype(np.int32), 0, W - 1)
        vi2 = np.clip(v[sel].astype(np.int32), 0, H - 1)
        rgb = color[vi2, ui2].astype(np.float64) / 255.0
        w = np.clip(1.0 - np.abs(zz[vis] - d[ok2][vis]) / 120.0, 0.0, 1.0) + 0.2
        acc[sel] += rgb * w[:, None]
        wsum[sel] += w
    cols = acc / np.maximum(wsum[:, None], 1e-9)
    cols[wsum <= 0] = np.array([0.55, 0.55, 0.55])
    mesh.vertex_colors = __import__("open3d").utility.Vector3dVector(np.clip(cols, 0.0, 1.0))
    print(f"[final] colors covered={int((wsum>0).sum())}/{n}", flush=True)


def render(mesh, outdir: Path):
    import open3d as o3d
    import cv2
    outdir.mkdir(parents=True, exist_ok=True)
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
            vc = vis.get_view_control()
            vc.set_front(np.asarray(front, dtype=float) / np.linalg.norm(front))
            vc.set_up([0.0, 1.0, 0.0])
            vc.set_zoom(0.5)
            for _ in range(3):
                vis.poll_events(); vis.update_renderer()
            img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
            cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(outdir / f"view_{name}.png"))
            vis.destroy_window()
            print("rendered", name, flush=True)
        except Exception as exc:  # noqa: BLE001
            print("render failed", name, repr(exc), flush=True)


def main() -> int:
    import open3d as o3d
    from mesh_refine_adapter_slim import refine_mesh_in_memory

    mesh = o3d.io.read_triangle_mesh(str(SRC))
    print(f"[final] loaded verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
    # 1) 去碎片（连通域 <200 面移除）
    labels, counts, _areas = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    counts = np.asarray(counts)
    keep_cluster = counts >= 200
    tri_keep = keep_cluster[labels]
    mesh.remove_triangles_by_mask(~tri_keep)
    mesh.remove_unreferenced_vertices()
    print(f"[final] after defrag verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
    # 2) 简化 + MeshFix balanced 精修
    if len(mesh.triangles) > 150000:
        mesh = mesh.simplify_quadric_decimation(150000)
    mesh.compute_vertex_normals()
    refined, _meta = refine_mesh_in_memory(mesh, output_dir=str(ROOT / "temp" / "research_data" / "hq_refine2"),
                                           prefix="hq2", save_files=False, save_raw=False,
                                           verbose=False, preset="balanced", num_workers=4,
                                           disable_early_hole_fill=False)
    print(f"[final] refined verts={len(refined.vertices)} tris={len(refined.triangles)}", flush=True)
    refined.compute_vertex_normals()
    # 3) 颜色投影
    project_colors(refined)
    o3d.io.write_triangle_mesh(str(OUT), refined, write_vertex_normals=True)
    print(f"[final] wrote {OUT}", flush=True)
    # 4) 渲染
    render(refined, RENDER_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
