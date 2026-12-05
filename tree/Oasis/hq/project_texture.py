"""离线纹理投影：把关键帧 RGB 投影到高精度 mesh 顶点（顶点色），避免纹理图集黑边。

用法：python project_texture.py
输入：hq_traj/traj.json（731 poses）、dataset 关键帧、oasis_hq_tex128.ply（65 万顶点）
输出：oasis_hq_projected.ply + hq_render2/ 渲染图
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "ALL")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATASET = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
TRAJ = ROOT / "temp" / "research_data" / "hq_traj" / "traj.json"
MESH = ROOT / "tree" / "Oasis" / "hq" / "oasis_hq_tex128.ply"
OUT_PLY = ROOT / "tree" / "Oasis" / "hq" / "oasis_hq_projected.ply"
RENDER_DIR = ROOT / "temp" / "research_data" / "hq_render2"


def _read_rgb(path: Path):
    import cv2
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                                     cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _read_dep(path: Path):
    import cv2
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def main() -> int:
    import open3d as o3d

    meta = json.loads((DATASET / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = float(itr["fx"]), float(itr["fy"]), float(itr["cx"]), float(itr["cy"])
    W, H = int(itr["width"]), int(itr["height"])
    frames = json.loads((DATASET / "frames.json").read_text(encoding="utf-8"))
    poses = json.loads(TRAJ.read_text(encoding="utf-8"))
    print(f"[proj] frames={len(frames)} poses={len(poses)}", flush=True)
    mesh = o3d.io.read_triangle_mesh(str(MESH))
    print(f"[proj] mesh verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
    verts = np.asarray(mesh.vertices)
    # Y-up -> 世界系
    vw = verts * np.array([1.0, -1.0, -1.0])
    n = len(vw)
    acc = np.zeros((n, 3), dtype=np.float64)
    wsum = np.zeros(n, dtype=np.float64)
    kf_step = 10
    kf_count = 0
    for k in range(0, min(len(frames), len(poses)), kf_step):
        fr = frames[k]
        pose = poses[k]
        if pose["index"] != k:
            continue
        T_wc = np.asarray(pose["T_wc"], dtype=np.float64)
        R, t = T_wc[:3, :3], T_wc[:3, 3]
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
        ui = np.clip(u[inb].astype(np.int32), 0, W - 1)
        vi = np.clip(v[inb].astype(np.int32), 0, H - 1)
        idx = int(fr.get("index", k))
        try:
            depth = _read_dep(DATASET / "depth" / f"{idx:05d}.png").astype(np.float32)
            color = _read_rgb(DATASET / "color" / f"{idx:05d}.jpg")
        except Exception:
            continue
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
        kf_count += 1
    print(f"[proj] keyframes used={kf_count} covered={int((wsum>0).sum())}/{n}", flush=True)
    cols = acc / np.maximum(wsum[:, None], 1e-9)
    # 未覆盖顶点：灰色
    cols[wsum <= 0] = np.array([0.55, 0.55, 0.55])
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(cols, 0.0, 1.0))
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(OUT_PLY), mesh, write_vertex_normals=True)
    print(f"[proj] wrote {OUT_PLY}", flush=True)
    # 渲染
    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    import cv2
    aabb = mesh.get_axis_aligned_bounding_box()
    center = aabb.get_center()
    extent = float(np.linalg.norm(aabb.get_extent()))
    views = {
        "iso": ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),
        "top": ([0.0, -1.0, -0.15], [0.0, 0.0, -1.0]),
        "side": ([-1.0, -0.2, -0.3], [0.0, 1.0, 0.0]),
        "inside": ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
    }
    for name, (front, up) in views.items():
        front = np.asarray(front, dtype=float); front /= np.linalg.norm(front)
        up = np.asarray(up, dtype=float); up /= np.linalg.norm(up)
        try:
            vis = o3d.visualization.Visualizer()
            vis.create_window(visible=False, width=1280, height=800)
            vis.add_geometry(mesh, reset_bounding_box=True)
            opt = vis.get_render_option()
            opt.background_color = np.array([0.09, 0.09, 0.11])
            opt.mesh_show_back_face = True
            vc = vis.get_view_control()
            vc.set_lookat(center)
            vc.set_front(front)
            vc.set_up(up)
            vc.set_zoom(0.35)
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
