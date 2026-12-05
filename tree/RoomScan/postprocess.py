"""RoomScan 白模后处理：去碎片 + 平面化 + 平滑 -> 干净白模（STL/OBJ）。

用法：python postprocess.py [--input <scan_dir>] [--out <dir>]
输入：scan_dir/room.obj（或 .ply）
输出：clean.obj / clean.stl / clean.ply + before/after 渲染对比图
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="扫描输出目录（含 room.obj）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-cluster", type=int, default=300)
    ap.add_argument("--plane-thresh", type=float, default=0.02)
    ap.add_argument("--smooth-iters", type=int, default=4)
    args = ap.parse_args()

    import open3d as o3d
    import cv2

    # 找最新扫描
    if args.input:
        scan_dir = Path(args.input)
    else:
        cands = sorted((ROOT / "tree" / "RoomScan" / "output").glob("2026*"))
        if not cands:
            print("[post] 没有扫描输出", flush=True)
            return 1
        scan_dir = cands[-1]
    src = scan_dir / "room.obj"
    if not src.exists():
        src = scan_dir / "room.ply"
    out_dir = Path(args.out) if args.out else (scan_dir / "clean")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 中文路径问题：复制到 ASCII 临时路径读取
    import shutil
    tmp_dir = Path(os.environ.get("TEMP", ".")) / "roomscan_post"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_src = tmp_dir / ("room" + src.suffix)
    shutil.copy2(src, tmp_src)
    mesh = o3d.io.read_triangle_mesh(str(tmp_src))
    print(f"[post] 输入: verts={len(mesh.vertices)} tris={len(mesh.triangles)} ({scan_dir.name})", flush=True)
    m0 = o3d.geometry.TriangleMesh(mesh)

    # 1) 去碎片（连通块）
    labels, counts, _ = mesh.cluster_connected_triangles()
    counts = np.asarray(counts)
    keep = counts >= args.min_cluster
    tri_keep = keep[np.asarray(labels)]
    mesh.remove_triangles_by_mask(~tri_keep)
    mesh.remove_unreferenced_vertices()
    print(f"[post] 去碎片: verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)

    # 2) 平面化（RANSAC 多平面：大平面上的顶点投影到平面，去厚度噪声）
    mesh.compute_vertex_normals()
    verts = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)
    try:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(verts)
        pcd.normals = o3d.utility.Vector3dVector(normals)
        remaining = np.arange(len(verts))
        n_planes = 0
        for _ in range(10):
            if len(remaining) < 5000:
                break
            pcd_r = pcd.select_by_index(remaining)
            try:
                plane_model, inliers = pcd_r.segment_plane(
                    distance_threshold=args.plane_thresh, ransac_n=3, num_iterations=300)
            except Exception:
                break
            a, b, c, d = plane_model
            if len(inliers) < 3000:
                break
            # 把该平面内点投影到平面
            idx = remaining[np.asarray(inliers)]
            pts = verts[idx]
            dist = pts @ np.array([a, b, c]) + d
            verts[idx] = pts - dist[:, None] * np.array([a, b, c])[None, :]
            remaining = np.setdiff1d(remaining, idx)
            n_planes += 1
        mesh.vertices = o3d.utility.Vector3dVector(verts)
        print(f"[post] 平面化: {n_planes} 个平面，{len(verts) - len(remaining)} 顶点投影", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[post] 平面化失败（跳过）: {exc!r}", flush=True)

    # 3) 平滑（Taubin，保留细节）
    try:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=args.smooth_iters,
                                         lambda_filter=0.5, mu=-0.53)
        print(f"[post] Taubin 平滑 {args.smooth_iters} 次", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[post] 平滑失败（跳过）: {exc!r}", flush=True)
    mesh.compute_vertex_normals()

    # 4) 导出（ASCII 临时路径 -> 复制回中文路径）
    for ext in (".obj", ".stl", ".ply"):
        p = out_dir / ("clean" + ext)
        tmp_out = tmp_dir / ("clean" + ext)
        o3d.io.write_triangle_mesh(str(tmp_out), mesh, write_vertex_normals=(ext != ".stl"))
        shutil.copy2(tmp_out, p)
    print(f"[post] 导出: clean.obj/stl/ply -> {out_dir}", flush=True)

    # 5) 前后对比渲染
    def render(m_, name, front, zoom):
        m_.compute_vertex_normals()
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=1600, height=1000)
        vis.add_geometry(m_, reset_bounding_box=True)
        opt = vis.get_render_option()
        opt.background_color = np.array([0.12, 0.12, 0.14])
        opt.mesh_show_back_face = True
        try:
            opt.mesh_shade_option = o3d.visualization.MeshShadeOption.SmoothShading
        except Exception:
            pass
        vc = vis.get_view_control()
        aabb = m_.get_axis_aligned_bounding_box()
        vc.set_lookat(aabb.get_center())
        vc.set_front(np.asarray(front, float) / np.linalg.norm(front))
        vc.set_up([0.0, 1.0, 0.0])
        vc.set_zoom(zoom)
        for _ in range(5):
            vis.poll_events()
            vis.update_renderer()
        img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
        cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(out_dir / f"{name}.png"))
        vis.destroy_window()

    render(m0, "before", [0.6, 0.35, -1.0], 0.35)
    render(mesh, "after", [0.6, 0.35, -1.0], 0.35)
    print(f"[post] 对比图: {out_dir / 'before.png'} / after.png", flush=True)
    sys.stdout.flush()
    os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
