"""用数据集离线跑 RoomScan 融合（不依赖实时 tracker，验证融合/方向是否正确）。

用法: python room_scan_dataset.py [--dataset <dir>] [--traj <json>] [--voxel 0.01] [--step 2]
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "Oasis" / "csrc")):
    sys.path.insert(0, _p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "temp" / "research_data" / "dataset_20261116_195550"))
    ap.add_argument("--traj", default=str(ROOT / "temp" / "research_data" / "hq_quality" / "traj_c2w.json"))
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--block-count", type=int, default=60000)
    ap.add_argument("--traj-mode", default="raw", choices=("raw", "inv"), help="raw: traj 当 c2w; inv: traj 当 w2c")
    args = ap.parse_args()

    import cv2
    import open3d as o3d
    ds = Path(args.dataset)
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    W, H = int(itr["width"]), int(itr["height"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads(Path(args.traj).read_text(encoding="utf-8"))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    print(f"[ds] {len(frames)} frames {W}x{H}, traj {len(poses)}", flush=True)

    out_dir = ROOT / "tree" / "RoomScan" / "output" / ("ds_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = o3d.core.Device("CUDA:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,), (3,)),
        voxel_size=args.voxel, block_resolution=16, block_count=args.block_count, device=dev)
    K = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
    n_ok = 0
    t0 = time.perf_counter()
    for k, fr in enumerate(frames):
        if k % args.step != 0:
            continue
        idx = int(fr["index"])
        if idx not in poses:
            continue
        T_c2w = poses[idx] if args.traj_mode == "raw" else np.linalg.inv(poses[idx])
        T_w2c = np.linalg.inv(T_c2w)
        dp = ds / "depth" / f"{idx:05d}.png"
        cp = ds / "color" / f"{idx:05d}.jpg"
        if not dp.exists() or not cp.exists():
            continue
        dep = cv2.imdecode(np.fromfile(str(dp), dtype=np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
        if dep.max() > 20.0:
            dep = dep / 1000.0
        col = cv2.imdecode(np.fromfile(str(cp), dtype=np.uint8), cv2.IMREAD_COLOR)
        col = cv2.cvtColor(col, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if dep.shape[:2] != (H, W):
            dep = cv2.resize(dep, (W, H), interpolation=cv2.INTER_NEAREST)
            col = cv2.resize(col, (W, H), interpolation=cv2.INTER_AREA)
        depth_t = o3d.t.geometry.Image(o3d.core.Tensor(dep, device=dev))
        color_t = o3d.t.geometry.Image(o3d.core.Tensor(col, device=dev))
        extr = o3d.core.Tensor(T_w2c, dtype=o3d.core.float64)
        try:
            blocks = vbg.compute_unique_block_coordinates(depth_t, K, extr, depth_scale=1.0,
                                                          depth_max=3.0, trunc_voxel_multiplier=2.5)
            vbg.integrate(blocks, depth_t, color_t, K, extr, depth_scale=1.0,
                          depth_max=3.0, trunc_voxel_multiplier=2.5)
            n_ok += 1
        except Exception:
            pass
    print(f"[ds] fused {n_ok} frames in {time.perf_counter()-t0:.1f}s", flush=True)
    mesh = vbg.extract_triangle_mesh().to_legacy()
    mesh.compute_vertex_normals()
    print(f"[ds] mesh verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)
    # 去碎片
    try:
        labels, counts, _ = mesh.cluster_connected_triangles()
        keep = np.asarray(counts) >= 300
        mesh.remove_triangles_by_mask(~keep[np.asarray(labels)])
        mesh.remove_unreferenced_vertices()
    except Exception:
        pass
    m = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    mesh.transform(m)
    o3d.io.write_triangle_mesh(str(out_dir / "room.obj"), mesh, write_vertex_normals=True)
    o3d.io.write_triangle_mesh(str(out_dir / "room_colored.ply"), mesh,
                               write_vertex_normals=True, write_vertex_colors=True)
    print(f"[ds] exported -> {out_dir}", flush=True)
    # 渲染验证（Y-up）
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=1600, height=1000)
    vis.add_geometry(mesh, reset_bounding_box=True)
    opt = vis.get_render_option()
    opt.background_color = np.array([0.12, 0.12, 0.14])
    opt.mesh_show_back_face = True
    try:
        vc = vis.get_view_control()
        vc.set_lookat(mesh.get_axis_aligned_bounding_box().get_center())
        vc.set_front([0.6, 0.35, -1.0])
        vc.set_up([0.0, 1.0, 0.0])
        vc.set_zoom(0.3)
    except Exception:
        pass
    for _ in range(5):
        vis.poll_events(); vis.update_renderer()
    img = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
    cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(out_dir / "render.png"))
    vis.destroy_window()
    print(f"[ds] render -> {out_dir / 'render.png'}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
