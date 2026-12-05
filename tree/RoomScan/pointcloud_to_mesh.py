"""先拼点云再建 mesh：数据集离线验证（点云累积 -> 体素下采样 -> 法线 -> Poisson 重建 -> 导出）。

用法: python pointcloud_to_mesh.py [--step 2] [--voxel 0.01] [--poisson-depth 9]
输出: tree/RoomScan/output/pcd_mesh_<ts>/cloud.ply / mesh.ply / mesh.stl / stats
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "temp" / "research_data" / "dataset_20261116_195550"))
    ap.add_argument("--traj", default=str(ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json"))
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--poisson-depth", type=int, default=9)
    ap.add_argument("--denoise", type=int, default=0, help="统计去噪（1=开，慢）")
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
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}  # c2w

    out_dir = ROOT / "tree" / "RoomScan" / "output" / ("pcd_mesh_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # ===== 1) 拼点云 =====
    pts_all, cols_all = [], []
    n_used = 0
    for k, fr in enumerate(frames):
        if k % args.step != 0:
            continue
        idx = int(fr["index"])
        if idx not in poses:
            continue
        T = poses[idx]
        dp = ds / "depth" / f"{idx:05d}.png"
        cp = ds / "color" / f"{idx:05d}.jpg"
        if not dp.exists() or not cp.exists():
            continue
        dep = cv2.imdecode(np.fromfile(str(dp), np.uint8), cv2.IMREAD_UNCHANGED)
        if dep is None:
            continue
        dep = dep.astype(np.float32)
        if dep.max() > 20.0:
            dep /= 1000.0
        col = cv2.imdecode(np.fromfile(str(cp), np.uint8), cv2.IMREAD_COLOR)
        if col is None:
            continue
        col = cv2.cvtColor(col, cv2.COLOR_BGR2RGB)
        if dep.shape[:2] != (H, W):
            dep = cv2.resize(dep, (W, H), interpolation=cv2.INTER_NEAREST)
            col = cv2.resize(col, (W, H), interpolation=cv2.INTER_AREA)
        st = args.stride
        d = dep[::st, ::st]
        yy, xx = np.mgrid[0:H:st, 0:W:st]
        m = (d > 0.2) & (d < 4.0)
        if m.sum() < 100:
            continue
        z = d[m]
        pc = np.stack([(xx[m] - cx) * z / fx, (yy[m] - cy) * z / fy, z], axis=1).astype(np.float64)
        pw = pc @ T[:3, :3].T + T[:3, 3]
        cc = col[::st, ::st][m].astype(np.float64) / 255.0
        pts_all.append(pw)
        cols_all.append(cc)
        n_used += 1
    t_stitch = time.perf_counter() - t_all
    pts = np.vstack(pts_all)
    cols = np.vstack(cols_all)
    print(f"[pcd] 拼点云: {n_used} 帧 -> {len(pts)} 点 ({t_stitch:.1f}s)", flush=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)
    t0 = time.perf_counter()
    pcd = pcd.voxel_down_sample(args.voxel)
    print(f"[pcd] 体素下采样 {args.voxel}m -> {len(pcd.points)} 点 ({(time.perf_counter()-t0):.2f}s)", flush=True)
    # 统计去噪（可选：只保留有邻居的点）
    if args.denoise:
        try:
            t0 = time.perf_counter()
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            print(f"[pcd] 统计去噪 -> {len(pcd.points)} 点 ({(time.perf_counter()-t0):.2f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[pcd] 去噪跳过: {exc!r}", flush=True)
    t0 = time.perf_counter()
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.08, max_nn=16))
    try:
        pcd.orient_normals_consistent_tangent_plane(30)
    except Exception:
        pass
    print(f"[pcd] 法线估计 ({(time.perf_counter()-t0):.1f}s)", flush=True)
    o3d.io.write_point_cloud(str(out_dir / "cloud.ply"), pcd, write_ascii=False)

    # ===== 2) Poisson 重建 mesh =====
    t0 = time.perf_counter()
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=args.poisson_depth)
    t_poisson = time.perf_counter() - t0
    print(f"[pcd] Poisson(depth={args.poisson_depth}): {t_poisson:.1f}s verts={len(mesh.vertices)}", flush=True)
    # 密度过滤（去低置信区域）
    dens = np.asarray(densities)
    if len(dens) > 0:
        keep = dens > np.percentile(dens, 5)
        mesh.remove_vertices_by_mask(~keep)
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print(f"[pcd] 过滤后: verts={len(mesh.vertices)} tris={len(mesh.triangles)}", flush=True)

    # ===== 3) 快速导出 =====
    V = np.asarray(mesh.vertices).astype(np.float64)
    Vn = np.asarray(mesh.vertex_normals).astype(np.float64)
    F = np.asarray(mesh.triangles).astype(np.int64)
    t0 = time.perf_counter()
    _write_stl(out_dir / "mesh.stl", V, F)
    t_stl = time.perf_counter() - t0
    t0 = time.perf_counter()
    _write_ply(out_dir / "mesh.ply", V, Vn, F)
    t_ply = time.perf_counter() - t0
    t0 = time.perf_counter()
    _write_obj(out_dir / "mesh.obj", V, F)
    t_obj = time.perf_counter() - t0
    print(f"[pcd] 导出: stl {t_stl*1000:.0f}ms / ply {t_ply*1000:.0f}ms / obj {t_obj*1000:.0f}ms", flush=True)
    stats = dict(frames=n_used, points_raw=int(len(pts)), points_voxel=int(len(pcd.points)),
                 stitch_s=round(t_stitch, 1), poisson_s=round(t_poisson, 1),
                 total_s=round(time.perf_counter() - t_all, 1),
                 verts=len(mesh.vertices), tris=len(mesh.triangles))
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[pcd] 完成 -> {out_dir}", flush=True)
    print(json.dumps(stats), flush=True)
    sys.stdout.flush()
    os._exit(0)


def _write_stl(p, V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(nl, 1e-12)
    data = np.zeros((len(F), 13), np.float32)  # [12 floats + 1 占位 = 50B: 48B + 2B attr]
    data[:, 0:3] = n
    data[:, 3:6] = V[F[:, 0]]
    data[:, 6:9] = V[F[:, 1]]
    data[:, 9:12] = V[F[:, 2]]
    raw = data.view(np.uint8).reshape(len(F), 52)[:, :50].copy()  # 48B + 2B 零填充
    with open(p, "wb") as f:
        f.write(b"binary STL".ljust(80, b" "))
        f.write(np.array([len(F)], np.uint32).tobytes())
        f.write(raw.tobytes())


def _write_ply(p, V, Vn, F):
    with open(p, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(V))
        f.write(b"property float x\nproperty float y\nproperty float z\n"
                b"property float nx\nproperty float ny\nproperty float nz\n")
        f.write(b"element face %d\nproperty list uchar int vertex_indices\nend_header\n" % len(F))
        f.write(np.hstack([V, Vn]).astype(np.float32).tobytes())
        fd = np.hstack([np.full((len(F), 1), 3, np.uint8), F.astype(np.int32)])
        f.write(fd.tobytes())


def _write_obj(p, V, F):
    lines = ["# fast obj"]
    lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in V]
    lines += [f"f {a+1} {b+1} {c+1}" for a, b, c in F]
    Path(p).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
