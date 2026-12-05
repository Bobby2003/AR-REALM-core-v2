"""导出精化（Open3D VBG 路线）：用 Open3D 的 TSDF 积分（更平滑）+ 全局 MC + 平滑 -> 干净连续 STL。

用法: python rt3d_refine_export.py [--frames 366] [--voxel 0.02] [--smooth 1.0]
输出: output/refine_<ts>/ refined.stl + render.png + stats
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_frames(n_frames, step):
    import cv2
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    pairs = []
    for k in range(0, min(n_frames, len(frames)), step):
        idx = int(frames[k]["index"])
        if idx not in poses:
            continue
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        pairs.append((d, np.linalg.inv(poses[idx]).astype(np.float64)))
    return pairs, (fx, fy, cx, cy)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=366)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--smooth", type=float, default=1.0)
    args = ap.parse_args()
    import open3d as o3d
    from skimage import measure
    from scipy.ndimage import gaussian_filter

    pairs, (fx, fy, cx, cy) = load_frames(args.frames, args.step)
    print(f"[refine] {len(pairs)} 帧", flush=True)
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("refine_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ===== Open3D VBG 积分（更平滑的 TSDF） =====
    voxel = args.voxel
    trunc_m = 0.06
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)),
        voxel_size=voxel, block_resolution=8, block_count=200000)
    intr = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
    t0 = time.perf_counter()
    for d, T_w2c in pairs:
        d_t = o3d.t.geometry.Image(o3d.core.Tensor(d))
        T = o3d.core.Tensor(T_w2c, dtype=o3d.core.float64)
        block_coords = vbg.compute_unique_block_coordinates(d_t, intr, T, 1.0, 4.0, trunc_m / voxel)
        vbg.integrate(block_coords, d_t, intr, T, 1.0, 4.0, trunc_m / voxel)
    print(f"[refine] Open3D integrate: {time.perf_counter()-t0:.1f}s", flush=True)
    # 全局 MC
    t0 = time.perf_counter()
    mesh = vbg.extract_triangle_mesh()
    V = np.asarray(mesh.vertex.positions.numpy()).astype(np.float64)
    F = np.asarray(mesh.triangle.indices.numpy()).astype(np.int64)
    print(f"[refine] Open3D MC: {len(V)} verts {len(F)} tris ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ===== 平滑后处理（可选） =====
    if args.smooth > 0 and len(F) > 0:
        # 用我们的 Laplacian 平滑（温和）
        from rt3d_postprocess import _laplacian_smooth
        V2 = _laplacian_smooth(V, F, 1, lam=0.3)
        print(f"[refine] 平滑完成", flush=True)
    else:
        V2 = V
    F2 = F

    # 面积统计
    tri = V2[F2]
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    print(f"[refine] 面积 p50={np.median(a):.2e} 退化={float((a<1e-10).mean())*100:.1f}%", flush=True)

    from pointcloud_to_mesh import _write_stl
    _write_stl(out_dir / "refined.stl", V2, F2)
    print(f"[refine] 导出: {out_dir / 'refined.stl'}", flush=True)

    # 渲染（Open3D offscreen）
    import tempfile
    tmp = Path(tempfile.gettempdir()) / "refine_render"
    tmp.mkdir(exist_ok=True)
    import shutil
    shutil.copy2(out_dir / "refined.stl", tmp / "refined.stl")
    m = o3d.io.read_triangle_mesh(str(tmp / "refined.stl"))
    m.compute_vertex_normals(); m.paint_uniform_color([0.82, 0.84, 0.88])
    m.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64))
    bbox = m.get_axis_aligned_bounding_box(); c = bbox.get_center()
    extent = float((bbox.get_max_bound() - bbox.get_min_bound()).max())
    r = o3d.visualization.rendering.OffscreenRenderer(1200, 1200)
    mat = o3d.visualization.rendering.MaterialRecord(); mat.shader = "defaultLit"; mat.base_color = [0.82, 0.84, 0.88, 1.0]
    r.scene.add_geometry("m", m, mat)
    r.scene.set_background([0.07, 0.07, 0.09, 1.0])
    eye = c + np.array([0.7, 0.45, 0.85]) * extent
    r.scene.camera.look_at(c, eye, [0.0, 1.0, 0.0])
    o3d.io.write_image(str(out_dir / "render_refined.png"), r.render_to_image())
    print(f"[refine] 渲染: {out_dir / 'render_refined.png'}", flush=True)
    stats = dict(frames=len(pairs), verts=int(len(V2)), tris=int(len(F2)))
    (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[refine] 完成: {out_dir} | {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
