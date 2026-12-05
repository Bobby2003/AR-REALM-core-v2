"""用工作区正确位姿（bench_async traj）+ Open3D VBG 精化 -> 完整房间 STL（mesh，不是点云）。

用法: python ds_final_stl.py [--voxel 0.015]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_data():
    import cv2
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    # 工作区正确轨迹（bench_async 保存，c2w）
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_async" / "traj.json").read_text(encoding="utf-8"))
    poses = {}
    for p in traj:
        key = int(p.get("index", p.get("frame_id", -1)))
        poses[key] = np.asarray(p["T_wc"], dtype=np.float64)
    pairs = []
    for k in range(len(frames)):
        idx = int(frames[k]["index"])
        key = k if k in poses else idx
        if key not in poses:
            continue
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        pairs.append((d, np.linalg.inv(poses[key]), idx))
    return pairs, (fx, fy, cx, cy)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voxel", type=float, default=0.015)
    args = ap.parse_args()
    import open3d as o3d
    from skimage import measure
    from scipy.ndimage import gaussian_filter

    pairs, (fx, fy, cx, cy) = load_data()
    print(f"[final] {len(pairs)} 帧（工作区正确轨迹）", flush=True)
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("final_stl_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    voxel = args.voxel
    trunc_m = 0.06
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)),
        voxel_size=voxel, block_resolution=8, block_count=300000)
    intr = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
    t0 = time.perf_counter()
    n_used = 0
    for d, T_w2c, idx in pairs:
        d_t = o3d.t.geometry.Image(o3d.core.Tensor(d))
        T = o3d.core.Tensor(T_w2c, dtype=o3d.core.float64)
        block_coords = vbg.compute_unique_block_coordinates(d_t, intr, T, 1.0, 4.0, trunc_m / voxel)
        vbg.integrate(block_coords, d_t, intr, T, 1.0, 4.0, trunc_m / voxel)
        n_used += 1
        if n_used % 200 == 0:
            print(f"  {n_used}/{len(pairs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"[final] integrate 完成 {n_used} 帧 ({time.perf_counter()-t0:.1f}s)", flush=True)
    t0 = time.perf_counter()
    mesh = vbg.extract_triangle_mesh()
    V = np.asarray(mesh.vertex.positions.numpy()).astype(np.float64)
    F = np.asarray(mesh.triangle.indices.numpy()).astype(np.int64)
    print(f"[final] MC: {len(V)} verts {len(F)} tris ({time.perf_counter()-t0:.1f}s)", flush=True)
    # 平滑
    from rt3d_postprocess import _laplacian_smooth
    if len(F) > 0:
        V = _laplacian_smooth(V, F, 1, lam=0.3)
    from pointcloud_to_mesh import _write_stl, _write_ply
    _write_stl(out_dir / "room.stl", V, F)
    _write_ply(out_dir / "room.ply", V, np.zeros_like(V), F)
    print(f"[final] 导出: {out_dir / 'room.stl'}（{len(F)} 三角）", flush=True)
    # 渲染（Open3D offscreen，实体）
    import tempfile, shutil
    tmp = Path(tempfile.gettempdir()) / "final_render"; tmp.mkdir(exist_ok=True)
    shutil.copy2(out_dir / "room.stl", tmp / "room.stl")
    m = o3d.io.read_triangle_mesh(str(tmp / "room.stl"))
    m.compute_vertex_normals(); m.paint_uniform_color([0.82, 0.84, 0.88])
    D = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float64)
    m.transform(D)
    bbox = m.get_axis_aligned_bounding_box(); c = np.asarray(bbox.get_center())
    extent = float(bbox.get_extent().max())
    r = o3d.visualization.rendering.OffscreenRenderer(1400, 1400)
    mat = o3d.visualization.rendering.MaterialRecord(); mat.shader = "defaultLit"; mat.base_color = [0.82, 0.84, 0.88, 1.0]
    r.scene.add_geometry("m", m, mat); r.scene.set_background([0.05, 0.05, 0.08, 1.0])
    try:
        r.scene.scene.set_sun_light([0.3, -0.6, -0.7], [1, 1, 1], 80000); r.scene.scene.enable_sun_light(True)
    except Exception:
        pass
    for name, dd in {"iso": np.array([0.8, 0.5, 0.8]), "front": np.array([0.1, 0.25, 1.0]), "top": np.array([0.01, 1.0, 0.01])}.items():
        eye = c + dd / np.linalg.norm(dd) * extent * 1.5
        r.scene.camera.look_at(eye, c, [0.0, 1.0, 0.0])
        o3d.io.write_image(str(out_dir / f"render_{name}.png"), r.render_to_image())
        print("rendered:", name, flush=True)
    stats = dict(frames=n_used, verts=int(len(V)), tris=int(len(F)), voxel=voxel)
    (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[final] 完成: {out_dir} | {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
