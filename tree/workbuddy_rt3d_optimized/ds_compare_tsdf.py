"""对比实验：我们的 CUDA TSDF+MC vs Open3D VoxelBlockGrid TSDF+MC（同一数据集，看差距在哪）。

用法: python ds_compare_tsdf.py
输出: output/compare_<ts>/ ours.stl / o3d.stl + 渲染图 + 统计
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
from rt3d_ext import load_rt3d_ext


def load_data(step=2):
    import cv2
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    pairs = []
    for k in range(0, len(frames), step):
        idx = int(frames[k]["index"])
        if idx not in poses:
            continue
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20:
            d /= 1000.0
        pairs.append((d, np.linalg.inv(poses[idx])))
    return pairs, itr


def render(V, F, out_png, size=1000, yaw=30, pitch=20):
    import cv2
    D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    Vs = V @ D.T
    c = Vs.mean(0); Vc = Vs - c
    span = float(np.ptp(Vc, axis=0).max())
    scale = (size * 0.42) / max(span, 1e-6)
    ya, pa = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pa), -np.sin(pa)], [0, np.sin(pa), np.cos(pa)]])
    Vr = (Vc @ Ry.T) @ Rx.T
    px = (Vr[:, 0] * scale + size / 2).astype(np.int32)
    py = (-Vr[:, 1] * scale + size / 2).astype(np.int32)
    pz = Vr[:, 2]
    fn = np.cross(Vs[F[:, 1]] - Vs[F[:, 0]], Vs[F[:, 2]] - Vs[F[:, 0]])
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fl, 1e-12)
    L = np.array([0.4, 0.6, 0.7]); L /= np.linalg.norm(L)
    shade = np.clip(fn @ L, 0.15, 1.0) * 235
    img = np.zeros((size, size, 3), np.uint8)
    zbuf = np.full((size, size), -1e9, np.float32)
    for i in np.argsort(-pz[F].mean(axis=1)):
        f = F[i]
        pts = np.stack([px[f], py[f]], axis=1)
        z = float(pz[f].mean())
        mask = np.zeros((size, size), np.uint8)
        try:
            cv2.fillConvexPoly(mask, pts, 1)
        except Exception:
            continue
        ys, xs = np.nonzero(mask)
        better = zbuf[ys, xs] < z
        if not better.any():
            continue
        ys, xs = ys[better], xs[better]
        zbuf[ys, xs] = z
        col = int(shade[i])
        img[ys, xs] = (col, col, col)
    cv2.imencode(".png", img)[1].tofile(str(out_png))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--voxel", type=float, default=0.02)
    args = ap.parse_args()
    import torch, cv2
    import open3d as o3d

    pairs, itr = load_data(args.step)
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    W, H = int(itr["width"]), int(itr["height"])
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("compare_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cmp] {len(pairs)} 帧, 体素 {args.voxel}", flush=True)

    # ===== A) 我们的 CUDA TSDF + MC =====
    tsdf_ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    voxel, trunc, iso = args.voxel, 0.06, 0.0
    nx, ny, nz = int(10 / voxel), int(6 / voxel), int(6 / voxel)
    nx, ny, nz = ((nx + 7) // 8) * 8, ((ny + 7) // 8) * 8, ((nz + 7) // 8) * 8
    ox, oy, oz = -5.0, -3.0, 0.0
    tsdf = torch.zeros(nx * ny * nz, device="cuda")
    weight = torch.zeros(nx * ny * nz, device="cuda")
    bs = 8
    bxb, byb, bzb = nx // bs, ny // bs, nz // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device="cuda")
    t0 = time.perf_counter()
    for d, T_w2c in pairs:
        tsdf_ext.integrate(torch.from_numpy(d).cuda(), [fx, fy, cx, cy], torch.from_numpy(T_w2c.astype(np.float32)).cuda(),
                           tsdf, weight, [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
    torch.cuda.synchronize()
    print(f"[cmp] 我们 integrate: {time.perf_counter()-t0:.1f}s", flush=True)
    w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
    blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso, blocks, bxb, byb, bzb, bs, 12_000_000)
    torch.cuda.synchronize()
    tris = int(out[3].item())
    V = out[0][:tris * 3].cpu().numpy(); F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
    q = np.round(V * 10000).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    Vo = uniq / 10000.0; Fo = inv.reshape(-1, 3)
    print(f"[cmp] 我们 MC: {len(Vo)} verts {len(Fo)} tris", flush=True)
    from pointcloud_to_mesh import _write_stl
    _write_stl(out_dir / "ours.stl", Vo, Fo)
    render(Vo, Fo[::100], out_dir / "ours_render.png")
    # 统计：面积/连通性（三角形邻居共享边比例）
    tri = Vo[Fo]
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    print(f"[cmp] 我们: 面积 p50={np.median(a):.2e} 退化={float((a<1e-10).mean())*100:.1f}%", flush=True)

    # ===== A2) 我们的 TSDF + skimage 全局 MC（连续表面，离线用） =====
    from skimage import measure
    vol = tsdf.cpu().numpy().reshape(nx, ny, nz)
    t0 = time.perf_counter()
    Vs, Fs, _, _ = measure.marching_cubes(vol, level=0.0, spacing=(voxel, voxel, voxel))
    Vs = Vs + np.array([ox, oy, oz], dtype=np.float64)
    Fs = Fs.astype(np.int64)
    print(f"[cmp] skimage 全局 MC: {len(Vs)} verts {len(Fs)} tris ({time.perf_counter()-t0:.1f}s)", flush=True)
    from pointcloud_to_mesh import _write_stl as _ws
    _ws(out_dir / "ours_skimage.stl", Vs, Fs)
    render(Vs, Fs[::100], out_dir / "ours_skimage_render.png")
    tri2 = Vs[Fs]
    a2 = 0.5 * np.linalg.norm(np.cross(tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0]), axis=1)
    print(f"[cmp] skimage: 面积 p50={np.median(a2):.2e} 退化={float((a2<1e-10).mean())*100:.1f}%", flush=True)

    # ===== A3) 平滑版：tsdf 3D 高斯平滑 + skimage MC =====
    from scipy.ndimage import gaussian_filter
    t0 = time.perf_counter()
    vol_s = gaussian_filter(vol.astype(np.float32), sigma=1.0)
    Vs2, Fs2, _, _ = measure.marching_cubes(vol_s, level=0.0, spacing=(voxel, voxel, voxel))
    Vs2 = Vs2 + np.array([ox, oy, oz], dtype=np.float64)
    Fs2 = Fs2.astype(np.int64)
    print(f"[cmp] 平滑版 MC: {len(Vs2)} verts {len(Fs2)} tris ({time.perf_counter()-t0:.1f}s)", flush=True)
    _ws(out_dir / "ours_smooth.stl", Vs2, Fs2)
    render(Vs2, Fs2[::100], out_dir / "ours_smooth_render.png")
    tri3 = Vs2[Fs2]
    a3 = 0.5 * np.linalg.norm(np.cross(tri3[:, 1] - tri3[:, 0], tri3[:, 2] - tri3[:, 0]), axis=1)
    print(f"[cmp] 平滑: 面积 p50={np.median(a3):.2e} 退化={float((a3<1e-10).mean())*100:.1f}%", flush=True)

    # ===== B) Open3D VoxelBlockGrid =====
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"),
        attr_dtypes=(o3d.core.float32, o3d.core.float32),
        attr_channels=((1,), (1,)),
        voxel_size=voxel, block_resolution=8, block_count=120000)
    t0 = time.perf_counter()
    for d, T_w2c in pairs:
        d_t = o3d.t.geometry.Image(o3d.core.Tensor(d))
        intr = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
        T = o3d.core.Tensor(T_w2c, dtype=o3d.core.float64)
        # Open3D 0.19: 先计算 block_coords 再 integrate
        block_coords = vbg.compute_unique_block_coordinates(d_t, intr, T, 1.0, 4.0, trunc / voxel)
        vbg.integrate(block_coords, d_t, intr, T, 1.0, 4.0, trunc / voxel)
    print(f"[cmp] Open3D integrate: {time.perf_counter()-t0:.1f}s", flush=True)
    t0 = time.perf_counter()
    mesh = vbg.extract_triangle_mesh()
    print(f"[cmp] Open3D MC: {time.perf_counter()-t0:.1f}s", flush=True)
    Vo3 = np.asarray(mesh.vertex.positions.numpy())
    Fo3 = np.asarray(mesh.triangle.indices.numpy()).astype(np.int64)
    print(f"[cmp] Open3D: {len(Vo3)} verts {len(Fo3)} tris", flush=True)
    if len(Fo3) > 0:
        _write_stl(out_dir / "o3d.stl", Vo3, Fo3)
        render(Vo3, Fo3[::100], out_dir / "o3d_render.png")
        tri = Vo3[Fo3]
        a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        print(f"[cmp] Open3D: 面积 p50={np.median(a):.2e} 退化={float((a<1e-10).mean())*100:.1f}%", flush=True)
    stats = dict(frames=len(pairs), ours_tris=int(len(Fo)), o3d_tris=int(len(Fo3)))
    (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[cmp] 完成: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
