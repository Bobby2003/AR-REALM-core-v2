"""数据集完整重建 -> 完整房间 STL（含后处理去碎片/平滑 + LOD 简化）。

用法: python ds_full_stl.py [--step 2] [--voxel 0.02] [--lod 500000]
输出: output/ds_full_<ts>/ full.stl (完整) + clean.stl (后处理) + lod.stl (LOD) + render_*.png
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--lod", type=int, default=500000)
    args = ap.parse_args()

    import cv2
    import torch
    from pointcloud_to_mesh import _write_stl, _write_ply
    from rt3d_postprocess import _remove_small_components, _laplacian_smooth, _vertex_normals
    from rt3d_verify import render_mesh

    tsdf_ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("ds_full_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    voxel, trunc, iso = args.voxel, 0.06, 0.0
    nx, ny, nz = int(10 / voxel), int(6 / voxel), int(6 / voxel)
    nx, ny, nz = ((nx + 7) // 8) * 8, ((ny + 7) // 8) * 8, ((nz + 7) // 8) * 8
    ox, oy, oz = -5.0, -3.0, 0.0
    dev = "cuda"
    tsdf = torch.zeros(nx * ny * nz, device=dev)
    weight = torch.zeros(nx * ny * nz, device=dev)
    bs = 8
    bxb, byb, bzb = nx // bs, ny // bs, nz // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device=dev)
    K = [fx, fy, cx, cy]
    n_used = 0
    t0 = time.perf_counter()
    for k in range(0, len(frames), args.step):
        idx = int(frames[k]["index"])
        if idx not in poses:
            continue
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20.0:
            d /= 1000.0
        dep_gpu = torch.from_numpy(d).cuda()
        T_w2c = np.linalg.inv(poses[idx]).astype(np.float32)
        tsdf_ext.integrate(dep_gpu, K, torch.from_numpy(T_w2c).cuda(), tsdf, weight,
                           [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
        n_used += 1
    torch.cuda.synchronize()
    print(f"[full] 融合 {n_used} 帧 ({time.perf_counter()-t0:.1f}s)", flush=True)

    w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
    all_blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
    print(f"[full] {int(all_blocks.numel())} 块", flush=True)
    t0 = time.perf_counter()
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                all_blocks, bxb, byb, bzb, bs, 12_000_000)
    torch.cuda.synchronize()
    tris = int(out[3].item())
    print(f"[full] MC: {tris} 三角 ({(time.perf_counter()-t0)*1000:.0f}ms)", flush=True)
    V = out[0][:tris * 3].cpu().numpy().astype(np.float64)
    F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
    q = np.round(V * 10000.0).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    V = uniq / 10000.0
    F = inv.reshape(-1, 3).astype(np.int64)
    print(f"[full] 去重: verts={len(V)} tris={len(F)}", flush=True)
    _write_stl(out_dir / "full.stl", V, F)
    print(f"[full] 导出 full.stl ({len(F)} 三角)", flush=True)

    # 后处理：去碎片 + 平滑
    t0 = time.perf_counter()
    V2, F2 = _remove_small_components(V, F, 300)
    V2 = _laplacian_smooth(V2, F2, 2)
    print(f"[full] 后处理: verts={len(V2)} tris={len(F2)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    Vn = _vertex_normals(V2, F2)
    _write_stl(out_dir / "clean.stl", V2, F2)
    _write_ply(out_dir / "clean.ply", V2, Vn, F2)
    print(f"[full] 导出 clean.stl / clean.ply", flush=True)

    # LOD 简化
    if len(F2) > args.lod:
        try:
            import open3d as o3d
            m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V2), o3d.utility.Vector3iVector(F2))
            m.compute_vertex_normals()
            out_m = m.simplify_quadric_decimation(args.lod)
            V3 = np.asarray(out_m.vertices)
            F3 = np.asarray(out_m.triangles).astype(np.int64)
            _write_stl(out_dir / "lod.stl", V3, F3)
            print(f"[full] LOD: {len(F3)} 三角 -> lod.stl", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[full] LOD 失败: {exc!r}", flush=True)

    # 渲染（Y-up 显示）
    D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    Fdraw = F2[::16]
    render_mesh(V2 @ D.T, Fdraw, out_dir / "render_full.png", 1200, 30, 25)
    render_mesh(V2 @ D.T, Fdraw, out_dir / "render_front.png", 1200, 0, 10)
    stats = dict(frames=n_used, tris_raw=int(len(F)), tris_clean=int(len(F2)), verts_clean=int(len(V2)))
    (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[full] 完成: {out_dir} | {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
