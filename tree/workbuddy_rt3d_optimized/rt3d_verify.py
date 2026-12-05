"""RT3D 数据集验证：离线完整房间 → mesh → numpy 渲染（正交投影+深度缓冲，稳定出图）。

用法: python rt3d_verify.py [--frames 150] [--voxel 0.02]
输出: tree/RealTime3D/output/verify_<ts>/ mesh.stl/ply + render_*.png + stats.json
"""
from __future__ import annotations
from rt3d_ext import load_rt3d_ext
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


def render_mesh(verts, faces, out_png, size=1200, yaw_deg=30, pitch_deg=25, stride=4):
    """numpy/cv2 点云投影渲染（顶点批量投影 + 深度着色，快速可靠）。"""
    import cv2
    V = verts.copy()
    c = V.mean(axis=0)
    Vc = V - c
    span = float(np.ptp(Vc, axis=0).max())
    scale = (size * 0.42) / max(span, 1e-6)
    ya = np.radians(yaw_deg)
    pa = np.radians(pitch_deg)
    Ry = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pa), -np.sin(pa)], [0, np.sin(pa), np.cos(pa)]])
    Ve = V[::stride]
    Vr = ((Ve - c) @ Ry.T) @ Rx.T
    px = (Vr[:, 0] * scale + size / 2).astype(np.int32)
    py = (-Vr[:, 1] * scale + size / 2).astype(np.int32)
    pz = Vr[:, 2]
    ok = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    px, py, pz = px[ok], py[ok], pz[ok]
    # 深度伪色（近亮远暗）
    zn = (pz - pz.min()) / max(float(np.ptp(pz)), 1e-6)
    col = (40 + 200 * (1.0 - zn)).astype(np.uint8)
    img = np.zeros((size, size, 3), np.uint8)
    img[py, px] = np.stack([col, col, col], axis=1)
    cv2.imencode(".png", img)[1].tofile(str(out_png))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=731)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--step", type=int, default=2)
    args = ap.parse_args()

    import cv2
    import torch
    from torch.utils.cpp_extension import load
    csrc = ROOT / "tree" / "RealTime3D" / "csrc"
    tsdf_ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    W, H = int(itr["width"]), int(itr["height"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    out_dir = Path(__file__).resolve().parent / "output" / ("verify_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    voxel, trunc, iso = args.voxel, 0.06, 0.0
    def pad8(v):
        return ((int(v) + 7) // 8) * 8
    nx, ny, nz = pad8(10 / voxel), pad8(6 / voxel), pad8(6 / voxel)
    ox, oy, oz = -5.0, -3.0, 0.0
    dev = "cuda"
    tsdf = torch.zeros(nx * ny * nz, device=dev)
    weight = torch.zeros(nx * ny * nz, device=dev)
    bs = 8
    bxb, byb, bzb = (nx + bs - 1) // bs, (ny + bs - 1) // bs, (nz + bs - 1) // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device=dev)
    K = [fx, fy, cx, cy]
    n_used = 0
    t0 = time.perf_counter()
    for k in range(min(args.frames, len(frames))):
        if k % args.step:
            continue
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
    t_integ = time.perf_counter() - t0
    print(f"[verify] integrate {n_used} 帧 ({t_integ:.1f}s)", flush=True)
    w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
    block_any = w3.any(dim=1).any(dim=2).any(dim=3).flatten()
    all_blocks = torch.nonzero(block_any).flatten().to(torch.int32)
    print(f"[verify] {int(all_blocks.numel())} 块", flush=True)
    t0 = time.perf_counter()
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                all_blocks, bxb, byb, bzb, bs, 5_000_000)
    torch.cuda.synchronize()
    tris = int(out[3].item())
    print(f"[verify] 全量 MC: {tris} 三角 ({(time.perf_counter()-t0)*1000:.0f}ms)", flush=True)
    V = out[0][:tris * 3].cpu().numpy()
    Nraw = out[1][:tris * 3].cpu().numpy()  # [workbuddy-fix] MC 核计算的中心差分法线
    F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
    # 顶点去重（法线取各重复顶点均值）
    q = np.round(V * 10000.0).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    Vd = uniq.astype(np.float64) / 10000.0
    Fd = inv.reshape(-1, 3).astype(np.int64)
    Nsum = np.zeros((len(uniq), 3), dtype=np.float64)
    np.add.at(Nsum, inv, Nraw)
    cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    Vn = Nsum / np.maximum(cnt[:, None], 1.0)
    nlen = np.linalg.norm(Vn, axis=1, keepdims=True)
    Vn = Vn / np.maximum(nlen, 1e-8)
    print(f"[verify] 去重: verts={len(Vd)} tris={len(Fd)} | 法线非零率={(nlen.ravel()>0.5).mean()*100:.1f}%", flush=True)
    # 导出
    sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))
    from pointcloud_to_mesh import _write_stl, _write_ply
    _write_stl(out_dir / "mesh.stl", Vd, Fd)
    _write_ply(out_dir / "mesh.ply", Vd, Vn, Fd)
    # 渲染 3 视角（Y-up：世界 Y 下 -> 显示 Y 上）
    D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    Vshow = Vd @ D.T
    Fdraw = Fd[::12]  # 渲染下采样（视觉足够）
    print(f"[verify] 渲染三角: {len(Fdraw)}", flush=True)
    for name, yaw, pitch in (("iso", 30, 25), ("front", 0, 10), ("side", 90, 15)):
        render_mesh(Vshow, Fdraw, out_dir / f"render_{name}.png", 1200, yaw, pitch)
        print(f"[verify] render_{name}.png", flush=True)
    stats = dict(frames=n_used, integ_s=round(t_integ, 1), tris=int(len(Fd)), verts=int(len(Vd)))
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[verify] 完成: {out_dir} | {json.dumps(stats)}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
