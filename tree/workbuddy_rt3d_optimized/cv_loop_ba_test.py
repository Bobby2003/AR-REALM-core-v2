"""集成验证：回环 + BA 修复帧间 ICP 漂移（模拟）-> 融合 -> 渲染。

流程：
1. 真值轨迹（bench_traj2）
2. 模拟估计轨迹 = 真值 + 累积漂移（帧间 ICP 特性）
3. 回环边（loops.json + 真值相对位姿）-> cv_ba 优化
4. 优化前后误差对比 + 融合渲染对比
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))
from rt3d_ext import load_rt3d_ext


def so3_exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def merge_fuse(traj, ds, out_dir, tag):
    """用轨迹融合（CUDA TSDF + MC）-> 渲染。返回 stats。"""
    import cv2
    import torch
    from torch.utils.cpp_extension import load
    csrc = ROOT / "tree" / "RealTime3D" / "csrc"
    tsdf_ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    voxel, trunc, iso = 0.02, 0.06, 0.0
    nx, ny, nz = int(10 / voxel), int(6 / voxel), int(6 / voxel)
    nx, ny, nz = ((nx + 7) // 8) * 8, ((ny + 7) // 8) * 8, ((nz + 7) // 8) * 8
    ox, oy, oz = -5.0, -3.0, 0.0
    dev = "cuda"
    tsdf = torch.zeros(nx * ny * nz, device=dev)
    weight = torch.zeros(nx * ny * nz, device=dev)
    bs = 8
    bxb, byb, bzb = nx // bs, ny // bs, nz // bs
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device=dev)
    n_used = 0
    for k in range(0, len(frames), 2):
        if k >= len(traj):
            break
        idx = int(frames[k]["index"])
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20.0:
            d /= 1000.0
        dep_gpu = torch.from_numpy(d).cuda()
        T_w2c = np.linalg.inv(traj[k]).astype(np.float32)
        tsdf_ext.integrate(dep_gpu, [fx, fy, cx, cy], torch.from_numpy(T_w2c).cuda(),
                           tsdf, weight, [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
        n_used += 1
    torch.cuda.synchronize()
    w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
    all_blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                all_blocks, bxb, byb, bzb, bs, 6_000_000)
    torch.cuda.synchronize()
    tris = int(out[3].item())
    V = out[0][:tris * 3].cpu().numpy()
    F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
    q = np.round(V * 10000.0).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    Vd = uniq.astype(np.float64) / 10000.0
    Fd = inv.reshape(-1, 3).astype(np.int64)
    out_p = out_dir / f"mesh_{tag}.ply"
    from pointcloud_to_mesh import _write_stl, _write_ply
    _write_ply(out_p, Vd, np.zeros_like(Vd), Fd)
    from rt3d_verify import render_mesh
    D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    render_mesh(Vd @ D.T, Fd[::12], out_dir / f"render_{tag}.png", 1200, 30, 25)
    print(f"[test] {tag}: {n_used} 帧, verts={len(Vd)}, tris={len(Fd)} -> {out_dir}", flush=True)
    return dict(frames=n_used, verts=len(Vd), tris=len(Fd))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loops", default=None)
    ap.add_argument("--drift", type=float, default=0.01, help="每帧漂移噪声（m）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from cv_ba import optimize_pose_graph, inv_se3, so3_exp as ba_so3
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj_raw = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    poses_gt = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj_raw}
    # 只取使用的帧（step2）
    kf_idx = [int(frames[k]["index"]) for k in range(0, len(frames), 2)]
    gt = [poses_gt[i] for i in kf_idx if i in poses_gt]
    print(f"[test] {len(gt)} 帧（step2）", flush=True)
    # 模拟漂移（每帧累积小旋转/平移误差）
    rng = np.random.default_rng(7)
    est = []
    d = np.zeros(6)
    for T in gt:
        d += rng.normal(0, args.drift, 6)
        dT = np.eye(4)
        dT[:3, :3] = so3_exp(d)
        est.append(dT @ T)
    # 回环边（用真值相对位姿 + 噪声）
    loops = json.loads(Path(args.loops).read_text(encoding="utf-8")) if args.loops else []
    idx_of = {idx: i for i, idx in enumerate(kf_idx)}
    edges = []
    for k in range(len(est) - 1):
        edges.append((k, k + 1, inv_se3(est[k]) @ est[k + 1], 1.0))
    for lp in loops:
        a, b = int(lp["a"]), int(lp["b"])
        if a not in idx_of or b not in idx_of:
            continue
        ia, ib = idx_of[a], idx_of[b]
        T_rel_gt = inv_se3(gt[ia]) @ gt[ib]
        edges.append((ia, ib, T_rel_gt, 2.0))
    print(f"[test] 边: {len(edges)}（回环 {len(edges)-len(est)+1}）", flush=True)
    t0 = time.perf_counter()
    poses_opt, r0, r1 = optimize_pose_graph(est, edges)
    print(f"[test] BA {time.perf_counter()-t0:.1f}s 残差 {r0:.3f}->{r1:.3f}", flush=True)
    # 误差
    def pos_err(ps):
        return np.array([np.linalg.norm(ps[i][:3, 3] - gt[i][:3, 3]) for i in range(min(len(ps), len(gt)))])
    e0, e1 = pos_err(est), pos_err(poses_opt)
    print(f"[test] 位置误差 漂移={e0.mean()*100:.1f}cm -> BA后={e1.mean()*100:.1f}cm", flush=True)
    out_dir = Path(args.out) if args.out else (ROOT / "tree" / "RealTime3D" / "output" / ("loop_ba_" + time.strftime("%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)
    merge_fuse(est, ds, out_dir, "drift")
    merge_fuse(poses_opt, ds, out_dir, "ba")
    stats = dict(frames=len(est), loops=len(edges) - (len(est) - 1),
                 drift_err_cm=round(float(e0.mean() * 100), 1),
                 ba_err_cm=round(float(e1.mean() * 100), 1))
    (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[test] 完成: {out_dir} | {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
