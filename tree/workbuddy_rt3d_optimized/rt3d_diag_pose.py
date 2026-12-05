"""诊断：数据集模拟 rt3d_live 位姿逻辑（帧间 ICP，无基准轨迹）-> 融合 -> 渲染，验证漂移/碎片根因。

用法: python rt3d_diag_pose.py [--frames 366] [--mode inter | f2m]
"""
from __future__ import annotations
from rt3d_ext import load_rt3d_ext
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


def so3exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=366)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--mode", default="inter", choices=("inter", "f2m"))
    ap.add_argument("--pts", type=int, default=3000)
    ap.add_argument("--icp-iters", type=int, default=3)
    args = ap.parse_args()

    import cv2
    import torch
    from torch.utils.cpp_extension import load
    csrc = ROOT / "tree" / "RealTime3D" / "csrc"
    tsdf_ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    pose_ext = load_rt3d_ext("rt3d_pose2")
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    W, H = int(itr["width"]), int(itr["height"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    poses_gt = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("diag_" + args.mode + "_" + time.strftime("%Y%m%d_%H%M%S"))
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
    Hb = torch.zeros(42, device=dev)
    prev_d = None
    T_c2w = np.eye(4)
    n = 0
    traj_est = []
    t0 = time.perf_counter()
    # f2m：地图点云（世界系累积）
    import open3d as o3d
    map_pcd = o3d.geometry.PointCloud()
    map_pts = np.zeros((0, 3))
    f2m_times = []
    for k in range(min(args.frames, len(frames))):
        if k % args.step:
            continue
        idx = int(frames[k]["index"])
        if idx not in poses_gt:
            continue
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20.0:
            d /= 1000.0
        dep_gpu = torch.from_numpy(d).cuda()
        # 位姿
        if args.mode == "f2m" and len(map_pts) > 1000:
            # frame-to-model：当前帧点云 -> 世界（预测位姿）-> ICP vs 地图
            t_f2m = time.perf_counter()
            valid = np.argwhere((d > 0.2) & (d < 4.0))
            if len(valid) >= 100:
                sel = valid[:: max(1, len(valid) // args.pts)][: args.pts]
                vv, uu = sel[:, 0], sel[:, 1]
                zz = d[vv, uu]
                cur_pts_h = np.stack([(uu - cx) * zz / fx, (vv - cy) * zz / fy, zz], axis=1)
                # 世界系（预测位姿）
                pred = T_c2w
                world_pts = cur_pts_h @ pred[:3, :3].T + pred[:3, 3]
                src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(world_pts))
                tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(map_pts))
                try:
                    reg = o3d.pipelines.registration.registration_icp(
                        src, tgt, 0.15, np.eye(4),
                        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20))
                    if reg.fitness > 0.3:
                        T_c2w = np.asarray(reg.transformation) @ T_c2w
                except Exception:
                    pass
            f2m_times.append((time.perf_counter() - t_f2m) * 1000)
        elif prev_d is not None:
            valid = np.argwhere((d > 0.2) & (d < 4.0))
            if len(valid) >= 100:
                sel = valid[:: max(1, len(valid) // args.pts)][: args.pts]
                vv, uu = sel[:, 0], sel[:, 1]
                zz = d[vv, uu]
                pts = np.stack([(uu - cx) * zz / fx, (vv - cy) * zz / fy, zz], axis=1).astype(np.float32)
                cur_pts = torch.from_numpy(pts).cuda()
                T_rel = np.eye(4, dtype=np.float32)
                for _ in range(args.icp_iters):
                    Hb.zero_()
                    pose_ext.icp_v2(cur_pts, prev_d, torch.from_numpy(T_rel).cuda(), fx, fy, cx, cy, Hb)
                    hb = Hb.cpu().numpy()
                    Hm = hb[:36].reshape(6, 6)
                    b = hb[36:42]
                    try:
                        dx = np.linalg.solve(Hm + np.eye(6) * 1e-4, -b)
                    except Exception:
                        dx = np.zeros(6)
                    dT = np.eye(4)
                    dT[:3, :3] = so3exp(dx[:3])
                    dT[:3, 3] = dx[3:]
                    T_rel = (dT @ T_rel).astype(np.float32)
                T_c2w = T_c2w @ np.linalg.inv(T_rel.astype(np.float64))
        T_w2c = np.linalg.inv(T_c2w).astype(np.float32)
        tsdf_ext.integrate(dep_gpu, [fx, fy, cx, cy], torch.from_numpy(T_w2c).cuda(),
                           tsdf, weight, [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
        torch.cuda.synchronize()
        # 累积地图点云（世界系，5cm 体素去重；用于 f2m）
        if args.mode == "f2m" and n % 3 == 0:
            try:
                step3 = 8
                dd = d[::step3, ::step3]
                yy, xx = np.mgrid[0:H:step3, 0:W:step3]
                msk = (dd > 0.2) & (dd < 4.0)
                if msk.any():
                    z3 = dd[msk]
                    pc3 = np.stack([(xx[msk] - cx) * z3 / fx, (yy[msk] - cy) * z3 / fy, z3], axis=1)
                    pw = pc3 @ T_c2w[:3, :3].T + T_c2w[:3, 3]
                    map_pts = np.vstack([map_pts, pw])
                    if len(map_pts) > 200000:
                        # 体素下采样（5cm）
                        q5 = np.round(map_pts / 0.05).astype(np.int64)
                        uq, inv = np.unique(q5, axis=0, return_index=True)
                        map_pts = map_pts[inv]
            except Exception:
                pass
        prev_d = dep_gpu
        traj_est.append(T_c2w.copy())
        n += 1
    print(f"[diag] {n} 帧 integrate ({time.perf_counter()-t0:.1f}s)", flush=True)
    # 全量 MC
    w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
    all_blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                all_blocks, bxb, byb, bzb, bs, 6_000_000)
    torch.cuda.synchronize()
    tris = int(out[3].item())
    print(f"[diag] MC: {tris} 三角", flush=True)
    V = out[0][:tris * 3].cpu().numpy()
    F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
    q = np.round(V * 10000.0).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    Vd = uniq.astype(np.float64) / 10000.0
    Fd = inv.reshape(-1, 3).astype(np.int64)
    print(f"[diag] 去重: verts={len(Vd)} tris={len(Fd)}", flush=True)
    # 与基准轨迹的误差
    gt_traj = np.stack([poses_gt[frames[k]["index"]] for k in range(min(args.frames, len(frames))) if k % args.step == 0 and int(frames[k]["index"]) in poses_gt])
    m = min(len(traj_est), len(gt_traj))
    errs = np.array([np.linalg.norm(traj_est[i][:3, 3] - gt_traj[i][:3, 3]) for i in range(m)])
    print(f"[diag] 位置误差 vs 基准: mean={errs.mean()*100:.1f}cm max={errs.max()*100:.1f}cm", flush=True)
    # 导出 + 渲染
    sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))
    from pointcloud_to_mesh import _write_stl, _write_ply
    _write_stl(out_dir / "mesh.stl", Vd, Fd)
    _write_ply(out_dir / "mesh.ply", Vd, np.zeros_like(Vd), Fd)
    from rt3d_verify import render_mesh
    D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    render_mesh(Vd @ D.T, Fd[::12], out_dir / "render.png", 1200, 30, 25)
    stats = dict(mode=args.mode, frames=n, tris=len(Fd), err_mean_cm=round(float(errs.mean() * 100), 1),
                 err_max_cm=round(float(errs.max() * 100), 1),
                 f2m_ms=round(float(np.median(f2m_times)), 1) if f2m_times else 0)
    (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[diag] 完成: {out_dir} | {json.dumps(stats)}", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
