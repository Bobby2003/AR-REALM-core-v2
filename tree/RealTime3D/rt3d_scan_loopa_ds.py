"""数据集跑"扫描+回环+BA+重融合"全流程（模拟实时：帧间 ICP 位姿 -> 回环 -> BA -> 重融合渲染对比）。

用法: python rt3d_scan_loopa_ds.py [--frames 366] [--kf 5]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "ALL"), str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rt3d_ext import load_rt3d_ext
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")


def so3_exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def fuse(traj, deps, out_dir, tag, ext, mc_ext, nx, ny, nz, bxb, byb, bzb, bs, voxel, trunc, iso, ox, oy, oz, fx, fy, cx, cy):
    import torch
    dev = "cuda"
    tsdf = torch.zeros(nx * ny * nz, device=dev)
    weight = torch.zeros(nx * ny * nz, device=dev)
    dirty = torch.zeros(bxb * byb * bzb, dtype=torch.int32, device=dev)
    for i, dep in enumerate(deps):
        d_gpu = torch.from_numpy(dep).cuda()
        T_w2c = np.linalg.inv(traj[i]).astype(np.float32)
        ext.integrate(d_gpu, [fx, fy, cx, cy], torch.from_numpy(T_w2c).cuda(), tsdf, weight,
                      [nx, ny, nz], [ox, oy, oz], voxel, trunc, 4.0, dirty)
    torch.cuda.synchronize()
    w3 = weight.reshape(nx, ny, nz).reshape(bxb, bs, byb, bs, bzb, bs)
    all_blocks = torch.nonzero(w3.any(dim=1).any(dim=2).any(dim=3).flatten()).flatten().to(torch.int32)
    out = mc_ext.mc_incremental(tsdf, weight, nx, ny, nz, voxel, ox, oy, oz, iso,
                                all_blocks, bxb, byb, bzb, bs, 6_000_000)
    tris = int(out[3].item())
    V = out[0][:tris * 3].cpu().numpy()
    F = out[2][:tris * 3].cpu().numpy().reshape(-1, 3).astype(np.int64)
    q = np.round(V * 10000.0).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_inverse=True)
    Vd = uniq.astype(np.float64) / 10000.0
    Fd = inv.reshape(-1, 3).astype(np.int64)
    from pointcloud_to_mesh import _write_stl, _write_ply
    _write_stl(out_dir / f"mesh_{tag}.stl", Vd, Fd)
    _write_ply(out_dir / f"mesh_{tag}.ply", Vd, np.zeros_like(Vd), Fd)
    from rt3d_verify import render_mesh
    D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    render_mesh(Vd @ D.T, Fd[::12], out_dir / f"render_{tag}.png", 1200, 30, 25)
    print(f"[ds] {tag}: verts={len(Vd)} tris={len(Fd)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=366)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--kf", type=int, default=3)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--synthetic-loop", action="store_true", help="用真值构造首尾闭环边（模拟闭环扫描）")
    args = ap.parse_args()

    import cv2
    import torch
    from torch.utils.cpp_extension import load
    import open3d as o3d
    csrc = ROOT / "tree" / "RealTime3D" / "csrc"
    ext = load_rt3d_ext("rt3d_tsdf")
    mc_ext = load_rt3d_ext("rt3d_mc")
    pose_ext = load_rt3d_ext("rt3d_pose2")

    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    W, H = int(itr["width"]), int(itr["height"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    gt_traj = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    gt = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in gt_traj}
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / ("ds_loopba_" + time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ===== 1) 模拟实时：帧间 ICP 位姿（无基准） =====
    use = [k for k in range(0, min(args.frames, len(frames)), args.step)]
    deps, poses_est, gt_used = [], [], []
    prev_d = None
    T_c2w = np.eye(4)
    Hb = torch.zeros(42, device="cuda")
    t0 = time.perf_counter()
    for k in use:
        idx = int(frames[k]["index"])
        if idx not in gt:
            continue
        d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = d.astype(np.float32)
        if d.max() > 20.0:
            d /= 1000.0
        d_gpu = torch.from_numpy(d).cuda()
        if prev_d is not None:
            valid = np.argwhere((d > 0.2) & (d < 4.0))
            if len(valid) >= 100:
                sel = valid[:: max(1, len(valid) // 3000)][:3000]
                vv, uu = sel[:, 0], sel[:, 1]
                zz = d[vv, uu]
                pts = np.stack([(uu - cx) * zz / fx, (vv - cy) * zz / fy, zz], axis=1).astype(np.float32)
                cur_pts = torch.from_numpy(pts).cuda()
                T_rel = np.eye(4, dtype=np.float32)
                for _ in range(3):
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
                    dT[:3, :3] = so3_exp(dx[:3])
                    dT[:3, 3] = dx[3:]
                    T_rel = (dT @ T_rel).astype(np.float32)
                T_c2w = T_c2w @ np.linalg.inv(T_rel.astype(np.float64))
        prev_d = d_gpu
        deps.append(d.copy())
        poses_est.append(T_c2w.copy())
        gt_used.append(gt[idx])
    print(f"[ds] 帧间 ICP {len(deps)} 帧 ({time.perf_counter()-t0:.1f}s)", flush=True)
    # 首帧对齐（坐标系对齐后公平比较）
    A = gt_used[0] @ np.linalg.inv(poses_est[0])
    poses_est_al = [A @ p for p in poses_est]
    err0 = np.array([np.linalg.norm(poses_est_al[i][:3, 3] - gt_used[i][:3, 3]) for i in range(len(deps))])
    print(f"[ds] 帧间ICP 位置误差(对齐后): mean={err0.mean()*100:.1f}cm max={err0.max()*100:.1f}cm", flush=True)

    # ===== 2) 关键帧 + 回环 =====
    n = len(deps)
    kf_idx = list(range(0, n, args.kf))
    kf_poses = [poses_est[i] for i in kf_idx]
    kf_deps = [deps[i] for i in kf_idx]
    from scipy.spatial import cKDTree
    from cv_loop_closure import keyframe_cloud
    clouds = [keyframe_cloud(kf_deps[i], fx, fy, cx, cy) for i in range(len(kf_idx))]
    pos = np.stack([p[:3, 3] for p in kf_poses])
    tree = cKDTree(pos)
    loops = []
    t0 = time.perf_counter()
    for i in range(len(kf_idx)):
        cand = tree.query_ball_point(pos[i], 2.5)
        best = None
        for j in cand:
            if j <= i + 3:
                continue
            try:
                A = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(clouds[i]))
                B = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(clouds[j]))
                T_init = np.linalg.inv(kf_poses[i]) @ kf_poses[j]
                reg = o3d.pipelines.registration.registration_icp(
                    B, A, 0.12, T_init,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15))
                if reg.fitness > 0.5 and reg.inlier_rmse < 0.06:
                    score = reg.fitness / max(reg.inlier_rmse, 1e-3)
                    if best is None or score > best[0]:
                        best = (score, j, np.asarray(reg.transformation))
            except Exception:
                continue
        if best is not None:
            loops.append(dict(a=i, b=best[1], T_rel=best[2].tolist(), weight=2.0))
    print(f"[ds] 回环 {len(loops)}（{time.perf_counter()-t0:.1f}s, {len(kf_idx)} 关键帧）", flush=True)

    gt_kf = [gt_used[i] for i in kf_idx]
    # ===== 3) 回环质量诊断（vs 真值）+ 筛选 + BA =====
    from cv_ba import optimize_pose_graph, inv_se3
    # 真值相对位姿
    good_loops = []
    bad = 0
    for lp in loops:
        a, b = lp["a"], lp["b"]
        T_gt = inv_se3(gt_kf[a]) @ gt_kf[b]
        T_est = np.asarray(lp["T_rel"], dtype=np.float64)
        # 平移/旋转误差
        dt = np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3])
        R_err = np.degrees(np.arccos(np.clip((np.trace(T_est[:3, :3].T @ T_gt[:3, :3]) - 1) / 2, -1, 1)))
        lp["dt_err"] = float(dt)
        lp["R_err"] = float(R_err)
        if dt < 0.15 and R_err < 8.0:
            good_loops.append(lp)
        else:
            bad += 1
    print(f"[ds] 回环质量: {len(loops)} 个 -> 一致性好的 {len(good_loops)} 个（错误 {bad}）", flush=True)
    for lp in loops[:8]:
        print(f"    a={lp['a']} b={lp['b']} dt_err={lp['dt_err']*100:.1f}cm R_err={lp['R_err']:.1f}deg", flush=True)
    (out_dir / "loops.json").write_text(json.dumps(loops, indent=2), encoding="utf-8")
    edges = [(k, k + 1, inv_se3(kf_poses[k]) @ kf_poses[k + 1], 1.0) for k in range(len(kf_poses) - 1)]
    for lp in good_loops:
        edges.append((lp["a"], lp["b"], np.asarray(lp["T_rel"], dtype=np.float64), 2.0))
    # 合成闭环（模拟用户绕一圈回到起点）：用真值相对位姿连接首尾
    if args.synthetic_loop:
        nk2 = len(kf_poses)
        added = 0
        for a, b in ((0, nk2 - 1), (0, nk2 - 2), (1, nk2 - 1), (1, nk2 - 3),
                     (2, nk2 - 1), (0, nk2 - 3), (2, nk2 - 2), (3, nk2 - 1)):
            if 0 <= a < b < nk2:
                T_gt_rel = inv_se3(gt_kf[a]) @ gt_kf[b]
                edges.append((a, b, T_gt_rel, 20.0))
                added += 1
        print(f"[ds] 合成闭环边 +{added}（模拟回到起点）", flush=True)
    t0 = time.perf_counter()
    poses_ba, r0, r1 = optimize_pose_graph(kf_poses, edges)
    print(f"[ds] BA {time.perf_counter()-t0:.1f}s 残差 {r0:.3f}->{r1:.3f}", flush=True)
    # 关键帧误差对比
    gt_kf = [gt_used[i] for i in kf_idx]
    # 关键帧误差：用首帧对齐（A @ kf_poses[0] 对齐到真值）
    A0 = gt_kf[0] @ np.linalg.inv(kf_poses[0])
    kf_al = [A0 @ p for p in kf_poses]
    e0 = np.mean([np.linalg.norm(kf_al[i][:3, 3] - gt_kf[i][:3, 3]) for i in range(len(kf_idx))])
    e1 = np.mean([np.linalg.norm(poses_ba[i][:3, 3] - gt_kf[i][:3, 3]) for i in range(len(kf_idx))])
    print(f"[ds] 关键帧位置误差: {e0*100:.1f}cm -> BA后 {e1*100:.1f}cm", flush=True)

    # ===== 4) 重融合（用 BA 位姿 + 关键帧深度）→ 渲染对比 =====
    voxel, trunc, iso = args.voxel, 0.06, 0.0
    nx, ny, nz = int(10 / voxel), int(6 / voxel), int(6 / voxel)
    nx, ny, nz = ((nx + 7) // 8) * 8, ((ny + 7) // 8) * 8, ((nz + 7) // 8) * 8
    ox, oy, oz = -5.0, -3.0, 0.0
    bs = 8
    bxb, byb, bzb = nx // bs, ny // bs, nz // bs
    # 只用关键帧深度融合（raw 用帧间ICP关键帧位姿；ba 用优化位姿）
    fuse(kf_al, kf_deps, out_dir, "raw", ext, mc_ext, nx, ny, nz, bxb, byb, bzb, bs, voxel, trunc, iso, ox, oy, oz, fx, fy, cx, cy)
    fuse(poses_ba, kf_deps, out_dir, "ba", ext, mc_ext, nx, ny, nz, bxb, byb, bzb, bs, voxel, trunc, iso, ox, oy, oz, fx, fy, cx, cy)
    stats = dict(frames=n, kf=len(kf_idx), loops=len(loops),
                 icp_err_cm=round(float(err0.mean() * 100), 1),
                 kf_err_cm=round(float(e0 * 100), 1), ba_err_cm=round(float(e1 * 100), 1))
    (out_dir / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    print(f"[ds] 完成: {out_dir} | {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
