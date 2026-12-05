"""CV-31 FPFH 描述子 + GEO-13 RANSAC 回环检测。

用法: python cv_loop_closure.py [--dataset ...] [--traj bench_traj2/traj.json]
输出: output/loops_<ts>.json（回环边：a,b,T_rel,weight）
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def keyframe_cloud(depth: np.ndarray, fx, fy, cx, cy, stride=6, max_pts=4000):
    d = depth[::stride, ::stride]
    H, W = depth.shape
    yy, xx = np.mgrid[0:H:stride, 0:W:stride]
    m = (d > 0.2) & (d < 4.0)
    if m.sum() < 200:
        return None
    z = d[m]
    pc = np.stack([(xx[m] - cx) * z / fx, (yy[m] - cy) * z / fy, z], axis=1).astype(np.float64)
    if len(pc) > max_pts:
        pc = pc[:: max(1, len(pc) // max_pts)]
    return pc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "temp" / "research_data" / "dataset_20261116_195550"))
    ap.add_argument("--traj", default=str(ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json"))
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--max-dist", type=float, default=1.2)
    ap.add_argument("--gap", type=int, default=30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import cv2
    import open3d as o3d
    ds = Path(args.dataset)
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = itr["fx"], itr["fy"], itr["cx"], itr["cy"]
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads(Path(args.traj).read_text(encoding="utf-8"))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}

    out_dir = ROOT / "tree" / "RealTime3D" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = Path(args.out) if args.out else (out_dir / ("loops_" + time.strftime("%Y%m%d_%H%M%S") + ".json"))

    # 关键帧：每 step 帧
    kf = []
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
        pc = keyframe_cloud(d, fx, fy, cx, cy)
        if pc is None:
            continue
        kf.append(dict(index=idx, pose=poses[idx], pts=pc))
    print(f"[loop] 关键帧 {len(kf)}", flush=True)

    # ===== 回环检测（FPFH 预计算 + 位置 KDTree + ICP 验证 + 每帧最佳） =====
    from scipy.spatial import cKDTree
    t0 = time.perf_counter()
    # 预计算每关键帧点云/法线/FPFH
    clouds, fpfhs, pcds = [], [], []
    radius = 0.1
    for k in kf:
        P = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(k["pts"]))
        P.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=16))
        f = o3d.pipelines.registration.compute_fpfh_feature(
            P, o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=64))
        pcds.append(P)
        fpfhs.append(np.asarray(f.data).T)  # (N,33)
    pos = np.stack([k["pose"][:3, 3] for k in kf])
    pos_tree = cKDTree(pos)
    print(f"[loop] FPFH 预计算 {len(kf)} 关键帧 ({time.perf_counter()-t0:.1f}s)", flush=True)
    loops = []
    t1 = time.perf_counter()
    for i in range(len(kf)):
        # 位置候选（<max_dist 且 gap 外）
        cand = pos_tree.query_ball_point(pos[i], args.max_dist)
        best = None
        for j in cand:
            if j <= i + args.gap:
                continue
            try:
                T_init = np.linalg.inv(kf[i]["pose"]) @ kf[j]["pose"]
                reg = o3d.pipelines.registration.registration_icp(
                    pcds[j], pcds[i], 0.12, T_init,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15))
                if reg.fitness > 0.35 and reg.inlier_rmse < 0.08:
                    score = reg.fitness / max(reg.inlier_rmse, 1e-3)
                    if best is None or score > best[0]:
                        best = (score, j, np.asarray(reg.transformation),
                                float(reg.fitness), float(reg.inlier_rmse))
            except Exception:
                continue
        if best is not None:
            loops.append(dict(a=int(kf[i]["index"]), b=int(kf[best[1]]["index"]),
                              T_rel=best[2].tolist(), fitness=best[3], rmse=best[4], weight=2.0))
        if (i + 1) % 20 == 0:
            print(f"[loop] {i+1}/{len(kf)} 关键帧 -> {len(loops)} 回环", flush=True)
    dt = time.perf_counter() - t0
    print(f"[loop] 检测 {len(loops)} 回环（{dt:.1f}s，{dt/max(len(kf),1):.2f}s/关键帧）", flush=True)
    for lp in loops[:10]:
        print(f"  a={lp['a']} b={lp['b']} fit={lp['fitness']:.2f} rmse={lp['rmse']:.3f}", flush=True)
    out_p.write_text(json.dumps(loops, indent=2), encoding="utf-8")
    print(f"[loop] 输出: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
