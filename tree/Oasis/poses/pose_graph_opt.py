"""离线位姿图优化：VO 轨迹 + 回环 ICP 约束 -> 全局一致位姿（修 ICP 漂移）。

流程：
  1) 从数据集抽关键帧（每 KF_STEP 帧），用深度生成世界系点云
  2) 相邻边：VO 相对位姿
  3) 回环候选：空间接近、时间间隔大的关键帧对 -> ICP 配准 -> 高 fitness 采纳
  4) SE3 位姿图优化（scipy least_squares，数值 Jacobian；固定首帧）
  5) 输出优化轨迹 + 残差统计

用法：python pose_graph_opt.py --dataset <ds> --traj <traj.json> --out <traj_opt.json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------- SE3 工具 ----------------
def se3_log(T: np.ndarray) -> np.ndarray:
    """SE3 -> 6 维（旋转 3 + 平移 3）。"""
    R, t = T[:3, :3], T[:3, 3]
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    if theta < 1e-8:
        w = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    else:
        w = (theta / (2.0 * np.sin(theta))) * np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return np.concatenate([w, t])


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """6 维 -> SE3。"""
    w, t = xi[:3], xi[3:]
    theta = np.linalg.norm(w)
    if theta < 1e-8:
        R = np.eye(3) + np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        V = np.eye(3)
    else:
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / theta
        R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
        V = (np.eye(3) + (1 - np.cos(theta)) / theta * K
             + (theta - np.sin(theta)) / theta * (K @ K))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = V @ t
    return T


def inv_se3(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def read_depth(ds: Path, idx: int) -> np.ndarray:
    import cv2
    p = ds / "depth" / f"{idx:05d}.png"
    d = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    return d.astype(np.float32) / 1000.0 if d is not None else None


def make_points(ds: Path, frames: list, poses: list, k: int, fx, fy, cx, cy,
                stride: int = 3, max_depth: float = 4.0):
    """第 k 帧世界系点云（用 VO 位姿）。"""
    if k >= len(frames) or k >= len(poses):
        return None
    pose = poses[k]
    if int(pose.get("index", k)) != k:
        return None
    T_wc = np.asarray(pose["T_wc"], dtype=np.float64)
    idx = int(frames[k].get("index", k))
    d = read_depth(ds, idx)
    if d is None:
        return None
    H, W = d.shape
    yy, xx = np.mgrid[0:H:stride, 0:W:stride]
    ds_ = d[::stride, ::stride]
    mask = (ds_ > 0.15) & (ds_ <= max_depth)
    if not mask.any():
        return None
    z = ds_[mask]
    X = (xx[mask].astype(np.float32) - cx) * z / fx
    Y = (yy[mask].astype(np.float32) - cy) * z / fy
    pc = np.stack([X, Y, z], axis=1).astype(np.float64)
    pw = pc @ T_wc[:3, :3].T + T_wc[:3, 3]
    return pw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--kf-step", type=int, default=10)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--loop-min-gap", type=int, default=30, help="回环最小帧间隔（关键帧数）")
    ap.add_argument("--loop-max-dist", type=float, default=2.5, help="回环候选最大位置距离 m")
    ap.add_argument("--min-fitness", type=float, default=0.35)
    ap.add_argument("--max-rmse", type=float, default=0.06)
    args = ap.parse_args()

    import open3d as o3d
    from scipy.optimize import least_squares

    ds = Path(args.dataset)
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = float(itr["fx"]), float(itr["fy"]), float(itr["cx"]), float(itr["cy"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    poses = json.loads(Path(args.traj).read_text(encoding="utf-8"))
    n = min(len(frames), len(poses))

    kf = list(range(0, n, args.kf_step))
    print(f"[pg] frames={n} keyframes={len(kf)}", flush=True)
    # traj 为 c2w（相机->世界）
    T0 = [np.asarray(poses[k]["T_wc"], dtype=np.float64) for k in kf]
    # 关键帧点云
    clouds = []
    for k in kf:
        pw = make_points(ds, frames, poses, k, fx, fy, cx, cy)
        if pw is None:
            clouds.append(None)
            continue
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pw)
        pcd = pcd.voxel_down_sample(args.voxel)
        clouds.append(pcd)
    valid = [i for i, c in enumerate(clouds) if c is not None and len(c.points) > 100]
    print(f"[pg] valid keyframes={len(valid)}", flush=True)

    # 相邻边（VO 相对位姿 T_rel = T_i^-1 T_j）
    edges = []  # (i, j, T_rel_meas)
    for a, b in zip(valid[:-1], valid[1:]):
        T_rel = inv_se3(T0[a]) @ T0[b]
        edges.append((a, b, T_rel, 1.0))
    # 回环候选 + ICP
    loops = 0
    n_cand = 0
    icp_ok = 0
    pos = [T0[i][:3, 3] for i in range(len(T0))]
    for ii in range(len(valid)):
        a = valid[ii]
        for jj in range(ii + args.loop_min_gap, len(valid)):
            b = valid[jj]
            if np.linalg.norm(pos[a] - pos[b]) > args.loop_max_dist:
                continue
            fa = T0[a][:3, 2] / max(np.linalg.norm(T0[a][:3, 2]), 1e-9)
            fb = T0[b][:3, 2] / max(np.linalg.norm(T0[b][:3, 2]), 1e-9)
            if float(np.dot(fa, fb)) < 0.5:  # 朝向夹角 > 60 度跳过（视野重叠少）
                continue
            n_cand += 1
            src, tgt = clouds[b], clouds[a]
            init = inv_se3(T0[a]) @ T0[b]
            try:
                reg = o3d.pipelines.registration.registration_icp(
                    src, tgt, 0.4, init,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15))
                reg = o3d.pipelines.registration.registration_icp(
                    src, tgt, 0.15, reg.transformation,
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20))
            except Exception:
                continue
            if reg.fitness < args.min_fitness or reg.inlier_rmse > args.max_rmse:
                continue
            icp_ok += 1
            # 回环测量：a -> b（用 ICP 修正）
            T_rel = np.asarray(reg.transformation, dtype=np.float64)
            edges.append((a, b, T_rel, 2.0))
            loops += 1
            print(f"[pg] loop a={a} b={b} fit={reg.fitness:.2f} rmse={reg.inlier_rmse:.3f}", flush=True)
    print(f"[pg] edges={len(edges)} (candidates={n_cand}, icp_ok={icp_ok}, loops={loops})", flush=True)
    if loops == 0:
        print("[pg] 未找到回环（跳过优化，直接复制轨迹）", flush=True)

    # 位姿图优化：变量 = 每关键帧 6 维（固定第 0 个）
    nvar = len(valid)
    idx_map = {v: i for i, v in enumerate(valid)}
    init_xi = np.zeros((nvar, 6))
    for i, v in enumerate(valid):
        init_xi[i] = se3_log(T0[v])
    fixed = np.zeros((nvar, 6))
    fixed[0] = init_xi[0]

    def residual_from(xi_flat):
        xi = np.vstack([fixed[0][None, :], xi_flat.reshape(nvar - 1, 6)])
        Ts = [se3_exp(x) for x in xi]
        res = []
        for (a, b, T_rel, w) in edges:
            ia, ib = idx_map.get(a), idx_map.get(b)
            if ia is None or ib is None:
                continue
            pred = inv_se3(Ts[ia]) @ Ts[ib]
            err = se3_log(inv_se3(T_rel) @ pred)
            res.append(np.sqrt(w) * err)
        return np.concatenate(res) if res else np.zeros(6)

    x0 = init_xi[1:].reshape(-1)
    try:
        sol = least_squares(residual_from, x0, method="trf", max_nfev=300, xtol=1e-8, ftol=1e-8)
        print(f"[pg] optimize: cost0={sol.cost*2:.6f} -> cost={sol.cost*2:.6f} "
              f"(residual norm {np.linalg.norm(residual_from(x0)):.4f} -> "
              f"{np.linalg.norm(residual_from(sol.x)):.4f})", flush=True)
        xi_opt = np.vstack([fixed[0][None, :], sol.x.reshape(nvar - 1, 6)])
    except Exception as exc:  # noqa: BLE001
        print(f"[pg] optimize failed: {exc!r}", flush=True)
        xi_opt = init_xi
    Ts_kf = [se3_exp(x) for x in xi_opt]

    # 优化轨迹：关键帧位姿 + 帧间插值（相邻关键帧 SE3 插值）
    out_poses = []
    kf_T = {valid[i]: Ts_kf[i] for i in range(nvar)}
    for k in range(n):
        if k in kf_T:
            out_poses.append({"index": k, "T_wc": kf_T[k].tolist()})
            continue
        # 找相邻关键帧
        lo = max([v for v in valid if v <= k], default=None)
        hi = min([v for v in valid if v >= k], default=None)
        if lo is None or hi is None or lo == hi:
            if lo is not None:
                T = kf_T[lo]
            elif hi is not None:
                T = kf_T[hi]
            else:
                T = np.eye(4)
            out_poses.append({"index": k, "T_wc": T.tolist()})
            continue
        Ta, Tb = kf_T[lo], kf_T[hi]
        t = (k - lo) / max(hi - lo, 1)
        # 旋转 SLERP + 平移线性
        Ra, Rb = Ta[:3, :3], Tb[:3, :3]
        try:
            import scipy.spatial.transform as sst
            slerp = sst.Slerp([0.0, 1.0], sst.Rotation.from_matrix(np.stack([Ra, Rb])))
            R = slerp(t).as_matrix()
        except Exception:
            R = Ra
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = Ta[:3, 3] * (1 - t) + Tb[:3, 3] * t
        out_poses.append({"index": k, "T_wc": T.tolist()})

    out = Path(args.out) if args.out else Path(args.traj).with_name(Path(args.traj).stem + "_opt.json")
    out.write_text(json.dumps(out_poses), encoding="utf-8")
    print(f"[pg] wrote {out} ({len(out_poses)} poses)", flush=True)
    # 漂移评估：相邻帧位移方差（平滑性）
    d_vo = [np.linalg.norm(T0[i][:3, 3] - T0[i - 1][:3, 3]) for i in valid[1:]]
    d_opt = [np.linalg.norm(kf_T[valid[i]][:3, 3] - kf_T[valid[i - 1]][:3, 3]) for i in range(1, len(valid))]
    print(f"[pg] step dist: vo mean={np.mean(d_vo):.3f} opt mean={np.mean(d_opt):.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
