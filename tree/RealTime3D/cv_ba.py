"""CV-13 光束法平差（BA）风格全局位姿优化：SE3 位姿图（相邻边 + 回环边）+ scipy LM。

用法: python cv_ba.py --selftest          # 合成数据自测（验证优化收敛）
      python cv_ba.py --input traj.json --loops loops.json --out traj_opt.json
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np


def so3_exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        I = np.eye(3)
        return I
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def so3_log(R):
    c = (np.trace(R) - 1.0) / 2.0
    c = float(np.clip(c, -1.0, 1.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (th / (2.0 * math.sin(th)))


def se3_exp(xi):
    R = so3_exp(xi[:3])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xi[3:]
    return T


def se3_log(T):
    return np.concatenate([so3_log(T[:3, :3]), T[:3, 3]])


def inv_se3(T):
    R = T[:3, :3].T
    out = np.eye(4)
    out[:3, :3] = R
    out[:3, 3] = -R @ T[:3, 3]
    return out


def optimize_pose_graph(poses, edges, fix_first=True, max_nfev=300):
    """poses: list[4x4] c2w（初始）；edges: list[(i,j,T_ij,weight)]（T_ij = inv(Ti) @ Tj 相对位姿）。
    返回优化后 poses + 残差轨迹。"""
    from scipy.optimize import least_squares
    n = len(poses)
    x0 = np.stack([se3_log(p) for p in poses])  # (n,6)
    fixed = x0[0].copy()

    def residual(xf):
        xi = np.vstack([fixed[None, :], xf.reshape(n - 1, 6)]) if fix_first else xf.reshape(n, 6)
        Ts = [se3_exp(x) for x in xi]
        res = []
        for (i, j, T_ij, w) in edges:
            pred = inv_se3(Ts[i]) @ Ts[j]
            e = se3_log(inv_se3(T_ij) @ pred)
            res.append(np.sqrt(w) * e)
        return np.concatenate(res) if res else np.zeros(6)

    r0 = np.linalg.norm(residual(x0[1:].reshape(-1))) if fix_first else np.linalg.norm(residual(x0.reshape(-1)))
    if fix_first:
        sol = least_squares(residual, x0[1:].reshape(-1), method="trf",
                            max_nfev=max_nfev, xtol=1e-10, ftol=1e-10, gtol=1e-10)
        xi_opt = np.vstack([fixed[None, :], sol.x.reshape(n - 1, 6)])
        r1 = np.linalg.norm(sol.fun)
    else:
        sol = least_squares(residual, x0.reshape(-1), method="trf",
                            max_nfev=max_nfev, xtol=1e-10, ftol=1e-10, gtol=1e-10)
        xi_opt = sol.x.reshape(n, 6)
        r1 = np.linalg.norm(sol.fun)
    poses_opt = [se3_exp(x) for x in xi_opt]
    return poses_opt, float(r0), float(r1)


def _selftest():
    """合成：真值轨迹（圆周+俯仰）+ 相邻边 + 回环边 + 噪声 -> 优化后误差下降。"""
    rng = np.random.default_rng(42)
    n = 60
    radius = 2.0
    truth = []
    for k in range(n):
        ang = 2 * math.pi * k / n
        R = so3_exp(np.array([0.1 * math.sin(ang), ang, 0.0]))
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [radius * math.cos(ang), 0.5 * math.sin(2 * ang), radius * math.sin(ang)]
        truth.append(T)
    # 估计 = 真值 + 漂移（每帧累积小误差）
    est = []
    drift = np.zeros(6)
    for k in range(n):
        drift += rng.normal(0, 0.01, 6)
        est.append(se3_exp(drift) @ truth[k])
    # 边：相邻（带噪）+ 回环（首尾，带噪）
    edges = []
    for k in range(n - 1):
        T_rel = inv_se3(truth[k]) @ truth[k + 1]
        T_noisy = se3_exp(rng.normal(0, 0.005, 6)) @ T_rel
        edges.append((k, k + 1, T_noisy, 1.0))
    for (a, b) in ((0, n - 1), (0, n // 2), (n // 4, 3 * n // 4)):
        T_rel = inv_se3(truth[a]) @ truth[b]
        edges.append((a, b, se3_exp(rng.normal(0, 0.005, 6)) @ T_rel, 2.0))
    poses_opt, r0, r1 = optimize_pose_graph(est, edges)
    err0 = np.mean([np.linalg.norm(est[k][:3, 3] - truth[k][:3, 3]) for k in range(n)])
    err1 = np.mean([np.linalg.norm(poses_opt[k][:3, 3] - truth[k][:3, 3]) for k in range(n)])
    print(f"[ba] 残差 {r0:.4f} -> {r1:.4f}")
    print(f"[ba] 位置误差 mean {err0*100:.2f}cm -> {err1*100:.2f}cm")
    ok = err1 < err0 * 0.5
    print(f"[ba] 自测: {'OK' if ok else 'WARN'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--input", default=None)
    ap.add_argument("--loops", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if not args.input:
        print("[ba] 需要 --input traj.json 或 --selftest", flush=True)
        return 1
    traj = json.loads(Path(args.input).read_text(encoding="utf-8"))
    poses = [np.asarray(p["T_wc"], dtype=np.float64) for p in traj]
    loops = json.loads(Path(args.loops).read_text(encoding="utf-8")) if args.loops else []
    edges = []
    for k in range(len(poses) - 1):
        edges.append((k, k + 1, inv_se3(poses[k]) @ poses[k + 1], 1.0))
    for lp in loops:
        a, b = int(lp["a"]), int(lp["b"])
        T_rel = inv_se3(np.asarray(lp["T_rel"], dtype=np.float64))
        edges.append((a, b, T_rel, float(lp.get("weight", 2.0))))
    poses_opt, r0, r1 = optimize_pose_graph(poses, edges)
    print(f"[ba] 残差 {r0:.4f} -> {r1:.4f}", flush=True)
    out = {"poses": [p.tolist() for p in poses_opt]}
    Path(args.out or "traj_ba.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"[ba] 输出: {args.out or 'traj_ba.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
