"""ms 级快速位姿：稀疏深度点云 ICP（原型，验证 ≤2-3ms 可行性）。

- 点云降采样（N=2000 点）
- 点到点 ICP（Gauss-Newton 3-5 迭代）=> 位姿修正
- 测每帧耗时（目标 <3ms）
"""
from __future__ import annotations
import json, time, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT/"temp"/"research_data"/"dataset_20261116_195550"
META = json.loads((DS/"meta.json").read_text(encoding="utf-8"))
FX, FY, CX, CY = META["intrinsics"]["fx"], META["intrinsics"]["fy"], META["intrinsics"]["cx"], META["intrinsics"]["cy"]
W, H = int(META["intrinsics"]["width"]), int(META["intrinsics"]["height"])
FRAMES = json.loads((DS/"frames.json").read_text(encoding="utf-8"))
TRAJ = json.loads((ROOT/"temp"/"research_data"/"bench_traj2"/"traj.json").read_text(encoding="utf-8"))
POSES = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in TRAJ}  # c2w

def load_depth(k):
    idx = FRAMES[k]["index"]
    import cv2
    d = cv2.imdecode(np.fromfile(str(DS/"depth"/f"{idx:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    d = d.astype(np.float32)
    if d.max() > 20.0: d /= 1000.0
    return d

def depth_to_points(depth, N=2000):
    """均匀采样 N 个有效像素 -> 相机系点。"""
    valid = np.argwhere((depth > 0.2) & (depth < 4.0))
    if len(valid) == 0: return None
    step = max(1, len(valid) // N)
    sel = valid[::step][:N]
    v, u = sel[:, 0], sel[:, 1]
    z = depth[v, u]
    pts = np.stack([(u-CX)*z/FX, (v-CY)*z/FY, z], axis=1)
    return pts.astype(np.float64)

def icp_point2point(src, dst, T_init, iters=4):
    """T: 4x4 (src 系 -> dst 系的变换优化，这里直接优化 w2c 位姿)。简化：点到点 Gauss-Newton。"""
    T = T_init.copy()
    for _ in range(iters):
        # 变换 src 到 dst 系
        R = T[:3, :3]; t = T[:3, 3]
        p = src @ R.T + t
        # 最近邻（暴力，N=2000 -> 4M 距离，numpy ~20ms 太慢 -> 用 KDTree）
        from scipy.spatial import cKDTree
        tree = cKDTree(dst)
        dist, idx = tree.query(p, k=1)
        # 剔除离群
        m = dist < 0.10
        if m.sum() < 50: break
        pp = p[m]; qq = dst[idx[m]]
        # SVD 求解刚体变换（增量）
        pc = pp.mean(0); qc = qq.mean(0)
        Hm = (pp-pc).T @ (qq-qc)
        U, S, Vt = np.linalg.svd(Hm)
        Rr = Vt.T @ U.T
        if np.linalg.det(Rr) < 0:
            Vt[-1] *= -1; Rr = Vt.T @ U.T
        tt = qc - Rr @ pc
        # 应用增量：T_new = [Rr,tt] @ T
        T2 = np.eye(4); T2[:3,:3] = Rr; T2[:3,3] = tt
        T = T2 @ T
    return T

def main():
    N = 2000
    n_frames = min(len(FRAMES), 200)
    times = []
    traj_est = []
    poses = np.stack([POSES[FRAMES[k]["index"]] for k in range(n_frames)])
    depth0 = load_depth(0)
    pts0 = depth_to_points(depth0, N)
    T_wc = poses[0].copy()  # c2w 初始（基准第一帧）
    traj_est.append(T_wc)
    prev_pts_cam = pts0
    prev_T_wc = T_wc
    for k in range(1, n_frames):
        t0 = time.perf_counter()
        depth = load_depth(k)
        pts = depth_to_points(depth, N)
        if pts is None:
            times.append((time.perf_counter()-t0)*1000); continue
        # 初始化：上一帧位姿（假设静止）+ 用上一帧到当前帧的 ICP（当前相机系 -> 上一帧相机系）
        T_init = np.eye(4)
        # 点到点 ICP（当前 -> 上一帧，dst=上一帧点云）
        T_rel = icp_point2point(pts, prev_pts_cam, T_init, iters=4)
        # 当前 c2w = 上一帧 c2w @ T_rel^{-1}（T_rel: 当前 -> 上一帧）
        T_c2w = prev_T_wc @ np.linalg.inv(T_rel)
        times.append((time.perf_counter()-t0)*1000)
        traj_est.append(T_c2w)
        prev_pts_cam = pts
        prev_T_wc = T_c2w
    times = np.array(times)
    traj_est = np.stack(traj_est)
    print(f"[pose] {len(times)} 帧")
    print(f"[pose] ICP 耗时: p50={np.percentile(times,50):.2f}ms p90={np.percentile(times,90):.2f}ms mean={times.mean():.2f}ms")
    # 相对位姿误差 vs 基准（第一帧对齐）
    errs = []
    for k in range(len(traj_est)):
        pe = traj_est[k][:3,3]; pg = poses[k][:3,3]
        errs.append(np.linalg.norm(pe - pg))
    errs = np.array(errs)
    print(f"[pose] 位置误差 vs 基准: mean={errs.mean()*100:.1f}cm max={errs.max()*100:.1f}cm (帧间漂移)")
    # 相邻帧相对位姿误差
    rel_err = []
    for k in range(1, len(traj_est)):
        d_est = traj_est[k][:3,3]-traj_est[k-1][:3,3]
        d_gt = poses[k][:3,3]-poses[k-1][:3,3]
        rel_err.append(np.linalg.norm(d_est-d_gt))
    print(f"[pose] 帧间位移误差: mean={np.mean(rel_err)*100:.2f}cm")

if __name__ == "__main__":
    main()
