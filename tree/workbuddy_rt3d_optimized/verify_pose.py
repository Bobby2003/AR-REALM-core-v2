"""决定性验证：数据集深度是否正常 + 位姿（bench_traj2）是否正确。

1. 单帧点云渲染（不做融合）-> 应该看到房间正面（墙/柜/桌椅）
2. 用 bench_traj2 位姿叠 2 帧 -> 是否对齐（检查轨迹是否正确）
3. 用帧间 ICP 自己估计位姿叠 2 帧 -> 对比
"""
from __future__ import annotations
import json, sys, tempfile, shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load_depth(ds, frame_index):
    import cv2
    d = cv2.imdecode(np.fromfile(str(ds / "depth" / f"{frame_index:05d}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
    d = d.astype(np.float32)
    if d.max() > 20:
        d /= 1000.0
    return d


def depth_to_points(d, K, stride=2):
    fx, fy, cx, cy = K
    H, W = d.shape
    yy, xx = np.mgrid[0:H:stride, 0:W:stride]
    dd = d[::stride, ::stride]
    m = dd > 0.05
    z = dd[m]
    pc = np.stack([(xx[m] - cx) * z / fx, (yy[m] - cy) * z / fy, z], axis=1)
    return pc


def render_pc(pts, out_png, size=1000, yaw=20, pitch=10):
    """点云渲染（深度着色）。"""
    import cv2
    P = pts.copy()
    c = P.mean(0); Pc = P - c
    span = float(np.ptp(Pc, axis=0).max())
    scale = (size * 0.42) / max(span, 1e-6)
    ya, pa = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pa), -np.sin(pa)], [0, np.sin(pa), np.cos(pa)]])
    Vr = (Pc @ Ry.T) @ Rx.T
    px = np.round(Vr[:, 0] * scale + size / 2).astype(np.int64)
    py = np.round(-Vr[:, 1] * scale + size / 2).astype(np.int64)
    pz = Vr[:, 2]
    ok = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    px, py, pz = px[ok], py[ok], pz[ok]
    zbuf = np.full((size, size), 1e9, np.float32)
    np.minimum.at(zbuf, (py, px), pz.astype(np.float32))
    valid = zbuf < 1e8
    dmin, dmax = float(pz.min()), float(pz.max())
    zn = np.clip((zbuf - dmin) / max(dmax - dmin, 1e-6), 0, 1)
    col = (30 + 220 * (1 - zn)).astype(np.uint8)
    img = np.zeros((size, size, 3), np.uint8)
    img[valid] = np.stack([col[valid]] * 3, axis=1)
    cv2.imencode(".png", img)[1].tofile(str(out_png))


def main() -> int:
    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    K = (itr["fx"], itr["fy"], itr["cx"], itr["cy"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    traj = json.loads((ROOT / "temp" / "research_data" / "bench_traj2" / "traj.json").read_text(encoding="utf-8"))
    poses = {int(p["index"]): np.asarray(p["T_wc"], dtype=np.float64) for p in traj}
    idxs = [int(frames[i]["index"]) for i in (0, 100, 300)]
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / "verify_pose"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 单帧点云（世界系 = 相机系，T=identity）
    print("=== 单帧点云（应看到房间正面）===", flush=True)
    for idx in idxs:
        d = load_depth(ds, idx)
        pc = depth_to_points(d, K, stride=2)
        # 相机系 -> 显示（Y 上，Z 前 -> 转成 Y 上视图）
        pcd = pc.copy()
        render_pc(pcd, out_dir / f"single_frame_{idx}.png")
        print(f"帧 {idx}: {len(pc)} 点 z {pc[:,2].min():.2f}-{pc[:,2].max():.2f}", flush=True)

    # 2) bench_traj2 位姿叠 2 帧（帧 1 和帧 300）
    print("\n=== bench_traj2 位姿叠 2 帧（检查轨迹是否正确）===", flush=True)
    d1 = load_depth(ds, int(frames[0]["index"]))
    p1 = depth_to_points(d1, K, stride=3)
    T_disp = np.array([[1,0,0],[0,-1,0],[0,0,-1]], dtype=np.float64)
    p1w = p1  # 世界系 = 第一帧相机系（c2w 表示的位姿：p_world = T @ p_cam）
    for k in (100, 300):
        idx = int(frames[k]["index"])
        d2 = load_depth(ds, idx)
        p2 = depth_to_points(d2, K, stride=3)
        if idx in poses:
            T = poses[idx]  # c2w：p_world = T @ p_cam
            p2w = p2 @ T[:3, :3].T + T[:3, 3]
            both = np.vstack([p1w, p2w])
            render_pc(both, out_dir / f"overlay_bench_{idx}.png")
            # 用 D 显示（Y 上）
            render_pc(both @ T_disp.T, out_dir / f"overlay_bench_{idx}_disp.png")
            print(f"bench 叠帧 {idx}: 点数 {len(both)}", flush=True)

    # 3) 帧间 ICP（我们的 CUDA 内核）叠 2 帧
    print("\n=== 帧间 ICP 位姿叠 2 帧（对照）===", flush=True)
    sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
    import os
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.9")
    from rt3d_ext import load_rt3d_ext
    import torch
    pose_ext = load_rt3d_ext("rt3d_pose2")

    def so3_exp(w):
        th = float(np.linalg.norm(w))
        if th < 1e-9:
            return np.eye(3)
        k = w / th
        Kk = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
        return np.eye(3) + np.sin(th)*Kk + (1-np.cos(th))*(Kk@Kk)

    prev_d = None
    prev_pts = None
    T_c2w = np.eye(4)
    frames_icp = [0, 10, 20, 30]
    for fi in frames_icp:
        idx = int(frames[fi]["index"])
        d = load_depth(ds, idx)
        pts = depth_to_points(d, K, stride=4)
        if prev_pts is not None and len(pts) > 100:
            cur = torch.from_numpy(pts.astype(np.float32)).cuda()
            Hb = torch.zeros(42, device="cuda")
            T_rel = np.eye(4, dtype=np.float32)
            for _ in range(3):
                Hb.zero_()
                pose_ext.icp_v2(cur, prev_d, torch.from_numpy(T_rel).cuda(), K[0], K[1], K[2], K[3], Hb)
                hb = Hb.cpu().numpy()
                Hm = hb[:36].reshape(6, 6); b = hb[36:42]
                try:
                    dx = np.linalg.solve(Hm + np.eye(6)*1e-4, -b)
                except Exception:
                    dx = np.zeros(6)
                dT = np.eye(4); dT[:3,:3] = so3_exp(dx[:3]); dT[:3,3] = dx[3:]
                T_rel = (dT @ T_rel).astype(np.float32)
            T_c2w = T_c2w @ np.linalg.inv(T_rel.astype(np.float64))
        # 累积世界点
        pw = pts @ T_c2w[:3, :3].T + T_c2w[:3, 3]
        if prev_pts is None:
            all_pts = pw
        else:
            all_pts = np.vstack([all_pts, pw])
        prev_d = torch.from_numpy(d).cuda()
        prev_pts = pts
    render_pc(all_pts @ T_disp.T, out_dir / "overlay_icp.png")
    print(f"ICP 叠帧: {len(all_pts)} 点 -> {out_dir / 'overlay_icp.png'}", flush=True)
    print(f"\n输出: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
