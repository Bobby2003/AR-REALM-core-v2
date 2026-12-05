"""零训练：深度点云 -> 高斯分布 -> 直接渲染（gsplat 前向，不训练）。

思路（用户方向）：5 帧照片的深度点云 -> 每个点转成 3D 高斯（启发式微调 scale/quat/opacity）
-> gsplat 光栅化直接渲染 -> 检查质量/覆盖/一致性。

微调（非训练）：
  scale：kNN 平均距离（保证覆盖无孔洞）+ 沿法线压扁（表面更平整）
  quat ：把局部 Z 轴对齐法线
  opacity：深度置信度（固定 1.0）
  colors：图像 RGB（SH DC）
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


def _read_rgb(p: Path):
    import cv2
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR),
                        cv2.COLOR_BGR2RGB)


def _read_dep(p: Path):
    import cv2
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def _rot_to_quat(R):
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s; x = (m[2, 1] - m[1, 2]) / s; y = (m[0, 2] - m[2, 0]) / s; z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s; x = 0.25 * s; y = (m[0, 1] + m[1, 0]) / s; z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s; x = (m[0, 1] + m[1, 0]) / s; y = 0.25 * s; z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s; x = (m[0, 2] + m[2, 0]) / s; y = (m[1, 2] + m[2, 1]) / s; z = 0.25 * s
    q = np.array([w, x, y, z]); return q / np.linalg.norm(q)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "temp" / "research_data" / "dataset_20261116_195550"))
    ap.add_argument("--traj", default=str(ROOT / "temp" / "research_data" / "hq_quality" / "traj.json"))
    ap.add_argument("--frames", default="300,340,380,420,460", help="选 5 帧（索引）")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--voxel", type=float, default=0.006)
    ap.add_argument("--out", default=str(ROOT / "temp" / "research_data" / "splat_zero"))
    args = ap.parse_args()

    import torch
    import gsplat
    from gsplat import rasterization
    import open3d as o3d
    import cv2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = Path(args.dataset)
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = float(itr["fx"]), float(itr["fy"]), float(itr["cx"]), float(itr["cy"])
    W0, H0 = int(itr["width"]), int(itr["height"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    poses = json.loads(Path(args.traj).read_text(encoding="utf-8"))
    sel = [int(x) for x in args.frames.split(",") if x.strip()]
    sel = [i for i in sel if i < min(len(frames), len(poses))]
    print(f"[zero] frames={sel}", flush=True)

    # 训练分辨率（640x400）
    TW, TH = 640, 400
    sx, sy = TW / W0, TH / H0
    fx_t, fy_t, cx_t, cy_t = fx * sx, fy * sy, cx * sx, cy * sy

    pts_all, cols_all, normals_all = [], [], []
    for k in sel:
        pose = poses[k]
        if int(pose.get("index", k)) != k:
            continue
        T_wc = np.asarray(pose["T_wc"], dtype=np.float64)
        idx = int(frames[k].get("index", k))
        depth = _read_dep(ds / "depth" / f"{idx:05d}.png").astype(np.float32) / 1000.0
        color = _read_rgb(ds / "color" / f"{idx:05d}.jpg")
        color = cv2.resize(color, (TW, TH), interpolation=cv2.INTER_AREA) if color.shape[1] != TW else color
        depth = cv2.resize(depth, (TW, TH), interpolation=cv2.INTER_NEAREST)
        d = depth[::args.stride, ::args.stride]
        yy, xx = np.mgrid[0:TH:args.stride, 0:TW:args.stride]
        mask = (d > 0.1) & (d <= 4.0)
        # 深度边缘过滤（去飞点）：与右/下邻居差 > 60mm 剔除
        dh = np.zeros_like(d); dh[:-1, :] = np.abs(np.diff(d, axis=0))
        dw = np.zeros_like(d); dw[:, :-1] = np.abs(np.diff(d, axis=1))
        edge = (dh > 0.06) | (dw > 0.06) | (np.roll(dh, -1, axis=0) > 0.06) | (np.roll(dw, -1, axis=1) > 0.06)
        mask = mask & (~edge)
        if not mask.any():
            continue
        z = d[mask]
        X = (xx[mask].astype(np.float32) - cx_t) * z / fx_t
        Y = (yy[mask].astype(np.float32) - cy_t) * z / fy_t
        pc = np.stack([X, Y, z], axis=1).astype(np.float64)
        pw = pc @ T_wc[:3, :3].T + T_wc[:3, 3]
        cc = color[::args.stride, ::args.stride][mask].astype(np.float64) / 255.0
        pts_all.append(pw)
        cols_all.append(cc)
        # 相机法线（近似）：深度梯度
        zx = depth[::args.stride, ::args.stride]
        nrm = np.zeros_like(pc)
        nrm[:, 2] = -1.0
        normals_all.append(nrm)
    if not pts_all:
        print("[zero] no points", flush=True)
        return 1
    pts = np.vstack(pts_all)
    cols = np.vstack(cols_all)
    print(f"[zero] raw points={len(pts)}", flush=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1))
    pcd = pcd.voxel_down_sample(float(args.voxel))
    try:
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    except Exception:
        pass
    print(f"[zero] voxel+outlier -> {len(pcd.points)} points", flush=True)
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors)
    # 法线估计
    try:
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.03, max_nn=12))
        pcd.orient_normals_consistent_tangent_plane(8)
        normals = np.asarray(pcd.normals)
    except Exception:
        normals = np.tile(np.array([[0.0, 0.0, 1.0]]), (len(pts), 1))
    if np.isnan(normals).any():
        normals = np.nan_to_num(normals)

    # 高斯参数（启发式微调）
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    dists, _ = tree.query(pts, k=4)
    s_base = np.clip(np.median(dists[:, 1:], axis=1), 1e-3, 0.02)
    # 各向异性：切向 = s_base，法向 = 0.3*s_base（贴表面）
    scales = np.stack([s_base, s_base, 0.3 * s_base], axis=1)
    # quat：局部 Z -> 法线
    z = np.array([0.0, 0.0, 1.0])
    quats = np.zeros((len(pts), 4))
    flat = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    for i in range(len(pts)):
        n = flat[i]
        axis = np.cross(z, n)
        s = np.linalg.norm(axis)
        c = float(np.dot(z, n))
        if s < 1e-8:
            quats[i] = [1.0, 0.0, 0.0, 0.0] if c > 0 else [0.0, 1.0, 0.0, 0.0]
        else:
            axis = axis / s
            ang = np.arctan2(s, c)
            q = np.concatenate([[np.cos(ang / 2)], axis * np.sin(ang / 2)])
            quats[i] = q
    opac = np.full(len(pts), 0.95, dtype=np.float32)
    C0 = 0.28209479177387814
    sh0 = ((cols - 0.5) / C0).astype(np.float32)

    dev = "cuda"
    means_t = torch.tensor(pts, device=dev, dtype=torch.float32)
    quats_t = torch.tensor(quats, device=dev, dtype=torch.float32)
    scales_t = torch.tensor(scales, device=dev, dtype=torch.float32)
    opac_t = torch.tensor(opac, device=dev)
    sh_t = torch.tensor(sh0[:, None, :], device=dev)

    Ks = torch.tensor([[fx_t, 0, cx_t], [0, fy_t, cy_t], [0, 0, 1]],
                      device=dev, dtype=torch.float32)[None]
    print(f"[zero] gaussians={len(pts)}", flush=True)

    # 渲染：5 帧视角 + 几个插值/新视角
    def render_pose(T_wc, name):
        T_cw = np.linalg.inv(T_wc)
        vm = torch.tensor(T_cw.astype(np.float32), device=dev)[None]
        with torch.no_grad():
            rgb, alpha, _meta = rasterization(means_t, quats_t, scales_t, opac_t, sh_t,
                                              vm, Ks, TW, TH, sh_degree=0,
                                              near_plane=0.05, far_plane=50.0)
        a = alpha[0].clamp(0, 1).cpu().numpy()
        if a.ndim == 2:
            a = a[..., None]
        rgb_np = rgb[0].clamp(0, 1).cpu().numpy()
        bg = np.array([0.55, 0.55, 0.58])
        img = (rgb_np * a + (1 - a) * bg).clip(0, 1)
        img = (img * 255).astype(np.uint8)
        cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(out / f"{name}.jpg"))
        print(f"[zero] rendered {name}", flush=True)

    for k in sel:
        render_pose(np.asarray(poses[k]["T_wc"], dtype=np.float64), f"frame_{k}")
    # 新视角：中间位姿插值（第 sel[0] 和 sel[-1] 之间插值）
    if len(sel) >= 2:
        import scipy.spatial.transform as sst
        T0 = np.asarray(poses[sel[0]]["T_wc"], dtype=np.float64)
        T1 = np.asarray(poses[sel[-1]]["T_wc"], dtype=np.float64)
        key_rots = sst.Rotation.from_matrix(np.stack([T0[:3, :3], T1[:3, :3]]))
        try:
            slerp = sst.Slerp([0.0, 1.0], key_rots)
            use_slerp = True
        except Exception:
            use_slerp = False
        for t in (0.25, 0.5, 0.75):
            dt = slerp(t) if use_slerp else key_rots[0]
            Tm = np.eye(4)
            Tm[:3, :3] = dt.as_matrix()
            Tm[:3, 3] = T0[:3, 3] * (1 - t) + T1[:3, 3] * t
            render_pose(Tm, f"interp_{t:.2f}")
    print(f"[zero] done -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
