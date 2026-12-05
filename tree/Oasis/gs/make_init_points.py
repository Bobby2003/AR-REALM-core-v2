"""从数据集深度+位姿生成 3DGS 初始化点云（比 TSDF 白模更准）。

每帧深度 -> 相机系点云 -> 世界系（T_wc）-> 采样图像颜色 -> 体素合并去重 -> points3D.ply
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


def _read_rgb(path: Path):
    import cv2
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_dep(path: Path):
    import cv2
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--out", default=str(ROOT / "temp" / "research_data" / "gs_train" / "sparse" / "0" / "points3D.ply"))
    ap.add_argument("--step", type=int, default=3, help="每 N 帧取一帧")
    ap.add_argument("--stride", type=int, default=2, help="像素步长")
    ap.add_argument("--voxel", type=float, default=0.01, help="体素去重尺寸")
    ap.add_argument("--max-depth", type=float, default=3.0)
    ap.add_argument("--max-points", type=int, default=1_000_000)
    args = ap.parse_args()

    import open3d as o3d

    ds = Path(args.dataset)
    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    fx, fy, cx, cy = float(itr["fx"]), float(itr["fy"]), float(itr["cx"]), float(itr["cy"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    poses = json.loads(Path(args.traj).read_text(encoding="utf-8"))
    all_pts, all_cols = [], []
    n = min(len(frames), len(poses))
    used = 0
    for k in range(0, n, max(1, args.step)):
        pose = poses[k]
        if int(pose.get("index", k)) != k:
            continue
        T_wc = np.asarray(pose["T_wc"], dtype=np.float64)
        idx = int(frames[k].get("index", k))
        try:
            depth = _read_dep(ds / "depth" / f"{idx:05d}.png").astype(np.float32) / 1000.0
            rgb = _read_rgb(ds / "color" / f"{idx:05d}.jpg")
        except Exception:
            continue
        H, W = depth.shape
        ys, xs = np.mgrid[0:H:args.stride, 0:W:args.stride]
        d = depth[::args.stride, ::args.stride]
        mask = (d > 0.1) & (d <= args.max_depth)
        if not mask.any():
            continue
        z = d[mask]
        X = (xs[mask].astype(np.float32) - cx) * z / fx
        Y = (ys[mask].astype(np.float32) - cy) * z / fy
        pc = np.stack([X, Y, z], axis=1).astype(np.float64)
        pw = pc @ T_wc[:3, :3].T + T_wc[:3, 3]
        cols = rgb[::args.stride, ::args.stride][mask].astype(np.float64) / 255.0
        all_pts.append(pw)
        all_cols.append(cols)
        used += 1
    pts = np.vstack(all_pts)
    cols = np.vstack(all_cols)
    print(f"[init] frames={used} raw points={len(pts)}", flush=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1))
    pcd = pcd.voxel_down_sample(float(args.voxel))
    print(f"[init] voxel {args.voxel}m -> {len(pcd.points)} points", flush=True)
    if args.max_points and len(pcd.points) > args.max_points:
        idx = np.random.choice(len(pcd.points), args.max_points, replace=False)
        pcd = pcd.select_by_index(idx)
        print(f"[init] subsampled -> {len(pcd.points)} points", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_point_cloud(str(args.out), pcd)
    print(f"[init] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
