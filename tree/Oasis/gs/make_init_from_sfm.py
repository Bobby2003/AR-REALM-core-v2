"""用 SfM 位姿 + 原始深度生成 3DGS 初始化点云（SfM 世界系）。

输入：gs_train_fast/sparse/0/（images.txt 位姿 + cameras.txt 内参）
      原始数据集 depth/color（按图像名索引）
输出：gs_train_fast/sparse/0/points3D.ply
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "temp" / "research_data" / "gs_train_fast"


def _q_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def main() -> int:
    import cv2
    import open3d as o3d

    ds = ROOT / "temp" / "research_data" / "dataset_20261116_195550"
    sp = DATA / "sparse" / "0"
    # 相机内参
    cam = None
    for line in (sp / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cam = dict(w=int(p[2]), h=int(p[3]), fx=float(p[4]), fy=float(p[5]),
                   cx=float(p[6]), cy=float(p[7]))
        break
    print(f"[init] cam={cam}", flush=True)
    # 位姿（images.txt：image_id qw qx qy qz tx ty tz cam_id name）
    frames = [l.split() for l in (sp / "images.txt").read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.startswith("#")]
    # 数据集原始深度按图像名索引（00003.jpg -> depth/00003.png）
    pts_all, cols_all = [], []
    for p in frames:
        name = p[9]
        stem = Path(name).stem
        dpath = ds / "depth" / f"{stem}.png"
        cpath = ds / "color" / f"{stem}.jpg"
        if not dpath.exists() or not cpath.exists():
            continue
        depth = cv2.imdecode(np.fromfile(str(dpath), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if depth is None:
            continue
        depth = depth.astype(np.float32) / 1000.0
        color = cv2.imdecode(np.fromfile(str(cpath), dtype=np.uint8), cv2.IMREAD_COLOR)
        color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB) if color is not None else None
        # 缩放到训练分辨率（gs_train 的 640x400；原始可能 1280x800）
        H0, W0 = depth.shape
        if (W0, H0) != (cam["w"], cam["h"]):
            scale_x = cam["w"] / W0
            scale_y = cam["h"] / H0
            depth = cv2.resize(depth, (cam["w"], cam["h"]), interpolation=cv2.INTER_NEAREST)
            fx, fy = cam["fx"] * scale_x, cam["fy"] * scale_y
            cx, cy = cam["cx"] * scale_x, cam["cy"] * scale_y
        else:
            fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
        stride = 3
        yy, xx = np.mgrid[0:cam["h"]:stride, 0:cam["w"]:stride]
        d = depth[::stride, ::stride]
        mask = (d > 0.1) & (d <= 3.0)
        if not mask.any():
            continue
        z = d[mask]
        x = (xx[mask].astype(np.float32) - cx) * z / fx
        y = (yy[mask].astype(np.float32) - cy) * z / fy
        pc = np.stack([x, y, z], axis=1).astype(np.float64)
        # T_cw = [R|t]（世界->相机）-> 世界系
        q = np.array([float(p[1]), float(p[2]), float(p[3]), float(p[4])])
        R = _q_to_R(q)
        t = np.array([float(p[5]), float(p[6]), float(p[7])])
        pw = (pc - t) @ R  # R^T (pc - t)
        if color is not None:
            c_s = cv2.resize(color, (cam["w"], cam["h"]), interpolation=cv2.INTER_AREA)
            cc = c_s[::stride, ::stride][mask].astype(np.float64) / 255.0
        else:
            cc = np.full((len(pw), 3), 0.5)
        pts_all.append(pw)
        cols_all.append(cc)
    if not pts_all:
        print("[init] 无有效帧", flush=True)
        return 1
    pts = np.vstack(pts_all)
    cols = np.vstack(cols_all)
    print(f"[init] raw points={len(pts)}", flush=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1))
    pcd = pcd.voxel_down_sample(0.01)
    print(f"[init] voxel -> {len(pcd.points)}", flush=True)
    o3d.io.write_point_cloud(str(sp / "points3D.ply"), pcd)
    print(f"[init] wrote {sp / 'points3D.ply'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
