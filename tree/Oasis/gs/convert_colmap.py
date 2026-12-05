"""数据集 -> COLMAP 格式（供 gsplat 3DGS 训练）。

输入：temp/research_data/dataset_*/（frames.json、color/、meta.json）
      + 位姿 traj.json（T_wc，相机->世界）
      + 初始化点云（白模 PLY，可带顶点色）
输出：temp/research_data/gs_train/
      images/*.jpg            缩放到训练分辨率（默认 640x400）
      sparse/0/cameras.txt    PINHOLE
      sparse/0/images.txt     image_id qw qx qy qz tx ty tz camera_id name
      sparse/0/points3D.ply   初始化点云（世界系 + 颜色）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT),):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _q_from_R(R: np.ndarray) -> np.ndarray:
    """R (3x3) -> 四元数 (w,x,y,z)。"""
    m = R
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--traj", required=True, help="traj.json（T_wc 列表）")
    ap.add_argument("--points", default=None, help="初始化点云 PLY（可选，默认用数据集深度生成）")
    ap.add_argument("--out", default=str(ROOT / "temp" / "research_data" / "gs_train"))
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    import cv2
    import open3d as o3d

    ds = Path(args.dataset)
    out = Path(args.out)
    img_dir = out / "images"
    sp_dir = out / "sparse" / "0"
    img_dir.mkdir(parents=True, exist_ok=True)
    sp_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    W0, H0 = int(itr["width"]), int(itr["height"])
    fx0, fy0, cx0, cy0 = float(itr["fx"]), float(itr["fy"]), float(itr["cx"]), float(itr["cy"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    poses = json.loads(Path(args.traj).read_text(encoding="utf-8"))
    n = min(len(frames), len(poses))
    if args.max_frames:
        n = min(n, int(args.max_frames))

    # 缩放内参
    sx = args.width / W0
    sy = args.height / H0
    fx, fy = fx0 * sx, fy0 * sy
    cx, cy = cx0 * sx, cy0 * sy
    (sp_dir / "cameras.txt").write_text(
        f"# Camera list\n1 PINHOLE {args.width} {args.height} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n",
        encoding="utf-8")

    dep_dir = out / "depth"
    dep_dir.mkdir(exist_ok=True)
    lines = ["# Image list"]
    for i in range(n):
        fr = frames[i]
        pose = poses[i]
        if int(pose.get("index", i)) != i:
            continue
        # traj 为 c2w（相机->世界）-> COLMAP 需要 w2c
        T_c2w = np.asarray(pose["T_wc"], dtype=np.float64)
        T_cw = np.linalg.inv(T_c2w)
        R, t = T_cw[:3, :3], T_cw[:3, 3]
        q = _q_from_R(R)
        idx = int(fr.get("index", i))
        src_img = ds / "color" / f"{idx:05d}.jpg"
        dst_img = img_dir / f"{i:05d}.jpg"
        if not dst_img.exists() and src_img.exists():
            img = cv2.imdecode(np.fromfile(str(src_img), dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                if (img.shape[1], img.shape[0]) != (args.width, args.height):
                    img = cv2.resize(img, (args.width, args.height), interpolation=cv2.INTER_AREA)
                cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dst_img))
        # 深度图（uint16 mm，训练深度监督）
        dst_dep = dep_dir / f"{i:05d}.png"
        src_dep = ds / "depth" / f"{idx:05d}.png"
        if not dst_dep.exists() and src_dep.exists():
            dep = cv2.imdecode(np.fromfile(str(src_dep), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if dep is not None:
                if (dep.shape[1], dep.shape[0]) != (args.width, args.height):
                    dep = cv2.resize(dep, (args.width, args.height), interpolation=cv2.INTER_NEAREST)
                cv2.imencode(".png", dep)[1].tofile(str(dst_dep))
        lines.append(f"{i + 1} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} "
                     f"{t[0]:.6f} {t[1]:.6f} {t[2]:.6f} 1 {i:05d}.jpg")
        lines.append("")
    (sp_dir / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[convert] {n} frames -> {out} (images={args.width}x{args.height})", flush=True)

    # 初始化点云
    if args.points and Path(args.points).exists():
        m = o3d.io.read_triangle_mesh(str(args.points))
        v = np.asarray(m.vertices)
        # 输入是 Y-up 白模 -> 转回世界系（COLMAP 世界 = 初始相机系）
        v = v * np.array([1.0, -1.0, -1.0])
        cols = None
        if m.has_vertex_colors():
            cols = np.asarray(m.vertex_colors)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(v)
        if cols is not None and len(cols) == len(v):
            pcd.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1))
        else:
            pcd.colors = o3d.utility.Vector3dVector(np.full_like(v, 0.5))
        o3d.io.write_point_cloud(str(sp_dir / "points3D.ply"), pcd)
        print(f"[convert] init points: {len(v)} -> {sp_dir / 'points3D.ply'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
