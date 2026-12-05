"""用轨迹（原始 vs 位姿图优化后）+ 数据集深度重融合（Open3D VBG），对比几何质量。

验证位姿图优化是否减少多层/碎片。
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


def _read(ds: Path, idx: int, kind: str):
    import cv2
    ext = "png" if kind == "depth" else "jpg"
    p = ds / kind / f"{idx:05d}.{ext}"
    if kind == "depth":
        return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def fuse(ds: Path, traj_path: Path, out_ply: Path, voxel=0.02, sdf_trunc=0.05,
         max_frames: int | None = None, trunc_depth: float = 3.0):
    import open3d as o3d

    meta = json.loads((ds / "meta.json").read_text(encoding="utf-8"))
    itr = meta["intrinsics"]
    W, H = int(itr["width"]), int(itr["height"])
    fx, fy = float(itr["fx"]), float(itr["fy"])
    cx, cy = float(itr["cx"]), float(itr["cy"])
    frames = json.loads((ds / "frames.json").read_text(encoding="utf-8"))
    poses = json.loads(Path(traj_path).read_text(encoding="utf-8"))
    n = min(len(frames), len(poses))
    if max_frames:
        n = min(n, int(max_frames))

    dev = o3d.core.Device("CUDA:0")
    dtype = o3d.core.float32
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(dtype, dtype, dtype),
        attr_channels=((1,), (1,), (3,)),
        voxel_size=voxel, block_resolution=16, block_count=20000, device=dev)
    K = o3d.core.Tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=o3d.core.float64)
    for i in range(n):
        pose = poses[i]
        if int(pose.get("index", i)) != i:
            continue
        T_c2w = np.asarray(pose["T_wc"], dtype=np.float64)
        T_cw = np.linalg.inv(T_c2w)
        idx = int(frames[i].get("index", i))
        depth = _read(ds, idx, "depth")
        color = _read(ds, idx, "color")
        if depth is None or color is None:
            continue
        depth_t = o3d.t.geometry.Image(o3d.core.Tensor(depth.astype(np.float32) / 1000.0, device=dev))
        color_t = o3d.t.geometry.Image(o3d.core.Tensor(color.astype(np.float32) / 255.0, device=dev))
        extr = o3d.core.Tensor(T_cw, dtype=o3d.core.float64)
        try:
            blocks = vbg.compute_unique_block_coordinates(
                depth_t, K, extr, depth_scale=1.0, depth_max=trunc_depth,
                trunc_voxel_multiplier=sdf_trunc / voxel)
            vbg.integrate(blocks, depth_t, color_t, K, extr,
                          depth_scale=1.0, depth_max=trunc_depth,
                          trunc_voxel_multiplier=sdf_trunc / voxel)
        except Exception as exc:  # noqa: BLE001
            if i % 100 == 0:
                print(f"[fuse] frame {i} integrate failed: {exc!r}", flush=True)
            continue
    print(f"[fuse] integrated {n} frames", flush=True)
    try:
        mesh = vbg.extract_triangle_mesh()
        mesh = mesh.to_legacy()
        mesh.compute_vertex_normals()
        # Y-up 输出（与之前一致：diag(1,-1,-1)）
        mesh.transform(np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]],
                                dtype=np.float64))
        o3d.io.write_triangle_mesh(str(out_ply), mesh, write_vertex_normals=True)
        print(f"[fuse] mesh verts={len(mesh.vertices)} tris={len(mesh.triangles)} -> {out_ply}", flush=True)
        return mesh
    except Exception as exc:  # noqa: BLE001
        print(f"[fuse] extract failed: {exc!r}", flush=True)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--traj-vo", required=True)
    ap.add_argument("--traj-opt", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "temp" / "research_data" / "pose_fuse"))
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    import open3d as o3d

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = Path(args.dataset)
    for tag, traj in (("vo", args.traj_vo), ("opt", args.traj_opt)):
        print(f"=== {tag} 融合 ===", flush=True)
        mesh = fuse(ds, Path(traj), out / f"mesh_{tag}.ply", max_frames=args.max_frames)
        if mesh is None:
            continue
        labels, counts, _areas = mesh.cluster_connected_triangles()
        counts = np.asarray(counts)
        v = np.asarray(mesh.vertices)
        vox = np.floor(v / 0.02).astype(np.int64)
        uniq, inv, cnt = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
        print(f"[{tag}] verts={len(v)} tris={len(mesh.triangles)} clusters={len(counts)} "
              f"small(<200)={int((counts<200).sum())} verts/voxel={cnt.mean():.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
