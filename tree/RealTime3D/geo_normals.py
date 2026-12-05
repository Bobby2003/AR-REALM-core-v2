"""GEO-208 点云法向估计（局部协方差 + PCA）：比深度差分法线更准，用于 ICP/f2m 精度提升。

用法: python geo_normals.py [--input mesh.ply|points] [--k 12]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np


def estimate_normals_covariance(points: np.ndarray, k: int = 12, chunk: int = 50000):
    """批量局部协方差法向估计（KDTree kNN + eigh）。返回 (N,3) 单位法向。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(points)
    n = len(points)
    normals = np.zeros((n, 3), dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        _, idx = tree.query(points[s:e], k=k)  # (m,k)
        nb = points[idx]                        # (m,k,3)
        nb = nb - nb.mean(axis=1, keepdims=True)
        cov = np.einsum("mki,mkj->mij", nb, nb) / k   # (m,3,3)
        evals, evecs = np.linalg.eigh(cov)             # evals 升序
        normals[s:e] = evecs[:, :, 0]                  # 最小特征值对应向量
    # 朝外一致化（相对全局重心）
    center = points.mean(axis=0)
    flip = np.sum(normals * (points - center), axis=1) < 0
    normals[flip] *= -1
    return normals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--downsample", type=int, default=200000)
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tree" / "RoomScan"))
    pts = None
    if args.input:
        p = Path(args.input)
        if p.suffix in (".ply", ".stl"):
            from rt3d_postprocess import _read_stl_binary
            V, F = _read_stl_binary(str(p))
            pts = V
    if pts is None:
        # 默认：live 输出的 mesh.ply
        root = Path(__file__).resolve().parents[2]
        cands = sorted((root / "tree" / "RealTime3D" / "output").glob("live_*"))
        if not cands:
            print("[normal] 无输入", flush=True)
            return 1
        from rt3d_postprocess import _read_stl_binary
        V, F = _read_stl_binary(str(cands[-1] / "mesh.stl"))
        pts = V
    if len(pts) > args.downsample:
        pts = pts[:: max(1, len(pts) // args.downsample)]
    print(f"[normal] {len(pts)} 点, k={args.k}", flush=True)
    t0 = time.perf_counter()
    nrm = estimate_normals_covariance(pts, args.k)
    dt = time.perf_counter() - t0
    print(f"[normal] 协方差法向: {dt*1000:.0f}ms ({len(pts)/max(dt,1e-9)/1e3:.0f}k点/s)", flush=True)
    # 一致性统计
    print(f"[normal] 法向单位长度均值={np.linalg.norm(nrm, axis=1).mean():.3f}", flush=True)
    # 保存 npy（供集成）
    out = Path(__file__).resolve().parent / "output" / "normals_cov.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out), nrm)
    print(f"[normal] 保存: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
