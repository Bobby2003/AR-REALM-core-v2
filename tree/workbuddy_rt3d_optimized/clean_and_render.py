"""模型清理 + 最终渲染：去碎片 -> Taubin 平滑 -> 顶点色跟随 -> 实体渲染。

用法:
  python clean_and_render.py --mesh <dir>/mesh_icp.ply --npz <dir>/colors_loose.npz --out <dir>
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np
import cv2
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# RoomScan 的 _write_stl 导出工具（workbuddy 副本在 tree 下，parents[2] 为项目根）
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))
from render_model import read_ply_binary, look_at, rasterize   # noqa: E402


def adjacency(F, n):
    """三角网格边邻接（稀疏矩阵），用于连通分量与平滑。"""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    e = np.concatenate([e, e[:, ::-1]], axis=0)
    data = np.ones(len(e))
    A = sp.csr_matrix((data, (e[:, 0], e[:, 1])), shape=(n, n))
    return A


def laplacian_smooth(V, F, iters=8, lam=0.5, mu=-0.53):
    """Taubin 平滑（保体积，不收缩）：L = D^-1 A - I。"""
    n = len(V)
    A = adjacency(F, n).tocsr().astype(np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    # 归一化邻接 W = D^-1 A；L = W - I
    Dinv = sp.diags(1.0 / deg)
    L = (Dinv @ A) - sp.identity(n, format="csr")
    V = V.copy()
    for _ in range(iters):
        V = V + lam * (L @ V)
        V = V + mu * (L @ V)
    return V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-cluster", type=int, default=300)
    ap.add_argument("--smooth", type=int, default=8)
    ap.add_argument("--size", type=int, default=1100)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    V, N, F = read_ply_binary(Path(args.mesh))
    z = np.load(args.npz)
    V = z["verts"].astype(np.float64); N = z["normals"].astype(np.float64)
    F = z["faces"].astype(np.int64); C = z["colors"].astype(np.float64)
    print(f"[clean] 输入 {len(V)} verts / {len(F)} tris", flush=True)

    t0 = time.perf_counter()
    # 1) 去碎片：只保留最大连通块 + 面积达标的块
    A = adjacency(F, len(V))
    ncomp, lab = connected_components(A, directed=False)
    if ncomp > 1:
        sizes = np.bincount(lab)
        keep_lab = np.where(sizes >= args.min_cluster)[0]
        if len(keep_lab) == 0:
            keep_lab = np.array([sizes.argmax()])
        keep = np.isin(lab, keep_lab)
        remap = -np.ones(len(V), dtype=np.int64)
        remap[keep] = np.arange(keep.sum())
        # 顶点按 keep 取；面按"三个顶点都保留"过滤
        fkeep = keep[F].all(axis=1)
        V2, F2, C2, N2 = V[keep], remap[F[fkeep]], C[keep], N[keep]
        print(f"[clean] 连通块 {ncomp} -> 保留 {len(keep_lab)} 块, "
              f"顶点 {len(V)}->{len(V2)} 三角 {len(F)}->{len(F2)}", flush=True)
        V, F, C, N = V2, F2, C2, N2

    # 2) Taubin 平滑
    if args.smooth > 0:
        Vs = laplacian_smooth(V, F, iters=args.smooth)
        # 顶点色按邻接平均传播（保持颜色贴合表面）
        A2 = adjacency(F, len(V)).tocsr()
        deg = np.asarray(A2.sum(axis=1)).ravel(); deg[deg == 0] = 1
        Cs = (A2 @ C) / deg[:, None]
        w = np.asarray(A2.sum(axis=1)).ravel()
        keep = w > 0
        C = np.where(keep[:, None], 0.5 * C + 0.5 * Cs, C)
        V = Vs
        print(f"[clean] 平滑 {args.smooth} 次 ({time.perf_counter()-t0:.1f}s)", flush=True)

    np.savez_compressed(out / "model_clean.npz", verts=V.astype(np.float32),
                        faces=F.astype(np.int32), normals=N.astype(np.float32),
                        colors=C.astype(np.float32))
    print(f"[clean] 保存 model_clean.npz", flush=True)

    # 3) 渲染
    Vd = V * np.array([1, -1, -1]); Nd = N * np.array([1, -1, -1])
    center = (Vd.min(0) + Vd.max(0)) / 2
    r = float(np.ptp(Vd, axis=0).max())
    views = {
        "iso":   center + r * np.array([0.9, 0.7, 1.3]),
        "front": center + r * np.array([0.0, 0.10, 1.9]),
        "top":   center + r * np.array([0.0, 1.9, 0.02]),
        "side":  center + r * np.array([1.9, 0.10, 0.0]),
    }
    for name, eye in views.items():
        t1 = time.perf_counter()
        R, t = look_at(eye, center)
        img = rasterize(Vd, Nd, F, R, t, args.size, np.array([0.5, 0.8, 0.6]), eye, args.stride, vcol=C)
        p = out / f"model_{name}.png"
        cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(str(p))
        print(f"[clean] {p} ({time.perf_counter()-t1:.1f}s)", flush=True)

    # 4) 导出干净 STL
    from pointcloud_to_mesh import _write_stl
    _write_stl(out / "model_clean.stl", V.astype(np.float32), F.astype(np.int64))
    print("[clean] 完成", flush=True)


if __name__ == "__main__":
    main()
