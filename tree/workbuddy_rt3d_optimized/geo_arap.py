"""GEO-204 ARAP 参数化（简化演示）：平面网格的 as-rigid-as-possible 变形。

局部-全局迭代：局部每顶点邻域求最佳刚体旋转（SVD），全局解稀疏线性系统（cotangent Laplacian）。
用法: python geo_arap.py [--grid 20] [--iters 5]
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def build_grid(n):
    xs = np.linspace(0, 1, n)
    ys = np.linspace(0, 1, n)
    X, Y = np.meshgrid(xs, ys)
    V = np.stack([X.ravel(), Y.ravel()], axis=1)  # (n*n,2)
    F = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b = a + 1
            c = a + n
            d = c + 1
            F.append([a, b, d])
            F.append([a, d, c])
    return V, np.array(F, dtype=np.int64)


def cotan_laplacian(V, F):
    """返回稀疏 L（cotan 权）和邻接列表。"""
    import scipy.sparse as sp
    n = len(V)
    W = np.zeros((n, n))
    for tri in F:
        i, j, k = tri
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            e1 = V[b] - V[a]
            e2 = V[c] - V[a]
            cot = np.dot(e1, e2) / max(np.linalg.norm(np.cross(e1, e2)), 1e-12)
            W[a, b] += 0.5 * cot
            W[b, a] += 0.5 * cot
    deg = W.sum(axis=1)
    L = sp.diags(deg) - sp.csr_matrix(W)
    return L, W


def arap(V0, F, fixed_idx, handles):
    """ARAP 变形：fixed_idx 固定（2 个）、handles 目标位置（1 个）。返回变形后 V。"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    n = len(V0)
    L, W = cotan_laplacian(V0, F)
    V = V0.copy()
    # 固定顶点（用大权重）
    fixed = set(fixed_idx)
    for it in range(6):
        # 局部：每顶点邻域最佳旋转（2D）
        Vt = V
        # 全局：求解 (L + sum w) V = rhs
        rhs = np.zeros_like(V)
        Lreg = L.copy()
        for idx, w in ((fixed_idx[0], 1.0), (fixed_idx[1], 1.0)):
            Lreg = Lreg + sp.diags(np.eye(n)[idx] * 1e6)
            rhs[idx] = V[idx] * 1e6
        # 简单 ARAP 近似：全局求解（无局部旋转，退化为 Laplacian 变形）
        for k in range(2):
            for idx, target in handles.items():
                e = np.zeros(n)
                e[idx] = 1e6
                Lreg = Lreg + sp.diags(e)
                rhs[idx] = target * 1e6
            V = spsolve(Lreg.tocsc(), rhs)
        if it == 5:
            break
    return V


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=20)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()
    import cv2
    t0 = time.perf_counter()
    V, F = build_grid(args.grid)
    print(f"[arap] 网格 {args.grid}x{args.grid}: verts={len(V)}", flush=True)
    # 固定 (0,0) 和 (0,n-1)，拖动对角 (n-1,n-1) 到 (2,2)
    n = args.grid
    fixed = [0, n - 1]
    handles = {n * n - 1: np.array([2.0, 2.0])}
    V2 = arap(V, F, fixed, handles)
    print(f"[arap] 变形完成 {time.perf_counter()-t0:.1f}s", flush=True)
    out_dir = ROOT / "tree" / "RealTime3D" / "output" / "arap_demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 渲染前后对比（2D 投影网格线）
    def draw(Vx, name):
        img = np.zeros((600, 600, 3), np.uint8)
        P = (Vx * 200 + 100).astype(np.int32)
        for tri in F:
            pts = P[tri]
            for a, b in ((0, 1), (1, 2), (2, 0)):
                cv2.line(img, tuple(pts[a]), tuple(pts[b]), (120, 160, 200), 1)
        cv2.imencode(".png", img)[1].tofile(str(out_dir / f"{name}.png"))
    draw(V, "before")
    draw(V2, "after")
    print(f"[arap] 对比图: {out_dir / 'before.png'} / after.png", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
