"""占用网络语义（特斯拉式）：mesh/点云 -> 语义分割（墙/地/顶/家具）+ 家具分类 -> 语义 primitives（喂 TripoSR）。

规则（占用语义启发式）：
- 法线垂直向上（世界 Y 下 = 法线沿 -Y）-> 地板；向下 -> 顶
- 法线水平（|ny| 小）-> 墙面
- 其余（家具表面）-> 聚类 -> AABB -> 按尺寸/高度分类（桌/椅/柜/其他）

用法: python geom_semantic.py [--input mesh.stl] [--out out_dir]
输出: semantic.json（每类 primitives）+ 语义粗模 STL + 渲染图
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tree" / "RealTime3D"), str(ROOT / "tree" / "RoomScan")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_mesh(args):
    from rt3d_postprocess import _read_stl_binary
    if args.input:
        return _read_stl_binary(args.input)
    cands = sorted((ROOT / "tree" / "RealTime3D" / "output").glob("ds_full_*"))
    if not cands:
        cands = sorted((ROOT / "tree" / "RealTime3D" / "output").glob("live_*"))
    if not cands:
        return None
    src = cands[-1]
    for name in ("clean.stl", "mesh.stl", "mesh_ba.stl"):
        p = src / name
        if p.exists():
            return _read_stl_binary(str(p))
    return None


def classify_faces(V, F):
    """按面法线语义分类：0=地面, 1=顶面, 2=墙, 3=其他（家具）。
    自适应估计"上"方向（真实相机安装方向可能不同，不硬编码世界 Y）。
    """
    tri = V[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fl, 1e-12)
    centers = tri.mean(axis=1)
    # 默认 up = -Y（世界 Y 下）
    up = np.array([0.0, -1.0, 0.0])
    # 自适应：取高度最低 15% 的面的法线均值作为 floor 法线方向
    h = centers[:, 1]
    low = centers[h >= np.percentile(h, 85)]
    if len(low) > 50:
        up_cand = fn[np.where(h >= np.percentile(h, 85))[0]].mean(axis=0)
        nrm = np.linalg.norm(up_cand)
        if nrm > 1e-6:
            up = up_cand / nrm
    ny = fn @ up
    labels = np.full(len(F), 3, dtype=np.int8)
    labels[ny > 0.7] = 0    # 地面（法线朝上 = +up）
    labels[ny < -0.7] = 1   # 顶（法线朝下 = -up）
    labels[np.abs(ny) < 0.3] = 2  # 墙/垂直面
    return labels, fn


def cluster_furniture(V, F, labels, eps=0.15, min_pts=100):
    """家具面片 -> 点聚类（体素网格近似 union-find）-> 簇列表。"""
    sel = np.where(labels == 3)[0]
    if len(sel) < 50:
        return []
    pts = V[F[sel]].reshape(-1, 3)
    if len(pts) > 300000:
        pts = pts[:: max(1, len(pts) // 300000)]
    vox = np.floor(pts / eps).astype(np.int64)
    keys, inv = np.unique(vox, axis=0, return_inverse=True)
    parent = list(range(len(keys)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    vox_index = {tuple(k): i for i, k in enumerate(keys)}
    for k, i in vox_index.items():
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            nk = (k[0] + dx, k[1] + dy, k[2] + dz)
            if nk in vox_index:
                union(i, vox_index[nk])
    roots = np.array([find(i) for i in range(len(keys))])
    pt_roots = roots[inv]
    clusters = []
    for r in np.unique(pt_roots):
        m = pt_roots == r
        if m.sum() >= min_pts:
            clusters.append(pts[m])
    clusters.sort(key=lambda c: -len(c))
    # 过滤超大簇（>3m 视为结构误分，不是家具）
    good = []
    for c in clusters:
        lo = np.percentile(c, 2, axis=0); hi = np.percentile(c, 98, axis=0)
        if float((hi - lo).max()) <= 3.0:
            good.append(c)
    return good[:16]


def classify_furniture(cluster):
    """按尺寸/高度/位置启发式分类：桌/椅/柜/床/其他。"""
    lo = np.percentile(cluster, 2, axis=0)
    hi = np.percentile(cluster, 98, axis=0)
    size = hi - lo
    w, h, d = size  # 世界：X 宽, Y 高（Y 下 -> 高度 = Y 方向尺寸）, Z 深
    # 底部高度（离地）
    bottom = hi[1]  # Y 下方向：Y 大 = 低
    if h < 0.6 and max(w, d) < 1.2:
        return "chair" if h > 0.35 else "small"
    if h < 0.85 and max(w, d) > 0.9:
        return "table"
    if h > 1.2 and min(w, d) < 0.8:
        return "cabinet"
    if h > 1.2 and max(w, d) > 1.5:
        return "wardrobe"
    if h < 0.5 and max(w, d) > 1.2:
        return "bed"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from pointcloud_to_mesh import _write_stl
    out = load_mesh(args)
    if out is None:
        print("[sem] 无输入", flush=True)
        return 1
    V, F = out
    print(f"[sem] 输入: verts={len(V)} tris={len(F)}", flush=True)
    t0 = time.perf_counter()
    labels, fn = classify_faces(V, F)
    n_floor = int((labels == 0).sum()); n_ceil = int((labels == 1).sum())
    n_wall = int((labels == 2).sum()); n_furn = int((labels == 3).sum())
    print(f"[sem] 面语义: 地面 {n_floor} ({n_floor/len(F)*100:.1f}%) 顶 {n_ceil} 墙 {n_wall} 家具 {n_furn}", flush=True)
    clusters = cluster_furniture(V, F, labels)
    print(f"[sem] 家具簇: {len(clusters)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    prims = []
    for c in clusters:
        lo = np.percentile(c, 2, axis=0)
        hi = np.percentile(c, 98, axis=0)
        center = ((lo + hi) / 2).tolist()
        size = (hi - lo).tolist()
        label = classify_furniture(c)
        prims.append(dict(label=label, center=center, size=size, lo=lo.tolist(), hi=hi.tolist(), n=int(len(c))))
        print(f"   {label}: center={np.round(center,2)} size={np.round(size,2)} n={len(c)}", flush=True)
    out_dir = Path(args.out) if args.out else (ROOT / "tree" / "RealTime3D" / "output" / ("semantic_" + time.strftime("%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "semantic.json").write_text(json.dumps(dict(
        faces=dict(floor=n_floor, ceiling=n_ceil, wall=n_wall, furniture=n_furn),
        furniture=prims), indent=2), encoding="utf-8")
    # 语义粗模：家具 AABB 立方体 + 地面/墙薄板
    import open3d as o3d
    verts, faces = [], []

    def add_box(lo, hi):
        lo = np.asarray(lo); hi = np.asarray(hi)
        if float((hi - lo).min()) < 0.01:
            return
        b = o3d.geometry.TriangleMesh.create_box(*(hi - lo))
        b.translate(lo)
        off = sum(len(v) for v in verts)
        verts.append(np.asarray(b.vertices))
        faces.append(np.asarray(b.triangles) + off)

    for p in prims:
        add_box(p["lo"], p["hi"])
    if verts:
        Vc = np.vstack(verts)
        Fc = np.vstack(faces).astype(np.int64)
        _write_stl(out_dir / "semantic_boxes.stl", Vc, Fc)
        print(f"[sem] 语义粗模: {len(Vc)} verts {len(Fc)} tris -> {out_dir / 'semantic_boxes.stl'}", flush=True)
    # 渲染
    from geom_fit import render_coarse_tris
    if verts:
        D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
        render_coarse_tris(Vc @ D.T, Fc.astype(np.int64), out_dir / "render_semantic.png", 1200, 30, 25)
        print(f"[sem] 渲染: {out_dir / 'render_semantic.png'}", flush=True)
    print(f"[sem] 完成: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
