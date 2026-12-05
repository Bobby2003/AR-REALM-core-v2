"""阶段一：几何抽象粗模拟合（RANSAC 平面 + 家具 AABB 立方体 + 圆柱/球检测）-> 低多边形 OBJ。

思路：房间 = 轴对齐平面盒（地/墙/顶）+ 家具 = 聚类 AABB 立方体 + 圆柱/球 primitives。
用法: python geom_fit.py [--input mesh.stl] [--out out_dir]
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tree" / "RealTime3D"))
sys.path.insert(0, str(ROOT / "tree" / "RoomScan"))


def load_points(args):
    from rt3d_postprocess import _read_stl_binary
    if args.input:
        V, F = _read_stl_binary(args.input)
        return V
    # 优先 CoarseFine/input/ 下的 mesh，其次 RealTime3D 最近 live 输出
    in_dir = Path(__file__).resolve().parent / "input"
    cands = sorted(in_dir.glob("*.stl")) if in_dir.exists() else []
    if cands:
        V, F = _read_stl_binary(str(cands[-1]))
        return V
    cands = sorted((ROOT / "tree" / "RealTime3D" / "output").glob("live_*"))
    if not cands:
        return None
    V, F = _read_stl_binary(str(cands[-1] / "mesh.stl"))
    return V


def ransac_plane(pts, iters=300, thresh=0.015, rng=None):
    """RANSAC 平面：返回 (inlier_mask, normal, d)。"""
    rng = rng or np.random.default_rng(0)
    best = None
    n = len(pts)
    for _ in range(iters):
        ids = rng.choice(n, 3, replace=False)
        p0, p1, p2 = pts[ids]
        nrm = np.cross(p1 - p0, p2 - p0)
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        d = -nrm @ p0
        dist = np.abs(pts @ nrm + d)
        inl = dist < thresh
        cnt = int(inl.sum())
        if best is None or cnt > best[0]:
            best = (cnt, inl, nrm, d)
    if best is None:
        return np.zeros(n, bool), np.array([0, 0, 1.0]), 0.0
    return best[1], best[2], best[3]


def fit_room_box(pts):
    """RANSAC 提取大平面（地/墙/顶）-> 房间轴对齐盒（用平面法线主轴 + 位置）。"""
    big_planes = []
    remain = np.ones(len(pts), bool)
    for _ in range(8):
        sub = pts[remain]
        if len(sub) < 500:
            break
        inl, nrm, d = ransac_plane(sub, 200, 0.02)
        if inl.sum() < len(sub) * 0.05:
            break
        idx = np.nonzero(remain)[0][inl]
        big_planes.append(dict(n=nrm, d=float(d), count=int(inl.sum()),
                               center=sub[inl].mean(axis=0)))
        remain[idx] = False
    # 房间盒：用点云分位数（比平面更稳）
    lo = np.percentile(pts, 1, axis=0)
    hi = np.percentile(pts, 99, axis=0)
    return big_planes, lo, hi


def cluster_points(pts, eps=0.10, min_pts=50):
    """欧式聚类（体素网格近似，避免 sklearn 依赖）。返回簇列表（list of point arrays）。"""
    vox = np.floor(pts / eps).astype(np.int64)
    keys, inv = np.unique(vox, axis=0, return_inverse=True)
    # 体素邻接（3D 6 邻域 union-find）
    vox_index = {tuple(k): i for i, k in enumerate(keys)}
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

    for k, i in vox_index.items():
        for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            nk = (k[0] + dx, k[1] + dy, k[2] + dz)
            if nk in vox_index:
                union(i, vox_index[nk])
    roots = np.array([find(i) for i in range(len(keys))])
    _, counts = np.unique(roots, return_counts=True)
    # 簇
    pt_roots = roots[inv]
    clusters = []
    for r in np.unique(pt_roots):
        sel = pt_roots == r
        if sel.sum() >= min_pts:
            clusters.append(pts[sel])
    return clusters


def fit_primitives(pts, lo, hi):
    """拟合粗模 primitives：房间盒 + 家具 AABB 立方体 + 圆柱（垂直）。"""
    prims = []
    # 房间盒（内表面）
    prims.append(dict(type="room_box", lo=lo.tolist(), hi=hi.tolist(), normal=[0, 0, 0]))
    remain = pts.copy()
    # 去掉房间边界附近点（墙/地/顶）-> 剩余为家具
    inner_lo = lo + (hi - lo) * 0.08
    inner_hi = hi - (hi - lo) * 0.08
    m = np.all(remain >= inner_lo, axis=1) & np.all(remain <= inner_hi, axis=1)
    furn = remain[m]
    if len(furn) < 100:
        return prims
    clusters = cluster_points(furn, 0.12, 80)
    clusters = sorted(clusters, key=lambda c: -len(c))[:12]
    for c in clusters:
        clo = np.percentile(c, 2, axis=0)
        chi = np.percentile(c, 98, axis=0)
        size = chi - clo
        # 圆柱判定：垂直方向尺度大、水平方向近似圆（方差比接近 1）
        xy = c[:, :2]
        std = xy.std(axis=0)
        is_cyl = (size[1] > max(size[0], size[2]) * 1.3) and (abs(std[0] - std[1]) < 0.2 * max(std))
        prims.append(dict(type="cylinder" if is_cyl else "box",
                          center=((clo + chi) / 2).tolist(), size=size.tolist(),
                          lo=clo.tolist(), hi=chi.tolist(), n=int(len(c)),
                          radius=float(max(std[0], std[1]) * 2.0)))
    return prims


def render_coarse_tris(V, F, out_png, size=1200, yaw_deg=30, pitch_deg=25):
    """粗模三角形光栅化渲染（fillConvexPoly + 深度 + 法线着色）。"""
    import cv2
    D = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    Vs = V @ D.T
    c = Vs.mean(axis=0)
    Vc = Vs - c
    span = float(np.ptp(Vc, axis=0).max())
    scale = (size * 0.40) / max(span, 1e-6)
    ya = np.radians(yaw_deg)
    pa = np.radians(pitch_deg)
    Ry = np.array([[np.cos(ya), 0, np.sin(ya)], [0, 1, 0], [-np.sin(ya), 0, np.cos(ya)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pa), -np.sin(pa)], [0, np.sin(pa), np.cos(pa)]])
    Vr = (Vc @ Ry.T) @ Rx.T
    px = (Vr[:, 0] * scale + size / 2).astype(np.int32)
    py = (-Vr[:, 1] * scale + size / 2).astype(np.int32)
    pz = Vr[:, 2]
    fn = np.cross(Vs[F[:, 1]] - Vs[F[:, 0]], Vs[F[:, 2]] - Vs[F[:, 0]])
    fl = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fl, 1e-12)
    L = np.array([0.4, 0.6, 0.7]); L = L / np.linalg.norm(L)
    shade = np.clip(fn @ L, 0.15, 1.0) * 230
    img = np.zeros((size, size, 3), np.uint8)
    zbuf = np.full((size, size), -1e9, np.float32)
    n_room_faces = 5 * 12  # 房间盒前 5*12 个三角
    for i in np.argsort(-pz[F].mean(axis=1)):
        f = F[i]
        pts = np.stack([px[f], py[f]], axis=1)
        z = float(pz[f].mean())
        if i < n_room_faces:
            # 房间面：线框（只画边）+ 地板实心
            if i < 12:
                cv2.fillConvexPoly(img, pts, (90, 95, 105))
            else:
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    cv2.line(img, tuple(pts[a]), tuple(pts[b]), (110, 120, 140), 2)
            continue
        mask = np.zeros((size, size), np.uint8)
        try:
            cv2.fillConvexPoly(mask, pts, 1)
        except Exception:
            continue
        ys, xs = np.nonzero(mask)
        better = zbuf[ys, xs] < z
        if not better.any():
            continue
        ys, xs = ys[better], xs[better]
        zbuf[ys, xs] = z
        col = int(shade[i])
        img[ys, xs] = (col, col, col)
    cv2.imencode(".png", img)[1].tofile(str(out_png))


def prim_to_mesh(prims):
    """primitives -> (V,F) 粗模 mesh。"""
    import open3d as o3d
    verts, faces = [], []
    def add_box(lo, hi):
        lo = np.asarray(lo); hi = np.asarray(hi)
        if float((hi - lo).min()) < 0.01:
            return  # 退化盒跳过
        b = o3d.geometry.TriangleMesh.create_box(*(hi - lo))
        b.translate(lo)
        V = np.asarray(b.vertices)
        F = np.asarray(b.triangles)
        off = sum(len(v) for v in verts)
        verts.append(V)
        faces.append(F + off)
    def add_cyl(c, radius, height):
        c = np.asarray(c)
        if radius < 0.01 or height < 0.01:
            return  # 退化圆柱跳过
        m = o3d.geometry.TriangleMesh.create_cylinder(radius, height, 24)
        m.translate(c - np.array([0, height / 2, 0]))
        V = np.asarray(m.vertices)
        F = np.asarray(m.triangles)
        off = sum(len(v) for v in verts)
        verts.append(V)
        faces.append(F + off)
    for p in prims:
        if p["type"] == "room_box":
            lo, hi = np.array(p["lo"]), np.array(p["hi"])
            # 房间：地板 + 四面墙（薄）
            t = 0.02
            add_box([lo[0], lo[1], lo[2]], [hi[0], lo[1] + t, hi[2]])          # 地板
            add_box([lo[0], lo[1], lo[2]], [hi[0], hi[1], lo[2] + t])          # 后墙
            add_box([lo[0], lo[1], hi[2] - t], [hi[0], hi[1], hi[2]])          # 前墙
            add_box([lo[0], lo[1], lo[2]], [lo[0] + t, hi[1], hi[2]])          # 左墙
            add_box([hi[0] - t, lo[1], lo[2]], [hi[0], hi[1], hi[2]])          # 右墙
        elif p["type"] == "box":
            add_box(p["lo"], p["hi"])
        elif p["type"] == "cylinder":
            add_cyl(p["center"], p["radius"], p["size"][1])
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.vstack(verts), np.vstack(faces)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    pts = load_points(args)
    if pts is None or len(pts) < 500:
        print("[geom] 无输入点云", flush=True)
        return 1
    # 降采样（体素 2cm）
    q = np.round(pts / 0.02).astype(np.int64)
    uniq, inv = np.unique(q, axis=0, return_index=True)
    P = pts[inv]
    print(f"[geom] 输入: {len(pts)} -> {len(P)} 点（2cm 体素）", flush=True)
    t0 = time.perf_counter()
    planes, lo, hi = fit_room_box(P)
    print(f"[geom] 平面 {len(planes)} 个；房间盒 lo={np.round(lo,2)} hi={np.round(hi,2)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    t0 = time.perf_counter()
    prims = fit_primitives(P, lo, hi)
    print(f"[geom] primitives: {len(prims)} 个（{time.perf_counter()-t0:.1f}s）", flush=True)
    for p in prims[1:8]:
        print(f"   {p['type']} size={np.round(p['size'],2)} n={p['n']}", flush=True)
    V, F = prim_to_mesh(prims)
    out_dir = Path(args.out) if args.out else (Path(__file__).resolve().parent / "output" / ("coarse_" + time.strftime("%Y%m%d_%H%M%S")))
    out_dir.mkdir(parents=True, exist_ok=True)
    from pointcloud_to_mesh import _write_stl, _write_ply
    _write_stl(out_dir / "coarse.stl", V, F.astype(np.int64))
    _write_ply(out_dir / "coarse.ply", V, np.zeros_like(V), F.astype(np.int64))
    (out_dir / "prims.json").write_text(json.dumps(prims, indent=2), encoding="utf-8")
    # 渲染（三角形填充光栅化 + 深度 + 法线着色）
    render_coarse_tris(V, F.astype(np.int64), out_dir / "render_coarse.png", 1200, 30, 25)
    print(f"[geom] 粗模: verts={len(V)} tris={len(F)} -> {out_dir}", flush=True)
    print(f"[geom] primitives 数量: 房间盒1 + 家具{len(prims)-1}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
