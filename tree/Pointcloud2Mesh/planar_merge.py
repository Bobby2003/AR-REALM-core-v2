"""平面区域合并：把共面相邻的 quad 合并成"大多边形"（混合输出）。

思路（对累积的 quad 网格做后处理）：
1. 每个 quad 计算法线/中心；
2. 邻接图：共享边的 quad 相连；法线夹角 < angle_deg 且共面距离 < dist 的合并（并查集）；
3. 每个区域拟合平面（PCA），若面积 >= min_area 且平面残差 <= planar_rmse ->
   提取区域边界顶点 -> 投影到平面 -> 2D 凸包 -> 多边形（凸包顶点序）；
   否则保留该区域的原始 quad（曲面/细节区域不动）；
4. 输出混合网格：大多边形（三角化显示）+ 保留的 quad（三角化）。

导出 OBJ 时可写多边形面（f 多顶点）与 quad 面（f 4 顶点）。
"""
from __future__ import annotations

import numpy as np


def _quad_data(verts: np.ndarray, quads: np.ndarray):
    v4 = verts[quads]  # (Q,4,3)
    # 法线（Newell 法）：cross(v1-v0, v3-v0) 近似；统一朝外
    n = np.cross(v4[:, 1] - v4[:, 0], v4[:, 3] - v4[:, 0])
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(nl, 1e-12)
    c = v4.mean(axis=1)
    # quad 面积（两个三角形面积和）
    a1 = 0.5 * np.linalg.norm(np.cross(v4[:, 1] - v4[:, 0], v4[:, 3] - v4[:, 0]), axis=1)
    a2 = 0.5 * np.linalg.norm(np.cross(v4[:, 3] - v4[:, 1], v4[:, 2] - v4[:, 1]), axis=1)
    area = a1 + a2
    return v4, n, c, area


def _plane_fit(points: np.ndarray):
    """PCA 平面拟合：返回 (中心, 法线, 残差 rmse)。"""
    c = points.mean(axis=0)
    q = points - c
    try:
        _, s, vt = np.linalg.svd(q, full_matrices=False)
        normal = vt[-1]
        resid = np.abs(q @ normal)
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        return c, normal, rmse
    except Exception:
        return c, np.array([0.0, 0.0, 1.0]), 1e9


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def merge_planar_quads(verts: np.ndarray, quads: np.ndarray,
                       angle_deg: float = 10.0, dist: float = 0.02,
                       min_area: float = 0.01, planar_rmse: float = 0.02,
                       max_polygons: int = 5000, verbose: bool = False):
    """返回 (polygons, kept_quads, poly_normals)：
    polygons: list[np.ndarray (K,3)]  大多边形顶点（世界系，沿平面）
    kept_quads: np.ndarray (M,4)      未合并的原始 quad
    """
    if verts is None or quads is None or len(quads) == 0:
        return [], np.zeros((0, 4), dtype=np.int32), []
    Q = len(quads)
    v4, n, c, area = _quad_data(verts, quads)
    cos_thr = float(np.cos(np.radians(angle_deg)))
    # 种子平面生长：区域 = 同一平面（种子法线+平面距离控制，跨面不合并）
    max_link_dist = float(max(0.03, 2.0 * float(dist)))
    plane_d = 0.010          # 到种子平面的最大距离（10mm，吸收驻波/噪声）
    cos_seed = float(np.cos(np.radians(12.0)))
    cell_size = 0.03
    cells: dict[tuple[int, int, int], list[int]] = {}
    for qi in range(Q):
        ck = (int(np.floor(c[qi, 0] / cell_size)), int(np.floor(c[qi, 1] / cell_size)),
              int(np.floor(c[qi, 2] / cell_size)))
        cells.setdefault(ck, []).append(qi)
    offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    region_of = np.full(Q, -1, dtype=np.int64)
    n_regions = 0
    for seed in range(Q):
        if region_of[seed] >= 0:
            continue
        n0 = n[seed]
        c0 = c[seed]
        region_of[seed] = n_regions
        stack = [seed]
        while stack:
            qi = stack.pop()
            ci = (int(np.floor(c[qi, 0] / cell_size)), int(np.floor(c[qi, 1] / cell_size)),
                  int(np.floor(c[qi, 2] / cell_size)))
            for off in offs:
                ck = (ci[0] + off[0], ci[1] + off[1], ci[2] + off[2])
                for qj in cells.get(ck, ()):
                    if region_of[qj] >= 0:
                        continue
                    if float(np.dot(n[qj], n0)) < cos_seed:
                        continue
                    if abs(float((c[qj] - c0) @ n0)) > plane_d:
                        continue
                    if float(np.linalg.norm(c[qj] - c[qi])) > max_link_dist:
                        continue
                    region_of[qj] = n_regions
                    stack.append(qj)
        n_regions += 1
    regions: dict[int, list[int]] = {}

    for qi in range(Q):
        regions.setdefault(int(region_of[qi]), []).append(qi)
    # 统计区域顶点（全局顶点 -> 是否边界）
    quad_vert_owner: dict[int, list[int]] = {}
    for qi in range(Q):
        for vi in quads[qi]:
            quad_vert_owner.setdefault(int(vi), []).append(qi)
    polygons = []
    poly_normals = []
    kept = []
    why = {"len1": 0, "small": 0, "rmse": 0, "hullfail": 0, "hullsmall": 0, "ok": 0}
    if verbose:
        print(f"[planar] quads={Q} regions={len(regions)}", flush=True)
    for root, qlist in regions.items():
        if len(qlist) < 2:
            kept.append(quads[qlist[0]])
            why["len1"] += 1
            continue
        region_area = float(area[qlist].sum())
        # 区域所有 quad 顶点
        qv = np.unique(quads[qlist].reshape(-1))
        pts = verts[qv]
        cen, normal, rmse = _plane_fit(pts)
        if region_area < min_area or rmse > planar_rmse or len(qv) < 4:
            kept.extend([quads[i] for i in qlist])
            why["small" if region_area < min_area else "rmse"] += 1
            if verbose and (region_area >= min_area):
                print(f"[planar] region rejected: area={region_area:.3f} rmse={rmse:.4f} "
                      f"nq={len(qlist)} nv={len(qv)}", flush=True)
            continue
        # 边界顶点：属于该区域但只被区域边界 quad 使用的顶点？
        # 简化：区域顶点投影到平面，取 2D 凸包（墙/地/桌面等凸或近凸区域效果最好）
        # 构造平面基
        u = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(u, normal))) > 0.9:
            u = np.array([0.0, 1.0, 0.0])
        u = u - normal * float(np.dot(u, normal))
        u /= max(np.linalg.norm(u), 1e-12)
        v = np.cross(normal, u)
        p2 = pts - cen
        xy = np.stack([p2 @ u, p2 @ v], axis=1)
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(xy)
            hull_pts = xy[hull.vertices]
        except Exception:
            kept.extend([quads[i] for i in qlist])
            why["hullfail"] += 1
            continue
        poly3 = cen + hull_pts[:, :1] * u + hull_pts[:, 1:2] * v
        # 面积校验（凸包面积 vs 区域面积）
        try:
            hull_area = float(ConvexHull(hull_pts).volume)  # 2D 时 volume == area
        except Exception:
            hull_area = region_area
        if hull_area < region_area * 0.3:  # 凸包明显小于区域（凹形）→ 不合并
            kept.extend([quads[i] for i in qlist])
            why["hullsmall"] += 1
            if verbose:
                print(f"[planar] hull small: hull={hull_area:.3f} region={region_area:.3f} nq={len(qlist)}", flush=True)
            continue
        if len(polygons) < max_polygons:
            polygons.append(poly3)
            poly_normals.append(normal)
            why["ok"] += 1
        else:
            kept.extend([quads[i] for i in qlist])
    if verbose:
        print(f"[planar] why={why} polygons={len(polygons)} kept_quads={len(kept)}", flush=True)
    kept_arr = np.asarray(kept, dtype=np.int32) if kept else np.zeros((0, 4), dtype=np.int32)
    return polygons, kept_arr, poly_normals


def polygons_to_tris(polygons):
    """凸多边形 -> 三角面（扇形三角化），返回 (verts, tris) 世界系。"""
    if not polygons:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    verts = []
    tris = []
    base = 0
    for poly in polygons:
        k = len(poly)
        if k < 3:
            continue
        verts.append(poly)
        for i in range(1, k - 1):
            tris.append((base, base + i, base + i + 1))
        base += k
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32)
    return np.vstack(verts), np.asarray(tris, dtype=np.int32)


def export_polygon_obj(path, polygons, kept_quads, quad_verts, y_up: bool = True):
    """导出 OBJ：大多边形（f 多顶点）+ 保留 quad（f 4 顶点）。"""
    import numpy as np

    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64) if y_up else np.eye(3)
    lines = ["# planar-merged mesh (polygons + quads)\n"]
    # 顶点：先多边形，再 quad 顶点（共享用索引）
    verts_used = {}
    next_idx = 1

    def _vid(p):
        key = (round(float(p[0]), 6), round(float(p[1]), 6), round(float(p[2]), 6))
        nonlocal next_idx
        idx = verts_used.get(key)
        if idx is None:
            q = R @ p
            lines.append(f"v {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}\n")
            idx = next_idx
            verts_used[key] = idx
            next_idx += 1
        return idx

    for poly in polygons:
        ids = [_vid(p) for p in poly]
        lines.append("f " + " ".join(str(i) for i in ids) + "\n")
    for q in kept_quads:
        pts = quad_verts[q]
        ids = [_vid(p) for p in pts]
        lines.append("f " + " ".join(str(i) for i in ids) + "\n")
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return {"ok": True, "path": str(path), "vertices": next_idx - 1,
            "polygons": len(polygons), "quads": int(len(kept_quads))}
