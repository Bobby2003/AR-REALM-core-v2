"""局部平面合并（实时预览用）：按空间块把共面 quad 合并成多边形。

与 planar_merge.py（离线全量区域生长）的区别：
- 不做 BFS 区域生长，按固定 cell（0.2m）分组，块内共面 quad 合并 —— 纯 numpy + 小凸包，毫秒级；
- 效果：平面区域变成 0.2m 级别的多边形块（网格线大幅减少），曲面保留小 quad；
- 适合实时预览；整面墙的单个大多边形仍走离线 planar_merge。

返回 (polygons, kept_quads)，与 planar_merge 接口一致。
"""
from __future__ import annotations

import numpy as np


def merge_planar_local(verts: np.ndarray, quads: np.ndarray,
                       cell: float = 0.2, angle_deg: float = 15.0):
    if verts is None or quads is None or len(quads) == 0:
        return [], np.zeros((0, 4), dtype=np.int32)
    v4 = verts[quads]  # (Q,4,3)
    c = v4.mean(axis=1)
    n = np.cross(v4[:, 1] - v4[:, 0], v4[:, 3] - v4[:, 0])
    nl = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(nl, 1e-12)
    keys = np.floor(c / cell).astype(np.int64)
    # 线性化 key
    kk = (keys[:, 0] * 1000003 + keys[:, 1] * 10007 + keys[:, 2])
    uniq, inv = np.unique(kk, return_inverse=True)
    cos_thr = float(np.cos(np.radians(angle_deg)))
    polys: list[np.ndarray] = []
    kept: list[np.ndarray] = []
    try:
        from scipy.spatial import ConvexHull
    except Exception:
        return [], np.asarray(quads, dtype=np.int32)
    for gi in range(len(uniq)):
        idx = np.nonzero(inv == gi)[0]
        if len(idx) < 2:
            kept.append(quads[idx[0]])
            continue
        nmean = n[idx].mean(axis=0)
        nn = np.linalg.norm(nmean)
        if nn < 1e-9:
            kept.extend([quads[i] for i in idx])
            continue
        nmean = nmean / nn
        sel = np.dot(n[idx], nmean) > cos_thr
        idx_sel = idx[sel]
        if len(idx_sel) < 2:
            kept.extend([quads[i] for i in idx])
            continue
        pts = v4[idx_sel].reshape(-1, 3)
        cmean = pts.mean(axis=0)
        # 平面基
        u = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(u, nmean))) > 0.9:
            u = np.array([0.0, 1.0, 0.0])
        u = u - nmean * float(np.dot(u, nmean))
        u /= max(np.linalg.norm(u), 1e-12)
        v = np.cross(nmean, u)
        p2 = pts - cmean
        xy = np.stack([p2 @ u, p2 @ v], axis=1)
        try:
            hull = ConvexHull(xy)
            hxy = xy[hull.vertices]
        except Exception:
            kept.extend([quads[i] for i in idx])
            continue
        poly3 = cmean + hxy[:, :1] * u + hxy[:, 1:2] * v
        if len(poly3) < 3:
            kept.extend([quads[i] for i in idx])
            continue
        polys.append(poly3.astype(np.float64))
    kept_arr = np.asarray(kept, dtype=np.int32) if kept else np.zeros((0, 4), dtype=np.int32)
    return polys, kept_arr


def polygons_to_tris(polygons):
    """凸多边形 -> 三角面（与 planar_merge 中同名函数一致）。"""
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
