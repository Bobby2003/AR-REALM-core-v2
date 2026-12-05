"""白模平面检测 + 顶点投影压平（借鉴 MeshFix 的平面检测思路，主动压平）。

流程：
1. RANSAC 检测平面（顶点集 + 法线一致性）；
2. 平面内顶点投影到拟合平面（小山/起伏被压平）；
3. 迭代直到无更多平面（或达到上限）。

用法：
  python flatten_planes.py <input.ply> [output.ply]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def flatten_planes(mesh, angle_deg: float = 10.0, min_verts: int = 300,
                   max_resid: float = 0.012, max_planes: int = 8, seed: int = 0,
                   ransac_iters: int = 300):
    import open3d as o3d

    verts = np.asarray(mesh.vertices).copy()
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    vnorms = np.asarray(mesh.vertex_normals).copy()
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(verts))
    planes = []
    cos_thr = float(np.cos(np.radians(angle_deg)))
    for _ in range(max_planes):
        if len(remaining) < min_verts:
            break
        best_inl = None
        best_c = None
        best_n = None
        for _ in range(ransac_iters):
            idx = rng.choice(remaining, 3, replace=False)
            p = verts[idx]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n = n / nn
            d = np.abs((verts[remaining] - p[0]) @ n)
            inl = remaining[d < max_resid]
            if len(inl) < min_verts:
                continue
            # 法线一致性（顶点法线 vs 平面法线）
            cosv = np.abs(vnorms[inl] @ n)
            inl = inl[cosv >= cos_thr]
            if len(inl) < min_verts:
                continue
            if best_inl is None or len(inl) > len(best_inl):
                best_inl, best_c, best_n = inl, p[0], n
        if best_inl is None:
            break
        inl = best_inl
        c, n = best_c, best_n
        # 迭代重拟合
        for _ in range(4):
            pts = verts[inl]
            c = pts.mean(axis=0)
            q = pts - c
            try:
                _, _, vt = np.linalg.svd(q, full_matrices=False)
                n = vt[-1]
            except Exception:
                break
            d = np.abs(q @ n)
            inl = inl[d < max_resid]
            if len(inl) < min_verts:
                break
        if len(inl) < min_verts:
            break
        # 投影
        pts = verts[inl]
        proj = ((pts - c) @ n)[:, None]
        verts[inl] = pts - proj * n
        planes.append({"center": c.tolist(), "normal": n.tolist(), "verts": int(len(inl))})
        remaining = np.setdiff1d(remaining, inl)
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()
    return mesh, planes


def main() -> int:
    import open3d as o3d

    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_flat" + src.suffix)
    mesh = o3d.io.read_triangle_mesh(str(src))
    if len(mesh.vertices) == 0:
        print("empty mesh")
        return 1
    mesh.compute_vertex_normals()
    flat, planes = flatten_planes(mesh)
    dst.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(dst), flat, write_vertex_normals=True)
    print(f"planes={len(planes)} -> {dst}")
    for p in planes:
        print("  plane verts=", p["verts"], "normal=", [round(x, 3) for x in p["normal"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
