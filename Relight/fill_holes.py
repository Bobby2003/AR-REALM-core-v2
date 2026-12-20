"""Fill small boundary loops of the global TSDF mesh.

The TSDF leaves open borders (12k open edges) around occlusions / low-parallax patches.
Small loops are closed with a fan from a loop centroid (colour = loop mean), larger
borders (real surface boundary) are left untouched.

    python fill_holes.py [--max-loop 64]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent


def earclip(pts2):
    """Ear-clip a simple polygon (list of 2D points) -> list of index triples (CCW)."""
    n = len(pts2)
    idx = list(range(n))
    def area2(a, b, c):
        return (pts2[b][0] - pts2[a][0]) * (pts2[c][1] - pts2[a][1]) - (pts2[b][1] - pts2[a][1]) * (pts2[c][0] - pts2[a][0])
    def inside(p, a, b, c):
        d1 = (pts2[p][0] - pts2[b][0]) * (pts2[a][1] - pts2[b][1]) - (pts2[a][0] - pts2[b][0]) * (pts2[p][1] - pts2[b][1])
        d2 = (pts2[p][0] - pts2[c][0]) * (pts2[b][1] - pts2[c][1]) - (pts2[b][0] - pts2[c][0]) * (pts2[p][1] - pts2[c][1])
        d3 = (pts2[p][0] - pts2[a][0]) * (pts2[c][1] - pts2[a][1]) - (pts2[c][0] - pts2[a][0]) * (pts2[p][1] - pts2[a][1])
        neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        return not (neg and pos)
    tris = []
    guard = 0
    while len(idx) > 2 and guard < n * n:
        guard += 1
        m = len(idx)
        done = False
        for k in range(m):
            a, b, c = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            if area2(a, b, c) <= 1e-12:
                continue
            ok = True
            for q in idx:
                if q in (a, b, c):
                    continue
                if inside(q, a, b, c):
                    ok = False; break
            if ok:
                tris.append((a, b, c))
                idx.pop(k)
                done = True
                break
        if not done:
            # no clean ear (self-intersecting / collinear projection): relax and pop any
            # strictly convex vertex so the clip always terminates
            for k in range(m):
                a, b, c = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
                if area2(a, b, c) > 1e-12:
                    tris.append((a, b, c)); idx.pop(k); done = True; break
            if not done:
                break
    return tris, idx


def boundary_loops(F):
    """Return list of vertex index lists for each closed boundary loop."""
    he = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    key = he[:, 0].astype(np.int64) * 1000003 + he[:, 1]
    rev = he[:, 1].astype(np.int64) * 1000003 + he[:, 0]
    exist = set(key.tolist())
    b = he[~np.isin(rev, list(exist))]
    # directed boundary edges: u -> v ; next edge starts at v
    nxt = {}
    for u, v in b:
        nxt.setdefault(int(u), []).append(int(v))
    loops = []
    for u in list(nxt.keys()):
        while nxt[u]:
            loop = [u]
            cur = nxt[u].pop()
            ok = True
            while cur != u:
                loop.append(cur)
                if cur not in nxt or not nxt[cur]:
                    ok = False
                    break
                cur = nxt[cur].pop()
            if ok and len(loop) >= 3:
                loops.append(loop)
    return loops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ply', type=Path, default=HERE / 'out/room02_global.ply')
    ap.add_argument('--out', type=Path, default=HERE / 'out/room02_global_fill.ply')
    ap.add_argument('--max-loop', type=int, default=64)
    ap.add_argument('--max-span', type=float, default=.8, help='skip holes whose bbox diagonal is bigger (m)')
    ap.add_argument('--fill-big', action='store_true', help='also fill the 28 large loops with a flat-colour fan')
    a = ap.parse_args()
    om = o3d.io.read_triangle_mesh(str(a.ply), enable_post_processing=False)
    V = np.asarray(om.vertices).astype(np.float64)
    F = np.asarray(om.triangles).astype(np.int32)
    C = np.asarray(om.vertex_colors)
    C = np.clip(C if C.max() <= 1.0001 else C / 255., 0, 1) * 255.
    loops = boundary_loops(F)
    sizes = np.array([len(l) for l in loops]) if loops else np.array([0])
    print('boundary loops', len(loops), 'size histogram:',
          {int(k): int((sizes == k).sum()) for k in np.unique(sizes)[:12]})
    small = []
    for l in loops:
        if not (3 <= len(l) <= a.max_loop):
            continue
        p = V[l]
        span = float(np.linalg.norm(p.max(0) - p.min(0)))
        if span <= a.max_span:
            small.append(l)
    print('fillable loops (<=%d):' % a.max_loop, len(small), 'total verts', sum(len(l) for l in small))
    if not small:
        print('nothing to fill')
        return
    if a.fill_big:
        small = list(loops)
        small.sort(key=len)
    # big loops: triangulate the boundary polygon in its best-fit plane (ear clipping) so no
    # triangle crosses outside the hole (round 38 showed the centroid fan leaves AO seams)
    big = [l for l in loops if len(l) > 64]
    small = [l for l in small if len(l) <= 64]
    newV = [V]
    newC = [C]
    newF = [F]
    base = len(V)
    for l in big:
        pts = V[l]; c = pts.mean(0)
        col = C[l].mean(0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        e1, e2 = vt[0], vt[1]
        p2 = np.stack([(pts - c) @ e1, (pts - c) @ e2], 1)
        # drop consecutive duplicate projections (they block ear clipping)
        keep = np.ones(len(l), bool)
        for k in range(len(l)):
            if np.linalg.norm(p2[k] - p2[(k + 1) % len(l)]) < 1e-7:
                keep[k] = False
        if not keep.all():
            l = [l[k] for k in range(len(l)) if keep[k]]
            pts = pts[keep]; p2 = p2[keep]
        # orient CCW in 2D (ear clipping needs a CCW polygon)
        area = 0.5 * np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1])
        if area < 0:
            p2 = p2[::-1]
        tri, rest = earclip(p2)
        if not tri:
            print('earclip failed for loop of', len(l)); continue
        if len(tri) < len(l) - 2:
            print('earclip partial %d/%d for loop of %d (leftover %d)' % (len(tri), len(l) - 2, len(l), len(rest)))
        if len(rest) >= 3:
            # close the leftover polygon with a tiny centroid fan
            rim = np.array([l[k] for k in rest])
            cc = V[rim].mean(0)
            newV.append(cc[None, :]); newC.append(col[None, :])
            ci = base; base += 1
            for k in range(len(rest)):
                newF.append(np.array([[rim[k], rim[(k + 1) % len(rest)], ci]], np.int32))
        # ensure triangles face the same way as the loop winding
        for (i0, i1, i2) in tri:
            newF.append(np.array([[l[i0], l[i1], l[i2]]], np.int32))
        C[l] = col
        print('planar-filled big loop %d verts -> %d tris' % (len(l), len(tri)))
    for l in small:
        pts = V[l]
        c = pts.mean(0)
        col = C[l].mean(0)
        m = len(l)
        if a.fill_big:
            C[l] = col          # flat-coloured fan: recolour the rim so the fan has no gradient
        newV.append(c[None, :]); newC.append(col[None, :])
        ci = base; base += 1
        for k in range(m):
            newF.append(np.array([[l[k], l[(k + 1) % m], ci]], np.int32))
    V2 = np.vstack(newV); C2 = np.vstack(newC); F2 = np.vstack(newF)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V2),
                                     o3d.utility.Vector3iVector(F2))
    mesh.vertex_colors = o3d.utility.Vector3dVector(C2 / 255.)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(a.out), mesh, write_ascii=False, write_vertex_colors=True)
    # stats
    e = np.sort(np.concatenate([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]]), 1)
    key = e[:, 0].astype(np.int64) * 1000003 + e[:, 1]
    u, cnt = np.unique(key, return_counts=True)
    print('after fill: verts %d tris %d open edges %d' % (len(V2), len(F2), int((cnt == 1).sum())))
    lin = np.clip(C2 / 255., 0, 1)
    lin = np.where(lin <= .04045, lin / 12.92, ((lin + .055) / 1.055) ** 2.4)
    tm = trimesh.Trimesh(V2.astype(np.float32), F2.astype(np.int32),
                         vertex_colors=(lin * 255).astype(np.uint8), process=False)
    tm.export(str(a.out.with_suffix('.glb')))
    # remember which faces are fill fans so AO can be made uniform on them
    fill_faces = np.zeros(len(F2), bool); fill_faces[len(F):] = True
    np.save(str(a.out.with_suffix('.fill.npy')), fill_faces)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
