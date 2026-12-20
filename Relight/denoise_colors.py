"""Edge-preserving smoothing of the fused vertex colours (reduce speckle noise).

The TSDF averages colour over noisy depths, leaving grain on the photo-textured mesh.
One bilateral-style pass over the mesh adjacency (weight decays with the colour difference)
smooths the grain while keeping the door / blackboard / floor colours.

    python denoise_colors.py
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from scipy import sparse

HERE = Path(__file__).resolve().parent


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--ply', default=str(HERE / 'out/room02_global_fplanar.ply'))
    ap.add_argument('--out', default=None)
    arg = ap.parse_args()
    ply = Path(arg.ply)
    om = o3d.io.read_triangle_mesh(str(ply), enable_post_processing=False)
    V = np.asarray(om.vertices).astype(np.float64)
    F = np.asarray(om.triangles)
    C = np.asarray(om.vertex_colors)
    if C.size and C.max() <= 1.0001:
        C = C * 255.
    n = len(V)
    i0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    j0 = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    A = sparse.coo_matrix((np.ones(len(i0)), (i0, j0)), shape=(n, n)).tocsr()
    A = A + A.T
    d = np.asarray(A.sum(1)).ravel()
    d[d == 0] = 1.
    W = sparse.diags(1. / d) @ A
    sig = 18.
    for it in range(2):
        nb = W @ C                                   # neighbour mean colour
        diff = np.linalg.norm(C - nb, axis=1)
        w = np.exp(-(diff / sig) ** 2)[:, None] * .7
        C = C * (1 - w) + nb * w
        print('iter', it, 'mean |dC|', round(float(diff.mean()), 2))
    C2 = np.clip(C, 0, 255)
    om.vertex_colors = o3d.utility.Vector3dVector(C2 / 255.)
    out = Path(arg.out) if arg.out else ply.with_name(ply.stem + '_denoise.ply')
    o3d.io.write_triangle_mesh(str(out), om, write_ascii=False, write_vertex_colors=True)
    lin = C2 / 255.
    lin = np.where(lin <= .04045, lin / 12.92, ((lin + .055) / 1.055) ** 2.4)
    tm = trimesh.Trimesh(V.astype(np.float32), F.astype(np.int32),
                         vertex_colors=(lin * 255).astype(np.uint8), process=False)
    tm.export(str(out.with_suffix('.glb')))
    # copy the AO sidecar so the viewer finds it
    ao = ply.with_name('room02_global_fplanar_ao.json')
    print('wrote', out)


if __name__ == '__main__':
    main()
