"""Bake an equirectangular environment map of the reconstructed room (for IBL / reflections).

Ray-cast 512x256 directions from the room centre against the photo-textured global mesh and
store the hit colours.  In the viewer: `?envmap=out/room_env.png&env=0.6` uses it as the
scene environment instead of the generic RoomEnvironment.

    python bake_env.py [--size 512]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import cv2

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ply', type=Path, default=HERE / 'out/room02_global_fillbig.ply')
    ap.add_argument('--out', type=Path, default=HERE / 'out/room_env.png')
    ap.add_argument('--size', type=int, default=512)
    a = ap.parse_args()
    om = o3d.io.read_triangle_mesh(str(a.ply), enable_post_processing=False)
    V = np.asarray(om.vertices).astype(np.float32); F = np.asarray(om.triangles).astype(np.uint32)
    C = np.asarray(om.vertex_colors).astype(np.float32)
    if C.size and C.max() <= 1.0001:
        C = C * 255.
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(F))
    W, H = a.size, a.size // 2
    bbox = np.array([V.min(0), V.max(0)])
    center = (bbox[0] + bbox[1]) / 2
    print('probe at', np.round(center, 2), 'bbox', np.round(bbox, 2))
    xs = (np.arange(W) + .5) / W
    ys = (np.arange(H) + .5) / H
    theta = (xs - .5) * 2 * np.pi
    phi = (.5 - ys) * np.pi
    TT, PP = np.meshgrid(theta, phi)
    dx = np.cos(PP) * np.cos(TT)
    dz = np.cos(PP) * np.sin(TT)
    dy_up = np.sin(PP)
    # world +Y is down
    dirs = np.stack([dx, -dy_up, dz], -1).reshape(-1, 3).astype(np.float32)
    rays = np.concatenate([np.tile(center[None, :], (len(dirs), 1)).astype(np.float32), dirs], 1)
    res = scene.cast_rays(o3d.core.Tensor(rays))
    t = res['t_hit'].numpy()
    pid = res['primitive_ids'].numpy()
    uv = res['primitive_uvs'].numpy()
    img = np.zeros((len(dirs), 3), np.float32)
    hit = np.isfinite(t) & (pid < len(F))
    print('hit fraction', round(float(hit.mean()), 3))
    fid = F[pid[hit]]
    b = uv[hit]
    col = C[fid[:, 0]] * (1 - b[:, 0:1] - b[:, 1:2]) + C[fid[:, 1]] * b[:, 0:1] + C[fid[:, 2]] * b[:, 1:2]
    img[hit] = col
    out = np.clip(img.reshape(H, W, 3), 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    cv2.imencode('.png', img_bgr)[1].tofile(str(a.out))
    print('wrote', a.out, out.shape)


if __name__ == '__main__':
    main()
