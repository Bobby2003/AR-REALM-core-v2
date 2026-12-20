"""CPU raycast renderer for the reconstructed mesh, for quick verification against the source frames.

    python render_py.py --frames 490,588,630 [--ply out/room02_local.ply]
Writes Relight/_check_<frame>.png (source | render) and prints the per-frame mean difference.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / 'temp/research_data/room_02'
POSES = ROOT / 'tree/算法对比_room02/paper2_work/runs/room02_B/poses.npy'
K = np.array([304.9494934082031, 305.06475830078125, 323.6558837890625, 200.790771484375])
FX, FY, CX, CY = K
W, H = 640, 400


def load(frame_idx):
    frames = json.loads((DATA / 'frames.json').read_text(encoding='utf8'))
    poses = np.diag([1, -1, 1, 1]) @ np.load(POSES) @ np.diag([1, -1, 1, 1])
    idx = int(frames[frame_idx]['index'])
    c = cv2.cvtColor(cv2.imdecode(np.fromfile(str(DATA / 'color' / ('%05d.jpg' % idx)), np.uint8),
                                  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return c, poses[frame_idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', default='490,588,630')
    ap.add_argument('--ply', type=Path, default=HERE / 'out/room02_local.ply')
    a = ap.parse_args()
    mesh = o3d.io.read_triangle_mesh(str(a.ply), enable_post_processing=False)
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles); C = np.asarray(mesh.vertex_colors)
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dirs = np.stack([(xx - CX) / FX, (yy - CY) / FY, np.ones_like(xx)], -1).reshape(-1, 3).astype(np.float32)
    for k in [int(s) for s in a.frames.split(',')]:
        c, P = load(k)
        rays = o3d.core.Tensor(np.concatenate(
            [np.broadcast_to(P[:3, 3].astype(np.float32), (len(dirs), 3)), dirs @ P[:3, :3].T], 1).astype(np.float32))
        r = sc.cast_rays(rays)
        t = r['t_hit'].numpy().reshape(H, W); pid = r['primitive_ids'].numpy().reshape(H, W)
        uv = r['primitive_uvs'].numpy().reshape(H, W, 2)
        hit = np.isfinite(t) & (t < 6)
        img = np.zeros((H, W, 3), np.uint8)
        tri = F[pid[hit]]; w1, w2 = uv[hit][:, 0], uv[hit][:, 1]
        img[hit] = np.clip((C[tri[:, 0]] * (1 - w1 - w2)[:, None] + C[tri[:, 1]] * w1[:, None]
                            + C[tri[:, 2]] * w2[:, None]) * 255, 0, 255).astype(np.uint8)
        print('frame %d  mean |diff| %.1f  hit %.2f' %
              (k, np.abs(c.astype(float) - img.astype(float)).mean(), hit.mean()))
        cv2.imencode('.png', np.hstack([c, img])[:, :, ::-1])[1].tofile(str(HERE / ('_check_%d.png' % k)))


if __name__ == '__main__':
    main()
