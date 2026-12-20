"""Reconstruct a locally consistent TSDF mesh of room_02 and export it for the web viewer.

Usage:  python build_scene.py [--lo 480 --hi 720 --step 2 --voxel .02] [--no-bake]

Frames 480-720 are the longest stretch whose RGB-D poses stay mutually consistent
(raycast vs. frame depth: median 0.7-2.4 cm, 73-99% of pixels within 5 cm).
Vertex colours are baked from the best-viewing source frame instead of the TSDF
average, which removes the triangle-level colour noise.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
DATA = ROOT / 'temp/research_data/room_02'
POSES = ROOT / 'tree/算法对比_room02/paper2_work/runs/room02_B/poses.npy'
K = np.array([304.9494934082031, 305.06475830078125, 323.6558837890625, 200.790771484375])
FLIP = np.diag([1, -1, 1, 1])


def load_meta():
    frames = json.loads((DATA / 'frames.json').read_text(encoding='utf8'))
    poses = FLIP @ np.load(POSES) @ FLIP
    return frames, poses


def read_frame(frames, i):
    idx = int(frames[i]['index'])
    c = cv2.cvtColor(cv2.imdecode(np.fromfile(str(DATA / 'color' / ('%05d.jpg' % idx)), np.uint8),
                                  cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    d = cv2.imdecode(np.fromfile(str(DATA / 'depth' / ('%05d.png' % idx)), np.uint8), cv2.IMREAD_UNCHANGED)
    return c, d


def clean_depth(d):
    d = np.ascontiguousarray(d, dtype=np.uint16).copy()
    d[(d < 180) | (d > 5000)] = 0
    d[cv2.absdiff(d, cv2.medianBlur(d, 3)) > 100] = 0
    return d


def reconstruct(lo, hi, step, voxel, trunc):
    fx, fy, cx, cy = K
    frames, poses = load_meta()
    intr = o3d.camera.PinholeCameraIntrinsic(640, 400, fx, fy, cx, cy)
    fusion = o3d.pipelines.integration
    vol = fusion.ScalableTSDFVolume(voxel, trunc, fusion.TSDFVolumeColorType.RGB8)
    t0 = time.time()
    for i in range(lo, hi, step):
        c, d = read_frame(frames, i)
        d = clean_depth(d)
        im = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray(c)), o3d.geometry.Image(d), 1000., 5., False)
        vol.integrate(im, intr, np.linalg.inv(poses[i]))
    mesh = vol.extract_triangle_mesh()
    ids, counts, _ = mesh.cluster_connected_triangles()
    ids = np.asarray(ids); counts = np.asarray(counts)
    drop = counts[ids] < 80
    # Drop stray blobs floating outside the main room volume (the TSDF keeps
    # islands where the pose drifted during the window).
    if len(counts):
        main = np.argmax(counts)
        V0 = np.asarray(mesh.vertices); F0 = np.asarray(mesh.triangles)
        mv = V0[F0[ids == main].ravel()]
        blo, bhi = mv.min(0) - .25, mv.max(0) + .25
        for c in range(len(counts)):
            if c == main:
                continue
            cv = V0[F0[ids == c].ravel()]
            if not ((cv.max(0) >= blo).all() and (cv.min(0) <= bhi).all()):
                drop |= ids == c
    mesh.remove_triangles_by_mask(drop)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    print('reconstructed %d frames in %.1fs -> %d verts %d tris' %
          (hi - lo, time.time() - t0, len(mesh.vertices), len(mesh.triangles)))
    return mesh


def bake_colors(mesh, lo, hi, step=2, min_facing=.15, depth_tol=.008):
    """Per-vertex colour from the source frame that sees the vertex best (frontal, close)."""
    frames, poses = load_meta()
    fx, fy, cx, cy = K
    H, W = 400, 640
    V = np.asarray(mesh.vertices).astype(np.float32)
    N = np.asarray(mesh.vertex_normals).astype(np.float32)
    n = len(V)
    t0 = time.time()
    best = np.full(n, -1e9, np.float32)
    col = np.zeros((n, 3), np.float32)
    fused = np.asarray(mesh.vertex_colors).astype(np.float32)
    fused = np.clip(fused if fused.max() <= 1.0001 else fused / 255., 0, 1) * 255.
    for i in range(lo, hi, step):
        c, d = read_frame(frames, i)
        c = c.astype(np.float32)
        P = poses[i]
        # Auto-exposure / white balance drifts between frames: match this frame to the
        # TSDF average on the vertices it sees before using it as a colour source.
        if i == lo or True:
            Xc0 = (V - P[:3, 3].astype(np.float32)) @ P[:3, :3].astype(np.float32)
            z0 = Xc0[:, 2]
            u0 = fx * Xc0[:, 0] / np.maximum(z0, 1e-3) + cx
            v0 = fy * Xc0[:, 1] / np.maximum(z0, 1e-3) + cy
            m0 = (z0 > .2) & (u0 >= 1) & (u0 < W - 2) & (v0 >= 1) & (v0 < H - 2)
            j0 = np.nonzero(m0)[0]
            if len(j0) > 500:
                dz0 = d[np.round(v0[j0]).astype(int), np.round(u0[j0]).astype(int)].astype(np.float32) * .001
                k0 = (dz0 > .18) & (np.abs(dz0 - z0[j0]) < depth_tol + .004 * z0[j0])
                j0 = j0[k0]
                if len(j0) > 200:
                    s0 = c[np.round(v0[j0]).astype(int), np.round(u0[j0]).astype(int)]
                    gain = np.median(fused[j0], axis=0) / np.maximum(np.median(s0, axis=0), 1.)
                    gain = np.clip(gain, .5, 2.)
                    c = np.clip(c * gain, 0, 255.)
        c = c.astype(np.float32)
        Xc = (V - P[:3, 3].astype(np.float32)) @ P[:3, :3].astype(np.float32)
        z = Xc[:, 2]
        u = fx * Xc[:, 0] / np.maximum(z, 1e-3) + cx
        v = fy * Xc[:, 1] / np.maximum(z, 1e-3) + cy
        ok = (z > .2) & (u >= 1) & (u < W - 2) & (v >= 1) & (v < H - 2)
        idx = np.nonzero(ok)[0]
        if not len(idx):
            continue
        ui = u[idx]; vi = v[idx]
        dz = d[np.round(vi).astype(int), np.round(ui).astype(int)].astype(np.float32) * .001
        keep = (dz > .18) & (np.abs(dz - z[idx]) < depth_tol + .004 * z[idx])
        if not keep.any():
            continue
        idx = idx[keep]; ui = ui[keep]; vi = vi[keep]
        view = P[:3, 3].astype(np.float32) - V[idx]
        dist = np.linalg.norm(view, axis=1) + 1e-6
        view /= dist[:, None]
        facing = (N[idx] * view).sum(1)
        r2 = np.clip(((ui - cx) / cx) ** 2 + ((vi - cy) / cy) ** 2, 0, 1)
        score = facing / (.5 + dist) * (1. - .35 * r2)
        upd = (facing > min_facing) & (score > best[idx])
        if not upd.any():
            continue
        j = idx[upd]
        x0 = np.floor(ui[upd]).astype(int); y0 = np.floor(vi[upd]).astype(int)
        wx = (ui[upd] - x0).astype(np.float32)[:, None]
        wy = (vi[upd] - y0).astype(np.float32)[:, None]
        c0 = c[y0, x0]; c1 = c[y0, x0 + 1]
        c2 = c[y0 + 1, x0]; c3 = c[y0 + 1, x0 + 1]
        samp = (c0 * (1 - wx) + c1 * wx) * (1 - wy) + (c2 * (1 - wx) + c3 * wx) * wy
        col[j] = samp
        best[j] = score[upd]
    filled = (best > -1e8)
    # vertices never seen cleanly keep the fused colour
    col[~filled] = fused[~filled]
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(col / 255., 0, 1))
    print('baked colour for %d / %d vertices in %.1fs' % (int(filled.sum()), n, time.time() - t0))
    return mesh


def smooth_colors(mesh, iters=2):
    """Light Laplacian smoothing of the fused vertex colours (kills triangle-level noise)."""
    import scipy.sparse as sp
    C = np.asarray(mesh.vertex_colors).astype(np.float32)
    F = np.asarray(mesh.triangles)
    n = len(C)
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sp.coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n)).tocsr()
    A.data[:] = 1.
    deg = np.asarray(A.sum(1)).ravel()
    W = sp.diags(1. / np.maximum(deg, 1.)) @ A
    for _ in range(iters):
        C = .5 * C + .5 * (W @ C)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(C, 0, 1))
    return mesh


def export(mesh, lo, hi, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(out / 'room02_local.ply'), mesh,
                               write_ascii=False, write_vertex_colors=True)
    V = np.asarray(mesh.vertices).astype(np.float32)
    F = np.asarray(mesh.triangles).astype(np.int32)
    C = np.asarray(mesh.vertex_colors)
    # glTF COLOR_0 is linear; the baked colours are sRGB.
    c = np.clip(C if C.max() <= 1.0001 else C / 255., 0, 1)
    lin = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    tm = trimesh.Trimesh(V, F, vertex_colors=(lin * 255).astype(np.uint8), process=False)
    tm.export(str(out / 'room02_local.glb'))
    frames, poses = load_meta()
    views = [dict(frame=i, pose=np.asarray(poses[i]).round(6).tolist()) for i in range(lo, hi, 6)]
    fx, fy, cx, cy = K
    (out / 'views.json').write_text(json.dumps(dict(K=[fx, fy, cx, cy], views=views)), encoding='utf8')
    print('wrote %s (%d KB), %d views' % (out / 'room02_local.glb',
                                          (out / 'room02_local.glb').stat().st_size // 1024, len(views)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--lo', type=int, default=480)
    ap.add_argument('--hi', type=int, default=720)
    ap.add_argument('--step', type=int, default=2)
    ap.add_argument('--voxel', type=float, default=.02)
    ap.add_argument('--smooth', type=int, default=2, help='Laplacian colour smoothing iterations')
    ap.add_argument('--bake', action='store_true',
                    help='best-view colour bake (sharper, but noisier than the TSDF average — see NOTES)')
    ap.add_argument('--out', type=Path, default=HERE / 'out')
    a = ap.parse_args()
    mesh = reconstruct(a.lo, a.hi, a.step, a.voxel, .06)
    if a.smooth:
        mesh = smooth_colors(mesh, a.smooth)
    if a.bake:
        mesh = bake_colors(mesh, a.lo, a.hi, a.step)
    export(mesh, a.lo, a.hi, a.out)
