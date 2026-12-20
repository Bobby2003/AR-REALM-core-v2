"""Fuse ALL room_02 keyframes with the pose-graph-refined poses into one TSDF mesh.

The drift poses (`scene.npz`) smear the mesh when two distant keyframes see the same wall;
`refine_poses.py` fixes that.  This script fuses the 298 keyframes with those poses and
reports the raycast agreement against each source depth frame.

    python build_global.py [--voxel .025]
"""
from __future__ import annotations
import argparse, time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
SCENE = HERE.parent / 'RoomStudio/room02/scene.npz'
POSES = HERE / 'out/keyframe_poses.npy'


def clean_depth(d):
    d = np.ascontiguousarray(d, dtype=np.uint16).copy()
    d[(d < 180) | (d > 5000)] = 0
    d[cv2.absdiff(d, cv2.medianBlur(d, 3)) > 100] = 0
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voxel', type=float, default=.025)
    ap.add_argument('--trunc', type=float, default=.06)
    ap.add_argument('--out', type=Path, default=HERE / 'out/room02_global.ply')
    ap.add_argument('--skip', default='', help='comma separated keyframe indices to leave out (bad colour)')
    ap.add_argument('--all-frames', action='store_true',
                    help='integrate every source frame with poses interpolated between keyframes')
    ap.add_argument('--color-gains', type=Path, default=HERE / 'out/color_gains.npy',
                    help='per-keyframe RGB gains from color_normalize.py (if the file exists)')
    a = ap.parse_args()
    s = np.load(str(SCENE), allow_pickle=False)
    K, rgb, depth = s['K'].astype(float), s['rgb'], s['depth']
    P0 = s['poses']
    Q = np.load(str(POSES))
    T0 = P0[0] @ np.linalg.inv(Q[0])
    P = np.stack([T0 @ q for q in Q])     # aligned to the drift-pose world frame
    fx, fy, cx, cy = K
    n = len(P)
    intr = o3d.camera.PinholeCameraIntrinsic(640, 400, fx, fy, cx, cy)
    fusion = o3d.pipelines.integration
    vol = fusion.ScalableTSDFVolume(a.voxel, a.trunc, fusion.TSDFVolumeColorType.RGB8)
    gains = np.load(str(a.color_gains)) if a.color_gains.is_file() else None
    print('colour gains:', 'on' if gains is not None else 'off')
    colors = rgb.copy()
    if gains is not None:
        for i in range(n):
            colors[i] = np.clip(rgb[i].astype(np.float32) * gains[i], 0, 255).astype(np.uint8)
    skip = set(int(x) for x in a.skip.split(',') if x.strip() != '')
    if skip:
        print('skipping keyframes', sorted(skip))
    t0 = time.time()
    if a.all_frames:
        from scipy.spatial.transform import Rotation, Slerp
        import json as _json
        data = HERE.parent / 'temp/research_data/room_02'
        meta = _json.loads((data / 'frames.json').read_text(encoding='utf8'))
        nf = len(meta)
        rots = Rotation.from_matrix(P[:, :3, :3])
        slerp = Slerp(np.arange(n), rots)
        n_int = 0
        for i in range(24, nf):
            k = i // 6
            if k >= n - 1:
                k = n - 2
            k = max(0, min(n - 2, k))
            if k in skip:
                continue
            frac = (i - k * 6) / 6.
            pos = P[k][:3, 3] * (1 - frac) + P[k + 1][:3, 3] * frac
            Ri = slerp([k, k + 1], [0, frac])[0].as_matrix() if False else slerp(k + frac).as_matrix()
            Pi = np.eye(4); Pi[:3, :3] = Ri; Pi[:3, 3] = pos
            idx = int(meta[i]['index'])
            c = cv2.cvtColor(cv2.imdecode(np.fromfile(str(data / 'color' / ('%05d.jpg' % idx)), np.uint8),
                                          cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            d = cv2.imdecode(np.fromfile(str(data / 'depth' / ('%05d.png' % idx)), np.uint8), cv2.IMREAD_UNCHANGED)
            if gains is not None:
                g = gains[min(k + 1, n - 1)] * (1 - frac) + gains[k] * frac
                c = np.clip(c.astype(np.float32) * g, 0, 255).astype(np.uint8)
            d = clean_depth(d)
            im = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray(c)), o3d.geometry.Image(d), 1000., 5., False)
            vol.integrate(im, intr, np.linalg.inv(Pi))
            n_int += 1
        print('integrated %d frames (interpolated poses) in %.1fs' % (n_int, time.time() - t0))
    else:
        for i in range(n):
            if i in skip:
                continue
            d = clean_depth(depth[i])
            im = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray(colors[i])), o3d.geometry.Image(d), 1000., 5., False)
            vol.integrate(im, intr, np.linalg.inv(P[i]))
        print('integrated %d keyframes in %.1fs' % (n, time.time() - t0))
    mesh = vol.extract_triangle_mesh()
    ids, counts, _ = mesh.cluster_connected_triangles()
    ids = np.asarray(ids); counts = np.asarray(counts)
    drop = counts[ids] < 80
    main_c = int(np.argmax(counts))
    V0 = np.asarray(mesh.vertices); F0 = np.asarray(mesh.triangles)
    mv = V0[F0[ids == main_c].ravel()]
    blo, bhi = mv.min(0) - .25, mv.max(0) + .25
    for c in range(len(counts)):
        if c == main_c:
            continue
        cv_ = V0[F0[ids == c].ravel()]
        if not ((cv_.max(0) >= blo).all() and (cv_.min(0) <= bhi).all()):
            drop |= ids == c
    mesh.remove_triangles_by_mask(drop)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    V = np.asarray(mesh.vertices)
    print('global mesh: %d verts %d tris bbox %s .. %s' %
          (len(V), len(mesh.triangles), np.round(V.min(0), 1), np.round(V.max(0), 1)))
    o3d.io.write_triangle_mesh(str(a.out), mesh, write_ascii=False, write_vertex_colors=True)
    # also export a web-viewer GLB (linear vertex colours) + camera views
    import json
    import trimesh
    Vv = np.asarray(mesh.vertices).astype(np.float32); Ff = np.asarray(mesh.triangles).astype(np.int32)
    Cc = np.asarray(mesh.vertex_colors)
    c = np.clip(Cc if Cc.max() <= 1.0001 else Cc / 255., 0, 1)
    lin = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    tm = trimesh.Trimesh(Vv, Ff, vertex_colors=(lin * 255).astype(np.uint8), process=False)
    tm.export(str(a.out.with_suffix('.glb')))
    views = [dict(frame=int(i * 6), pose=np.asarray(P[i]).round(6).tolist()) for i in range(n)]
    (HERE / 'out/views_global.json').write_text(json.dumps(dict(K=list(map(float, K)), views=views)), encoding='utf8')
    print('wrote', a.out.with_suffix('.glb'), 'and views_global.json')

    # agreement with source depths
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    yy, xx = np.mgrid[0:400, 0:640].astype(np.float32)
    dirs = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)], -1).reshape(-1, 3).astype(np.float32)
    stats = []
    for i in range(0, n, 12):
        Pw = P[i]
        rays = o3d.core.Tensor(np.concatenate(
            [np.broadcast_to(Pw[:3, 3].astype(np.float32), (len(dirs), 3)), dirs @ Pw[:3, :3].T], 1).astype(np.float32))
        t = sc.cast_rays(rays)['t_hit'].numpy().reshape(400, 640)
        D = depth[i].astype(np.float32) * .001
        valid = (D > .18) & (D < 5)
        hit = np.isfinite(t) & (t < 6)
        both = valid & hit
        if both.sum() < 500:
            continue
        e = np.abs(t[both] - D[both])
        stats.append((i, float(np.median(e)), float((e < .05).mean())))
    med = [s[1] for s in stats]; fr = [s[2] for s in stats]
    print('raycast vs depth (%d frames): median err mean %.3f max %.3f ; frac<5cm mean %.2f min %.2f' %
          (len(stats), float(np.mean(med)), float(np.max(med)), float(np.mean(fr)), float(np.min(fr))))
    for s_ in stats[::4]:
        print('   kf %3d  med %.3f  frac %.2f' % s_)


if __name__ == '__main__':
    main()
