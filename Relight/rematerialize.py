"""Re-skin the reconstructed room: find the big planes, assign PBR materials.

Why not `ALL/Material/material_pipeline.py` directly: its split keys on per-face normals
(|ny| < .3 = wall).  The TSDF surface is bumpy at the 2 cm voxel scale, so only ~31% of
the face area has a clean vertical normal and the split came out speckled (walls 29 m2,
floor 1.5 m2, others 37 m2).  Here the planes are found with RANSAC on the vertices
(open3d segment_plane) and faces are assigned by distance to the plane.

    python rematerialize.py [--walls 1 --floor 3 --ceiling 0]
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from PIL import Image
from scipy.sparse import coo_matrix, diags

HERE = Path(__file__).resolve().parent
MAT = HERE.parent / 'ALL' / 'Material'
DATA = HERE.parent / 'temp/research_data/room_02'
POSES = HERE.parent / 'tree/算法对比_room02/paper2_work/runs/room02_B/poses.npy'
UP = np.array([0., 1., 0.])           # world +Y points DOWN in this scan
K = np.array([304.9494934082031, 305.06475830078125, 323.6558837890625, 200.790771484375])


def find_planes(V, max_planes=14, dist=.02, iters=2500):
    """RANSAC planes over the vertices -> list of (normal, offset, inlier_count, centroid)."""
    rng = np.random.default_rng(0)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(V)
    planes = []
    rest = np.arange(len(V))
    t0 = time.time()
    for k in range(max_planes):
        if len(rest) < 4000:
            break
        sub = pcd.select_by_index(rng.choice(len(rest), min(30000, len(rest)), replace=False))
        model, inl = sub.segment_plane(dist, 3, iters)
        a, b, c, d = model
        n = np.array([a, b, c]); norm = np.linalg.norm(n)
        if norm < 1e-6:
            break
        n /= norm; d /= norm
        pts = V[np.abs(V @ n + d) < dist]   # full-cloud extent, not the 30k subsample
        # 2D extent of the inliers in the plane basis: a plane only "owns" faces inside it,
        # otherwise every wall face at the same height as the ceiling gets mislabelled.
        e1 = np.cross(n, UP)
        if np.linalg.norm(e1) < .2:
            e1 = np.array([1., 0., 0.])
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        uv = np.stack([pts @ e1, pts @ e2], 1)
        planes.append(dict(n=n, d=d, count=len(inl), centroid=pts.mean(0),
                           e1=e1, e2=e2, uvmin=uv.min(0) - .25, uvmax=uv.max(0) + .25))
        # drop the inliers from the working cloud
        pts_all = np.asarray(pcd.points)
        keep = np.abs(pts_all @ n + d) > dist
        rest = rest[keep]
        pcd = pcd.select_by_index(np.nonzero(keep)[0])
    print('RANSAC %d planes in %.1fs:' % (len(planes), time.time() - t0))
    for p in planes:
        print('   n=%s d=%.2f inliers=%d centroid=%s' %
              (np.round(p['n'], 2), p['d'], p['count'], np.round(p['centroid'], 2)))
    return planes


def merge_planes(planes, dot_tol=.985, d_tol=.08):
    """Merge near-duplicate planes (RANSAC re-detects the same wall with a slightly
    different tilt; leaving them separate makes the snapped surface kink)."""
    out = []
    for p in planes:
        hit = None
        for q in out:
            dot = float(p['n'] @ q['n'])
            if abs(dot) > dot_tol and abs(abs(dot) * p['d'] - q['d']) < d_tol:
                hit = q
                break
        if hit is None:
            out.append(dict(p))
            continue
        if float(p['n'] @ hit['n']) < 0:
            p = dict(p, n=-p['n'], d=-p['d'])
        w1, w2 = hit['count'], p['count']
        n = (hit['n'] * w1 + p['n'] * w2) / (w1 + w2)
        n /= np.linalg.norm(n)
        d = (hit['d'] * w1 + p['d'] * w2) / (w1 + w2)
        hit.update(n=n, d=d, count=w1 + w2,
                   centroid=(hit['centroid'] * w1 + p['centroid'] * w2) / (w1 + w2))
    return out


def classify(planes, V):
    c = V.mean(0)
    out = []
    horiz = [p for p in planes if abs(p['n'][1]) >= .93]
    # world +Y is down: the floor plane is the horizontal one with the largest centroid y,
    # the ceiling the smallest.  Horizontal planes in between are furniture tops (table).
    floor_y = max((p['centroid'][1] for p in horiz), default=0.)
    ceil_y = min((p['centroid'][1] for p in horiz), default=0.)
    for p in planes:
        n = p['n']
        ny = abs(n[1])
        if ny <= .45:
            kind = 'wall'
        elif ny >= .93:
            y = p['centroid'][1]
            if y > floor_y - .35:
                kind = 'floor'
            elif y < ceil_y + .35:
                kind = 'ceiling'
            else:
                kind = 'other'      # horizontal but mid-height: table top etc.
        else:
            # a slanted RANSAC plane (e.g. a sliver through the room): not a surface type
            kind = 'other'
        out.append(dict(p, kind=kind))
    return out


def label_faces(V, F, planes, wall_tol=.08, floor_tol=.10, ceil_tol=.12):
    """Position-only classification against the detected planes.

    Normal tests were tried first and fail on this mesh: the TSDF surface is bumpy at the
    2 cm voxel scale, roughly half of the face area has a tilted normal, so a normal
    threshold speckles the result.  The room is a box, so "is the face on the wall plane /
    floor plane / ceiling plane" is unambiguous by distance alone.
    """
    cen = V[F].mean(1)
    def dist_of(kind):
        ds = np.full(len(F), 9.)
        for p in planes:
            if p['kind'] == kind:
                ds = np.minimum(ds, np.abs(cen @ p['n'] + p['d']))
        return ds
    dw = dist_of('wall'); df = dist_of('floor'); dc = dist_of('ceiling')
    lab = np.zeros(len(F), np.int32)          # 0 others, 1 wall, 2 floor, 3 ceiling
    lab[(dw < wall_tol) & (dw < df + .03) & (dw < dc + .03)] = 1
    lab[(df < floor_tol) & (lab == 0)] = 2
    lab[(dc < ceil_tol) & (lab == 0)] = 3
    # which plane each face belongs to (nearest plane of its own kind)
    pidx = -np.ones(len(F), np.int32)
    best = np.full(len(F), 9.)
    code_of = {'wall': 1, 'floor': 2, 'ceiling': 3}
    for i, p in enumerate(planes):
        code = code_of.get(p['kind'], 0)
        if not code:
            continue
        d = np.abs(cen @ p['n'] + p['d'])
        ok = (lab == code) & (d < best)
        pidx[ok] = i
        best[ok] = d[ok]
    return lab, pidx


def _ade_classes(parser, rgb):
    """Raw ADE150 class ids -> our 5 classes. The product Parser maps ADE 14 (door) to 4
    (curtain) on purpose; here a door must NOT become curtain fabric, so only ADE 18 counts."""
    import cv2
    x = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    x -= np.float32([0.485, 0.456, 0.406]); x /= np.float32([0.229, 0.224, 0.225])
    logits = parser.net.run(None, {'pixel_values': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0]
    scores = cv2.resize(logits.transpose(1, 2, 0), rgb.shape[1::-1])
    ids = np.clip(scores.argmax(2), 0, 149)
    out = np.zeros(ids.shape, np.int32)
    out[ids == 0] = 1      # wall
    out[ids == 3] = 2      # floor
    out[ids == 8] = 3      # windowpane
    out[ids == 18] = 4     # curtain
    out[ids == 5] = 5      # ceiling
    # things that must NOT be swallowed by the wall plane: door, blackboard (painting), radiator
    out[(ids == 14) | (ids == 22) | (ids == 146) | (ids == 15) | (ids == 7) | (ids == 89)] = 6
    return out


def semantic_classes_scene(V, step=4, scene=None, poses_ref=None):
    """Same vote as semantic_classes but over the 298 keyframes of scene.npz, projected with
    the pose-graph-refined camera poses (the global mesh lives in that frame)."""
    import sys
    sys.path.insert(0, str(HERE.parent / 'RealityEdit'))
    from semantics import Parser
    scene = scene or (HERE.parent / 'RoomStudio/room02/scene.npz')
    poses_ref = poses_ref or (HERE / 'out/keyframe_poses.npy')
    s = np.load(str(scene), allow_pickle=False)
    Kk, rgb, depth, P0 = s['K'].astype(float), s['rgb'], s['depth'], s['poses']
    Q = np.load(str(poses_ref))
    T0 = P0[0] @ np.linalg.inv(Q[0])
    P = np.stack([T0 @ q for q in Q])
    parser = Parser()
    fx, fy, cx, cy = Kk
    H, W = 400, 640
    votes = np.zeros((len(V), 7), np.float32)
    for i in range(0, len(P), step):
        lab = _ade_classes(parser, rgb[i])
        Pi = P[i]
        Xc = (V - Pi[:3, 3]) @ Pi[:3, :3]
        z = Xc[:, 2]
        u = fx * Xc[:, 0] / np.maximum(z, 1e-3) + cx
        v = fy * Xc[:, 1] / np.maximum(z, 1e-3) + cy
        ok = (z > .2) & (u >= 1) & (u < W - 2) & (v >= 1) & (v < H - 2)
        j = np.nonzero(ok)[0]
        ui = u[j]; vi = v[j]
        dz = depth[i][np.round(vi).astype(int), np.round(ui).astype(int)].astype(np.float32) * .001
        keep = (dz > .18) & (np.abs(dz - z[j]) < .03 + .01 * z[j])
        j = j[keep]; ui = ui[keep]; vi = vi[keep]
        cls = lab[np.round(vi).astype(int), np.round(ui).astype(int)]
        for k in range(7):
            votes[j[cls == k], k] += 1
    total = votes.sum(1)
    cls = np.where(total > 0, votes.argmax(1), 0).astype(np.int32)
    # "prop" = things ADE called door / painting / radiator from *any* decent fraction of views
    # (majority vote loses the door because most distant views call it wall)
    frac_prop = votes[:, 6] / np.maximum(total, 1.)
    prop = (votes[:, 6] > 0) & (frac_prop > .12)
    print('semantic vertices:', {int(k): int((cls == k).sum()) for k in np.unique(cls)},
          '| prop-flag vertices', int(prop.sum()))
    return cls, prop


def semantic_classes(V, lo, hi, step=12):
    """Per-vertex ADE class (1 wall, 2 floor, 3 window, 4 curtain) from the source frames.

    Multi-view majority vote: project the vertex into each frame, require depth agreement,
    read that pixel's class.  Used to tell apart the props that the plane split lumps into
    "others" (window, curtain, AC, blackboard).
    """
    import sys, json as _json, cv2
    sys.path.insert(0, str(HERE.parent / 'RealityEdit'))
    from semantics import Parser
    parser = Parser()
    frames = _json.loads((DATA / 'frames.json').read_text(encoding='utf8'))
    poses = np.diag([1, -1, 1, 1]) @ np.load(POSES) @ np.diag([1, -1, 1, 1])
    fx, fy, cx, cy = K
    H, W = 400, 640
    votes = np.zeros((len(V), 7), np.float32)
    for i in range(lo, hi, step):
        idx = int(frames[i]['index'])
        c = cv2.cvtColor(cv2.imdecode(np.fromfile(str(DATA / 'color' / ('%05d.jpg' % idx)), np.uint8),
                                      cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        d = cv2.imdecode(np.fromfile(str(DATA / 'depth' / ('%05d.png' % idx)), np.uint8), cv2.IMREAD_UNCHANGED)
        lab = parser.predict(c)
        P = poses[i]
        Xc = (V - P[:3, 3]) @ P[:3, :3]
        z = Xc[:, 2]
        u = fx * Xc[:, 0] / np.maximum(z, 1e-3) + cx
        v = fy * Xc[:, 1] / np.maximum(z, 1e-3) + cy
        ok = (z > .2) & (u >= 1) & (u < W - 2) & (v >= 1) & (v < H - 2)
        j = np.nonzero(ok)[0]
        ui = u[j]; vi = v[j]
        dz = d[np.round(vi).astype(int), np.round(ui).astype(int)].astype(np.float32) * .001
        keep = (dz > .18) & (np.abs(dz - z[j]) < .03 + .01 * z[j])
        j = j[keep]; ui = ui[keep]; vi = vi[keep]
        cls = lab[np.round(vi).astype(int), np.round(ui).astype(int)]
        for k in range(7):
            votes[j[cls == k], k] += 1
    # vertices with no vote: -1 ; else argmax over classes 1..4 (ignore background if any)
    total = votes.sum(1)
    cls = np.where(total > 0, votes.argmax(1), 0).astype(np.int32)
    print('semantic vertices:', {int(k): int((cls == k).sum()) for k in np.unique(cls)})
    return cls


def window_quad(V, cls, planes=None, shrink=.01, front=.03):
    """One clean glass pane from the ADE 'window' vertices: PCA plane + 2D bounding box.

    The TSDF has no geometry on the glass (depth invalid) and the few faces clipped into
    the recess are ragged; a planar quad reads as a real window instead.
    """
    wv = V[cls == 3]
    if len(wv) < 100:
        return None
    c = wv.mean(0)
    _, _, vt = np.linalg.svd(wv - c, full_matrices=False)
    _, _, n = None, None, vt[2]
    # PCA in-plane axes can be rotated (the pane looked like a diamond); use a
    # horizontal / vertical basis in the plane instead (world +Y is down)
    up = np.array([0., -1., 0.])
    e1 = np.cross(n, up)
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.array([1., 0., 0.])
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    e2 = e2 / np.linalg.norm(e2)
    p2 = np.stack([(wv - c) @ e1, (wv - c) @ e2], 1)
    lo = np.percentile(p2, 1, axis=0) - shrink
    hi = np.percentile(p2, 99, axis=0) + shrink
    corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    pts = c + corners[:, :1] * e1 + corners[:, 1:] * e2
    n2 = n; d2 = -float(n @ c); s = 1.
    # Snap the pane to the wall plane the window sits in (a few cm towards the room) so it
    # sits flush with the plaster instead of poking through it.
    if planes:
        center = V.mean(0)
        wp = min((p for p in planes if p['kind'] == 'wall'),
                 key=lambda p: abs(float(p['n'] @ c + p['d'])), default=None)
        if wp is not None:
            n2 = wp['n']; s = 1. if (n2 @ center + wp['d']) > 0 else -1.
            d2 = wp['d'] - s * front
            pts = pts - ((pts @ n2 + d2)[:, None]) * n2
            print('window snapped to wall plane (offset %.2f m)' % front)
    tri = trimesh.Trimesh(pts, np.array([[0, 1, 2], [0, 2, 3]]), process=False)
    info = dict(e1=e1, e2=e2, lo=lo, hi=hi, n=n2, d=d2, s=s)
    print('window quad: %.2f x %.2f m at %s' %
          (hi[0] - lo[0], hi[1] - lo[1], np.round(c, 2)))
    return tri, info


def submesh(V, F, mask, colours=None):
    """Sub-mesh of the masked faces; also returns the original vertex indices it kept."""
    faces = F[mask]
    used = np.zeros(len(V), bool); used[faces.ravel()] = True
    idx = np.nonzero(used)[0]
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(idx))
    if colours is not None:
        return (trimesh.Trimesh(V[used], remap[faces], process=False,
                                vertex_colors=np.asarray(colours)[used]), idx)
    return trimesh.Trimesh(V[used], remap[faces], process=False), idx


def bake_ao(V, F, max_dist=2.5, n_rays=24, seed=0):
    """Hemisphere ambient occlusion per vertex (cosine-weighted ray samples)."""
    import time
    t0 = time.time()
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed)
    ao = np.ones(len(V), np.float32)
    chunk = 20000
    for s in range(0, len(V), chunk):
        idx = np.arange(s, min(s + chunk, len(V)))
        m = len(idx)
        n = N[idx]
        up = np.where(np.abs(n[:, 1:2]) > .9, np.array([[1., 0., 0.]]), np.array([[0., 1., 0.]]))
        t1 = np.cross(up, n); t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-9)
        t2 = np.cross(n, t1)
        u1 = rng.random((m, n_rays)); u2 = rng.random((m, n_rays))
        r = np.sqrt(u1); phi = 2 * np.pi * u2
        dx = r * np.cos(phi); dy = r * np.sin(phi); dz = np.sqrt(np.maximum(1 - u1, 0))
        dirs = (dx[..., None] * t1[:, None, :] + dy[..., None] * t2[:, None, :]
                + dz[..., None] * n[:, None, :])
        org = np.broadcast_to((V[idx] + n * 0.01)[:, None, :], dirs.shape)
        rays = np.concatenate([org, dirs], -1).reshape(-1, 6).astype(np.float32)
        t_hit = sc.cast_rays(o3d.core.Tensor(rays))._as_t_hit if False else \
            sc.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        t_hit = t_hit.reshape(m, n_rays)
        occl = np.isfinite(t_hit) & (t_hit < max_dist)
        ao[idx] = 1. - occl.mean(1)
    print('baked AO for %d verts in %.1fs (mean %.2f)' % (len(V), time.time() - t0, float(ao.mean())))
    return ao


def smart_uv(mesh, kind, tiling=1.0):
    uvs = np.zeros((len(mesh.vertices), 2))
    if kind in ('floor', 'ceiling', 'others'):
        uvs[:, 0] = mesh.vertices[:, 0] * tiling
        uvs[:, 1] = mesh.vertices[:, 2] * tiling
    else:
        rng = mesh.vertices.max(0) - mesh.vertices.min(0)
        if rng[0] > rng[2]:
            uvs[:, 0] = mesh.vertices[:, 2] * tiling
        else:
            uvs[:, 0] = mesh.vertices[:, 0] * tiling
        uvs[:, 1] = mesh.vertices[:, 1] * tiling
    return uvs


def pbr_mat(idx):
    # 4/5/6: procedural materials borrowed from RealityEdit (brick / wood planks / marble tiles);
    # they have no texture folder of their own
    if idx >= 4:
        try:
            import sys
            sys.path.insert(0, str(HERE.parent / 'RealityEdit'))
            import materials as RM
            import cv2
            mode = {4: 4, 5: 2, 6: 5}[idx]
            arr = RM._texture(mode)[:1024, :1024].astype(np.uint8)
            # 2x2 mosaic with random flips: doubles the texture period -> much less visible
            # tower tiling of the brick / plank pattern (the UV tile is doubled accordingly)
            rng = np.random.default_rng(7)
            tiles = []
            for bi in range(2):
                row = []
                for bj in range(2):
                    tt = arr.copy()
                    if rng.random() < .5: tt = tt[::-1]
                    if rng.random() < .5: tt = tt[:, ::-1]
                    row.append(tt)
                tiles.append(np.hstack(row))
            arr = np.vstack(tiles)
            alb = Image.fromarray(arr)
            w, h = alb.size
            lum = cv2.cvtColor(np.asarray(alb), cv2.COLOR_RGB2GRAY)
            n = RM._height_to_normal(lum, strength=1.5)
            nrm = Image.fromarray(np.clip(n.astype(np.int16) + 128, 0, 255).astype(np.uint8), 'RGB')
            rough = {4: 215, 5: 110, 6: 120}[idx]   # brick matte, wood floor semi-gloss, marble glossy
            orm = Image.new('RGB', (w, h), (255, rough, 0))
            return trimesh.visual.material.PBRMaterial(name=f'pbr_{idx}', baseColorTexture=alb,
                                                       normalTexture=nrm, metallicRoughnessTexture=orm,
                                                       occlusionTexture=orm)
        except Exception as e:
            print('procedural material failed:', e)
    d = MAT / str(idx)
    def load(p, mode='RGB'):
        return Image.open(p).convert(mode) if p.is_file() else None
    alb = load(d / f'{idx}_albedo.jpg')
    w, h = alb.size
    ao = load(d / f'{idx}_ao.jpg', 'L'); rough = load(d / f'{idx}_roughness.jpg', 'L')
    metal = load(d / f'{idx}_metallic.jpg', 'L')
    if ao is None: ao = Image.new('L', (w, h), 255)
    if rough is None: rough = Image.new('L', (w, h), 200)
    if metal is None: metal = Image.new('L', (w, h), 0)
    orm = Image.merge('RGB', (ao.resize((w, h)), rough.resize((w, h)), metal.resize((w, h))))
    # the shipped *_normal.jpg files are identical placeholders (same byte size for 1/2/3);
    # derive a tangent-space normal map from the albedo luminance instead (reuses RealityEdit)
    try:
        import sys
        sys.path.insert(0, str(HERE.parent / 'RealityEdit'))
        import cv2
        from materials import _height_to_normal
        lum = cv2.cvtColor(np.asarray(alb.convert('RGB')), cv2.COLOR_RGB2GRAY)
        n = _height_to_normal(lum, strength=1.0)
        nrm = Image.fromarray(np.clip(n.astype(np.int16) + 128, 0, 255).astype(np.uint8), 'RGB')
    except Exception:
        nrm = Image.open(d / f'{idx}_normal.jpg') if (d / f'{idx}_normal.jpg').is_file() else None
    return trimesh.visual.material.PBRMaterial(name=f'pbr_{idx}', baseColorTexture=alb,
                                               normalTexture=nrm, metallicRoughnessTexture=orm,
                                               occlusionTexture=orm)


def flat_mat(name, rgb, rough=.85):
    return trimesh.visual.material.PBRMaterial(name=name, baseColorFactor=list(rgb) + [255],
                                               metallicFactor=0., roughnessFactor=rough)


def snap_vertices(V, F, lab, pidx, planes, tol=.15, lam=.02):
    """Project structural vertices onto their planes: removes the TSDF bumpiness.

    A vertex shared by faces on two planes (wall/floor corner) is solved as the
    regularised least-squares intersection of those planes.
    """
    n = len(V)
    A = np.zeros((n, 3, 3)); b = np.zeros((n, 3)); far = np.zeros(n)
    code_of = {'wall': 1, 'floor': 2, 'ceiling': 3}
    for i, p in enumerate(planes):
        code = code_of.get(p['kind'], 0)
        if not code:
            continue
        sel = (lab == code) & (pidx == i)
        if not sel.any():
            continue
        vid = np.unique(F[sel])
        nn = p['n']; d = p['d']
        A[vid] += np.outer(nn, nn)
        b[vid] += -d * nn
        far[vid] = np.maximum(far[vid], np.abs(V[vid] @ nn + d))
    mask = (far > 0) & (far < tol)
    if not mask.any():
        return V
    Am = A[mask] + lam * np.eye(3)
    bm = b[mask] + lam * V[mask]
    x = np.linalg.solve(Am, bm[..., None])[..., 0]
    V2 = V.copy()
    V2[mask] = x
    print('snapped %d / %d structural vertices onto their planes' % (int(mask.sum()), n))
    return V2


def plane_uv(V, e1, e2, tile):
    return np.stack([(V @ e1) / tile, (V @ e2) / tile], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ply', type=Path, default=HERE / 'out/room02_local.ply')
    ap.add_argument('--out', type=Path, default=HERE / 'out/room02_remat.glb')
    ap.add_argument('--walls', type=int, default=1)
    ap.add_argument('--floor', type=int, default=3)
    ap.add_argument('--ceiling', type=int, default=0)
    ap.add_argument('--wall-tile', type=float, default=.7, help='metres per texture repeat')
    ap.add_argument('--floor-tile', type=float, default=.85)
    ap.add_argument('--ceil-tile', type=float, default=1.2)
    ap.add_argument('--no-snap', action='store_true')
    ap.add_argument('--snap-tol', type=float, default=.15)
    ap.add_argument('--no-ao', action='store_true')
    ap.add_argument('--no-semantic', action='store_true')
    ap.add_argument('--wall-tol', type=float, default=.08)
    ap.add_argument('--floor-tol', type=float, default=.10)
    ap.add_argument('--ceil-tol', type=float, default=.12)
    ap.add_argument('--lo', type=int, default=480)
    ap.add_argument('--hi', type=int, default=720)
    ap.add_argument('--global-scene', action='store_true', help='mesh is the global TSDF (refined poses)')
    ap.add_argument('--sem-step', type=int, default=4)
    a = ap.parse_args()

    om = o3d.io.read_triangle_mesh(str(a.ply), enable_post_processing=False)
    V = np.asarray(om.vertices).astype(np.float64); F = np.asarray(om.triangles)
    C = np.asarray(om.vertex_colors)
    C = np.clip(C if C.max() <= 1.0001 else C / 255., 0, 1) * 255.
    print('mesh', len(V), 'verts', len(F), 'tris')

    planes = merge_planes(classify(find_planes(V), V))
    for i, p in enumerate(planes):
        print('  plane %d: %s n=%s' % (i, p['kind'], np.round(p['n'], 2)))
    lab, pidx = label_faces(V, F, planes, wall_tol=a.wall_tol, floor_tol=a.floor_tol, ceil_tol=a.ceil_tol)
    kinds = np.array(['others', 'wall', 'floor', 'ceiling'])
    print('faces per class:', {kinds[i]: int((lab == i).sum()) for i in range(4)})

    if not a.no_semantic:
        if a.global_scene:
            cls, prop_v = semantic_classes_scene(V, step=a.sem_step)
        else:
            cls, prop_v = semantic_classes(V, a.lo, a.hi, step=12)
        # face majority over its three vertices
        v0, v1, v2 = cls[F[:, 0]], cls[F[:, 1]], cls[F[:, 2]]
        cnt = np.stack([(v0 == k).astype(np.int8) + (v1 == k) + (v2 == k) for k in range(5)], 0)
        sem = cnt.argmax(0)
        lab[sem == 3] = 4      # window
        lab[sem == 4] = 5      # curtain
        lab[sem == 6] = 0      # door / blackboard / radiator stay "others" (photo colour)
        pv = prop_v[F]
        propf = pv.sum(1) >= 2   # at least 2 of the 3 vertices flagged as a prop
        lab[propf] = 0
        # The global mesh's floor is wavy (residual pose noise, std ~0.12 m), so the plane
        # tolerance leaves patches as "others"; the ADE floor/wall/ceiling vote fills those in.
        fill = (lab == 0)
        # only let the semantic vote fill faces that are near the relevant plane (otherwise
        # the desk / blackboard get swallowed by the floor / wall class and turn brick)
        cen = V[F].mean(1)
        def near(kind, tol):
            s = np.zeros(len(F), bool)
            for q in planes:
                if q['kind'] == kind:
                    s |= np.abs(cen @ q['n'] + q['d']) < tol
            return s
        lab[fill & (sem == 2) & near('floor', .40)] = 2
        lab[fill & (sem == 1) & near('wall', .30)] = 1
        lab[fill & (sem == 5) & near('ceiling', .30)] = 3
        print('semantic override: window faces %d, curtain faces %d' %
              (int((lab == 4).sum()), int((lab == 5).sum())))
    if not a.no_snap:
        V = snap_vertices(V, F, lab, pidx, planes, tol=a.snap_tol)
    AO = None if a.no_ao else bake_ao(V, F)
    if AO is not None:
        fm_path = a.ply.with_suffix('.fill.npy')
        FM = np.load(str(fm_path)).astype(bool) if fm_path.is_file() and len(np.load(str(fm_path))) == len(F) else None
        # the fill-fan centroid vertices get an AO very different from the hole rim -> the
        # interpolation shows a fan on the wall; smooth AO over the mesh once or twice
        import scipy.sparse as sp
        i0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
        j0 = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
        A = sp.coo_matrix((np.ones(len(i0)), (i0, j0)), shape=(len(V), len(V))).tocsr()
        A = A + A.T
        d = np.asarray(A.sum(1)).ravel(); d[d == 0] = 1.
        W = sp.diags(1. / d) @ A
        for _ in range(2):
            AO = .5 * AO + .5 * (W @ AO)
        # NOTE: flattening AO on the fill-fan triangles was tried (round 38) and made a
        # bright zig-zag seam across the floor where the huge fan triangles cross it -> reverted.
    ao_nodes = {}

    wall_mat = pbr_mat(a.walls)
    floor_mat = pbr_mat(a.floor) if a.floor else flat_mat('white', (236, 236, 232))
    ceil_mat = pbr_mat(a.ceiling) if a.ceiling else flat_mat('paint_white', (236, 236, 232))

    scene = trimesh.Scene()
    code_of = {'wall': 1, 'floor': 2, 'ceiling': 3}
    # walls: one node per plane, each with its own planar UV basis
    nwall = 0
    skirt_v, skirt_f = [], []
    fp = [q for q in planes if q['kind'] == 'floor']
    floor_plane = max(fp, key=lambda q: q['count']) if fp else None
    for i, p in enumerate(planes):
        if p['kind'] != 'wall':
            continue
        sel = (lab == 1) & (pidx == i)
        if sel.sum() < 200:
            continue
        m, vid = submesh(V, F, sel)
        # flat wall -> use the plane normal (the TSDF vertex normals are noisy and make
        # the filled fan patches show up as smeared "fan" shading)
        cc = V.mean(0)
        sgn = 1. if (p['n'] @ cc + p['d']) > 0 else -1.
        m.vertex_normals = np.tile((p['n'] * sgn).astype(np.float32), (len(m.vertices), 1))
        uv = plane_uv(m.vertices, p['e1'], p['e2'], a.wall_tile * (2. if a.walls >= 4 else 1.))
        m.visual = trimesh.visual.TextureVisuals(uv=uv, material=wall_mat)
        node = 'wall_%d' % nwall
        scene.add_geometry(m, node_name=node)
        if AO is not None:
            ao_nodes[node] = AO[vid]
        nwall += 1
        print('wall_%d: faces %d, area %.1f m2' % (nwall - 1, len(m.faces), m.area))
        # skirting board: 10 cm strip along the wall/floor intersection, 1.5 cm proud of the wall
        if floor_plane is not None:
            q = floor_plane
            dline = np.cross(p['n'], q['n']); nd = float(np.linalg.norm(dline))
            if nd > 1e-6:
                dline = dline / nd
                A2 = np.stack([p['n'], q['n']]); b2 = np.array([-p['d'], -q['d']])
                x0 = A2.T @ np.linalg.solve(A2 @ A2.T, b2)
                tt = (V[vid] - x0) @ dline
                t0, t1 = float(tt.min()), float(tt.max())
                up = np.cross(dline, p['n']); up = up / np.linalg.norm(up)
                if up[1] > 0:
                    up = -up                       # world +Y is down -> "up" has negative y
                sg2 = 1. if (p['n'] @ V.mean(0) + p['d']) > 0 else -1.
                off = -sg2 * p['n'] * .015
                hgt = .10
                b0 = x0 + t0 * dline + off; b1 = x0 + t1 * dline + off
                k = len(skirt_v)
                skirt_v += [b0, b0 + hgt * up, b1, b1 + hgt * up]
                skirt_f += [[k, k + 1, k + 2], [k + 2, k + 1, k + 3]]
    if skirt_f:
        sk = trimesh.Trimesh(np.array(skirt_v, np.float32), np.array(skirt_f, np.int32), process=False)
        sk.visual = trimesh.visual.TextureVisuals(material=flat_mat('skirting', (46, 52, 62), rough=.55))
        scene.add_geometry(sk, node_name='skirting')
        if AO is not None:
            ao_nodes['skirting'] = np.ones(len(skirt_v), np.float32)
        print('skirting: %d strips' % (len(skirt_v) // 4))
    ex, ez = np.array([1., 0., 0.]), np.array([0., 0., 1.])
    for kind, mat, tile in (('floor', floor_mat, a.floor_tile), ('ceiling', ceil_mat, a.ceil_tile)):
        code = code_of[kind]
        if not (lab == code).any():
            continue
        m, vid = submesh(V, F, lab == code)
        kp = [q for q in planes if q['kind'] == kind]
        if kp:
            q = kp[0]
            cc = V.mean(0)
            sgn = 1. if (q['n'] @ cc + q['d']) > 0 else -1.
            m.vertex_normals = np.tile((q['n'] * sgn).astype(np.float32), (len(m.vertices), 1))
        uv = plane_uv(m.vertices, ex, ez, tile * (2. if (kind == 'floor' and a.floor >= 4) or (kind == 'ceiling' and a.ceiling >= 4) else 1.))
        m.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        scene.add_geometry(m, node_name=kind)
        if AO is not None:
            ao_nodes[kind] = AO[vid]
        print('%s: faces %d, area %.1f m2' % (kind, len(m.faces), m.area))
    glass_mat = trimesh.visual.material.PBRMaterial(name='glass', baseColorFactor=[176, 190, 204, 255],
                                                    metallicFactor=0.25, roughnessFactor=0.12,
                                                    emissiveFactor=[0.32, 0.36, 0.40])
    fabric_mat = trimesh.visual.material.PBRMaterial(name='fabric', baseColorFactor=[188, 170, 140, 255],
                                                     metallicFactor=0.0, roughnessFactor=0.95)
    if (lab == 4).any():
        wq = window_quad(V, cls, planes)
        quad, winfo = wq
        if quad is not None:
            quad.visual = trimesh.visual.TextureVisuals(material=glass_mat)
            scene.add_geometry(quad, node_name='window_glass')
            if AO is not None:
                ao_nodes['window_glass'] = np.ones(4, np.float32)
            # two vertical mullions on the pane (a plain white rectangle reads as a wall)
            frame_mat = flat_mat('window_frame', (58, 58, 64), rough=.5)
            n2 = winfo['n']
            qp = np.asarray(quad.vertices)          # snapped corners: 0=lo/lo 1=hi/lo 2=hi/hi 3=lo/hi
            du = qp[1] - qp[0]
            du = du / max(1e-9, np.linalg.norm(du))
            off = du * .02 - n2 * winfo['s'] * .005
            bars = []
            for frac in (1 / 3., 2 / 3.):
                bot = qp[0] * (1 - frac) + qp[1] * frac
                top = qp[3] * (1 - frac) + qp[2] * frac
                bars.append(np.array([bot - off, bot + off, top + off, top - off]))
            # outer frame: 4 border bars around the glass (4 cm wide, same depth as the mullions)
            def unit(v):
                return v / max(1e-9, np.linalg.norm(v))
            for a0, a1, inw in ((0, 1, unit(qp[3] - qp[0])), (1, 2, unit(qp[0] - qp[1])),
                                (2, 3, unit(qp[1] - qp[2])), (3, 0, unit(qp[2] - qp[3]))):
                b0 = qp[a0] - n2 * winfo['s'] * .005
                b1 = qp[a1] - n2 * winfo['s'] * .005
                bars.append(np.array([b0, b1, b1 + inw * .04, b0 + inw * .04]))
            pts = np.vstack(bars)
            tri_frames = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]
            for bi in range(4):
                k = 8 + bi * 4
                tri_frames += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
            fr = trimesh.Trimesh(pts, np.array(tri_frames), process=False)
            fr.visual = trimesh.visual.TextureVisuals(material=frame_mat)
            scene.add_geometry(fr, node_name='window_frame')
            if AO is not None:
                ao_nodes['window_frame'] = np.ones(len(pts), np.float32)
        # the ragged TSDF faces inside the recess are hidden behind the pane
        lab[lab == 4] = 9
    for code, name, mat in ((5, 'curtain', fabric_mat),):
        if not (lab == code).any():
            continue
        m, vid = submesh(V, F, lab == code)
        uv = plane_uv(m.vertices, ex, ez, 1.2)
        m.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        scene.add_geometry(m, node_name=name)
        if AO is not None:
            ao_nodes[name] = AO[vid]
        print('%s: faces %d, area %.1f m2' % (name, len(m.faces), m.area))
    others, vid = submesh(V, F, lab == 0, colours=np.clip(C, 0, 255).astype(np.uint8))
    scene.add_geometry(others, node_name='others')
    if AO is not None:
        ao_nodes['others'] = AO[vid]
    print('others faces', len(others.faces))

    scene.export(str(a.out), include_normals=True)
    stats = dict(mesh=[len(V), len(F)], snapped=not a.no_snap,
                 planes=[dict(kind=p['kind'], n=p['n'].round(3).tolist(), d=float(p['d']),
                              inliers=int(p['count'])) for p in planes],
                 faces={kinds[i]: int((lab == i).sum()) for i in range(4)},
                 walls=a.walls, floor=a.floor, ceiling=a.ceiling,
                 wall_tile=a.wall_tile, floor_tile=a.floor_tile)
    (a.out.with_suffix('.json')).write_text(json.dumps(stats, indent=2), encoding='utf8')
    if ao_nodes:
        ao_path = a.out.with_name(a.out.stem + '_ao.json')
        ao_path.write_text(json.dumps({k: [round(float(v), 3) for v in arr]
                                       for k, arr in ao_nodes.items()}), encoding='utf8')
        print('wrote', ao_path, ao_path.stat().st_size // 1024, 'KB')
    print('wrote', a.out, a.out.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
