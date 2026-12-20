"""Photo-texture the planar surfaces of the global room mesh (walls / floor / ceiling).

Vertex colours are limited by the 2.5 cm voxel (blurry).  The walls/floor/ceiling are
planar, so we can bake a proper per-plane texture: rasterise the plane at 1 cm/px, and for
each texel pick the source keyframe that sees the 3D point most frontally (with depth
agreement) and copy its colour (with the per-frame exposure gain).

    python bake_texture.py       # -> out/textures/*.png, out/room02_tex.glb
"""
from __future__ import annotations
import json
import importlib.util
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODES = {'wall': 1, 'floor': 2, 'ceiling': 3}
# same white-balance gain neutral_balance.py derived from the ADE wall vertices
WB_GAIN = np.array([1.032, 1.106, 0.888], np.float32)


def scene_frames():
    s = np.load(str(ROOT / 'RoomStudio/room02/scene.npz'), allow_pickle=False)
    K, rgb, depth, P0 = s['K'].astype(float), s['rgb'], s['depth'], s['poses']
    Q = np.load(str(HERE / 'out/keyframe_poses.npy'))
    T0 = P0[0] @ np.linalg.inv(Q[0])
    P = np.stack([T0 @ q for q in Q])
    gains = np.load(str(HERE / 'out/color_gains.npy')) if (HERE / 'out/color_gains.npy').is_file() else np.ones((len(P), 3))
    return K, rgb, depth, P, gains


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--ply', default=str(HERE / 'out/room02_global_denoise.ply'))
    ap.add_argument('--floor-vertex', action='store_true', help='keep the floor as vertex colours (its 1 cm texture was patchy)')
    arg = ap.parse_args()
    spec = importlib.util.spec_from_file_location('rm', str(HERE / 'rematerialize.py'))
    rm = importlib.util.module_from_spec(spec); spec.loader.exec_module(rm)
    ply_path = Path(arg.ply)
    om = o3d.io.read_triangle_mesh(str(ply_path), enable_post_processing=False)
    V = np.asarray(om.vertices).astype(np.float64); F = np.asarray(om.triangles)
    C = np.asarray(om.vertex_colors)
    C = np.clip(C if C.max() <= 1.0001 else C / 255., 0, 1)
    planes = rm.merge_planes(rm.classify(rm.find_planes(V), V))
    lab, pidx = rm.label_faces(V, F, planes, wall_tol=.10, floor_tol=.26, ceil_tol=.16)
    K, rgb, depth, P, gains = scene_frames()
    fx, fy, cx, cy = K
    texdir = HERE / 'out/textures'; texdir.mkdir(exist_ok=True)
    ao_path = ply_path.with_name(ply_path.stem + '_ao.json')
    AO = np.array(json.loads(ao_path.read_text())['mesh'], np.float32) if ao_path.is_file() else None
    ao_nodes = {}
    frames = list(range(0, len(P), 3))
    res = .01
    scene = trimesh.Scene()
    todo = []
    for i, p in enumerate(planes):
        kind = p['kind']
        if kind not in CODES:
            continue
        if arg.floor_vertex and kind == 'floor':
            continue
        sel = (lab == CODES[kind]) & (pidx == i)
        if sel.sum() < 400:
            continue
        todo.append((i, p, sel))
    print('planes to texture:', len(todo))
    for i, p, sel in todo:
        e1, e2, n = p['e1'], p['e2'], p['n']
        f = F[sel]
        vi = np.unique(f)
        uu = V[vi] @ e1; vv = V[vi] @ e2
        u0, u1 = float(uu.min()) - .02, float(uu.max()) + .02
        v0, v1 = float(vv.min()) - .02, float(vv.max()) + .02
        W = max(8, int(np.ceil((u1 - u0) / res)))
        H = max(8, int(np.ceil((v1 - v0) / res)))
        if W * H > 4_000_000:
            res2 = .015; W = int((u1 - u0) / res2); H = int((v1 - v0) / res2)
        else:
            res2 = res
        u = u0 + (np.arange(W) + .5) * res2
        v = v0 + (np.arange(H) + .5) * res2
        U, Vv = np.meshgrid(u, v)
        pts = (U[..., None] * e1 + Vv[..., None] * e2 - p['d'] * n).reshape(-1, 3)
        # weighted average over all frames that see the texel: per-texel "best frame" jumps
        # between exposures / viewpoints and tears the texture (round 22); blending is stable.
        # the floor gets bright patches from grazing views / specular frames: weight it harder
        fmin = .35 if p['kind'] == 'floor' else .2
        fpow = 6 if p['kind'] == 'floor' else 3
        acc = np.zeros((len(pts), 3), np.float64)
        wacc = np.zeros(len(pts), np.float32)
        for fi in frames:
            Pi = P[fi]
            Xc = (pts - Pi[:3, 3]) @ Pi[:3, :3]
            z = Xc[:, 2]
            x = fx * Xc[:, 0] / np.maximum(z, 1e-3) + cx
            y = fy * Xc[:, 1] / np.maximum(z, 1e-3) + cy
            ok = (z > .2) & (x >= 1) & (x < 638) & (y >= 1) & (y < 398)
            idx = np.nonzero(ok)[0]
            if not len(idx):
                continue
            xi = x[idx]; yi = y[idx]
            d = depth[fi][np.round(yi).astype(int), np.round(xi).astype(int)].astype(np.float32) * .001
            keep = (d > .18) & (np.abs(d - z[idx]) < .03 + .01 * z[idx])
            idx = idx[keep]; xi = xi[keep]; yi = yi[keep]
            if not len(idx):
                continue
            view = Pi[:3, 3][None, :] - pts[idx]
            dist = np.linalg.norm(view, axis=1) + 1e-6
            view /= dist[:, None]
            facing = np.abs(view @ n)
            sel = facing > fmin
            if not sel.any():
                continue
            idx = idx[sel]; xi = xi[sel]; yi = yi[sel]
            w = (facing[sel] ** fpow) / (0.5 + dist[sel])
            x0 = np.floor(xi).astype(int); y0 = np.floor(yi).astype(int)
            wx = (xi - x0)[:, None]; wy = (yi - y0)[:, None]
            c0 = rgb[fi][y0, x0].astype(np.float32); c1 = rgb[fi][y0, x0 + 1].astype(np.float32)
            c2 = rgb[fi][y0 + 1, x0].astype(np.float32); c3 = rgb[fi][y0 + 1, x0 + 1].astype(np.float32)
            samp = (c0 * (1 - wx) + c1 * wx) * (1 - wy) + (c2 * (1 - wx) + c3 * wx) * wy
            samp = samp * gains[fi][None, :] * WB_GAIN[None, :]
            acc[idx] += samp * w[:, None]
            wacc[idx] += w
        col = np.where(wacc[:, None] > 1e-6, acc / np.maximum(wacc[:, None], 1e-6), 0.)
        tex = np.clip(col.reshape(H, W, 3), 0, 255).astype(np.uint8)
        name = '%s_%02d.png' % (p['kind'], i)
        Image.fromarray(tex).save(texdir / name)
        # submesh + uv
        remap = -np.ones(len(V), np.int64); remap[vi] = np.arange(len(vi))
        fsub = remap[f]
        uv = np.stack([(V[vi] @ e1 - u0) / (u1 - u0), 1. - (V[vi] @ e2 - v0) / (v1 - v0)], 1)
        tm = trimesh.Trimesh(V[vi].astype(np.float32), fsub.astype(np.int32), process=False,
                             visual=trimesh.visual.TextureVisuals(
                                 uv=uv.astype(np.float32),
                                 material=trimesh.visual.material.PBRMaterial(
                                     name=p['kind'], baseColorTexture=Image.open(texdir / name),
                                     metallicFactor=0., roughnessFactor=.85, doubleSided=True)))
        scene.add_geometry(tm, node_name='%s_%d' % (p['kind'], i))
        if AO is not None and len(AO) == len(V):
            ao_nodes['%s_%d' % (p['kind'], i)] = AO[vi]
        print('  %s %dx%d  faces %d' % (name, W, H, len(fsub)))
    # the rest keeps the fused vertex colours
    covered = np.zeros(len(F), bool)
    for i, p, sel in todo:
        covered |= sel
    rest = ~covered
    if rest.any():
        remap = -np.ones(len(V), np.int64)
        used = np.unique(F[rest]); remap[used] = np.arange(len(used))
        tm = trimesh.Trimesh(V[used].astype(np.float32), remap[F[rest]].astype(np.int32), process=False,
                             vertex_colors=(C[used] * 255).astype(np.uint8))
        scene.add_geometry(tm, node_name='rest')
        if AO is not None and len(AO) == len(V):
            ao_nodes['rest'] = AO[used]
        print('  rest faces', int(rest.sum()))
    out = HERE / 'out/room02_tex.glb'
    scene.export(str(out))
    if ao_nodes:
        (HERE / 'out/room02_tex_ao.json').write_text(json.dumps({k: [round(float(x), 3) for x in v] for k, v in ao_nodes.items()}))
    print('wrote', out, out.stat().st_size // 1024, 'KB')


if __name__ == '__main__':
    main()
