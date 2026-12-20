"""Build final deliverable candidates from mv14_a (14mm multi-view-filtered TSDF) + vis/mv14_a colours:
cleanup, Taubin smoothing variants, normals, colour variants."""
import os, sys, time, json
import numpy as np
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')
os.chdir(ROOT)

def tri_areas(V, F):
    a = V[F[:, 0]].astype(np.float64); b = V[F[:, 1]].astype(np.float64); c = V[F[:, 2]].astype(np.float64)
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)

def compute_normals(V, F):
    Vd = V.astype(np.float64)
    fn = np.cross(Vd[F[:, 1]] - Vd[F[:, 0]], Vd[F[:, 2]] - Vd[F[:, 0]])
    N = np.zeros((len(V), 3), np.float64)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True); ln[ln < 1e-12] = 1.0
    return (N / ln).astype(np.float32)

def face_normals(V, F):
    Vd = V.astype(np.float64)
    fn = np.cross(Vd[F[:, 1]] - Vd[F[:, 0]], Vd[F[:, 2]] - Vd[F[:, 0]])
    ln = np.linalg.norm(fn, axis=1, keepdims=True); ln[ln < 1e-12] = 1.0
    return (fn / ln)

def normals_roughness(V, F):
    """Mean angle (deg) between per-vertex normals of adjacent faces sharing an edge (sampled), plus vertex normal
    vs face normal consistency. Lower = smoother shading normals."""
    N = compute_normals(V, F)
    fn = face_normals(V, F)
    # face-normal vs vertex-normal dot (shows how much vertex normal deviates from its own triangle)
    fv = (fn * (N[F[:, 0]] + N[F[:, 1]] + N[F[:, 2]]) / 3.0).sum(1)
    ang1 = np.degrees(np.arccos(np.clip(np.abs(fv), 0, 1)))
    # edge-based normal roughness: adjacent faces normal angle
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    E.sort(axis=1)
    fid = np.tile(np.arange(len(F)), 3)
    # map (a,b) -> list of faces; for manifold edges there are 2 faces
    key = E[:, 0].astype(np.int64) * (len(V) + 1) + E[:, 1]
    order = np.argsort(key)
    ks = key[order]; fs = fid[order]
    same = ks[1:] == ks[:-1]
    a = fs[:-1][same]; b = fs[1:][same]
    dots = (fn[a] * fn[b]).sum(1)
    ang2 = np.degrees(np.arccos(np.clip(dots, -1, 1)))  # includes sign: winding consistency matters
    absang2 = np.degrees(np.arccos(np.clip(np.abs(dots), 0, 1)))
    return float(np.mean(ang1)), float(np.median(ang1)), float(np.mean(absang2)), float(np.median(absang2)), int(len(a))

def main():
    t0 = time.time()
    base = np.load(os.path.join(OUT, 'meshes', 'mv14_a.npz'))
    vis = np.load(os.path.join(OUT, 'vis', 'mv14_a.npz'))
    V = base['V']; F = base['F']; C_tsdf = base['C']
    sn = vis['supp_n']; vn = vis['viol_n']; wsum = vis['wsum']
    C_mean = vis['C_mean']; C_best = vis['C_best']
    N0 = len(V); M0 = len(F)
    print('base %d verts %d faces' % (N0, M0), flush=True)
    # cleanup: drop unsupported vertices (never agree with any depth), then small components
    keep = sn >= 1
    fk = keep[F[:, 0]] & keep[F[:, 1]] & keep[F[:, 2]]
    F1 = F[fk]
    remap = np.full(N0, -1, np.int64); remap[keep] = np.arange(int(keep.sum()))
    V1 = V[keep]; Ct = C_tsdf[keep]; Cm = C_mean[keep]; Cb = C_best[keep]; w1 = wsum[keep]; sn1 = sn[keep]; vn1 = vn[keep]
    F1 = remap[F1].astype(np.uint32)
    # degenerate
    ar = tri_areas(V1, F1.astype(np.int64))
    good = (ar > 1e-10) & (F1[:, 0] != F1[:, 1]) & (F1[:, 1] != F1[:, 2]) & (F1[:, 0] != F1[:, 2])
    F1 = F1[good]
    tm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V1.astype(np.float64)), o3d.utility.Vector3iVector(F1.astype(np.int32)))
    labels = np.asarray(tm.cluster_connected_triangles()[0]).astype(np.int64)
    cnt = np.bincount(labels); area_c = np.bincount(labels, weights=tri_areas(V1, F1.astype(np.int64)))
    keepc = (cnt >= 60) | (area_c >= 0.002)
    F2 = F1[keepc[labels]]
    used = np.zeros(len(V1), bool); used[F2.ravel()] = True
    remap2 = np.full(len(V1), -1, np.int64); remap2[used] = np.arange(int(used.sum()))
    V2 = V1[used]; Ct = Ct[used]; Cm = Cm[used]; Cb = Cb[used]; w2 = w1[used]
    F2 = remap2[F2].astype(np.uint32)
    print('cleanup: unsupported dropped %d, comps %d->%d, final %d verts %d faces, area %.2f m2 (%.1fs)' % (N0 - keep.sum(), len(cnt), int(keepc.sum()), len(V2), len(F2), tri_areas(V2, F2.astype(np.int64)).sum(), time.time() - t0), flush=True)
    # fallback colours where projection yielded nothing
    bad = w2 <= 0
    Cm[bad] = Ct[bad]; Cb[bad] = Ct[bad]
    print('no-projection fallback verts:', int(bad.sum()))
    # raw normals metrics
    print('roughness raw:', normals_roughness(V2, F2), flush=True)
    # Taubin variants
    variants = {}
    tm2 = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V2.astype(np.float64)), o3d.utility.Vector3iVector(F2.astype(np.int32)))
    for it in [2, 4, 8]:
        ts = time.time()
        tm3 = tm2.filter_smooth_taubin(number_of_iterations=it, lambda_filter=0.5, mu=-0.53)
        Vs = np.asarray(tm3.vertices, np.float32)
        disp = np.linalg.norm(Vs - V2, axis=1)
        rough = normals_roughness(Vs, F2)
        print('taubin %d: disp mean %.3f mm p95 %.3f mm max %.3f mm | roughness %s (%.1fs)' % (it, disp.mean() * 1000, np.percentile(disp, 95) * 1000, disp.max() * 1000, tuple(round(x, 3) if isinstance(x, float) else x for x in rough), time.time() - ts), flush=True)
        variants[it] = Vs
    # save candidate sets
    os.makedirs(os.path.join(OUT, 'cand'), exist_ok=True)
    for it in [0, 2, 4, 8]:
        Vs = V2 if it == 0 else variants[it]
        N = compute_normals(Vs, F2.astype(np.int64))
        # colour variants: tsdf, proj mean, proj best, blend(0.5/0.5)
        blend = np.clip(0.5 * Ct.astype(np.float32) + 0.5 * Cm.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
        np.savez(os.path.join(OUT, 'cand', 't%d.npz' % it), V=Vs.astype(np.float32), F=F2.astype(np.uint32), N=N,
                 C=Cm, C_mean=Cm, C_best=Cb, C_tsdf=Ct, C_blend=blend)
    print('done %.1fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
