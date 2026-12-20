"""Apply visibility carving rule + cleanup to a vis npz from carve_color.py, build final mesh variants, export PLY/NPZ.

Usage: python finalize.py --vis vis/base6_raw.npz --out final_base6 [--min-supp 2] [--viol-ratio 0.35] [--taubin 0]
Outputs: temp/tum/recon/meshes/final_<tag>_mean.npz / _best.npz (V,F,C,N,...) and stats json.
"""
import os, sys, time, json, argparse
import numpy as np
import open3d as o3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')

def compute_normals(V, F):
    Vd = V.astype(np.float64)
    fn = np.cross(Vd[F[:, 1]] - Vd[F[:, 0]], Vd[F[:, 2]] - Vd[F[:, 0]])
    N = np.zeros((len(V), 3), np.float64)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True); ln[ln < 1e-12] = 1.0
    return (N / ln).astype(np.float32)

def tri_areas(V, F):
    a = V[F[:, 0]].astype(np.float64); b = V[F[:, 1]].astype(np.float64); c = V[F[:, 2]].astype(np.float64)
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vis', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-supp', type=int, default=2)
    ap.add_argument('--viol-ratio', type=float, default=0.35)
    ap.add_argument('--strong-supp', type=int, default=1000000)
    ap.add_argument('--strong-viol', type=int, default=0)
    ap.add_argument('--min-faces', type=int, default=40)
    ap.add_argument('--min-area', type=float, default=0.001)
    ap.add_argument('--min-w', type=float, default=0.0, help='require colour sample weight > 0')
    ap.add_argument('--taubin', type=int, default=0)
    ap.add_argument('--taubin-lambda', type=float, default=0.5)
    ap.add_argument('--taubin-mu', type=float, default=-0.53)
    ap.add_argument('--save-clean', type=int, default=1)
    ap.add_argument('--export-ply', default='')
    ap.add_argument('--export-npz-mean', default='')
    ap.add_argument('--export-npz-best', default='')
    ap.add_argument('--colour-mode', default='mean', choices=['mean', 'best'])
    a = ap.parse_args()
    vp = a.vis if os.path.isabs(a.vis) else os.path.join(OUT, a.vis)
    z = np.load(vp)
    V = z['V']; F = z['F']; sn = z['supp_n'].astype(np.int32); vn = z['viol_n'].astype(np.int32); wsum = z['wsum'].astype(np.float32)
    C_mean = z['C_mean']; C_best = z['C_best']
    N0 = len(V); M0 = len(F)
    t0 = time.time()
    # per-vertex keep rule
    denom = np.maximum(sn + vn, 1)
    keep = (sn >= a.min_supp) & ((vn <= a.viol_ratio * denom) | ((sn >= a.strong_supp) & (vn <= a.strong_viol)))
    if a.min_w > 0:
        keep &= (wsum > a.min_w)
    # faces: all 3 vertices kept
    fk = keep[F[:, 0]] & keep[F[:, 1]] & keep[F[:, 2]]
    F1 = F[fk]
    print('rule: supp>=%d, viol_ratio<=%.2f, strong (%d,%d); min_w %.3g' % (a.min_supp, a.viol_ratio, a.strong_supp, a.strong_viol, a.min_w))
    print('vertices kept %d/%d (%.3f), faces kept %d/%d (%.3f)' % (keep.sum(), N0, keep.mean(), len(F1), M0, len(F1) / M0), flush=True)
    # compact
    remap = np.full(N0, -1, np.int64); remap[keep] = np.arange(int(keep.sum()))
    V2 = V[keep].copy(); Cm = C_mean[keep].copy(); Cb = C_best[keep].copy(); F2 = remap[F1].astype(np.uint32)
    # degenerate faces
    Vd = V2.astype(np.float64)
    ar = 0.5 * np.linalg.norm(np.cross(Vd[F2[:, 1]] - Vd[F2[:, 0]], Vd[F2[:, 2]] - Vd[F2[:, 0]]), axis=1)
    good = (ar > 1e-10) & (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    if (~good).any():
        print('removing degenerate faces', int((~good).sum()))
        F2 = F2[good]
    # connected components
    tm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vd), o3d.utility.Vector3iVector(F2.astype(np.int32)))
    labels = np.asarray(tm.cluster_connected_triangles()[0]).astype(np.int64)
    cnt = np.bincount(labels)
    area_c = np.bincount(labels, weights=tri_areas(V2, F2.astype(np.int64)))
    keepc = (cnt >= a.min_faces) | (area_c >= a.min_area)
    fk2 = keepc[labels]
    F3 = F2[fk2]
    print('components %d -> keep %d comps (>=%d faces or >=%.4f m2); faces %d -> %d' % (len(cnt), int(keepc.sum()), a.min_faces, a.min_area, len(F2), len(F3)))
    # remove unused vertices
    used = np.zeros(len(V2), bool); used[F3.ravel()] = True
    remap2 = np.full(len(V2), -1, np.int64); remap2[used] = np.arange(int(used.sum()))
    V3 = V2[used]; Cm3 = Cm[used]; Cb3 = Cb[used]; F3 = remap2[F3].astype(np.uint32)
    print('after component cleanup: %d verts, %d faces, area %.2f m2, bbox %s .. %s (%.1fs)' % (len(V3), len(F3), tri_areas(V3, F3.astype(np.int64)).sum(), V3.min(0).round(3), V3.max(0).round(3), time.time() - t0), flush=True)
    if a.taubin > 0:
        ts = time.time()
        tm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V3.astype(np.float64)), o3d.utility.Vector3iVector(F3.astype(np.int32)))
        tm = tm.filter_smooth_taubin(number_of_iterations=a.taubin, lambda_filter=a.taubin_lambda, mu=a.taubin_mu)
        Vn = np.asarray(tm.vertices, np.float32)
        disp = np.linalg.norm(Vn - V3, axis=1)
        print('taubin %d iters: displacement mean %.4f mm p95 %.4f mm max %.4f mm (%.1fs)' % (a.taubin, disp.mean() * 1000, np.percentile(disp, 95) * 1000, disp.max() * 1000, time.time() - ts), flush=True)
        V3 = Vn
    N3 = compute_normals(V3, F3.astype(np.int64))
    # orientation check: fraction of vertices whose normal faces the first-visit camera (best weight sample) — approximate via global camera centroid
    cams = np.load(os.path.join(OUT, 'assoc.npz'))['poses'][:, :3, 3]
    out = dict(V=V3.astype(np.float32), F=F3.astype(np.uint32), C=Cm3.astype(np.uint8), C_best=Cb3.astype(np.uint8), N=N3.astype(np.float32))
    stats = dict(out=a.out, nverts=int(len(V3)), nfaces=int(len(F3)), area=float(tri_areas(V3, F3.astype(np.int64)).sum()),
                 bbox_min=V3.min(0).tolist(), bbox_max=V3.max(0).tolist(), ncomp=int(keepc.sum()), taubin=a.taubin,
                 min_supp=a.min_supp, viol_ratio=a.viol_ratio, rule_t=time.time() - t0,
                 nverts_in=int(N0), nfaces_in=int(M0))
    stats['v_colour_nonzero_mean'] = int((Cm3.max(1) > 0).sum()); stats['v_colour_nonzero_best'] = int((Cb3.max(1) > 0).sum())
    op = os.path.join(OUT, 'meshes', 'final_' + a.out + '.npz')
    np.savez(op, **out)
    json.dump(stats, open(os.path.join(OUT, 'meshes', 'final_' + a.out + '.json'), 'w'), indent=1)
    print('saved', op, '%.1f MB' % (os.path.getsize(op) / 1e6), 'nonzero colour mean/best %d/%d' % (stats['v_colour_nonzero_mean'], stats['v_colour_nonzero_best']))

if __name__ == '__main__':
    main()
