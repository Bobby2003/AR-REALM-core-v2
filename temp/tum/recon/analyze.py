"""Analyse a TSDF mesh npz: components, areas, bboxes; save cleaned mesh if requested."""
import os, sys, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')

def tri_areas(V, F):
    a = V[F[:, 0]]; b = V[F[:, 1]]; c = V[F[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    a = ap.parse_args()
    p = os.path.join(OUT, 'meshes', a.name + '.npz')
    z = np.load(p)
    print('keys', z.files)
    V = z['V']; F = z['F']
    print('name', a.name, 'verts', len(V), 'faces', len(F), 'bbox', V.min(0).round(3), V.max(0).round(3))
    area = tri_areas(V, F)
    print('total area %.2f m2, mean tri area %.3e' % (area.sum(), area.mean()))
    labels = z['comp_labels'] if 'comp_labels' in z.files else None
    if labels is None:
        sys.exit(0)
    cnt = np.bincount(labels); ncomp = len(cnt)
    order = np.argsort(-cnt)
    tot = cnt.sum()
    for k in [1, 5, 10, 20, 50]:
        print('top %2d comps cover %.3f of faces' % (k, cnt[order[:k]].sum() / tot))
    for thr in [10, 50, 100, 500, 1000, 5000, 20000]:
        m = cnt >= thr
        print('  comps with >=%6d faces: %6d comps, %8d faces (%.3f)' % (thr, m.sum(), cnt[m].sum(), cnt[m].sum() / tot))
    print('top 15 comps:')
    fa = np.bincount(labels, weights=area, minlength=ncomp)
    for r in range(15):
        c = order[r]
        fi = labels == c
        vids = np.unique(F[fi])
        pts = V[vids]
        print('  #%2d label %6d faces %8d area %.3f m2 bbox %s .. %s' % (r, c, cnt[c], fa[c], pts.min(0).round(2), pts.max(0).round(2)))

if __name__ == '__main__':
    main()
