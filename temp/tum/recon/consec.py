"""Check consecutive-frame depth reprojection consistency of GT poses + temporal offset sweep."""
import numpy as np, cv2, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon'); SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
a = np.load(os.path.join(OUT, 'assoc.npz')); K = a['K']; P = a['poses']; dp = a['dpaths']; rp = a['rpaths']; ts = a['ts']; dtd = a['dtd']
diag = np.load(os.path.join(OUT, 'diag.npz'))

def imread_u(p, f=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(p, np.uint8), f)

_cache = {}
def load(i):
    if i in _cache: return _cache[i]
    d = imread_u(os.path.join(SEQ, str(dp[i]))).astype(np.float32) * 0.2 / 1000.0
    _cache[i] = d
    if len(_cache) > 8: _cache.pop(next(iter(_cache)))
    return d

fx, fy, cx, cy = K
N = len(P)
YS, XS = np.mgrid[0:480:2, 0:640:2]

def consistency(i, j, P=P):
    di = load(i); dj = load(j)
    z = di[::2, ::2]; ok = (z > 0.3) & (z < 4.0)
    x = (XS[ok] - cx) / fx * z[ok]; y = (YS[ok] - cy) / fy * z[ok]; pc = np.stack([x, y, z[ok]], 1)
    pw = pc @ P[i][:3, :3].T + P[i][:3, 3]
    pj = (pw - P[j][:3, 3]) @ P[j][:3, :3]
    zc = pj[:, 2]; uj = fx * pj[:, 0] / zc + cx; vj = fy * pj[:, 1] / zc + cy
    inb = (zc > 0.1) & (uj >= 1) & (uj < 638) & (vj >= 1) & (vj < 478)
    ui = np.round(uj[inb]).astype(int); vi = np.round(vj[inb]).astype(int)
    dm = dj[vi, ui]; m = dm > 0
    dz = np.abs(zc[inb][m] - dm[m]); dz = np.minimum(dz, 1.0)
    if dz.size == 0: return np.nan, np.nan, 0
    return float(np.median(dz)), float((dz < 0.02).mean()), int(dz.size)

if __name__ == '__main__':
    res = np.zeros((N - 1, 3), np.float64)
    for i in range(N - 1):
        med, f2, n = consistency(i, i + 1)
        res[i] = (med, f2, n)
    print('consecutive reproj consistency: median dz p5 %.4f p25 %.4f med %.4f p75 %.4f p95 %.4f | frac<2cm p5 %.3f p25 %.3f med %.3f p75 %.3f p95 %.3f' % (*np.nanpercentile(res[:, 0], [5, 25, 50, 75, 95]), *np.nanpercentile(res[:, 1], [5, 25, 50, 75, 95])))
    ang = diag['ang']; vel = diag['vel']
    print('corr(frac2cm, ang) %.3f, corr(med dz, ang) %.3f, corr(frac2cm, vel) %.3f' % (np.corrcoef(res[:, 1], ang)[0, 1], np.corrcoef(res[:, 0], ang)[0, 1], np.corrcoef(res[:, 1], vel)[0, 1]))
    print('i med_dz frac2cm n  ang vel')
    for i in list(range(0, N - 1, 50)):
        print('%4d %.4f %.3f %5d  ang %5.1f vel %.2f' % (i, res[i, 0], res[i, 1], res[i, 2], ang[i], vel[i]))
    worst = np.argsort(res[:, 1])[:20]
    print('worst pairs:', [(int(i), round(res[i, 0], 3), round(res[i, 1], 2), round(ang[i], 1)) for i in worst])
    np.save(os.path.join(OUT, 'consec_consistency.npy'), res)
    print('frame 1020 vs nearby: j GTdpos GTang med_dz frac2cm')
    for j in [1000, 1005, 1010, 1015, 1018, 1019, 1021, 1022, 1025, 1030, 1035, 1040, 20, 30]:
        if j > 1020: med, f2, n = consistency(1020, j)
        else: med, f2, n = consistency(j, 1020)
        dpos = np.linalg.norm(P[j][:3, 3] - P[1020][:3, 3]); an = np.degrees(np.arccos(np.clip((np.trace(P[1020][:3, :3].T @ P[j][:3, :3]) - 1) / 2, -1, 1)))
        print('%4d dpos %.3f ang %5.1f med_dz %.4f frac2cm %.3f n %d' % (j, dpos, an, med, f2, n))
