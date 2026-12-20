"""Re-associate TUM fr1_room raw RGB/depth/GT directly from raw files (fast PNG reads instead of slow npz per-frame access).
Reproduces Relight/tum_to_scene.py association and verifies against temp/tum/fr1_room_52full.npz poses/frames.
Saves temp/tum/recon/assoc.npz (pose c2w aligned+centred, rgb/depth paths, timestamps, K).
"""
import os, sys, time
import numpy as np, cv2

cv2.setNumThreads(1)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room')
OUT = os.path.join(ROOT, 'temp', 'tum', 'recon')

def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)

def read_list(path):
    rows = []
    for l in open(path, encoding='utf8', errors='ignore'):
        l = l.strip()
        if not l or l.startswith('#'):
            continue
        p = l.split()
        rows.append((float(p[0]), p[1:]))
    return rows

def slerp_quat(q0, q1, u):
    q0 = np.asarray(q0, float); q1 = np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0); return q / np.linalg.norm(q)
    th = np.arccos(np.clip(d, -1, 1)); th0 = th * (1 - u); th1 = th * u
    return (np.sin(th0) * q0 + np.sin(th1) * q1) / np.sin(th)

def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], float)

def gt_at(ts, P, Q, t):
    i = int(np.searchsorted(ts, t))
    if i <= 0 or i >= len(ts):
        return None
    t0, t1 = ts[i - 1], ts[i]
    if t - t0 > 0.05 or t1 - t > 0.05:
        return None
    u = (t - t0) / (t1 - t0)
    p = (1 - u) * P[i - 1] + u * P[i]
    q = slerp_quat(Q[i - 1], Q[i], u)
    T = np.eye(4); T[:3, :3] = quat_to_R(q); T[:3, 3] = p
    return T

def main():
    rgb = read_list(os.path.join(SEQ, 'rgb.txt'))
    depth = read_list(os.path.join(SEQ, 'depth.txt'))
    gt = read_list(os.path.join(SEQ, 'groundtruth.txt'))
    gts = np.array([g[0] for g in gt]); gp = np.array([[float(x) for x in g[1][:3]] for g in gt]); gq = np.array([[float(x) for x in g[1][3:7]] for g in gt])
    dts = np.array([d[0] for d in depth])
    pairs = []
    for rt, rp in rgb:
        j = int(np.argmin(np.abs(dts - rt)))
        if abs(dts[j] - rt) <= 0.02:
            pairs.append((rt, rp[0], depth[j][1][0], dts[j] - rt))
    sel = []
    for rt, rpath, dpath, dtd in pairs:
        T = gt_at(gts, gp, gq, rt)
        if T is None:
            continue
        if not (os.path.exists(os.path.join(SEQ, rpath)) and os.path.exists(os.path.join(SEQ, dpath))):
            continue
        sel.append((rt, rpath, dpath, T, dtd))
    print('rgb %d depth %d pairs %d with gt+files %d' % (len(rgb), len(depth), len(pairs), len(sel)))
    N = len(sel)
    poses = np.array([s[3] for s in sel])
    rpaths = np.array([s[1] for s in sel]); dpaths = np.array([s[2] for s in sel]); ts = np.array([s[0] for s in sel]); dtd = np.array([s[4] for s in sel])
    # gravity align + centering (identical to tum_to_scene.py --align-gravity --voxel 1/52)
    down = poses[:, :3, 1].mean(0); down /= np.linalg.norm(down)
    yhat = np.array([0., 1., 0.])
    v = np.cross(down, yhat); c = float(np.dot(down, yhat)); s = np.linalg.norm(v)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    G = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
    M = np.eye(4); M[:3, :3] = G
    poses = M @ poses
    print('gravity aligned: down dir', down.round(3), '-> +Y')

    # verify poses vs npz first/last
    z = np.load(os.path.join(ROOT, 'temp', 'tum', 'fr1_room_52full.npz'))
    Pz = z['poses'].copy(); K = z['K'].copy(); del z
    Rz = Pz[:, :3, :3]
    print('pre-center check max rot diff', np.abs(Rz - poses[:, :3, :3]).max(), 'trans diff (should be constant shift):',
          np.round((Pz[:, :3, 3] - poses[:, :3, 3]).mean(0), 4), 'std', np.round((Pz[:, :3, 3] - poses[:, :3, 3]).std(0), 5))

    # centering as in tum_to_scene: sample depth on the fly from raw files (every 8 px) for a subset of frames
    fx, fy, cx, cy = K
    pts = []
    step = max(1, N // 24)
    ys, xs = np.mgrid[0:480:8, 0:640:8]
    for i in range(0, N, step):
        d = imread_u(os.path.join(SEQ, dpaths[i]))
        if d is None or d.ndim == 3 and d.shape[2] > 1: d = d[:, :, 0]
        zz = d[::8, ::8].astype(np.float32) * 1000.0 / 5000.0 / 1000.0
        ok = (zz > 0.3) & (zz < 5.0)
        X = (xs[ok] - cx) / fx * zz[ok]; Y = (ys[ok] - cy) / fy * zz[ok]; Z = zz[ok]
        pts.append(np.stack([X, Y, Z], 1) @ poses[i][:3, :3].T + poses[i][:3, 3])
    pts = np.concatenate(pts); lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    vox = 1.0 / 52.0
    nx, ny, nz = 320, 256, 320; ox, oy, oz = -2.5, -2.0, -2.5
    ctr = np.array([ox + nx * vox / 2, oy + ny * vox / 2, oz + nz * vox / 2])
    shift = ctr - (lo + hi) / 2
    print('scene bbox lo', lo.round(2), 'hi', hi.round(2), 'extent', (hi - lo).round(2), 'shift', shift.round(3), 'ctr', ctr.round(3))
    T = np.eye(4); T[:3, 3] = shift
    poses = T @ poses
    dR = np.abs(poses[:, :3, :3] - Pz[:, :3, :3]).max()
    dT = np.abs(poses[:, :3, 3] - Pz[:, :3, 3]).max()
    print('VERIFY vs fr1_room_52full.npz: N %d vs %d, max pose rot diff %.2e, trans diff %.2e' % (N, len(Pz), dR, dT))
    # verify pixel content of a few frames
    for i in [0, 70, 300, 760, 1020, N - 1]:
        rgb = imread_u(os.path.join(SEQ, rpaths[i]), cv2.IMREAD_COLOR)[:, :, ::-1]
        d = imread_u(os.path.join(SEQ, dpaths[i]))
        print(i, rpaths[i], dpaths[i], rgb.shape, d.shape, d.dtype, 'dval range', d.min(), d.max())
    np.savez(os.path.join(OUT, 'assoc.npz'), K=K, poses=poses, rpaths=rpaths, dpaths=dpaths, ts=ts, dtd=dtd, shift=shift)
    print('saved assoc.npz; depth ts-rgb ts: max abs %.4f s, mean %.4f' % (np.abs(dtd).max(), np.abs(dtd).mean()))

if __name__ == '__main__':
    main()
