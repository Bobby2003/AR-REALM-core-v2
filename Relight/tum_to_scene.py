"""Convert a TUM RGB-D sequence (rgb/, depth/, rgb.txt, depth.txt, groundtruth.txt) into the
scene.npz format consumed by live_scan.py --replay / dataset_mesh_to_live.py.

  python tum_to_scene.py --seq temp/tum/hf/rgbd_dataset_freiburg1_room --out temp/tum/fr1_room_scene.npz --step 2
"""
import os, sys, argparse, time
import numpy as np, cv2

# TUM RGB-D camera intrinsics (freiburg1: Kinect, 640x480)
FR1 = (517.3, 516.5, 318.6, 255.3)
FR2 = (520.9, 521.0, 325.1, 249.7)
FR3 = (535.4, 539.2, 320.1, 247.6)

def read_list(path):
    rows = []
    for l in open(path, encoding='utf8', errors='ignore'):
        l = l.strip()
        if not l or l.startswith('#'): continue
        p = l.split()
        rows.append((float(p[0]), p[1:]))
    return rows

def slerp_quat(q0, q1, u):
    q0 = np.asarray(q0, float); q1 = np.asarray(q1, float)
    d = float(np.dot(q0, q1))
    if d < 0: q1 = -q1; d = -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0); return q / np.linalg.norm(q)
    th = np.arccos(np.clip(d, -1, 1)); th0 = th * (1 - u); th1 = th * u
    return (np.sin(th0) * q0 + np.sin(th1) * q1) / np.sin(th)

def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], float)

def gt_at(gt, t):
    ts = np.array([g[0] for g in gt])
    i = int(np.searchsorted(ts, t))
    if i <= 0: return None
    if i >= len(ts): return None
    t0, p0, q0 = gt[i - 1]; t1, p1, q1 = gt[i]
    if t - t0 > 0.05 or t1 - t > 0.05: return None
    u = (t - t0) / (t1 - t0)
    p = (1 - u) * np.array(p0, float) + u * np.array(p1, float)
    q = slerp_quat(q0, q1, u)
    T = np.eye(4); T[:3, :3] = quat_to_R(q); T[:3, 3] = p
    return T

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--step', type=int, default=2)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--cam', default='fr1')
    ap.add_argument('--align-gravity', action='store_true', help='rotate world so mean camera +y (down) = world +Y')
    ap.add_argument('--voxel', type=float, default=1/32., help='grid voxel size used when centering the scene in the live_scan grid')
    ap.add_argument('--no-center', action='store_true')
    a = ap.parse_args()
    seq = a.seq
    rgb = read_list(os.path.join(seq, 'rgb.txt'))
    depth = read_list(os.path.join(seq, 'depth.txt'))
    gt = []
    for t, p in read_list(os.path.join(seq, 'groundtruth.txt')):
        gt.append((t, [float(x) for x in p[:3]], [float(x) for x in p[3:7]]))
    fx, fy, cx, cy = {'fr1': FR1, 'fr2': FR2, 'fr3': FR3}[a.cam]
    # associate rgb<->depth by nearest timestamp (max diff 0.02 s)
    dts = np.array([d[0] for d in depth])
    pairs = []
    for rt, rp in rgb:
        j = int(np.argmin(np.abs(dts - rt)))
        if abs(dts[j] - rt) <= 0.02:
            pairs.append((rt, rp[0], depth[j][1][0]))
    # groundtruth available
    sel = []
    for rt, rpath, dpath in pairs:
        T = gt_at(gt, rt + 0.0)
        if T is None: continue
        sel.append((rt, rpath, dpath, T))
    print('rgb %d depth %d pairs %d with gt %d' % (len(rgb), len(depth), len(pairs), len(sel)))
    sel = [s for s in sel if os.path.exists(os.path.join(seq, s[1])) and os.path.exists(os.path.join(seq, s[2]))]
    print('pairs with both files present: %d' % len(sel))
    sel = sel[a.start::a.step]
    if a.max_frames: sel = sel[:a.max_frames]
    N = len(sel)
    if N == 0:
        print('no complete pairs yet'); return
    rgbs = np.zeros((N, 480, 640, 3), np.uint8); deps = np.zeros((N, 480, 640), np.uint16); poses = np.zeros((N, 4, 4), np.float64)
    for i, (rt, rpath, dpath, T) in enumerate(sel):
        im = cv2.imread(os.path.join(seq, rpath), cv2.IMREAD_COLOR)
        if im.shape[:2] != (480, 640): im = cv2.resize(im, (640, 480))
        rgbs[i] = im[:, :, ::-1]
        d = cv2.imread(os.path.join(seq, dpath), cv2.IMREAD_UNCHANGED)
        if d.ndim == 3: d = d[:, :, 0]
        if d.dtype != np.uint16: d = (d.astype(np.float32) * 65535.0 / 5000.0).astype(np.uint16)
        # TUM depth png: value = depth_m * 5000
        deps[i] = np.clip(d.astype(np.float32) * 1000.0 / 5000.0, 0, 65535).astype(np.uint16)
        poses[i] = T
    if a.align_gravity:
        # camera +y (down) averaged in world -> down direction; rotate world so it becomes +Y
        down = poses[:, :3, 1].mean(0); down /= np.linalg.norm(down)
        yhat = np.array([0., 1., 0.])
        v = np.cross(down, yhat); c = float(np.dot(down, yhat)); s = np.linalg.norm(v)
        if s < 1e-9:
            G = np.eye(3) if c > 0 else np.diag([1., -1., -1.])
        else:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            G = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
        M = np.eye(4); M[:3, :3] = G
        poses = M @ poses
        print('gravity aligned: down dir', down.round(3), '-> +Y')
    if not a.no_center:
        # bbox of subsampled depth points in world
        fx, fy, cx, cy = fx, fy, cx, cy
        pts = []
        for i in range(0, N, max(1, N // 24)):
            d = deps[i].astype(np.float32) / 1000.0
            ys, xs = np.mgrid[0:480:8, 0:640:8]
            z = d[::8, ::8]; ok = (z > 0.3) & (z < 5.0)
            X = (xs[ok] - cx) / fx * z[ok]; Y = (ys[ok] - cy) / fy * z[ok]; Z = z[ok]
            pts.append(np.stack([X, Y, Z], 1) @ poses[i][:3, :3].T + poses[i][:3, 3])
        pts = np.concatenate(pts); lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
        vox = a.voxel
        if vox <= 0.021: nx, ny, nz = 320, 256, 320; ox, oy, oz = -2.5, -2.0, -2.5   # 6.15x4.92x6.15 m grid (LS_GRID=320,256,320 LS_GORIGIN=-2.5,-2,-2.5)
        else: nx, ny, nz = 320, 160, 320; ox, oy, oz = -5.0, -2.5, -4.0
        ctr = np.array([ox + nx * vox / 2, oy + ny * vox / 2, oz + nz * vox / 2])
        shift = ctr - (lo + hi) / 2
        # check fit
        ext = (hi - lo)
        print('scene bbox (after align) lo', lo.round(2), 'hi', hi.round(2), 'extent', ext.round(2), 'grid extent', (nx * vox, ny * vox, nz * vox))
        T = np.eye(4); T[:3, 3] = shift
        poses = T @ poses
        print('shifted world by', shift.round(2), '-> scene centred at grid centre', ctr.round(2))
    np.savez(a.out, K=np.array([fx, fy, cx, cy], float), poses=poses, rgb=rgbs, depth=deps)
    print('wrote', a.out, rgbs.shape, deps.shape, poses.shape, 'size %.1f MB' % (os.path.getsize(a.out) / 1e6))

if __name__ == '__main__':
    main()
