"""Quick evaluation of an atlas for candidate sweeps: renders 5 frames with Embree and prints sharpness / edge sharpness / PSNR."""
import os, sys, time, argparse
import numpy as np, cv2, open3d as o3d
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
RECON = os.path.join(ROOT, 'temp', 'tum', 'recon'); SEQ = os.path.join(ROOT, 'temp', 'tum', 'hf', 'rgbd_dataset_freiburg1_room'); OUT = os.path.join(ROOT, 'temp', 'tum', 'uvatlas')
W, H = 640, 480


def imread_u(path, flags=cv2.IMREAD_UNCHANGED):
    return cv2.imdecode(np.fromfile(path, np.uint8), flags)


def sample_atlas_bilinear(atlas, u, v):
    AH, AW = atlas.shape[:2]
    x = u.astype(np.float32) * AW - 0.5; y = (1.0 - v.astype(np.float32)) * AH - 0.5
    x0 = np.floor(x).astype(np.int32); y0 = np.floor(y).astype(np.int32)
    fx = (x - x0)[:, None].astype(np.float32); fy = (y - y0)[:, None].astype(np.float32)
    x0c = np.clip(x0, 0, AW - 1); x1c = np.clip(x0 + 1, 0, AW - 1); y0c = np.clip(y0, 0, AH - 1); y1c = np.clip(y0 + 1, 0, AH - 1)
    c00 = atlas[y0c, x0c].astype(np.float32); c10 = atlas[y0c, x1c].astype(np.float32); c01 = atlas[y1c, x0c].astype(np.float32); c11 = atlas[y1c, x1c].astype(np.float32)
    return (c00 * (1 - fx) + c10 * fx) * (1 - fy) + (c01 * (1 - fx) + c11 * fx) * fy


def make_rays(pose, K):
    fx, fy, cx, cy = K
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    d = np.stack([(xs - cx) / fx, (ys - cy) / fy, np.ones_like(xs)], -1); d /= np.linalg.norm(d, axis=-1, keepdims=True)
    dW = d @ pose[:3, :3].T; o = np.broadcast_to(pose[:3, 3].astype(np.float32), dW.shape)
    return np.concatenate([o, dW.astype(np.float32)], -1).reshape(-1, 6).astype(np.float32)


def sobel_mag(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--atlas', default='room_atlas.jpg'); ap.add_argument('--tag', default=''); ap.add_argument('--frames', default='70,300,760,1020,1300'); ap.add_argument('--save-dir', default='')
    a = ap.parse_args()
    z = np.load(os.path.join(OUT, 'room_uv.npz'))
    V = np.ascontiguousarray(z['V'], np.float32); F = np.ascontiguousarray(z['F'], np.uint32); UV = np.ascontiguousarray(z['UV'], np.float32); C = np.ascontiguousarray(z['C'], np.uint8)
    atlas = imread_u(os.path.join(OUT, a.atlas), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
    an = np.load(os.path.join(RECON, 'assoc.npz')); K = an['K'].astype(float); poses = an['poses']; rpaths = an['rpaths']
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(V), o3d.core.Tensor(F)))
    frames = [int(x) for x in a.frames.split(',')]
    rows = []
    for fi in frames:
        ans = scene.cast_rays(o3d.core.Tensor(make_rays(poses[fi], K)))
        th = ans['t_hit'].numpy().reshape(H, W); pid = ans['primitive_ids'].numpy().reshape(H, W); buv = ans['primitive_uvs'].numpy().reshape(H, W, 2)
        hit = np.isfinite(th) & (pid < len(F))
        f = F[pid[hit]].astype(np.int64); u = buv[hit, 0:1]; v = buv[hit, 1:2]; w0 = 1 - u - v; w1 = u; w2 = v
        base = np.zeros((H, W, 3), np.float32); tex = np.zeros((H, W, 3), np.float32)
        base[hit] = w0 * C[f[:, 0]] + w1 * C[f[:, 1]] + w2 * C[f[:, 2]]
        uv = w0 * UV[f[:, 0]] + w1 * UV[f[:, 1]] + w2 * UV[f[:, 2]]
        tex[hit] = sample_atlas_bilinear(atlas, uv[:, 0], uv[:, 1])
        tex = np.clip(tex + 0.5, 0, 255).astype(np.uint8); base = np.clip(base + 0.5, 0, 255).astype(np.uint8)
        orig = imread_u(os.path.join(SEQ, str(rpaths[fi])), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
        er = cv2.erode(hit.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        gt = sobel_mag(tex); gb = sobel_mag(base); go = sobel_mag(orig)
        # edge mask: top 10% original gradient inside eroded hit region (strong real edges: bezel/cables/frames)
        thr = np.percentile(go[er], 90); em = er & (go >= thr)
        # high-gradient rendered edge mask: top 5% rendered gradient (measures crispness of strongest visible edges)
        thr2 = np.percentile(gt[er], 95); emt = er & (gt >= thr2)
        d = tex[hit].astype(np.float32) - orig[hit].astype(np.float32); mse = float((d * d).mean()); psnr = 99 if mse < 1e-9 else float(10 * np.log10(255 ** 2 / mse))
        db = base[hit].astype(np.float32) - orig[hit].astype(np.float32); psnrb = float(10 * np.log10(255 ** 2 / max(float((db * db).mean()), 1e-9)))
        rows.append(dict(frame=fi, cov=float(hit.mean()), ten=float(gt[er].mean()), ten_base=float(gb[er].mean()), edge_orig=float(gt[em].mean()), edge_base_orig=float(gb[em].mean()), edge_strong=float(gt[emt].mean()),
                         psnr=psnr, psnr_base=psnrb))
        if a.save_dir:
            os.makedirs(a.save_dir, exist_ok=True)
            cv2.imencode('.png', tex[:, :, ::-1])[1].tofile(os.path.join(a.save_dir, 'texf_%04d.png' % fi))
            cv2.imencode('.jpg', np.concatenate([orig, np.full((H, 4, 3), 255, np.uint8), base, np.full((H, 4, 3), 255, np.uint8), tex], axis=1)[:, :, ::-1])[1].tofile(os.path.join(a.save_dir, 'cmpf_%04d.jpg' % fi))
        print('  f%4d cov %.3f | Sobel tex %5.1f base %4.1f | edge(top10%% orig) tex %5.1f base %4.1f | strong-edge(top5%% tex) %5.1f | PSNR tex %.2f base %.2f' % (fi, hit.mean(), rows[-1]['ten'], rows[-1]['ten_base'], rows[-1]['edge_orig'], rows[-1]['edge_base_orig'], rows[-1]['edge_strong'], psnr, psnrb))
    print('TAG %-8s mean: Sobel %.1f (x%.2f base) | edge@orig-edges %.1f (x%.2f) | strong-edge %.1f | PSNR %.2f | meanRGB %s' % (
        a.tag, np.mean([r['ten'] for r in rows]), np.mean([r['ten'] for r in rows]) / np.mean([r['ten_base'] for r in rows]), np.mean([r['edge_orig'] for r in rows]), np.mean([r['edge_orig'] for r in rows]) / np.mean([r['edge_base_orig'] for r in rows]), np.mean([r['edge_strong'] for r in rows]), np.mean([r['psnr'] for r in rows]),
        np.round(np.mean([np.array(imread_u(os.path.join(SEQ, str(rpaths[r['frame']])), cv2.IMREAD_COLOR)[:, :, ::-1].reshape(-1, 3).mean(0)) for r in rows], 0), 1).tolist()))


if __name__ == '__main__':
    main()
